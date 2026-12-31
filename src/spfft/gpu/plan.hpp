// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// GPU plan: validates the arguments, stages host data, allocates the transient buffers and runs the
// MPI exchange of distributed plans. The FFT stages are computed by GpuFft (see gpu/fft.hpp).

#include <spfft/config.h>

#include <spfft/allocator.hpp>
#include <spfft/communicator.hpp>
#include <spfft/exceptions.hpp>
#include <spfft/options.hpp>
#include <spfft/types.hpp>

#include "spfft/access.hpp"
#include "spfft/allocator_util.hpp"
#include "spfft/communicator_impl.hpp"
#include "spfft/gpu/buffer.hpp"
#include "spfft/gpu/fft.hpp"
#include "spfft/gpu/memory.hpp"
#include "spfft/gpu/runtime.hpp"
#include "spfft/layout.hpp"
#include "spfft/options_impl.hpp"

#ifdef SPFFT_MPI
#include "spfft/mpi_util.hpp"
#endif

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace spfft::detail {

template <SupportedFloat T, bool R2C>
class GpuPlan : public PlanLayout {
public:
  using Complex = std::complex<T>;
  using Space = std::conditional_t<R2C, T, Complex>;

  // Local (non-MPI) constructor.
  GpuPlan(IntType batch_size, IntType dim_x, IntType dim_y, IntType dim_z,
          std::span<const IntType> indices, const Options& opts)
      : GpuPlan(PlanSetup::make_local(R2C, batch_size, dim_x, dim_y, dim_z, indices), opts) {}

  GpuPlan(PlanSetup setup, const Options& opts)
      : PlanLayout(std::move(setup.layout)),
        allocator_(opts.allocator() ? opts.allocator() : default_allocator()) {
    check_buffer_bytes(sizeof(Space), sizeof(Complex));
    init(setup, opts);
  }

  GpuPlan(const GpuPlan&) = delete;
  GpuPlan& operator=(const GpuPlan&) = delete;
  GpuPlan(GpuPlan&&) = delete;
  GpuPlan& operator=(GpuPlan&&) = delete;

  void forward(const Space* input, Complex* output, ScalingType scaling) {
    // Local work that can fail runs through the agreement, so that a failure on one rank is
    // reported on all ranks before the next collective call (see RankAgreement).
    RankAgreement agreement = transform_agreement(TransformDirection::Forward, scaling);
    std::optional<GpuDeviceGuard> guard;
    bool input_on_device = true;
    bool output_on_device = true;
    agreement.run([&] {
      // The device first: work below (also unwinding) uses it.
      if (num_global_sticks_ > 0) {
        guard.emplace(device_id_);
      }
      check_scaling(scaling);
      if (dense_buffer_size_ > 0 && input == nullptr) {
        throw InputError("SpFFT: input pointer must not be null");
      }
      if (sparse_buffer_size_ > 0 && output == nullptr) {
        throw InputError("SpFFT: output pointer must not be null");
      }
      if (buffers_overlap(input, dense_buffer_size_ * sizeof(Space), output,
                          sparse_buffer_size_ * sizeof(Complex))) {
        throw InputError("SpFFT: input and output buffers must not alias or overlap");
      }
      if (num_global_sticks_ > 0) {
        // A device buffer the FFT library cannot use directly is staged like a host buffer. Empty
        // buffers are never accessed.
        input_on_device = dense_buffer_size_ == 0 ||
                          (gpu_is_device_pointer(input, device_id_) && dense_fft_aligned(input));
        output_on_device = sparse_buffer_size_ == 0 ||
                           (gpu_is_device_pointer(output, device_id_) && sparse_aligned(output));
      } else if (dense_buffer_size_ > 0) {
        std::ignore = gpu_is_device_pointer(input, device_id_);  // rejects other devices' memory
      }
    });

    if (num_global_sticks_ == 0) {
      agreement.agree();
      return;
    }

    const bool scaled = (scaling == ScalingType::Full);
    if (!is_distributed_exchange_) {
      forward_local(input, output, scaled, input_on_device, output_on_device);
    } else {
      forward_mpi(input, output, scaled, input_on_device, output_on_device, agreement);
    }
  }

  void backward_multiply_forward(const Complex* input, const T* multiplier, Complex* output,
                                 ScalingType scaling) {
    auto agreement = transform_agreement(TransformDirection::BackwardMultiplyForward, scaling);
    std::optional<GpuDeviceGuard> guard;
    GpuBuffer<T> field;
    GpuBuffer<Space> grid;
    GpuBuffer<Complex> work, staging;
    bool device_input = true, device_output = true;
    agreement.run([&] {
      check_scaling(scaling);
      check_product_buffers(input, multiplier, output);
      guard.emplace(device_id_);
      if (sparse_buffer_size_) {
        device_input = gpu_is_device_pointer(input, device_id_) && sparse_aligned(input);
        device_output = gpu_is_device_pointer(output, device_id_) && sparse_aligned(output);
      }
      if (local_grid_size_ && !gpu_is_device_pointer(multiplier, device_id_) &&
          num_global_sticks_) {
        field = alloc_gpu<T>(local_grid_size_);
      }
      if (num_global_sticks_) {
        grid = alloc_gpu<Space>(local_grid_size_);
      }
    });
    if (!num_global_sticks_) {
      agreement.agree();
      return;
    }

    GpuStreamSyncGuard copies(stream_, device_id_);
    agreement.run([&] {
      if (!field.empty()) {
        gpu_memcpy_async(field.data(), multiplier, field.bytes(), kMemcpyDefault, stream_);
        multiplier = field.data();
      }
    });
    const bool scaled = scaling == ScalingType::Full;
    if (is_distributed_exchange_) {
      backward_multiply_forward_mpi(input, multiplier, output, grid.data(), scaled, device_input,
                                    device_output, !field.empty(), agreement);
    } else {
      // Reuse the grid and FFT scratch across batches and both directions.
      work = alloc_gpu<Complex>(std::max(fft_->backward_work_size(), fft_->forward_work_size()));
      staging = alloc_gpu<Complex>(device_input && device_output ? 0 : num_local_elements_);
      for (IntType b = 0; b < batch_size_; ++b) {
        const auto offset = static_cast<std::size_t>(b) * num_local_elements_;
        if (!device_input) {
          gpu_memcpy_async(staging.data(), input + offset, staging.bytes(), kMemcpyDefault,
                           stream_);
        }
        fft_->backward(device_input ? input + offset : staging.data(), grid.data(), work.data(),
                       false);
        fft_->forward(grid.data(), device_output ? output + offset : staging.data(), work.data(),
                      scaled, multiplier);
        if (!device_output) {
          gpu_memcpy_async(output + offset, staging.data(), staging.bytes(), kMemcpyDefault,
                           stream_);
        }
      }
      if (sync_on_return_ || !device_input || !device_output || !field.empty()) {
        copies.synchronize();
      }
    }
    copies.dismiss();
  }

  void backward(const Complex* input, Space* output, ScalingType scaling) {
    // Local work that can fail runs through the agreement, so that a failure on one rank is
    // reported on all ranks before the next collective call (see RankAgreement).
    RankAgreement agreement = transform_agreement(TransformDirection::Backward, scaling);
    std::optional<GpuDeviceGuard> guard;
    bool input_on_device = true;
    bool output_on_device = true;
    agreement.run([&] {
      // The device first: work below (also unwinding) uses it.
      if (num_global_sticks_ > 0) {
        guard.emplace(device_id_);
      }
      check_scaling(scaling);
      if (sparse_buffer_size_ > 0 && input == nullptr) {
        throw InputError("SpFFT: input pointer must not be null");
      }
      if (dense_buffer_size_ > 0 && output == nullptr) {
        throw InputError("SpFFT: output pointer must not be null");
      }
      if (buffers_overlap(input, sparse_buffer_size_ * sizeof(Complex), output,
                          dense_buffer_size_ * sizeof(Space))) {
        throw InputError("SpFFT: input and output buffers must not alias or overlap");
      }
      if (num_global_sticks_ > 0) {
        // A device buffer the FFT library cannot use directly is staged like a host buffer. Empty
        // buffers are never accessed.
        input_on_device = sparse_buffer_size_ == 0 ||
                          (gpu_is_device_pointer(input, device_id_) && sparse_aligned(input));
        output_on_device = dense_buffer_size_ == 0 ||
                           (gpu_is_device_pointer(output, device_id_) && dense_fft_aligned(output));
      }
    });

    if (num_global_sticks_ == 0) {
      // No sticks on any rank: zero the output, once all ranks validated their arguments.
      bool output_device = false;
      agreement.run([&] {
        output_device = dense_buffer_size_ > 0 && gpu_is_device_pointer(output, device_id_);
      });
      agreement.agree();
      if (output_device) {
        GpuDeviceGuard zero_guard(device_id_);
        gpu_memset_async(output, 0, dense_buffer_size_ * sizeof(Space), stream_);
        if (sync_on_return_) {
          gpu_stream_synchronize(stream_);
        }
      } else if (dense_buffer_size_ > 0) {
        std::fill_n(output, dense_buffer_size_, Space{0});
      }
      return;
    }

    const bool scaled = (scaling == ScalingType::Full);
    if (!is_distributed_exchange_) {
      backward_local(input, output, scaled, input_on_device, output_on_device);
    } else {
      backward_mpi(input, output, scaled, input_on_device, output_on_device, agreement);
    }
  }

  [[nodiscard]] ProcessingUnit processing_unit() const noexcept { return ProcessingUnit::GPU; }
  [[nodiscard]] IntType num_threads() const noexcept { return 1; }
  [[nodiscard]] IntType device_id() const noexcept { return static_cast<IntType>(device_id_); }
  [[nodiscard]] void* stream() const noexcept { return static_cast<void*>(stream_); }
  [[nodiscard]] std::optional<bool> gpu_direct() const noexcept {
    return comm_.has_value() ? std::optional<bool>(use_gpu_direct_) : std::nullopt;
  }

private:
  static void check_scaling(ScalingType scaling) {
    if (scaling != ScalingType::None && scaling != ScalingType::Full) {
      throw InputError("SpFFT: Invalid scaling type");
    }
  }

  void init(const PlanSetup& setup, const Options& opts) {
    init_gpu_context(opts);
    if (num_global_sticks_ == 0) {
      return;
    }
    GpuDeviceGuard guard(device_id_);
    const GpuContext ctx{device_id_, stream_, allocator_, Access::impl(opts).gpu.tuning};
    if (is_distributed_exchange_) {
#ifdef SPFFT_MPI
      init_exchange(setup.ranks);
      const GpuExchangeLayout exchange{setup.ranks, freq_displs_, space_displs_};
      fft_ = std::make_unique<GpuFft<T, R2C>>(ctx, *this, setup.local, &exchange);
#endif
    } else {
      fft_ = std::make_unique<GpuFft<T, R2C>>(ctx, *this, setup.local, nullptr);
    }
    gpu_stream_synchronize(stream_);
  }

  // Whether the kernels can work directly on the sparse data at ptr: they access it as float2 /
  // double2. Batches start at multiples of sizeof(Complex).
  [[nodiscard]] static bool sparse_aligned(const Complex* ptr) noexcept {
    return reinterpret_cast<std::uintptr_t>(ptr) % (2 * sizeof(T)) == 0;
  }

  // Whether the FFT library can work directly on the dense data of every batch in the buffer at
  // ptr (batch b starts at element b * local_grid_size_).
  [[nodiscard]] bool dense_fft_aligned(const Space* ptr) const noexcept {
    constexpr std::size_t align = GpuFft<T, R2C>::dense_alignment();
    return reinterpret_cast<std::uintptr_t>(ptr) % align == 0 &&
           (batch_size_ <= 1 || (local_grid_size_ * sizeof(Space)) % align == 0);
  }

  template <typename ElemT>
  GpuBuffer<ElemT> alloc_gpu(std::size_t count) const {
    return GpuBuffer<ElemT>(allocator_, count, MemoryType::GPU, stream_, kGpuAlignment, device_id_);
  }

  template <typename ElemT>
  GpuBuffer<ElemT> alloc_pinned(std::size_t count) const {
    return GpuBuffer<ElemT>(allocator_, count, MemoryType::Pinned, stream_, kHostAlignment,
                            device_id_);
  }

  void init_gpu_context(const Options& opts) {
    const auto& opt_impl = Access::impl(opts);
    if (opt_impl.gpu.device_id.has_value()) {
      device_id_ = static_cast<int>(*opt_impl.gpu.device_id);
      const int count = gpu_get_device_count();
      if (device_id_ < 0 || device_id_ >= count) {
        throw GPUError("SpFFT: Invalid GPU device ID");
      }
    } else {
      device_id_ = gpu_get_device();
    }

    GpuDeviceGuard guard(device_id_);
    gpu_init_context();

    if (opt_impl.gpu.stream.has_value()) {
      stream_ = static_cast<GpuStream>(*opt_impl.gpu.stream);
      gpu_check_stream_device(stream_, device_id_);
      sync_on_return_ = false;
    } else {
      owned_stream_ = GpuStreamHandle(device_id_);
      stream_ = owned_stream_.get();
      sync_on_return_ = true;
    }

    // Keeps the default allocator's pools of the device cached while the plan exists. Pass the
    // plan-owned stream so its cached events are retired before owned_stream_ is destroyed.
    if (allocator_ == default_allocator() && num_global_sticks_ > 0) {
      pool_user_ = GpuPoolUser(device_id_, owned_stream_.get());
    }

    if (opt_impl.gpu.gpu_direct.has_value()) {
      use_gpu_direct_ = *opt_impl.gpu.gpu_direct;
    } else {
#ifdef SPFFT_GPU_DIRECT
      use_gpu_direct_ = true;
#else
      use_gpu_direct_ = false;
#endif
    }
  }

#ifdef SPFFT_MPI
  // MPI exchange counts and displacements (see GpuExchangeLayout).
  void init_exchange(const RankDistribution& ranks) {
    const IntType comm_rank = comm_->rank();
    const IntType comm_size = comm_->size();

    mpi_complex_type_ = MpiDatatypeHandle::create_contiguous(2, mpi_elementary_type<T>());
    freq_counts_.resize(static_cast<std::size_t>(comm_size));
    freq_displs_.resize(static_cast<std::size_t>(comm_size));
    space_counts_.resize(static_cast<std::size_t>(comm_size));
    space_displs_.resize(static_cast<std::size_t>(comm_size));

    std::size_t freq_disp = 0;
    std::size_t space_disp = 0;
    for (IntType r = 0; r < comm_size; ++r) {
      const std::size_t f_cnt =
          static_cast<std::size_t>(num_local_sticks_) *
          static_cast<std::size_t>(ranks.z_per_rank[static_cast<std::size_t>(r)]);
      const std::size_t s_cnt =
          static_cast<std::size_t>(ranks.stick_counts[static_cast<std::size_t>(r)]) *
          static_cast<std::size_t>(dim_z_local_);

      // MPI addresses the elements of a block by int, up to its end (displacement + count).
      constexpr auto kMax = static_cast<std::size_t>(std::numeric_limits<int>::max());
      if (f_cnt > kMax || freq_disp > kMax - f_cnt || s_cnt > kMax || space_disp > kMax - s_cnt) {
        throw InputError("SpFFT: MPI exchange size exceeds MPI int count limit");
      }

      freq_counts_[static_cast<std::size_t>(r)] = static_cast<int>(f_cnt);
      freq_displs_[static_cast<std::size_t>(r)] = static_cast<int>(freq_disp);
      space_counts_[static_cast<std::size_t>(r)] = static_cast<int>(s_cnt);
      space_displs_[static_cast<std::size_t>(r)] = static_cast<int>(space_disp);
      freq_disp += f_cnt;
      space_disp += s_cnt;
    }

    // For GPUDirect, copy this rank's own block via D2D cudaMemcpyAsync while MPI transfers remote
    // ranks (avoids slow host-staged self-send paths in MPICH).
    self_count_ = static_cast<std::size_t>(freq_counts_[static_cast<std::size_t>(comm_rank)]);
    self_freq_displ_ = static_cast<std::size_t>(freq_displs_[static_cast<std::size_t>(comm_rank)]);
    self_space_displ_ =
        static_cast<std::size_t>(space_displs_[static_cast<std::size_t>(comm_rank)]);
    freq_counts_noself_ = freq_counts_;
    space_counts_noself_ = space_counts_;
    freq_counts_noself_[static_cast<std::size_t>(comm_rank)] = 0;
    space_counts_noself_[static_cast<std::size_t>(comm_rank)] = 0;
  }
#endif

  void backward_local(const Complex* input, Space* output, bool scaled, bool input_on_device,
                      bool output_on_device) {
    // Everything is allocated before the first copy, and the guard (destroyed before the buffers)
    // waits for the copies of the caller's buffers when an exception leaves.
    GpuBuffer<Complex> d_sparse_in;
    const Complex* sparse_dev = input;
    if (!input_on_device) {
      d_sparse_in = alloc_gpu<Complex>(sparse_buffer_size_);
      sparse_dev = d_sparse_in.data();
    }
    GpuBuffer<Complex> work = alloc_gpu<Complex>(fft_->backward_work_size());
    GpuBuffer<Space> d_out;
    if (!output_on_device) {
      d_out = alloc_gpu<Space>(local_grid_size_);
    }
    // With host input and asynchronous device output, wait only for the input upload, so that
    // the caller can reuse the input buffer on return while the FFTs run.
    GpuEventHandle h2d_event;
    if (!input_on_device && output_on_device && !sync_on_return_) {
      h2d_event = GpuEventHandle(device_id_);
    }
    GpuStreamSyncGuard copies(stream_, device_id_);

    if (!input_on_device) {
      gpu_memcpy_async(d_sparse_in.data(), input, d_sparse_in.bytes(), kMemcpyDefault, stream_);
      if (output_on_device && !sync_on_return_) {
        h2d_event.record(stream_);
      }
    }

    for (IntType b = 0; b < batch_size_; ++b) {
      const Complex* batch_in =
          sparse_dev + static_cast<std::size_t>(b) * static_cast<std::size_t>(num_local_elements_);
      Space* batch_out = output + static_cast<std::size_t>(b) * local_grid_size_;
      Space* target = output_on_device ? batch_out : d_out.data();
      fft_->backward(batch_in, target, work.data(), scaled);
      if (!output_on_device) {
        gpu_memcpy_async(batch_out, target, local_grid_size_ * sizeof(Space), kMemcpyDefault,
                         stream_);
      }
    }

    if (sync_on_return_ || !output_on_device) {
      copies.synchronize();
    } else {
      if (!input_on_device) {
        h2d_event.synchronize();
      }
      copies.dismiss();
    }
  }

  void forward_local(const Space* input, Complex* output, bool scaled, bool input_on_device,
                     bool output_on_device) {
    GpuBuffer<Complex> d_sparse_out;
    Complex* sparse_dev = output;
    if (!output_on_device) {
      d_sparse_out = alloc_gpu<Complex>(sparse_buffer_size_);
      sparse_dev = d_sparse_out.data();
    }
    GpuBuffer<Space> d_space_in;
    if (!input_on_device) {
      d_space_in = alloc_gpu<Space>(local_grid_size_);
    }
    GpuBuffer<Complex> work = alloc_gpu<Complex>(fft_->forward_work_size());
    // Waits for the copies of the caller's buffers when an exception leaves.
    GpuStreamSyncGuard copies(stream_, device_id_);

    for (IntType b = 0; b < batch_size_; ++b) {
      const Space* batch_in = input + static_cast<std::size_t>(b) * local_grid_size_;
      Complex* batch_out =
          sparse_dev + static_cast<std::size_t>(b) * static_cast<std::size_t>(num_local_elements_);
      const Space* space_dev = batch_in;
      if (!input_on_device) {
        gpu_memcpy_async(d_space_in.data(), batch_in, d_space_in.bytes(), kMemcpyDefault, stream_);
        space_dev = d_space_in.data();
      }
      fft_->forward(space_dev, batch_out, work.data(), scaled);
    }

    if (!output_on_device) {
      gpu_memcpy_async(output, d_sparse_out.data(), d_sparse_out.bytes(), kMemcpyDefault, stream_);
    }
    if (sync_on_return_ || !output_on_device || !input_on_device) {
      copies.synchronize();
    } else {
      copies.dismiss();
    }
  }

#ifdef SPFFT_MPI
  // Transient buffers for the exchange of one batch.
  struct ExchangeBuffers {
    GpuBuffer<Complex> array1;  // space_buf, or work of the z stage
    GpuBuffer<Complex> array2;  // freq_buf, or work of the xy stage
    GpuBuffer<Complex> h_freq_buf;
    GpuBuffer<Complex> h_space_buf;
    GpuEventHandle send_ready;  // the send buffer is complete
  };

  // z_work, xy_work: work sizes of the stages this rank runs.
  ExchangeBuffers alloc_exchange_buffers(std::size_t freq_elems, std::size_t space_elems,
                                         std::size_t z_work, std::size_t xy_work) const {
    ExchangeBuffers buf;
    buf.array1 = alloc_gpu<Complex>(std::max(space_elems, z_work));
    buf.array2 = alloc_gpu<Complex>(std::max(freq_elems, xy_work));
    if (!use_gpu_direct_) {
      buf.h_freq_buf = alloc_pinned<Complex>(freq_elems);
      buf.h_space_buf = alloc_pinned<Complex>(space_elems);
    }
    buf.send_ready = GpuEventHandle(device_id_);
    return buf;
  }
#endif

  // Local GPU work runs through agreement, which is agreed on before each MPI exchange (see
  // RankAgreement).
  //
  // Batches are pipelined: during the exchange of batch b, the GPU runs the xy stage of batch b - 1
  // and the z stage of batch b + 1, which are enqueued before the (blocking) MPI call. A
  // non-blocking exchange would not help, since MPI may only progress inside of MPI calls. Batches
  // alternate between two sets of exchange buffers: batches b - 1 and b + 1 share the set not used
  // by the exchange, in stream order.
  void backward_mpi(const Complex* input, Space* output, bool scaled, bool input_on_device,
                    bool output_on_device, RankAgreement& agreement) {
#ifdef SPFFT_MPI
    const bool wait_for_output = !output_on_device || sync_on_return_;
    const MPI_Comm mpi_comm = Access::impl(*comm_)->comm;
    const std::size_t sticks_elems =
        static_cast<std::size_t>(num_local_sticks_) * static_cast<std::size_t>(dim_z_);
    const std::size_t space_exch_elems =
        static_cast<std::size_t>(num_global_sticks_) * static_cast<std::size_t>(dim_z_local_);
    const bool has_sticks = num_local_sticks_ > 0;
    const bool has_planes = dim_z_local_ > 0;

    GpuBuffer<Complex> d_sparse_in;
    const Complex* sparse_dev = input;
    GpuBuffer<Space> d_out;
    std::array<ExchangeBuffers, 2> buffers;
    const std::size_t num_buffers = batch_size_ > 1 ? 2 : 1;
    GpuEventHandle h2d_recv_event;
    // Waits for the copies of the caller's buffers and the pinned buffers when an exception leaves
    // (destroyed before the buffers).
    GpuStreamSyncGuard copies(stream_, device_id_);
    agreement.run([&] {
      if (!input_on_device && sparse_buffer_size_ > 0) {
        d_sparse_in = alloc_gpu<Complex>(sparse_buffer_size_);
        sparse_dev = d_sparse_in.data();
      }
      if (!output_on_device && has_planes) {
        d_out = alloc_gpu<Space>(local_grid_size_);
      }

      for (std::size_t i = 0; i < num_buffers; ++i) {
        buffers[i] =
            alloc_exchange_buffers(sticks_elems, space_exch_elems,
                                   has_sticks ? fft_->backward_z_work_size() : std::size_t{0},
                                   has_planes ? fft_->backward_xy_work_size() : std::size_t{0});
      }
      if (!use_gpu_direct_ && space_exch_elems > 0 && !wait_for_output) {
        h2d_recv_event = GpuEventHandle(device_id_);
      }

      // Stage the sparse input if on the host, once everything is allocated.
      if (!d_sparse_in.empty()) {
        gpu_memcpy_async(d_sparse_in.data(), input, d_sparse_in.bytes(), kMemcpyDefault, stream_);
      }
    });

    // 1. z FFT of the local sticks of batch b into freq_buf (array2), and the copies that make the
    // send buffer ready for the exchange. Only enqueues work.
    auto enqueue_z = [&](IntType b) {
      ExchangeBuffers& buf = buffers[static_cast<std::size_t>(b) % num_buffers];
      if (has_sticks) {
        const Complex* batch_in = sparse_dev + static_cast<std::size_t>(b) *
                                                   static_cast<std::size_t>(num_local_elements_);
        fft_->backward_z(batch_in, buf.array2.data(), buf.array1.data(), scaled);
      }
      if (!use_gpu_direct_ && sticks_elems > 0) {
        gpu_memcpy_async(buf.h_freq_buf.data(), buf.array2.data(), sticks_elems * sizeof(Complex),
                         kMemcpyD2H, stream_);
      }
      // For host-staged exchanges, this also covers the upload of h_space_buf by the previous batch
      // with these buffers, so that MPI can receive into it again.
      buf.send_ready.record(stream_);
      if (use_gpu_direct_ && self_count_ > 0) {
        gpu_memcpy_async(buf.array1.data() + self_space_displ_,
                         buf.array2.data() + self_freq_displ_, self_count_ * sizeof(Complex),
                         kMemcpyD2D, stream_);
      }
    };

    agreement.run([&] { enqueue_z(0); });
    for (IntType b = 0; b < batch_size_; ++b) {
      ExchangeBuffers& buf = buffers[static_cast<std::size_t>(b) % num_buffers];
      agreement.run([&] {
        // Runs after the xy stage of batch b - 1, during the exchange of batch b.
        if (b + 1 < batch_size_) {
          enqueue_z(b + 1);
        }
        buf.send_ready.synchronize();
      });
      agreement.agree();

      // 2. MPI all-to-all exchange: array2 (freq_buf) -> array1 (space_buf).
      // Distinct dummies for empty buffers: MPI rejects aliased send and receive buffers.
      Complex dummy_send{};
      Complex dummy_recv{};
      if (use_gpu_direct_) {
        const Complex* send_ptr = buf.array2.empty() ? &dummy_send : buf.array2.data();
        Complex* recv_ptr = buf.array1.empty() ? &dummy_recv : buf.array1.data();
        mpi_check(MPI_Alltoallv(send_ptr, freq_counts_noself_.data(), freq_displs_.data(),
                                mpi_complex_type_.get(), recv_ptr, space_counts_noself_.data(),
                                space_displs_.data(), mpi_complex_type_.get(), mpi_comm),
                  "MPI_Alltoallv");
      } else {
        const Complex* send_ptr = buf.h_freq_buf.empty() ? &dummy_send : buf.h_freq_buf.data();
        Complex* recv_ptr = buf.h_space_buf.empty() ? &dummy_recv : buf.h_space_buf.data();
        mpi_check(MPI_Alltoallv(send_ptr, freq_counts_.data(), freq_displs_.data(),
                                mpi_complex_type_.get(), recv_ptr, space_counts_.data(),
                                space_displs_.data(), mpi_complex_type_.get(), mpi_comm),
                  "MPI_Alltoallv");
      }

      agreement.run([&] {
        if (!use_gpu_direct_ && space_exch_elems > 0) {
          gpu_memcpy_async(buf.array1.data(), buf.h_space_buf.data(),
                           space_exch_elems * sizeof(Complex), kMemcpyH2D, stream_);
          if (!wait_for_output && b == batch_size_ - 1) {
            h2d_recv_event.record(stream_);
          }
        }

        // 3. xy FFT of the local planes from space_buf (array1), with array2 as work.
        if (has_planes) {
          Space* batch_out = output + static_cast<std::size_t>(b) * local_grid_size_;
          Space* target = output_on_device ? batch_out : d_out.data();
          fft_->backward_xy(buf.array1.data(), target, buf.array2.data());
          if (!output_on_device) {
            gpu_memcpy_async(batch_out, target, local_grid_size_ * sizeof(Space), kMemcpyDefault,
                             stream_);
          }
        }
      });
    }

    agreement.run([&] {
      if (wait_for_output) {
        gpu_stream_synchronize(stream_);
      } else if (!use_gpu_direct_ && space_exch_elems > 0) {
        // Ensure the final H2D transfer from pinned h_space_buf finished before releasing it.
        h2d_recv_event.synchronize();
      }
    });
    // On failure leave the copy guard armed. Errors after the last exchange are reported on this
    // rank only (as documented), without another collective call.
    agreement.finish();
    copies.dismiss();
#else
    (void)input;
    (void)output;
    (void)scaled;
    (void)input_on_device;
    (void)output_on_device;
    (void)agreement;
#endif
  }

  // Local GPU work runs through agreement, which is agreed on before each MPI exchange (see
  // RankAgreement).
  //
  // Batches are pipelined as in backward_mpi: during the exchange of batch b, the GPU runs the z
  // stage of batch b - 1 and the xy stage of batch b + 1.
  void forward_mpi(const Space* input, Complex* output, bool scaled, bool input_on_device,
                   bool output_on_device, RankAgreement& agreement) {
#ifdef SPFFT_MPI
    const MPI_Comm mpi_comm = Access::impl(*comm_)->comm;
    const std::size_t sticks_elems =
        static_cast<std::size_t>(num_local_sticks_) * static_cast<std::size_t>(dim_z_);
    const std::size_t space_exch_elems =
        static_cast<std::size_t>(num_global_sticks_) * static_cast<std::size_t>(dim_z_local_);
    const bool has_sticks = num_local_sticks_ > 0;
    const bool has_planes = dim_z_local_ > 0;

    GpuBuffer<Complex> d_sparse_out;
    Complex* sparse_dev = output;
    GpuBuffer<Space> d_space_in;
    std::array<ExchangeBuffers, 2> buffers;
    const std::size_t num_buffers = batch_size_ > 1 ? 2 : 1;
    GpuEventHandle h2d_recv_event;
    // Waits for the copies of the caller's buffers and the pinned buffers when an exception leaves
    // (destroyed before the buffers).
    GpuStreamSyncGuard copies(stream_, device_id_);
    agreement.run([&] {
      if (!output_on_device && sparse_buffer_size_ > 0) {
        d_sparse_out = alloc_gpu<Complex>(sparse_buffer_size_);
        sparse_dev = d_sparse_out.data();
      }
      if (!input_on_device && local_grid_size_ > 0) {
        d_space_in = alloc_gpu<Space>(local_grid_size_);
      }

      for (std::size_t i = 0; i < num_buffers; ++i) {
        buffers[i] =
            alloc_exchange_buffers(sticks_elems, space_exch_elems,
                                   has_sticks ? fft_->forward_z_work_size() : std::size_t{0},
                                   has_planes ? fft_->forward_xy_work_size() : std::size_t{0});
      }
      // Only needed when the stream is not synchronized at the end anyway.
      if (!use_gpu_direct_ && sticks_elems > 0 && !sync_on_return_ && output_on_device &&
          input_on_device) {
        h2d_recv_event = GpuEventHandle(device_id_);
      }
    });

    // 1. xy FFT of the local planes of batch b into space_buf (array1), and the copies that make
    // the send buffer ready for the exchange. Only enqueues work.
    auto enqueue_xy = [&](IntType b) {
      ExchangeBuffers& buf = buffers[static_cast<std::size_t>(b) % num_buffers];
      if (has_planes) {
        const Space* batch_in = input + static_cast<std::size_t>(b) * local_grid_size_;
        const Space* space_dev = batch_in;
        if (!input_on_device) {
          gpu_memcpy_async(d_space_in.data(), batch_in, d_space_in.bytes(), kMemcpyDefault,
                           stream_);
          space_dev = d_space_in.data();
        }
        fft_->forward_xy(space_dev, buf.array1.data(), buf.array2.data());
      }
      if (!use_gpu_direct_ && space_exch_elems > 0) {
        gpu_memcpy_async(buf.h_space_buf.data(), buf.array1.data(),
                         space_exch_elems * sizeof(Complex), kMemcpyD2H, stream_);
      }
      // For host-staged exchanges, this also covers the upload of h_freq_buf by the previous batch
      // with these buffers, so that MPI can receive into it again.
      buf.send_ready.record(stream_);
      if (use_gpu_direct_ && self_count_ > 0) {
        gpu_memcpy_async(buf.array2.data() + self_freq_displ_,
                         buf.array1.data() + self_space_displ_, self_count_ * sizeof(Complex),
                         kMemcpyD2D, stream_);
      }
    };

    agreement.run([&] { enqueue_xy(0); });
    for (IntType b = 0; b < batch_size_; ++b) {
      ExchangeBuffers& buf = buffers[static_cast<std::size_t>(b) % num_buffers];
      agreement.run([&] {
        // Runs after the z stage of batch b - 1, during the exchange of batch b.
        if (b + 1 < batch_size_) {
          enqueue_xy(b + 1);
        }
        buf.send_ready.synchronize();
      });
      agreement.agree();

      // 2. MPI all-to-all exchange: array1 (space_buf) -> array2 (freq_buf).
      // Distinct dummies for empty buffers: MPI rejects aliased send and receive buffers.
      Complex dummy_send{};
      Complex dummy_recv{};
      if (use_gpu_direct_) {
        const Complex* send_ptr = buf.array1.empty() ? &dummy_send : buf.array1.data();
        Complex* recv_ptr = buf.array2.empty() ? &dummy_recv : buf.array2.data();
        mpi_check(MPI_Alltoallv(send_ptr, space_counts_noself_.data(), space_displs_.data(),
                                mpi_complex_type_.get(), recv_ptr, freq_counts_noself_.data(),
                                freq_displs_.data(), mpi_complex_type_.get(), mpi_comm),
                  "MPI_Alltoallv");
      } else {
        const Complex* send_ptr = buf.h_space_buf.empty() ? &dummy_send : buf.h_space_buf.data();
        Complex* recv_ptr = buf.h_freq_buf.empty() ? &dummy_recv : buf.h_freq_buf.data();
        mpi_check(MPI_Alltoallv(send_ptr, space_counts_.data(), space_displs_.data(),
                                mpi_complex_type_.get(), recv_ptr, freq_counts_.data(),
                                freq_displs_.data(), mpi_complex_type_.get(), mpi_comm),
                  "MPI_Alltoallv");
      }

      agreement.run([&] {
        if (!use_gpu_direct_ && sticks_elems > 0) {
          gpu_memcpy_async(buf.array2.data(), buf.h_freq_buf.data(), sticks_elems * sizeof(Complex),
                           kMemcpyH2D, stream_);
          if (!sync_on_return_ && output_on_device && input_on_device && b == batch_size_ - 1) {
            h2d_recv_event.record(stream_);
          }
        }

        // 3. z FFT of the local sticks from freq_buf (array2) into the sparse output, with array1
        // as work.
        if (has_sticks) {
          Complex* batch_out = sparse_dev + static_cast<std::size_t>(b) *
                                                static_cast<std::size_t>(num_local_elements_);
          fft_->forward_z(buf.array2.data(), batch_out, buf.array1.data(), scaled);
        }
      });
    }

    agreement.run([&] {
      if (!output_on_device && sparse_buffer_size_ > 0) {
        gpu_memcpy_async(output, d_sparse_out.data(), d_sparse_out.bytes(), kMemcpyDefault,
                         stream_);
      }

      if (sync_on_return_ || !output_on_device || !input_on_device) {
        gpu_stream_synchronize(stream_);
      } else if (!use_gpu_direct_ && sticks_elems > 0) {
        h2d_recv_event.synchronize();
      }
    });
    // Errors after the last exchange are reported on this rank only (as documented), without
    // another collective call.
    agreement.finish();
    copies.dismiss();
#else
    (void)input;
    (void)output;
    (void)scaled;
    (void)input_on_device;
    (void)output_on_device;
    (void)agreement;
#endif
  }

  // Combined backward -> real multiply -> forward processed batch-by-batch on a single aligned
  // local grid so peak GPU memory is independent of batch_size_.
  void backward_multiply_forward_mpi(const Complex* input, const T* multiplier, Complex* output,
                                     Space* grid, bool scaled, bool device_input,
                                     bool device_output, bool host_multiplier,
                                     RankAgreement& agreement) {
#ifdef SPFFT_MPI
    const bool wait_at_end = sync_on_return_ || !device_input || !device_output || host_multiplier;
    const MPI_Comm mpi_comm = Access::impl(*comm_)->comm;
    const std::size_t sticks_elems =
        static_cast<std::size_t>(num_local_sticks_) * static_cast<std::size_t>(dim_z_);
    const std::size_t space_exch_elems =
        static_cast<std::size_t>(num_global_sticks_) * static_cast<std::size_t>(dim_z_local_);
    const bool has_sticks = num_local_sticks_ > 0;
    const bool has_planes = dim_z_local_ > 0;

    GpuBuffer<Complex> staging;
    GpuBuffer<Complex> array1;
    GpuBuffer<Complex> array2;
    GpuBuffer<Complex> h_freq_buf;
    GpuBuffer<Complex> h_space_buf;
    GpuEventHandle h2d_recv_event;
    GpuStreamSyncGuard copies(stream_, device_id_);
    agreement.run([&] {
      if ((!device_input || !device_output) && has_sticks) {
        staging = alloc_gpu<Complex>(num_local_elements_);
      }
      const std::size_t z_work =
          has_sticks ? std::max(fft_->backward_z_work_size(), fft_->forward_z_work_size())
                     : std::size_t{0};
      const std::size_t xy_work =
          has_planes ? std::max(fft_->backward_xy_work_size(), fft_->forward_xy_work_size())
                     : std::size_t{0};
      array1 = alloc_gpu<Complex>(std::max(space_exch_elems, z_work));
      array2 = alloc_gpu<Complex>(std::max(sticks_elems, xy_work));

      if (!use_gpu_direct_) {
        h_freq_buf = alloc_pinned<Complex>(sticks_elems);
        h_space_buf = alloc_pinned<Complex>(space_exch_elems);
        if (sticks_elems > 0 && !wait_at_end) {
          h2d_recv_event = GpuEventHandle(device_id_);
        }
      }
    });

    for (IntType b = 0; b < batch_size_; ++b) {
      const auto offset = static_cast<std::size_t>(b) * num_local_elements_;

      // 1. Backward z FFT of the local sticks into freq_buf (array2).
      agreement.run([&] {
        if (has_sticks) {
          const Complex* batch_in = input + offset;
          if (!device_input) {
            gpu_memcpy_async(staging.data(), batch_in, staging.bytes(), kMemcpyDefault, stream_);
            batch_in = staging.data();
          }
          fft_->backward_z(batch_in, array2.data(), array1.data(), false);
        }
        if (use_gpu_direct_) {
          gpu_stream_synchronize(stream_);
          if (self_count_ > 0) {
            gpu_memcpy_async(array1.data() + self_space_displ_, array2.data() + self_freq_displ_,
                             self_count_ * sizeof(Complex), kMemcpyD2D, stream_);
          }
        } else {
          if (sticks_elems > 0) {
            gpu_memcpy_async(h_freq_buf.data(), array2.data(), sticks_elems * sizeof(Complex),
                             kMemcpyD2H, stream_);
          }
          gpu_stream_synchronize(stream_);
        }
      });
      agreement.agree();

      // 2. Backward MPI exchange: freq_buf -> space_buf.
      Complex dummy_send{};
      Complex dummy_recv{};
      if (use_gpu_direct_) {
        const Complex* send_ptr = array2.empty() ? &dummy_send : array2.data();
        Complex* recv_ptr = array1.empty() ? &dummy_recv : array1.data();
        mpi_check(MPI_Alltoallv(send_ptr, freq_counts_noself_.data(), freq_displs_.data(),
                                mpi_complex_type_.get(), recv_ptr, space_counts_noself_.data(),
                                space_displs_.data(), mpi_complex_type_.get(), mpi_comm),
                  "MPI_Alltoallv");
      } else {
        const Complex* send_ptr = h_freq_buf.empty() ? &dummy_send : h_freq_buf.data();
        Complex* recv_ptr = h_space_buf.empty() ? &dummy_recv : h_space_buf.data();
        mpi_check(MPI_Alltoallv(send_ptr, freq_counts_.data(), freq_displs_.data(),
                                mpi_complex_type_.get(), recv_ptr, space_counts_.data(),
                                space_displs_.data(), mpi_complex_type_.get(), mpi_comm),
                  "MPI_Alltoallv");
      }

      // 3. Backward xy into the single aligned local grid, followed by fused multiply + forward xy.
      agreement.run([&] {
        if (!use_gpu_direct_ && space_exch_elems > 0) {
          gpu_memcpy_async(array1.data(), h_space_buf.data(), space_exch_elems * sizeof(Complex),
                           kMemcpyH2D, stream_);
        }
        if (has_planes) {
          fft_->backward_xy(array1.data(), grid, array2.data());
          fft_->forward_xy(grid, array1.data(), array2.data(), multiplier);
        }
        if (use_gpu_direct_) {
          gpu_stream_synchronize(stream_);
          if (self_count_ > 0) {
            gpu_memcpy_async(array2.data() + self_freq_displ_, array1.data() + self_space_displ_,
                             self_count_ * sizeof(Complex), kMemcpyD2D, stream_);
          }
        } else {
          if (space_exch_elems > 0) {
            gpu_memcpy_async(h_space_buf.data(), array1.data(), space_exch_elems * sizeof(Complex),
                             kMemcpyD2H, stream_);
          }
          gpu_stream_synchronize(stream_);
        }
      });
      agreement.agree();

      // 4. Forward MPI exchange: space_buf -> freq_buf.
      if (use_gpu_direct_) {
        const Complex* send_ptr = array1.empty() ? &dummy_send : array1.data();
        Complex* recv_ptr = array2.empty() ? &dummy_recv : array2.data();
        mpi_check(MPI_Alltoallv(send_ptr, space_counts_noself_.data(), space_displs_.data(),
                                mpi_complex_type_.get(), recv_ptr, freq_counts_noself_.data(),
                                freq_displs_.data(), mpi_complex_type_.get(), mpi_comm),
                  "MPI_Alltoallv");
      } else {
        const Complex* send_ptr = h_space_buf.empty() ? &dummy_send : h_space_buf.data();
        Complex* recv_ptr = h_freq_buf.empty() ? &dummy_recv : h_freq_buf.data();
        mpi_check(MPI_Alltoallv(send_ptr, space_counts_.data(), space_displs_.data(),
                                mpi_complex_type_.get(), recv_ptr, freq_counts_.data(),
                                freq_displs_.data(), mpi_complex_type_.get(), mpi_comm),
                  "MPI_Alltoallv");
      }

      // 5. Forward z FFT of the local sticks into sparse output.
      agreement.run([&] {
        if (!use_gpu_direct_ && sticks_elems > 0) {
          gpu_memcpy_async(array2.data(), h_freq_buf.data(), sticks_elems * sizeof(Complex),
                           kMemcpyH2D, stream_);
          if (!wait_at_end && b == batch_size_ - 1) {
            h2d_recv_event.record(stream_);
          }
        }
        if (has_sticks) {
          Complex* target = device_output ? output + offset : staging.data();
          fft_->forward_z(array2.data(), target, array1.data(), scaled);
          if (!device_output) {
            gpu_memcpy_async(output + offset, target, staging.bytes(), kMemcpyDefault, stream_);
          }
        }
      });
    }

    agreement.run([&] {
      if (wait_at_end) {
        gpu_stream_synchronize(stream_);
      } else if (!use_gpu_direct_ && sticks_elems > 0) {
        h2d_recv_event.synchronize();
      }
    });
    agreement.finish();
    copies.dismiss();
#else
    (void)input;
    (void)multiplier;
    (void)output;
    (void)grid;
    (void)scaled;
    (void)device_input;
    (void)device_output;
    (void)host_multiplier;
    (void)agreement;
#endif
  }

  // Declared first so owned_stream_ is destroyed LAST (after the FFT, all GPU buffers, and
  // pool_user_, which synchronizes and retires events recorded on owned_stream_).
  int device_id_ = 0;
  GpuStreamHandle owned_stream_;
  GpuPoolUser pool_user_;  // keeps the default device memory pool cached while the plan exists
  GpuStream stream_ = nullptr;
  bool sync_on_return_ = true;
  bool use_gpu_direct_ = false;

  std::shared_ptr<Allocator> allocator_;
  std::unique_ptr<GpuFft<T, R2C>> fft_;  // null if there are no sticks

#ifdef SPFFT_MPI
  // MPI exchange metadata.
  MpiDatatypeHandle mpi_complex_type_;
  std::vector<int> freq_counts_;
  std::vector<int> freq_displs_;
  std::vector<int> space_counts_;
  std::vector<int> space_displs_;
  std::vector<int> freq_counts_noself_;
  std::vector<int> space_counts_noself_;
  std::size_t self_count_ = 0;
  std::size_t self_freq_displ_ = 0;
  std::size_t self_space_displ_ = 0;
#endif
};

}  // namespace spfft::detail
