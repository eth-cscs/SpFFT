// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// GPU plan: validates the arguments, stages host data, allocates the transient buffers and runs the
// MPI exchange of distributed plans. The FFT stages are computed by a GpuFftBackend (see
// gpu/backend.hpp), selected at plan creation.

#include <spfft/config.h>

#include <spfft/allocator.hpp>
#include <spfft/communicator.hpp>
#include <spfft/exceptions.hpp>
#include <spfft/gpu.hpp>
#include <spfft/options.hpp>
#include <spfft/types.hpp>

#include "spfft/access.hpp"
#include "spfft/allocator_util.hpp"
#include "spfft/communicator_impl.hpp"
#include "spfft/gpu/backend.hpp"
#include "spfft/gpu/buffer.hpp"
#include "spfft/gpu/memory.hpp"
#include "spfft/gpu/runtime.hpp"
#include "spfft/layout.hpp"
#include "spfft/options_impl.hpp"

#ifdef SPFFT_MPI
#include "spfft/mpi_util.hpp"
#endif

#include <algorithm>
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
          std::span<const IntType> indices, ExponentSign sign, const Options& opts)
      : GpuPlan(PlanSetup::make_local(R2C, sign, batch_size, dim_x, dim_y, dim_z, indices), opts) {}

  // Distributed (MPI) constructor.
  GpuPlan(const Communicator& comm, IntType batch_size, IntType dim_x, IntType dim_y, IntType dim_z,
          IntType dim_z_local, std::span<const IntType> indices, ExponentSign sign,
          const Options& opts)
      : GpuPlan(PlanSetup::make_distributed(R2C, sign, comm, batch_size, dim_x, dim_y, dim_z,
                                            dim_z_local, indices),
                opts) {}

  void dense_to_sparse(const Space* input, Complex* output, ScalingType scaling) {
    // Local work that can fail runs through the agreement, so that a failure on one rank is
    // reported on all ranks before the next collective call (see RankAgreement).
    RankAgreement agreement = transform_agreement("Distributed dense_to_sparse");
    agreement.expect_equal(static_cast<int>(scaling),
                           "SpFFT: ScalingType differs between MPI ranks");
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
      dense_to_sparse_local(input, output, scaled, input_on_device, output_on_device);
    } else {
      dense_to_sparse_mpi(input, output, scaled, input_on_device, output_on_device, agreement);
    }
  }

  void sparse_to_dense(const Complex* input, Space* output, ScalingType scaling) {
    // Local work that can fail runs through the agreement, so that a failure on one rank is
    // reported on all ranks before the next collective call (see RankAgreement).
    RankAgreement agreement = transform_agreement("Distributed sparse_to_dense");
    agreement.expect_equal(static_cast<int>(scaling),
                           "SpFFT: ScalingType differs between MPI ranks");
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
      sparse_to_dense_local(input, output, scaled, input_on_device, output_on_device);
    } else {
      sparse_to_dense_mpi(input, output, scaled, input_on_device, output_on_device, agreement);
    }
  }

  [[nodiscard]] ProcessingUnit processing_unit() const noexcept { return ProcessingUnit::GPU; }
  [[nodiscard]] IntType num_threads() const noexcept { return 1; }
  [[nodiscard]] IntType device_id() const noexcept { return static_cast<IntType>(device_id_); }
  [[nodiscard]] void* stream() const noexcept { return static_cast<void*>(stream_); }
  [[nodiscard]] gpu::FftBackend fft_backend() const noexcept { return fft_backend_; }

private:
  static void check_scaling(ScalingType scaling) {
    if (scaling != ScalingType::None && scaling != ScalingType::Full) {
      throw InputError("SpFFT: Invalid scaling type");
    }
  }

  GpuPlan(PlanSetup setup, const Options& opts)
      : PlanLayout(std::move(setup.layout)),
        allocator_(opts.allocator() ? opts.allocator() : default_allocator()) {
    // The steps below are rank-local: fail on all ranks if any rank fails.
    RankAgreement agreement = creation_agreement();
    agreement.run([&] {
      check_buffer_bytes(sizeof(Space), sizeof(Complex));
      init(setup, opts);
    });
    agreement.agree();
  }

  void init(const PlanSetup& setup, const Options& opts) {
    fft_backend_ =
        resolve_fft_backend(static_cast<gpu::FftBackend>(Access::impl(opts).gpu.fft_backend));
    init_gpu_context(opts);
    if (num_global_sticks_ == 0) {
      return;
    }
    GpuDeviceGuard guard(device_id_);
    const GpuContext ctx{device_id_, stream_, allocator_};
    if (is_distributed_exchange_) {
#ifdef SPFFT_MPI
      init_exchange(setup.ranks);
      const GpuExchangeLayout exchange{setup.ranks, freq_displs_, space_displs_};
      backend_ = make_gpu_fft_backend<T, R2C>(fft_backend_, ctx, *this, setup.local, &exchange);
#endif
    } else {
      backend_ = make_gpu_fft_backend<T, R2C>(fft_backend_, ctx, *this, setup.local, nullptr);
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
    const std::size_t align = backend_->dense_alignment();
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
    // Keeps the default allocator's pools of the device cached while the plan exists.
    if (allocator_ == default_allocator() && num_global_sticks_ > 0) {
      pool_user_ = GpuPoolUser(device_id_);
    }

    if (opt_impl.gpu.stream.has_value()) {
      stream_ = static_cast<GpuStream>(*opt_impl.gpu.stream);
      sync_on_return_ = false;
    } else {
      owned_stream_ = GpuStreamHandle(device_id_);
      stream_ = owned_stream_.get();
      sync_on_return_ = true;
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

  void sparse_to_dense_local(const Complex* input, Space* output, bool scaled, bool input_on_device,
                             bool output_on_device) {
    // Everything is allocated before the first copy, and the guard (destroyed before the buffers)
    // waits for the copies of the caller's buffers when an exception leaves.
    GpuBuffer<Complex> d_sparse_in;
    const Complex* sparse_dev = input;
    if (!input_on_device) {
      d_sparse_in = alloc_gpu<Complex>(sparse_buffer_size_);
      sparse_dev = d_sparse_in.data();
    }
    GpuBuffer<Complex> work = alloc_gpu<Complex>(backend_->sparse_to_dense_work_size());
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
      backend_->sparse_to_dense(batch_in, target, work.data(), scaled);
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

  void dense_to_sparse_local(const Space* input, Complex* output, bool scaled, bool input_on_device,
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
    GpuBuffer<Complex> work = alloc_gpu<Complex>(backend_->dense_to_sparse_work_size());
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
      backend_->dense_to_sparse(space_dev, batch_out, work.data(), scaled);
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

  // Local GPU work runs through agreement, which is agreed on before each MPI exchange (see
  // RankAgreement).
  void sparse_to_dense_mpi(const Complex* input, Space* output, bool scaled, bool input_on_device,
                           bool output_on_device, RankAgreement& agreement) {
#ifdef SPFFT_MPI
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
    GpuBuffer<Complex> array1;
    GpuBuffer<Complex> array2;
    GpuBuffer<Complex> h_freq_buf;
    GpuBuffer<Complex> h_space_buf;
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

      // Two reusable transient GPU workspace buffers:
      // array1 holds: z work -> space_buf
      // array2 holds: freq_buf -> xy work
      array1 = alloc_gpu<Complex>(std::max(
          space_exch_elems, has_sticks ? backend_->backward_z_work_size() : std::size_t{0}));
      array2 = alloc_gpu<Complex>(
          std::max(sticks_elems, has_planes ? backend_->backward_xy_work_size() : std::size_t{0}));

      if (!use_gpu_direct_) {
        h_freq_buf = alloc_pinned<Complex>(sticks_elems);
        h_space_buf = alloc_pinned<Complex>(space_exch_elems);
        if (space_exch_elems > 0 && !sync_on_return_ && output_on_device) {
          h2d_recv_event = GpuEventHandle(device_id_);
        }
      }

      // Stage the sparse input if on the host, once everything is allocated.
      if (!d_sparse_in.empty()) {
        gpu_memcpy_async(d_sparse_in.data(), input, d_sparse_in.bytes(), kMemcpyDefault, stream_);
      }
    });

    for (IntType b = 0; b < batch_size_; ++b) {
      // 1. z FFT of the local sticks into freq_buf (array2), and make the send buffer ready for
      // the exchange.
      agreement.run([&] {
        if (has_sticks) {
          const Complex* batch_in = sparse_dev + static_cast<std::size_t>(b) *
                                                     static_cast<std::size_t>(num_local_elements_);
          backend_->backward_z(batch_in, array2.data(), array1.data(), scaled);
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

      // 2. MPI all-to-all exchange: array2 (freq_buf) -> array1 (space_buf).
      // Distinct dummies for empty buffers: MPI rejects aliased send and receive buffers.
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

      agreement.run([&] {
        if (!use_gpu_direct_ && space_exch_elems > 0) {
          gpu_memcpy_async(array1.data(), h_space_buf.data(), space_exch_elems * sizeof(Complex),
                           kMemcpyH2D, stream_);
          if (!sync_on_return_ && output_on_device && b == batch_size_ - 1) {
            h2d_recv_event.record(stream_);
          }
        }

        // 3. xy FFT of the local planes from space_buf (array1), with array2 as work.
        if (has_planes) {
          Space* batch_out = output + static_cast<std::size_t>(b) * local_grid_size_;
          Space* target = output_on_device ? batch_out : d_out.data();
          backend_->backward_xy(array1.data(), target, array2.data());
          if (!output_on_device) {
            gpu_memcpy_async(batch_out, target, local_grid_size_ * sizeof(Space), kMemcpyDefault,
                             stream_);
          }
        }
      });
    }

    agreement.run([&] {
      if (sync_on_return_ || !output_on_device) {
        gpu_stream_synchronize(stream_);
      } else if (!use_gpu_direct_ && space_exch_elems > 0) {
        // Ensure the final H2D transfer from pinned h_space_buf finished before releasing it.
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

  // Local GPU work runs through agreement, which is agreed on before each MPI exchange (see
  // RankAgreement).
  void dense_to_sparse_mpi(const Space* input, Complex* output, bool scaled, bool input_on_device,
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
    GpuBuffer<Complex> array1;
    GpuBuffer<Complex> array2;
    GpuBuffer<Complex> h_freq_buf;
    GpuBuffer<Complex> h_space_buf;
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

      // array1 holds: space_buf -> z work
      // array2 holds: xy work -> freq_buf
      array1 = alloc_gpu<Complex>(std::max(
          space_exch_elems, has_sticks ? backend_->forward_z_work_size() : std::size_t{0}));
      array2 = alloc_gpu<Complex>(
          std::max(sticks_elems, has_planes ? backend_->forward_xy_work_size() : std::size_t{0}));

      if (!use_gpu_direct_) {
        h_freq_buf = alloc_pinned<Complex>(sticks_elems);
        h_space_buf = alloc_pinned<Complex>(space_exch_elems);
        // Only needed when the stream is not synchronized at the end anyway.
        if (sticks_elems > 0 && !sync_on_return_ && output_on_device && input_on_device) {
          h2d_recv_event = GpuEventHandle(device_id_);
        }
      }
    });

    for (IntType b = 0; b < batch_size_; ++b) {
      // 1. xy FFT of the local planes into space_buf (array1), with array2 as work, and make the
      // send buffer ready for the exchange.
      agreement.run([&] {
        if (has_planes) {
          const Space* batch_in = input + static_cast<std::size_t>(b) * local_grid_size_;
          const Space* space_dev = batch_in;
          if (!input_on_device) {
            gpu_memcpy_async(d_space_in.data(), batch_in, d_space_in.bytes(), kMemcpyDefault,
                             stream_);
            space_dev = d_space_in.data();
          }
          backend_->forward_xy(space_dev, array1.data(), array2.data());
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

      // 2. MPI all-to-all exchange: array1 (space_buf) -> array2 (freq_buf).
      // Distinct dummies for empty buffers: MPI rejects aliased send and receive buffers.
      Complex dummy_send{};
      Complex dummy_recv{};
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

      agreement.run([&] {
        if (!use_gpu_direct_ && sticks_elems > 0) {
          gpu_memcpy_async(array2.data(), h_freq_buf.data(), sticks_elems * sizeof(Complex),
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
          backend_->forward_z(array2.data(), batch_out, array1.data(), scaled);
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

  // Declared first so owned_stream_ is destroyed LAST (after the backend and all GPU buffers).
  int device_id_ = 0;
  GpuPoolUser pool_user_;  // keeps the default device memory pool cached while the plan exists
  GpuStreamHandle owned_stream_;
  GpuStream stream_ = nullptr;
  bool sync_on_return_ = true;
  bool use_gpu_direct_ = false;

  std::shared_ptr<Allocator> allocator_;
  gpu::FftBackend fft_backend_ = gpu::FftBackend::Auto;  // resolved, never Auto
  std::unique_ptr<GpuFftBackend<T, R2C>> backend_;       // null if there are no sticks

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
