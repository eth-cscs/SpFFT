// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/config.h>
#include <spfft/allocator.hpp>
#include <spfft/communicator.hpp>
#include <spfft/exceptions.hpp>
#include <spfft/options.hpp>
#include <spfft/types.hpp>

#include "spfft/access.hpp"
#include "spfft/allocator_util.hpp"
#include "spfft/communicator_impl.hpp"
#include "spfft/host/fftw_plan.hpp"
#include "spfft/host/simd_fft.hpp"
#include "spfft/indices.hpp"
#include "spfft/layout.hpp"

#ifdef SPFFT_MPI
#include "spfft/mpi_util.hpp"
#endif

#ifdef SPFFT_OMP
#include <omp.h>
#endif

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

#include <algorithm>
#include <cassert>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace spfft::detail {

[[nodiscard]] inline IntType current_thread_id() noexcept {
#ifdef SPFFT_OMP
  return static_cast<IntType>(omp_get_thread_num());
#else
  return 0;
#endif
}

[[nodiscard]] inline IntType resolve_num_threads(const Options& opts) noexcept {
#ifdef SPFFT_OMP
  if (auto req = opts.num_threads(); req.has_value()) {
    return *req;
  }
  return std::max<IntType>(1, static_cast<IntType>(omp_get_max_threads()));
#else
  (void)opts;
  return 1;
#endif
}

template <SupportedFloat T, bool R2C>
class PlanesPlan : public PlanLayout {
public:
  using Complex = std::complex<T>;
  using Space = std::conditional_t<R2C, T, Complex>;

  // Local (non-MPI) constructor.
  PlanesPlan(IntType batch_size, IntType dim_x, IntType dim_y, IntType dim_z,
             std::span<const IntType> indices, const Options& opts)
      : PlanesPlan(PlanSetup::make_local(R2C, batch_size, dim_x, dim_y, dim_z, indices), opts) {}

  // Distributed (MPI) constructor.
  PlanesPlan(const Communicator& comm, IntType batch_size, IntType dim_x, IntType dim_y,
             IntType dim_z, IntType dim_z_local, std::span<const IntType> indices,
             const Options& opts)
      : PlanesPlan(PlanSetup::make_distributed(R2C, comm, batch_size, dim_x, dim_y, dim_z,
                                               dim_z_local, indices),
                   opts) {}

  void forward(const Space* input, Complex* output, ScalingType scaling) {
    // Everything that can fail locally happens before the first collective call, and all ranks
    // agree on its outcome there.
    RankAgreement agreement = transform_agreement(TransformDirection::Forward, scaling);
    Workspace ws;
    agreement.run([&] {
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
        ws = make_workspace();
        // Prepare any FFTW fallback plans for actual pointer alignments before entering parallel
        // regions.
        prepare_forward_plans(input, ws.blocks, ws.works, dense_buffer_size_ / plane_size_);
      }
    });
    agreement.agree();

    if (num_global_sticks_ == 0) {
      return;
    }

    const bool apply_scaling = (scaling == ScalingType::Full);
    if (!is_distributed_exchange_) {
      forward_local(input, output, apply_scaling, ws);
    } else {
      forward_mpi(input, output, apply_scaling, ws);
    }
  }

  void backward(const Complex* input, Space* output, ScalingType scaling) {
    // Everything that can fail locally happens before the first collective call, and all ranks
    // agree on its outcome there.
    RankAgreement agreement = transform_agreement(TransformDirection::Backward, scaling);
    Workspace ws;
    agreement.run([&] {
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
        ws = make_workspace();
        // Prepare any FFTW fallback plans for actual pointer alignments before entering parallel
        // regions.
        prepare_backward_plans(output, ws.blocks, ws.works, dense_buffer_size_ / plane_size_);
      }
    });
    agreement.agree();

    if (num_global_sticks_ == 0) {
      if (dense_buffer_size_ > 0) {
        std::fill_n(output, dense_buffer_size_, Space{0});
      }
      return;
    }

    const bool apply_scaling = (scaling == ScalingType::Full);
    if (!is_distributed_exchange_) {
      backward_local(input, output, apply_scaling, ws);
    } else {
      backward_mpi(input, output, apply_scaling, ws);
    }
  }

  void backward_multiply_forward(const Complex* input, const T* multiplier, Complex* output,
                                 ScalingType scaling) {
    auto agreement = transform_agreement(TransformDirection::BackwardMultiplyForward, scaling);
    Workspace ws;
    ScopedBuffer<Space> planes;
    const auto workers = std::min(num_threads_, dim_z_local_);
    agreement.run([&] {
      check_scaling(scaling);
      check_product_buffers(input, multiplier, output);
      if (num_global_sticks_) {
        ws = make_workspace();
        if (!use_simd_x_ && workers > 0) {
          planes = ScopedBuffer<Space>(allocator_, plane_size_ * static_cast<std::size_t>(workers));
        }
        prepare_backward_plans(planes.data(), ws.blocks, ws.works,
                               static_cast<std::size_t>(workers));
        prepare_forward_plans(planes.data(), ws.blocks, ws.works,
                              static_cast<std::size_t>(workers));
      }
    });
    agreement.agree();
    if (!num_global_sticks_) {
      return;
    }

    const bool apply_scaling = (scaling == ScalingType::Full);
    if (!is_distributed_exchange_) {
      backward_multiply_forward_local(input, multiplier, output, apply_scaling, ws, planes.data());
    } else {
      backward_multiply_forward_mpi(input, multiplier, output, apply_scaling, ws, planes.data(),
                                    workers);
    }
  }

  [[nodiscard]] ProcessingUnit processing_unit() const noexcept { return ProcessingUnit::Host; }
  [[nodiscard]] IntType num_threads() const noexcept { return num_threads_; }

private:
#if defined(__SSE2__)
  static constexpr bool kHaveStreamingStores = true;
#else
  static constexpr bool kHaveStreamingStores = false;
#endif
  // Smallest sticks_t / dense / sparse buffers written with streaming stores.
  static constexpr std::size_t kStreamSticksMinBytes = std::size_t{16} << 20;
  static constexpr std::size_t kStreamDenseMinBytes = std::size_t{64} << 20;
  // Smallest work plane for prefetching strided y-FFT inputs from L3.
  static constexpr std::size_t kPrefetchWorkMinBytes = std::size_t{512} << 10;
  // Smallest plane of a C2C forward x-FFT read in row chunks (FFTW fallback), and the chunk size.
  static constexpr std::size_t kChunkXMinPlaneBytes = std::size_t{512} << 10;
  static constexpr std::size_t kChunkXBytes = std::size_t{32} << 10;

  PlanesPlan(PlanSetup setup, const Options& opts)
      : PlanLayout(std::move(setup.layout)),
        num_threads_(resolve_num_threads(opts)),
        allocator_(opts.allocator() ? opts.allocator() : default_host_allocator()),
        scale_(static_cast<T>(scale_factor())),
        rank_stick_counts_(std::move(setup.ranks.stick_counts)) {
    // The steps below are rank-local: fail on all ranks if any rank fails.
    RankAgreement agreement = creation_agreement();
    agreement.run([&] {
      check_buffer_bytes(sizeof(Space), sizeof(Complex));
      init_simd_selection();
      compute_work_sizes();
      init_local_z_layout(setup.local);
      if (is_distributed_exchange_) {
#ifdef SPFFT_MPI
        init_xy_layout_mpi(setup.ranks.sorted_sticks, setup.ranks.sticks_by_rank,
                           setup.ranks.stick_displs, setup.ranks.z_per_rank, setup.ranks.z_offsets);
#endif
      } else {
        init_xy_layout_local(setup.local.sticks_row_major);
      }
      init_fft_plans();
      compute_workspace_layout();
    });
    agreement.agree();
  }

  void init_simd_selection() noexcept {
#if SPFFT_HOST_SIMD_FFT
    use_simd_z_ = SimdFftPlan<T>::can_handle(dim_z_);
    use_simd_y_ = SimdFftPlan<T>::can_handle(dim_y_);
    if constexpr (R2C) {
      use_simd_x_ = SimdRealFftPlan<T>::can_handle(dim_x_);
    } else {
      use_simd_x_ = SimdFftPlan<T>::can_handle(dim_x_);
    }
#endif
  }

  // Transient workspace of a transform, consolidated into a single allocation from the configured
  // Allocator to minimize allocator overhead and avoid glibc mmap fragmentation.
  struct Workspace {
    ScopedBuffer<std::byte> storage;
    Complex* sticks_t = nullptr;   // [dim_z][ld_sticks]
    Complex* space_buf = nullptr;  // distributed exchange buffer
    Complex* blocks = nullptr;     // per-thread z-stick blocks (FFTW fallback)
    Complex* works = nullptr;      // per-thread xy work planes
    Space* x_rows = nullptr;       // per-thread row chunks of forward x-FFT (FFTW fallback)
    Complex* simd_buf = nullptr;   // per-thread L1-resident SIMD FFT scratch
  };

  [[nodiscard]] Workspace make_workspace() const {
    Workspace ws;
    if (ws_total_bytes_ == 0) {
      return ws;
    }
    ws.storage = ScopedBuffer<std::byte>(allocator_, ws_total_bytes_, kHostAlignment);
    std::byte* base = ws.storage.data();
    if (ws_sticks_bytes_ > 0) {
      ws.sticks_t = reinterpret_cast<Complex*>(base + ws_sticks_off_);
    }
    if (ws_space_bytes_ > 0) {
      ws.space_buf = reinterpret_cast<Complex*>(base + ws_space_off_);
    }
    if (ws_blocks_bytes_ > 0) {
      ws.blocks = reinterpret_cast<Complex*>(base + ws_blocks_off_);
    }
    if (ws_works_bytes_ > 0) {
      ws.works = reinterpret_cast<Complex*>(base + ws_works_off_);
    }
    if (ws_x_rows_bytes_ > 0) {
      ws.x_rows = reinterpret_cast<Space*>(base + ws_x_rows_off_);
    }
    if (ws_simd_bytes_ > 0) {
      ws.simd_buf = reinterpret_cast<Complex*>(base + ws_simd_off_);
    }
    return ws;
  }

  void compute_workspace_layout() {
    constexpr const char* kOverflow = "SpFFT: Workspace size overflow";
    auto add_part = [&](std::size_t bytes, std::size_t& out_off, std::size_t& out_bytes) {
      out_bytes = bytes;
      if (bytes == 0) {
        out_off = 0;
        return;
      }
      const std::size_t part_align = (bytes >= 4096) ? std::size_t{4096} : kHostAlignment;
      ws_total_bytes_ = align_up(ws_total_bytes_, part_align);
      out_off = ws_total_bytes_;
      ws_total_bytes_ = checked_add(ws_total_bytes_, bytes, kOverflow);
    };
    ws_total_bytes_ = 0;
    add_part(num_local_sticks_ > 0
                 ? checked_mul(checked_mul(static_cast<std::size_t>(dim_z_),
                                           static_cast<std::size_t>(ld_sticks_), kOverflow),
                               sizeof(Complex), kOverflow)
                 : 0,
             ws_sticks_off_, ws_sticks_bytes_);
    add_part((is_distributed_exchange_ && dim_z_local_ > 0)
                 ? checked_mul(checked_mul(static_cast<std::size_t>(dim_z_local_),
                                           static_cast<std::size_t>(num_global_sticks_), kOverflow),
                               sizeof(Complex), kOverflow)
                 : 0,
             ws_space_off_, ws_space_bytes_);
    add_part((num_local_sticks_ > 0 && !use_simd_z_)
                 ? checked_mul(checked_mul(static_cast<std::size_t>(num_threads_), block_stride_,
                                           kOverflow),
                               sizeof(Complex), kOverflow)
                 : 0,
             ws_blocks_off_, ws_blocks_bytes_);
    add_part(dim_z_local_ > 0 ? checked_mul(checked_mul(static_cast<std::size_t>(num_threads_),
                                                        work_stride_, kOverflow),
                                            sizeof(Complex), kOverflow)
                              : 0,
             ws_works_off_, ws_works_bytes_);
    add_part((dim_z_local_ > 0 && !use_simd_x_ && x_chunk_rows_ > 0)
                 ? checked_mul(checked_mul(static_cast<std::size_t>(num_threads_), x_rows_stride_,
                                           kOverflow),
                               sizeof(Space), kOverflow)
                 : 0,
             ws_x_rows_off_, ws_x_rows_bytes_);
    add_part(simd_thread_stride_ > 0
                 ? checked_mul(checked_mul(static_cast<std::size_t>(num_threads_),
                                           simd_thread_stride_, kOverflow),
                               sizeof(Complex), kOverflow)
                 : 0,
             ws_simd_off_, ws_simd_bytes_);
  }

  static void check_scaling(ScalingType scaling) {
    if (scaling != ScalingType::None && scaling != ScalingType::Full) {
      throw InputError("SpFFT: Invalid scaling type");
    }
  }

  struct Segment {
    std::size_t pos;
    IntType stick;  // >= 0: starting stick index; < 0: zero gap
    IntType len;
  };

  // Run of consecutive elements within a single local stick whose sparse indices and z indices
  // both increment by 1.
  struct StickRun {
    IntType val_start;
    IntType z_start;
    IntType len;
  };

  void compute_work_sizes() {
    // Pad work-plane rows to an odd number of cache lines, so that the rows read by the strided
    // y-FFTs map to distinct cache sets. A fixed pad can produce a row of a power of two bytes,
    // which slows the y-FFTs down by ~1.5x.
    constexpr IntType kLine = static_cast<IntType>(kHostAlignment / sizeof(Complex));
    if (dim_x_freq_ > std::numeric_limits<IntType>::max() - 2 * kLine) {
      throw InputError("SpFFT: dim_x too large for padded work plane");
    }
    IntType lines = (dim_x_freq_ + kLine - 1) / kLine;
    lines += 1 - lines % 2;
    ld_work_ = lines * kLine;

    constexpr const char* kOverflow = "SpFFT: Work plane size overflow";
    const std::size_t work_elems = checked_mul(static_cast<std::size_t>(dim_y_),
                                               static_cast<std::size_t>(ld_work_), kOverflow);
    constexpr std::size_t kElemsPerLine = kHostAlignment / sizeof(Complex);
    // Align each thread's work plane to a 4 KiB page boundary when large to avoid false sharing
    // and preserve NUMA first-touch isolation.
    const std::size_t work_align_elems =
        (checked_mul(work_elems, sizeof(Complex), kOverflow) >= 4096) ? (4096 / sizeof(Complex))
                                                                      : kElemsPerLine;
    work_stride_ =
        checked_mul(checked_add(work_elems, work_align_elems - 1, kOverflow) / work_align_elems,
                    work_align_elems, kOverflow);
    // The work planes of all threads, in bytes (see make_workspace).
    std::ignore =
        checked_mul(checked_mul(static_cast<std::size_t>(num_threads_), work_stride_, kOverflow),
                    sizeof(Complex), kOverflow);
    // The exchange buffer of distributed plans, in bytes (see make_workspace).
    std::ignore = checked_mul(checked_mul(static_cast<std::size_t>(dim_z_local_),
                                          static_cast<std::size_t>(num_global_sticks_),
                                          "SpFFT: Exchange buffer size overflow"),
                              sizeof(Complex), "SpFFT: Exchange buffer size overflow");

    prefetch_work_ = (work_elems * sizeof(Complex) >= kPrefetchWorkMinBytes);
    stream_dense_ =
        kHaveStreamingStores && (dense_buffer_size_ * sizeof(Space) >= kStreamDenseMinBytes);

#if SPFFT_HOST_SIMD_FFT
    if (use_simd_z_ || use_simd_y_ || use_simd_x_) {
      constexpr std::size_t kV = static_cast<std::size_t>(ComplexVec<T>::kLanes);
      std::size_t max_len = 0;
      if (use_simd_z_) max_len = std::max(max_len, static_cast<std::size_t>(dim_z_));
      if (use_simd_y_) max_len = std::max(max_len, static_cast<std::size_t>(dim_y_));
      if (use_simd_x_) {
        max_len = std::max(max_len, static_cast<std::size_t>(R2C ? (dim_x_ / 2 + 1) : dim_x_));
      }
      const std::size_t one_buf = checked_mul(max_len, kV, kOverflow);
      simd_buf_stride_ =
          checked_add(one_buf, kElemsPerLine - 1, kOverflow) / kElemsPerLine * kElemsPerLine;
      // Three buffers per thread (buf0, buf1, buf2/staging).
      const std::size_t per_thread = checked_mul(std::size_t{3}, simd_buf_stride_, kOverflow);
      const std::size_t simd_align = (checked_mul(per_thread, sizeof(Complex), kOverflow) >= 4096)
                                         ? (4096 / sizeof(Complex))
                                         : kElemsPerLine;
      simd_thread_stride_ = checked_mul(
          checked_add(per_thread, simd_align - 1, kOverflow) / simd_align, simd_align, kOverflow);
      std::ignore = checked_mul(
          checked_mul(static_cast<std::size_t>(num_threads_), simd_thread_stride_, kOverflow),
          sizeof(Complex), kOverflow);
    }
#endif
  }

  void init_local_z_layout(const LocalStickData& local) {
    // Local plans pad the rows of sticks_t to whole cache lines, so that each block covers whole
    // lines of a row and no two threads write the same line. Distributed plans exchange unpadded
    // rows.
    constexpr IntType kMinBlock = static_cast<IntType>(kHostAlignment / sizeof(Complex));
    static_assert(kMinBlock >= 2 && kMinBlock % 2 == 0);
    ld_sticks_ = num_local_sticks_;
    if (!is_distributed_exchange_) {
      if (num_local_sticks_ > std::numeric_limits<IntType>::max() - kMinBlock) {
        throw InputError("SpFFT: Too many sticks for padded stick buffer");
      }
      ld_sticks_ = (num_local_sticks_ + kMinBlock - 1) / kMinBlock * kMinBlock;
    }

    constexpr const char* kOverflow = "SpFFT: Stick block size overflow";
    const std::size_t sticks_bytes =
        checked_mul(checked_mul(static_cast<std::size_t>(dim_z_),
                                static_cast<std::size_t>(ld_sticks_), kOverflow),
                    sizeof(Complex), kOverflow);
    // Write sticks_t with streaming stores when it exceeds the caches anyway: this saves reading
    // the lines before writing them, which for lines last held by another core's cache also costs
    // a cross-core transfer. Smaller sticks_t are better kept in cache. Streaming stores of whole
    // cache lines need the padded rows of local plans.
    stream_sticks_ =
        kHaveStreamingStores && !is_distributed_exchange_ && sticks_bytes >= kStreamSticksMinBytes;

    // Choose block size of ~128 KiB (L2-resident), a multiple of a cache line of sticks, and small
    // enough for thread load balance. For SIMD Z-FFTs, a single cache line of sticks runs directly
    // in L1d without needing an L2 staging block.
    if (use_simd_z_) {
      block_size_ = std::min(kMinBlock, std::max<IntType>(1, num_local_sticks_));
    } else {
      const std::size_t bytes_per_stick = static_cast<std::size_t>(dim_z_) * sizeof(Complex);
      IntType bs =
          static_cast<IntType>(std::size_t{128 * 1024} / bytes_per_stick / kMinBlock * kMinBlock);
      bs = std::max<IntType>(kMinBlock, bs);
      if (num_threads_ > 1 && num_local_sticks_ > 0) {
        const auto target =
            static_cast<IntType>(std::int64_t{num_local_sticks_} /
                                 (std::int64_t{4} * num_threads_) / kMinBlock * kMinBlock);
        bs = std::max<IntType>(kMinBlock, std::min(bs, target));
      }
      bs = std::min(bs, std::max<IntType>(1, num_local_sticks_));
      const IntType max_bs = std::numeric_limits<IntType>::max() / dim_z_;
      bs = std::min(bs, std::max<IntType>(1, max_bs));
      block_size_ = bs;
    }

    if (!use_simd_z_) {
      const std::size_t block_elems = checked_mul(static_cast<std::size_t>(block_size_),
                                                  static_cast<std::size_t>(dim_z_), kOverflow);
      constexpr std::size_t kElemsPerLine = kHostAlignment / sizeof(Complex);
      block_stride_ =
          checked_add(block_elems, kElemsPerLine - 1, kOverflow) / kElemsPerLine * kElemsPerLine;
      std::ignore =
          checked_mul(checked_mul(static_cast<std::size_t>(num_threads_), block_stride_, kOverflow),
                      sizeof(Complex), kOverflow);
    }

    // Try run-length encoding of each stick's entries: contiguous runs where both sparse value
    // index and storage z index increment by 1 (standard for SIRIUS and grid-ordered inputs).
    // This reduces index memory traffic by >100x on large density grids.
    if (num_local_elements_ > 0) {
      std::vector<IntType> run_offset(static_cast<std::size_t>(num_local_sticks_) + 1, 0);
      std::vector<StickRun> runs;
      runs.reserve(static_cast<std::size_t>(num_local_sticks_) * 2);
      for (IntType k = 0; k < num_local_sticks_; ++k) {
        const IntType begin = local.entry_offset[static_cast<std::size_t>(k)];
        const IntType end = local.entry_offset[static_cast<std::size_t>(k) + 1];
        IntType e = begin;
        while (e < end) {
          const IntType v0 = local.entry_value[static_cast<std::size_t>(e)];
          const IntType z0 = local.entry_z[static_cast<std::size_t>(e)];
          IntType len = 1;
          while (e + len < end &&
                 local.entry_value[static_cast<std::size_t>(e + len)] == v0 + len &&
                 local.entry_z[static_cast<std::size_t>(e + len)] == z0 + len) {
            ++len;
          }
          runs.push_back({v0, z0, len});
          e += len;
        }
        run_offset[static_cast<std::size_t>(k) + 1] = static_cast<IntType>(runs.size());
      }
      if (runs.size() * 3 <= static_cast<std::size_t>(num_local_elements_)) {
        use_stick_runs_ = true;
        stick_run_offset_ = std::move(run_offset);
        stick_runs_ = std::move(runs);
      }
    }

    stream_sparse_out_ = kHaveStreamingStores && use_stick_runs_ &&
                         (sparse_buffer_size_ * sizeof(Complex) >= kStreamSticksMinBytes);

    if (!use_stick_runs_) {
      entry_offset_ = local.entry_offset;
      entry_value_ = local.entry_value;
      if (use_simd_z_) {
        entry_z_ = local.entry_z;
      } else {
        entry_local_.resize(static_cast<std::size_t>(num_local_elements_));
        for (IntType k = 0; k < num_local_sticks_; ++k) {
          const IntType local_stick_offset = (k % block_size_) * dim_z_;
          const IntType begin = entry_offset_[static_cast<std::size_t>(k)];
          const IntType end = entry_offset_[static_cast<std::size_t>(k) + 1];
          for (IntType e = begin; e < end; ++e) {
            entry_local_[static_cast<std::size_t>(e)] =
                local_stick_offset + local.entry_z[static_cast<std::size_t>(e)];
          }
        }
      }
    }

    if constexpr (R2C) {
      // Omitted halves of the self-conjugate sticks: z missing, -z given (as symmetrize_stick of
      // the GPU backends). The self-conjugate z (0 and dim_z / 2) are never completed.
      std::vector<char> present(self_conjugate_local_k_.empty() ? 0
                                                                : static_cast<std::size_t>(dim_z_));
      for (IntType k : self_conjugate_local_k_) {
        std::fill(present.begin(), present.end(), 0);
        for (IntType e = local.entry_offset[static_cast<std::size_t>(k)];
             e < local.entry_offset[static_cast<std::size_t>(k) + 1]; ++e) {
          present[static_cast<std::size_t>(local.entry_z[static_cast<std::size_t>(e)])] = 1;
        }
        for (IntType z = 1; z < dim_z_ - dim_z_ / 2; ++z) {  // ceil(dim_z / 2) without overflow
          const bool pos = present[static_cast<std::size_t>(z)] != 0;
          const bool neg = present[static_cast<std::size_t>(dim_z_ - z)] != 0;
          if (pos != neg) {
            stick_conj_copies_.push_back(pos ? StickConjCopy{k, dim_z_ - z, z}
                                             : StickConjCopy{k, z, dim_z_ - z});
          }
        }
      }
      std::stable_sort(stick_conj_copies_.begin(), stick_conj_copies_.end(),
                       [](const StickConjCopy& a, const StickConjCopy& b) { return a.k < b.k; });
    }
  }

  void init_x_runs_and_segments(const std::vector<std::int64_t>& all_global_sticks,
                                bool keep_stick_segments) {
    if (all_global_sticks.empty()) {
      needs_work_zero_ = true;
      return;
    }

    // Extract sorted unique x columns that contain at least one global stick.
    std::vector<IntType> xs;
    xs.reserve(all_global_sticks.size());
    for (std::int64_t xy : all_global_sticks) {
      xs.push_back(static_cast<IntType>(xy % dim_x_freq_));
    }
    std::sort(xs.begin(), xs.end());
    xs.erase(std::unique(xs.begin(), xs.end()), xs.end());

    for (IntType x : xs) {
      if (!x_runs_.empty() && x_runs_.back().first + x_runs_.back().second == x) {
        ++x_runs_.back().second;
      } else {
        x_runs_.emplace_back(x, 1);
      }
    }
    {
      IntType cur = 0;
      for (const auto& [x0, xlen] : x_runs_) {
        if (x0 > cur) {
          x_gaps_.emplace_back(cur, x0 - cur);
        }
        cur = x0 + xlen;
      }
      if (cur < dim_x_freq_) {
        x_gaps_.emplace_back(cur, dim_x_freq_ - cur);
      }
    }

    if constexpr (R2C) {
      // Omitted mirror sticks on the self-conjugate x columns: (x, -y) without a stick is the
      // conjugate of (x, y) after the z FFT, and vice versa (as symmetrize_xy_map of the GPU
      // backends). Sticks given on both sides are used as they are.
      for (IntType x : self_conjugate_xs(dim_x_)) {
        if (!std::binary_search(xs.begin(), xs.end(), x)) {
          continue;
        }
        auto has_stick = [&](IntType y) {
          return std::binary_search(all_global_sticks.begin(), all_global_sticks.end(),
                                    static_cast<std::int64_t>(y) * dim_x_freq_ + x);
        };
        auto offset = [&](IntType y) {
          return static_cast<std::size_t>(y) * static_cast<std::size_t>(ld_work_) +
                 static_cast<std::size_t>(x);
        };
        for (IntType y = 1; y < dim_y_ - dim_y_ / 2; ++y) {  // ceil(dim_y / 2) without overflow
          const bool pos = has_stick(y);
          const bool neg = has_stick(dim_y_ - y);
          if (pos != neg) {
            plane_conj_copies_.emplace_back(pos ? offset(dim_y_ - y) : offset(y),
                                            pos ? offset(y) : offset(dim_y_ - y));
          }
        }
      }
    }
    needs_work_zero_ = (static_cast<IntType>(xs.size()) < dim_x_freq_);

    // Walk all (y, x) positions in x_runs_ in ascending row-major order and merge with
    // all_global_sticks (which is also sorted ascending by y * dim_x_freq_ + x).
    std::size_t g = 0;
    const std::size_t total_sticks = all_global_sticks.size();
    for (IntType y = 0; y < dim_y_; ++y) {
      const std::int64_t row_base =
          static_cast<std::int64_t>(y) * static_cast<std::int64_t>(dim_x_freq_);
      const std::size_t work_row_base =
          static_cast<std::size_t>(y) * static_cast<std::size_t>(ld_work_);
      for (const auto& [x0, xlen] : x_runs_) {
        IntType x = x0;
        const IntType x_end = x0 + xlen;
        while (x < x_end) {
          const bool is_stick = (g < total_sticks && all_global_sticks[g] == row_base + x);
          const std::size_t seg_pos = work_row_base + static_cast<std::size_t>(x);
          if (is_stick) {
            const IntType start_stick = static_cast<IntType>(g);
            IntType len = 0;
            while (x < x_end && g < total_sticks && all_global_sticks[g] == row_base + x) {
              ++x;
              ++g;
              ++len;
            }
            if (keep_stick_segments) {
              segments_.push_back({seg_pos, start_stick, len});
              pack_segments_.push_back({seg_pos, start_stick, len});
            }
          } else {
            IntType len = 0;
            while (x < x_end && !(g < total_sticks && all_global_sticks[g] == row_base + x)) {
              ++x;
              ++len;
            }
            if (keep_stick_segments) {
              segments_.push_back({seg_pos, -1, len});
            } else {
              zero_segments_.push_back({seg_pos, -1, len});
            }
          }
        }
      }
    }
    assert(g == total_sticks);
  }

  void init_xy_layout_local(const std::vector<std::int64_t>& all_global_sticks) {
    init_x_runs_and_segments(all_global_sticks, /*keep_stick_segments=*/true);
  }

#ifdef SPFFT_MPI
  void init_xy_layout_mpi(const std::vector<std::int64_t>& all_global_sticks,
                          const std::vector<std::int64_t>& sticks_by_rank,
                          const std::vector<int>& stick_displs,
                          const std::vector<IntType>& z_per_rank,
                          const std::vector<IntType>& z_offsets) {
    init_x_runs_and_segments(all_global_sticks, /*keep_stick_segments=*/false);

    const IntType comm_size = comm_->size();
    rank_stick_pos_offset_.resize(static_cast<std::size_t>(comm_size));
    rank_stick_work_pos_.resize(static_cast<std::size_t>(num_global_sticks_));

    for (IntType r = 0; r < comm_size; ++r) {
      const std::size_t off = static_cast<std::size_t>(stick_displs[static_cast<std::size_t>(r)]);
      const std::size_t cnt =
          static_cast<std::size_t>(rank_stick_counts_[static_cast<std::size_t>(r)]);
      rank_stick_pos_offset_[static_cast<std::size_t>(r)] = off;
      for (std::size_t s = 0; s < cnt; ++s) {
        const std::int64_t xy = sticks_by_rank[off + s];
        const std::size_t y = static_cast<std::size_t>(xy / dim_x_freq_);
        const std::size_t x = static_cast<std::size_t>(xy % dim_x_freq_);
        rank_stick_work_pos_[off + s] = y * static_cast<std::size_t>(ld_work_) + x;
      }
    }

    // Build MPI_Alltoallv counts and displacements (in units of Complex elements).
    mpi_complex_type_ = MpiDatatypeHandle::create_contiguous(2, mpi_elementary_type<T>());
    freq_counts_.resize(static_cast<std::size_t>(comm_size));
    freq_displs_.resize(static_cast<std::size_t>(comm_size));
    space_counts_.resize(static_cast<std::size_t>(comm_size));
    space_displs_.resize(static_cast<std::size_t>(comm_size));

    std::size_t space_disp = 0;
    for (IntType r = 0; r < comm_size; ++r) {
      const std::size_t f_cnt = static_cast<std::size_t>(z_per_rank[static_cast<std::size_t>(r)]) *
                                static_cast<std::size_t>(num_local_sticks_);
      const std::size_t f_disp = static_cast<std::size_t>(z_offsets[static_cast<std::size_t>(r)]) *
                                 static_cast<std::size_t>(num_local_sticks_);
      const std::size_t s_cnt =
          static_cast<std::size_t>(dim_z_local_) *
          static_cast<std::size_t>(rank_stick_counts_[static_cast<std::size_t>(r)]);

      // MPI addresses the elements of a block by int, up to its end (displacement + count).
      constexpr auto kMax = static_cast<std::size_t>(std::numeric_limits<int>::max());
      if (f_cnt > kMax || f_disp > kMax - f_cnt || s_cnt > kMax || space_disp > kMax - s_cnt) {
        throw InputError("SpFFT: MPI exchange size exceeds MPI int count limit");
      }

      freq_counts_[static_cast<std::size_t>(r)] = static_cast<int>(f_cnt);
      freq_displs_[static_cast<std::size_t>(r)] = static_cast<int>(f_disp);
      space_counts_[static_cast<std::size_t>(r)] = static_cast<int>(s_cnt);
      space_displs_[static_cast<std::size_t>(r)] = static_cast<int>(space_disp);
      space_disp += s_cnt;
    }
  }
#endif

  void init_fft_plans() {
    if (num_global_sticks_ == 0) {
      return;
    }

    // Z plans (only needed if this rank owns local sticks).
    if (num_local_sticks_ > 0) {
#if SPFFT_HOST_SIMD_FFT
      if (use_simd_z_) {
        simd_z_ = SimdFftPlan<T>(dim_z_);
      } else
#endif
      {
        for (IntType b = 0; b < num_blocks(); ++b) {
          const IntType len = block_length(b);
          if (!plan_z_bwd_.contains(len)) {
            auto [it_b, ok_b] = plan_z_bwd_.emplace(
                len, FlexiblePlan<T>(allocator_, dim_z_, len, 1, dim_z_, 1, dim_z_, FFTW_BACKWARD));
            it_b->second.prepare_alignments(/*in_place=*/true, 0, 0);

            auto [it_f, ok_f] = plan_z_fwd_.emplace(
                len, FlexiblePlan<T>(allocator_, dim_z_, len, 1, dim_z_, 1, dim_z_, FFTW_FORWARD));
            it_f->second.prepare_alignments(/*in_place=*/true, 0, 0);
          }
        }
      }
    }

    // X and Y plans (only needed if this rank owns local space-domain xy planes).
    if (dim_z_local_ > 0) {
#if SPFFT_HOST_SIMD_FFT
      if (use_simd_y_) {
        simd_y_ = SimdFftPlan<T>(dim_y_);
      } else
#endif
      {
        plan_y_bwd_runs_.reserve(x_runs_.size());
        plan_y_fwd_runs_.reserve(x_runs_.size());
        for (const auto& [x0, xlen] : x_runs_) {
          if (!plan_y_bwd_.contains(xlen)) {
            plan_y_bwd_.emplace(xlen, FlexiblePlan<T>(allocator_, dim_y_, xlen, ld_work_, 1,
                                                      ld_work_, 1, FFTW_BACKWARD));
            plan_y_fwd_.emplace(xlen, FlexiblePlan<T>(allocator_, dim_y_, xlen, ld_work_, 1,
                                                      ld_work_, 1, FFTW_FORWARD));
          }
          const void* probe = alignment_probe(static_cast<std::size_t>(x0) * sizeof(Complex));
          auto& pb = plan_y_bwd_.at(xlen);
          auto& pf = plan_y_fwd_.at(xlen);
          pb.prepare(probe, probe);
          pf.prepare(probe, probe);
          plan_y_bwd_runs_.push_back(&pb);
          plan_y_fwd_runs_.push_back(&pf);
        }
      }

#if SPFFT_HOST_SIMD_FFT
      if (use_simd_x_) {
        if constexpr (R2C) {
          simd_x_r2c_ = SimdRealFftPlan<T>(dim_x_);
        } else {
          simd_x_c2c_ = SimdFftPlan<T>(dim_x_);
        }
      } else
#endif
      {
        plan_x_bwd_ =
            FlexiblePlan<T>(allocator_, R2C ? FftKind::C2R : FftKind::C2C, dim_x_, dim_y_, 1,
                            ld_work_, 1, dim_x_, FFTW_BACKWARD, R2C ? FFTW_PRESERVE_INPUT : 0u);
        plan_x_fwd_ = FlexiblePlan<T>(allocator_, R2C ? FftKind::R2C : FftKind::C2C, dim_x_, dim_y_,
                                      1, dim_x_, 1, ld_work_, FFTW_FORWARD);

        init_x_forward_chunks();

        // Pre-plan out-of-place X transforms for 64-byte aligned space buffers.
        const auto total_planes = dense_buffer_size_ / plane_size_;
        const std::size_t probe_planes = std::min<std::size_t>(total_planes, 16);
        for (std::size_t m = 0; m < probe_planes; ++m) {
          const void* space_probe = alignment_probe(m * plane_size_ * sizeof(Space));
          const int space_align = FftwTraits<T>::alignment_of(space_probe);
          plan_x_bwd_.prepare_alignments(/*in_place=*/false, 0, space_align);
          plan_x_fwd_.prepare_alignments(/*in_place=*/false, space_align, 0);
        }
      }
    }
  }

  // Forward x-FFTs of C2C planes too large to stay in L2 read their input in row chunks copied
  // into a small per-thread buffer (FFTW fallback path).
  void init_x_forward_chunks() {
    const std::size_t plane_bytes = plane_size_ * sizeof(Space);
    if (R2C || plane_bytes < kChunkXMinPlaneBytes) {
      return;
    }
    const std::size_t row_bytes = static_cast<std::size_t>(dim_x_) * sizeof(Space);
    x_chunk_rows_ = static_cast<IntType>(
        std::clamp<std::size_t>(kChunkXBytes / row_bytes, 1, static_cast<std::size_t>(dim_y_)));
    constexpr std::size_t kElemsPerLine = kHostAlignment / sizeof(Space);
    const std::size_t elems =
        static_cast<std::size_t>(x_chunk_rows_) * static_cast<std::size_t>(dim_x_);
    x_rows_stride_ = (elems + kElemsPerLine - 1) / kElemsPerLine * kElemsPerLine;
    plan_x_fwd_chunk_ = FlexiblePlan<T>(allocator_, FftKind::C2C, dim_x_, x_chunk_rows_, 1, dim_x_,
                                        1, ld_work_, FFTW_FORWARD);
    plan_x_fwd_chunk_.prepare_alignments(/*in_place=*/false, 0, 0);
    if (const IntType tail = dim_y_ % x_chunk_rows_; tail > 0) {
      plan_x_fwd_tail_ = FlexiblePlan<T>(allocator_, FftKind::C2C, dim_x_, tail, 1, dim_x_, 1,
                                         ld_work_, FFTW_FORWARD);
      plan_x_fwd_tail_.prepare_alignments(/*in_place=*/false, 0, 0);
    }
  }

  // Forward x-FFT of a space-domain plane into a work plane (FFTW fallback).
  void x_forward_fftw(const Space* plane, Complex* work, Space* rows) const noexcept {
    if (x_chunk_rows_ == 0) {
      plan_x_fwd_.execute_prepared(const_cast<Space*>(plane), work);
      return;
    }
    const std::size_t row = static_cast<std::size_t>(dim_x_);
    const std::size_t ld = static_cast<std::size_t>(ld_work_);
    IntType y = 0;
    for (; y + x_chunk_rows_ <= dim_y_; y += x_chunk_rows_) {
      std::copy_n(plane + static_cast<std::size_t>(y) * row,
                  static_cast<std::size_t>(x_chunk_rows_) * row, rows);
      plan_x_fwd_chunk_.execute_prepared(rows, work + static_cast<std::size_t>(y) * ld);
    }
    if (y < dim_y_) {
      std::copy_n(plane + static_cast<std::size_t>(y) * row,
                  static_cast<std::size_t>(dim_y_ - y) * row, rows);
      plan_x_fwd_tail_.execute_prepared(rows, work + static_cast<std::size_t>(y) * ld);
    }
  }

  void prepare_backward_plans(const Space* output, const Complex* blocks, const Complex* works,
                              std::size_t total_planes) {
    if (num_local_sticks_ > 0 && !use_simd_z_) {
      for (IntType t = 0; t < num_threads_; ++t) {
        const Complex* blk = blocks + static_cast<std::size_t>(t) * block_stride_;
        for (auto& [len, plan] : plan_z_bwd_) {
          plan.prepare(blk, blk);
        }
      }
    }
    if (dim_z_local_ > 0 && (!use_simd_y_ || !use_simd_x_)) {
      const std::size_t probe_planes = std::min<std::size_t>(total_planes, 16);
      for (IntType t = 0; t < num_threads_; ++t) {
        const Complex* work = works + static_cast<std::size_t>(t) * work_stride_;
        if (!use_simd_y_) {
          for (std::size_t r = 0; r < x_runs_.size(); ++r) {
            plan_y_bwd_runs_[r]->prepare(work + x_runs_[r].first, work + x_runs_[r].first);
          }
        }
        if (!use_simd_x_) {
          for (std::size_t m = 0; m < probe_planes; ++m) {
            plan_x_bwd_.prepare(work, output + m * plane_size_);
          }
        }
      }
    }
  }

  void prepare_forward_plans(const Space* input, const Complex* blocks, const Complex* works,
                             std::size_t total_planes) {
    if (dim_z_local_ > 0 && (!use_simd_x_ || !use_simd_y_)) {
      const std::size_t probe_planes = std::min<std::size_t>(total_planes, 16);
      for (IntType t = 0; t < num_threads_; ++t) {
        const Complex* work = works + static_cast<std::size_t>(t) * work_stride_;
        if (!use_simd_x_) {
          for (std::size_t m = 0; m < probe_planes; ++m) {
            plan_x_fwd_.prepare(input + m * plane_size_, work);
          }
        }
        if (!use_simd_y_) {
          for (std::size_t r = 0; r < x_runs_.size(); ++r) {
            plan_y_fwd_runs_[r]->prepare(work + x_runs_[r].first, work + x_runs_[r].first);
          }
        }
      }
    }
    if (num_local_sticks_ > 0 && !use_simd_z_) {
      for (IntType t = 0; t < num_threads_; ++t) {
        const Complex* blk = blocks + static_cast<std::size_t>(t) * block_stride_;
        for (auto& [len, plan] : plan_z_fwd_) {
          plan.prepare(blk, blk);
        }
      }
    }
  }

  // A pointer for planning with the FFTW alignment of byte offset in a kHostAlignment-aligned
  // buffer (FFTW's SIMD alignment divides kHostAlignment). Planning does not access it.
  [[nodiscard]] static const void* alignment_probe(std::size_t offset) noexcept {
    alignas(kHostAlignment) static const std::byte probe[kHostAlignment] = {};
    return probe + offset % kHostAlignment;
  }

  [[nodiscard]] IntType num_blocks() const noexcept {
    return static_cast<IntType>((std::int64_t{num_local_sticks_} + block_size_ - 1) / block_size_);
  }

  [[nodiscard]] IntType block_length(IntType b) const noexcept {
    return std::min(block_size_, num_local_sticks_ - b * block_size_);
  }

  // Complete the omitted halves of the self-conjugate sticks in the block of sticks [k0, k0 + len).
  void stick_symmetry(Complex* blk, IntType k0, IntType len) const noexcept {
    if (stick_conj_copies_.empty()) {
      return;
    }
    auto it = std::lower_bound(stick_conj_copies_.begin(), stick_conj_copies_.end(), k0,
                               [](const StickConjCopy& c, IntType k) { return c.k < k; });
    for (; it != stick_conj_copies_.end() && it->k < k0 + len; ++it) {
      Complex* stick =
          blk + static_cast<std::size_t>(it->k - k0) * static_cast<std::size_t>(dim_z_);
      stick[it->dst] = std::conj(stick[it->src]);
    }
  }

  // Complete the omitted mirror sticks on the self-conjugate x columns of a z-plane.
  void plane_symmetry(Complex* work) const noexcept {
    for (const auto& [dst, src] : plane_conj_copies_) {
      work[dst] = std::conj(work[src]);
    }
  }

  template <int Sign>
  void fft_y(Complex* work, Complex* simd_slice) const noexcept {
#if SPFFT_HOST_SIMD_FFT
    if (use_simd_y_) {
      constexpr IntType kV = ComplexVec<T>::kLanes;
      Complex* buf0 = simd_slice;
      Complex* buf1 = simd_slice + simd_buf_stride_;
      const std::size_t ld = static_cast<std::size_t>(ld_work_);
      for (const auto& [x0, xlen] : x_runs_) {
        IntType x = x0;
        const IntType x_end = x0 + xlen;
        if (prefetch_work_) {
          for (; x + kV <= x_end; x += kV) {
            simd_y_.template execute_strided<Sign, false, true>(work + x, ld, work + x, ld, buf0,
                                                                buf1);
          }
        } else {
          for (; x + kV <= x_end; x += kV) {
            simd_y_.template execute_strided<Sign, false, false>(work + x, ld, work + x, ld, buf0,
                                                                 buf1);
          }
        }
        if (x < x_end) {
          simd_y_.template execute_strided_tail<Sign>(work + x, ld, work + x, ld,
                                                      static_cast<int>(x_end - x), buf0, buf1);
        }
      }
      return;
    }
#else
    (void)simd_slice;
#endif
    const auto& runs = (Sign > 0) ? plan_y_bwd_runs_ : plan_y_fwd_runs_;
    for (std::size_t r = 0; r < x_runs_.size(); ++r) {
      Complex* p = work + x_runs_[r].first;
      runs[r]->execute_prepared(p, p);
    }
  }

  // Copy n elements, with streaming stores if available. dst must be aligned to the element size.
  static void stream_copy(Complex* dst, const Complex* src, IntType n) noexcept {
#if SPFFT_HOST_SIMD_FFT
    stream_copy_wide(dst, src, static_cast<std::size_t>(n));
#else
    IntType i = 0;
#if defined(__SSE2__)
    if constexpr (std::is_same_v<T, double>) {
      for (; i < n; ++i) {
        _mm_stream_pd(reinterpret_cast<double*>(dst + i),
                      _mm_loadu_pd(reinterpret_cast<const double*>(src + i)));
      }
    } else {
      if (n > 0 && (reinterpret_cast<std::uintptr_t>(dst) & 15) != 0) {
        dst[0] = src[0];
        i = 1;
      }
      for (; i + 2 <= n; i += 2) {
        _mm_stream_ps(reinterpret_cast<float*>(dst + i),
                      _mm_loadu_ps(reinterpret_cast<const float*>(src + i)));
      }
    }
#endif
    for (; i < n; ++i) {
      dst[i] = src[i];
    }
#endif
  }

  // Order the streaming stores of this thread before later loads of other threads.
  static void stream_fence() noexcept {
#if defined(__SSE2__)
    _mm_sfence();
#endif
  }

#if SPFFT_HOST_SIMD_FFT
  // Load `rows` rows (1 <= rows <= kV) of work[y..y+rows-1] into packed [dim_x_freq_][kV] buf.
  // Only columns in x_runs_ are read; unoccupied columns (x_gaps_) are zeroed in L1d.
  void load_work_strip_to_packed(const Complex* work, IntType y, IntType rows,
                                 Complex* dst) const noexcept {
    using Vec = ComplexVec<T>;
    constexpr IntType kV = Vec::kLanes;
    const std::size_t ld = static_cast<std::size_t>(ld_work_);
    if (rows == kV) {
      for (const auto& [gx0, gxlen] : x_gaps_) {
        std::fill_n(dst + static_cast<std::size_t>(gx0) * kV, static_cast<std::size_t>(gxlen) * kV,
                    Complex{});
      }
      for (const auto& [x0, xlen] : x_runs_) {
        IntType x = x0;
        const IntType x_end = x0 + xlen;
        for (; x + kV <= x_end; x += kV) {
          Vec v[kV];
          for (IntType l = 0; l < kV; ++l) {
            v[l] = Vec::loadu(work + static_cast<std::size_t>(y + l) * ld + x);
          }
          Vec::transpose(v);
          for (IntType j = 0; j < kV; ++j) {
            v[j].store(dst + static_cast<std::size_t>(x + j) * kV);
          }
        }
        for (; x < x_end; ++x) {
          Complex* d = dst + static_cast<std::size_t>(x) * kV;
          for (IntType l = 0; l < kV; ++l) {
            d[l] = work[static_cast<std::size_t>(y + l) * ld + static_cast<std::size_t>(x)];
          }
        }
      }
    } else {
      std::fill_n(dst, static_cast<std::size_t>(dim_x_freq_) * kV, Complex{});
      for (const auto& [x0, xlen] : x_runs_) {
        const IntType x_end = x0 + xlen;
        for (IntType x = x0; x < x_end; ++x) {
          Complex* d = dst + static_cast<std::size_t>(x) * kV;
          for (IntType l = 0; l < rows; ++l) {
            d[l] = work[static_cast<std::size_t>(y + l) * ld + static_cast<std::size_t>(x)];
          }
        }
      }
    }
  }

  // Store only occupied x_runs_ from packed [dim_x_freq_][kV] src back to work[y..y+rows-1].
  void store_packed_to_work_strip(const Complex* src, Complex* work, IntType y,
                                  IntType rows) const noexcept {
    using Vec = ComplexVec<T>;
    constexpr IntType kV = Vec::kLanes;
    const std::size_t ld = static_cast<std::size_t>(ld_work_);
    if (rows == kV) {
      for (const auto& [x0, xlen] : x_runs_) {
        IntType x = x0;
        const IntType x_end = x0 + xlen;
        for (; x + kV <= x_end; x += kV) {
          Vec v[kV];
          for (IntType j = 0; j < kV; ++j) {
            v[j] = Vec::load(src + static_cast<std::size_t>(x + j) * kV);
          }
          Vec::transpose(v);
          for (IntType l = 0; l < kV; ++l) {
            v[l].storeu(work + static_cast<std::size_t>(y + l) * ld + x);
          }
        }
        for (; x < x_end; ++x) {
          const Complex* s = src + static_cast<std::size_t>(x) * kV;
          for (IntType l = 0; l < kV; ++l) {
            work[static_cast<std::size_t>(y + l) * ld + static_cast<std::size_t>(x)] = s[l];
          }
        }
      }
    } else {
      for (const auto& [x0, xlen] : x_runs_) {
        const IntType x_end = x0 + xlen;
        for (IntType x = x0; x < x_end; ++x) {
          const Complex* s = src + static_cast<std::size_t>(x) * kV;
          for (IntType l = 0; l < rows; ++l) {
            work[static_cast<std::size_t>(y + l) * ld + static_cast<std::size_t>(x)] = s[l];
          }
        }
      }
    }
  }

  // Store packed [row_c][kV] (C2C complex or R2C real-pairs) into dense space_out[y..y+rows-1].
  // Uses streaming stores when stream_dense_ is enabled.
  void store_packed_to_space_strip(const Complex* src, Space* plane_out, IntType y, IntType rows,
                                   Complex* staging) const noexcept {
    using Vec = ComplexVec<T>;
    constexpr IntType kV = Vec::kLanes;
    const IntType row_c = R2C ? (dim_x_ / 2) : dim_x_;
    const std::size_t row_s = static_cast<std::size_t>(dim_x_);

    auto store_scalar_elem = [&](Space* row_ptr, IntType j, const Complex& c) noexcept {
      if constexpr (R2C) {
        row_ptr[2 * j] = c.real();
        row_ptr[2 * j + 1] = c.imag();
      } else {
        row_ptr[j] = c;
      }
    };

    if (rows == kV) {
      bool all_aligned = stream_dense_ && ((row_c % kV) == 0);
      if (all_aligned) {
        for (IntType l = 0; l < kV; ++l) {
          const auto addr =
              reinterpret_cast<std::uintptr_t>(plane_out + static_cast<std::size_t>(y + l) * row_s);
          if ((addr & (sizeof(Vec) - 1)) != 0) {
            all_aligned = false;
            break;
          }
        }
      }

      if (all_aligned) {
        // Direct register-to-memory 64-byte streaming stores with zero staging buffer.
        for (IntType j = 0; j < row_c; j += kV) {
          Vec v[kV];
          for (IntType k = 0; k < kV; ++k) {
            v[k] = Vec::load(src + static_cast<std::size_t>(j + k) * kV);
          }
          Vec::transpose(v);
          for (IntType l = 0; l < kV; ++l) {
            Space* dst = plane_out + static_cast<std::size_t>(y + l) * row_s;
            if constexpr (R2C) {
              v[l].stream_scalars(dst + static_cast<std::size_t>(j) * 2);
            } else {
              v[l].stream(dst + j);
            }
          }
        }
        return;
      }

      if (stream_dense_) {
        // Transpose into L1d staging rows, then stream-copy each row with alignment peeling.
        IntType j = 0;
        for (; j + kV <= row_c; j += kV) {
          Vec v[kV];
          for (IntType k = 0; k < kV; ++k) {
            v[k] = Vec::load(src + static_cast<std::size_t>(j + k) * kV);
          }
          Vec::transpose(v);
          for (IntType l = 0; l < kV; ++l) {
            v[l].storeu(staging + static_cast<std::size_t>(l) * static_cast<std::size_t>(row_c) +
                        j);
          }
        }
        for (; j < row_c; ++j) {
          const Complex* s = src + static_cast<std::size_t>(j) * kV;
          for (IntType l = 0; l < kV; ++l) {
            staging[static_cast<std::size_t>(l) * static_cast<std::size_t>(row_c) +
                    static_cast<std::size_t>(j)] = s[l];
          }
        }
        for (IntType l = 0; l < kV; ++l) {
          Space* dst = plane_out + static_cast<std::size_t>(y + l) * row_s;
          const Complex* st =
              staging + static_cast<std::size_t>(l) * static_cast<std::size_t>(row_c);
          if constexpr (R2C) {
            stream_copy_scalars(dst, reinterpret_cast<const T*>(st), row_s);
          } else {
            stream_copy_wide(dst, st, row_s);
          }
        }
        return;
      }

      // Cached normal stores: when the row byte stride is a multiple of 1 KiB (e.g. power-of-two
      // dim_x such as 128), writing kV rows interleaved aliases L1d cache sets on every store;
      // transpose into contiguous L1d staging rows first and copy one row at a time.
      if (((row_s * sizeof(Space)) & 1023u) == 0) {
        IntType j = 0;
        for (; j + kV <= row_c; j += kV) {
          Vec v[kV];
          for (IntType k = 0; k < kV; ++k) {
            v[k] = Vec::load(src + static_cast<std::size_t>(j + k) * kV);
          }
          Vec::transpose(v);
          for (IntType l = 0; l < kV; ++l) {
            v[l].storeu(staging + static_cast<std::size_t>(l) * static_cast<std::size_t>(row_c) +
                        j);
          }
        }
        for (; j < row_c; ++j) {
          const Complex* s = src + static_cast<std::size_t>(j) * kV;
          for (IntType l = 0; l < kV; ++l) {
            staging[static_cast<std::size_t>(l) * static_cast<std::size_t>(row_c) +
                    static_cast<std::size_t>(j)] = s[l];
          }
        }
        for (IntType l = 0; l < kV; ++l) {
          Space* dst = plane_out + static_cast<std::size_t>(y + l) * row_s;
          const Complex* st =
              staging + static_cast<std::size_t>(l) * static_cast<std::size_t>(row_c);
          if constexpr (R2C) {
            std::copy_n(reinterpret_cast<const T*>(st), row_s, dst);
          } else {
            std::copy_n(st, row_s, dst);
          }
        }
        return;
      }

      // Cached normal stores directly from transposed registers.
      IntType j = 0;
      for (; j + kV <= row_c; j += kV) {
        Vec v[kV];
        for (IntType k = 0; k < kV; ++k) {
          v[k] = Vec::load(src + static_cast<std::size_t>(j + k) * kV);
        }
        Vec::transpose(v);
        for (IntType l = 0; l < kV; ++l) {
          Space* dst = plane_out + static_cast<std::size_t>(y + l) * row_s;
          if constexpr (R2C) {
            v[l].storeu_scalars(dst + static_cast<std::size_t>(j) * 2);
          } else {
            v[l].storeu(dst + j);
          }
        }
      }
      for (; j < row_c; ++j) {
        const Complex* s = src + static_cast<std::size_t>(j) * kV;
        for (IntType l = 0; l < kV; ++l) {
          store_scalar_elem(plane_out + static_cast<std::size_t>(y + l) * row_s, j, s[l]);
        }
      }
    } else {
      for (IntType l = 0; l < rows; ++l) {
        Space* dst = plane_out + static_cast<std::size_t>(y + l) * row_s;
        for (IntType j = 0; j < row_c; ++j) {
          store_scalar_elem(dst, j, src[static_cast<std::size_t>(j) * kV + l]);
        }
      }
    }
  }

  // Load dense space_in[y..y+rows-1] into packed [row_c][kV] (C2C complex or R2C real-pairs).
  void load_space_strip_to_packed(const Space* plane_in, IntType y, IntType rows,
                                  Complex* dst) const noexcept {
    using Vec = ComplexVec<T>;
    constexpr IntType kV = Vec::kLanes;
    const IntType row_c = R2C ? (dim_x_ / 2) : dim_x_;
    const std::size_t row_s = static_cast<std::size_t>(dim_x_);

    auto load_scalar_elem = [&](const Space* row_ptr, IntType j) noexcept -> Complex {
      if constexpr (R2C) {
        return Complex(row_ptr[2 * j], row_ptr[2 * j + 1]);
      } else {
        return row_ptr[j];
      }
    };

    if (rows == kV) {
      IntType j = 0;
      for (; j + kV <= row_c; j += kV) {
        Vec v[kV];
        for (IntType l = 0; l < kV; ++l) {
          const Space* src = plane_in + static_cast<std::size_t>(y + l) * row_s;
          if constexpr (R2C) {
            v[l] = Vec::loadu_scalars(src + static_cast<std::size_t>(j) * 2);
          } else {
            v[l] = Vec::loadu(src + j);
          }
        }
        Vec::transpose(v);
        for (IntType k = 0; k < kV; ++k) {
          v[k].store(dst + static_cast<std::size_t>(j + k) * kV);
        }
      }
      for (; j < row_c; ++j) {
        Complex* d = dst + static_cast<std::size_t>(j) * kV;
        for (IntType l = 0; l < kV; ++l) {
          d[l] = load_scalar_elem(plane_in + static_cast<std::size_t>(y + l) * row_s, j);
        }
      }
    } else {
      std::fill_n(dst, static_cast<std::size_t>(row_c) * kV, Complex{});
      for (IntType l = 0; l < rows; ++l) {
        const Space* src = plane_in + static_cast<std::size_t>(y + l) * row_s;
        for (IntType j = 0; j < row_c; ++j) {
          dst[static_cast<std::size_t>(j) * kV + l] = load_scalar_elem(src, j);
        }
      }
    }
  }

  void x_backward_simd(const Complex* work, Space* plane_out, Complex* simd_slice) const noexcept {
    constexpr IntType kV = ComplexVec<T>::kLanes;
    Complex* buf0 = simd_slice;
    Complex* buf1 = simd_slice + simd_buf_stride_;
    Complex* buf2 = simd_slice + 2 * simd_buf_stride_;

    for (IntType y = 0; y < dim_y_; y += kV) {
      const IntType rows = std::min(kV, dim_y_ - y);
      if constexpr (R2C) {
        load_work_strip_to_packed(work, y, rows, buf2);
        Complex* res = simd_x_r2c_.execute_c2r(buf2, buf0, buf1);
        Complex* staging = (res == buf0) ? buf1 : buf0;
        store_packed_to_space_strip(res, plane_out, y, rows, staging);
      } else {
        load_work_strip_to_packed(work, y, rows, buf0);
        Complex* res = simd_x_c2c_.template execute_packed<+1>(buf0, buf1);
        store_packed_to_space_strip(res, plane_out, y, rows, buf2);
      }
    }
  }

  void x_forward_simd(const Space* plane_in, Complex* work, Complex* simd_slice) const noexcept {
    constexpr IntType kV = ComplexVec<T>::kLanes;
    Complex* buf0 = simd_slice;
    Complex* buf1 = simd_slice + simd_buf_stride_;
    Complex* buf2 = simd_slice + 2 * simd_buf_stride_;

    for (IntType y = 0; y < dim_y_; y += kV) {
      const IntType rows = std::min(kV, dim_y_ - y);
      load_space_strip_to_packed(plane_in, y, rows, buf0);
      if constexpr (R2C) {
        simd_x_r2c_.execute_r2c(buf0, buf1, buf2);
        store_packed_to_work_strip(buf2, work, y, rows);
      } else {
        Complex* res = simd_x_c2c_.template execute_packed<-1>(buf0, buf1);
        store_packed_to_work_strip(res, work, y, rows);
      }
    }
  }

  // Fused X-backward -> real-space multiply -> X-forward in L1d cache (kV rows at a time).
  void x_bmf_simd(Complex* work, const T* field_plane, Complex* simd_slice) const noexcept {
    using Vec = ComplexVec<T>;
    constexpr IntType kV = Vec::kLanes;
    Complex* buf0 = simd_slice;
    Complex* buf1 = simd_slice + simd_buf_stride_;
    Complex* buf2 = simd_slice + 2 * simd_buf_stride_;
    const std::size_t row_s = static_cast<std::size_t>(dim_x_);

    for (IntType y = 0; y < dim_y_; y += kV) {
      const IntType rows = std::min(kV, dim_y_ - y);
      if constexpr (R2C) {
        load_work_strip_to_packed(work, y, rows, buf2);
        Complex* cur = simd_x_r2c_.execute_c2r(buf2, buf0, buf1);
        const IntType half_x = dim_x_ / 2;
        if (rows == kV) {
          IntType j = 0;
          for (; j + kV <= half_x; j += kV) {
            Vec m[kV];
            for (IntType l = 0; l < kV; ++l) {
              m[l] = Vec::loadu_scalars(field_plane + static_cast<std::size_t>(y + l) * row_s +
                                        static_cast<std::size_t>(j) * 2);
            }
            Vec::transpose(m);
            for (IntType k = 0; k < kV; ++k) {
              Complex* p = cur + static_cast<std::size_t>(j + k) * kV;
              (Vec::load(p) * m[k]).store(p);
            }
          }
          for (; j < half_x; ++j) {
            Complex* p = cur + static_cast<std::size_t>(j) * kV;
            for (IntType l = 0; l < kV; ++l) {
              const T* f = field_plane + static_cast<std::size_t>(y + l) * row_s;
              p[l] = Complex(p[l].real() * f[2 * j], p[l].imag() * f[2 * j + 1]);
            }
          }
        } else {
          for (IntType j = 0; j < half_x; ++j) {
            Complex* p = cur + static_cast<std::size_t>(j) * kV;
            for (IntType l = 0; l < rows; ++l) {
              const T* f = field_plane + static_cast<std::size_t>(y + l) * row_s;
              p[l] = Complex(p[l].real() * f[2 * j], p[l].imag() * f[2 * j + 1]);
            }
          }
        }
        Complex* scratch = (cur == buf0) ? buf1 : buf0;
        simd_x_r2c_.execute_r2c(cur, scratch, buf2);
        store_packed_to_work_strip(buf2, work, y, rows);
      } else {
        load_work_strip_to_packed(work, y, rows, buf0);
        Complex* cur = simd_x_c2c_.template execute_packed<+1>(buf0, buf1);
        if (rows == kV) {
          IntType x = 0;
          for (; x + kV <= dim_x_; x += kV) {
            Vec m[kV];
            Vec::load_real_dup(field_plane + static_cast<std::size_t>(y) * row_s + x, row_s, m);
            for (IntType k = 0; k < kV; ++k) {
              Complex* p = cur + static_cast<std::size_t>(x + k) * kV;
              (Vec::load(p) * m[k]).store(p);
            }
          }
          for (; x < dim_x_; ++x) {
            Complex* p = cur + static_cast<std::size_t>(x) * kV;
            for (IntType l = 0; l < kV; ++l) {
              p[l] *= field_plane[static_cast<std::size_t>(y + l) * row_s + x];
            }
          }
        } else {
          for (IntType x = 0; x < dim_x_; ++x) {
            Complex* p = cur + static_cast<std::size_t>(x) * kV;
            for (IntType l = 0; l < rows; ++l) {
              p[l] *= field_plane[static_cast<std::size_t>(y + l) * row_s + x];
            }
          }
        }
        Complex* scratch = (cur == buf0) ? buf1 : buf0;
        Complex* res = simd_x_c2c_.template execute_packed<-1>(cur, scratch);
        store_packed_to_work_strip(res, work, y, rows);
      }
    }
  }

  // Zero-transpose SIMD Z-backward for a block of sticks [k0_blk, k0_blk + blk_len).
  void run_z_backward_simd(IntType b, const Complex* batch_in, Complex* simd_slice,
                           Complex* sticks_t, bool apply_scaling) const noexcept {
    using Vec = ComplexVec<T>;
    constexpr IntType kV = Vec::kLanes;
    const IntType k0_blk = b * block_size_;
    const IntType blk_len = block_length(b);
    const std::size_t ld = static_cast<std::size_t>(ld_sticks_);
    const std::size_t dz = static_cast<std::size_t>(dim_z_);
    Complex* buf0 = simd_slice;
    Complex* buf1 = simd_slice + simd_buf_stride_;
    const T scale = scale_;

    for (IntType off = 0; off < blk_len; off += kV) {
      const IntType k0 = k0_blk + off;
      const IntType cnt = std::min(kV, blk_len - off);
#if defined(__GNUC__) || defined(__clang__)
      // Prefetch the sparse input runs of this group while zeroing buf0 in L1d.
      if (use_stick_runs_) {
        for (IntType l = 0; l < cnt; ++l) {
          const IntType k = k0 + l;
          const IntType r_begin = stick_run_offset_[static_cast<std::size_t>(k)];
          const IntType r_end = stick_run_offset_[static_cast<std::size_t>(k) + 1];
          for (IntType r = r_begin; r < r_end; ++r) {
            __builtin_prefetch(batch_in + stick_runs_[static_cast<std::size_t>(r)].val_start, 0, 1);
          }
        }
      }
#endif
      std::fill_n(buf0, dz * kV, Complex{});

      if (use_stick_runs_) {
        for (IntType l = 0; l < cnt; ++l) {
          const IntType k = k0 + l;
          const IntType r_begin = stick_run_offset_[static_cast<std::size_t>(k)];
          const IntType r_end = stick_run_offset_[static_cast<std::size_t>(k) + 1];
          for (IntType r = r_begin; r < r_end; ++r) {
            const auto& run = stick_runs_[static_cast<std::size_t>(r)];
            const Complex* src = batch_in + run.val_start;
            Complex* dst = buf0 + static_cast<std::size_t>(run.z_start) * kV + l;
            if (apply_scaling) {
              for (IntType i = 0; i < run.len; ++i) {
                dst[static_cast<std::size_t>(i) * kV] = scale * src[i];
              }
            } else {
              for (IntType i = 0; i < run.len; ++i) {
                dst[static_cast<std::size_t>(i) * kV] = src[i];
              }
            }
          }
        }
      } else {
        for (IntType l = 0; l < cnt; ++l) {
          const IntType k = k0 + l;
          const IntType e_begin = entry_offset_[static_cast<std::size_t>(k)];
          const IntType e_end = entry_offset_[static_cast<std::size_t>(k) + 1];
          if (apply_scaling) {
            for (IntType e = e_begin; e < e_end; ++e) {
              buf0[static_cast<std::size_t>(entry_z_[static_cast<std::size_t>(e)]) * kV + l] =
                  scale * batch_in[entry_value_[static_cast<std::size_t>(e)]];
            }
          } else {
            for (IntType e = e_begin; e < e_end; ++e) {
              buf0[static_cast<std::size_t>(entry_z_[static_cast<std::size_t>(e)]) * kV + l] =
                  batch_in[entry_value_[static_cast<std::size_t>(e)]];
            }
          }
        }
      }

      if constexpr (R2C) {
        if (!stick_conj_copies_.empty()) {
          auto it = std::lower_bound(stick_conj_copies_.begin(), stick_conj_copies_.end(), k0,
                                     [](const StickConjCopy& c, IntType k) { return c.k < k; });
          for (; it != stick_conj_copies_.end() && it->k < k0 + cnt; ++it) {
            const IntType l = it->k - k0;
            buf0[static_cast<std::size_t>(it->dst) * kV + l] =
                std::conj(buf0[static_cast<std::size_t>(it->src) * kV + l]);
          }
        }
      }

      if (cnt == kV || !is_distributed_exchange_) {
        if (stream_sticks_) {
          simd_z_.template execute_packed_to_strided<+1, true>(buf0, buf1, sticks_t + k0, ld);
        } else {
          simd_z_.template execute_packed_to_strided<+1, false>(buf0, buf1, sticks_t + k0, ld);
        }
      } else {
        Complex* res = simd_z_.template execute_packed<+1>(buf0, buf1);
        for (IntType z = 0; z < dim_z_; ++z) {
          Vec::load(res + static_cast<std::size_t>(z) * kV)
              .storeu_masked(sticks_t + static_cast<std::size_t>(z) * ld + k0,
                             static_cast<int>(cnt));
        }
      }
    }
  }

  // Zero-transpose SIMD Z-forward for a block of sticks [k0_blk, k0_blk + blk_len).
  void run_z_forward_simd(IntType b, const Complex* sticks_t, Complex* simd_slice,
                          Complex* batch_out, bool apply_scaling) const noexcept {
    using Vec = ComplexVec<T>;
    constexpr IntType kV = Vec::kLanes;
    const IntType k0_blk = b * block_size_;
    const IntType blk_len = block_length(b);
    const std::size_t ld = static_cast<std::size_t>(ld_sticks_);
    Complex* buf0 = simd_slice;
    Complex* buf1 = simd_slice + simd_buf_stride_;
    Complex* tmp = simd_slice + 2 * simd_buf_stride_;
    const T scale = scale_;

    for (IntType off = 0; off < blk_len; off += kV) {
      const IntType k0 = k0_blk + off;
      const IntType cnt = std::min(kV, blk_len - off);
      Complex* res = nullptr;
      if (cnt == kV || !is_distributed_exchange_) {
        if (stream_sticks_) {
          res = simd_z_.template execute_strided_to_packed<-1, true>(sticks_t + k0, ld, buf0, buf1);
        } else {
          res =
              simd_z_.template execute_strided_to_packed<-1, false>(sticks_t + k0, ld, buf0, buf1);
        }
      } else {
        for (IntType z = 0; z < dim_z_; ++z) {
          Vec::loadu_masked(sticks_t + static_cast<std::size_t>(z) * ld + k0, static_cast<int>(cnt))
              .store(buf0 + static_cast<std::size_t>(z) * kV);
        }
        res = simd_z_.template execute_packed<-1>(buf0, buf1);
      }

      if (use_stick_runs_) {
        for (IntType l = 0; l < cnt; ++l) {
          const IntType k = k0 + l;
          const IntType r_begin = stick_run_offset_[static_cast<std::size_t>(k)];
          const IntType r_end = stick_run_offset_[static_cast<std::size_t>(k) + 1];
          for (IntType r = r_begin; r < r_end; ++r) {
            const auto& run = stick_runs_[static_cast<std::size_t>(r)];
            const Complex* src = res + static_cast<std::size_t>(run.z_start) * kV + l;
            Complex* dst = batch_out + run.val_start;
            if (stream_sparse_out_ && run.len >= kV * 2) {
              if (apply_scaling) {
                for (IntType i = 0; i < run.len; ++i) {
                  tmp[i] = scale * src[static_cast<std::size_t>(i) * kV];
                }
              } else {
                for (IntType i = 0; i < run.len; ++i) {
                  tmp[i] = src[static_cast<std::size_t>(i) * kV];
                }
              }
              stream_copy_wide(dst, tmp, static_cast<std::size_t>(run.len));
            } else if (apply_scaling) {
              for (IntType i = 0; i < run.len; ++i) {
                dst[i] = scale * src[static_cast<std::size_t>(i) * kV];
              }
            } else {
              for (IntType i = 0; i < run.len; ++i) {
                dst[i] = src[static_cast<std::size_t>(i) * kV];
              }
            }
          }
        }
      } else {
        for (IntType l = 0; l < cnt; ++l) {
          const IntType k = k0 + l;
          const IntType e_begin = entry_offset_[static_cast<std::size_t>(k)];
          const IntType e_end = entry_offset_[static_cast<std::size_t>(k) + 1];
          if (apply_scaling) {
            for (IntType e = e_begin; e < e_end; ++e) {
              batch_out[entry_value_[static_cast<std::size_t>(e)]] =
                  scale *
                  res[static_cast<std::size_t>(entry_z_[static_cast<std::size_t>(e)]) * kV + l];
            }
          } else {
            for (IntType e = e_begin; e < e_end; ++e) {
              batch_out[entry_value_[static_cast<std::size_t>(e)]] =
                  res[static_cast<std::size_t>(entry_z_[static_cast<std::size_t>(e)]) * kV + l];
            }
          }
        }
      }
    }
  }
#endif

  // Transpose a contiguous z-block [len][dim_z] into the columns of sticks_t [dim_z][ld_sticks]
  // (FFTW fallback path).
  void store_block(const Complex* blk, IntType len, Complex* st) const noexcept {
    const std::size_t ld = static_cast<std::size_t>(ld_sticks_);
    const std::size_t dz = static_cast<std::size_t>(dim_z_);
    if (stream_sticks_) {
      for (IntType z = 0; z < dim_z_; ++z) {
        Complex* dst = st + static_cast<std::size_t>(z) * ld;
        const Complex* src = blk + z;
        IntType j = 0;
#if defined(__SSE2__)
        if constexpr (std::is_same_v<T, double>) {
          for (; j < len; ++j) {
            _mm_stream_pd(reinterpret_cast<double*>(dst + j),
                          _mm_loadu_pd(reinterpret_cast<const double*>(src + j * dz)));
          }
        } else {
          for (; j + 2 <= len; j += 2) {
            const __m128d lo = _mm_load_sd(reinterpret_cast<const double*>(src + j * dz));
            _mm_stream_pd(reinterpret_cast<double*>(dst + j),
                          _mm_loadh_pd(lo, reinterpret_cast<const double*>(src + (j + 1) * dz)));
          }
        }
#endif
        for (; j < len; ++j) {
          dst[j] = src[j * dz];
        }
      }
      return;
    }
    constexpr IntType kTile = 64 / static_cast<IntType>(sizeof(Complex));
    IntType z0 = 0;
    for (; z0 <= dim_z_ - kTile; z0 += kTile) {
      for (IntType j = 0; j < len; ++j) {
        const Complex* b = blk + static_cast<std::size_t>(j) * dz + z0;
        for (IntType d = 0; d < kTile; ++d) {
          st[static_cast<std::size_t>(z0 + d) * ld + static_cast<std::size_t>(j)] = b[d];
        }
      }
    }
    for (; z0 < dim_z_; ++z0) {
      for (IntType j = 0; j < len; ++j) {
        st[static_cast<std::size_t>(z0) * ld + static_cast<std::size_t>(j)] =
            blk[static_cast<std::size_t>(j) * dz + static_cast<std::size_t>(z0)];
      }
    }
  }

  // Transpose the columns of sticks_t [dim_z][ld_sticks] into a contiguous z-block [len][dim_z]
  // (FFTW fallback path).
  void load_block(Complex* blk, IntType len, const Complex* st) const noexcept {
    const std::size_t ld = static_cast<std::size_t>(ld_sticks_);
    const std::size_t dz = static_cast<std::size_t>(dim_z_);
    if (!stream_sticks_) {
      constexpr IntType kTile = 64 / static_cast<IntType>(sizeof(Complex));
      IntType z0 = 0;
      for (; z0 <= dim_z_ - kTile; z0 += kTile) {
        for (IntType j = 0; j < len; ++j) {
          Complex* b = blk + static_cast<std::size_t>(j) * dz + z0;
          for (IntType d = 0; d < kTile; ++d) {
            b[d] = st[static_cast<std::size_t>(z0 + d) * ld + static_cast<std::size_t>(j)];
          }
        }
      }
      for (; z0 < dim_z_; ++z0) {
        for (IntType j = 0; j < len; ++j) {
          blk[static_cast<std::size_t>(j) * dz + static_cast<std::size_t>(z0)] =
              st[static_cast<std::size_t>(z0) * ld + static_cast<std::size_t>(j)];
        }
      }
      return;
    }
    constexpr IntType kPrefetchRows = 8;
    constexpr IntType kLine = static_cast<IntType>(64 / sizeof(Complex));
    for (IntType z = 0; z < dim_z_; ++z) {
#if defined(__GNUC__) || defined(__clang__)
      if (z + kPrefetchRows < dim_z_) {
        const Complex* p = st + static_cast<std::size_t>(z + kPrefetchRows) * ld;
        for (IntType j = 0; j < len; j += kLine) {
          __builtin_prefetch(p + j, 0, 3);
        }
      }
#endif
      const Complex* src = st + static_cast<std::size_t>(z) * ld;
      Complex* dst = blk + z;
      for (IntType j = 0; j < len; ++j) {
        dst[static_cast<std::size_t>(j) * dz] = src[j];
      }
    }
  }

  void run_z_backward_block(IntType b, const Complex* batch_in, Complex* blk, Complex* simd_slice,
                            Complex* sticks_t, bool apply_scaling) const noexcept {
#if SPFFT_HOST_SIMD_FFT
    if (use_simd_z_) {
      run_z_backward_simd(b, batch_in, simd_slice, sticks_t, apply_scaling);
      return;
    }
#else
    (void)simd_slice;
#endif
    const IntType k0 = b * block_size_;
    const IntType len = block_length(b);
    std::fill_n(blk, static_cast<std::size_t>(len) * static_cast<std::size_t>(dim_z_), Complex{});
    if (use_stick_runs_) {
      const T scale = scale_;
      for (IntType j = 0; j < len; ++j) {
        const IntType k = k0 + j;
        Complex* stick_dst = blk + static_cast<std::size_t>(j) * static_cast<std::size_t>(dim_z_);
        const IntType r_begin = stick_run_offset_[static_cast<std::size_t>(k)];
        const IntType r_end = stick_run_offset_[static_cast<std::size_t>(k) + 1];
        for (IntType r = r_begin; r < r_end; ++r) {
          const auto& run = stick_runs_[static_cast<std::size_t>(r)];
          const Complex* src = batch_in + run.val_start;
          Complex* dst = stick_dst + run.z_start;
          if (apply_scaling) {
            for (IntType i = 0; i < run.len; ++i) dst[i] = scale * src[i];
          } else {
            std::copy_n(src, run.len, dst);
          }
        }
      }
    } else {
      const IntType e_begin = entry_offset_[static_cast<std::size_t>(k0)];
      const IntType e_end = entry_offset_[static_cast<std::size_t>(k0 + len)];
      if (apply_scaling) {
        const T scale = scale_;
        for (IntType e = e_begin; e < e_end; ++e) {
          blk[entry_local_[static_cast<std::size_t>(e)]] =
              scale * batch_in[entry_value_[static_cast<std::size_t>(e)]];
        }
      } else {
        for (IntType e = e_begin; e < e_end; ++e) {
          blk[entry_local_[static_cast<std::size_t>(e)]] =
              batch_in[entry_value_[static_cast<std::size_t>(e)]];
        }
      }
    }
    if constexpr (R2C) {
      stick_symmetry(blk, k0, len);
    }
    plan_z_bwd_.at(len).execute_prepared(blk, blk);
    store_block(blk, len, sticks_t + k0);
  }

  void run_z_forward_block(IntType b, const Complex* sticks_t, Complex* blk, Complex* simd_slice,
                           Complex* batch_out, bool apply_scaling) const noexcept {
#if SPFFT_HOST_SIMD_FFT
    if (use_simd_z_) {
      run_z_forward_simd(b, sticks_t, simd_slice, batch_out, apply_scaling);
      return;
    }
#else
    (void)simd_slice;
#endif
    const IntType k0 = b * block_size_;
    const IntType len = block_length(b);
    load_block(blk, len, sticks_t + k0);
    plan_z_fwd_.at(len).execute_prepared(blk, blk);
    if (use_stick_runs_) {
      const T scale = scale_;
      for (IntType j = 0; j < len; ++j) {
        const IntType k = k0 + j;
        const Complex* stick_src =
            blk + static_cast<std::size_t>(j) * static_cast<std::size_t>(dim_z_);
        const IntType r_begin = stick_run_offset_[static_cast<std::size_t>(k)];
        const IntType r_end = stick_run_offset_[static_cast<std::size_t>(k) + 1];
        for (IntType r = r_begin; r < r_end; ++r) {
          const auto& run = stick_runs_[static_cast<std::size_t>(r)];
          const Complex* src = stick_src + run.z_start;
          Complex* dst = batch_out + run.val_start;
          if (apply_scaling) {
            for (IntType i = 0; i < run.len; ++i) dst[i] = scale * src[i];
          } else {
            std::copy_n(src, run.len, dst);
          }
        }
      }
    } else {
      const IntType e_begin = entry_offset_[static_cast<std::size_t>(k0)];
      const IntType e_end = entry_offset_[static_cast<std::size_t>(k0 + len)];
      if (apply_scaling) {
        const T scale = scale_;
        for (IntType e = e_begin; e < e_end; ++e) {
          batch_out[entry_value_[static_cast<std::size_t>(e)]] =
              scale * blk[entry_local_[static_cast<std::size_t>(e)]];
        }
      } else {
        for (IntType e = e_begin; e < e_end; ++e) {
          batch_out[entry_value_[static_cast<std::size_t>(e)]] =
              blk[entry_local_[static_cast<std::size_t>(e)]];
        }
      }
    }
  }

  void unpack_local_plane(const Complex* sticks_t, IntType z, Complex* work,
                          Complex* simd_slice) const noexcept {
    const Complex* row =
        sticks_t + static_cast<std::size_t>(z) * static_cast<std::size_t>(ld_sticks_);
    for (const auto& seg : segments_) {
      Complex* w = work + seg.pos;
      if (seg.stick < 0) {
        std::fill_n(w, seg.len, Complex{});
      } else {
        std::copy_n(row + seg.stick, seg.len, w);
      }
    }
    if constexpr (R2C) {
      plane_symmetry(work);
    }
    fft_y<+1>(work, simd_slice);
  }

  void pack_local_plane(Complex* work, IntType z, Complex* sticks_t,
                        Complex* simd_slice) const noexcept {
    fft_y<-1>(work, simd_slice);
    Complex* row = sticks_t + static_cast<std::size_t>(z) * static_cast<std::size_t>(ld_sticks_);
    if (stream_sticks_) {
      for (const auto& seg : pack_segments_) {
        stream_copy(row + seg.stick, work + seg.pos, seg.len);
      }
    } else {
      for (const auto& seg : pack_segments_) {
        std::copy_n(work + seg.pos, seg.len, row + seg.stick);
      }
    }
  }

  void x_backward(Complex* work, Space* plane_out, Complex* simd_slice) const noexcept {
#if SPFFT_HOST_SIMD_FFT
    if (use_simd_x_) {
      x_backward_simd(work, plane_out, simd_slice);
      return;
    }
#else
    (void)simd_slice;
#endif
    plan_x_bwd_.execute_prepared(work, plane_out);
  }

  void x_forward(const Space* plane_in, Complex* work, Space* rows,
                 Complex* simd_slice) const noexcept {
#if SPFFT_HOST_SIMD_FFT
    if (use_simd_x_) {
      x_forward_simd(plane_in, work, simd_slice);
      return;
    }
#else
    (void)simd_slice;
#endif
    x_forward_fftw(plane_in, work, rows);
  }

#ifdef SPFFT_MPI
  void unpack_mpi_plane(const Complex* space_buf, IntType zl, Complex* work,
                        Complex* simd_slice) const noexcept {
    const IntType comm_size = comm_->size();
    for (const auto& seg : zero_segments_) {
      std::fill_n(work + seg.pos, seg.len, Complex{});
    }
    for (IntType r = 0; r < comm_size; ++r) {
      const IntType cnt = rank_stick_counts_[static_cast<std::size_t>(r)];
      if (cnt == 0) {
        continue;
      }
      const std::size_t pos_off = rank_stick_pos_offset_[static_cast<std::size_t>(r)];
      const Complex* src_row =
          space_buf + static_cast<std::size_t>(space_displs_[static_cast<std::size_t>(r)]) +
          static_cast<std::size_t>(zl) * static_cast<std::size_t>(cnt);
      const std::size_t* pos = rank_stick_work_pos_.data() + pos_off;
      for (IntType s = 0; s < cnt; ++s) {
        work[pos[s]] = src_row[s];
      }
    }
    if constexpr (R2C) {
      plane_symmetry(work);
    }
    fft_y<+1>(work, simd_slice);
  }

  void pack_mpi_plane(Complex* work, IntType zl, Complex* space_buf,
                      Complex* simd_slice) const noexcept {
    const IntType comm_size = comm_->size();
    fft_y<-1>(work, simd_slice);
    for (IntType r = 0; r < comm_size; ++r) {
      const IntType cnt = rank_stick_counts_[static_cast<std::size_t>(r)];
      if (cnt == 0) {
        continue;
      }
      const std::size_t pos_off = rank_stick_pos_offset_[static_cast<std::size_t>(r)];
      Complex* dst_row = space_buf +
                         static_cast<std::size_t>(space_displs_[static_cast<std::size_t>(r)]) +
                         static_cast<std::size_t>(zl) * static_cast<std::size_t>(cnt);
      const std::size_t* pos = rank_stick_work_pos_.data() + pos_off;
      for (IntType s = 0; s < cnt; ++s) {
        dst_row[s] = work[pos[s]];
      }
    }
  }

  void exchange_planes(Complex* sticks, Complex* space, bool forward) const {
    // MPI requires distinct buffers even on ranks with no data.
    Complex dummy_sticks{}, dummy_space{};
    if (!sticks) sticks = &dummy_sticks;
    if (!space) space = &dummy_space;
    mpi_check(
        MPI_Alltoallv(forward ? space : sticks, (forward ? space_counts_ : freq_counts_).data(),
                      (forward ? space_displs_ : freq_displs_).data(), mpi_complex_type_.get(),
                      forward ? sticks : space, (forward ? freq_counts_ : space_counts_).data(),
                      (forward ? freq_displs_ : space_displs_).data(), mpi_complex_type_.get(),
                      Access::impl(*comm_)->comm),
        "MPI_Alltoallv");
  }
#endif

  void backward_local(const Complex* input, Space* output, bool apply_scaling,
                      Workspace& ws) const noexcept {
    Complex* sticks_t = ws.sticks_t;
    Complex* blocks = ws.blocks;
    Complex* works = ws.works;
    Complex* simd_buf = ws.simd_buf;
    const IntType n_blocks = num_blocks();
    const std::size_t work_plane_elems =
        static_cast<std::size_t>(dim_y_) * static_cast<std::size_t>(ld_work_);
    const std::size_t batch_space_stride = static_cast<std::size_t>(dim_z_) * plane_size_;

#ifdef SPFFT_OMP
#pragma omp parallel if (num_threads_ > 1) num_threads(num_threads_)
#endif
    {
      const IntType t = current_thread_id();
      Complex* blk = blocks + static_cast<std::size_t>(t) * block_stride_;
      Complex* work = works + static_cast<std::size_t>(t) * work_stride_;
      Complex* simd_slice = simd_buf + static_cast<std::size_t>(t) * simd_thread_stride_;

      // Zero stick-less columns once per thread for the FFTW X-FFT path; SIMD X-FFT skips them.
      if (!use_simd_x_ && needs_work_zero_) {
        std::fill_n(work, work_plane_elems, Complex{});
      }

      for (IntType batch = 0; batch < batch_size_; ++batch) {
        const Complex* batch_in =
            input + static_cast<std::size_t>(batch) * static_cast<std::size_t>(num_local_elements_);
        Space* batch_out = output + static_cast<std::size_t>(batch) * batch_space_stride;

#ifdef SPFFT_OMP
#pragma omp for schedule(static) nowait
#endif
        for (IntType b = 0; b < n_blocks; ++b) {
          run_z_backward_block(b, batch_in, blk, simd_slice, sticks_t, apply_scaling);
        }
        if (stream_sticks_) {
          stream_fence();
        }
#ifdef SPFFT_OMP
#pragma omp barrier
#endif

#ifdef SPFFT_OMP
#pragma omp for schedule(static) nowait
#endif
        for (IntType z = 0; z < dim_z_; ++z) {
          unpack_local_plane(sticks_t, z, work, simd_slice);
          x_backward(work, batch_out + static_cast<std::size_t>(z) * plane_size_, simd_slice);
        }
        if (use_simd_x_ && stream_dense_) {
          stream_fence();
        }
#ifdef SPFFT_OMP
        if (batch + 1 < batch_size_) {
#pragma omp barrier
        }
#endif
      }
    }
  }

  void forward_local(const Space* input, Complex* output, bool apply_scaling,
                     Workspace& ws) const noexcept {
    Complex* sticks_t = ws.sticks_t;
    Complex* blocks = ws.blocks;
    Complex* works = ws.works;
    Space* x_rows = ws.x_rows;
    Complex* simd_buf = ws.simd_buf;
    const IntType n_blocks = num_blocks();
    const std::size_t batch_space_stride = static_cast<std::size_t>(dim_z_) * plane_size_;

#ifdef SPFFT_OMP
#pragma omp parallel if (num_threads_ > 1) num_threads(num_threads_)
#endif
    {
      const IntType t = current_thread_id();
      Complex* blk = blocks + static_cast<std::size_t>(t) * block_stride_;
      Complex* work = works + static_cast<std::size_t>(t) * work_stride_;
      Space* rows = x_rows + static_cast<std::size_t>(t) * x_rows_stride_;
      Complex* simd_slice = simd_buf + static_cast<std::size_t>(t) * simd_thread_stride_;

      for (IntType batch = 0; batch < batch_size_; ++batch) {
        const Space* batch_in = input + static_cast<std::size_t>(batch) * batch_space_stride;
        Complex* batch_out = output + static_cast<std::size_t>(batch) *
                                          static_cast<std::size_t>(num_local_elements_);

#ifdef SPFFT_OMP
#pragma omp for schedule(static) nowait
#endif
        for (IntType z = 0; z < dim_z_; ++z) {
          x_forward(batch_in + static_cast<std::size_t>(z) * plane_size_, work, rows, simd_slice);
          pack_local_plane(work, z, sticks_t, simd_slice);
        }
        if (stream_sticks_) {
          stream_fence();
        }
#ifdef SPFFT_OMP
#pragma omp barrier
#endif

#ifdef SPFFT_OMP
#pragma omp for schedule(static) nowait
#endif
        for (IntType b = 0; b < n_blocks; ++b) {
          run_z_forward_block(b, sticks_t, blk, simd_slice, batch_out, apply_scaling);
        }
        if (use_simd_z_ && stream_sparse_out_) {
          stream_fence();
        }
#ifdef SPFFT_OMP
        if (batch + 1 < batch_size_) {
#pragma omp barrier
        }
#endif
      }
    }
  }

  void backward_multiply_forward_local(const Complex* input, const T* multiplier, Complex* output,
                                       bool apply_scaling, Workspace& ws,
                                       Space* planes) const noexcept {
    Complex* sticks_t = ws.sticks_t;
    Complex* blocks = ws.blocks;
    Complex* works = ws.works;
    Complex* simd_buf = ws.simd_buf;
    const IntType n_blocks = num_blocks();
    const std::size_t work_plane_elems =
        static_cast<std::size_t>(dim_y_) * static_cast<std::size_t>(ld_work_);

#ifdef SPFFT_OMP
#pragma omp parallel if (num_threads_ > 1) num_threads(num_threads_)
#endif
    {
      const IntType t = current_thread_id();
      Complex* blk = blocks + static_cast<std::size_t>(t) * block_stride_;
      Complex* work = works + static_cast<std::size_t>(t) * work_stride_;
      Complex* simd_slice = simd_buf + static_cast<std::size_t>(t) * simd_thread_stride_;

      for (IntType batch = 0; batch < batch_size_; ++batch) {
        const auto offset = static_cast<std::size_t>(batch) * num_local_elements_;
#ifdef SPFFT_OMP
#pragma omp for schedule(static) nowait
#endif
        for (IntType b = 0; b < n_blocks; ++b) {
          run_z_backward_block(b, input + offset, blk, simd_slice, sticks_t, false);
        }
        if (stream_sticks_) {
          stream_fence();
        }
#ifdef SPFFT_OMP
#pragma omp barrier
#endif

#ifdef SPFFT_OMP
#pragma omp for schedule(static) nowait
#endif
        for (IntType z = 0; z < dim_z_; ++z) {
          if (!use_simd_x_ && needs_work_zero_) {
            std::fill_n(work, work_plane_elems, Complex{});
          }
          unpack_local_plane(sticks_t, z, work, simd_slice);
          const T* field = multiplier + static_cast<std::size_t>(z) * plane_size_;
#if SPFFT_HOST_SIMD_FFT
          if (use_simd_x_) {
            x_bmf_simd(work, field, simd_slice);
          } else
#endif
          {
            Space* plane = planes + static_cast<std::size_t>(t) * plane_size_;
            plan_x_bwd_.execute_prepared(work, plane);
            for (std::size_t i = 0; i < plane_size_; ++i) {
              plane[i] *= field[i];
            }
            plan_x_fwd_.execute_prepared(plane, work);
          }
          pack_local_plane(work, z, sticks_t, simd_slice);
        }
        if (stream_sticks_) {
          stream_fence();
        }
#ifdef SPFFT_OMP
#pragma omp barrier
#endif

#ifdef SPFFT_OMP
#pragma omp for schedule(static) nowait
#endif
        for (IntType b = 0; b < n_blocks; ++b) {
          run_z_forward_block(b, sticks_t, blk, simd_slice, output + offset, apply_scaling);
        }
        if (use_simd_z_ && stream_sparse_out_) {
          stream_fence();
        }
#ifdef SPFFT_OMP
        if (batch + 1 < batch_size_) {
#pragma omp barrier
        }
#endif
      }
    }
  }

  void backward_multiply_forward_mpi(const Complex* input, const T* multiplier, Complex* output,
                                     bool apply_scaling, Workspace& ws, Space* planes,
                                     IntType workers) const {
#ifdef SPFFT_MPI
    Complex* sticks = ws.sticks_t;
    Complex* exchange = ws.space_buf;
    Complex* blocks = ws.blocks;
    Complex* works = ws.works;
    Complex* simd_buf = ws.simd_buf;
    const IntType n_blocks = num_blocks();
    const std::size_t work_plane_elems =
        static_cast<std::size_t>(dim_y_) * static_cast<std::size_t>(ld_work_);

    for (IntType b = 0; b < batch_size_; ++b) {
      const auto offset = static_cast<std::size_t>(b) * num_local_elements_;
      if (num_local_sticks_ > 0) {
#ifdef SPFFT_OMP
#pragma omp parallel if (num_threads_ > 1) num_threads(num_threads_)
#endif
        {
          const IntType t = current_thread_id();
          Complex* blk = blocks + static_cast<std::size_t>(t) * block_stride_;
          Complex* simd_slice = simd_buf + static_cast<std::size_t>(t) * simd_thread_stride_;
#ifdef SPFFT_OMP
#pragma omp for schedule(static)
#endif
          for (IntType k = 0; k < n_blocks; ++k) {
            run_z_backward_block(k, input + offset, blk, simd_slice, sticks, false);
          }
        }
      }
      exchange_planes(sticks, exchange, false);
      if (dim_z_local_ > 0) {
#ifdef SPFFT_OMP
#pragma omp parallel if (workers > 1) num_threads(std::max(1, workers))
#endif
        {
          const IntType t = current_thread_id();
          Complex* work = works + static_cast<std::size_t>(t) * work_stride_;
          Complex* simd_slice = simd_buf + static_cast<std::size_t>(t) * simd_thread_stride_;
#ifdef SPFFT_OMP
#pragma omp for schedule(static)
#endif
          for (IntType z = 0; z < dim_z_local_; ++z) {
            if (!use_simd_x_ && needs_work_zero_) {
              std::fill_n(work, work_plane_elems, Complex{});
            }
            unpack_mpi_plane(exchange, z, work, simd_slice);
            const T* field = multiplier + static_cast<std::size_t>(z) * plane_size_;
#if SPFFT_HOST_SIMD_FFT
            if (use_simd_x_) {
              x_bmf_simd(work, field, simd_slice);
            } else
#endif
            {
              Space* plane = planes + static_cast<std::size_t>(t) * plane_size_;
              plan_x_bwd_.execute_prepared(work, plane);
              for (std::size_t i = 0; i < plane_size_; ++i) {
                plane[i] *= field[i];
              }
              plan_x_fwd_.execute_prepared(plane, work);
            }
            pack_mpi_plane(work, z, exchange, simd_slice);
          }
        }
      }
      exchange_planes(sticks, exchange, true);
      if (num_local_sticks_ > 0) {
#ifdef SPFFT_OMP
#pragma omp parallel if (num_threads_ > 1) num_threads(num_threads_)
#endif
        {
          const IntType t = current_thread_id();
          Complex* blk = blocks + static_cast<std::size_t>(t) * block_stride_;
          Complex* simd_slice = simd_buf + static_cast<std::size_t>(t) * simd_thread_stride_;
#ifdef SPFFT_OMP
#pragma omp for schedule(static) nowait
#endif
          for (IntType k = 0; k < n_blocks; ++k) {
            run_z_forward_block(k, sticks, blk, simd_slice, output + offset, apply_scaling);
          }
          if (use_simd_z_ && stream_sparse_out_) {
            stream_fence();
          }
        }
      }
    }
#else
    (void)input;
    (void)multiplier;
    (void)output;
    (void)apply_scaling;
    (void)ws;
    (void)planes;
    (void)workers;
#endif
  }

  void backward_mpi(const Complex* input, Space* output, bool apply_scaling, Workspace& ws) const {
#ifdef SPFFT_MPI
    Complex* sticks_t = ws.sticks_t;
    Complex* space_buf = ws.space_buf;
    Complex* blocks = ws.blocks;
    Complex* works = ws.works;
    Complex* simd_buf = ws.simd_buf;
    const IntType n_blocks = num_blocks();
    const std::size_t work_plane_elems =
        static_cast<std::size_t>(dim_y_) * static_cast<std::size_t>(ld_work_);
    const std::size_t batch_space_stride = static_cast<std::size_t>(dim_z_local_) * plane_size_;

    if (dim_z_local_ > 0 && !use_simd_x_ && needs_work_zero_) {
#ifdef SPFFT_OMP
#pragma omp parallel for if (num_threads_ > 1) num_threads(num_threads_) schedule(static)
#endif
      for (IntType t = 0; t < num_threads_; ++t) {
        std::fill_n(works + static_cast<std::size_t>(t) * work_stride_, work_plane_elems,
                    Complex{});
      }
    }

    for (IntType batch = 0; batch < batch_size_; ++batch) {
      if (num_local_sticks_ > 0) {
        const Complex* batch_in =
            input + static_cast<std::size_t>(batch) * static_cast<std::size_t>(num_local_elements_);
#ifdef SPFFT_OMP
#pragma omp parallel if (num_threads_ > 1) num_threads(num_threads_)
#endif
        {
          const IntType t = current_thread_id();
          Complex* blk = blocks + static_cast<std::size_t>(t) * block_stride_;
          Complex* simd_slice = simd_buf + static_cast<std::size_t>(t) * simd_thread_stride_;
#ifdef SPFFT_OMP
#pragma omp for schedule(static)
#endif
          for (IntType b = 0; b < n_blocks; ++b) {
            run_z_backward_block(b, batch_in, blk, simd_slice, sticks_t, apply_scaling);
          }
        }
      }

      // Exchange [dim_z][num_local_sticks] -> [src_rank][dim_z_local][num_sticks(src_rank)].
      exchange_planes(sticks_t, space_buf, false);

      if (dim_z_local_ > 0) {
        Space* batch_out = output + static_cast<std::size_t>(batch) * batch_space_stride;
#ifdef SPFFT_OMP
#pragma omp parallel if (num_threads_ > 1) num_threads(num_threads_)
#endif
        {
          const IntType t = current_thread_id();
          Complex* work = works + static_cast<std::size_t>(t) * work_stride_;
          Complex* simd_slice = simd_buf + static_cast<std::size_t>(t) * simd_thread_stride_;
#ifdef SPFFT_OMP
#pragma omp for schedule(static) nowait
#endif
          for (IntType zl = 0; zl < dim_z_local_; ++zl) {
            unpack_mpi_plane(space_buf, zl, work, simd_slice);
            x_backward(work, batch_out + static_cast<std::size_t>(zl) * plane_size_, simd_slice);
          }
          if (use_simd_x_ && stream_dense_) {
            stream_fence();
          }
        }
      }
    }
#else
    (void)input;
    (void)output;
    (void)apply_scaling;
    (void)ws;
#endif
  }

  void forward_mpi(const Space* input, Complex* output, bool apply_scaling, Workspace& ws) const {
#ifdef SPFFT_MPI
    Complex* sticks_t = ws.sticks_t;
    Complex* space_buf = ws.space_buf;
    Complex* blocks = ws.blocks;
    Complex* works = ws.works;
    Space* x_rows = ws.x_rows;
    Complex* simd_buf = ws.simd_buf;
    const IntType n_blocks = num_blocks();
    const std::size_t batch_space_stride = static_cast<std::size_t>(dim_z_local_) * plane_size_;

    for (IntType batch = 0; batch < batch_size_; ++batch) {
      if (dim_z_local_ > 0) {
        const Space* batch_in = input + static_cast<std::size_t>(batch) * batch_space_stride;
#ifdef SPFFT_OMP
#pragma omp parallel if (num_threads_ > 1) num_threads(num_threads_)
#endif
        {
          const IntType t = current_thread_id();
          Complex* work = works + static_cast<std::size_t>(t) * work_stride_;
          Space* rows = x_rows + static_cast<std::size_t>(t) * x_rows_stride_;
          Complex* simd_slice = simd_buf + static_cast<std::size_t>(t) * simd_thread_stride_;
#ifdef SPFFT_OMP
#pragma omp for schedule(static)
#endif
          for (IntType zl = 0; zl < dim_z_local_; ++zl) {
            x_forward(batch_in + static_cast<std::size_t>(zl) * plane_size_, work, rows,
                      simd_slice);
            pack_mpi_plane(work, zl, space_buf, simd_slice);
          }
        }
      }

      // Exchange [dst_rank][dim_z_local][num_sticks(dst_rank)] -> [dim_z][num_local_sticks].
      exchange_planes(sticks_t, space_buf, true);

      if (num_local_sticks_ > 0) {
        Complex* batch_out = output + static_cast<std::size_t>(batch) *
                                          static_cast<std::size_t>(num_local_elements_);
#ifdef SPFFT_OMP
#pragma omp parallel if (num_threads_ > 1) num_threads(num_threads_)
#endif
        {
          const IntType t = current_thread_id();
          Complex* blk = blocks + static_cast<std::size_t>(t) * block_stride_;
          Complex* simd_slice = simd_buf + static_cast<std::size_t>(t) * simd_thread_stride_;
#ifdef SPFFT_OMP
#pragma omp for schedule(static) nowait
#endif
          for (IntType b = 0; b < n_blocks; ++b) {
            run_z_forward_block(b, sticks_t, blk, simd_slice, batch_out, apply_scaling);
          }
          if (use_simd_z_ && stream_sparse_out_) {
            stream_fence();
          }
        }
      }
    }
#else
    (void)input;
    (void)output;
    (void)apply_scaling;
    (void)ws;
#endif
  }

  IntType num_threads_ = 1;
  std::shared_ptr<Allocator> allocator_;
  T scale_ = T{1};

  // Number of local z-sticks of each rank (distributed plans only).
  std::vector<IntType> rank_stick_counts_;

  bool use_simd_z_ = false;
  bool use_simd_y_ = false;
  bool use_simd_x_ = false;

  IntType block_size_ = 1;
  IntType ld_sticks_ = 0;  // leading dimension of sticks_t
  bool stream_sticks_ = false;
  bool stream_dense_ = false;
  bool stream_sparse_out_ = false;
  bool prefetch_work_ = false;
  IntType ld_work_ = 0;
  std::size_t block_stride_ = 0;
  std::size_t work_stride_ = 0;
  std::size_t simd_buf_stride_ = 0;
  std::size_t simd_thread_stride_ = 0;
  std::size_t ws_total_bytes_ = 0;
  std::size_t ws_sticks_off_ = 0;
  std::size_t ws_sticks_bytes_ = 0;
  std::size_t ws_space_off_ = 0;
  std::size_t ws_space_bytes_ = 0;
  std::size_t ws_blocks_off_ = 0;
  std::size_t ws_blocks_bytes_ = 0;
  std::size_t ws_works_off_ = 0;
  std::size_t ws_works_bytes_ = 0;
  std::size_t ws_x_rows_off_ = 0;
  std::size_t ws_x_rows_bytes_ = 0;
  std::size_t ws_simd_off_ = 0;
  std::size_t ws_simd_bytes_ = 0;
  // R2C: conjugate copies completing the omitted halves of the self-conjugate sticks (z of local
  // stick k) and the omitted mirror sticks of the self-conjugate x columns of a work plane.
  struct StickConjCopy {
    IntType k;
    IntType dst;
    IntType src;
  };
  std::vector<StickConjCopy> stick_conj_copies_;
  std::vector<std::pair<std::size_t, std::size_t>> plane_conj_copies_;  // (dst, src) offsets
  bool needs_work_zero_ = true;

  // Stick-major value map for local z-sticks (either run-length encoded or indexed).
  bool use_stick_runs_ = false;
  std::vector<IntType> stick_run_offset_;
  std::vector<StickRun> stick_runs_;
  std::vector<IntType> entry_offset_;
  std::vector<IntType> entry_value_;
  std::vector<IntType> entry_local_;
  std::vector<IntType> entry_z_;

  // XY-plane column runs and segments.
  std::vector<std::pair<IntType, IntType>> x_runs_;
  std::vector<std::pair<IntType, IntType>> x_gaps_;
  std::vector<Segment> segments_;       // single-rank: stick runs + zero gaps
  std::vector<Segment> pack_segments_;  // single-rank: stick runs only
  std::vector<Segment> zero_segments_;  // MPI: zero gaps only

  // MPI exchange layout (used when is_distributed_exchange_ is true).
  std::vector<std::size_t> rank_stick_pos_offset_;
  std::vector<std::size_t> rank_stick_work_pos_;
#ifdef SPFFT_MPI
  MpiDatatypeHandle mpi_complex_type_;
  std::vector<int> freq_counts_;
  std::vector<int> freq_displs_;
  std::vector<int> space_counts_;
  std::vector<int> space_displs_;
#endif

#if SPFFT_HOST_SIMD_FFT
  SimdFftPlan<T> simd_z_;
  SimdFftPlan<T> simd_y_;
  SimdFftPlan<T> simd_x_c2c_;
  SimdRealFftPlan<T> simd_x_r2c_;
#endif

  // FFTW fallback plans (shared across threads; prepared before parallel regions).
  FlexiblePlan<T> plan_x_bwd_;
  FlexiblePlan<T> plan_x_fwd_;
  FlexiblePlan<T> plan_x_fwd_chunk_;
  FlexiblePlan<T> plan_x_fwd_tail_;
  IntType x_chunk_rows_ = 0;
  std::size_t x_rows_stride_ = 0;
  std::map<IntType, FlexiblePlan<T>> plan_y_bwd_;
  std::map<IntType, FlexiblePlan<T>> plan_y_fwd_;
  std::vector<FlexiblePlan<T>*> plan_y_bwd_runs_;
  std::vector<FlexiblePlan<T>*> plan_y_fwd_runs_;
  std::map<IntType, FlexiblePlan<T>> plan_z_bwd_;
  std::map<IntType, FlexiblePlan<T>> plan_z_fwd_;
};

}  // namespace spfft::detail
