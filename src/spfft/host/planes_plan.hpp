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
#include "spfft/host/simd_fft.hpp"
#include "spfft/indices.hpp"
#include "spfft/layout.hpp"

#ifdef SPFFT_MPI
#include "spfft/mpi_util.hpp"
#endif

#ifdef SPFFT_OMP
#include <omp.h>
#endif

#include <algorithm>
#include <cassert>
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
  PlanesPlan(IntType dim_x, IntType dim_y, IntType dim_z, std::span<const IntType> indices,
             const Options& opts)
      : PlanesPlan(PlanSetup::make_local(R2C, dim_x, dim_y, dim_z, indices), opts) {}

  PlanesPlan(PlanSetup setup, const Options& opts)
      : PlanLayout(std::move(setup.layout)),
        num_threads_(resolve_num_threads(opts)),
        allocator_(opts.allocator() ? opts.allocator() : default_allocator()),
        scale_(static_cast<T>(scale_factor())),
        rank_stick_counts_(std::move(setup.ranks.stick_counts)) {
    // Reject grids whose buffers cannot have a size in bytes before setting up the FFTs.
    std::ignore = make_batch_layout(1, sizeof(Space), sizeof(Complex));
    simd_lanes_ = simd_complex_lanes<T>();
    init_fft_plans();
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
    // Also fails here already if the workspace of a single transform is too large.
    register_workspace(make_execution(1).ws_bytes);
  }

  void forward(IntType batch_size, const Space* input, Complex* output, ScalingType scaling) {
    // Everything that can fail locally happens before the first collective call, and all ranks
    // agree on its outcome there.
    RankAgreement agreement = transform_agreement(TransformDirection::Forward, batch_size, scaling);
    Execution exec;
    Workspace ws;
    agreement.run([&] {
      exec = make_execution(batch_size);
      check_scaling(scaling);
      if (exec.batch.dense_size > 0 && input == nullptr) {
        throw InputError("SpFFT: input pointer must not be null");
      }
      if (exec.batch.sparse_size > 0 && output == nullptr) {
        throw InputError("SpFFT: output pointer must not be null");
      }
      if (buffers_overlap(input, exec.batch.dense_size * sizeof(Space), output,
                          exec.batch.sparse_size * sizeof(Complex))) {
        throw InputError("SpFFT: input and output buffers must not alias or overlap");
      }
      if (num_global_sticks_ > 0) {
        ws = make_workspace(exec);
      }
    });
    agreement.agree();

    if (num_global_sticks_ == 0) {
      return;
    }

    const bool apply_scaling = (scaling == ScalingType::Full);
    if (!is_distributed_exchange_) {
      forward_local(exec, input, output, apply_scaling, ws);
    } else {
      forward_mpi(exec, input, output, apply_scaling, ws);
    }
  }

  void backward(IntType batch_size, const Complex* input, Space* output, ScalingType scaling) {
    // Everything that can fail locally happens before the first collective call, and all ranks
    // agree on its outcome there.
    RankAgreement agreement =
        transform_agreement(TransformDirection::Backward, batch_size, scaling);
    Execution exec;
    Workspace ws;
    agreement.run([&] {
      exec = make_execution(batch_size);
      check_scaling(scaling);
      if (exec.batch.sparse_size > 0 && input == nullptr) {
        throw InputError("SpFFT: input pointer must not be null");
      }
      if (exec.batch.dense_size > 0 && output == nullptr) {
        throw InputError("SpFFT: output pointer must not be null");
      }
      if (buffers_overlap(input, exec.batch.sparse_size * sizeof(Complex), output,
                          exec.batch.dense_size * sizeof(Space))) {
        throw InputError("SpFFT: input and output buffers must not alias or overlap");
      }
      if (num_global_sticks_ > 0) {
        ws = make_workspace(exec);
      }
    });
    agreement.agree();

    if (num_global_sticks_ == 0) {
      if (exec.batch.dense_size > 0) {
        std::fill_n(output, exec.batch.dense_size, Space{0});
      }
      return;
    }

    const bool apply_scaling = (scaling == ScalingType::Full);
    if (!is_distributed_exchange_) {
      backward_local(exec, input, output, apply_scaling, ws);
    } else {
      backward_mpi(exec, input, output, apply_scaling, ws);
    }
  }

  void backward_multiply_forward(IntType batch_size, const Complex* input, const T* multiplier,
                                 Complex* output, ScalingType scaling) {
    auto agreement =
        transform_agreement(TransformDirection::BackwardMultiplyForward, batch_size, scaling);
    Execution exec;
    Workspace ws;
    agreement.run([&] {
      exec = make_execution(batch_size);
      check_scaling(scaling);
      check_product_buffers(exec.batch, input, multiplier, output);
      if (num_global_sticks_) {
        ws = make_workspace(exec);
      }
    });
    agreement.agree();
    if (!num_global_sticks_) {
      return;
    }

    const bool apply_scaling = (scaling == ScalingType::Full);
    if (!is_distributed_exchange_) {
      backward_multiply_forward_local(exec, input, multiplier, output, apply_scaling, ws);
    } else {
      backward_multiply_forward_mpi(exec, input, multiplier, output, apply_scaling, ws);
    }
  }

  [[nodiscard]] ProcessingUnit processing_unit() const noexcept { return ProcessingUnit::Host; }
  [[nodiscard]] IntType num_threads() const noexcept { return num_threads_; }
  [[nodiscard]] std::optional<IntType> gpu_device_id() const noexcept { return std::nullopt; }
  [[nodiscard]] std::optional<void*> gpu_stream() const noexcept { return std::nullopt; }
  [[nodiscard]] std::optional<bool> gpu_direct() const noexcept { return std::nullopt; }

private:
  // Smallest sticks_t / dense / sparse buffers written with streaming stores.
  static constexpr std::size_t kStreamSticksMinBytes = std::size_t{16} << 20;
  static constexpr std::size_t kStreamDenseMinBytes = std::size_t{64} << 20;
  // Smallest work plane for prefetching strided y-FFT inputs from L3.
  static constexpr std::size_t kPrefetchWorkMinBytes = std::size_t{512} << 10;

  // Transient workspace of a transform, consolidated into a single allocation from the configured
  // Allocator to minimize allocator overhead and avoid glibc mmap fragmentation.
  struct Workspace {
    ScopedBuffer<std::byte> storage;
    Complex* sticks_t = nullptr;   // [dim_z][ld_sticks]
    Complex* space_buf = nullptr;  // distributed exchange buffer
    Complex* works = nullptr;      // per-thread xy work planes
    Complex* simd_buf = nullptr;   // per-thread L1-resident SIMD FFT scratch
  };

  // Position of one part of the workspace.
  struct WorkspacePart {
    std::size_t offset = 0;
    std::size_t bytes = 0;
  };

  // Settings of a transform call that depend on its batch size.
  struct Execution {
    BatchLayout batch;
    bool parallel_batches = false;  // assign whole batches to threads
    IntType batch_workers = 1;      // number of these threads
    std::size_t sticks_stride = 0;  // distance between their slices of sticks_t
    bool stream_sticks = false;
    bool stream_dense = false;
    bool stream_sparse_out = false;
    std::size_t ws_bytes = 0;
    std::size_t ws_align = kHostAlignment;
    WorkspacePart sticks, space, works, simd;
  };

  [[nodiscard]] Workspace make_workspace(const Execution& exec) {
    Workspace ws;
    if (exec.ws_bytes == 0) {
      return ws;
    }
    register_workspace(exec.ws_bytes);
    ws.storage = ScopedBuffer<std::byte>(allocator_, exec.ws_bytes, exec.ws_align);
    const auto pointer_to = [&](const WorkspacePart& part) {
      return part.bytes > 0 ? reinterpret_cast<Complex*>(ws.storage.data() + part.offset) : nullptr;
    };
    ws.sticks_t = pointer_to(exec.sticks);
    ws.space_buf = pointer_to(exec.space);
    ws.works = pointer_to(exec.works);
    ws.simd_buf = pointer_to(exec.simd);
    return ws;
  }

  [[nodiscard]] IntType xy_workers() const noexcept { return std::min(num_threads_, dim_z_local_); }

  // Validates the batch size of a transform call and chooses its settings.
  [[nodiscard]] Execution make_execution(IntType batch_size) const {
    Execution exec;
    exec.batch = make_batch_layout(batch_size, sizeof(Space), sizeof(Complex));
    if (num_global_sticks_ == 0) {
      return exec;
    }
    exec.stream_dense = simd_has_streaming_stores() &&
                        exec.batch.dense_size * sizeof(Space) >= kStreamDenseMinBytes;
    exec.stream_sparse_out = simd_has_streaming_stores() && use_stick_runs_ &&
                             exec.batch.sparse_size * sizeof(Complex) >= kStreamSticksMinBytes;
    // Write sticks_t with streaming stores when it exceeds the caches anyway: this saves reading
    // the lines before writing them, which for lines last held by another core's cache also costs
    // a cross-core transfer. Smaller sticks_t are better kept in cache. Streaming stores of whole
    // cache lines need the padded rows of local plans.
    exec.stream_sticks =
        simd_has_streaming_stores() && !is_distributed_exchange_ && prefetch_sticks_;
    choose_parallel_batches(exec);
    compute_workspace_layout(exec);
    return exec;
  }

  // When a local batch has more parallel work across batches than within either stage, assign
  // whole batches to threads (each with its own sticks_t slice) to eliminate barriers and idle
  // threads on thin grids.
  void choose_parallel_batches(Execution& exec) const {
    exec.batch_workers = std::min(num_threads_, exec.batch.size);
    const IntType workers = exec.batch_workers;
    if (is_distributed_exchange_ || workers <= 1 || num_local_sticks_ == 0 ||
        workers <= std::max(dim_z_, num_blocks())) {
      return;
    }
    constexpr const char* kOverflow = "SpFFT: Stick block size overflow";
    constexpr std::size_t kMaxParallelBatchSticksBytes = std::size_t{64} << 20;
    constexpr std::size_t kElemsPerLine = kHostAlignment / sizeof(Complex);
    const std::size_t sticks_elems = checked_mul(static_cast<std::size_t>(dim_z_),
                                                 static_cast<std::size_t>(ld_sticks_), kOverflow);
    const std::size_t align_elems = (checked_mul(sticks_elems, sizeof(Complex), kOverflow) >= 4096)
                                        ? (4096 / sizeof(Complex))
                                        : kElemsPerLine;
    const std::size_t stride_elems =
        checked_mul(checked_add(sticks_elems, align_elems - 1, kOverflow) / align_elems,
                    align_elems, kOverflow);
    const std::size_t stride_bytes = checked_mul(stride_elems, sizeof(Complex), kOverflow);
    if (stride_bytes <= kMaxParallelBatchSticksBytes / static_cast<std::size_t>(workers)) {
      exec.parallel_batches = true;
      exec.sticks_stride = stride_elems;
      // Each thread immediately consumes its own sticks_t slice: keep it in cache.
      exec.stream_sticks = false;
    }
  }

  void compute_workspace_layout(Execution& exec) const {
    constexpr const char* kOverflow = "SpFFT: Workspace size overflow";
    auto add_part = [&](std::size_t elems, WorkspacePart& part) {
      part.bytes = checked_mul(elems, sizeof(Complex), kOverflow);
      if (part.bytes == 0) {
        return;
      }
      const std::size_t part_align = (part.bytes >= 4096) ? std::size_t{4096} : kHostAlignment;
      exec.ws_align = std::max(exec.ws_align, part_align);
      part.offset = align_up(exec.ws_bytes, part_align);
      exec.ws_bytes = checked_add(part.offset, part.bytes, kOverflow);
    };
    const auto sz = [](IntType v) { return static_cast<std::size_t>(v); };
    if (num_local_sticks_ > 0) {
      add_part(exec.parallel_batches
                   ? checked_mul(sz(exec.batch_workers), exec.sticks_stride, kOverflow)
                   : checked_mul(sz(dim_z_), sz(ld_sticks_), kOverflow),
               exec.sticks);
    }
    if (is_distributed_exchange_) {
      add_part(checked_mul(sz(dim_z_local_), sz(num_global_sticks_), kOverflow), exec.space);
    }
    const IntType work_planes = exec.parallel_batches ? exec.batch_workers : xy_workers();
    add_part(checked_mul(sz(work_planes), work_stride_, kOverflow), exec.works);
    add_part(checked_mul(sz(num_threads_), simd_thread_stride_, kOverflow), exec.simd);
  }

  // Tells the default host memory pool about the largest workspace of this plan so far, which keeps
  // its blocks cached while the plan exists.
  void register_workspace(std::size_t bytes) {
    if (bytes <= pool_user_.workspace_bytes()) {
      return;
    }
    if (const auto default_alloc = default_allocator(); allocator_ == default_alloc) {
      pool_user_ = HostPoolUser(default_alloc->host_pool(), bytes);
    }
  }

  static void check_scaling(ScalingType scaling) {
    if (scaling != ScalingType::None && scaling != ScalingType::Full) {
      throw InputError("SpFFT: Invalid scaling type");
    }
  }

  using Segment = PlaneSegment;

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
    // The work planes of active XY worker threads, in bytes (see make_workspace).
    std::ignore =
        checked_mul(checked_mul(static_cast<std::size_t>(xy_workers()), work_stride_, kOverflow),
                    sizeof(Complex), kOverflow);

    prefetch_work_ = (work_elems * sizeof(Complex) >= kPrefetchWorkMinBytes);

    const std::size_t kV = static_cast<std::size_t>(simd_lanes_);
    std::size_t max_len = 0;
    if (num_local_sticks_ > 0) {
      max_len = std::max(max_len, simd_z_.scratch_length());
    }
    if (dim_z_local_ > 0) {
      max_len = std::max(max_len, simd_y_.scratch_length());
      if constexpr (R2C) {
        max_len = std::max(max_len, simd_x_r2c_.scratch_length());
      } else {
        max_len = std::max(max_len, simd_x_c2c_.scratch_length());
      }
    }
    if (max_len > 0) {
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
  }

  void init_local_z_layout(LocalStickData& local) {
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
    prefetch_sticks_ = sticks_bytes >= kStreamSticksMinBytes;

    // A single cache line of sticks runs directly in L1d without needing an L2 staging block.
    block_size_ = std::min(kMinBlock, std::max<IntType>(1, num_local_sticks_));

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

    if (!use_stick_runs_) {
      entry_offset_ = std::move(local.entry_offset);
      entry_value_ = std::move(local.entry_value);
      entry_z_ = std::move(local.entry_z);
    }
  }

  void init_x_runs_and_segments(const std::vector<std::int64_t>& all_global_sticks,
                                bool keep_stick_segments) {
    if (all_global_sticks.empty()) {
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
      simd_z_ = SimdFftPlanData<T>(dim_z_);
    }

    // X and Y plans (only needed if this rank owns local space-domain xy planes).
    if (dim_z_local_ > 0) {
      simd_y_ = SimdFftPlanData<T>(dim_y_);
      if constexpr (R2C) {
        simd_x_r2c_ = SimdRealFftPlanData<T>(dim_x_);
      } else {
        simd_x_c2c_ = SimdFftPlanData<T>(dim_x_);
      }
    }
  }

  [[nodiscard]] IntType num_blocks() const noexcept {
    return static_cast<IntType>((std::int64_t{num_local_sticks_} + block_size_ - 1) / block_size_);
  }

  [[nodiscard]] IntType block_length(IntType b) const noexcept {
    return std::min(block_size_, num_local_sticks_ - b * block_size_);
  }

  // Complete the omitted mirror sticks on the self-conjugate x columns of a z-plane.
  void plane_symmetry(Complex* work) const noexcept {
    for (const auto& [dst, src] : plane_conj_copies_) {
      work[dst] = std::conj(work[src]);
    }
  }

  template <int Sign>
  void fft_y(Complex* work, Complex* simd_slice) const noexcept {
    simd_fft_y<T>(simd_y_, Sign, work, static_cast<std::size_t>(ld_work_), x_runs_, prefetch_work_,
                  simd_slice, simd_buf_stride_);
  }

  // Order the streaming stores of this thread before later loads of other threads.
  static void stream_fence() noexcept { simd_stream_fence(); }

  [[nodiscard]] SimdZContext<T> make_simd_z_context(const Execution& exec) const noexcept {
    SimdZContext<T> ctx;
    ctx.use_stick_runs = use_stick_runs_;
    ctx.stick_run_offset = stick_run_offset_;
    ctx.stick_runs = stick_runs_;
    ctx.entry_offset = entry_offset_;
    ctx.entry_value = entry_value_;
    ctx.entry_z = entry_z_;
    if constexpr (R2C) {
      ctx.stick_conj_copies = stick_conj_copies_;
    }
    ctx.ld_sticks = static_cast<std::size_t>(ld_sticks_);
    ctx.is_distributed_exchange = is_distributed_exchange_;
    ctx.stream_sticks = exec.stream_sticks;
    ctx.prefetch_sticks = prefetch_sticks_;
    ctx.stream_sparse_out = exec.stream_sparse_out;
    ctx.scale = scale_;
    return ctx;
  }

  void x_bmf(Complex* work, const T* field_plane, Complex* simd_slice) const noexcept {
    if constexpr (R2C) {
      simd_x_bmf_r2c<T>(simd_x_r2c_, dim_y_, work, static_cast<std::size_t>(ld_work_), x_runs_,
                        x_gaps_, field_plane, simd_slice, simd_buf_stride_);
    } else {
      simd_x_bmf_c2c<T>(simd_x_c2c_, dim_y_, work, static_cast<std::size_t>(ld_work_), x_runs_,
                        x_gaps_, field_plane, simd_slice, simd_buf_stride_);
    }
  }

  void run_z_backward_block(const Execution& exec, IntType b, const Complex* batch_in,
                            Complex* simd_slice, Complex* sticks_t,
                            bool apply_scaling) const noexcept {
    const IntType k0 = b * block_size_;
    const IntType len = block_length(b);
    simd_z_backward_block<T>(simd_z_, make_simd_z_context(exec), k0, len, batch_in, sticks_t,
                             apply_scaling, simd_slice, simd_buf_stride_);
  }

  void run_z_forward_block(const Execution& exec, IntType b, const Complex* sticks_t,
                           Complex* simd_slice, Complex* batch_out,
                           bool apply_scaling) const noexcept {
    const IntType k0 = b * block_size_;
    const IntType len = block_length(b);
    simd_z_forward_block<T>(simd_z_, make_simd_z_context(exec), k0, len, sticks_t, batch_out,
                            apply_scaling, simd_slice, simd_buf_stride_);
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

  void pack_local_plane(const Execution& exec, Complex* work, IntType z, Complex* sticks_t,
                        Complex* simd_slice) const noexcept {
    fft_y<-1>(work, simd_slice);
    Complex* row = sticks_t + static_cast<std::size_t>(z) * static_cast<std::size_t>(ld_sticks_);
    if (exec.stream_sticks) {
      simd_pack_segments_stream<T>(row, work, pack_segments_);
    } else {
      for (const auto& seg : pack_segments_) {
        std::copy_n(work + seg.pos, seg.len, row + seg.stick);
      }
    }
  }

  // On targets with one complex lane the backward x-FFTs read whole rows of the work plane (see
  // simd_x_backward_c2c), whose columns without sticks must then be zero. In a backward transform
  // only the x-FFTs read those columns and nothing writes them, so clearing them once per call and
  // thread suffices.
  void clear_work_gaps(Complex* work) const noexcept {
    if (simd_lanes_ != 1 || work == nullptr) {
      return;
    }
    for (IntType y = 0; y < dim_y_; ++y) {
      Complex* row = work + static_cast<std::size_t>(y) * static_cast<std::size_t>(ld_work_);
      for (const auto& [x0, len] : x_gaps_) {
        std::fill_n(row + x0, len, Complex{});
      }
    }
  }

  void x_backward(const Execution& exec, Complex* work, Space* plane_out,
                  Complex* simd_slice) const noexcept {
    if constexpr (R2C) {
      simd_x_backward_r2c<T>(simd_x_r2c_, dim_y_, work, static_cast<std::size_t>(ld_work_), x_runs_,
                             x_gaps_, plane_out, exec.stream_dense, simd_slice, simd_buf_stride_);
    } else {
      simd_x_backward_c2c<T>(simd_x_c2c_, dim_y_, work, static_cast<std::size_t>(ld_work_), x_runs_,
                             x_gaps_, plane_out, exec.stream_dense, simd_slice, simd_buf_stride_);
    }
  }

  void x_forward(const Space* plane_in, Complex* work, Complex* simd_slice) const noexcept {
    if constexpr (R2C) {
      simd_x_forward_r2c<T>(simd_x_r2c_, dim_y_, plane_in, work, static_cast<std::size_t>(ld_work_),
                            x_runs_, simd_slice, simd_buf_stride_);
    } else {
      simd_x_forward_c2c<T>(simd_x_c2c_, dim_y_, plane_in, work, static_cast<std::size_t>(ld_work_),
                            x_runs_, simd_slice, simd_buf_stride_);
    }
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

  void backward_local(const Execution& exec, const Complex* input, Space* output,
                      bool apply_scaling, Workspace& ws) const noexcept {
    Complex* sticks_t = ws.sticks_t;
    Complex* works = ws.works;
    Complex* simd_buf = ws.simd_buf;
    const IntType n_blocks = num_blocks();
    const std::size_t batch_space_stride = static_cast<std::size_t>(dim_z_) * plane_size_;

    if (exec.parallel_batches) {
      [[maybe_unused]] const IntType workers = exec.batch_workers;
#ifdef SPFFT_OMP
#pragma omp parallel if (workers > 1) num_threads(workers)
#endif
      {
        const IntType t = current_thread_id();
        Complex* my_sticks = sticks_t + static_cast<std::size_t>(t) * exec.sticks_stride;
        Complex* work = works + static_cast<std::size_t>(t) * work_stride_;
        Complex* simd_slice = simd_buf + static_cast<std::size_t>(t) * simd_thread_stride_;
        clear_work_gaps(work);

#ifdef SPFFT_OMP
#pragma omp for schedule(static) nowait
#endif
        for (IntType batch = 0; batch < exec.batch.size; ++batch) {
          const Complex* batch_in = input + static_cast<std::size_t>(batch) *
                                                static_cast<std::size_t>(num_local_elements_);
          Space* batch_out = output + static_cast<std::size_t>(batch) * batch_space_stride;
          for (IntType b = 0; b < n_blocks; ++b) {
            run_z_backward_block(exec, b, batch_in, simd_slice, my_sticks, apply_scaling);
          }
          for (IntType z = 0; z < dim_z_; ++z) {
            unpack_local_plane(my_sticks, z, work, simd_slice);
            x_backward(exec, work, batch_out + static_cast<std::size_t>(z) * plane_size_,
                       simd_slice);
          }
        }
        if (exec.stream_dense) {
          stream_fence();
        }
      }
      return;
    }

    const IntType work_planes = xy_workers();

#ifdef SPFFT_OMP
#pragma omp parallel if (num_threads_ > 1) num_threads(num_threads_)
#endif
    {
      const IntType t = current_thread_id();
      Complex* work =
          (t < work_planes) ? (works + static_cast<std::size_t>(t) * work_stride_) : nullptr;
      Complex* simd_slice = simd_buf + static_cast<std::size_t>(t) * simd_thread_stride_;
      clear_work_gaps(work);

      for (IntType batch = 0; batch < exec.batch.size; ++batch) {
        const Complex* batch_in =
            input + static_cast<std::size_t>(batch) * static_cast<std::size_t>(num_local_elements_);
        Space* batch_out = output + static_cast<std::size_t>(batch) * batch_space_stride;

#ifdef SPFFT_OMP
#pragma omp for schedule(static) nowait
#endif
        for (IntType b = 0; b < n_blocks; ++b) {
          run_z_backward_block(exec, b, batch_in, simd_slice, sticks_t, apply_scaling);
        }
        if (exec.stream_sticks) {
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
          x_backward(exec, work, batch_out + static_cast<std::size_t>(z) * plane_size_, simd_slice);
        }
        if (exec.stream_dense) {
          stream_fence();
        }
#ifdef SPFFT_OMP
        if (batch + 1 < exec.batch.size) {
#pragma omp barrier
        }
#endif
      }
    }
  }

  void forward_local(const Execution& exec, const Space* input, Complex* output, bool apply_scaling,
                     Workspace& ws) const noexcept {
    Complex* sticks_t = ws.sticks_t;
    Complex* works = ws.works;
    Complex* simd_buf = ws.simd_buf;
    const IntType n_blocks = num_blocks();
    const std::size_t batch_space_stride = static_cast<std::size_t>(dim_z_) * plane_size_;

    if (exec.parallel_batches) {
      [[maybe_unused]] const IntType workers = exec.batch_workers;
#ifdef SPFFT_OMP
#pragma omp parallel if (workers > 1) num_threads(workers)
#endif
      {
        const IntType t = current_thread_id();
        Complex* my_sticks = sticks_t + static_cast<std::size_t>(t) * exec.sticks_stride;
        Complex* work = works + static_cast<std::size_t>(t) * work_stride_;
        Complex* simd_slice = simd_buf + static_cast<std::size_t>(t) * simd_thread_stride_;

#ifdef SPFFT_OMP
#pragma omp for schedule(static) nowait
#endif
        for (IntType batch = 0; batch < exec.batch.size; ++batch) {
          const Space* batch_in = input + static_cast<std::size_t>(batch) * batch_space_stride;
          Complex* batch_out = output + static_cast<std::size_t>(batch) *
                                            static_cast<std::size_t>(num_local_elements_);
          for (IntType z = 0; z < dim_z_; ++z) {
            x_forward(batch_in + static_cast<std::size_t>(z) * plane_size_, work, simd_slice);
            pack_local_plane(exec, work, z, my_sticks, simd_slice);
          }
          for (IntType b = 0; b < n_blocks; ++b) {
            run_z_forward_block(exec, b, my_sticks, simd_slice, batch_out, apply_scaling);
          }
        }
        if (exec.stream_sparse_out) {
          stream_fence();
        }
      }
      return;
    }

    const IntType work_planes = xy_workers();

#ifdef SPFFT_OMP
#pragma omp parallel if (num_threads_ > 1) num_threads(num_threads_)
#endif
    {
      const IntType t = current_thread_id();
      Complex* work =
          (t < work_planes) ? (works + static_cast<std::size_t>(t) * work_stride_) : nullptr;
      Complex* simd_slice = simd_buf + static_cast<std::size_t>(t) * simd_thread_stride_;

      for (IntType batch = 0; batch < exec.batch.size; ++batch) {
        const Space* batch_in = input + static_cast<std::size_t>(batch) * batch_space_stride;
        Complex* batch_out = output + static_cast<std::size_t>(batch) *
                                          static_cast<std::size_t>(num_local_elements_);

#ifdef SPFFT_OMP
#pragma omp for schedule(static) nowait
#endif
        for (IntType z = 0; z < dim_z_; ++z) {
          x_forward(batch_in + static_cast<std::size_t>(z) * plane_size_, work, simd_slice);
          pack_local_plane(exec, work, z, sticks_t, simd_slice);
        }
        if (exec.stream_sticks) {
          stream_fence();
        }
#ifdef SPFFT_OMP
#pragma omp barrier
#endif

#ifdef SPFFT_OMP
#pragma omp for schedule(static) nowait
#endif
        for (IntType b = 0; b < n_blocks; ++b) {
          run_z_forward_block(exec, b, sticks_t, simd_slice, batch_out, apply_scaling);
        }
        if (exec.stream_sparse_out) {
          stream_fence();
        }
#ifdef SPFFT_OMP
        if (batch + 1 < exec.batch.size) {
#pragma omp barrier
        }
#endif
      }
    }
  }

  void backward_multiply_forward_local(const Execution& exec, const Complex* input,
                                       const T* multiplier, Complex* output, bool apply_scaling,
                                       Workspace& ws) const noexcept {
    Complex* sticks_t = ws.sticks_t;
    Complex* works = ws.works;
    Complex* simd_buf = ws.simd_buf;
    const IntType n_blocks = num_blocks();

    if (exec.parallel_batches) {
      [[maybe_unused]] const IntType workers = exec.batch_workers;
#ifdef SPFFT_OMP
#pragma omp parallel if (workers > 1) num_threads(workers)
#endif
      {
        const IntType t = current_thread_id();
        Complex* my_sticks = sticks_t + static_cast<std::size_t>(t) * exec.sticks_stride;
        Complex* work = works + static_cast<std::size_t>(t) * work_stride_;
        Complex* simd_slice = simd_buf + static_cast<std::size_t>(t) * simd_thread_stride_;

#ifdef SPFFT_OMP
#pragma omp for schedule(static) nowait
#endif
        for (IntType batch = 0; batch < exec.batch.size; ++batch) {
          const auto offset = static_cast<std::size_t>(batch) * num_local_elements_;
          for (IntType b = 0; b < n_blocks; ++b) {
            run_z_backward_block(exec, b, input + offset, simd_slice, my_sticks, false);
          }
          for (IntType z = 0; z < dim_z_; ++z) {
            unpack_local_plane(my_sticks, z, work, simd_slice);
            const T* field = multiplier + static_cast<std::size_t>(z) * plane_size_;
            x_bmf(work, field, simd_slice);
            pack_local_plane(exec, work, z, my_sticks, simd_slice);
          }
          for (IntType b = 0; b < n_blocks; ++b) {
            run_z_forward_block(exec, b, my_sticks, simd_slice, output + offset, apply_scaling);
          }
        }
        if (exec.stream_sparse_out) {
          stream_fence();
        }
      }
      return;
    }

    const IntType work_planes = xy_workers();

#ifdef SPFFT_OMP
#pragma omp parallel if (num_threads_ > 1) num_threads(num_threads_)
#endif
    {
      const IntType t = current_thread_id();
      Complex* work =
          (t < work_planes) ? (works + static_cast<std::size_t>(t) * work_stride_) : nullptr;
      Complex* simd_slice = simd_buf + static_cast<std::size_t>(t) * simd_thread_stride_;

      for (IntType batch = 0; batch < exec.batch.size; ++batch) {
        const auto offset = static_cast<std::size_t>(batch) * num_local_elements_;
#ifdef SPFFT_OMP
#pragma omp for schedule(static) nowait
#endif
        for (IntType b = 0; b < n_blocks; ++b) {
          run_z_backward_block(exec, b, input + offset, simd_slice, sticks_t, false);
        }
        if (exec.stream_sticks) {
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
          const T* field = multiplier + static_cast<std::size_t>(z) * plane_size_;
          x_bmf(work, field, simd_slice);
          pack_local_plane(exec, work, z, sticks_t, simd_slice);
        }
        if (exec.stream_sticks) {
          stream_fence();
        }
#ifdef SPFFT_OMP
#pragma omp barrier
#endif

#ifdef SPFFT_OMP
#pragma omp for schedule(static) nowait
#endif
        for (IntType b = 0; b < n_blocks; ++b) {
          run_z_forward_block(exec, b, sticks_t, simd_slice, output + offset, apply_scaling);
        }
        if (exec.stream_sparse_out) {
          stream_fence();
        }
#ifdef SPFFT_OMP
        if (batch + 1 < exec.batch.size) {
#pragma omp barrier
        }
#endif
      }
    }
  }

  void backward_multiply_forward_mpi(const Execution& exec, const Complex* input,
                                     const T* multiplier, Complex* output, bool apply_scaling,
                                     Workspace& ws) const {
#ifdef SPFFT_MPI
    Complex* sticks = ws.sticks_t;
    Complex* exchange = ws.space_buf;
    Complex* works = ws.works;
    Complex* simd_buf = ws.simd_buf;
    const IntType n_blocks = num_blocks();
    [[maybe_unused]] const IntType workers = xy_workers();

    for (IntType b = 0; b < exec.batch.size; ++b) {
      const auto offset = static_cast<std::size_t>(b) * num_local_elements_;
      if (num_local_sticks_ > 0) {
#ifdef SPFFT_OMP
#pragma omp parallel if (num_threads_ > 1) num_threads(num_threads_)
#endif
        {
          const IntType t = current_thread_id();
          Complex* simd_slice = simd_buf + static_cast<std::size_t>(t) * simd_thread_stride_;
#ifdef SPFFT_OMP
#pragma omp for schedule(static)
#endif
          for (IntType k = 0; k < n_blocks; ++k) {
            run_z_backward_block(exec, k, input + offset, simd_slice, sticks, false);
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
            unpack_mpi_plane(exchange, z, work, simd_slice);
            const T* field = multiplier + static_cast<std::size_t>(z) * plane_size_;
            x_bmf(work, field, simd_slice);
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
          Complex* simd_slice = simd_buf + static_cast<std::size_t>(t) * simd_thread_stride_;
#ifdef SPFFT_OMP
#pragma omp for schedule(static) nowait
#endif
          for (IntType k = 0; k < n_blocks; ++k) {
            run_z_forward_block(exec, k, sticks, simd_slice, output + offset, apply_scaling);
          }
          if (exec.stream_sparse_out) {
            stream_fence();
          }
        }
      }
    }
#else
    (void)exec;
    (void)input;
    (void)multiplier;
    (void)output;
    (void)apply_scaling;
    (void)ws;
#endif
  }

  void backward_mpi(const Execution& exec, const Complex* input, Space* output, bool apply_scaling,
                    Workspace& ws) const {
#ifdef SPFFT_MPI
    Complex* sticks_t = ws.sticks_t;
    Complex* space_buf = ws.space_buf;
    Complex* works = ws.works;
    Complex* simd_buf = ws.simd_buf;
    const IntType n_blocks = num_blocks();
    const IntType workers = xy_workers();
    const std::size_t batch_space_stride = static_cast<std::size_t>(dim_z_local_) * plane_size_;
    std::vector<char> gaps_cleared;
    if (simd_lanes_ == 1 && !x_gaps_.empty() && workers > 0) {
      gaps_cleared.assign(static_cast<std::size_t>(workers), 0);
    }

    for (IntType batch = 0; batch < exec.batch.size; ++batch) {
      if (num_local_sticks_ > 0) {
        const Complex* batch_in =
            input + static_cast<std::size_t>(batch) * static_cast<std::size_t>(num_local_elements_);
#ifdef SPFFT_OMP
#pragma omp parallel if (num_threads_ > 1) num_threads(num_threads_)
#endif
        {
          const IntType t = current_thread_id();
          Complex* simd_slice = simd_buf + static_cast<std::size_t>(t) * simd_thread_stride_;
#ifdef SPFFT_OMP
#pragma omp for schedule(static)
#endif
          for (IntType b = 0; b < n_blocks; ++b) {
            run_z_backward_block(exec, b, batch_in, simd_slice, sticks_t, apply_scaling);
          }
        }
      }

      // Exchange [dim_z][num_local_sticks] -> [src_rank][dim_z_local][num_sticks(src_rank)].
      exchange_planes(sticks_t, space_buf, false);

      if (dim_z_local_ > 0) {
        Space* batch_out = output + static_cast<std::size_t>(batch) * batch_space_stride;
#ifdef SPFFT_OMP
#pragma omp parallel if (workers > 1) num_threads(std::max(1, workers))
#endif
        {
          const IntType t = current_thread_id();
          Complex* work = works + static_cast<std::size_t>(t) * work_stride_;
          Complex* simd_slice = simd_buf + static_cast<std::size_t>(t) * simd_thread_stride_;
          if (!gaps_cleared.empty() && !gaps_cleared[static_cast<std::size_t>(t)]) {
            clear_work_gaps(work);
            gaps_cleared[static_cast<std::size_t>(t)] = 1;
          }
#ifdef SPFFT_OMP
#pragma omp for schedule(static) nowait
#endif
          for (IntType zl = 0; zl < dim_z_local_; ++zl) {
            unpack_mpi_plane(space_buf, zl, work, simd_slice);
            x_backward(exec, work, batch_out + static_cast<std::size_t>(zl) * plane_size_,
                       simd_slice);
          }
          if (exec.stream_dense) {
            stream_fence();
          }
        }
      }
    }
#else
    (void)exec;
    (void)input;
    (void)output;
    (void)apply_scaling;
    (void)ws;
#endif
  }

  void forward_mpi(const Execution& exec, const Space* input, Complex* output, bool apply_scaling,
                   Workspace& ws) const {
#ifdef SPFFT_MPI
    Complex* sticks_t = ws.sticks_t;
    Complex* space_buf = ws.space_buf;
    Complex* works = ws.works;
    Complex* simd_buf = ws.simd_buf;
    const IntType n_blocks = num_blocks();
    [[maybe_unused]] const IntType workers = xy_workers();
    const std::size_t batch_space_stride = static_cast<std::size_t>(dim_z_local_) * plane_size_;

    for (IntType batch = 0; batch < exec.batch.size; ++batch) {
      if (dim_z_local_ > 0) {
        const Space* batch_in = input + static_cast<std::size_t>(batch) * batch_space_stride;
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
          for (IntType zl = 0; zl < dim_z_local_; ++zl) {
            x_forward(batch_in + static_cast<std::size_t>(zl) * plane_size_, work, simd_slice);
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
          Complex* simd_slice = simd_buf + static_cast<std::size_t>(t) * simd_thread_stride_;
#ifdef SPFFT_OMP
#pragma omp for schedule(static) nowait
#endif
          for (IntType b = 0; b < n_blocks; ++b) {
            run_z_forward_block(exec, b, sticks_t, simd_slice, batch_out, apply_scaling);
          }
          if (exec.stream_sparse_out) {
            stream_fence();
          }
        }
      }
    }
#else
    (void)exec;
    (void)input;
    (void)output;
    (void)apply_scaling;
    (void)ws;
#endif
  }

  IntType num_threads_ = 1;
  HostPoolUser pool_user_;  // keeps the default host memory pool cached while the plan exists
  std::shared_ptr<Allocator> allocator_;
  T scale_ = T{1};

  // Number of local z-sticks of each rank (distributed plans only).
  std::vector<IntType> rank_stick_counts_;

  IntType simd_lanes_ = 1;
  IntType block_size_ = 1;
  IntType ld_sticks_ = 0;  // leading dimension of sticks_t
  bool prefetch_sticks_ = false;
  bool prefetch_work_ = false;
  IntType ld_work_ = 0;
  std::size_t work_stride_ = 0;
  std::size_t simd_buf_stride_ = 0;
  std::size_t simd_thread_stride_ = 0;
  // R2C: conjugate copies completing the omitted halves of the self-conjugate sticks (z of local
  // stick k) and the omitted mirror sticks of the self-conjugate x columns of a work plane.
  std::vector<StickConjCopy> stick_conj_copies_;
  std::vector<std::pair<std::size_t, std::size_t>> plane_conj_copies_;  // (dst, src) offsets

  // Stick-major value map for local z-sticks (either run-length encoded or indexed).
  bool use_stick_runs_ = false;
  std::vector<IntType> stick_run_offset_;
  std::vector<StickRun> stick_runs_;
  std::vector<IntType> entry_offset_;
  std::vector<IntType> entry_value_;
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

  SimdFftPlanData<T> simd_z_;
  SimdFftPlanData<T> simd_y_;
  SimdFftPlanData<T> simd_x_c2c_;
  SimdRealFftPlanData<T> simd_x_r2c_;
};

}  // namespace spfft::detail
