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
        // Prepare all FFTW plans for actual pointer alignments before entering parallel regions.
        prepare_forward_plans(input, ws.blocks.data(), ws.works.data(),
                              dense_buffer_size_ / plane_size_);
      }
    });
    agreement.agree();

    if (num_global_sticks_ == 0) {
      return;
    }

    const bool apply_scaling = (scaling == ScalingType::Full);
    if (!is_distributed_exchange_) {
      forward_local(input, output, apply_scaling, ws.sticks_t.data(), ws.blocks.data(),
                    ws.works.data(), ws.x_rows.data());
    } else {
      forward_mpi(input, output, apply_scaling, ws.sticks_t.data(), ws.space_buf.data(),
                  ws.blocks.data(), ws.works.data(), ws.x_rows.data());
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
        // Prepare all FFTW plans for actual pointer alignments before entering parallel regions.
        prepare_backward_plans(output, ws.blocks.data(), ws.works.data(),
                               dense_buffer_size_ / plane_size_);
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
      backward_local(input, output, apply_scaling, ws.sticks_t.data(), ws.blocks.data(),
                     ws.works.data());
    } else {
      backward_mpi(input, output, apply_scaling, ws.sticks_t.data(), ws.space_buf.data(),
                   ws.blocks.data(), ws.works.data());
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
        planes = ScopedBuffer<Space>(allocator_, plane_size_ * workers);
        prepare_backward_plans(planes.data(), ws.blocks.data(), ws.works.data(), workers);
        prepare_forward_plans(planes.data(), ws.blocks.data(), ws.works.data(), workers);
      }
    });
    agreement.agree();
    if (!num_global_sticks_) {
      return;
    }

    auto* sticks = ws.sticks_t.data();
    [[maybe_unused]] auto* exchange = ws.space_buf.data();
    for (IntType b = 0; b < batch_size_; ++b) {
      const auto offset = static_cast<std::size_t>(b) * num_local_elements_;
#ifdef SPFFT_OMP
#pragma omp parallel for if (num_threads_ > 1) num_threads(num_threads_) schedule(static)
#endif
      for (IntType k = 0; k < num_blocks(); ++k) {
        auto* block = ws.blocks.data() + current_thread_id() * block_stride_;
        run_z_backward_block(k, input + offset, block, sticks, false);
      }
#ifdef SPFFT_MPI
      if (is_distributed_exchange_) {
        exchange_planes(sticks, exchange, false);
      }
#endif
      // The forward pass writes the same stick positions the backward pass just read.
      // Each worker needs only one real-space plane, even for a batched transform.
#ifdef SPFFT_OMP
#pragma omp parallel for if (workers > 1) num_threads(std::max(1, workers)) schedule(static)
#endif
      for (IntType z = 0; z < dim_z_local_; ++z) {
        const auto t = current_thread_id();
        auto* work = ws.works.data() + t * work_stride_;
        auto* plane = planes.data() + t * plane_size_;
        // Forward x overwrites unoccupied columns too, so reset them on every plane.
        if (needs_work_zero_) {
          std::fill_n(work, work_stride_, Complex{});
        }
#ifdef SPFFT_MPI
        if (is_distributed_exchange_) {
          unpack_mpi_plane(exchange, z, work);
        } else
#endif
        {
          unpack_local_plane(sticks, z, work);
        }
        plan_x_bwd_.execute_prepared(work, plane);
        const auto* field = multiplier + z * plane_size_;
        for (std::size_t i = 0; i < plane_size_; ++i) {
          plane[i] *= field[i];
        }
        plan_x_fwd_.execute_prepared(plane, work);
#ifdef SPFFT_MPI
        if (is_distributed_exchange_) {
          pack_mpi_plane(work, z, exchange);
        } else
#endif
        {
          pack_local_plane(work, z, sticks);
        }
      }
#ifdef SPFFT_MPI
      if (is_distributed_exchange_) {
        exchange_planes(sticks, exchange, true);
      }
#endif
#ifdef SPFFT_OMP
#pragma omp parallel for if (num_threads_ > 1) num_threads(num_threads_) schedule(static)
#endif
      for (IntType k = 0; k < num_blocks(); ++k) {
        auto* block = ws.blocks.data() + current_thread_id() * block_stride_;
        run_z_forward_block(k, sticks, block, output + offset, scaling == ScalingType::Full);
      }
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
  // Smallest sticks_t written with streaming stores (see init_local_z_layout).
  static constexpr std::size_t kStreamSticksMinBytes = std::size_t{16} << 20;
  // Smallest plane of a C2C forward x-FFT read in row chunks, and the chunk size.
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
      init_fftw_plans();
    });
    agreement.agree();
  }

  // Transient workspace of a transform, allocated from the configured Allocator.
  struct Workspace {
    ScopedBuffer<Complex> sticks_t;   // [dim_z][num_local_sticks]
    ScopedBuffer<Complex> space_buf;  // distributed exchange buffer
    ScopedBuffer<Complex> blocks;     // per-thread z-stick blocks
    ScopedBuffer<Complex> works;      // per-thread xy work planes
    ScopedBuffer<Space> x_rows;       // per-thread row chunks of the forward x-FFT input
  };

  [[nodiscard]] Workspace make_workspace() const {
    Workspace ws;
    ws.sticks_t = ScopedBuffer<Complex>(
        allocator_, num_local_sticks_ > 0
                        ? static_cast<std::size_t>(dim_z_) * static_cast<std::size_t>(ld_sticks_)
                        : 0);
    ws.space_buf =
        ScopedBuffer<Complex>(allocator_, (is_distributed_exchange_ && dim_z_local_ > 0)
                                              ? static_cast<std::size_t>(dim_z_local_) *
                                                    static_cast<std::size_t>(num_global_sticks_)
                                              : 0);
    ws.blocks = ScopedBuffer<Complex>(
        allocator_,
        num_local_sticks_ > 0 ? static_cast<std::size_t>(num_threads_) * block_stride_ : 0);
    ws.works = ScopedBuffer<Complex>(
        allocator_, dim_z_local_ > 0 ? static_cast<std::size_t>(num_threads_) * work_stride_ : 0);
    ws.x_rows = ScopedBuffer<Space>(allocator_,
                                    (dim_z_local_ > 0 && x_chunk_rows_ > 0)
                                        ? static_cast<std::size_t>(num_threads_) * x_rows_stride_
                                        : 0);
    return ws;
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
  }

  void init_local_z_layout(const LocalStickData& local) {
    // Choose block size of ~128 KiB (L2-resident), a multiple of a cache line of sticks, and small
    // enough for thread load balance: the threads write the columns of their blocks into the rows
    // of sticks_t ([dim_z][ld_sticks]), which would otherwise share cache lines. Larger blocks
    // give longer contiguous runs in the rows of sticks_t.
    constexpr IntType kMinBlock = static_cast<IntType>(kHostAlignment / sizeof(Complex));
    static_assert(kMinBlock >= 2 && kMinBlock % 2 == 0);
    const std::size_t bytes_per_stick = static_cast<std::size_t>(dim_z_) * sizeof(Complex);
    IntType bs =
        static_cast<IntType>(std::size_t{128 * 1024} / bytes_per_stick / kMinBlock * kMinBlock);
    bs = std::max<IntType>(kMinBlock, bs);
    if (num_threads_ > 1 && num_local_sticks_ > 0) {
      const auto target =
          static_cast<IntType>(std::int64_t{num_local_sticks_} / (std::int64_t{4} * num_threads_) /
                               kMinBlock * kMinBlock);
      bs = std::max<IntType>(kMinBlock, std::min(bs, target));
    }
    bs = std::min(bs, std::max<IntType>(1, num_local_sticks_));
    const IntType max_bs = std::numeric_limits<IntType>::max() / dim_z_;
    bs = std::min(bs, std::max<IntType>(1, max_bs));
    block_size_ = bs;

    // Local plans pad the rows of sticks_t to whole cache lines, so that each block covers whole
    // lines of a row and no two threads write the same line. Distributed plans exchange unpadded
    // rows.
    ld_sticks_ = num_local_sticks_;
    if (!is_distributed_exchange_) {
      if (num_local_sticks_ > std::numeric_limits<IntType>::max() - kMinBlock) {
        throw InputError("SpFFT: Too many sticks for padded stick buffer");
      }
      ld_sticks_ = (num_local_sticks_ + kMinBlock - 1) / kMinBlock * kMinBlock;
    }

    constexpr const char* kOverflow = "SpFFT: Stick block size overflow";
    const std::size_t block_elems = checked_mul(static_cast<std::size_t>(block_size_),
                                                static_cast<std::size_t>(dim_z_), kOverflow);
    constexpr std::size_t kElemsPerLine = kHostAlignment / sizeof(Complex);
    block_stride_ =
        checked_add(block_elems, kElemsPerLine - 1, kOverflow) / kElemsPerLine * kElemsPerLine;
    // The blocks of all threads and the transposed sticks, in bytes (see make_workspace).
    std::ignore =
        checked_mul(checked_mul(static_cast<std::size_t>(num_threads_), block_stride_, kOverflow),
                    sizeof(Complex), kOverflow);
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

    entry_offset_ = local.entry_offset;
    entry_value_ = local.entry_value;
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

    if constexpr (R2C) {
      // Omitted halves of the self-conjugate sticks: z missing, -z given (as symmetrize_stick of
      // the GPU backends). The self-conjugate z (0 and dim_z / 2) are never completed.
      std::vector<char> present(self_conjugate_local_k_.empty() ? 0
                                                                : static_cast<std::size_t>(dim_z_));
      for (IntType k : self_conjugate_local_k_) {
        std::fill(present.begin(), present.end(), 0);
        for (IntType e = entry_offset_[static_cast<std::size_t>(k)];
             e < entry_offset_[static_cast<std::size_t>(k) + 1]; ++e) {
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

  void init_fftw_plans() {
    if (num_global_sticks_ == 0) {
      return;
    }

    // Z plans (only needed if this rank owns local sticks).
    if (num_local_sticks_ > 0) {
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

    // X and Y plans (only needed if this rank owns local space-domain xy planes).
    if (dim_z_local_ > 0) {
      for (const auto& [x0, xlen] : x_runs_) {
        if (!plan_y_bwd_.contains(xlen)) {
          plan_y_bwd_.emplace(xlen, FlexiblePlan<T>(allocator_, dim_y_, xlen, ld_work_, 1, ld_work_,
                                                    1, FFTW_BACKWARD));
          plan_y_fwd_.emplace(xlen, FlexiblePlan<T>(allocator_, dim_y_, xlen, ld_work_, 1, ld_work_,
                                                    1, FFTW_FORWARD));
        }
        const void* probe = alignment_probe(static_cast<std::size_t>(x0) * sizeof(Complex));
        plan_y_bwd_.at(xlen).prepare(probe, probe);
        plan_y_fwd_.at(xlen).prepare(probe, probe);
      }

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

  // Forward x-FFTs of C2C planes too large to stay in L2 read their input in row chunks copied
  // into a small per-thread buffer: FFTW's strided reads stream poorly from memory, which
  // otherwise makes them up to ~2x slower than the backward x-FFTs. Smaller planes and R2C
  // transforms (half the input bytes) are faster without the copy.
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
    // The buffer and the rows of the work plane are cache line aligned.
    plan_x_fwd_chunk_ = FlexiblePlan<T>(allocator_, FftKind::C2C, dim_x_, x_chunk_rows_, 1, dim_x_,
                                        1, ld_work_, FFTW_FORWARD);
    plan_x_fwd_chunk_.prepare_alignments(/*in_place=*/false, 0, 0);
    if (const IntType tail = dim_y_ % x_chunk_rows_; tail > 0) {
      plan_x_fwd_tail_ = FlexiblePlan<T>(allocator_, FftKind::C2C, dim_x_, tail, 1, dim_x_, 1,
                                         ld_work_, FFTW_FORWARD);
      plan_x_fwd_tail_.prepare_alignments(/*in_place=*/false, 0, 0);
    }
  }

  // Forward x-FFT of a space-domain plane into a work plane (see init_x_forward_chunks).
  void x_forward(const Space* plane, Complex* work, Space* rows) const noexcept {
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
    if (num_local_sticks_ > 0) {
      for (IntType t = 0; t < num_threads_; ++t) {
        const Complex* blk = blocks + static_cast<std::size_t>(t) * block_stride_;
        for (auto& [len, plan] : plan_z_bwd_) {
          plan.prepare(blk, blk);
        }
      }
    }
    if (dim_z_local_ > 0) {
      const std::size_t probe_planes = std::min<std::size_t>(total_planes, 16);
      for (IntType t = 0; t < num_threads_; ++t) {
        const Complex* work = works + static_cast<std::size_t>(t) * work_stride_;
        for (const auto& [x0, xlen] : x_runs_) {
          plan_y_bwd_.at(xlen).prepare(work + x0, work + x0);
        }
        for (std::size_t m = 0; m < probe_planes; ++m) {
          plan_x_bwd_.prepare(work, output + m * plane_size_);
        }
      }
    }
  }

  void prepare_forward_plans(const Space* input, const Complex* blocks, const Complex* works,
                             std::size_t total_planes) {
    if (dim_z_local_ > 0) {
      const std::size_t probe_planes = std::min<std::size_t>(total_planes, 16);
      for (IntType t = 0; t < num_threads_; ++t) {
        const Complex* work = works + static_cast<std::size_t>(t) * work_stride_;
        for (std::size_t m = 0; m < probe_planes; ++m) {
          plan_x_fwd_.prepare(input + m * plane_size_, work);
        }
        for (const auto& [x0, xlen] : x_runs_) {
          plan_y_fwd_.at(xlen).prepare(work + x0, work + x0);
        }
      }
    }
    if (num_local_sticks_ > 0) {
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
    // stick_conj_copies_ is sorted by stick.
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

  void fft_y(const std::map<IntType, FlexiblePlan<T>>& plans, Complex* work) const noexcept {
    for (const auto& [x0, xlen] : x_runs_) {
      plans.at(xlen).execute_prepared(work + x0, work + x0);
    }
  }

  // Copy n elements, with streaming stores if available. dst must be aligned to the element size.
  static void stream_copy(Complex* dst, const Complex* src, IntType n) noexcept {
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
  }

  // Order the streaming stores of this thread before later loads of other threads.
  static void stream_fence() noexcept {
#if defined(__SSE2__)
    _mm_sfence();
#endif
  }

  // Transpose a contiguous z-block [len][dim_z] into the columns of sticks_t [dim_z][ld_sticks].
  void store_block(const Complex* blk, IntType len, Complex* st) const noexcept {
    const std::size_t ld = static_cast<std::size_t>(ld_sticks_);
    const std::size_t dz = static_cast<std::size_t>(dim_z_);
    if (stream_sticks_) {
      // Row by row, so that the streaming stores fill whole cache lines in sequence.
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
          // Blocks start on cache lines, so pairs of elements are 16-byte aligned.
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
      stream_fence();
      return;
    }
    // In cache-line tiles along z.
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

  // Transpose the columns of sticks_t [dim_z][ld_sticks] into a contiguous z-block [len][dim_z].
  void load_block(Complex* blk, IntType len, const Complex* st) const noexcept {
    const std::size_t ld = static_cast<std::size_t>(ld_sticks_);
    const std::size_t dz = static_cast<std::size_t>(dim_z_);
    if (!stream_sticks_) {
      // sticks_t is likely cached: in cache-line tiles along z.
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
    // sticks_t is in memory: row by row, prefetching the short runs of the rows a few rows ahead.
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

  void run_z_backward_block(IntType b, const Complex* batch_in, Complex* blk, Complex* sticks_t,
                            bool apply_scaling) const noexcept {
    const IntType k0 = b * block_size_;
    const IntType len = block_length(b);
    std::fill_n(blk, static_cast<std::size_t>(len) * static_cast<std::size_t>(dim_z_), Complex{});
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
    if constexpr (R2C) {
      stick_symmetry(blk, k0, len);
    }
    plan_z_bwd_.at(len).execute_prepared(blk, blk);
    store_block(blk, len, sticks_t + k0);
  }

  void run_z_forward_block(IntType b, const Complex* sticks_t, Complex* blk, Complex* batch_out,
                           bool apply_scaling) const noexcept {
    const IntType k0 = b * block_size_;
    const IntType len = block_length(b);
    load_block(blk, len, sticks_t + k0);
    plan_z_fwd_.at(len).execute_prepared(blk, blk);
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

  void unpack_local_plane(const Complex* sticks_t, IntType z, Complex* work) const noexcept {
    const Complex* row =
        sticks_t + static_cast<std::size_t>(z) * static_cast<std::size_t>(ld_sticks_);
    for (const auto& seg : segments_) {
      Complex* w = work + seg.pos;
      if (seg.stick < 0) {
        for (IntType i = 0; i < seg.len; ++i) {
          w[i] = Complex{};
        }
      } else {
        const Complex* r = row + seg.stick;
        for (IntType i = 0; i < seg.len; ++i) {
          w[i] = r[i];
        }
      }
    }
    if constexpr (R2C) {
      plane_symmetry(work);
    }
    fft_y(plan_y_bwd_, work);
  }

  void pack_local_plane(Complex* work, IntType z, Complex* sticks_t) const noexcept {
    fft_y(plan_y_fwd_, work);
    Complex* row = sticks_t + static_cast<std::size_t>(z) * static_cast<std::size_t>(ld_sticks_);
    for (const auto& seg : segments_) {
      if (seg.stick < 0) {
        continue;
      }
      const Complex* w = work + seg.pos;
      Complex* r = row + seg.stick;
      if (stream_sticks_) {
        // The segments fill the row in order, so the streaming stores fill whole cache lines.
        stream_copy(r, w, seg.len);
      } else {
        for (IntType i = 0; i < seg.len; ++i) {
          r[i] = w[i];
        }
      }
    }
    if (stream_sticks_) {
      stream_fence();
    }
  }

#ifdef SPFFT_MPI
  void unpack_mpi_plane(const Complex* space_buf, IntType zl, Complex* work) const noexcept {
    const IntType comm_size = comm_->size();
    for (const auto& seg : zero_segments_) {
      Complex* w = work + seg.pos;
      for (IntType i = 0; i < seg.len; ++i) {
        w[i] = Complex{};
      }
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
    fft_y(plan_y_bwd_, work);
  }

  void pack_mpi_plane(Complex* work, IntType zl, Complex* space_buf) const noexcept {
    const IntType comm_size = comm_->size();
    fft_y(plan_y_fwd_, work);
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

  void backward_local(const Complex* input, Space* output, bool apply_scaling, Complex* sticks_t,
                      Complex* blocks, Complex* works) const noexcept {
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

      // Zero stick-less columns once per thread before all batches/planes; x-FFT preserves them.
      if (needs_work_zero_) {
        std::fill_n(work, work_plane_elems, Complex{});
      }

      for (IntType batch = 0; batch < batch_size_; ++batch) {
        const Complex* batch_in =
            input + static_cast<std::size_t>(batch) * static_cast<std::size_t>(num_local_elements_);
        Space* batch_out = output + static_cast<std::size_t>(batch) * batch_space_stride;

#ifdef SPFFT_OMP
#pragma omp for schedule(static)
#endif
        for (IntType b = 0; b < n_blocks; ++b) {
          run_z_backward_block(b, batch_in, blk, sticks_t, apply_scaling);
        }

#ifdef SPFFT_OMP
#pragma omp for schedule(static)
#endif
        for (IntType z = 0; z < dim_z_; ++z) {
          unpack_local_plane(sticks_t, z, work);
          plan_x_bwd_.execute_prepared(work, batch_out + static_cast<std::size_t>(z) * plane_size_);
        }
      }
    }
  }

  void forward_local(const Space* input, Complex* output, bool apply_scaling, Complex* sticks_t,
                     Complex* blocks, Complex* works, Space* x_rows) const noexcept {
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

      for (IntType batch = 0; batch < batch_size_; ++batch) {
        const Space* batch_in = input + static_cast<std::size_t>(batch) * batch_space_stride;
        Complex* batch_out = output + static_cast<std::size_t>(batch) *
                                          static_cast<std::size_t>(num_local_elements_);

#ifdef SPFFT_OMP
#pragma omp for schedule(static)
#endif
        for (IntType z = 0; z < dim_z_; ++z) {
          x_forward(batch_in + static_cast<std::size_t>(z) * plane_size_, work, rows);
          pack_local_plane(work, z, sticks_t);
        }

#ifdef SPFFT_OMP
#pragma omp for schedule(static)
#endif
        for (IntType b = 0; b < n_blocks; ++b) {
          run_z_forward_block(b, sticks_t, blk, batch_out, apply_scaling);
        }
      }
    }
  }

  void backward_mpi(const Complex* input, Space* output, bool apply_scaling, Complex* sticks_t,
                    Complex* space_buf, Complex* blocks, Complex* works) const {
#ifdef SPFFT_MPI
    const IntType n_blocks = num_blocks();
    const std::size_t work_plane_elems =
        static_cast<std::size_t>(dim_y_) * static_cast<std::size_t>(ld_work_);
    const std::size_t batch_space_stride = static_cast<std::size_t>(dim_z_local_) * plane_size_;

    // Zero stick-less columns once before the batch loop, in the work slices of all
    // num_threads_ threads: with dynamic thread teams, a later parallel region can have more
    // threads than this one.
    if (dim_z_local_ > 0 && needs_work_zero_) {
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
#ifdef SPFFT_OMP
#pragma omp for schedule(static)
#endif
          for (IntType b = 0; b < n_blocks; ++b) {
            run_z_backward_block(b, batch_in, blk, sticks_t, apply_scaling);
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
#ifdef SPFFT_OMP
#pragma omp for schedule(static)
#endif
          for (IntType zl = 0; zl < dim_z_local_; ++zl) {
            unpack_mpi_plane(space_buf, zl, work);
            plan_x_bwd_.execute_prepared(work,
                                         batch_out + static_cast<std::size_t>(zl) * plane_size_);
          }
        }
      }
    }
#else
    (void)input;
    (void)output;
    (void)apply_scaling;
    (void)sticks_t;
    (void)space_buf;
    (void)blocks;
    (void)works;
#endif
  }

  void forward_mpi(const Space* input, Complex* output, bool apply_scaling, Complex* sticks_t,
                   Complex* space_buf, Complex* blocks, Complex* works, Space* x_rows) const {
#ifdef SPFFT_MPI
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
#ifdef SPFFT_OMP
#pragma omp for schedule(static)
#endif
          for (IntType zl = 0; zl < dim_z_local_; ++zl) {
            x_forward(batch_in + static_cast<std::size_t>(zl) * plane_size_, work, rows);
            pack_mpi_plane(work, zl, space_buf);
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
#ifdef SPFFT_OMP
#pragma omp for schedule(static)
#endif
          for (IntType b = 0; b < n_blocks; ++b) {
            run_z_forward_block(b, sticks_t, blk, batch_out, apply_scaling);
          }
        }
      }
    }
#else
    (void)input;
    (void)output;
    (void)apply_scaling;
    (void)sticks_t;
    (void)space_buf;
    (void)blocks;
    (void)works;
    (void)x_rows;
#endif
  }

  IntType num_threads_ = 1;
  std::shared_ptr<Allocator> allocator_;
  T scale_ = T{1};

  // Number of local z-sticks of each rank (distributed plans only).
  std::vector<IntType> rank_stick_counts_;

  IntType block_size_ = 1;
  IntType ld_sticks_ = 0;  // leading dimension of sticks_t
  bool stream_sticks_ = false;
  IntType ld_work_ = 0;
  std::size_t block_stride_ = 0;
  std::size_t work_stride_ = 0;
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

  // Stick-major value map for local z-sticks.
  std::vector<IntType> entry_offset_;
  std::vector<IntType> entry_value_;
  std::vector<IntType> entry_local_;

  // XY-plane column runs and segments.
  std::vector<std::pair<IntType, IntType>> x_runs_;
  std::vector<Segment> segments_;       // single-rank: stick runs + zero gaps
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

  // FFTW plans (shared across threads; prepared before parallel regions).
  FlexiblePlan<T> plan_x_bwd_;
  FlexiblePlan<T> plan_x_fwd_;
  // Forward x-FFTs of row chunks (see init_x_forward_chunks); disabled if x_chunk_rows_ == 0.
  FlexiblePlan<T> plan_x_fwd_chunk_;
  FlexiblePlan<T> plan_x_fwd_tail_;
  IntType x_chunk_rows_ = 0;
  std::size_t x_rows_stride_ = 0;
  std::map<IntType, FlexiblePlan<T>> plan_y_bwd_;
  std::map<IntType, FlexiblePlan<T>> plan_y_fwd_;
  std::map<IntType, FlexiblePlan<T>> plan_z_bwd_;
  std::map<IntType, FlexiblePlan<T>> plan_z_fwd_;
};

}  // namespace spfft::detail
