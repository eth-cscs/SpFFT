// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Plan setup shared by all backends: input validation, index parsing, buffer sizes and, for
// distributed plans, the MPI exchange of each rank's z-planes and z-sticks.

#include <spfft/config.h>
#include <spfft/communicator.hpp>
#include <spfft/exceptions.hpp>
#include <spfft/types.hpp>

#include "spfft/allocator_util.hpp"
#include "spfft/indices.hpp"

#ifdef SPFFT_MPI
#include "spfft/access.hpp"
#include "spfft/communicator_impl.hpp"
#include "spfft/mpi_util.hpp"
#endif

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace spfft::detail {

// Whether the byte ranges [a, a + a_bytes) and [b, b + b_bytes) overlap.
[[nodiscard]] inline bool buffers_overlap(const void* a, std::size_t a_bytes, const void* b,
                                          std::size_t b_bytes) noexcept {
  if (a_bytes == 0 || b_bytes == 0) {
    return false;
  }
  // Without forming a + a_bytes or b + b_bytes, which may wrap.
  const auto pa = reinterpret_cast<std::uintptr_t>(a);
  const auto pb = reinterpret_cast<std::uintptr_t>(b);
  return pa < pb ? pb - pa < a_bytes : pa - pb < b_bytes;
}

// SpfftError code of a captured exception.
[[nodiscard]] inline IntType error_code_of(const std::exception_ptr& error) noexcept {
  try {
    std::rethrow_exception(error);
  } catch (const GenericError& e) {
    return e.error_code();
  } catch (const std::bad_alloc&) {
    return SPFFT_MEMORY_ALLOC_ERROR;
  } catch (...) {
    return SPFFT_UNKNOWN_ERROR;
  }
}

class RemoteUnknownError final : public GenericError {
public:
  using GenericError::GenericError;

  SpfftError error_code() const noexcept override { return SPFFT_UNKNOWN_ERROR; }
};

// Throw the exception type of error_code, reporting that operation failed on another MPI rank.
[[noreturn]] inline void throw_error_of_rank(IntType error_code, IntType rank,
                                             const char* operation) {
  const std::string msg =
      std::string("SpFFT: ") + operation + " failed on MPI rank " + std::to_string(rank);
  switch (error_code) {
    case SPFFT_UNKNOWN_ERROR:
      throw RemoteUnknownError(msg);
    case SPFFT_INPUT_ERROR:
      throw InputError(msg);
    case SPFFT_MEMORY_ALLOC_ERROR:
      throw MemoryAllocError(msg);
    case SPFFT_INTERNAL_ERROR:
      throw InternalError(msg);
    case SPFFT_NOT_IMPLEMENTED_ERROR:
      throw NotImplementedError(msg);
    case SPFFT_MPI_ERROR:
      throw MPIError(msg);
    case SPFFT_GPU_ERROR:
      throw GPUError(msg);
    case SPFFT_GPU_FFT_ERROR:
      throw GPUFFTError(msg);
    default:
      throw GenericError(msg);
  }
}

// Keeps the ranks of a distributed transform in step when local work fails on some of them, so
// that no rank waits forever in a collective call the failed ranks never reach.
//
// Local work between collective calls runs through run(), which records the first exception
// instead of throwing it and skips further work once one is recorded. agree() must be called
// before each collective call: if the work failed on any rank, it throws on all ranks, with the
// recorded error where it failed and an error of the same type naming the failed rank elsewhere.
// finish() must be called after the last collective call to rethrow an error recorded since.
// expect_equal() adds a value that the next agree() checks to be equal on all ranks, without
// another collective call.
//
// An inactive agreement (default-constructed: no collective calls follow) runs the work directly.
class RankAgreement {
public:
  RankAgreement() noexcept = default;

#ifdef SPFFT_MPI
  RankAgreement(MPI_Comm comm, const char* operation) noexcept
      : active_(true), comm_(comm), operation_(operation) {}
#endif

  template <typename Fn>
  void run(Fn&& fn) {
    if (!active_) {
      fn();
      return;
    }
    if (error_) {
      return;
    }
    try {
      fn();
    } catch (...) {
      error_ = std::current_exception();
    }
  }

  // The next agree() throws InputError(message) on all ranks if value differs between them (and
  // no rank failed).
  void expect_equal(std::int64_t value, const char* message) noexcept {
    expected_ = value;
    expected_message_ = message;
  }

  void agree() {
    if (!active_) {
      return;
    }
#ifdef SPFFT_MPI
    // One maximum over [key, value, -value]: key = code * 2^32 + (2^31 - 1 - rank), so the largest
    // key has the largest error code (codes are non-negative) and, among equal codes, the lowest
    // rank; the value is equal on all ranks if its maximum is minus the maximum of -value.
    constexpr std::int64_t kRankMask = 0x7fffffff;
    int rank = 0;
    mpi_check(MPI_Comm_rank(comm_, &rank), "MPI_Comm_rank");
    const std::int64_t code = error_ ? error_code_of(error_) : int{SPFFT_SUCCESS};
    const std::int64_t value = expected_.value_or(0);
    const std::int64_t local[3] = {code * (std::int64_t{1} << 32) + (kRankMask - rank), value,
                                   -value};
    std::int64_t global[3] = {};
    mpi_check(MPI_Allreduce(local, global, 3, MPI_INT64_T, MPI_MAX, comm_), "MPI_Allreduce");
    const bool check_equal = expected_.has_value();
    expected_.reset();
    finish();
    const auto global_code = static_cast<IntType>(global[0] >> 32);
    if (global_code != SPFFT_SUCCESS) {
      throw_error_of_rank(global_code, static_cast<IntType>(kRankMask - (global[0] & kRankMask)),
                          operation_);
    }
    if (check_equal && global[1] != -global[2]) {
      throw InputError(expected_message_);
    }
#endif
  }

  // Calls agree(), which throws, if the work already failed on this rank. Must be called before
  // choosing the following agree() calls by a value that is invalid after a failure, such as the
  // number of batches. It matches the first agree() of the other ranks.
  void agree_if_failed() {
    if (error_) {
      agree();
    }
  }

  void finish() {
    if (error_) {
      std::rethrow_exception(std::exchange(error_, nullptr));
    }
  }

private:
  bool active_ = false;
  std::exception_ptr error_;
  std::optional<std::int64_t> expected_;
  const char* expected_message_ = "";
#ifdef SPFFT_MPI
  MPI_Comm comm_ = MPI_COMM_NULL;
  const char* operation_ = "";
#endif
};

struct PlanSetup;

// Batch size of a transform call and the resulting buffer sizes in elements.
struct BatchLayout {
  IntType size = 0;
  std::size_t dense_size = 0;   // size * local_grid_size
  std::size_t sparse_size = 0;  // size * num_local_elements
};

// Grid dimensions, element counts and buffer sizes of a plan. Backends derive from this class,
// which provides the corresponding getters of Plan3DSparseC2C / Plan3DSparseR2C.
class PlanLayout {
public:
  [[nodiscard]] IntType dim_x() const noexcept { return dim_x_; }
  [[nodiscard]] IntType dim_y() const noexcept { return dim_y_; }
  [[nodiscard]] IntType dim_z() const noexcept { return dim_z_; }
  [[nodiscard]] IntType dim_z_local() const noexcept { return dim_z_local_; }
  [[nodiscard]] IntType local_z_offset() const noexcept { return local_z_offset_; }
  [[nodiscard]] IntType num_local_elements() const noexcept { return num_local_elements_; }
  [[nodiscard]] std::int64_t num_global_elements() const noexcept { return num_global_elements_; }
  [[nodiscard]] std::size_t dense_buffer_size(IntType batch_size) const {
    return make_batch_layout(batch_size).dense_size;
  }
  [[nodiscard]] std::size_t sparse_buffer_size(IntType batch_size) const {
    return make_batch_layout(batch_size).sparse_size;
  }
  [[nodiscard]] std::optional<Communicator> communicator() const noexcept { return comm_; }

protected:
  // Validates batch_size and computes the buffer sizes. Also checks that the buffers have a size in
  // bytes, for elements of space_bytes (dense) and complex_bytes (sparse) bytes.
  [[nodiscard]] BatchLayout make_batch_layout(IntType batch_size, std::size_t space_bytes = 1,
                                              std::size_t complex_bytes = 1) const {
    if (batch_size < 1) {
      throw InputError("SpFFT: batch_size must be >= 1");
    }
    constexpr const char* kDense = "SpFFT: Dense buffer size overflow";
    constexpr const char* kSparse = "SpFFT: Sparse buffer size overflow";
    const auto count = static_cast<std::size_t>(batch_size);
    BatchLayout batch;
    batch.size = batch_size;
    batch.dense_size = checked_mul(count, local_grid_size_, kDense);
    batch.sparse_size = checked_mul(count, static_cast<std::size_t>(num_local_elements_), kSparse);
    std::ignore = checked_mul(batch.dense_size, space_bytes, kDense);
    std::ignore = checked_mul(batch.sparse_size, complex_bytes, kSparse);
    return batch;
  }

  template <SupportedFloat T>
  void check_product_buffers(const BatchLayout& batch, const std::complex<T>* input,
                             const T* multiplier, std::complex<T>* output) const {
    const auto sparse = batch.sparse_size * sizeof(std::complex<T>);
    const auto field = local_grid_size_ * sizeof(T);
    if ((sparse && (!input || !output)) || (field && !multiplier)) {
      throw InputError("SpFFT: Non-empty buffers must not be null");
    }
    if (buffers_overlap(input, sparse, output, sparse) ||
        buffers_overlap(input, sparse, multiplier, field) ||
        buffers_overlap(output, sparse, multiplier, field)) {
      throw InputError("SpFFT: input, multiplier and output must not overlap");
    }
  }

  enum class TransformDirection { Forward, Backward, BackwardMultiplyForward };

  // Agreement between the ranks for a transform (see RankAgreement). Active for
  // plans that exchange data between ranks, also when they have no sticks at all, so that a
  // failure on one rank fails the transform on all.
  [[nodiscard]] RankAgreement transform_agreement([[maybe_unused]] TransformDirection direction,
                                                  [[maybe_unused]] IntType batch_size,
                                                  [[maybe_unused]] ScalingType scaling) const {
#ifdef SPFFT_MPI
    if (is_distributed_exchange_) {
      RankAgreement agreement(Access::impl(*comm_)->comm, "Distributed transform");
      // The operation is in [0, 6), so each combination has its own value.
      const int operation =
          static_cast<int>(direction) * 2 + (scaling == ScalingType::Full ? 1 : 0);
      agreement.expect_equal(
          static_cast<std::int64_t>(batch_size) * 6 + operation,
          "SpFFT: Batch size, transform direction or scaling differs between MPI ranks");
      return agreement;
    }
#endif
    return {};
  }

  // Normalization factor 1 / (dim_x * dim_y * dim_z) for scaled transforms.
  [[nodiscard]] double scale_factor() const noexcept {
    return 1.0 / (static_cast<double>(plane_size_) * static_cast<double>(dim_z_));
  }

  IntType dim_x_ = 0;
  IntType dim_x_freq_ = 0;  // dim_x / 2 + 1 for R2C, dim_x for C2C
  IntType dim_y_ = 0;
  IntType dim_z_ = 0;
  IntType dim_z_local_ = 0;
  IntType local_z_offset_ = 0;
  IntType num_local_elements_ = 0;
  std::int64_t num_global_elements_ = 0;
  IntType num_local_sticks_ = 0;
  IntType num_global_sticks_ = 0;
  std::size_t plane_size_ = 0;            // dim_x * dim_y
  std::size_t freq_plane_size_ = 0;       // dim_x_freq * dim_y
  std::size_t local_grid_size_ = 0;       // dim_z_local * plane_size
  std::size_t local_freq_grid_size_ = 0;  // dim_z_local * freq_plane_size
  std::optional<Communicator> comm_;
  // R2C: local indices of the self-conjugate sticks (see LocalStickData::self_conjugate_sticks).
  std::vector<IntType> self_conjugate_local_k_;
  // True for a distributed plan on more than one rank, where data is exchanged between ranks.
  bool is_distributed_exchange_ = false;

private:
  friend struct PlanSetup;

  void init_dims(bool r2c, IntType dim_x, IntType dim_y, IntType dim_z, IntType dim_z_local) {
    if (dim_x < 1 || dim_y < 1 || dim_z < 1) {
      throw InputError("SpFFT: Grid dimensions must be >= 1");
    }
    if (dim_z_local < 0) {
      throw InputError("SpFFT: dim_z_local must be >= 0");
    }
    dim_x_ = dim_x;
    dim_x_freq_ = r2c ? (dim_x / 2 + 1) : dim_x;
    dim_y_ = dim_y;
    dim_z_ = dim_z;
    dim_z_local_ = dim_z_local;
  }

  void init_local_counts(const LocalStickData& local) {
    num_local_elements_ = local.num_elements;
    num_local_sticks_ = local.num_sticks;
    self_conjugate_local_k_ = local.self_conjugate_sticks;
  }

  void init_grid_sizes() {
    const auto sz = [](IntType v) { return static_cast<std::size_t>(v); };
    plane_size_ = checked_mul(sz(dim_x_), sz(dim_y_), "SpFFT: Grid plane size overflow");
    freq_plane_size_ =
        checked_mul(sz(dim_x_freq_), sz(dim_y_), "SpFFT: Frequency plane size overflow");
    local_grid_size_ =
        checked_mul(sz(dim_z_local_), plane_size_, "SpFFT: Local grid size overflow");
    local_freq_grid_size_ =
        checked_mul(sz(dim_z_local_), freq_plane_size_, "SpFFT: Frequency grid size overflow");
  }
};

// How z-planes and z-sticks are distributed across the ranks of a distributed plan.
struct RankDistribution {
  std::vector<IntType> z_per_rank;    // number of local z-planes of each rank
  std::vector<IntType> z_offsets;     // first z-plane of each rank
  std::vector<IntType> stick_counts;  // number of local z-sticks of each rank
  // Only set when the plan exchanges data between ranks:
  std::vector<int> stick_displs;             // offset of each rank's sticks in sticks_by_rank
  std::vector<std::int64_t> sticks_by_rank;  // row-major stick keys of all ranks, by rank
  std::vector<std::int64_t> sorted_sticks;   // sticks_by_rank sorted ascending
};

// Result of the backend-independent plan setup. Backends build their execution data from it.
struct PlanSetup {
  PlanLayout layout;
  LocalStickData local;
  RankDistribution ranks;  // empty for local plans

  [[nodiscard]] static PlanSetup make_local(bool r2c, IntType dim_x, IntType dim_y, IntType dim_z,
                                            std::span<const IntType> indices) {
    PlanSetup setup;
    PlanLayout& layout = setup.layout;
    layout.init_dims(r2c, dim_x, dim_y, dim_z, dim_z);
    setup.local = parse_local_indices(r2c, dim_x, dim_y, dim_z, indices);
    layout.init_local_counts(setup.local);
    layout.num_global_elements_ = static_cast<std::int64_t>(setup.local.num_elements);
    layout.num_global_sticks_ = setup.local.num_sticks;
    layout.init_grid_sizes();
    return setup;
  }

  [[nodiscard]] static PlanSetup make_distributed(
      [[maybe_unused]] bool r2c, [[maybe_unused]] const Communicator& comm,
      [[maybe_unused]] IntType dim_x, [[maybe_unused]] IntType dim_y,
      [[maybe_unused]] IntType dim_z, [[maybe_unused]] IntType dim_z_local,
      [[maybe_unused]] std::span<const IntType> indices) {
#ifndef SPFFT_MPI
    throw NotImplementedError("SpFFT: Library was built without MPI support");
#else
    PlanSetup setup;
    PlanLayout& layout = setup.layout;
    RankDistribution& ranks = setup.ranks;

    const MPI_Comm mpi_comm = Access::impl(comm)->comm;
    const IntType comm_rank = comm.rank();
    const IntType comm_size = comm.size();
    const auto num_ranks = static_cast<std::size_t>(comm_size);

    using RankParams = std::array<IntType, 6>;
    static_assert(sizeof(RankParams) == 6 * sizeof(IntType));

    // Allocate the receive buffer before agreeing to enter Allgather.
    RankAgreement agreement(mpi_comm, "Distributed plan creation");
    std::vector<RankParams> all_params;
    agreement.run([&] {
      layout.init_dims(r2c, dim_x, dim_y, dim_z, dim_z_local);
      layout.comm_ = comm;
      setup.local = parse_local_indices(r2c, dim_x, dim_y, dim_z, indices);
      layout.init_local_counts(setup.local);
      all_params.resize(num_ranks);
    });
    agreement.agree();
    const RankParams local_params{
        dim_x, dim_y, dim_z, dim_z_local, layout.num_local_sticks_, layout.num_local_elements_};
    mpi_check(MPI_Allgather(local_params.data(), 6, MPI_INT32_T, all_params.data(), 6, MPI_INT32_T,
                            mpi_comm),
              "MPI_Allgather");

    std::vector<int> stick_counts_int;
    agreement.run([&] {
      std::int64_t total_z = 0;
      std::int64_t total_sticks = 0;
      std::int64_t total_elems = 0;
      ranks.z_per_rank.resize(num_ranks);
      ranks.z_offsets.resize(num_ranks);
      ranks.stick_counts.resize(num_ranks);

      for (std::size_t r = 0; r < num_ranks; ++r) {
        const auto& p = all_params[r];
        if (p[0] != dim_x || p[1] != dim_y || p[2] != dim_z) {
          throw InputError("SpFFT: Distributed plan parameters mismatch across MPI ranks");
        }
        if (total_z > dim_z) {
          throw InputError("SpFFT: Sum of dim_z_local across MPI ranks must equal dim_z");
        }
        ranks.z_offsets[r] = static_cast<IntType>(total_z);
        ranks.z_per_rank[r] = p[3];
        ranks.stick_counts[r] = p[4];
        total_z += p[3];
        total_sticks += p[4];
        total_elems += p[5];
      }

      if (total_z != dim_z) {
        throw InputError("SpFFT: Sum of dim_z_local across MPI ranks must equal dim_z");
      }
      const std::int64_t max_possible_sticks =
          static_cast<std::int64_t>(layout.dim_x_freq_) * static_cast<std::int64_t>(dim_y);
      if (total_sticks > max_possible_sticks) {
        throw InputError("SpFFT: Total z-stick count exceeds grid plane size");
      }
      if (total_sticks > static_cast<std::int64_t>(std::numeric_limits<IntType>::max())) {
        throw InputError("SpFFT: Total z-stick count exceeds IntType range");
      }

      layout.local_z_offset_ = ranks.z_offsets[static_cast<std::size_t>(comm_rank)];
      layout.num_global_sticks_ = static_cast<IntType>(total_sticks);
      layout.num_global_elements_ = total_elems;
      layout.init_grid_sizes();

      layout.is_distributed_exchange_ = comm_size > 1;
      if (!layout.is_distributed_exchange_) {
        return;
      }

      // Gather all ranks' stick coordinates (each rank's sticks are sorted ascending by
      // y * dim_x_freq + x).
      stick_counts_int.resize(num_ranks);
      ranks.stick_displs.resize(num_ranks);
      int disp = 0;
      for (std::size_t r = 0; r < num_ranks; ++r) {
        stick_counts_int[r] = static_cast<int>(ranks.stick_counts[r]);
        ranks.stick_displs[r] = disp;
        disp += stick_counts_int[r];
      }

      ranks.sticks_by_rank.resize(static_cast<std::size_t>(layout.num_global_sticks_));
    });
    agreement.agree();
    if (!layout.is_distributed_exchange_) {
      return setup;
    }
    // num_global_sticks_ is the same on all ranks: they all skip the gather of no sticks.
    if (layout.num_global_sticks_ > 0) {
      // A distinct dummy for an empty send buffer: MPI rejects aliased send and receive buffers.
      std::int64_t dummy_stick = 0;
      const std::int64_t* send_sticks =
          setup.local.sticks_row_major.empty() ? &dummy_stick : setup.local.sticks_row_major.data();
      mpi_check(MPI_Allgatherv(send_sticks, static_cast<int>(layout.num_local_sticks_), MPI_INT64_T,
                               ranks.sticks_by_rank.data(), stick_counts_int.data(),
                               ranks.stick_displs.data(), MPI_INT64_T, mpi_comm),
                "MPI_Allgatherv");
    }

    // Check that no (x, y) stick column is split across ranks. The sticks are equal on all ranks,
    // but the copy may fail to allocate on one only.
    agreement.run([&] {
      ranks.sorted_sticks = ranks.sticks_by_rank;
      std::sort(ranks.sorted_sticks.begin(), ranks.sorted_sticks.end());
      if (std::adjacent_find(ranks.sorted_sticks.begin(), ranks.sorted_sticks.end()) !=
          ranks.sorted_sticks.end()) {
        throw InputError("SpFFT: Frequency (x, y) column is split across multiple MPI ranks");
      }
    });
    agreement.agree();

    return setup;
#endif
  }
};

}  // namespace spfft::detail
