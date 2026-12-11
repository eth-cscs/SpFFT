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
#include <cassert>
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

// Throw the exception type of error_code, reporting that operation failed on another MPI rank.
[[noreturn]] inline void throw_error_of_rank(IntType error_code, IntType rank,
                                             const char* operation) {
  const std::string msg =
      std::string("SpFFT: ") + operation + " failed on MPI rank " + std::to_string(rank);
  switch (error_code) {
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
  void expect_equal(int value, const char* message) noexcept {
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

  void finish() {
    if (error_) {
      std::rethrow_exception(std::exchange(error_, nullptr));
    }
  }

private:
  bool active_ = false;
  std::exception_ptr error_;
  std::optional<int> expected_;
  const char* expected_message_ = "";
#ifdef SPFFT_MPI
  MPI_Comm comm_ = MPI_COMM_NULL;
  const char* operation_ = "";
#endif
};

struct PlanSetup;

// Grid dimensions, element counts and buffer sizes of a plan. Backends derive from this class,
// which provides the corresponding getters of PlanC2C / PlanR2C.
class PlanLayout {
public:
  [[nodiscard]] IntType batch_size() const noexcept { return batch_size_; }
  [[nodiscard]] IntType dim_x() const noexcept { return dim_x_; }
  [[nodiscard]] IntType dim_y() const noexcept { return dim_y_; }
  [[nodiscard]] IntType dim_z() const noexcept { return dim_z_; }
  [[nodiscard]] IntType dim_z_local() const noexcept { return dim_z_local_; }
  [[nodiscard]] IntType local_z_offset() const noexcept { return local_z_offset_; }
  [[nodiscard]] IntType num_local_elements() const noexcept { return num_local_elements_; }
  [[nodiscard]] std::int64_t num_global_elements() const noexcept { return num_global_elements_; }
  [[nodiscard]] std::size_t dense_buffer_size() const noexcept { return dense_buffer_size_; }
  [[nodiscard]] std::size_t sparse_buffer_size() const noexcept { return sparse_buffer_size_; }
  [[nodiscard]] std::optional<Communicator> communicator() const noexcept { return comm_; }
  [[nodiscard]] ExponentSign sparse_to_dense_sign() const noexcept { return sparse_to_dense_sign_; }

protected:
  // Check that the buffers have a size in bytes, for elements of space_bytes (dense) and
  // complex_bytes (sparse) bytes. Engines call it in their creation agreement.
  void check_buffer_bytes(std::size_t space_bytes, std::size_t complex_bytes) const {
    std::ignore = checked_mul(dense_buffer_size_, space_bytes, "SpFFT: Dense buffer size overflow");
    std::ignore =
        checked_mul(sparse_buffer_size_, complex_bytes, "SpFFT: Sparse buffer size overflow");
  }

  // Agreement between the ranks for a transform named operation (see RankAgreement). Active for
  // plans that exchange data between ranks, also when they have no sticks at all, so that a
  // failure on one rank fails the transform on all.
  [[nodiscard]] RankAgreement transform_agreement([[maybe_unused]] const char* operation) const {
#ifdef SPFFT_MPI
    if (is_distributed_exchange_) {
      return RankAgreement(Access::impl(*comm_)->comm, operation);
    }
#endif
    return {};
  }

  // Agreement between the ranks on the rank-local steps of plan creation after make_distributed
  // (see RankAgreement), so that a failure on one rank fails the creation on all ranks. Active
  // only for plans that exchange data between ranks.
  [[nodiscard]] RankAgreement creation_agreement() const {
#ifdef SPFFT_MPI
    if (is_distributed_exchange_) {
      return RankAgreement(Access::impl(*comm_)->comm, "Distributed plan creation");
    }
#endif
    return {};
  }

  // Normalization factor 1 / (dim_x * dim_y * dim_z) for scaled transforms.
  [[nodiscard]] double scale_factor() const noexcept {
    return 1.0 / (static_cast<double>(plane_size_) * static_cast<double>(dim_z_));
  }

  IntType batch_size_ = 0;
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
  std::size_t dense_buffer_size_ = 0;     // batch_size * local_grid_size
  std::size_t sparse_buffer_size_ = 0;    // batch_size * num_local_elements
  std::optional<Communicator> comm_;
  // R2C: local indices of the self-conjugate sticks (see LocalStickData::self_conjugate_sticks).
  std::vector<IntType> self_conjugate_local_k_;
  // Exponent sign of the sparse-to-dense transform. The backends always transform with +1 from
  // sparse to dense; Negative is realized by mirroring the sparse indices (see
  // parse_local_indices). Inside the backends, "backward"/"bwd" therefore names the +1 FFTs of
  // the sparse-to-dense transform and "forward"/"fwd" the -1 FFTs of dense-to-sparse.
  ExponentSign sparse_to_dense_sign_ = ExponentSign::Positive;
  // True for a distributed plan on more than one rank, where data is exchanged between ranks.
  bool is_distributed_exchange_ = false;

private:
  friend struct PlanSetup;

  void init_dims(bool r2c, ExponentSign sign, IntType batch_size, IntType dim_x, IntType dim_y,
                 IntType dim_z, IntType dim_z_local) {
    if (sign != ExponentSign::Positive && sign != ExponentSign::Negative) {
      throw InputError("SpFFT: Invalid exponent sign");
    }
    assert(!r2c || sign == ExponentSign::Positive);
    if (batch_size < 1) {
      throw InputError("SpFFT: batch_size must be >= 1");
    }
    if (dim_x < 1 || dim_y < 1 || dim_z < 1) {
      throw InputError("SpFFT: Grid dimensions must be >= 1");
    }
    if (dim_z_local < 0) {
      throw InputError("SpFFT: dim_z_local must be >= 0");
    }
    sparse_to_dense_sign_ = sign;
    batch_size_ = batch_size;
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

  void init_buffer_sizes() {
    const auto sz = [](IntType v) { return static_cast<std::size_t>(v); };
    plane_size_ = checked_mul(sz(dim_x_), sz(dim_y_), "SpFFT: Grid plane size overflow");
    freq_plane_size_ =
        checked_mul(sz(dim_x_freq_), sz(dim_y_), "SpFFT: Frequency plane size overflow");
    local_grid_size_ =
        checked_mul(sz(dim_z_local_), plane_size_, "SpFFT: Local grid size overflow");
    local_freq_grid_size_ =
        checked_mul(sz(dim_z_local_), freq_plane_size_, "SpFFT: Frequency grid size overflow");
    dense_buffer_size_ =
        checked_mul(sz(batch_size_), local_grid_size_, "SpFFT: Dense buffer size overflow");
    sparse_buffer_size_ =
        checked_mul(sz(batch_size_), sz(num_local_elements_), "SpFFT: Sparse buffer size overflow");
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

  // sign is the exponent sign of the sparse-to-dense transform; R2C plans require Positive.
  [[nodiscard]] static PlanSetup make_local(bool r2c, ExponentSign sign, IntType batch_size,
                                            IntType dim_x, IntType dim_y, IntType dim_z,
                                            std::span<const IntType> indices) {
    PlanSetup setup;
    PlanLayout& layout = setup.layout;
    layout.init_dims(r2c, sign, batch_size, dim_x, dim_y, dim_z, dim_z);
    setup.local =
        parse_local_indices(r2c, sign == ExponentSign::Negative, dim_x, dim_y, dim_z, indices);
    layout.init_local_counts(setup.local);
    layout.num_global_elements_ = static_cast<std::int64_t>(setup.local.num_elements);
    layout.num_global_sticks_ = setup.local.num_sticks;
    layout.init_buffer_sizes();
    return setup;
  }

  [[nodiscard]] static PlanSetup make_distributed(
      [[maybe_unused]] bool r2c, [[maybe_unused]] ExponentSign sign,
      [[maybe_unused]] const Communicator& comm, [[maybe_unused]] IntType batch_size,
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

    // Validate the local arguments and indices. A failure must not skip the collective calls
    // below, or the other ranks would wait in them forever: it is recorded and reported to all
    // ranks through the parameter exchange instead.
    std::exception_ptr local_error;
    IntType local_status = SPFFT_SUCCESS;
    try {
      layout.init_dims(r2c, sign, batch_size, dim_x, dim_y, dim_z, dim_z_local);
      layout.comm_ = comm;
      setup.local =
          parse_local_indices(r2c, sign == ExponentSign::Negative, dim_x, dim_y, dim_z, indices);
      layout.init_local_counts(setup.local);
    } catch (...) {
      local_error = std::current_exception();
      local_status = error_code_of(local_error);
    }

    // Gather per-rank status and scalar parameters and validate consistency across all ranks.
    struct RankParams {
      IntType status;  // SpfftError of the local validation
      IntType sign;
      IntType batch_size;
      IntType dim_x;
      IntType dim_y;
      IntType dim_z;
      IntType dim_z_local;
      IntType num_local_sticks;
      IntType num_local_elements;
    };

    const RankParams local_params{local_status,
                                  static_cast<IntType>(sign),
                                  batch_size,
                                  dim_x,
                                  dim_y,
                                  dim_z,
                                  dim_z_local,
                                  layout.num_local_sticks_,
                                  layout.num_local_elements_};
    std::vector<RankParams> all_params(num_ranks);
    MpiDatatypeHandle param_type = MpiDatatypeHandle::create_contiguous(9, MPI_INT32_T);
    mpi_check(MPI_Allgather(&local_params, 1, param_type.get(), all_params.data(), 1,
                            param_type.get(), mpi_comm),
              "MPI_Allgather");

    // Fail on all ranks if any rank failed: with its own error where it failed, and with an error
    // of the same type naming the first failed rank elsewhere.
    if (local_error) {
      std::rethrow_exception(local_error);
    }
    for (std::size_t r = 0; r < num_ranks; ++r) {
      if (all_params[r].status != SPFFT_SUCCESS) {
        throw_error_of_rank(all_params[r].status, static_cast<IntType>(r),
                            "Distributed plan creation");
      }
    }

    std::int64_t total_z = 0;
    std::int64_t total_sticks = 0;
    std::int64_t total_elems = 0;
    ranks.z_per_rank.resize(num_ranks);
    ranks.z_offsets.resize(num_ranks);
    ranks.stick_counts.resize(num_ranks);

    for (std::size_t r = 0; r < num_ranks; ++r) {
      const auto& p = all_params[r];
      if (p.sign != local_params.sign || p.batch_size != batch_size || p.dim_x != dim_x ||
          p.dim_y != dim_y || p.dim_z != dim_z) {
        throw InputError("SpFFT: Distributed plan parameters mismatch across MPI ranks");
      }
      ranks.z_offsets[r] = static_cast<IntType>(total_z);
      ranks.z_per_rank[r] = p.dim_z_local;
      ranks.stick_counts[r] = p.num_local_sticks;
      total_z += p.dim_z_local;
      total_sticks += p.num_local_sticks;
      total_elems += p.num_local_elements;
    }

    if (total_z != dim_z) {
      throw InputError("SpFFT: Sum of dim_z_local across MPI ranks must equal dim_z");
    }
    const std::int64_t max_possible_sticks =
        static_cast<std::int64_t>(layout.dim_x_freq_) * static_cast<std::int64_t>(dim_y);
    if (total_sticks > max_possible_sticks ||
        total_sticks > static_cast<std::int64_t>(std::numeric_limits<IntType>::max())) {
      throw InputError("SpFFT: Total z-stick count exceeds grid plane size");
    }

    // The buffer sizes depend on rank-local counts. Check them for the largest counts of any rank
    // first, so that an overflow throws on all ranks rather than only on one before the next
    // collective call.
    {
      PlanLayout largest = layout;
      for (const auto& p : all_params) {
        largest.dim_z_local_ = std::max(largest.dim_z_local_, p.dim_z_local);
        largest.num_local_elements_ = std::max(largest.num_local_elements_, p.num_local_elements);
      }
      largest.init_buffer_sizes();
    }

    layout.local_z_offset_ = ranks.z_offsets[static_cast<std::size_t>(comm_rank)];
    layout.num_global_sticks_ = static_cast<IntType>(total_sticks);
    layout.num_global_elements_ = total_elems;
    layout.init_buffer_sizes();

    layout.is_distributed_exchange_ = comm_size > 1;
    if (!layout.is_distributed_exchange_) {
      return setup;
    }

    // Gather all ranks' stick coordinates (each rank's sticks are sorted ascending by
    // y * dim_x_freq + x).
    std::vector<int> stick_counts_int(num_ranks);
    ranks.stick_displs.resize(num_ranks);
    int disp = 0;
    for (std::size_t r = 0; r < num_ranks; ++r) {
      stick_counts_int[r] = static_cast<int>(ranks.stick_counts[r]);
      ranks.stick_displs[r] = disp;
      disp += stick_counts_int[r];
    }

    // An allocation failure on one rank must not leave the others waiting in MPI_Allgatherv.
    {
      RankAgreement agreement(mpi_comm, "Distributed plan creation");
      agreement.run([&] {
        ranks.sticks_by_rank.resize(static_cast<std::size_t>(layout.num_global_sticks_));
      });
      agreement.agree();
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
    {
      RankAgreement agreement(mpi_comm, "Distributed plan creation");
      agreement.run([&] {
        ranks.sorted_sticks = ranks.sticks_by_rank;
        std::sort(ranks.sorted_sticks.begin(), ranks.sorted_sticks.end());
        if (std::adjacent_find(ranks.sorted_sticks.begin(), ranks.sorted_sticks.end()) !=
            ranks.sorted_sticks.end()) {
          throw InputError("SpFFT: Frequency (x, y) column is split across multiple MPI ranks");
        }
      });
      agreement.agree();
    }

    return setup;
#endif
  }
};

}  // namespace spfft::detail
