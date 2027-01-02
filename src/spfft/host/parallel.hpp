// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Threading of host transforms. This is the only library header that depends on the threading
// backend: OpenMP, or serial execution in builds without it.

#include <spfft/config.h>
#include <spfft/types.hpp>

#ifdef SPFFT_OMP
#include <omp.h>
#endif

#include <algorithm>
#include <optional>

namespace spfft::detail {

// Number of threads to use for the requested number, if any. Always 1 in serial builds.
[[nodiscard]] inline IntType resolve_num_threads(
    [[maybe_unused]] std::optional<IntType> requested) noexcept {
#ifdef SPFFT_OMP
  return requested ? *requested : std::max<IntType>(1, static_cast<IntType>(omp_get_max_threads()));
#else
  return 1;
#endif
}

// The threads executing a parallel_region, as seen by one of them. All threads must call
// for_static and barrier in the same order. Calls must not be nested.
class ThreadTeam {
public:
  // Index of the calling thread, less than the number of workers of the region.
  [[nodiscard]] IntType thread_id() const noexcept { return thread_id_; }

  // Calls body(i) for all 0 <= i < count. Each thread gets at most one contiguous range, which
  // is the same for all loops of a region with equal counts. There is no barrier at the end, so a
  // thread may return before the others have finished.
  template <class Body>
  void for_static(IntType count, Body&& body) const noexcept {
#ifdef SPFFT_OMP
#pragma omp for schedule(static) nowait
#endif
    for (IntType i = 0; i < count; ++i) {
      body(i);
    }
  }

  // Waits for all threads, and makes their previous writes visible to each other.
  void barrier() const noexcept {
#ifdef SPFFT_OMP
#pragma omp barrier
#endif
  }

private:
  explicit ThreadTeam(IntType thread_id) noexcept : thread_id_(thread_id) {}

  template <class Body>
  friend void parallel_region(IntType workers, Body&& body) noexcept;

  IntType thread_id_;
};

// Calls body(team) once on each of up to `workers` threads and returns when all have finished. The
// backend may provide fewer threads, e.g. within a parallel region of the caller. Exceptions cannot
// leave the region: body must not throw.
template <class Body>
void parallel_region([[maybe_unused]] IntType workers, Body&& body) noexcept {
#ifdef SPFFT_OMP
  // Also open a region for a single worker. Otherwise, for_static and barrier would bind to a
  // parallel region of the caller.
#pragma omp parallel if (workers > 1) num_threads(std::max<IntType>(1, workers))
  {
    body(ThreadTeam(static_cast<IntType>(omp_get_thread_num())));
  }
#else
  body(ThreadTeam(0));
#endif
}

}  // namespace spfft::detail
