// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Threading of host transforms. This is the only library header that depends on the threading
// backend: OpenMP, the native thread pool of host/thread_pool.hpp, or serial execution in builds
// without either.

#include <spfft/config.h>
#include <spfft/types.hpp>

#if defined(SPFFT_OMP)
#include <omp.h>
#elif defined(SPFFT_NATIVE_THREADS)
#include "spfft/host/thread_pool.hpp"
#endif

#include <algorithm>
#include <memory>
#include <optional>
#include <type_traits>

namespace spfft::detail {

// Number of threads to use for the requested number, if any. Always 1 in serial builds.
[[nodiscard]] inline IntType resolve_num_threads(
    [[maybe_unused]] std::optional<IntType> requested) noexcept {
#if defined(SPFFT_OMP)
  return requested ? *requested : std::max<IntType>(1, static_cast<IntType>(omp_get_max_threads()));
#elif defined(SPFFT_NATIVE_THREADS)
  return requested ? *requested : available_cpus();
#else
  return 1;
#endif
}

// The threads executing a parallel region, as seen by one of them. All threads must call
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
#if defined(SPFFT_NATIVE_THREADS)
    const IntType chunk = count / size_;
    const IntType larger = count % size_;  // number of threads with one more iteration
    const IntType begin = thread_id_ * chunk + std::min(thread_id_, larger);
    const IntType end = begin + chunk + (thread_id_ < larger ? 1 : 0);
    for (IntType i = begin; i < end; ++i) {
      body(i);
    }
#else
#ifdef SPFFT_OMP
#pragma omp for schedule(static) nowait
#endif
    for (IntType i = 0; i < count; ++i) {
      body(i);
    }
#endif
  }

  // Waits for all threads, and makes their previous writes visible to each other.
  void barrier() const noexcept {
#if defined(SPFFT_OMP)
#pragma omp barrier
#elif defined(SPFFT_NATIVE_THREADS)
    barrier_->arrive_and_wait();
#endif
  }

private:
  friend class HostThreads;

#if defined(SPFFT_NATIVE_THREADS)
  ThreadTeam(IntType thread_id, IntType size, SpinBarrier& barrier) noexcept
      : thread_id_(thread_id), size_(size), barrier_(&barrier) {}
#else
  explicit ThreadTeam(IntType thread_id) noexcept : thread_id_(thread_id) {}
#endif

  IntType thread_id_;
#if defined(SPFFT_NATIVE_THREADS)
  IntType size_;
  SpinBarrier* barrier_;
#endif
};

// Access to the threads of the backend. Plans hold one, which keeps native threads alive.
class HostThreads {
public:
  // Prepares regions with up to num_threads threads.
  explicit HostThreads([[maybe_unused]] IntType num_threads) {
#if defined(SPFFT_NATIVE_THREADS)
    if (num_threads > 1) {
      pool_ = ThreadPool::acquire_shared(num_threads);
    }
#endif
  }

  // Calls body(team) once on each of up to `workers` threads and returns when all have finished.
  // The backend may provide fewer threads, e.g. within an OpenMP parallel region of the caller.
  // Exceptions cannot leave the region: body must not throw.
  template <class Body>
  void parallel_region([[maybe_unused]] IntType workers, Body&& body) const noexcept {
#if defined(SPFFT_OMP)
    // Also open a region for a single worker. Otherwise, for_static and barrier would bind to a
    // parallel region of the caller.
#pragma omp parallel if (workers > 1) num_threads(std::max<IntType>(1, workers))
    {
      body(ThreadTeam(static_cast<IntType>(omp_get_thread_num())));
    }
#elif defined(SPFFT_NATIVE_THREADS)
    if (!pool_ || workers <= 1) {
      SpinBarrier barrier(1, false);
      body(ThreadTeam(0, 1, barrier));
      return;
    }
    using BodyType = std::remove_reference_t<Body>;
    pool_->run(
        workers,
        [](void* context, SpinBarrier& barrier, IntType thread_id, IntType size) {
          (*static_cast<BodyType*>(context))(ThreadTeam(thread_id, size, barrier));
        },
        const_cast<void*>(static_cast<const void*>(std::addressof(body))));
#else
    body(ThreadTeam(0));
#endif
  }

private:
#if defined(SPFFT_NATIVE_THREADS)
  std::shared_ptr<ThreadPool> pool_;
#endif
};

}  // namespace spfft::detail
