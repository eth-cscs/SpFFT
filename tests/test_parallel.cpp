// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>

#include "spfft/host/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <optional>
#include <thread>
#include <vector>

namespace {

using spfft::IntType;
using spfft::detail::HostThreads;
using spfft::detail::resolve_num_threads;
using spfft::detail::ThreadTeam;

constexpr IntType kWorkerCounts[] = {1, 2, 3, 4, 8};
constexpr IntType kLoopCounts[] = {0, 1, 3, 4, 7, 64};

// Runs two dependent loops and checks that each index is visited exactly once per loop, that the
// second loop sees the results of the first one, and that thread ids are valid.
void check_region(IntType workers, IntType count) {
  const auto size = static_cast<std::size_t>(count);
  std::vector<int> first(size, 0), second(size, 0);
  std::vector<IntType> first_owner(size, -1), second_owner(size, -1);
  std::atomic<int> calls{0}, errors{0};

  HostThreads(workers).parallel_region(workers, [&](const ThreadTeam& team) {
    ++calls;
    const IntType t = team.thread_id();
    if (t < 0 || t >= workers) ++errors;
    team.for_static(count, [&](IntType i) {
      ++first[static_cast<std::size_t>(i)];
      first_owner[static_cast<std::size_t>(i)] = t;
    });
    team.barrier();
    team.for_static(count, [&](IntType i) {
      // Written by another thread unless there is only one.
      second[static_cast<std::size_t>(i)] += first[static_cast<std::size_t>(count - 1 - i)];
      second_owner[static_cast<std::size_t>(i)] = t;
    });
  });

  EXPECT_GE(calls.load(), 1);
  EXPECT_LE(calls.load(), workers);
  EXPECT_EQ(errors.load(), 0);
  EXPECT_EQ(first, std::vector<int>(size, 1));
  EXPECT_EQ(second, std::vector<int>(size, 1));
  EXPECT_EQ(first_owner, second_owner);
  for (std::size_t i = 0; i < size; ++i) {
    // Per-thread buffers may be allocated for min(workers, count) threads only.
    EXPECT_LT(first_owner[i], std::min(workers, count));
    if (i > 0) {
      EXPECT_LE(first_owner[i - 1], first_owner[i]);  // contiguous ranges
    }
  }
}

TEST(Parallel, ResolveNumThreads) {
  EXPECT_GE(resolve_num_threads(std::nullopt), 1);
#if defined(SPFFT_OMP) || defined(SPFFT_NATIVE_THREADS)
  EXPECT_EQ(resolve_num_threads(3), 3);
#else
  EXPECT_EQ(resolve_num_threads(std::nullopt), 1);
  EXPECT_EQ(resolve_num_threads(3), 1);
#endif
}

TEST(Parallel, Loops) {
  for (const IntType workers : kWorkerCounts) {
    for (const IntType count : kLoopCounts) {
      SCOPED_TRACE(testing::Message() << "workers=" << workers << " count=" << count);
      check_region(workers, count);
    }
  }
}

#ifdef SPFFT_OMP
// A region must not share its loops or barriers with a parallel region of the caller.
TEST(Parallel, WithinParallelRegionOfCaller) {
  for (const IntType workers : {1, 4}) {
    SCOPED_TRACE(testing::Message() << "workers=" << workers);
    constexpr int kCallers = 4;
    constexpr IntType kCount = 16;
    std::atomic<int> visits{0};
    int callers = 0;
    const HostThreads threads(workers);
#pragma omp parallel num_threads(kCallers)
    {
#pragma omp single
      callers = omp_get_num_threads();
      // Only one thread calls barrier and a loop more often than the others.
      const int repeats = omp_get_thread_num() == 0 ? 2 : 1;
      for (int r = 0; r < repeats; ++r) {
        threads.parallel_region(workers, [&](const ThreadTeam& team) {
          team.for_static(kCount, [&](IntType) { ++visits; });
          team.barrier();
        });
      }
    }
    EXPECT_EQ(visits.load(), (callers + 1) * kCount);
  }
}
#endif

#ifdef SPFFT_NATIVE_THREADS
TEST(Parallel, SleepingWorkersWakeUp) {
  constexpr auto kPause = 2 * spfft::detail::kThreadSpinTime;
  const HostThreads threads(4);
  std::atomic<int> visits{0};
  for (int r = 0; r < 20; ++r) {
    std::this_thread::sleep_for(kPause);
    threads.parallel_region(4, [&](const ThreadTeam& team) {
      // Let the other threads sleep in the barrier, too.
      if (team.thread_id() == 0) std::this_thread::sleep_for(kPause);
      team.barrier();
      team.for_static(7, [&](IntType) { ++visits; });
    });
  }
  EXPECT_EQ(visits.load(), 20 * 7);
}

// Concurrent regions share the workers and may get fewer than requested, but stay independent.
TEST(Parallel, ConcurrentRegions) {
  constexpr int kCallers = 6;
  constexpr IntType kCount = 13;
  std::atomic<int> errors{0};
  std::vector<std::thread> callers;
  for (int c = 0; c < kCallers; ++c) {
    callers.emplace_back([&, c] {
      for (int r = 1; r <= 300; ++r) {
        // Also creates and destroys the pool while other callers use it.
        const HostThreads threads(c + 1);
        std::vector<int> first(kCount, 0), second(kCount, 0);
        threads.parallel_region(c + 1, [&](const ThreadTeam& team) {
          team.for_static(kCount, [&](IntType i) { first[static_cast<std::size_t>(i)] = r; });
          team.barrier();
          team.for_static(kCount, [&](IntType i) {
            second[static_cast<std::size_t>(i)] = first[static_cast<std::size_t>(kCount - 1 - i)];
          });
        });
        if (second != std::vector<int>(kCount, r)) ++errors;
      }
    });
  }
  for (auto& caller : callers) caller.join();
  EXPECT_EQ(errors.load(), 0);
}
#endif

}  // namespace
