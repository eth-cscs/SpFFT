// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Native thread pool for host transforms, used by host/parallel.hpp in builds with
// SPFFT_NATIVE_THREADS.

#include <spfft/types.hpp>

#ifdef __linux__
#include <sched.h>
#endif
#ifdef _MSC_VER
#include <intrin.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace spfft::detail {

// Time to spin before sleeping. Waking a sleeping thread takes several microseconds, which is
// longer than small transforms. Spinning covers the barriers of a transform and short gaps between
// transforms, like the default of common OpenMP runtimes.
inline constexpr std::chrono::microseconds kThreadSpinTime{2000};

// Number of CPUs this process may run on. Unlike std::thread::hardware_concurrency(), this respects
// the CPU binding of MPI ranks on Linux.
[[nodiscard]] inline IntType available_cpus() noexcept {
#ifdef __linux__
  cpu_set_t set;
  CPU_ZERO(&set);
  // Fails on systems with more CPUs than cpu_set_t can hold.
  if (sched_getaffinity(0, sizeof(set), &set) == 0) {
    return std::max<IntType>(1, static_cast<IntType>(CPU_COUNT(&set)));
  }
#endif
  return std::max<IntType>(1, static_cast<IntType>(std::thread::hardware_concurrency()));
}

inline void cpu_relax() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) && !defined(_MSC_VER)
  __asm__ __volatile__("yield");
#endif
}

// Waits until value differs from old and returns the new value.
//
// Waiters sleep in std::atomic::wait. Writers must store with memory_order_seq_cst before they
// notify, so that a notification, which is skipped without sleeping waiters, cannot be lost.
inline std::uint32_t wait_while_equal(const std::atomic<std::uint32_t>& value, std::uint32_t old,
                                      bool spin) noexcept {
  std::uint32_t current = value.load(std::memory_order_acquire);
  if (spin && current == old) {
    constexpr int kPollsPerClockRead = 64;
    const auto deadline = std::chrono::steady_clock::now() + kThreadSpinTime;
    do {
      for (int i = 0; i < kPollsPerClockRead && current == old; ++i) {
        cpu_relax();
        current = value.load(std::memory_order_acquire);
      }
    } while (current == old && std::chrono::steady_clock::now() < deadline);
  }
  while (current == old) {
    value.wait(old, std::memory_order_acquire);
    current = value.load(std::memory_order_acquire);
  }
  return current;
}

// Reusable barrier that spins before sleeping.
class SpinBarrier {
public:
  SpinBarrier(IntType size, bool spin) noexcept : size_(size), spin_(spin), missing_(size) {}

  void arrive_and_wait() noexcept {
    if (size_ <= 1) {
      return;
    }
    // Cannot change before this thread has arrived.
    const std::uint32_t phase = phase_.load(std::memory_order_relaxed);
    if (missing_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      missing_.store(size_, std::memory_order_relaxed);
      phase_.store(phase + 1, std::memory_order_seq_cst);
      phase_.notify_all();
    } else {
      wait_while_equal(phase_, phase, spin_);
    }
  }

private:
  const IntType size_;
  const bool spin_;
  // On separate cache lines, so that arriving threads do not disturb spinning ones.
  alignas(64) std::atomic<IntType> missing_;
  alignas(64) std::atomic<std::uint32_t> phase_{0};
};

// Pool of worker threads that run regions together with the calling thread.
//
// - Several threads can run regions concurrently. Each region leases idle workers until it ends,
//   and runs with fewer threads if not enough are available.
// - Workers are leased in a fixed order, so that consecutive regions of a single caller map the
// same
//   thread ids to the same threads.
// - The plans with more than one thread share ownership of the pool. Its threads end with the last
//   of these plans.
class ThreadPool {
public:
  // Called once per thread with the context of the region, its barrier, the thread id and the
  // number of threads.
  using Function = void (*)(void* context, SpinBarrier& barrier, IntType thread_id,
                            IntType num_threads);

  ThreadPool() noexcept : cpus_(available_cpus()) {}

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  // Returns the pool of the process after providing enough workers for num_threads threads.
  [[nodiscard]] static std::shared_ptr<ThreadPool> acquire_shared(IntType num_threads) {
    static std::mutex mutex;
    static std::weak_ptr<ThreadPool> shared;
    std::shared_ptr<ThreadPool> pool;
    {
      std::lock_guard<std::mutex> lock(mutex);
      pool = shared.lock();
      if (!pool) {
        pool = std::make_shared<ThreadPool>();
        shared = pool;
      }
    }
    pool->reserve_workers(num_threads - 1);
    return pool;
  }

  void reserve_workers(IntType count) {
    std::lock_guard<std::mutex> lock(mutex_);
    while (num_workers() < count) {
      workers_.push_back(std::make_unique<Worker>());
    }
  }

  // Runs a region on the calling thread and up to num_threads - 1 workers. function must not throw.
  void run(IntType num_threads, Function function, void* context) noexcept {
    const Lease lease(*this, num_threads - 1);
    const IntType size = lease.size() + 1;
    Region region{function, context, size, size <= cpus_, SpinBarrier(size, size <= cpus_)};
    IntType thread_id = 0;
    for (Worker* w = lease.first(); w; w = w->next) {
      w->start(region, ++thread_id);
    }
    function(context, region.barrier, 0, size);
    for (Worker* w = lease.first(); w; w = w->next) {
      w->join(region.spin);
    }
  }

private:
  struct Region {
    Function function;
    void* context;
    IntType size;
    bool spin;
    SpinBarrier barrier;
  };

  class alignas(64) Worker {
  public:
    Worker() : thread_([this] { loop(); }) {}

    ~Worker() {
      set_state(kStop);
      thread_.join();
    }

    Worker(const Worker&) = delete;
    Worker& operator=(const Worker&) = delete;

    void start(Region& region, IntType thread_id) noexcept {
      region_ = &region;
      thread_id_ = thread_id;
      set_state(kRun);
    }

    // The worker does not access the region after this returns.
    void join(bool spin) const noexcept { wait_while_equal(state_, kRun, spin); }

    // Guarded by the mutex of the pool, and by the lease while there is one.
    bool leased = false;
    Worker* next = nullptr;

  private:
    static constexpr std::uint32_t kIdle = 0, kRun = 1, kStop = 2;

    void set_state(std::uint32_t state) noexcept {
      state_.store(state, std::memory_order_seq_cst);
      state_.notify_one();
    }

    void loop() noexcept {
      bool spin = false;
      while (wait_while_equal(state_, kIdle, spin) == kRun) {
        Region& region = *region_;
        spin = region.spin;
        region.function(region.context, region.barrier, thread_id_, region.size);
        set_state(kIdle);
      }
    }

    std::atomic<std::uint32_t> state_{kIdle};
    IntType thread_id_ = 0;
    Region* region_ = nullptr;
    std::thread thread_;  // last, since it uses the other members
  };

  // Exclusive use of up to `wanted` workers, as a linked list.
  class Lease {
  public:
    Lease(ThreadPool& pool, IntType wanted) noexcept : pool_(pool) {
      std::lock_guard<std::mutex> lock(pool_.mutex_);
      ++pool_.active_threads_;  // the calling thread
      Worker** tail = &first_;
      const auto add = [&](Worker& worker) {
        worker.leased = true;
        worker.next = nullptr;
        *tail = &worker;
        tail = &worker.next;
        ++size_;
        ++pool_.active_threads_;
      };
      for (const auto& worker : pool_.workers_) {
        if (size_ >= wanted) {
          break;
        }
        if (!worker->leased) {
          add(*worker);
        }
      }
      // Other callers use the missing workers. Add some if there are CPUs left for them.
      while (size_ < wanted && pool_.active_threads_ < pool_.cpus_) {
        try {
          pool_.workers_.push_back(std::make_unique<Worker>());
        } catch (...) {
          break;  // continue with fewer threads
        }
        add(*pool_.workers_.back());
      }
    }

    ~Lease() {
      std::lock_guard<std::mutex> lock(pool_.mutex_);
      for (Worker* w = first_; w; w = w->next) {
        w->leased = false;
      }
      pool_.active_threads_ -= size_ + 1;
    }

    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;

    [[nodiscard]] Worker* first() const noexcept { return first_; }
    [[nodiscard]] IntType size() const noexcept { return size_; }

  private:
    ThreadPool& pool_;
    Worker* first_ = nullptr;
    IntType size_ = 0;
  };

  [[nodiscard]] IntType num_workers() const noexcept {
    return static_cast<IntType>(workers_.size());
  }

  const IntType cpus_;
  std::mutex mutex_;  // guards workers_, active_threads_ and the leases
  std::vector<std::unique_ptr<Worker>> workers_;
  IntType active_threads_ = 0;
};

}  // namespace spfft::detail
