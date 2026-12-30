// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Host memory pool and allocation entry points used by DefaultAllocator.

#include <spfft/exceptions.hpp>

#ifdef _WIN32
#include <malloc.h>
#endif

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace spfft::detail {

inline constexpr std::size_t kHostAlignment = 64;
inline constexpr std::size_t kHostPageAlignment = 4096;
inline constexpr std::size_t kDefaultMaxCachedHostBlocks = 64;
inline constexpr std::size_t kDefaultMinCachedHostBytes = std::size_t{1} << 20;  // 1 MiB

// Host memory of size bytes (a multiple of alignment) aligned to alignment (a power of two of at
// least alignof(void*)), or nullptr. Released with aligned_host_free. MSVC has no
// std::aligned_alloc.
[[nodiscard]] inline void* aligned_host_alloc(std::size_t alignment, std::size_t size) noexcept {
#ifdef _WIN32
  return _aligned_malloc(size, alignment);
#else
  return std::aligned_alloc(alignment, size);
#endif
}

inline void aligned_host_free(void* ptr) noexcept {
#ifdef _WIN32
  _aligned_free(ptr);
#else
  std::free(ptr);
#endif
}

struct HostPoolBackend {
  void* (*allocate)(std::size_t alignment, std::size_t size, void* ctx) noexcept = &default_alloc;
  void (*deallocate)(void* ptr, void* ctx) noexcept = &default_free;
  void* ctx = nullptr;

  static void* default_alloc(std::size_t alignment, std::size_t size, void*) noexcept {
    return aligned_host_alloc(alignment, size);
  }
  static void default_free(void* ptr, void*) noexcept { aligned_host_free(ptr); }
};

struct HostPoolStats {
  std::size_t users = 0;
  std::size_t in_use_blocks = 0;
  std::size_t in_use_bytes = 0;
  std::size_t peak_in_use_bytes = 0;
  std::size_t cached_blocks = 0;
  std::size_t cached_bytes = 0;
};

// Thread-safe pool of aligned host memory blocks for transient transform scratch workspaces.
//
// - Blocks are reused via best-fit matching within a 2x size slack (breaking ties by most recently
//   used for cache warmth) and satisfying the requested alignment.
// - Blocks >= 4 KiB are allocated page-aligned so requests of similar sizes share blocks across
//   alignments.
// - Idle cached blocks are bounded by max_cached_blocks and max(min_cached_bytes, 2 * peak in-use
//   bytes), evicting least-recently-used blocks outside the lock.
// - On allocation failure, all cached blocks are reclaimed outside the lock before retrying.
// - All cached blocks are freed once there is neither an active user (HostPoolUser) nor a block
//   in use.
class HostPool {
public:
  explicit HostPool(HostPoolBackend backend = {},
                    std::size_t max_cached_blocks = kDefaultMaxCachedHostBlocks,
                    std::size_t min_cached_bytes = kDefaultMinCachedHostBytes) noexcept
      : backend_(backend),
        max_cached_blocks_(max_cached_blocks),
        min_cached_bytes_(min_cached_bytes) {}

  ~HostPool() noexcept {
    std::vector<Block> leftover;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      leftover.swap(cached_);
      cached_bytes_ = 0;
    }
    free_blocks(leftover);
  }

  HostPool(const HostPool&) = delete;
  HostPool& operator=(const HostPool&) = delete;

  void add_user() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    ++num_users_;
  }

  void remove_user() noexcept {
    std::vector<Block> unused;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (num_users_ > 0) {
        --num_users_;
      }
      unused = take_unused();
    }
    free_blocks(unused);
  }

  [[nodiscard]] void* acquire(std::size_t size, std::size_t alignment) {
    if (size == 0) {
      throw InternalError("SpFFT: Zero-byte allocation requested");
    }
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
      throw InternalError("SpFFT: Allocation alignment must be a power of two");
    }

    const std::size_t min_align = std::max(alignment, alignof(void*));
    if (void* ptr = take_cached(size, min_align)) {
      return ptr;
    }

    const std::size_t block_align =
        std::max(min_align, size >= kHostPageAlignment ? kHostPageAlignment : kHostAlignment);
    if (size > std::numeric_limits<std::size_t>::max() - (block_align - 1)) {
      throw MemoryAllocError("SpFFT: Allocation size overflow");
    }
    const std::size_t alloc_size = ((size + block_align - 1) / block_align) * block_align;

    void* ptr = backend_.allocate(block_align, alloc_size, backend_.ctx);
    if (!ptr) {
      // Out of memory: return cached blocks to the system allocator and wait for any concurrent
      // reclaim already in flight before retrying.
      for (;;) {
        std::vector<Block> cached;
        {
          std::unique_lock<std::mutex> lock(mutex_);
          if (!cached_.empty()) {
            cached.swap(cached_);
            cached_bytes_ = 0;
            ++reclaiming_;
          } else if (reclaiming_ > 0) {
            reclaim_cv_.wait(lock, [&] { return reclaiming_ == 0 || !cached_.empty(); });
            if (!cached_.empty()) {
              continue;
            }
          } else {
            break;
          }
        }
        if (!cached.empty()) {
          free_blocks(cached);
          {
            std::lock_guard<std::mutex> lock(mutex_);
            --reclaiming_;
          }
          reclaim_cv_.notify_all();
        }
        ptr = backend_.allocate(block_align, alloc_size, backend_.ctx);
        if (ptr) {
          break;
        }
      }
    }
    if (!ptr) {
      throw MemoryAllocError("SpFFT: Host memory allocation failed");
    }
    try {
      std::lock_guard<std::mutex> lock(mutex_);
      in_use_.emplace(ptr, Block{ptr, alloc_size, block_align, 0});
      in_use_bytes_ += alloc_size;
      peak_in_use_bytes_ = std::max(peak_in_use_bytes_, in_use_bytes_);
    } catch (...) {
      backend_.deallocate(ptr, backend_.ctx);
      throw;
    }
    return ptr;
  }

  void release(void* ptr) noexcept {
    if (!ptr) {
      return;
    }
    void* direct_free = nullptr;
    std::vector<Block> evicted;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const auto it = in_use_.find(ptr);
      if (it == in_use_.end()) {
        return;
      }
      Block block = it->second;
      in_use_.erase(it);
      in_use_bytes_ -= block.bytes;

      if (num_users_ == 0 && in_use_.empty()) {
        direct_free = block.ptr;
        evicted.swap(cached_);
        cached_bytes_ = 0;
        peak_in_use_bytes_ = 0;
      } else if (max_cached_blocks_ == 0) {
        direct_free = block.ptr;
      } else {
        block.last_used = ++use_counter_;
        try {
          cached_.push_back(block);
          cached_bytes_ += block.bytes;
        } catch (...) {
          direct_free = block.ptr;
        }
        evict_lru(evicted);
      }
    }
    if (direct_free) {
      backend_.deallocate(direct_free, backend_.ctx);
    }
    free_blocks(evicted);
  }

  [[nodiscard]] HostPoolStats stats() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return HostPoolStats{
        .users = num_users_,
        .in_use_blocks = in_use_.size(),
        .in_use_bytes = in_use_bytes_,
        .peak_in_use_bytes = peak_in_use_bytes_,
        .cached_blocks = cached_.size(),
        .cached_bytes = cached_bytes_,
    };
  }

private:
  struct Block {
    void* ptr = nullptr;
    std::size_t bytes = 0;
    std::size_t alignment = 0;
    std::uint64_t last_used = 0;
  };

  void free_blocks(std::vector<Block>& blocks) const noexcept {
    for (const Block& block : blocks) {
      backend_.deallocate(block.ptr, backend_.ctx);
    }
    blocks.clear();
  }

  // The cached blocks if the pool has neither users nor blocks in use, else none. Called with
  // mutex_ held.
  [[nodiscard]] std::vector<Block> take_unused() noexcept {
    std::vector<Block> unused;
    if (num_users_ == 0 && in_use_.empty()) {
      unused.swap(cached_);
      cached_bytes_ = 0;
      peak_in_use_bytes_ = 0;
    }
    return unused;
  }

  // Smallest cached block of at least size and at most twice that with sufficient alignment,
  // breaking ties by most recently used. Returns nullptr if no cached block fits.
  [[nodiscard]] void* take_cached(std::size_t size, std::size_t min_align) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto best = cached_.end();
    for (auto it = cached_.begin(); it != cached_.end(); ++it) {
      if (it->bytes < size || it->bytes / 2 > size || it->alignment < min_align) {
        continue;
      }
      if (best == cached_.end() || it->bytes < best->bytes ||
          (it->bytes == best->bytes && it->last_used > best->last_used)) {
        best = it;
      }
    }
    if (best == cached_.end()) {
      return nullptr;
    }
    void* const ptr = best->ptr;
    const std::size_t bytes = best->bytes;
    // Insert first: if that throws, the block stays cached.
    in_use_.try_emplace(ptr).first->second = *best;
    cached_bytes_ -= bytes;
    cached_.erase(best);
    in_use_bytes_ += bytes;
    peak_in_use_bytes_ = std::max(peak_in_use_bytes_, in_use_bytes_);
    return ptr;
  }

  // Evict least-recently-used cached blocks beyond the configured count or byte limits. Called
  // with mutex_ held.
  void evict_lru(std::vector<Block>& evicted) noexcept {
    const std::size_t max_cached_bytes =
        peak_in_use_bytes_ > std::numeric_limits<std::size_t>::max() / 2
            ? std::numeric_limits<std::size_t>::max()
            : std::max(min_cached_bytes_, peak_in_use_bytes_ * 2);

    while (cached_.size() > max_cached_blocks_ ||
           (cached_.size() > 1 && cached_bytes_ > max_cached_bytes)) {
      auto victim = std::min_element(
          cached_.begin(), cached_.end(),
          [](const Block& a, const Block& b) { return a.last_used < b.last_used; });
      try {
        evicted.push_back(*victim);
      } catch (...) {
        backend_.deallocate(victim->ptr, backend_.ctx);
      }
      cached_bytes_ -= victim->bytes;
      cached_.erase(victim);
    }
  }

  HostPoolBackend backend_;
  std::size_t max_cached_blocks_ = kDefaultMaxCachedHostBlocks;
  std::size_t min_cached_bytes_ = kDefaultMinCachedHostBytes;
  mutable std::mutex mutex_;
  std::condition_variable reclaim_cv_;
  std::size_t reclaiming_ = 0;
  std::size_t num_users_ = 0;
  std::size_t in_use_bytes_ = 0;
  std::size_t peak_in_use_bytes_ = 0;
  std::size_t cached_bytes_ = 0;
  std::uint64_t use_counter_ = 0;
  std::unordered_map<void*, Block> in_use_;
  std::vector<Block> cached_;
};

// Allocate host memory from the process-wide default pool. Throws on failure or invalid arguments.
void* host_allocate(std::size_t size, std::size_t alignment);

// Release memory from host_allocate() back to the process-wide default pool.
void host_deallocate(void* ptr) noexcept;

// Host memory released to the pool of host_allocate() stays cached for reuse while a HostPoolUser
// exists (each host plan using the default allocator holds one), and is returned to the system
// allocator once there is neither a user nor memory in use.
class HostPoolUser {
public:
  HostPoolUser() noexcept = default;
  [[nodiscard]] static HostPoolUser acquire() noexcept;
  ~HostPoolUser() noexcept;

  HostPoolUser(const HostPoolUser&) = delete;
  HostPoolUser& operator=(const HostPoolUser&) = delete;
  HostPoolUser(HostPoolUser&& other) noexcept;
  HostPoolUser& operator=(HostPoolUser&& other) noexcept;

private:
  explicit HostPoolUser(bool active) noexcept;
  void reset() noexcept;

  bool active_ = false;
};

}  // namespace spfft::detail
