// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Host memory pool used by DefaultAllocator.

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
#include <memory>
#include <mutex>
#include <set>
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
// - Each user registers the size of the workspace it requests, with at most one in use at a time.
//   When a user goes away, blocks that no remaining user can reuse are freed, and the peak in-use
//   bytes are lowered to what the remaining users can reach.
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

  // Registers a user that requests blocks of workspace_bytes.
  void add_user(std::size_t workspace_bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    user_sizes_.insert(workspace_bytes);
    user_bytes_ += workspace_bytes;
  }

  // Removes a user registered with the same workspace_bytes.
  void remove_user(std::size_t workspace_bytes) noexcept {
    std::vector<Block> unused;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const auto it = user_sizes_.find(workspace_bytes);
      if (it == user_sizes_.end()) {
        return;
      }
      user_sizes_.erase(it);
      user_bytes_ -= workspace_bytes;
      if (user_sizes_.empty() && in_use_.empty()) {
        unused.swap(cached_);
        cached_bytes_ = 0;
        peak_in_use_bytes_ = 0;
      } else {
        peak_in_use_bytes_ = std::max(in_use_bytes_, std::min(peak_in_use_bytes_, user_bytes_));
        evict_unusable(unused);
        evict_lru(unused);
      }
      begin_free(!unused.empty());
    }
    finish_free(nullptr, unused);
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

    std::uint64_t epoch = free_epoch();
    void* ptr = backend_.allocate(block_align, alloc_size, backend_.ctx);
    while (!ptr && reclaim(epoch)) {
      ptr = backend_.allocate(block_align, alloc_size, backend_.ctx);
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

      if (user_sizes_.empty() && in_use_.empty()) {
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
      begin_free(direct_free != nullptr || !evicted.empty());
    }
    finish_free(direct_free, evicted);
  }

  [[nodiscard]] HostPoolStats stats() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return HostPoolStats{
        .users = user_sizes_.size(),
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

  // Whether a cached block of bytes may serve a request of size (see take_cached).
  [[nodiscard]] static bool fits(std::size_t bytes, std::size_t size) noexcept {
    return bytes >= size && bytes / 2 <= size;
  }

  [[nodiscard]] std::uint64_t free_epoch() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return free_epoch_;
  }

  // Announces blocks about to be freed without the lock, so that failed allocations wait for them.
  // Called with mutex_ held, followed by finish_free() without it.
  void begin_free(bool any) noexcept {
    if (any) {
      ++pending_frees_;
    }
  }

  // Frees ptr (if not null) and blocks, as announced by begin_free().
  void finish_free(void* ptr, std::vector<Block>& blocks) noexcept {
    if (!ptr && blocks.empty()) {
      return;
    }
    if (ptr) {
      backend_.deallocate(ptr, backend_.ctx);
    }
    free_blocks(blocks);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      --pending_frees_;
      ++free_epoch_;
    }
    reclaim_cv_.notify_all();
  }

  // After a failed allocation: frees all cached blocks, or waits for frees in flight. Returns
  // whether memory was freed since epoch, i.e. whether to retry, and updates epoch. epoch must be
  // read before the allocation, so that a free completing right after the failure is not missed.
  [[nodiscard]] bool reclaim(std::uint64_t& epoch) noexcept {
    std::vector<Block> blocks;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      reclaim_cv_.wait(
          lock, [&] { return !cached_.empty() || free_epoch_ != epoch || pending_frees_ == 0; });
      if (cached_.empty()) {
        return std::exchange(epoch, free_epoch_) != free_epoch_;
      }
      blocks.swap(cached_);
      cached_bytes_ = 0;
      begin_free(true);
    }
    finish_free(nullptr, blocks);
    epoch = free_epoch();
    return true;
  }

  // Smallest cached block of at least size and at most twice that with sufficient alignment,
  // breaking ties by most recently used. Returns nullptr if no cached block fits.
  [[nodiscard]] void* take_cached(std::size_t size, std::size_t min_align) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto best = cached_.end();
    for (auto it = cached_.begin(); it != cached_.end(); ++it) {
      if (!fits(it->bytes, size) || it->alignment < min_align) {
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

  // Moves the cached block at victim to evicted. Called with mutex_ held.
  void evict(std::vector<Block>::iterator victim, std::vector<Block>& evicted) noexcept {
    try {
      evicted.push_back(*victim);
    } catch (...) {
      backend_.deallocate(victim->ptr, backend_.ctx);
      ++free_epoch_;
    }
    cached_bytes_ -= victim->bytes;
    cached_.erase(victim);
  }

  // Evict cached blocks that fit the workspace of no user. Called with mutex_ held.
  void evict_unusable(std::vector<Block>& evicted) noexcept {
    for (std::size_t i = cached_.size(); i-- > 0;) {
      // The smallest workspace a block may serve is half its size.
      const auto size = user_sizes_.lower_bound(cached_[i].bytes / 2);
      if (size == user_sizes_.end() || !fits(cached_[i].bytes, *size)) {
        evict(cached_.begin() + static_cast<std::ptrdiff_t>(i), evicted);
      }
    }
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
      evict(victim, evicted);
    }
  }

  HostPoolBackend backend_;
  std::size_t max_cached_blocks_ = kDefaultMaxCachedHostBlocks;
  std::size_t min_cached_bytes_ = kDefaultMinCachedHostBytes;
  mutable std::mutex mutex_;
  std::condition_variable reclaim_cv_;
  std::size_t pending_frees_ = 0;  // batches of blocks being freed without the lock
  std::uint64_t free_epoch_ = 0;   // incremented after blocks were freed
  std::multiset<std::size_t> user_sizes_;
  std::size_t user_bytes_ = 0;  // sum of user_sizes_
  std::size_t in_use_bytes_ = 0;
  std::size_t peak_in_use_bytes_ = 0;
  std::size_t cached_bytes_ = 0;
  std::uint64_t use_counter_ = 0;
  std::unordered_map<void*, Block> in_use_;
  std::vector<Block> cached_;
};

// Keeps the blocks released to a pool cached for reuse while it exists (each host plan using the
// default allocator holds one). Shares ownership of the pool.
class HostPoolUser {
public:
  HostPoolUser() noexcept = default;
  HostPoolUser(std::shared_ptr<HostPool> pool, std::size_t workspace_bytes)
      : workspace_bytes_(workspace_bytes) {
    pool->add_user(workspace_bytes);
    pool_ = std::move(pool);
  }
  ~HostPoolUser() noexcept { reset(); }

  HostPoolUser(const HostPoolUser&) = delete;
  HostPoolUser& operator=(const HostPoolUser&) = delete;
  HostPoolUser(HostPoolUser&& other) noexcept
      : pool_(std::move(other.pool_)), workspace_bytes_(other.workspace_bytes_) {}
  HostPoolUser& operator=(HostPoolUser&& other) noexcept {
    if (this != &other) {
      reset();
      pool_ = std::move(other.pool_);
      workspace_bytes_ = other.workspace_bytes_;
    }
    return *this;
  }

  // Size of the registered workspace, or 0 without one.
  [[nodiscard]] std::size_t workspace_bytes() const noexcept {
    return pool_ ? workspace_bytes_ : 0;
  }

private:
  void reset() noexcept {
    if (pool_) {
      pool_->remove_user(workspace_bytes_);
      pool_.reset();
    }
  }

  std::shared_ptr<HostPool> pool_;
  std::size_t workspace_bytes_ = 0;
};

}  // namespace spfft::detail
