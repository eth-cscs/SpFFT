// SPDX-License-Identifier: BSD-3-Clause

#include "spfft/gpu/memory.hpp"

#include <spfft/config.h>
#include <spfft/exceptions.hpp>

#include "spfft/gpu/runtime.hpp"

#include "spfft/allocator_util.hpp"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(SPFFT_CUDA)
#define SPFFT_RT(name) cuda##name
#elif defined(SPFFT_ROCM)
#define SPFFT_RT(name) hip##name
#else
#error "Expected SPFFT_CUDA or SPFFT_ROCM to be defined"
#endif

namespace spfft::detail {

namespace {

// Pool of device memory for MemoryType::GPU, or of pinned host memory for MemoryType::Pinned.
//
// Device blocks come from plain cudaMalloc / hipMalloc, so (unlike the stream-ordered allocations
// of cudaMallocAsync / hipMallocAsync) they can be shared through CUDA / HIP IPC, which GPU-aware
// MPI implementations use for transfers between processes on a node.
//
// Frees are stream ordered: release() records an event on the stream and caches the block, so the
// host does not block. A cached device block is handed out again to the same stream right away if
// the event completed, and otherwise behind a wait of the stream on the event, so it is never
// reused before the work that used it completes. A cached pinned block is also accessed by the
// host: it is handed out once the event completed, waiting on the host if needed. The cached blocks
// of a device are returned to the runtime once the device has neither a GpuPoolUser (in practice, a
// plan) nor a block in use, and before retrying an allocation that ran out of memory.
//
// The mutex only guards the block lists: runtime calls that block (allocation, free, waiting for
// an event) run without it, so that threads sharing a device do not wait for each other.
class DevicePool {
public:
  DevicePool(MemoryType type, int device) noexcept
      : pinned_(type == MemoryType::Pinned), device_(device) {}

  // Whether ptr is a block of this pool in use.
  [[nodiscard]] bool owns(void* ptr) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return in_use_.contains(ptr);
  }

  void add_user() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    ++num_users_;
  }

  void remove_user(GpuStream retired_stream = nullptr) noexcept {
    std::vector<Block> unused;
    std::vector<GpuEventHandle> retired_events;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      --num_users_;
      unused = take_unused();
      if (retired_stream != nullptr && unused.empty()) {
        for (Block& block : cached_) {
          if (block.stream == retired_stream) {
            try {
              retired_events.push_back(std::move(block.event));
            } catch (...) {
              block.event.reset();
            }
            block.stream = nullptr;
          }
        }
      }
    }
    free_blocks(unused);
  }

  void* acquire(std::size_t size, GpuStream stream) {
    const std::size_t bytes = round_size(size);
    if (void* ptr = take_cached(bytes, stream)) {
      return ptr;
    }
    std::uint64_t epoch = free_epoch();
    void* ptr = nullptr;
    GpuStatus status = allocate_block(&ptr, bytes);
    while (status == kGpuErrorMemoryAllocation && reclaim(epoch)) {
      gpu_ignore(status);
      status = allocate_block(&ptr, bytes);
    }
    gpu_check(status, pinned_ ? "HostMalloc" : "Malloc");
    try {
      std::lock_guard<std::mutex> lock(mutex_);
      in_use_.emplace(ptr, Block{ptr, bytes, GpuEventHandle{}, stream});
    } catch (...) {
      free_block(ptr);
      throw;
    }
    return ptr;
  }

  // Returns the block at ptr to the pool, or false if it is not a block of this pool in use.
  // Switches to the pool's device for the event of the block.
  bool release(void* ptr, GpuStream stream) noexcept {
    NoThrowGpuDeviceGuard device_guard(device_);
    Block block;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const auto it = in_use_.find(ptr);
      if (it == in_use_.end()) {
        return false;
      }
      block = std::move(it->second);
      in_use_.erase(it);
    }
    bool cached = false;
    try {
      // If switching failed, an event of the active device would not order the block's use.
      if (gpu_get_device() != device_) {
        throw GPUError("SpFFT: Cannot switch to the device of a pool");
      }
      if (block.event.get() == nullptr) {
        block.event = GpuEventHandle(device_);
      }
      block.event.record(stream);
      block.stream = stream;
      std::lock_guard<std::mutex> lock(mutex_);
      cached_.push_back(std::move(block));
      cached = true;
    } catch (...) {
    }
    if (!cached) {
      // Without an event the block cannot be reused safely: free it once the stream is done.
      gpu_ignore(SPFFT_RT(StreamSynchronize)(stream));
      free_block(block.ptr);
      note_freed(0);
    }
    std::vector<Block> unused;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      unused = take_unused();
    }
    free_blocks(unused);
    return true;
  }

private:
  struct Block {
    void* ptr = nullptr;
    std::size_t bytes = 0;
    GpuEventHandle event;  // recorded on stream when the block was released
    GpuStream stream = nullptr;
  };

  [[nodiscard]] GpuStatus allocate_block(void** ptr, std::size_t bytes) const noexcept {
    if (pinned_) {
#if defined(SPFFT_CUDA)
      return cudaHostAlloc(ptr, bytes, cudaHostAllocDefault);
#elif defined(SPFFT_ROCM)
      return hipHostMalloc(ptr, bytes, hipHostMallocDefault);
#endif
    }
    return SPFFT_RT(Malloc)(ptr, bytes);
  }

  void free_block(void* ptr) const noexcept {
    if (pinned_) {
#if defined(SPFFT_CUDA)
      gpu_ignore(cudaFreeHost(ptr));
#elif defined(SPFFT_ROCM)
      gpu_ignore(hipHostFree(ptr));
#endif
    } else {
      gpu_ignore(SPFFT_RT(Free)(ptr));
    }
  }

  // Frees blocks from take_unused() or reclaim() once the work that used them is done.
  void free_blocks(std::vector<Block>& blocks) noexcept {
    if (blocks.empty()) {
      return;
    }
    for (Block& block : blocks) {
      if (block.event.get() != nullptr) {
        gpu_ignore(SPFFT_RT(EventSynchronize)(block.event.get()));
      }
      free_block(block.ptr);
    }
    blocks.clear();
    note_freed(1);
  }

  [[nodiscard]] std::uint64_t free_epoch() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return free_epoch_;
  }

  // Records that memory was freed, completing the given number of pending frees.
  void note_freed(std::size_t completed) noexcept {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      pending_frees_ -= completed;
      ++free_epoch_;
    }
    reclaim_cv_.notify_all();
  }

  // After running out of memory: frees all cached blocks, or waits for frees in flight. Returns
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
      ++pending_frees_;
    }
    free_blocks(blocks);
    epoch = free_epoch();
    return true;
  }

  // The cached blocks if the pool has neither users nor blocks in use, else none. Called with
  // mutex_ held; the blocks must be passed to free_blocks() without it.
  [[nodiscard]] std::vector<Block> take_unused() noexcept {
    std::vector<Block> unused;
    if (num_users_ == 0 && in_use_.empty() && !cached_.empty()) {
      unused.swap(cached_);
      ++pending_frees_;
    }
    return unused;
  }

  // Multiples of kGpuAlignment, so that repeated requests of similar sizes share blocks.
  [[nodiscard]] static std::size_t round_size(std::size_t size) {
    return align_up(size, kGpuAlignment);
  }

  // Smallest cached block of at least bytes and at most twice that (preferring one last used on
  // stream), ready for use on stream, or nullptr.
  void* take_cached(std::size_t bytes, GpuStream stream) {
    void* ptr = nullptr;
    GpuEvent event = nullptr;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto best = cached_.end();
      for (auto it = cached_.begin(); it != cached_.end(); ++it) {
        if (it->bytes < bytes || it->bytes / 2 > bytes) {
          continue;
        }
        if (best == cached_.end() || it->bytes < best->bytes ||
            (it->bytes == best->bytes && it->stream == stream && best->stream != stream)) {
          best = it;
        }
      }
      if (best == cached_.end()) {
        return nullptr;
      }
      // Insert first: if that throws, the block stays cached.
      ptr = best->ptr;
      event = best->event.get();
      in_use_.try_emplace(ptr).first->second = std::move(*best);
      cached_.erase(best);
    }
    if (event != nullptr) {
      // Order the new use after the work that used the block before, unless that work is done.
      // Equal stream handles do not suffice: a destroyed stream's handle can be reused by a new
      // stream while the old work is still running. The block is in use meanwhile, so its event
      // stays valid.
      try {
        const GpuStatus done = SPFFT_RT(EventQuery)(event);
        if (done == SPFFT_RT(ErrorNotReady)) {
          // ROCm before 7.0 also sets the last error for a pending event.
          gpu_ignore(done);
          if (pinned_) {
            gpu_check(SPFFT_RT(EventSynchronize)(event), "EventSynchronize");
          } else {
            gpu_check(SPFFT_RT(StreamWaitEvent)(stream, event, 0), "StreamWaitEvent");
          }
        } else {
          gpu_check(done, "EventQuery");
        }
      } catch (...) {
        // Not usable on stream: back to the cache, or freed if caching fails. A user may have gone
        // away meanwhile, which only returns the cached blocks if none is in use.
        std::optional<Block> uncached;
        std::vector<Block> unused;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          const auto it = in_use_.find(ptr);
          uncached.emplace(std::move(it->second));
          in_use_.erase(it);
          try {
            cached_.push_back(std::move(*uncached));
            uncached.reset();
          } catch (...) {
          }
          unused = take_unused();
        }
        if (uncached) {
          if (uncached->event.get() != nullptr) {
            gpu_ignore(SPFFT_RT(EventSynchronize)(uncached->event.get()));
          }
          free_block(uncached->ptr);
          note_freed(0);
        }
        free_blocks(unused);
        throw;
      }
    }
    return ptr;
  }

  bool pinned_ = false;
  int device_ = 0;
  std::mutex mutex_;
  std::condition_variable reclaim_cv_;
  std::size_t pending_frees_ = 0;  // batches of blocks being freed without the lock
  std::uint64_t free_epoch_ = 0;   // incremented after blocks were freed
  std::size_t num_users_ = 0;
  std::unordered_map<void*, Block> in_use_;
  std::vector<Block> cached_;
};

// The pools of a device, by memory type (GPU or Pinned). The pools are never destroyed: freeing at
// program exit could run after the GPU runtime has shut down, and every block is freed when its
// last user goes away.
std::mutex& pools_mutex() noexcept {
  static auto* mutex = new std::mutex();
  return *mutex;
}

std::unordered_map<int, std::unique_ptr<DevicePool>>& pools() noexcept {
  static auto* pools = new std::unordered_map<int, std::unique_ptr<DevicePool>>();
  return *pools;
}

[[nodiscard]] int pool_key(int device, MemoryType type) noexcept {
  return 2 * device + (type == MemoryType::Pinned ? 1 : 0);
}

// The pool of memory type of a device, created if needed.
DevicePool& device_pool(int device, MemoryType type) {
  std::lock_guard<std::mutex> lock(pools_mutex());
  auto& pool = pools()[pool_key(device, type)];
  if (!pool) {
    pool = std::make_unique<DevicePool>(type, device);
  }
  return *pool;
}

// The pool of memory type of a device if it exists, without creating one.
DevicePool* find_device_pool(int device, MemoryType type) noexcept {
  try {
    std::lock_guard<std::mutex> lock(pools_mutex());
    const auto it = pools().find(pool_key(device, type));
    return it == pools().end() ? nullptr : it->second.get();
  } catch (...) {
    return nullptr;
  }
}

// Returns ptr to the pool of the device it was allocated on, also when another device is current.
void release_to_pool(void* ptr, MemoryType type, GpuStream stream) noexcept {
  int current = 0;
  if (const GpuStatus st = SPFFT_RT(GetDevice)(&current); st != kGpuSuccess) {
    gpu_ignore(st);
    return;
  }
  if (DevicePool* pool = find_device_pool(current, type); pool && pool->release(ptr, stream)) {
    return;
  }
  int count = 0;
  if (const GpuStatus st = SPFFT_RT(GetDeviceCount)(&count); st != kGpuSuccess) {
    gpu_ignore(st);
    return;
  }
  for (int device = 0; device < count; ++device) {
    if (device == current) {
      continue;
    }
    // Only the owning pool switches devices.
    if (DevicePool* pool = find_device_pool(device, type); pool && pool->owns(ptr)) {
      pool->release(ptr, stream);
      return;
    }
  }
}

}  // namespace

GpuPoolUser::GpuPoolUser(int device_id, void* retired_stream)
    : device_id_(device_id), retired_stream_(retired_stream) {
  DevicePool& gpu = device_pool(device_id_, MemoryType::GPU);
  DevicePool& pinned = device_pool(device_id_, MemoryType::Pinned);
  gpu.add_user();
  pinned.add_user();
}

GpuPoolUser::~GpuPoolUser() noexcept { reset(); }

GpuPoolUser::GpuPoolUser(GpuPoolUser&& other) noexcept
    : device_id_(std::exchange(other.device_id_, -1)),
      retired_stream_(std::exchange(other.retired_stream_, nullptr)) {}

GpuPoolUser& GpuPoolUser::operator=(GpuPoolUser&& other) noexcept {
  if (this != &other) {
    reset();
    device_id_ = std::exchange(other.device_id_, -1);
    retired_stream_ = std::exchange(other.retired_stream_, nullptr);
  }
  return *this;
}

void GpuPoolUser::reset() noexcept {
  if (device_id_ >= 0) {
    NoThrowGpuDeviceGuard guard(device_id_);
    const auto retired = static_cast<GpuStream>(retired_stream_);
    if (retired != nullptr) {
      gpu_ignore(SPFFT_RT(StreamSynchronize)(retired));
    }
    // The constructor created both pools.
    for (MemoryType type : {MemoryType::GPU, MemoryType::Pinned}) {
      if (DevicePool* pool = find_device_pool(device_id_, type)) {
        pool->remove_user(retired);
      }
    }
    device_id_ = -1;
    retired_stream_ = nullptr;
  }
}

void* gpu_allocate(std::size_t size, MemoryType memory_type, void* gpu_stream) {
  if (memory_type != MemoryType::GPU && memory_type != MemoryType::Pinned) {
    throw InternalError("SpFFT: Invalid memory type for GPU allocation");
  }
  return device_pool(gpu_get_device(), memory_type)
      .acquire(size, static_cast<GpuStream>(gpu_stream));
}

void gpu_deallocate(void* ptr, MemoryType memory_type, void* gpu_stream) noexcept {
  if (memory_type == MemoryType::GPU || memory_type == MemoryType::Pinned) {
    release_to_pool(ptr, memory_type, static_cast<GpuStream>(gpu_stream));
  }
}

}  // namespace spfft::detail

#undef SPFFT_RT
