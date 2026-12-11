// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/config.h>
#include <spfft/spfft.h>
#include <spfft/allocator.hpp>
#include <spfft/exceptions.hpp>

#ifdef SPFFT_GPU
#include "spfft/gpu/memory.hpp"
#endif

#ifdef _WIN32
#include <malloc.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <utility>

namespace spfft::detail {

inline constexpr std::size_t kHostAlignment = 64;

[[nodiscard]] inline std::size_t checked_mul(std::size_t a, std::size_t b, const char* what) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw InputError(what);
  }
  return a * b;
}

[[nodiscard]] inline std::size_t checked_add(std::size_t a, std::size_t b, const char* what) {
  if (b > std::numeric_limits<std::size_t>::max() - a) {
    throw InputError(what);
  }
  return a + b;
}

// value rounded up to a multiple of alignment (> 0).
[[nodiscard]] inline std::size_t align_up(std::size_t value, std::size_t alignment) {
  if (alignment == 0) {
    throw InternalError("SpFFT: Zero alignment");
  }
  if (value > std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
    throw MemoryAllocError("SpFFT: Allocation size overflow");
  }
  return ((value + alignment - 1) / alignment) * alignment;
}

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

class DefaultAllocator final : public Allocator {
public:
  void* allocate(std::size_t size, std::size_t alignment, MemoryType memory_type,
                 [[maybe_unused]] void* gpu_stream) override {
    if (size == 0) {
      throw InternalError("SpFFT: Zero-byte allocation requested");
    }
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
      throw InternalError("SpFFT: Allocation alignment must be a power of two");
    }
    if (memory_type == MemoryType::Host) {
      const std::size_t effective_align = std::max(alignment, alignof(void*));
      const std::size_t alloc_size = align_up(size, effective_align);
      void* ptr = aligned_host_alloc(effective_align, alloc_size);
      if (!ptr) {
        throw MemoryAllocError("SpFFT: Host memory allocation failed");
      }
      return ptr;
    }
#ifdef SPFFT_GPU
    // The blocks of the GPU and pinned memory pools are aligned to kGpuAlignment.
    if (alignment > kGpuAlignment) {
      throw InternalError("SpFFT: GPU allocation alignment exceeds the alignment of the pool");
    }
    return gpu_allocate(size, memory_type, gpu_stream);
#else
    throw NotImplementedError("SpFFT: Non-host memory allocation is not supported in this build");
#endif
  }

  void deallocate(void* ptr, std::size_t /*size*/, std::size_t /*alignment*/,
                  MemoryType memory_type, [[maybe_unused]] void* gpu_stream) noexcept override {
    if (!ptr) {
      return;
    }
    if (memory_type == MemoryType::Host) {
      aligned_host_free(ptr);
      return;
    }
#ifdef SPFFT_GPU
    gpu_deallocate(ptr, memory_type, gpu_stream);
#endif
  }
};

inline std::shared_ptr<Allocator> default_allocator() {
  static auto instance = std::make_shared<DefaultAllocator>();
  return instance;
}

inline std::shared_ptr<Allocator> default_host_allocator() { return default_allocator(); }

class CAllocatorAdapter final : public Allocator {
public:
  explicit CAllocatorAdapter(SpfftAllocator desc) noexcept : desc_(desc) {}

  void* allocate(std::size_t size, std::size_t alignment, MemoryType memory_type,
                 void* gpu_stream) override {
    void* ptr = desc_.allocate(size, alignment, static_cast<SpfftMemoryType>(memory_type),
                               gpu_stream, desc_.user_data);
    if (!ptr) {
      throw MemoryAllocError("SpFFT: Custom C allocator returned NULL");
    }
    return ptr;
  }

  void deallocate(void* ptr, std::size_t size, std::size_t alignment, MemoryType memory_type,
                  void* gpu_stream) noexcept override {
    if (ptr) {
      desc_.deallocate(ptr, size, alignment, static_cast<SpfftMemoryType>(memory_type), gpu_stream,
                       desc_.user_data);
    }
  }

  [[nodiscard]] const SpfftAllocator& descriptor() const noexcept { return desc_; }

private:
  SpfftAllocator desc_;
};

// Move-only RAII buffer allocated from a spfft::Allocator. Never requests size == 0.
template <typename ElemT>
class ScopedBuffer {
public:
  ScopedBuffer() noexcept = default;

  ScopedBuffer(std::shared_ptr<Allocator> alloc, std::size_t count,
               std::size_t alignment = kHostAlignment)
      : ScopedBuffer(std::move(alloc), count, MemoryType::Host, nullptr, alignment) {}

  ScopedBuffer(std::shared_ptr<Allocator> alloc, std::size_t count, MemoryType memory_type,
               void* gpu_stream, std::size_t alignment)
      : alloc_(std::move(alloc)),
        count_(count),
        alignment_(alignment),
        memory_type_(memory_type),
        gpu_stream_(gpu_stream) {
    if (count_ > 0) {
      if (count_ > std::numeric_limits<std::size_t>::max() / sizeof(ElemT)) {
        throw MemoryAllocError("SpFFT: Buffer allocation size overflow");
      }
      bytes_ = count_ * sizeof(ElemT);
      void* raw = alloc_->allocate(bytes_, alignment_, memory_type_, gpu_stream_);
      if (!raw) {
        throw MemoryAllocError("SpFFT: Allocator returned nullptr");
      }
      if (alignment_ > 0 && (reinterpret_cast<std::uintptr_t>(raw) & (alignment_ - 1)) != 0) {
        alloc_->deallocate(raw, bytes_, alignment_, memory_type_, gpu_stream_);
        throw MemoryAllocError("SpFFT: Allocator returned memory without the requested alignment");
      }
      ptr_ = static_cast<ElemT*>(raw);
    }
  }

  ~ScopedBuffer() { reset(); }

  ScopedBuffer(const ScopedBuffer&) = delete;
  ScopedBuffer& operator=(const ScopedBuffer&) = delete;

  ScopedBuffer(ScopedBuffer&& other) noexcept
      : alloc_(std::move(other.alloc_)),
        ptr_(std::exchange(other.ptr_, nullptr)),
        count_(std::exchange(other.count_, 0)),
        bytes_(std::exchange(other.bytes_, 0)),
        alignment_(other.alignment_),
        memory_type_(other.memory_type_),
        gpu_stream_(other.gpu_stream_) {}

  ScopedBuffer& operator=(ScopedBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      alloc_ = std::move(other.alloc_);
      ptr_ = std::exchange(other.ptr_, nullptr);
      count_ = std::exchange(other.count_, 0);
      bytes_ = std::exchange(other.bytes_, 0);
      alignment_ = other.alignment_;
      memory_type_ = other.memory_type_;
      gpu_stream_ = other.gpu_stream_;
    }
    return *this;
  }

  void reset() noexcept {
    if (ptr_) {
      alloc_->deallocate(ptr_, bytes_, alignment_, memory_type_, gpu_stream_);
      ptr_ = nullptr;
      count_ = 0;
      bytes_ = 0;
    }
  }

  [[nodiscard]] ElemT* data() noexcept { return ptr_; }
  [[nodiscard]] const ElemT* data() const noexcept { return ptr_; }
  [[nodiscard]] std::size_t size() const noexcept { return count_; }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] bool empty() const noexcept { return count_ == 0; }

private:
  std::shared_ptr<Allocator> alloc_;
  ElemT* ptr_ = nullptr;
  std::size_t count_ = 0;
  std::size_t bytes_ = 0;
  std::size_t alignment_ = kHostAlignment;
  MemoryType memory_type_ = MemoryType::Host;
  void* gpu_stream_ = nullptr;
};

}  // namespace spfft::detail
