// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/config.h>
#include <spfft/spfft.h>
#include <spfft/allocator.hpp>
#include <spfft/exceptions.hpp>

#include "spfft/host/memory.hpp"

#ifdef SPFFT_GPU
#include "spfft/gpu/memory.hpp"
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>

namespace spfft::detail {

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
      return host_pool_->acquire(size, alignment);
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
      host_pool_->release(ptr);
      return;
    }
#ifdef SPFFT_GPU
    gpu_deallocate(ptr, memory_type, gpu_stream);
#endif
  }

  [[nodiscard]] const std::shared_ptr<HostPool>& host_pool() const noexcept { return host_pool_; }

private:
  // Owned here rather than by a static object, so that plans, which share ownership of their
  // allocator, can outlive the static objects of the library.
  std::shared_ptr<HostPool> host_pool_ = std::make_shared<HostPool>();
};

inline std::shared_ptr<DefaultAllocator> default_allocator() {
  static auto instance = std::make_shared<DefaultAllocator>();
  return instance;
}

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
