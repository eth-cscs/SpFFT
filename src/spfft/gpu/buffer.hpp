// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/allocator.hpp>

#include "spfft/allocator_util.hpp"
#include "spfft/gpu/runtime.hpp"

#include <cstddef>
#include <memory>
#include <utility>

namespace spfft::detail {

// Move-only RAII buffer of GPU or pinned memory. The allocator is called with device_id as the
// current device, both when allocating and when releasing the memory.
template <typename ElemT>
class GpuBuffer {
public:
  GpuBuffer() noexcept = default;

  GpuBuffer(std::shared_ptr<Allocator> alloc, std::size_t count, MemoryType memory_type,
            GpuStream stream, std::size_t alignment, int device_id)
      : buffer_(
            allocate_on_device(std::move(alloc), count, memory_type, stream, alignment, device_id)),
        device_id_(device_id) {}

  ~GpuBuffer() { reset(); }

  GpuBuffer(const GpuBuffer&) = delete;
  GpuBuffer& operator=(const GpuBuffer&) = delete;

  GpuBuffer(GpuBuffer&& other) noexcept = default;

  GpuBuffer& operator=(GpuBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      buffer_ = std::move(other.buffer_);
      device_id_ = other.device_id_;
    }
    return *this;
  }

  void reset() noexcept {
    if (buffer_.data()) {
      NoThrowGpuDeviceGuard guard(device_id_);
      buffer_.reset();
    }
  }

  [[nodiscard]] ElemT* data() noexcept { return buffer_.data(); }
  [[nodiscard]] const ElemT* data() const noexcept { return buffer_.data(); }
  [[nodiscard]] std::size_t size() const noexcept { return buffer_.size(); }
  [[nodiscard]] std::size_t bytes() const noexcept { return buffer_.bytes(); }
  [[nodiscard]] bool empty() const noexcept { return buffer_.empty(); }

private:
  static ScopedBuffer<ElemT> allocate_on_device(std::shared_ptr<Allocator> alloc, std::size_t count,
                                                MemoryType memory_type, GpuStream stream,
                                                std::size_t alignment, int device_id) {
    if (count == 0) {
      return {};
    }
    GpuDeviceGuard guard(device_id);
    return ScopedBuffer<ElemT>(std::move(alloc), count, memory_type, static_cast<void*>(stream),
                               alignment);
  }

  ScopedBuffer<ElemT> buffer_;
  int device_id_ = 0;
};

}  // namespace spfft::detail
