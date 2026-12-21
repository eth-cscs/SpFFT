// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// GPU memory allocation entry points. This header does not include any GPU runtime headers, so
// host code (e.g. DefaultAllocator) can call into the GPU backend without depending on CUDA/HIP.

#include <spfft/allocator.hpp>

#include <cstddef>

namespace spfft::detail {

inline constexpr std::size_t kGpuAlignment = 256;

// Allocate GPU device memory (MemoryType::GPU) or pinned host memory (MemoryType::Pinned) on the
// current device. Throws on failure or for any other memory type.
void* gpu_allocate(std::size_t size, MemoryType memory_type, void* gpu_stream);

// Release memory from gpu_allocate(). Work queued on gpu_stream may still use it.
void gpu_deallocate(void* ptr, MemoryType memory_type, void* gpu_stream) noexcept;

// Device and pinned memory released to the pools of gpu_allocate() stays cached for reuse while a
// GpuPoolUser of the device exists (each GPU plan holds one), and is returned to the GPU runtime
// once there is neither a user nor memory in use.
class GpuPoolUser {
public:
  GpuPoolUser() noexcept = default;
  // retired_stream: if non-null, a plan-owned stream that will be destroyed right after this
  // GpuPoolUser; cached events recorded on it are synchronized and cleared on destruction.
  explicit GpuPoolUser(int device_id, void* retired_stream = nullptr);
  ~GpuPoolUser() noexcept;

  GpuPoolUser(const GpuPoolUser&) = delete;
  GpuPoolUser& operator=(const GpuPoolUser&) = delete;
  GpuPoolUser(GpuPoolUser&& other) noexcept;
  GpuPoolUser& operator=(GpuPoolUser&& other) noexcept;

private:
  void reset() noexcept;

  int device_id_ = -1;  // -1: none
  void* retired_stream_ = nullptr;
};

}  // namespace spfft::detail
