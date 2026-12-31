// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/config.h>

#include <spfft/exceptions.hpp>

#if defined(SPFFT_CUDA)
#include <cuda_runtime_api.h>
#define SPFFT_GPU_PREFIX(val) cuda##val
#elif defined(SPFFT_ROCM)
#include <hip/hip_runtime_api.h>
#define SPFFT_GPU_PREFIX(val) hip##val
#else
#error "Expected SPFFT_CUDA or SPFFT_ROCM to be defined"
#endif

#include <cstddef>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

namespace spfft::detail {

using GpuStatus = SPFFT_GPU_PREFIX(Error_t);
using GpuStream = SPFFT_GPU_PREFIX(Stream_t);
using GpuEvent = SPFFT_GPU_PREFIX(Event_t);
using GpuMemcpyKind = SPFFT_GPU_PREFIX(MemcpyKind);

#ifdef SPFFT_CUDA
using GpuPointerAttributes = cudaPointerAttributes;
#else
using GpuPointerAttributes = hipPointerAttribute_t;
#endif

inline constexpr GpuStatus kGpuSuccess = SPFFT_GPU_PREFIX(Success);
#if defined(SPFFT_CUDA)
inline constexpr GpuStatus kGpuErrorMemoryAllocation = cudaErrorMemoryAllocation;
#elif defined(SPFFT_ROCM)
inline constexpr GpuStatus kGpuErrorMemoryAllocation = hipErrorOutOfMemory;
#endif
inline constexpr GpuStatus kGpuErrorInvalidValue = SPFFT_GPU_PREFIX(ErrorInvalidValue);

inline constexpr GpuMemcpyKind kMemcpyH2D = SPFFT_GPU_PREFIX(MemcpyHostToDevice);
inline constexpr GpuMemcpyKind kMemcpyD2H = SPFFT_GPU_PREFIX(MemcpyDeviceToHost);
inline constexpr GpuMemcpyKind kMemcpyD2D = SPFFT_GPU_PREFIX(MemcpyDeviceToDevice);
inline constexpr GpuMemcpyKind kMemcpyDefault = SPFFT_GPU_PREFIX(MemcpyDefault);

// Throws for a failed status. The failed call also set the per-thread last error, which is cleared,
// so that a later gpu_check_last_error() does not report it again.
inline void gpu_check(GpuStatus status, const char* context = nullptr) {
  if (status != kGpuSuccess) {
    std::ignore = SPFFT_GPU_PREFIX(GetLastError)();
    const char* name = SPFFT_GPU_PREFIX(GetErrorName)(status);
    const char* desc = SPFFT_GPU_PREFIX(GetErrorString)(status);
    std::string msg = "SpFFT: GPU error";
    if (context) {
      msg += " in ";
      msg += context;
    }
    msg += ": ";
    if (name) {
      msg += name;
    }
    if (desc) {
      msg += " (";
      msg += desc;
      msg += ")";
    }
    if (status == kGpuErrorMemoryAllocation) {
      throw MemoryAllocError(msg);
    }
    throw GPUError(msg);
  }
}

inline void gpu_check_last_error(const char* context = nullptr) {
  gpu_check(SPFFT_GPU_PREFIX(GetLastError)(), context);
}

// Clears the per-thread last error, e.g. one set by a failed call inside another library.
inline void gpu_clear_last_error() noexcept { std::ignore = SPFFT_GPU_PREFIX(GetLastError)(); }

// Ignores the status of a call that may fail (cleanup in destructors and error paths), clearing the
// per-thread last error it set on failure.
inline void gpu_ignore(GpuStatus status) noexcept {
  if (status != kGpuSuccess) {
    std::ignore = SPFFT_GPU_PREFIX(GetLastError)();
  }
}

[[nodiscard]] inline bool gpu_device_available() noexcept {
  int count = 0;
  const GpuStatus st = SPFFT_GPU_PREFIX(GetDeviceCount)(&count);
  if (st != kGpuSuccess) {
    std::ignore = SPFFT_GPU_PREFIX(GetLastError)();
    return false;
  }
  return count > 0;
}

[[nodiscard]] inline int gpu_get_device_count() {
  int count = 0;
  gpu_check(SPFFT_GPU_PREFIX(GetDeviceCount)(&count), "GetDeviceCount");
  return count;
}

[[nodiscard]] inline int gpu_get_device() {
  int dev = 0;
  gpu_check(SPFFT_GPU_PREFIX(GetDevice)(&dev), "GetDevice");
  return dev;
}

// Shared memory a block on device_id can use without opting in to more.
[[nodiscard]] inline std::size_t gpu_max_shared_memory_per_block(int device_id) {
  int bytes = 0;
#ifdef SPFFT_CUDA
  gpu_check(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlock, device_id),
            "DeviceGetAttribute(MaxSharedMemoryPerBlock)");
#else
  gpu_check(hipDeviceGetAttribute(&bytes, hipDeviceAttributeMaxSharedMemoryPerBlock, device_id),
            "DeviceGetAttribute(MaxSharedMemoryPerBlock)");
#endif
  return static_cast<std::size_t>(bytes);
}

inline void gpu_init_context() {
  // Ensure primary context is initialized on the active device.
  gpu_check(SPFFT_GPU_PREFIX(Free)(nullptr), "Free(nullptr)");
}

// Whether ptr is device memory usable by kernels on device_id: memory of that device, or managed
// memory. Throws InputError for memory of another device, which kernels on device_id cannot
// access (without peer access).
[[nodiscard]] inline bool gpu_is_device_pointer(const void* ptr, int device_id) {
  if (!ptr) {
    return false;
  }
  GpuPointerAttributes attr{};
  const GpuStatus st = SPFFT_GPU_PREFIX(PointerGetAttributes)(&attr, ptr);
  if (st != kGpuSuccess) {
    std::ignore = SPFFT_GPU_PREFIX(GetLastError)();
    if (st == kGpuErrorInvalidValue) {
      // Unregistered host pointer on older runtimes.
      return false;
    }
    gpu_check(st, "PointerGetAttributes");
  }
#if (defined(SPFFT_CUDA) && (CUDART_VERSION >= 10000)) || \
    (defined(SPFFT_ROCM) && (HIP_VERSION_MAJOR >= 6))
  const auto mem_type = attr.type;
  if (mem_type == SPFFT_GPU_PREFIX(MemoryTypeManaged)) {
    return true;
  }
  const bool device = mem_type == SPFFT_GPU_PREFIX(MemoryTypeDevice);
#else
  if (attr.isManaged) {
    return true;
  }
  const bool device = attr.memoryType == SPFFT_GPU_PREFIX(MemoryTypeDevice);
#endif
  if (device && attr.device != device_id) {
    throw InputError("SpFFT: buffer is device memory of GPU " + std::to_string(attr.device) +
                     ", not of the plan's GPU " + std::to_string(device_id));
  }
  return device;
}

// Verify that a non-null user-provided stream belongs to device_id (the active device). Throws
// InputError if the stream belongs to another GPU, or GPUError if the runtime query fails.
inline void gpu_check_stream_device(GpuStream stream, int device_id) {
  if (!stream) {
    return;
  }
#if defined(SPFFT_CUDA)
  int stream_device = 0;
  gpu_check(cudaStreamGetDevice(stream, &stream_device), "StreamGetDevice");
  if (stream_device != device_id) {
    throw InputError("SpFFT: GPU stream belongs to GPU " + std::to_string(stream_device) +
                     ", not to the plan's GPU " + std::to_string(device_id));
  }
#elif defined(SPFFT_ROCM) && \
    (HIP_VERSION_MAJOR > 5 || (HIP_VERSION_MAJOR == 5 && HIP_VERSION_MINOR >= 6))
  hipDevice_t stream_device = 0;
  gpu_check(hipStreamGetDevice(stream, &stream_device), "StreamGetDevice");
  if (static_cast<int>(stream_device) != device_id) {
    throw InputError("SpFFT: GPU stream belongs to GPU " +
                     std::to_string(static_cast<int>(stream_device)) + ", not to the plan's GPU " +
                     std::to_string(device_id));
  }
#else
  (void)device_id;
#endif
}

inline void gpu_memcpy_async(void* dst, const void* src, std::size_t bytes, GpuMemcpyKind kind,
                             GpuStream stream) {
  if (bytes == 0) {
    return;
  }
  gpu_check(SPFFT_GPU_PREFIX(MemcpyAsync)(dst, src, bytes, kind, stream), "MemcpyAsync");
}

inline void gpu_memset_async(void* ptr, int value, std::size_t bytes, GpuStream stream) {
  if (bytes == 0) {
    return;
  }
  gpu_check(SPFFT_GPU_PREFIX(MemsetAsync)(ptr, value, bytes, stream), "MemsetAsync");
}

inline void gpu_stream_synchronize(GpuStream stream) {
  gpu_check(SPFFT_GPU_PREFIX(StreamSynchronize)(stream), "StreamSynchronize");
}

// Synchronizes a stream when its scope is left by an exception, so that the memory read or
// written by asynchronous copies on the stream (host vectors, caller buffers, pinned scratch)
// outlives them. Declare it after those buffers: it is destroyed first. On the normal path, either
// synchronize() (which reports errors) or dismiss() (when the caller does not wait for the stream).
class GpuStreamSyncGuard {
public:
  // device: the device of stream, switched to for the synchronization on unwinding (the active
  // device if negative). The null stream is the default stream of the active device.
  explicit GpuStreamSyncGuard(GpuStream stream, int device = -1) noexcept
      : stream_(stream), device_(device) {}

  ~GpuStreamSyncGuard() noexcept;

  GpuStreamSyncGuard(const GpuStreamSyncGuard&) = delete;
  GpuStreamSyncGuard& operator=(const GpuStreamSyncGuard&) = delete;

  void synchronize() {
    armed_ = false;
    gpu_stream_synchronize(stream_);
  }

  void dismiss() noexcept { armed_ = false; }

private:
  GpuStream stream_ = nullptr;
  int device_ = -1;
  bool armed_ = true;
};

// RAII guard switching active GPU device for the current scope and restoring it on exit.
class GpuDeviceGuard {
public:
  explicit GpuDeviceGuard(int target_device) : target_device_(target_device) {
    gpu_check(SPFFT_GPU_PREFIX(GetDevice)(&original_device_), "GetDevice");
    if (original_device_ != target_device_) {
      gpu_check(SPFFT_GPU_PREFIX(SetDevice)(target_device_), "SetDevice");
      switched_ = true;
    }
  }

  ~GpuDeviceGuard() {
    if (switched_) {
      gpu_ignore(SPFFT_GPU_PREFIX(SetDevice)(original_device_));
    }
  }

  GpuDeviceGuard(const GpuDeviceGuard&) = delete;
  GpuDeviceGuard& operator=(const GpuDeviceGuard&) = delete;
  GpuDeviceGuard(GpuDeviceGuard&&) = delete;
  GpuDeviceGuard& operator=(GpuDeviceGuard&&) = delete;

private:
  int target_device_ = 0;
  int original_device_ = 0;
  bool switched_ = false;
};

// Non-throwing device guard for destructors.
class NoThrowGpuDeviceGuard {
public:
  // Clears only the errors of its own failed calls, not errors pending before.
  explicit NoThrowGpuDeviceGuard(int target_device) noexcept {
    if (SPFFT_GPU_PREFIX(GetDevice)(&original_device_) != kGpuSuccess) {
      std::ignore = SPFFT_GPU_PREFIX(GetLastError)();
      return;
    }
    if (original_device_ != target_device) {
      if (SPFFT_GPU_PREFIX(SetDevice)(target_device) == kGpuSuccess) {
        switched_ = true;
      } else {
        std::ignore = SPFFT_GPU_PREFIX(GetLastError)();
      }
    }
  }

  ~NoThrowGpuDeviceGuard() noexcept {
    if (switched_) {
      gpu_ignore(SPFFT_GPU_PREFIX(SetDevice)(original_device_));
    }
  }

  NoThrowGpuDeviceGuard(const NoThrowGpuDeviceGuard&) = delete;
  NoThrowGpuDeviceGuard& operator=(const NoThrowGpuDeviceGuard&) = delete;

private:
  int original_device_ = 0;
  bool switched_ = false;
};

inline GpuStreamSyncGuard::~GpuStreamSyncGuard() noexcept {
  if (armed_) {
    std::optional<NoThrowGpuDeviceGuard> guard;
    if (device_ >= 0) {
      guard.emplace(device_);
    }
    gpu_ignore(SPFFT_GPU_PREFIX(StreamSynchronize)(stream_));
  }
}

// RAII move-only owner of a GPU stream created on a bound device. The stream is blocking: like
// the legacy default stream, it waits for work previously enqueued there, so device inputs written
// on the default stream (e.g. by cudaMemcpy) are complete before a plan reads them.
class GpuStreamHandle {
public:
  GpuStreamHandle() noexcept = default;

  explicit GpuStreamHandle(int device_id) : device_id_(device_id) {
    GpuDeviceGuard guard(device_id_);
    gpu_check(SPFFT_GPU_PREFIX(StreamCreateWithFlags)(&stream_, SPFFT_GPU_PREFIX(StreamDefault)),
              "StreamCreateWithFlags");
    owns_ = true;
  }

  ~GpuStreamHandle() noexcept { reset(); }

  GpuStreamHandle(const GpuStreamHandle&) = delete;
  GpuStreamHandle& operator=(const GpuStreamHandle&) = delete;

  GpuStreamHandle(GpuStreamHandle&& other) noexcept
      : device_id_(other.device_id_),
        stream_(std::exchange(other.stream_, nullptr)),
        owns_(std::exchange(other.owns_, false)) {}

  GpuStreamHandle& operator=(GpuStreamHandle&& other) noexcept {
    if (this != &other) {
      reset();
      device_id_ = other.device_id_;
      stream_ = std::exchange(other.stream_, nullptr);
      owns_ = std::exchange(other.owns_, false);
    }
    return *this;
  }

  void reset() noexcept {
    if (owns_) {
      NoThrowGpuDeviceGuard guard(device_id_);
      gpu_ignore(SPFFT_GPU_PREFIX(StreamSynchronize)(stream_));
      gpu_ignore(SPFFT_GPU_PREFIX(StreamDestroy)(stream_));
      stream_ = nullptr;
      owns_ = false;
    }
  }

  [[nodiscard]] GpuStream get() const noexcept { return stream_; }
  [[nodiscard]] explicit operator bool() const noexcept { return owns_; }

private:
  int device_id_ = 0;
  GpuStream stream_ = nullptr;
  bool owns_ = false;
};

// RAII move-only owner of a GPU event (timing disabled) created on a bound device.
class GpuEventHandle {
public:
  GpuEventHandle() noexcept = default;

  explicit GpuEventHandle(int device_id) : device_id_(device_id) {
    GpuDeviceGuard guard(device_id_);
    gpu_check(SPFFT_GPU_PREFIX(EventCreateWithFlags)(&event_, SPFFT_GPU_PREFIX(EventDisableTiming)),
              "EventCreateWithFlags");
    owns_ = true;
  }

  ~GpuEventHandle() noexcept { reset(); }

  GpuEventHandle(const GpuEventHandle&) = delete;
  GpuEventHandle& operator=(const GpuEventHandle&) = delete;

  GpuEventHandle(GpuEventHandle&& other) noexcept
      : device_id_(other.device_id_),
        event_(std::exchange(other.event_, nullptr)),
        owns_(std::exchange(other.owns_, false)) {}

  GpuEventHandle& operator=(GpuEventHandle&& other) noexcept {
    if (this != &other) {
      reset();
      device_id_ = other.device_id_;
      event_ = std::exchange(other.event_, nullptr);
      owns_ = std::exchange(other.owns_, false);
    }
    return *this;
  }

  void record(GpuStream stream) const {
    gpu_check(SPFFT_GPU_PREFIX(EventRecord)(event_, stream), "EventRecord");
  }

  void synchronize() const {
    gpu_check(SPFFT_GPU_PREFIX(EventSynchronize)(event_), "EventSynchronize");
  }

  void reset() noexcept {
    if (owns_) {
      NoThrowGpuDeviceGuard guard(device_id_);
      gpu_ignore(SPFFT_GPU_PREFIX(EventDestroy)(event_));
      event_ = nullptr;
      owns_ = false;
    }
  }

  [[nodiscard]] GpuEvent get() const noexcept { return event_; }

private:
  int device_id_ = 0;
  GpuEvent event_ = nullptr;
  bool owns_ = false;
};

}  // namespace spfft::detail

#undef SPFFT_GPU_PREFIX
