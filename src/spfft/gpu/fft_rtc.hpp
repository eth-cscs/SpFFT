// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Kernels of the GPU FFT: precompiled (gpu/fft_aot.cuh) or compiled at runtime with NVRTC or
// hipRTC, and their launch. Runtime-compiled kernels are cached for the lifetime of the process.

#include "spfft/gpu/runtime.hpp"

#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace spfft::detail::gpu_fft {

// A kernel function: precompiled (a host stub) or compiled at runtime.
struct Kernel {
  const void* fn = nullptr;
  bool runtime = false;

  [[nodiscard]] explicit operator bool() const noexcept { return fn != nullptr; }
};

// Shared memory limits of a block on a device.
struct DeviceLimits {
  std::size_t shared_per_block = 0;  // without opting in
  std::size_t shared_optin = 0;      // with MaxDynamicSharedMemorySize raised
};

[[nodiscard]] DeviceLimits device_limits(int device_id);

// Whether the precompiled kernel fn has an image for the active device.
[[nodiscard]] bool precompiled_available(const void* fn);

// Compile the kernels named by the C++ name expressions (e.g. "&ns::kernel<float2, 3>") of the
// embedded FFT sources for device device_id, or take them from the cache. Throws GPUFFTError if
// the compilation fails.
[[nodiscard]] std::vector<Kernel> compile_kernels(std::span<const std::string> expressions,
                                                  int device_id);

// Allow the kernel bytes of dynamic shared memory on device_id (the active device).
void set_max_dynamic_shared(const Kernel& kernel, int bytes, int device_id);

// Launch the kernel on a grid of grid_x * grid_y blocks of block threads.
void launch(const Kernel& kernel, unsigned grid_x, unsigned grid_y, unsigned block, unsigned shared,
            GpuStream stream, void** args);

}  // namespace spfft::detail::gpu_fft
