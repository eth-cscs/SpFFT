// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <string_view>

#include "spfft/gpu/fft_aot_lengths.hpp"
#include "spfft/gpu/tuning/types.hpp"

namespace spfft::detail::gpu_fft {

// Identifies a precompiled direct single-block kernel.
struct DirectKernelKey {
  int axis;       // 0 = x, 1 = y, 2 = z
  int n;          // physical length along axis (for packed real x, the full real length)
  int band;       // backward C2C x zero-band specialization, 0 for general kernel
  bool fp64;      // true for FP64, false for FP32
  bool forward;   // true for forward, false for backward
  bool real;      // R2C pass with real input or output (x, and z backward)
  bool multiply;  // forward x fused real-space multiplier variant
  Parameters params;
};

// Dispatch table exported by one compiled AOT profile object library.
struct AotCatalog {
  std::string_view profile_id;  // profile id (e.g. "sm_90"), or "" for fallback-all builds
  const void* probe_kernel;     // empty kernel compiled with this catalog's target architectures
  const void* (*fp32_bwd)(const DirectKernelKey&);
  const void* (*fp32_fwd)(const DirectKernelKey&);
  const void* (*fp64_bwd)(const DirectKernelKey&);
  const void* (*fp64_fwd)(const DirectKernelKey&);
  const void* (*multiply_x)(const DirectKernelKey&);
};

// Look up a precompiled single-block kernel available on device_id, preferring the catalog built
// for profile_id. Returns nullptr if no runnable precompiled kernel matches key.
[[nodiscard]] const void* precompiled(std::string_view profile_id, int device_id,
                                      const DirectKernelKey& key);

}  // namespace spfft::detail::gpu_fft
