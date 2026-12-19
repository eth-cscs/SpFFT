// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <optional>
#include <string_view>

#include "spfft/gpu/fft_aot_lengths.hpp"
#include "spfft/gpu/fft_planner.hpp"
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

// Build the AOT catalog lookup key for a planned pass, or std::nullopt when the pass is outside
// the precompiled direct single-block catalog (multi-block, convolved, or unpacked even real x).
[[nodiscard]] inline std::optional<DirectKernelKey> direct_kernel_key(const PassRequest& q,
                                                                      const Selection& s,
                                                                      bool multiply = false) {
  const bool real_kernel = q.real && (q.axis == 0 || (q.axis == 2 && !q.forward));
  if (s.multi || s.algorithm.length != s.n ||
      (real_kernel && q.axis == 0 && !s.packed && q.n % 2 == 0)) {
    return std::nullopt;
  }
  return DirectKernelKey{
      q.axis, q.n, q.band, q.bytes == 16, q.forward, real_kernel, multiply, s.stages.front().params,
  };
}

// Whether a catalog built with machine code for native_targets (comma-separated, e.g.
// "sm_80,sm_90a" or "gfx90a,gfx942") runs on device_arch (e.g. "sm_86", "gfx942") without PTX
// JIT. CUDA machine code runs on the same major version with an equal or higher minor version,
// except arch-specific "a" targets, which run only on their exact architecture. ROCm code objects
// run only on their exact architecture (target features are left to the runtime probe).
[[nodiscard]] constexpr bool has_native_code(std::string_view native_targets,
                                             std::string_view device_arch, bool amd) {
  const auto sm_version = [](std::string_view arch, int& version) {
    if (!arch.starts_with("sm_") || arch.size() < 5) return false;
    version = 0;
    for (const char c : arch.substr(3)) {
      if (c < '0' || c > '9') return false;
      version = version * 10 + (c - '0');
    }
    return true;
  };
  int device = 0;
  if (!amd && !sm_version(device_arch, device)) return false;
  while (!native_targets.empty()) {
    const auto comma = native_targets.find(',');
    std::string_view target = native_targets.substr(0, comma);
    native_targets = comma == std::string_view::npos ? std::string_view{}
                                                     : native_targets.substr(comma + 1);
    if (amd) {
      if (target == device_arch) return true;
      continue;
    }
    const bool specific = target.ends_with('a');
    if (specific || target.ends_with('f')) target.remove_suffix(1);
    int binary = 0;
    if (!sm_version(target, binary)) continue;
    if (binary == device ||
        (!specific && binary / 10 == device / 10 && binary % 10 <= device % 10)) {
      return true;
    }
  }
  return false;
}

// Dispatch table exported by one compiled AOT profile object library.
struct AotCatalog {
  std::string_view profile_id;  // profile id (e.g. "sm_90"), or "" for fallback-all builds
  std::string_view native_targets;  // architectures with machine code (see has_native_code)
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

// Look up a precompiled kernel for a planned pass (returns nullptr if ineligible or not in
// catalog).
[[nodiscard]] const void* precompiled(std::string_view profile_id, int device_id,
                                      const PassRequest& q, const Selection& s,
                                      bool multiply = false);

}  // namespace spfft::detail::gpu_fft
