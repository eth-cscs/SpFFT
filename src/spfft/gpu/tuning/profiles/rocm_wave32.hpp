// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "spfft/gpu/tuning/profiles/rocm_wave64.hpp"

namespace spfft::detail::gpu_fft::profiles {

// Baseline policy for AMD RDNA / wave32 GPUs (gfx10xx, gfx11xx, gfx12xx).
// Inherits the ROCm baseline with 32-wide wavefronts so AOT and runtime launch geometry match.
inline constexpr Policy kRocmWave32Policy = [] {
  auto p = kRocmWave64Policy;
  p.warp = 32;
  return p;
}();

inline constexpr Profile rocm_wave32{
    .id = "rocm_wave32",
    .policy = kRocmWave32Policy,
};

}  // namespace spfft::detail::gpu_fft::profiles
