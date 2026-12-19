// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "spfft/gpu/tuning/profiles/rocm_wave64.hpp"

namespace spfft::detail::gpu_fft::profiles {

// MI300A (gfx942): up to 19% faster overall. Fewer stages and, for 270 and 360, fewer idle lanes
// in the 64-wide wavefronts of the x pass.
inline constexpr RadixOrder kGfx942Orders[] = {
    {270, {5, 6, 3, 3}},
    {360, {6, 10, 6}},
    {400, {8, 10, 5}},
};

inline constexpr Profile gfx942{
    .id = "gfx942",
    .policy = kRocmWave64Policy,
    .algorithms = {},
    .parameters = {},
    .orders = kGfx942Orders,
    .direct_orders = {},
};

}  // namespace spfft::detail::gpu_fft::profiles
