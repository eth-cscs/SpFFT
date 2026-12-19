// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "spfft/gpu/tuning/types.hpp"

namespace spfft::detail::gpu_fft::profiles {

// Baseline policy for AMD CDNA / wave64 GPUs without a dedicated architecture profile.
// Coalesced row widths (128-byte cache lines) and few-line z/y scaling were measured on an
// MI300A (228 CUs). Bank-conflict padding was slower than the conflicts it removed.
inline constexpr Policy kRocmWave64Policy{
    .warp = 64,
    .pad_fp64_bank_conflicts = false,
    .min_y_row_bytes = 128,
    .min_z_row_bytes = 0,
    .min_z_row_elements = 8,
    .packed_real_min_threads = 1,
    .few_line =
        {
            .z_threads_per_mp_num = 64 * 1024,
            .z_threads_per_mp_den = 228,
            .y_thread_budget = 320,
            .z_max_options = 4,
            .y_max_options = 1,
            .allow_pow2 = true,
            .max_first_radix = 31,
        },
};

inline constexpr Profile rocm_wave64{
    .id = "rocm_wave64",
    .policy = kRocmWave64Policy,
};

}  // namespace spfft::detail::gpu_fft::profiles
