// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "spfft/gpu/tuning/types.hpp"

namespace spfft::detail::gpu_fft::profiles {

// Baseline policy for NVIDIA GPUs without a dedicated architecture profile.
// Bank-conflict padding, packed real x minimum thread count, and z-pass few-line scaling
// were measured on a GH200 (132 SMs).
inline constexpr Policy kCudaDefaultPolicy{
    .warp = 32,
    .pad_fp64_bank_conflicts = true,
    .min_y_row_bytes = 64,
    .min_z_row_bytes = 64,
    .min_z_row_elements = 0,
    .packed_real_min_threads = 8,
    .few_line =
        {
            .z_threads_per_mp_num = 90 * 1024,
            .z_threads_per_mp_den = 132,
            .y_thread_budget = 0,
            .z_max_options = 4,
            .y_max_options = 0,
            .allow_pow2 = false,
            .max_first_radix = 10,
        },
};

inline constexpr Profile cuda_default{
    .id = "cuda_default",
    .policy = kCudaDefaultPolicy,
};

}  // namespace spfft::detail::gpu_fft::profiles
