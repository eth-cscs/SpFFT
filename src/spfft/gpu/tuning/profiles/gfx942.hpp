// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "spfft/gpu/tuning/profiles/rocm_wave64.hpp"

namespace spfft::detail::gpu_fft::profiles {

// Lengths where kGfx942Policy was clearly slower than the best parameters, timed on 128 x 128 x n
// to 192 x 192 x n grids with four sphere radii. The time saved is relative to the policy.
inline constexpr AlgorithmEntry kGfx942Algorithms[] = {
    // Backward z passes with Rader: 32% (FP64) and 50% (FP32) for 157, 20% and 47% for 199.
    {{.n = 157, .axis = 2, .forward = 0}, {.method = Method::Bluestein, .padding = 320}},
    {{.n = 199, .axis = 2, .forward = 0}, {.method = Method::Bluestein, .padding = 448}},
    // Forward z passes with length 512: 35% (FP64) and 28% (FP32), with the order below.
    {{.n = 227, .axis = 2, .forward = 1}, {.method = Method::Bluestein, .padding = 490}},
};

inline constexpr ParameterEntry kGfx942Parameters[] = {
    {{.n = 227, .axis = 2, .forward = 1},
     {.length = 490, .split = 1, .stage = 490},
     {.threads = 70, .batch = 8, .order = {7, 10, 7}}},
    // The policy does not cover 17 x 31, and the baseline takes too few rows per block: 11-40%.
    {{.n = 527, .axis = 1},
     {.length = 527, .split = 1, .stage = 527},
     {.threads = 31, .batch = 15, .order = {17, 31}}},
    {{.n = 527, .axis = 2},
     {.length = 527, .split = 1, .stage = 527},
     {.threads = 31, .batch = 15, .order = {17, 31}}},
};

// Bluestein lengths that ran fast for their size. Taking the shortest 7-smooth length instead was
// about 1% slower for transforms of more than 128 values, and 1-2% faster below.
inline constexpr int kGfx942Paddings[] = {288,  320,  336,  378,  448,  512,  567,
                                          625,  672,  768,  896,  1024, 1152, 1250,
                                          1344, 1536, 1600, 1792, 1920, 2048};

// Chosen from pass times on 160 x 160 x n grids for lengths 16-1024, in FP32 and FP64. On average,
// passes take 12% less time than with the baseline geometry, two_stage and wide_last, and within 1%
// of a table with measured parameters for every length. Lengths 1025-2048 played no part in the
// choice and take 16% less time.
// - balanced: larger radices need fewer stages, but radices above 8 were slower in y and z.
// - convolution: Rader was faster than Bluestein up to a prime factor of 19 in P - 1.
// - max_single_radix_x_batch: 32 lines instead of up to 128 are 2-6% faster in backward x.
inline constexpr Policy kGfx942Policy = [] {
  Policy policy = kRocmWave64Policy;
  policy.max_single_radix_x_batch = 32;
  policy.balanced = {.max_radix = 8,
                     .max_merged_radix = 10,
                     .min_length = 14,
                     .max_length = 2048,
                     .max_x_threads = 256,
                     .max_short_x_length = 256};
  policy.convolution = {.max_rader_prime = 19};
  return policy;
}();

inline constexpr Profile gfx942{.id = "gfx942",
                                .policy = kGfx942Policy,
                                .algorithms = kGfx942Algorithms,
                                .parameters = kGfx942Parameters,
                                .paddings = kGfx942Paddings};

}  // namespace spfft::detail::gpu_fft::profiles
