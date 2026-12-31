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
    // Entries for 81, 103, 229 and 677, here and below: timed in C2C and R2C on n x n x n and
    // 12 x 12 x n to 160 x 160 x n grids. Bluestein instead of Rader with a radix of 17 or 19 takes
    // 15-45% less time for 103 and 25-60% for 229. Forward z passes of 229 stay with Rader, and y
    // passes gain little.
    {{.n = 103, .axis = 2, .forward = 1}, {.method = Method::Bluestein, .padding = 210}},
    {{.n = 103, .axis = 2}, {.method = Method::Bluestein, .padding = 216}},
    // Rader is faster with more lines: 9-25% in complex x and 12-16% in FP64 y on 160 x 160 grids.
    {{.n = 103, .axis = 1, .bytes = 8}, {.method = Method::Bluestein, .padding = 216}},
    {{.n = 103, .axis = 1, .max_lines = 64}, {.method = Method::Bluestein, .padding = 216}},
    {{.n = 103, .axis = 0, .real = 1}, {.method = Method::Bluestein, .padding = 216}},
    {{.n = 103, .axis = 0, .max_lines = 12000}, {.method = Method::Bluestein, .padding = 216}},
    {{.n = 229, .axis = 2, .forward = 0}, {.method = Method::Bluestein, .padding = 512}},
    {{.n = 229, .axis = 0}, {.method = Method::Bluestein, .padding = 512}},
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
    // Four radices of 3 instead of 9 x 9: 22-35% in y and z, 5-18% in x, but not in real forward x.
    {{.n = 81, .axis = 0, .forward = 0},
     {.length = 81, .split = 1, .stage = 81},
     {.threads = 27, .batch = 4, .order = {3, 3, 3, 3}}},
    {{.n = 81, .axis = 0, .real = 0},
     {.length = 81, .split = 1, .stage = 81},
     {.threads = 27, .batch = 4, .order = {3, 3, 3, 3}}},
    {{.n = 81, .axis = 1},
     {.length = 81, .split = 1, .stage = 81},
     {.threads = 27, .order = {3, 3, 3, 3}}},
    {{.n = 81, .axis = 2},
     {.length = 81, .split = 1, .stage = 81},
     {.threads = 27, .order = {3, 3, 3, 3}}},
    // The policy limits Bluestein tiles to 8 rows. These are faster with 16 in FP32.
    {{.n = 103, .axis = 1, .bytes = 8}, {.length = 216, .split = 1, .stage = 216}, {.batch = 16}},
    {{.n = 103, .axis = 2, .bytes = 8}, {.length = 216, .split = 1, .stage = 216}, {.batch = 16}},
    {{.n = 103, .axis = 2, .bytes = 8}, {.length = 210, .split = 1, .stage = 210}, {.batch = 16}},
    {{.n = 229, .axis = 2, .bytes = 8}, {.length = 512, .split = 1, .stage = 512}, {.batch = 16}},
    // More threads per line for Rader with 676 = 13 x 4 x 13: 6-40%. Even more threads or fewer
    // rows are faster on small grids, but slower on large ones.
    {{.n = 677, .axis = 0},
     {.length = 676, .split = 1, .stage = 676},
     {.threads = 169, .batch = 1}},
    {{.n = 677, .axis = 2, .bytes = 16, .forward = 0},
     {.length = 676, .split = 1, .stage = 676},
     {.threads = 84, .batch = 3}},
    {{.n = 677, .axis = 2, .bytes = 8, .forward = 0, .max_lines = 4000},
     {.length = 676, .split = 1, .stage = 676},
     {.threads = 84, .batch = 3}},
    {{.n = 677, .bytes = 16},
     {.length = 676, .split = 1, .stage = 676},
     {.threads = 169, .batch = 6}},
    {{.n = 677, .axis = 1},
     {.length = 676, .split = 1, .stage = 676},
     {.threads = 84, .batch = 12}},
    {{.n = 677, .axis = 2, .forward = 1},
     {.length = 676, .split = 1, .stage = 676},
     {.threads = 84, .batch = 12}},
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
// - max_short_rader_length: small tiles with few threads leave most lanes idle, on small grids in
//   particular. Three times the threads take 17% less time up to 64 values.
// - max_radix*_block_threads: more threads per block spill registers and take up to 3 times as long
//   in FP64. In FP32, blocks with fewer threads were slower.
// - max_single_radix_x_batch: 32 lines instead of up to 128 are 2-6% faster in backward x.
inline constexpr Policy kGfx942Policy = [] {
  Policy policy = kRocmWave64Policy;
  policy.max_single_radix_x_batch = 32;
  policy.balanced = {.max_radix = 8,
                     .max_merged_radix = 10,
                     .min_length = 14,
                     .max_length = 2048,
                     .max_x_threads = 256,
                     .max_short_x_length = 256,
                     .max_short_rader_length = 128,
                     .max_radix23_block_threads = 768,
                     .max_radix29_block_threads = 512};
  policy.convolution = {.max_rader_prime = 19};
  return policy;
}();

inline constexpr Profile gfx942{.id = "gfx942",
                                .policy = kGfx942Policy,
                                .algorithms = kGfx942Algorithms,
                                .parameters = kGfx942Parameters,
                                .paddings = kGfx942Paddings};

}  // namespace spfft::detail::gpu_fft::profiles
