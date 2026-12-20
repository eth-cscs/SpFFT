// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "spfft/gpu/tuning/profiles/cuda_default.hpp"

namespace spfft::detail::gpu_fft::profiles {

// Measured tuning tables for sm_90 (GH200, 132 SMs). Each table is searched in order and the
// first matching entry wins, so put narrow entries before broad ones.
// See docs/concepts/gpu-tuning.md for benchmark commands that produce the values.

inline constexpr AlgorithmEntry kSm90Algorithms[] = {
    // FP64 sparse spheres with 64^2 to 128^2 rows. Split Rader cut the median forward
    // transform time by 16-20% versus the length-729 Bluestein entry below.
    {{.n = 314,
      .axis = 0,
      .bytes = 16,
      .forward = 1,
      .real = 0,
      .min_lines = 4096,
      .max_lines = 16384},
     {.method = Method::Rader}},
    {{.n = 262, .bytes = 16}, {.method = Method::Bluestein, .padding = 625}},
    {{.n = 314, .bytes = 16, .forward = 1}, {.method = Method::Bluestein, .padding = 729}},
    {{.n = 1002}, {.method = Method::Bluestein, .padding = 2048}},
    // FP64 sizes that were slower than SpFFT v1 (cuFFT) on N^3 spheres, from tune_sweep.py over
    // all axes and both directions: Bluestein lengths with fewer stages, 3-14% per axis.
    {{.n = 131, .axis = 1, .bytes = 16}, {.method = Method::Bluestein, .padding = 288}},
    {{.n = 173, .axis = 1, .bytes = 16}, {.method = Method::Bluestein, .padding = 375}},
    {{.n = 173, .axis = 2, .bytes = 16}, {.method = Method::Bluestein, .padding = 375}},
    {{.n = 179, .axis = 1, .bytes = 16}, {.method = Method::Bluestein, .padding = 375}},
    {{.n = 179, .axis = 2, .bytes = 16}, {.method = Method::Bluestein, .padding = 375}},
    {{.n = 526, .axis = 0, .bytes = 16}, {.method = Method::Bluestein, .padding = 1331}},
    {{.n = 526, .axis = 1, .bytes = 16}, {.method = Method::Bluestein, .padding = 1125}},
    {{.n = 526, .axis = 2, .bytes = 16}, {.method = Method::Bluestein, .padding = 1331}},
    {{.n = 766, .axis = 0, .bytes = 16}, {.method = Method::Bluestein, .padding = 1728}},
    {{.n = 766, .axis = 1, .bytes = 16}, {.method = Method::Bluestein, .padding = 1728}},
    {{.n = 831, .axis = 0, .bytes = 16}, {.method = Method::Bluestein, .padding = 1728}},
    {{.n = 831, .axis = 1, .bytes = 16}, {.method = Method::Bluestein, .padding = 1728}},
    {{.n = 831, .axis = 2, .bytes = 16}, {.method = Method::Bluestein, .padding = 1728}},
    {{.n = 963, .axis = 0, .bytes = 16},
     {.method = Method::Bluestein, .padding = 1944, .split = 3}},
    {{.n = 963, .axis = 1, .bytes = 16}, {.method = Method::Bluestein, .padding = 2000}},
    {{.n = 963, .axis = 2, .bytes = 16},
     {.method = Method::Bluestein, .padding = 1944, .split = 3}},
    // Lengths 32-128 from benchmark/tune_sweep.py on n^3 spheres, aggregated with
    // tune_aggregate.py --algorithm-by axis, then checked end to end in both precisions and
    // transform kinds: 4-25% faster per length, FP64 only where FP32 did not gain.
    {{.n = 43}, {.method = Method::Bluestein, .padding = 100}},
    {{.n = 47}, {.method = Method::Bluestein, .padding = 100}},
    {{.n = 53}, {.method = Method::Bluestein, .padding = 108}},
    {{.n = 59, .axis = 0}, {.method = Method::Bluestein, .padding = 128}},
    {{.n = 59}, {.method = Method::Bluestein, .padding = 125}},
    {{.n = 67, .axis = 1}, {.method = Method::Bluestein, .padding = 140}},
    {{.n = 67, .axis = 2}, {.method = Method::Bluestein, .padding = 135}},
    {{.n = 71, .axis = 0}, {.method = Method::Bluestein, .padding = 147}},
    {{.n = 71, .axis = 1}, {.method = Method::Bluestein, .padding = 160}},
    {{.n = 71, .axis = 2}, {.method = Method::Bluestein, .padding = 150}},
    {{.n = 79, .axis = 1}, {.method = Method::Rader}},
    {{.n = 79, .axis = 2}, {.method = Method::Bluestein, .padding = 175}},
    {{.n = 83, .axis = 2}, {.method = Method::Bluestein, .padding = 180}},
    {{.n = 94, .axis = 0, .bytes = 16}, {.method = Method::Bluestein, .padding = 192}},
    {{.n = 94, .axis = 2, .bytes = 16}, {.method = Method::Bluestein, .padding = 200}},
    {{.n = 97, .axis = 0}, {.method = Method::Bluestein, .padding = 216}},
    {{.n = 106, .axis = 0}, {.method = Method::Bluestein, .padding = 216}},
    {{.n = 106, .axis = 1}, {.method = Method::Bluestein, .padding = 216}},
    {{.n = 107, .axis = 2, .bytes = 16}, {.method = Method::Bluestein, .padding = 225}},
    {{.n = 118, .axis = 0}, {.method = Method::Bluestein, .padding = 250}},
    {{.n = 123, .axis = 0, .bytes = 16}, {.method = Method::Bluestein, .padding = 256}},
};

inline constexpr ParameterEntry kSm90Parameters[] = {
    // 217 = 31 x 7 in FP64: one thread per radix-31 butterfly instead of enough threads for the
    // radix-7 stage, 7-23% faster on N^3 spheres.
    {{.n = 217, .axis = 0, .bytes = 16}, {.stage = 217, .multi = 0}, {.threads = 7, .batch = 8}},
    {{.n = 217, .axis = 1, .bytes = 16}, {.stage = 217, .multi = 0}, {.threads = 7, .batch = 16}},
    {{.n = 217, .axis = 2, .bytes = 16}, {.stage = 217, .multi = 0}, {.threads = 7, .batch = 9}},
    // 5-smooth lengths 135-1024 from benchmark/tune_sweep.py, one entry per length and pass
    // kind where the confirmed gain of the forward FP64 pass (backward for R2C z) was at least
    // 3%, on n x 192 x 192 sphere grids rotated to the axis. The best radix order differs
    // between axes, so these are parameter entries rather than radix orders. Odd R2C x
    // lengths only forward: the backward pass pairs rows and was up to 23% slower.
    {{.n = 225, .axis = 2, .forward = 0, .real = 1},
     {.stage = 225, .multi = 0},
     {.order = {3, 3, 5, 5}}},  // 3%
    {{.n = 240, .axis = 2, .forward = 0, .real = 1},
     {.stage = 240, .multi = 0},
     {.threads = 30, .batch = 4}},  // 6%
    {{.n = 256, .axis = 2, .forward = 0, .real = 1},
     {.stage = 256, .multi = 0},
     {.order = {8, 8, 4}}},  // 4%
    {{.n = 405, .axis = 2, .forward = 0, .real = 1},
     {.stage = 405, .multi = 0},
     {.threads = 135, .batch = 2, .order = {3, 5, 3, 3, 3}}},  // 3%
    {{.n = 135, .axis = 0, .real = 0},
     {.stage = 135, .multi = 0},
     {.threads = 45, .batch = 1, .order = {3, 5, 3, 3}}},  // 11%
    {{.n = 135, .axis = 0, .forward = 1, .real = 1},
     {.stage = 135, .multi = 0},
     {.threads = 15, .batch = 8, .order = {9, 3, 5}}},  // 10%
    {{.n = 144, .axis = 0, .real = 0},
     {.stage = 144, .multi = 0},
     {.threads = 24, .batch = 4}},                                                     // 15%
    {{.n = 144, .axis = 1}, {.stage = 144, .multi = 0}, {.threads = 24, .batch = 8}},  // 6%
    {{.n = 150, .axis = 0, .real = 0},
     {.stage = 150, .multi = 0},
     {.threads = 30, .batch = 2}},                                                     // 6%
    {{.n = 150, .axis = 1}, {.stage = 150, .multi = 0}, {.threads = 30, .batch = 8}},  // 5%
    {{.n = 160, .axis = 0, .real = 0},
     {.stage = 160, .multi = 0},
     {.threads = 32, .batch = 1, .order = {8, 5, 4}}},                                     // 7%
    {{.n = 160, .axis = 0, .real = 1}, {.stage = 80, .multi = 0}, {.order = {2, 4, 10}}},  // 4%
    {{.n = 192, .axis = 0, .real = 1}, {.stage = 96, .multi = 0}, {.order = {8, 12}}},     // 6%
    {{.n = 192, .axis = 1},
     {.stage = 192, .multi = 0},
     {.threads = 24, .batch = 8, .order = {8, 2, 4, 3}}},  // 5%
    {{.n = 200, .axis = 0, .real = 0},
     {.stage = 200, .multi = 0},
     {.threads = 40, .batch = 8}},                                                         // 5%
    {{.n = 225, .axis = 0, .real = 0}, {.stage = 225, .multi = 0}, {.order = {5, 9, 5}}},  // 8%
    {{.n = 225, .axis = 0, .bytes = 16, .forward = 1, .real = 1},
     {.stage = 225, .multi = 0},
     {.order = {9, 5, 5}}},  // 6%
    {{.n = 240, .axis = 0, .real = 0},
     {.stage = 240, .multi = 0},
     {.threads = 48, .batch = 4, .order = {8, 6, 5}}},  // 9%
    {{.n = 240, .axis = 0, .real = 1},
     {.stage = 120, .multi = 0},
     {.threads = 24, .batch = 4}},  // 8%
    {{.n = 243, .axis = 0, .forward = 1, .real = 1},
     {.stage = 243, .multi = 0},
     {.threads = 27, .batch = 2, .order = {9, 3, 3, 3}}},                                     // 16%
    {{.n = 256, .axis = 1}, {.stage = 256, .multi = 0}, {.order = {8, 2, 4, 4}}},             // 4%
    {{.n = 270, .axis = 0, .real = 0}, {.stage = 270, .multi = 0}, {.order = {3, 5, 6, 3}}},  // 4%
    {{.n = 270, .axis = 1}, {.stage = 270, .multi = 0}, {.order = {6, 5, 3, 3}}},             // 3%
    {{.n = 288, .axis = 0, .real = 0},
     {.stage = 288, .multi = 0},
     {.threads = 48, .batch = 2}},  // 14%
    {{.n = 288, .axis = 0, .real = 1},
     {.stage = 144, .multi = 0},
     {.threads = 24, .batch = 4}},                                                          // 7%
    {{.n = 300, .axis = 0, .real = 0}, {.stage = 300, .multi = 0}, {.order = {10, 5, 6}}},  // 9%
    {{.n = 300, .axis = 0, .real = 1},
     {.stage = 150, .multi = 0},
     {.threads = 30, .batch = 2}},  // 8%
    {{.n = 300, .axis = 1},
     {.stage = 300, .multi = 0},
     {.threads = 30, .batch = 8, .order = {10, 5, 6}}},                                       // 6%
    {{.n = 320, .axis = 0, .real = 0}, {.stage = 320, .multi = 0}, {.order = {8, 4, 5, 2}}},  // 7%
    {{.n = 320, .axis = 0, .real = 1},
     {.stage = 160, .multi = 0},
     {.threads = 32, .batch = 1}},  // 5%
    {{.n = 320, .axis = 1},
     {.stage = 320, .multi = 0},
     {.threads = 40, .batch = 8, .order = {8, 8, 5}}},                                     // 7%
    {{.n = 360, .axis = 0, .real = 0}, {.stage = 360, .multi = 0}, {.order = {9, 8, 5}}},  // 9%
    {{.n = 360, .axis = 1}, {.stage = 360, .multi = 0}, {.order = {5, 9, 8}}},             // 5%
    {{.n = 400, .axis = 0, .real = 0},
     {.stage = 400, .multi = 0},
     {.threads = 80, .batch = 1, .order = {10, 8, 5}}},  // 8%
    {{.n = 400, .axis = 0, .real = 1},
     {.stage = 200, .multi = 0},
     {.threads = 40, .batch = 4}},  // 5%
    {{.n = 405, .axis = 0, .forward = 1, .real = 1},
     {.stage = 405, .multi = 0},
     {.threads = 45, .batch = 2, .order = {9, 3, 3, 5}}},  // 9%
    {{.n = 432, .axis = 0, .real = 0},
     {.stage = 432, .multi = 0},
     {.threads = 54, .batch = 1, .order = {9, 6, 8}}},                                        // 13%
    {{.n = 432, .axis = 1}, {.stage = 432, .multi = 0}, {.order = {8, 6, 3, 3}}},             // 5%
    {{.n = 450, .axis = 0, .real = 0}, {.stage = 450, .multi = 0}, {.order = {6, 5, 5, 3}}},  // 4%
    {{.n = 450, .axis = 1}, {.stage = 450, .multi = 0}, {.order = {6, 5, 5, 3}}},             // 9%
    {{.n = 480, .axis = 0, .real = 0},
     {.stage = 480, .multi = 0},
     {.threads = 60, .batch = 1, .order = {10, 6, 8}}},  // 16%
    {{.n = 480, .axis = 0, .real = 1},
     {.stage = 240, .multi = 0},
     {.threads = 48, .batch = 2, .order = {8, 6, 5}}},                           // 7%
    {{.n = 480, .axis = 1}, {.stage = 480, .multi = 0}, {.order = {10, 6, 8}}},  // 4%
    {{.n = 486, .axis = 0, .real = 0},
     {.stage = 486, .multi = 0},
     {.order = {3, 6, 3, 3, 3}}},  // 3%
    {{.n = 540, .axis = 0, .real = 1},
     {.stage = 270, .multi = 0},
     {.threads = 90, .batch = 1, .order = {6, 5, 3, 3}}},                          // 6%
    {{.n = 540, .axis = 1}, {.stage = 540, .multi = 0}, {.order = {6, 6, 5, 3}}},  // 4%
    {{.n = 576, .axis = 0, .real = 1},
     {.stage = 288, .multi = 0},
     {.threads = 48, .batch = 2}},                                                 // 5%
    {{.n = 576, .axis = 1}, {.stage = 576, .multi = 0}, {.order = {8, 8, 3, 3}}},  // 3%
    {{.n = 600, .axis = 0, .real = 0},
     {.stage = 600, .multi = 0},
     {.threads = 120, .batch = 1, .order = {8, 5, 5, 3}}},  // 15%
    {{.n = 600, .axis = 0, .real = 1},
     {.stage = 300, .multi = 0},
     {.threads = 60, .batch = 1, .order = {10, 5, 6}}},                                       // 11%
    {{.n = 600, .axis = 1}, {.stage = 600, .multi = 0}, {.order = {5, 5, 8, 3}}},             // 4%
    {{.n = 640, .axis = 0, .real = 0}, {.stage = 640, .multi = 0}, {.order = {8, 8, 10}}},    // 7%
    {{.n = 640, .axis = 2, .real = 0}, {.stage = 640, .multi = 0}, {.order = {10, 8, 8}}},    // 3%
    {{.n = 648, .axis = 0, .real = 0}, {.stage = 648, .multi = 0}, {.order = {9, 8, 3, 3}}},  // 4%
    {{.n = 675, .axis = 0, .real = 0},
     {.stage = 675, .multi = 0},
     {.order = {5, 3, 5, 3, 3}}},  // 4%
    {{.n = 675, .axis = 0, .bytes = 16, .forward = 1, .real = 1},
     {.stage = 675, .multi = 0},
     {.order = {9, 5, 3, 5}}},                                                        // 4%
    {{.n = 675, .axis = 1}, {.stage = 675, .multi = 0}, {.order = {5, 5, 3, 3, 3}}},  // 13%
    {{.n = 720, .axis = 0, .real = 0},
     {.stage = 720, .multi = 0},
     {.threads = 120, .batch = 1, .order = {8, 5, 6, 3}}},  // 14%
    {{.n = 720, .axis = 0, .real = 1},
     {.stage = 360, .multi = 0},
     {.threads = 72, .batch = 2}},  // 4%
    {{.n = 750, .axis = 0, .real = 0},
     {.stage = 750, .multi = 0},
     {.threads = 150, .batch = 1}},                                                           // 4%
    {{.n = 750, .axis = 1}, {.stage = 750, .multi = 0}, {.threads = 150, .batch = 4}},        // 4%
    {{.n = 768, .axis = 0, .real = 0}, {.stage = 768, .multi = 0}, {.order = {8, 12, 8}}},    // 5%
    {{.n = 768, .axis = 1}, {.stage = 768, .multi = 0}, {.order = {8, 8, 6, 2}}},             // 11%
    {{.n = 768, .axis = 2, .real = 0}, {.stage = 768, .multi = 0}, {.order = {8, 8, 6, 2}}},  // 5%
    {{.n = 800, .axis = 0, .real = 1}, {.stage = 400, .multi = 0}, {.order = {5, 8, 10}}},    // 5%
    {{.n = 810, .axis = 0, .real = 0},
     {.stage = 810, .multi = 0},
     {.order = {6, 5, 3, 3, 3}}},                                                     // 5%
    {{.n = 810, .axis = 1}, {.stage = 810, .multi = 0}, {.order = {6, 5, 3, 3, 3}}},  // 14%
    {{.n = 864, .axis = 0, .real = 0},
     {.stage = 864, .multi = 0},
     {.threads = 144, .batch = 2, .order = {8, 6, 3, 6}}},  // 12%
    {{.n = 864, .axis = 0, .real = 1},
     {.stage = 432, .multi = 0},
     {.threads = 54, .batch = 1, .order = {9, 6, 8}}},                             // 5%
    {{.n = 864, .axis = 1}, {.stage = 864, .multi = 0}, {.order = {8, 6, 6, 3}}},  // 13%
    {{.n = 900, .axis = 0, .real = 1},
     {.stage = 450, .multi = 0},
     {.threads = 90, .batch = 2}},                                                            // 3%
    {{.n = 960, .axis = 0, .real = 1}, {.stage = 480, .multi = 0}, {.order = {10, 6, 8}}},    // 4%
    {{.n = 960, .axis = 1}, {.stage = 960, .multi = 0}, {.order = {3, 5, 8, 8}}},             // 5%
    {{.n = 960, .axis = 2, .real = 0}, {.stage = 960, .multi = 0}, {.order = {5, 8, 8, 3}}},  // 3%
    {{.n = 972, .axis = 1},
     {.stage = 972, .multi = 0},
     {.threads = 108, .batch = 8, .order = {9, 6, 6, 3}}},                           // 9%
    {{.n = 1024, .axis = 1}, {.stage = 1024, .multi = 0}, {.order = {8, 8, 8, 2}}},  // 10%
    {{.n = 1024, .axis = 2, .real = 0},
     {.stage = 1024, .multi = 0},
     {.order = {8, 8, 8, 2}}},  // 5%
    // For 31 x 16 and 31 x 32, one thread per radix-31 butterfly keeps the expensive first
    // stage full and avoids register spills in large FP64 blocks.
    {{.bytes = 8}, {.split = 1, .stage = 496, .multi = 0}, {.threads = 16, .batch = 8}},
    {{.bytes = 16}, {.split = 1, .stage = 496, .multi = 0}, {.threads = 16, .batch = 4}},
    {{.axis = 0}, {.split = 1, .stage = 992, .multi = 0}, {.threads = 32, .batch = 1}},
    {{.bytes = 8}, {.split = 1, .stage = 992, .multi = 0}, {.threads = 32, .batch = 8}},
    {{.bytes = 16}, {.split = 1, .stage = 992, .multi = 0}, {.threads = 32, .batch = 4}},
    // Two radix-23 stages benefit from a single row per warp in FP64.
    {{.axis = 0, .bytes = 16}, {.stage = 529, .multi = 0}, {.batch = 1}},
    // Two 81-thread lines improve occupancy for length-729 Bluestein tiles. Direct FP32
    // inverse transforms benefit from the wider baseline batch.
    {{.axis = 1, .bytes = 16}, {.stage = 729, .multi = 0}, {.batch = 2}},
    {{.axis = 2, .bytes = 16}, {.stage = 729, .multi = 0}, {.batch = 2}},
    {{.axis = 1, .bytes = 8}, {.stage = 729, .multi = 0, .padded = 1}, {.batch = 2}},
    {{.axis = 2, .bytes = 8}, {.stage = 729, .multi = 0, .padded = 1}, {.batch = 2}},
};

// Radix orders for direct FFTs of lengths 32-128, aggregated with tune_aggregate.py: 2-5% of
// the whole transform on average over all measured passes of each length. As a Rader inner
// FFT, 9 x 8 made length 73 up to 30% slower.
inline constexpr RadixOrder kSm90DirectOrders[] = {
    {63, {9, 7}},    {70, {10, 7}}, {72, {9, 8}},    {80, {10, 8}},
    {90, {3, 5, 6}}, {99, {11, 9}}, {110, {11, 10}},
};

// A first radix of 17 or more with at most 16 butterflies per line uses one thread per
// butterfly, e.g. 16 instead of 46 threads for 372 = 31 x 12: up to 2.6x faster backward and 2x
// forward transforms, FP64 and FP32. Lines shorter than 100 and pairs of a radix of 17 or 19
// with one of 11 or 13 were up to 30% slower. Radices 11 and 13 gained nothing.
inline constexpr Policy kSm90Policy = [] {
  Policy policy = kCudaDefaultPolicy;
  policy.compact_wide = {.min_radix = 17, .min_length = 100, .min_paired_radix = 23};
  return policy;
}();

inline constexpr Profile sm_90{
    .id = "sm_90",
    .policy = kSm90Policy,
    .algorithms = kSm90Algorithms,
    .parameters = kSm90Parameters,
    .orders = {},
    .direct_orders = kSm90DirectOrders,
};

}  // namespace spfft::detail::gpu_fft::profiles
