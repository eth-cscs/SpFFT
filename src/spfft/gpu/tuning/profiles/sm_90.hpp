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
    // Lengths 16-128 from benchmark/tune_sweep.py, both precisions and directions, selected
    // like the parameter entries of these lengths below, which complete them.
    {{.n = 61, .axis = 0, .real = 0}, {.method = Method::Bluestein, .padding = 128}},
    {{.n = 67, .axis = 1}, {.method = Method::Bluestein, .padding = 147}},
    {{.n = 71, .axis = 0, .real = 1}, {.method = Method::Bluestein, .padding = 150}},
    {{.n = 71, .axis = 1}, {.method = Method::Bluestein, .padding = 147}},
    {{.n = 73, .axis = 0, .forward = 0, .real = 0}, {.method = Method::Bluestein, .padding = 147}},
    {{.n = 73, .axis = 0, .real = 1}, {.method = Method::Bluestein, .padding = 147}},
    {{.n = 73, .axis = 2, .bytes = 8}, {.method = Method::Bluestein, .padding = 162}},
    {{.n = 79, .axis = 0, .real = 0}, {.method = Method::Rader}},
    {{.n = 79, .axis = 2, .bytes = 8, .forward = 0}, {.method = Method::Bluestein, .padding = 160}},
    {{.n = 82, .axis = 0, .forward = 0, .real = 1}, {.method = Method::Bluestein, .padding = 180}},
    {{.n = 82, .axis = 0, .bytes = 16, .forward = 1, .real = 1},
     {.method = Method::Bluestein, .padding = 180}},
    {{.n = 83, .axis = 0}, {.method = Method::Bluestein, .padding = 180}},
    {{.n = 94, .axis = 2, .forward = 0}, {.method = Method::Bluestein, .padding = 216}},
    {{.n = 94, .axis = 2, .forward = 1}, {.method = Method::Bluestein, .padding = 192, .split = 2}},
    {{.n = 103, .axis = 2, .forward = 1}, {.method = Method::Rader}},
    {{.n = 106, .axis = 1, .bytes = 8}, {.method = Method::Rader}},
    {{.n = 106, .axis = 2, .bytes = 8, .forward = 0},
     {.method = Method::Bluestein, .padding = 216}},
    {{.n = 118, .axis = 1}, {.method = Method::Bluestein, .padding = 245}},
    {{.n = 118, .axis = 2, .forward = 0}, {.method = Method::Bluestein, .padding = 245}},
    {{.n = 123, .axis = 0}, {.method = Method::Bluestein, .padding = 256}},
    {{.n = 127, .axis = 0, .real = 1}, {.method = Method::Bluestein, .padding = 256}},
    {{.n = 127, .axis = 2, .forward = 0}, {.method = Method::Bluestein, .padding = 256}},
    // Lengths 32-128 from benchmark/tune_sweep.py on n^3 spheres, aggregated with
    // tune_aggregate.py --algorithm-by axis, then checked end to end in both precisions and
    // transform kinds: 4-25% faster per length, FP64 only where FP32 did not gain.
    {{.n = 43}, {.method = Method::Bluestein, .padding = 100}},
    {{.n = 47}, {.method = Method::Bluestein, .padding = 100}},
    {{.n = 53}, {.method = Method::Bluestein, .padding = 108}},
    {{.n = 59, .axis = 0}, {.method = Method::Bluestein, .padding = 128}},
    {{.n = 59}, {.method = Method::Bluestein, .padding = 125}},
    {{.n = 67, .axis = 2}, {.method = Method::Bluestein, .padding = 135}},
    {{.n = 71, .axis = 0}, {.method = Method::Bluestein, .padding = 147}},
    {{.n = 71, .axis = 2}, {.method = Method::Bluestein, .padding = 150}},
    {{.n = 79, .axis = 1}, {.method = Method::Rader}},
    {{.n = 79, .axis = 2}, {.method = Method::Bluestein, .padding = 175}},
    {{.n = 83, .axis = 2}, {.method = Method::Bluestein, .padding = 180}},
    {{.n = 94, .axis = 0, .bytes = 16}, {.method = Method::Bluestein, .padding = 192}},
    {{.n = 97, .axis = 0}, {.method = Method::Bluestein, .padding = 216}},
    {{.n = 106, .axis = 0}, {.method = Method::Bluestein, .padding = 216}},
    {{.n = 106, .axis = 1}, {.method = Method::Bluestein, .padding = 216}},
    {{.n = 107, .axis = 2, .bytes = 16}, {.method = Method::Bluestein, .padding = 225}},
    {{.n = 118, .axis = 0}, {.method = Method::Bluestein, .padding = 250}},
};

inline constexpr ParameterEntry kSm90Parameters[] = {
    // 217 = 31 x 7 in FP64: one thread per radix-31 butterfly instead of enough threads for the
    // radix-7 stage, 7-23% faster on N^3 spheres.
    {{.n = 217, .axis = 0, .bytes = 16}, {.stage = 217, .multi = 0}, {.threads = 7, .batch = 8}},
    {{.n = 217, .axis = 1, .bytes = 16}, {.stage = 217, .multi = 0}, {.threads = 7, .batch = 16}},
    {{.n = 217, .axis = 2, .bytes = 16}, {.stage = 217, .multi = 0}, {.threads = 7, .batch = 9}},
    // Lengths 16-128 from benchmark/tune_sweep.py, both precisions and directions. The best
    // candidates of each length and axis were re-timed on n^3 grids with sparse and dense
    // spheres (-r 0.5 and 0.914), on 160 x 160 x n grids (rotated to the axis) and in C2C and R2C
    // plans. An entry gains at least 4% of the pass time on average (percentage in the comment)
    // and slowed none of the measured passes by more than 1.5%.
    {{.n = 16, .axis = 0, .real = 0},
     {.stage = 16, .multi = 0},
     {.threads = 8, .batch = 16}},  // 18%
    {{.n = 16, .axis = 0, .real = 1},
     {.stage = 8, .multi = 0},
     {.threads = 1, .batch = 32}},                                                   // 11%
    {{.n = 16, .axis = 1}, {.stage = 16, .multi = 0}, {.threads = 8, .batch = 32}},  // 14%
    {{.n = 16, .axis = 2}, {.stage = 16, .multi = 0}, {.threads = 8, .batch = 8}},   // 20%
    {{.n = 17, .axis = 0}, {.stage = 17, .multi = 0}, {.threads = 1, .batch = 32}},  // 15%
    {{.n = 18, .axis = 0, .real = 0},
     {.stage = 18, .multi = 0},
     {.threads = 6, .batch = 16}},                                                   // 10%
    {{.n = 18, .axis = 1}, {.stage = 18, .multi = 0}, {.threads = 6, .batch = 32}},  // 8%
    {{.n = 18, .axis = 2, .forward = 0},
     {.stage = 18, .multi = 0},
     {.threads = 6, .batch = 8, .order = {3, 6}}},  // 13%
    {{.n = 19, .axis = 0, .real = 0},
     {.stage = 19, .multi = 0},
     {.threads = 1, .batch = 32}},  // 13%
    {{.n = 19, .axis = 0, .bytes = 8, .real = 1},
     {.stage = 19, .multi = 0},
     {.threads = 1, .batch = 32}},  // 18%
    {{.n = 20, .axis = 0, .real = 0},
     {.stage = 20, .multi = 0},
     {.threads = 5, .batch = 16, .order = {4, 5}}},                                  // 12%
    {{.n = 20, .axis = 1}, {.stage = 20, .multi = 0}, {.threads = 5, .batch = 32}},  // 10%
    {{.n = 21, .axis = 0, .real = 0},
     {.stage = 21, .multi = 0},
     {.threads = 7, .batch = 16}},  // 13%
    {{.n = 21, .axis = 0, .forward = 0, .real = 1},
     {.stage = 21, .multi = 0},
     {.threads = 7, .batch = 8}},                                                    // 21%
    {{.n = 21, .axis = 1}, {.stage = 21, .multi = 0}, {.threads = 7, .batch = 32}},  // 15%
    {{.n = 21, .axis = 2, .forward = 0},
     {.stage = 21, .multi = 0},
     {.threads = 7, .batch = 8, .order = {3, 7}}},  // 14%
    {{.n = 22, .axis = 0, .real = 0},
     {.stage = 22, .multi = 0},
     {.threads = 11, .batch = 8}},  // 14%
    {{.n = 22, .axis = 0, .real = 1},
     {.stage = 11, .multi = 0},
     {.threads = 1, .batch = 32}},  // 9%
    {{.n = 22, .axis = 1, .forward = 0},
     {.stage = 22, .multi = 0},
     {.threads = 11, .batch = 32, .order = {2, 11}}},  // 28%
    {{.n = 22, .axis = 1, .forward = 1},
     {.stage = 22, .multi = 0},
     {.threads = 11, .batch = 32}},                                                  // 27%
    {{.n = 22, .axis = 2}, {.stage = 22, .multi = 0}, {.threads = 11, .batch = 8}},  // 24%
    {{.n = 23, .axis = 0}, {.stage = 23, .multi = 0}, {.threads = 1, .batch = 32}},  // 15%
    {{.n = 24, .axis = 0, .real = 0},
     {.stage = 24, .multi = 0},
     {.threads = 8, .batch = 16}},                                                   // 16%
    {{.n = 24, .axis = 1}, {.stage = 24, .multi = 0}, {.threads = 8, .batch = 32}},  // 14%
    {{.n = 24, .axis = 2, .forward = 0},
     {.stage = 24, .multi = 0},
     {.threads = 8, .batch = 4, .order = {3, 8}}},  // 19%
    {{.n = 26, .axis = 0, .forward = 0, .real = 0},
     {.stage = 26, .multi = 0},
     {.threads = 3, .batch = 16, .order = {2, 13}}},  // 12%
    {{.n = 26, .axis = 0, .real = 1},
     {.stage = 13, .multi = 0},
     {.threads = 1, .batch = 32}},  // 11%
    {{.n = 26, .axis = 2},
     {.stage = 26, .multi = 0},
     {.threads = 13, .batch = 8, .order = {2, 13}}},  // 26%
    {{.n = 28, .axis = 0, .real = 0},
     {.stage = 28, .multi = 0},
     {.threads = 7, .batch = 16}},                                                   // 11%
    {{.n = 28, .axis = 1}, {.stage = 28, .multi = 0}, {.threads = 7, .batch = 32}},  // 10%
    {{.n = 28, .axis = 2, .forward = 0},
     {.stage = 28, .multi = 0},
     {.threads = 7, .batch = 8, .order = {4, 7}}},  // 13%
    {{.n = 29, .axis = 0, .forward = 0, .real = 0},
     {.stage = 29, .multi = 0},
     {.threads = 1, .batch = 32}},  // 16%
    {{.n = 29, .axis = 0, .bytes = 8, .real = 1},
     {.stage = 29, .multi = 0},
     {.threads = 1, .batch = 32}},  // 23%
    {{.n = 30, .axis = 0, .real = 0},
     {.stage = 30, .multi = 0},
     {.threads = 6, .batch = 16}},                                                   // 14%
    {{.n = 30, .axis = 1}, {.stage = 30, .multi = 0}, {.threads = 6, .batch = 16}},  // 10%
    {{.n = 31, .axis = 0, .real = 0},
     {.stage = 31, .multi = 0},
     {.threads = 1, .batch = 32}},  // 13%
    {{.n = 31, .axis = 0, .bytes = 8, .real = 1},
     {.stage = 31, .multi = 0},
     {.threads = 1, .batch = 32}},  // 21%
    {{.n = 32, .axis = 0, .real = 0},
     {.stage = 32, .multi = 0},
     {.threads = 8, .batch = 16}},                                                   // 9%
    {{.n = 32, .axis = 1}, {.stage = 32, .multi = 0}, {.threads = 8, .batch = 16}},  // 9%
    {{.n = 32, .axis = 2},
     {.stage = 32, .multi = 0},
     {.threads = 8, .batch = 8, .order = {4, 8}}},  // 17%
    {{.n = 33, .axis = 0, .real = 0},
     {.stage = 33, .multi = 0},
     {.threads = 11, .batch = 8}},  // 8%
    {{.n = 33, .axis = 0, .forward = 0, .real = 1},
     {.stage = 33, .multi = 0},
     {.threads = 11, .batch = 8, .order = {3, 11}}},  // 22%
    {{.n = 33, .axis = 1, .bytes = 8, .forward = 0},
     {.stage = 33, .multi = 0},
     {.threads = 11, .batch = 32, .order = {3, 11}}},  // 19%
    {{.n = 33, .axis = 1, .bytes = 8, .forward = 1},
     {.stage = 33, .multi = 0},
     {.threads = 11, .batch = 16}},  // 17%
    {{.n = 33, .axis = 2},
     {.stage = 33, .multi = 0},
     {.threads = 11, .batch = 8, .order = {3, 11}}},  // 23%
    {{.n = 34, .axis = 0, .real = 1},
     {.stage = 17, .multi = 0},
     {.threads = 1, .batch = 32}},  // 12%
    {{.n = 34, .axis = 2, .forward = 0},
     {.stage = 34, .multi = 0},
     {.threads = 17, .batch = 8, .order = {2, 17}}},  // 44%
    {{.n = 35, .axis = 0, .real = 0},
     {.stage = 35, .multi = 0},
     {.threads = 7, .batch = 16}},  // 12%
    {{.n = 35, .axis = 0, .forward = 0, .real = 1},
     {.stage = 35, .multi = 0},
     {.threads = 7, .batch = 8}},                                                   // 15%
    {{.n = 35, .axis = 1}, {.stage = 35, .multi = 0}, {.threads = 7, .batch = 8}},  // 11%
    {{.n = 38, .axis = 0, .bytes = 8, .real = 1},
     {.stage = 19, .multi = 0},
     {.threads = 1, .batch = 32}},  // 13%
    {{.n = 38, .axis = 2, .forward = 0},
     {.stage = 38, .multi = 0},
     {.threads = 19, .batch = 4, .order = {2, 19}}},  // 46%
    {{.n = 39, .axis = 0, .forward = 0, .real = 1},
     {.stage = 39, .multi = 0},
     {.threads = 13, .batch = 8}},  // 15%
    {{.n = 39, .axis = 2},
     {.stage = 39, .multi = 0},
     {.threads = 13, .batch = 8, .order = {3, 13}}},  // 28%
    {{.n = 40, .axis = 0, .real = 0},
     {.stage = 40, .multi = 0},
     {.threads = 8, .batch = 16}},                                                   // 15%
    {{.n = 40, .axis = 1}, {.stage = 40, .multi = 0}, {.threads = 8, .batch = 16}},  // 12%
    {{.n = 44, .axis = 0, .real = 0},
     {.stage = 44, .multi = 0},
     {.threads = 11, .batch = 8}},  // 12%
    {{.n = 44, .axis = 0, .forward = 0, .real = 1},
     {.stage = 22, .multi = 0},
     {.threads = 11, .batch = 8}},  // 32%
    {{.n = 44, .axis = 1, .bytes = 8, .forward = 1},
     {.stage = 44, .multi = 0},
     {.threads = 11, .batch = 16}},  // 20%
    {{.n = 44, .axis = 2},
     {.stage = 44, .multi = 0},
     {.threads = 11, .batch = 8, .order = {4, 11}}},                                  // 22%
    {{.n = 45, .axis = 0, .real = 0}, {.stage = 45, .multi = 0}, {.order = {9, 5}}},  // 10%
    {{.n = 45, .axis = 0, .bytes = 16, .real = 1},
     {.stage = 45, .multi = 0},
     {.order = {5, 9}}},  // 8%
    {{.n = 45, .axis = 0, .bytes = 8, .real = 1},
     {.stage = 45, .multi = 0},
     {.order = {9, 5}}},                                                                  // 8%
    {{.n = 45, .axis = 1, .forward = 0}, {.stage = 45, .multi = 0}, {.order = {5, 9}}},   // 6%
    {{.n = 45, .axis = 1, .forward = 1}, {.stage = 45, .multi = 0}, {.order = {9, 5}}},   // 7%
    {{.n = 45, .axis = 2}, {.stage = 45, .multi = 0}, {.order = {3, 5, 3}}},              // 5%
    {{.n = 46, .axis = 1, .forward = 0}, {.stage = 46, .multi = 0}, {.order = {2, 23}}},  // 12%
    {{.n = 46, .axis = 2, .bytes = 16, .forward = 0},
     {.stage = 46, .multi = 0},
     {.threads = 5, .batch = 8, .order = {2, 23}}},  // 25%
    {{.n = 46, .axis = 2, .bytes = 16, .forward = 1},
     {.stage = 46, .multi = 0},
     {.threads = 5, .batch = 16}},  // 4%
    {{.n = 46, .axis = 2, .bytes = 8, .forward = 0},
     {.stage = 46, .multi = 0},
     {.threads = 23, .batch = 4, .order = {2, 23}}},  // 45%
    {{.n = 48, .axis = 0, .real = 0},
     {.stage = 48, .multi = 0},
     {.threads = 8, .batch = 8}},                                                    // 12%
    {{.n = 48, .axis = 1}, {.stage = 48, .multi = 0}, {.threads = 8, .batch = 16}},  // 10%
    {{.n = 51, .axis = 0, .bytes = 16, .forward = 0, .real = 1},
     {.stage = 51, .multi = 0},
     {.threads = 17, .batch = 4, .order = {3, 17}}},  // 19%
    {{.n = 51, .axis = 1, .forward = 0},
     {.stage = 51, .multi = 0},
     {.threads = 17, .batch = 8, .order = {3, 17}}},  // 21%
    {{.n = 51, .axis = 2, .forward = 0},
     {.stage = 51, .multi = 0},
     {.threads = 17, .batch = 8, .order = {3, 17}}},  // 38%
    {{.n = 52, .axis = 0, .real = 0},
     {.stage = 52, .multi = 0},
     {.threads = 13, .batch = 8}},  // 6%
    {{.n = 52, .axis = 0, .forward = 0, .real = 1},
     {.stage = 26, .multi = 0},
     {.threads = 13, .batch = 8}},  // 21%
    {{.n = 52, .axis = 2},
     {.stage = 52, .multi = 0},
     {.threads = 13, .batch = 8, .order = {4, 13}}},                                     // 22%
    {{.n = 54, .axis = 0, .real = 0}, {.stage = 54, .multi = 0}, {.order = {9, 6}}},     // 7%
    {{.n = 54, .axis = 1, .forward = 0}, {.stage = 54, .multi = 0}, {.order = {6, 9}}},  // 5%
    {{.n = 54, .axis = 1, .forward = 1}, {.stage = 54, .multi = 0}, {.order = {9, 6}}},  // 5%
    {{.n = 54, .axis = 2},
     {.stage = 54, .multi = 0},
     {.threads = 18, .batch = 8, .order = {3, 6, 3}}},  // 7%
    {{.n = 55, .axis = 0, .real = 0},
     {.stage = 55, .multi = 0},
     {.threads = 11, .batch = 8}},  // 10%
    {{.n = 55, .axis = 0, .forward = 0, .real = 1},
     {.stage = 55, .multi = 0},
     {.threads = 11, .batch = 4, .order = {5, 11}}},  // 15%
    {{.n = 55, .axis = 2},
     {.stage = 55, .multi = 0},
     {.threads = 11, .batch = 8, .order = {5, 11}}},  // 17%
    {{.n = 56, .axis = 0, .real = 0},
     {.stage = 56, .multi = 0},
     {.threads = 8, .batch = 8}},                                                         // 18%
    {{.n = 56, .axis = 1}, {.stage = 56, .multi = 0}, {.threads = 8, .batch = 8}},        // 14%
    {{.n = 57, .axis = 1, .forward = 0}, {.stage = 57, .multi = 0}, {.order = {3, 19}}},  // 13%
    {{.n = 57, .axis = 2, .forward = 0},
     {.stage = 57, .multi = 0},
     {.threads = 7, .batch = 8, .order = {3, 19}}},  // 22%
    {{.n = 58, .axis = 0, .forward = 0, .real = 0},
     {.stage = 58, .multi = 0},
     {.order = {2, 29}}},  // 11%
    {{.n = 58, .axis = 0, .forward = 1, .real = 1},
     {.stage = 29, .multi = 0},
     {.threads = 1, .batch = 32}},  // 14%
    {{.n = 58, .axis = 1, .forward = 0},
     {.stage = 58, .multi = 0},
     {.threads = 7, .batch = 16, .order = {2, 29}}},  // 13%
    {{.n = 58, .axis = 2, .forward = 0},
     {.stage = 58, .multi = 0},
     {.threads = 7, .batch = 8, .order = {2, 29}}},  // 32%
    {{.n = 59, .axis = 0, .real = 0},
     {.stage = 128, .multi = 0},
     {.threads = 16, .batch = 4, .order = {8, 8, 2}}},                                 // 4%
    {{.n = 60, .axis = 0, .real = 0}, {.stage = 60, .multi = 0}, {.order = {10, 6}}},  // 14%
    {{.n = 60, .axis = 1},
     {.stage = 60, .multi = 0},
     {.threads = 10, .batch = 16, .order = {6, 10}}},                                       // 9%
    {{.n = 60, .axis = 2, .forward = 0}, {.stage = 60, .multi = 0}, {.order = {2, 6, 5}}},  // 10%
    {{.n = 60, .axis = 2, .forward = 1},
     {.stage = 60, .multi = 0},
     {.threads = 30, .batch = 8, .order = {5, 6, 2}}},                                    // 7%
    {{.n = 61, .axis = 0, .real = 0}, {.stage = 128, .multi = 0}, {.order = {8, 8, 2}}},  // 7%
    {{.n = 62, .axis = 0, .forward = 0, .real = 0},
     {.stage = 62, .multi = 0},
     {.order = {2, 31}}},  // 15%
    {{.n = 62, .axis = 0, .bytes = 8, .real = 1},
     {.stage = 31, .multi = 0},
     {.threads = 1, .batch = 32}},  // 17%
    {{.n = 62, .axis = 1, .forward = 0},
     {.stage = 62, .multi = 0},
     {.threads = 7, .batch = 16, .order = {2, 31}}},  // 16%
    {{.n = 62, .axis = 2, .forward = 0},
     {.stage = 62, .multi = 0},
     {.threads = 7, .batch = 8, .order = {2, 31}}},  // 34%
    {{.n = 63, .axis = 0, .real = 0},
     {.stage = 63, .multi = 0},
     {.threads = 9, .batch = 8}},  // 13%
    {{.n = 63, .axis = 0, .real = 1},
     {.stage = 63, .multi = 0},
     {.threads = 9, .batch = 16, .order = {7, 9}}},                                  // 9%
    {{.n = 63, .axis = 1}, {.stage = 63, .multi = 0}, {.threads = 9, .batch = 16}},  // 12%
    {{.n = 65, .axis = 0, .bytes = 16, .forward = 0, .real = 0},
     {.stage = 65, .multi = 0},
     {.threads = 13, .batch = 4}},  // 11%
    {{.n = 65, .axis = 0, .bytes = 8, .real = 0},
     {.stage = 65, .multi = 0},
     {.threads = 13, .batch = 8}},  // 8%
    {{.n = 65, .axis = 0, .forward = 0, .real = 1},
     {.stage = 65, .multi = 0},
     {.threads = 13, .batch = 8, .order = {5, 13}}},  // 14%
    {{.n = 65, .axis = 2},
     {.stage = 65, .multi = 0},
     {.threads = 13, .batch = 8, .order = {5, 13}}},  // 16%
    {{.n = 66, .axis = 0, .real = 0},
     {.stage = 66, .multi = 0},
     {.threads = 11, .batch = 8}},  // 12%
    {{.n = 66, .axis = 0, .forward = 0, .real = 1},
     {.stage = 33, .multi = 0},
     {.threads = 11, .batch = 8}},  // 23%
    {{.n = 66, .axis = 1, .forward = 0},
     {.stage = 66, .multi = 0},
     {.threads = 11, .batch = 16, .order = {6, 11}}},  // 11%
    {{.n = 66, .axis = 2},
     {.stage = 66, .multi = 0},
     {.threads = 11, .batch = 8, .order = {6, 11}}},  // 14%
    {{.n = 67, .axis = 2, .bytes = 16, .forward = 0},
     {.stage = 135, .multi = 0},
     {.threads = 45, .batch = 2, .order = {3, 9, 5}}},  // 12%
    {{.n = 67, .axis = 2, .bytes = 16, .forward = 1},
     {.stage = 135, .multi = 0},
     {.threads = 27, .batch = 8, .order = {3, 9, 5}}},  // 15%
    {{.n = 67, .axis = 2, .bytes = 8, .forward = 0},
     {.stage = 135, .multi = 0},
     {.threads = 27, .batch = 4, .order = {3, 9, 5}}},  // 9%
    {{.n = 67, .axis = 2, .bytes = 8, .forward = 1},
     {.stage = 135, .multi = 0},
     {.threads = 45, .batch = 4, .order = {3, 9, 5}}},  // 14%
    {{.n = 68, .axis = 0, .forward = 0, .real = 0},
     {.stage = 68, .multi = 0},
     {.threads = 4, .batch = 8, .order = {4, 17}}},  // 14%
    {{.n = 68, .axis = 0, .real = 1},
     {.stage = 34, .multi = 0},
     {.threads = 4, .batch = 16}},  // 4%
    {{.n = 68, .axis = 2, .forward = 0},
     {.stage = 68, .multi = 0},
     {.threads = 17, .batch = 8, .order = {4, 17}}},  // 32%
    {{.n = 68, .axis = 2, .bytes = 8, .forward = 1},
     {.stage = 68, .multi = 0},
     {.threads = 34, .batch = 8, .order = {2, 17, 2}}},  // 27%
    {{.n = 69, .axis = 0, .bytes = 16, .forward = 0, .real = 1},
     {.stage = 69, .multi = 0},
     {.threads = 8, .batch = 4, .order = {3, 23}}},  // 14%
    {{.n = 69, .axis = 0, .bytes = 8, .forward = 0, .real = 1},
     {.stage = 69, .multi = 0},
     {.threads = 8, .batch = 4}},  // 7%
    {{.n = 69, .axis = 1, .forward = 0},
     {.stage = 69, .multi = 0},
     {.threads = 8, .batch = 8, .order = {3, 23}}},  // 15%
    {{.n = 69, .axis = 2, .bytes = 16, .forward = 0},
     {.stage = 69, .multi = 0},
     {.threads = 8, .batch = 4, .order = {3, 23}}},  // 27%
    {{.n = 69, .axis = 2, .bytes = 8, .forward = 0},
     {.stage = 69, .multi = 0},
     {.threads = 23, .batch = 8, .order = {3, 23}}},  // 37%
    {{.n = 70, .axis = 0, .real = 0},
     {.stage = 70, .multi = 0},
     {.threads = 10, .batch = 8, .order = {7, 10}}},                                 // 14%
    {{.n = 70, .axis = 1}, {.stage = 70, .multi = 0}, {.threads = 10, .batch = 8}},  // 11%
    {{.n = 71, .axis = 0, .real = 1},
     {.stage = 150, .multi = 0},
     {.threads = 30, .batch = 4}},                                                    // 9%
    {{.n = 71, .axis = 1}, {.stage = 147, .multi = 0}, {.threads = 21, .batch = 4}},  // 10%
    {{.n = 71, .axis = 2}, {.stage = 150, .multi = 0}, {.threads = 30, .batch = 4}},  // 18%
    {{.n = 72, .axis = 0, .real = 0},
     {.stage = 72, .multi = 0},
     {.threads = 9, .batch = 8}},  // 15%
    {{.n = 72, .axis = 1},
     {.stage = 72, .multi = 0},
     {.threads = 9, .batch = 8, .order = {8, 9}}},                         // 12%
    {{.n = 73, .axis = 1}, {.stage = 72, .multi = 0}, {.order = {9, 8}}},  // 12%
    {{.n = 73, .axis = 2, .bytes = 8},
     {.stage = 162, .multi = 0},
     {.threads = 27, .batch = 8}},  // 16%
    {{.n = 76, .axis = 0, .bytes = 8, .real = 0},
     {.stage = 76, .multi = 0},
     {.threads = 4, .batch = 16, .order = {4, 19}}},  // 15%
    {{.n = 76, .axis = 0, .real = 1},
     {.stage = 38, .multi = 0},
     {.threads = 4, .batch = 16}},  // 5%
    {{.n = 76, .axis = 2, .forward = 0},
     {.stage = 76, .multi = 0},
     {.threads = 19, .batch = 4, .order = {4, 19}}},  // 30%
    {{.n = 76, .axis = 2, .bytes = 8, .forward = 1},
     {.stage = 76, .multi = 0},
     {.threads = 38, .batch = 8, .order = {2, 19, 2}}},                               // 23%
    {{.n = 77, .axis = 0}, {.stage = 77, .multi = 0}, {.threads = 11, .batch = 8}},   // 15%
    {{.n = 77, .axis = 1}, {.stage = 77, .multi = 0}, {.threads = 11, .batch = 14}},  // 9%
    {{.n = 77, .axis = 2},
     {.stage = 77, .multi = 0},
     {.threads = 11, .batch = 8, .order = {7, 11}}},  // 14%
    {{.n = 78, .axis = 0, .real = 0},
     {.stage = 78, .multi = 0},
     {.threads = 13, .batch = 16}},  // 9%
    {{.n = 78, .axis = 0, .forward = 0, .real = 1},
     {.stage = 39, .multi = 0},
     {.threads = 13, .batch = 8}},  // 22%
    {{.n = 78, .axis = 2},
     {.stage = 78, .multi = 0},
     {.threads = 13, .batch = 8, .order = {6, 13}}},  // 14%
    {{.n = 79, .axis = 0, .bytes = 8, .real = 1},
     {.stage = 160, .multi = 0},
     {.order = {4, 5, 8}}},  // 10%
    {{.n = 79, .axis = 2, .forward = 1},
     {.stage = 175, .multi = 0},
     {.threads = 35, .batch = 8}},  // 9%
    {{.n = 79, .axis = 2, .bytes = 8, .forward = 0},
     {.stage = 160, .multi = 0},
     {.threads = 40, .batch = 4, .order = {4, 5, 8}}},  // 11%
    {{.n = 80, .axis = 0, .real = 0},
     {.stage = 80, .multi = 0},
     {.threads = 10, .batch = 8}},  // 11%
    {{.n = 80, .axis = 1},
     {.stage = 80, .multi = 0},
     {.threads = 10, .batch = 16, .order = {8, 10}}},  // 11%
    {{.n = 81, .axis = 0, .forward = 1, .real = 1},
     {.stage = 81, .multi = 0},
     {.threads = 9, .batch = 8, .order = {9, 3, 3}}},  // 14%
    {{.n = 82, .axis = 0, .real = 0},
     {.split = 2, .stage = 80, .multi = 0},
     {.threads = 16, .batch = 2, .order = {5, 8}}},  // 17%
    {{.n = 82, .axis = 0, .bytes = 16, .forward = 1, .real = 1},
     {.stage = 180, .multi = 0},
     {.order = {5, 6, 6}}},  // 9%
    {{.n = 82, .axis = 1, .bytes = 16},
     {.split = 2, .stage = 80, .multi = 0},
     {.threads = 16, .batch = 4}},  // 10%
    {{.n = 83, .axis = 0, .real = 1},
     {.stage = 180, .multi = 0},
     {.threads = 30, .batch = 2}},  // 5%
    {{.n = 83, .axis = 2, .bytes = 16},
     {.stage = 180, .multi = 0},
     {.threads = 36, .batch = 4}},  // 25%
    {{.n = 85, .axis = 0, .forward = 0, .real = 1},
     {.stage = 85, .multi = 0},
     {.threads = 17, .batch = 8, .order = {5, 17}}},                                      // 16%
    {{.n = 85, .axis = 1, .forward = 0}, {.stage = 85, .multi = 0}, {.order = {5, 17}}},  // 11%
    {{.n = 85, .axis = 2, .bytes = 16, .forward = 0},
     {.stage = 85, .multi = 0},
     {.order = {5, 17}}},  // 14%
    {{.n = 85, .axis = 2, .bytes = 8, .forward = 0},
     {.stage = 85, .multi = 0},
     {.threads = 17, .batch = 8, .order = {5, 17}}},  // 28%
    {{.n = 85, .axis = 2, .bytes = 8, .forward = 1},
     {.stage = 85, .multi = 0},
     {.threads = 17, .batch = 12}},  // 9%
    {{.n = 87, .axis = 0, .bytes = 16},
     {.stage = 87, .multi = 0},
     {.threads = 3, .batch = 16}},                                                        // 16%
    {{.n = 87, .axis = 1, .forward = 0}, {.stage = 87, .multi = 0}, {.order = {3, 29}}},  // 15%
    {{.n = 87, .axis = 2, .forward = 0}, {.stage = 87, .multi = 0}, {.order = {3, 29}}},  // 31%
    {{.n = 88, .axis = 0, .real = 1},
     {.stage = 44, .multi = 0},
     {.threads = 11, .batch = 8}},  // 16%
    {{.n = 88, .axis = 2, .bytes = 16, .forward = 0},
     {.stage = 88, .multi = 0},
     {.threads = 22, .batch = 4, .order = {2, 11, 4}}},  // 17%
    {{.n = 88, .axis = 2, .bytes = 8, .forward = 0},
     {.stage = 88, .multi = 0},
     {.threads = 11, .batch = 8, .order = {8, 11}}},  // 7%
    {{.n = 90, .axis = 0, .real = 0},
     {.stage = 90, .multi = 0},
     {.threads = 30, .batch = 4, .order = {6, 5, 3}}},                                // 20%
    {{.n = 90, .axis = 0, .real = 1}, {.stage = 45, .multi = 0}, {.order = {9, 5}}},  // 11%
    {{.n = 91, .axis = 0}, {.stage = 91, .multi = 0}, {.threads = 13, .batch = 4}},   // 10%
    {{.n = 91, .axis = 2},
     {.stage = 91, .multi = 0},
     {.threads = 13, .batch = 8, .order = {7, 13}}},  // 14%
    {{.n = 92, .axis = 0, .bytes = 8, .real = 0},
     {.stage = 92, .multi = 0},
     {.threads = 4, .batch = 8, .order = {4, 23}}},  // 18%
    {{.n = 92, .axis = 0, .forward = 1, .real = 1},
     {.stage = 46, .multi = 0},
     {.order = {2, 23}}},                                                                 // 10%
    {{.n = 92, .axis = 1, .forward = 0}, {.stage = 92, .multi = 0}, {.order = {4, 23}}},  // 11%
    {{.n = 92, .axis = 2, .bytes = 16, .forward = 0},
     {.stage = 92, .multi = 0},
     {.order = {4, 23}}},  // 19%
    {{.n = 92, .axis = 2, .bytes = 8, .forward = 0},
     {.stage = 92, .multi = 0},
     {.threads = 23, .batch = 4, .order = {4, 23}}},  // 29%
    {{.n = 92, .axis = 2, .bytes = 8, .forward = 1},
     {.stage = 92, .multi = 0},
     {.order = {2, 23, 2}}},  // 4%
    {{.n = 93, .axis = 0, .bytes = 16, .forward = 0, .real = 1},
     {.stage = 93, .multi = 0},
     {.order = {3, 31}}},  // 25%
    {{.n = 93, .axis = 0, .bytes = 16, .forward = 1, .real = 1},
     {.stage = 93, .multi = 0},
     {.threads = 3, .batch = 32}},  // 18%
    {{.n = 93, .axis = 0, .bytes = 8, .forward = 1, .real = 1},
     {.stage = 93, .multi = 0},
     {.threads = 3, .batch = 16}},                                                        // 13%
    {{.n = 93, .axis = 1, .forward = 0}, {.stage = 93, .multi = 0}, {.order = {3, 31}}},  // 19%
    {{.n = 93, .axis = 2, .forward = 0}, {.stage = 93, .multi = 0}, {.order = {3, 31}}},  // 32%
    {{.n = 94, .axis = 2, .forward = 0},
     {.stage = 216, .multi = 0},
     {.threads = 36, .batch = 4}},  // 12%
    {{.n = 94, .axis = 2, .forward = 1},
     {.split = 2, .stage = 192, .multi = 0},
     {.threads = 24, .batch = 4, .order = {12, 8}}},  // 28%
    {{.n = 95, .axis = 2, .forward = 0},
     {.stage = 95, .multi = 0},
     {.threads = 11, .batch = 8, .order = {5, 19}}},                                   // 18%
    {{.n = 96, .axis = 0, .real = 0}, {.stage = 96, .multi = 0}, {.order = {12, 8}}},  // 24%
    {{.n = 96, .axis = 1},
     {.stage = 96, .multi = 0},
     {.threads = 12, .batch = 8, .order = {8, 12}}},                                    // 9%
    {{.n = 97, .axis = 1}, {.stage = 96, .multi = 0}, {.order = {12, 8}}},              // 21%
    {{.n = 97, .axis = 2}, {.stage = 96, .multi = 0}, {.order = {12, 8}}},              // 12%
    {{.n = 100, .axis = 0, .real = 1}, {.stage = 50, .multi = 0}, {.order = {10, 5}}},  // 6%
    {{.n = 101, .axis = 2, .bytes = 8},
     {.stage = 100, .multi = 0},
     {.threads = 25, .batch = 6}},  // 21%
    {{.n = 102, .axis = 0, .forward = 0, .real = 0},
     {.stage = 102, .multi = 0},
     {.threads = 8, .batch = 4, .order = {6, 17}}},  // 16%
    {{.n = 102, .axis = 2, .bytes = 8},
     {.stage = 102, .multi = 0},
     {.threads = 17, .batch = 8, .order = {6, 17}}},  // 21%
    {{.n = 103, .axis = 2, .forward = 1},
     {.stage = 102, .multi = 0},
     {.threads = 17, .batch = 10}},  // 45%
    {{.n = 104, .axis = 0, .bytes = 8, .real = 1},
     {.stage = 52, .multi = 0},
     {.threads = 4, .batch = 21, .order = {4, 13}}},  // 12%
    {{.n = 104, .axis = 1, .forward = 0},
     {.stage = 104, .multi = 0},
     {.threads = 13, .batch = 8, .order = {8, 13}}},  // 10%
    {{.n = 105, .axis = 0, .real = 0},
     {.stage = 105, .multi = 0},
     {.threads = 15, .batch = 4, .order = {15, 7}}},  // 18%
    {{.n = 105, .axis = 0, .forward = 0, .real = 1},
     {.stage = 105, .multi = 0},
     {.threads = 35, .batch = 2, .order = {3, 5, 7}}},  // 19%
    {{.n = 105, .axis = 0, .forward = 1, .real = 1},
     {.stage = 105, .multi = 0},
     {.order = {15, 7}}},                                                              // 19%
    {{.n = 105, .axis = 1}, {.stage = 105, .multi = 0}, {.threads = 21, .batch = 8}},  // 5%
    {{.n = 106, .axis = 1, .bytes = 8},
     {.split = 2, .stage = 104, .multi = 0},
     {.threads = 26, .batch = 8}},  // 11%
    {{.n = 106, .axis = 2, .bytes = 16, .forward = 0},
     {.split = 2, .stage = 104, .multi = 0},
     {.threads = 26, .batch = 2}},  // 29%
    {{.n = 106, .axis = 2, .bytes = 16, .forward = 1},
     {.split = 2, .stage = 104, .multi = 0},
     {.threads = 26, .batch = 4}},  // 21%
    {{.n = 106, .axis = 2, .bytes = 8, .forward = 0},
     {.stage = 216, .multi = 0},
     {.threads = 36, .batch = 4}},  // 35%
    {{.n = 106, .axis = 2, .bytes = 8, .forward = 1},
     {.split = 2, .stage = 104, .multi = 0},
     {.threads = 26, .batch = 8}},  // 29%
    {{.n = 107, .axis = 2, .bytes = 8},
     {.stage = 216, .multi = 0},
     {.threads = 36, .batch = 4}},  // 16%
    {{.n = 108, .axis = 0, .real = 1},
     {.stage = 54, .multi = 0},
     {.threads = 6, .batch = 8, .order = {6, 9}}},  // 14%
    {{.n = 109, .axis = 2, .bytes = 8, .forward = 0},
     {.stage = 108, .multi = 0},
     {.threads = 36, .batch = 7}},  // 40%
    {{.n = 110, .axis = 0, .forward = 0, .real = 1},
     {.stage = 55, .multi = 0},
     {.threads = 11, .batch = 8}},  // 18%
    {{.n = 112, .axis = 0, .real = 0},
     {.stage = 112, .multi = 0},
     {.threads = 8, .batch = 4, .order = {8, 14}}},  // 22%
    {{.n = 112, .axis = 1},
     {.stage = 112, .multi = 0},
     {.threads = 16, .batch = 8, .order = {8, 7, 2}}},                        // 14%
    {{.n = 113, .axis = 0}, {.stage = 112, .multi = 0}, {.order = {14, 8}}},  // 24%
    {{.n = 113, .axis = 1},
     {.stage = 112, .multi = 0},
     {.threads = 14, .batch = 16, .order = {14, 8}}},                         // 17%
    {{.n = 113, .axis = 2}, {.stage = 112, .multi = 0}, {.order = {14, 8}}},  // 16%
    {{.n = 114, .axis = 0, .bytes = 16, .forward = 0, .real = 0},
     {.stage = 114, .multi = 0},
     {.threads = 8, .batch = 4, .order = {19, 2, 3}}},  // 5%
    {{.n = 114, .axis = 0, .bytes = 8, .forward = 0, .real = 0},
     {.stage = 114, .multi = 0},
     {.threads = 8, .batch = 4, .order = {6, 19}}},  // 22%
    {{.n = 115, .axis = 2, .forward = 0},
     {.stage = 115, .multi = 0},
     {.threads = 8, .batch = 8, .order = {5, 23}}},  // 14%
    {{.n = 116, .axis = 0, .bytes = 8, .real = 0},
     {.stage = 116, .multi = 0},
     {.threads = 4, .batch = 16, .order = {4, 29}}},  // 23%
    {{.n = 116, .axis = 0, .forward = 1, .real = 1},
     {.stage = 58, .multi = 0},
     {.threads = 2, .batch = 16}},  // 32%
    {{.n = 116, .axis = 1, .bytes = 16},
     {.stage = 116, .multi = 0},
     {.threads = 4, .batch = 16}},  // 32%
    {{.n = 116, .axis = 2, .forward = 1},
     {.stage = 116, .multi = 0},
     {.threads = 4, .batch = 16}},  // 12%
    {{.n = 117, .axis = 0, .real = 0},
     {.stage = 117, .multi = 0},
     {.threads = 14, .batch = 4, .order = {13, 9}}},                                     // 14%
    {{.n = 117, .axis = 0, .real = 1}, {.stage = 117, .multi = 0}, {.order = {13, 9}}},  // 19%
    {{.n = 117, .axis = 1}, {.stage = 117, .multi = 0}, {.order = {9, 13}}},             // 13%
    {{.n = 117, .axis = 2},
     {.stage = 117, .multi = 0},
     {.threads = 13, .batch = 8, .order = {9, 13}}},                                   // 11%
    {{.n = 118, .axis = 1}, {.stage = 245, .multi = 0}, {.threads = 35, .batch = 4}},  // 11%
    {{.n = 118, .axis = 2, .forward = 1},
     {.split = 2, .stage = 250, .multi = 0},
     {.threads = 50, .batch = 4}},  // 5%
    {{.n = 119, .axis = 0, .bytes = 8, .forward = 0, .real = 0},
     {.stage = 119, .multi = 0},
     {.threads = 8, .batch = 4, .order = {7, 17}}},  // 21%
    {{.n = 119, .axis = 0, .forward = 0, .real = 1},
     {.stage = 119, .multi = 0},
     {.threads = 17, .batch = 8, .order = {7, 17}}},  // 19%
    {{.n = 120, .axis = 0, .real = 0},
     {.stage = 120, .multi = 0},
     {.threads = 15, .batch = 4, .order = {15, 8}}},  // 20%
    {{.n = 120, .axis = 0, .real = 1},
     {.stage = 60, .multi = 0},
     {.threads = 10, .batch = 16, .order = {10, 6}}},                                     // 18%
    {{.n = 122, .axis = 0}, {.split = 2, .stage = 120, .multi = 0}, {.order = {10, 6}}},  // 12%
    {{.n = 122, .axis = 1},
     {.split = 2, .stage = 120, .multi = 0},
     {.threads = 20, .batch = 8, .order = {6, 10}}},  // 25%
    {{.n = 122, .axis = 2, .bytes = 8},
     {.split = 2, .stage = 120, .multi = 0},
     {.threads = 20, .batch = 4, .order = {10, 6}}},  // 18%
    {{.n = 123, .axis = 0},
     {.stage = 256, .multi = 0},
     {.threads = 32, .batch = 2, .order = {8, 8, 4}}},  // 7%
    {{.n = 123, .axis = 2, .forward = 0},
     {.split = 3, .stage = 120, .multi = 0},
     {.threads = 24, .batch = 4}},  // 10%
    {{.n = 124, .axis = 0, .bytes = 16, .forward = 0, .real = 0},
     {.stage = 124, .multi = 0},
     {.threads = 4, .batch = 8, .order = {31, 2, 2}}},  // 6%
    {{.n = 124, .axis = 0, .bytes = 8, .forward = 0, .real = 0},
     {.stage = 124, .multi = 0},
     {.threads = 4, .batch = 8, .order = {4, 31}}},  // 30%
    {{.n = 124, .axis = 0, .bytes = 16, .forward = 0, .real = 1},
     {.stage = 62, .multi = 0},
     {.threads = 2, .batch = 32, .order = {2, 31}}},  // 22%
    {{.n = 124, .axis = 0, .bytes = 16, .forward = 1, .real = 1},
     {.stage = 62, .multi = 0},
     {.threads = 2, .batch = 16}},  // 31%
    {{.n = 124, .axis = 0, .bytes = 8, .forward = 0, .real = 1},
     {.stage = 62, .multi = 0},
     {.order = {2, 31}}},  // 5%
    {{.n = 124, .axis = 0, .bytes = 8, .forward = 1, .real = 1},
     {.stage = 62, .multi = 0},
     {.threads = 2, .batch = 32}},                                                     // 26%
    {{.n = 125, .axis = 1}, {.stage = 125, .multi = 0}, {.threads = 25, .batch = 8}},  // 5%
    {{.n = 127, .axis = 0, .real = 1},
     {.stage = 256, .multi = 0},
     {.threads = 32, .batch = 2, .order = {8, 8, 4}}},  // 9%
    {{.n = 127, .axis = 2, .forward = 0},
     {.stage = 256, .multi = 0},
     {.threads = 32, .batch = 4}},                                                            // 49%
    {{.n = 127, .axis = 2, .forward = 1}, {.stage = 126, .multi = 0}, {.order = {3, 7, 6}}},  // 8%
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
