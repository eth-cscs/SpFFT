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
    // Exceptions from the rules in kSm90Policy for lengths up to 128 and 217, from
    // benchmark/tune_select.py: at least 8% faster on average, and at most 3% slower on any of
    // the timed grids.
    {{.n = 54, .axis = 2, .forward = 0},
     {.stage = 54, .multi = 0},
     {.threads = 18, .batch = 8, .order = {3, 6, 3}}},  // 10%
    {{.n = 68, .axis = 2, .bytes = 8, .forward = 1},
     {.stage = 68, .multi = 0},
     {.threads = 34, .batch = 8, .order = {2, 17, 2}}},  // 23%
    {{.n = 76, .axis = 0, .forward = 0, .real = 0},
     {.stage = 76, .multi = 0},
     {.threads = 4, .batch = 16, .order = {4, 19}}},  // 11%
    {{.n = 76, .axis = 2, .bytes = 8, .forward = 1},
     {.stage = 76, .multi = 0},
     {.threads = 38, .batch = 8, .order = {2, 19, 2}}},  // 21%
    {{.n = 81, .axis = 0, .forward = 0, .real = 1},
     {.stage = 81, .multi = 0},
     {.threads = 27, .batch = 4, .order = {3, 3, 3, 3}}},  // 16%
    {{.n = 81, .axis = 2, .bytes = 8},
     {.stage = 81, .multi = 0},
     {.threads = 27, .batch = 8, .order = {3, 3, 3, 3}}},  // 12%
    {{.n = 85, .axis = 0, .forward = 0, .real = 1},
     {.stage = 85, .multi = 0},
     {.threads = 17, .batch = 8, .order = {5, 17}}},  // 16%
    {{.n = 87, .axis = 0, .bytes = 16, .real = 0},
     {.stage = 87, .multi = 0},
     {.threads = 3, .batch = 16, .order = {3, 29}}},  // 13%
    {{.n = 87, .axis = 0, .bytes = 16, .real = 1},
     {.stage = 87, .multi = 0},
     {.threads = 3, .batch = 16, .order = {29, 3}}},  // 16%
    {{.n = 92, .axis = 0, .real = 0},
     {.stage = 92, .multi = 0},
     {.threads = 4, .batch = 16, .order = {4, 23}}},  // 11%
    {{.n = 93, .axis = 0, .bytes = 16, .forward = 0, .real = 0},
     {.stage = 93, .multi = 0},
     {.threads = 3, .batch = 16, .order = {31, 3}}},  // 29%
    {{.n = 93, .axis = 0, .bytes = 16, .forward = 0, .real = 1},
     {.stage = 93, .multi = 0},
     {.threads = 11, .batch = 11, .order = {3, 31}}},  // 28%
    {{.n = 93, .axis = 0, .bytes = 16, .forward = 1, .real = 1},
     {.stage = 93, .multi = 0},
     {.threads = 3, .batch = 32, .order = {31, 3}}},  // 19%
    {{.n = 93, .axis = 0, .bytes = 8, .forward = 1, .real = 1},
     {.stage = 93, .multi = 0},
     {.threads = 3, .batch = 16, .order = {31, 3}}},  // 13%
    {{.n = 100, .axis = 2, .bytes = 8},
     {.stage = 100, .multi = 0},
     {.threads = 25, .batch = 8, .order = {4, 5, 5}}},  // 12%
    {{.n = 102, .axis = 0, .forward = 0, .real = 0},
     {.stage = 102, .multi = 0},
     {.threads = 8, .batch = 4, .order = {6, 17}}},  // 16%
    {{.n = 104, .axis = 0, .forward = 1, .real = 1},
     {.stage = 52, .multi = 0},
     {.threads = 4, .batch = 21, .order = {13, 4}}},  // 17%
    {{.n = 105, .axis = 0, .forward = 0, .real = 1},
     {.stage = 105, .multi = 0},
     {.threads = 35, .batch = 2, .order = {3, 5, 7}}},  // 21%
    {{.n = 108, .axis = 0, .bytes = 16, .real = 1},
     {.stage = 54, .multi = 0},
     {.threads = 6, .batch = 8, .order = {6, 9}}},  // 11%
    {{.n = 114, .axis = 0, .bytes = 8, .forward = 0, .real = 0},
     {.stage = 114, .multi = 0},
     {.threads = 8, .batch = 4, .order = {6, 19}}},  // 22%
    {{.n = 115, .axis = 2, .bytes = 8},
     {.stage = 115, .multi = 0},
     {.threads = 8, .batch = 8, .order = {5, 23}}},  // 10%
    {{.n = 116, .axis = 0, .bytes = 8, .real = 0},
     {.stage = 116, .multi = 0},
     {.threads = 4, .batch = 16, .order = {4, 29}}},  // 23%
    {{.n = 116, .axis = 0, .forward = 1, .real = 1},
     {.stage = 58, .multi = 0},
     {.threads = 2, .batch = 16, .order = {29, 2}}},  // 30%
    {{.n = 117, .axis = 0, .bytes = 16, .forward = 0, .real = 1},
     {.stage = 117, .multi = 0},
     {.threads = 13, .batch = 4, .order = {9, 13}}},  // 12%
    {{.n = 117, .axis = 0, .bytes = 8, .forward = 1, .real = 1},
     {.stage = 117, .multi = 0},
     {.threads = 14, .batch = 9, .order = {13, 9}}},  // 8%
    {{.n = 119, .axis = 0, .forward = 0, .real = 0},
     {.stage = 119, .multi = 0},
     {.threads = 8, .batch = 4, .order = {7, 17}}},  // 13%
    {{.n = 119, .axis = 0, .forward = 0, .real = 1},
     {.stage = 119, .multi = 0},
     {.threads = 17, .batch = 8, .order = {7, 17}}},  // 18%
    {{.n = 124, .axis = 0, .bytes = 8, .real = 0},
     {.stage = 124, .multi = 0},
     {.threads = 4, .batch = 8, .order = {4, 31}}},  // 21%
    {{.n = 124, .axis = 0, .real = 1},
     {.stage = 62, .multi = 0},
     {.threads = 2, .batch = 16, .order = {2, 31}}},  // 16%
    {{.n = 124, .axis = 2, .forward = 1},
     {.stage = 124, .multi = 0},
     {.threads = 4, .batch = 8, .order = {31, 4}}},  // 11%
    {{.n = 125, .axis = 1, .bytes = 16},
     {.stage = 125, .multi = 0},
     {.threads = 25, .batch = 8, .order = {5, 5, 5}}},  // 10%
    {{.n = 217, .axis = 0, .bytes = 16, .forward = 1, .real = 0},
     {.stage = 217, .multi = 0},
     {.threads = 7, .batch = 8, .order = {7, 31}}},  // 20%

    // 29 x 3 x 3 and 31 x 3 x 3 in FP64 are 5-7% faster with a half-empty last warp.
    {{.n = 261, .bytes = 16}, {.stage = 261, .multi = 0}, {.threads = 16, .batch = 7}},
    {{.n = 279, .bytes = 16}, {.stage = 279, .multi = 0}, {.threads = 16, .batch = 7}},

    // Convolutions of lengths 16-128 from benchmark/tune_sweep.py, both precisions and directions.
    // The best
    // candidates of each length and axis were re-timed on n^3 grids with sparse and dense
    // spheres (-r 0.5 and 0.914), on 160 x 160 x n grids (rotated to the axis) and in C2C and R2C
    // plans. An entry gains at least 4% of the pass time on average (percentage in the comment)
    // and slowed none of the measured passes by more than 1.5%.
    {{.n = 59, .axis = 0, .real = 0},
     {.stage = 128, .multi = 0},
     {.threads = 16, .batch = 4, .order = {8, 8, 2}}},                                    // 4%
    {{.n = 61, .axis = 0, .real = 0}, {.stage = 128, .multi = 0}, {.order = {8, 8, 2}}},  // 7%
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
    {{.n = 71, .axis = 0, .real = 1},
     {.stage = 150, .multi = 0},
     {.threads = 30, .batch = 4}},                                                    // 9%
    {{.n = 71, .axis = 1}, {.stage = 147, .multi = 0}, {.threads = 21, .batch = 4}},  // 10%
    {{.n = 71, .axis = 2}, {.stage = 150, .multi = 0}, {.threads = 30, .batch = 4}},  // 18%
    {{.n = 73, .axis = 1}, {.stage = 72, .multi = 0}, {.order = {9, 8}}},             // 12%
    {{.n = 73, .axis = 2, .bytes = 8},
     {.stage = 162, .multi = 0},
     {.threads = 27, .batch = 8}},  // 16%
    {{.n = 79, .axis = 0, .bytes = 8, .real = 1},
     {.stage = 160, .multi = 0},
     {.order = {4, 5, 8}}},  // 10%
    {{.n = 79, .axis = 2, .forward = 1},
     {.stage = 175, .multi = 0},
     {.threads = 35, .batch = 8}},  // 9%
    {{.n = 79, .axis = 2, .bytes = 8, .forward = 0},
     {.stage = 160, .multi = 0},
     {.threads = 40, .batch = 4, .order = {4, 5, 8}}},  // 11%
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
    {{.n = 94, .axis = 2, .forward = 0},
     {.stage = 216, .multi = 0},
     {.threads = 36, .batch = 4}},  // 12%
    {{.n = 94, .axis = 2, .forward = 1},
     {.split = 2, .stage = 192, .multi = 0},
     {.threads = 24, .batch = 4, .order = {12, 8}}},                        // 28%
    {{.n = 97, .axis = 1}, {.stage = 96, .multi = 0}, {.order = {12, 8}}},  // 21%
    {{.n = 97, .axis = 2}, {.stage = 96, .multi = 0}, {.order = {12, 8}}},  // 12%
    {{.n = 101, .axis = 2, .bytes = 8},
     {.stage = 100, .multi = 0},
     {.threads = 25, .batch = 6}},  // 21%
    {{.n = 103, .axis = 2, .forward = 1},
     {.stage = 102, .multi = 0},
     {.threads = 17, .batch = 10}},  // 45%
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
    {{.n = 109, .axis = 2, .bytes = 8, .forward = 0},
     {.stage = 108, .multi = 0},
     {.threads = 36, .batch = 7}},                                            // 40%
    {{.n = 113, .axis = 0}, {.stage = 112, .multi = 0}, {.order = {14, 8}}},  // 24%
    {{.n = 113, .axis = 1},
     {.stage = 112, .multi = 0},
     {.threads = 14, .batch = 16, .order = {14, 8}}},                                  // 17%
    {{.n = 113, .axis = 2}, {.stage = 112, .multi = 0}, {.order = {14, 8}}},           // 16%
    {{.n = 118, .axis = 1}, {.stage = 245, .multi = 0}, {.threads = 35, .batch = 4}},  // 11%
    {{.n = 118, .axis = 2, .forward = 1},
     {.split = 2, .stage = 250, .multi = 0},
     {.threads = 50, .batch = 4}},                                                        // 5%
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
    {{.n = 127, .axis = 0, .real = 1},
     {.stage = 256, .multi = 0},
     {.threads = 32, .batch = 2, .order = {8, 8, 4}}},  // 9%
    {{.n = 127, .axis = 2, .forward = 0},
     {.stage = 256, .multi = 0},
     {.threads = 32, .batch = 4}},                                                            // 49%
    {{.n = 127, .axis = 2, .forward = 1}, {.stage = 126, .multi = 0}, {.order = {3, 7, 6}}},  // 8%
    // Lengths above 128 where three stages beat the two of Policy::two_stage, by 3-21%.
    {{.n = 176, .axis = 0, .forward = 1, .real = 0},
     {.stage = 176, .multi = 0},
     {.threads = 22, .batch = 5, .order = {11, 2, 8}}},
    {{.n = 180, .axis = 0, .real = 0},
     {.stage = 180, .multi = 0},
     {.threads = 30, .batch = 1, .order = {6, 5, 6}}},
    {{.n = 180, .axis = 2, .forward = 0},
     {.stage = 180, .multi = 0},
     {.threads = 30, .batch = 8, .order = {6, 5, 6}}},
    {{.n = 192, .axis = 0, .forward = 1, .real = 0},
     {.stage = 192, .multi = 0},
     {.threads = 24, .batch = 5, .order = {8, 3, 8}}},
    {{.n = 196, .axis = 0, .real = 0},
     {.stage = 196, .multi = 0},
     {.threads = 28, .batch = 1, .order = {7, 4, 7}}},
    {{.n = 210, .axis = 0, .forward = 1, .real = 0},
     {.stage = 210, .multi = 0},
     {.threads = 35, .batch = 3, .order = {7, 5, 6}}},
    {{.n = 256, .axis = 2, .forward = 0, .real = 0},
     {.stage = 256, .multi = 0},
     {.threads = 32, .batch = 8, .order = {8, 4, 8}}},
    // 5-smooth lengths 135-1024 from benchmark/tune_sweep.py, one entry per length and pass
    // kind where the confirmed gain of the forward FP64 pass (backward for R2C z) was at least
    // 3%, on n x 192 x 192 sphere grids rotated to the axis. The best radix order differs
    // between axes, so these are parameter entries rather than radix orders. Odd R2C x
    // lengths only forward: the backward pass pairs rows and was up to 23% slower.
    {{.n = 256, .axis = 2, .forward = 0, .real = 1},
     {.stage = 256, .multi = 0},
     {.threads = 32, .batch = 8, .order = {8, 8, 4}}},  // 4%
    {{.n = 405, .axis = 2, .forward = 0, .real = 1},
     {.stage = 405, .multi = 0},
     {.threads = 135, .batch = 2, .order = {3, 5, 3, 3, 3}}},  // 3%
    {{.n = 135, .axis = 0, .forward = 1, .real = 1},
     {.stage = 135, .multi = 0},
     {.threads = 15, .batch = 8, .order = {15, 9}}},  // 23%
    {{.n = 150, .axis = 0, .real = 0},
     {.stage = 150, .multi = 0},
     {.threads = 30, .batch = 2, .order = {6, 5, 5}}},  // 6%
    {{.n = 150, .axis = 1},
     {.stage = 150, .multi = 0},
     {.threads = 30, .batch = 8, .order = {6, 5, 5}}},  // 5%
    {{.n = 200, .axis = 0, .real = 0},
     {.stage = 200, .multi = 0},
     {.threads = 40, .batch = 8}},  // 5%
    {{.n = 225, .axis = 0, .real = 0},
     {.stage = 225, .multi = 0},
     {.threads = 45, .batch = 2, .order = {5, 9, 5}}},  // 8%
    {{.n = 225, .axis = 0, .bytes = 16, .forward = 1, .real = 1},
     {.stage = 225, .multi = 0},
     {.threads = 15, .batch = 8, .order = {15, 15}}},  // 21%
    {{.n = 243, .axis = 0, .forward = 1, .real = 1},
     {.stage = 243, .multi = 0},
     {.threads = 27, .batch = 2, .order = {9, 3, 3, 3}}},                                     // 16%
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
    // For 31 x 32, one thread per radix-31 butterfly keeps the expensive first stage full and
    // avoids register spills in large FP64 blocks.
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

// Lengths that run faster in three stages than in the two of kSm90Policy.two_stage.
inline constexpr RadixOrder kSm90DirectOrders[] = {
    {27, {3, 3, 3}},
    {75, {5, 3, 5}},
    {128, {8, 2, 8}},
};

// Measured on n^3 and 160 x 160 x n grids for all lengths 16-128 and, except for real x, on
// lengths 129-256 that did not take part in choosing the rules:
// - two_stage: two radices of up to 16 are 7% faster than the baseline orders and geometry.
//   Exceptions: real x above length 128, and backward z of real transforms, where all 18 lengths
//   from 45 to 128 with three or more small radices were 1-14% faster with them.
// - wide_last: 12% (y) and 22% (z) faster below length 100, mixed results above.
// - whole_warps: 5-10% faster for lengths up to 496.
// - max_single_radix_x_batch: 16 lines instead of up to 128 are 9% faster in x.
//
// compact_wide: a first radix of 17 or more with at most 16 butterflies per line uses one thread
// per butterfly, e.g. 16 instead of 46 threads for 372 = 31 x 12: up to 2.6x faster backward and 2x
// forward transforms, FP64 and FP32. Lines shorter than 100 and pairs of a radix of 17 or 19
// with one of 11 or 13 were up to 30% slower. Radices 11 and 13 gained nothing.
inline constexpr Policy kSm90Policy = [] {
  Policy policy = kCudaDefaultPolicy;
  policy.max_shared_bytes = 222 * 1024;  // opt-in limit, the default limit is 48 KiB
  policy.compact_wide = {.min_radix = 17, .min_length = 100, .min_paired_radix = 23};
  policy.two_stage = {.max_radix = 16,
                      .min_length = 14,
                      .max_real_x_length = 128,
                      .max_three_stage_real_z_length = 128};
  policy.wide_last = {.min_radix = 17, .max_length = 99};
  policy.whole_warps = true;
  policy.max_single_radix_x_batch = 16;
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
