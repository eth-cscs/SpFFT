// SPDX-License-Identifier: BSD-3-Clause

#pragma once
#include <climits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include "spfft/gpu/fft_planner.hpp"

namespace spfft::detail::gpu_fft {

// Measured tuning rules, stored as data. Each table is searched in order and the first entry
// whose match accepts the pass wins, so put narrow entries before broad ones. A pass without a
// matching entry keeps the baseline policy in tuning/defaults.hpp. An algorithm entry with
// Method::Automatic matches explicitly and keeps the planner's heuristics.
// See docs/concepts/gpu-tuning.md for benchmark commands that produce the values.

inline constexpr int any = -1;

// Selects passes by the fields of PassRequest. Unset fields accept any value.
struct PassMatch {
  int n = any;  // physical length as in PassRequest::n
  int axis = any;
  int bytes = any;    // 8 for FP32, 16 for FP64
  int forward = any;  // 1 forward, 0 backward
  int real = any;     // 1 for every pass of an R2C plan, 0 for C2C
  // Inclusive range of PassRequest::lines. With per_multiprocessor, the bounds count lines per
  // SM or CU, so that an occupancy-dependent rule carries over to devices of other sizes.
  int min_lines = 0;
  int max_lines = INT_MAX;
  bool per_multiprocessor = false;

  // Everything but the line range, which is unknown when the AOT catalog is compiled.
  constexpr bool fields(const PassRequest& q) const {
    const auto accepts = [](int want, int value) { return want == any || want == value; };
    return accepts(n, q.n) && accepts(axis, q.axis) && accepts(bytes, q.bytes) &&
           accepts(forward, q.forward) && accepts(real, q.real);
  }
  constexpr bool limits_lines() const { return min_lines > 0 || max_lines < INT_MAX; }

  bool operator()(const DeviceLimits& device, const PassRequest& q) const {
    const long long scale = per_multiprocessor ? device.multiprocessors : 1;
    return fields(q) && q.lines >= min_lines * scale && q.lines <= max_lines * scale;
  }
};

// Selects a stage of the resolved decomposition. Unset fields accept any value.
struct StageMatch {
  int length = any;  // Algorithm::length: direct, Rader or Bluestein FFT length
  int split = any;   // Algorithm::radix: number of interleaved convolutions
  int stage = any;   // length of this kernel's tile, differs from length for multi-block passes
  int multi = any;   // 1 for a stage of a multi-block pass, 0 for a single-block pass
  int padded = any;  // 1 for Bluestein, whose FFT is longer than the transform

  // n is Selection::n, the transform length after any real packing.
  constexpr bool operator()(int n, const Algorithm& a, bool is_multi, int stage_length) const {
    const auto accepts = [](int want, int value) { return want == any || want == value; };
    return accepts(length, a.length) && accepts(split, a.radix) && accepts(stage, stage_length) &&
           accepts(multi, is_multi) && accepts(padded, a.length > n);
  }
};

struct AlgorithmEntry {
  PassMatch match;
  AlgorithmRule rule;
};

// A parameter rule applies to one stage. Unspecified fields of the rule inherit the baseline.
// Entries without a line range are part of the AOT catalog for its lengths.
struct ParameterEntry {
  PassMatch match;
  StageMatch stage;
  ParameterRule rule;
};

// Tables for one base architecture, such as sm_90 or gfx942. Match the base ISA so AMD feature
// suffixes remain available to hipRTC without duplicating profiles. Every table may be empty.
struct Profile {
  std::string_view architecture;
  std::span<const AlgorithmEntry> algorithms;
  std::span<const ParameterEntry> parameters;
  std::span<const RadixOrder> orders;
  std::span<const RadixOrder> direct_orders;  // see Traits::direct_orders
};

inline const AlgorithmEntry* find_entry(std::span<const AlgorithmEntry> table,
                                        const DeviceLimits& device, const PassRequest& q) {
  for (const auto& entry : table) {
    if (entry.match(device, q)) return &entry;
  }
  return nullptr;
}

inline const ParameterEntry* find_entry(std::span<const ParameterEntry> table,
                                        const DeviceLimits& device, const PassRequest& q,
                                        const Selection& s, int stage) {
  for (const auto& entry : table) {
    if (entry.match(device, q) && entry.stage(s.n, s.algorithm, s.multi, stage)) return &entry;
  }
  return nullptr;
}

// GH200 (132 SMs).
inline constexpr AlgorithmEntry sm90_algorithms[] = {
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

inline constexpr ParameterEntry sm90_parameters[] = {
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

// MI300A: up to 19% faster overall. Fewer stages and, for 270 and 360, fewer idle lanes in
// the 64-wide wavefronts of the x pass.
inline constexpr RadixOrder gfx942_orders[] = {
    {270, {5, 6, 3, 3}},
    {360, {6, 10, 6}},
    {400, {8, 10, 5}},
};

// Radix orders for direct FFTs of lengths 32-128, aggregated with tune_aggregate.py: 2-5% of
// the whole transform on average over all measured passes of each length. As a Rader inner
// FFT, 9 x 8 made length 73 up to 30% slower.
inline constexpr RadixOrder sm90_direct_orders[] = {
    {63, {9, 7}},    {70, {10, 7}}, {72, {9, 8}},    {80, {10, 8}},
    {90, {3, 5, 6}}, {99, {11, 9}}, {110, {11, 10}},
};

inline constexpr Profile profiles[] = {
    {"sm_90", sm90_algorithms, sm90_parameters, {}, sm90_direct_orders},
    {"gfx942", {}, {}, gfx942_orders, {}},
};

// Split a base architecture into family and revision. The last character is the revision:
// sm_86 is revision 6 of sm_8, gfx90a revision 10 of gfx90 and gfx1101 revision 1 of gfx110.
// A name without a trailing hexadecimal digit has revision -1 and forms no family.
constexpr std::pair<std::string_view, int> architecture_family(std::string_view arch) {
  if (arch.size() < 2) return {arch, -1};
  const char c = arch.back();
  const int revision = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
  if (revision < 0) return {arch, -1};
  return {arch.substr(0, arch.size() - 1), revision};
}

// The profile of the device's base architecture. Without an exact match, use the closest lower
// revision of the same family, which shares its core design: sm_90 serves sm_9x and gfx942
// serves gfx943 and later gfx94x. Other families keep the backend policy until measured.
// The planner still enforces the device's own thread and shared-memory limits.
inline const Profile* find_profile(const DeviceLimits& device) {
  const std::string arch = device.architecture();
  const auto [family, revision] = architecture_family(arch);
  const Profile* best = nullptr;
  for (const auto& entry : profiles) {
    if (entry.architecture == arch) return &entry;
    const auto [f, r] = architecture_family(entry.architecture);
    if (revision >= 0 && r >= 0 && f == family && r < revision &&
        (!best || r > architecture_family(best->architecture).second))
      best = &entry;
  }
  return best;
}

// Inputs of the baseline policy for a device.
inline Traits traits(const DeviceLimits& device) {
  const auto* p = find_profile(device);
  if (!p) return {device.warp, device.amd};
  return {device.warp, device.amd, p->orders, p->direct_orders};
}

// Where the rules for a pass came from, for tracing.
enum class RuleSource { Default, Backend, Architecture };

inline std::pair<AlgorithmRule, RuleSource> find_algorithm_rule(const DeviceLimits& device,
                                                                const PassRequest& q) {
  if (const auto* p = find_profile(device)) {
    if (const auto* e = find_entry(p->algorithms, device, q))
      return {e->rule, RuleSource::Architecture};
  }
  return {{}, RuleSource::Default};
}

inline std::pair<ParameterRule, RuleSource> find_parameter_rule(const DeviceLimits& device,
                                                                const PassRequest& q,
                                                                const Selection& s, int stage) {
  if (const auto* p = find_profile(device)) {
    if (const auto* e = find_entry(p->parameters, device, q, s, stage))
      return {e->rule, RuleSource::Architecture};
  }
  // The baseline in tuning/defaults.hpp is the backend parameter policy.
  return {{}, RuleSource::Backend};
}

inline AlgorithmRule algorithm_rule(const DeviceLimits& device, const PassRequest& q) {
  return find_algorithm_rule(device, q).first;
}

inline ParameterRule parameter_rule(const DeviceLimits& device, const PassRequest& q,
                                    const Selection& s, int stage) {
  return find_parameter_rule(device, q, s, stage).first;
}

// AOT catalog. Every precompiled length gets the configuration of the backend baseline
// (profile 0) and of each profile of the build's vendor, each also with the thread counts a z
// pass with few lines may use (variants 1 to max_z_thread_options). Configurations that
// coincide share one kernel. At run time a pass uses a precompiled kernel only if its
// parameters equal one of them; otherwise it compiles its own.

constexpr bool amd_architecture(std::string_view arch) { return arch.starts_with("gfx"); }

constexpr int catalog_profiles(bool amd) {
  int count = 1;
  for (const auto& p : profiles) count += amd_architecture(p.architecture) == amd;
  return count;
}

constexpr int catalog_variants = 1 + max_z_thread_options;

constexpr const Profile* catalog_profile(bool amd, int index) {
  for (const auto& p : profiles) {
    if (amd_architecture(p.architecture) == amd && --index == 0) return &p;
  }
  return nullptr;
}

// Parameters of a direct single-block pass of tile length `tile` under a profile (nullptr for
// the baseline) and variant, as the planner resolves them when the lines fall outside every
// line range. The planner may further reduce batch to fit a device, which then needs RTC.
// Returns the variant-0 parameters for a variant that does not exist.
constexpr Parameters catalog_parameters(const Profile* profile, const Traits& backend,
                                        const PassRequest& q, int tile, int variant = 0) {
  Traits traits = backend;
  if (profile) {
    traits.orders = profile->orders;
    traits.direct_orders = profile->direct_orders;
  }
  // A packed real x pass transforms half of its physical length.
  const bool packed = q.real && q.axis == 0 && tile != q.n;
  auto p = defaults(q.axis, tile, q.bytes, 1, tile, traits, packed);
  if (variant && q.axis == 2 && !backend.amd) {
    if (const int threads = z_thread_option(p, tile, variant - 1)) {
      p = defaults(q.axis, tile, q.bytes, 1, tile, traits, packed, threads);
    }
  }
  if (!profile) return p;
  for (const auto& entry : profile->parameters) {
    if (entry.match.limits_lines() || !entry.match.fields(q) ||
        !entry.stage(tile, Algorithm{tile}, false, tile))
      continue;
    auto tuned = p;
    return apply_rule(tuned, entry.rule, tile, 1) ? tuned : p;
  }
  return p;
}
}  // namespace spfft::detail::gpu_fft
