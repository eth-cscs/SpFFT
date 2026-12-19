// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <functional>
#include <optional>
#include <string>
#include <vector>
#include "spfft/gpu/tuning/defaults.hpp"

namespace spfft::detail::gpu_fft {
// Device facts for one plan. Use architecture() for profile lookup and keep target
// intact for RTC, including any AMD feature suffixes.
struct DeviceLimits {
  std::size_t shared_per_block, shared_optin;
  int threads, warp, grid_x, grid_y;
  int multiprocessors;  // SMs or CUs, for occupancy-dependent rules
  bool amd;
  std::string target;
  std::string architecture() const { return target.substr(0, target.find(':')); }
};

// Physical lengths and counts before packing real rows or flattening y planes.
struct PassRequest {
  int axis;    // 0 = x, 1 = y, 2 = z
  int n;       // physical length along axis, including both samples of a packed real pair
  int bytes;   // bytes per complex element (8 for FP32, 16 for FP64)
  int lines;   // local rows for x, columns per plane for y, local sticks for z
  int planes;  // local z planes
  int band;    // backward C2C x zero-band specialization, 0 for the general kernel
  bool real;   // true for every pass of an R2C plan
  bool forward;
};

// Compare length to Selection::n after any real packing. A direct FFT has equal
// lengths. Rader uses a shorter tile and Bluestein a longer one.
struct Algorithm {
  int length;
  int radix = 1;      // number of interleaved convolutions, also the outer FFT length
  int generator = 0;  // primitive root for Rader, zero otherwise
  bool operator==(const Algorithm&) const = default;
};

// One kernel launch configuration. A multi-block pass has one per decomposition factor.
struct Stage {
  int length;
  Parameters params;
  int shared;  // dynamic shared memory in bytes per block
  bool operator==(const Stage&) const = default;
};

// Resolved choices also determine the twiddle layout. Equal physical lengths alone
// do not imply that two axes can reuse a table.
struct Selection {
  int n;
  Algorithm algorithm;
  bool packed, paired, multi;
  std::vector<Stage> stages;
  int scratch_batch = 0;  // lines per multi-block launch sequence, independent of block batch
  std::size_t scratch_elements = 0;
  bool operator==(const Selection&) const = default;
};

// Algorithm overrides for one pass. Only Automatic can pack an even real x length.
enum class Method {
  Automatic,  // use the planner's direct, convolution and multi-block heuristics
  Rader,  // derive the split from the smooth cofactor and require a single-block prime convolution
  Bluestein,  // use padding and split below
  Multi,      // force a multi-block direct or padded FFT using parts
  Full        // real x only, keep the full length and otherwise use the normal heuristics
};

struct AlgorithmRule {
  Method method = Method::Automatic;
  // Bluestein uses a total tile of M complex values for a length-N FFT. The benchmark
  // supplies M explicitly. Zero requests the planner's initial length.
  int padding = 0;
  // D divides N and M. Each of D direct FFTs needs M/D >= 2*(N/D)-1.
  // D is at most max_outer_butterfly and must be 1 for multi-block transforms.
  int split = 1;
  // Multi-block stage lengths in execution order. Empty selects the default split.
  // At least two direct factors in [2, 1024] must multiply to Algorithm::length.
  Radices parts{};
};

// Override individual fields of the baseline for the resolved algorithm. Zero counts,
// disengaged optionals and empty orders keep defaults. Explicit false disables a feature.
struct ParameterRule {
  // The block launches threads * batch lanes. The planner reduces batch to fit the device.
  int threads = 0;  // per line, divisible by the split for single-block convolutions
  int batch = 0;    // lines per block, or subtransforms per block for a multi-block stage
  // Fail instead of reducing batch. Benchmark overrides set it so that an infeasible
  // experiment fails instead of timing a smaller block.
  bool exact = false;

  // Reserve one extra slot per eight complex values for sequential shared-memory tiles.
  // This is independent of AlgorithmRule::padding, which changes the FFT length.
  std::optional<bool> pad{};
  // Combine two real x rows in one single-block convolution. Forward needs additional
  // shared memory to separate spectra. Odd backward real rows require pairing.
  std::optional<bool> pair{};

  // Radices in execution order, each in [2, 31]. Both the host twiddle generator and
  // the compiled kernel consume this order. The product must equal the inner FFT length.
  Radices order{};
  // Only for a split larger than max_outer_butterfly. The product must equal the split.
  Radices outer{};
};

// Apply the overrides of rule to the baseline parameters p of a single-block or multi-block
// stage of the given length and split. Returns false if the rule does not fit the stage.
// Shared by the planner and the AOT catalog, so both resolve identical parameters.
constexpr bool apply_rule(Parameters& p, const ParameterRule& rule, int stage, int split) {
  const auto set_order = [](Factors& f, int n, const Radices& order) {
    if (order.empty()) return true;
    f = Factors(1);
    for (int r : order) {
      if (r < 2 || r > 31 || n % r) return false;
      f.radix[f.count++] = r;
      n /= r;
    }
    return n == 1;
  };
  if (rule.threads) p.threads = rule.threads;
  if (rule.batch) p.batch = rule.batch;
  if (rule.pad) p.stride = stage + (*rule.pad ? stage / 8 : 0);
  return set_order(p.order, stage / split, rule.order) && set_order(p.outer, split, rule.outer) &&
         p.threads > 0 && p.threads % split == 0 && p.batch > 0;
}

// Internal, plan-local benchmark hooks. No production environment or file lookup.
struct Tuning {
  std::function<AlgorithmRule(const DeviceLimits&, const PassRequest&)> algorithm;
  // Receives the selection under construction: n, algorithm, packed and multi are final.
  std::function<ParameterRule(const DeviceLimits&, const PassRequest&, const Selection&, int)>
      parameters;
  bool force_rtc = false;  // bypass the AOT catalog for every pass, still allow RTC cache hits
  // The final flag identifies an AOT hit for the main pass kernel.
  std::function<void(const DeviceLimits&, const PassRequest&, const Selection&, bool)> trace;
};
Selection select_pass(const DeviceLimits&, const PassRequest&, const Tuning* = nullptr);
int catalog_profile_index(const DeviceLimits&);
std::string config_expression(const Parameters&);
}  // namespace spfft::detail::gpu_fft
