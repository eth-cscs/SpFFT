// SPDX-License-Identifier: BSD-3-Clause

#pragma once
#include "spfft/gpu/fft_planner.hpp"

namespace spfft::detail::gpu_fft {

// A missing rule inherits the backend default. Match the base ISA so AMD feature suffixes
// remain available to hipRTC without duplicating tuning profiles.
// Register profiles in profile() below. Either callback may be null. Return std::nullopt
// for unmatched requests to preserve the backend policy. Returning AlgorithmRule{} instead
// explicitly chooses Automatic and skips any backend-specific algorithm rule.
//
// The parameter callback runs after algorithm selection. Its last argument is the stage
// length, which can differ from both the physical length and the total convolution length.
// Check the decomposition before overriding an order or thread count. See
// docs/concepts/gpu-tuning.md for benchmark commands and a parameter callback example.
struct Profile {
  std::optional<AlgorithmRule> (*algorithm)(const PassRequest&);
  std::optional<ParameterRule> (*parameters)(const PassRequest&, const Algorithm&, int);
};

inline std::optional<AlgorithmRule> sm90_algorithm(const PassRequest& q) {
  // GH200, FP64 sparse spheres with 64^2 to 128^2 rows. Split Rader cut the median
  // forward transform time by 16-20% versus the length-729 Bluestein default.
  if (q.axis == 0 && q.n == 314 && q.bytes == 16 && q.forward && !q.real && q.lines >= 4096 &&
      q.lines <= 16384)
    return AlgorithmRule{Method::Rader, 0, 1, {}};
  return std::nullopt;
}

inline Profile profile(const DeviceLimits& device) {
  if (!device.amd && device.architecture() == "sm_90") return {sm90_algorithm, nullptr};
  return {};
}

inline AlgorithmRule algorithm_rule(const DeviceLimits& device, const PassRequest& q) {
  if (auto choose = profile(device).algorithm) {
    if (auto rule = choose(q)) return *rule;
  }
  if (!device.amd) {
    if (q.bytes == 16 && q.n == 262) return {Method::Bluestein, 625, 1, {}};
    if (q.bytes == 16 && q.forward && q.n == 314) return {Method::Bluestein, 729, 1, {}};
    if (q.n == 1002) return {Method::Bluestein, 2048, 1, {}};
  }
  return {};
}

inline ParameterRule parameter_rule(const DeviceLimits& device, const PassRequest& q,
                                    const Algorithm& a, int stage) {
  if (auto choose = profile(device).parameters) {
    if (auto rule = choose(q, a, stage)) return *rule;
  }
  return {};
}
}  // namespace spfft::detail::gpu_fft
