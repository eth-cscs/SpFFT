// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

#include "spfft/gpu/tuning/types.hpp"

namespace spfft::detail::gpu_fft {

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

// Internal, plan-local benchmark hooks. No production environment or file lookup.
struct Tuning {
  // Optional profile id override (e.g. "cuda_default", "sm_90") for A/B benchmarking.
  std::string profile{};
  std::function<AlgorithmRule(const DeviceLimits&, const PassRequest&)> algorithm;
  // Receives the selection under construction: n, algorithm, packed and multi are final.
  std::function<ParameterRule(const DeviceLimits&, const PassRequest&, const Selection&, int)>
      parameters;
  bool force_rtc = false;  // bypass the AOT catalog for every pass, still allow RTC cache hits
  // The final flag identifies an AOT hit for the main pass kernel.
  std::function<void(const DeviceLimits&, const PassRequest&, const Selection&, bool)> trace;
};

Selection select_pass(const DeviceLimits&, const PassRequest&, const Profile&,
                      const Tuning* = nullptr);
Selection select_pass(const DeviceLimits&, const PassRequest&, const Tuning* = nullptr);
std::string config_expression(const Parameters&);

}  // namespace spfft::detail::gpu_fft
