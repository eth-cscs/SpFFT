// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <functional>
#include <memory>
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

// One pass of a transform, about to be launched.
struct PassLaunch {
  int axis;  // 0 = x, 1 = y, 2 = z
  bool forward;
  bool in_place;                     // the pass overwrites its input
  const std::function<void()>& run;  // enqueues the pass on the plan's stream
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
  // Replaces the launch of every nonempty pass and must call run at least once. Repeated calls
  // time a pass on valid input, but an in-place pass then transforms its own output.
  std::function<void(const PassLaunch&)> launch;
  // Other tunings that will be planned for the same problem. The plan compiles the runtime
  // kernels of all of them before its own setup continues, one program per kernel, so that later
  // plans take them from the cache. Tunings that fail to plan or compile are skipped here and
  // report their error when they are planned. Requires parallel_for, which calls task(i) for
  // every i < count, possibly concurrently, and returns when all calls have returned.
  std::vector<std::shared_ptr<const Tuning>> candidates;
  std::function<void(std::size_t count, const std::function<void(std::size_t)>& task)> parallel_for;
};

Selection select_pass(const DeviceLimits&, const PassRequest&, const Profile&,
                      const Tuning* = nullptr);
Selection select_pass(const DeviceLimits&, const PassRequest&, const Tuning* = nullptr);
std::string config_expression(const Parameters&);

// C++ name expression of the kernel for one stage of a selection, for runtime compilation.
// multiply selects the variant of forward x that multiplies its input, first stage only.
std::string kernel_expression(const PassRequest&, const Selection&, std::size_t stage,
                              bool multiply = false);

}  // namespace spfft::detail::gpu_fft
