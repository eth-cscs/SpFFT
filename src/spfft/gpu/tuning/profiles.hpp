// SPDX-License-Identifier: BSD-3-Clause

#pragma once
#include <string>
#include <string_view>
#include <utility>
#include "spfft/gpu/fft_planner.hpp"

namespace spfft::detail::gpu_fft {

// A missing rule inherits the backend default. Match the base ISA so AMD feature suffixes
// remain available to hipRTC without duplicating tuning profiles.
// Register profiles in the profiles table below. Either callback may be null. Return
// std::nullopt for unmatched requests to preserve the backend policy. Returning AlgorithmRule{}
// instead explicitly chooses Automatic and skips any backend-specific algorithm rule.
//
// Both callbacks receive the device. A profile can also serve later revisions of its family
// (see find_profile), so express occupancy-dependent thresholds through
// DeviceLimits::multiprocessors where possible.
//
// The parameter callback runs after algorithm selection. Its last argument is the stage
// length, which can differ from both the physical length and the total convolution length.
// Check the decomposition before overriding an order or thread count. See
// docs/concepts/gpu-tuning.md for benchmark commands and a parameter callback example.
struct Profile {
  std::optional<AlgorithmRule> (*algorithm)(const DeviceLimits&, const PassRequest&) = nullptr;
  std::optional<ParameterRule> (*parameters)(const DeviceLimits&, const PassRequest&,
                                             const Algorithm&, int) = nullptr;
};

inline std::optional<AlgorithmRule> sm90_algorithm(const DeviceLimits&, const PassRequest& q) {
  // GH200 (132 SMs), FP64 sparse spheres with 64^2 to 128^2 rows. Split Rader cut the median
  // forward transform time by 16-20% versus the length-729 Bluestein default.
  if (q.axis == 0 && q.n == 314 && q.bytes == 16 && q.forward && !q.real && q.lines >= 4096 &&
      q.lines <= 16384)
    return AlgorithmRule{Method::Rader, 0, 1, {}};
  return std::nullopt;
}

// A profile for one base architecture, such as sm_90 or gfx942.
struct RegisteredProfile {
  std::string_view architecture;
  Profile profile;
};

inline constexpr RegisteredProfile profiles[] = {
    {"sm_90", {sm90_algorithm, nullptr}},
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
inline const RegisteredProfile* find_profile(const DeviceLimits& device) {
  const std::string arch = device.architecture();
  const auto [family, revision] = architecture_family(arch);
  const RegisteredProfile* best = nullptr;
  for (const auto& entry : profiles) {
    if (entry.architecture == arch) return &entry;
    const auto [f, r] = architecture_family(entry.architecture);
    if (revision >= 0 && r >= 0 && f == family && r < revision &&
        (!best || r > architecture_family(best->architecture).second))
      best = &entry;
  }
  return best;
}

inline Profile profile(const DeviceLimits& device) {
  const auto* entry = find_profile(device);
  return entry ? entry->profile : Profile{};
}

inline AlgorithmRule algorithm_rule(const DeviceLimits& device, const PassRequest& q) {
  if (auto choose = profile(device).algorithm) {
    if (auto rule = choose(device, q)) return *rule;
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
    if (auto rule = choose(device, q, a, stage)) return *rule;
  }
  return {};
}
}  // namespace spfft::detail::gpu_fft
