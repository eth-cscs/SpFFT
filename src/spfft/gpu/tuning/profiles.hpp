// SPDX-License-Identifier: BSD-3-Clause

#pragma once
#include <climits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include "spfft/gpu/fft_planner.hpp"

namespace spfft::detail::gpu_fft {

// Measured tuning rules, stored as data. Each table is searched in order and the first entry
// whose match accepts the pass wins, so put narrow entries before broad ones. A pass without a
// matching entry keeps the backend policy. An algorithm entry with Method::Automatic matches
// explicitly and skips the backend algorithm table. See docs/concepts/gpu-tuning.md for
// benchmark commands that produce the values.

inline constexpr int any = -1;

// Selects passes by the fields of PassRequest. Every field except n defaults to any value.
struct PassMatch {
  int n;  // physical length as in PassRequest::n, required
  int axis = any;
  int bytes = any;    // 8 for FP32, 16 for FP64
  int forward = any;  // 1 forward, 0 backward
  int real = any;     // 1 for every pass of an R2C plan, 0 for C2C
  // Inclusive range of PassRequest::lines. With per_multiprocessor, the bounds count lines per
  // SM or CU, so that an occupancy-dependent rule carries over to devices of other sizes.
  int min_lines = 0;
  int max_lines = INT_MAX;
  bool per_multiprocessor = false;

  bool operator()(const DeviceLimits& device, const PassRequest& q) const {
    const auto accepts = [](int want, int value) { return want == any || want == value; };
    const long long scale = per_multiprocessor ? device.multiprocessors : 1;
    return q.n == n && accepts(axis, q.axis) && accepts(bytes, q.bytes) &&
           accepts(forward, q.forward) && accepts(real, q.real) && q.lines >= min_lines * scale &&
           q.lines <= max_lines * scale;
  }
};

// Selects a stage of the resolved decomposition. Unset fields accept any value.
struct StageMatch {
  int length = any;  // Algorithm::length: direct, Rader or Bluestein FFT length
  int split = any;   // Algorithm::radix: number of interleaved convolutions
  int stage = any;   // length of this kernel's tile, differs from length for multi-block passes

  bool operator()(const Algorithm& a, int stage_length) const {
    return (length == any || length == a.length) && (split == any || split == a.radix) &&
           (stage == any || stage == stage_length);
  }
};

struct AlgorithmEntry {
  PassMatch match;
  AlgorithmRule rule;
};

// A parameter rule applies to one stage. Unspecified fields of the rule inherit the baseline
// in tuning/defaults.hpp. Any change from that baseline uses runtime compilation.
struct ParameterEntry {
  PassMatch match;
  StageMatch stage;
  ParameterRule rule;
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
                                        const Algorithm& a, int stage) {
  for (const auto& entry : table) {
    if (entry.match(device, q) && entry.stage(a, stage)) return &entry;
  }
  return nullptr;
}

// Backend policy for NVIDIA GPUs, measured on a GH200. Used where no profile entry matches.
inline const AlgorithmEntry cuda_algorithms[] = {
    {{.n = 262, .bytes = 16}, {.method = Method::Bluestein, .padding = 625}},
    {{.n = 314, .bytes = 16, .forward = 1}, {.method = Method::Bluestein, .padding = 729}},
    {{.n = 1002}, {.method = Method::Bluestein, .padding = 2048}},
};

// GH200 (132 SMs), FP64 sparse spheres with 64^2 to 128^2 rows. Split Rader cut the median
// forward transform time by 16-20% versus the length-729 Bluestein default.
inline const AlgorithmEntry sm90_algorithms[] = {
    {{.n = 314,
      .axis = 0,
      .bytes = 16,
      .forward = 1,
      .real = 0,
      .min_lines = 4096,
      .max_lines = 16384},
     {.method = Method::Rader}},
};

// Tables for one base architecture, such as sm_90 or gfx942. Match the base ISA so AMD feature
// suffixes remain available to hipRTC without duplicating profiles. Either table may be empty.
struct Profile {
  std::string_view architecture;
  std::span<const AlgorithmEntry> algorithms;
  std::span<const ParameterEntry> parameters;
};

inline const Profile profiles[] = {
    {"sm_90", sm90_algorithms, {}},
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

inline std::span<const AlgorithmEntry> backend_algorithms(const DeviceLimits& device) {
  if (device.amd) return {};
  return cuda_algorithms;
}

// Where the rules for a pass came from, for tracing.
enum class RuleSource { Default, Backend, Architecture };

inline std::pair<AlgorithmRule, RuleSource> find_algorithm_rule(const DeviceLimits& device,
                                                                const PassRequest& q) {
  if (const auto* p = find_profile(device)) {
    if (const auto* e = find_entry(p->algorithms, device, q))
      return {e->rule, RuleSource::Architecture};
  }
  if (const auto* e = find_entry(backend_algorithms(device), device, q))
    return {e->rule, RuleSource::Backend};
  return {{}, RuleSource::Default};
}

inline std::pair<ParameterRule, RuleSource> find_parameter_rule(const DeviceLimits& device,
                                                                const PassRequest& q,
                                                                const Algorithm& a, int stage) {
  if (const auto* p = find_profile(device)) {
    if (const auto* e = find_entry(p->parameters, device, q, a, stage))
      return {e->rule, RuleSource::Architecture};
  }
  // The baseline in tuning/defaults.hpp is the backend parameter policy.
  return {{}, RuleSource::Backend};
}

inline AlgorithmRule algorithm_rule(const DeviceLimits& device, const PassRequest& q) {
  return find_algorithm_rule(device, q).first;
}

inline ParameterRule parameter_rule(const DeviceLimits& device, const PassRequest& q,
                                    const Algorithm& a, int stage) {
  return find_parameter_rule(device, q, a, stage).first;
}
}  // namespace spfft::detail::gpu_fft
