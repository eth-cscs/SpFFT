// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "spfft/gpu/fft_planner.hpp"
#include "spfft/gpu/tuning/baseline.hpp"
#include "spfft/gpu/tuning/profile_registry.hpp"

// Runtime profile lookup and rule matching built on the generated profile registry.
namespace spfft::detail::gpu_fft {

// Split a base architecture into family and revision. The last character is the revision:
// sm_86 is revision 6 of sm_8, gfx90a revision 10 of gfx90, and gfx1101 revision 1 of gfx110.
// A name without a trailing hexadecimal digit has revision -1 and forms no family.
constexpr std::pair<std::string_view, int> architecture_family(std::string_view arch) {
  if (arch.size() < 2) return {arch, -1};
  const char c = arch.back();
  const int revision = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
  if (revision < 0) return {arch, -1};
  return {arch.substr(0, arch.size() - 1), revision};
}

inline std::span<const Profile* const> all_profiles() noexcept { return kAllProfiles; }

inline std::span<const ProfileRegistration> registered_profiles() noexcept {
  return kRegisteredProfiles;
}

inline const Profile* find_profile_by_id(std::string_view id) noexcept {
  for (const Profile* p : kAllProfiles) {
    if (p->id == id) return p;
  }
  return nullptr;
}

// Resolve a device's base architecture to its tuning profile. Never returns null:
//   1. Exact match (MatchKind::Exact or MatchKind::Family with equal pattern)
//   2. Family match (same family, highest revision < device revision)
//   3. Longest prefix match (e.g. gfx1100 -> rocm_wave32)
//   4. Runtime warp fallback for unknown wave32 AMD devices, then the vendor's default profile.
inline const Profile& resolve_profile(const DeviceLimits& device) {
  const Vendor vendor = device.amd ? Vendor::Rocm : Vendor::Cuda;
  const std::string arch = device.architecture();
  const auto [family, revision] = architecture_family(arch);

  const Profile* default_profile = nullptr;
  const Profile* family_profile = nullptr;
  int family_rev = -1;
  const Profile* prefix_profile = nullptr;
  std::size_t prefix_len = 0;

  for (const auto& reg : kRegisteredProfiles) {
    if (reg.vendor != vendor) continue;
    switch (reg.kind) {
      case MatchKind::Default:
        default_profile = reg.profile;
        break;
      case MatchKind::Exact:
        if (reg.pattern == arch) return *reg.profile;
        break;
      case MatchKind::Family: {
        if (reg.pattern == arch) return *reg.profile;
        const auto [pfam, prev] = architecture_family(reg.pattern);
        if (revision >= 0 && prev >= 0 && pfam == family && prev < revision && prev > family_rev) {
          family_profile = reg.profile;
          family_rev = prev;
        }
        break;
      }
      case MatchKind::Prefix:
        if (arch.starts_with(reg.pattern) && reg.pattern.size() > prefix_len) {
          prefix_profile = reg.profile;
          prefix_len = reg.pattern.size();
        }
        break;
    }
  }

  if (family_profile) return *family_profile;
  if (prefix_profile) return *prefix_profile;
  if (device.amd && device.warp == 32) {
    if (const Profile* wave32 = find_profile_by_id("rocm_wave32")) return *wave32;
  }
  return *default_profile;
}

inline const Profile& active_profile(const DeviceLimits& device, const Tuning* tuning = nullptr) {
  if (tuning && !tuning->profile.empty()) {
    if (const Profile* override_profile = find_profile_by_id(tuning->profile)) {
      return *override_profile;
    }
    throw InputError("SpFFT: unknown GPU tuning profile '" + tuning->profile + "'");
  }
  return resolve_profile(device);
}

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

// Where the rules for a pass came from, for tracing.
enum class RuleSource { Default, Backend, Architecture };

inline std::pair<AlgorithmRule, RuleSource> find_algorithm_rule(const Profile& profile,
                                                                const DeviceLimits& device,
                                                                const PassRequest& q) {
  if (const auto* e = find_entry(profile.algorithms, device, q)) {
    return {e->rule, RuleSource::Architecture};
  }
  return {{}, RuleSource::Default};
}

inline std::pair<ParameterRule, RuleSource> find_parameter_rule(const Profile& profile,
                                                                const DeviceLimits& device,
                                                                const PassRequest& q,
                                                                const Selection& s, int stage) {
  if (const auto* e = find_entry(profile.parameters, device, q, s, stage)) {
    return {e->rule, RuleSource::Architecture};
  }
  return {{}, RuleSource::Backend};
}

inline std::pair<AlgorithmRule, RuleSource> find_algorithm_rule(const DeviceLimits& device,
                                                                const PassRequest& q) {
  return find_algorithm_rule(resolve_profile(device), device, q);
}

inline std::pair<ParameterRule, RuleSource> find_parameter_rule(const DeviceLimits& device,
                                                                const PassRequest& q,
                                                                const Selection& s, int stage) {
  return find_parameter_rule(resolve_profile(device), device, q, s, stage);
}

inline AlgorithmRule algorithm_rule(const Profile& profile, const DeviceLimits& device,
                                    const PassRequest& q) {
  return find_algorithm_rule(profile, device, q).first;
}

inline ParameterRule parameter_rule(const Profile& profile, const DeviceLimits& device,
                                    const PassRequest& q, const Selection& s, int stage) {
  return find_parameter_rule(profile, device, q, s, stage).first;
}

inline AlgorithmRule algorithm_rule(const DeviceLimits& device, const PassRequest& q) {
  return find_algorithm_rule(device, q).first;
}

inline ParameterRule parameter_rule(const DeviceLimits& device, const PassRequest& q,
                                    const Selection& s, int stage) {
  return find_parameter_rule(device, q, s, stage).first;
}

}  // namespace spfft::detail::gpu_fft
