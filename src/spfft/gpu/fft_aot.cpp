// SPDX-License-Identifier: BSD-3-Clause

#include "spfft/gpu/fft_aot.hpp"
#include "spfft/gpu/fft_rtc.hpp"

namespace spfft::detail::gpu_fft {

#if SPFFT_GPU_AOT_LENGTHS_COUNT == 0

const void* precompiled(int, int, int, int, bool, bool, bool, const Parameters&) { return nullptr; }

const void* precompiled_multiply_x(int, int, bool, bool, const Parameters&) { return nullptr; }

#else

namespace {

struct AotGroup {
  int profile;
  const void* (*fp32_bwd)(int, int, int, bool, const Parameters&);
  const void* (*fp32_fwd)(int, int, int, bool, const Parameters&);
  const void* (*fp64_bwd)(int, int, int, bool, const Parameters&);
  const void* (*fp64_fwd)(int, int, int, bool, const Parameters&);
  const void* (*multiply_x)(int, bool, bool, const Parameters&);
};

#define SPFFT_AOT_GROUP_ENTRY(idx, ns) \
  {idx,                                \
   ns::precompiled_fp32_backward,      \
   ns::precompiled_fp32_forward,       \
   ns::precompiled_fp64_backward,      \
   ns::precompiled_fp64_forward,       \
   ns::precompiled_multiply_x},

constexpr AotGroup kAotGroups[] = {SPFFT_GPU_AOT_FOR_EACH_GROUP(SPFFT_AOT_GROUP_ENTRY)};

#undef SPFFT_AOT_GROUP_ENTRY

const void* lookup(const AotGroup& g, int axis, int n, int band, bool fp64, bool forward, bool real,
                   const Parameters& params) {
  if (fp64) {
    return forward ? g.fp64_fwd(axis, n, band, real, params)
                   : g.fp64_bwd(axis, n, band, real, params);
  }
  return forward ? g.fp32_fwd(axis, n, band, real, params)
                 : g.fp32_bwd(axis, n, band, real, params);
}

}  // namespace

const void* precompiled(int profile_index, int axis, int n, int band, bool fp64, bool forward,
                        bool real, const Parameters& params) {
  // Prefer the group built for the active device's profile (or an all-profiles group).
  for (const auto& g : kAotGroups) {
    if (g.profile == profile_index || g.profile < 0) {
      if (const void* fn = lookup(g, axis, n, band, fp64, forward, real, params);
          fn && precompiled_available(fn)) {
        return fn;
      }
    }
  }
  // Fall back to any other group whose image can run on the active device (e.g. PTX JIT).
  for (const auto& g : kAotGroups) {
    if (g.profile != profile_index && g.profile >= 0) {
      if (const void* fn = lookup(g, axis, n, band, fp64, forward, real, params);
          fn && precompiled_available(fn)) {
        return fn;
      }
    }
  }
  return nullptr;
}

const void* precompiled_multiply_x(int profile_index, int n, bool fp64, bool real,
                                   const Parameters& params) {
  for (const auto& g : kAotGroups) {
    if (g.profile == profile_index || g.profile < 0) {
      if (const void* fn = g.multiply_x(n, fp64, real, params); fn && precompiled_available(fn)) {
        return fn;
      }
    }
  }
  for (const auto& g : kAotGroups) {
    if (g.profile != profile_index && g.profile >= 0) {
      if (const void* fn = g.multiply_x(n, fp64, real, params); fn && precompiled_available(fn)) {
        return fn;
      }
    }
  }
  return nullptr;
}

#endif

}  // namespace spfft::detail::gpu_fft
