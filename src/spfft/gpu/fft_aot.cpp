// SPDX-License-Identifier: BSD-3-Clause

#include "spfft/gpu/fft_aot.hpp"

#if SPFFT_GPU_AOT_LENGTHS_COUNT > 0
#include <map>
#include <mutex>
#include <utility>

#include "spfft/gpu/fft_aot_catalogs.hpp"
#include "spfft/gpu/fft_rtc.hpp"
#endif

namespace spfft::detail::gpu_fft {

#if SPFFT_GPU_AOT_LENGTHS_COUNT == 0

const void* precompiled(std::string_view, int, const DirectKernelKey&) { return nullptr; }

#else

namespace {

// All kernels in an AotCatalog are compiled with the same target architectures, so device
// compatibility is cached once per (device_id, catalog) via probe_kernel.
bool catalog_available(const AotCatalog& cat, int device_id) {
  static std::mutex mutex;
  static std::map<std::pair<int, const AotCatalog*>, bool> cache;
  const std::pair<int, const AotCatalog*> key{device_id, &cat};
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (const auto it = cache.find(key); it != cache.end()) {
      return it->second;
    }
  }
  const bool ok = cat.probe_kernel && precompiled_available(cat.probe_kernel);
  std::lock_guard<std::mutex> lock(mutex);
  cache.emplace(key, ok);
  return ok;
}

const void* lookup(const AotCatalog& cat, const DirectKernelKey& key) {
  if (key.multiply) {
    return key.axis == 0 && key.forward ? cat.multiply_x(key) : nullptr;
  }
  if (key.fp64) {
    return key.forward ? cat.fp64_fwd(key) : cat.fp64_bwd(key);
  }
  return key.forward ? cat.fp32_fwd(key) : cat.fp32_bwd(key);
}

}  // namespace

const void* precompiled(std::string_view profile_id, int device_id, const DirectKernelKey& key) {
  // Prefer the catalog built for the active profile (or a fallback-all catalog).
  for (const AotCatalog* cat : kAotCatalogs) {
    if ((cat->profile_id == profile_id || cat->profile_id.empty()) &&
        catalog_available(*cat, device_id)) {
      if (const void* fn = lookup(*cat, key)) {
        return fn;
      }
    }
  }
  // Fall back to any other catalog runnable on this device (e.g. PTX JIT across profiles).
  for (const AotCatalog* cat : kAotCatalogs) {
    if (cat->profile_id != profile_id && !cat->profile_id.empty() &&
        catalog_available(*cat, device_id)) {
      if (const void* fn = lookup(*cat, key)) {
        return fn;
      }
    }
  }
  return nullptr;
}

#endif

const void* precompiled(std::string_view profile_id, int device_id, const PassRequest& q,
                        const Selection& s, bool multiply) {
  const auto key = direct_kernel_key(q, s, multiply);
  return key ? precompiled(profile_id, device_id, *key) : nullptr;
}

}  // namespace spfft::detail::gpu_fft
