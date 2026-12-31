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

// One boolean per (device_id, catalog). All kernels in an AotCatalog are compiled with the same
// target architectures, so the answer holds for every kernel in it.
class CatalogCache {
public:
  template <class Compute>
  bool get(const AotCatalog& cat, int device_id, Compute&& compute) {
    const Key key{device_id, &cat};
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (const auto it = values_.find(key); it != values_.end()) {
        return it->second;
      }
    }
    const bool value = compute();
    std::lock_guard<std::mutex> lock(mutex_);
    values_.emplace(key, value);
    return value;
  }

private:
  using Key = std::pair<int, const AotCatalog*>;
  std::mutex mutex_;
  std::map<Key, bool> values_;
};

// The probe kernel loads on the device, natively or through PTX JIT.
bool catalog_available(const AotCatalog& cat, int device_id) {
  static CatalogCache cache;
  return cache.get(cat, device_id, [&] {
    return cat.probe_kernel && precompiled_available(cat.probe_kernel, device_id);
  });
}

// The catalog has machine code for the device's architecture. Checked before probing, so a
// catalog without it never triggers PTX JIT or a missing code object error.
bool catalog_native(const AotCatalog& cat, int device_id) {
  static CatalogCache cache;
  return cache.get(cat, device_id, [&] {
    const DeviceLimits device = device_limits(device_id);
    return has_native_code(cat.native_targets, device.architecture(), device.amd);
  });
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
  // Fall back to another profile's catalog only if it has machine code for this device. Probing
  // any other catalog would trigger PTX JIT of its module or fail for a missing code object.
  for (const AotCatalog* cat : kAotCatalogs) {
    if (cat->profile_id != profile_id && !cat->profile_id.empty() &&
        catalog_native(*cat, device_id) && catalog_available(*cat, device_id)) {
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
