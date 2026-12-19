// SPDX-License-Identifier: BSD-3-Clause

#include "spfft/gpu/fft_aot.cuh"

namespace spfft::detail::gpu_fft::SPFFT_AOT_NS {

namespace detail {

__global__ void probe_kernel() {}

template <class C>
static const void* select_multiply_x(const DirectKernelKey& key) {
  return key.real ? select_length<C, 0, true, true, true>(key.n, 0, key.params)
                  : select_length<C, 0, true, false, true>(key.n, 0, key.params);
}

}  // namespace detail

const void* precompiled_multiply_x(const DirectKernelKey& key) {
  return key.fp64 ? detail::select_multiply_x<double2>(key)
                  : detail::select_multiply_x<float2>(key);
}

const AotCatalog& catalog() noexcept {
  static const AotCatalog kCatalog{
      SPFFT_AOT_PROFILE_ID_STR,  SPFFT_AOT_NATIVE_TARGETS_STR,
      reinterpret_cast<const void*>(detail::probe_kernel),
      precompiled_fp32_backward, precompiled_fp32_forward,
      precompiled_fp64_backward, precompiled_fp64_forward,
      precompiled_multiply_x,
  };
  return kCatalog;
}

}  // namespace spfft::detail::gpu_fft::SPFFT_AOT_NS
