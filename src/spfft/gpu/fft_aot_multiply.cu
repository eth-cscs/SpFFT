// SPDX-License-Identifier: BSD-3-Clause

#include "spfft/gpu/fft_aot.cuh"

namespace spfft::detail::gpu_fft {

template <class C>
static const void* select_multiply_x(int n, bool real, const Parameters& params) {
  return real ? aot::select_length<C, 0, true, true, true>(n, 0, params)
              : aot::select_length<C, 0, true, false, true>(n, 0, params);
}

const void* precompiled_multiply_x(int n, bool fp64, bool real, const Parameters& params) {
  return fp64 ? select_multiply_x<double2>(n, real, params)
              : select_multiply_x<float2>(n, real, params);
}

}  // namespace spfft::detail::gpu_fft
