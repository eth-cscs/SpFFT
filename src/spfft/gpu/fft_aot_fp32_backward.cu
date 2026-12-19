// SPDX-License-Identifier: BSD-3-Clause

#include "spfft/gpu/fft_aot.cuh"

namespace spfft::detail::gpu_fft::SPFFT_AOT_NS {

const void* precompiled_fp32_backward(int axis, int n, int band, bool real,
                                      const Parameters& params) {
  return detail::select<float2, false>(axis, n, band, real, params);
}

}  // namespace spfft::detail::gpu_fft::SPFFT_AOT_NS
