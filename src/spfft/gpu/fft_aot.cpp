// SPDX-License-Identifier: BSD-3-Clause

#include "spfft/gpu/fft_aot.hpp"

namespace spfft::detail::gpu_fft {

#if SPFFT_GPU_AOT_LENGTHS_COUNT == 0

const void* precompiled(int, int, int, bool, bool, bool, const Parameters&) { return nullptr; }

const void* precompiled_multiply_x(int, bool, bool, const Parameters&) { return nullptr; }

#else

const void* precompiled(int axis, int n, int band, bool fp64, bool forward, bool real,
                        const Parameters& params) {
  if (fp64) {
    return forward ? aot::precompiled_fp64_forward(axis, n, band, real, params)
                   : aot::precompiled_fp64_backward(axis, n, band, real, params);
  }
  return forward ? aot::precompiled_fp32_forward(axis, n, band, real, params)
                 : aot::precompiled_fp32_backward(axis, n, band, real, params);
}

#endif

}  // namespace spfft::detail::gpu_fft
