// SPDX-License-Identifier: BSD-3-Clause

#include "spfft/gpu/fft_aot.hpp"

namespace spfft::detail::gpu_fft {

const void* precompiled(int axis, int n, int band, bool fp64, bool forward, bool real,
                        const Parameters& params) {
  if (fp64) {
    return forward ? aot::precompiled_fp64_forward(axis, n, band, real, params)
                   : aot::precompiled_fp64_backward(axis, n, band, real, params);
  }
  return forward ? aot::precompiled_fp32_forward(axis, n, band, real, params)
                 : aot::precompiled_fp32_backward(axis, n, band, real, params);
}

}  // namespace spfft::detail::gpu_fft
