// SPDX-License-Identifier: BSD-3-Clause

#include "spfft/gpu/fft_aot.cuh"

namespace spfft::detail::gpu_fft::aot {

const void* precompiled_fp64_forward(int axis, int n, int band, bool real,
                                     const Parameters& params) {
  return select<double2, true>(axis, n, band, real, params);
}

}  // namespace spfft::detail::gpu_fft::aot
