// SPDX-License-Identifier: BSD-3-Clause

#include "spfft/gpu/fft_aot.cuh"

namespace spfft::detail::gpu_fft::aot {

const void* precompiled_fp64_backward(int axis, int n, int band, bool real) {
  return select<double2, false>(axis, n, band, real);
}

}  // namespace spfft::detail::gpu_fft::aot
