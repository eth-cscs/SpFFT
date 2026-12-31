// SPDX-License-Identifier: BSD-3-Clause

#include "spfft/gpu/fft_aot.cuh"

namespace spfft::detail::gpu_fft::SPFFT_AOT_NS {

const void* precompiled_fp64_backward(const DirectKernelKey& key) {
  return detail::select<double2, false>(key);
}

}  // namespace spfft::detail::gpu_fft::SPFFT_AOT_NS
