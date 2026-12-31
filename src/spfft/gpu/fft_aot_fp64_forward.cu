// SPDX-License-Identifier: BSD-3-Clause

#include "spfft/gpu/fft_aot.cuh"

namespace spfft::detail::gpu_fft::SPFFT_AOT_NS {

const void* precompiled_fp64_forward(const DirectKernelKey& key) {
  return detail::select<double2, true>(key);
}

}  // namespace spfft::detail::gpu_fft::SPFFT_AOT_NS
