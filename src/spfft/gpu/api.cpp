// SPDX-License-Identifier: BSD-3-Clause

#include <spfft/config.h>
#include <spfft/gpu.hpp>

namespace spfft::gpu {

Backend backend() noexcept {
#if defined(SPFFT_CUDA)
  return Backend::CUDA;
#elif defined(SPFFT_ROCM)
  return Backend::ROCm;
#else
#error "Expected SPFFT_CUDA or SPFFT_ROCM to be defined"
#endif
}

}  // namespace spfft::gpu
