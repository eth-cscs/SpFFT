// SPDX-License-Identifier: BSD-3-Clause

#include "spfft/gpu/backend.hpp"

#include <spfft/exceptions.hpp>

#include "spfft/gpu/vkfft_backend.hpp"

#ifdef SPFFT_CUDA
#include "spfft/gpu/cufft_backend.hpp"
#endif

#include <memory>

namespace spfft::detail {

gpu::FftBackend resolve_fft_backend(gpu::FftBackend requested) {
  switch (requested) {
    case gpu::FftBackend::Auto:
    case gpu::FftBackend::VkFFT:
      return gpu::FftBackend::VkFFT;
    case gpu::FftBackend::cuFFT:
#ifdef SPFFT_CUDA
      return gpu::FftBackend::cuFFT;
#else
      throw NotImplementedError("SpFFT: the cuFFT backend requires a CUDA build");
#endif
  }
  throw InputError("SpFFT: Invalid GPU FFT backend");
}

template <SupportedFloat T, bool R2C>
std::unique_ptr<GpuFftBackend<T, R2C>> make_gpu_fft_backend(gpu::FftBackend backend,
                                                            const GpuContext& ctx,
                                                            const PlanLayout& layout,
                                                            const LocalStickData& local,
                                                            const GpuExchangeLayout* exchange) {
  switch (backend) {
#ifdef SPFFT_CUDA
    case gpu::FftBackend::cuFFT:
      return std::make_unique<CufftBackend<T, R2C>>(ctx, layout, local, exchange);
#endif
    case gpu::FftBackend::VkFFT:
      return std::make_unique<VkfftBackend<T, R2C>>(ctx, layout, local, exchange);
    default:
      throw InternalError("SpFFT: unexpected GPU FFT backend");
  }
}

#define SPFFT_INSTANTIATE_GPU_FFT_BACKEND(T, R2C)                                   \
  template std::unique_ptr<GpuFftBackend<T, R2C>> make_gpu_fft_backend<T, R2C>(     \
      gpu::FftBackend, const GpuContext&, const PlanLayout&, const LocalStickData&, \
      const GpuExchangeLayout*);

SPFFT_INSTANTIATE_GPU_FFT_BACKEND(float, false)
SPFFT_INSTANTIATE_GPU_FFT_BACKEND(double, false)
SPFFT_INSTANTIATE_GPU_FFT_BACKEND(float, true)
SPFFT_INSTANTIATE_GPU_FFT_BACKEND(double, true)

#undef SPFFT_INSTANTIATE_GPU_FFT_BACKEND

}  // namespace spfft::detail
