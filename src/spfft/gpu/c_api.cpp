// SPDX-License-Identifier: BSD-3-Clause

#include <spfft/spfft_gpu.h>
#include <spfft/gpu.hpp>

#include "spfft/c_api_util.hpp"

#include <cstdint>

namespace {

using spfft::detail::require_non_null;
using spfft::detail::run_c_api;

template <typename HandleStruct>
SpfftError plan_gpu_device_id_impl(const HandleStruct* plan, int32_t* device_id,
                                   int* has_value) noexcept {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(device_id, "device_id");
    require_non_null(has_value, "has_value");
    const auto opt = spfft::gpu::device_id(plan->plan);
    if (opt.has_value()) {
      *device_id = *opt;
      *has_value = 1;
    } else {
      *has_value = 0;
    }
  });
}

template <typename HandleStruct>
SpfftError plan_gpu_stream_impl(const HandleStruct* plan, void** stream, int* has_value) noexcept {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(stream, "stream");
    require_non_null(has_value, "has_value");
    const auto opt = spfft::gpu::stream(plan->plan);
    if (opt.has_value()) {
      *stream = *opt;
      *has_value = 1;
    } else {
      *has_value = 0;
    }
  });
}

template <typename HandleStruct>
SpfftError plan_gpu_fft_backend_impl(const HandleStruct* plan, SpfftGpuFftBackend* backend,
                                     int* has_value) noexcept {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(backend, "backend");
    require_non_null(has_value, "has_value");
    const auto opt = spfft::gpu::fft_backend(plan->plan);
    if (opt.has_value()) {
      *backend = static_cast<SpfftGpuFftBackend>(*opt);
      *has_value = 1;
    } else {
      *has_value = 0;
    }
  });
}

static_assert(static_cast<int>(spfft::gpu::FftBackend::Auto) == SPFFT_GPU_FFT_AUTO);
static_assert(static_cast<int>(spfft::gpu::FftBackend::VkFFT) == SPFFT_GPU_FFT_VKFFT);
static_assert(static_cast<int>(spfft::gpu::FftBackend::cuFFT) == SPFFT_GPU_FFT_CUFFT);

}  // namespace

extern "C" {

/* ============================================================
 * GPU Options & Plan Queries
 * ============================================================ */

SpfftError spfft_gpu_options_set_device_id(SpfftOptions opts, int32_t device_id) {
  return run_c_api([&] {
    require_non_null(opts, "opts");
    spfft::gpu::set_device_id(opts->opts, device_id);
  });
}

SpfftError spfft_gpu_options_clear_device_id(SpfftOptions opts) {
  return run_c_api([&] {
    require_non_null(opts, "opts");
    spfft::gpu::clear_device_id(opts->opts);
  });
}

SpfftError spfft_gpu_options_device_id(SpfftConstOptions opts, int32_t* device_id, int* has_value) {
  return run_c_api([&] {
    require_non_null(opts, "opts");
    require_non_null(device_id, "device_id");
    require_non_null(has_value, "has_value");
    const auto opt = spfft::gpu::device_id(opts->opts);
    if (opt.has_value()) {
      *device_id = *opt;
      *has_value = 1;
    } else {
      *has_value = 0;
    }
  });
}

SpfftError spfft_gpu_options_set_stream(SpfftOptions opts, void* stream) {
  return run_c_api([&] {
    require_non_null(opts, "opts");
    spfft::gpu::set_stream(opts->opts, stream);
  });
}

SpfftError spfft_gpu_options_clear_stream(SpfftOptions opts) {
  return run_c_api([&] {
    require_non_null(opts, "opts");
    spfft::gpu::clear_stream(opts->opts);
  });
}

SpfftError spfft_gpu_options_stream(SpfftConstOptions opts, void** stream, int* has_value) {
  return run_c_api([&] {
    require_non_null(opts, "opts");
    require_non_null(stream, "stream");
    require_non_null(has_value, "has_value");
    const auto opt = spfft::gpu::stream(opts->opts);
    if (opt.has_value()) {
      *stream = *opt;
      *has_value = 1;
    } else {
      *has_value = 0;
    }
  });
}

SpfftError spfft_gpu_options_set_gpu_direct(SpfftOptions opts, int enable) {
  return run_c_api([&] {
    require_non_null(opts, "opts");
    spfft::gpu::set_gpu_direct(opts->opts, enable != 0);
  });
}

SpfftError spfft_gpu_options_clear_gpu_direct(SpfftOptions opts) {
  return run_c_api([&] {
    require_non_null(opts, "opts");
    spfft::gpu::clear_gpu_direct(opts->opts);
  });
}

SpfftError spfft_gpu_options_gpu_direct(SpfftConstOptions opts, int* enable, int* has_value) {
  return run_c_api([&] {
    require_non_null(opts, "opts");
    require_non_null(enable, "enable");
    require_non_null(has_value, "has_value");
    const auto opt = spfft::gpu::gpu_direct(opts->opts);
    if (opt.has_value()) {
      *enable = *opt ? 1 : 0;
      *has_value = 1;
    } else {
      *has_value = 0;
    }
  });
}

SpfftError spfft_gpu_options_set_fft_backend(SpfftOptions opts, SpfftGpuFftBackend backend) {
  return run_c_api([&] {
    require_non_null(opts, "opts");
    spfft::gpu::set_fft_backend(opts->opts, static_cast<spfft::gpu::FftBackend>(backend));
  });
}

SpfftError spfft_gpu_options_fft_backend(SpfftConstOptions opts, SpfftGpuFftBackend* backend) {
  return run_c_api([&] {
    require_non_null(opts, "opts");
    require_non_null(backend, "backend");
    *backend = static_cast<SpfftGpuFftBackend>(spfft::gpu::fft_backend(opts->opts));
  });
}

SpfftError spfft_gpu_plan_c2c_float_device_id(SpfftConstPlanC2CFloat plan, int32_t* device_id,
                                              int* has_value) {
  return plan_gpu_device_id_impl(plan, device_id, has_value);
}

SpfftError spfft_gpu_plan_c2c_double_device_id(SpfftConstPlanC2CDouble plan, int32_t* device_id,
                                               int* has_value) {
  return plan_gpu_device_id_impl(plan, device_id, has_value);
}

SpfftError spfft_gpu_plan_r2c_float_device_id(SpfftConstPlanR2CFloat plan, int32_t* device_id,
                                              int* has_value) {
  return plan_gpu_device_id_impl(plan, device_id, has_value);
}

SpfftError spfft_gpu_plan_r2c_double_device_id(SpfftConstPlanR2CDouble plan, int32_t* device_id,
                                               int* has_value) {
  return plan_gpu_device_id_impl(plan, device_id, has_value);
}

SpfftError spfft_gpu_plan_c2c_float_stream(SpfftConstPlanC2CFloat plan, void** stream,
                                           int* has_value) {
  return plan_gpu_stream_impl(plan, stream, has_value);
}

SpfftError spfft_gpu_plan_c2c_double_stream(SpfftConstPlanC2CDouble plan, void** stream,
                                            int* has_value) {
  return plan_gpu_stream_impl(plan, stream, has_value);
}

SpfftError spfft_gpu_plan_r2c_float_stream(SpfftConstPlanR2CFloat plan, void** stream,
                                           int* has_value) {
  return plan_gpu_stream_impl(plan, stream, has_value);
}

SpfftError spfft_gpu_plan_r2c_double_stream(SpfftConstPlanR2CDouble plan, void** stream,
                                            int* has_value) {
  return plan_gpu_stream_impl(plan, stream, has_value);
}

SpfftError spfft_gpu_plan_c2c_float_fft_backend(SpfftConstPlanC2CFloat plan,
                                                SpfftGpuFftBackend* backend, int* has_value) {
  return plan_gpu_fft_backend_impl(plan, backend, has_value);
}

SpfftError spfft_gpu_plan_c2c_double_fft_backend(SpfftConstPlanC2CDouble plan,
                                                 SpfftGpuFftBackend* backend, int* has_value) {
  return plan_gpu_fft_backend_impl(plan, backend, has_value);
}

SpfftError spfft_gpu_plan_r2c_float_fft_backend(SpfftConstPlanR2CFloat plan,
                                                SpfftGpuFftBackend* backend, int* has_value) {
  return plan_gpu_fft_backend_impl(plan, backend, has_value);
}

SpfftError spfft_gpu_plan_r2c_double_fft_backend(SpfftConstPlanR2CDouble plan,
                                                 SpfftGpuFftBackend* backend, int* has_value) {
  return plan_gpu_fft_backend_impl(plan, backend, has_value);
}

}  // extern "C"
