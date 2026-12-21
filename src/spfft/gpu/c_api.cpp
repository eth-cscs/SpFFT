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
SpfftError plan_gpu_direct_impl(const HandleStruct* plan, int* enable, int* has_value) noexcept {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(enable, "enable");
    require_non_null(has_value, "has_value");
    const auto opt = spfft::gpu::gpu_direct(plan->plan);
    if (opt.has_value()) {
      *enable = *opt ? 1 : 0;
      *has_value = 1;
    } else {
      *has_value = 0;
    }
  });
}

}  // namespace

extern "C" {

SpfftGpuBackend spfft_gpu_backend(void) {
  static_assert(static_cast<int>(spfft::gpu::Backend::CUDA) == SPFFT_GPU_BACKEND_CUDA);
  static_assert(static_cast<int>(spfft::gpu::Backend::ROCm) == SPFFT_GPU_BACKEND_ROCM);
  return static_cast<SpfftGpuBackend>(spfft::gpu::backend());
}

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

SpfftError spfft_gpu_plan_3d_sparse_c2c_float_device_id(SpfftConstPlan3DSparseC2CFloat plan,
                                                        int32_t* device_id, int* has_value) {
  return plan_gpu_device_id_impl(plan, device_id, has_value);
}

SpfftError spfft_gpu_plan_3d_sparse_c2c_double_device_id(SpfftConstPlan3DSparseC2CDouble plan,
                                                         int32_t* device_id, int* has_value) {
  return plan_gpu_device_id_impl(plan, device_id, has_value);
}

SpfftError spfft_gpu_plan_3d_sparse_r2c_float_device_id(SpfftConstPlan3DSparseR2CFloat plan,
                                                        int32_t* device_id, int* has_value) {
  return plan_gpu_device_id_impl(plan, device_id, has_value);
}

SpfftError spfft_gpu_plan_3d_sparse_r2c_double_device_id(SpfftConstPlan3DSparseR2CDouble plan,
                                                         int32_t* device_id, int* has_value) {
  return plan_gpu_device_id_impl(plan, device_id, has_value);
}

SpfftError spfft_gpu_plan_3d_sparse_c2c_float_stream(SpfftConstPlan3DSparseC2CFloat plan,
                                                     void** stream, int* has_value) {
  return plan_gpu_stream_impl(plan, stream, has_value);
}

SpfftError spfft_gpu_plan_3d_sparse_c2c_double_stream(SpfftConstPlan3DSparseC2CDouble plan,
                                                      void** stream, int* has_value) {
  return plan_gpu_stream_impl(plan, stream, has_value);
}

SpfftError spfft_gpu_plan_3d_sparse_r2c_float_stream(SpfftConstPlan3DSparseR2CFloat plan,
                                                     void** stream, int* has_value) {
  return plan_gpu_stream_impl(plan, stream, has_value);
}

SpfftError spfft_gpu_plan_3d_sparse_r2c_double_stream(SpfftConstPlan3DSparseR2CDouble plan,
                                                      void** stream, int* has_value) {
  return plan_gpu_stream_impl(plan, stream, has_value);
}

SpfftError spfft_gpu_plan_3d_sparse_c2c_float_gpu_direct(SpfftConstPlan3DSparseC2CFloat plan,
                                                         int* enable, int* has_value) {
  return plan_gpu_direct_impl(plan, enable, has_value);
}

SpfftError spfft_gpu_plan_3d_sparse_c2c_double_gpu_direct(SpfftConstPlan3DSparseC2CDouble plan,
                                                          int* enable, int* has_value) {
  return plan_gpu_direct_impl(plan, enable, has_value);
}

SpfftError spfft_gpu_plan_3d_sparse_r2c_float_gpu_direct(SpfftConstPlan3DSparseR2CFloat plan,
                                                         int* enable, int* has_value) {
  return plan_gpu_direct_impl(plan, enable, has_value);
}

SpfftError spfft_gpu_plan_3d_sparse_r2c_double_gpu_direct(SpfftConstPlan3DSparseR2CDouble plan,
                                                          int* enable, int* has_value) {
  return plan_gpu_direct_impl(plan, enable, has_value);
}

}  // extern "C"
