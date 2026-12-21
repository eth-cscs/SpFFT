/* SPDX-License-Identifier: BSD-3-Clause */

#pragma once

/**
 * @file spfft_gpu.h
 * @brief GPU-specific C API. Only installed in builds with GPU support (CUDA or HIP).
 *
 * The API is the same for both backends: GPU handles are passed as `void*`, so neither CUDA
 * nor HIP headers are required. It is intentionally not included by `<spfft/spfft.h>`.
 *
 * Code that should run with any SpFFT build can use SPFFT_PU_AUTO from the core header and
 * never include this header. Code that requires a GPU includes it and fails to compile
 * against builds without GPU support.
 *
 * @code
 * SpfftOptions opts;
 * spfft_options_create(&opts);
 * spfft_options_set_processing_unit(opts, SPFFT_PU_GPU);
 * spfft_gpu_options_set_device_id(opts, 0);
 * spfft_gpu_options_set_stream(opts, (void*)stream);  // cudaStream_t or hipStream_t
 * @endcode
 */

#include <spfft/config.h>

#ifndef SPFFT_GPU
#error "<spfft/spfft_gpu.h>: this SpFFT installation was built without GPU support."
#endif

#include <spfft/errors.h>
#include <spfft/spfft.h>

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief GPU backend compiled into the library. */
#ifdef __cplusplus
enum SpfftGpuBackend : int {
#else
enum SpfftGpuBackend {
#endif
  SPFFT_GPU_BACKEND_CUDA = 1, /**< NVIDIA CUDA backend. */
  SPFFT_GPU_BACKEND_ROCM = 2  /**< AMD ROCm / HIP backend. */
};

#ifndef __cplusplus
typedef enum SpfftGpuBackend SpfftGpuBackend;
#endif

/** @brief Return the GPU backend compiled into the linked SpFFT library. */
SPFFT_EXPORT SpfftGpuBackend spfft_gpu_backend(void);

/* ============================================================
 * Options
 *
 * For optional getters taking a `has_value` out-parameter, `*has_value` is set to 1 if the
 * option is configured and 0 otherwise; when `*has_value == 0`, the value out-parameter is
 * left unmodified.
 * ============================================================ */

/**
 * @brief Set the GPU device ordinal to bind plans to (must be >= 0).
 *
 * If unset, a plan uses the GPU device that is active when the plan is created.
 */
SPFFT_EXPORT SpfftError spfft_gpu_options_set_device_id(SpfftOptions opts, int32_t device_id);

/** @brief Clear any previously configured GPU device ordinal (revert to active device). */
SPFFT_EXPORT SpfftError spfft_gpu_options_clear_device_id(SpfftOptions opts);

/** @brief Get the configured GPU device ordinal (`has_value` is 1 if set, 0 otherwise). */
SPFFT_EXPORT SpfftError spfft_gpu_options_device_id(SpfftConstOptions opts, int32_t* device_id,
                                                    int* has_value);

/**
 * @brief Set the GPU stream for asynchronous execution.
 *
 * When a stream is explicitly configured (including NULL for the default stream 0), execution on
 * device pointers is enqueued asynchronously on @p stream, with host synchronization for host I/O
 * pointers and around MPI collectives. When unset (default), the library manages its own stream
 * and synchronizes before the transform functions return.
 *
 * Any non-NULL stream passed here must belong to the plan's GPU device (passing a stream from
 * another device makes plan creation return SPFFT_INPUT_ERROR) and must remain valid for the
 * lifetime of all plans created with these options (and any pending execution on those plans).
 *
 * @param[in] opts   Options handle.
 * @param[in] stream GPU stream handle (`cudaStream_t` or `hipStream_t` cast to `void*`,
 *                   or NULL to explicitly select the default stream 0).
 */
SPFFT_EXPORT SpfftError spfft_gpu_options_set_stream(SpfftOptions opts, void* stream);

/** @brief Clear any previously configured GPU stream (revert to library default). */
SPFFT_EXPORT SpfftError spfft_gpu_options_clear_stream(SpfftOptions opts);

/** @brief Get the configured GPU stream (`has_value` is 1 if set, 0 otherwise). */
SPFFT_EXPORT SpfftError spfft_gpu_options_stream(SpfftConstOptions opts, void** stream,
                                                 int* has_value);

/**
 * @brief Enable (`enable != 0`) or disable (`enable == 0`) GPU-aware MPI (GPUDirect).
 *
 * Has no effect on local plans or in builds without MPI support. When unset (library default),
 * GPU-aware MPI is enabled, unless the library was built with `SPFFT_GPU_DIRECT=OFF`.
 */
SPFFT_EXPORT SpfftError spfft_gpu_options_set_gpu_direct(SpfftOptions opts, int enable);

/** @brief Clear any previously configured GPU-aware MPI setting (revert to library default). */
SPFFT_EXPORT SpfftError spfft_gpu_options_clear_gpu_direct(SpfftOptions opts);

/** @brief Get the GPU-aware MPI setting (`has_value` is 1 if explicitly set, 0 otherwise). */
SPFFT_EXPORT SpfftError spfft_gpu_options_gpu_direct(SpfftConstOptions opts, int* enable,
                                                     int* has_value);

/* ============================================================
 * Plan queries
 *
 * GPU device ordinal, active GPU stream, and GPU-aware MPI (GPUDirect) setting bound to a plan.
 * `has_value` is 0 if the plan executes on host (leaving the value out-parameter unmodified), and
 * 1 if it executes on GPU; for `gpu_direct` queries, `has_value` is also 0 for local (non-MPI)
 * GPU plans and 1 only for distributed GPU plans.
 * For stream queries on GPU plans, `*stream` may be NULL if the plan uses default stream 0.
 * ============================================================ */

SPFFT_EXPORT SpfftError spfft_gpu_plan_3d_sparse_c2c_float_device_id(
    SpfftConstPlan3DSparseC2CFloat plan, int32_t* device_id, int* has_value);
SPFFT_EXPORT SpfftError spfft_gpu_plan_3d_sparse_c2c_double_device_id(
    SpfftConstPlan3DSparseC2CDouble plan, int32_t* device_id, int* has_value);
SPFFT_EXPORT SpfftError spfft_gpu_plan_3d_sparse_r2c_float_device_id(
    SpfftConstPlan3DSparseR2CFloat plan, int32_t* device_id, int* has_value);
SPFFT_EXPORT SpfftError spfft_gpu_plan_3d_sparse_r2c_double_device_id(
    SpfftConstPlan3DSparseR2CDouble plan, int32_t* device_id, int* has_value);

SPFFT_EXPORT SpfftError spfft_gpu_plan_3d_sparse_c2c_float_stream(
    SpfftConstPlan3DSparseC2CFloat plan, void** stream, int* has_value);
SPFFT_EXPORT SpfftError spfft_gpu_plan_3d_sparse_c2c_double_stream(
    SpfftConstPlan3DSparseC2CDouble plan, void** stream, int* has_value);
SPFFT_EXPORT SpfftError spfft_gpu_plan_3d_sparse_r2c_float_stream(
    SpfftConstPlan3DSparseR2CFloat plan, void** stream, int* has_value);
SPFFT_EXPORT SpfftError spfft_gpu_plan_3d_sparse_r2c_double_stream(
    SpfftConstPlan3DSparseR2CDouble plan, void** stream, int* has_value);

SPFFT_EXPORT SpfftError spfft_gpu_plan_3d_sparse_c2c_float_gpu_direct(
    SpfftConstPlan3DSparseC2CFloat plan, int* enable, int* has_value);
SPFFT_EXPORT SpfftError spfft_gpu_plan_3d_sparse_c2c_double_gpu_direct(
    SpfftConstPlan3DSparseC2CDouble plan, int* enable, int* has_value);
SPFFT_EXPORT SpfftError spfft_gpu_plan_3d_sparse_r2c_float_gpu_direct(
    SpfftConstPlan3DSparseR2CFloat plan, int* enable, int* has_value);
SPFFT_EXPORT SpfftError spfft_gpu_plan_3d_sparse_r2c_double_gpu_direct(
    SpfftConstPlan3DSparseR2CDouble plan, int* enable, int* has_value);

#ifdef __cplusplus
}
#endif
