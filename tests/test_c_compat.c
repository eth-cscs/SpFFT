/* SPDX-License-Identifier: BSD-3-Clause */

#include <spfft/config.h>
#include <spfft/spfft.h>
#ifdef SPFFT_MPI
#include <spfft/spfft_mpi.h>
#endif
#ifdef SPFFT_GPU
#include <spfft/spfft_gpu.h>
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
  const int32_t indices[6] = {0, 0, 0, 1, 0, 1};
  SpfftOptions opts = NULL;
  SpfftError err = spfft_options_create(&opts);
  if (err != SPFFT_SUCCESS || opts == NULL) {
    fprintf(stderr, "C compat options create failed: %s\n", spfft_last_error_message());
    return 1;
  }

#ifdef SPFFT_GPU
  if (!spfft_has_gpu()) {
    fprintf(stderr, "C compat expected spfft_has_gpu() == 1\n");
    spfft_options_destroy(opts);
    return 1;
  }
  const SpfftGpuBackend backend = spfft_gpu_backend();
#if defined(SPFFT_CUDA)
  if (backend != SPFFT_GPU_BACKEND_CUDA) {
    fprintf(stderr, "C compat expected CUDA backend\n");
    spfft_options_destroy(opts);
    return 1;
  }
#elif defined(SPFFT_ROCM)
  if (backend != SPFFT_GPU_BACKEND_ROCM) {
    fprintf(stderr, "C compat expected ROCm backend\n");
    spfft_options_destroy(opts);
    return 1;
  }
#endif
  int32_t dev_id = -1;
  int has_value = -1;
  void* stream = NULL;
  int gd = -1;
  if (spfft_gpu_options_set_device_id(opts, 0) != SPFFT_SUCCESS ||
      spfft_gpu_options_device_id(opts, &dev_id, &has_value) != SPFFT_SUCCESS || !has_value ||
      dev_id != 0 || spfft_gpu_options_clear_device_id(opts) != SPFFT_SUCCESS ||
      spfft_gpu_options_set_stream(opts, NULL) != SPFFT_SUCCESS ||
      spfft_gpu_options_stream(opts, &stream, &has_value) != SPFFT_SUCCESS || !has_value ||
      stream != NULL || spfft_gpu_options_clear_stream(opts) != SPFFT_SUCCESS ||
      spfft_gpu_options_set_gpu_direct(opts, 1) != SPFFT_SUCCESS ||
      spfft_gpu_options_gpu_direct(opts, &gd, &has_value) != SPFFT_SUCCESS || !has_value ||
      gd != 1 || spfft_gpu_options_clear_gpu_direct(opts) != SPFFT_SUCCESS) {
    fprintf(stderr, "C compat GPU options failed: %s\n", spfft_last_error_message());
    spfft_options_destroy(opts);
    return 1;
  }
#else
  if (spfft_has_gpu() || spfft_has_gpu_device()) {
    fprintf(stderr, "C compat expected no GPU in non-GPU build\n");
    spfft_options_destroy(opts);
    return 1;
  }
#endif

  SpfftPlan3DSparseC2CDouble plan = NULL;
  err = spfft_plan_3d_sparse_c2c_double_create(&plan, 4, 4, 4, 2, indices, opts);
  spfft_options_destroy(opts);
  if (err != SPFFT_SUCCESS || plan == NULL) {
    fprintf(stderr, "C compat create failed: %s\n", spfft_last_error_message());
    return 1;
  }

#ifdef SPFFT_GPU
  {
    const int expected_gpu = spfft_has_gpu_device() ? 1 : 0;
    if (spfft_gpu_plan_3d_sparse_c2c_double_device_id(plan, &dev_id, &has_value) != SPFFT_SUCCESS ||
        has_value != expected_gpu ||
        spfft_gpu_plan_3d_sparse_c2c_double_stream(plan, &stream, &has_value) != SPFFT_SUCCESS ||
        has_value != expected_gpu ||
        spfft_gpu_plan_3d_sparse_c2c_double_gpu_direct(plan, &gd, &has_value) != SPFFT_SUCCESS ||
        has_value != 0) {
      fprintf(stderr, "C compat GPU plan queries failed: %s\n", spfft_last_error_message());
      spfft_plan_3d_sparse_c2c_double_destroy(plan);
      return 1;
    }
  }
#endif

  size_t space_sz = 0;
  spfft_plan_3d_sparse_c2c_double_dense_buffer_size(plan, 1, &space_sz);
  double* space = (double*)calloc(2 * space_sz, sizeof(double));
  double* field = (double*)malloc(space_sz * sizeof(double));
  for (size_t i = 0; i < space_sz; ++i) {
    field[i] = 2.0;
  }
  const double sparse_in[4] = {2.0, 0.0, 1.0, -0.5};
  double sparse_out[4] = {0.0, 0.0, 0.0, 0.0};

  err = spfft_plan_3d_sparse_c2c_double_backward(plan, 1, sparse_in, space, SPFFT_NO_SCALING);
  if (err != SPFFT_SUCCESS) {
    fprintf(stderr, "C compat backward failed: %s\n", spfft_last_error_message());
    free(field);
    free(space);
    spfft_plan_3d_sparse_c2c_double_destroy(plan);
    return 1;
  }

  err = spfft_plan_3d_sparse_c2c_double_forward(plan, 1, space, sparse_out, SPFFT_FULL_SCALING);
  if (err != SPFFT_SUCCESS) {
    fprintf(stderr, "C compat forward failed: %s\n", spfft_last_error_message());
    free(field);
    free(space);
    spfft_plan_3d_sparse_c2c_double_destroy(plan);
    return 1;
  }

  for (int i = 0; i < 4; ++i) {
    if (fabs(sparse_in[i] - sparse_out[i]) > 1e-12) {
      fprintf(stderr, "C compat mismatch at %d: %g vs %g\n", i, sparse_in[i], sparse_out[i]);
      free(field);
      free(space);
      spfft_plan_3d_sparse_c2c_double_destroy(plan);
      return 1;
    }
  }

  err = spfft_plan_3d_sparse_c2c_double_backward_multiply_forward(plan, 1, sparse_in, field,
                                                                  sparse_out, SPFFT_FULL_SCALING);
  if (err != SPFFT_SUCCESS) {
    fprintf(stderr, "C compat backward_multiply_forward failed: %s\n", spfft_last_error_message());
    free(field);
    free(space);
    spfft_plan_3d_sparse_c2c_double_destroy(plan);
    return 1;
  }

  for (int i = 0; i < 4; ++i) {
    if (fabs(2.0 * sparse_in[i] - sparse_out[i]) > 1e-12) {
      fprintf(stderr, "C compat product mismatch at %d: %g vs %g\n", i, 2.0 * sparse_in[i],
              sparse_out[i]);
      free(field);
      free(space);
      spfft_plan_3d_sparse_c2c_double_destroy(plan);
      return 1;
    }
  }

  free(field);
  free(space);
  spfft_plan_3d_sparse_c2c_double_destroy(plan);
  printf("test_c_compat: ALL PASSED\n");
  return 0;
}
