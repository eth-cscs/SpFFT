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
  SpfftPlan3DSparseC2CDouble plan = NULL;
  SpfftError err = spfft_plan_3d_sparse_c2c_double_create(&plan, 1, 4, 4, 4, 2, indices, NULL);
  if (err != SPFFT_SUCCESS || plan == NULL) {
    fprintf(stderr, "C compat create failed: %s\n", spfft_last_error_message());
    return 1;
  }

  size_t space_sz = 0;
  spfft_plan_3d_sparse_c2c_double_dense_buffer_size(plan, &space_sz);
  double* space = (double*)calloc(2 * space_sz, sizeof(double));
  const double sparse_in[4] = {2.0, 0.0, 1.0, -0.5};
  double sparse_out[4] = {0.0, 0.0, 0.0, 0.0};

  err = spfft_plan_3d_sparse_c2c_double_backward(plan, sparse_in, space, SPFFT_NO_SCALING);
  if (err != SPFFT_SUCCESS) {
    fprintf(stderr, "C compat backward failed: %s\n", spfft_last_error_message());
    free(space);
    spfft_plan_3d_sparse_c2c_double_destroy(plan);
    return 1;
  }

  err = spfft_plan_3d_sparse_c2c_double_forward(plan, space, sparse_out, SPFFT_FULL_SCALING);
  if (err != SPFFT_SUCCESS) {
    fprintf(stderr, "C compat forward failed: %s\n", spfft_last_error_message());
    free(space);
    spfft_plan_3d_sparse_c2c_double_destroy(plan);
    return 1;
  }

  for (int i = 0; i < 4; ++i) {
    if (fabs(sparse_in[i] - sparse_out[i]) > 1e-12) {
      fprintf(stderr, "C compat mismatch at %d: %g vs %g\n", i, sparse_in[i], sparse_out[i]);
      free(space);
      spfft_plan_3d_sparse_c2c_double_destroy(plan);
      return 1;
    }
  }

  free(space);
  spfft_plan_3d_sparse_c2c_double_destroy(plan);
  printf("test_c_compat: ALL PASSED\n");
  return 0;
}
