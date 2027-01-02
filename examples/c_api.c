/* SPDX-License-Identifier: BSD-3-Clause */

/*
 * Local complex-to-complex transform with the C API.
 *
 * Functions that can fail return an SpfftError. After a failed call, spfft_last_error_message()
 * gives details. The next successful call on the same thread clears the message.
 */

#include <spfft/spfft.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* [error-check] */
#define CHECK(call)                                                            \
  do {                                                                         \
    SpfftError err_ = (call);                                                  \
    if (err_ != SPFFT_SUCCESS) {                                               \
      fprintf(stderr, "%s failed: %s (%s)\n", #call, spfft_error_string(err_), \
              spfft_last_error_message());                                     \
      status = EXIT_FAILURE;                                                   \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)
/* [error-check] */

int main(void) {
  int status = EXIT_SUCCESS;
  SpfftOptions opts = NULL;
  SpfftPlan3DSparseC2CDouble plan = NULL;
  double* freq = NULL;
  double* freq_back = NULL;
  double* space = NULL;
  size_t sparse_size = 0, dense_size = 0;
  double max_error = 0.0;

  /* [create-plan] */
  const int32_t dim_x = 8, dim_y = 8, dim_z = 8;

  /* Four sparse frequencies as (x, y, z) triplets. */
  const int32_t indices[] = {0, 0, 0, 1, 0, 0, 0, -1, 2, -3, 2, 1};
  const int32_t num_elements = (int32_t)(sizeof(indices) / sizeof(indices[0]) / 3);

  CHECK(spfft_options_create(&opts));
  CHECK(spfft_options_set_processing_unit(opts, SPFFT_PU_HOST));

  CHECK(spfft_plan_3d_sparse_c2c_double_create(&plan, dim_x, dim_y, dim_z, num_elements, indices,
                                               opts));
  /* [create-plan] */

  /* [execute] */
  CHECK(spfft_plan_3d_sparse_c2c_double_sparse_buffer_size(plan, 1, &sparse_size));
  CHECK(spfft_plan_3d_sparse_c2c_double_dense_buffer_size(plan, 1, &dense_size));

  /* Complex values are interleaved (real, imag) pairs: 2 doubles per element. */
  freq = calloc(2 * sparse_size, sizeof(double));
  freq_back = calloc(2 * sparse_size, sizeof(double));
  space = calloc(2 * dense_size, sizeof(double));
  if (!freq || !freq_back || !space) {
    status = EXIT_FAILURE;
    goto cleanup;
  }
  for (size_t i = 0; i < 2 * sparse_size; ++i) {
    freq[i] = (double)(i + 1);
  }

  CHECK(spfft_plan_3d_sparse_c2c_double_backward(plan, 1, freq, space, SPFFT_NO_SCALING));
  CHECK(spfft_plan_3d_sparse_c2c_double_forward(plan, 1, space, freq_back, SPFFT_FULL_SCALING));
  /* [execute] */

  for (size_t i = 0; i < 2 * sparse_size; ++i) {
    max_error = fmax(max_error, fabs(freq[i] - freq_back[i]));
  }
  printf("%d sparse elements, max round-trip error %.3e\n", (int)num_elements, max_error);
  if (max_error > 1e-12) {
    status = EXIT_FAILURE;
  }

  /* [cleanup] */
cleanup:
  /* Destroying a NULL handle is a no-op. */
  spfft_plan_3d_sparse_c2c_double_destroy(plan);
  spfft_options_destroy(opts);
  free(freq);
  free(freq_back);
  free(space);
  return status;
  /* [cleanup] */
}
