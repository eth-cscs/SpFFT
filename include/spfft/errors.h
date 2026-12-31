/* SPDX-License-Identifier: BSD-3-Clause */

#pragma once

#include <spfft/config.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Error codes returned by C API functions and by C++ GenericError::error_code(). */
#ifdef __cplusplus
enum SpfftError : int {
#else
enum SpfftError {
#endif
  /**
   * Success. No error.
   */
  SPFFT_SUCCESS = 0,
  /**
   * Generic error.
   */
  SPFFT_GENERIC_ERROR = 1,
  /**
   * Memory allocation error.
   */
  SPFFT_MEMORY_ALLOC_ERROR = 2,
  /**
   * Unknown error.
   */
  SPFFT_UNKNOWN_ERROR = 3,
  /**
   * Internal library error.
   */
  SPFFT_INTERNAL_ERROR = 4,
  /**
   * Invalid or out-of-range input parameter or handle.
   */
  SPFFT_INPUT_ERROR = 5,
  /**
   * GPU runtime error.
   */
  SPFFT_GPU_ERROR = 6,
  /**
   * GPU FFT error: the runtime compilation of the FFT kernels failed.
   */
  SPFFT_GPU_FFT_ERROR = 7,
  /**
   * MPI error.
   */
  SPFFT_MPI_ERROR = 8,
  /**
   * Requested feature is not implemented.
   */
  SPFFT_NOT_IMPLEMENTED_ERROR = 9
};

#ifndef __cplusplus
typedef enum SpfftError SpfftError;
#endif

/**
 * @brief Return a static human-readable description for an error code.
 * @param[in] err Error code.
 * @return Null-terminated static string describing @p err (always non-NULL, including for unknown
 *         error codes).
 */
SPFFT_EXPORT const char* spfft_error_string(SpfftError err);

/**
 * @brief Return the detailed error message from the last failed C API call on the calling thread.
 *
 * The message is overwritten on each failed C API call and cleared to an empty string on each
 * successful C API call on the calling thread. The returned pointer remains valid until the next
 * SpFFT C API call on the same thread.
 *
 * @return Null-terminated string (empty string if the last call succeeded or no call has failed).
 */
SPFFT_EXPORT const char* spfft_last_error_message(void);

#ifdef __cplusplus
}
#endif
