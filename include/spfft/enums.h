/* SPDX-License-Identifier: BSD-3-Clause */

#pragma once

#include <spfft/config.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Scaling applied after a transform. */
enum SpfftScalingType {
  SPFFT_NO_SCALING = 0,  /**< No scaling (default). */
  SPFFT_FULL_SCALING = 1 /**< Scale output by 1 / (dim_x * dim_y * dim_z). */
};

/**
 * @brief Sign of the exponent in the sparse-to-dense transform of a complex-to-complex plan.
 *
 * The dense-to-sparse transform uses the opposite sign.
 */
enum SpfftExponentSign {
  SPFFT_EXPONENT_NEGATIVE = -1, /**< @f$ e^{-2\pi i \ldots} @f$ */
  SPFFT_EXPONENT_POSITIVE = 1   /**< @f$ e^{+2\pi i \ldots} @f$ */
};

/** @brief Processing unit selection for plan execution. */
enum SpfftProcessingUnit {
  SPFFT_PU_AUTO = 0, /**< Let the library choose (GPU if built with GPU support and a GPU device is
                        available at runtime, otherwise host). */
  SPFFT_PU_HOST = 1, /**< Execute on the CPU. */
  SPFFT_PU_GPU = 2   /**< Execute on the GPU. */
};

/** @brief Memory space requested from an allocator. */
enum SpfftMemoryType {
  SPFFT_MEM_HOST = 0,   /**< Regular pageable host memory. */
  SPFFT_MEM_PINNED = 1, /**< Page-locked (pinned) host memory for fast GPU transfers. */
  SPFFT_MEM_GPU = 2     /**< GPU device memory. */
};

#ifndef __cplusplus
typedef enum SpfftScalingType SpfftScalingType;
typedef enum SpfftExponentSign SpfftExponentSign;
typedef enum SpfftProcessingUnit SpfftProcessingUnit;
typedef enum SpfftMemoryType SpfftMemoryType;
#endif

#ifdef __cplusplus
}
#endif
