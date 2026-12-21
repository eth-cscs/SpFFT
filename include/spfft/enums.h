/* SPDX-License-Identifier: BSD-3-Clause */

#pragma once

#include <spfft/config.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Scaling applied after a transform. */
#ifdef __cplusplus
enum SpfftScalingType : int {
#else
enum SpfftScalingType {
#endif
  SPFFT_NO_SCALING = 0,  /**< No scaling (default). */
  SPFFT_FULL_SCALING = 1 /**< Scale output by 1 / (dim_x * dim_y * dim_z). */
};

/** @brief Processing unit selection for plan execution. */
#ifdef __cplusplus
enum SpfftProcessingUnit : int {
#else
enum SpfftProcessingUnit {
#endif
  SPFFT_PU_AUTO = 0, /**< Let the library choose (GPU if built with GPU support and a GPU device is
                        available at runtime, otherwise host). */
  SPFFT_PU_HOST = 1, /**< Execute on the CPU. */
  SPFFT_PU_GPU = 2   /**< Execute on the GPU. */
};

/** @brief Memory space requested from an allocator. */
#ifdef __cplusplus
enum SpfftMemoryType : int {
#else
enum SpfftMemoryType {
#endif
  SPFFT_MEM_HOST = 0,   /**< Regular pageable host memory. */
  SPFFT_MEM_PINNED = 1, /**< Page-locked (pinned) host memory for fast GPU transfers. */
  SPFFT_MEM_GPU = 2     /**< GPU device memory. */
};

#ifndef __cplusplus
typedef enum SpfftScalingType SpfftScalingType;
typedef enum SpfftProcessingUnit SpfftProcessingUnit;
typedef enum SpfftMemoryType SpfftMemoryType;
#endif

#ifdef __cplusplus
}
#endif
