// SPDX-License-Identifier: BSD-3-Clause

#pragma once

/**
 * @file gpu.hpp
 * @brief GPU backend information. Only installed in builds with GPU support (CUDA or HIP).
 *
 * The GPU options and plan queries are members of spfft::Options and the plan classes, which are
 * the same in every build. This header is not needed to use them. It is intentionally not included
 * by `<spfft/spfft.hpp>`: code that requires a GPU build can include it to fail to compile against
 * builds without GPU support.
 */

#include <spfft/config.h>

#ifndef SPFFT_GPU
#error "<spfft/gpu.hpp>: this SpFFT installation was built without GPU support."
#endif

namespace spfft::gpu {

/** @brief GPU backend compiled into the library. */
enum class Backend {
  CUDA = 1, /**< NVIDIA CUDA backend. */
  ROCm = 2  /**< AMD ROCm / HIP backend. */
};

/** @brief Return the GPU backend compiled into the linked SpFFT library. */
[[nodiscard]] SPFFT_EXPORT Backend backend() noexcept;

}  // namespace spfft::gpu
