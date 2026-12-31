// SPDX-License-Identifier: BSD-3-Clause

// Per-target Google Highway implementation of the host SIMD FFT kernels.
// Included inside a translation unit after hwy_dispatch.hpp (re-included once per target when
// SPFFT_MULTI_ARCH is enabled; intentionally has no include guard).

// clang-format off
#include "spfft/host/simd_vector-inl.hpp"
#include "spfft/host/simd_butterflies-inl.hpp"
#include "spfft/host/simd_stockham-inl.hpp"
#include "spfft/host/simd_bluestein-inl.hpp"
#include "spfft/host/simd_execution-inl.hpp"
#include "spfft/host/simd_strips-inl.hpp"
#include "spfft/host/simd_y-inl.hpp"
#include "spfft/host/simd_x-inl.hpp"
#include "spfft/host/simd_z-inl.hpp"
// clang-format on
