// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Single-block kernels of gpu/fft_kernels.cuh compiled ahead of time for common lengths. Plans
// with only these lengths need no runtime compilation. Add a SPFFT_FFT_LENGTH(N) entry below to
// precompile another direct Stockham length. The gpu/fft_aot_*.cu sources instantiate the kernels
// of one precision and direction each, so that they compile in parallel.

// nvcc includes the CUDA runtime header implicitly; HIP compilers do not. fft_kernels.cuh itself
// stays free of runtime headers for runtime compilation.
#if defined(__HIP__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

#include <spfft/config.h>
#include <utility>
#include "spfft/gpu/fft_aot.hpp"
#include "spfft/gpu/fft_kernels.cuh"
#include "spfft/gpu/tuning/defaults.hpp"

namespace spfft::detail::gpu_fft::aot {

// Build only the backend baseline. Non-matching parameters go through RTC.
template <class C, int Axis, int N>
struct Catalog {
#ifdef SPFFT_ROCM
  static constexpr bool amd = true;
#else
  static constexpr bool amd = false;
#endif
  static constexpr auto p = defaults(Axis, N, sizeof(C), 1, N, amd);
  template <int... I>
  static auto make(std::integer_sequence<int, I...>)
      -> Config<p.threads, p.batch, p.stride, Order<p.order.radix[I]...>>;
  using type = decltype(make(std::make_integer_sequence<int, p.order.count>{}));
};

template <class C, int Axis, int N, bool Forward>
const void* specialized(int band) {
  auto fn = stockham<typename Catalog<C, Axis, N>::type, C, Axis, N, 0, Forward>;
  if constexpr (!Forward && Axis == 0 && N >= 64) {
    if (band == 1) {
      fn = stockham<typename Catalog<C, Axis, N>::type, C, Axis, N, 1, Forward>;
    }
    if (band == 2) {
      fn = stockham<typename Catalog<C, Axis, N>::type, C, Axis, N, 2, Forward>;
    }
  }
  return reinterpret_cast<const void*>(fn);
}

template <class C, int Axis, int N, bool Forward, bool IsReal, bool Multiply = false>
const void* select_kernel(int band) {
  if constexpr (IsReal && Axis == 0 && N % 2 == 0) {
    return reinterpret_cast<const void*>(
        real_x<typename Catalog<C, Axis, N / 2>::type, C, N / 2, Forward, Multiply>);
  } else if constexpr (IsReal || Multiply) {
    return reinterpret_cast<const void*>(
        stockham<typename Catalog<C, Axis, N>::type, C, Axis, N, 0, Forward, IsReal, Multiply>);
  } else {
    return specialized<C, Axis, N, Forward>(band);
  }
}

template <class C, int Axis, bool Forward, bool IsReal, bool Multiply = false>
const void* select_length(int n, int band) {
  switch (n) {
#define SPFFT_FFT_LENGTH(N) \
  case N:                   \
    return select_kernel<C, Axis, N, Forward, IsReal, Multiply>(band)
    SPFFT_FFT_LENGTH(32);
    SPFFT_FFT_LENGTH(64);
    SPFFT_FFT_LENGTH(90);
    SPFFT_FFT_LENGTH(96);
    SPFFT_FFT_LENGTH(120);
    SPFFT_FFT_LENGTH(125);
    SPFFT_FFT_LENGTH(128);
    SPFFT_FFT_LENGTH(144);
    SPFFT_FFT_LENGTH(160);
    SPFFT_FFT_LENGTH(180);
    SPFFT_FFT_LENGTH(192);
    SPFFT_FFT_LENGTH(200);
    SPFFT_FFT_LENGTH(216);
    SPFFT_FFT_LENGTH(240);
    SPFFT_FFT_LENGTH(250);
    SPFFT_FFT_LENGTH(256);
    SPFFT_FFT_LENGTH(270);
    SPFFT_FFT_LENGTH(300);
    SPFFT_FFT_LENGTH(320);
    SPFFT_FFT_LENGTH(360);
    SPFFT_FFT_LENGTH(375);
    SPFFT_FFT_LENGTH(400);
    SPFFT_FFT_LENGTH(512);
    SPFFT_FFT_LENGTH(540);
    SPFFT_FFT_LENGTH(1024);
#undef SPFFT_FFT_LENGTH
    default:
      return nullptr;
  }
}

template <class C, bool Forward>
const void* select_axis(int axis, int n, int band) {
  if (axis == 0) {
    return select_length<C, 0, Forward, false>(n, band);
  }
  if (axis == 1) {
    return select_length<C, 1, Forward, false>(n, band);
  }
  return select_length<C, 2, Forward, false>(n, band);
}

// The kernel of a pass of precision C and direction Forward (see precompiled()).
template <class C, bool Forward>
const void* select(int axis, int n, int band, bool real) {
  if (real && axis == 0) {
    return select_length<C, 0, Forward, true>(n, band);
  }
  if constexpr (!Forward) {
    if (real && axis == 2) {
      return select_length<C, 2, false, true>(n, band);
    }
  }
  return select_axis<C, Forward>(axis, n, band);
}

}  // namespace spfft::detail::gpu_fft::aot
