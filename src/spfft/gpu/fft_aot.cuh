// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Single-block kernels of gpu/fft_kernels.cuh compiled ahead of time for common lengths. Plans
// with only these lengths need no runtime compilation. Configure SPFFT_GPU_AOT_LENGTHS to change
// the precompiled direct Stockham lengths. The gpu/fft_aot_*.cu sources instantiate the kernels of
// one precision and direction each, so that they compile in parallel, and CMake compiles each
// active architecture profile into its own namespace and kernel tag for only the architectures
// that select that profile.

// nvcc includes the CUDA runtime header implicitly; HIP compilers do not. fft_kernels.cuh itself
// stays free of runtime headers for runtime compilation.
#if defined(__HIP__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

#include <spfft/config.h>
#include <cstddef>
#include <iterator>
#include <utility>
#include "spfft/gpu/fft_aot.hpp"
#include "spfft/gpu/fft_kernels.cuh"
#include "spfft/gpu/tuning/profiles.hpp"

#ifndef SPFFT_AOT_PROFILE_INDEX
#define SPFFT_AOT_PROFILE_INDEX -1
#endif

#ifndef SPFFT_AOT_NS
#define SPFFT_AOT_NS aot_all
#endif

namespace spfft::detail::gpu_fft::SPFFT_AOT_NS::detail {

#if SPFFT_GPU_AOT_VENDOR_PROFILE_COUNT > 0
static_assert(SPFFT_GPU_AOT_VENDOR_PROFILE_COUNT == catalog_profiles(aot_backend.amd),
              "CMake GPU profile count does not match profiles.hpp");
#endif

#if SPFFT_AOT_PROFILE_INDEX >= 0
static_assert(SPFFT_AOT_PROFILE_INDEX < catalog_profiles(aot_backend.amd),
              "SPFFT_AOT_PROFILE_INDEX out of range");
inline constexpr int aot_profile_count = 1;
inline constexpr int aot_kernel_tag = SPFFT_AOT_PROFILE_INDEX;
constexpr int aot_profile_id(int) { return SPFFT_AOT_PROFILE_INDEX; }
#else
inline constexpr int aot_profile_count = catalog_profiles(aot_backend.amd);
inline constexpr int aot_kernel_tag = 0;
constexpr int aot_profile_id(int index) { return index; }
#endif

// Only complex y and forward z kernels serve both C2C and R2C plans. x kernels and backward z
// kernels have separate C2C (IsReal = false) and R2C (IsReal = true) instantiations.
template <int Axis, bool Forward, bool IsReal>
inline constexpr bool shared_with_r2c = !IsReal && (Axis == 1 || (Axis == 2 && Forward));

template <int Axis, bool Forward, bool IsReal>
inline constexpr int catalog_plan_kinds = shared_with_r2c<Axis, Forward, IsReal> ? 2 : 1;

// z kernels, and on AMD GPUs y kernels, have variants for passes with few lines.
template <int Axis, bool Forward, bool IsReal>
inline constexpr int catalog_entries =
    catalog_plan_kinds<Axis, Forward, IsReal> * aot_profile_count *
    (1 + line_thread_options(Axis, aot_backend.amd));

// Configuration I of a pass of physical length N: over the applicable plan kinds (C2C / R2C),
// active profile(s), and few-line thread variants (see catalog_parameters).
template <class C, int Axis, int N, bool Forward, bool IsReal, int I>
struct Catalog {
  static constexpr int tile = IsReal && Axis == 0 && N >= 4 && N % 2 == 0 ? N / 2 : N;
  static constexpr int kinds = catalog_plan_kinds<Axis, Forward, IsReal>;
  static constexpr bool req_real = IsReal || (shared_with_r2c<Axis, Forward, IsReal> && I % 2 == 1);
  static constexpr int profile = aot_profile_id(I / kinds % aot_profile_count);
  static constexpr int variant = I / kinds / aot_profile_count;
  static constexpr Parameters p = catalog_parameters(
      catalog_profile(aot_backend.amd, profile), aot_backend,
      PassRequest{Axis, N, int(sizeof(C)), 0, 0, 0, req_real, Forward}, tile, variant);
  template <int... J>
  static auto make(std::integer_sequence<int, J...>)
      -> Config<p.threads, p.batch, p.stride, Order<p.order.radix[J]...>>;
  using type = decltype(make(std::make_integer_sequence<int, p.order.count>{}));
};

template <class Spec, class C, int Axis, int N, bool Forward>
const void* specialized(int band) {
  auto fn = stockham<Spec, C, Axis, N, 0, Forward, false, false, aot_kernel_tag>;
  if constexpr (!Forward && Axis == 0 && N >= 64) {
    if (band == 1) {
      fn = stockham<Spec, C, Axis, N, 1, Forward, false, false, aot_kernel_tag>;
    }
    if (band == 2) {
      fn = stockham<Spec, C, Axis, N, 2, Forward, false, false, aot_kernel_tag>;
    }
  }
  return reinterpret_cast<const void*>(fn);
}

template <class Spec, class C, int Axis, int N, bool Forward, bool IsReal, bool Multiply>
const void* kernel(int band) {
  if constexpr (IsReal && Axis == 0 && N >= 4 && N % 2 == 0) {
    return reinterpret_cast<const void*>(real_x<Spec, C, N / 2, Forward, Multiply, aot_kernel_tag>);
  } else if constexpr (IsReal || Multiply) {
    return reinterpret_cast<const void*>(
        stockham<Spec, C, Axis, N, 0, Forward, IsReal, Multiply, aot_kernel_tag>);
  } else {
    return specialized<Spec, C, Axis, N, Forward>(band);
  }
}

// The kernel of the first catalog configuration equal to params, or nullptr. Equal
// configurations instantiate the same kernel.
template <class C, int Axis, int N, bool Forward, bool IsReal, bool Multiply, int I = 0>
const void* select_kernel(int band, const Parameters& params) {
  if constexpr (I == catalog_entries<Axis, Forward, IsReal>) {
    return nullptr;
  } else {
    using Entry = Catalog<C, Axis, N, Forward, IsReal, I>;
    if (Entry::p == params) {
      return kernel<typename Entry::type, C, Axis, N, Forward, IsReal, Multiply>(band);
    }
    return select_kernel<C, Axis, N, Forward, IsReal, Multiply, I + 1>(band, params);
  }
}

template <class C, int Axis, bool Forward, bool IsReal, bool Multiply, std::size_t... L>
const void* select_length(int n, int band, const Parameters& params, std::index_sequence<L...>) {
  if constexpr (sizeof...(L) == 0) {
    (void)n;
    (void)band;
    (void)params;
    return nullptr;
  } else {
    const void* fn = nullptr;
    ((n == aot_lengths[L] &&
      (fn = select_kernel<C, Axis, aot_lengths[L], Forward, IsReal, Multiply>(band, params),
       true)) ||
     ...);
    return fn;
  }
}

template <class C, int Axis, bool Forward, bool IsReal, bool Multiply = false>
const void* select_length(int n, int band, const Parameters& params) {
  return select_length<C, Axis, Forward, IsReal, Multiply>(
      n, band, params, std::make_index_sequence<std::size(aot_lengths)>{});
}

template <class C, bool Forward>
const void* select_axis(int axis, int n, int band, const Parameters& params) {
  if (axis == 0) {
    return select_length<C, 0, Forward, false>(n, band, params);
  }
  if (axis == 1) {
    return select_length<C, 1, Forward, false>(n, band, params);
  }
  return select_length<C, 2, Forward, false>(n, band, params);
}

// The kernel of a pass of precision C and direction Forward (see precompiled()).
template <class C, bool Forward>
const void* select(int axis, int n, int band, bool real, const Parameters& params) {
  if (real && axis == 0) {
    return select_length<C, 0, Forward, true>(n, band, params);
  }
  if constexpr (!Forward) {
    if (real && axis == 2) {
      return select_length<C, 2, false, true>(n, band, params);
    }
  }
  return select_axis<C, Forward>(axis, n, band, params);
}

}  // namespace spfft::detail::gpu_fft::SPFFT_AOT_NS::detail
