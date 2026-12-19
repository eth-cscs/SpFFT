// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Single-block kernels of gpu/fft_kernels.cuh compiled ahead of time for common lengths. Plans
// with only these lengths need no runtime compilation. Configure SPFFT_GPU_AOT_LENGTHS to change
// the precompiled direct Stockham lengths. The gpu/fft_aot_*.cu sources instantiate the kernels of
// one precision and direction each, so that they compile in parallel.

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

namespace spfft::detail::gpu_fft::aot {

// z kernels, and on AMD GPUs y kernels, have variants for passes with few lines.
template <int Axis>
inline constexpr int catalog_entries =
    2 * catalog_profiles(aot_backend.amd) * (1 + line_thread_options(Axis, aot_backend.amd));

// Configuration I of a pass of physical length N: in a C2C (even I) or R2C plan (odd I), of
// catalog profile I / 2 % profiles and variant I / 2 / profiles (see catalog_parameters). The
// y pass and forward z pass of an R2C plan use complex kernels, so both kinds of plan can select
// them.
template <class C, int Axis, int N, bool Forward, bool IsReal, int I>
struct Catalog {
  static constexpr int tile = IsReal && Axis == 0 && N >= 4 && N % 2 == 0 ? N / 2 : N;
  static constexpr int profiles = catalog_profiles(aot_backend.amd);
  static constexpr Parameters p = catalog_parameters(
      catalog_profile(aot_backend.amd, I / 2 % profiles), aot_backend,
      PassRequest{Axis, N, int(sizeof(C)), 0, 0, 0, IsReal || I % 2 == 1, Forward}, tile,
      I / 2 / profiles);
  template <int... J>
  static auto make(std::integer_sequence<int, J...>)
      -> Config<p.threads, p.batch, p.stride, Order<p.order.radix[J]...>>;
  using type = decltype(make(std::make_integer_sequence<int, p.order.count>{}));
};

template <class Spec, class C, int Axis, int N, bool Forward>
const void* specialized(int band) {
  auto fn = stockham<Spec, C, Axis, N, 0, Forward>;
  if constexpr (!Forward && Axis == 0 && N >= 64) {
    if (band == 1) {
      fn = stockham<Spec, C, Axis, N, 1, Forward>;
    }
    if (band == 2) {
      fn = stockham<Spec, C, Axis, N, 2, Forward>;
    }
  }
  return reinterpret_cast<const void*>(fn);
}

template <class Spec, class C, int Axis, int N, bool Forward, bool IsReal, bool Multiply>
const void* kernel(int band) {
  if constexpr (IsReal && Axis == 0 && N >= 4 && N % 2 == 0) {
    return reinterpret_cast<const void*>(real_x<Spec, C, N / 2, Forward, Multiply>);
  } else if constexpr (IsReal || Multiply) {
    return reinterpret_cast<const void*>(stockham<Spec, C, Axis, N, 0, Forward, IsReal, Multiply>);
  } else {
    return specialized<Spec, C, Axis, N, Forward>(band);
  }
}

// The kernel of the first catalog configuration equal to params, or nullptr. Equal
// configurations instantiate the same kernel.
template <class C, int Axis, int N, bool Forward, bool IsReal, bool Multiply, int I = 0>
const void* select_kernel(int band, const Parameters& params) {
  if constexpr (I == catalog_entries<Axis>) {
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

}  // namespace spfft::detail::gpu_fft::aot
