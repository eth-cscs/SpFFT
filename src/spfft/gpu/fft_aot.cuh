// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Single-block kernels of gpu/fft_kernels.cuh compiled ahead of time for common lengths. Plans
// with only these lengths need no runtime compilation. Configure SPFFT_GPU_AOT_MIN_LENGTH,
// SPFFT_GPU_AOT_MAX_LENGTH and SPFFT_GPU_AOT_PRIMES to change the precompiled direct Stockham
// lengths. The gpu/fft_aot_*.cu sources instantiate the kernels of one precision and direction
// each so they compile in parallel, and CMake compiles each active profile into its own object
// library and namespace for only the architectures that select it.

// nvcc includes the CUDA runtime header implicitly; HIP compilers do not. fft_kernels.cuh itself
// stays free of runtime headers for runtime compilation.
#if defined(__HIP__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

#include <spfft/config.h>
#include <algorithm>
#include <cstddef>
#include <iterator>
#include <utility>

#include "spfft/gpu/fft_aot.hpp"
#include "spfft/gpu/fft_kernels.cuh"
#include "spfft/gpu/tuning/baseline.hpp"

#include "fft_aot_profile_config.hpp"

#ifndef SPFFT_AOT_NS
#define SPFFT_AOT_NS aot_all
#endif

#ifndef SPFFT_AOT_PROFILE_ID_STR
#define SPFFT_AOT_PROFILE_ID_STR ""
#endif

#ifndef SPFFT_AOT_NATIVE_TARGETS_STR
#define SPFFT_AOT_NATIVE_TARGETS_STR ""
#endif

#if defined(SPFFT_AOT_ALL_PROFILES)
#include "spfft/gpu/fft_aot_vendor_profiles.hpp"
#endif

namespace spfft::detail::gpu_fft::SPFFT_AOT_NS {

[[nodiscard]] const void* precompiled_fp32_backward(const DirectKernelKey& key);
[[nodiscard]] const void* precompiled_fp32_forward(const DirectKernelKey& key);
[[nodiscard]] const void* precompiled_fp64_backward(const DirectKernelKey& key);
[[nodiscard]] const void* precompiled_fp64_forward(const DirectKernelKey& key);
[[nodiscard]] const void* precompiled_multiply_x(const DirectKernelKey& key);
[[nodiscard]] const AotCatalog& catalog() noexcept;

namespace detail {

#if defined(SPFFT_AOT_ALL_PROFILES)
inline constexpr const auto& kTargetProfiles = kVendorAotProfiles;
#else
inline constexpr const Profile* const kTargetProfiles[] = {&profiles::SPFFT_AOT_PROFILE_SYMBOL};
#endif

// Namespace-scoped Spec subtype gives each profile's AOT object library a distinct mangled kernel
// symbol without leaking AOT tags into fft_kernels.cuh.
template <int Threads, int Batch, int Stride, class Inner, class Outer = Order<>>
struct ProfileSpec : Config<Threads, Batch, Stride, Inner, Outer> {};

// Only complex y and forward z kernels serve both C2C and R2C plans. x kernels and backward z
// kernels have separate C2C (IsReal = false) and R2C (IsReal = true) instantiations.
template <int Axis, bool Forward, bool IsReal>
inline constexpr bool shared_with_r2c = !IsReal && (Axis == 1 || (Axis == 2 && Forward));

inline constexpr int kMaxCatalogConfigs =
    static_cast<int>(2 * std::size(kTargetProfiles) * (1 + max_few_line_options));

struct ConfigList {
  Parameters items[kMaxCatalogConfigs]{};
  int count = 0;

  constexpr void add_unique(const Parameters& p) {
    for (int i = 0; i < count; ++i) {
      if (items[i] == p) return;
    }
    items[count++] = p;
  }
};

// Deduplicated catalog configurations for one (C, Axis, N, Forward, IsReal) across all target
// profiles, applicable plan kinds (C2C / R2C), and few-line thread variants.
template <class C, int Axis, int N, bool Forward, bool IsReal>
constexpr ConfigList unique_catalog_configs() {
  ConfigList out{};
  constexpr int tile = IsReal && Axis == 0 && N >= 4 && N % 2 == 0 ? N / 2 : N;
  constexpr int kinds = shared_with_r2c<Axis, Forward, IsReal> ? 2 : 1;
  for (const Profile* prof : kTargetProfiles) {
    const int variants = 1 + line_thread_options(prof->policy, Axis);
    for (int k = 0; k < kinds; ++k) {
      const bool req_real = IsReal || k == 1;
      const PassRequest req{Axis, N, int(sizeof(C)), 0, 0, 0, req_real, Forward};
      for (int v = 0; v < variants; ++v) {
        out.add_unique(resolve_direct_parameters(*prof, req, tile, v));
      }
    }
  }
  return out;
}

template <class C, int Axis, int N, bool Forward, bool IsReal>
struct CatalogTable {
  static constexpr ConfigList list = unique_catalog_configs<C, Axis, N, Forward, IsReal>();

  template <int I, int... J>
  static auto make(std::integer_sequence<int, J...>)
      -> ProfileSpec<list.items[I].threads, list.items[I].batch, list.items[I].stride,
                     Order<list.items[I].order.radix[J]...>>;

  template <int I>
  using spec_t = decltype(make<I>(std::make_integer_sequence<int, list.items[I].order.count>{}));
};

template <class Spec, class C, int Axis, int N, bool Forward>
const void* specialized(int band) {
  if (band == 0) {
    return reinterpret_cast<const void*>(stockham<Spec, C, Axis, N, 0, Forward, false, false>);
  }
  if constexpr (!Forward && Axis == 0 && N >= 64) {
    if (band == 1) {
      return reinterpret_cast<const void*>(stockham<Spec, C, Axis, N, 1, Forward, false, false>);
    }
    if (band == 2) {
      return reinterpret_cast<const void*>(stockham<Spec, C, Axis, N, 2, Forward, false, false>);
    }
  }
  return nullptr;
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

template <class C, int Axis, int N, bool Forward, bool IsReal, bool Multiply, std::size_t... I>
const void* select_kernel_impl(int band, const Parameters& params, std::index_sequence<I...>) {
  using Table = CatalogTable<C, Axis, N, Forward, IsReal>;
  const void* fn = nullptr;
  // The cast avoids an unused value warning if there is only one configuration.
  static_cast<void>((
      (Table::list.items[I] == params &&
       (fn = kernel<typename Table::template spec_t<int(I)>, C, Axis, N, Forward, IsReal, Multiply>(
            band),
        true)) ||
      ...));
  return fn;
}

template <class C, int Axis, int N, bool Forward, bool IsReal, bool Multiply>
const void* select_kernel(int band, const Parameters& params) {
  using Table = CatalogTable<C, Axis, N, Forward, IsReal>;
  return select_kernel_impl<C, Axis, N, Forward, IsReal, Multiply>(
      band, params, std::make_index_sequence<static_cast<std::size_t>(Table::list.count)>{});
}

template <class C, int Axis, bool Forward, bool IsReal, bool Multiply, std::size_t... L>
const void* select_length(int n, int band, const Parameters& params, std::index_sequence<L...>) {
  if constexpr (sizeof...(L) == 0) {
    (void)n;
    (void)band;
    (void)params;
    return nullptr;
  } else {
    // An array instead of a fold expression, whose operand count is limited (256 in older clang).
    using Select = const void* (*)(int, const Parameters&);
    static constexpr Select kSelect[] = {
        &select_kernel<C, Axis, aot_lengths[L], Forward, IsReal, Multiply>...};
    const auto it = std::lower_bound(std::begin(aot_lengths), std::end(aot_lengths), n);
    if (it == std::end(aot_lengths) || *it != n) return nullptr;
    return kSelect[it - std::begin(aot_lengths)](band, params);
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

// Select the precompiled kernel for precision C and direction Forward.
template <class C, bool Forward>
const void* select(const DirectKernelKey& key) {
  if (key.real && key.axis == 0) {
    return select_length<C, 0, Forward, true>(key.n, key.band, key.params);
  }
  if constexpr (!Forward) {
    if (key.real && key.axis == 2) {
      return select_length<C, 2, false, true>(key.n, key.band, key.params);
    }
  }
  return select_axis<C, Forward>(key.axis, key.n, key.band, key.params);
}

}  // namespace detail
}  // namespace spfft::detail::gpu_fft::SPFFT_AOT_NS
