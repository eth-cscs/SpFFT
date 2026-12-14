// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/types.hpp>

#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
#include <immintrin.h>
#define SPFFT_HOST_SIMD_FFT 1
#else
#define SPFFT_HOST_SIMD_FFT 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SPFFT_FORCE_INLINE __attribute__((always_inline)) inline
#define SPFFT_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define SPFFT_FORCE_INLINE __forceinline
#define SPFFT_NOINLINE __declspec(noinline)
#else
#define SPFFT_FORCE_INLINE inline
#define SPFFT_NOINLINE
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <type_traits>
#include <utility>
#include <vector>

namespace spfft::detail {

#if SPFFT_HOST_SIMD_FFT

// Vector of interleaved complex numbers: kLanes complex<T> values packed in one SIMD register.
// AVX-512: 4 complex<double> or 8 complex<float> (64 bytes = 1 cache line).
// AVX2+FMA: 2 complex<double> or 4 complex<float> (32 bytes).
template <SupportedFloat T>
struct ComplexVec;

#if defined(__AVX512F__)

template <>
struct ComplexVec<double> {
  using Scalar = double;
  using Complex = std::complex<double>;
  static constexpr int kLanes = 4;
  static constexpr bool kAvx512 = true;

  __m512d v;

  ComplexVec() = default;
  ComplexVec(__m512d x) noexcept : v(x) {}

  static ComplexVec zero() noexcept { return _mm512_setzero_pd(); }
  static ComplexVec set1(double x) noexcept { return _mm512_set1_pd(x); }
  // (-x, +x, -x, +x, -x, +x, -x, +x)
  static ComplexVec set_alt(double x) noexcept { return _mm512_set_pd(x, -x, x, -x, x, -x, x, -x); }
  static ComplexVec set_conj_mask() noexcept {
    return _mm512_set_pd(-0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0);
  }
  static ComplexVec load(const Complex* p) noexcept {
    return _mm512_load_pd(reinterpret_cast<const double*>(p));
  }
  static ComplexVec loadu(const Complex* p) noexcept {
    return _mm512_loadu_pd(reinterpret_cast<const double*>(p));
  }
  static ComplexVec loadu_scalars(const double* p) noexcept { return _mm512_loadu_pd(p); }
  static ComplexVec loadu_masked(const Complex* p, int count) noexcept {
    const auto mask = static_cast<__mmask8>((1u << (2 * count)) - 1u);
    return _mm512_maskz_loadu_pd(mask, reinterpret_cast<const double*>(p));
  }
  void store(Complex* p) const noexcept { _mm512_store_pd(reinterpret_cast<double*>(p), v); }
  void storeu(Complex* p) const noexcept { _mm512_storeu_pd(reinterpret_cast<double*>(p), v); }
  void storeu_scalars(double* p) const noexcept { _mm512_storeu_pd(p, v); }
  void storeu_masked(Complex* p, int count) const noexcept {
    const auto mask = static_cast<__mmask8>((1u << (2 * count)) - 1u);
    _mm512_mask_storeu_pd(reinterpret_cast<double*>(p), mask, v);
  }
  void stream(Complex* p) const noexcept { _mm512_stream_pd(reinterpret_cast<double*>(p), v); }
  void stream_scalars(double* p) const noexcept { _mm512_stream_pd(p, v); }

  ComplexVec swap_ri() const noexcept { return _mm512_permute_pd(v, 0x55); }
  ComplexVec conj() const noexcept {
    return _mm512_castsi512_pd(
        _mm512_xor_si512(_mm512_castpd_si512(v), _mm512_castpd_si512(set_conj_mask().v)));
  }

  friend ComplexVec operator+(ComplexVec a, ComplexVec b) noexcept {
    return _mm512_add_pd(a.v, b.v);
  }
  friend ComplexVec operator-(ComplexVec a, ComplexVec b) noexcept {
    return _mm512_sub_pd(a.v, b.v);
  }
  friend ComplexVec operator*(ComplexVec a, ComplexVec b) noexcept {
    return _mm512_mul_pd(a.v, b.v);
  }
  static ComplexVec fmadd(ComplexVec a, ComplexVec b, ComplexVec c) noexcept {
    return _mm512_fmadd_pd(a.v, b.v, c.v);
  }
  static ComplexVec fmsub(ComplexVec a, ComplexVec b, ComplexVec c) noexcept {
    return _mm512_fmsub_pd(a.v, b.v, c.v);
  }
  static ComplexVec fnmadd(ComplexVec a, ComplexVec b, ComplexVec c) noexcept {
    return _mm512_fnmadd_pd(a.v, b.v, c.v);
  }
  static ComplexVec fmaddsub(ComplexVec a, ComplexVec b, ComplexVec c) noexcept {
    return _mm512_fmaddsub_pd(a.v, b.v, c.v);
  }
  static ComplexVec cmul(ComplexVec x, double wr, double wi) noexcept {
    return fmaddsub(x, set1(wr), x.swap_ri() * set1(wi));
  }
  // Complex multiply by (+i) when Sign > 0 or (-i) when Sign < 0.
  template <int Sign>
  ComplexVec mul_i() const noexcept {
    return swap_ri() * set_alt(static_cast<double>(Sign));
  }

  // 4x4 in-register transpose of 4 rows of 4 complex<double> (128-bit elements).
  static void transpose(ComplexVec r[4]) noexcept {
    const __m512d t0 = _mm512_shuffle_f64x2(r[0].v, r[1].v, 0x44);
    const __m512d t1 = _mm512_shuffle_f64x2(r[0].v, r[1].v, 0xEE);
    const __m512d t2 = _mm512_shuffle_f64x2(r[2].v, r[3].v, 0x44);
    const __m512d t3 = _mm512_shuffle_f64x2(r[2].v, r[3].v, 0xEE);
    r[0] = _mm512_shuffle_f64x2(t0, t2, 0x88);
    r[1] = _mm512_shuffle_f64x2(t0, t2, 0xDD);
    r[2] = _mm512_shuffle_f64x2(t1, t3, 0x88);
    r[3] = _mm512_shuffle_f64x2(t1, t3, 0xDD);
  }

  // Load kLanes rows of kLanes real doubles, transpose, and duplicate each scalar to (m, m) pairs.
  static void load_real_dup(const double* base, std::size_t row_stride,
                            ComplexVec out[4]) noexcept {
    const __m256d a0 = _mm256_loadu_pd(base);
    const __m256d a1 = _mm256_loadu_pd(base + row_stride);
    const __m256d a2 = _mm256_loadu_pd(base + 2 * row_stride);
    const __m256d a3 = _mm256_loadu_pd(base + 3 * row_stride);
    const __m256d t0 = _mm256_unpacklo_pd(a0, a1);
    const __m256d t1 = _mm256_unpackhi_pd(a0, a1);
    const __m256d t2 = _mm256_unpacklo_pd(a2, a3);
    const __m256d t3 = _mm256_unpackhi_pd(a2, a3);
    const __m256d c0 = _mm256_permute2f128_pd(t0, t2, 0x20);
    const __m256d c1 = _mm256_permute2f128_pd(t1, t3, 0x20);
    const __m256d c2 = _mm256_permute2f128_pd(t0, t2, 0x31);
    const __m256d c3 = _mm256_permute2f128_pd(t1, t3, 0x31);
    const __m512i dup = _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3);
    out[0] = _mm512_permutexvar_pd(dup, _mm512_castpd256_pd512(c0));
    out[1] = _mm512_permutexvar_pd(dup, _mm512_castpd256_pd512(c1));
    out[2] = _mm512_permutexvar_pd(dup, _mm512_castpd256_pd512(c2));
    out[3] = _mm512_permutexvar_pd(dup, _mm512_castpd256_pd512(c3));
  }
};

template <>
struct ComplexVec<float> {
  using Scalar = float;
  using Complex = std::complex<float>;
  static constexpr int kLanes = 8;
  static constexpr bool kAvx512 = true;

  __m512 v;

  ComplexVec() = default;
  ComplexVec(__m512 x) noexcept : v(x) {}

  static ComplexVec zero() noexcept { return _mm512_setzero_ps(); }
  static ComplexVec set1(float x) noexcept { return _mm512_set1_ps(x); }
  static ComplexVec set_alt(float x) noexcept {
    return _mm512_set_ps(x, -x, x, -x, x, -x, x, -x, x, -x, x, -x, x, -x, x, -x);
  }
  static ComplexVec set_conj_mask() noexcept {
    return _mm512_set_ps(-0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f,
                         0.0f, -0.0f, 0.0f, -0.0f, 0.0f);
  }
  static ComplexVec load(const Complex* p) noexcept {
    return _mm512_load_ps(reinterpret_cast<const float*>(p));
  }
  static ComplexVec loadu(const Complex* p) noexcept {
    return _mm512_loadu_ps(reinterpret_cast<const float*>(p));
  }
  static ComplexVec loadu_scalars(const float* p) noexcept { return _mm512_loadu_ps(p); }
  static ComplexVec loadu_masked(const Complex* p, int count) noexcept {
    const auto mask = static_cast<__mmask16>((1u << (2 * count)) - 1u);
    return _mm512_maskz_loadu_ps(mask, reinterpret_cast<const float*>(p));
  }
  void store(Complex* p) const noexcept { _mm512_store_ps(reinterpret_cast<float*>(p), v); }
  void storeu(Complex* p) const noexcept { _mm512_storeu_ps(reinterpret_cast<float*>(p), v); }
  void storeu_scalars(float* p) const noexcept { _mm512_storeu_ps(p, v); }
  void storeu_masked(Complex* p, int count) const noexcept {
    const auto mask = static_cast<__mmask16>((1u << (2 * count)) - 1u);
    _mm512_mask_storeu_ps(reinterpret_cast<float*>(p), mask, v);
  }
  void stream(Complex* p) const noexcept { _mm512_stream_ps(reinterpret_cast<float*>(p), v); }
  void stream_scalars(float* p) const noexcept { _mm512_stream_ps(p, v); }

  ComplexVec swap_ri() const noexcept { return _mm512_permute_ps(v, 0xB1); }
  ComplexVec conj() const noexcept {
    return _mm512_castsi512_ps(
        _mm512_xor_si512(_mm512_castps_si512(v), _mm512_castps_si512(set_conj_mask().v)));
  }

  friend ComplexVec operator+(ComplexVec a, ComplexVec b) noexcept {
    return _mm512_add_ps(a.v, b.v);
  }
  friend ComplexVec operator-(ComplexVec a, ComplexVec b) noexcept {
    return _mm512_sub_ps(a.v, b.v);
  }
  friend ComplexVec operator*(ComplexVec a, ComplexVec b) noexcept {
    return _mm512_mul_ps(a.v, b.v);
  }
  static ComplexVec fmadd(ComplexVec a, ComplexVec b, ComplexVec c) noexcept {
    return _mm512_fmadd_ps(a.v, b.v, c.v);
  }
  static ComplexVec fmsub(ComplexVec a, ComplexVec b, ComplexVec c) noexcept {
    return _mm512_fmsub_ps(a.v, b.v, c.v);
  }
  static ComplexVec fnmadd(ComplexVec a, ComplexVec b, ComplexVec c) noexcept {
    return _mm512_fnmadd_ps(a.v, b.v, c.v);
  }
  static ComplexVec fmaddsub(ComplexVec a, ComplexVec b, ComplexVec c) noexcept {
    return _mm512_fmaddsub_ps(a.v, b.v, c.v);
  }
  static ComplexVec cmul(ComplexVec x, float wr, float wi) noexcept {
    return fmaddsub(x, set1(wr), x.swap_ri() * set1(wi));
  }
  template <int Sign>
  ComplexVec mul_i() const noexcept {
    return swap_ri() * set_alt(static_cast<float>(Sign));
  }

  // 8x8 in-register transpose of 8 rows of 8 complex<float> (64-bit elements viewed as double).
  static void transpose(ComplexVec r[8]) noexcept {
    const __m512d d0 = _mm512_castps_pd(r[0].v);
    const __m512d d1 = _mm512_castps_pd(r[1].v);
    const __m512d d2 = _mm512_castps_pd(r[2].v);
    const __m512d d3 = _mm512_castps_pd(r[3].v);
    const __m512d d4 = _mm512_castps_pd(r[4].v);
    const __m512d d5 = _mm512_castps_pd(r[5].v);
    const __m512d d6 = _mm512_castps_pd(r[6].v);
    const __m512d d7 = _mm512_castps_pd(r[7].v);

    const __m512d t0 = _mm512_unpacklo_pd(d0, d1);
    const __m512d t1 = _mm512_unpackhi_pd(d0, d1);
    const __m512d t2 = _mm512_unpacklo_pd(d2, d3);
    const __m512d t3 = _mm512_unpackhi_pd(d2, d3);
    const __m512d t4 = _mm512_unpacklo_pd(d4, d5);
    const __m512d t5 = _mm512_unpackhi_pd(d4, d5);
    const __m512d t6 = _mm512_unpacklo_pd(d6, d7);
    const __m512d t7 = _mm512_unpackhi_pd(d6, d7);

    const __m512d u0 = _mm512_shuffle_f64x2(t0, t2, 0x44);
    const __m512d u1 = _mm512_shuffle_f64x2(t0, t2, 0xEE);
    const __m512d u2 = _mm512_shuffle_f64x2(t1, t3, 0x44);
    const __m512d u3 = _mm512_shuffle_f64x2(t1, t3, 0xEE);
    const __m512d u4 = _mm512_shuffle_f64x2(t4, t6, 0x44);
    const __m512d u5 = _mm512_shuffle_f64x2(t4, t6, 0xEE);
    const __m512d u6 = _mm512_shuffle_f64x2(t5, t7, 0x44);
    const __m512d u7 = _mm512_shuffle_f64x2(t5, t7, 0xEE);

    r[0] = _mm512_castpd_ps(_mm512_shuffle_f64x2(u0, u4, 0x88));
    r[2] = _mm512_castpd_ps(_mm512_shuffle_f64x2(u0, u4, 0xDD));
    r[4] = _mm512_castpd_ps(_mm512_shuffle_f64x2(u1, u5, 0x88));
    r[6] = _mm512_castpd_ps(_mm512_shuffle_f64x2(u1, u5, 0xDD));
    r[1] = _mm512_castpd_ps(_mm512_shuffle_f64x2(u2, u6, 0x88));
    r[3] = _mm512_castpd_ps(_mm512_shuffle_f64x2(u2, u6, 0xDD));
    r[5] = _mm512_castpd_ps(_mm512_shuffle_f64x2(u3, u7, 0x88));
    r[7] = _mm512_castpd_ps(_mm512_shuffle_f64x2(u3, u7, 0xDD));
  }

  static void load_real_dup(const float* base, std::size_t row_stride, ComplexVec out[8]) noexcept {
    __m256 a[8];
    for (int i = 0; i < 8; ++i)
      a[i] = _mm256_loadu_ps(base + static_cast<std::size_t>(i) * row_stride);
    const __m256 t0 = _mm256_unpacklo_ps(a[0], a[1]);
    const __m256 t1 = _mm256_unpackhi_ps(a[0], a[1]);
    const __m256 t2 = _mm256_unpacklo_ps(a[2], a[3]);
    const __m256 t3 = _mm256_unpackhi_ps(a[2], a[3]);
    const __m256 t4 = _mm256_unpacklo_ps(a[4], a[5]);
    const __m256 t5 = _mm256_unpackhi_ps(a[4], a[5]);
    const __m256 t6 = _mm256_unpacklo_ps(a[6], a[7]);
    const __m256 t7 = _mm256_unpackhi_ps(a[6], a[7]);
    const __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44);
    const __m256 s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    const __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44);
    const __m256 s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    const __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44);
    const __m256 s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    const __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44);
    const __m256 s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
    const __m256 c[8] = {
        _mm256_permute2f128_ps(s0, s4, 0x20), _mm256_permute2f128_ps(s1, s5, 0x20),
        _mm256_permute2f128_ps(s2, s6, 0x20), _mm256_permute2f128_ps(s3, s7, 0x20),
        _mm256_permute2f128_ps(s0, s4, 0x31), _mm256_permute2f128_ps(s1, s5, 0x31),
        _mm256_permute2f128_ps(s2, s6, 0x31), _mm256_permute2f128_ps(s3, s7, 0x31),
    };
    const __m512i dup = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    for (int i = 0; i < 8; ++i) {
      out[i] = _mm512_permutexvar_ps(dup, _mm512_castps256_ps512(c[i]));
    }
  }
};

#else  // AVX2 + FMA

template <>
struct ComplexVec<double> {
  using Scalar = double;
  using Complex = std::complex<double>;
  static constexpr int kLanes = 2;
  static constexpr bool kAvx512 = false;

  __m256d v;

  ComplexVec() = default;
  ComplexVec(__m256d x) noexcept : v(x) {}

  static ComplexVec zero() noexcept { return _mm256_setzero_pd(); }
  static ComplexVec set1(double x) noexcept { return _mm256_set1_pd(x); }
  static ComplexVec set_alt(double x) noexcept { return _mm256_set_pd(x, -x, x, -x); }
  static ComplexVec set_conj_mask() noexcept { return _mm256_set_pd(-0.0, 0.0, -0.0, 0.0); }
  static ComplexVec load(const Complex* p) noexcept {
    return _mm256_load_pd(reinterpret_cast<const double*>(p));
  }
  static ComplexVec loadu(const Complex* p) noexcept {
    return _mm256_loadu_pd(reinterpret_cast<const double*>(p));
  }
  static ComplexVec loadu_scalars(const double* p) noexcept { return _mm256_loadu_pd(p); }
  static ComplexVec loadu_masked(const Complex* p, int count) noexcept {
    alignas(32) Complex tmp[2] = {};
    for (int i = 0; i < count; ++i) tmp[i] = p[i];
    return load(tmp);
  }
  void store(Complex* p) const noexcept { _mm256_store_pd(reinterpret_cast<double*>(p), v); }
  void storeu(Complex* p) const noexcept { _mm256_storeu_pd(reinterpret_cast<double*>(p), v); }
  void storeu_scalars(double* p) const noexcept { _mm256_storeu_pd(p, v); }
  void storeu_masked(Complex* p, int count) const noexcept {
    alignas(32) Complex tmp[2];
    store(tmp);
    for (int i = 0; i < count; ++i) p[i] = tmp[i];
  }
  void stream(Complex* p) const noexcept { _mm256_stream_pd(reinterpret_cast<double*>(p), v); }
  void stream_scalars(double* p) const noexcept { _mm256_stream_pd(p, v); }

  ComplexVec swap_ri() const noexcept { return _mm256_permute_pd(v, 0x5); }
  ComplexVec conj() const noexcept { return _mm256_xor_pd(v, set_conj_mask().v); }

  friend ComplexVec operator+(ComplexVec a, ComplexVec b) noexcept {
    return _mm256_add_pd(a.v, b.v);
  }
  friend ComplexVec operator-(ComplexVec a, ComplexVec b) noexcept {
    return _mm256_sub_pd(a.v, b.v);
  }
  friend ComplexVec operator*(ComplexVec a, ComplexVec b) noexcept {
    return _mm256_mul_pd(a.v, b.v);
  }
  static ComplexVec fmadd(ComplexVec a, ComplexVec b, ComplexVec c) noexcept {
    return _mm256_fmadd_pd(a.v, b.v, c.v);
  }
  static ComplexVec fmsub(ComplexVec a, ComplexVec b, ComplexVec c) noexcept {
    return _mm256_fmsub_pd(a.v, b.v, c.v);
  }
  static ComplexVec fnmadd(ComplexVec a, ComplexVec b, ComplexVec c) noexcept {
    return _mm256_fnmadd_pd(a.v, b.v, c.v);
  }
  static ComplexVec fmaddsub(ComplexVec a, ComplexVec b, ComplexVec c) noexcept {
    return _mm256_fmaddsub_pd(a.v, b.v, c.v);
  }
  static ComplexVec cmul(ComplexVec x, double wr, double wi) noexcept {
    return fmaddsub(x, set1(wr), x.swap_ri() * set1(wi));
  }
  template <int Sign>
  ComplexVec mul_i() const noexcept {
    return swap_ri() * set_alt(static_cast<double>(Sign));
  }

  static void transpose(ComplexVec r[2]) noexcept {
    const __m256d a = r[0].v;
    const __m256d b = r[1].v;
    r[0] = _mm256_permute2f128_pd(a, b, 0x20);
    r[1] = _mm256_permute2f128_pd(a, b, 0x31);
  }

  static void load_real_dup(const double* base, std::size_t row_stride,
                            ComplexVec out[2]) noexcept {
    const double a0 = base[0], a1 = base[1];
    const double b0 = base[row_stride], b1 = base[row_stride + 1];
    out[0] = _mm256_set_pd(b0, b0, a0, a0);
    out[1] = _mm256_set_pd(b1, b1, a1, a1);
  }
};

template <>
struct ComplexVec<float> {
  using Scalar = float;
  using Complex = std::complex<float>;
  static constexpr int kLanes = 4;
  static constexpr bool kAvx512 = false;

  __m256 v;

  ComplexVec() = default;
  ComplexVec(__m256 x) noexcept : v(x) {}

  static ComplexVec zero() noexcept { return _mm256_setzero_ps(); }
  static ComplexVec set1(float x) noexcept { return _mm256_set1_ps(x); }
  static ComplexVec set_alt(float x) noexcept { return _mm256_set_ps(x, -x, x, -x, x, -x, x, -x); }
  static ComplexVec set_conj_mask() noexcept {
    return _mm256_set_ps(-0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f);
  }
  static ComplexVec load(const Complex* p) noexcept {
    return _mm256_load_ps(reinterpret_cast<const float*>(p));
  }
  static ComplexVec loadu(const Complex* p) noexcept {
    return _mm256_loadu_ps(reinterpret_cast<const float*>(p));
  }
  static ComplexVec loadu_scalars(const float* p) noexcept { return _mm256_loadu_ps(p); }
  static ComplexVec loadu_masked(const Complex* p, int count) noexcept {
    alignas(32) Complex tmp[4] = {};
    for (int i = 0; i < count; ++i) tmp[i] = p[i];
    return load(tmp);
  }
  void store(Complex* p) const noexcept { _mm256_store_ps(reinterpret_cast<float*>(p), v); }
  void storeu(Complex* p) const noexcept { _mm256_storeu_ps(reinterpret_cast<float*>(p), v); }
  void storeu_scalars(float* p) const noexcept { _mm256_storeu_ps(p, v); }
  void storeu_masked(Complex* p, int count) const noexcept {
    alignas(32) Complex tmp[4];
    store(tmp);
    for (int i = 0; i < count; ++i) p[i] = tmp[i];
  }
  void stream(Complex* p) const noexcept { _mm256_stream_ps(reinterpret_cast<float*>(p), v); }
  void stream_scalars(float* p) const noexcept { _mm256_stream_ps(p, v); }

  ComplexVec swap_ri() const noexcept { return _mm256_permute_ps(v, 0xB1); }
  ComplexVec conj() const noexcept { return _mm256_xor_ps(v, set_conj_mask().v); }

  friend ComplexVec operator+(ComplexVec a, ComplexVec b) noexcept {
    return _mm256_add_ps(a.v, b.v);
  }
  friend ComplexVec operator-(ComplexVec a, ComplexVec b) noexcept {
    return _mm256_sub_ps(a.v, b.v);
  }
  friend ComplexVec operator*(ComplexVec a, ComplexVec b) noexcept {
    return _mm256_mul_ps(a.v, b.v);
  }
  static ComplexVec fmadd(ComplexVec a, ComplexVec b, ComplexVec c) noexcept {
    return _mm256_fmadd_ps(a.v, b.v, c.v);
  }
  static ComplexVec fmsub(ComplexVec a, ComplexVec b, ComplexVec c) noexcept {
    return _mm256_fmsub_ps(a.v, b.v, c.v);
  }
  static ComplexVec fnmadd(ComplexVec a, ComplexVec b, ComplexVec c) noexcept {
    return _mm256_fnmadd_ps(a.v, b.v, c.v);
  }
  static ComplexVec fmaddsub(ComplexVec a, ComplexVec b, ComplexVec c) noexcept {
    return _mm256_fmaddsub_ps(a.v, b.v, c.v);
  }
  static ComplexVec cmul(ComplexVec x, float wr, float wi) noexcept {
    return fmaddsub(x, set1(wr), x.swap_ri() * set1(wi));
  }
  template <int Sign>
  ComplexVec mul_i() const noexcept {
    return swap_ri() * set_alt(static_cast<float>(Sign));
  }

  static void transpose(ComplexVec r[4]) noexcept {
    const __m256d d0 = _mm256_castps_pd(r[0].v);
    const __m256d d1 = _mm256_castps_pd(r[1].v);
    const __m256d d2 = _mm256_castps_pd(r[2].v);
    const __m256d d3 = _mm256_castps_pd(r[3].v);
    const __m256d t0 = _mm256_unpacklo_pd(d0, d1);
    const __m256d t1 = _mm256_unpackhi_pd(d0, d1);
    const __m256d t2 = _mm256_unpacklo_pd(d2, d3);
    const __m256d t3 = _mm256_unpackhi_pd(d2, d3);
    r[0] = _mm256_castpd_ps(_mm256_permute2f128_pd(t0, t2, 0x20));
    r[1] = _mm256_castpd_ps(_mm256_permute2f128_pd(t1, t3, 0x20));
    r[2] = _mm256_castpd_ps(_mm256_permute2f128_pd(t0, t2, 0x31));
    r[3] = _mm256_castpd_ps(_mm256_permute2f128_pd(t1, t3, 0x31));
  }

  static void load_real_dup(const float* base, std::size_t row_stride, ComplexVec out[4]) noexcept {
    const __m128 a0 = _mm_loadu_ps(base);
    const __m128 a1 = _mm_loadu_ps(base + row_stride);
    const __m128 a2 = _mm_loadu_ps(base + 2 * row_stride);
    const __m128 a3 = _mm_loadu_ps(base + 3 * row_stride);
    const __m128 t0 = _mm_unpacklo_ps(a0, a1);
    const __m128 t1 = _mm_unpackhi_ps(a0, a1);
    const __m128 t2 = _mm_unpacklo_ps(a2, a3);
    const __m128 t3 = _mm_unpackhi_ps(a2, a3);
    const __m128 c0 = _mm_movelh_ps(t0, t2);
    const __m128 c1 = _mm_movehl_ps(t2, t0);
    const __m128 c2 = _mm_movelh_ps(t1, t3);
    const __m128 c3 = _mm_movehl_ps(t3, t1);
    const __m256i dup = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
    out[0] = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(c0), dup);
    out[1] = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(c1), dup);
    out[2] = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(c2), dup);
    out[3] = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(c3), dup);
  }
};

#endif  // __AVX512F__ vs __AVX2__

// Copy n complex elements with widest available streaming stores, peeling unaligned head/tail.
template <SupportedFloat T>
inline void stream_copy_wide(std::complex<T>* dst, const std::complex<T>* src,
                             std::size_t n) noexcept {
  using Vec = ComplexVec<T>;
  constexpr std::size_t kBytes = sizeof(Vec);
  constexpr std::size_t kLanes = static_cast<std::size_t>(Vec::kLanes);
  std::size_t i = 0;
  const auto addr = reinterpret_cast<std::uintptr_t>(dst);
  if ((addr % sizeof(std::complex<T>)) == 0) {
    const std::size_t mis = (addr & (kBytes - 1)) / sizeof(std::complex<T>);
    if (mis != 0) {
      const std::size_t head = std::min(n, kLanes - mis);
      for (; i < head; ++i) dst[i] = src[i];
    }
    for (; i + kLanes <= n; i += kLanes) {
      Vec::loadu(src + i).stream(dst + i);
    }
  }
  for (; i < n; ++i) dst[i] = src[i];
}

// Store a single row of n scalar elements with widest streaming stores, peeling unaligned edges.
template <SupportedFloat T>
inline void stream_copy_scalars(T* dst, const T* src, std::size_t n) noexcept {
#if defined(__AVX512F__)
  constexpr std::size_t kBytes = 64;
  constexpr std::size_t kElems = kBytes / sizeof(T);
  std::size_t i = 0;
  const auto addr = reinterpret_cast<std::uintptr_t>(dst);
  if ((addr % sizeof(T)) == 0) {
    const std::size_t mis = (addr & (kBytes - 1)) / sizeof(T);
    if (mis != 0) {
      const std::size_t head = std::min(n, kElems - mis);
      for (; i < head; ++i) dst[i] = src[i];
    }
    if constexpr (std::is_same_v<T, double>) {
      for (; i + 8 <= n; i += 8) _mm512_stream_pd(dst + i, _mm512_loadu_pd(src + i));
    } else {
      for (; i + 16 <= n; i += 16) _mm512_stream_ps(dst + i, _mm512_loadu_ps(src + i));
    }
  }
  for (; i < n; ++i) dst[i] = src[i];
#elif defined(__AVX2__)
  constexpr std::size_t kBytes = 32;
  constexpr std::size_t kElems = kBytes / sizeof(T);
  std::size_t i = 0;
  const auto addr = reinterpret_cast<std::uintptr_t>(dst);
  if ((addr % sizeof(T)) == 0) {
    const std::size_t mis = (addr & (kBytes - 1)) / sizeof(T);
    if (mis != 0) {
      const std::size_t head = std::min(n, kElems - mis);
      for (; i < head; ++i) dst[i] = src[i];
    }
    if constexpr (std::is_same_v<T, double>) {
      for (; i + 4 <= n; i += 4) _mm256_stream_pd(dst + i, _mm256_loadu_pd(src + i));
    } else {
      for (; i + 8 <= n; i += 8) _mm256_stream_ps(dst + i, _mm256_loadu_ps(src + i));
    }
  }
  for (; i < n; ++i) dst[i] = src[i];
#else
  std::copy_n(src, n, dst);
#endif
}

// Inline mixed-radix butterflies on ComplexVec<T>.
namespace simd_bfly {

template <typename Vec, int Sign>
SPFFT_FORCE_INLINE void r2(Vec& a, Vec& b) noexcept {
  const Vec t = a + b;
  b = a - b;
  a = t;
}

template <typename Vec, int Sign>
SPFFT_FORCE_INLINE void r3(Vec& x0, Vec& x1, Vec& x2) noexcept {
  using T = typename Vec::Scalar;
  const Vec c1 = Vec::set1(static_cast<T>(-0.5));
  const Vec vs1 = Vec::set_alt(static_cast<T>(Sign * 0.86602540378443864676372317075294));
  const Vec t = x1 + x2;
  const Vec d = (x1 - x2).swap_ri();
  const Vec mid = Vec::fmadd(c1, t, x0);
  x0 = x0 + t;
  x1 = Vec::fmadd(d, vs1, mid);
  x2 = Vec::fnmadd(d, vs1, mid);
}

template <typename Vec, int Sign>
SPFFT_FORCE_INLINE void r4(Vec& x0, Vec& x1, Vec& x2, Vec& x3) noexcept {
  using T = typename Vec::Scalar;
  const Vec vi = Vec::set_alt(static_cast<T>(Sign));
  const Vec t0 = x0 + x2;
  const Vec t1 = x0 - x2;
  const Vec t2 = x1 + x3;
  const Vec t3s = (x1 - x3).swap_ri();
  x0 = t0 + t2;
  x2 = t0 - t2;
  x1 = Vec::fmadd(t3s, vi, t1);
  x3 = Vec::fnmadd(t3s, vi, t1);
}

template <typename Vec, int Sign>
SPFFT_FORCE_INLINE void r5(Vec& x0, Vec& x1, Vec& x2, Vec& x3, Vec& x4) noexcept {
  using T = typename Vec::Scalar;
  const Vec c1 = Vec::set1(static_cast<T>(0.30901699437494742410229341718282));
  const Vec c2 = Vec::set1(static_cast<T>(-0.80901699437494742410229341718282));
  const Vec vs1 = Vec::set_alt(static_cast<T>(Sign * 0.95105651629515357211643933337938));
  const Vec vs2 = Vec::set_alt(static_cast<T>(Sign * 0.58778525229247312916870595463907));
  const Vec a1 = x1 + x4;
  const Vec b1s = (x1 - x4).swap_ri();
  const Vec a2 = x2 + x3;
  const Vec b2s = (x2 - x3).swap_ri();
  const Vec y0 = x0 + a1 + a2;
  const Vec m1 = Vec::fmadd(c2, a2, Vec::fmadd(c1, a1, x0));
  const Vec m2 = Vec::fmadd(c1, a2, Vec::fmadd(c2, a1, x0));
  const Vec n1 = Vec::fmadd(b1s, vs1, b2s * vs2);
  const Vec n2 = Vec::fmsub(b1s, vs2, b2s * vs1);
  x0 = y0;
  x1 = m1 + n1;
  x4 = m1 - n1;
  x2 = m2 + n2;
  x3 = m2 - n2;
}

template <typename Vec, int Sign>
SPFFT_FORCE_INLINE void r6(Vec x[6]) noexcept {
  using T = typename Vec::Scalar;
  constexpr T c1 = static_cast<T>(0.5);
  constexpr T s1 = static_cast<T>(Sign * 0.86602540378443864676372317075294);
  Vec e0 = x[0], e1 = x[2], e2 = x[4];
  Vec o0 = x[1], o1 = x[3], o2 = x[5];
  r3<Vec, Sign>(e0, e1, e2);
  r3<Vec, Sign>(o0, o1, o2);
  o1 = Vec::cmul(o1, c1, s1);
  o2 = Vec::cmul(o2, -c1, s1);
  x[0] = e0 + o0;
  x[3] = e0 - o0;
  x[1] = e1 + o1;
  x[4] = e1 - o1;
  x[2] = e2 + o2;
  x[5] = e2 - o2;
}

template <typename Vec, int Sign>
SPFFT_FORCE_INLINE void r7(Vec x[7]) noexcept {
  using T = typename Vec::Scalar;
  const Vec c1 = Vec::set1(static_cast<T>(0.62348980185873353052500488400424));
  const Vec c2 = Vec::set1(static_cast<T>(-0.22252093395631440428890256449679));
  const Vec c3 = Vec::set1(static_cast<T>(-0.90096886790241912623610231950745));
  const Vec vs1 = Vec::set_alt(static_cast<T>(Sign * 0.78183148246802980870844452667406));
  const Vec vs2 = Vec::set_alt(static_cast<T>(Sign * 0.97492791218182360701813168299393));
  const Vec vs3 = Vec::set_alt(static_cast<T>(Sign * 0.43388373911755812047576833284836));

  const Vec a1 = x[1] + x[6], b1s = (x[1] - x[6]).swap_ri();
  const Vec a2 = x[2] + x[5], b2s = (x[2] - x[5]).swap_ri();
  const Vec a3 = x[3] + x[4], b3s = (x[3] - x[4]).swap_ri();

  const Vec y0 = x[0] + a1 + a2 + a3;
  const Vec m1 = Vec::fmadd(c3, a3, Vec::fmadd(c2, a2, Vec::fmadd(c1, a1, x[0])));
  const Vec m2 = Vec::fmadd(c1, a3, Vec::fmadd(c3, a2, Vec::fmadd(c2, a1, x[0])));
  const Vec m3 = Vec::fmadd(c2, a3, Vec::fmadd(c1, a2, Vec::fmadd(c3, a1, x[0])));

  const Vec n1 = Vec::fmadd(b1s, vs1, Vec::fmadd(b2s, vs2, b3s * vs3));
  const Vec n2 = Vec::fmsub(b1s, vs2, Vec::fmadd(b2s, vs3, b3s * vs1));
  const Vec n3 = Vec::fmadd(b1s, vs3, Vec::fmsub(b3s, vs2, b2s * vs1));

  x[0] = y0;
  x[1] = m1 + n1;
  x[6] = m1 - n1;
  x[2] = m2 + n2;
  x[5] = m2 - n2;
  x[3] = m3 + n3;
  x[4] = m3 - n3;
}

template <typename Vec, int Sign>
SPFFT_FORCE_INLINE void r8(Vec x[8]) noexcept {
  using T = typename Vec::Scalar;
  const Vec vi = Vec::set_alt(static_cast<T>(Sign));
  const Vec c8 = Vec::set1(static_cast<T>(0.70710678118654752440084436210485));
  const Vec s8 = Vec::set_alt(static_cast<T>(Sign * 0.70710678118654752440084436210485));
  Vec u0 = x[0], u1 = x[2], u2 = x[4], u3 = x[6];
  Vec v0 = x[1], v1 = x[3], v2 = x[5], v3 = x[7];
  r4<Vec, Sign>(u0, u1, u2, u3);
  r4<Vec, Sign>(v0, v1, v2, v3);
  x[0] = u0 + v0;
  x[4] = u0 - v0;
  const Vec w1 = Vec::fmadd(v1.swap_ri(), s8, v1 * c8);
  x[1] = u1 + w1;
  x[5] = u1 - w1;
  const Vec v2s = v2.swap_ri();
  x[2] = Vec::fmadd(v2s, vi, u2);
  x[6] = Vec::fnmadd(v2s, vi, u2);
  const Vec w3 = Vec::fmsub(v3.swap_ri(), s8, v3 * c8);
  x[3] = u3 + w3;
  x[7] = u3 - w3;
}

template <typename Vec, int Sign>
SPFFT_FORCE_INLINE void r9(Vec x[9]) noexcept {
  using T = typename Vec::Scalar;
  constexpr T kC1 = static_cast<T>(0.76604444311897803520239265055542);
  constexpr T kS1 = static_cast<T>(Sign * 0.64278760968653932632264340990726);
  constexpr T kC2 = static_cast<T>(0.17364817766693034885171662676931);
  constexpr T kS2 = static_cast<T>(Sign * 0.98480775301220805936674302458952);
  constexpr T kC4 = static_cast<T>(-0.93969262078590838405410927732473);
  constexpr T kS4 = static_cast<T>(Sign * 0.34202014332566873304409961468226);
  Vec a0 = x[0], a1 = x[3], a2 = x[6];
  Vec b0 = x[1], b1 = x[4], b2 = x[7];
  Vec c0 = x[2], c1 = x[5], c2 = x[8];
  r3<Vec, Sign>(a0, a1, a2);
  r3<Vec, Sign>(b0, b1, b2);
  r3<Vec, Sign>(c0, c1, c2);
  b1 = Vec::cmul(b1, kC1, kS1);
  b2 = Vec::cmul(b2, kC2, kS2);
  c1 = Vec::cmul(c1, kC2, kS2);
  c2 = Vec::cmul(c2, kC4, kS4);
  r3<Vec, Sign>(a0, b0, c0);
  r3<Vec, Sign>(a1, b1, c1);
  r3<Vec, Sign>(a2, b2, c2);
  x[0] = a0;
  x[3] = b0;
  x[6] = c0;
  x[1] = a1;
  x[4] = b1;
  x[7] = c1;
  x[2] = a2;
  x[5] = b2;
  x[8] = c2;
}

template <typename Vec, int Sign>
SPFFT_FORCE_INLINE void r10(Vec x[10]) noexcept {
  using T = typename Vec::Scalar;
  constexpr T c1 = static_cast<T>(0.80901699437494742410229341718282);
  constexpr T s1 = static_cast<T>(Sign * 0.58778525229247312916870595463907);
  constexpr T c2 = static_cast<T>(0.30901699437494742410229341718282);
  constexpr T s2 = static_cast<T>(Sign * 0.95105651629515357211643933337938);
  Vec e0 = x[0], e1 = x[2], e2 = x[4], e3 = x[6], e4 = x[8];
  Vec o0 = x[1], o1 = x[3], o2 = x[5], o3 = x[7], o4 = x[9];
  r5<Vec, Sign>(e0, e1, e2, e3, e4);
  r5<Vec, Sign>(o0, o1, o2, o3, o4);
  o1 = Vec::cmul(o1, c1, s1);
  o2 = Vec::cmul(o2, c2, s2);
  o3 = Vec::cmul(o3, -c2, s2);
  o4 = Vec::cmul(o4, -c1, s1);
  x[0] = e0 + o0;
  x[5] = e0 - o0;
  x[1] = e1 + o1;
  x[6] = e1 - o1;
  x[2] = e2 + o2;
  x[7] = e2 - o2;
  x[3] = e3 + o3;
  x[8] = e3 - o3;
  x[4] = e4 + o4;
  x[9] = e4 - o4;
}

template <typename Vec, int Sign>
SPFFT_FORCE_INLINE void r16(Vec x[16]) noexcept {
  using T = typename Vec::Scalar;
  constexpr T c1 = static_cast<T>(0.92387953251128675612818318939679);
  constexpr T s1 = static_cast<T>(Sign * 0.38268343236508977172845998403040);
  constexpr T c2 = static_cast<T>(0.70710678118654752440084436210485);
  constexpr T s2 = static_cast<T>(Sign * 0.70710678118654752440084436210485);
  constexpr T c3 = static_cast<T>(0.38268343236508977172845998403040);
  constexpr T s3 = static_cast<T>(Sign * 0.92387953251128675612818318939679);
  const Vec vi = Vec::set_alt(static_cast<T>(Sign));
  Vec a0 = x[0], a1 = x[4], a2 = x[8], a3 = x[12];
  Vec b0 = x[1], b1 = x[5], b2 = x[9], b3 = x[13];
  Vec c0 = x[2], c1v = x[6], c2v = x[10], c3v = x[14];
  Vec d0 = x[3], d1 = x[7], d2 = x[11], d3 = x[15];
  r4<Vec, Sign>(a0, a1, a2, a3);
  r4<Vec, Sign>(b0, b1, b2, b3);
  r4<Vec, Sign>(c0, c1v, c2v, c3v);
  r4<Vec, Sign>(d0, d1, d2, d3);
  b1 = Vec::cmul(b1, c1, s1);
  b2 = Vec::cmul(b2, c2, s2);
  b3 = Vec::cmul(b3, c3, s3);
  c1v = Vec::cmul(c1v, c2, s2);
  c2v = c2v.swap_ri() * vi;
  c3v = Vec::cmul(c3v, -c2, s2);
  d1 = Vec::cmul(d1, c3, s3);
  d2 = Vec::cmul(d2, -c2, s2);
  d3 = Vec::cmul(d3, -c1, -s1);
  r4<Vec, Sign>(a0, b0, c0, d0);
  r4<Vec, Sign>(a1, b1, c1v, d1);
  r4<Vec, Sign>(a2, b2, c2v, d2);
  r4<Vec, Sign>(a3, b3, c3v, d3);
  x[0] = a0;
  x[4] = b0;
  x[8] = c0;
  x[12] = d0;
  x[1] = a1;
  x[5] = b1;
  x[9] = c1v;
  x[13] = d1;
  x[2] = a2;
  x[6] = b2;
  x[10] = c2v;
  x[14] = d2;
  x[3] = a3;
  x[7] = b3;
  x[11] = c3v;
  x[15] = d3;
}

template <typename Vec, int R, int Sign>
SPFFT_FORCE_INLINE void apply(Vec x[R]) noexcept {
  if constexpr (R == 2) {
    r2<Vec, Sign>(x[0], x[1]);
  } else if constexpr (R == 3) {
    r3<Vec, Sign>(x[0], x[1], x[2]);
  } else if constexpr (R == 4) {
    r4<Vec, Sign>(x[0], x[1], x[2], x[3]);
  } else if constexpr (R == 5) {
    r5<Vec, Sign>(x[0], x[1], x[2], x[3], x[4]);
  } else if constexpr (R == 6) {
    r6<Vec, Sign>(x);
  } else if constexpr (R == 7) {
    r7<Vec, Sign>(x);
  } else if constexpr (R == 8) {
    r8<Vec, Sign>(x);
  } else if constexpr (R == 9) {
    r9<Vec, Sign>(x);
  } else if constexpr (R == 10) {
    r10<Vec, Sign>(x);
  } else if constexpr (R == 16) {
    r16<Vec, Sign>(x);
  }
}

}  // namespace simd_bfly

// Stockham auto-sort 1D FFT plan operating on ComplexVec<T>::kLanes independent transforms
// simultaneously in SIMD lanes. Supports all 2-3-5-7 smooth lengths (n >= 1).
template <SupportedFloat T>
class SimdFftPlan {
public:
  using Vec = ComplexVec<T>;
  using Complex = std::complex<T>;
  static constexpr int kLanes = Vec::kLanes;

  SimdFftPlan() = default;

  [[nodiscard]] static bool can_handle(IntType n) noexcept {
    if (n < 1) return false;
    IntType rem = n;
    for (int p : {2, 3, 5, 7}) {
      while (rem % p == 0) rem /= p;
    }
    return rem == 1;
  }

  explicit SimdFftPlan(IntType n) : n_(n) {
    if (n_ <= 1) return;
    IntType rem = n_;
    std::vector<int> radices;
    if constexpr (Vec::kAvx512) {
      while (rem % 16 == 0) {
        radices.push_back(16);
        rem /= 16;
      }
    }
    while (rem % 9 == 0) {
      radices.push_back(9);
      rem /= 9;
    }
    while (rem % 8 == 0) {
      radices.push_back(8);
      rem /= 8;
    }
    while (rem % 10 == 0) {
      radices.push_back(10);
      rem /= 10;
    }
    while (rem % 6 == 0) {
      radices.push_back(6);
      rem /= 6;
    }
    while (rem % 5 == 0) {
      radices.push_back(5);
      rem /= 5;
    }
    while (rem % 4 == 0) {
      radices.push_back(4);
      rem /= 4;
    }
    while (rem % 7 == 0) {
      radices.push_back(7);
      rem /= 7;
    }
    while (rem % 3 == 0) {
      radices.push_back(3);
      rem /= 3;
    }
    while (rem % 2 == 0) {
      radices.push_back(2);
      rem /= 2;
    }
    // Largest radix first: stage 0 has s = 1 (twiddle-free), saving the most twiddle multiplies.
    std::sort(radices.begin(), radices.end(), std::greater<int>());

    int s = 1;
    for (int r : radices) {
      const int m = static_cast<int>(n_) / (r * s);
      Stage st{r, s, m, {}, {}};
      if (s > 1) {
        st.tw_bwd.resize(static_cast<std::size_t>(2 * (r - 1) * s));
        st.tw_fwd.resize(static_cast<std::size_t>(2 * (r - 1) * s));
        const double base = 2.0 * std::numbers::pi / static_cast<double>(r * s);
        for (int k = 0; k < s; ++k) {
          for (int p = 1; p < r; ++p) {
            const double ang = base * static_cast<double>(p) * static_cast<double>(k);
            const T c = static_cast<T>(std::cos(ang));
            const T sn = static_cast<T>(std::sin(ang));
            const std::size_t idx =
                static_cast<std::size_t>(k) * static_cast<std::size_t>(2 * (r - 1)) +
                static_cast<std::size_t>(2 * (p - 1));
            st.tw_bwd[idx] = c;
            st.tw_bwd[idx + 1] = sn;
            st.tw_fwd[idx] = c;
            st.tw_fwd[idx + 1] = -sn;
          }
        }
      }
      stages_.push_back(std::move(st));
      s *= r;
    }
  }

  [[nodiscard]] bool valid() const noexcept { return n_ >= 1; }
  [[nodiscard]] IntType length() const noexcept { return n_; }
  [[nodiscard]] std::size_t num_stages() const noexcept { return stages_.size(); }

  // Execute on packed [n][kLanes] buffers (64-byte aligned). Returns pointer to result (buf0 or
  // buf1).
  template <int Sign>
  [[nodiscard]] Complex* execute_packed(Complex* buf0, Complex* buf1) const noexcept {
    if (n_ <= 1) return buf0;
    Complex* cur = buf0;
    Complex* nxt = buf1;
    for (std::size_t i = 0; i < stages_.size(); ++i) {
      if (i == 0) {
        run_stage_packed<Sign, true>(stages_[i], cur, nxt);
      } else {
        run_stage_packed<Sign, false>(stages_[i], cur, nxt);
      }
      std::swap(cur, nxt);
    }
    return cur;
  }

  // Execute with fused strided input (stage 0) and fused strided output (last stage).
  // When StreamOut is true, the last stage uses non-temporal streaming stores (out must be
  // aligned to sizeof(Vec) and out_stride a multiple of kLanes).
  template <int Sign, bool StreamOut = false, bool PrefetchIn = false>
  void execute_strided(const Complex* in, std::size_t in_stride, Complex* out,
                       std::size_t out_stride, Complex* buf0, Complex* buf1) const noexcept {
    if (n_ <= 1) {
      const Vec v = Vec::loadu(in);
      if constexpr (StreamOut) {
        v.stream(out);
      } else {
        v.storeu(out);
      }
      return;
    }
    const std::size_t ns = stages_.size();
    if (ns == 1) {
      run_stage_strided<Sign, true, StreamOut, PrefetchIn>(stages_[0], in, in_stride, out,
                                                           out_stride);
      return;
    }
    run_stage_strided<Sign, true, false, PrefetchIn>(stages_[0], in, in_stride, buf0, kLanes);
    Complex* cur = buf0;
    Complex* nxt = buf1;
    for (std::size_t i = 1; i + 1 < ns; ++i) {
      run_stage_packed<Sign, false>(stages_[i], cur, nxt);
      std::swap(cur, nxt);
    }
    run_stage_strided<Sign, false, StreamOut, false>(stages_[ns - 1], cur, kLanes, out, out_stride);
  }

  // Execute from packed [n][kLanes] input directly to strided output (fused last stage).
  // Ideal for backward Z-FFT writing directly to sticks_t.
  template <int Sign, bool StreamOut = false>
  void execute_packed_to_strided(Complex* buf0, Complex* buf1, Complex* out,
                                 std::size_t out_stride) const noexcept {
    if (n_ <= 1) {
      const Vec v = Vec::load(buf0);
      if constexpr (StreamOut) {
        v.stream(out);
      } else {
        v.storeu(out);
      }
      return;
    }
    const std::size_t ns = stages_.size();
    if (ns == 1) {
      run_stage_strided<Sign, true, StreamOut, false>(stages_[0], buf0, kLanes, out, out_stride);
      return;
    }
    Complex* cur = buf0;
    Complex* nxt = buf1;
    for (std::size_t i = 0; i + 1 < ns; ++i) {
      if (i == 0) {
        run_stage_packed<Sign, true>(stages_[i], cur, nxt);
      } else {
        run_stage_packed<Sign, false>(stages_[i], cur, nxt);
      }
      std::swap(cur, nxt);
    }
    run_stage_strided<Sign, false, StreamOut, false>(stages_[ns - 1], cur, kLanes, out, out_stride);
  }

  // Execute from strided input directly into packed [n][kLanes] output (fused first stage).
  // Returns pointer to result (buf0 or buf1). Ideal for forward Z-FFT reading directly from
  // sticks_t.
  template <int Sign, bool PrefetchIn = false>
  [[nodiscard]] Complex* execute_strided_to_packed(const Complex* in, std::size_t in_stride,
                                                   Complex* buf0, Complex* buf1) const noexcept {
    if (n_ <= 1) {
      Vec::loadu(in).store(buf0);
      return buf0;
    }
    run_stage_strided<Sign, true, false, PrefetchIn>(stages_[0], in, in_stride, buf0, kLanes);
    Complex* cur = buf0;
    Complex* nxt = buf1;
    for (std::size_t i = 1; i < stages_.size(); ++i) {
      run_stage_packed<Sign, false>(stages_[i], cur, nxt);
      std::swap(cur, nxt);
    }
    return cur;
  }

  // Strided execution for a partial tail of `count` lanes (1 <= count < kLanes).
  template <int Sign>
  void execute_strided_tail(const Complex* in, std::size_t in_stride, Complex* out,
                            std::size_t out_stride, int count, Complex* buf0,
                            Complex* buf1) const noexcept {
    for (IntType i = 0; i < n_; ++i) {
      Vec::loadu_masked(in + static_cast<std::size_t>(i) * in_stride, count)
          .store(buf0 + static_cast<std::size_t>(i) * kLanes);
    }
    Complex* res = execute_packed<Sign>(buf0, buf1);
    for (IntType i = 0; i < n_; ++i) {
      Vec::load(res + static_cast<std::size_t>(i) * kLanes)
          .storeu_masked(out + static_cast<std::size_t>(i) * out_stride, count);
    }
  }

private:
  struct Stage {
    int radix;
    int s;
    int m;
    std::vector<T> tw_bwd;  // Sign = +1
    std::vector<T> tw_fwd;  // Sign = -1
  };

  template <int R, int Sign, bool First>
  SPFFT_FORCE_INLINE static void point_packed(const Complex* __restrict in, Complex* __restrict out,
                                              std::size_t ms, std::size_t s, std::size_t in_idx,
                                              std::size_t out_idx, int k,
                                              const T* __restrict tw) noexcept {
    Vec x[R];
    for (int p = 0; p < R; ++p) {
      x[p] = Vec::load(in + (in_idx + static_cast<std::size_t>(p) * ms) * kLanes);
    }
    if constexpr (!First) {
      const T* tk = tw + static_cast<std::size_t>(k) * static_cast<std::size_t>(2 * (R - 1));
      for (int p = 1; p < R; ++p) {
        x[p] = Vec::cmul(x[p], tk[2 * (p - 1)], tk[2 * (p - 1) + 1]);
      }
    }
    simd_bfly::apply<Vec, R, Sign>(x);
    for (int q = 0; q < R; ++q) {
      x[q].store(out + (out_idx + static_cast<std::size_t>(q) * s) * kLanes);
    }
  }

  template <int R, int Sign, bool First, bool StreamOut>
  SPFFT_FORCE_INLINE static void point_strided(const Complex* __restrict in, std::size_t in_stride,
                                               Complex* __restrict out, std::size_t out_stride,
                                               std::size_t ms, std::size_t s, std::size_t in_idx,
                                               std::size_t out_idx, int k,
                                               const T* __restrict tw) noexcept {
    Vec x[R];
    for (int p = 0; p < R; ++p) {
      x[p] = Vec::loadu(in + (in_idx + static_cast<std::size_t>(p) * ms) * in_stride);
    }
    if constexpr (!First) {
      const T* tk = tw + static_cast<std::size_t>(k) * static_cast<std::size_t>(2 * (R - 1));
      for (int p = 1; p < R; ++p) {
        x[p] = Vec::cmul(x[p], tk[2 * (p - 1)], tk[2 * (p - 1) + 1]);
      }
    }
    simd_bfly::apply<Vec, R, Sign>(x);
    for (int q = 0; q < R; ++q) {
      Complex* dst = out + (out_idx + static_cast<std::size_t>(q) * s) * out_stride;
      if constexpr (StreamOut) {
        x[q].stream(dst);
      } else {
        x[q].storeu(dst);
      }
    }
  }

  template <int R, int Sign, bool First>
  SPFFT_NOINLINE static void stage_packed_impl(const Complex* __restrict in,
                                               Complex* __restrict out, int s, int m,
                                               const T* __restrict tw) noexcept {
    const std::size_t su = static_cast<std::size_t>(s);
    const std::size_t ms = static_cast<std::size_t>(m) * su;
    if constexpr (First) {
      for (int j = 0; j < m; ++j) {
        point_packed<R, Sign, true>(in, out, ms, 1, static_cast<std::size_t>(j),
                                    static_cast<std::size_t>(j) * R, 0, nullptr);
      }
    } else if (m == 1) {
      for (int k = 0; k < s; ++k) {
        point_packed<R, Sign, false>(in, out, ms, su, static_cast<std::size_t>(k),
                                     static_cast<std::size_t>(k), k, tw);
      }
    } else {
      for (int j = 0; j < m; ++j) {
        const std::size_t in0 = static_cast<std::size_t>(j) * su;
        const std::size_t out0 = static_cast<std::size_t>(j) * R * su;
        for (int k = 0; k < s; ++k) {
          point_packed<R, Sign, false>(in, out, ms, su, in0 + static_cast<std::size_t>(k),
                                       out0 + static_cast<std::size_t>(k), k, tw);
        }
      }
    }
  }

  template <int R, int Sign, bool First, bool StreamOut, bool PrefetchIn>
  SPFFT_NOINLINE static void stage_strided_impl(const Complex* __restrict in, std::size_t in_stride,
                                                Complex* __restrict out, std::size_t out_stride,
                                                int s, int m, const T* __restrict tw) noexcept {
    const std::size_t su = static_cast<std::size_t>(s);
    const std::size_t ms = static_cast<std::size_t>(m) * su;
    constexpr int kPrefetchAhead = 8;

    if constexpr (First) {
      if constexpr (PrefetchIn) {
#if defined(__GNUC__) || defined(__clang__)
        const int init_pf = std::min(m, kPrefetchAhead);
        for (int j = 0; j < init_pf; ++j) {
          for (int p = 0; p < R; ++p) {
            __builtin_prefetch(
                in + (static_cast<std::size_t>(j) + static_cast<std::size_t>(p) * ms) * in_stride,
                0, 1);
          }
        }
#endif
      }
      for (int j = 0; j < m; ++j) {
        if constexpr (PrefetchIn) {
#if defined(__GNUC__) || defined(__clang__)
          if (j + kPrefetchAhead < m) {
            const std::size_t pf = static_cast<std::size_t>(j + kPrefetchAhead);
            for (int p = 0; p < R; ++p) {
              __builtin_prefetch(in + (pf + static_cast<std::size_t>(p) * ms) * in_stride, 0, 1);
            }
          }
#endif
        }
        point_strided<R, Sign, true, StreamOut>(in, in_stride, out, out_stride, ms, 1,
                                                static_cast<std::size_t>(j),
                                                static_cast<std::size_t>(j) * R, 0, nullptr);
      }
    } else if (m == 1) {
      for (int k = 0; k < s; ++k) {
        point_strided<R, Sign, false, StreamOut>(in, in_stride, out, out_stride, ms, su,
                                                 static_cast<std::size_t>(k),
                                                 static_cast<std::size_t>(k), k, tw);
      }
    } else {
      for (int j = 0; j < m; ++j) {
        const std::size_t in0 = static_cast<std::size_t>(j) * su;
        const std::size_t out0 = static_cast<std::size_t>(j) * R * su;
        for (int k = 0; k < s; ++k) {
          point_strided<R, Sign, false, StreamOut>(in, in_stride, out, out_stride, ms, su,
                                                   in0 + static_cast<std::size_t>(k),
                                                   out0 + static_cast<std::size_t>(k), k, tw);
        }
      }
    }
  }

  template <int Sign, bool First>
  static void run_stage_packed(const Stage& st, const Complex* in, Complex* out) noexcept {
    const T* tw = First ? nullptr : (Sign > 0 ? st.tw_bwd.data() : st.tw_fwd.data());
    switch (st.radix) {
      case 2:
        stage_packed_impl<2, Sign, First>(in, out, st.s, st.m, tw);
        break;
      case 3:
        stage_packed_impl<3, Sign, First>(in, out, st.s, st.m, tw);
        break;
      case 4:
        stage_packed_impl<4, Sign, First>(in, out, st.s, st.m, tw);
        break;
      case 5:
        stage_packed_impl<5, Sign, First>(in, out, st.s, st.m, tw);
        break;
      case 6:
        stage_packed_impl<6, Sign, First>(in, out, st.s, st.m, tw);
        break;
      case 7:
        stage_packed_impl<7, Sign, First>(in, out, st.s, st.m, tw);
        break;
      case 8:
        stage_packed_impl<8, Sign, First>(in, out, st.s, st.m, tw);
        break;
      case 9:
        stage_packed_impl<9, Sign, First>(in, out, st.s, st.m, tw);
        break;
      case 10:
        stage_packed_impl<10, Sign, First>(in, out, st.s, st.m, tw);
        break;
      case 16:
        stage_packed_impl<16, Sign, First>(in, out, st.s, st.m, tw);
        break;
    }
  }

  template <int Sign, bool First, bool StreamOut, bool PrefetchIn>
  static void run_stage_strided(const Stage& st, const Complex* in, std::size_t in_stride,
                                Complex* out, std::size_t out_stride) noexcept {
    const T* tw = First ? nullptr : (Sign > 0 ? st.tw_bwd.data() : st.tw_fwd.data());
    switch (st.radix) {
      case 2:
        stage_strided_impl<2, Sign, First, StreamOut, PrefetchIn>(in, in_stride, out, out_stride,
                                                                  st.s, st.m, tw);
        break;
      case 3:
        stage_strided_impl<3, Sign, First, StreamOut, PrefetchIn>(in, in_stride, out, out_stride,
                                                                  st.s, st.m, tw);
        break;
      case 4:
        stage_strided_impl<4, Sign, First, StreamOut, PrefetchIn>(in, in_stride, out, out_stride,
                                                                  st.s, st.m, tw);
        break;
      case 5:
        stage_strided_impl<5, Sign, First, StreamOut, PrefetchIn>(in, in_stride, out, out_stride,
                                                                  st.s, st.m, tw);
        break;
      case 6:
        stage_strided_impl<6, Sign, First, StreamOut, PrefetchIn>(in, in_stride, out, out_stride,
                                                                  st.s, st.m, tw);
        break;
      case 7:
        stage_strided_impl<7, Sign, First, StreamOut, PrefetchIn>(in, in_stride, out, out_stride,
                                                                  st.s, st.m, tw);
        break;
      case 8:
        stage_strided_impl<8, Sign, First, StreamOut, PrefetchIn>(in, in_stride, out, out_stride,
                                                                  st.s, st.m, tw);
        break;
      case 9:
        stage_strided_impl<9, Sign, First, StreamOut, PrefetchIn>(in, in_stride, out, out_stride,
                                                                  st.s, st.m, tw);
        break;
      case 10:
        stage_strided_impl<10, Sign, First, StreamOut, PrefetchIn>(in, in_stride, out, out_stride,
                                                                   st.s, st.m, tw);
        break;
      case 16:
        stage_strided_impl<16, Sign, First, StreamOut, PrefetchIn>(in, in_stride, out, out_stride,
                                                                   st.s, st.m, tw);
        break;
    }
  }

  IntType n_ = 0;
  std::vector<Stage> stages_;
};

// Half-length complex FFT helper for even-length R2C / C2R transforms.
// An N = 2*M real FFT is computed via an M-point complex FFT plus O(M) pre/post combine.
template <SupportedFloat T>
class SimdRealFftPlan {
public:
  using Vec = ComplexVec<T>;
  using Complex = std::complex<T>;
  static constexpr int kLanes = Vec::kLanes;

  SimdRealFftPlan() = default;

  [[nodiscard]] static bool can_handle(IntType n) noexcept {
    return n >= 2 && (n % 2 == 0) && SimdFftPlan<T>::can_handle(n / 2);
  }

  explicit SimdRealFftPlan(IntType n) : n_(n), m_(n / 2), half_plan_(n / 2) {
    // Twiddles W_N^k = exp(+2*pi*i*k / N) for k = 0..m/2 (stored as (cos, sin)).
    const int half = m_ / 2 + 1;
    tw_r_.resize(static_cast<std::size_t>(half));
    tw_i_.resize(static_cast<std::size_t>(half));
    const double base = 2.0 * std::numbers::pi / static_cast<double>(n_);
    for (int k = 0; k < half; ++k) {
      const double ang = base * static_cast<double>(k);
      tw_r_[static_cast<std::size_t>(k)] = static_cast<T>(std::cos(ang));
      tw_i_[static_cast<std::size_t>(k)] = static_cast<T>(std::sin(ang));
    }
  }

  [[nodiscard]] bool valid() const noexcept { return n_ >= 2; }
  [[nodiscard]] IntType length() const noexcept { return n_; }
  [[nodiscard]] IntType half_length() const noexcept { return m_; }

  // Forward R2C: input packed [m][kLanes] where each complex holds (r[2j], r[2j+1]).
  // Writes [m + 1][kLanes] into out (may alias buf0/buf1 if size >= (m + 1) * kLanes).
  void execute_r2c(Complex* buf0, Complex* buf1, Complex* out) const noexcept {
    Complex* z = half_plan_.template execute_packed<-1>(buf0, buf1);
    const Vec half_v = Vec::set1(static_cast<T>(0.5));
    const Vec minus_half_i = Vec::set_alt(static_cast<T>(-0.5));  // (+0.5, -0.5) * swap = -0.5i

    // k = 0 and k = m: X[0] = (zr0 + zi0, 0), X[m] = (zr0 - zi0, 0).
    // Compute via scalar lane-wise on the single vector z[0] (negligible cost).
    alignas(64) Complex z0[kLanes];
    alignas(64) Complex x0[kLanes];
    alignas(64) Complex xm[kLanes];
    Vec::load(z).store(z0);
    for (int l = 0; l < kLanes; ++l) {
      x0[l] = Complex(z0[l].real() + z0[l].imag(), T{0});
      xm[l] = Complex(z0[l].real() - z0[l].imag(), T{0});
    }
    Vec::load(x0).store(out);
    Vec::load(xm).store(out + static_cast<std::size_t>(m_) * kLanes);

    const int k_max = (m_ - 1) / 2;
    for (int k = 1; k <= k_max; ++k) {
      const int mk = m_ - k;
      const Vec zk = Vec::load(z + static_cast<std::size_t>(k) * kLanes);
      const Vec zmk_c = Vec::load(z + static_cast<std::size_t>(mk) * kLanes).conj();
      const Vec e = (zk + zmk_c) * half_v;
      // O = -0.5i * (zk - zmk_c): swap_ri * (+0.5, -0.5) = (+0.5*im, -0.5*re) = -0.5i*(re, im)!
      // Note set_alt(-0.5) is (+0.5, -0.5, ...), wait: set_alt(x) is (-x, +x)!
      // So set_alt(-0.5) is (+0.5, -0.5) -> (im*0.5, -re*0.5) = -0.5i*(re+i*im). Exact!
      const Vec o = (zk - zmk_c).swap_ri() * minus_half_i;
      // W_N^{-k} = (tw_r[k], -tw_i[k])
      const Vec wo =
          Vec::cmul(o, tw_r_[static_cast<std::size_t>(k)], -tw_i_[static_cast<std::size_t>(k)]);
      (e + wo).store(out + static_cast<std::size_t>(k) * kLanes);
      (e - wo).conj().store(out + static_cast<std::size_t>(mk) * kLanes);
    }
    if (m_ % 2 == 0) {
      const int k = m_ / 2;
      Vec::load(z + static_cast<std::size_t>(k) * kLanes)
          .conj()
          .store(out + static_cast<std::size_t>(k) * kLanes);
    }
  }

  // Backward C2R: input packed [m + 1][kLanes] in in_buf.
  // Returns pointer to [m][kLanes] real-pair output (in buf0 or buf1).
  [[nodiscard]] Complex* execute_c2r(const Complex* in_buf, Complex* buf0,
                                     Complex* buf1) const noexcept {
    // k = 0: 2*Z[0] = (X[0].re + X[m].re, X[0].re - X[m].re)
    alignas(64) Complex x0[kLanes];
    alignas(64) Complex xm[kLanes];
    alignas(64) Complex z0[kLanes];
    Vec::load(in_buf).store(x0);
    Vec::load(in_buf + static_cast<std::size_t>(m_) * kLanes).store(xm);
    for (int l = 0; l < kLanes; ++l) {
      z0[l] = Complex(x0[l].real() + xm[l].real(), x0[l].real() - xm[l].real());
    }
    Vec::load(z0).store(buf0);

    const Vec plus_i = Vec::set_alt(T{1});  // (-1, +1) -> swap_ri * (-1, +1) = (-im, +re) = +i*v
    const int k_max = (m_ - 1) / 2;
    for (int k = 1; k <= k_max; ++k) {
      const int mk = m_ - k;
      const Vec xk = Vec::load(in_buf + static_cast<std::size_t>(k) * kLanes);
      const Vec xmk_c = Vec::load(in_buf + static_cast<std::size_t>(mk) * kLanes).conj();
      const Vec e2 = xk + xmk_c;
      const Vec o2 = Vec::cmul(xk - xmk_c, tw_r_[static_cast<std::size_t>(k)],
                               tw_i_[static_cast<std::size_t>(k)]);
      const Vec io2 = o2.swap_ri() * plus_i;
      (e2 + io2).store(buf0 + static_cast<std::size_t>(k) * kLanes);
      (e2 - io2).conj().store(buf0 + static_cast<std::size_t>(mk) * kLanes);
    }
    if (m_ % 2 == 0) {
      const int k = m_ / 2;
      const Vec xh = Vec::load(in_buf + static_cast<std::size_t>(k) * kLanes).conj();
      (xh + xh).store(buf0 + static_cast<std::size_t>(k) * kLanes);
    }
    return half_plan_.template execute_packed<+1>(buf0, buf1);
  }

private:
  IntType n_ = 0;
  IntType m_ = 0;
  SimdFftPlan<T> half_plan_;
  std::vector<T> tw_r_;
  std::vector<T> tw_i_;
};

#endif  // SPFFT_HOST_SIMD_FFT

}  // namespace spfft::detail
