// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Roots of unity shared by the CPU backend (host/simd_fft.hpp), the GPU planner (gpu/fft.cpp) and
// the GPU kernels, including those compiled at runtime, which receive this file as an embedded
// header. It includes nothing, since NVRTC and hipRTC compile it without the standard library.

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__CUDACC_RTC__) || defined(__HIPCC_RTC__)
#define SPFFT_SINCOS_HD __host__ __device__
#else
#define SPFFT_SINCOS_HD
#endif

namespace spfft::detail {

// cos and sin of 2 pi k / n, for any integers k and n > 0, in constant expressions and at run time
// on the host and in GPU kernels, so all tables and butterflies use the same values. k / n
// is reduced exactly to the nearest quarter turn, so the series only sees |phi| <= pi / 4 and the
// result is within half an ulp of 1 of the exact value. Rounding the angle 2 pi k / n before
// calling cos or sin costs up to 6.7e-16 near a full turn instead.
struct SinCos {
  double c, s;
};

SPFFT_SINCOS_HD constexpr SinCos sincos_turns(long long k, long long n) {
  k %= n;
  if (k < 0) k += n;
  const long long q = (8 * k + n) / (2 * n);  // nearest multiple of a quarter turn
  const long long r = 4 * k - q * n;          // phi = (pi / 2) r / n, |r| <= n / 2
  const double rd = double(r), nd = double(n);
  const double phi = (1.5707963267948966 * rd + 6.123233995736766e-17 * rd) / nd;
  const double x = phi * phi;
  double ps = 1, pc = 1;
  for (int i = 12; i >= 1; --i) {
    ps = 1 - x / ((2 * i) * (2 * i + 1)) * ps;
    pc = 1 - x / ((2 * i - 1) * (2 * i)) * pc;
  }
  const double c = pc, s = phi * ps;
  switch (q % 4) {
    case 0: return {c, s};
    case 1: return {-s, c};
    case 2: return {-c, -s};
    default: return {s, -c};
  }
}

}  // namespace spfft::detail
