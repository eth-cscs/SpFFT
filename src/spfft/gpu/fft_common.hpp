// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Planning types shared by the host planner (gpu/fft.cpp), the precompiled kernels
// (gpu/fft_aot.cuh) and the kernels compiled at runtime, which receive this file as an embedded
// header. It includes nothing, since NVRTC and hipRTC compile it without the standard library.

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__CUDACC_RTC__) || defined(__HIPCC_RTC__)
#define SPFFT_FFT_HD __host__ __device__
#else
#define SPFFT_FFT_HD
#endif

namespace spfft::detail::gpu_fft {

// The distributed y map stores ny rows of stick offsets, one row of dense x indices,
// then ny rows of strides. Its second section can start beyond INT_MAX.
SPFFT_FFT_HD constexpr long long y_step_offset(int nx, int ny, int row, int column) {
  return (1LL + ny + row) * nx + column;
}

// cos and sin of 2 pi k / n, for any integers k and n > 0, in constant expressions (butterfly
// weights) and on the host (twiddle, Rader and chirp tables), so both use the same values. k / n
// is reduced exactly to the nearest quarter turn, so the series only sees |phi| <= pi / 4 and the
// result is within half an ulp of 1 of the exact value. Rounding the angle 2 pi k / n before
// calling cos or sin costs up to 6.7e-16 near a full turn instead.
struct SinCos {
  double c, s;
};

SPFFT_FFT_HD constexpr SinCos sincos_turns(long long k, long long n) {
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

// Half width of the zero band of the specialized backward x kernels (Band == 1).
SPFFT_FFT_HD constexpr int half_band(int n) { return (n / 16) * 4; }

// A specialization carries exactly the same stage order as the host twiddle table.
template <int... R>
struct Order {
  SPFFT_FFT_HD static constexpr int at(int stage) {
    constexpr int radices[] = {R..., 0};
    return radices[stage];
  }
};

template <int Threads, int Batch, int Stride, class Inner, class Outer = Order<>>
struct Config {
  static constexpr int threads = Threads, batch = Batch, stride = Stride;
  using order = Inner;
  using outer = Outer;
};

// Beyond a single register butterfly, finish the outer transform in shared memory.
inline constexpr int max_outer_butterfly = 16;

// Kernel parameters of one pass (see gpu/fft_kernels.cuh).
struct Shape {
  int lines;    // lines (rows, columns or sticks) to transform
  int nx;       // y pass: columns of the y map
  int ny;       // dim_y
  int ns;       // z sticks of this rank
  int pitch;    // grid plane size in complex elements; 0 for the exchange buffers of MPI plans
  int dim_x;    // grid row length in complex elements
  int lo, hi;   // zero gap [lo, hi) of the x frequencies (gap)
  bool gap;     // x: the unused x frequencies are [lo, hi)
  bool ranges;  // y and z: compressed map of gap bounds instead of a full index map
  double scale;
  const void* multiplier = nullptr;  // Forward x: one real factor per space point.
  int first_plane = 0;
  // R2C backward z: lines of the self-conjugate sticks, whose omitted values are the conjugates
  // of the values at -z. -1 if unused.
  int self_conjugate[4] = {-1, -1, -1, -1};
};

}  // namespace spfft::detail::gpu_fft
