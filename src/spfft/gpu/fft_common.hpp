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

// Radices of a Stockham FFT of length n, in stage order. The same order drives the host twiddle
// table and both compilers. remainder != 1 if n has a prime factor greater than 7.
struct Factors {
  int radix[32]{};
  int count = 0;
  int remainder;

  SPFFT_FFT_HD constexpr explicit Factors(int n) : remainder(n) {
    // 250 = 10 x 5 x 5: fuse the radix-2 stage with a radix-5 stage.
    if (n == 250) {
      radix[count++] = 10;
      remainder /= 10;
    }
    for (int r = 8; r >= 2; --r) {
      while (remainder % r == 0) {
        // Leave 6^3 to three radix-6 stages. Taking 8 here would require three more radix-3
        // stages and an extra shared-memory exchange.
        if (r == 8 && remainder == 6 * 6 * 6) {
          break;
        }
        radix[count++] = r;
        remainder /= r;
      }
    }
    if (count > 2) {
      const int tmp = radix[1];
      radix[1] = radix[count - 1];
      radix[count - 1] = tmp;
    }
  }
};

// Half width of the zero band of the specialized backward x kernels (Band == 1).
SPFFT_FFT_HD constexpr int half_band(int n) { return (n / 16) * 4; }

// Launch geometry of a single-block transform of length n along axis (0: x, 1: y, 2: z): threads
// per line and lines per block. Identical for precompiled and runtime-compiled kernels.
struct Geometry {
  int threads, batch;

  SPFFT_FFT_HD constexpr Geometry(int axis, int n) : threads(1), batch(1) {
    const int first = Factors(n).radix[0];
    // With a leading radix 7, n / 7 threads leave a partial second group for radix 6 and a
    // partial third for radix 3. n / 6 covers them exactly.
    const bool mix76 = first == 7 && n % 6 == 0;
    if (n > 1) {
      threads = n / (mix76 ? 6 : first);
    }
    if (threads > 1024) {
      threads = 1024;
    }
    const int target = axis == 0 || n <= 128 ? 128 : 256;
    if (threads < target) {
      batch = target / threads;
    }
    // Keep x close to a whole number of warps (63 or 108 threads) and group eight adjacent
    // columns in the strided passes.
    if (n == 126 || n == 216) {
      batch = axis == 0 ? 3 : 8;
    }
    if (n == 250 && axis != 0) {
      batch = 8;
    }
    // Keep x blocks short: one warp for a warp-sized row. For y and z prefer multiples of four
    // adjacent columns for aligned transfers.
    if (axis == 0 && threads >= 28 && threads <= 32) {
      batch = 1;
    }
    if (axis != 0 && batch == 5 && threads >= 32) {
      batch = 4;
    }
    if (axis == 1 && threads > 25 && threads < 32) {
      batch = 4;
    }
  }
};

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
  int first_plane = 0;
  // R2C backward z: lines of the self-conjugate sticks, whose omitted values are the conjugates
  // of the values at -z. -1 if unused.
  int self_conjugate[4] = {-1, -1, -1, -1};
};

}  // namespace spfft::detail::gpu_fft
