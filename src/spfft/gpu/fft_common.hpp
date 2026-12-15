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

// Radices of a Stockham FFT of length n, in stage order. The same order drives the host twiddle
// table and both compilers. remainder != 1 if n has a prime factor greater than 31.
struct Factors {
  int radix[32]{};
  int count = 0;
  int remainder;

  SPFFT_FFT_HD constexpr explicit Factors(int n) : remainder(n) {
#ifdef __HIP_PLATFORM_AMD__
    // AMD GPUs: orders measured on an MI300A, up to 19% faster overall. Fewer stages and, for 270
    // and 360, fewer idle lanes in the 64-wide wavefronts of the x pass.
    const int amd_order[][5] = {{270, 5, 6, 3, 3}, {360, 6, 10, 6, 0}, {400, 8, 10, 5, 0}};
    for (const auto& order : amd_order) {
      if (order[0] == n) {
        for (int k = 1; k < 5 && order[k] != 0; ++k) {
          radix[count++] = order[k];
        }
        remainder = 1;
        return;
      }
    }
#endif
    // The odd butterfly pairs conjugate coefficients for any odd radix. Take the
    // largest prime first so the widest butterfly needs no stage twiddles.
    constexpr int primes[] = {31, 29, 23, 19, 17, 13, 11};
    for (int r : primes) {
      while (remainder % r == 0) {
        radix[count++] = r;
        remainder /= r;
      }
    }
    // Equal radices keep every lane busy in all three convolution stages.
    if (n == 729 || n == 1000 || n == 1728) {
      const int r = n == 729 ? 9 : n == 1000 ? 10 : 12;
      radix[count++] = r;
      radix[count++] = r;
      radix[count++] = r;
      remainder = 1;
      return;
    }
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

// Shared memory elements per line of a single-block transform of length n whose lines are stored
// one after the other (x, z backward). The first Stockham stage of radix R stores with a stride of
// R values: for 16-byte values, a gcd(R, 8)-way bank conflict. Lengths of a first radix 4 or 8
// (other than powers of two, which use an XOR swizzle) are padded by one value every 128 bytes,
// which removes it. Elsewhere the padding costs more (registers, occupancy) than it saves.
SPFFT_FFT_HD constexpr int line_stride(int n, int complex_bytes) {
#ifdef __HIP_PLATFORM_AMD__
  // AMD GPUs: the padding was slower than the bank conflicts it removes.
  (void)complex_bytes;
  return n;
#endif
  if (complex_bytes != 16 || (n & (n - 1)) == 0 || Factors(n).radix[0] % 4 != 0) {
    return n;
  }
  return n + n / 8;
}

// Bound the search for alternative decompositions to tiles of at most 32 KiB in FP64.
inline constexpr int max_convolution_tile = 2048;

// Launch geometry of a single-block transform of length n along axis (0: x, 1: y, 2: z) of
// complex values of complex_bytes bytes: threads per line and lines per block. Identical for
// precompiled and runtime-compiled kernels.
struct Geometry {
  int threads, batch;

  // All axes and precisions share the same thread count and Bluestein split.
  SPFFT_FFT_HD static constexpr int threads_per_line(int n) {
    int threads = 1;
    const Factors factors(n);
    const int first = factors.radix[0];
    // With a leading radix 7, n / 7 threads leave a partial second group for radix 6 and a
    // partial third for radix 3. n / 6 covers them exactly.
    const bool mix76 = first == 7 && n % 6 == 0;
    if (n > 1) {
      threads = n / (mix76 ? 6 : first);
    }
    if (first >= 11) {
      // A wide first butterfly needs few threads. Allow enough for the smaller
      // stages without leaving idle lanes on prime lengths and prime squares.
      for (int i = 1; i < factors.count; ++i) {
        const int r = factors.radix[i];
        const int needed = n / (r < 8 ? 8 : r);
        if (threads < needed) {
          threads = needed;
        }
      }
    }
    return threads > 1024 ? 1024 : threads;
  }

  // Split convolutions schedule independent subtransforms. For a wide prime stage,
  // using one thread per butterfly keeps all lanes busy in both convolution FFTs.
  SPFFT_FFT_HD static constexpr int convolution_threads(int n, int radix) {
    if (radix == 1 || n > max_convolution_tile) return threads_per_line(n);
    const int first = Factors(n / radix).radix[0];
    return first >= 11 ? n / first : radix * threads_per_line(n / radix);
  }

  SPFFT_FFT_HD constexpr Geometry(int axis, int n, int complex_bytes)
      : Geometry(axis, n, complex_bytes, 1, n) {}

  // The FFT tile is shorter than the transform for Rader and longer for Bluestein.
  SPFFT_FFT_HD constexpr Geometry(int axis, int n, int complex_bytes, int radix,
                                  int transform_length)
      : threads(convolution_threads(n, radix)), batch(1) {
    const bool rader = n < transform_length;
    // With n / 11 threads, a radix-8 stage would leave its second group of lanes
    // three-eighths full. With a radix-5 stage, both counts leave partial groups,
    // and n / 11 was faster backward on a GH200 (880 = 11 x 8 x 5 x 2).
    if (rader && radix == 1 && Factors(n).radix[0] == 11 && (n % 8 != 0 || n % 5 == 0)) {
      threads = n / Factors(n).radix[0];
    }
#ifndef __HIP_PLATFORM_AMD__
    // For 31 x 16 and 31 x 32, one thread per radix-31 butterfly keeps the
    // expensive first stage full and avoids register spills in large FP64 blocks.
    if (radix == 1 && !rader && (n == 31 * 16 || n == 31 * 32)) {
      threads = n / 31;
    }
#endif
    const int target = axis == 0 || n <= 128 ? 128 : 256;
    if (threads < target) {
      batch = target / threads;
    }
    // Wide butterflies use more registers and shared memory per thread.
    if (Factors(n).radix[0] >= 11) {
      const int max_batch = 32 * 1024 / (n * complex_bytes);
      if (batch > max_batch) {
        batch = max_batch > 0 ? max_batch : 1;
      }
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
#ifndef __HIP_PLATFORM_AMD__
    // (AMD GPUs: one row would leave half of a 64-wide wavefront idle.)
    // Two radix-23 stages also benefit from a single row per warp in FP64.
    if (axis == 0 && ((threads >= 28 && threads <= 32) || (complex_bytes == 16 && n == 23 * 23))) {
      batch = 1;
    }
#endif
    if (axis != 0 && batch == 5 && threads >= 32) {
      batch = 4;
    }
    if (axis == 1 && threads > 25 && threads < 32) {
      batch = 4;
    }
    // The y and z passes access the grid with a stride: each block reads and writes batch
    // adjacent values per grid row. Keep that at least 64 bytes (more was slower on a GH200),
    // while the block stays within 1024 threads and 64 KiB of shared memory.
#ifdef __HIP_PLATFORM_AMD__
    // AMD GPUs (128-byte cache lines): 128 bytes for y, eight values for z.
    const int min_row_bytes = axis == 1 ? 128 : 8 * complex_bytes;
#else
    // Two 81-thread lines improve occupancy for length-729 Bluestein tiles
    // on GH200. Direct FP32 inverse transforms benefit from the wider batch.
    if (axis != 0 && n == 729 && (complex_bytes == 16 || n > transform_length)) {
      batch = 2;
      return;
    }
    constexpr int min_row_bytes = 64;
#endif
    // Each Rader subtransform saves x[0] and the DC value alongside the tile.
    const int tile = rader ? n + 2 * radix : line_stride(n, complex_bytes);
    if (axis != 0 && batch * complex_bytes < min_row_bytes) {
      const int wide = min_row_bytes / complex_bytes;
      if (wide * threads <= 1024 && tile * wide * complex_bytes <= 64 * 1024) {
        batch = wide;
      }
    }
  }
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
