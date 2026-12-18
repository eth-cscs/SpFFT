// SPDX-License-Identifier: BSD-3-Clause

// Kernels for FFTs too long for the shared memory of one block, only compiled at runtime. They
// follow gpu/fft_kernels.cuh in the same program, which supplies Line and stages.

namespace spfft::detail::gpu_fft {

// One stage of a multi-block FFT: each block computes Batch R-point transforms. P is the product
// of the preceding radices. For b = q P + k the block reads b + j L / R, applies W_(P R)^(j k),
// then writes q P R + j P + k. This is a Cooley-Tukey decomposition with Stockham indexing between
// launches, in natural order after the final launch. L is N or the padded Bluestein length.
//
// phase: 0 direct, 1 chirped forward, 2 spectral product and inverse, -1 a null chirped input
// that generates the normalized spectrum during setup.
template <class Spec, class C, int Axis, int N, int L, int P, int R, bool Forward,
          bool IsReal = false, bool Multiply = false>
__global__ void multi(const C* src, C* dst, const int* map, const C* roots, const C* chirp, Shape s,
                      int first_line, int phase) {
  using T = Real<C>;
  constexpr int Threads = Spec::threads, Batch = Spec::batch;
  constexpr int transforms = L / R;
  constexpr int blocks = (transforms + Batch - 1) / Batch;
  const int lane = threadIdx.x % Batch;
  const int t = threadIdx.x / Batch;
  const int local = blockIdx.x / blocks;
  const int base = (blockIdx.x % blocks) * Batch;
  const int b = base + lane;
  const int k = b % P;
  int line = first_line + local;
  const long long offset = (long long)local * L;
  // Multi-block launches flatten the y pass across planes.
  int plane = 0;
  if constexpr (Axis == 1) {
    plane = line / s.nx;
    line %= s.nx;
  }
  extern __shared__ double2 tile[];
  auto sm = reinterpret_cast<C*>(tile);
  Line<C, Axis, N, Threads, 1, false, Forward, IsReal, false, Multiply> io{
      src, dst, map, roots, sm, t, 0, line, true};
  io.set_shape(s);
  io.plane_index = plane;
  io.select_rows(s.lines);
  Line<C, 1, R, Threads, Batch, true> fft{nullptr, nullptr, nullptr, roots, sm, t, lane, 0, true};

  for (int j = t; j < R; j += Threads) {
    if (b >= transforms) {
      sm[fft.slot(j)] = C{};
      continue;
    }
    const int i = b + j * transforms;
    C a = {};
    if constexpr (P != 1) {
      a = src[offset + i];
      // Compute the inter-block twiddle without an L-element lookup table.
      double sn, cs;
      sincospi(2.0 * (j * k) / (P * R), &sn, &cs);
      a = mul(a, C{T(cs), T(sn)});
    } else if constexpr (N == L) {
      a = io.load(i);
    } else if (!src) {
      const int index = i <= L / 2 ? i : L - i;
      if (index < N) {
        a = chirp[index];
      }
    } else if (phase == 2) {
      a = mul(src[offset + i], chirp[N + i]);
      a.y = -a.y;
    } else if (i < N) {
      a = mul(io.load(i), chirp[i]);
      a.y = -a.y;
    }
    sm[fft.slot(j)] = a;
  }
  __syncthreads();
  stages<typename Spec::order, R>(fft);
  if constexpr (P == 1) {
    // First-stage results are contiguous within a subtransform.
    for (int u = threadIdx.x; u < R * Batch; u += blockDim.x) {
      const int col = u / R;
      if (base + col < transforms) {
        dst[offset + base * R + u] = sm[fft.slot(u % R) - lane + col];
      }
    }
    return;
  }
  if (b >= transforms) {
    return;
  }
  for (int j = t; j < R; j += Threads) {
    const int i = (b / P) * (P * R) + j * P + k;
    const C a = sm[fft.slot(j)];
    if constexpr (P * R != L) {
      dst[offset + i] = a;
    } else if constexpr (N == L) {
      io.store(i, a);
    } else if (phase == 1) {
      dst[offset + i] = a;
    } else if (phase == -1) {
      dst[i] = C{a.x / T(L), a.y / T(L)};
    } else if (i < N) {
      io.store(i, mul(a, chirp[i]));
    }
  }
}

}  // namespace spfft::detail::gpu_fft
