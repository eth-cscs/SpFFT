// SPDX-License-Identifier: BSD-3-Clause

// Device code of the GPU FFT: sparse 3D transforms as three passes of 1D FFTs along x, y and z,
// each fused with the scatter or gather of its pass (see gpu/fft.cpp). Compiled ahead of time for
// common lengths (gpu/fft_aot.cuh) and embedded for runtime compilation of the others, together
// with gpu/fft_multi.cuh. It includes only gpu/fft_common.hpp, which runtime compilation receives
// as a header.
//
// All FFTs use the positive exponent sign. The forward transform conjugates its input at the x
// load and its output at the z store: F(x) = conj(B(conj(x))).

#include "spfft/gpu/fft_common.hpp"

namespace spfft::detail::gpu_fft {

// Real type of the complex type C (float2 or double2).
template <class C>
struct RealOf;
template <>
struct RealOf<float2> {
  using type = float;
};
template <>
struct RealOf<double2> {
  using type = double;
};
template <class C>
using Real = typename RealOf<C>::type;

template <class C>
__device__ __forceinline__ C add(C a, C b) {
  return C{a.x + b.x, a.y + b.y};
}
template <class C>
__device__ __forceinline__ C sub(C a, C b) {
  return C{a.x - b.x, a.y - b.y};
}
template <class C>
__device__ __forceinline__ C mul(C a, C b) {
  return C{a.x * b.x - a.y * b.y, a.y * b.x + a.x * b.y};
}

// Roots of unity of radix R, cos and sin of 2 pi k / R for k = 0 .. R - 1. Butterflies bind
// them to a local constexpr variable, so they are constant operands of the unrolled code without
// depending on whether the compiler folds cos and sin calls. Clang stops folding them in the
// unrolled loops from radix 21 up and evaluates them at run time (seen on gfx942, about seven
// times as many instructions for radix 31).
template <int R>
struct UnitRoots {
  double c[R], s[R];
};

template <int R>
SPFFT_FFT_HD constexpr UnitRoots<R> unit_roots() {
  UnitRoots<R> u = {};
  for (int k = 0; k < R; ++k) {
    const SinCos v = sincos_turns(k, R);
    u.c[k] = v.c;
    u.s[k] = v.s;
  }
  return u;
}

// exp(2 pi i k / N) for 0 <= k < N at run time. As in sincos_turns, k / N is first reduced
// exactly to the nearest quarter turn, so sincospi sees |x| <= 1/4 and only that argument is
// rounded.
template <class C, int N>
__device__ __forceinline__ C root_turns(int k) {
  using T = Real<C>;
  const long long q = (8LL * k + N) / (2LL * N);
  const int r = int(4LL * k - q * N);
  T s, c;
  if constexpr (sizeof(T) == sizeof(float)) {
    sincospif(0.5f * static_cast<float>(r) / static_cast<float>(N), &s, &c);
  } else {
    sincospi(0.5 * r / N, &s, &c);
  }
  const int quadrant = int(q % 4);
  const T x = quadrant == 0 ? c : quadrant == 1 ? -s : quadrant == 2 ? -c : s;
  const T y = quadrant == 0 ? s : quadrant == 1 ? c : quadrant == 2 ? -s : -c;
  return C{x, y};
}

// Weights of the odd butterfly of radix R, indexed by h = 1 .. R / 2: cos(2 pi h / R) - base and
// sin(2 pi h / R), with base = cos(2 pi (R / 2) / R).
template <int R>
struct OddWeights {
  double base, c[R / 2 + 1], s[R / 2 + 1];
};

template <int R>
SPFFT_FFT_HD constexpr OddWeights<R> odd_weights() {
  constexpr UnitRoots<R> u = unit_roots<R>();
  OddWeights<R> w = {};
  w.base = R == 3 ? -0.5 : u.c[R / 2];
  for (int h = 0; h <= R / 2; ++h) {
    w.c[h] = u.c[h] - w.base;
    w.s[h] = u.s[h];
  }
  return w;
}

// Positive-sign DFT of length R. Split even radices recursively and pair conjugate coefficients
// for odd radices. All weights are constant expressions (unit_roots, odd_weights).
template <int R, class C>
__device__ __forceinline__ void butterfly(C* a) {
  using T = Real<C>;
  if constexpr (R == 2) {
    const C d = sub(a[0], a[1]);
    a[0] = add(a[0], a[1]);
    a[1] = d;
  } else if constexpr (R == 5) {
    // The two cosine sums differ only in the sign of sqrt(5)/4 times the difference of the
    // symmetric pairs.
    const C u = add(a[1], a[4]), v = add(a[2], a[3]);
    const C x = sub(a[1], a[4]), y = sub(a[2], a[3]);
    const C sum = add(u, v), diff = sub(u, v);
    const C m = C{a[0].x - T(0.25) * sum.x, a[0].y - T(0.25) * sum.y};
    a[0] = add(a[0], sum);
    const T r = T(0.5590169943749474241);
    const C p = C{m.x + r * diff.x, m.y + r * diff.y};
    const C q = C{m.x - r * diff.x, m.y - r * diff.y};
    constexpr UnitRoots<5> unit = unit_roots<5>();
    const T b = T(unit.s[1]), c = T(unit.s[2]);
    const C f = C{-b * x.y - c * y.y, b * x.x + c * y.x};
    const C g = C{-c * x.y + b * y.y, c * x.x - b * y.x};
    a[1] = add(p, f);
    a[4] = sub(p, f);
    a[2] = add(q, g);
    a[3] = sub(q, g);
  } else if constexpr (R == 6 || R == 10) {
    // Good-Thomas 2 x P for odd P. The even index (P + 1) j has residue j modulo P. Its partner
    // is P samples away, so no twiddles are needed.
    constexpr int P = R / 2;
    C even[P], odd[P];
#pragma unroll
    for (int j = 0; j < P; ++j) {
      const int i = ((P + 1) * j) % R;
      even[j] = add(a[i], a[(i + P) % R]);
      odd[j] = sub(a[i], a[(i + P) % R]);
    }
    butterfly<P>(even);
    butterfly<P>(odd);
#pragma unroll
    for (int k = 0; k < P; ++k) {
      a[2 * k] = even[k];
      a[(2 * k + P) % R] = odd[k];
    }
  } else if constexpr (R % 2 == 0) {
    constexpr UnitRoots<R> unit = unit_roots<R>();
    C e[R / 2], o[R / 2];
#pragma unroll
    for (int j = 0; j < R / 2; ++j) {
      e[j] = a[2 * j];
      o[j] = a[2 * j + 1];
    }
    butterfly<R / 2>(e);
    butterfly<R / 2>(o);
#pragma unroll
    for (int j = 0; j < R / 2; ++j) {
      const C w = j == 0       ? o[j]
                  : 4 * j == R ? C{-o[j].y, o[j].x}
                               : mul(o[j], C{T(unit.c[j]), T(unit.s[j])});
      a[j] = add(e[j], w);
      a[j + R / 2] = sub(e[j], w);
    }
  } else {
    // Pair j with R - j. All cosine sums share the contribution of the last cosine coefficient
    // times the sum of the pairs. Subtract it from each weight so one multiply-add per output pair
    // disappears.
    C s[R / 2], d[R / 2], sum = {};
#pragma unroll
    for (int j = 1; j <= R / 2; ++j) {
      s[j - 1] = add(a[j], a[R - j]);
      d[j - 1] = sub(a[j], a[R - j]);
      sum = add(sum, s[j - 1]);
    }
    constexpr OddWeights<R> w = odd_weights<R>();
    const C common = C{a[0].x + T(w.base) * sum.x, a[0].y + T(w.base) * sum.y};
    a[0] = add(a[0], sum);
#pragma unroll
    for (int k = 1; k <= R / 2; ++k) {
      C p = common, q = {};
#pragma unroll
      for (int j = 1; j <= R / 2; ++j) {
        const int u = (j * k) % R;
        const int h = u > R / 2 ? R - u : u;
        if (h != R / 2) {
          const T c = T(w.c[h]);
          p.x += c * s[j - 1].x;
          p.y += c * s[j - 1].y;
        }
        T b = T(w.s[h]);
        if (u > R / 2) {
          b = -b;
        }
        q.x -= b * d[j - 1].y;
        q.y += b * d[j - 1].x;
      }
      a[k] = add(p, q);
      a[R - k] = sub(p, q);
    }
  }
}

struct NoChirp {
  static constexpr int length = 0;
  static constexpr bool backward_z = false;
};

// One line of a pass: its sparse or dense input and output, and its slots in the shared tile.
//
// Axis 2 (z) lines are the sticks. Backward, they gather the sparse values (through the z map) and
// store into the grid (local plans) or the exchange buffer [z][stick] (MPI plans). Forward,
// reversed, with the sparse values scaled. Axis 1 (y) lines are the occupied x columns of a plane,
// axis 0 (x) lines the rows of the grid.
//
// SharedInput / SharedOutput: the first stage reads, the last stage writes the shared tile
// instead of global memory (convolutions, multi-block and packed real transforms).
template <class C, int Axis, int N, int Threads, int Batch, bool SharedInput = false,
          bool Forward = false, bool IsReal = false, bool SharedOutput = SharedInput,
          bool Multiply = false, class ChirpIO = NoChirp, bool PairRows = false, int Stride = N>
struct Line {
  static constexpr int length = N;
  static constexpr bool backward_z = Axis == 2 && !Forward;
  using T = Real<C>;

  const C* input;
  C* output;
  const int* map;
  const C* roots;
  C* sm;
  int t, lane, line;
  bool valid;

  // Copied from Shape (set_shape()).
  int nx = 0, ny = 0, ns = 0, pitch = 0, lo = 0, hi = 0;
  bool gap = false;
  int dim_x = 0;
  bool ranges = false;
  double scale = 1;
  const T* multiplier = nullptr;
  int self_conjugate[4] = {-1, -1, -1, -1};

  const C* spectrum = nullptr;  // only for the second FFT of a convolution
  ChirpIO* chirp_io = nullptr;
  const C* chirp = nullptr;
  bool second_row = false;
  int plane_index = 0;

  __device__ void set_shape(const Shape& s) {
    nx = s.nx;
    ny = s.ny;
    ns = s.ns;
    pitch = s.pitch;
    lo = s.lo;
    hi = s.hi;
    gap = s.gap;
    dim_x = s.dim_x;
    ranges = s.ranges;
    scale = s.scale;
    if constexpr (Multiply) multiplier = static_cast<const T*>(s.multiplier);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      self_conjugate[k] = s.self_conjugate[k];
    }
  }

  // Two Hermitian spectra A and B give two real rows from one complex inverse FFT of A + iB. An
  // unpaired final row uses B = 0.
  static constexpr bool paired = PairRows || (IsReal && Axis == 0 && !Forward && N % 2 == 1);
  __device__ void select_rows(int rows) {
    if constexpr (paired) {
      const int pairs = rows / 2 + rows % 2;
      valid = line < pairs;
      if (valid) {
        line *= 2;
        second_row = line + 1 < rows;
      } else {
        second_row = false;
      }
    }
  }

  // The z map ends with the grid plane offset of each stick (local plans). R2C backward: a
  // negative entry -1 - offset marks a stick whose mirror (x, -y) on a self-conjugate x plane is
  // omitted, and written as its conjugate.
  __device__ int plane_offset(int stick) { return map[(long long)ns * (ranges ? 3 : N) + stick]; }

  // Each axis traverses the same mapping in opposite directions. A missing frequency means a zero
  // load backward and no store forward.
  __device__ long long frequency_index(int i) {
    if constexpr (Axis == 2) {
      if (ranges) {
        const int* r = map + 3LL * line;
        if (i >= r[0] && i < r[1]) {
          return -1;
        }
        return r[2] + (i < r[0] ? i : i - r[1] + r[0]);
      }
      return map[(long long)line * N + i];
    } else if constexpr (Axis == 1) {
      if (ranges) {
        const int* r = map + 3LL * line;
        if (i >= r[0] && i < r[1]) {
          return -1;
        }
        return ((long long)plane_index * ny + i) * dim_x + r[2];
      }
      const int m = map[(long long)i * nx + line];
      if (!pitch && m >= 0) {
        // MPI blocks are plane-major, with a different stride per sender. A negative stride marks
        // the conjugate of the mirrored y frequency (R2C).
        const int step = map[y_step_offset(nx, ny, i, line)];
        if (step < 0) {
          return -2LL - m + (long long)plane_index * step;
        }
        return m + (long long)plane_index * step;
      }
      return m < 0 ? -1 : (long long)plane_index * pitch + m;
    } else {
      if (gap ? (i >= lo && i < hi) : map[i] < 0) {
        return -1;
      }
      return (long long)line * N + i;
    }
  }

  __device__ long long space_index(int i) {
    if constexpr (Axis == 2) {
      if (pitch) {
        return (long long)i * pitch + plane_offset(line);
      }
      return (long long)i * ns + line;
    } else if constexpr (Axis == 1) {
      const int x = ranges ? map[3LL * line + 2] : map[(long long)ny * nx + line];
      return ((long long)plane_index * ny + i) * dim_x + x;
    } else {
      return (long long)line * N + i;
    }
  }

  __device__ void store_stick(int stick, int z, C v) {
    if (!pitch) {
      // MPI plans reconstruct the omitted y mirrors when loading the exchange buffer.
      output[(long long)z * ns + stick] = v;
      return;
    }
    const int offset = plane_offset(stick);
    const long long plane = (long long)z * pitch;
    if constexpr (IsReal) {
      if (offset < 0) {
        // (x, y) with x = 0 or the Nyquist plane: also write the conjugate at (x, -y).
        const int xy = -1 - offset;
        const int x = xy % dim_x;
        output[plane + xy] = v;
        output[plane + pitch - (xy - x) + x] = C{v.x, -v.y};
        return;
      }
    }
    output[plane + offset] = v;
  }

  __device__ bool is_self_conjugate() const {
    return line == self_conjugate[0] || line == self_conjugate[1] || line == self_conjugate[2] ||
           line == self_conjugate[3];
  }

  __device__ C scaled(C v) const { return C{v.x * T(scale), v.y * T(scale)}; }

  __device__ C load(int i) {
    if (!valid) {
      return {};
    }
    if constexpr (IsReal && Axis == 0) {
      if constexpr (Forward) {
        const long long m = (long long)line * N + i;
        T v = reinterpret_cast<const T*>(input)[m];
        if constexpr (Multiply) v *= multiplier[m];
        T w = 0;
        if constexpr (paired) {
          if (second_row) {
            w = reinterpret_cast<const T*>(input)[m + N];
            if constexpr (Multiply) w *= multiplier[m + N];
          }
        }
        return C{v, w};
      }
      // Only x >= 0 is stored. After the y and z transforms the omitted negative x frequencies
      // are conjugates in the same row.
      const int k = i > N / 2 ? N - i : i;
      if (gap ? (k >= lo && k < hi) : map[k] < 0) {
        return {};
      }
      const long long index = (long long)line * dim_x + k;
      C v = input[index];
      if (k != i) {
        v.y = -v.y;
      }
      if constexpr (paired) {
        C b = second_row ? input[index + dim_x] : C{};
        // A self-conjugate bin must not leak an imaginary component into the other row.
        if (k == 0 || (N % 2 == 0 && k == N / 2)) v.y = b.y = 0;
        v.x += k == i ? -b.y : b.y;
        v.y += b.x;
      }
      return v;
    } else if constexpr (Forward) {
      const long long m = space_index(i);
      C v = input[m];
      if constexpr (Axis == 0) {
        if constexpr (Multiply) {
          v.x *= multiplier[m];
          v.y *= multiplier[m];
        }
        v.y = -v.y;
      }
      return v;
    } else if constexpr (Multiply && Axis == 0 && SharedOutput && !SharedInput) {
      // real_x packs consecutive samples. Keep ordinary loads on the original
      // frequency_index path below to preserve code generation for standalone FFTs.
      const long long m = (long long)line * N + i;
      const C v = input[m];
      return C{v.x * multiplier[2 * m], v.y * multiplier[2 * m + 1]};
    } else if constexpr (Axis == 2) {
      long long m = frequency_index(i);
      if constexpr (IsReal) {
        // An omitted value of a self-conjugate stick is the conjugate of the value at -z.
        if (m < 0 && is_self_conjugate()) {
          m = frequency_index(i ? N - i : 0);
          if (m >= 0) {
            const C v = input[m];
            return scaled(C{v.x, -v.y});
          }
        }
      }
      return m < 0 ? C{} : scaled(input[m]);
    } else {
      const long long m = frequency_index(i);
      if constexpr (Axis == 1) {
        if (m < -1) {
          const C v = input[-2 - m];
          return C{v.x, -v.y};
        }
      }
      return m < 0 ? C{} : input[m];
    }
  }

  // For Z = FFT(a + i b), recover FFT(a) and FFT(b) from Z[k] and conj(Z[-k]).
  __device__ void split_rows() {
    __syncthreads();
    if (!valid) return;
    for (int k = t; k < dim_x; k += Threads) {
      if (gap ? (k >= lo && k < hi) : map[k] < 0) continue;
      const C z = sm[lane * N + k];
      const C w = sm[lane * N + (k ? N - k : 0)];
      const long long index = (long long)line * dim_x + k;
      output[index] = C{T(0.5) * (z.x + w.x), T(0.5) * (z.y - w.y)};
      if (second_row) output[index + dim_x] = C{T(0.5) * (z.y + w.y), T(0.5) * (w.x - z.x)};
    }
  }

  __device__ void store(int i, C v) {
    if (!valid) {
      return;
    }
    if constexpr (IsReal && Axis == 0) {
      if constexpr (Forward) {
        if constexpr (paired) {
          sm[lane * N + i] = v;
        } else if (i <= N / 2 && (gap ? (i < lo || i >= hi) : map[i] >= 0)) {
          output[(long long)line * dim_x + i] = v;
        }
      } else {
        T* dst = reinterpret_cast<T*>(output) + (long long)line * N + i;
        *dst = v.x;
        if constexpr (paired) {
          if (second_row) {
            dst[N] = v.y;
          }
        }
      }
    } else if constexpr (IsReal && Axis == 2 && !Forward) {
      store_stick(line, i, v);
    } else if constexpr (Forward) {
      const long long m = frequency_index(i);
      if (m < 0) {
        return;
      }
      if constexpr (Axis == 2) {
        v = C{v.x * T(scale), -v.y * T(scale)};
      }
      output[m] = v;
    } else if constexpr (Axis == 2) {
      store_stick(line, i, v);
    } else {
      output[space_index(i)] = v;
    }
  }

  // Lines stored one after the other.
  static constexpr int stride = Stride;
  static constexpr int pad_every = 8;

  __device__ static int padded(int i) { return stride == N ? i : i + i / pad_every; }

  __device__ int slot(int i) {
    if constexpr (Axis == 1 || (Forward && Axis == 2)) {
      if constexpr ((N & (N - 1)) == 0 && N >= 64) {
        i ^= i >> 3;
      }
      return i * Batch + lane;
    } else if constexpr ((N & (N - 1)) == 0 && N >= 64) {
      return lane * N + (i ^ (i >> 3));
    } else {
      return lane * stride + padded(i);
    }
  }

  // Slot of value z of the given stick in the transposed tile of the backward z pass.
  __device__ static int transposed(int z, int stick) {
    if constexpr ((N & (N - 1)) == 0 && N >= 32) {
      return stick * N + (z ^ (stick & 31));
    } else {
      return stick * stride + padded(z);
    }
  }

  // Backward z: store the sticks of this block from the transposed tile, so that adjacent lanes
  // write adjacent sticks. Requires a barrier after the tile is written.
  __device__ void store_transposed() {
    const int stick = blockIdx.x * Batch + threadIdx.x % Batch;
#pragma unroll
    for (int k = 0; k < N; k += Threads) {
      const int z = threadIdx.x / Batch + k;
      if (stick < ns && z < N) {
        store_stick(stick, z, sm[transposed(z, threadIdx.x % Batch)]);
      }
    }
  }

  // Stockham autosort stage of radix R. M is the product of the preceding radices. All operands
  // are read into registers before the same shared tile is reused.
  template <int R, int M, int Offset>
  __device__ __forceinline__ void stage() {
    constexpr bool fused = ChirpIO::length != 0;
    constexpr bool transpose_z = Axis == 2 && !Forward && !fused;
    // The last stage of a fused convolution on a backward z pass also transposes, through the
    // tile of the outer line (ChirpIO).
    constexpr bool transpose_chirp = fused && ChirpIO::backward_z && !SharedOutput && M * R == N;
    constexpr int groups = (N / R + Threads - 1) / Threads;
    C v[groups][R];
#pragma unroll
    for (int g = 0; g < groups; ++g) {
      const int b = t + g * Threads;
      if (b < N / R) {
#pragma unroll
        for (int j = 0; j < R; ++j) {
          const int i = b + j * (N / R);
          C a = {};
          if constexpr (fused && M == 1 && !SharedInput) {
            if (!chirp_io->input) {
              const int k = i <= N / 2 ? i : N - i;
              if (k < ChirpIO::length) a = chirp[k];
            } else if (i < ChirpIO::length) {
              a = mul(chirp_io->load(i), chirp[i]);
              a.y = -a.y;
            }
          } else {
            a = M == 1 && !SharedInput ? load(i) : sm[slot(i)];
          }
          if constexpr (SharedInput && M == 1) {
            if (spectrum) {
              a = mul(a, spectrum[i]);
              a.y = -a.y;
            }
          }
          if (M > 1 && j > 0) {
            a = mul(a, roots[Offset + (j - 1) * M + b % M]);
          }
          v[g][j] = a;
        }
        butterfly<R>(v[g]);
      }
    }
    // A stage needs a read barrier only when it reuses its input tile.
    if constexpr ((SharedInput || M > 1) &&
                  (SharedOutput || M * R < N || transpose_z || transpose_chirp)) {
      __syncthreads();
    }
#pragma unroll
    for (int g = 0; g < groups; ++g) {
      const int b = t + g * Threads;
      if (b < N / R) {
#pragma unroll
        for (int j = 0; j < R; ++j) {
          const int i = (b / M) * M * R + b % M + j * M;
          if constexpr (transpose_chirp) {
            if (i < ChirpIO::length) {
              chirp_io->sm[ChirpIO::transposed(i, lane)] = mul(v[g][j], chirp[i]);
            }
          } else if constexpr (fused && !SharedOutput && M * R == N) {
            if (i < ChirpIO::length) chirp_io->store(i, mul(v[g][j], chirp[i]));
          } else if constexpr (SharedOutput) {
            sm[slot(i)] = v[g][j];
          } else if constexpr (M * R == N && !transpose_z) {
            store(i, v[g][j]);
          } else if constexpr (M * R == N && transpose_z) {
            sm[transposed(i, lane)] = v[g][j];
          } else {
            sm[slot(i)] = v[g][j];
          }
        }
      }
    }
    if constexpr (SharedOutput || M * R < N || transpose_z || transpose_chirp) {
      __syncthreads();
    }
    if constexpr (!SharedOutput && M * R == N && transpose_z) {
      store_transposed();
    } else if constexpr (transpose_chirp) {
      chirp_io->store_transposed();
    }
  }
};

template <class OrderType, int N, int M = 1, int Stage = 0, int Offset = 0, class F>
__device__ __forceinline__ void stages(F& line) {
  constexpr int r = OrderType::at(Stage);
  line.template stage<r, M, Offset>();
  if constexpr (M * r < N) {
    stages<OrderType, N, M * r, Stage + 1, Offset + (M == 1 ? 0 : M * (r - 1))>(line);
  }
}

// Direct Stockham FFT of length N along Axis, Batch lines per block. Band != 0 specializes the
// backward x pass for a known zero band of the frequencies (1: half_band(N) wide on both sides, 2:
// the typical wave-function band N / 4).
template <class Spec, class C, int Axis, int N, int Band, bool Forward = false, bool IsReal = false,
          bool Multiply = false>
__global__ void __launch_bounds__(Spec::threads* Spec::batch)
    stockham(const C* in, C* out, const int* map, const C* roots, Shape s) {
  constexpr int Threads = Spec::threads, Batch = Spec::batch;
  extern __shared__ double2 tile[];
  auto sm = reinterpret_cast<C*>(tile);
  const int id = threadIdx.x;
  constexpr bool interleave = Axis == 1 || (Forward && Axis == 2);
  const int t = interleave ? id / Batch : id % Threads;
  const int lane = interleave ? id % Batch : id / Threads;
  // Reverse x so the last planes written by the preceding pass are visited first by the next
  // pass, in either transform direction.
  const int block = Axis == 0 ? gridDim.x - 1 - blockIdx.x : blockIdx.x;
  const int l = block * Batch + lane;
  Line<C, Axis, N, Threads, Batch, false, Forward, IsReal, false, Multiply, NoChirp, false,
       Spec::stride>
      f{in, out, map, roots, sm, t, lane, l, l < s.lines};
  f.set_shape(s);
  f.plane_index = s.first_plane + blockIdx.y;
  f.select_rows(s.lines);
  if constexpr (Band != 0) {
    // Known zero operands in the first butterfly disappear at compile time.
    f.gap = true;
    f.lo = Band == 1 ? half_band(N) : N / 4 + 1;
    f.hi = N - (Band == 1 ? half_band(N) : N / 4);
    f.nx = (f.lo + N - f.hi + 7) / 8 * 8;
  }
  if constexpr (N == 1) {
    f.store(0, f.load(0));
  } else {
    stages<typename Spec::order, N>(f);
  }
}

// N = D * P. Each interleaved length-P transform uses two Stockham FFTs of length
// L = M / D, either P - 1 (Rader) or at least 2P - 1 (Bluestein). The D transforms
// share their twiddles, kernel and spectrum, followed by the final stage twiddles.
template <class Spec, class C, int Axis, int N, int M, int D, bool Forward = false,
          bool IsReal = false, bool Multiply = false, bool PairRows = false>
__global__ void __launch_bounds__(Spec::threads* Spec::batch)
    convolution(const C* in, C* out, const int* map, const C* roots, Shape s) {
  using T = Real<C>;
  constexpr int Threads = Spec::threads, Batch = Spec::batch;
  constexpr bool Rader = M < N;
  constexpr int P = N / D, L = M / D;
  constexpr int twiddles = L - Spec::order::at(0);
  static_assert(N % D == 0 && M % D == 0 && Threads % D == 0);
  static_assert(Rader ? L == P - 1 : L >= 2 * P - 1);
  const C* kernel = roots + twiddles;
  const C* spectrum = kernel + (Rader ? 2 * L : P);
  extern __shared__ double2 tile[];
  auto sm = reinterpret_cast<C*>(tile);
  const int id = threadIdx.x;
  constexpr bool interleave = Axis == 1 || (Forward && Axis == 2);
  const int t = interleave ? id / Batch : id % Threads;
  const int lane = interleave ? id % Batch : id / Threads;
  const int l = blockIdx.x * Batch + lane;
  // Sparse addressing and output strides use N. Only the FFT tile uses M.
  Line<C, Axis, N, Threads, Batch, false, Forward, IsReal, false, Multiply, NoChirp, PairRows> io{
      in, out, map, roots, sm, t, lane, l, l < s.lines};
  io.set_shape(s);
  io.plane_index = s.first_plane + blockIdx.y;
  io.select_rows(s.lines);
  // Forward pairs retain both halves of the spectrum until the rows are separated.
  if constexpr (PairRows && Forward) sm += Batch * N;
  // Fusing the first load and last store avoids two trips through shared memory.
  if constexpr (!Rader && D == 1) {
    Line<C, Axis, L, Threads, Batch, false, false, false, true, false, decltype(io), false,
         Spec::stride>
        first{nullptr, nullptr, nullptr, roots, sm, t, lane, 0, true};
    first.chirp_io = &io;
    first.chirp = kernel;
    stages<typename Spec::order, L>(first);
    if (!in) {
      if (lane == 0) {
        for (int i = t; i < L; i += Threads) {
          const C a = sm[first.slot(i)];
          out[i] = C{a.x / T(L), a.y / T(L)};
        }
      }
      return;
    }
    Line<C, Axis, L, Threads, Batch, true, false, false, false, false, decltype(io), false,
         Spec::stride>
        second{nullptr, nullptr, nullptr, roots, sm, t, lane, 0, true};
    second.chirp_io = &io;
    second.chirp = kernel;
    second.spectrum = spectrum;
    stages<typename Spec::order, L>(second);
    if constexpr (PairRows && Forward) io.split_rows();
    return;
  }
  const int sub = t % D;
  const int u = t / D;
  constexpr int Step = Threads / D;
  // Interleave subtransforms for coalesced reads of the decimated input.
  Line<C, D == 1 && !Rader ? Axis : 1, L, Step, Batch * D, true> fft{
      nullptr, nullptr, nullptr, roots, sm, u, interleave ? sub * Batch + lane : lane * D + sub,
      0,       true};

  // Rader reserves two extra entries per subtransform for x[0] and the DC sum.
  C* zero = Rader ? sm + Batch * M : nullptr;
  C* dc = Rader ? zero + Batch * D : nullptr;
  const C* permutation = Rader ? kernel + L : nullptr;
  if constexpr (Rader) {
    // For a primitive root g, the nonzero outputs at g^(-k) are x[0] plus
    // the cyclic convolution of x[g^j] and exp(2 pi i g^(-j) / P).
    if (in && u == 0) {
      zero[fft.lane] = io.load(sub);
    }
    for (int i = u; i < L; i += Step) {
      if (!in) {
        sm[fft.slot(i)] = kernel[i];
      } else {
        C a = io.load((i + 1) * D + sub);
        a.y = -a.y;
        sm[fft.slot(static_cast<int>(permutation[i].x))] = a;
      }
    }
  } else {
    // For positive-sign FFT F and c[k] = exp(i pi k^2 / P), compute
    // c * F(conj(F(conj(input * c)) * F(mirror(c)) / L)). A null input builds the spectrum.
    for (int i = u; i < L; i += Step) {
      C a = {};
      if (!in) {
        const int k = i <= L / 2 ? i : L - i;
        if (k < P) {
          a = kernel[k];
        }
      } else if (i < P) {
        a = mul(io.load(i * D + sub), kernel[i]);
        a.y = -a.y;
      }
      sm[fft.slot(i)] = a;
    }
  }
  __syncthreads();
  stages<typename Spec::order, L>(fft);
  if (!in) {
    if (lane == 0 && sub == 0) {
      for (int i = u; i < L; i += Step) {
        const C a = sm[fft.slot(i)];
        out[i] = C{a.x / T(L), a.y / T(L)};
      }
    }
    return;
  }
  if constexpr (Rader) {
    if (u == 0) {
      const C sum = sm[fft.slot(0)];
      dc[fft.lane] = add(zero[fft.lane], C{sum.x, -sum.y});
    }
  }
  fft.spectrum = spectrum;
  stages<typename Spec::order, L>(fft);
  if constexpr (D > max_outer_butterfly) {
    // Each lane owns one subtransform. Undo Rader's permutation before reusing
    // the tile for the remaining Stockham stages, with P already transformed.
    static_assert(Rader);
    C values[(P + Step - 1) / Step];
#pragma unroll
    for (int i = u; i < P; i += Step) {
      values[i / Step] =
          i == 0 ? dc[fft.lane]
                 : add(zero[fft.lane], sm[fft.slot(static_cast<int>(permutation[i - 1].y))]);
    }
    __syncthreads();
    Line<C, 1, N, Threads, Batch, true> outer{nullptr, nullptr, nullptr, spectrum + L, sm,
                                              t,       lane,    0,       true};
#pragma unroll
    for (int i = u; i < P; i += Step) {
      sm[outer.slot(sub * P + i)] = values[i / Step];
    }
    __syncthreads();
    stages<typename Spec::outer, N, P>(outer);
    if constexpr (decltype(io)::backward_z) {
      // Store through the transposed tile, which holds N + D values per line.
      constexpr int count = (N + Threads - 1) / Threads;
      C results[count];
#pragma unroll
      for (int k = 0; k < count; ++k) {
        const int i = t + k * Threads;
        if (i < N) results[k] = sm[outer.slot(i)];
      }
      __syncthreads();
#pragma unroll
      for (int k = 0; k < count; ++k) {
        const int i = t + k * Threads;
        if (i < N) sm[io.transposed(i, lane)] = results[k];
      }
      __syncthreads();
      io.store_transposed();
    } else {
      for (int i = t; i < N; i += Threads) {
        io.store(i, sm[outer.slot(i)]);
      }
    }
  } else {
    // The D results of index i of the P-point subtransforms: x[i + j P] for j = 0 .. D - 1.
    auto results = [&](int i, C(&v)[D]) {
#pragma unroll
      for (int j = 0; j < D; ++j) {
        fft.lane = interleave ? j * Batch + lane : lane * D + j;
        if constexpr (Rader) {
          v[j] = i == 0 ? dc[fft.lane]
                        : add(zero[fft.lane], sm[fft.slot(static_cast<int>(permutation[i - 1].y))]);
        } else {
          v[j] = sm[fft.slot(i)];
        }
        if (j > 0) {
          v[j] = mul(v[j], spectrum[L + (j - 1) * P + i]);
        }
      }
      if constexpr (D > 1) {
        butterfly<D>(v);
      }
#pragma unroll
      for (int j = 0; j < D; ++j) {
        if constexpr (!Rader) v[j] = mul(v[j], kernel[i]);
      }
    };
    if constexpr (decltype(io)::backward_z) {
      // Hold all results in registers while the tile is still read, then store them through the
      // transposed tile (N + D values per line for Rader, M >= N for Bluestein).
      constexpr int count = (P + Threads - 1) / Threads;
      C v[count][D];
#pragma unroll
      for (int k = 0; k < count; ++k) {
        const int i = t + k * Threads;
        if (i < P) results(i, v[k]);
      }
      __syncthreads();
#pragma unroll
      for (int k = 0; k < count; ++k) {
        const int i = t + k * Threads;
        if (i < P) {
#pragma unroll
          for (int j = 0; j < D; ++j) {
            sm[io.transposed(i + j * P, lane)] = v[k][j];
          }
        }
      }
      __syncthreads();
      io.store_transposed();
    } else {
      for (int i = t; i < P; i += Threads) {
        C v[D];
        results(i, v);
#pragma unroll
        for (int j = 0; j < D; ++j) {
          io.store(i + j * P, v[j]);
        }
      }
    }
  }
  if constexpr (PairRows && Forward) io.split_rows();
}

// A length-2H real transform along x through a length-H complex FFT. The real and imaginary
// lanes carry the even and odd samples. The grid holds only the nonnegative x frequencies, with a
// separate Nyquist slot when requested.
template <class Spec, class C, int H, bool Forward, bool Multiply = false>
__global__ void __launch_bounds__(Spec::threads* Spec::batch)
    real_x(const C* in, C* out, const int* map, const C* roots, Shape s) {
  using T = Real<C>;
  constexpr int Threads = Spec::threads, Batch = Spec::batch;
  const C* split = roots + H - Spec::order::at(0);
  extern __shared__ double2 tile[];
  auto sm = reinterpret_cast<C*>(tile);
  const int t = threadIdx.x % Threads, lane = threadIdx.x / Threads;
  const int row = (gridDim.x - 1 - blockIdx.x) * Batch + lane;
  // Forward reads packed samples in the first butterfly and leaves the spectrum in shared memory.
  // Backward starts with a shared spectrum and writes the final butterfly directly into the real
  // output.
  Line<C, 0, H, Threads, Batch, !Forward, false, false, Forward, Multiply, NoChirp, false,
       Spec::stride>
      fft{in, out, nullptr, roots, sm, t, lane, row, row < s.lines};
  if constexpr (Multiply) fft.multiplier = static_cast<const T*>(s.multiplier);
  fft.lo = H;
  fft.hi = H;
  fft.gap = true;
  auto active = [&](int k) { return s.gap ? (k < s.lo || k >= s.hi) : map[k] >= 0; };
  const long long freq = (long long)row * s.dim_x;
  if constexpr (!Forward) {
    for (int k = t; k < H; k += Threads) {
      C v = {};
      if (row < s.lines) {
        // Double the even and odd spectra to retain the unnormalized 2H scale.
        const C a = active(k) ? in[freq + k] : C{};
        C b = active(H - k) ? in[freq + H - k] : C{};
        if (k == 0) {
          v = C{a.x + b.x, a.x - b.x};
        } else {
          b.y = -b.y;
          const C d = mul(split[k], sub(a, b));
          v = add(add(a, b), C{-d.y, d.x});
        }
      }
      sm[fft.slot(k)] = v;
    }
    __syncthreads();
  }
  stages<typename Spec::order, H>(fft);
  if constexpr (!Forward) {
    return;
  }
  if (row >= s.lines) {
    return;
  }
  // The forward row stride ends at the last active frequency. Split only this prefix, skipping
  // any holes in an irregular frequency map.
  if (t == 0 && active(H)) {
    const C dc = sm[fft.slot(0)];
    out[freq + H] = C{dc.x - dc.y, T(0)};
  }
  const int end = s.dim_x < H ? s.dim_x : H;
  for (int k = t; k < end; k += Threads) {
    if (!s.gap && map[k] < 0) {
      continue;
    }
    const C a = sm[fft.slot(k)];
    C b = sm[fft.slot(k ? H - k : 0)];
    b.y = -b.y;
    const C d = mul(split[k], sub(a, b));
    const C v = add(add(a, b), C{d.y, -d.x});
    out[freq + k] = C{T(0.5) * v.x, T(0.5) * v.y};
  }
}

}  // namespace spfft::detail::gpu_fft
