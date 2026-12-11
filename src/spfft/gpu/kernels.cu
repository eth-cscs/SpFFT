// SPDX-License-Identifier: BSD-3-Clause

#include "spfft/gpu/cufft_fastdiv.hpp"
#include "spfft/gpu/kernels.hpp"

#include "spfft/gpu/runtime.hpp"

#if defined(SPFFT_CUDA)
#include <cuda_runtime.h>
#elif defined(SPFFT_ROCM)
#include <hip/hip_runtime.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace spfft::detail::gpu_kernels {

namespace {

template <typename T>
struct GpuComplexTraits;

template <>
struct GpuComplexTraits<float> {
  using type = float2;
};

template <>
struct GpuComplexTraits<double> {
  using type = double2;
};

template <typename T>
using GpuComplex = typename GpuComplexTraits<T>::type;

constexpr int kBlockSize = 256;
constexpr int kBlockSizeSmall = 128;
constexpr int kMaxBlocks1D = 65535;
constexpr int kGridSizeMedium = 4320;
constexpr int kFillTile = 32;
constexpr int kFillRows = 8;
static_assert(kFillTile % kFillRows == 0);
constexpr int kStickFftThreads = 64;
constexpr int kStickFftMinBlocks = 16;  // CUDA only

// ceil(n / d) for n > 0, d > 0, without overflowing n + d - 1.
[[nodiscard]] constexpr std::int32_t ceil_div(std::int32_t n, std::int32_t d) noexcept {
  return (n - 1) / d + 1;
}

inline int blocks_1d(std::int64_t n, int block_size = kBlockSize, int max_blocks = kMaxBlocks1D) {
  if (n <= 0) {
    return 0;
  }
  const std::int64_t b = (n + block_size - 1) / block_size;
  return static_cast<int>(std::min<std::int64_t>(b, max_blocks));
}

// Box map layout is [by][bx][bz] (z fastest like values along a stick).
__host__ __device__ inline std::int64_t box_map_index(const BoxAxis& ax, const BoxAxis& az,
                                                      std::int32_t bx, std::int32_t by,
                                                      std::int32_t bz) {
  return (static_cast<std::int64_t>(by) * ax.nb + bx) * az.nb + bz;
}

template <typename T>
__device__ inline GpuComplex<T> map_value(std::int32_t m, const GpuComplex<T>* __restrict__ src,
                                          std::int64_t stride, std::int64_t offset) {
  GpuComplex<T> v;
  if (m == -1) {
    v.x = T{0};
    v.y = T{0};
  } else if (m >= 0) {
    v = src[static_cast<std::int64_t>(m) * stride + offset];
  } else {
    v = src[(-static_cast<std::int64_t>(m) - 2) * stride + offset];  // m = -(i + 2), as int64
    v.y = -v.y;
  }
  return v;
}

__global__ void scatter_box_map_kernel(std::int32_t num_elements,
                                       const std::int32_t* __restrict__ elem_stick,
                                       const std::int32_t* __restrict__ elem_z,
                                       const std::int64_t* __restrict__ sticks_row_major,
                                       std::int32_t dim_x_freq, BoxAxis ax, BoxAxis ay, BoxAxis az,
                                       std::int32_t skip_x0, std::int32_t skip_x1,
                                       std::int32_t* __restrict__ box_map) {
  // 64-bit index: the stride added to an index below num_elements can exceed INT32_MAX.
  for (std::int64_t i = static_cast<std::int64_t>(threadIdx.x) +
                        static_cast<std::int64_t>(blockIdx.x) * blockDim.x;
       i < num_elements; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const std::int64_t xy = sticks_row_major[elem_stick[i]];
    const std::int32_t y = static_cast<std::int32_t>(xy / dim_x_freq);
    const std::int32_t x =
        static_cast<std::int32_t>(xy - static_cast<std::int64_t>(y) * dim_x_freq);
    if (x == skip_x0 || x == skip_x1) {
      continue;
    }
    const std::int32_t z = elem_z[i];
    box_map[box_map_index(ax, az, ax.box(x), ay.box(y), az.box(z))] = static_cast<std::int32_t>(i);
  }
}

__global__ void write_x_plane_kernel(BoxAxis ax, BoxAxis ay, BoxAxis az, std::int32_t dim_z,
                                     std::int32_t x, const std::int32_t* __restrict__ plane,
                                     std::int32_t* __restrict__ box_map) {
  const std::int64_t n = static_cast<std::int64_t>(ay.nb) * az.nb;
  const std::int32_t bx = ax.box(x);
  for (std::int64_t i = static_cast<std::int64_t>(threadIdx.x) +
                        static_cast<std::int64_t>(blockIdx.x) * blockDim.x;
       i < n; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const std::int32_t bz = static_cast<std::int32_t>(i % az.nb);
    const std::int32_t by = static_cast<std::int32_t>(i / az.nb);
    box_map[box_map_index(ax, az, bx, by, bz)] =
        plane[static_cast<std::int64_t>(ay.storage(by)) * dim_z + az.storage(bz)];
  }
}

// Offsets of the blocks of a launch of a tiled box kernel (launch_tiled): the grid has one block
// per x tile, per second-axis tile and per y index, in launches of at most kMaxBlocks1D blocks
// along gridDim.y and gridDim.z.
struct TileGridOffset {
  std::int32_t tile = 0;  // first second-axis tile of the launch
  std::int32_t y = 0;     // first y index of the launch
};

// Launches launch(blocks, offset) to cover x_tiles * tiles * ny blocks, checking each launch.
template <typename Launch>
void launch_tiled(std::int32_t x_tiles, std::int32_t tiles, std::int32_t ny, const char* kernel,
                  Launch&& launch) {
  // 64-bit: the last step may pass INT32_MAX.
  for (std::int64_t y = 0; y < ny; y += kMaxBlocks1D) {
    for (std::int64_t tile = 0; tile < tiles; tile += kMaxBlocks1D) {
      const dim3 blocks(static_cast<unsigned>(x_tiles),
                        static_cast<unsigned>(std::min<std::int64_t>(tiles - tile, kMaxBlocks1D)),
                        static_cast<unsigned>(std::min<std::int64_t>(ny - y, kMaxBlocks1D)));
      launch(blocks, TileGridOffset{static_cast<std::int32_t>(tile), static_cast<std::int32_t>(y)});
      gpu_check_last_error(kernel);
    }
  }
}

// Local backward fill: tiled 32x32 (x, z) transpose per y slice through shared memory.
template <typename T>
__global__ void __launch_bounds__(kFillTile* kFillRows)
    fill_box_kernel(TileGridOffset off, BoxAxis ax, BoxAxis ay, BoxAxis az,
                    const std::int32_t* __restrict__ box_map,
                    const GpuComplex<T>* __restrict__ values, GpuComplex<T>* __restrict__ grid,
                    bool apply_scaling, T scale) {
  // +1 padding prevents shared memory bank conflicts on the column read during the write phase.
  __shared__ GpuComplex<T> tile[kFillTile][kFillTile + 1];  // [x][z]
  const std::int32_t bx0 = static_cast<std::int32_t>(blockIdx.x) * kFillTile;
  const std::int32_t bz0 = (off.tile + static_cast<std::int32_t>(blockIdx.y)) * kFillTile;
  const std::int32_t by = off.y + static_cast<std::int32_t>(blockIdx.z);

  // All map entries of a thread are loaded before all its values, so that the loads of the
  // kFillTile / kFillRows rows are in flight together instead of one dependent pair at a time.
  constexpr std::int32_t kRowsPerThread = kFillTile / kFillRows;
  const std::int32_t bz = bz0 + static_cast<std::int32_t>(threadIdx.x);
  if (bz < az.nb) {
    std::int32_t m[kRowsPerThread];
#pragma unroll
    for (std::int32_t r = 0; r < kRowsPerThread; ++r) {
      const std::int32_t tx = static_cast<std::int32_t>(threadIdx.y) + r * kFillRows;
      m[r] = bx0 + tx < ax.nb ? box_map[box_map_index(ax, az, bx0 + tx, by, bz)] : -1;
    }
    GpuComplex<T> v[kRowsPerThread];
#pragma unroll
    for (std::int32_t r = 0; r < kRowsPerThread; ++r) {
      v[r] = map_value<T>(m[r], values, 1, 0);
    }
#pragma unroll
    for (std::int32_t r = 0; r < kRowsPerThread; ++r) {
      if (apply_scaling) {
        v[r].x *= scale;
        v[r].y *= scale;
      }
      tile[static_cast<std::int32_t>(threadIdx.y) + r * kFillRows][threadIdx.x] = v[r];
    }
  }
  __syncthreads();

  const std::int32_t bx = bx0 + static_cast<std::int32_t>(threadIdx.x);
  if (bx >= ax.nb) {
    return;
  }
  const std::int64_t row = static_cast<std::int64_t>(ay.storage(by)) * ax.n + ax.storage(bx);
  const std::int64_t plane_size = static_cast<std::int64_t>(ay.n) * ax.n;
  for (std::int32_t tz = static_cast<std::int32_t>(threadIdx.y); tz < kFillTile && bz0 + tz < az.nb;
       tz += kFillRows) {
    grid[static_cast<std::int64_t>(az.storage(bz0 + tz)) * plane_size + row] =
        tile[threadIdx.x][tz];
  }
}

// Local forward gather, the inverse of fill_box_kernel: tiled 32x32 (x, z) transpose per y slice.
// The box map tile is read first (coalesced along z), so that only the grid entries with a value
// are read (coalesced along x); the values of the entries m >= 0 (conjugate and zero entries are
// not outputs) are written coalesced along z.
template <typename T>
__global__ void __launch_bounds__(kFillTile* kFillRows)
    compress_box_kernel(TileGridOffset off, BoxAxis ax, BoxAxis ay, BoxAxis az,
                        const std::int32_t* __restrict__ box_map,
                        const GpuComplex<T>* __restrict__ grid, GpuComplex<T>* __restrict__ values,
                        bool apply_scaling, T scale) {
  // +1 padding prevents shared memory bank conflicts on the column accesses.
  __shared__ std::int32_t map[kFillTile][kFillTile + 1];    // [x][z]
  __shared__ GpuComplex<T> tile[kFillTile][kFillTile + 1];  // [z][x]
  const std::int32_t bx0 = static_cast<std::int32_t>(blockIdx.x) * kFillTile;
  const std::int32_t bz0 = (off.tile + static_cast<std::int32_t>(blockIdx.y)) * kFillTile;
  const std::int32_t by = off.y + static_cast<std::int32_t>(blockIdx.z);
  const std::int32_t nx = min(kFillTile, ax.nb - bx0);
  const std::int32_t nz = min(kFillTile, az.nb - bz0);
  const auto tid = static_cast<std::int32_t>(threadIdx.x);

  // The loads of the kFillTile / kFillRows rows of a thread are issued together (as in
  // fill_box_kernel).
  constexpr std::int32_t kRowsPerThread = kFillTile / kFillRows;
  const auto ty = static_cast<std::int32_t>(threadIdx.y);
  bool any = false;
  if (tid < nz) {
    std::int32_t m[kRowsPerThread];
#pragma unroll
    for (std::int32_t r = 0; r < kRowsPerThread; ++r) {
      const std::int32_t tx = ty + r * kFillRows;
      m[r] = tx < nx ? box_map[box_map_index(ax, az, bx0 + tx, by, bz0 + tid)] : -1;
    }
#pragma unroll
    for (std::int32_t r = 0; r < kRowsPerThread; ++r) {
      map[ty + r * kFillRows][tid] = m[r];
      any = any || m[r] >= 0;
    }
  }
  if (!__syncthreads_or(any)) {
    return;
  }

  if (tid < nx) {
    const std::int64_t row =
        static_cast<std::int64_t>(ay.storage(by)) * ax.n + ax.storage(bx0 + tid);
    const std::int64_t plane_size = static_cast<std::int64_t>(ay.n) * ax.n;
    GpuComplex<T> v[kRowsPerThread];
#pragma unroll
    for (std::int32_t r = 0; r < kRowsPerThread; ++r) {
      const std::int32_t tz = ty + r * kFillRows;
      if (tz < nz && map[tid][tz] >= 0) {
        v[r] = grid[static_cast<std::int64_t>(az.storage(bz0 + tz)) * plane_size + row];
      }
    }
#pragma unroll
    for (std::int32_t r = 0; r < kRowsPerThread; ++r) {
      const std::int32_t tz = ty + r * kFillRows;
      if (tz < nz && map[tid][tz] >= 0) {
        tile[tz][tid] = v[r];
      }
    }
  }
  __syncthreads();

  if (tid < nz) {
    for (std::int32_t tx = static_cast<std::int32_t>(threadIdx.y); tx < nx; tx += kFillRows) {
      const std::int32_t m = map[tx][tid];
      if (m >= 0) {
        GpuComplex<T> v = tile[tid][tx];
        if (apply_scaling) {
          v.x *= scale;
          v.y *= scale;
        }
        values[m] = v;
      }
    }
  }
}

template <typename T>
__global__ void compress_kernel(std::int32_t num_elements,
                                const std::int64_t* __restrict__ grid_index,
                                const GpuComplex<T>* __restrict__ grid,
                                GpuComplex<T>* __restrict__ output, bool apply_scaling, T scale) {
  // 64-bit index: the stride added to an index below num_elements can exceed INT32_MAX.
  for (std::int64_t i = static_cast<std::int64_t>(threadIdx.x) +
                        static_cast<std::int64_t>(blockIdx.x) * blockDim.x;
       i < num_elements; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    GpuComplex<T> v = grid[grid_index[i]];
    if (apply_scaling) {
      v.x *= scale;
      v.y *= scale;
    }
    output[i] = v;
  }
}

template <typename T>
__global__ void real_to_complex_kernel(std::int64_t n, const T* __restrict__ input,
                                       GpuComplex<T>* __restrict__ output) {
  for (std::int64_t i = static_cast<std::int64_t>(threadIdx.x) +
                        static_cast<std::int64_t>(blockIdx.x) * blockDim.x;
       i < n; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    GpuComplex<T> v;
    v.x = input[i];
    v.y = T{0};
    output[i] = v;
  }
}

template <typename T>
__global__ void complex_to_real_kernel(std::int64_t n, const GpuComplex<T>* __restrict__ input,
                                       T* __restrict__ output) {
  for (std::int64_t i = static_cast<std::int64_t>(threadIdx.x) +
                        static_cast<std::int64_t>(blockIdx.x) * blockDim.x;
       i < n; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    output[i] = input[i].x;
  }
}

// Distributed backward: fill local sticks' z boxes through stick_map [num_local_sticks][az.nb].
template <typename T>
__global__ void fill_sticks_kernel(BoxAxis az, std::int64_t n,
                                   const std::int32_t* __restrict__ stick_map,
                                   const GpuComplex<T>* __restrict__ values,
                                   GpuComplex<T>* __restrict__ sticks, bool apply_scaling,
                                   T scale) {
  for (std::int64_t i = static_cast<std::int64_t>(threadIdx.x) +
                        static_cast<std::int64_t>(blockIdx.x) * blockDim.x;
       i < n; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const std::int64_t stick = i / az.nb;
    const std::int32_t bz = static_cast<std::int32_t>(i - stick * az.nb);
    GpuComplex<T> v = map_value<T>(stick_map[i], values, 1, 0);
    if (apply_scaling) {
      v.x *= scale;
      v.y *= scale;
    }
    sticks[stick * az.n + az.storage(bz)] = v;
  }
}

// Distributed backward z stage fused into one kernel (see launch_backward_z_fused): each block
// transforms up to `sticks_per_block` sticks with a mixed-radix Stockham FFT in shared memory
// (two ping-pong buffers). Divisions by runtime values go through CufftFastDiv.
struct StickFftParams {
  std::int32_t num_stages = 0;
  std::int32_t sticks_per_block = 1;
  std::int32_t radix[kStickFftMaxStages] = {};
  CufftFastDiv n_div;                             // by the stick length
  CufftFastDiv m_div[kStickFftMaxStages];         // by the butterflies per stick, n / radix
  CufftFastDiv ns_div[kStickFftMaxStages];        // by the product of the radices before the stage
  std::int32_t tw_step[kStickFftMaxStages] = {};  // twiddle step, n / (ns * radix)
};

// cos / sin of 2 pi k / R.
template <int R>
__device__ constexpr double stick_fft_root_re(int k) {
  if constexpr (R == 3) {
    return k == 0 ? 1.0 : -0.5;
  } else {
    return k == 0 ? 1.0 : (k == 1 || k == 4) ? 0.30901699437494742410 : -0.80901699437494742410;
  }
}
template <int R>
__device__ constexpr double stick_fft_root_im(int k) {
  if constexpr (R == 3) {
    return k == 0 ? 0.0 : k == 1 ? 0.86602540378443864676 : -0.86602540378443864676;
  } else {
    constexpr double s1 = 0.95105651629515357212;
    constexpr double s2 = 0.58778525229247312917;
    return k == 0 ? 0.0 : k == 1 ? s1 : k == 2 ? s2 : k == 3 ? -s2 : -s1;
  }
}

template <int R, typename T>
__device__ inline void stick_fft_stage(std::int32_t n, std::int32_t total, CufftFastDiv m_div,
                                       CufftFastDiv ns_div, std::int32_t tw_step,
                                       const GpuComplex<T>* __restrict__ in,
                                       GpuComplex<T>* __restrict__ out,
                                       const GpuComplex<T>* __restrict__ twiddles) {
  const std::int32_t m = static_cast<std::int32_t>(m_div.n);
  const std::int32_t ns = static_cast<std::int32_t>(ns_div.n);
  for (std::int32_t b = static_cast<std::int32_t>(threadIdx.x); b < total;
       b += static_cast<std::int32_t>(blockDim.x)) {
    const auto g = static_cast<std::int32_t>(m_div.div32(static_cast<std::uint32_t>(b)));
    const std::int32_t j = b - g * m;
    const auto q = static_cast<std::int32_t>(ns_div.div32(static_cast<std::uint32_t>(j)));
    const std::int32_t k0 = j - q * ns;
    const GpuComplex<T>* src = in + g * n + j;
    GpuComplex<T> v[R];
#pragma unroll
    for (int l = 0; l < R; ++l) {
      v[l] = src[l * m];
    }
    if (ns > 1) {
#pragma unroll
      for (int l = 1; l < R; ++l) {
        const GpuComplex<T> w = twiddles[k0 * l * tw_step];
        const T re = v[l].x * w.x - v[l].y * w.y;
        v[l].y = v[l].x * w.y + v[l].y * w.x;
        v[l].x = re;
      }
    }
    GpuComplex<T> y[R];
    if constexpr (R == 2) {
      y[0] = {v[0].x + v[1].x, v[0].y + v[1].y};
      y[1] = {v[0].x - v[1].x, v[0].y - v[1].y};
    } else if constexpr (R == 4) {
      // exp(2 pi i / 4) = i
      const GpuComplex<T> a = {v[0].x + v[2].x, v[0].y + v[2].y};
      const GpuComplex<T> c = {v[0].x - v[2].x, v[0].y - v[2].y};
      const GpuComplex<T> e = {v[1].x + v[3].x, v[1].y + v[3].y};
      const GpuComplex<T> d = {v[1].x - v[3].x, v[1].y - v[3].y};
      y[0] = {a.x + e.x, a.y + e.y};
      y[2] = {a.x - e.x, a.y - e.y};
      y[1] = {c.x - d.y, c.y + d.x};  // c + i d
      y[3] = {c.x + d.y, c.y - d.x};  // c - i d
    } else {
#pragma unroll
      for (int k = 0; k < R; ++k) {
        GpuComplex<T> acc = v[0];
#pragma unroll
        for (int l = 1; l < R; ++l) {
          const T wr = static_cast<T>(stick_fft_root_re<R>((k * l) % R));
          const T wi = static_cast<T>(stick_fft_root_im<R>((k * l) % R));
          acc.x += v[l].x * wr - v[l].y * wi;
          acc.y += v[l].x * wi + v[l].y * wr;
        }
        y[k] = acc;
      }
    }
    GpuComplex<T>* dst = out + g * n + q * ns * R + k0;
#pragma unroll
    for (int k = 0; k < R; ++k) {
      dst[k * ns] = y[k];
    }
  }
}

// The second __launch_bounds__ argument means minimum blocks per SM on CUDA, but minimum waves
// per execution unit on HIP.
#if defined(SPFFT_CUDA)
#define SPFFT_STICK_FFT_LAUNCH_BOUNDS __launch_bounds__(kStickFftThreads, kStickFftMinBlocks)
#else
#define SPFFT_STICK_FFT_LAUNCH_BOUNDS __launch_bounds__(kStickFftThreads)
#endif

template <typename T>
__global__ void SPFFT_STICK_FFT_LAUNCH_BOUNDS backward_z_fused_kernel(
    BoxAxis az, std::int32_t num_local_sticks, StickFftParams params,
    const std::int32_t* __restrict__ stick_map, const GpuComplex<T>* __restrict__ twiddles,
    const std::int64_t* __restrict__ dest_base, const std::int32_t* __restrict__ dest_stride,
    const GpuComplex<T>* __restrict__ values, GpuComplex<T>* __restrict__ freq_buf,
    bool apply_scaling, T scale) {
  extern __shared__ __align__(sizeof(GpuComplex<double>)) unsigned char stick_fft_smem[];
  const std::int32_t n = az.n;
  const std::int32_t s0 = static_cast<std::int32_t>(blockIdx.x) * params.sticks_per_block;
  const std::int32_t num_sticks = min(params.sticks_per_block, num_local_sticks - s0);
  const std::int32_t total = num_sticks * n;
  auto* buf0 = reinterpret_cast<GpuComplex<T>*>(stick_fft_smem);
  GpuComplex<T>* buf1 = buf0 + params.sticks_per_block * n;

  // Fill: the values of the box entries, zero in the zero block.
  const std::int32_t zb_end = az.left + az.skip;
  for (std::int32_t e = static_cast<std::int32_t>(threadIdx.x); e < total;
       e += static_cast<std::int32_t>(blockDim.x)) {
    const auto g = static_cast<std::int32_t>(params.n_div.div32(static_cast<std::uint32_t>(e)));
    const std::int32_t z = e - g * n;
    GpuComplex<T> v = {T{0}, T{0}};
    if (z < az.left || z >= zb_end) {
      const std::int64_t idx = static_cast<std::int64_t>(s0 + g) * az.nb + az.box(z);
      v = map_value<T>(stick_map[idx], values, 1, 0);
      if (apply_scaling) {
        v.x *= scale;
        v.y *= scale;
      }
    }
    buf0[e] = v;
  }
  __syncthreads();

  GpuComplex<T>* in = buf0;
  GpuComplex<T>* out = buf1;
  for (std::int32_t st = 0; st < params.num_stages; ++st) {
    const std::int32_t total_b = num_sticks * static_cast<std::int32_t>(params.m_div[st].n);
    switch (params.radix[st]) {
      case 2:
        stick_fft_stage<2, T>(n, total_b, params.m_div[st], params.ns_div[st], params.tw_step[st],
                              in, out, twiddles);
        break;
      case 3:
        stick_fft_stage<3, T>(n, total_b, params.m_div[st], params.ns_div[st], params.tw_step[st],
                              in, out, twiddles);
        break;
      case 4:
        stick_fft_stage<4, T>(n, total_b, params.m_div[st], params.ns_div[st], params.tw_step[st],
                              in, out, twiddles);
        break;
      default:
        stick_fft_stage<5, T>(n, total_b, params.m_div[st], params.ns_div[st], params.tw_step[st],
                              in, out, twiddles);
        break;
    }
    __syncthreads();
    GpuComplex<T>* t = in;
    in = out;
    out = t;
  }

  // Pack: plane z of stick s goes to dest_base[z] + s * dest_stride[z] + z.
  for (std::int32_t e = static_cast<std::int32_t>(threadIdx.x); e < total;
       e += static_cast<std::int32_t>(blockDim.x)) {
    const auto g = static_cast<std::int32_t>(params.n_div.div32(static_cast<std::uint32_t>(e)));
    const std::int32_t z = e - g * n;
    freq_buf[dest_base[z] + static_cast<std::int64_t>(s0 + g) * dest_stride[z] + z] = in[e];
  }
}

// Distributed backward: unpack the space-side exchange buffer [stick][local plane] into the xy
// boxes of the local planes through xy_map [ay.nb][ax.nb]. A tiled 32x32 (x, plane) transpose per
// y row: the buffer is read coalesced along the planes, the planes are written coalesced along x.
template <typename T>
__global__ void __launch_bounds__(kFillTile* kFillRows)
    unpack_box_kernel(TileGridOffset off, BoxAxis ax, BoxAxis ay, std::int32_t num_local_planes,
                      const std::int32_t* __restrict__ xy_map,
                      const GpuComplex<T>* __restrict__ space_buf,
                      GpuComplex<T>* __restrict__ planes) {
  constexpr std::int32_t kRowsPerThread = kFillTile / kFillRows;
  // +1 padding prevents shared memory bank conflicts on the column reads.
  __shared__ std::int32_t map[kFillTile];
  __shared__ GpuComplex<T> tile[kFillTile][kFillTile + 1];  // [x][plane]
  const std::int32_t bx0 = static_cast<std::int32_t>(blockIdx.x) * kFillTile;
  const std::int32_t p0 = (off.tile + static_cast<std::int32_t>(blockIdx.y)) * kFillTile;
  const std::int32_t by = off.y + static_cast<std::int32_t>(blockIdx.z);
  const std::int32_t nx = min(kFillTile, ax.nb - bx0);
  const std::int32_t np = min(kFillTile, num_local_planes - p0);
  const auto tid = static_cast<std::int32_t>(threadIdx.x);
  const auto ty = static_cast<std::int32_t>(threadIdx.y);

  if (ty == 0) {
    map[tid] = tid < nx ? xy_map[static_cast<std::int64_t>(by) * ax.nb + bx0 + tid] : -1;
  }
  __syncthreads();

  if (tid < np) {
    GpuComplex<T> v[kRowsPerThread];
#pragma unroll
    for (std::int32_t r = 0; r < kRowsPerThread; ++r) {
      v[r] = map_value<T>(map[ty + r * kFillRows], space_buf, num_local_planes, p0 + tid);
    }
#pragma unroll
    for (std::int32_t r = 0; r < kRowsPerThread; ++r) {
      tile[ty + r * kFillRows][tid] = v[r];
    }
  }
  __syncthreads();

  if (tid >= nx) {
    return;
  }
  const std::int64_t plane_size = static_cast<std::int64_t>(ax.n) * ay.n;
  const std::int64_t row = static_cast<std::int64_t>(ay.storage(by)) * ax.n + ax.storage(bx0 + tid);
#pragma unroll
  for (std::int32_t r = 0; r < kRowsPerThread; ++r) {
    const std::int32_t tp = ty + r * kFillRows;
    if (tp < np) {
      planes[static_cast<std::int64_t>(p0 + tp) * plane_size + row] = tile[tid][tp];
    }
  }
}

// Distributed compact buffered pack backward: sticks [num_local_sticks][dim_z] -> freq_buf.
template <typename T>
__global__ void compact_buffered_pack_backward_kernel(
    std::int32_t num_ranks, const std::int32_t* __restrict__ num_xy_planes,
    const std::int32_t* __restrict__ xy_plane_offsets, std::int32_t num_local_sticks,
    std::int32_t dim_z, const GpuComplex<T>* __restrict__ sticks,
    GpuComplex<T>* __restrict__ freq_buf) {
  const std::int32_t xy_plane_idx =
      static_cast<std::int32_t>(threadIdx.x + blockIdx.x * blockDim.x);
  std::int64_t buf_offset = 0;
  for (std::int32_t r = 0; r < num_ranks; ++r) {
    const std::int32_t n_planes = num_xy_planes[r];
    if (xy_plane_idx < n_planes) {
      const std::int32_t z_off = xy_plane_offsets[r];
      for (std::int64_t s = blockIdx.y; s < num_local_sticks; s += gridDim.y) {
        freq_buf[buf_offset + s * n_planes + xy_plane_idx] =
            sticks[s * dim_z + xy_plane_idx + z_off];
      }
    }
    buf_offset += static_cast<std::int64_t>(n_planes) * num_local_sticks;
  }
}

// Distributed compact buffered unpack forward: freq_buf -> sticks [num_local_sticks][dim_z].
template <typename T>
__global__ void compact_buffered_unpack_forward_kernel(
    std::int32_t num_ranks, const std::int32_t* __restrict__ num_xy_planes,
    const std::int32_t* __restrict__ xy_plane_offsets, std::int32_t num_local_sticks,
    std::int32_t dim_z, const GpuComplex<T>* __restrict__ freq_buf,
    GpuComplex<T>* __restrict__ sticks) {
  const std::int32_t xy_plane_idx =
      static_cast<std::int32_t>(threadIdx.x + blockIdx.x * blockDim.x);
  std::int64_t buf_offset = 0;
  for (std::int32_t r = 0; r < num_ranks; ++r) {
    const std::int32_t n_planes = num_xy_planes[r];
    if (xy_plane_idx < n_planes) {
      const std::int32_t z_off = xy_plane_offsets[r];
      for (std::int64_t s = blockIdx.y; s < num_local_sticks; s += gridDim.y) {
        sticks[s * dim_z + xy_plane_idx + z_off] =
            freq_buf[buf_offset + s * n_planes + xy_plane_idx];
      }
    }
    buf_offset += static_cast<std::int64_t>(n_planes) * num_local_sticks;
  }
}

// Distributed forward: pack the xy boxes of the local planes into the space-side exchange buffer
// [stick][local plane] through xy_map [ay.nb][ax.nb], the inverse of unpack_box_kernel. Only the
// entries m >= 0 (conjugate and zero entries are not sticks of the exchange) are read (coalesced
// along x) and written (coalesced along the planes).
template <typename T>
__global__ void __launch_bounds__(kFillTile* kFillRows)
    pack_box_kernel(TileGridOffset off, BoxAxis ax, BoxAxis ay, std::int32_t num_local_planes,
                    const std::int32_t* __restrict__ xy_map,
                    const GpuComplex<T>* __restrict__ planes,
                    GpuComplex<T>* __restrict__ space_buf) {
  constexpr std::int32_t kRowsPerThread = kFillTile / kFillRows;
  // +1 padding prevents shared memory bank conflicts on the column reads.
  __shared__ std::int32_t map[kFillTile];
  __shared__ GpuComplex<T> tile[kFillTile][kFillTile + 1];  // [plane][x]
  const std::int32_t bx0 = static_cast<std::int32_t>(blockIdx.x) * kFillTile;
  const std::int32_t p0 = (off.tile + static_cast<std::int32_t>(blockIdx.y)) * kFillTile;
  const std::int32_t by = off.y + static_cast<std::int32_t>(blockIdx.z);
  const std::int32_t nx = min(kFillTile, ax.nb - bx0);
  const std::int32_t np = min(kFillTile, num_local_planes - p0);
  const auto tid = static_cast<std::int32_t>(threadIdx.x);
  const auto ty = static_cast<std::int32_t>(threadIdx.y);

  bool any = false;
  if (ty == 0) {
    const std::int32_t m =
        tid < nx ? xy_map[static_cast<std::int64_t>(by) * ax.nb + bx0 + tid] : -1;
    map[tid] = m;
    any = m >= 0;
  }
  if (!__syncthreads_or(any)) {
    return;
  }

  if (tid < nx && map[tid] >= 0) {
    const std::int64_t plane_size = static_cast<std::int64_t>(ax.n) * ay.n;
    const std::int64_t row =
        static_cast<std::int64_t>(ay.storage(by)) * ax.n + ax.storage(bx0 + tid);
    GpuComplex<T> v[kRowsPerThread];
#pragma unroll
    for (std::int32_t r = 0; r < kRowsPerThread; ++r) {
      const std::int32_t tp = ty + r * kFillRows;
      if (tp < np) {
        v[r] = planes[static_cast<std::int64_t>(p0 + tp) * plane_size + row];
      }
    }
#pragma unroll
    for (std::int32_t r = 0; r < kRowsPerThread; ++r) {
      const std::int32_t tp = ty + r * kFillRows;
      if (tp < np) {
        tile[tp][tid] = v[r];
      }
    }
  }
  __syncthreads();

  if (tid >= np) {
    return;
  }
#pragma unroll
  for (std::int32_t r = 0; r < kRowsPerThread; ++r) {
    const std::int32_t tx = ty + r * kFillRows;
    const std::int32_t m = map[tx];
    if (m >= 0) {
      space_buf[static_cast<std::int64_t>(m) * num_local_planes + p0 + tid] = tile[tid][tx];
    }
  }
}

}  // namespace

void launch_scatter_box_map(std::int32_t num_elements, const std::int32_t* elem_stick,
                            const std::int32_t* elem_z, const std::int64_t* sticks_row_major,
                            std::int32_t dim_x_freq, BoxAxis ax, BoxAxis ay, BoxAxis az,
                            std::int32_t skip_x0, std::int32_t skip_x1, std::int32_t* box_map,
                            void* stream) {
  if (num_elements <= 0) {
    return;
  }
  const int blocks = blocks_1d(num_elements, kBlockSize, kGridSizeMedium);
  scatter_box_map_kernel<<<blocks, kBlockSize, 0, static_cast<GpuStream>(stream)>>>(
      num_elements, elem_stick, elem_z, sticks_row_major, dim_x_freq, ax, ay, az, skip_x0, skip_x1,
      box_map);
  gpu_check_last_error("scatter_box_map_kernel");
}

void launch_write_x_plane(BoxAxis ax, BoxAxis ay, BoxAxis az, std::int32_t dim_z, std::int32_t x,
                          const std::int32_t* plane, std::int32_t* box_map, void* stream) {
  const std::int64_t n = static_cast<std::int64_t>(ay.nb) * az.nb;
  if (n <= 0) {
    return;
  }
  const int blocks = blocks_1d(n, kBlockSize, kGridSizeMedium);
  write_x_plane_kernel<<<blocks, kBlockSize, 0, static_cast<GpuStream>(stream)>>>(
      ax, ay, az, dim_z, x, plane, box_map);
  gpu_check_last_error("write_x_plane_kernel");
}

template <typename T>
void launch_fill_box(BoxAxis ax, BoxAxis ay, BoxAxis az, const std::int32_t* box_map,
                     const std::complex<T>* values, std::complex<T>* grid, bool apply_scaling,
                     T scale, void* stream) {
  if (ax.nb <= 0 || ay.nb <= 0 || az.nb <= 0) {
    return;
  }
  const dim3 threads(kFillTile, kFillRows);
  launch_tiled(ceil_div(ax.nb, kFillTile), ceil_div(az.nb, kFillTile), ay.nb, "fill_box_kernel",
               [&](dim3 blocks, TileGridOffset off) {
                 fill_box_kernel<T><<<blocks, threads, 0, static_cast<GpuStream>(stream)>>>(
                     off, ax, ay, az, box_map, reinterpret_cast<const GpuComplex<T>*>(values),
                     reinterpret_cast<GpuComplex<T>*>(grid), apply_scaling, scale);
               });
}

template <typename T>
void launch_compress_box(BoxAxis ax, BoxAxis ay, BoxAxis az, const std::int32_t* box_map,
                         const std::complex<T>* grid, std::complex<T>* values, bool apply_scaling,
                         T scale, void* stream) {
  if (ax.nb <= 0 || ay.nb <= 0 || az.nb <= 0) {
    return;
  }
  const dim3 threads(kFillTile, kFillRows);
  launch_tiled(ceil_div(ax.nb, kFillTile), ceil_div(az.nb, kFillTile), ay.nb, "compress_box_kernel",
               [&](dim3 blocks, TileGridOffset off) {
                 compress_box_kernel<T><<<blocks, threads, 0, static_cast<GpuStream>(stream)>>>(
                     off, ax, ay, az, box_map, reinterpret_cast<const GpuComplex<T>*>(grid),
                     reinterpret_cast<GpuComplex<T>*>(values), apply_scaling, scale);
               });
}

template <typename T>
void launch_compress(std::int32_t num_elements, const std::int64_t* grid_index,
                     const std::complex<T>* grid, std::complex<T>* output, bool apply_scaling,
                     T scale, void* stream) {
  if (num_elements <= 0) {
    return;
  }
  const int blocks = blocks_1d(num_elements, kBlockSize, kGridSizeMedium);
  compress_kernel<T><<<blocks, kBlockSize, 0, static_cast<GpuStream>(stream)>>>(
      num_elements, grid_index, reinterpret_cast<const GpuComplex<T>*>(grid),
      reinterpret_cast<GpuComplex<T>*>(output), apply_scaling, scale);
  gpu_check_last_error("compress_kernel");
}

template <typename T>
void launch_real_to_complex(std::size_t n, const T* input, std::complex<T>* output, void* stream) {
  if (n == 0) {
    return;
  }
  const auto n64 = static_cast<std::int64_t>(n);
  const int blocks = blocks_1d(n64);
  real_to_complex_kernel<T><<<blocks, kBlockSize, 0, static_cast<GpuStream>(stream)>>>(
      n64, input, reinterpret_cast<GpuComplex<T>*>(output));
  gpu_check_last_error("real_to_complex_kernel");
}

template <typename T>
void launch_complex_to_real(std::size_t n, const std::complex<T>* input, T* output, void* stream) {
  if (n == 0) {
    return;
  }
  const auto n64 = static_cast<std::int64_t>(n);
  const int blocks = blocks_1d(n64);
  complex_to_real_kernel<T><<<blocks, kBlockSize, 0, static_cast<GpuStream>(stream)>>>(
      n64, reinterpret_cast<const GpuComplex<T>*>(input), output);
  gpu_check_last_error("complex_to_real_kernel");
}

template <typename T>
void launch_fill_sticks(BoxAxis az, std::int32_t num_local_sticks, const std::int32_t* stick_map,
                        const std::complex<T>* values, std::complex<T>* sticks, bool apply_scaling,
                        T scale, void* stream) {
  const std::int64_t n = static_cast<std::int64_t>(num_local_sticks) * az.nb;
  if (n <= 0) {
    return;
  }
  const int blocks = blocks_1d(n);
  fill_sticks_kernel<T><<<blocks, kBlockSize, 0, static_cast<GpuStream>(stream)>>>(
      az, n, stick_map, reinterpret_cast<const GpuComplex<T>*>(values),
      reinterpret_cast<GpuComplex<T>*>(sticks), apply_scaling, scale);
  gpu_check_last_error("fill_sticks_kernel");
}

template <typename T>
void launch_backward_z_fused(BoxAxis az, std::int32_t num_local_sticks,
                             const StickFftFactors& factors, const std::int32_t* stick_map,
                             const std::complex<T>* twiddles, const std::int64_t* dest_base,
                             const std::int32_t* dest_stride, const std::complex<T>* values,
                             std::complex<T>* freq_buf, bool apply_scaling, T scale, void* stream) {
  if (num_local_sticks <= 0 || az.n <= 0) {
    return;
  }
  StickFftParams params;
  params.num_stages = factors.num_stages;
  params.sticks_per_block = stick_fft_sticks_per_block(az.n);
  params.n_div = CufftFastDiv(static_cast<std::uint32_t>(az.n));
  std::int32_t ns = 1;
  for (std::int32_t st = 0; st < factors.num_stages; ++st) {
    params.radix[st] = factors.radix[st];
    params.m_div[st] = CufftFastDiv(static_cast<std::uint32_t>(az.n / factors.radix[st]));
    params.ns_div[st] = CufftFastDiv(static_cast<std::uint32_t>(ns));
    params.tw_step[st] = az.n / factors.radix[st] / ns;
    ns *= factors.radix[st];
  }
  const std::size_t smem = stick_fft_shared_bytes(az.n, sizeof(GpuComplex<T>));
  const auto blocks = static_cast<unsigned>((num_local_sticks + params.sticks_per_block - 1) /
                                            params.sticks_per_block);
  backward_z_fused_kernel<T><<<blocks, kStickFftThreads, smem, static_cast<GpuStream>(stream)>>>(
      az, num_local_sticks, params, stick_map, reinterpret_cast<const GpuComplex<T>*>(twiddles),
      dest_base, dest_stride, reinterpret_cast<const GpuComplex<T>*>(values),
      reinterpret_cast<GpuComplex<T>*>(freq_buf), apply_scaling, scale);
  gpu_check_last_error("backward_z_fused_kernel");
}

template <typename T>
void launch_unpack_box(BoxAxis ax, BoxAxis ay, std::int32_t num_local_planes,
                       const std::int32_t* xy_map, const std::complex<T>* space_buf,
                       std::complex<T>* planes, void* stream) {
  if (ax.nb <= 0 || ay.nb <= 0 || num_local_planes <= 0) {
    return;
  }
  const dim3 threads(kFillTile, kFillRows);
  launch_tiled(ceil_div(ax.nb, kFillTile), ceil_div(num_local_planes, kFillTile), ay.nb,
               "unpack_box_kernel", [&](dim3 blocks, TileGridOffset off) {
                 unpack_box_kernel<T><<<blocks, threads, 0, static_cast<GpuStream>(stream)>>>(
                     off, ax, ay, num_local_planes, xy_map,
                     reinterpret_cast<const GpuComplex<T>*>(space_buf),
                     reinterpret_cast<GpuComplex<T>*>(planes));
               });
}

template <typename T>
void launch_pack_backward(std::int32_t num_ranks, std::int32_t max_num_xy_planes,
                          const std::int32_t* num_xy_planes, const std::int32_t* xy_plane_offsets,
                          std::int32_t num_local_sticks, std::int32_t dim_z,
                          const std::complex<T>* sticks, std::complex<T>* freq_buf, void* stream) {
  if (num_local_sticks <= 0 || max_num_xy_planes <= 0) {
    return;
  }
  const dim3 block(kBlockSizeSmall);
  const dim3 grid(static_cast<unsigned>(ceil_div(max_num_xy_planes, kBlockSizeSmall)),
                  static_cast<unsigned>(std::min(num_local_sticks, kGridSizeMedium)));
  compact_buffered_pack_backward_kernel<T><<<grid, block, 0, static_cast<GpuStream>(stream)>>>(
      num_ranks, num_xy_planes, xy_plane_offsets, num_local_sticks, dim_z,
      reinterpret_cast<const GpuComplex<T>*>(sticks), reinterpret_cast<GpuComplex<T>*>(freq_buf));
  gpu_check_last_error("compact_buffered_pack_backward_kernel");
}

template <typename T>
void launch_unpack_forward(std::int32_t num_ranks, std::int32_t max_num_xy_planes,
                           const std::int32_t* num_xy_planes, const std::int32_t* xy_plane_offsets,
                           std::int32_t num_local_sticks, std::int32_t dim_z,
                           const std::complex<T>* freq_buf, std::complex<T>* sticks, void* stream) {
  if (num_local_sticks <= 0 || max_num_xy_planes <= 0) {
    return;
  }
  const dim3 block(kBlockSizeSmall);
  const dim3 grid(static_cast<unsigned>(ceil_div(max_num_xy_planes, kBlockSizeSmall)),
                  static_cast<unsigned>(std::min(num_local_sticks, kGridSizeMedium)));
  compact_buffered_unpack_forward_kernel<T><<<grid, block, 0, static_cast<GpuStream>(stream)>>>(
      num_ranks, num_xy_planes, xy_plane_offsets, num_local_sticks, dim_z,
      reinterpret_cast<const GpuComplex<T>*>(freq_buf), reinterpret_cast<GpuComplex<T>*>(sticks));
  gpu_check_last_error("compact_buffered_unpack_forward_kernel");
}

template <typename T>
void launch_pack_box(BoxAxis ax, BoxAxis ay, std::int32_t num_local_planes,
                     const std::int32_t* xy_map, const std::complex<T>* planes,
                     std::complex<T>* space_buf, void* stream) {
  if (ax.nb <= 0 || ay.nb <= 0 || num_local_planes <= 0) {
    return;
  }
  const dim3 threads(kFillTile, kFillRows);
  launch_tiled(ceil_div(ax.nb, kFillTile), ceil_div(num_local_planes, kFillTile), ay.nb,
               "pack_box_kernel", [&](dim3 blocks, TileGridOffset off) {
                 pack_box_kernel<T><<<blocks, threads, 0, static_cast<GpuStream>(stream)>>>(
                     off, ax, ay, num_local_planes, xy_map,
                     reinterpret_cast<const GpuComplex<T>*>(planes),
                     reinterpret_cast<GpuComplex<T>*>(space_buf));
               });
}

// Explicit template instantiations for float and double.
#define SPFFT_INSTANTIATE_GPU_KERNELS(T)                                                           \
  template void launch_fill_box<T>(BoxAxis, BoxAxis, BoxAxis, const std::int32_t*,                 \
                                   const std::complex<T>*, std::complex<T>*, bool, T, void*);      \
  template void launch_compress_box<T>(BoxAxis, BoxAxis, BoxAxis, const std::int32_t*,             \
                                       const std::complex<T>*, std::complex<T>*, bool, T, void*);  \
  template void launch_compress<T>(std::int32_t, const std::int64_t*, const std::complex<T>*,      \
                                   std::complex<T>*, bool, T, void*);                              \
  template void launch_real_to_complex<T>(std::size_t, const T*, std::complex<T>*, void*);         \
  template void launch_complex_to_real<T>(std::size_t, const std::complex<T>*, T*, void*);         \
  template void launch_fill_sticks<T>(BoxAxis, std::int32_t, const std::int32_t*,                  \
                                      const std::complex<T>*, std::complex<T>*, bool, T, void*);   \
  template void launch_unpack_box<T>(BoxAxis, BoxAxis, std::int32_t, const std::int32_t*,          \
                                     const std::complex<T>*, std::complex<T>*, void*);             \
  template void launch_pack_backward<T>(std::int32_t, std::int32_t, const std::int32_t*,           \
                                        const std::int32_t*, std::int32_t, std::int32_t,           \
                                        const std::complex<T>*, std::complex<T>*, void*);          \
  template void launch_unpack_forward<T>(std::int32_t, std::int32_t, const std::int32_t*,          \
                                         const std::int32_t*, std::int32_t, std::int32_t,          \
                                         const std::complex<T>*, std::complex<T>*, void*);         \
  template void launch_backward_z_fused<T>(                                                        \
      BoxAxis, std::int32_t, const StickFftFactors&, const std::int32_t*, const std::complex<T>*,  \
      const std::int64_t*, const std::int32_t*, const std::complex<T>*, std::complex<T>*, bool, T, \
      void*);                                                                                      \
  template void launch_pack_box<T>(BoxAxis, BoxAxis, std::int32_t, const std::int32_t*,            \
                                   const std::complex<T>*, std::complex<T>*, void*);

SPFFT_INSTANTIATE_GPU_KERNELS(float)
SPFFT_INSTANTIATE_GPU_KERNELS(double)

#undef SPFFT_INSTANTIATE_GPU_KERNELS

}  // namespace spfft::detail::gpu_kernels
