// SPDX-License-Identifier: BSD-3-Clause

// Planner and execution of the GPU FFT (see gpu/fft.hpp and the kernels in gpu/fft_kernels.cuh).
//
// A backward transform runs three passes. The z pass gathers the sparse values of each stick,
// transforms it, and writes it directly into its column of the dense [z][y][x] grid (local plans)
// or into the exchange buffer (distributed plans). The y pass transforms the occupied x columns of
// each plane in place (distributed plans: from the exchange buffer into the grid), and the x pass
// the rows of the grid. Missing sticks and x frequencies are zeros on load, so the grid is never
// cleared, and the caller's output is the grid itself where it is large enough. The forward
// transform runs the passes in reverse: the x pass stores only the occupied x frequencies, the y
// pass only the occupied sticks, and the z pass scatters the scaled values to the output.
//
// Each pass uses a direct Stockham FFT for lengths with prime factors up to 31 and Rader or
// Bluestein otherwise, in one block per line (or a few lines) where the line fits in shared memory,
// and in a sequence of multi-block Cooley-Tukey stages through a scratch buffer otherwise. Kernels
// of common lengths are precompiled (gpu/fft_aot.cuh); the others are compiled at plan creation.

#include "spfft/gpu/fft.hpp"

#include <spfft/exceptions.hpp>

#include "spfft/gpu/fft_aot.hpp"
#include "spfft/gpu/fft_common.hpp"
#include "spfft/gpu/fft_rtc.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace spfft::detail {

namespace {

using gpu_fft::Factors;
using gpu_fft::Geometry;
using gpu_fft::Kernel;
using gpu_fft::Shape;

// The smallest 2,3,5,7-smooth number >= minimum, without scanning large prime gaps.
void next_smooth(long long value, int prime, long long minimum, long long& best) {
  if (value >= best) {
    return;
  }
  if (value >= minimum) {
    best = value;
    return;
  }
  constexpr int primes[] = {2, 3, 5, 7};
  for (int i = prime; i < 4; ++i) {
    next_smooth(value * primes[i], i, minimum, best);
  }
}

// FFT length of a transform of length n: n, or the Bluestein length M >= 2n - 1.
int fft_length(int n) {
  if (Factors(n).remainder == 1) {
    return n;
  }
  long long best = 1LL + INT_MAX;
  next_smooth(1, 0, 2LL * n - 1, best);
  if (best > INT_MAX || best + n > INT_MAX) {
    throw NotImplementedError("SpFFT: GPU FFT length " + std::to_string(n) +
                              " exceeds 32-bit indexing");
  }
  return static_cast<int>(best);
}

// A primitive root enumerates all nonzero residues of a prime. Composite
// moduli cannot have a cycle of length p-1.
int primitive_root(int p) {
  for (int k = 2; k * k <= p; ++k) {
    if (p % k == 0) return 0;
  }
  for (int g = 2; g < p; ++g) {
    int power = g;
    int order = 1;
    while (power != 1) {
      power = power * g % p;
      ++order;
    }
    if (order == p - 1) return g;
  }
  return 0;
}

// Estimate work including inactive lanes in each unrolled butterfly group.
// A slightly longer transform with full groups can cost less than the shortest one.
int stage_work(int n) {
  const int threads = Geometry::threads_per_line(n);
  const Factors factors(n);
  int work = 0;
  for (int i = 0; i < factors.count; ++i) {
    const int r = factors.radix[i];
    const int groups = (n / r + threads - 1) / threads;
    // The generic odd butterfly has quadratic work. Count its extra pairs
    // above radix 7 when weighing a split against a shorter padded transform.
    const int cost = r > 7 && r % 2 ? 2 * r - 7 : r;
    work += groups * threads * cost;
  }
  return work;
}

// Standalone Bluestein fuses both ends of the convolution. Equal radices
// avoid partial groups, even with up to 30% more padding.
int uniform_padding(int minimum) {
  for (int m : {216, 343, 512, 625, 729, 1000, 1331, 1728}) {
    if (m >= minimum && m <= minimum * 13 / 10) return m;
  }
  return 0;
}

int padded_length(int p, int radix) {
  int best = fft_length(p);
  int work = stage_work(best);
  const int limit = std::min(best * 13 / 10, gpu_fft::max_convolution_tile / radix);
  for (int m = best + 1; m <= limit; ++m) {
    // Only consider 7-smooth padding. Wide butterflies are more expensive per lane.
    const Factors factors(m);
    if (factors.remainder != 1 || factors.radix[0] > 10) continue;
    const int candidate = stage_work(m);
    if (candidate < work) {
      best = m;
      work = candidate;
    }
  }
  return best;
}

struct FftLength {
  int length;
  int radix = 1;
  int generator = 0;  // Primitive root modulo N / radix for Rader, zero otherwise.
};

FftLength plan_length(int n, bool multi, int padded, [[maybe_unused]] bool fp64,
                      [[maybe_unused]] bool forward) {
  // Keep the original padding for short lines and for the multi-block kernels.
  if (padded == n || multi || n < 64) return {padded};
  if (padded > gpu_fft::max_convolution_tile) {
    // Larger tiles retain their original thread count and shared memory footprint.
    const int threads = Geometry::threads_per_line(padded);
    for (int d = 8; d >= 2; --d) {
      if (n % d == 0 && padded % d == 0 && threads % d == 0) return {padded, d};
    }
    return {padded};
  }

  // At 2 x 47, split Rader has just four threads per line doing radix-23
  // butterflies. Three radix-6 stages keep 36 threads busy on the GH200.
  if (n == 2 * 47) return {6 * 6 * 6};

#ifdef SPFFT_CUDA
  // On GH200, uniform Bluestein stages avoid two radix-13 Rader convolutions.
  // At 314, keep Rader backward where sparse loads make it faster.
  if (fp64 && n == 2 * 131) return {625};
  if (fp64 && forward && n == 2 * 157) return {729};
  // A single power-of-two convolution avoids merging six length-336 transforms.
  if (n == 6 * 167) return {2048};
#endif

  // Take the entire smooth cofactor, including factors larger than a single
  // butterfly. The remaining P must be prime and P-1 directly transformable.
  const int p = Factors(n).remainder;
  const int outer = n / p;
  const Factors inner(p - 1);
  // Wide prime butterflies are expensive twice per convolution. On standalone
  // primes a regular padded FFT is faster, while split lines amortize their cost.
  int max_radix = outer >= 11 ? 29 : 23;
  if (outer == 1) {
    // Keep Rader for compact two-stage transforms ending in radix 8, or
    // when radix 13 pairs with another wide stage in a long convolution.
    const bool compact = inner.count == 2 && inner.radix[1] == 8;
    const bool paired = p > 512 && ((p - 1) % 8 == 0 || (p - 1) % (13 * 13) == 0);
    max_radix = compact ? 17 : paired ? 13 : 11;
  }
  // A radix-23 outer stage holds 23 values per lane. Beyond 128 threads per line,
  // y and z blocks of four lines exceed 512 threads, and their registers spill.
  const bool spills =
      Factors(outer).radix[0] >= 23 && Geometry::convolution_threads(outer * (p - 1), outer) > 128;
  if (inner.remainder == 1 && inner.radix[0] <= max_radix && !spills) {
    if (const int g = primitive_root(p)) return {outer * (p - 1), outer, g};
  }

  const int uniform = uniform_padding(padded);
  for (int d = 8; d >= 2; --d) {
    if (n % d) continue;
    const int sub = padded_length(n / d, d);
    const int length = d * sub;
    if (uniform && uniform <= length && stage_work(sub) > 3 * sub) return {uniform};
    if (length <= gpu_fft::max_convolution_tile) return {length, d};
  }
  return {uniform ? uniform : padded_length(n, 1)};
}

// Rader's convolution stores x[g^j] at j, and reads output g^(-j) at j.
// Store both permutations in a complex pair after the convolution kernel.
template <typename T>
void append_rader(int p, int generator, std::vector<std::complex<T>>& roots) {
  const int l = p - 1;
  const auto base = roots.size();
  roots.resize(base + 2 * l);
  int power = 1;
  for (int j = 0; j < l; ++j) {
    const int inverse = j ? l - j : 0;
    const double angle = -6.2831853071795864769 * power / p;
    roots[base + inverse] = {static_cast<T>(std::cos(angle)), static_cast<T>(std::sin(angle))};
    roots[base + l + power - 1] = {static_cast<T>(j), static_cast<T>(inverse)};
    power = power * generator % p;
  }
}

// Subtransform lengths of a multi-block FFT: two balanced factors when possible. Larger lengths
// peel off smooth divisors until the remainder fits in one block.
std::vector<int> split_length(int length) {
  constexpr int limit = 1024;
  std::vector<int> result;
  while (length > limit) {
    int r = std::min(limit, static_cast<int>(std::sqrt(static_cast<double>(length))));
    while (length % r) {
      --r;
    }
    result.push_back(r);
    length /= r;
  }
  result.push_back(length);
  return result;
}

template <typename T>
void append_stage_twiddles(int m, int r, std::vector<std::complex<T>>& roots) {
  for (int j = 1; j < r; ++j) {
    for (int k = 0; k < m; ++k) {
      const double angle = 6.2831853071795864769 * j * k / (m * r);
      roots.emplace_back(static_cast<T>(std::cos(angle)), static_cast<T>(std::sin(angle)));
    }
  }
}

// Stage twiddles of the Stockham FFT of length n, in the order the kernels read them.
template <typename T>
void append_twiddles(int n, std::vector<std::complex<T>>& roots, int m = 1) {
  const Factors factors(n);
  for (int stage = 0; stage < factors.count; ++stage) {
    const int r = factors.radix[stage];
    if (m > 1) {
      append_stage_twiddles(m, r, roots);
    }
    m *= r;
  }
}

// Represent each stick by its zero gap [0, lo) U [hi, n) and the input index of its first value:
// possible where the values of each stick are consecutive in the input, z ascending.
bool pack_z(int n, const std::vector<int>& value_indices, const std::vector<int>& rank,
            std::vector<int>& z) {
  if (n <= 3) {
    return false;
  }
  z.assign(4 * rank.size(), -1);  // the last quarter holds the plane offsets
  const int num = static_cast<int>(value_indices.size());
  for (int i = 0; i < num;) {
    const int stick = value_indices[i] / n;
    const int base = stick * n;
    int* r = z.data() + 3 * static_cast<std::size_t>(rank[stick]);
    if (r[2] >= 0) {
      return false;  // revisiting a stick
    }
    r[2] = i;
    int k = 0;
    while (i < num && k < n && value_indices[i] == base + k) {
      ++k;
      ++i;
    }
    r[0] = k;
    r[1] = n;
    if (i < num && value_indices[i] / n == stick) {
      r[1] = value_indices[i] - base;
      if (r[1] <= k) {
        return false;
      }
      for (int j = r[1]; j < n; ++j, ++i) {
        if (i == num || value_indices[i] != base + j) {
          return false;
        }
      }
    }
  }
  return true;
}

// Represent each y line by the bounds of its missing frequencies and its dense x: possible where
// no line has more than one gap.
bool pack_y(int nx, int ny, std::vector<int>& y) {
  if (ny <= 2) {
    return false;
  }
  std::vector<int> ranges(3 * static_cast<std::size_t>(nx));
  for (int x = 0; x < nx; ++x) {
    int lo = 0;
    int hi = ny;
    while (lo < ny && y[static_cast<std::size_t>(lo) * nx + x] >= 0) {
      ++lo;
    }
    while (hi > lo && y[static_cast<std::size_t>(hi - 1) * nx + x] >= 0) {
      --hi;
    }
    for (int i = lo; i < hi; ++i) {
      if (y[static_cast<std::size_t>(i) * nx + x] >= 0) {
        return false;
      }
    }
    ranges[3 * static_cast<std::size_t>(x)] = lo;
    ranges[3 * static_cast<std::size_t>(x) + 1] = hi;
    ranges[3 * static_cast<std::size_t>(x) + 2] = y[static_cast<std::size_t>(ny) * nx + x];
  }
  y.swap(ranges);
  return true;
}

using MapBuffer = std::shared_ptr<GpuBuffer<int>>;

// A kernel of a pass and its launch configuration.
struct KernelPart {
  Kernel kernel;
  std::string expression;       // name expression for runtime compilation
  std::size_t root_offset = 0;  // of its twiddles in the roots table
  int blocks = 0;
  int threads = 0;
  int shared = 0;
};

// One axis of a transform direction: a single-block kernel or a sequence of multi-block parts.
struct Pass : KernelPart {
  Shape shape{};
  MapBuffer map;
  int planes = 1;  // y pass: planes of the launch grid
  bool paired = false;
  // Convolution kernel and spectrum in the roots table.
  std::size_t chirp_offset = 0;
  std::size_t spectrum_offset = 0;
  // Multi-block passes.
  std::vector<KernelPart> parts;
  int length = 0;
  int batch = 0;  // lines per launch sequence

  [[nodiscard]] int transforms(int rows) const { return paired ? rows / 2 + rows % 2 : rows; }
};

// One transform direction.
struct Direction {
  Pass pass[3];               // x, y, z
  int stride = 0;             // grid row length in complex elements
  std::size_t grid_size = 0;  // complex elements of the local planes of the grid
};

}  // namespace

template <SupportedFloat T, bool R2C>
struct GpuFft<T, R2C>::Impl : private PlanLayout {
  Impl(const GpuContext& context, const PlanLayout& layout, const LocalStickData& local,
       const GpuExchangeLayout* exchange)
      : PlanLayout(layout), ctx(context), limits(gpu_fft::device_limits(context.device_id)) {
    // Both the column key and the flattened local stick index are stored as int.
    // Validate their full ranges before building any maps or narrowing the keys.
    if (freq_plane_size_ > INT_MAX || std::int64_t{dim_y_} * dim_z_local_ > INT_MAX ||
        std::int64_t{num_local_sticks_} * dim_z_ > INT_MAX) {
      throw NotImplementedError("SpFFT: GPU grid exceeds 32-bit indexing");
    }
    init_sticks(local, exchange);
    std::vector<Complex> roots_host;
    build(bwd, false, roots_host);
    build(fwd, true, roots_host);
    compile();
    host_maps.clear();

    // R2C backward: the half spectrum fits in the real output where its rows have the same size.
    separate_spectrum =
        R2C && 2 * static_cast<std::size_t>(bwd.stride) != static_cast<std::size_t>(dim_x_);

    GpuStreamSyncGuard uploads(ctx.stream);
    roots = ctx.alloc_gpu<Complex>(roots_host.size());
    gpu_memcpy_async(roots.data(), roots_host.data(), roots.bytes(), kMemcpyH2D, ctx.stream);
    // Normalized spectra for the Rader and Bluestein convolutions.
    GpuBuffer<Complex> scratch = ctx.alloc_gpu<Complex>(scratch_size);
    for (Direction* d : {&bwd, &fwd}) {
      for (const Pass& pass : d->pass) {
        if (pass.spectrum_offset) {
          run_pass(pass, nullptr, roots.data() + pass.spectrum_offset, scratch.data(), 1.0);
        }
      }
    }
    uploads.synchronize();
  }

  // Sticks of this rank and their (x, y) columns.
  void init_sticks(const LocalStickData& local, const GpuExchangeLayout* exchange) {
    ns = num_local_sticks_;
    planes = static_cast<int>(dim_z_local_);
    auto column = [&](std::int64_t row_major) {
      const auto y = static_cast<int>(row_major / dim_x_freq_);
      const auto x = static_cast<int>(row_major - static_cast<std::int64_t>(y) * dim_x_freq_);
      return static_cast<int>(std::int64_t{x} * dim_y_ + y);
    };
    if (exchange) {
      distributed = true;
      rank = static_cast<int>(comm_->rank());
      const RankDistribution& ranks = exchange->ranks;
      indices.reserve(ranks.sticks_by_rank.size());
      for (std::int64_t s : ranks.sticks_by_rank) {
        indices.push_back(column(s));
      }
      counts.assign(ranks.stick_counts.begin(), ranks.stick_counts.end());
      begin.assign(ranks.stick_displs.begin(), ranks.stick_displs.end());
    } else {
      indices.reserve(local.sticks_row_major.size());
      for (std::int64_t s : local.sticks_row_major) {
        indices.push_back(column(s));
      }
    }
    value_indices.resize(static_cast<std::size_t>(num_local_elements_));
    for (IntType k = 0; k < ns; ++k) {
      for (IntType e = local.entry_offset[static_cast<std::size_t>(k)];
           e < local.entry_offset[static_cast<std::size_t>(k) + 1]; ++e) {
        value_indices[static_cast<std::size_t>(local.entry_value[static_cast<std::size_t>(e)])] =
            static_cast<int>(std::int64_t{k} * dim_z_ + local.entry_z[static_cast<std::size_t>(e)]);
      }
    }
    if constexpr (R2C) {
      self_conjugate.assign(local.self_conjugate_sticks.begin(), local.self_conjugate_sticks.end());
    }
  }

  // Upload a map, or share the buffer of an equal one.
  MapBuffer upload_map(const std::vector<int>& map) {
    for (const auto& [host, buffer] : host_maps) {
      if (host == map) {
        return buffer;
      }
    }
    auto buffer = std::make_shared<GpuBuffer<int>>(ctx.alloc_gpu<int>(map.size()));
    gpu_memcpy_async(buffer->data(), map.data(), buffer->bytes(), kMemcpyH2D, ctx.stream);
    gpu_stream_synchronize(ctx.stream);
    host_maps.emplace_back(map, buffer);
    return buffer;
  }

  void build(Direction& d, bool forward, std::vector<Complex>& roots_host) {
    const int dim_x = static_cast<int>(dim_x_);
    const int dim_y = static_cast<int>(dim_y_);
    const int dim_z = static_cast<int>(dim_z_);
    constexpr std::size_t complex_bytes = sizeof(Complex);

    // An even x of a direct half-length FFT packs adjacent real samples into the two lanes.
    // Odd, convolution and multi-block x use real I/O on a full complex FFT.
    // Packing requires the single-block real_x kernel. Include its shared-memory padding
    // in both the packing decision and the kernel selection below.
    const auto needs_multi_block = [&](int length) {
      return static_cast<std::size_t>(gpu_fft::line_stride(length, sizeof(Complex))) *
                 complex_bytes >
             limits.shared_optin;
    };
    const int half_x = dim_x / 2;
    const bool packed = R2C && dim_x >= 4 && dim_x % 2 == 0 && Factors(half_x).remainder == 1 &&
                        !needs_multi_block(half_x);
    const int dims[] = {packed ? half_x : dim_x, dim_y, dim_z};
    int lengths[3];
    for (int a = 0; a < 3; ++a) {
      lengths[a] = fft_length(dims[a]);
    }

    // Compact the occupied x columns in storage order.
    std::vector<int> x(static_cast<std::size_t>(dim_x), -1);
    int nx = 0;
    for (int xy : indices) {
      x[static_cast<std::size_t>(xy / dim_y)] = 0;
    }
    for (int& col : x) {
      if (col >= 0) {
        col = nx++;
      }
    }
    // A single frequency gap covers the sphere and cylinder patterns. Its bounds let the
    // compiler eliminate entire zero operands.
    int lo = 0;
    int hi = dim_x;
    while (lo < hi && x[static_cast<std::size_t>(lo)] >= 0) {
      ++lo;
    }
    while (hi > lo && x[static_cast<std::size_t>(hi - 1)] >= 0) {
      --hi;
    }
    const bool gap = nx == lo + (dim_x - hi);
    const int active_x = nx;
    if (nx >= 32 && nx <= INT_MAX - 7) {
      nx = (nx + 7) / 8 * 8;
    }
    // For typical wave functions, use the alignment padding to center the zero gap: empty
    // columns of the y map produce exact zeros.
    int x_band = 0;
    if (!R2C && !forward && dim_x >= 64) {
      const int half = gpu_fft::half_band(dim_x);
      const int left = nx == 2 * half ? half : dim_x / 4 + 1;
      const int right = nx == 2 * half ? half : dim_x / 4;
      if (gap && left + right <= nx && lo <= left && dim_x - hi <= right) {
        for (int i = hi; i < dim_x; ++i) {
          x[static_cast<std::size_t>(i)] += left + right - (lo + (dim_x - hi));
        }
        x_band = nx == 2 * half ? 1 : 2;
        lo = left;
        hi = dim_x - right;
      }
    }
    // In-place y transforms must own disjoint dense columns: process the full band consumed by
    // x, including any zero columns at its edges.
    nx = gap ? lo + (dim_x - hi) : active_x;

    // R2C: even real rows without a Nyquist column have the size of their half spectra.
    // Forward keeps only the occupied columns.
    int stride = dim_x;
    if constexpr (R2C) {
      int used = static_cast<int>(dim_x_freq_);
      while (used > 1 && x[static_cast<std::size_t>(used - 1)] < 0) {
        --used;
      }
      stride = forward ? used : std::max(used, dim_x / 2 + dim_x % 2);
    }
    const long long plane = static_cast<long long>(stride) * dim_y;
    d.stride = stride;
    d.grid_size = static_cast<std::size_t>(plane) * static_cast<std::size_t>(planes);

    // y map [y][column] of the stick of each column (-1: none), followed by the dense x of each
    // column; MPI plans append the stride of the sender's block.
    const std::size_t y_rows = static_cast<std::size_t>(nx) * static_cast<std::size_t>(dim_y);
    std::vector<int> y(y_rows + static_cast<std::size_t>(nx), -1);
    std::vector<int> z_rank(static_cast<std::size_t>(ns));
    for (std::size_t s = 0; s < indices.size(); ++s) {
      const int xy = indices[s];
      y[static_cast<std::size_t>(xy % dim_y) * nx + x[static_cast<std::size_t>(xy / dim_y)]] =
          static_cast<int>(s);
    }
    std::size_t steps = 0;
    if (!distributed) {
      // Number the sticks in y-major order, so neighboring y lanes write consecutive sticks.
      int next = 0;
      for (std::size_t i = 0; i < y_rows; ++i) {
        if (y[i] >= 0) {
          z_rank[static_cast<std::size_t>(y[i])] = next;
          y[i] = next++;
        }
      }
    } else {
      // Each peer block is [plane][stick]. Number each owner's sticks in y-major order for
      // adjacent x lanes in the y FFT. Entries refer to the receive buffer.
      const std::size_t num_ranks = counts.size();
      std::vector<int> owner(indices.size());
      std::vector<int> next(num_ranks, 0);
      for (std::size_t r = 0; r < num_ranks; ++r) {
        std::fill_n(owner.begin() + begin[r], counts[r], static_cast<int>(r));
      }
      steps = y.size();
      y.resize(steps + y_rows);
      for (std::size_t i = 0; i < y_rows; ++i) {
        const int stick = y[i];
        if (stick < 0) {
          continue;
        }
        const auto r = static_cast<std::size_t>(owner[static_cast<std::size_t>(stick)]);
        const int slot = next[r]++;
        if (static_cast<int>(r) == rank) {
          z_rank[static_cast<std::size_t>(stick - begin[r])] = slot;
        }
        y[i] = begin[r] * planes + slot;
        y[steps + i] = counts[r];
      }
    }

    // R2C backward: an omitted mirror column (x, -y) of a given column (x, y) on a
    // self-conjugate x plane (or vice versa) is the conjugate of it after the z FFT. Local plans
    // write it in the z pass (flagged in the plane offsets of the z map), distributed plans read
    // the conjugate in the y pass (a negative stride).
    std::vector<char> mirrored;
    std::vector<std::size_t> mirrors;
    if (R2C && !forward) {
      mirrored.assign(static_cast<std::size_t>(ns), 0);
      for (IntType xs : self_conjugate_xs(dim_x_)) {
        const int col = x[static_cast<std::size_t>(xs)];
        if (col < 0) {
          continue;
        }
        for (int j = 1; j < dim_y - dim_y / 2; ++j) {
          const std::size_t pos = static_cast<std::size_t>(j) * nx + col;
          const std::size_t neg = static_cast<std::size_t>(dim_y - j) * nx + col;
          const bool has_pos = y[pos] >= 0;
          if (has_pos == (y[neg] >= 0)) {
            continue;
          }
          const std::size_t src = has_pos ? pos : neg;
          const std::size_t dst = has_pos ? neg : pos;
          if (distributed) {
            y[dst] = y[src];
            y[steps + dst] = -y[steps + src];
          } else {
            mirrored[static_cast<std::size_t>(y[src])] = 1;
            mirrors.push_back(dst);
          }
        }
      }
    }

    // z map: [stick][z] of the value index (-1: none), or the compact gaps (pack_z), followed by
    // the plane offset of each stick in the grid (local plans).
    std::vector<int> z;
    const bool z_ranges = pack_z(dim_z, value_indices, z_rank, z);
    const std::size_t z_offsets = static_cast<std::size_t>(ns) * (z_ranges ? 3 : dim_z);
    if (!z_ranges) {
      z.assign(static_cast<std::size_t>(ns) * (static_cast<std::size_t>(dim_z) + 1), -1);
      for (std::size_t i = 0; i < value_indices.size(); ++i) {
        const int v = value_indices[i];
        z[static_cast<std::size_t>(z_rank[static_cast<std::size_t>(v / dim_z)]) * dim_z +
          v % dim_z] = static_cast<int>(i);
      }
    }
    int* dense_x = y.data() + y_rows;
    if (gap) {
      for (int col = 0; col < nx; ++col) {
        dense_x[col] = col < lo ? col : col - lo + hi;
      }
    } else {
      for (int i = 0; i < dim_x; ++i) {
        if (x[static_cast<std::size_t>(i)] >= 0) {
          dense_x[x[static_cast<std::size_t>(i)]] = i;
        }
      }
    }
    if (!distributed) {
      // Replace the stick numbers with their offsets in a plane, for both sides of the z -> y
      // handoff.
      for (int j = 0; j < dim_y; ++j) {
        for (int col = 0; col < nx; ++col) {
          int& stick = y[static_cast<std::size_t>(j) * nx + col];
          if (stick < 0) {
            continue;
          }
          const int offset = j * stride + dense_x[col];
          const bool mirror = !mirrored.empty() && mirrored[static_cast<std::size_t>(stick)];
          z[z_offsets + static_cast<std::size_t>(stick)] = mirror ? -1 - offset : offset;
          stick = offset;
        }
      }
      for (std::size_t dst : mirrors) {
        y[dst] = static_cast<int>(dst / nx) * stride + dense_x[dst % nx];
      }
    }
    const bool y_ranges = !distributed && pack_y(nx, dim_y, y);

    // Lines of the self-conjugate sticks (R2C backward z).
    int conj_lines[4] = {-1, -1, -1, -1};
    if (R2C && !forward) {
      for (std::size_t i = 0; i < self_conjugate.size() && i < 4; ++i) {
        conj_lines[i] = z_rank[static_cast<std::size_t>(self_conjugate[i])];
      }
    }

    const bool fp64 = sizeof(T) == 8;
    const std::string precision = fp64 ? "double2" : "float2";
    const std::string direction = forward ? "true" : "false";
    const int lines[] = {dim_y * planes, nx, static_cast<int>(ns)};
    for (int a = 0; a < 3; ++a) {
      const int n = dims[a];
      const bool multi = needs_multi_block(lengths[a]);
      const auto plan = plan_length(n, multi, lengths[a], fp64, forward);
      const int length = plan.length;
      const int radix = plan.radix;
      const bool rader = plan.generator != 0;
      const bool real_axis = R2C && (a == 0 || (a == 2 && !forward));
      const bool real_packed = a == 0 && packed;
      const bool convolved = length != n;
      const int bytes = static_cast<int>(complex_bytes);

      Pass& pass = d.pass[a];
      pass.paired = R2C && !forward && a == 0 && dim_x % 2 == 1;
      pass.map = upload_map(a == 0 ? x : a == 1 ? y : z);
      const int band = a == 0 ? x_band : 0;
      const bool plane_grid = a == 1;
      if (multi && plane_grid && std::int64_t{nx} * planes > INT_MAX) {
        throw NotImplementedError("SpFFT: GPU y transform count exceeds 32-bit indexing");
      }
      const int num_lines = multi && plane_grid ? nx * planes : lines[a];
      pass.shape.lines = num_lines;
      pass.shape.nx = nx;
      pass.shape.ny = dim_y;
      pass.shape.ns = static_cast<int>(ns);
      pass.shape.pitch = distributed && a != 0 ? 0 : static_cast<int>(plane);
      pass.shape.dim_x = stride;
      pass.shape.lo = lo;
      pass.shape.hi = hi;
      pass.shape.gap = gap;
      pass.shape.ranges = (a == 1 && y_ranges) || (a == 2 && z_ranges);
      pass.shape.scale = 1;
      if (a == 2) {
        std::copy(std::begin(conj_lines), std::end(conj_lines), pass.shape.self_conjugate);
      }
      const std::string args = precision + "," + std::to_string(a) + "," + std::to_string(n) + ",";
      const std::string suffix = "," + direction + (real_axis ? ",true" : ",false");
      const int prev = static_cast<int>(std::find(dims, dims + a, n) - dims);
      const bool reuse = prev < a;
      if (multi) {
        pass.length = length;
        int prefix = 1;
        for (int r : split_length(length)) {
          KernelPart part;
          // Adjacent lanes handle adjacent subtransforms to coalesce global accesses. Keep the
          // tile below 2048 complex values.
          const int group = r <= 512 ? 4 : 2;
          const auto expression = "&spfft::detail::gpu_fft::multi<" + args +
                                  std::to_string(length) + "," + std::to_string(prefix) + "," +
                                  std::to_string(r) + "," + std::to_string(group) + suffix;
          part.expression = expression + ">";
          part.blocks = (length / r + group - 1) / group;
          part.threads = group * ((r + 3) / 4);
          part.shared = group * r * static_cast<int>(complex_bytes);
          if (reuse) {
            part.root_offset = d.pass[prev].parts[pass.parts.size()].root_offset;
          } else {
            part.root_offset = roots_host.size();
            append_twiddles<T>(r, roots_host);
          }
          // Only the first stage reads the original space-domain samples.
          if (forward && a == 0 && prefix == 1) {
            multiply_x.shared = part.shared;
            multiply_x.expression = expression + ",true>";
          }
          pass.parts.push_back(part);
          prefix *= r;
        }
        // Bound the scratch independently of the grid volume. A two-stage direct transform needs
        // one intermediate, longer chains ping-pong.
        const int buffers = convolved || pass.parts.size() > 2 ? 2 : 1;
        constexpr std::size_t budget = 4 * 1024 * 1024;
        const std::size_t per_line = static_cast<std::size_t>(buffers) * length;
        // A rank with no lines still needs one FFT for the Bluestein setup.
        pass.batch = std::max(1, std::min(pass.transforms(num_lines),
                                          static_cast<int>(budget / complex_bytes / per_line)));
        scratch_size = std::max(scratch_size, per_line * static_cast<std::size_t>(pass.batch));
      } else {
        const Geometry geometry(a, length, bytes, radix, n);
        if (plane_grid) {
          pass.planes = planes;
        }
        pass.threads = geometry.threads * geometry.batch;
        // The y pass, and the Stockham kernels of the forward z pass, interleave their lines in
        // shared memory; the others store them one after the other, padded (line_stride()).
        const bool interleaved = a == 1 || (forward && a == 2 && !convolved && !real_packed);
        const int tile = rader         ? length + 2 * radix
                         : interleaved ? length
                                       : gpu_fft::line_stride(length, bytes);
        pass.shared = tile * geometry.batch * bytes;
        // Pair real rows across a complex convolution. Forward needs room to separate
        // the two spectra, backward can write both output rows directly.
        const int pair_bytes = forward ? n * geometry.batch * bytes : 0;
        const bool pair_rows =
            a == 0 && R2C && convolved &&
            static_cast<std::size_t>(pass.shared + pair_bytes) <= limits.shared_optin;
        if (pair_rows) {
          pass.paired = true;
          pass.shared += pair_bytes;
        }
        pass.blocks = (pass.transforms(num_lines) + geometry.batch - 1) / geometry.batch;
        auto select_kernel = [&](KernelPart& part, bool multiply) {
          if (!convolved) {
            const int size = real_packed ? dim_x : n;
            const void* fn = multiply
                                 ? gpu_fft::precompiled_multiply_x(size, fp64, real_axis)
                                 : gpu_fft::precompiled(a, size, band, fp64, forward, real_axis);
            if (fn && gpu_fft::precompiled_available(fn)) {
              part.kernel = Kernel{fn, false};
              return;
            }
          }
          if (real_packed) {
            part.expression = "&spfft::detail::gpu_fft::real_x<" + precision + "," +
                              std::to_string(n) + "," + direction;
          } else {
            part.expression = std::string("&spfft::detail::gpu_fft::") +
                              (convolved ? "convolution<" : "stockham<") + args +
                              (convolved ? std::to_string(length) + "," + std::to_string(radix)
                                         : std::to_string(band)) +
                              suffix;
          }
          if (pair_rows) {
            part.expression += multiply ? ",true,true>" : ",false,true>";
          } else {
            part.expression += multiply ? ",true>" : ">";
          }
        };
        select_kernel(pass, false);
        if (forward && a == 0) {
          multiply_x.shared = pass.shared;
          select_kernel(multiply_x, true);
        }
        pass.root_offset = reuse ? d.pass[prev].root_offset : roots_host.size();
        if (!reuse) {
          append_twiddles<T>(length / radix, roots_host);
        }
        if (real_packed) {
          for (int k = 0; k < n; ++k) {
            const double angle = 3.14159265358979323846 * k / n;
            roots_host.emplace_back(static_cast<T>(std::cos(angle)),
                                    static_cast<T>(std::sin(angle)));
          }
        }
      }
      if (reuse) {
        pass.chirp_offset = d.pass[prev].chirp_offset;
        continue;
      }
      if (convolved) {
        pass.chirp_offset = roots_host.size();
        const int p = n / radix;
        if (rader) {
          append_rader(p, plan.generator, roots_host);
        } else {
          // exp(i pi k^2 / p), with exact phase reduction before the conversion.
          for (int k = 0; k < p; ++k) {
            const double angle =
                3.14159265358979323846 * static_cast<double>((1LL * k * k) % (2LL * p)) / p;
            roots_host.emplace_back(static_cast<T>(std::cos(angle)),
                                    static_cast<T>(std::sin(angle)));
          }
        }
        pass.spectrum_offset = roots_host.size();
        roots_host.resize(roots_host.size() + static_cast<std::size_t>(length / radix));
        if (radix > gpu_fft::max_outer_butterfly) {
          append_twiddles(radix, roots_host, p);
        } else {
          append_stage_twiddles(p, radix, roots_host);
        }
      }
    }
  }

  // Compile the kernels without precompiled versions, all in one program.
  void compile() {
    std::vector<std::string> expressions;
    std::vector<KernelPart*> targets;
    std::vector<KernelPart*> all;
    for (Direction* d : {&bwd, &fwd}) {
      for (Pass& pass : d->pass) {
        if (pass.parts.empty()) {
          all.push_back(&pass);
        }
        for (KernelPart& part : pass.parts) {
          all.push_back(&part);
        }
      }
    }
    all.push_back(&multiply_x);
    for (KernelPart* k : all) {
      if (!k->kernel) {
        expressions.push_back(k->expression);
        targets.push_back(k);
      }
    }
    const std::vector<Kernel> kernels = gpu_fft::compile_kernels(expressions, ctx.device_id);
    for (std::size_t i = 0; i < targets.size(); ++i) {
      targets[i]->kernel = kernels[i];
    }
    for (KernelPart* k : all) {
      if (static_cast<std::size_t>(k->shared) > limits.shared_per_block) {
        gpu_fft::set_max_dynamic_shared(k->kernel, k->shared, ctx.device_id);
      }
    }
  }

  void launch_single(const Pass& pass, const void* in, void* out, double scale,
                     const T* multiplier) const {
    const void* indices = pass.map ? pass.map->data() : nullptr;
    const void* twiddles = roots.data() + pass.root_offset;
    Shape layout = pass.shape;
    layout.scale = scale;
    layout.multiplier = multiplier;
    void* args[] = {&in, &out, &indices, &twiddles, &layout};
    // A long z dimension can exceed the grid y limit of the y pass.
    constexpr int max_planes = 65535;
    int remaining = in ? pass.planes : 1;
    while (true) {
      const int height = std::min(remaining, max_planes);
      gpu_fft::launch(multiplier ? multiply_x.kernel : pass.kernel,
                      in ? static_cast<unsigned>(pass.blocks) : 1u, static_cast<unsigned>(height),
                      static_cast<unsigned>(pass.threads), static_cast<unsigned>(pass.shared),
                      ctx.stream, args);
      remaining -= height;
      if (remaining == 0) {
        break;
      }
      layout.first_plane += height;
    }
  }

  void launch_multi(const Pass& pass, const void* in, void* out, Complex* scratch, double scale,
                    const T* multiplier) const {
    const void* indices = pass.map ? pass.map->data() : nullptr;
    Shape layout = pass.shape;
    layout.scale = scale;
    layout.multiplier = multiplier;
    const void* chirp = pass.chirp_offset ? roots.data() + pass.chirp_offset : nullptr;
    const int lines = in ? pass.transforms(layout.lines) : 1;
    for (int first = 0; first < lines;) {
      const int count = std::min(pass.batch, lines - first);
      const void* src = in;
      int buffer = 0;
      // Complete all reads of a batch before scattering back to the grid. Batches own disjoint
      // lines, also of the in-place y pass.
      const int end = !in ? -1 : chirp ? 2 : 0;
      for (int phase = !in ? -1 : chirp ? 1 : 0; phase <= end; ++phase) {
        for (const KernelPart& part : pass.parts) {
          const bool last = phase == end && &part == &pass.parts.back();
          void* dst = last ? out
                           : static_cast<void*>(scratch + static_cast<std::size_t>(buffer) *
                                                              pass.batch * pass.length);
          const void* twiddles = roots.data() + part.root_offset;
          void* args[] = {&src, &dst, &indices, &twiddles, &chirp, &layout, &first, &phase};
          // Bluestein revisits the first stage for its inverse FFT on scratch.
          const bool multiply = multiplier && phase != 2 && &part == &pass.parts.front();
          gpu_fft::launch(multiply ? multiply_x.kernel : part.kernel,
                          static_cast<unsigned>(count * part.blocks), 1,
                          static_cast<unsigned>(part.threads), static_cast<unsigned>(part.shared),
                          ctx.stream, args);
          src = dst;
          buffer ^= 1;
        }
      }
      first += count;
    }
  }

  // Run a pass from in to out (setup: in == nullptr computes the convolution spectrum into out).
  void run_pass(const Pass& pass, const void* in, void* out, Complex* scratch, double scale,
                const T* multiplier = nullptr) const {
    if (in && (pass.shape.lines == 0 || pass.planes == 0)) {
      return;
    }
    if (pass.parts.empty()) {
      launch_single(pass, in, out, scale, multiplier);
    } else {
      launch_multi(pass, in, out, scratch, scale, multiplier);
    }
  }

  [[nodiscard]] double scale(bool scaled) const noexcept { return scaled ? scale_factor() : 1.0; }

  // Work buffer parts: the grid (if needed), then the scratch of the multi-block passes.
  [[nodiscard]] static std::size_t aligned(std::size_t count) noexcept {
    constexpr std::size_t step = kGpuAlignment / sizeof(Complex);
    return (count + step - 1) / step * step;
  }
  [[nodiscard]] std::size_t backward_grid() const noexcept {
    return separate_spectrum ? aligned(bwd.grid_size) : 0;
  }
  [[nodiscard]] std::size_t forward_grid() const noexcept { return aligned(fwd.grid_size); }

  GpuContext ctx;
  gpu_fft::DeviceLimits limits;

  // Sticks: x * dim_y + y of the sticks of all ranks (distributed plans, in rank order) or of
  // this rank, and the stick * dim_z + z of each local value.
  IntType ns = 0;
  int planes = 0;
  bool distributed = false;
  int rank = 0;
  std::vector<int> indices;
  std::vector<int> value_indices;
  std::vector<int> counts;  // sticks per rank
  std::vector<int> begin;   // first stick of each rank
  std::vector<IntType> self_conjugate;

  std::vector<std::pair<std::vector<int>, MapBuffer>> host_maps;  // during construction
  Direction bwd;
  Direction fwd;
  // Alternative input kernel for forward x. Shares launch geometry and twiddles with fwd.
  KernelPart multiply_x;
  bool separate_spectrum = false;
  std::size_t scratch_size = 0;
  GpuBuffer<Complex> roots;
};

template <SupportedFloat T, bool R2C>
GpuFft<T, R2C>::GpuFft(const GpuContext& ctx, const PlanLayout& layout, const LocalStickData& local,
                       const GpuExchangeLayout* exchange)
    : impl_(std::make_unique<Impl>(ctx, layout, local, exchange)) {}

template <SupportedFloat T, bool R2C>
GpuFft<T, R2C>::~GpuFft() = default;

template <SupportedFloat T, bool R2C>
std::size_t GpuFft<T, R2C>::backward_work_size() const noexcept {
  return impl_->backward_grid() + impl_->scratch_size;
}

template <SupportedFloat T, bool R2C>
void GpuFft<T, R2C>::backward(const Complex* input, Space* output, Complex* work, bool scaled) {
  const Impl& m = *impl_;
  const auto& pass = m.bwd.pass;
  Complex* grid = m.separate_spectrum ? work : reinterpret_cast<Complex*>(output);
  Complex* scratch = work ? work + m.backward_grid() : nullptr;
  m.run_pass(pass[2], input, grid, scratch, m.scale(scaled));
  m.run_pass(pass[1], grid, grid, scratch, 1.0);
  m.run_pass(pass[0], grid, output, scratch, 1.0);
}

template <SupportedFloat T, bool R2C>
std::size_t GpuFft<T, R2C>::forward_work_size() const noexcept {
  return impl_->forward_grid() + impl_->scratch_size;
}

template <SupportedFloat T, bool R2C>
void GpuFft<T, R2C>::forward(const Space* input, Complex* output, Complex* work, bool scaled,
                             const T* multiplier) {
  const Impl& m = *impl_;
  const auto& pass = m.fwd.pass;
  Complex* grid = work;
  Complex* scratch = work + m.forward_grid();
  m.run_pass(pass[0], input, grid, scratch, 1.0, multiplier);
  m.run_pass(pass[1], grid, grid, scratch, 1.0);
  m.run_pass(pass[2], grid, output, scratch, m.scale(scaled));
}

template <SupportedFloat T, bool R2C>
std::size_t GpuFft<T, R2C>::backward_z_work_size() const noexcept {
  return impl_->scratch_size;
}

template <SupportedFloat T, bool R2C>
void GpuFft<T, R2C>::backward_z(const Complex* input, Complex* freq_buf, Complex* work,
                                bool scaled) {
  const Impl& m = *impl_;
  m.run_pass(m.bwd.pass[2], input, freq_buf, work, m.scale(scaled));
}

template <SupportedFloat T, bool R2C>
std::size_t GpuFft<T, R2C>::backward_xy_work_size() const noexcept {
  return backward_work_size();
}

template <SupportedFloat T, bool R2C>
void GpuFft<T, R2C>::backward_xy(const Complex* space_buf, Space* output, Complex* work) {
  const Impl& m = *impl_;
  const auto& pass = m.bwd.pass;
  Complex* grid = m.separate_spectrum ? work : reinterpret_cast<Complex*>(output);
  Complex* scratch = work ? work + m.backward_grid() : nullptr;
  m.run_pass(pass[1], space_buf, grid, scratch, 1.0);
  m.run_pass(pass[0], grid, output, scratch, 1.0);
}

template <SupportedFloat T, bool R2C>
std::size_t GpuFft<T, R2C>::forward_xy_work_size() const noexcept {
  return forward_work_size();
}

template <SupportedFloat T, bool R2C>
void GpuFft<T, R2C>::forward_xy(const Space* input, Complex* space_buf, Complex* work,
                                const T* multiplier) {
  const Impl& m = *impl_;
  const auto& pass = m.fwd.pass;
  Complex* grid = work;
  Complex* scratch = work + m.forward_grid();
  m.run_pass(pass[0], input, grid, scratch, 1.0, multiplier);
  m.run_pass(pass[1], grid, space_buf, scratch, 1.0);
}

template <SupportedFloat T, bool R2C>
std::size_t GpuFft<T, R2C>::forward_z_work_size() const noexcept {
  return impl_->scratch_size;
}

template <SupportedFloat T, bool R2C>
void GpuFft<T, R2C>::forward_z(const Complex* freq_buf, Complex* output, Complex* work,
                               bool scaled) {
  const Impl& m = *impl_;
  m.run_pass(m.fwd.pass[2], freq_buf, output, work, m.scale(scaled));
}

template class GpuFft<float, false>;
template class GpuFft<double, false>;
template class GpuFft<float, true>;
template class GpuFft<double, true>;

}  // namespace spfft::detail
