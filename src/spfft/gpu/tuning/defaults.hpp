// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/config.h>
#include <initializer_list>
#include <span>
#include <spfft/exceptions.hpp>

// Baseline launch policy shared by all architectures of a backend. Architecture profiles
// (tuning/profiles.hpp) refine it. Also evaluated at compile time to generate the AOT catalog.
namespace spfft::detail::gpu_fft {

// A short list of radices or factors in execution order, usable in constant expressions.
struct Radices {
  static constexpr int capacity = 16;
  int values[capacity]{};
  int count = 0;

  constexpr Radices() = default;
  constexpr Radices(std::initializer_list<int> list) {
    for (int v : list) push_back(v);
  }
  constexpr void push_back(int v) {
    if (count == capacity) throw InputError("SpFFT: too many GPU FFT radices");
    values[count++] = v;
  }
  constexpr void clear() { count = 0; }
  constexpr bool empty() const { return count == 0; }
  constexpr int size() const { return count; }
  constexpr const int* begin() const { return values; }
  constexpr const int* end() const { return values + count; }
  constexpr bool operator==(const Radices& other) const {
    if (count != other.count) return false;
    for (int i = 0; i < count; ++i) {
      if (values[i] != other.values[i]) return false;
    }
    return true;
  }
};

// A measured radix order for one FFT length. It replaces the default factorization everywhere,
// including the planner's cost estimates.
struct RadixOrder {
  int n;
  Radices radices;
};

// Inputs of the baseline policy. warp and amd describe the backend hardware: warp drives lane
// occupancy, amd the vendor's memory system (shared-memory banks, cache-line size). orders
// comes from the architecture profile.
struct Traits {
  int warp;  // threads per warp or wavefront
  bool amd;
  std::span<const RadixOrder> orders{};
  // Orders measured on direct FFTs only. They do not apply to convolution tiles or to the
  // planner's cost estimates, and take precedence over orders.
  std::span<const RadixOrder> direct_orders{};
};

// Backend hardware of the AOT catalog. Each catalog entry adds the orders of one profile.
#ifdef SPFFT_ROCM
inline constexpr Traits aot_backend{64, true};
#else
inline constexpr Traits aot_backend{32, false};
#endif

// Radices of a Stockham FFT of length n, in stage order. The same order drives the host twiddle
// table and both compilers. remainder != 1 if n has a prime factor greater than 31.
struct Factors {
  int radix[32]{};
  int count = 0;
  int remainder;
  constexpr bool operator==(const Factors&) const = default;

  // direct: orders that take precedence, see Traits::direct_orders.
  constexpr explicit Factors(int n, std::span<const RadixOrder> orders = {},
                             std::span<const RadixOrder> direct = {})
      : remainder(n) {
    for (const auto& table : {direct, orders}) {
      for (const auto& order : table) {
        if (order.n == n) {
          for (int r : order.radices) {
            radix[count++] = r;
          }
          remainder = 1;
          return;
        }
      }
    }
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

// Shared memory elements per line of a single-block transform of length n whose lines are stored
// one after the other (x, z backward). The first Stockham stage of radix R stores with a stride of
// R values: for 16-byte values, a gcd(R, 8)-way bank conflict. Lengths of a first radix 4 or 8
// (other than powers of two, which use an XOR swizzle) are padded by one value every 128 bytes,
// which removes it. Elsewhere the padding costs more (registers, occupancy) than it saves.
inline constexpr int line_stride(int n, int complex_bytes, bool amd) {
  if (amd) {
    // AMD GPUs: the padding was slower than the bank conflicts it removes.
    (void)complex_bytes;
    return n;
  }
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
  static constexpr int threads_per_line(int n, std::span<const RadixOrder> orders = {},
                                        std::span<const RadixOrder> direct = {}) {
    int threads = 1;
    const Factors factors(n, orders, direct);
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
  static constexpr int convolution_threads(int n, int radix,
                                           std::span<const RadixOrder> orders = {}) {
    if (radix == 1 || n > max_convolution_tile) return threads_per_line(n, orders);
    const int first = Factors(n / radix, orders).radix[0];
    return first >= 11 ? n / first : radix * threads_per_line(n / radix, orders);
  }

  // The FFT tile is shorter than the transform for Rader and longer for Bluestein.
  // Size-specific choices measured on one architecture belong in its profile instead.
  // packed: the half-length FFT of a packed real x pass (real_x kernel). line_threads:
  // replaces the derived thread count; the lines per block follow from it.
  constexpr Geometry(int axis, int n, int complex_bytes, int radix, int transform_length,
                     const Traits& traits, bool packed = false, int line_threads = 0)
      : threads(radix == 1 && n == transform_length
                    ? threads_per_line(n, traits.orders, traits.direct_orders)
                    : convolution_threads(n, radix, traits.orders)),
        batch(1) {
    const bool amd = traits.amd;
    const Factors factors(
        n, traits.orders,
        radix == 1 && n == transform_length ? traits.direct_orders : std::span<const RadixOrder>{});
    const bool rader = n < transform_length;
    // The packed real x kernel loads and stores each row in runs of one value per thread before
    // and after the FFT. Below eight threads per line, a warp touches many short runs. Use the
    // smallest butterfly count of at least eight, which also keeps every lane busy in that
    // stage, or the largest one. Measured on a GH200: 3-10% for half lengths 24-56. Not for a
    // wide first butterfly (radix 11 or more), which has its own thread count below: one thread
    // per butterfly of the small radix leaves most threads idle in the wide stage (for half
    // lengths 38-62, up to 90% slower).
    if (packed && !amd && threads < 8 && factors.radix[0] < 11) {
      int wide = threads;
      for (int i = 0; i < factors.count; ++i) {
        const int count = n / factors.radix[i];
        if (count >= 8 ? (wide < 8 || count < wide) : (wide < 8 && count > wide)) wide = count;
      }
      threads = wide;
    }
    if (line_threads) threads = line_threads;
    // With n / 11 threads, a radix-8 stage would leave its second group of lanes
    // three-eighths full. With a radix-5 stage, both counts leave partial groups,
    // and n / 11 was faster backward on a GH200 (880 = 11 x 8 x 5 x 2).
    if (rader && radix == 1 && factors.radix[0] == 11 && (n % 8 != 0 || n % 5 == 0)) {
      threads = n / factors.radix[0];
    }
    const int target = axis == 0 || n <= 128 ? 128 : 256;
    if (threads < target) {
      batch = target / threads;
    }
    // Wide butterflies use more registers and shared memory per thread.
    if (factors.radix[0] >= 11) {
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
    // Keep x blocks short: one warp for a row that nearly fills a 32-wide warp. With 64-wide
    // wavefronts, one such row would leave half of the lanes idle. For y and z prefer multiples
    // of four adjacent columns for aligned transfers.
    if (axis == 0 && traits.warp == 32 && threads >= 28 && threads <= 32) {
      batch = 1;
    }
    if (axis != 0 && batch == 5 && threads >= 32) {
      batch = 4;
    }
    if (axis == 1 && threads > 25 && threads < 32) {
      batch = 4;
    }
    // The y and z passes access the grid with a stride: each block reads and writes batch
    // adjacent values per grid row. Keep that at least 64 bytes (more was slower on a GH200),
    // while the block stays within 1024 threads and 64 KiB of shared memory.
    // AMD GPUs (128-byte cache lines): 128 bytes for y, eight values for z.
    const int min_row_bytes = !amd ? 64 : axis == 1 ? 128 : 8 * complex_bytes;
    // Each Rader subtransform saves x[0] and the DC value alongside the tile.
    const int tile = rader ? n + 2 * radix : line_stride(n, complex_bytes, amd);
    if (axis != 0 && batch * complex_bytes < min_row_bytes) {
      const int wide = min_row_bytes / complex_bytes;
      if (wide * threads <= 1024 && tile * wide * complex_bytes <= 64 * 1024) {
        batch = wide;
      }
    }
  }
};

struct Parameters {
  int threads, batch, stride;
  Factors order;
  Factors outer{1};
  constexpr bool operator==(const Parameters&) const = default;
};

// Thread counts a pass with few lines may use instead of the baseline (see few_line_threads in
// fft_planner.cpp): one thread per butterfly of a radix of the order, above the baseline count,
// in increasing order. The AOT catalog precompiles each of them. option is 0-based; returns 0
// past the last option of the axis (line_thread_options). On NVIDIA GPUs only z passes, and not
// for powers of two, which did not gain on a GH200, nor for a wide first butterfly (radix 11 or
// more), whose stage would leave most threads idle. On AMD GPUs also the first option of y
// passes, and both kinds of length gained on an MI300A as long as the pass stays small.
inline constexpr int max_z_thread_options = 4;
inline constexpr int amd_y_thread_budget = 320;
constexpr int line_thread_options(int axis, bool amd) {
  return axis == 2 ? max_z_thread_options : axis == 1 && amd ? 1 : 0;
}
constexpr int few_line_option(const Parameters& p, int axis, int n, int option, bool amd) {
  if (option >= line_thread_options(axis, amd)) return 0;
  if (!amd && ((n & (n - 1)) == 0 || p.order.radix[0] >= 11)) return 0;
  const int max_threads = axis == 1 && amd ? amd_y_thread_budget : 1024;
  int previous = p.threads;
  for (int k = 0; k <= option; ++k) {
    int next = 0;
    for (int i = 0; i < p.order.count; ++i) {
      const int count = n / p.order.radix[i];
      if (count > previous && count <= max_threads && (!next || count < next)) next = count;
    }
    if (!next) return 0;
    previous = next;
  }
  return previous;
}

// Baseline parameters of a single-block stage: tile length n, split radix and the length of
// the transform it computes.
constexpr Parameters defaults(int axis, int n, int bytes, int radix, int length,
                              const Traits& traits, bool packed = false, int threads = 0) {
  const Geometry g(axis, n, bytes, radix, length, traits, packed, threads);
  const auto direct =
      radix == 1 && n == length ? traits.direct_orders : std::span<const RadixOrder>{};
  return {g.threads, g.batch, line_stride(n, bytes, traits.amd),
          Factors(n / radix, traits.orders, direct), Factors(radix, traits.orders)};
}

}  // namespace spfft::detail::gpu_fft
