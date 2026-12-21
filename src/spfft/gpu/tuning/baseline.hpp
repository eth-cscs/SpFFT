// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <algorithm>
#include <bit>
#include <span>

#include "spfft/gpu/tuning/types.hpp"

// Generic constexpr baseline policy shared by the runtime planner and the AOT catalog.
// All vendor- and architecture-specific choices come through Policy and Profile.
namespace spfft::detail::gpu_fft {

// Shared memory elements per line of a single-block transform of length n whose lines are stored
// one after the other (x, z backward). The first Stockham stage of radix R stores with a stride of
// R values: for 16-byte values, a gcd(R, 8)-way bank conflict. When Policy::pad_fp64_bank_conflicts
// is enabled, lengths with a first radix of 4 or 8 (other than powers of two, which use an XOR
// swizzle) are padded by one value every 128 bytes.
inline constexpr int line_stride(int n, int complex_bytes, const Policy& policy,
                                 std::span<const RadixOrder> orders = {},
                                 std::span<const RadixOrder> direct = {}) {
  if (!policy.pad_fp64_bank_conflicts || complex_bytes != 16 || (n & (n - 1)) == 0 ||
      Factors(n, orders, direct).radix[0] % 4 != 0) {
    return n;
  }
  return n + n / 8;
}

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
  // packed: the half-length FFT of a packed real x pass (real_x kernel).
  // line_threads: replaces the derived thread count; the lines per block follow from it.
  constexpr Geometry(int axis, int n, int complex_bytes, int radix, int transform_length,
                     const Profile& profile, bool packed = false, int line_threads = 0)
      : threads(radix == 1 && n == transform_length
                    ? threads_per_line(n, profile.orders, profile.direct_orders)
                    : convolution_threads(n, radix, profile.orders)),
        batch(1) {
    const Policy& policy = profile.policy;
    const Factors factors(n, profile.orders,
                          radix == 1 && n == transform_length ? profile.direct_orders
                                                              : std::span<const RadixOrder>{});
    const bool rader = n < transform_length;
    if (const auto& wide = policy.compact_wide; wide.min_radix > 0 && radix == 1 &&
                                                n == transform_length && n >= wide.min_length &&
                                                factors.radix[0] >= wide.min_radix) {
      const int count = n / factors.radix[0];
      const bool paired = Factors(count).radix[0] >= 11;
      if (count <= 16 && (!paired || factors.radix[0] >= wide.min_paired_radix)) {
        threads = std::bit_ceil(static_cast<unsigned>(count));
      }
    }
    // The packed real x kernel loads and stores each row in runs of one value per thread before
    // and after the FFT. When policy.packed_real_min_threads > 1, raise threads to the smallest
    // butterfly count meeting that floor (skipping wide first butterflies of radix >= 11).
    if (packed && policy.packed_real_min_threads > 1 && threads < policy.packed_real_min_threads &&
        factors.radix[0] < 11) {
      int wide = threads;
      for (int i = 0; i < factors.count; ++i) {
        const int count = n / factors.radix[i];
        if (count >= policy.packed_real_min_threads
                ? (wide < policy.packed_real_min_threads || count < wide)
                : (wide < policy.packed_real_min_threads && count > wide)) {
          wide = count;
        }
      }
      threads = wide;
    }
    if (line_threads) threads = line_threads;
    // With n / 11 threads, a radix-8 stage leaves its second group of lanes three-eighths full.
    // With a radix-5 stage, both counts leave partial groups and n / 11 is faster.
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
    if (axis == 0 && policy.warp == 32 && threads >= 28 && threads <= 32) {
      batch = 1;
    }
    if (axis != 0 && batch == 5 && threads >= 32) {
      batch = 4;
    }
    if (axis == 1 && threads > 25 && threads < 32) {
      batch = 4;
    }
    // Strided y and z passes read and write batch adjacent values per grid row. Meet the profile's
    // minimum row transfer width while staying within 1024 threads and 64 KiB of shared memory.
    const int min_row_bytes =
        axis == 1 ? policy.min_y_row_bytes
                  : std::max(policy.min_z_row_bytes, policy.min_z_row_elements * complex_bytes);
    // Each Rader subtransform saves x[0] and the DC value alongside the tile.
    const auto direct =
        radix == 1 && n == transform_length ? profile.direct_orders : std::span<const RadixOrder>{};
    const int tile =
        rader ? n + 2 * radix : line_stride(n, complex_bytes, policy, profile.orders, direct);
    if (axis != 0 && batch * complex_bytes < min_row_bytes) {
      const int wide = min_row_bytes / complex_bytes;
      if (wide * threads <= 1024 && tile * wide * complex_bytes <= 64 * 1024) {
        batch = wide;
      }
    }
  }
};

// Number of few-line thread-count options enabled for axis under policy.
constexpr int line_thread_options(const Policy& policy, int axis) {
  return axis == 2 ? policy.few_line.z_max_options : axis == 1 ? policy.few_line.y_max_options : 0;
}

// Thread counts a pass with few lines may use instead of the baseline: one thread per butterfly
// of a radix of the order, above the baseline count, in increasing order. option is 0-based;
// returns 0 past the last available option.
constexpr int few_line_option(const Policy& policy, const Parameters& p, int axis, int n,
                              int option) {
  if (option < 0 || option >= line_thread_options(policy, axis)) return 0;
  if (!policy.few_line.allow_pow2 && (n & (n - 1)) == 0) return 0;
  if (p.order.radix[0] > policy.few_line.max_first_radix) return 0;
  const int max_threads = axis == 1 && policy.few_line.y_thread_budget > 0
                              ? std::min(1024, policy.few_line.y_thread_budget)
                              : 1024;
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

// Baseline parameters of a single-block stage: tile length n, split radix, and logical transform
// length.
constexpr Parameters defaults(int axis, int n, int bytes, int radix, int length,
                              const Profile& profile, bool packed = false, int threads = 0) {
  const Geometry g(axis, n, bytes, radix, length, profile, packed, threads);
  const auto direct =
      radix == 1 && n == length ? profile.direct_orders : std::span<const RadixOrder>{};
  return {g.threads, g.batch, line_stride(n, bytes, profile.policy, profile.orders, direct),
          Factors(n / radix, profile.orders, direct), Factors(radix, profile.orders)};
}

// First parameter rule in profile matching a direct single-block pass without a line range.
constexpr const ParameterEntry* find_static_parameter_entry(const Profile& profile,
                                                            const PassRequest& q, int tile) {
  for (const auto& entry : profile.parameters) {
    if (!entry.match.limits_lines() && entry.match.fields(q) &&
        entry.stage(tile, Algorithm{tile}, false, tile)) {
      return &entry;
    }
  }
  return nullptr;
}

// Resolve parameters for a direct single-block pass of tile length `tile` under `profile` and
// few-line `variant` (0 for baseline, 1..line_thread_options for scaled thread counts), excluding
// line-ranged rules and device-limit batch clamping. Shared by the AOT catalog and the planner.
constexpr Parameters resolve_direct_parameters(const Profile& profile, const PassRequest& q,
                                               int tile, int variant = 0) {
  const bool packed = q.real && q.axis == 0 && tile != q.n;
  auto p = defaults(q.axis, tile, q.bytes, 1, tile, profile, packed);
  if (variant > 0) {
    if (const int threads = few_line_option(profile.policy, p, q.axis, tile, variant - 1)) {
      p = defaults(q.axis, tile, q.bytes, 1, tile, profile, packed, threads);
    }
  }
  if (const auto* entry = find_static_parameter_entry(profile, q, tile)) {
    auto tuned = p;
    if (apply_rule(tuned, entry->rule, tile, 1)) return tuned;
  }
  return p;
}

}  // namespace spfft::detail::gpu_fft
