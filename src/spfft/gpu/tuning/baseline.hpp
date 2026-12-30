// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <algorithm>
#include <bit>
#include <span>
#include <utility>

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
    if (policy.whole_warps && radix == 1 && n == transform_length && factors.radix[0] >= 11 &&
        policy.warp % threads == 0 && threads * batch > policy.warp) {
      batch -= batch % (policy.warp / threads);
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

// Replace the parameters of a direct pass of length n by those of Policy::two_stage. Returns false
// if the policy does not cover the length.
constexpr bool apply_two_stage(Parameters& p, const PassRequest& q, int n, const Profile& profile) {
  const auto& two = profile.policy.two_stage;
  if (two.max_radix == 0 || n < two.min_length || n > two.max_radix * two.max_radix) return false;
  const bool real_x = q.real && q.axis == 0;
  if (real_x && n > two.max_real_x_length) return false;
  if (q.real && q.axis == 2 && !q.forward && n <= two.max_three_stage_real_z_length &&
      p.order.count >= 3 && p.order.radix[0] < 11) {
    return false;
  }
  for (const auto& table : {profile.direct_orders, profile.orders}) {
    for (const auto& order : table) {
      if (order.n == n) return false;
    }
  }
  int wide = 0;
  for (int b = 2; b * b <= n; ++b) {
    if (n % b == 0 && n / b <= two.max_radix) wide = n / b;
  }
  if (!wide) return false;
  const int narrow = n / wide;
  const bool wide_last = !q.forward && !real_x;
  const RadixOrder order[] = {{n, wide_last ? Radices{narrow, wide} : Radices{wide, narrow}}};
  p.threads = wide;
  p.batch = std::clamp(int(std::bit_floor(unsigned(two.block_threads / wide))), 1, two.max_batch);
  p.stride = line_stride(n, q.bytes, profile.policy, order);
  p.order = Factors(n, order);
  return true;
}

// Extend `radices` by factors of n in [2, max_radix], in descending order. Keeps the best complete
// list in `best`: the fewest factors, then the largest smallest one, then the smallest sum.
constexpr void search_balanced(int n, int max_radix, Radices& radices, Radices& best) {
  if (n == 1) {
    const auto sum = [](const Radices& r) {
      int total = 0;
      for (int v : r) total += v;
      return total;
    };
    const auto last = [](const Radices& r) { return r.values[r.count - 1]; };
    if (best.empty() || radices.count < best.count ||
        (radices.count == best.count &&
         (last(radices) > last(best) ||
          (last(radices) == last(best) && sum(radices) < sum(best))))) {
      best = radices;
    }
    return;
  }
  if (!best.empty() && radices.count >= best.count) return;
  for (int r = std::min(n, max_radix); r >= 2; --r) {
    if (n % r) continue;
    radices.push_back(r);
    search_balanced(n / r, r, radices, best);
    --radices.count;
  }
}

// Radices of an FFT of length n in ascending order: every prime factor of 11 or more, and the rest
// split into as few radices of at most max_radix as possible, as equal as possible.
constexpr Radices balanced_radices(int n, int max_radix) {
  Radices wide, narrow, current;
  for (int r : {31, 29, 23, 19, 17, 13, 11}) {
    for (; n % r == 0; n /= r) wide.push_back(r);
  }
  if (n > 1) search_balanced(n, max_radix, current, narrow);
  Radices result;
  for (int i = narrow.count; i-- > 0;) result.push_back(narrow.values[i]);
  for (int i = wide.count; i-- > 0;) result.push_back(wide.values[i]);
  return result;
}

// Radix order, threads per line and lines per block of Policy::balanced.
struct BalancedGeometry {
  Radices order;
  int threads = 0, batch = 0;
};

// Parameters of a single-block tile of n values that holds `split` interleaved FFTs. length: of the
// transform, equal to n for direct FFTs, longer for Rader and shorter for Bluestein. threads: per
// line for a pass with few lines, or 0. Returns no threads if the policy does not cover the tile.
constexpr BalancedGeometry balanced_geometry(const PassRequest& q, int n, int split, int length,
                                             const Policy& policy, int threads = 0) {
  const auto& rule = policy.balanced;
  if (!rule.max_radix || n < rule.min_length || n > rule.max_length) return {};
  const int inner = n / split;
  const bool x = q.axis == 0, direct = n == length, rader = n < length;
  // Passes that start with the widest radix. It needs no twiddles there, but backward y and z
  // passes, real x aside, and forward complex x passes are faster if they end with it.
  const bool wide_first = x ? q.real || !q.forward : q.forward;

  Radices m = balanced_radices(inner, rule.max_radix);
  if (m.count < 2) return {};
  const int widest = m.values[m.count - 1];
  if (widest >= 11 || (direct && n > policy.warp && m.values[1] < 4)) {
    m = balanced_radices(inner, rule.max_merged_radix);
  }

  BalancedGeometry g;
  int rows = std::max(1, rule.row_bytes / q.bytes);
  if (n > length) rows = std::min(rows, rule.narrow_rows);
  int x_threads = 128;  // per block
  if (direct && widest >= 17) {
    const int cofactor = n / widest;
    x_threads = policy.warp;
    if (cofactor <= 16) {
      // Two stages, even if the cofactor is wider than the other radices.
      g.order = wide_first ? Radices{widest, cofactor} : Radices{cofactor, widest};
      g.threads = !x && !q.forward ? std::max(widest, cofactor)
                                   : std::max(cofactor, n / std::max(cofactor, 8));
      if (threads) g.threads = threads;
      if (q.axis == 2 && !q.forward) {
        rows = std::min(rows, rule.narrow_rows);
      } else if (q.forward) {
        // Few threads leave room for more rows.
        rows = std::max(rows, std::min(256 / g.threads, 32 * 1024 / (n * q.bytes)));
      }
    } else {
      // The butterflies of a wide radix set the register count of all threads. Few lines of many
      // threads were slower in real forward x and, from radix 23, in FP32 z passes.
      if (m.count != 3 || (x && q.real && q.forward)) return {};
      if (widest >= 23 && q.axis == 2 && q.bytes == 8) return {};
      const int a = m.values[0], b = m.values[1];
      g.order = widest >= 23 ? Radices{b, a, widest} : Radices{b, widest, a};
      g.threads = n / b;
    }
  } else if (m.count == 2) {
    g.order = wide_first ? Radices{m.values[1], m.values[0]} : m;
    g.threads = n / m.values[0];
    if (rader && widest < 11 && n <= rule.max_short_rader_length) {
      // More threads than butterflies spread the loads, stores and spectrum products.
      g.threads *= n <= policy.warp ? 3 : x ? 1 : 2;
    }
  } else {
    // One thread per butterfly of the smallest radix, unless a block then holds less than a cache
    // line per row. The next radix takes its place in that case, and for Rader and short x passes.
    const int tile = rader ? n + 2 * split : n;
    const int full = std::max(1, std::min(rows, 64 * 1024 / (tile * q.bytes)));
    const auto fits = [&](int count) {
      return x ? count <= rule.max_x_threads : count * full <= 1024;
    };
    const bool second =
        !fits(n / m.values[0]) || rader || (direct && x && n <= rule.max_short_x_length);
    // Rader tiles keep the order of the second smallest radix, but short ones and those of a prime
    // length run faster with the threads of the smallest, unless that is a large step.
    const bool small_step = 2 * m.values[1] <= 3 * m.values[0];
    const bool more_threads =
        rader && widest < 11 && m.count == 3 && fits(n / m.values[0]) &&
        rule.max_short_rader_length > 0 &&
        (n <= rule.max_short_rader_length ? !x || small_step : split == 1 && small_step);
    if (second) {
      g.order = {m.values[1], m.values[0]};
      for (int i = m.count; i-- > (m.count > 3 ? 3 : 2);) g.order.push_back(m.values[i]);
      if (m.count > 3) g.order.push_back(m.values[2]);
    } else {
      g.order = {m.values[0]};
      for (int i = m.count; i-- > 2;) g.order.push_back(m.values[i]);
      g.order.push_back(m.values[1]);
    }
    g.threads = n / m.values[second && !more_threads ? 1 : 0];
  }
  if (threads) g.threads = threads;
  if (g.threads > 1024) return {};
  const int tile = rader ? n + 2 * split : n;
  int block_threads = 1024;
  if (q.bytes == 16 && widest >= 23) {
    block_threads = widest >= 29 ? rule.max_radix29_block_threads : rule.max_radix23_block_threads;
  }
  g.batch = std::min({x ? std::max(1, x_threads / g.threads) : rows,
                      std::max(1, block_threads / g.threads), 64 * 1024 / (tile * q.bytes)});
  if (g.batch < 1) return {};
  return g;
}

// Baseline parameters of a single-block stage: tile length n, split radix, and logical transform
// length. packed: see Geometry. threads: threads per line for a pass with few lines, or 0.
constexpr Parameters defaults(const PassRequest& q, int n, int radix, int length,
                              const Profile& profile, bool packed = false, int threads = 0) {
  const int axis = q.axis;
  const int bytes = q.bytes;
  const Geometry g(axis, n, bytes, radix, length, profile, packed, threads);
  const auto direct =
      radix == 1 && n == length ? profile.direct_orders : std::span<const RadixOrder>{};
  Parameters p{g.threads, g.batch, line_stride(n, bytes, profile.policy, profile.orders, direct),
               Factors(n / radix, profile.orders, direct), Factors(radix, profile.orders)};
  if (const auto balanced = balanced_geometry(q, n, radix, length, profile.policy, threads);
      balanced.threads) {
    const RadixOrder order[] = {{n / radix, balanced.order}};
    p.threads = balanced.threads;
    p.batch = balanced.batch;
    p.order = Factors(n / radix, order);
    p.stride = line_stride(n, bytes, profile.policy, order);
    return p;
  }
  if (radix != 1 || n != length) return p;
  const bool real_x = q.real && axis == 0;
  if (!threads && apply_two_stage(p, q, n, profile)) return p;
  if (axis == 0 && p.order.count == 1 && profile.policy.max_single_radix_x_batch) {
    p.batch = std::min(p.batch, profile.policy.max_single_radix_x_batch);
  }
  const auto& wide = profile.policy.wide_last;
  if (wide.min_radix > 0 && n <= wide.max_length && !q.forward && !real_x && p.order.count == 2 &&
      p.order.radix[0] >= wide.min_radix) {
    std::swap(p.order.radix[0], p.order.radix[1]);
  }
  return p;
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
// line-ranged rules. The batch is reduced to the shared memory of the profile, unless the rule is
// exact. Shared by the AOT catalog and the planner.
constexpr Parameters resolve_direct_parameters(const Profile& profile, const PassRequest& q,
                                               int tile, int variant = 0) {
  const bool packed = q.real && q.axis == 0 && tile != q.n;
  auto p = defaults(q, tile, 1, tile, profile, packed);
  if (variant > 0) {
    if (const int threads = few_line_option(profile.policy, p, q.axis, tile, variant - 1)) {
      p = defaults(q, tile, 1, tile, profile, packed, threads);
    }
  }
  if (const auto* entry = find_static_parameter_entry(profile, q, tile)) {
    auto tuned = p;
    if (apply_rule(tuned, entry->rule, tile, 1)) {
      if (entry->rule.exact) return tuned;
      p = tuned;
    }
  }
  // y and forward z passes interleave their lines without padding.
  const bool interleaved = q.axis == 1 || (q.axis == 2 && q.forward);
  const long long line_bytes = 1LL * (interleaved ? tile : p.stride) * q.bytes;
  const auto fitting = static_cast<int>(profile.policy.max_shared_bytes / line_bytes);
  // A single line that does not fit is left to the planner, which knows the device.
  p.batch = std::min(p.batch, std::max(1, fitting));
  return p;
}

}  // namespace spfft::detail::gpu_fft
