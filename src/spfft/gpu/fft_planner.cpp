// SPDX-License-Identifier: BSD-3-Clause
#include <algorithm>
#include <climits>
#include <cmath>
#include <spfft/exceptions.hpp>
#include "spfft/gpu/fft_common.hpp"
#include "spfft/gpu/tuning/profiles.hpp"
namespace spfft::detail::gpu_fft {
namespace {
using Orders = std::span<const RadixOrder>;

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
int stage_work(int n, Orders orders) {
  const int threads = Geometry::threads_per_line(n, orders);
  const Factors factors(n, orders);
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

int padded_length(int p, int radix, Orders orders) {
  int best = fft_length(p);
  int work = stage_work(best, orders);
  const int limit = std::min(best * 13 / 10, gpu_fft::max_convolution_tile / radix);
  for (int m = best + 1; m <= limit; ++m) {
    // Only consider 7-smooth padding. Wide butterflies are more expensive per lane.
    const Factors factors(m, orders);
    if (factors.remainder != 1 || factors.radix[0] > 10) continue;
    const int candidate = stage_work(m, orders);
    if (candidate < work) {
      best = m;
      work = candidate;
    }
  }
  return best;
}

Algorithm plan_length(int n, bool multi, int padded, Orders orders) {
  // Keep the original padding for short lines and for the multi-block kernels.
  if (padded == n || multi || n < 64) return {padded};
  if (padded > gpu_fft::max_convolution_tile) {
    // Larger tiles retain their original thread count and shared memory footprint.
    const int threads = Geometry::threads_per_line(padded, orders);
    for (int d = 8; d >= 2; --d) {
      if (n % d == 0 && padded % d == 0 && threads % d == 0) return {padded, d};
    }
    return {padded};
  }

  // At 2 x 47, split Rader has just four threads per line doing radix-23
  // butterflies. Three radix-6 stages keep 36 threads busy on the GH200.
  if (n == 2 * 47) return {6 * 6 * 6};

  // Take the entire smooth cofactor, including factors larger than a single
  // butterfly. The remaining P must be prime and P-1 directly transformable.
  const int p = Factors(n).remainder;
  const int outer = n / p;
  const Factors inner(p - 1, orders);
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
  const bool spills = Factors(outer, orders).radix[0] >= 23 &&
                      Geometry::convolution_threads(outer * (p - 1), outer, orders) > 128;
  if (inner.remainder == 1 && inner.radix[0] <= max_radix && !spills) {
    if (const int g = primitive_root(p)) return {outer * (p - 1), outer, g};
  }

  const int uniform = uniform_padding(padded);
  for (int d = 8; d >= 2; --d) {
    if (n % d) continue;
    const int sub = padded_length(n / d, d, orders);
    const int length = d * sub;
    if (uniform && uniform <= length && stage_work(sub, orders) > 3 * sub) return {uniform};
    if (length <= gpu_fft::max_convolution_tile) return {length, d};
  }
  return {uniform ? uniform : padded_length(n, 1, orders)};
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

void require(bool ok) {
  if (!ok) throw InputError("SpFFT: incompatible GPU FFT tuning parameters");
}

// A z pass has one line per stick, and a y pass one per occupied x column of a plane, which can
// leave most of the GPU idle. While the pass has few threads in total, give every butterfly of a
// smaller radix its own thread: the largest option of few_line_option that keeps lines x
// threads within the budget. Returns 0 to keep the baseline.
// - NVIDIA, z only: measured on a GH200 for lengths 48-128, up to 10% for R2C backward z, which
//   has half the sticks of C2C, and slower beyond about 90k threads in total, about a third of
//   the 132 x 2048 resident threads. The budget scales with the number of SMs.
// - AMD: measured on an MI300A for lengths 32-512. z passes gained up to 64k threads in total
//   (4.6% on average per transform, none slower), beyond 128k some were slower; the budget
//   scales with the number of CUs. y passes gained 6% on average up to 320 threads in total,
//   but some were up to 7% slower beyond 512, so they stay within a fixed budget.
int few_line_threads(const DeviceLimits& dev, const PassRequest& q, const Selection& s, int r,
                     const Parameters& p) {
  if (s.multi || s.algorithm.length != s.n) return 0;
  long long budget = 0;
  if (q.axis == 2) {
    budget =
        dev.amd ? 64LL * 1024 * dev.multiprocessors / 228 : 90LL * 1024 * dev.multiprocessors / 132;
  } else if (q.axis == 1 && dev.amd) {
    budget = amd_y_thread_budget;
  }
  int best = 0;
  for (int k = 0; k < line_thread_options(q.axis, dev.amd); ++k) {
    const int count = few_line_option(p, q.axis, r, k, dev.amd);
    if (count && count <= dev.threads && 1LL * q.lines * count <= budget) best = count;
  }
  return best;
}

Stage configure(const DeviceLimits& dev, const PassRequest& q, Selection& s, int r,
                const Tuning* tuning) {
  const auto& a = s.algorithm;
  const int d = s.multi ? 1 : a.radix;
  const auto t = traits(dev);
  auto p = s.multi ? Parameters{(r + 3) / 4, r <= 512 ? 4 : 2, r, Factors(r, t.orders)}
                   : defaults(q.axis, r, q.bytes, d, s.n, t, s.packed);
  if (const int threads = few_line_threads(dev, q, s, r, p)) {
    p = defaults(q.axis, r, q.bytes, d, s.n, t, s.packed, threads);
  }
  const auto rule = tuning && tuning->parameters ? tuning->parameters(dev, q, s, r)
                                                 : parameter_rule(dev, q, s, r);
  if (rule.pad) {
    require(!s.multi && d == 1 && !a.generator && q.axis != 1 &&
            !(q.forward && q.axis == 2 && s.n == r));
  }
  require(rule.outer.empty() || d > max_outer_butterfly);
  require(apply_rule(p, rule, r, d));
  const bool interleaved = s.multi || q.axis == 1 || (q.forward && q.axis == 2 && r == s.n);
  const int tile = a.generator ? r + 2 * d : interleaved ? r : p.stride;
  const auto bytes = std::size_t(tile) * q.bytes;
  const int max_batch = std::min(dev.threads / p.threads, int(dev.shared_optin / bytes));
  if (!rule.exact) p.batch = std::min(p.batch, max_batch);
  require(p.batch > 0 && p.batch <= max_batch);
  int shared = int(bytes * p.batch);
  const bool can_pair = !s.multi && q.axis == 0 && q.real && r != s.n;
  require(!rule.pair || can_pair);
  if (can_pair) {
    const int extra = q.forward ? s.n * p.batch * q.bytes : 0;
    const bool fits = std::size_t(shared + extra) <= dev.shared_optin;
    if (rule.pair.value_or(fits)) {
      require(fits);
      s.paired = true;
      shared += extra;
    } else
      require(!s.paired);
  }
  return {r, p, shared};
}

std::string order_expression(const Factors& f) {
  std::string str = "spfft::detail::gpu_fft::Order<";
  for (int j = 0; j < f.count; ++j) {
    if (j) str += ",";
    str += std::to_string(f.radix[j]);
  }
  return str + ">";
}
}  // namespace

std::string config_expression(const Parameters& p) {
  return "spfft::detail::gpu_fft::Config<" + std::to_string(p.threads) + "," +
         std::to_string(p.batch) + "," + std::to_string(p.stride) + "," +
         order_expression(p.order) + "," + order_expression(p.outer) + ">,";
}

int catalog_profile_index(const DeviceLimits& device) {
  const auto* target = find_profile(device);
  if (!target) return 0;
  int index = 0;
  for (const auto& p : profiles) {
    if (amd_architecture(p.architecture) == device.amd) {
      ++index;
      if (&p == target) return index;
    }
  }
  return 0;
}

Selection select_pass(const DeviceLimits& dev, const PassRequest& q, const Tuning* tuning) {
  require(q.n > 0 && q.axis >= 0 && q.axis < 3 && (q.bytes == 8 || q.bytes == 16) && q.lines >= 0 &&
          q.planes >= 0);
  const auto rule =
      tuning && tuning->algorithm ? tuning->algorithm(dev, q) : algorithm_rule(dev, q);
  require(rule.method != Method::Full || (q.real && q.axis == 0));
  const auto fits = [&](int length) {
    return std::size_t(length) <= dev.shared_optin / q.bytes &&
           std::size_t(line_stride(length, q.bytes, dev.amd)) * q.bytes <= dev.shared_optin;
  };
  const int half = q.n / 2;
  const bool packed = rule.method == Method::Automatic && q.real && q.axis == 0 && q.n >= 4 &&
                      q.n % 2 == 0 && Factors(half).remainder == 1 && fits(half);
  const int n = packed ? half : q.n;
  const int padded = fft_length(n);
  bool multi = !fits(padded) || rule.method == Method::Multi;
  auto a = plan_length(n, multi, padded, traits(dev).orders);
  if (rule.method == Method::Bluestein) {
    const int d = rule.split;
    require(d > 0 && d <= max_outer_butterfly && n % d == 0);
    const int m = rule.padding ? rule.padding : padded;
    require(m > n && m % d == 0 && m / d >= 2LL * (n / d) - 1 && Factors(m / d).remainder == 1 &&
            m <= INT_MAX - n);
    multi = !fits(m);
    require(!multi || d == 1);
    a = {m, d};
  } else if (rule.method == Method::Rader) {
    const int prime = Factors(n).remainder;
    require(prime > 1 && n <= max_convolution_tile && Factors(prime - 1).remainder == 1);
    a = {n - n / prime, n / prime, primitive_root(prime)};
    require(a.generator && std::size_t(a.length + 2 * a.radix) * q.bytes <= dev.shared_optin);
    multi = false;
  }
  if (!multi &&
      (std::size_t(a.length + 2 * (a.generator ? a.radix : 0)) * q.bytes > dev.shared_optin)) {
    require(rule.method == Method::Automatic);
    multi = true;
    a = {padded};
  }
  Selection result{n,     a, packed, q.real && q.axis == 0 && !q.forward && n % 2 == 1 && !packed,
                   multi, {}};
  if (multi) {
    auto parts = rule.parts.empty() ? split_length(a.length)
                                    : std::vector<int>(rule.parts.begin(), rule.parts.end());
    require(parts.size() >= 2);
    int remaining = a.length;
    for (int r : parts) {
      require(r > 1 && r <= 1024 && remaining % r == 0 && Factors(r).remainder == 1);
      remaining /= r;
      result.stages.push_back(configure(dev, q, result, r, tuning));
    }
    require(remaining == 1);
    // Ping-pong scratch for long chains and the two phases of Bluestein.
    // Even a rank with no lines needs one line during spectrum setup.
    const auto lines = 1LL * q.lines * (q.axis == 1 ? q.planes : 1);
    if (lines > INT_MAX)
      throw NotImplementedError("SpFFT: GPU y transform count exceeds 32-bit indexing");
    const auto per_line = std::size_t(a.length) * (a.length != n || parts.size() > 2 ? 2 : 1);
    constexpr std::size_t budget = 4 * 1024 * 1024;
    const int count = static_cast<int>(result.paired ? (lines + 1) / 2 : lines);
    result.scratch_batch = std::max(1, std::min(count, int(budget / q.bytes / per_line)));
    for (const auto& stage : result.stages) {
      const int blocks = 1 + (a.length / stage.length - 1) / stage.params.batch;
      result.scratch_batch = std::min(result.scratch_batch, dev.grid_x / blocks);
    }
    require(result.scratch_batch > 0);
    result.scratch_elements = result.scratch_batch * per_line;
  } else {
    require(rule.parts.empty());
    result.stages.push_back(configure(dev, q, result, a.length, tuning));
    const int batch = result.stages.front().params.batch;
    const auto count = result.paired ? (q.lines + 1LL) / 2 : q.lines;
    const auto blocks = (count + batch - 1) / batch;
    require(blocks <= dev.grid_x && blocks * batch <= 1LL + INT_MAX);
  }
  return result;
}
}  // namespace spfft::detail::gpu_fft
