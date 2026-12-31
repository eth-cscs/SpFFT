// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <climits>
#include <cstddef>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include <spfft/exceptions.hpp>

// Core constexpr types shared by the GPU FFT planner, architecture profiles, and AOT catalog.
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

// A measured radix order for one FFT length.
struct RadixOrder {
  int n;
  Radices radices;
};

// Radices of a Stockham FFT of length n, in stage order. The same order drives the host twiddle
// table and both compilers. remainder != 1 if n has a prime factor greater than 31.
struct Factors {
  int radix[32]{};
  int count = 0;
  int remainder = 1;
  constexpr Factors() = default;
  constexpr bool operator==(const Factors&) const = default;

  // direct: orders that take precedence on direct FFTs (see Profile::direct_orders).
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

// Resolved kernel launch parameters for one FFT stage.
struct Parameters {
  int threads = 0, batch = 0, stride = 0;
  Factors order{};
  Factors outer{1};
  constexpr bool operator==(const Parameters&) const = default;
};

// Bound the search for alternative decompositions to tiles of at most 32 KiB in FP64.
inline constexpr int max_convolution_tile = 2048;

// Upper bound on few-line thread-count variants for any axis and profile (drives AOT array sizes).
inline constexpr int max_few_line_options = 4;

// Policy knobs governing when a direct pass with few lines increases threads per line.
struct FewLinePolicy {
  // Per-SM/CU thread budget for z passes, expressed as an exact rational (num / den) * MPs.
  int z_threads_per_mp_num = 0;
  int z_threads_per_mp_den = 1;
  // Fixed total-thread budget for y passes (0 disables y-pass few-line scaling).
  int y_thread_budget = 0;
  int z_max_options = 0;
  int y_max_options = 0;
  bool allow_pow2 = true;
  int max_first_radix = 31;
};

// Thread count of direct FFTs that start with a wide butterfly. The wide butterfly sets the
// register count of every thread, so threads added for the smaller stages idle in the wide stage
// and reduce the blocks per multiprocessor. A matching length uses one thread per wide butterfly,
// rounded up to a power of two, if the line has at most 16 of them.
struct CompactWidePolicy {
  int min_radix = 0;  // smallest first radix, 0 disables
  int min_length = 0;
  // Smallest first radix if the remaining factor has a radix of 11 or more.
  int min_paired_radix = 0;
};

// Direct FFTs of a length a x b with 2 <= b <= a <= max_radix run in two stages, with the most
// balanced factors. Every butterfly of the smaller radix gets a thread, a in total, and a block
// takes a power of two of lines. Forward passes start with the wider radix, which needs no
// twiddles there. Backward passes end with it, except for real x. Lengths in a profile's radix
// orders are excluded.
struct TwoStagePolicy {
  int max_radix = 0;  // 0 disables
  int min_length = 0;
  int max_real_x_length = 0;  // upper bound of the tile length of real x passes
  // Backward z passes of real transforms up to this length keep a baseline order of three or more
  // radices below 11.
  int max_three_stage_real_z_length = 0;
  int block_threads = 128;  // upper bound of threads x lines per block
  int max_batch = 32;
};

// Direct FFTs of up to max_length values with two radices, the wider one at least min_radix, end
// with the wider radix in backward passes, except for real x. The other parameters stay the same.
struct WideLastPolicy {
  int min_radix = 0;  // 0 disables
  int max_length = 0;
};

// Direct FFTs, Rader and Bluestein tiles of a single block: as few stages as possible with nearly
// equal radices, and one thread per butterfly of the smallest radix, so that every stage runs at
// once. The widest radices go in the middle. See balanced_geometry() for the details.
struct BalancedPolicy {
  int max_radix = 0;  // 0 disables
  // Bound for lengths that need two radices of 2 or 3 otherwise, and next to a radix of 11 or 13.
  int max_merged_radix = 0;
  int min_length = 0;
  int max_length = 0;     // of the tile
  int max_x_threads = 0;  // threads per line in x passes
  // Direct x passes up to this length get one thread per butterfly of the second smallest radix.
  int max_short_x_length = 0;
  // Row width of a block in y and z, less if the device does not fit it.
  int row_bytes = 128;
  // Upper bound of the rows in Bluestein tiles and in backward z passes with two radices, the wider
  // one 17 or more. More rows were slower in FP32.
  int narrow_rows = 8;
  // Rader tiles without radices of 11 or more get more threads up to this length: a multiple of the
  // butterflies with two stages, one per butterfly of the smallest radix with three. 0 disables.
  int max_short_rader_length = 0;
  // Upper bounds of the threads per block of FP64 tiles with a radix of 23, and of 29 or 31. The
  // registers of a compute unit are shared by the wavefronts of a block: with more threads, these
  // butterflies no longer fit into their share and spill to memory.
  int max_radix23_block_threads = 1024;
  int max_radix29_block_threads = 1024;
};

// Choice between Rader and Bluestein for lengths with a prime factor P above 31.
struct ConvolutionPolicy {
  // Use Rader if P - 1 has no prime factor above this one, and unsplit Bluestein otherwise.
  // 0 selects the planner's work estimates.
  int max_rader_prime = 0;
};

// Hardware and heuristic policy for one architecture profile. Every knob is explicit data so
// profiles can specialize behavior without affecting other architectures.
struct Policy {
  int warp = 32;  // threads per warp or wavefront
  // Shared memory a block can use on every device of the profile. Limits the lines per block of
  // direct FFTs, for precompiled kernels as well, which are built without knowing the device.
  int max_shared_bytes = 64 * 1024;
  bool pad_fp64_bank_conflicts = false;
  int min_y_row_bytes = 64;
  int min_z_row_bytes = 64;
  int min_z_row_elements = 0;
  int packed_real_min_threads = 1;
  CompactWidePolicy compact_wide{};
  TwoStagePolicy two_stage{};
  WideLastPolicy wide_last{};
  BalancedPolicy balanced{};
  ConvolutionPolicy convolution{};
  // Direct FFTs with a radix of 11 or more: round the lines per block down to whole warps. A
  // partial last warp takes the registers and shared memory of a full one.
  bool whole_warps = false;
  int max_single_radix_x_batch = 0;  // lines per block of x passes with one butterfly, 0: no limit
  FewLinePolicy few_line{};
};

// Device facts for one plan. Use architecture() for profile lookup and keep target
// intact for RTC, including any AMD feature suffixes.
struct DeviceLimits {
  std::size_t shared_per_block, shared_optin;
  int threads, warp, grid_x, grid_y;
  int multiprocessors;  // SMs or CUs, for occupancy-dependent rules
  bool amd;
  std::string target;
  std::string architecture() const { return target.substr(0, target.find(':')); }
};

// Physical lengths and counts before packing real rows or flattening y planes.
struct PassRequest {
  int axis;    // 0 = x, 1 = y, 2 = z
  int n;       // physical length along axis, including both samples of a packed real pair
  int bytes;   // bytes per complex element (8 for FP32, 16 for FP64)
  int lines;   // local rows for x, columns per plane for y, local sticks for z
  int planes;  // local z planes
  int band;    // backward C2C x zero-band specialization, 0 for the general kernel
  bool real;   // true for every pass of an R2C plan
  bool forward;
};

// Compare length to Selection::n after any real packing. A direct FFT has equal
// lengths. Rader uses a shorter tile and Bluestein a longer one.
struct Algorithm {
  int length;
  int radix = 1;      // number of interleaved convolutions, also the outer FFT length
  int generator = 0;  // primitive root for Rader, zero otherwise
  constexpr bool operator==(const Algorithm&) const = default;
};

// Algorithm overrides for one pass. Only Automatic can pack an even real x length.
enum class Method {
  Automatic,  // use the planner's direct, convolution and multi-block heuristics
  Rader,  // derive the split from the smooth cofactor and require a single-block prime convolution
  Bluestein,  // use padding and split below
  Multi,      // force a multi-block direct or padded FFT using parts
  Full        // real x only, keep the full length and otherwise use the normal heuristics
};

struct AlgorithmRule {
  Method method = Method::Automatic;
  // Bluestein uses a total tile of M complex values for a length-N FFT. The benchmark
  // supplies M explicitly. Zero requests the planner's initial length.
  int padding = 0;
  // D divides N and M. Each of D direct FFTs needs M/D >= 2*(N/D)-1.
  // D is at most max_outer_butterfly and must be 1 for multi-block transforms.
  int split = 1;
  // Multi-block stage lengths in execution order. Empty selects the default split.
  // At least two direct factors in [2, 1024] must multiply to Algorithm::length.
  Radices parts{};
};

// Override individual fields of the baseline for the resolved algorithm. Zero counts,
// disengaged optionals and empty orders keep defaults. Explicit false disables a feature.
struct ParameterRule {
  // The block launches threads * batch lanes. The planner reduces batch to fit the device.
  int threads = 0;  // per line, divisible by the split for single-block convolutions
  int batch = 0;    // lines per block, or subtransforms per block for a multi-block stage
  // Fail instead of reducing batch. Benchmark overrides set it so that an infeasible
  // experiment fails instead of timing a smaller block.
  bool exact = false;

  // Reserve one extra slot per eight complex values for sequential shared-memory tiles.
  // This is independent of AlgorithmRule::padding, which changes the FFT length.
  std::optional<bool> pad{};
  // Combine two real x rows in one single-block convolution. Forward needs additional
  // shared memory to separate spectra. Odd backward real rows require pairing.
  std::optional<bool> pair{};

  // Radices in execution order, each in [2, 31]. Both the host twiddle generator and
  // the compiled kernel consume this order. The product must equal the inner FFT length.
  Radices order{};
  // Only for a split larger than max_outer_butterfly. The product must equal the split.
  Radices outer{};
};

// Apply the overrides of rule to the baseline parameters p of a single-block or multi-block
// stage of the given length and split. Returns false if the rule does not fit the stage.
// Shared by the planner and the AOT catalog, so both resolve identical parameters.
constexpr bool apply_rule(Parameters& p, const ParameterRule& rule, int stage, int split) {
  const auto set_order = [](Factors& f, int n, const Radices& order) {
    if (order.empty()) return true;
    f = Factors(1);
    for (int r : order) {
      if (r < 2 || r > 31 || n % r) return false;
      f.radix[f.count++] = r;
      n /= r;
    }
    return n == 1;
  };
  if (rule.threads) p.threads = rule.threads;
  if (rule.batch) p.batch = rule.batch;
  if (rule.pad) p.stride = stage + (*rule.pad ? stage / 8 : 0);
  return set_order(p.order, stage / split, rule.order) && set_order(p.outer, split, rule.outer) &&
         p.threads > 0 && p.threads % split == 0 && p.batch > 0;
}

inline constexpr int any = -1;

// Selects passes by the fields of PassRequest. Unset fields accept any value.
struct PassMatch {
  int n = any;  // physical length as in PassRequest::n
  int axis = any;
  int bytes = any;    // 8 for FP32, 16 for FP64
  int forward = any;  // 1 forward, 0 backward
  int real = any;     // 1 for every pass of an R2C plan, 0 for C2C
  // Inclusive range of PassRequest::lines. With per_multiprocessor, the bounds count lines per
  // SM or CU, so that an occupancy-dependent rule carries over to devices of other sizes.
  int min_lines = 0;
  int max_lines = INT_MAX;
  bool per_multiprocessor = false;

  // Everything but the line range, which is unknown when the AOT catalog is compiled.
  constexpr bool fields(const PassRequest& q) const {
    const auto accepts = [](int want, int value) { return want == any || want == value; };
    return accepts(n, q.n) && accepts(axis, q.axis) && accepts(bytes, q.bytes) &&
           accepts(forward, q.forward) && accepts(real, q.real);
  }
  constexpr bool limits_lines() const { return min_lines > 0 || max_lines < INT_MAX; }

  bool operator()(const DeviceLimits& device, const PassRequest& q) const {
    const long long scale = per_multiprocessor ? device.multiprocessors : 1;
    return fields(q) && q.lines >= min_lines * scale && q.lines <= max_lines * scale;
  }
};

// Selects a stage of the resolved decomposition. Unset fields accept any value.
struct StageMatch {
  int length = any;  // Algorithm::length: direct, Rader or Bluestein FFT length
  int split = any;   // Algorithm::radix: number of interleaved convolutions
  int stage = any;   // length of this kernel's tile, differs from length for multi-block passes
  int multi = any;   // 1 for a stage of a multi-block pass, 0 for a single-block pass
  int padded = any;  // 1 for Bluestein, whose FFT is longer than the transform

  // n is Selection::n, the transform length after any real packing.
  constexpr bool operator()(int n, const Algorithm& a, bool is_multi, int stage_length) const {
    const auto accepts = [](int want, int value) { return want == any || want == value; };
    return accepts(length, a.length) && accepts(split, a.radix) && accepts(stage, stage_length) &&
           accepts(multi, is_multi) && accepts(padded, a.length > n);
  }
};

struct AlgorithmEntry {
  PassMatch match;
  AlgorithmRule rule;
};

// A parameter rule applies to one stage. Unspecified fields of the rule inherit the baseline.
// Entries without a line range are part of the AOT catalog for its lengths.
struct ParameterEntry {
  PassMatch match;
  StageMatch stage;
  ParameterRule rule;
};

// Self-contained tuning profile for a baseline backend or a specific GPU architecture.
struct Profile {
  std::string_view id;  // unique profile name, e.g. "cuda_default", "sm_90", "gfx942"
  Policy policy;
  std::span<const AlgorithmEntry> algorithms{};
  std::span<const ParameterEntry> parameters{};
  std::span<const RadixOrder> orders{};
  // Orders measured on direct FFTs only. They do not apply to convolution tiles or to the
  // planner's cost estimates, and take precedence over orders.
  std::span<const RadixOrder> direct_orders{};
  // Bluestein lengths for Policy::convolution in ascending order. The shortest sufficient one is
  // used, or the shortest 7-smooth length below the first entry and above the last one.
  std::span<const int> paddings{};
};

enum class Vendor { Cuda, Rocm };

enum class MatchKind { Default, Exact, Family, Prefix };

// One matcher entry emitted into profile_registry.hpp from profiles.cmake.
struct ProfileRegistration {
  const Profile* profile;
  Vendor vendor;
  MatchKind kind;
  std::string_view pattern;
};

}  // namespace spfft::detail::gpu_fft
