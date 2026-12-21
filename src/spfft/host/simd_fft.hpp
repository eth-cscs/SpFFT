// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/exceptions.hpp>
#include <spfft/types.hpp>

#include "spfft/sincos_turns.hpp"

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace spfft::detail {

// Run of consecutive elements within a single local stick whose sparse indices and z indices
// both increment by 1.
struct StickRun {
  IntType val_start;
  IntType z_start;
  IntType len;
};

// Segment of consecutive elements in a work plane row mapped to sticks_t (or a zero gap).
struct PlaneSegment {
  std::size_t pos;
  IntType stick;  // >= 0: starting stick index; < 0: zero gap
  IntType len;
};

// R2C: conjugate copy completing the omitted half of a self-conjugate stick (z of local stick k).
struct StickConjCopy {
  IntType k;
  IntType dst;
  IntType src;
};

// Runtime SIMD capabilities of the active Highway target.
[[nodiscard]] bool simd_allow_radix16() noexcept;
[[nodiscard]] bool simd_has_streaming_stores() noexcept;
void simd_stream_fence() noexcept;

// Number of interleaved complex<T> lanes in one vector on the active target (>= 1; 1 on scalar
// fallback targets).
template <SupportedFloat T>
[[nodiscard]] IntType simd_complex_lanes() noexcept;

// Layout of the twiddle factors w = wr + i * wi of the Stockham stages and of the real FFTs.
// x86 fuses the alternating subtract/add of a complex multiply into one instruction and broadcasts
// scalars as part of loads, so it stores compact (wr, wi) pairs and multiplies with
// x * wr -/+ swap(x) * wi. Other architectures (e.g. Arm) lack the fused subtract/add; they store
// two 16-byte blocks, wr repeated and (-wi, +wi) pairs, which broadcast to any vector width give
// the operands of x * w = x * (wr, wr) + swap(x) * (-wi, +wi): a multiply, a swap and an FMA.
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
inline constexpr bool kSignAlternatedTwiddles = false;
#else
inline constexpr bool kSignAlternatedTwiddles = true;
#endif

// Scalars per 16-byte block of a sign-alternated twiddle factor.
template <SupportedFloat T>
inline constexpr std::size_t kTwiddleBlock = 16 / sizeof(T);

// Scalars per twiddle factor.
template <SupportedFloat T>
inline constexpr std::size_t kTwiddleStride = kSignAlternatedTwiddles ? 2 * kTwiddleBlock<T> : 2;

template <SupportedFloat T>
inline void store_twiddle(T* dst, T wr, T wi) noexcept {
  if constexpr (kSignAlternatedTwiddles) {
    for (std::size_t i = 0; i < kTwiddleBlock<T>; ++i) {
      dst[i] = wr;
      dst[kTwiddleBlock<T> + i] = (i % 2 == 0) ? -wi : wi;
    }
  } else {
    dst[0] = wr;
    dst[1] = wi;
  }
}

template <SupportedFloat T>
[[nodiscard]] inline std::complex<T> load_twiddle(const T* src) noexcept {
  return {src[0], src[kTwiddleStride<T> - 1]};
}

template <SupportedFloat T>
struct SimdFftStage {
  int radix;
  int s;
  int m;
  // Twiddles of k = 0..s-1, p = 1..radix-1 at ((k * (radix - 1)) + p - 1) * kTwiddleStride<T>.
  std::vector<T> tw_bwd;  // Sign = +1
  std::vector<T> tw_fwd;  // Sign = -1
};

namespace fft_plan_detail {

inline void next_smooth_rec(std::int64_t value, int prime_idx, std::int64_t minimum,
                            std::int64_t& best) noexcept {
  if (value >= minimum) {
    if (value < best) best = value;
    return;
  }
  constexpr int kPrimes[4] = {2, 3, 5, 7};
  for (int i = prime_idx; i < 4; ++i) {
    if (value <= best / kPrimes[i]) {
      next_smooth_rec(value * kPrimes[i], i, minimum, best);
    }
  }
}

[[nodiscard]] inline IntType next_smooth_length(std::int64_t minimum) {
  if (minimum <= 1) return 1;
  std::int64_t best = 1;
  while (best < minimum) {
    if (best > std::numeric_limits<std::int64_t>::max() / 2) {
      throw InputError("SpFFT: Bluestein padded FFT length overflow");
    }
    best *= 2;
  }
  next_smooth_rec(1, 0, minimum, best);
  if (best > static_cast<std::int64_t>(std::numeric_limits<IntType>::max())) {
    throw InputError("SpFFT: Bluestein padded FFT length exceeds IntType range");
  }
  return static_cast<IntType>(best);
}

[[nodiscard]] inline IntType extract_smooth_factor(IntType n) noexcept {
  if (n < 1) return 1;
  IntType rem = n;
  for (int p : {2, 3, 5, 7, 11, 13, 17, 19}) {
    while (rem % p == 0) rem /= p;
  }
  return n / rem;
}

template <SupportedFloat T>
inline std::vector<SimdFftStage<T>> build_stockham_stages(IntType factor_n, bool allow_radix16,
                                                          int initial_s = 1) {
  std::vector<SimdFftStage<T>> stages;
  if (factor_n <= 1) return stages;
  IntType rem = factor_n;
  std::vector<int> radices;
  for (int p : {19, 17, 13, 11}) {
    while (rem % p == 0) {
      radices.push_back(p);
      rem /= p;
    }
  }
  if (allow_radix16) {
    while (rem % 16 == 0) {
      radices.push_back(16);
      rem /= 16;
    }
  }
  while (rem % 9 == 0) {
    radices.push_back(9);
    rem /= 9;
  }
  while (rem % 8 == 0) {
    radices.push_back(8);
    rem /= 8;
  }
  while (rem % 10 == 0) {
    radices.push_back(10);
    rem /= 10;
  }
  while (rem % 6 == 0) {
    radices.push_back(6);
    rem /= 6;
  }
  while (rem % 5 == 0) {
    radices.push_back(5);
    rem /= 5;
  }
  while (rem % 4 == 0) {
    radices.push_back(4);
    rem /= 4;
  }
  while (rem % 7 == 0) {
    radices.push_back(7);
    rem /= 7;
  }
  while (rem % 3 == 0) {
    radices.push_back(3);
    rem /= 3;
  }
  while (rem % 2 == 0) {
    radices.push_back(2);
    rem /= 2;
  }
  // Re-split the power-of-two radices to avoid radix-2 passes while respecting register pressure.
  // On non-x86 architectures (sign-alternated twiddles), radix 16 with twiddles spills registers,
  // so use it only as the twiddle-free first stage and fill the rest with radix 8 / radix 4.
  // On x86 with 32 registers (AVX-512), compact fmaddsub twiddles keep radix 16 in registers, so
  // prefer radix 16 stages to minimize passes (e.g. 256 = 16*16, 512 = 16*8*4).
  int log2_pow2 = 0;
  std::erase_if(radices, [&](int r) {
    const int bits = (r == 16) ? 4 : (r == 8) ? 3 : (r == 4) ? 2 : (r == 2) ? 1 : 0;
    log2_pow2 += bits;
    return bits > 0;
  });
  if (log2_pow2 == 1 || log2_pow2 == 2) {
    radices.push_back(1 << log2_pow2);
  } else if (log2_pow2 >= 3) {
    int bits = log2_pow2;
    if (allow_radix16 && !kSignAlternatedTwiddles) {
      if (bits % 4 == 1) {
        radices.insert(radices.end(), {8, 4});
        bits -= 5;
      } else if (bits % 4 != 0) {
        radices.push_back(1 << (bits % 4));
        bits -= bits % 4;
      }
      radices.insert(radices.end(), static_cast<std::size_t>(bits / 4), 16);
    } else {
      const bool can_place_r16_first =
          allow_radix16 && initial_s == 1 &&
          std::all_of(radices.begin(), radices.end(), [](int r) { return r <= 16; });
      if (bits % 3 == 1) {
        if (can_place_r16_first) {
          radices.push_back(16);
        } else {
          radices.insert(radices.end(), {4, 4});
        }
        bits -= 4;
      } else if (bits % 3 == 2) {
        radices.push_back(4);
        bits -= 2;
      }
      radices.insert(radices.end(), static_cast<std::size_t>(bits / 3), 8);
    }
  }
  // Largest radix first: stage 0 has s = 1 (twiddle-free), saving the most twiddle multiplies.
  std::sort(radices.begin(), radices.end(), std::greater<int>());

  int s = initial_s;
  const IntType total_n = factor_n * static_cast<IntType>(initial_s);
  for (int r : radices) {
    const int m = static_cast<int>(total_n) / (r * s);
    SimdFftStage<T> st{r, s, m, {}, {}};
    if (s > 1) {
      const std::size_t count = static_cast<std::size_t>((r - 1) * s);
      st.tw_bwd.resize(count * kTwiddleStride<T>);
      st.tw_fwd.resize(count * kTwiddleStride<T>);
      for (int k = 0; k < s; ++k) {
        for (int p = 1; p < r; ++p) {
          const auto w = sincos_turns(1LL * p * k, 1LL * r * s);
          const T c = static_cast<T>(w.c);
          const T sn = static_cast<T>(w.s);
          const std::size_t idx = (static_cast<std::size_t>(k) * static_cast<std::size_t>(r - 1) +
                                   static_cast<std::size_t>(p - 1)) *
                                  kTwiddleStride<T>;
          store_twiddle(st.tw_bwd.data() + idx, c, sn);
          store_twiddle(st.tw_fwd.data() + idx, c, -sn);
        }
      }
    }
    stages.push_back(std::move(st));
    s *= r;
  }
  return stages;
}

// Single-transform double-precision forward (Sign = -1) Stockham FFT used once at plan
// construction to compute Bluestein chirp spectra.
inline void execute_stockham_setup_fwd(const std::vector<SimdFftStage<double>>& stages,
                                       std::vector<std::complex<double>>& buf) {
  const std::size_t n = buf.size();
  if (n <= 1) return;
  std::vector<std::complex<double>> tmp(n);
  std::complex<double>* cur = buf.data();
  std::complex<double>* nxt = tmp.data();

  for (const auto& st : stages) {
    const int r = st.radix;
    const std::size_t su = static_cast<std::size_t>(st.s);
    const std::size_t ms = static_cast<std::size_t>(st.m) * su;
    std::complex<double> wr_mat[16][16];
    for (int q = 0; q < r; ++q) {
      for (int p = 0; p < r; ++p) {
        const auto w = sincos_turns(-p * q, r);
        wr_mat[q][p] = std::complex<double>(w.c, w.s);
      }
    }
    std::complex<double> x[16];
    for (int j = 0; j < st.m; ++j) {
      const std::size_t in0 = static_cast<std::size_t>(j) * su;
      const std::size_t out0 = static_cast<std::size_t>(j) * static_cast<std::size_t>(r) * su;
      for (int k = 0; k < st.s; ++k) {
        x[0] = cur[in0 + static_cast<std::size_t>(k)];
        if (st.s > 1) {
          const double* tk = st.tw_fwd.data() + static_cast<std::size_t>(k) *
                                                    static_cast<std::size_t>(r - 1) *
                                                    kTwiddleStride<double>;
          for (int p = 1; p < r; ++p) {
            const std::complex<double> v =
                cur[in0 + static_cast<std::size_t>(k) + static_cast<std::size_t>(p) * ms];
            x[p] = v * load_twiddle(tk + static_cast<std::size_t>(p - 1) * kTwiddleStride<double>);
          }
        } else {
          for (int p = 1; p < r; ++p) {
            x[p] = cur[in0 + static_cast<std::size_t>(k) + static_cast<std::size_t>(p) * ms];
          }
        }
        for (int q = 0; q < r; ++q) {
          std::complex<double> acc = x[0];
          for (int p = 1; p < r; ++p) {
            acc += x[p] * wr_mat[q][p];
          }
          nxt[out0 + static_cast<std::size_t>(k) + static_cast<std::size_t>(q) * su] = acc;
        }
      }
    }
    std::swap(cur, nxt);
  }
  if (cur != buf.data()) {
    std::copy_n(cur, n, buf.data());
  }
}

}  // namespace fft_plan_detail

// Target-independent factorization and twiddle tables for any 1D complex FFT length (n >= 1):
// direct mixed-radix Stockham for lengths with prime factors up to 19, and Bluestein's chirp-z
// algorithm for any remaining non-smooth cofactor (split via Cooley-Tukey when smooth factors are
// present).
template <SupportedFloat T>
class SimdFftPlanData {
public:
  SimdFftPlanData() = default;

  explicit SimdFftPlanData(IntType n) : n_(n) {
    if (n_ <= 1) return;
    const IntType smooth = fft_plan_detail::extract_smooth_factor(n_);
    if (smooth == n_) {
      stages_ = fft_plan_detail::build_stockham_stages<T>(n_, simd_allow_radix16());
      return;
    }

    // Bluestein's algorithm for the non-smooth cofactor p_ = n_ / smooth. When smooth > 1,
    // p_-point Bluesteins form stage 0 and standard Stockham stages complete the remaining factor.
    p_ = n_ / smooth;
    m_ = fft_plan_detail::next_smooth_length(2LL * static_cast<std::int64_t>(p_) - 1);
    stages_ = fft_plan_detail::build_stockham_stages<T>(m_, simd_allow_radix16());
    if (smooth > 1) {
      outer_stages_ = fft_plan_detail::build_stockham_stages<T>(smooth, simd_allow_radix16(),
                                                                static_cast<int>(p_));
    }

    const std::size_t pu = static_cast<std::size_t>(p_);
    const std::size_t mu = static_cast<std::size_t>(m_);
    chirp_r_.resize(pu);
    chirp_i_.resize(pu);
    spec_r_.resize(mu);
    spec_i_.resize(mu);

    // Compute chirp b[j] = exp(+i * pi * j^2 / p) and kernel h[j] = conj(b[j]) in double precision.
    std::vector<std::complex<double>> h(mu, std::complex<double>{0.0, 0.0});
    const std::uint64_t two_p = 2ULL * static_cast<std::uint64_t>(p_);
    for (std::size_t j = 0; j < pu; ++j) {
      const std::uint64_t j2 =
          (static_cast<std::uint64_t>(j) * static_cast<std::uint64_t>(j)) % two_p;
      const auto w = sincos_turns(static_cast<long long>(j2), static_cast<long long>(two_p));
      const double cr = w.c;
      const double ci = w.s;
      chirp_r_[j] = static_cast<T>(cr);
      chirp_i_[j] = static_cast<T>(ci);
      h[j] = std::complex<double>(cr, -ci);
      if (j > 0) {
        h[mu - j] = std::complex<double>(cr, -ci);
      }
    }

    const auto setup_stages = fft_plan_detail::build_stockham_stages<double>(m_, true);
    fft_plan_detail::execute_stockham_setup_fwd(setup_stages, h);

    // Store (1/M) * F_M(h_bwd); since h is symmetric, F_M(h_fwd) = conj(F_M(h_bwd)).
    const double inv_m = 1.0 / static_cast<double>(m_);
    for (std::size_t q = 0; q < mu; ++q) {
      spec_r_[q] = static_cast<T>(h[q].real() * inv_m);
      spec_i_[q] = static_cast<T>(h[q].imag() * inv_m);
    }
  }

  [[nodiscard]] bool valid() const noexcept { return n_ >= 1; }
  [[nodiscard]] bool is_bluestein() const noexcept { return m_ > 0; }
  [[nodiscard]] bool is_split_bluestein() const noexcept { return !outer_stages_.empty(); }
  [[nodiscard]] IntType length() const noexcept { return n_; }
  [[nodiscard]] IntType bluestein_length() const noexcept { return p_; }
  [[nodiscard]] IntType bluestein_padded_length() const noexcept { return m_; }
  [[nodiscard]] std::size_t scratch_length() const noexcept {
    if (!outer_stages_.empty()) {
      return static_cast<std::size_t>(n_) + static_cast<std::size_t>(m_);
    }
    return static_cast<std::size_t>(m_ > 0 ? m_ : n_);
  }
  [[nodiscard]] std::span<const SimdFftStage<T>> stages() const noexcept { return stages_; }
  [[nodiscard]] std::span<const SimdFftStage<T>> outer_stages() const noexcept {
    return outer_stages_;
  }
  [[nodiscard]] std::span<const T> chirp_r() const noexcept { return chirp_r_; }
  [[nodiscard]] std::span<const T> chirp_i() const noexcept { return chirp_i_; }
  [[nodiscard]] std::span<const T> spec_r() const noexcept { return spec_r_; }
  [[nodiscard]] std::span<const T> spec_i() const noexcept { return spec_i_; }

private:
  IntType n_ = 0;
  IntType p_ = 0;  // 0 for direct Stockham; non-smooth Bluestein core length otherwise.
  IntType m_ = 0;  // 0 for direct Stockham; padded smooth length M >= 2p - 1 for Bluestein.
  std::vector<SimdFftStage<T>> stages_;
  std::vector<SimdFftStage<T>> outer_stages_;
  std::vector<T> chirp_r_;
  std::vector<T> chirp_i_;
  std::vector<T> spec_r_;
  std::vector<T> spec_i_;
};

// Target-independent factorization and twiddles for any 1D R2C / C2R length (n >= 1):
// even lengths use a half-length complex FFT plus O(n/2) combine; odd lengths use a full-length
// complex FFT with real I/O and Hermitian completion.
template <SupportedFloat T>
class SimdRealFftPlanData {
public:
  SimdRealFftPlanData() = default;

  explicit SimdRealFftPlanData(IntType n)
      : n_(n), m_(n / 2), complex_plan_((n % 2 == 0) ? (n / 2) : n) {
    if (n_ >= 2 && (n_ % 2 == 0)) {
      const std::size_t half = static_cast<std::size_t>(m_ / 2 + 1);
      tw_bwd_.resize(half * kTwiddleStride<T>);
      tw_fwd_.resize(half * kTwiddleStride<T>);
      for (std::size_t k = 0; k < half; ++k) {
        const auto w = sincos_turns(static_cast<long long>(k), static_cast<long long>(n_));
        const T c = static_cast<T>(w.c);
        const T sn = static_cast<T>(w.s);
        store_twiddle(tw_bwd_.data() + k * kTwiddleStride<T>, c, sn);
        store_twiddle(tw_fwd_.data() + k * kTwiddleStride<T>, c, -sn);
      }
    }
  }

  [[nodiscard]] bool valid() const noexcept { return n_ >= 1; }
  [[nodiscard]] bool is_even() const noexcept { return (n_ % 2) == 0; }
  [[nodiscard]] IntType length() const noexcept { return n_; }
  [[nodiscard]] IntType half_length() const noexcept { return m_; }
  [[nodiscard]] std::size_t scratch_length() const noexcept {
    return n_ > 0 ? std::max<std::size_t>(static_cast<std::size_t>(m_) + 1,
                                          complex_plan_.scratch_length())
                  : 0;
  }
  [[nodiscard]] const SimdFftPlanData<T>& complex_plan() const noexcept { return complex_plan_; }
  // exp(+2 pi i k / n) and exp(-2 pi i k / n) of k = 0..n/4 in the layout of store_twiddle().
  [[nodiscard]] std::span<const T> tw_bwd() const noexcept { return tw_bwd_; }
  [[nodiscard]] std::span<const T> tw_fwd() const noexcept { return tw_fwd_; }

private:
  IntType n_ = 0;
  IntType m_ = 0;
  SimdFftPlanData<T> complex_plan_;
  std::vector<T> tw_bwd_;
  std::vector<T> tw_fwd_;
};

// Immutable view of local z-stick indexing passed to Highway-dispatched Z-FFT kernels.
template <SupportedFloat T>
struct SimdZContext {
  bool use_stick_runs = false;
  std::span<const IntType> stick_run_offset;
  std::span<const StickRun> stick_runs;
  std::span<const IntType> entry_offset;
  std::span<const IntType> entry_value;
  std::span<const IntType> entry_z;
  std::span<const StickConjCopy> stick_conj_copies;
  std::size_t ld_sticks = 0;
  bool is_distributed_exchange = false;
  bool stream_sticks = false;
  bool prefetch_sticks = false;
  bool stream_sparse_out = false;
  T scale = T{1};
};

// Highway-dispatched host SIMD kernels (implemented in simd_fft_double.cpp / simd_fft_float.cpp).
template <SupportedFloat T>
void simd_pack_segments_stream(std::complex<T>* row, const std::complex<T>* work,
                               std::span<const PlaneSegment> pack_segments) noexcept;

template <SupportedFloat T>
void simd_fft_y(const SimdFftPlanData<T>& plan, int sign, std::complex<T>* work,
                std::size_t ld_work, std::span<const std::pair<IntType, IntType>> x_runs,
                bool prefetch_work, std::complex<T>* simd_slice,
                std::size_t simd_buf_stride) noexcept;

// Backward x-FFTs of the dim_y rows of a work plane into a space-domain plane, taking the columns
// of work outside x_runs as zero. On targets with one complex lane (simd_complex_lanes<T>() == 1)
// the rows are transformed without copies, and these columns of work must hold zeros.
template <SupportedFloat T>
void simd_x_backward_c2c(const SimdFftPlanData<T>& plan, IntType dim_y, const std::complex<T>* work,
                         std::size_t ld_work, std::span<const std::pair<IntType, IntType>> x_runs,
                         std::span<const std::pair<IntType, IntType>> x_gaps,
                         std::complex<T>* plane_out, bool stream_dense, std::complex<T>* simd_slice,
                         std::size_t simd_buf_stride) noexcept;

template <SupportedFloat T>
void simd_x_backward_r2c(const SimdRealFftPlanData<T>& plan, IntType dim_y,
                         const std::complex<T>* work, std::size_t ld_work,
                         std::span<const std::pair<IntType, IntType>> x_runs,
                         std::span<const std::pair<IntType, IntType>> x_gaps, T* plane_out,
                         bool stream_dense, std::complex<T>* simd_slice,
                         std::size_t simd_buf_stride) noexcept;

// Forward x-FFTs of a space-domain plane into the x_runs columns of a work plane. Other columns of
// work may be overwritten.
template <SupportedFloat T>
void simd_x_forward_c2c(const SimdFftPlanData<T>& plan, IntType dim_y,
                        const std::complex<T>* plane_in, std::complex<T>* work, std::size_t ld_work,
                        std::span<const std::pair<IntType, IntType>> x_runs,
                        std::complex<T>* simd_slice, std::size_t simd_buf_stride) noexcept;

template <SupportedFloat T>
void simd_x_forward_r2c(const SimdRealFftPlanData<T>& plan, IntType dim_y, const T* plane_in,
                        std::complex<T>* work, std::size_t ld_work,
                        std::span<const std::pair<IntType, IntType>> x_runs,
                        std::complex<T>* simd_slice, std::size_t simd_buf_stride) noexcept;

template <SupportedFloat T>
void simd_x_bmf_c2c(const SimdFftPlanData<T>& plan, IntType dim_y, std::complex<T>* work,
                    std::size_t ld_work, std::span<const std::pair<IntType, IntType>> x_runs,
                    std::span<const std::pair<IntType, IntType>> x_gaps, const T* field_plane,
                    std::complex<T>* simd_slice, std::size_t simd_buf_stride) noexcept;

template <SupportedFloat T>
void simd_x_bmf_r2c(const SimdRealFftPlanData<T>& plan, IntType dim_y, std::complex<T>* work,
                    std::size_t ld_work, std::span<const std::pair<IntType, IntType>> x_runs,
                    std::span<const std::pair<IntType, IntType>> x_gaps, const T* field_plane,
                    std::complex<T>* simd_slice, std::size_t simd_buf_stride) noexcept;

template <SupportedFloat T>
void simd_z_backward_block(const SimdFftPlanData<T>& plan, const SimdZContext<T>& ctx,
                           IntType k0_blk, IntType blk_len, const std::complex<T>* batch_in,
                           std::complex<T>* sticks_t, bool apply_scaling,
                           std::complex<T>* simd_slice, std::size_t simd_buf_stride) noexcept;

template <SupportedFloat T>
void simd_z_forward_block(const SimdFftPlanData<T>& plan, const SimdZContext<T>& ctx,
                          IntType k0_blk, IntType blk_len, const std::complex<T>* sticks_t,
                          std::complex<T>* batch_out, bool apply_scaling,
                          std::complex<T>* simd_slice, std::size_t simd_buf_stride) noexcept;

}  // namespace spfft::detail
