// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/exceptions.hpp>
#include <spfft/types.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numbers>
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

template <SupportedFloat T>
struct SimdFftStage {
  int radix;
  int s;
  int m;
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

[[nodiscard]] inline bool is_smooth_2357(IntType n) noexcept {
  if (n < 1) return false;
  IntType rem = n;
  for (int p : {2, 3, 5, 7}) {
    while (rem % p == 0) rem /= p;
  }
  return rem == 1;
}

template <SupportedFloat T>
inline std::vector<SimdFftStage<T>> build_stockham_stages(IntType n, bool allow_radix16) {
  std::vector<SimdFftStage<T>> stages;
  if (n <= 1) return stages;
  IntType rem = n;
  std::vector<int> radices;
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
  // Largest radix first: stage 0 has s = 1 (twiddle-free), saving the most twiddle multiplies.
  std::sort(radices.begin(), radices.end(), std::greater<int>());

  int s = 1;
  for (int r : radices) {
    const int m = static_cast<int>(n) / (r * s);
    SimdFftStage<T> st{r, s, m, {}, {}};
    if (s > 1) {
      st.tw_bwd.resize(static_cast<std::size_t>(2 * (r - 1) * s));
      st.tw_fwd.resize(static_cast<std::size_t>(2 * (r - 1) * s));
      const double base = 2.0 * std::numbers::pi / static_cast<double>(r * s);
      for (int k = 0; k < s; ++k) {
        for (int p = 1; p < r; ++p) {
          const double ang = base * static_cast<double>(p) * static_cast<double>(k);
          const T c = static_cast<T>(std::cos(ang));
          const T sn = static_cast<T>(std::sin(ang));
          const std::size_t idx =
              static_cast<std::size_t>(k) * static_cast<std::size_t>(2 * (r - 1)) +
              static_cast<std::size_t>(2 * (p - 1));
          st.tw_bwd[idx] = c;
          st.tw_bwd[idx + 1] = sn;
          st.tw_fwd[idx] = c;
          st.tw_fwd[idx + 1] = -sn;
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
    const double base = -2.0 * std::numbers::pi / static_cast<double>(r);
    for (int q = 0; q < r; ++q) {
      for (int p = 0; p < r; ++p) {
        const double ang = base * static_cast<double>(p * q);
        wr_mat[q][p] = std::complex<double>(std::cos(ang), std::sin(ang));
      }
    }
    std::complex<double> x[16];
    for (int j = 0; j < st.m; ++j) {
      const std::size_t in0 = static_cast<std::size_t>(j) * su;
      const std::size_t out0 = static_cast<std::size_t>(j) * static_cast<std::size_t>(r) * su;
      for (int k = 0; k < st.s; ++k) {
        x[0] = cur[in0 + static_cast<std::size_t>(k)];
        if (st.s > 1) {
          const double* tk = st.tw_fwd.data() +
                             static_cast<std::size_t>(k) * static_cast<std::size_t>(2 * (r - 1));
          for (int p = 1; p < r; ++p) {
            const std::complex<double> v =
                cur[in0 + static_cast<std::size_t>(k) + static_cast<std::size_t>(p) * ms];
            x[p] = v * std::complex<double>(tk[2 * (p - 1)], tk[2 * (p - 1) + 1]);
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
// direct mixed-radix Stockham for 2-3-5-7 smooth lengths, and Bluestein's chirp-z algorithm
// backed by a smooth Stockham transform of length M >= 2n - 1 for all other lengths.
template <SupportedFloat T>
class SimdFftPlanData {
public:
  SimdFftPlanData() = default;

  explicit SimdFftPlanData(IntType n) : n_(n) {
    if (n_ <= 1) return;
    if (fft_plan_detail::is_smooth_2357(n_)) {
      stages_ = fft_plan_detail::build_stockham_stages<T>(n_, simd_allow_radix16());
      return;
    }

    // Bluestein's algorithm for lengths with prime factors > 7.
    m_ = fft_plan_detail::next_smooth_length(2LL * static_cast<std::int64_t>(n_) - 1);
    stages_ = fft_plan_detail::build_stockham_stages<T>(m_, simd_allow_radix16());

    const std::size_t nu = static_cast<std::size_t>(n_);
    const std::size_t mu = static_cast<std::size_t>(m_);
    chirp_r_.resize(nu);
    chirp_i_.resize(nu);
    spec_r_.resize(mu);
    spec_i_.resize(mu);

    // Compute chirp b[j] = exp(+i * pi * j^2 / n) and kernel h[j] = conj(b[j]) in double precision.
    std::vector<std::complex<double>> h(mu, std::complex<double>{0.0, 0.0});
    const std::uint64_t two_n = 2ULL * static_cast<std::uint64_t>(n_);
    for (std::size_t j = 0; j < nu; ++j) {
      const std::uint64_t j2 =
          (static_cast<std::uint64_t>(j) * static_cast<std::uint64_t>(j)) % two_n;
      const double ang = std::numbers::pi * static_cast<double>(j2) / static_cast<double>(n_);
      const double cr = std::cos(ang);
      const double ci = std::sin(ang);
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
  [[nodiscard]] IntType length() const noexcept { return n_; }
  [[nodiscard]] IntType scratch_length() const noexcept { return m_ > 0 ? m_ : n_; }
  [[nodiscard]] std::span<const SimdFftStage<T>> stages() const noexcept { return stages_; }
  [[nodiscard]] std::span<const T> chirp_r() const noexcept { return chirp_r_; }
  [[nodiscard]] std::span<const T> chirp_i() const noexcept { return chirp_i_; }
  [[nodiscard]] std::span<const T> spec_r() const noexcept { return spec_r_; }
  [[nodiscard]] std::span<const T> spec_i() const noexcept { return spec_i_; }

private:
  IntType n_ = 0;
  IntType m_ = 0;  // 0 for direct Stockham; padded smooth length M >= 2n - 1 for Bluestein.
  std::vector<SimdFftStage<T>> stages_;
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
      const int half = static_cast<int>(m_ / 2 + 1);
      tw_r_.resize(static_cast<std::size_t>(half));
      tw_i_.resize(static_cast<std::size_t>(half));
      const double base = 2.0 * std::numbers::pi / static_cast<double>(n_);
      for (int k = 0; k < half; ++k) {
        const double ang = base * static_cast<double>(k);
        tw_r_[static_cast<std::size_t>(k)] = static_cast<T>(std::cos(ang));
        tw_i_[static_cast<std::size_t>(k)] = static_cast<T>(std::sin(ang));
      }
    }
  }

  [[nodiscard]] bool valid() const noexcept { return n_ >= 1; }
  [[nodiscard]] bool is_even() const noexcept { return (n_ % 2) == 0; }
  [[nodiscard]] IntType length() const noexcept { return n_; }
  [[nodiscard]] IntType half_length() const noexcept { return m_; }
  [[nodiscard]] IntType scratch_length() const noexcept {
    return n_ > 0 ? std::max<IntType>(m_ + 1, complex_plan_.scratch_length()) : 0;
  }
  [[nodiscard]] const SimdFftPlanData<T>& complex_plan() const noexcept { return complex_plan_; }
  [[nodiscard]] std::span<const T> tw_r() const noexcept { return tw_r_; }
  [[nodiscard]] std::span<const T> tw_i() const noexcept { return tw_i_; }

private:
  IntType n_ = 0;
  IntType m_ = 0;
  SimdFftPlanData<T> complex_plan_;
  std::vector<T> tw_r_;
  std::vector<T> tw_i_;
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
