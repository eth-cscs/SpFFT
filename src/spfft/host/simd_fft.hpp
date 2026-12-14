// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/types.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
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

// Number of interleaved complex<T> lanes in one SIMD vector on the active target, or 0 if the
// active target falls back to FFTW3.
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

// Target-independent factorization and twiddle tables for a 1D mixed-radix Stockham FFT
// supporting all 2-3-5-7 smooth lengths (n >= 1).
template <SupportedFloat T>
class SimdFftPlanData {
public:
  SimdFftPlanData() = default;

  [[nodiscard]] static bool can_handle(IntType n) noexcept {
    if (n < 1 || simd_complex_lanes<T>() <= 0) return false;
    IntType rem = n;
    for (int p : {2, 3, 5, 7}) {
      while (rem % p == 0) rem /= p;
    }
    return rem == 1;
  }

  explicit SimdFftPlanData(IntType n) : n_(n) {
    if (n_ <= 1) return;
    IntType rem = n_;
    std::vector<int> radices;
    if (simd_allow_radix16()) {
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
      const int m = static_cast<int>(n_) / (r * s);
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
      stages_.push_back(std::move(st));
      s *= r;
    }
  }

  [[nodiscard]] bool valid() const noexcept { return n_ >= 1; }
  [[nodiscard]] IntType length() const noexcept { return n_; }
  [[nodiscard]] std::span<const SimdFftStage<T>> stages() const noexcept { return stages_; }

private:
  IntType n_ = 0;
  std::vector<SimdFftStage<T>> stages_;
};

// Target-independent factorization and twiddles for even-length 1D R2C / C2R transforms
// computed via a half-length complex FFT plus O(N/2) pre/post combine.
template <SupportedFloat T>
class SimdRealFftPlanData {
public:
  SimdRealFftPlanData() = default;

  [[nodiscard]] static bool can_handle(IntType n) noexcept {
    return n >= 2 && (n % 2 == 0) && SimdFftPlanData<T>::can_handle(n / 2);
  }

  explicit SimdRealFftPlanData(IntType n) : n_(n), m_(n / 2), half_plan_(n / 2) {
    const int half = m_ / 2 + 1;
    tw_r_.resize(static_cast<std::size_t>(half));
    tw_i_.resize(static_cast<std::size_t>(half));
    const double base = 2.0 * std::numbers::pi / static_cast<double>(n_);
    for (int k = 0; k < half; ++k) {
      const double ang = base * static_cast<double>(k);
      tw_r_[static_cast<std::size_t>(k)] = static_cast<T>(std::cos(ang));
      tw_i_[static_cast<std::size_t>(k)] = static_cast<T>(std::sin(ang));
    }
  }

  [[nodiscard]] bool valid() const noexcept { return n_ >= 2; }
  [[nodiscard]] IntType length() const noexcept { return n_; }
  [[nodiscard]] IntType half_length() const noexcept { return m_; }
  [[nodiscard]] const SimdFftPlanData<T>& half_plan() const noexcept { return half_plan_; }
  [[nodiscard]] std::span<const T> tw_r() const noexcept { return tw_r_; }
  [[nodiscard]] std::span<const T> tw_i() const noexcept { return tw_i_; }

private:
  IntType n_ = 0;
  IntType m_ = 0;
  SimdFftPlanData<T> half_plan_;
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
void simd_store_block_stream(const std::complex<T>* blk, IntType dim_z, IntType len,
                             std::complex<T>* st, std::size_t ld) noexcept;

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
