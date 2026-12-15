// SPDX-License-Identifier: BSD-3-Clause

// Included once per Highway target by simd_fft_impl-inl.hpp.
HWY_BEFORE_NAMESPACE();

namespace spfft::detail {
namespace HWY_NAMESPACE {

template <SupportedFloat T>
struct Bluestein {
  using Vec = ComplexVec<T>;
  using Complex = std::complex<T>;
  static constexpr int kLanes = Vec::kLanes;

  // Bluestein core: buf0[0..p-1] already contains x[j] * b[j] and buf0[p..m-1] is zeroed.
  // Returns pointer to buffer containing (a * h)[0..m-1] (needs post-multiply by b[k]).
  template <int Sign>
  static Complex* convolve(const SimdFftPlanData<T>& plan, Complex* buf0, Complex* buf1) noexcept {
    const std::size_t m = static_cast<std::size_t>(plan.bluestein_padded_length());
    const T* spec_r = plan.spec_r().data();
    const T* spec_i = plan.spec_i().data();
    Complex* cur = Stockham<T>::template execute_stockham_packed<-1>(plan, buf0, buf1);
    for (std::size_t q = 0; q < m; ++q) {
      Complex* p = cur + q * kLanes;
      const T si = (Sign > 0) ? spec_i[q] : -spec_i[q];
      Vec::cmul(Vec::load(p), spec_r[q], si).store(p);
    }
    Complex* nxt = (cur == buf0) ? buf1 : buf0;
    return Stockham<T>::template execute_stockham_packed<+1>(plan, cur, nxt);
  }

  // Split Bluestein stage 0 (packed input in buf0[0..n-1] -> packed output in buf1[0..n-1]).
  // Uses buf0[n..n+m-1] and buf1[n..n+m-1] as non-overlapping length-m scratch buffers.
  template <int Sign>
  static void stage0_packed(const SimdFftPlanData<T>& plan, Complex* buf0, Complex* buf1) noexcept {
    const std::size_t n = static_cast<std::size_t>(plan.length());
    const std::size_t p = static_cast<std::size_t>(plan.bluestein_length());
    const std::size_t m_pad = static_cast<std::size_t>(plan.bluestein_padded_length());
    const std::size_t sub_count = n / p;
    const T* cr = plan.chirp_r().data();
    const T* ci = plan.chirp_i().data();
    Complex* b0 = buf0 + n * kLanes;
    Complex* b1 = buf1 + n * kLanes;

    for (std::size_t j = 0; j < sub_count; ++j) {
      for (std::size_t u = 0; u < p; ++u) {
        const T bi = (Sign > 0) ? ci[u] : -ci[u];
        Vec::cmul(Vec::load(buf0 + (j + u * sub_count) * kLanes), cr[u], bi).store(b0 + u * kLanes);
      }
      std::fill_n(b0 + p * kLanes, (m_pad - p) * kLanes, Complex{});
      Complex* res = convolve<Sign>(plan, b0, b1);
      Complex* dst_base = buf1 + j * p * kLanes;
      for (std::size_t q = 0; q < p; ++q) {
        const T bi = (Sign > 0) ? ci[q] : -ci[q];
        Vec::cmul(Vec::load(res + q * kLanes), cr[q], bi).store(dst_base + q * kLanes);
      }
    }
  }

  // Split Bluestein stage 0 (strided external input -> packed output in buf1[0..n-1]).
  // Uses buf0[n..n+m-1] and buf1[n..n+m-1] as non-overlapping length-m scratch buffers.
  template <int Sign, bool PrefetchIn>
  static void stage0_strided(const SimdFftPlanData<T>& plan, const Complex* in,
                             std::size_t in_stride, Complex* buf0, Complex* buf1) noexcept {
    const std::size_t n = static_cast<std::size_t>(plan.length());
    const std::size_t p = static_cast<std::size_t>(plan.bluestein_length());
    const std::size_t m_pad = static_cast<std::size_t>(plan.bluestein_padded_length());
    const std::size_t sub_count = n / p;
    const T* cr = plan.chirp_r().data();
    const T* ci = plan.chirp_i().data();
    Complex* b0 = buf0 + n * kLanes;
    Complex* b1 = buf1 + n * kLanes;

    for (std::size_t j = 0; j < sub_count; ++j) {
      for (std::size_t u = 0; u < p; ++u) {
        if constexpr (PrefetchIn) {
          if (u + 8 < p) prefetch_l2(in + (j + (u + 8) * sub_count) * in_stride);
        }
        const T bi = (Sign > 0) ? ci[u] : -ci[u];
        Vec::cmul(Vec::loadu(in + (j + u * sub_count) * in_stride), cr[u], bi)
            .store(b0 + u * kLanes);
      }
      std::fill_n(b0 + p * kLanes, (m_pad - p) * kLanes, Complex{});
      Complex* res = convolve<Sign>(plan, b0, b1);
      Complex* dst_base = buf1 + j * p * kLanes;
      for (std::size_t q = 0; q < p; ++q) {
        const T bi = (Sign > 0) ? ci[q] : -ci[q];
        Vec::cmul(Vec::load(res + q * kLanes), cr[q], bi).store(dst_base + q * kLanes);
      }
    }
  }
};

}  // namespace HWY_NAMESPACE
}  // namespace spfft::detail

HWY_AFTER_NAMESPACE();
