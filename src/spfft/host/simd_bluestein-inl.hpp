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

  // Bluestein core: buf0[0..n-1] already contains x[j] * b[j] and buf0[n..m-1] is zeroed.
  // Returns pointer to buffer containing (a * h)[0..m-1] (needs post-multiply by b[k]).
  template <int Sign>
  static Complex* convolve(const SimdFftPlanData<T>& plan, Complex* buf0, Complex* buf1) noexcept {
    const std::size_t m = static_cast<std::size_t>(plan.scratch_length());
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
};

}  // namespace HWY_NAMESPACE
}  // namespace spfft::detail

HWY_AFTER_NAMESPACE();
