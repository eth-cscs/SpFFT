// SPDX-License-Identifier: BSD-3-Clause

// Included once per Highway target by simd_fft_impl-inl.hpp.
HWY_BEFORE_NAMESPACE();

namespace spfft::detail {
namespace HWY_NAMESPACE {

template <SupportedFloat T, int Sign>
void fft_y_signed_kernel(const SimdFftPlanData<T>& plan, std::complex<T>* work, std::size_t ld_work,
                         std::span<const std::pair<IntType, IntType>> x_runs, bool prefetch_work,
                         std::complex<T>* simd_slice, std::size_t simd_buf_stride) noexcept {
  using Exec = SimdFftExec<T>;
  constexpr IntType kV = Exec::kLanes;
  std::complex<T>* buf0 = simd_slice;
  std::complex<T>* buf1 = simd_slice + simd_buf_stride;
  for (const auto& [x0, xlen] : x_runs) {
    IntType x = x0;
    const IntType x_end = x0 + xlen;
    if (prefetch_work) {
      for (; x + kV <= x_end; x += kV) {
        Exec::template execute_strided<Sign, false, true, true>(plan, work + x, ld_work, work + x,
                                                                ld_work, buf0, buf1);
      }
    } else {
      for (; x + kV <= x_end; x += kV) {
        Exec::template execute_strided<Sign, false, false, true>(plan, work + x, ld_work, work + x,
                                                                 ld_work, buf0, buf1);
      }
    }
    if (x < x_end) {
      Exec::template execute_strided_tail<Sign>(plan, work + x, ld_work, work + x, ld_work,
                                                static_cast<int>(x_end - x), buf0, buf1);
    }
  }
}

template <SupportedFloat T>
void fft_y_kernel(const SimdFftPlanData<T>& plan, int sign, std::complex<T>* work,
                  std::size_t ld_work, std::span<const std::pair<IntType, IntType>> x_runs,
                  bool prefetch_work, std::complex<T>* simd_slice,
                  std::size_t simd_buf_stride) noexcept {
  if (sign > 0) {
    fft_y_signed_kernel<T, +1>(plan, work, ld_work, x_runs, prefetch_work, simd_slice,
                               simd_buf_stride);
  } else {
    fft_y_signed_kernel<T, -1>(plan, work, ld_work, x_runs, prefetch_work, simd_slice,
                               simd_buf_stride);
  }
}

}  // namespace HWY_NAMESPACE
}  // namespace spfft::detail

HWY_AFTER_NAMESPACE();
