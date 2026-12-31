// SPDX-License-Identifier: BSD-3-Clause

// Included once per Highway target by simd_fft_impl-inl.hpp.
HWY_BEFORE_NAMESPACE();

namespace spfft::detail {
namespace HWY_NAMESPACE {

// With one complex lane per vector the packed layout of a strip is a single row, so the x-FFTs run
// directly between the rows of the work plane and of the space-domain plane without copies. The
// backward kernels then read the columns of work outside x_runs, which the caller keeps zero.
template <SupportedFloat T>
constexpr bool x_rows_in_place() noexcept {
  return ComplexVec<T>::kLanes == 1;
}

template <SupportedFloat T>
HWY_INLINE bool stream_aligned(const void* p) noexcept {
  return (reinterpret_cast<std::uintptr_t>(p) & (ComplexVec<T>::kBytes - 1)) == 0;
}

template <SupportedFloat T>
void x_backward_c2c_kernel(const SimdFftPlanData<T>& plan, IntType dim_y,
                           const std::complex<T>* work, std::size_t ld_work,
                           std::span<const std::pair<IntType, IntType>> x_runs,
                           std::span<const std::pair<IntType, IntType>> x_gaps,
                           std::complex<T>* plane_out, bool stream_dense,
                           std::complex<T>* simd_slice, std::size_t simd_buf_stride) noexcept {
  using Exec = SimdFftExec<T>;
  using Complex = std::complex<T>;
  constexpr IntType kV = Exec::kLanes;
  const IntType dim_x = plan.length();
  Complex* buf0 = simd_slice;
  Complex* buf1 = simd_slice + simd_buf_stride;
  Complex* buf2 = simd_slice + 2 * simd_buf_stride;

  if constexpr (x_rows_in_place<T>()) {
    const std::size_t row_s = static_cast<std::size_t>(dim_x);
    for (IntType y = 0; y < dim_y; ++y) {
      const Complex* in = work + static_cast<std::size_t>(y) * ld_work;
      Complex* out = plane_out + static_cast<std::size_t>(y) * row_s;
      if (stream_dense && stream_aligned<T>(out)) {
        Exec::template execute_strided<+1, true>(plan, in, 1, out, 1, buf0, buf1);
      } else {
        Exec::template execute_strided<+1, false>(plan, in, 1, out, 1, buf0, buf1);
      }
    }
    return;
  }

  for (IntType y = 0, rows = 0; y < dim_y; y += rows) {
    rows = std::min(kV, dim_y - y);
    load_work_strip_to_packed(work, ld_work, dim_x, x_runs, x_gaps, y, rows, buf0);
    Complex* res = Exec::template execute_packed<+1>(plan, buf0, buf1);
    store_packed_to_space_strip<T, false>(res, plane_out, dim_x, y, rows, stream_dense, buf2);
  }
}

template <SupportedFloat T>
void x_backward_r2c_kernel(const SimdRealFftPlanData<T>& plan, IntType dim_y,
                           const std::complex<T>* work, std::size_t ld_work,
                           std::span<const std::pair<IntType, IntType>> x_runs,
                           std::span<const std::pair<IntType, IntType>> x_gaps, T* plane_out,
                           bool stream_dense, std::complex<T>* simd_slice,
                           std::size_t simd_buf_stride) noexcept {
  using Vec = ComplexVec<T>;
  using Exec = SimdFftExec<T>;
  using Complex = std::complex<T>;
  constexpr IntType kV = Exec::kLanes;
  const IntType dim_x = plan.length();
  const IntType dim_x_freq = plan.half_length() + 1;
  Complex* buf0 = simd_slice;
  Complex* buf1 = simd_slice + simd_buf_stride;
  Complex* buf2 = simd_slice + 2 * simd_buf_stride;

  if (plan.is_even()) {
    if constexpr (x_rows_in_place<T>()) {
      const std::size_t row_s = static_cast<std::size_t>(dim_x);
      for (IntType y = 0; y < dim_y; ++y) {
        const Complex* in = work + static_cast<std::size_t>(y) * ld_work;
        // A row of dim_x reals holds the dim_x / 2 complex values of the C2R output.
        auto* out = reinterpret_cast<Complex*>(plane_out + static_cast<std::size_t>(y) * row_s);
        if (stream_dense && stream_aligned<T>(out)) {
          Exec::template execute_c2r_strided_out<true>(plan, in, buf0, buf1, out, 1);
        } else {
          Exec::template execute_c2r_strided_out<false>(plan, in, buf0, buf1, out, 1);
        }
      }
      return;
    }
    for (IntType y = 0, rows = 0; y < dim_y; y += rows) {
      rows = std::min(kV, dim_y - y);
      load_work_strip_to_packed(work, ld_work, dim_x_freq, x_runs, x_gaps, y, rows, buf2);
      Complex* res = Exec::execute_c2r(plan, buf2, buf0, buf1);
      Complex* staging = (res == buf0) ? buf1 : buf0;
      store_packed_to_space_strip<T, true>(res, plane_out, dim_x, y, rows, stream_dense, staging);
    }
    return;
  }

  // Odd dim_x (including dim_x == 1): full complex IDFT with Hermitian completion.
  const std::size_t row_s = static_cast<std::size_t>(dim_x);
  for (IntType y = 0, rows = 0; y < dim_y; y += rows) {
    rows = std::min(kV, dim_y - y);
    load_work_strip_to_packed(work, ld_work, dim_x_freq, x_runs, x_gaps, y, rows, buf0);
    for (IntType l = 0; l < rows; ++l) {
      buf0[l] = Complex(buf0[l].real(), T{0});
    }
    for (IntType k = 1; k < dim_x_freq; ++k) {
      Vec::load(buf0 + static_cast<std::size_t>(k) * kV)
          .conj()
          .store(buf0 + static_cast<std::size_t>(dim_x - k) * kV);
    }
    Complex* res = Exec::template execute_packed<+1>(plan.complex_plan(), buf0, buf1);
    if (stream_dense) {
      T* st = reinterpret_cast<T*>(buf2);
      for (IntType l = 0; l < rows; ++l) {
        for (IntType x = 0; x < dim_x; ++x) {
          st[x] = res[static_cast<std::size_t>(x) * kV + l].real();
        }
        stream_copy_scalars(plane_out + static_cast<std::size_t>(y + l) * row_s, st, row_s);
      }
    } else {
      for (IntType l = 0; l < rows; ++l) {
        T* dst = plane_out + static_cast<std::size_t>(y + l) * row_s;
        for (IntType x = 0; x < dim_x; ++x) {
          dst[x] = res[static_cast<std::size_t>(x) * kV + l].real();
        }
      }
    }
  }
}

template <SupportedFloat T>
void x_forward_c2c_kernel(const SimdFftPlanData<T>& plan, IntType dim_y,
                          const std::complex<T>* plane_in, std::complex<T>* work,
                          std::size_t ld_work, std::span<const std::pair<IntType, IntType>> x_runs,
                          std::complex<T>* simd_slice, std::size_t simd_buf_stride) noexcept {
  using Exec = SimdFftExec<T>;
  using Complex = std::complex<T>;
  constexpr IntType kV = Exec::kLanes;
  const IntType dim_x = plan.length();
  Complex* buf0 = simd_slice;
  Complex* buf1 = simd_slice + simd_buf_stride;

  if constexpr (x_rows_in_place<T>()) {
    // Writes all columns of the work rows; only those in x_runs are used.
    const std::size_t row_s = static_cast<std::size_t>(dim_x);
    for (IntType y = 0; y < dim_y; ++y) {
      Exec::template execute_strided<-1, false>(
          plan, plane_in + static_cast<std::size_t>(y) * row_s, 1,
          work + static_cast<std::size_t>(y) * ld_work, 1, buf0, buf1);
    }
    return;
  }

  for (IntType y = 0, rows = 0; y < dim_y; y += rows) {
    rows = std::min(kV, dim_y - y);
    load_space_strip_to_packed<T, false>(plane_in, dim_x, y, rows, buf0);
    Complex* res = Exec::template execute_packed<-1>(plan, buf0, buf1);
    store_packed_to_work_strip(res, work, ld_work, x_runs, y, rows);
  }
}

template <SupportedFloat T>
void x_forward_r2c_kernel(const SimdRealFftPlanData<T>& plan, IntType dim_y, const T* plane_in,
                          std::complex<T>* work, std::size_t ld_work,
                          std::span<const std::pair<IntType, IntType>> x_runs,
                          std::complex<T>* simd_slice, std::size_t simd_buf_stride) noexcept {
  using Exec = SimdFftExec<T>;
  using Complex = std::complex<T>;
  constexpr IntType kV = Exec::kLanes;
  const IntType dim_x = plan.length();
  Complex* buf0 = simd_slice;
  Complex* buf1 = simd_slice + simd_buf_stride;
  Complex* buf2 = simd_slice + 2 * simd_buf_stride;

  if (plan.is_even()) {
    if constexpr (x_rows_in_place<T>()) {
      // Writes all columns of the work rows; only those in x_runs are used.
      const std::size_t row_s = static_cast<std::size_t>(dim_x);
      for (IntType y = 0; y < dim_y; ++y) {
        // A row of dim_x reals holds the dim_x / 2 complex values of the R2C input.
        const auto* in =
            reinterpret_cast<const Complex*>(plane_in + static_cast<std::size_t>(y) * row_s);
        Exec::execute_r2c_strided_in(plan, in, 1, buf0, buf1,
                                     work + static_cast<std::size_t>(y) * ld_work);
      }
      return;
    }
    for (IntType y = 0, rows = 0; y < dim_y; y += rows) {
      rows = std::min(kV, dim_y - y);
      load_space_strip_to_packed<T, true>(plane_in, dim_x, y, rows, buf0);
      Exec::execute_r2c(plan, buf0, buf1, buf2);
      store_packed_to_work_strip(buf2, work, ld_work, x_runs, y, rows);
    }
    return;
  }

  // Odd dim_x (including dim_x == 1): pack real inputs into full complex DFT.
  const std::size_t row_s = static_cast<std::size_t>(dim_x);
  for (IntType y = 0, rows = 0; y < dim_y; y += rows) {
    rows = std::min(kV, dim_y - y);
    if (rows < kV) {
      std::fill_n(buf0, static_cast<std::size_t>(dim_x) * kV, Complex{});
    }
    for (IntType x = 0; x < dim_x; ++x) {
      Complex* dst = buf0 + static_cast<std::size_t>(x) * kV;
      for (IntType l = 0; l < rows; ++l) {
        dst[l] = Complex(plane_in[static_cast<std::size_t>(y + l) * row_s + x], T{0});
      }
    }
    Complex* res = Exec::template execute_packed<-1>(plan.complex_plan(), buf0, buf1);
    store_packed_to_work_strip(res, work, ld_work, x_runs, y, rows);
  }
}

template <SupportedFloat T>
void x_bmf_c2c_kernel(const SimdFftPlanData<T>& plan, IntType dim_y, std::complex<T>* work,
                      std::size_t ld_work, std::span<const std::pair<IntType, IntType>> x_runs,
                      std::span<const std::pair<IntType, IntType>> x_gaps, const T* field_plane,
                      std::complex<T>* simd_slice, std::size_t simd_buf_stride) noexcept {
  using Vec = ComplexVec<T>;
  using Exec = SimdFftExec<T>;
  using Complex = std::complex<T>;
  constexpr IntType kV = Vec::kLanes;
  const IntType dim_x = plan.length();
  const std::size_t row_s = static_cast<std::size_t>(dim_x);
  Complex* buf0 = simd_slice;
  Complex* buf1 = simd_slice + simd_buf_stride;

  if constexpr (x_rows_in_place<T>()) {
    for (IntType y = 0; y < dim_y; ++y) {
      Complex* row = work + static_cast<std::size_t>(y) * ld_work;
      for (const auto& [x0, len] : x_gaps) {
        std::fill_n(row + x0, len, Complex{});
      }
      Complex* cur = Exec::template execute_strided_to_packed<+1>(plan, row, 1, buf0, buf1);
      const T* field_row = field_plane + static_cast<std::size_t>(y) * row_s;
      for (IntType x = 0; x < dim_x; ++x) {
        cur[x] *= field_row[x];
      }
      Complex* scratch = (cur == buf0) ? buf1 : buf0;
      Exec::template execute_packed_to_strided<-1, false>(plan, cur, scratch, row, 1);
    }
    return;
  }

  for (IntType y = 0, rows = 0; y < dim_y; y += rows) {
    rows = std::min(kV, dim_y - y);
    load_work_strip_to_packed(work, ld_work, dim_x, x_runs, x_gaps, y, rows, buf0);
    Complex* cur = Exec::template execute_packed<+1>(plan, buf0, buf1);
    if (rows == kV) {
      IntType x = 0;
      for (; x <= dim_x - kV; x += kV) {
        Vec m[kV];
        Vec::load_real_dup(field_plane + static_cast<std::size_t>(y) * row_s + x, row_s, m);
        for (IntType k = 0; k < kV; ++k) {
          Complex* p = cur + static_cast<std::size_t>(x + k) * kV;
          (Vec::load(p) * m[k]).store(p);
        }
      }
      for (; x < dim_x; ++x) {
        Complex* p = cur + static_cast<std::size_t>(x) * kV;
        for (IntType l = 0; l < kV; ++l) {
          p[l] *= field_plane[static_cast<std::size_t>(y + l) * row_s + x];
        }
      }
    } else {
      for (IntType x = 0; x < dim_x; ++x) {
        Complex* p = cur + static_cast<std::size_t>(x) * kV;
        for (IntType l = 0; l < rows; ++l) {
          p[l] *= field_plane[static_cast<std::size_t>(y + l) * row_s + x];
        }
      }
    }
    Complex* scratch = (cur == buf0) ? buf1 : buf0;
    Complex* res = Exec::template execute_packed<-1>(plan, cur, scratch);
    store_packed_to_work_strip(res, work, ld_work, x_runs, y, rows);
  }
}

template <SupportedFloat T>
void x_bmf_r2c_kernel(const SimdRealFftPlanData<T>& plan, IntType dim_y, std::complex<T>* work,
                      std::size_t ld_work, std::span<const std::pair<IntType, IntType>> x_runs,
                      std::span<const std::pair<IntType, IntType>> x_gaps, const T* field_plane,
                      std::complex<T>* simd_slice, std::size_t simd_buf_stride) noexcept {
  using Vec = ComplexVec<T>;
  using Exec = SimdFftExec<T>;
  using Complex = std::complex<T>;
  constexpr IntType kV = Vec::kLanes;
  const IntType dim_x = plan.length();
  const IntType half_x = plan.half_length();
  const IntType dim_x_freq = half_x + 1;
  const std::size_t row_s = static_cast<std::size_t>(dim_x);
  Complex* buf0 = simd_slice;
  Complex* buf1 = simd_slice + simd_buf_stride;
  Complex* buf2 = simd_slice + 2 * simd_buf_stride;

  if (plan.is_even()) {
    if constexpr (x_rows_in_place<T>()) {
      for (IntType y = 0; y < dim_y; ++y) {
        Complex* row = work + static_cast<std::size_t>(y) * ld_work;
        for (const auto& [x0, len] : x_gaps) {
          std::fill_n(row + x0, len, Complex{});
        }
        Complex* cur = Exec::execute_c2r(plan, row, buf0, buf1);
        const T* field_row = field_plane + static_cast<std::size_t>(y) * row_s;
        for (IntType j = 0; j < half_x; ++j) {
          cur[j] = Complex(cur[j].real() * field_row[2 * j], cur[j].imag() * field_row[2 * j + 1]);
        }
        Complex* scratch = (cur == buf0) ? buf1 : buf0;
        Exec::execute_r2c(plan, cur, scratch, row);
      }
      return;
    }
    for (IntType y = 0, rows = 0; y < dim_y; y += rows) {
      rows = std::min(kV, dim_y - y);
      load_work_strip_to_packed(work, ld_work, dim_x_freq, x_runs, x_gaps, y, rows, buf2);
      Complex* cur = Exec::execute_c2r(plan, buf2, buf0, buf1);
      if (rows == kV) {
        IntType j = 0;
        for (; j <= half_x - kV; j += kV) {
          Vec m[kV];
          for (IntType l = 0; l < kV; ++l) {
            m[l] = Vec::loadu_scalars(field_plane + static_cast<std::size_t>(y + l) * row_s +
                                      static_cast<std::size_t>(j) * 2);
          }
          Vec::transpose(m);
          for (IntType k = 0; k < kV; ++k) {
            Complex* p = cur + static_cast<std::size_t>(j + k) * kV;
            (Vec::load(p) * m[k]).store(p);
          }
        }
        for (; j < half_x; ++j) {
          Complex* p = cur + static_cast<std::size_t>(j) * kV;
          for (IntType l = 0; l < kV; ++l) {
            const T* f = field_plane + static_cast<std::size_t>(y + l) * row_s;
            p[l] = Complex(p[l].real() * f[2 * j], p[l].imag() * f[2 * j + 1]);
          }
        }
      } else {
        for (IntType j = 0; j < half_x; ++j) {
          Complex* p = cur + static_cast<std::size_t>(j) * kV;
          for (IntType l = 0; l < rows; ++l) {
            const T* f = field_plane + static_cast<std::size_t>(y + l) * row_s;
            p[l] = Complex(p[l].real() * f[2 * j], p[l].imag() * f[2 * j + 1]);
          }
        }
      }
      Complex* scratch = (cur == buf0) ? buf1 : buf0;
      Exec::execute_r2c(plan, cur, scratch, buf2);
      store_packed_to_work_strip(buf2, work, ld_work, x_runs, y, rows);
    }
    return;
  }

  // Odd dim_x (including dim_x == 1): fused full-complex C2R -> real multiply -> R2C.
  for (IntType y = 0, rows = 0; y < dim_y; y += rows) {
    rows = std::min(kV, dim_y - y);
    load_work_strip_to_packed(work, ld_work, dim_x_freq, x_runs, x_gaps, y, rows, buf0);
    for (IntType l = 0; l < rows; ++l) {
      buf0[l] = Complex(buf0[l].real(), T{0});
    }
    for (IntType k = 1; k < dim_x_freq; ++k) {
      Vec::load(buf0 + static_cast<std::size_t>(k) * kV)
          .conj()
          .store(buf0 + static_cast<std::size_t>(dim_x - k) * kV);
    }
    Complex* cur = Exec::template execute_packed<+1>(plan.complex_plan(), buf0, buf1);
    for (IntType x = 0; x < dim_x; ++x) {
      Complex* p = cur + static_cast<std::size_t>(x) * kV;
      for (IntType l = 0; l < rows; ++l) {
        p[l] =
            Complex(p[l].real() * field_plane[static_cast<std::size_t>(y + l) * row_s + x], T{0});
      }
    }
    Complex* scratch = (cur == buf0) ? buf1 : buf0;
    Complex* res = Exec::template execute_packed<-1>(plan.complex_plan(), cur, scratch);
    store_packed_to_work_strip(res, work, ld_work, x_runs, y, rows);
  }
}

}  // namespace HWY_NAMESPACE
}  // namespace spfft::detail

HWY_AFTER_NAMESPACE();
