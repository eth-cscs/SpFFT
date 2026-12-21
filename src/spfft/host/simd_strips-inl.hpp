// SPDX-License-Identifier: BSD-3-Clause

// Included once per Highway target by simd_fft_impl-inl.hpp.
HWY_BEFORE_NAMESPACE();

namespace spfft::detail {
namespace HWY_NAMESPACE {

// Strip helpers for fused X-FFTs and L1-resident backward-multiply-forward.
template <SupportedFloat T>
HWY_INLINE void load_work_strip_to_packed(const std::complex<T>* work, std::size_t ld,
                                          IntType dim_x_freq,
                                          std::span<const std::pair<IntType, IntType>> x_runs,
                                          std::span<const std::pair<IntType, IntType>> x_gaps,
                                          IntType y, IntType rows, std::complex<T>* dst) noexcept {
  using Vec = ComplexVec<T>;
  using Complex = std::complex<T>;
  constexpr IntType kV = Vec::kLanes;
  if (rows == kV) {
    for (const auto& [gx0, gxlen] : x_gaps) {
      std::fill_n(dst + static_cast<std::size_t>(gx0) * kV, static_cast<std::size_t>(gxlen) * kV,
                  Complex{});
    }
    for (const auto& [x0, xlen] : x_runs) {
      IntType x = x0;
      const IntType x_end = x0 + xlen;
      for (; x + kV <= x_end; x += kV) {
        Vec v[kV];
        for (IntType l = 0; l < kV; ++l) {
          v[l] = Vec::loadu(work + static_cast<std::size_t>(y + l) * ld + x);
        }
        Vec::transpose(v);
        for (IntType j = 0; j < kV; ++j) {
          v[j].store(dst + static_cast<std::size_t>(x + j) * kV);
        }
      }
      for (; x < x_end; ++x) {
        Complex* d = dst + static_cast<std::size_t>(x) * kV;
        for (IntType l = 0; l < kV; ++l) {
          d[l] = work[static_cast<std::size_t>(y + l) * ld + static_cast<std::size_t>(x)];
        }
      }
    }
  } else {
    std::fill_n(dst, static_cast<std::size_t>(dim_x_freq) * kV, Complex{});
    for (const auto& [x0, xlen] : x_runs) {
      const IntType x_end = x0 + xlen;
      for (IntType x = x0; x < x_end; ++x) {
        Complex* d = dst + static_cast<std::size_t>(x) * kV;
        for (IntType l = 0; l < rows; ++l) {
          d[l] = work[static_cast<std::size_t>(y + l) * ld + static_cast<std::size_t>(x)];
        }
      }
    }
  }
}

template <SupportedFloat T>
HWY_INLINE void store_packed_to_work_strip(const std::complex<T>* src, std::complex<T>* work,
                                           std::size_t ld,
                                           std::span<const std::pair<IntType, IntType>> x_runs,
                                           IntType y, IntType rows) noexcept {
  using Vec = ComplexVec<T>;
  using Complex = std::complex<T>;
  constexpr IntType kV = Vec::kLanes;
  if (rows == kV) {
    for (const auto& [x0, xlen] : x_runs) {
      IntType x = x0;
      const IntType x_end = x0 + xlen;
      for (; x + kV <= x_end; x += kV) {
        Vec v[kV];
        for (IntType j = 0; j < kV; ++j) {
          v[j] = Vec::load(src + static_cast<std::size_t>(x + j) * kV);
        }
        Vec::transpose(v);
        for (IntType l = 0; l < kV; ++l) {
          v[l].storeu(work + static_cast<std::size_t>(y + l) * ld + x);
        }
      }
      for (; x < x_end; ++x) {
        const Complex* s = src + static_cast<std::size_t>(x) * kV;
        for (IntType l = 0; l < kV; ++l) {
          work[static_cast<std::size_t>(y + l) * ld + static_cast<std::size_t>(x)] = s[l];
        }
      }
    }
  } else {
    for (const auto& [x0, xlen] : x_runs) {
      const IntType x_end = x0 + xlen;
      for (IntType x = x0; x < x_end; ++x) {
        const Complex* s = src + static_cast<std::size_t>(x) * kV;
        for (IntType l = 0; l < rows; ++l) {
          work[static_cast<std::size_t>(y + l) * ld + static_cast<std::size_t>(x)] = s[l];
        }
      }
    }
  }
}

template <SupportedFloat T, bool R2C>
HWY_INLINE void store_packed_to_space_strip(const std::complex<T>* src,
                                            std::conditional_t<R2C, T, std::complex<T>>* plane_out,
                                            IntType dim_x, IntType y, IntType rows,
                                            bool stream_dense, std::complex<T>* staging) noexcept {
  using Vec = ComplexVec<T>;
  using Complex = std::complex<T>;
  using Space = std::conditional_t<R2C, T, Complex>;
  constexpr IntType kV = Vec::kLanes;
  const IntType row_c = R2C ? (dim_x / 2) : dim_x;
  const std::size_t row_s = static_cast<std::size_t>(dim_x);

  auto store_scalar_elem = [&](Space* row_ptr, IntType j, const Complex& c) noexcept {
    if constexpr (R2C) {
      row_ptr[2 * j] = c.real();
      row_ptr[2 * j + 1] = c.imag();
    } else {
      row_ptr[j] = c;
    }
  };

  if (rows == kV) {
    bool all_aligned = stream_dense && ((row_c % kV) == 0);
    if (all_aligned) {
      for (IntType l = 0; l < kV; ++l) {
        const auto addr =
            reinterpret_cast<std::uintptr_t>(plane_out + static_cast<std::size_t>(y + l) * row_s);
        if ((addr & (Vec::kBytes - 1)) != 0) {
          all_aligned = false;
          break;
        }
      }
    }

    if (all_aligned) {
      for (IntType j = 0; j < row_c; j += kV) {
        Vec v[kV];
        for (IntType k = 0; k < kV; ++k) {
          v[k] = Vec::load(src + static_cast<std::size_t>(j + k) * kV);
        }
        Vec::transpose(v);
        for (IntType l = 0; l < kV; ++l) {
          Space* dst = plane_out + static_cast<std::size_t>(y + l) * row_s;
          if constexpr (R2C) {
            v[l].stream_scalars(dst + static_cast<std::size_t>(j) * 2);
          } else {
            v[l].stream(dst + j);
          }
        }
      }
      return;
    }

    if (stream_dense) {
      IntType j = 0;
      for (; j + kV <= row_c; j += kV) {
        Vec v[kV];
        for (IntType k = 0; k < kV; ++k) {
          v[k] = Vec::load(src + static_cast<std::size_t>(j + k) * kV);
        }
        Vec::transpose(v);
        for (IntType l = 0; l < kV; ++l) {
          v[l].storeu(staging + static_cast<std::size_t>(l) * static_cast<std::size_t>(row_c) + j);
        }
      }
      for (; j < row_c; ++j) {
        const Complex* s = src + static_cast<std::size_t>(j) * kV;
        for (IntType l = 0; l < kV; ++l) {
          staging[static_cast<std::size_t>(l) * static_cast<std::size_t>(row_c) +
                  static_cast<std::size_t>(j)] = s[l];
        }
      }
      for (IntType l = 0; l < kV; ++l) {
        Space* dst = plane_out + static_cast<std::size_t>(y + l) * row_s;
        const Complex* st = staging + static_cast<std::size_t>(l) * static_cast<std::size_t>(row_c);
        if constexpr (R2C) {
          stream_copy_scalars(dst, reinterpret_cast<const T*>(st), row_s);
        } else {
          stream_copy_wide(dst, st, row_s);
        }
      }
      return;
    }

    // Avoid L1d set aliasing across kV rows when row stride is a multiple of 1 KiB.
    if (kV > 1 && ((row_s * sizeof(Space)) & 1023u) == 0) {
      IntType j = 0;
      for (; j + kV <= row_c; j += kV) {
        Vec v[kV];
        for (IntType k = 0; k < kV; ++k) {
          v[k] = Vec::load(src + static_cast<std::size_t>(j + k) * kV);
        }
        Vec::transpose(v);
        for (IntType l = 0; l < kV; ++l) {
          v[l].storeu(staging + static_cast<std::size_t>(l) * static_cast<std::size_t>(row_c) + j);
        }
      }
      for (; j < row_c; ++j) {
        const Complex* s = src + static_cast<std::size_t>(j) * kV;
        for (IntType l = 0; l < kV; ++l) {
          staging[static_cast<std::size_t>(l) * static_cast<std::size_t>(row_c) +
                  static_cast<std::size_t>(j)] = s[l];
        }
      }
      for (IntType l = 0; l < kV; ++l) {
        Space* dst = plane_out + static_cast<std::size_t>(y + l) * row_s;
        const Complex* st = staging + static_cast<std::size_t>(l) * static_cast<std::size_t>(row_c);
        if constexpr (R2C) {
          std::copy_n(reinterpret_cast<const T*>(st), row_s, dst);
        } else {
          std::copy_n(st, row_s, dst);
        }
      }
      return;
    }

    IntType j = 0;
    for (; j + kV <= row_c; j += kV) {
      Vec v[kV];
      for (IntType k = 0; k < kV; ++k) {
        v[k] = Vec::load(src + static_cast<std::size_t>(j + k) * kV);
      }
      Vec::transpose(v);
      for (IntType l = 0; l < kV; ++l) {
        Space* dst = plane_out + static_cast<std::size_t>(y + l) * row_s;
        if constexpr (R2C) {
          v[l].storeu_scalars(dst + static_cast<std::size_t>(j) * 2);
        } else {
          v[l].storeu(dst + j);
        }
      }
    }
    for (; j < row_c; ++j) {
      const Complex* s = src + static_cast<std::size_t>(j) * kV;
      for (IntType l = 0; l < kV; ++l) {
        store_scalar_elem(plane_out + static_cast<std::size_t>(y + l) * row_s, j, s[l]);
      }
    }
  } else {
    IntType j = 0;
    for (; j <= row_c - kV; j += kV) {
      Vec v[kV];
      for (IntType k = 0; k < kV; ++k) {
        v[k] = Vec::load(src + static_cast<std::size_t>(j + k) * kV);
      }
      Vec::transpose(v);
      for (IntType l = 0; l < rows; ++l) {
        if (stream_dense) {
          v[l].storeu(staging + static_cast<std::size_t>(l) * static_cast<std::size_t>(row_c) + j);
        } else {
          Space* dst = plane_out + static_cast<std::size_t>(y + l) * row_s;
          if constexpr (R2C) {
            v[l].storeu_scalars(dst + static_cast<std::size_t>(j) * 2);
          } else {
            v[l].storeu(dst + j);
          }
        }
      }
    }
    for (; j < row_c; ++j) {
      const Complex* s = src + static_cast<std::size_t>(j) * kV;
      for (IntType l = 0; l < rows; ++l) {
        if (stream_dense) {
          staging[static_cast<std::size_t>(l) * static_cast<std::size_t>(row_c) +
                  static_cast<std::size_t>(j)] = s[l];
        } else {
          store_scalar_elem(plane_out + static_cast<std::size_t>(y + l) * row_s, j, s[l]);
        }
      }
    }
    if (stream_dense) {
      for (IntType l = 0; l < rows; ++l) {
        Space* dst = plane_out + static_cast<std::size_t>(y + l) * row_s;
        const Complex* st = staging + static_cast<std::size_t>(l) * static_cast<std::size_t>(row_c);
        if constexpr (R2C) {
          stream_copy_scalars(dst, reinterpret_cast<const T*>(st), row_s);
        } else {
          stream_copy_wide(dst, st, row_s);
        }
      }
    }
  }
}

template <SupportedFloat T, bool R2C>
HWY_INLINE void load_space_strip_to_packed(
    const std::conditional_t<R2C, T, std::complex<T>>* plane_in, IntType dim_x, IntType y,
    IntType rows, std::complex<T>* dst) noexcept {
  using Vec = ComplexVec<T>;
  using Complex = std::complex<T>;
  using Space = std::conditional_t<R2C, T, Complex>;
  constexpr IntType kV = Vec::kLanes;
  const IntType row_c = R2C ? (dim_x / 2) : dim_x;
  const std::size_t row_s = static_cast<std::size_t>(dim_x);

  auto load_scalar_elem = [&](const Space* row_ptr, IntType j) noexcept -> Complex {
    if constexpr (R2C) {
      return Complex(row_ptr[2 * j], row_ptr[2 * j + 1]);
    } else {
      return row_ptr[j];
    }
  };

  if (rows == kV) {
    IntType j = 0;
    for (; j + kV <= row_c; j += kV) {
      Vec v[kV];
      for (IntType l = 0; l < kV; ++l) {
        const Space* src = plane_in + static_cast<std::size_t>(y + l) * row_s;
        if constexpr (R2C) {
          v[l] = Vec::loadu_scalars(src + static_cast<std::size_t>(j) * 2);
        } else {
          v[l] = Vec::loadu(src + j);
        }
      }
      Vec::transpose(v);
      for (IntType k = 0; k < kV; ++k) {
        v[k].store(dst + static_cast<std::size_t>(j + k) * kV);
      }
    }
    for (; j < row_c; ++j) {
      Complex* d = dst + static_cast<std::size_t>(j) * kV;
      for (IntType l = 0; l < kV; ++l) {
        d[l] = load_scalar_elem(plane_in + static_cast<std::size_t>(y + l) * row_s, j);
      }
    }
  } else {
    std::fill_n(dst, static_cast<std::size_t>(row_c) * kV, Complex{});
    for (IntType l = 0; l < rows; ++l) {
      const Space* src = plane_in + static_cast<std::size_t>(y + l) * row_s;
      for (IntType j = 0; j < row_c; ++j) {
        dst[static_cast<std::size_t>(j) * kV + l] = load_scalar_elem(src, j);
      }
    }
  }
}

}  // namespace HWY_NAMESPACE
}  // namespace spfft::detail

HWY_AFTER_NAMESPACE();
