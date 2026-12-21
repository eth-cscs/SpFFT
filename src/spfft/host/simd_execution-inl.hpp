// SPDX-License-Identifier: BSD-3-Clause

// Included once per Highway target by simd_fft_impl-inl.hpp.
HWY_BEFORE_NAMESPACE();

namespace spfft::detail {
namespace HWY_NAMESPACE {

// Adapt packed and strided I/O to the direct and Bluestein FFTs.
template <SupportedFloat T>
struct SimdFftExec {
  using Vec = ComplexVec<T>;
  using Complex = std::complex<T>;
  static constexpr int kLanes = Vec::kLanes;

  template <int Sign>
  static Complex* execute_packed(const SimdFftPlanData<T>& plan, Complex* buf0,
                                 Complex* buf1) noexcept {
    if (plan.length() <= 1) return buf0;
    if (!plan.is_bluestein()) {
      return Stockham<T>::template execute_stockham_packed<Sign>(plan, buf0, buf1);
    }
    if (plan.is_split_bluestein()) {
      Bluestein<T>::template stage0_packed<Sign>(plan, buf0, buf1);
      return Stockham<T>::template execute_stages_packed<Sign>(plan.outer_stages(), buf1, buf0);
    }
    const std::size_t n = static_cast<std::size_t>(plan.length());
    const std::size_t m = static_cast<std::size_t>(plan.bluestein_padded_length());
    const T* cr = plan.chirp_r().data();
    const T* ci = plan.chirp_i().data();
    for (std::size_t j = 0; j < n; ++j) {
      Complex* p = buf0 + j * kLanes;
      const T bi = (Sign > 0) ? ci[j] : -ci[j];
      Vec::cmul(Vec::load(p), cr[j], bi).store(p);
    }
    std::fill_n(buf0 + n * kLanes, (m - n) * kLanes, Complex{});
    Complex* res = Bluestein<T>::template convolve<Sign>(plan, buf0, buf1);
    for (std::size_t k = 0; k < n; ++k) {
      Complex* p = res + k * kLanes;
      const T bi = (Sign > 0) ? ci[k] : -ci[k];
      Vec::cmul(Vec::load(p), cr[k], bi).store(p);
    }
    return res;
  }

  template <int Sign, bool StreamOut = false, bool PrefetchIn = false, bool InPlace = false>
  static void execute_strided(const SimdFftPlanData<T>& plan, const Complex* in,
                              std::size_t in_stride, Complex* out, std::size_t out_stride,
                              Complex* buf0, Complex* buf1) noexcept {
    if (plan.length() <= 1) {
      if constexpr (InPlace) {
        return;
      }
      if (in == out) {
        return;
      }
      const Vec v = Vec::loadu(in);
      if constexpr (StreamOut) {
        v.stream(out);
      } else {
        v.storeu(out);
      }
      return;
    }
    if (plan.is_bluestein()) {
      if (plan.is_split_bluestein()) {
        Bluestein<T>::template stage0_strided<Sign, PrefetchIn>(plan, in, in_stride, buf0, buf1);
        Stockham<T>::template execute_stages_to_strided<Sign, StreamOut>(plan.outer_stages(), buf1,
                                                                         buf0, out, out_stride);
        return;
      }
      const std::size_t n = static_cast<std::size_t>(plan.length());
      const std::size_t m = static_cast<std::size_t>(plan.bluestein_padded_length());
      const T* cr = plan.chirp_r().data();
      const T* ci = plan.chirp_i().data();
      for (std::size_t j = 0; j < n; ++j) {
        if constexpr (PrefetchIn) {
          if (j + 8 < n) prefetch_l2(in + (j + 8) * in_stride);
        }
        const T bi = (Sign > 0) ? ci[j] : -ci[j];
        Vec::cmul(Vec::loadu(in + j * in_stride), cr[j], bi).store(buf0 + j * kLanes);
      }
      std::fill_n(buf0 + n * kLanes, (m - n) * kLanes, Complex{});
      Complex* res = Bluestein<T>::template convolve<Sign>(plan, buf0, buf1);
      for (std::size_t k = 0; k < n; ++k) {
        const T bi = (Sign > 0) ? ci[k] : -ci[k];
        const Vec v = Vec::cmul(Vec::load(res + k * kLanes), cr[k], bi);
        Complex* dst = out + k * out_stride;
        if constexpr (StreamOut) {
          v.stream(dst);
        } else {
          v.storeu(dst);
        }
      }
      return;
    }
    const auto stages = plan.stages();
    const std::size_t ns = stages.size();
    if (ns == 1) {
      if constexpr (InPlace) {
        static_assert(!StreamOut);
        Stockham<T>::template run_single_stage_strided_inplace<Sign>(stages[0], out, out_stride);
        return;
      }
      if constexpr (!StreamOut) {
        if (in == out && in_stride == out_stride) {
          Stockham<T>::template run_single_stage_strided_inplace<Sign>(stages[0], out, out_stride);
          return;
        }
      }
      Stockham<T>::template run_stage_strided<Sign, true, StreamOut, PrefetchIn>(
          stages[0], in, in_stride, out, out_stride);
      return;
    }
    Stockham<T>::template run_stage_strided<Sign, true, false, PrefetchIn>(stages[0], in, in_stride,
                                                                           buf0, kLanes);
    Complex* cur = buf0;
    Complex* nxt = buf1;
    for (std::size_t i = 1; i + 1 < ns; ++i) {
      Stockham<T>::template run_stage_packed<Sign, false>(stages[i], cur, nxt);
      std::swap(cur, nxt);
    }
    Stockham<T>::template run_stage_strided<Sign, false, StreamOut, false>(stages[ns - 1], cur,
                                                                           kLanes, out, out_stride);
  }

  template <int Sign, bool StreamOut = false>
  static void execute_packed_to_strided(const SimdFftPlanData<T>& plan, Complex* buf0,
                                        Complex* buf1, Complex* out,
                                        std::size_t out_stride) noexcept {
    if (plan.length() <= 1) {
      const Vec v = Vec::load(buf0);
      if constexpr (StreamOut) {
        v.stream(out);
      } else {
        v.storeu(out);
      }
      return;
    }
    if (plan.is_bluestein()) {
      if (plan.is_split_bluestein()) {
        Bluestein<T>::template stage0_packed<Sign>(plan, buf0, buf1);
        Stockham<T>::template execute_stages_to_strided<Sign, StreamOut>(plan.outer_stages(), buf1,
                                                                         buf0, out, out_stride);
        return;
      }
      const std::size_t n = static_cast<std::size_t>(plan.length());
      const std::size_t m = static_cast<std::size_t>(plan.bluestein_padded_length());
      const T* cr = plan.chirp_r().data();
      const T* ci = plan.chirp_i().data();
      for (std::size_t j = 0; j < n; ++j) {
        Complex* p = buf0 + j * kLanes;
        const T bi = (Sign > 0) ? ci[j] : -ci[j];
        Vec::cmul(Vec::load(p), cr[j], bi).store(p);
      }
      std::fill_n(buf0 + n * kLanes, (m - n) * kLanes, Complex{});
      Complex* res = Bluestein<T>::template convolve<Sign>(plan, buf0, buf1);
      for (std::size_t k = 0; k < n; ++k) {
        const T bi = (Sign > 0) ? ci[k] : -ci[k];
        const Vec v = Vec::cmul(Vec::load(res + k * kLanes), cr[k], bi);
        Complex* dst = out + k * out_stride;
        if constexpr (StreamOut) {
          v.stream(dst);
        } else {
          v.storeu(dst);
        }
      }
      return;
    }
    const auto stages = plan.stages();
    const std::size_t ns = stages.size();
    if (ns == 1) {
      Stockham<T>::template run_stage_strided<Sign, true, StreamOut, false>(stages[0], buf0, kLanes,
                                                                            out, out_stride);
      return;
    }
    Complex* cur = buf0;
    Complex* nxt = buf1;
    for (std::size_t i = 0; i + 1 < ns; ++i) {
      if (i == 0) {
        Stockham<T>::template run_stage_packed<Sign, true>(stages[i], cur, nxt);
      } else {
        Stockham<T>::template run_stage_packed<Sign, false>(stages[i], cur, nxt);
      }
      std::swap(cur, nxt);
    }
    Stockham<T>::template run_stage_strided<Sign, false, StreamOut, false>(stages[ns - 1], cur,
                                                                           kLanes, out, out_stride);
  }

  template <int Sign, bool PrefetchIn = false>
  static Complex* execute_strided_to_packed(const SimdFftPlanData<T>& plan, const Complex* in,
                                            std::size_t in_stride, Complex* buf0,
                                            Complex* buf1) noexcept {
    if (plan.length() <= 1) {
      Vec::loadu(in).store(buf0);
      return buf0;
    }
    if (plan.is_bluestein()) {
      if (plan.is_split_bluestein()) {
        Bluestein<T>::template stage0_strided<Sign, PrefetchIn>(plan, in, in_stride, buf0, buf1);
        return Stockham<T>::template execute_stages_packed<Sign>(plan.outer_stages(), buf1, buf0);
      }
      const std::size_t n = static_cast<std::size_t>(plan.length());
      const std::size_t m = static_cast<std::size_t>(plan.bluestein_padded_length());
      const T* cr = plan.chirp_r().data();
      const T* ci = plan.chirp_i().data();
      for (std::size_t j = 0; j < n; ++j) {
        if constexpr (PrefetchIn) {
          if (j + 8 < n) prefetch_l2(in + (j + 8) * in_stride);
        }
        const T bi = (Sign > 0) ? ci[j] : -ci[j];
        Vec::cmul(Vec::loadu(in + j * in_stride), cr[j], bi).store(buf0 + j * kLanes);
      }
      std::fill_n(buf0 + n * kLanes, (m - n) * kLanes, Complex{});
      Complex* res = Bluestein<T>::template convolve<Sign>(plan, buf0, buf1);
      for (std::size_t k = 0; k < n; ++k) {
        Complex* p = res + k * kLanes;
        const T bi = (Sign > 0) ? ci[k] : -ci[k];
        Vec::cmul(Vec::load(p), cr[k], bi).store(p);
      }
      return res;
    }
    const auto stages = plan.stages();
    Stockham<T>::template run_stage_strided<Sign, true, false, PrefetchIn>(stages[0], in, in_stride,
                                                                           buf0, kLanes);
    Complex* cur = buf0;
    Complex* nxt = buf1;
    for (std::size_t i = 1; i < stages.size(); ++i) {
      Stockham<T>::template run_stage_packed<Sign, false>(stages[i], cur, nxt);
      std::swap(cur, nxt);
    }
    return cur;
  }

  template <int Sign>
  static void execute_strided_tail(const SimdFftPlanData<T>& plan, const Complex* in,
                                   std::size_t in_stride, Complex* out, std::size_t out_stride,
                                   int count, Complex* buf0, Complex* buf1) noexcept {
    const IntType n = plan.length();
    for (IntType i = 0; i < n; ++i) {
      Vec::loadu_masked(in + static_cast<std::size_t>(i) * in_stride, count)
          .store(buf0 + static_cast<std::size_t>(i) * kLanes);
    }
    Complex* res = execute_packed<Sign>(plan, buf0, buf1);
    for (IntType i = 0; i < n; ++i) {
      Vec::load(res + static_cast<std::size_t>(i) * kLanes)
          .storeu_masked(out + static_cast<std::size_t>(i) * out_stride, count);
    }
  }

  // R2C of even length n: the n/2-point complex FFT of the real input in buf0 (pairs of reals as
  // complex values), split into the n/2 + 1 outputs in out.
  static void execute_r2c(const SimdRealFftPlanData<T>& plan, Complex* buf0, Complex* buf1,
                          Complex* out) noexcept {
    r2c_split(plan, execute_packed<-1>(plan.complex_plan(), buf0, buf1), out);
  }

  // As execute_r2c, reading the input from in with a stride of in_stride complex elements.
  static void execute_r2c_strided_in(const SimdRealFftPlanData<T>& plan, const Complex* in,
                                     std::size_t in_stride, Complex* buf0, Complex* buf1,
                                     Complex* out) noexcept {
    r2c_split(plan, execute_strided_to_packed<-1>(plan.complex_plan(), in, in_stride, buf0, buf1),
              out);
  }

  static void r2c_split(const SimdRealFftPlanData<T>& plan, const Complex* z,
                        Complex* out) noexcept {
    const IntType m = plan.half_length();
    const T* tw = plan.tw_fwd().data();
    const Vec half_v = Vec::set1(static_cast<T>(0.5));
    const Vec minus_half_i = Vec::set_alt(static_cast<T>(-0.5));

    alignas(64) Complex z0[kLanes];
    alignas(64) Complex x0[kLanes];
    alignas(64) Complex xm[kLanes];
    Vec::load(z).store(z0);
    for (int l = 0; l < kLanes; ++l) {
      x0[l] = Complex(z0[l].real() + z0[l].imag(), T{0});
      xm[l] = Complex(z0[l].real() - z0[l].imag(), T{0});
    }
    Vec::load(x0).store(out);
    Vec::load(xm).store(out + static_cast<std::size_t>(m) * kLanes);

    const int k_max = static_cast<int>((m - 1) / 2);
    for (int k = 1; k <= k_max; ++k) {
      const int mk = static_cast<int>(m) - k;
      const Vec zk = Vec::load(z + static_cast<std::size_t>(k) * kLanes);
      const Vec zmk_c = Vec::load(z + static_cast<std::size_t>(mk) * kLanes).conj();
      const Vec e = (zk + zmk_c) * half_v;
      const Vec o = (zk - zmk_c).swap_ri() * minus_half_i;
      const Vec wo = Vec::cmul_tw(o, tw + static_cast<std::size_t>(k) * kTwiddleStride<T>);
      (e + wo).store(out + static_cast<std::size_t>(k) * kLanes);
      (e - wo).conj().store(out + static_cast<std::size_t>(mk) * kLanes);
    }
    if (m % 2 == 0) {
      const int k = static_cast<int>(m / 2);
      Vec::load(z + static_cast<std::size_t>(k) * kLanes)
          .conj()
          .store(out + static_cast<std::size_t>(k) * kLanes);
    }
  }

  // C2R of even length n: the n/2 + 1 inputs in in_buf merged into an n/2-point complex FFT, whose
  // output (pairs of reals as complex values) is returned in buf0 or buf1.
  static Complex* execute_c2r(const SimdRealFftPlanData<T>& plan, const Complex* in_buf,
                              Complex* buf0, Complex* buf1) noexcept {
    c2r_merge(plan, in_buf, buf0);
    return execute_packed<+1>(plan.complex_plan(), buf0, buf1);
  }

  // As execute_c2r, writing the output to out with a stride of out_stride complex elements.
  template <bool StreamOut>
  static void execute_c2r_strided_out(const SimdRealFftPlanData<T>& plan, const Complex* in_buf,
                                      Complex* buf0, Complex* buf1, Complex* out,
                                      std::size_t out_stride) noexcept {
    c2r_merge(plan, in_buf, buf0);
    execute_packed_to_strided<+1, StreamOut>(plan.complex_plan(), buf0, buf1, out, out_stride);
  }

  static void c2r_merge(const SimdRealFftPlanData<T>& plan, const Complex* in_buf,
                        Complex* buf0) noexcept {
    const IntType m = plan.half_length();
    const T* tw = plan.tw_bwd().data();

    alignas(64) Complex x0[kLanes];
    alignas(64) Complex xm[kLanes];
    alignas(64) Complex z0[kLanes];
    Vec::load(in_buf).store(x0);
    Vec::load(in_buf + static_cast<std::size_t>(m) * kLanes).store(xm);
    for (int l = 0; l < kLanes; ++l) {
      z0[l] = Complex(x0[l].real() + xm[l].real(), x0[l].real() - xm[l].real());
    }
    Vec::load(z0).store(buf0);

    const Vec plus_i = Vec::set_alt(T{1});
    const int k_max = static_cast<int>((m - 1) / 2);
    for (int k = 1; k <= k_max; ++k) {
      const int mk = static_cast<int>(m) - k;
      const Vec xk = Vec::load(in_buf + static_cast<std::size_t>(k) * kLanes);
      const Vec xmk_c = Vec::load(in_buf + static_cast<std::size_t>(mk) * kLanes).conj();
      const Vec e2 = xk + xmk_c;
      const Vec o2 = Vec::cmul_tw(xk - xmk_c, tw + static_cast<std::size_t>(k) * kTwiddleStride<T>);
      const Vec io2 = o2.swap_ri() * plus_i;
      (e2 + io2).store(buf0 + static_cast<std::size_t>(k) * kLanes);
      (e2 - io2).conj().store(buf0 + static_cast<std::size_t>(mk) * kLanes);
    }
    if (m % 2 == 0) {
      const int k = static_cast<int>(m / 2);
      const Vec xh = Vec::load(in_buf + static_cast<std::size_t>(k) * kLanes).conj();
      (xh + xh).store(buf0 + static_cast<std::size_t>(k) * kLanes);
    }
  }
};

}  // namespace HWY_NAMESPACE
}  // namespace spfft::detail

HWY_AFTER_NAMESPACE();
