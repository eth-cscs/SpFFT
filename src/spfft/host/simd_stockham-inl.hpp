// SPDX-License-Identifier: BSD-3-Clause

// Included once per Highway target by simd_fft_impl-inl.hpp.
HWY_BEFORE_NAMESPACE();

namespace spfft::detail {
namespace HWY_NAMESPACE {

// Stockham 1D FFT execution engine instantiated for the current Highway target.
template <SupportedFloat T>
struct Stockham {
  using Vec = ComplexVec<T>;
  using Complex = std::complex<T>;
  static constexpr int kLanes = Vec::kLanes;

  template <int R, int Sign, bool First>
  HWY_INLINE static void point_packed(const Complex* HWY_RESTRICT in, Complex* HWY_RESTRICT out,
                                      std::size_t ms, std::size_t s, std::size_t in_idx,
                                      std::size_t out_idx, int k,
                                      const T* HWY_RESTRICT tw) noexcept {
    Vec x[R];
    for (int p = 0; p < R; ++p) {
      x[p] = Vec::load(in + (in_idx + static_cast<std::size_t>(p) * ms) * kLanes);
    }
    if constexpr (!First) {
      const T* tk =
          tw + static_cast<std::size_t>(k) * static_cast<std::size_t>(R - 1) * kTwiddleStride<T>;
      for (int p = 1; p < R; ++p) {
        x[p] = Vec::cmul_tw(x[p], tk + static_cast<std::size_t>(p - 1) * kTwiddleStride<T>);
      }
    }
    simd_bfly::apply<Vec, R, Sign>(x);
    for (int q = 0; q < R; ++q) {
      x[q].store(out + (out_idx + static_cast<std::size_t>(q) * s) * kLanes);
    }
  }

  template <int R, int Sign, bool First, bool StreamOut>
  HWY_INLINE static void point_strided(const Complex* HWY_RESTRICT in, std::size_t in_stride,
                                       Complex* HWY_RESTRICT out, std::size_t out_stride,
                                       std::size_t ms, std::size_t s, std::size_t in_idx,
                                       std::size_t out_idx, int k,
                                       const T* HWY_RESTRICT tw) noexcept {
    Vec x[R];
    for (int p = 0; p < R; ++p) {
      x[p] = Vec::loadu(in + (in_idx + static_cast<std::size_t>(p) * ms) * in_stride);
    }
    if constexpr (!First) {
      const T* tk =
          tw + static_cast<std::size_t>(k) * static_cast<std::size_t>(R - 1) * kTwiddleStride<T>;
      for (int p = 1; p < R; ++p) {
        x[p] = Vec::cmul_tw(x[p], tk + static_cast<std::size_t>(p - 1) * kTwiddleStride<T>);
      }
    }
    simd_bfly::apply<Vec, R, Sign>(x);
    for (int q = 0; q < R; ++q) {
      Complex* dst = out + (out_idx + static_cast<std::size_t>(q) * s) * out_stride;
      if constexpr (StreamOut) {
        x[q].stream(dst);
      } else {
        x[q].storeu(dst);
      }
    }
  }

  template <int R, int Sign, bool First>
  HWY_NOINLINE static void stage_packed_impl(const Complex* HWY_RESTRICT in,
                                             Complex* HWY_RESTRICT out, int s, int m,
                                             const T* HWY_RESTRICT tw) noexcept {
    const std::size_t su = static_cast<std::size_t>(s);
    const std::size_t ms = static_cast<std::size_t>(m) * su;
    if constexpr (First) {
      for (int j = 0; j < m; ++j) {
        point_packed<R, Sign, true>(in, out, ms, 1, static_cast<std::size_t>(j),
                                    static_cast<std::size_t>(j) * R, 0, nullptr);
      }
    } else {
      if constexpr (R <= 10 || R == 16) {
        if (m == 1) {
          for (int k = 0; k < s; ++k) {
            point_packed<R, Sign, false>(in, out, ms, su, static_cast<std::size_t>(k),
                                         static_cast<std::size_t>(k), k, tw);
          }
          return;
        }
      }
      for (int j = 0; j < m; ++j) {
        const std::size_t in0 = static_cast<std::size_t>(j) * su;
        const std::size_t out0 = static_cast<std::size_t>(j) * R * su;
        for (int k = 0; k < s; ++k) {
          point_packed<R, Sign, false>(in, out, ms, su, in0 + static_cast<std::size_t>(k),
                                       out0 + static_cast<std::size_t>(k), k, tw);
        }
      }
    }
  }

  template <int R, int Sign>
  HWY_NOINLINE static void single_stage_strided_inplace_impl(Complex* data,
                                                             std::size_t stride) noexcept {
    Vec x[R];
    for (int p = 0; p < R; ++p) {
      x[p] = Vec::loadu(data + static_cast<std::size_t>(p) * stride);
    }
    simd_bfly::apply<Vec, R, Sign>(x);
    for (int q = 0; q < R; ++q) {
      x[q].storeu(data + static_cast<std::size_t>(q) * stride);
    }
  }

  template <int R, int Sign, bool First, bool StreamOut, bool PrefetchIn>
  HWY_NOINLINE static void stage_strided_impl(const Complex* HWY_RESTRICT in, std::size_t in_stride,
                                              Complex* HWY_RESTRICT out, std::size_t out_stride,
                                              int s, int m, const T* HWY_RESTRICT tw) noexcept {
    const std::size_t su = static_cast<std::size_t>(s);
    const std::size_t ms = static_cast<std::size_t>(m) * su;
    constexpr int kPrefetchAhead = 8;

    if constexpr (First) {
      if constexpr (PrefetchIn) {
        const int init_pf = std::min(m, kPrefetchAhead);
        for (int j = 0; j < init_pf; ++j) {
          for (int p = 0; p < R; ++p) {
            prefetch_l2(in + (static_cast<std::size_t>(j) + static_cast<std::size_t>(p) * ms) *
                                 in_stride);
          }
        }
      }
      for (int j = 0; j < m; ++j) {
        if constexpr (PrefetchIn) {
          if (j + kPrefetchAhead < m) {
            const std::size_t pf = static_cast<std::size_t>(j + kPrefetchAhead);
            for (int p = 0; p < R; ++p) {
              prefetch_l2(in + (pf + static_cast<std::size_t>(p) * ms) * in_stride);
            }
          }
        }
        point_strided<R, Sign, true, StreamOut>(in, in_stride, out, out_stride, ms, 1,
                                                static_cast<std::size_t>(j),
                                                static_cast<std::size_t>(j) * R, 0, nullptr);
      }
    } else {
      if constexpr (R <= 10 || R == 16) {
        if (m == 1) {
          for (int k = 0; k < s; ++k) {
            point_strided<R, Sign, false, StreamOut>(in, in_stride, out, out_stride, ms, su,
                                                     static_cast<std::size_t>(k),
                                                     static_cast<std::size_t>(k), k, tw);
          }
          return;
        }
      }
      for (int j = 0; j < m; ++j) {
        const std::size_t in0 = static_cast<std::size_t>(j) * su;
        const std::size_t out0 = static_cast<std::size_t>(j) * R * su;
        for (int k = 0; k < s; ++k) {
          point_strided<R, Sign, false, StreamOut>(in, in_stride, out, out_stride, ms, su,
                                                   in0 + static_cast<std::size_t>(k),
                                                   out0 + static_cast<std::size_t>(k), k, tw);
        }
      }
    }
  }

  template <int Sign, bool First>
  static void run_stage_packed(const SimdFftStage<T>& st, const Complex* in,
                               Complex* out) noexcept {
    const T* tw = First ? nullptr : (Sign > 0 ? st.tw_bwd.data() : st.tw_fwd.data());
    switch (st.radix) {
      case 2:
        stage_packed_impl<2, Sign, First>(in, out, st.s, st.m, tw);
        break;
      case 3:
        stage_packed_impl<3, Sign, First>(in, out, st.s, st.m, tw);
        break;
      case 4:
        stage_packed_impl<4, Sign, First>(in, out, st.s, st.m, tw);
        break;
      case 5:
        stage_packed_impl<5, Sign, First>(in, out, st.s, st.m, tw);
        break;
      case 6:
        stage_packed_impl<6, Sign, First>(in, out, st.s, st.m, tw);
        break;
      case 7:
        stage_packed_impl<7, Sign, First>(in, out, st.s, st.m, tw);
        break;
      case 8:
        stage_packed_impl<8, Sign, First>(in, out, st.s, st.m, tw);
        break;
      case 9:
        stage_packed_impl<9, Sign, First>(in, out, st.s, st.m, tw);
        break;
      case 10:
        stage_packed_impl<10, Sign, First>(in, out, st.s, st.m, tw);
        break;
      case 11:
        stage_packed_impl<11, Sign, First>(in, out, st.s, st.m, tw);
        break;
      case 13:
        stage_packed_impl<13, Sign, First>(in, out, st.s, st.m, tw);
        break;
      case 16:
        stage_packed_impl<16, Sign, First>(in, out, st.s, st.m, tw);
        break;
      case 17:
        stage_packed_impl<17, Sign, First>(in, out, st.s, st.m, tw);
        break;
      case 19:
        stage_packed_impl<19, Sign, First>(in, out, st.s, st.m, tw);
        break;
    }
  }

  template <int Sign>
  static void run_single_stage_strided_inplace(const SimdFftStage<T>& st, Complex* data,
                                               std::size_t stride) noexcept {
    switch (st.radix) {
      case 2:
        single_stage_strided_inplace_impl<2, Sign>(data, stride);
        break;
      case 3:
        single_stage_strided_inplace_impl<3, Sign>(data, stride);
        break;
      case 4:
        single_stage_strided_inplace_impl<4, Sign>(data, stride);
        break;
      case 5:
        single_stage_strided_inplace_impl<5, Sign>(data, stride);
        break;
      case 6:
        single_stage_strided_inplace_impl<6, Sign>(data, stride);
        break;
      case 7:
        single_stage_strided_inplace_impl<7, Sign>(data, stride);
        break;
      case 8:
        single_stage_strided_inplace_impl<8, Sign>(data, stride);
        break;
      case 9:
        single_stage_strided_inplace_impl<9, Sign>(data, stride);
        break;
      case 10:
        single_stage_strided_inplace_impl<10, Sign>(data, stride);
        break;
      case 11:
        single_stage_strided_inplace_impl<11, Sign>(data, stride);
        break;
      case 13:
        single_stage_strided_inplace_impl<13, Sign>(data, stride);
        break;
      case 16:
        single_stage_strided_inplace_impl<16, Sign>(data, stride);
        break;
      case 17:
        single_stage_strided_inplace_impl<17, Sign>(data, stride);
        break;
      case 19:
        single_stage_strided_inplace_impl<19, Sign>(data, stride);
        break;
    }
  }

  template <int Sign, bool First, bool StreamOut, bool PrefetchIn>
  static void run_stage_strided(const SimdFftStage<T>& st, const Complex* in, std::size_t in_stride,
                                Complex* out, std::size_t out_stride) noexcept {
    const T* tw = First ? nullptr : (Sign > 0 ? st.tw_bwd.data() : st.tw_fwd.data());
    switch (st.radix) {
      case 2:
        stage_strided_impl<2, Sign, First, StreamOut, PrefetchIn>(in, in_stride, out, out_stride,
                                                                  st.s, st.m, tw);
        break;
      case 3:
        stage_strided_impl<3, Sign, First, StreamOut, PrefetchIn>(in, in_stride, out, out_stride,
                                                                  st.s, st.m, tw);
        break;
      case 4:
        stage_strided_impl<4, Sign, First, StreamOut, PrefetchIn>(in, in_stride, out, out_stride,
                                                                  st.s, st.m, tw);
        break;
      case 5:
        stage_strided_impl<5, Sign, First, StreamOut, PrefetchIn>(in, in_stride, out, out_stride,
                                                                  st.s, st.m, tw);
        break;
      case 6:
        stage_strided_impl<6, Sign, First, StreamOut, PrefetchIn>(in, in_stride, out, out_stride,
                                                                  st.s, st.m, tw);
        break;
      case 7:
        stage_strided_impl<7, Sign, First, StreamOut, PrefetchIn>(in, in_stride, out, out_stride,
                                                                  st.s, st.m, tw);
        break;
      case 8:
        stage_strided_impl<8, Sign, First, StreamOut, PrefetchIn>(in, in_stride, out, out_stride,
                                                                  st.s, st.m, tw);
        break;
      case 9:
        stage_strided_impl<9, Sign, First, StreamOut, PrefetchIn>(in, in_stride, out, out_stride,
                                                                  st.s, st.m, tw);
        break;
      case 10:
        stage_strided_impl<10, Sign, First, StreamOut, PrefetchIn>(in, in_stride, out, out_stride,
                                                                   st.s, st.m, tw);
        break;
      case 11:
        stage_strided_impl<11, Sign, First, StreamOut, PrefetchIn>(in, in_stride, out, out_stride,
                                                                   st.s, st.m, tw);
        break;
      case 13:
        stage_strided_impl<13, Sign, First, StreamOut, PrefetchIn>(in, in_stride, out, out_stride,
                                                                   st.s, st.m, tw);
        break;
      case 16:
        stage_strided_impl<16, Sign, First, StreamOut, PrefetchIn>(in, in_stride, out, out_stride,
                                                                   st.s, st.m, tw);
        break;
      case 17:
        stage_strided_impl<17, Sign, First, StreamOut, PrefetchIn>(in, in_stride, out, out_stride,
                                                                   st.s, st.m, tw);
        break;
      case 19:
        stage_strided_impl<19, Sign, First, StreamOut, PrefetchIn>(in, in_stride, out, out_stride,
                                                                   st.s, st.m, tw);
        break;
    }
  }

  template <int Sign>
  static Complex* execute_stockham_packed(const SimdFftPlanData<T>& plan, Complex* buf0,
                                          Complex* buf1) noexcept {
    const auto stages = plan.stages();
    if (stages.empty()) return buf0;
    Complex* cur = buf0;
    Complex* nxt = buf1;
    for (std::size_t i = 0; i < stages.size(); ++i) {
      if (i == 0) {
        run_stage_packed<Sign, true>(stages[i], cur, nxt);
      } else {
        run_stage_packed<Sign, false>(stages[i], cur, nxt);
      }
      std::swap(cur, nxt);
    }
    return cur;
  }

  template <int Sign>
  static Complex* execute_stages_packed(std::span<const SimdFftStage<T>> stages, Complex* cur,
                                        Complex* nxt) noexcept {
    for (const auto& st : stages) {
      run_stage_packed<Sign, false>(st, cur, nxt);
      std::swap(cur, nxt);
    }
    return cur;
  }

  template <int Sign, bool StreamOut>
  static void execute_stages_to_strided(std::span<const SimdFftStage<T>> stages, Complex* cur,
                                        Complex* nxt, Complex* out,
                                        std::size_t out_stride) noexcept {
    const std::size_t ns = stages.size();
    for (std::size_t i = 0; i + 1 < ns; ++i) {
      run_stage_packed<Sign, false>(stages[i], cur, nxt);
      std::swap(cur, nxt);
    }
    run_stage_strided<Sign, false, StreamOut, false>(stages[ns - 1], cur, kLanes, out, out_stride);
  }
};

}  // namespace HWY_NAMESPACE
}  // namespace spfft::detail

HWY_AFTER_NAMESPACE();
