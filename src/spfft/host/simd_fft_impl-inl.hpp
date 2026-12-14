// SPDX-License-Identifier: BSD-3-Clause

// Per-target Google Highway implementation of the host SIMD FFT kernels.
// Included inside a translation unit after hwy_dispatch.hpp (re-included once per target when
// SPFFT_MULTI_ARCH is enabled; intentionally has no include guard).

HWY_BEFORE_NAMESPACE();

namespace spfft::detail {
namespace HWY_NAMESPACE {

namespace hn = ::hwy::HWY_NAMESPACE;

// Low-locality read prefetch (L2/L3 on x86/ARM) so streaming loads do not evict L1d scratch.
HWY_INLINE void prefetch_l2(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(p, 0, 1);
#else
  hwy::Prefetch(p);
#endif
}

template <SupportedFloat T>
constexpr bool target_uses_highway() noexcept {
#if (HWY_TARGET == HWY_SCALAR) || (HWY_TARGET == HWY_EMU128)
  return false;
#else
  if constexpr (std::is_same_v<T, double> && !HWY_HAVE_FLOAT64) {
    return false;
  } else {
    return (HWY_MAX_BYTES >= sizeof(std::complex<T>)) && (HWY_MAX_BYTES <= 64) &&
           ((HWY_MAX_BYTES / sizeof(std::complex<T>)) >= 1);
  }
#endif
}

template <SupportedFloat T, bool UseHighway = target_uses_highway<T>()>
struct ComplexVecImpl;

// Portable 1-lane scalar ComplexVec used on targets without fixed-width hardware SIMD
// (e.g. HWY_SCALAR, HWY_EMU128, or 32-bit ARM NEON double).
template <SupportedFloat T>
struct ComplexVecImpl<T, false> {
  using Scalar = T;
  using Complex = std::complex<T>;

  static constexpr std::size_t kScalarLanes = 2;
  static constexpr int kLanes = 1;
  static constexpr std::size_t kBytes = sizeof(Complex);

  T re;
  T im;

  ComplexVecImpl() = default;
  HWY_INLINE constexpr ComplexVecImpl(T r, T i) noexcept : re(r), im(i) {}

  HWY_INLINE static ComplexVecImpl zero() noexcept { return {T{0}, T{0}}; }
  HWY_INLINE static ComplexVecImpl set1(T x) noexcept { return {x, x}; }
  // (-x, +x): even lane = -x, odd lane = +x.
  HWY_INLINE static ComplexVecImpl set_alt(T x) noexcept { return {-x, x}; }
  HWY_INLINE static ComplexVecImpl load(const Complex* p) noexcept {
    return {p[0].real(), p[0].imag()};
  }
  HWY_INLINE static ComplexVecImpl loadu(const Complex* p) noexcept {
    return {p[0].real(), p[0].imag()};
  }
  HWY_INLINE static ComplexVecImpl loadu_scalars(const T* p) noexcept { return {p[0], p[1]}; }
  HWY_INLINE static ComplexVecImpl loadu_masked(const Complex* p, int count) noexcept {
    return count > 0 ? ComplexVecImpl{p[0].real(), p[0].imag()} : zero();
  }
  HWY_INLINE void store(Complex* p) const noexcept { p[0] = Complex(re, im); }
  HWY_INLINE void storeu(Complex* p) const noexcept { p[0] = Complex(re, im); }
  HWY_INLINE void storeu_scalars(T* p) const noexcept {
    p[0] = re;
    p[1] = im;
  }
  HWY_INLINE void storeu_masked(Complex* p, int count) const noexcept {
    if (count > 0) p[0] = Complex(re, im);
  }
  HWY_INLINE void stream(Complex* p) const noexcept { p[0] = Complex(re, im); }
  HWY_INLINE void stream_scalars(T* p) const noexcept {
    p[0] = re;
    p[1] = im;
  }

  HWY_INLINE ComplexVecImpl swap_ri() const noexcept { return {im, re}; }
  HWY_INLINE ComplexVecImpl conj() const noexcept { return {re, -im}; }

  HWY_INLINE friend ComplexVecImpl operator+(ComplexVecImpl a, ComplexVecImpl b) noexcept {
    return {a.re + b.re, a.im + b.im};
  }
  HWY_INLINE friend ComplexVecImpl operator-(ComplexVecImpl a, ComplexVecImpl b) noexcept {
    return {a.re - b.re, a.im - b.im};
  }
  HWY_INLINE friend ComplexVecImpl operator*(ComplexVecImpl a, ComplexVecImpl b) noexcept {
    return {a.re * b.re, a.im * b.im};
  }
  HWY_INLINE static ComplexVecImpl fmadd(ComplexVecImpl a, ComplexVecImpl b,
                                         ComplexVecImpl c) noexcept {
    return {std::fma(a.re, b.re, c.re), std::fma(a.im, b.im, c.im)};
  }
  HWY_INLINE static ComplexVecImpl fmsub(ComplexVecImpl a, ComplexVecImpl b,
                                         ComplexVecImpl c) noexcept {
    return {std::fma(a.re, b.re, -c.re), std::fma(a.im, b.im, -c.im)};
  }
  HWY_INLINE static ComplexVecImpl fnmadd(ComplexVecImpl a, ComplexVecImpl b,
                                          ComplexVecImpl c) noexcept {
    return {std::fma(-a.re, b.re, c.re), std::fma(-a.im, b.im, c.im)};
  }
  HWY_INLINE static ComplexVecImpl fmaddsub(ComplexVecImpl a, ComplexVecImpl b,
                                            ComplexVecImpl c) noexcept {
    return {std::fma(a.re, b.re, -c.re), std::fma(a.im, b.im, c.im)};
  }
  HWY_INLINE static ComplexVecImpl cmul(ComplexVecImpl x, T wr, T wi) noexcept {
    return fmaddsub(x, set1(wr), x.swap_ri() * set1(wi));
  }
  HWY_INLINE static ComplexVecImpl cmul_const(ComplexVecImpl x, T wr, T wi) noexcept {
    return cmul(x, wr, wi);
  }
  HWY_INLINE static ComplexVecImpl cmul_tw(ComplexVecImpl x, const T* HWY_RESTRICT w) noexcept {
    const Complex c = load_twiddle(w);
    return cmul(x, c.real(), c.imag());
  }

  HWY_INLINE static void transpose(ComplexVecImpl r[1]) noexcept { (void)r; }
  HWY_INLINE static void load_real_dup(const T* base, std::size_t row_stride,
                                       ComplexVecImpl out[1]) noexcept {
    (void)row_stride;
    out[0] = set1(base[0]);
  }
};

#if (HWY_TARGET != HWY_SCALAR) && (HWY_TARGET != HWY_EMU128)

// Vector of interleaved complex numbers: kLanes complex<T> values packed in one fixed-width
// Highway SIMD register (128-bit, 256-bit, or 512-bit).
template <SupportedFloat T>
struct ComplexVecImpl<T, true> {
  using Scalar = T;
  using Complex = std::complex<T>;
  using D = TagType<T>;
  using Raw = hn::Vec<D>;

  static constexpr std::size_t kScalarLanes = HWY_MAX_BYTES / sizeof(T);
  static constexpr int kLanes = static_cast<int>(kScalarLanes / 2);
  static constexpr std::size_t kBytes = HWY_MAX_BYTES;

  static_assert(kScalarLanes >= 2 && (kScalarLanes % 2 == 0));
  static_assert(kLanes == 1 || kLanes == 2 || kLanes == 4 || kLanes == 8);

  Raw v;

  ComplexVecImpl() = default;
  HWY_INLINE ComplexVecImpl(Raw x) noexcept : v(x) {}

  HWY_INLINE static ComplexVecImpl zero() noexcept { return hn::Zero(D{}); }
  HWY_INLINE static ComplexVecImpl set1(T x) noexcept { return hn::Set(D{}, x); }
  // (-x, +x, -x, +x, ...): even lanes = -x, odd lanes = +x.
  HWY_INLINE static ComplexVecImpl set_alt(T x) noexcept {
    const D d;
    return hn::OddEven(hn::Set(d, x), hn::Set(d, -x));
  }
  // (+0.0, -0.0, +0.0, -0.0, ...): sign bit set on odd (imaginary) lanes.
  HWY_INLINE static ComplexVecImpl set_conj_mask() noexcept {
    const D d;
    return hn::OddEven(hn::Set(d, static_cast<T>(-0.0)), hn::Zero(d));
  }
  HWY_INLINE static ComplexVecImpl load(const Complex* p) noexcept {
    return hn::Load(D{}, reinterpret_cast<const T*>(p));
  }
  HWY_INLINE static ComplexVecImpl loadu(const Complex* p) noexcept {
    return hn::LoadU(D{}, reinterpret_cast<const T*>(p));
  }
  HWY_INLINE static ComplexVecImpl loadu_scalars(const T* p) noexcept { return hn::LoadU(D{}, p); }
  HWY_INLINE static ComplexVecImpl loadu_masked(const Complex* p, int count) noexcept {
    return hn::LoadN(D{}, reinterpret_cast<const T*>(p), static_cast<std::size_t>(2 * count));
  }
  HWY_INLINE void store(Complex* p) const noexcept { hn::Store(v, D{}, reinterpret_cast<T*>(p)); }
  HWY_INLINE void storeu(Complex* p) const noexcept { hn::StoreU(v, D{}, reinterpret_cast<T*>(p)); }
  HWY_INLINE void storeu_scalars(T* p) const noexcept { hn::StoreU(v, D{}, p); }
  HWY_INLINE void storeu_masked(Complex* p, int count) const noexcept {
    hn::StoreN(v, D{}, reinterpret_cast<T*>(p), static_cast<std::size_t>(2 * count));
  }
  HWY_INLINE void stream(Complex* p) const noexcept { hn::Stream(v, D{}, reinterpret_cast<T*>(p)); }
  HWY_INLINE void stream_scalars(T* p) const noexcept { hn::Stream(v, D{}, p); }

  HWY_INLINE ComplexVecImpl swap_ri() const noexcept { return hn::Reverse2(D{}, v); }
  HWY_INLINE ComplexVecImpl conj() const noexcept { return hn::Xor(v, set_conj_mask().v); }

  HWY_INLINE friend ComplexVecImpl operator+(ComplexVecImpl a, ComplexVecImpl b) noexcept {
    return hn::Add(a.v, b.v);
  }
  HWY_INLINE friend ComplexVecImpl operator-(ComplexVecImpl a, ComplexVecImpl b) noexcept {
    return hn::Sub(a.v, b.v);
  }
  HWY_INLINE friend ComplexVecImpl operator*(ComplexVecImpl a, ComplexVecImpl b) noexcept {
    return hn::Mul(a.v, b.v);
  }
  HWY_INLINE static ComplexVecImpl fmadd(ComplexVecImpl a, ComplexVecImpl b,
                                         ComplexVecImpl c) noexcept {
    return hn::MulAdd(a.v, b.v, c.v);
  }
  HWY_INLINE static ComplexVecImpl fmsub(ComplexVecImpl a, ComplexVecImpl b,
                                         ComplexVecImpl c) noexcept {
    return hn::MulSub(a.v, b.v, c.v);
  }
  HWY_INLINE static ComplexVecImpl fnmadd(ComplexVecImpl a, ComplexVecImpl b,
                                          ComplexVecImpl c) noexcept {
    return hn::NegMulAdd(a.v, b.v, c.v);
  }
  HWY_INLINE static ComplexVecImpl fmaddsub(ComplexVecImpl a, ComplexVecImpl b,
                                            ComplexVecImpl c) noexcept {
    return hn::MulAddSub(a.v, b.v, c.v);
  }
  // x * (wr + i * wi) for run-time scalars.
  HWY_INLINE static ComplexVecImpl cmul(ComplexVecImpl x, T wr, T wi) noexcept {
    return fmaddsub(x, set1(wr), x.swap_ri() * set1(wi));
  }
  // x86 fuses the alternating subtract/add of a complex multiply into one instruction and folds
  // scalar broadcasts into loads (or, with AVX-512, into the arithmetic instruction), so cmul() is
  // the cheapest form there. Other targets (e.g. NEON) would need a negation and a blend for it.
  // The layout of the twiddle tables follows the same choice (see kSignAlternatedTwiddles).
  static constexpr bool kNativeMulAddSub = HWY_ARCH_X86;
  static_assert(kNativeMulAddSub == !kSignAlternatedTwiddles);

  // x * (wr + i * wi) for loop-invariant factors such as butterfly constants. Without a native
  // fmaddsub, the sign-alternated operand is hoisted out of loops, leaving a swap, a multiply and
  // an FMA.
  HWY_INLINE static ComplexVecImpl cmul_const(ComplexVecImpl x, T wr, T wi) noexcept {
    if constexpr (kNativeMulAddSub) {
      return cmul(x, wr, wi);
    } else {
      return fmadd(x.swap_ri(), set_alt(wi), x * set1(wr));
    }
  }
  // x * w for a twiddle factor stored by store_twiddle().
  HWY_INLINE static ComplexVecImpl cmul_tw(ComplexVecImpl x, const T* HWY_RESTRICT w) noexcept {
    if constexpr (kNativeMulAddSub) {
      return cmul(x, w[0], w[kTwiddleStride<T> - 1]);
    } else {
      return fmadd(x.swap_ri(), load_dup128(w + kTwiddleBlock<T>), x * load_dup128(w));
    }
  }
  // One 16-byte block broadcast to all blocks of the vector.
  HWY_INLINE static ComplexVecImpl load_dup128(const T* HWY_RESTRICT p) noexcept {
#if HWY_MAX_BYTES == 16
    return hn::LoadU(D{}, p);
#else
    return hn::LoadDup128(D{}, p);
#endif
  }

  // In-register kLanes x kLanes transpose of complex<T> elements.
  HWY_INLINE static void transpose(ComplexVecImpl r[kLanes]) noexcept {
    const D d;
#if HWY_MAX_BYTES == 16
    if constexpr (sizeof(T) == 8) {
      (void)d;
      (void)r;
    } else {
      // 128-bit float: 2x2 transpose of 64-bit complex<float> elements.
      const hn::Repartition<std::uint64_t, D> d64;
      const auto a = hn::BitCast(d64, r[0].v);
      const auto b = hn::BitCast(d64, r[1].v);
      r[0] = hn::BitCast(d, hn::InterleaveLower(d64, a, b));
      r[1] = hn::BitCast(d, hn::InterleaveUpper(d64, a, b));
    }
#elif HWY_MAX_BYTES == 32
    if constexpr (sizeof(T) == 8) {
      // 256-bit double: 2x2 transpose of 128-bit complex<double> blocks.
      const Raw a = r[0].v;
      const Raw b = r[1].v;
      r[0] = hn::ConcatLowerLower(d, b, a);
      r[1] = hn::ConcatUpperUpper(d, b, a);
    } else {
      // 256-bit float: 4x4 transpose of 64-bit complex<float> elements.
      const hn::Repartition<std::uint64_t, D> d64;
      const auto d0 = hn::BitCast(d64, r[0].v);
      const auto d1 = hn::BitCast(d64, r[1].v);
      const auto d2 = hn::BitCast(d64, r[2].v);
      const auto d3 = hn::BitCast(d64, r[3].v);
      const auto t0 = hn::InterleaveLower(d64, d0, d1);
      const auto t1 = hn::InterleaveUpper(d64, d0, d1);
      const auto t2 = hn::InterleaveLower(d64, d2, d3);
      const auto t3 = hn::InterleaveUpper(d64, d2, d3);
      r[0] = hn::BitCast(d, hn::ConcatLowerLower(d64, t2, t0));
      r[1] = hn::BitCast(d, hn::ConcatLowerLower(d64, t3, t1));
      r[2] = hn::BitCast(d, hn::ConcatUpperUpper(d64, t2, t0));
      r[3] = hn::BitCast(d, hn::ConcatUpperUpper(d64, t3, t1));
    }
#elif HWY_MAX_BYTES == 64
    if constexpr (sizeof(T) == 8) {
      // 512-bit double: 4x4 transpose of 128-bit complex<double> blocks.
      const Raw s0 = hn::OddEvenBlocks(hn::SwapAdjacentBlocks(r[1].v), r[0].v);
      const Raw s1 = hn::OddEvenBlocks(r[1].v, hn::SwapAdjacentBlocks(r[0].v));
      const Raw s2 = hn::OddEvenBlocks(hn::SwapAdjacentBlocks(r[3].v), r[2].v);
      const Raw s3 = hn::OddEvenBlocks(r[3].v, hn::SwapAdjacentBlocks(r[2].v));
      r[0] = hn::ConcatLowerLower(d, s2, s0);
      r[1] = hn::ConcatLowerLower(d, s3, s1);
      r[2] = hn::ConcatUpperUpper(d, s2, s0);
      r[3] = hn::ConcatUpperUpper(d, s3, s1);
    } else {
      // 512-bit float: 8x8 transpose of 64-bit complex<float> elements.
      const hn::Repartition<std::uint64_t, D> d64;
      const auto d0 = hn::BitCast(d64, r[0].v);
      const auto d1 = hn::BitCast(d64, r[1].v);
      const auto d2 = hn::BitCast(d64, r[2].v);
      const auto d3 = hn::BitCast(d64, r[3].v);
      const auto d4 = hn::BitCast(d64, r[4].v);
      const auto d5 = hn::BitCast(d64, r[5].v);
      const auto d6 = hn::BitCast(d64, r[6].v);
      const auto d7 = hn::BitCast(d64, r[7].v);
      const auto t0 = hn::InterleaveLower(d64, d0, d1);
      const auto t1 = hn::InterleaveUpper(d64, d0, d1);
      const auto t2 = hn::InterleaveLower(d64, d2, d3);
      const auto t3 = hn::InterleaveUpper(d64, d2, d3);
      const auto t4 = hn::InterleaveLower(d64, d4, d5);
      const auto t5 = hn::InterleaveUpper(d64, d4, d5);
      const auto t6 = hn::InterleaveLower(d64, d6, d7);
      const auto t7 = hn::InterleaveUpper(d64, d6, d7);
      auto xpose4 = [&](auto x0, auto x1, auto x2, auto x3, ComplexVecImpl& o0, ComplexVecImpl& o1,
                        ComplexVecImpl& o2, ComplexVecImpl& o3) noexcept {
        const auto s0 = hn::OddEvenBlocks(hn::SwapAdjacentBlocks(x1), x0);
        const auto s1 = hn::OddEvenBlocks(x1, hn::SwapAdjacentBlocks(x0));
        const auto s2 = hn::OddEvenBlocks(hn::SwapAdjacentBlocks(x3), x2);
        const auto s3 = hn::OddEvenBlocks(x3, hn::SwapAdjacentBlocks(x2));
        o0 = hn::BitCast(d, hn::ConcatLowerLower(d64, s2, s0));
        o1 = hn::BitCast(d, hn::ConcatLowerLower(d64, s3, s1));
        o2 = hn::BitCast(d, hn::ConcatUpperUpper(d64, s2, s0));
        o3 = hn::BitCast(d, hn::ConcatUpperUpper(d64, s3, s1));
      };
      xpose4(t0, t2, t4, t6, r[0], r[2], r[4], r[6]);
      xpose4(t1, t3, t5, t7, r[1], r[3], r[5], r[7]);
    }
#endif
  }

  // Load kLanes rows of kLanes real scalars, transpose, and duplicate each scalar to (m, m) pairs.
  HWY_INLINE static void load_real_dup(const T* base, std::size_t row_stride,
                                       ComplexVecImpl out[kLanes]) noexcept {
    const D d;
#if HWY_MAX_BYTES == 16
    if constexpr (sizeof(T) == 8) {
      (void)d;
      (void)row_stride;
      out[0] = set1(base[0]);
    } else {
      const hn::Half<D> dh;
      const auto a0 = hn::LoadU(dh, base);
      const auto a1 = hn::LoadU(dh, base + row_stride);
      const auto c0 = hn::InterleaveLower(dh, a0, a1);
      const auto c1 = hn::InterleaveUpper(dh, a0, a1);
      const auto e0 = hn::ZeroExtendVector(d, c0);
      const auto e1 = hn::ZeroExtendVector(d, c1);
      out[0] = hn::InterleaveWholeLower(d, e0, e0);
      out[1] = hn::InterleaveWholeLower(d, e1, e1);
    }
#elif HWY_MAX_BYTES == 32
    if constexpr (sizeof(T) == 8) {
      const hn::Half<D> dh;
      const auto a0 = hn::LoadU(dh, base);
      const auto a1 = hn::LoadU(dh, base + row_stride);
      const auto c0 = hn::InterleaveLower(dh, a0, a1);
      const auto c1 = hn::InterleaveUpper(dh, a0, a1);
      const auto e0 = hn::ZeroExtendVector(d, c0);
      const auto e1 = hn::ZeroExtendVector(d, c1);
      out[0] = hn::InterleaveWholeLower(d, e0, e0);
      out[1] = hn::InterleaveWholeLower(d, e1, e1);
    } else {
      const hn::Half<D> dh;
      const hn::Repartition<std::uint64_t, hn::Half<D>> dh64;
      const auto a0 = hn::LoadU(dh, base);
      const auto a1 = hn::LoadU(dh, base + row_stride);
      const auto a2 = hn::LoadU(dh, base + 2 * row_stride);
      const auto a3 = hn::LoadU(dh, base + 3 * row_stride);
      const auto t0 = hn::BitCast(dh64, hn::InterleaveLower(dh, a0, a1));
      const auto t1 = hn::BitCast(dh64, hn::InterleaveUpper(dh, a0, a1));
      const auto t2 = hn::BitCast(dh64, hn::InterleaveLower(dh, a2, a3));
      const auto t3 = hn::BitCast(dh64, hn::InterleaveUpper(dh, a2, a3));
      const auto c0 = hn::BitCast(dh, hn::InterleaveLower(dh64, t0, t2));
      const auto c1 = hn::BitCast(dh, hn::InterleaveUpper(dh64, t0, t2));
      const auto c2 = hn::BitCast(dh, hn::InterleaveLower(dh64, t1, t3));
      const auto c3 = hn::BitCast(dh, hn::InterleaveUpper(dh64, t1, t3));
      const auto e0 = hn::ZeroExtendVector(d, c0);
      const auto e1 = hn::ZeroExtendVector(d, c1);
      const auto e2 = hn::ZeroExtendVector(d, c2);
      const auto e3 = hn::ZeroExtendVector(d, c3);
      out[0] = hn::InterleaveWholeLower(d, e0, e0);
      out[1] = hn::InterleaveWholeLower(d, e1, e1);
      out[2] = hn::InterleaveWholeLower(d, e2, e2);
      out[3] = hn::InterleaveWholeLower(d, e3, e3);
    }
#elif HWY_MAX_BYTES == 64
    if constexpr (sizeof(T) == 8) {
      const hn::Half<D> dh;
      const auto a0 = hn::LoadU(dh, base);
      const auto a1 = hn::LoadU(dh, base + row_stride);
      const auto a2 = hn::LoadU(dh, base + 2 * row_stride);
      const auto a3 = hn::LoadU(dh, base + 3 * row_stride);
      const auto t0 = hn::InterleaveLower(dh, a0, a1);
      const auto t1 = hn::InterleaveUpper(dh, a0, a1);
      const auto t2 = hn::InterleaveLower(dh, a2, a3);
      const auto t3 = hn::InterleaveUpper(dh, a2, a3);
      const auto c0 = hn::ConcatLowerLower(dh, t2, t0);
      const auto c1 = hn::ConcatLowerLower(dh, t3, t1);
      const auto c2 = hn::ConcatUpperUpper(dh, t2, t0);
      const auto c3 = hn::ConcatUpperUpper(dh, t3, t1);
      const auto e0 = hn::ZeroExtendVector(d, c0);
      const auto e1 = hn::ZeroExtendVector(d, c1);
      const auto e2 = hn::ZeroExtendVector(d, c2);
      const auto e3 = hn::ZeroExtendVector(d, c3);
      out[0] = hn::InterleaveWholeLower(d, e0, e0);
      out[1] = hn::InterleaveWholeLower(d, e1, e1);
      out[2] = hn::InterleaveWholeLower(d, e2, e2);
      out[3] = hn::InterleaveWholeLower(d, e3, e3);
    } else {
      const hn::Half<D> dh;
      const hn::Repartition<std::uint64_t, hn::Half<D>> dh64;
      hn::Vec<hn::Half<D>> a[8];
      for (int i = 0; i < 8; ++i) {
        a[i] = hn::LoadU(dh, base + static_cast<std::size_t>(i) * row_stride);
      }
      const auto t0 = hn::BitCast(dh64, hn::InterleaveLower(dh, a[0], a[1]));
      const auto t1 = hn::BitCast(dh64, hn::InterleaveUpper(dh, a[0], a[1]));
      const auto t2 = hn::BitCast(dh64, hn::InterleaveLower(dh, a[2], a[3]));
      const auto t3 = hn::BitCast(dh64, hn::InterleaveUpper(dh, a[2], a[3]));
      const auto t4 = hn::BitCast(dh64, hn::InterleaveLower(dh, a[4], a[5]));
      const auto t5 = hn::BitCast(dh64, hn::InterleaveUpper(dh, a[4], a[5]));
      const auto t6 = hn::BitCast(dh64, hn::InterleaveLower(dh, a[6], a[7]));
      const auto t7 = hn::BitCast(dh64, hn::InterleaveUpper(dh, a[6], a[7]));

      const auto s0 = hn::BitCast(dh, hn::InterleaveLower(dh64, t0, t2));
      const auto s1 = hn::BitCast(dh, hn::InterleaveUpper(dh64, t0, t2));
      const auto s2 = hn::BitCast(dh, hn::InterleaveLower(dh64, t1, t3));
      const auto s3 = hn::BitCast(dh, hn::InterleaveUpper(dh64, t1, t3));
      const auto s4 = hn::BitCast(dh, hn::InterleaveLower(dh64, t4, t6));
      const auto s5 = hn::BitCast(dh, hn::InterleaveUpper(dh64, t4, t6));
      const auto s6 = hn::BitCast(dh, hn::InterleaveLower(dh64, t5, t7));
      const auto s7 = hn::BitCast(dh, hn::InterleaveUpper(dh64, t5, t7));

      const hn::Vec<hn::Half<D>> c[8] = {
          hn::ConcatLowerLower(dh, s4, s0), hn::ConcatLowerLower(dh, s5, s1),
          hn::ConcatLowerLower(dh, s6, s2), hn::ConcatLowerLower(dh, s7, s3),
          hn::ConcatUpperUpper(dh, s4, s0), hn::ConcatUpperUpper(dh, s5, s1),
          hn::ConcatUpperUpper(dh, s6, s2), hn::ConcatUpperUpper(dh, s7, s3),
      };
      for (int i = 0; i < 8; ++i) {
        const auto e = hn::ZeroExtendVector(d, c[i]);
        out[i] = hn::InterleaveWholeLower(d, e, e);
      }
    }
#endif
  }
};

#endif  // (HWY_TARGET != HWY_SCALAR) && (HWY_TARGET != HWY_EMU128)

template <SupportedFloat T>
using ComplexVec = ComplexVecImpl<T>;

// Copy n complex elements with widest available streaming stores, peeling unaligned head/tail.
template <SupportedFloat T>
HWY_INLINE void stream_copy_wide(std::complex<T>* dst, const std::complex<T>* src,
                                 std::size_t n) noexcept {
  if constexpr (target_uses_highway<T>()) {
    using Vec = ComplexVec<T>;
    constexpr std::size_t kBytes = Vec::kBytes;
    constexpr std::size_t kLanes = static_cast<std::size_t>(Vec::kLanes);
    std::size_t i = 0;
    const auto addr = reinterpret_cast<std::uintptr_t>(dst);
    if ((addr % sizeof(std::complex<T>)) == 0) {
      const std::size_t mis = (addr & (kBytes - 1)) / sizeof(std::complex<T>);
      if (mis != 0) {
        const std::size_t head = std::min(n, kLanes - mis);
        for (; i < head; ++i) dst[i] = src[i];
      }
      for (; i + kLanes <= n; i += kLanes) {
        Vec::loadu(src + i).stream(dst + i);
      }
    }
    for (; i < n; ++i) dst[i] = src[i];
  } else {
    std::copy_n(src, n, dst);
  }
}

// Store a single row of n scalar elements with widest streaming stores, peeling unaligned edges.
template <SupportedFloat T>
HWY_INLINE void stream_copy_scalars(T* dst, const T* src, std::size_t n) noexcept {
  if constexpr (target_uses_highway<T>()) {
    using Vec = ComplexVec<T>;
    constexpr std::size_t kBytes = Vec::kBytes;
    constexpr std::size_t kElems = Vec::kScalarLanes;
    std::size_t i = 0;
    const auto addr = reinterpret_cast<std::uintptr_t>(dst);
    if ((addr % sizeof(T)) == 0) {
      const std::size_t mis = (addr & (kBytes - 1)) / sizeof(T);
      if (mis != 0) {
        const std::size_t head = std::min(n, kElems - mis);
        for (; i < head; ++i) dst[i] = src[i];
      }
      for (; i + kElems <= n; i += kElems) {
        Vec::loadu_scalars(src + i).stream_scalars(dst + i);
      }
    }
    for (; i < n; ++i) dst[i] = src[i];
  } else {
    std::copy_n(src, n, dst);
  }
}

// Inline mixed-radix butterflies on ComplexVec<T>.
namespace simd_bfly {

template <typename Vec, int Sign>
HWY_INLINE void r2(Vec& a, Vec& b) noexcept {
  const Vec t = a + b;
  b = a - b;
  a = t;
}

template <typename Vec, int Sign>
HWY_INLINE void r3(Vec& x0, Vec& x1, Vec& x2) noexcept {
  using T = typename Vec::Scalar;
  const Vec c1 = Vec::set1(static_cast<T>(-0.5));
  const Vec vs1 = Vec::set_alt(static_cast<T>(Sign * 0.86602540378443864676372317075294));
  const Vec t = x1 + x2;
  const Vec d = (x1 - x2).swap_ri();
  const Vec mid = Vec::fmadd(c1, t, x0);
  x0 = x0 + t;
  x1 = Vec::fmadd(d, vs1, mid);
  x2 = Vec::fnmadd(d, vs1, mid);
}

template <typename Vec, int Sign>
HWY_INLINE void r4(Vec& x0, Vec& x1, Vec& x2, Vec& x3) noexcept {
  using T = typename Vec::Scalar;
  const Vec vi = Vec::set_alt(static_cast<T>(Sign));
  const Vec t0 = x0 + x2;
  const Vec t1 = x0 - x2;
  const Vec t2 = x1 + x3;
  const Vec t3s = (x1 - x3).swap_ri();
  x0 = t0 + t2;
  x2 = t0 - t2;
  x1 = Vec::fmadd(t3s, vi, t1);
  x3 = Vec::fnmadd(t3s, vi, t1);
}

template <typename Vec, int Sign>
HWY_INLINE void r5(Vec& x0, Vec& x1, Vec& x2, Vec& x3, Vec& x4) noexcept {
  using T = typename Vec::Scalar;
  const Vec c1 = Vec::set1(static_cast<T>(0.30901699437494742410229341718282));
  const Vec c2 = Vec::set1(static_cast<T>(-0.80901699437494742410229341718282));
  const Vec vs1 = Vec::set_alt(static_cast<T>(Sign * 0.95105651629515357211643933337938));
  const Vec vs2 = Vec::set_alt(static_cast<T>(Sign * 0.58778525229247312916870595463907));
  const Vec a1 = x1 + x4;
  const Vec b1s = (x1 - x4).swap_ri();
  const Vec a2 = x2 + x3;
  const Vec b2s = (x2 - x3).swap_ri();
  const Vec y0 = x0 + a1 + a2;
  const Vec m1 = Vec::fmadd(c2, a2, Vec::fmadd(c1, a1, x0));
  const Vec m2 = Vec::fmadd(c1, a2, Vec::fmadd(c2, a1, x0));
  const Vec n1 = Vec::fmadd(b1s, vs1, b2s * vs2);
  const Vec n2 = Vec::fmsub(b1s, vs2, b2s * vs1);
  x0 = y0;
  x1 = m1 + n1;
  x4 = m1 - n1;
  x2 = m2 + n2;
  x3 = m2 - n2;
}

template <typename Vec, int Sign>
HWY_INLINE void r6(Vec x[6]) noexcept {
  using T = typename Vec::Scalar;
  constexpr T c1 = static_cast<T>(0.5);
  constexpr T s1 = static_cast<T>(Sign * 0.86602540378443864676372317075294);
  Vec e0 = x[0], e1 = x[2], e2 = x[4];
  Vec o0 = x[1], o1 = x[3], o2 = x[5];
  r3<Vec, Sign>(e0, e1, e2);
  r3<Vec, Sign>(o0, o1, o2);
  o1 = Vec::cmul_const(o1, c1, s1);
  o2 = Vec::cmul_const(o2, -c1, s1);
  x[0] = e0 + o0;
  x[3] = e0 - o0;
  x[1] = e1 + o1;
  x[4] = e1 - o1;
  x[2] = e2 + o2;
  x[5] = e2 - o2;
}

template <typename Vec, int Sign>
HWY_INLINE void r7(Vec x[7]) noexcept {
  using T = typename Vec::Scalar;
  const Vec c1 = Vec::set1(static_cast<T>(0.62348980185873353052500488400424));
  const Vec c2 = Vec::set1(static_cast<T>(-0.22252093395631440428890256449679));
  const Vec c3 = Vec::set1(static_cast<T>(-0.90096886790241912623610231950745));
  const Vec vs1 = Vec::set_alt(static_cast<T>(Sign * 0.78183148246802980870844452667406));
  const Vec vs2 = Vec::set_alt(static_cast<T>(Sign * 0.97492791218182360701813168299393));
  const Vec vs3 = Vec::set_alt(static_cast<T>(Sign * 0.43388373911755812047576833284836));

  const Vec a1 = x[1] + x[6], b1s = (x[1] - x[6]).swap_ri();
  const Vec a2 = x[2] + x[5], b2s = (x[2] - x[5]).swap_ri();
  const Vec a3 = x[3] + x[4], b3s = (x[3] - x[4]).swap_ri();

  const Vec y0 = x[0] + a1 + a2 + a3;
  const Vec m1 = Vec::fmadd(c3, a3, Vec::fmadd(c2, a2, Vec::fmadd(c1, a1, x[0])));
  const Vec m2 = Vec::fmadd(c1, a3, Vec::fmadd(c3, a2, Vec::fmadd(c2, a1, x[0])));
  const Vec m3 = Vec::fmadd(c2, a3, Vec::fmadd(c1, a2, Vec::fmadd(c3, a1, x[0])));

  const Vec n1 = Vec::fmadd(b1s, vs1, Vec::fmadd(b2s, vs2, b3s * vs3));
  const Vec n2 = Vec::fmsub(b1s, vs2, Vec::fmadd(b2s, vs3, b3s * vs1));
  const Vec n3 = Vec::fmadd(b1s, vs3, Vec::fmsub(b3s, vs2, b2s * vs1));

  x[0] = y0;
  x[1] = m1 + n1;
  x[6] = m1 - n1;
  x[2] = m2 + n2;
  x[5] = m2 - n2;
  x[3] = m3 + n3;
  x[4] = m3 - n3;
}

template <typename Vec, int Sign>
HWY_INLINE void r8(Vec x[8]) noexcept {
  using T = typename Vec::Scalar;
  const Vec vi = Vec::set_alt(static_cast<T>(Sign));
  const Vec c8 = Vec::set1(static_cast<T>(0.70710678118654752440084436210485));
  const Vec s8 = Vec::set_alt(static_cast<T>(Sign * 0.70710678118654752440084436210485));
  Vec u0 = x[0], u1 = x[2], u2 = x[4], u3 = x[6];
  Vec v0 = x[1], v1 = x[3], v2 = x[5], v3 = x[7];
  r4<Vec, Sign>(u0, u1, u2, u3);
  r4<Vec, Sign>(v0, v1, v2, v3);
  x[0] = u0 + v0;
  x[4] = u0 - v0;
  const Vec w1 = Vec::fmadd(v1.swap_ri(), s8, v1 * c8);
  x[1] = u1 + w1;
  x[5] = u1 - w1;
  const Vec v2s = v2.swap_ri();
  x[2] = Vec::fmadd(v2s, vi, u2);
  x[6] = Vec::fnmadd(v2s, vi, u2);
  const Vec w3 = Vec::fmsub(v3.swap_ri(), s8, v3 * c8);
  x[3] = u3 + w3;
  x[7] = u3 - w3;
}

template <typename Vec, int Sign>
HWY_INLINE void r9(Vec x[9]) noexcept {
  using T = typename Vec::Scalar;
  constexpr T kC1 = static_cast<T>(0.76604444311897803520239265055542);
  constexpr T kS1 = static_cast<T>(Sign * 0.64278760968653932632264340990726);
  constexpr T kC2 = static_cast<T>(0.17364817766693034885171662676931);
  constexpr T kS2 = static_cast<T>(Sign * 0.98480775301220805936674302458952);
  constexpr T kC4 = static_cast<T>(-0.93969262078590838405410927732473);
  constexpr T kS4 = static_cast<T>(Sign * 0.34202014332566873304409961468226);
  Vec a0 = x[0], a1 = x[3], a2 = x[6];
  Vec b0 = x[1], b1 = x[4], b2 = x[7];
  Vec c0 = x[2], c1 = x[5], c2 = x[8];
  r3<Vec, Sign>(a0, a1, a2);
  r3<Vec, Sign>(b0, b1, b2);
  r3<Vec, Sign>(c0, c1, c2);
  b1 = Vec::cmul_const(b1, kC1, kS1);
  b2 = Vec::cmul_const(b2, kC2, kS2);
  c1 = Vec::cmul_const(c1, kC2, kS2);
  c2 = Vec::cmul_const(c2, kC4, kS4);
  r3<Vec, Sign>(a0, b0, c0);
  r3<Vec, Sign>(a1, b1, c1);
  r3<Vec, Sign>(a2, b2, c2);
  x[0] = a0;
  x[3] = b0;
  x[6] = c0;
  x[1] = a1;
  x[4] = b1;
  x[7] = c1;
  x[2] = a2;
  x[5] = b2;
  x[8] = c2;
}

template <typename Vec, int Sign>
HWY_INLINE void r10(Vec x[10]) noexcept {
  using T = typename Vec::Scalar;
  constexpr T c1 = static_cast<T>(0.80901699437494742410229341718282);
  constexpr T s1 = static_cast<T>(Sign * 0.58778525229247312916870595463907);
  constexpr T c2 = static_cast<T>(0.30901699437494742410229341718282);
  constexpr T s2 = static_cast<T>(Sign * 0.95105651629515357211643933337938);
  Vec e0 = x[0], e1 = x[2], e2 = x[4], e3 = x[6], e4 = x[8];
  Vec o0 = x[1], o1 = x[3], o2 = x[5], o3 = x[7], o4 = x[9];
  r5<Vec, Sign>(e0, e1, e2, e3, e4);
  r5<Vec, Sign>(o0, o1, o2, o3, o4);
  o1 = Vec::cmul_const(o1, c1, s1);
  o2 = Vec::cmul_const(o2, c2, s2);
  o3 = Vec::cmul_const(o3, -c2, s2);
  o4 = Vec::cmul_const(o4, -c1, s1);
  x[0] = e0 + o0;
  x[5] = e0 - o0;
  x[1] = e1 + o1;
  x[6] = e1 - o1;
  x[2] = e2 + o2;
  x[7] = e2 - o2;
  x[3] = e3 + o3;
  x[8] = e3 - o3;
  x[4] = e4 + o4;
  x[9] = e4 - o4;
}

template <typename Vec, int Sign>
HWY_INLINE void r16(Vec x[16]) noexcept {
  using T = typename Vec::Scalar;
  constexpr T c1 = static_cast<T>(0.92387953251128675612818318939679);
  constexpr T s1 = static_cast<T>(Sign * 0.38268343236508977172845998403040);
  constexpr T c2 = static_cast<T>(0.70710678118654752440084436210485);
  constexpr T s2 = static_cast<T>(Sign * 0.70710678118654752440084436210485);
  constexpr T c3 = static_cast<T>(0.38268343236508977172845998403040);
  constexpr T s3 = static_cast<T>(Sign * 0.92387953251128675612818318939679);
  const Vec vi = Vec::set_alt(static_cast<T>(Sign));
  Vec a0 = x[0], a1 = x[4], a2 = x[8], a3 = x[12];
  Vec b0 = x[1], b1 = x[5], b2 = x[9], b3 = x[13];
  Vec c0 = x[2], c1v = x[6], c2v = x[10], c3v = x[14];
  Vec d0 = x[3], d1 = x[7], d2 = x[11], d3 = x[15];
  r4<Vec, Sign>(a0, a1, a2, a3);
  r4<Vec, Sign>(b0, b1, b2, b3);
  r4<Vec, Sign>(c0, c1v, c2v, c3v);
  r4<Vec, Sign>(d0, d1, d2, d3);
  b1 = Vec::cmul_const(b1, c1, s1);
  b2 = Vec::cmul_const(b2, c2, s2);
  b3 = Vec::cmul_const(b3, c3, s3);
  c1v = Vec::cmul_const(c1v, c2, s2);
  c2v = c2v.swap_ri() * vi;
  c3v = Vec::cmul_const(c3v, -c2, s2);
  d1 = Vec::cmul_const(d1, c3, s3);
  d2 = Vec::cmul_const(d2, -c2, s2);
  d3 = Vec::cmul_const(d3, -c1, -s1);
  r4<Vec, Sign>(a0, b0, c0, d0);
  r4<Vec, Sign>(a1, b1, c1v, d1);
  r4<Vec, Sign>(a2, b2, c2v, d2);
  r4<Vec, Sign>(a3, b3, c3v, d3);
  x[0] = a0;
  x[4] = b0;
  x[8] = c0;
  x[12] = d0;
  x[1] = a1;
  x[5] = b1;
  x[9] = c1v;
  x[13] = d1;
  x[2] = a2;
  x[6] = b2;
  x[10] = c2v;
  x[14] = d2;
  x[3] = a3;
  x[7] = b3;
  x[11] = c3v;
  x[15] = d3;
}

template <typename Vec, int R, int Sign>
HWY_INLINE void apply(Vec x[R]) noexcept {
  if constexpr (R == 2) {
    r2<Vec, Sign>(x[0], x[1]);
  } else if constexpr (R == 3) {
    r3<Vec, Sign>(x[0], x[1], x[2]);
  } else if constexpr (R == 4) {
    r4<Vec, Sign>(x[0], x[1], x[2], x[3]);
  } else if constexpr (R == 5) {
    r5<Vec, Sign>(x[0], x[1], x[2], x[3], x[4]);
  } else if constexpr (R == 6) {
    r6<Vec, Sign>(x);
  } else if constexpr (R == 7) {
    r7<Vec, Sign>(x);
  } else if constexpr (R == 8) {
    r8<Vec, Sign>(x);
  } else if constexpr (R == 9) {
    r9<Vec, Sign>(x);
  } else if constexpr (R == 10) {
    r10<Vec, Sign>(x);
  } else if constexpr (R == 16) {
    r16<Vec, Sign>(x);
  }
}

}  // namespace simd_bfly

// Stockham 1D FFT execution engine instantiated for the current Highway target.
template <SupportedFloat T>
struct SimdFftExec {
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
    } else if (m == 1) {
      for (int k = 0; k < s; ++k) {
        point_packed<R, Sign, false>(in, out, ms, su, static_cast<std::size_t>(k),
                                     static_cast<std::size_t>(k), k, tw);
      }
    } else {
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
    } else if (m == 1) {
      for (int k = 0; k < s; ++k) {
        point_strided<R, Sign, false, StreamOut>(in, in_stride, out, out_stride, ms, su,
                                                 static_cast<std::size_t>(k),
                                                 static_cast<std::size_t>(k), k, tw);
      }
    } else {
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
      case 16:
        stage_packed_impl<16, Sign, First>(in, out, st.s, st.m, tw);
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
      case 16:
        stage_strided_impl<16, Sign, First, StreamOut, PrefetchIn>(in, in_stride, out, out_stride,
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

  // Bluestein core: buf0[0..n-1] already contains x[j] * b[j] and buf0[n..m-1] is zeroed.
  // Returns pointer to buffer containing (a * h)[0..m-1] (needs post-multiply by b[k]).
  template <int Sign>
  static Complex* execute_bluestein_core(const SimdFftPlanData<T>& plan, Complex* buf0,
                                         Complex* buf1) noexcept {
    const std::size_t m = static_cast<std::size_t>(plan.scratch_length());
    const T* spec_r = plan.spec_r().data();
    const T* spec_i = plan.spec_i().data();
    Complex* cur = execute_stockham_packed<-1>(plan, buf0, buf1);
    for (std::size_t q = 0; q < m; ++q) {
      Complex* p = cur + q * kLanes;
      const T si = (Sign > 0) ? spec_i[q] : -spec_i[q];
      Vec::cmul(Vec::load(p), spec_r[q], si).store(p);
    }
    Complex* nxt = (cur == buf0) ? buf1 : buf0;
    return execute_stockham_packed<+1>(plan, cur, nxt);
  }

  template <int Sign>
  static Complex* execute_packed(const SimdFftPlanData<T>& plan, Complex* buf0,
                                 Complex* buf1) noexcept {
    if (plan.length() <= 1) return buf0;
    if (!plan.is_bluestein()) {
      return execute_stockham_packed<Sign>(plan, buf0, buf1);
    }
    const std::size_t n = static_cast<std::size_t>(plan.length());
    const std::size_t m = static_cast<std::size_t>(plan.scratch_length());
    const T* cr = plan.chirp_r().data();
    const T* ci = plan.chirp_i().data();
    for (std::size_t j = 0; j < n; ++j) {
      Complex* p = buf0 + j * kLanes;
      const T bi = (Sign > 0) ? ci[j] : -ci[j];
      Vec::cmul(Vec::load(p), cr[j], bi).store(p);
    }
    std::fill_n(buf0 + n * kLanes, (m - n) * kLanes, Complex{});
    Complex* res = execute_bluestein_core<Sign>(plan, buf0, buf1);
    for (std::size_t k = 0; k < n; ++k) {
      Complex* p = res + k * kLanes;
      const T bi = (Sign > 0) ? ci[k] : -ci[k];
      Vec::cmul(Vec::load(p), cr[k], bi).store(p);
    }
    return res;
  }

  template <int Sign, bool StreamOut = false, bool PrefetchIn = false>
  static void execute_strided(const SimdFftPlanData<T>& plan, const Complex* in,
                              std::size_t in_stride, Complex* out, std::size_t out_stride,
                              Complex* buf0, Complex* buf1) noexcept {
    if (plan.length() <= 1) {
      const Vec v = Vec::loadu(in);
      if constexpr (StreamOut) {
        v.stream(out);
      } else {
        v.storeu(out);
      }
      return;
    }
    if (plan.is_bluestein()) {
      const std::size_t n = static_cast<std::size_t>(plan.length());
      const std::size_t m = static_cast<std::size_t>(plan.scratch_length());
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
      Complex* res = execute_bluestein_core<Sign>(plan, buf0, buf1);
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
      run_stage_strided<Sign, true, StreamOut, PrefetchIn>(stages[0], in, in_stride, out,
                                                           out_stride);
      return;
    }
    run_stage_strided<Sign, true, false, PrefetchIn>(stages[0], in, in_stride, buf0, kLanes);
    Complex* cur = buf0;
    Complex* nxt = buf1;
    for (std::size_t i = 1; i + 1 < ns; ++i) {
      run_stage_packed<Sign, false>(stages[i], cur, nxt);
      std::swap(cur, nxt);
    }
    run_stage_strided<Sign, false, StreamOut, false>(stages[ns - 1], cur, kLanes, out, out_stride);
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
      const std::size_t n = static_cast<std::size_t>(plan.length());
      const std::size_t m = static_cast<std::size_t>(plan.scratch_length());
      const T* cr = plan.chirp_r().data();
      const T* ci = plan.chirp_i().data();
      for (std::size_t j = 0; j < n; ++j) {
        Complex* p = buf0 + j * kLanes;
        const T bi = (Sign > 0) ? ci[j] : -ci[j];
        Vec::cmul(Vec::load(p), cr[j], bi).store(p);
      }
      std::fill_n(buf0 + n * kLanes, (m - n) * kLanes, Complex{});
      Complex* res = execute_bluestein_core<Sign>(plan, buf0, buf1);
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
      run_stage_strided<Sign, true, StreamOut, false>(stages[0], buf0, kLanes, out, out_stride);
      return;
    }
    Complex* cur = buf0;
    Complex* nxt = buf1;
    for (std::size_t i = 0; i + 1 < ns; ++i) {
      if (i == 0) {
        run_stage_packed<Sign, true>(stages[i], cur, nxt);
      } else {
        run_stage_packed<Sign, false>(stages[i], cur, nxt);
      }
      std::swap(cur, nxt);
    }
    run_stage_strided<Sign, false, StreamOut, false>(stages[ns - 1], cur, kLanes, out, out_stride);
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
      const std::size_t n = static_cast<std::size_t>(plan.length());
      const std::size_t m = static_cast<std::size_t>(plan.scratch_length());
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
      Complex* res = execute_bluestein_core<Sign>(plan, buf0, buf1);
      for (std::size_t k = 0; k < n; ++k) {
        Complex* p = res + k * kLanes;
        const T bi = (Sign > 0) ? ci[k] : -ci[k];
        Vec::cmul(Vec::load(p), cr[k], bi).store(p);
      }
      return res;
    }
    const auto stages = plan.stages();
    run_stage_strided<Sign, true, false, PrefetchIn>(stages[0], in, in_stride, buf0, kLanes);
    Complex* cur = buf0;
    Complex* nxt = buf1;
    for (std::size_t i = 1; i < stages.size(); ++i) {
      run_stage_packed<Sign, false>(stages[i], cur, nxt);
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
    for (IntType l = 0; l < rows; ++l) {
      Space* dst = plane_out + static_cast<std::size_t>(y + l) * row_s;
      for (IntType j = 0; j < row_c; ++j) {
        store_scalar_elem(dst, j, src[static_cast<std::size_t>(j) * kV + l]);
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

// Per-target exported kernel templates.
template <SupportedFloat T>
IntType complex_lanes_kernel() noexcept {
  return ComplexVec<T>::kLanes;
}

inline bool allow_radix16_kernel() noexcept {
#if defined(HWY_REGISTERS)
  return HWY_REGISTERS >= 32;
#elif HWY_CAP_GE512 || HWY_ARCH_ARM_A64 || HWY_ARCH_PPC || HWY_ARCH_S390X
  return true;
#else
  return false;
#endif
}

template <SupportedFloat T>
void pack_segments_stream_kernel(std::complex<T>* row, const std::complex<T>* work,
                                 std::span<const PlaneSegment> pack_segments) noexcept {
  for (const auto& seg : pack_segments) {
    stream_copy_wide(row + seg.stick, work + seg.pos, static_cast<std::size_t>(seg.len));
  }
}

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
        Exec::template execute_strided<Sign, false, true>(plan, work + x, ld_work, work + x,
                                                          ld_work, buf0, buf1);
      }
    } else {
      for (; x + kV <= x_end; x += kV) {
        Exec::template execute_strided<Sign, false, false>(plan, work + x, ld_work, work + x,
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

  for (IntType y = 0; y < dim_y; y += kV) {
    const IntType rows = std::min(kV, dim_y - y);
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
    for (IntType y = 0; y < dim_y; y += kV) {
      const IntType rows = std::min(kV, dim_y - y);
      load_work_strip_to_packed(work, ld_work, dim_x_freq, x_runs, x_gaps, y, rows, buf2);
      Complex* res = Exec::execute_c2r(plan, buf2, buf0, buf1);
      Complex* staging = (res == buf0) ? buf1 : buf0;
      store_packed_to_space_strip<T, true>(res, plane_out, dim_x, y, rows, stream_dense, staging);
    }
    return;
  }

  // Odd dim_x (including dim_x == 1): full complex IDFT with Hermitian completion.
  const std::size_t row_s = static_cast<std::size_t>(dim_x);
  for (IntType y = 0; y < dim_y; y += kV) {
    const IntType rows = std::min(kV, dim_y - y);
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

  for (IntType y = 0; y < dim_y; y += kV) {
    const IntType rows = std::min(kV, dim_y - y);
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
    for (IntType y = 0; y < dim_y; y += kV) {
      const IntType rows = std::min(kV, dim_y - y);
      load_space_strip_to_packed<T, true>(plane_in, dim_x, y, rows, buf0);
      Exec::execute_r2c(plan, buf0, buf1, buf2);
      store_packed_to_work_strip(buf2, work, ld_work, x_runs, y, rows);
    }
    return;
  }

  // Odd dim_x (including dim_x == 1): pack real inputs into full complex DFT.
  const std::size_t row_s = static_cast<std::size_t>(dim_x);
  for (IntType y = 0; y < dim_y; y += kV) {
    const IntType rows = std::min(kV, dim_y - y);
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

  for (IntType y = 0; y < dim_y; y += kV) {
    const IntType rows = std::min(kV, dim_y - y);
    load_work_strip_to_packed(work, ld_work, dim_x, x_runs, x_gaps, y, rows, buf0);
    Complex* cur = Exec::template execute_packed<+1>(plan, buf0, buf1);
    if (rows == kV) {
      IntType x = 0;
      for (; x + kV <= dim_x; x += kV) {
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
    for (IntType y = 0; y < dim_y; y += kV) {
      const IntType rows = std::min(kV, dim_y - y);
      load_work_strip_to_packed(work, ld_work, dim_x_freq, x_runs, x_gaps, y, rows, buf2);
      Complex* cur = Exec::execute_c2r(plan, buf2, buf0, buf1);
      if (rows == kV) {
        IntType j = 0;
        for (; j + kV <= half_x; j += kV) {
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
  for (IntType y = 0; y < dim_y; y += kV) {
    const IntType rows = std::min(kV, dim_y - y);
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

template <SupportedFloat T>
void z_backward_block_kernel(const SimdFftPlanData<T>& plan, const SimdZContext<T>& ctx,
                             IntType k0_blk, IntType blk_len, const std::complex<T>* batch_in,
                             std::complex<T>* sticks_t, bool apply_scaling,
                             std::complex<T>* simd_slice, std::size_t simd_buf_stride) noexcept {
  using Vec = ComplexVec<T>;
  using Exec = SimdFftExec<T>;
  using Complex = std::complex<T>;
  constexpr IntType kV = Vec::kLanes;
  const std::size_t ld = ctx.ld_sticks;
  const IntType dim_z = plan.length();
  const std::size_t dz = static_cast<std::size_t>(dim_z);
  Complex* buf0 = simd_slice;
  Complex* buf1 = simd_slice + simd_buf_stride;
  const T scale = ctx.scale;

  for (IntType off = 0; off < blk_len; off += kV) {
    const IntType k0 = k0_blk + off;
    const IntType cnt = std::min(kV, blk_len - off);
    if (ctx.use_stick_runs) {
      for (IntType l = 0; l < cnt; ++l) {
        const IntType k = k0 + l;
        const IntType r_begin = ctx.stick_run_offset[static_cast<std::size_t>(k)];
        const IntType r_end = ctx.stick_run_offset[static_cast<std::size_t>(k) + 1];
        for (IntType r = r_begin; r < r_end; ++r) {
          prefetch_l2(batch_in + ctx.stick_runs[static_cast<std::size_t>(r)].val_start);
        }
      }
    }
    std::fill_n(buf0, dz * kV, Complex{});

    if (ctx.use_stick_runs) {
      for (IntType l = 0; l < cnt; ++l) {
        const IntType k = k0 + l;
        const IntType r_begin = ctx.stick_run_offset[static_cast<std::size_t>(k)];
        const IntType r_end = ctx.stick_run_offset[static_cast<std::size_t>(k) + 1];
        for (IntType r = r_begin; r < r_end; ++r) {
          const auto& run = ctx.stick_runs[static_cast<std::size_t>(r)];
          const Complex* src = batch_in + run.val_start;
          Complex* dst = buf0 + static_cast<std::size_t>(run.z_start) * kV + l;
          if (apply_scaling) {
            for (IntType i = 0; i < run.len; ++i) {
              dst[static_cast<std::size_t>(i) * kV] = scale * src[i];
            }
          } else {
            for (IntType i = 0; i < run.len; ++i) {
              dst[static_cast<std::size_t>(i) * kV] = src[i];
            }
          }
        }
      }
    } else {
      for (IntType l = 0; l < cnt; ++l) {
        const IntType k = k0 + l;
        const IntType e_begin = ctx.entry_offset[static_cast<std::size_t>(k)];
        const IntType e_end = ctx.entry_offset[static_cast<std::size_t>(k) + 1];
        if (apply_scaling) {
          for (IntType e = e_begin; e < e_end; ++e) {
            buf0[static_cast<std::size_t>(ctx.entry_z[static_cast<std::size_t>(e)]) * kV + l] =
                scale * batch_in[ctx.entry_value[static_cast<std::size_t>(e)]];
          }
        } else {
          for (IntType e = e_begin; e < e_end; ++e) {
            buf0[static_cast<std::size_t>(ctx.entry_z[static_cast<std::size_t>(e)]) * kV + l] =
                batch_in[ctx.entry_value[static_cast<std::size_t>(e)]];
          }
        }
      }
    }

    if (!ctx.stick_conj_copies.empty()) {
      auto it = std::lower_bound(ctx.stick_conj_copies.begin(), ctx.stick_conj_copies.end(), k0,
                                 [](const StickConjCopy& c, IntType k) { return c.k < k; });
      for (; it != ctx.stick_conj_copies.end() && it->k < k0 + cnt; ++it) {
        const IntType l = it->k - k0;
        buf0[static_cast<std::size_t>(it->dst) * kV + l] =
            std::conj(buf0[static_cast<std::size_t>(it->src) * kV + l]);
      }
    }

    if (cnt == kV || !ctx.is_distributed_exchange) {
      if (ctx.stream_sticks) {
        Exec::template execute_packed_to_strided<+1, true>(plan, buf0, buf1, sticks_t + k0, ld);
      } else {
        Exec::template execute_packed_to_strided<+1, false>(plan, buf0, buf1, sticks_t + k0, ld);
      }
    } else {
      Complex* res = Exec::template execute_packed<+1>(plan, buf0, buf1);
      for (IntType z = 0; z < dim_z; ++z) {
        Vec::load(res + static_cast<std::size_t>(z) * kV)
            .storeu_masked(sticks_t + static_cast<std::size_t>(z) * ld + k0, static_cast<int>(cnt));
      }
    }
  }
}

template <SupportedFloat T>
void z_forward_block_kernel(const SimdFftPlanData<T>& plan, const SimdZContext<T>& ctx,
                            IntType k0_blk, IntType blk_len, const std::complex<T>* sticks_t,
                            std::complex<T>* batch_out, bool apply_scaling,
                            std::complex<T>* simd_slice, std::size_t simd_buf_stride) noexcept {
  using Vec = ComplexVec<T>;
  using Exec = SimdFftExec<T>;
  using Complex = std::complex<T>;
  constexpr IntType kV = Vec::kLanes;
  const std::size_t ld = ctx.ld_sticks;
  const IntType dim_z = plan.length();
  Complex* buf0 = simd_slice;
  Complex* buf1 = simd_slice + simd_buf_stride;
  Complex* tmp = simd_slice + 2 * simd_buf_stride;
  const T scale = ctx.scale;

  for (IntType off = 0; off < blk_len; off += kV) {
    const IntType k0 = k0_blk + off;
    const IntType cnt = std::min(kV, blk_len - off);
    Complex* res = nullptr;
    if (cnt == kV || !ctx.is_distributed_exchange) {
      if (ctx.stream_sticks) {
        res =
            Exec::template execute_strided_to_packed<-1, true>(plan, sticks_t + k0, ld, buf0, buf1);
      } else {
        res = Exec::template execute_strided_to_packed<-1, false>(plan, sticks_t + k0, ld, buf0,
                                                                  buf1);
      }
    } else {
      for (IntType z = 0; z < dim_z; ++z) {
        Vec::loadu_masked(sticks_t + static_cast<std::size_t>(z) * ld + k0, static_cast<int>(cnt))
            .store(buf0 + static_cast<std::size_t>(z) * kV);
      }
      res = Exec::template execute_packed<-1>(plan, buf0, buf1);
    }

    if (ctx.use_stick_runs) {
      for (IntType l = 0; l < cnt; ++l) {
        const IntType k = k0 + l;
        const IntType r_begin = ctx.stick_run_offset[static_cast<std::size_t>(k)];
        const IntType r_end = ctx.stick_run_offset[static_cast<std::size_t>(k) + 1];
        for (IntType r = r_begin; r < r_end; ++r) {
          const auto& run = ctx.stick_runs[static_cast<std::size_t>(r)];
          const Complex* src = res + static_cast<std::size_t>(run.z_start) * kV + l;
          Complex* dst = batch_out + run.val_start;
          if (ctx.stream_sparse_out && run.len >= kV * 2) {
            if (apply_scaling) {
              for (IntType i = 0; i < run.len; ++i) {
                tmp[i] = scale * src[static_cast<std::size_t>(i) * kV];
              }
            } else {
              for (IntType i = 0; i < run.len; ++i) {
                tmp[i] = src[static_cast<std::size_t>(i) * kV];
              }
            }
            stream_copy_wide(dst, tmp, static_cast<std::size_t>(run.len));
          } else if (apply_scaling) {
            for (IntType i = 0; i < run.len; ++i) {
              dst[i] = scale * src[static_cast<std::size_t>(i) * kV];
            }
          } else {
            for (IntType i = 0; i < run.len; ++i) {
              dst[i] = src[static_cast<std::size_t>(i) * kV];
            }
          }
        }
      }
    } else {
      for (IntType l = 0; l < cnt; ++l) {
        const IntType k = k0 + l;
        const IntType e_begin = ctx.entry_offset[static_cast<std::size_t>(k)];
        const IntType e_end = ctx.entry_offset[static_cast<std::size_t>(k) + 1];
        if (apply_scaling) {
          for (IntType e = e_begin; e < e_end; ++e) {
            batch_out[ctx.entry_value[static_cast<std::size_t>(e)]] =
                scale *
                res[static_cast<std::size_t>(ctx.entry_z[static_cast<std::size_t>(e)]) * kV + l];
          }
        } else {
          for (IntType e = e_begin; e < e_end; ++e) {
            batch_out[ctx.entry_value[static_cast<std::size_t>(e)]] =
                res[static_cast<std::size_t>(ctx.entry_z[static_cast<std::size_t>(e)]) * kV + l];
          }
        }
      }
    }
  }
}

}  // namespace HWY_NAMESPACE
}  // namespace spfft::detail

HWY_AFTER_NAMESPACE();
