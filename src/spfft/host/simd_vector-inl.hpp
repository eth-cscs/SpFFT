// SPDX-License-Identifier: BSD-3-Clause

// Included once per Highway target by simd_fft_impl-inl.hpp.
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
#else
    static_assert(sizeof(T) == 0, "Unsupported Highway fixed vector width");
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
      const hn::Repartition<std::uint64_t, hn::Half<D> > dh64;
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
      const hn::Repartition<std::uint64_t, hn::Half<D> > dh64;
      hn::Vec<hn::Half<D> > a[8];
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

      const hn::Vec<hn::Half<D> > c[8] = {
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
#else
    static_assert(sizeof(T) == 0, "Unsupported Highway fixed vector width");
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

}  // namespace HWY_NAMESPACE
}  // namespace spfft::detail

HWY_AFTER_NAMESPACE();
