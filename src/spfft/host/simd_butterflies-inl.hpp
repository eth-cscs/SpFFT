// SPDX-License-Identifier: BSD-3-Clause

// Included once per Highway target by simd_fft_impl-inl.hpp.
HWY_BEFORE_NAMESPACE();

namespace spfft::detail {
namespace HWY_NAMESPACE {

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

}  // namespace HWY_NAMESPACE
}  // namespace spfft::detail

HWY_AFTER_NAMESPACE();
