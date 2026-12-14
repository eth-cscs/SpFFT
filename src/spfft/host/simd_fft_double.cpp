// SPDX-License-Identifier: BSD-3-Clause

#include "spfft/host/simd_fft.hpp"

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "spfft/host/simd_fft_double.cpp"
#include "spfft/host/hwy_dispatch.hpp"

#include "spfft/host/simd_fft_impl-inl.hpp"

HWY_BEFORE_NAMESPACE();

namespace spfft::detail {
namespace HWY_NAMESPACE {

static IntType complex_lanes_f64() { return complex_lanes_kernel<double>(); }

static bool allow_radix16_fn() { return allow_radix16_kernel(); }

static void pack_segments_stream_f64(std::complex<double>* row, const std::complex<double>* work,
                                     std::span<const PlaneSegment> pack_segments) {
  pack_segments_stream_kernel<double>(row, work, pack_segments);
}

static void store_block_stream_f64(const std::complex<double>* blk, IntType dim_z, IntType len,
                                   std::complex<double>* st, std::size_t ld) {
  store_block_stream_kernel<double>(blk, dim_z, len, st, ld);
}

static void fft_y_f64(const SimdFftPlanData<double>& plan, int sign, std::complex<double>* work,
                      std::size_t ld_work, std::span<const std::pair<IntType, IntType>> x_runs,
                      bool prefetch_work, std::complex<double>* simd_slice,
                      std::size_t simd_buf_stride) {
  fft_y_kernel<double>(plan, sign, work, ld_work, x_runs, prefetch_work, simd_slice,
                       simd_buf_stride);
}

static void x_backward_c2c_f64(const SimdFftPlanData<double>& plan, IntType dim_y,
                               const std::complex<double>* work, std::size_t ld_work,
                               std::span<const std::pair<IntType, IntType>> x_runs,
                               std::span<const std::pair<IntType, IntType>> x_gaps,
                               std::complex<double>* plane_out, bool stream_dense,
                               std::complex<double>* simd_slice, std::size_t simd_buf_stride) {
  x_backward_c2c_kernel<double>(plan, dim_y, work, ld_work, x_runs, x_gaps, plane_out, stream_dense,
                                simd_slice, simd_buf_stride);
}

static void x_backward_r2c_f64(const SimdRealFftPlanData<double>& plan, IntType dim_y,
                               const std::complex<double>* work, std::size_t ld_work,
                               std::span<const std::pair<IntType, IntType>> x_runs,
                               std::span<const std::pair<IntType, IntType>> x_gaps,
                               double* plane_out, bool stream_dense,
                               std::complex<double>* simd_slice, std::size_t simd_buf_stride) {
  x_backward_r2c_kernel<double>(plan, dim_y, work, ld_work, x_runs, x_gaps, plane_out, stream_dense,
                                simd_slice, simd_buf_stride);
}

static void x_forward_c2c_f64(const SimdFftPlanData<double>& plan, IntType dim_y,
                              const std::complex<double>* plane_in, std::complex<double>* work,
                              std::size_t ld_work,
                              std::span<const std::pair<IntType, IntType>> x_runs,
                              std::complex<double>* simd_slice, std::size_t simd_buf_stride) {
  x_forward_c2c_kernel<double>(plan, dim_y, plane_in, work, ld_work, x_runs, simd_slice,
                               simd_buf_stride);
}

static void x_forward_r2c_f64(const SimdRealFftPlanData<double>& plan, IntType dim_y,
                              const double* plane_in, std::complex<double>* work,
                              std::size_t ld_work,
                              std::span<const std::pair<IntType, IntType>> x_runs,
                              std::complex<double>* simd_slice, std::size_t simd_buf_stride) {
  x_forward_r2c_kernel<double>(plan, dim_y, plane_in, work, ld_work, x_runs, simd_slice,
                               simd_buf_stride);
}

static void x_bmf_c2c_f64(const SimdFftPlanData<double>& plan, IntType dim_y,
                          std::complex<double>* work, std::size_t ld_work,
                          std::span<const std::pair<IntType, IntType>> x_runs,
                          std::span<const std::pair<IntType, IntType>> x_gaps,
                          const double* field_plane, std::complex<double>* simd_slice,
                          std::size_t simd_buf_stride) {
  x_bmf_c2c_kernel<double>(plan, dim_y, work, ld_work, x_runs, x_gaps, field_plane, simd_slice,
                           simd_buf_stride);
}

static void x_bmf_r2c_f64(const SimdRealFftPlanData<double>& plan, IntType dim_y,
                          std::complex<double>* work, std::size_t ld_work,
                          std::span<const std::pair<IntType, IntType>> x_runs,
                          std::span<const std::pair<IntType, IntType>> x_gaps,
                          const double* field_plane, std::complex<double>* simd_slice,
                          std::size_t simd_buf_stride) {
  x_bmf_r2c_kernel<double>(plan, dim_y, work, ld_work, x_runs, x_gaps, field_plane, simd_slice,
                           simd_buf_stride);
}

static void z_backward_block_f64(const SimdFftPlanData<double>& plan,
                                 const SimdZContext<double>& ctx, IntType k0_blk, IntType blk_len,
                                 const std::complex<double>* batch_in,
                                 std::complex<double>* sticks_t, bool apply_scaling,
                                 std::complex<double>* simd_slice, std::size_t simd_buf_stride) {
  z_backward_block_kernel<double>(plan, ctx, k0_blk, blk_len, batch_in, sticks_t, apply_scaling,
                                  simd_slice, simd_buf_stride);
}

static void z_forward_block_f64(const SimdFftPlanData<double>& plan,
                                const SimdZContext<double>& ctx, IntType k0_blk, IntType blk_len,
                                const std::complex<double>* sticks_t,
                                std::complex<double>* batch_out, bool apply_scaling,
                                std::complex<double>* simd_slice, std::size_t simd_buf_stride) {
  z_forward_block_kernel<double>(plan, ctx, k0_blk, blk_len, sticks_t, batch_out, apply_scaling,
                                 simd_slice, simd_buf_stride);
}

}  // namespace HWY_NAMESPACE
}  // namespace spfft::detail

HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace spfft::detail {

SPFFT_HWY_EXPORT(complex_lanes_f64);
SPFFT_HWY_EXPORT(allow_radix16_fn);
SPFFT_HWY_EXPORT(pack_segments_stream_f64);
SPFFT_HWY_EXPORT(store_block_stream_f64);
SPFFT_HWY_EXPORT(fft_y_f64);
SPFFT_HWY_EXPORT(x_backward_c2c_f64);
SPFFT_HWY_EXPORT(x_backward_r2c_f64);
SPFFT_HWY_EXPORT(x_forward_c2c_f64);
SPFFT_HWY_EXPORT(x_forward_r2c_f64);
SPFFT_HWY_EXPORT(x_bmf_c2c_f64);
SPFFT_HWY_EXPORT(x_bmf_r2c_f64);
SPFFT_HWY_EXPORT(z_backward_block_f64);
SPFFT_HWY_EXPORT(z_forward_block_f64);

bool simd_allow_radix16() noexcept { return SPFFT_HWY_DISPATCH(allow_radix16_fn)(); }

bool simd_has_streaming_stores() noexcept {
#if HWY_ARCH_X86 && !defined(HWY_DISABLE_CACHE_CONTROL)
  return true;
#else
  return false;
#endif
}

void simd_stream_fence() noexcept { hwy::FlushStream(); }

template <>
IntType simd_complex_lanes<double>() noexcept {
  return SPFFT_HWY_DISPATCH(complex_lanes_f64)();
}

template <>
void simd_pack_segments_stream<double>(std::complex<double>* row, const std::complex<double>* work,
                                       std::span<const PlaneSegment> pack_segments) noexcept {
  SPFFT_HWY_DISPATCH(pack_segments_stream_f64)(row, work, pack_segments);
}

template <>
void simd_store_block_stream<double>(const std::complex<double>* blk, IntType dim_z, IntType len,
                                     std::complex<double>* st, std::size_t ld) noexcept {
  SPFFT_HWY_DISPATCH(store_block_stream_f64)(blk, dim_z, len, st, ld);
}

template <>
void simd_fft_y<double>(const SimdFftPlanData<double>& plan, int sign, std::complex<double>* work,
                        std::size_t ld_work, std::span<const std::pair<IntType, IntType>> x_runs,
                        bool prefetch_work, std::complex<double>* simd_slice,
                        std::size_t simd_buf_stride) noexcept {
  SPFFT_HWY_DISPATCH(fft_y_f64)(plan, sign, work, ld_work, x_runs, prefetch_work, simd_slice,
                                simd_buf_stride);
}

template <>
void simd_x_backward_c2c<double>(const SimdFftPlanData<double>& plan, IntType dim_y,
                                 const std::complex<double>* work, std::size_t ld_work,
                                 std::span<const std::pair<IntType, IntType>> x_runs,
                                 std::span<const std::pair<IntType, IntType>> x_gaps,
                                 std::complex<double>* plane_out, bool stream_dense,
                                 std::complex<double>* simd_slice,
                                 std::size_t simd_buf_stride) noexcept {
  SPFFT_HWY_DISPATCH(x_backward_c2c_f64)(plan, dim_y, work, ld_work, x_runs, x_gaps, plane_out,
                                         stream_dense, simd_slice, simd_buf_stride);
}

template <>
void simd_x_backward_r2c<double>(const SimdRealFftPlanData<double>& plan, IntType dim_y,
                                 const std::complex<double>* work, std::size_t ld_work,
                                 std::span<const std::pair<IntType, IntType>> x_runs,
                                 std::span<const std::pair<IntType, IntType>> x_gaps,
                                 double* plane_out, bool stream_dense,
                                 std::complex<double>* simd_slice,
                                 std::size_t simd_buf_stride) noexcept {
  SPFFT_HWY_DISPATCH(x_backward_r2c_f64)(plan, dim_y, work, ld_work, x_runs, x_gaps, plane_out,
                                         stream_dense, simd_slice, simd_buf_stride);
}

template <>
void simd_x_forward_c2c<double>(const SimdFftPlanData<double>& plan, IntType dim_y,
                                const std::complex<double>* plane_in, std::complex<double>* work,
                                std::size_t ld_work,
                                std::span<const std::pair<IntType, IntType>> x_runs,
                                std::complex<double>* simd_slice,
                                std::size_t simd_buf_stride) noexcept {
  SPFFT_HWY_DISPATCH(x_forward_c2c_f64)(plan, dim_y, plane_in, work, ld_work, x_runs, simd_slice,
                                        simd_buf_stride);
}

template <>
void simd_x_forward_r2c<double>(const SimdRealFftPlanData<double>& plan, IntType dim_y,
                                const double* plane_in, std::complex<double>* work,
                                std::size_t ld_work,
                                std::span<const std::pair<IntType, IntType>> x_runs,
                                std::complex<double>* simd_slice,
                                std::size_t simd_buf_stride) noexcept {
  SPFFT_HWY_DISPATCH(x_forward_r2c_f64)(plan, dim_y, plane_in, work, ld_work, x_runs, simd_slice,
                                        simd_buf_stride);
}

template <>
void simd_x_bmf_c2c<double>(const SimdFftPlanData<double>& plan, IntType dim_y,
                            std::complex<double>* work, std::size_t ld_work,
                            std::span<const std::pair<IntType, IntType>> x_runs,
                            std::span<const std::pair<IntType, IntType>> x_gaps,
                            const double* field_plane, std::complex<double>* simd_slice,
                            std::size_t simd_buf_stride) noexcept {
  SPFFT_HWY_DISPATCH(x_bmf_c2c_f64)(plan, dim_y, work, ld_work, x_runs, x_gaps, field_plane,
                                    simd_slice, simd_buf_stride);
}

template <>
void simd_x_bmf_r2c<double>(const SimdRealFftPlanData<double>& plan, IntType dim_y,
                            std::complex<double>* work, std::size_t ld_work,
                            std::span<const std::pair<IntType, IntType>> x_runs,
                            std::span<const std::pair<IntType, IntType>> x_gaps,
                            const double* field_plane, std::complex<double>* simd_slice,
                            std::size_t simd_buf_stride) noexcept {
  SPFFT_HWY_DISPATCH(x_bmf_r2c_f64)(plan, dim_y, work, ld_work, x_runs, x_gaps, field_plane,
                                    simd_slice, simd_buf_stride);
}

template <>
void simd_z_backward_block<double>(const SimdFftPlanData<double>& plan,
                                   const SimdZContext<double>& ctx, IntType k0_blk, IntType blk_len,
                                   const std::complex<double>* batch_in,
                                   std::complex<double>* sticks_t, bool apply_scaling,
                                   std::complex<double>* simd_slice,
                                   std::size_t simd_buf_stride) noexcept {
  SPFFT_HWY_DISPATCH(z_backward_block_f64)(plan, ctx, k0_blk, blk_len, batch_in, sticks_t,
                                           apply_scaling, simd_slice, simd_buf_stride);
}

template <>
void simd_z_forward_block<double>(const SimdFftPlanData<double>& plan,
                                  const SimdZContext<double>& ctx, IntType k0_blk, IntType blk_len,
                                  const std::complex<double>* sticks_t,
                                  std::complex<double>* batch_out, bool apply_scaling,
                                  std::complex<double>* simd_slice,
                                  std::size_t simd_buf_stride) noexcept {
  SPFFT_HWY_DISPATCH(z_forward_block_f64)(plan, ctx, k0_blk, blk_len, sticks_t, batch_out,
                                          apply_scaling, simd_slice, simd_buf_stride);
}

}  // namespace spfft::detail

#endif  // HWY_ONCE
