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
#define HWY_TARGET_INCLUDE "spfft/host/simd_fft_float.cpp"
#include "spfft/host/hwy_dispatch.hpp"

#include "spfft/host/simd_fft_impl-inl.hpp"

HWY_BEFORE_NAMESPACE();

namespace spfft::detail {
namespace HWY_NAMESPACE {

static IntType complex_lanes_f32() { return complex_lanes_kernel<float>(); }

static void pack_segments_stream_f32(std::complex<float>* row, const std::complex<float>* work,
                                     std::span<const PlaneSegment> pack_segments) {
  pack_segments_stream_kernel<float>(row, work, pack_segments);
}

static void store_block_stream_f32(const std::complex<float>* blk, IntType dim_z, IntType len,
                                   std::complex<float>* st, std::size_t ld) {
  store_block_stream_kernel<float>(blk, dim_z, len, st, ld);
}

static void fft_y_f32(const SimdFftPlanData<float>& plan, int sign, std::complex<float>* work,
                      std::size_t ld_work, std::span<const std::pair<IntType, IntType>> x_runs,
                      bool prefetch_work, std::complex<float>* simd_slice,
                      std::size_t simd_buf_stride) {
  fft_y_kernel<float>(plan, sign, work, ld_work, x_runs, prefetch_work, simd_slice,
                      simd_buf_stride);
}

static void x_backward_c2c_f32(const SimdFftPlanData<float>& plan, IntType dim_y,
                               const std::complex<float>* work, std::size_t ld_work,
                               std::span<const std::pair<IntType, IntType>> x_runs,
                               std::span<const std::pair<IntType, IntType>> x_gaps,
                               std::complex<float>* plane_out, bool stream_dense,
                               std::complex<float>* simd_slice, std::size_t simd_buf_stride) {
  x_backward_c2c_kernel<float>(plan, dim_y, work, ld_work, x_runs, x_gaps, plane_out, stream_dense,
                               simd_slice, simd_buf_stride);
}

static void x_backward_r2c_f32(const SimdRealFftPlanData<float>& plan, IntType dim_y,
                               const std::complex<float>* work, std::size_t ld_work,
                               std::span<const std::pair<IntType, IntType>> x_runs,
                               std::span<const std::pair<IntType, IntType>> x_gaps,
                               float* plane_out, bool stream_dense, std::complex<float>* simd_slice,
                               std::size_t simd_buf_stride) {
  x_backward_r2c_kernel<float>(plan, dim_y, work, ld_work, x_runs, x_gaps, plane_out, stream_dense,
                               simd_slice, simd_buf_stride);
}

static void x_forward_c2c_f32(const SimdFftPlanData<float>& plan, IntType dim_y,
                              const std::complex<float>* plane_in, std::complex<float>* work,
                              std::size_t ld_work,
                              std::span<const std::pair<IntType, IntType>> x_runs,
                              std::complex<float>* simd_slice, std::size_t simd_buf_stride) {
  x_forward_c2c_kernel<float>(plan, dim_y, plane_in, work, ld_work, x_runs, simd_slice,
                              simd_buf_stride);
}

static void x_forward_r2c_f32(const SimdRealFftPlanData<float>& plan, IntType dim_y,
                              const float* plane_in, std::complex<float>* work, std::size_t ld_work,
                              std::span<const std::pair<IntType, IntType>> x_runs,
                              std::complex<float>* simd_slice, std::size_t simd_buf_stride) {
  x_forward_r2c_kernel<float>(plan, dim_y, plane_in, work, ld_work, x_runs, simd_slice,
                              simd_buf_stride);
}

static void x_bmf_c2c_f32(const SimdFftPlanData<float>& plan, IntType dim_y,
                          std::complex<float>* work, std::size_t ld_work,
                          std::span<const std::pair<IntType, IntType>> x_runs,
                          std::span<const std::pair<IntType, IntType>> x_gaps,
                          const float* field_plane, std::complex<float>* simd_slice,
                          std::size_t simd_buf_stride) {
  x_bmf_c2c_kernel<float>(plan, dim_y, work, ld_work, x_runs, x_gaps, field_plane, simd_slice,
                          simd_buf_stride);
}

static void x_bmf_r2c_f32(const SimdRealFftPlanData<float>& plan, IntType dim_y,
                          std::complex<float>* work, std::size_t ld_work,
                          std::span<const std::pair<IntType, IntType>> x_runs,
                          std::span<const std::pair<IntType, IntType>> x_gaps,
                          const float* field_plane, std::complex<float>* simd_slice,
                          std::size_t simd_buf_stride) {
  x_bmf_r2c_kernel<float>(plan, dim_y, work, ld_work, x_runs, x_gaps, field_plane, simd_slice,
                          simd_buf_stride);
}

static void z_backward_block_f32(const SimdFftPlanData<float>& plan, const SimdZContext<float>& ctx,
                                 IntType k0_blk, IntType blk_len,
                                 const std::complex<float>* batch_in, std::complex<float>* sticks_t,
                                 bool apply_scaling, std::complex<float>* simd_slice,
                                 std::size_t simd_buf_stride) {
  z_backward_block_kernel<float>(plan, ctx, k0_blk, blk_len, batch_in, sticks_t, apply_scaling,
                                 simd_slice, simd_buf_stride);
}

static void z_forward_block_f32(const SimdFftPlanData<float>& plan, const SimdZContext<float>& ctx,
                                IntType k0_blk, IntType blk_len,
                                const std::complex<float>* sticks_t, std::complex<float>* batch_out,
                                bool apply_scaling, std::complex<float>* simd_slice,
                                std::size_t simd_buf_stride) {
  z_forward_block_kernel<float>(plan, ctx, k0_blk, blk_len, sticks_t, batch_out, apply_scaling,
                                simd_slice, simd_buf_stride);
}

}  // namespace HWY_NAMESPACE
}  // namespace spfft::detail

HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace spfft::detail {

SPFFT_HWY_EXPORT(complex_lanes_f32);
SPFFT_HWY_EXPORT(pack_segments_stream_f32);
SPFFT_HWY_EXPORT(store_block_stream_f32);
SPFFT_HWY_EXPORT(fft_y_f32);
SPFFT_HWY_EXPORT(x_backward_c2c_f32);
SPFFT_HWY_EXPORT(x_backward_r2c_f32);
SPFFT_HWY_EXPORT(x_forward_c2c_f32);
SPFFT_HWY_EXPORT(x_forward_r2c_f32);
SPFFT_HWY_EXPORT(x_bmf_c2c_f32);
SPFFT_HWY_EXPORT(x_bmf_r2c_f32);
SPFFT_HWY_EXPORT(z_backward_block_f32);
SPFFT_HWY_EXPORT(z_forward_block_f32);

template <>
IntType simd_complex_lanes<float>() noexcept {
  return SPFFT_HWY_DISPATCH(complex_lanes_f32)();
}

template <>
void simd_pack_segments_stream<float>(std::complex<float>* row, const std::complex<float>* work,
                                      std::span<const PlaneSegment> pack_segments) noexcept {
  SPFFT_HWY_DISPATCH(pack_segments_stream_f32)(row, work, pack_segments);
}

template <>
void simd_store_block_stream<float>(const std::complex<float>* blk, IntType dim_z, IntType len,
                                    std::complex<float>* st, std::size_t ld) noexcept {
  SPFFT_HWY_DISPATCH(store_block_stream_f32)(blk, dim_z, len, st, ld);
}

template <>
void simd_fft_y<float>(const SimdFftPlanData<float>& plan, int sign, std::complex<float>* work,
                       std::size_t ld_work, std::span<const std::pair<IntType, IntType>> x_runs,
                       bool prefetch_work, std::complex<float>* simd_slice,
                       std::size_t simd_buf_stride) noexcept {
  SPFFT_HWY_DISPATCH(fft_y_f32)(plan, sign, work, ld_work, x_runs, prefetch_work, simd_slice,
                                simd_buf_stride);
}

template <>
void simd_x_backward_c2c<float>(const SimdFftPlanData<float>& plan, IntType dim_y,
                                const std::complex<float>* work, std::size_t ld_work,
                                std::span<const std::pair<IntType, IntType>> x_runs,
                                std::span<const std::pair<IntType, IntType>> x_gaps,
                                std::complex<float>* plane_out, bool stream_dense,
                                std::complex<float>* simd_slice,
                                std::size_t simd_buf_stride) noexcept {
  SPFFT_HWY_DISPATCH(x_backward_c2c_f32)(plan, dim_y, work, ld_work, x_runs, x_gaps, plane_out,
                                         stream_dense, simd_slice, simd_buf_stride);
}

template <>
void simd_x_backward_r2c<float>(const SimdRealFftPlanData<float>& plan, IntType dim_y,
                                const std::complex<float>* work, std::size_t ld_work,
                                std::span<const std::pair<IntType, IntType>> x_runs,
                                std::span<const std::pair<IntType, IntType>> x_gaps,
                                float* plane_out, bool stream_dense,
                                std::complex<float>* simd_slice,
                                std::size_t simd_buf_stride) noexcept {
  SPFFT_HWY_DISPATCH(x_backward_r2c_f32)(plan, dim_y, work, ld_work, x_runs, x_gaps, plane_out,
                                         stream_dense, simd_slice, simd_buf_stride);
}

template <>
void simd_x_forward_c2c<float>(const SimdFftPlanData<float>& plan, IntType dim_y,
                               const std::complex<float>* plane_in, std::complex<float>* work,
                               std::size_t ld_work,
                               std::span<const std::pair<IntType, IntType>> x_runs,
                               std::complex<float>* simd_slice,
                               std::size_t simd_buf_stride) noexcept {
  SPFFT_HWY_DISPATCH(x_forward_c2c_f32)(plan, dim_y, plane_in, work, ld_work, x_runs, simd_slice,
                                        simd_buf_stride);
}

template <>
void simd_x_forward_r2c<float>(const SimdRealFftPlanData<float>& plan, IntType dim_y,
                               const float* plane_in, std::complex<float>* work,
                               std::size_t ld_work,
                               std::span<const std::pair<IntType, IntType>> x_runs,
                               std::complex<float>* simd_slice,
                               std::size_t simd_buf_stride) noexcept {
  SPFFT_HWY_DISPATCH(x_forward_r2c_f32)(plan, dim_y, plane_in, work, ld_work, x_runs, simd_slice,
                                        simd_buf_stride);
}

template <>
void simd_x_bmf_c2c<float>(const SimdFftPlanData<float>& plan, IntType dim_y,
                           std::complex<float>* work, std::size_t ld_work,
                           std::span<const std::pair<IntType, IntType>> x_runs,
                           std::span<const std::pair<IntType, IntType>> x_gaps,
                           const float* field_plane, std::complex<float>* simd_slice,
                           std::size_t simd_buf_stride) noexcept {
  SPFFT_HWY_DISPATCH(x_bmf_c2c_f32)(plan, dim_y, work, ld_work, x_runs, x_gaps, field_plane,
                                    simd_slice, simd_buf_stride);
}

template <>
void simd_x_bmf_r2c<float>(const SimdRealFftPlanData<float>& plan, IntType dim_y,
                           std::complex<float>* work, std::size_t ld_work,
                           std::span<const std::pair<IntType, IntType>> x_runs,
                           std::span<const std::pair<IntType, IntType>> x_gaps,
                           const float* field_plane, std::complex<float>* simd_slice,
                           std::size_t simd_buf_stride) noexcept {
  SPFFT_HWY_DISPATCH(x_bmf_r2c_f32)(plan, dim_y, work, ld_work, x_runs, x_gaps, field_plane,
                                    simd_slice, simd_buf_stride);
}

template <>
void simd_z_backward_block<float>(const SimdFftPlanData<float>& plan,
                                  const SimdZContext<float>& ctx, IntType k0_blk, IntType blk_len,
                                  const std::complex<float>* batch_in,
                                  std::complex<float>* sticks_t, bool apply_scaling,
                                  std::complex<float>* simd_slice,
                                  std::size_t simd_buf_stride) noexcept {
  SPFFT_HWY_DISPATCH(z_backward_block_f32)(plan, ctx, k0_blk, blk_len, batch_in, sticks_t,
                                           apply_scaling, simd_slice, simd_buf_stride);
}

template <>
void simd_z_forward_block<float>(const SimdFftPlanData<float>& plan, const SimdZContext<float>& ctx,
                                 IntType k0_blk, IntType blk_len,
                                 const std::complex<float>* sticks_t,
                                 std::complex<float>* batch_out, bool apply_scaling,
                                 std::complex<float>* simd_slice,
                                 std::size_t simd_buf_stride) noexcept {
  SPFFT_HWY_DISPATCH(z_forward_block_f32)(plan, ctx, k0_blk, blk_len, sticks_t, batch_out,
                                          apply_scaling, simd_slice, simd_buf_stride);
}

}  // namespace spfft::detail

#endif  // HWY_ONCE
