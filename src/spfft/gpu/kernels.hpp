// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/config.h>

#include "spfft/gpu/types.hpp"

#include <complex>
#include <cstddef>
#include <cstdint>

namespace spfft::detail::gpu_kernels {

// Setup kernels (local plan construction).
void launch_scatter_box_map(std::int32_t num_elements, const std::int32_t* elem_stick,
                            const std::int32_t* elem_z, const std::int64_t* sticks_row_major,
                            std::int32_t dim_x_freq, BoxAxis ax, BoxAxis ay, BoxAxis az,
                            std::int32_t skip_x0, std::int32_t skip_x1, std::int32_t* box_map,
                            void* stream);

// Write the element map of plane x, given as [y][z] over the full grid, into the box map.
void launch_write_x_plane(BoxAxis ax, BoxAxis ay, BoxAxis az, std::int32_t dim_z, std::int32_t x,
                          const std::int32_t* plane, std::int32_t* box_map, void* stream);

// Local execution kernels.
template <typename T>
void launch_fill_box(BoxAxis ax, BoxAxis ay, BoxAxis az, const std::int32_t* box_map,
                     const std::complex<T>* values, std::complex<T>* grid, bool apply_scaling,
                     T scale, void* stream);

// Gather the values of the box map entries m >= 0 from the grid (the inverse of launch_fill_box).
template <typename T>
void launch_compress_box(BoxAxis ax, BoxAxis ay, BoxAxis az, const std::int32_t* box_map,
                         const std::complex<T>* grid, std::complex<T>* values, bool apply_scaling,
                         T scale, void* stream);

template <typename T>
void launch_real_to_complex(std::size_t n, const T* input, std::complex<T>* output, void* stream);

template <typename T>
void launch_complex_to_real(std::size_t n, const std::complex<T>* input, T* output, void* stream);

// Distributed (MPI) execution kernels.
// Gather output[i] = grid[grid_index[i]] (the values from the [stick][z] buffer, which is read
// coalesced since consecutive values are consecutive along z).
template <typename T>
void launch_compress(std::int32_t num_elements, const std::int64_t* grid_index,
                     const std::complex<T>* grid, std::complex<T>* output, bool apply_scaling,
                     T scale, void* stream);

template <typename T>
void launch_fill_sticks(BoxAxis az, std::int32_t num_local_sticks, const std::int32_t* stick_map,
                        const std::complex<T>* values, std::complex<T>* sticks, bool apply_scaling,
                        T scale, void* stream);

template <typename T>
void launch_unpack_box(BoxAxis ax, BoxAxis ay, std::int32_t num_local_planes,
                       const std::int32_t* xy_map, const std::complex<T>* space_buf,
                       std::complex<T>* planes, void* stream);

template <typename T>
void launch_pack_backward(std::int32_t num_ranks, std::int32_t max_num_xy_planes,
                          const std::int32_t* num_xy_planes, const std::int32_t* xy_plane_offsets,
                          std::int32_t num_local_sticks, std::int32_t dim_z,
                          const std::complex<T>* sticks, std::complex<T>* freq_buf, void* stream);

template <typename T>
void launch_unpack_forward(std::int32_t num_ranks, std::int32_t max_num_xy_planes,
                           const std::int32_t* num_xy_planes, const std::int32_t* xy_plane_offsets,
                           std::int32_t num_local_sticks, std::int32_t dim_z,
                           const std::complex<T>* freq_buf, std::complex<T>* sticks, void* stream);

// Mixed-radix factorization of the z sticks for launch_backward_z_fused: at most
// kStickFftMaxStages radices of 2, 3, 4 or 5.
inline constexpr int kStickFftMaxStages = 12;
// Longest stick of launch_backward_z_fused (measured range; longer sticks also need more shared
// memory than a block gets by default).
inline constexpr std::int32_t kStickFftMaxLength = 1536;
// Elements per block of launch_backward_z_fused: whole sticks, at least one.
inline constexpr std::int32_t kStickFftBlockElems = 512;

struct StickFftFactors {
  std::int32_t num_stages = 0;
  std::int32_t radix[kStickFftMaxStages] = {};
};

[[nodiscard]] inline std::int32_t stick_fft_sticks_per_block(std::int32_t n) noexcept {
  return n >= kStickFftBlockElems ? 1 : kStickFftBlockElems / n;
}

// Dynamic shared memory of launch_backward_z_fused for sticks of length n >= 1: two buffers of
// the sticks of a block.
[[nodiscard]] inline std::size_t stick_fft_shared_bytes(std::int32_t n,
                                                        std::size_t complex_bytes) noexcept {
  return 2 * static_cast<std::size_t>(stick_fft_sticks_per_block(n)) * static_cast<std::size_t>(n) *
         complex_bytes;
}

// Factors of n for launch_backward_z_fused (radices 4, 2, 3, 5), with ok == false if n has another
// prime factor, exceeds kStickFftMaxLength, needs more stages, or its shared memory
// (stick_fft_shared_bytes) exceeds max_shared_bytes, the limit of a block on the device.
struct StickFftPlan {
  bool ok = false;
  StickFftFactors factors;
};

[[nodiscard]] inline StickFftPlan stick_fft_plan(std::int32_t n, std::size_t complex_bytes,
                                                 std::size_t max_shared_bytes) noexcept {
  StickFftPlan plan;
  if (n < 1 || n > kStickFftMaxLength ||
      stick_fft_shared_bytes(n, complex_bytes) > max_shared_bytes) {
    return plan;
  }
  for (const std::int32_t r : {4, 2, 3, 5}) {
    while (n % r == 0) {
      if (plan.factors.num_stages == kStickFftMaxStages) {
        return plan;
      }
      plan.factors.radix[plan.factors.num_stages++] = r;
      n /= r;
    }
  }
  plan.ok = n == 1;
  return plan;
}

// Distributed backward z stage in one kernel: fills the local sticks through stick_map
// [num_local_sticks][az.nb] (as launch_fill_sticks), transforms them along z (exponent sign +1,
// in shared memory; twiddles[m] = exp(2 pi i m / az.n)), and writes stick s, plane z to the
// exchange buffer at dest_base[z] + s * dest_stride[z] + z (as launch_pack_backward).
template <typename T>
void launch_backward_z_fused(BoxAxis az, std::int32_t num_local_sticks,
                             const StickFftFactors& factors, const std::int32_t* stick_map,
                             const std::complex<T>* twiddles, const std::int64_t* dest_base,
                             const std::int32_t* dest_stride, const std::complex<T>* values,
                             std::complex<T>* freq_buf, bool apply_scaling, T scale, void* stream);

// Inverse of launch_unpack_box for the entries of xy_map >= 0.
template <typename T>
void launch_pack_box(BoxAxis ax, BoxAxis ay, std::int32_t num_local_planes,
                     const std::int32_t* xy_map, const std::complex<T>* planes,
                     std::complex<T>* space_buf, void* stream);

}  // namespace spfft::detail::gpu_kernels
