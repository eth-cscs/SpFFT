// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// callerInfo of the CufftZxy callbacks (gpu/cufft_zxy_load.cu, gpu/cufft_zxy_store.cu), shared
// with gpu/cufft.cpp. One struct, in device memory, serves all plans of a transform; the buffer
// pointers are updated before an execution when they change.
//
// Stick buffers:
// - z side: the sticks of the z FFTs, (stick s, z). Local plans: the z FFTs run on them directly
//   ([s][dim_z] backward, [z][s] forward). Distributed plans: the exchange buffer of this rank's
//   sticks, (s, z) at z_base[z] + s * z_stride[z], which the z FFT callbacks read or write.
// - xy side: the sticks of the xy planes, (xy stick g, plane z). Backward: at
//   g * bwd_xy_stride + z. Forward: at z * fwd_stride_z + g * fwd_stride_s. Local plans: the same
//   buffer as the z side.

#include "spfft/gpu/cufft_fastdiv.hpp"

#include <cstdint>

namespace spfft::detail {

struct CufftZxyParams {
  // Maps.
  const std::int32_t* bwd_value_map = nullptr;  // [z stick][dim_z] -> value, -1 or -(value + 2)
  const std::int32_t* fwd_value_map = nullptr;  // [z stick][dim_z] -> value or -1
  const std::int32_t* bwd_xy_map = nullptr;     // [dim_y][dim_x_freq] -> xy stick, -1 or
                                                // -(xy stick + 2)
  const std::int32_t* fwd_xy_map = nullptr;     // [dim_y][dim_x_freq] (2D path) or
                                                // [dim_y][num_columns] (split path) -> xy stick
  const std::int32_t* column_x = nullptr;       // split path: [num_columns] -> x
  const std::int64_t* z_base = nullptr;         // distributed: [dim_z]
  const std::int64_t* z_stride = nullptr;       // distributed: [dim_z]
  // Buffers of the next execution.
  const void* input = nullptr;   // sparse input values (backward)
  void* output = nullptr;        // sparse output values (forward)
  void* z_sticks = nullptr;      // distributed: the exchange buffer of the z side
  void* xy_sticks = nullptr;     // the stick buffer of the xy side
  const void* planes = nullptr;  // base of the nominal xy FFT data: an execution's data pointer
                                 // minus planes is the offset of its chunk of planes; forward
                                 // split path: the x FFT output [dim_z_local][dim_y][dim_x_freq]
  float scale_f = 1;
  double scale_d = 1;
  std::uint32_t dim_y = 1;
  std::uint32_t dim_x_freq = 1;
  std::uint64_t bwd_xy_stride = 0;
  std::uint64_t fwd_stride_z = 0;
  std::uint64_t fwd_stride_s = 0;
  CufftFastDiv dim_z;         // z stick length
  CufftFastDiv plane;         // dim_y * dim_x_freq
  CufftFastDiv plane_stride;  // split path: dim_z_local * num_columns
  CufftFastDiv num_columns;   // split path

  // Member-wise: unlike memcmp, ignores the padding bytes (after scale_f).
  bool operator==(const CufftZxyParams&) const = default;
};

}  // namespace spfft::detail
