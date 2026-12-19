// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "spfft/gpu/fft_aot_lengths.hpp"
#include "spfft/gpu/tuning/defaults.hpp"

namespace spfft::detail::gpu_fft {

// The precompiled single-block kernel (gpu/fft_aot_*.cu) of a pass along axis of length n with
// the given parameters, available on the active device, or nullptr. profile_index is the active
// device's catalog_profile_index(). band: zero band specialization of the backward C2C x pass
// (see stockham). real: R2C pass with real input or output (x, and z backward); for x, n is
// the real length.
[[nodiscard]] const void* precompiled(int profile_index, int axis, int n, int band, bool fp64,
                                      bool forward, bool real, const Parameters& params);

// Forward x with a real field. Kept in its own translation unit so the extra
// instantiations do not affect code generation for standalone transforms.
[[nodiscard]] const void* precompiled_multiply_x(int profile_index, int n, bool fp64, bool real,
                                                 const Parameters& params);

#define SPFFT_DECLARE_AOT_GROUP(idx, ns)                                                    \
  namespace ns {                                                                            \
  [[nodiscard]] const void* precompiled_fp32_backward(int axis, int n, int band, bool real, \
                                                      const Parameters& params);            \
  [[nodiscard]] const void* precompiled_fp32_forward(int axis, int n, int band, bool real,  \
                                                     const Parameters& params);             \
  [[nodiscard]] const void* precompiled_fp64_backward(int axis, int n, int band, bool real, \
                                                      const Parameters& params);            \
  [[nodiscard]] const void* precompiled_fp64_forward(int axis, int n, int band, bool real,  \
                                                     const Parameters& params);             \
  [[nodiscard]] const void* precompiled_multiply_x(int n, bool fp64, bool real,             \
                                                   const Parameters& params);               \
  }
SPFFT_GPU_AOT_FOR_EACH_GROUP(SPFFT_DECLARE_AOT_GROUP)
#undef SPFFT_DECLARE_AOT_GROUP

}  // namespace spfft::detail::gpu_fft
