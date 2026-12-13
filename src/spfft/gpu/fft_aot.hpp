// SPDX-License-Identifier: BSD-3-Clause

#pragma once

namespace spfft::detail::gpu_fft {

// The precompiled single-block kernel (gpu/fft_aot_*.cu) of a pass along axis of length n, or
// nullptr. band: zero band specialization of the backward C2C x pass (see stockham). real: R2C
// pass with real input or output (x, and z backward); for x, n is the real length.
[[nodiscard]] const void* precompiled(int axis, int n, int band, bool fp64, bool forward,
                                      bool real);

// Forward x with a real field. Kept in its own translation unit so the extra
// instantiations do not affect code generation for standalone transforms.
[[nodiscard]] const void* precompiled_multiply_x(int n, bool fp64, bool real);

namespace aot {
// precompiled() of one precision and direction each (gpu/fft_aot_*.cu).
[[nodiscard]] const void* precompiled_fp32_backward(int axis, int n, int band, bool real);
[[nodiscard]] const void* precompiled_fp32_forward(int axis, int n, int band, bool real);
[[nodiscard]] const void* precompiled_fp64_backward(int axis, int n, int band, bool real);
[[nodiscard]] const void* precompiled_fp64_forward(int axis, int n, int band, bool real);
}  // namespace aot

}  // namespace spfft::detail::gpu_fft
