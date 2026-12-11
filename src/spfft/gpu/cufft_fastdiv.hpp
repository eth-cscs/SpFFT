// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Division by a fixed divisor in the cuFFT callbacks (gpu/cufft_zxy_load.cu,
// gpu/cufft_zxy_store.cu), set up on the host by gpu/cufft.cpp, and in the fused distributed
// backward z kernel of gpu/kernels.cu.

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define SPFFT_CUFFT_HD __host__ __device__
#else
#define SPFFT_CUFFT_HD
#endif

namespace spfft::detail {

// Division by a fixed divisor n >= 1 through a multiplication and a shift for dividends below
// 2^31 (the scheme of CUTLASS's FastDivmod), and a plain division above.
struct CufftFastDiv {
  std::uint32_t n = 1;
  std::uint32_t mul = 0;  // 0 for n == 1
  std::uint32_t shift = 0;

  CufftFastDiv() = default;

  bool operator==(const CufftFastDiv&) const = default;

  explicit CufftFastDiv(std::uint32_t divisor) : n(divisor) {
    if (divisor > 1) {
      std::uint32_t log2_ceil = 0;
      while ((std::uint64_t{1} << log2_ceil) < divisor) {
        ++log2_ceil;
      }
      const std::uint32_t p = 31 + log2_ceil;
      mul = static_cast<std::uint32_t>(((std::uint64_t{1} << p) + divisor - 1) / divisor);
      shift = p - 32;
    }
  }

  // x / n for x < 2^31.
  SPFFT_CUFFT_HD std::uint32_t div32(std::uint32_t x) const noexcept {
    if (n == 1) {
      return x;
    }
#if defined(__CUDA_ARCH__)
    return __umulhi(x, mul) >> shift;
#else
    return static_cast<std::uint32_t>((static_cast<std::uint64_t>(x) * mul) >> 32) >> shift;
#endif
  }

  // x / n.
  SPFFT_CUFFT_HD unsigned long long div(unsigned long long x) const noexcept {
    if (x < (1ull << 31)) {
      return div32(static_cast<std::uint32_t>(x));
    }
    return x / n;
  }
};

}  // namespace spfft::detail
