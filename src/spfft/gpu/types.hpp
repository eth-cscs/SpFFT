// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define SPFFT_HD __host__ __device__
#else
#define SPFFT_HD
#endif

namespace spfft::detail {

// Zero block [left, right) along one axis: longest contiguous unused run in [0, n).
struct ZeroBlock {
  std::int32_t left = 0;
  std::int32_t right = 0;

  [[nodiscard]] constexpr std::int32_t width() const noexcept { return right - left; }
};

[[nodiscard]] inline ZeroBlock find_zero_block(std::int32_t n,
                                               const std::vector<char>& used) noexcept {
  ZeroBlock best;
  std::int64_t start = -1;
  // 64-bit: i reaches n, which may be INT32_MAX.
  for (std::int64_t i = 0; i <= n; ++i) {
    const bool is_free = (i < n) && (used[static_cast<std::size_t>(i)] == 0);
    if (is_free && start < 0) {
      start = i;
    }
    if (!is_free && start >= 0) {
      if (i - start > best.width()) {
        best = {static_cast<std::int32_t>(start), static_cast<std::int32_t>(i)};
      }
      start = -1;
    }
  }
  return best;
}

// Active box along one axis: indices outside the zero block, [0, left) and [right, n).
struct BoxAxis {
  std::int32_t n = 0;     // full axis size
  std::int32_t nb = 0;    // box size
  std::int32_t left = 0;  // box index b maps to b < left ? b : b + skip
  std::int32_t skip = 0;

  SPFFT_HD [[nodiscard]] inline std::int32_t storage(std::int32_t b) const noexcept {
    return b < left ? b : (b + skip);
  }

  // Inverse of storage(); s must lie outside the zero block.
  SPFFT_HD [[nodiscard]] inline std::int32_t box(std::int32_t s) const noexcept {
    return s < left ? s : (s - skip);
  }
};

[[nodiscard]] inline BoxAxis make_box_axis(std::int32_t n, ZeroBlock zb) noexcept {
  BoxAxis a;
  a.n = n;
  a.left = zb.width() > 0 ? zb.left : n;
  a.skip = zb.width();
  a.nb = n - zb.width();
  return a;
}

}  // namespace spfft::detail
