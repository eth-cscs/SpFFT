// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Host-side helpers of the GPU backends for the maps of the sparse values to sticks and planes. A
// map entry is a value or stick index, -1 for zero, or conj_entry(i) for the complex conjugate of
// i (R2C plans complete the self-conjugate planes by Hermitian symmetry).

#include <spfft/types.hpp>

#include "spfft/indices.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace spfft::detail {

[[nodiscard]] inline constexpr std::int32_t conj_entry(std::int32_t m) noexcept {
  return m == -1 ? -1 : (-m - 2);
}

// Complete the omitted conjugate pairs along z of the stick at offset k * nz of the [stick][z]
// map (a self-conjugate stick: x and y are their own mirrors). Does nothing for k < 0.
inline void symmetrize_stick(std::vector<std::int32_t>& map, IntType k, IntType nz) {
  if (k < 0 || nz <= 2) {
    return;
  }
  std::int32_t* stick = &map[static_cast<std::size_t>(k) * static_cast<std::size_t>(nz)];
  const IntType half_z = nz - nz / 2;  // ceil(nz / 2) without overflow
  for (IntType z = 1; z < half_z; ++z) {
    const std::int32_t a = stick[static_cast<std::size_t>(z)];
    const std::int32_t b = stick[static_cast<std::size_t>(nz - z)];
    if (a != -1 && b == -1) {
      stick[static_cast<std::size_t>(nz - z)] = conj_entry(a);
    } else if (b != -1 && a == -1) {
      stick[static_cast<std::size_t>(z)] = conj_entry(b);
    }
  }
}

// Complete omitted Hermitian conjugates on a self-conjugate x plane (x = 0, or the Nyquist plane
// x = nx/2) given as [y][z] (row-major), like the host and distributed plans: the self-conjugate
// sticks (y = 0, and y = ny/2 when ny is even) value by value along z, and an omitted stick
// (0, -y) as the conjugate of a given stick (0, y), and vice versa. Given partner sticks are not
// completed.
inline void symmetrize_self_conjugate_plane(std::vector<std::int32_t>& plane, IntType ny,
                                            IntType nz) {
  // (0, 0) stick
  symmetrize_stick(plane, 0, nz);

  // (0, ny/2) stick when ny is even (self-conjugate in y)
  if (ny % 2 == 0) {
    symmetrize_stick(plane, ny / 2, nz);
  }

  // Distinct stick pairs (0, y) <-> (0, ny - y)
  if (ny > 2) {
    const auto nz_sz = static_cast<std::size_t>(nz);
    auto present = [nz_sz](const std::int32_t* stick) {
      for (std::size_t z = 0; z < nz_sz; ++z) {
        if (stick[z] != -1) {
          return true;
        }
      }
      return false;
    };
    // from[z] -> to[-z], conjugated
    auto mirror = [nz](const std::int32_t* from, std::int32_t* to) {
      for (IntType z = 0; z < nz; ++z) {
        to[static_cast<std::size_t>((nz - z) % nz)] = conj_entry(from[static_cast<std::size_t>(z)]);
      }
    };
    const IntType half_y = ny - ny / 2;  // ceil(ny / 2) without overflow
    for (IntType y = 1; y < half_y; ++y) {
      std::int32_t* pos = &plane[static_cast<std::size_t>(y) * nz_sz];
      std::int32_t* neg = &plane[static_cast<std::size_t>(ny - y) * nz_sz];
      const bool has_pos = present(pos);
      const bool has_neg = present(neg);
      if (has_pos && !has_neg) {
        mirror(pos, neg);
      } else if (has_neg && !has_pos) {
        mirror(neg, pos);
      }
    }
  }
}

// R2C: complete the [y][dim_x / 2 + 1] map of the sticks of an xy plane on the self-conjugate x
// planes: a missing mirror stick is the conjugate of its partner.
inline void symmetrize_xy_map(std::vector<std::int32_t>& xy_map, IntType dim_x, IntType dim_y) {
  const auto dim_x_freq = static_cast<std::size_t>(dim_x / 2 + 1);
  const IntType half_y = dim_y - dim_y / 2;  // ceil(dim_y / 2) without overflow
  for (IntType x : self_conjugate_xs(dim_x)) {
    for (IntType y = 1; y < half_y; ++y) {
      const std::size_t pos_idx =
          static_cast<std::size_t>(y) * dim_x_freq + static_cast<std::size_t>(x);
      const std::size_t neg_idx =
          static_cast<std::size_t>(dim_y - y) * dim_x_freq + static_cast<std::size_t>(x);
      if (xy_map[pos_idx] != -1 && xy_map[neg_idx] == -1) {
        xy_map[neg_idx] = conj_entry(xy_map[pos_idx]);
      } else if (xy_map[neg_idx] != -1 && xy_map[pos_idx] == -1) {
        xy_map[pos_idx] = conj_entry(xy_map[neg_idx]);
      }
    }
  }
}

// used[i] is 1 if entry i of any row of the [row][n] map is set.
[[nodiscard]] inline std::vector<char> used_inner(const std::vector<std::int32_t>& map, IntType n) {
  std::vector<char> used(static_cast<std::size_t>(n), 0);
  const auto n_sz = static_cast<std::size_t>(n);
  for (std::size_t i = 0; i < map.size(); ++i) {
    if (map[i] != -1) {
      used[i % n_sz] = 1;
    }
  }
  return used;
}

}  // namespace spfft::detail
