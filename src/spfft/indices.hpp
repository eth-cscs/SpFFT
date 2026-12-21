// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/exceptions.hpp>
#include <spfft/types.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <vector>

namespace spfft::detail {

struct LocalStickData {
  IntType num_elements = 0;
  IntType num_sticks = 0;
  // Unique local sticks sorted ascending by row-major key: y * dim_x_freq + x.
  std::vector<std::int64_t> sticks_row_major;
  // Stick-major element map (stable within each stick):
  // entries [entry_offset[k], entry_offset[k + 1]) belong to local stick k.
  std::vector<IntType> entry_offset;
  std::vector<IntType> entry_value;  // original element index in [0, num_elements)
  std::vector<IntType> entry_z;      // storage z index in [0, dim_z)
  // R2C only: local indices of the self-conjugate sticks present on this rank, ascending. These
  // are the (x, y) sticks with x in {0, dim_x / 2} and y in {0, dim_y / 2}, the halves only for
  // even dims, which map onto themselves under (x, y) -> (-x, -y).
  std::vector<IntType> self_conjugate_sticks;
};

// R2C: storage x indices of the self-conjugate planes, x = 0 and, for even dim_x, the Nyquist
// plane x = dim_x / 2. Their frequencies have their conjugates on the same plane.
[[nodiscard]] inline std::vector<IntType> self_conjugate_xs(IntType dim_x) {
  if (dim_x % 2 == 0) {
    return {0, dim_x / 2};
  }
  return {0};
}

[[nodiscard]] inline IntType to_storage_index(IntType dim, IntType idx) noexcept {
  return idx < 0 ? (dim + idx) : idx;
}

// Parse and validate the sparse indices of this rank.
[[nodiscard]] inline LocalStickData parse_local_indices(bool r2c, IntType dim_x, IntType dim_y,
                                                        IntType dim_z,
                                                        std::span<const IntType> indices) {
  if (indices.size() % 3 != 0) {
    throw InputError("SpFFT: indices size must be a multiple of 3");
  }
  const std::size_t num_elems_sz = indices.size() / 3;
  if (num_elems_sz > static_cast<std::size_t>(std::numeric_limits<IntType>::max())) {
    throw InputError("SpFFT: Number of frequency elements exceeds IntType maximum");
  }

  const IntType dim_x_freq = r2c ? (dim_x / 2 + 1) : dim_x;
  const IntType num_elems = static_cast<IntType>(num_elems_sz);

  LocalStickData out;
  out.num_elements = num_elems;
  if (num_elems == 0) {
    out.entry_offset.assign(1, 0);
    return out;
  }

  // Detect centered vs standard indexing independently per dimension.
  bool centered_x = false;
  bool centered_y = false;
  bool centered_z = false;
  for (IntType i = 0; i < num_elems; ++i) {
    const IntType x = indices[static_cast<std::size_t>(i) * 3];
    const IntType y = indices[static_cast<std::size_t>(i) * 3 + 1];
    const IntType z = indices[static_cast<std::size_t>(i) * 3 + 2];
    if (x < 0) centered_x = true;
    if (y < 0) centered_y = true;
    if (z < 0) centered_z = true;
  }

  if (r2c && centered_x) {
    throw InputError("SpFFT: R2C x indices must be in [0, dim_x / 2]");
  }

  const IntType max_x = r2c ? (dim_x / 2) : (centered_x ? (dim_x / 2) : (dim_x - 1));
  const IntType min_x = r2c ? 0 : (max_x - dim_x + 1);
  const IntType max_y = centered_y ? (dim_y / 2) : (dim_y - 1);
  const IntType min_y = max_y - dim_y + 1;
  const IntType max_z = centered_z ? (dim_z / 2) : (dim_z - 1);
  const IntType min_z = max_z - dim_z + 1;

  const std::int64_t xy_plane_size =
      static_cast<std::int64_t>(dim_y) * static_cast<std::int64_t>(dim_x_freq);
  constexpr std::int64_t kDirectTableMax = 16'777'216;
  const std::int64_t direct_table_limit = std::min(
      kDirectTableMax, std::max<std::int64_t>(4096, 16 * static_cast<std::int64_t>(num_elems)));

  std::vector<IntType> elem_z(num_elems_sz);
  if (xy_plane_size <= direct_table_limit) {
    // O(num_elems + dim_x_freq * dim_y) path avoiding O(num_elems log num_elems) sort/search.
    std::vector<IntType> elem_xy(num_elems_sz);
    std::vector<IntType> xy_table(static_cast<std::size_t>(xy_plane_size), 0);
    for (IntType i = 0; i < num_elems; ++i) {
      const IntType x = indices[static_cast<std::size_t>(i) * 3];
      const IntType y = indices[static_cast<std::size_t>(i) * 3 + 1];
      const IntType z = indices[static_cast<std::size_t>(i) * 3 + 2];
      if (x < min_x || x > max_x || y < min_y || y > max_y || z < min_z || z > max_z) {
        throw InputError("SpFFT: Frequency index out of bounds");
      }
      const IntType sx = to_storage_index(dim_x, x);
      const IntType sy = to_storage_index(dim_y, y);
      const IntType sz = to_storage_index(dim_z, z);
      const IntType xy = static_cast<IntType>(
          static_cast<std::int64_t>(sy) * static_cast<std::int64_t>(dim_x_freq) + sx);
      elem_xy[static_cast<std::size_t>(i)] = xy;
      elem_z[static_cast<std::size_t>(i)] = sz;
      ++xy_table[static_cast<std::size_t>(xy)];
    }

    // Collect occupied sticks in ascending row-major (y, x) order and build entry_offset.
    out.entry_offset.push_back(0);
    for (std::int64_t xy = 0; xy < xy_plane_size; ++xy) {
      const IntType cnt = xy_table[static_cast<std::size_t>(xy)];
      if (cnt > 0) {
        const IntType k = static_cast<IntType>(out.sticks_row_major.size());
        out.sticks_row_major.push_back(xy);
        out.entry_offset.push_back(out.entry_offset.back() + cnt);
        xy_table[static_cast<std::size_t>(xy)] = k;
      }
    }
    out.num_sticks = static_cast<IntType>(out.sticks_row_major.size());

    out.entry_value.resize(num_elems_sz);
    out.entry_z.resize(num_elems_sz);
    std::vector<IntType> next(out.entry_offset.begin(), out.entry_offset.end() - 1);
    for (IntType i = 0; i < num_elems; ++i) {
      const IntType k = xy_table[static_cast<std::size_t>(elem_xy[static_cast<std::size_t>(i)])];
      const IntType pos = next[static_cast<std::size_t>(k)]++;
      out.entry_value[static_cast<std::size_t>(pos)] = i;
      out.entry_z[static_cast<std::size_t>(pos)] = elem_z[static_cast<std::size_t>(i)];
    }
  } else {
    std::vector<std::int64_t> elem_xy(num_elems_sz);
    for (IntType i = 0; i < num_elems; ++i) {
      const IntType x = indices[static_cast<std::size_t>(i) * 3];
      const IntType y = indices[static_cast<std::size_t>(i) * 3 + 1];
      const IntType z = indices[static_cast<std::size_t>(i) * 3 + 2];
      if (x < min_x || x > max_x || y < min_y || y > max_y || z < min_z || z > max_z) {
        throw InputError("SpFFT: Frequency index out of bounds");
      }
      const IntType sx = to_storage_index(dim_x, x);
      const IntType sy = to_storage_index(dim_y, y);
      const IntType sz = to_storage_index(dim_z, z);
      elem_xy[static_cast<std::size_t>(i)] =
          static_cast<std::int64_t>(sy) * static_cast<std::int64_t>(dim_x_freq) + sx;
      elem_z[static_cast<std::size_t>(i)] = sz;
    }

    // Deduplicate sticks in ascending row-major (y, x) order.
    out.sticks_row_major = elem_xy;
    std::sort(out.sticks_row_major.begin(), out.sticks_row_major.end());
    out.sticks_row_major.erase(
        std::unique(out.sticks_row_major.begin(), out.sticks_row_major.end()),
        out.sticks_row_major.end());
    out.num_sticks = static_cast<IntType>(out.sticks_row_major.size());

    // Map each element to its local stick index k and counting-sort stably by k.
    std::vector<IntType> elem_k(num_elems_sz);
    out.entry_offset.assign(static_cast<std::size_t>(out.num_sticks) + 1, 0);
    for (IntType i = 0; i < num_elems; ++i) {
      const auto it = std::lower_bound(out.sticks_row_major.begin(), out.sticks_row_major.end(),
                                       elem_xy[static_cast<std::size_t>(i)]);
      const IntType k = static_cast<IntType>(it - out.sticks_row_major.begin());
      elem_k[static_cast<std::size_t>(i)] = k;
      ++out.entry_offset[static_cast<std::size_t>(k) + 1];
    }
    std::partial_sum(out.entry_offset.begin(), out.entry_offset.end(), out.entry_offset.begin());

    out.entry_value.resize(num_elems_sz);
    out.entry_z.resize(num_elems_sz);
    std::vector<IntType> next(out.entry_offset.begin(), out.entry_offset.end() - 1);
    for (IntType i = 0; i < num_elems; ++i) {
      const IntType k = elem_k[static_cast<std::size_t>(i)];
      const IntType pos = next[static_cast<std::size_t>(k)]++;
      out.entry_value[static_cast<std::size_t>(pos)] = i;
      out.entry_z[static_cast<std::size_t>(pos)] = elem_z[static_cast<std::size_t>(i)];
    }
  }

  // Detect exact duplicate (x, y, z) triplets within each stick: in O(num_elems + dim_z) with a
  // stamp per z, or, with fewer elements than dim_z, by sorting the z of each stick.
  if (num_elems_sz < static_cast<std::size_t>(dim_z)) {
    std::vector<IntType> zs(out.entry_z);
    for (IntType k = 0; k < out.num_sticks; ++k) {
      const auto begin = zs.begin() + out.entry_offset[static_cast<std::size_t>(k)];
      const auto end = zs.begin() + out.entry_offset[static_cast<std::size_t>(k) + 1];
      std::sort(begin, end);
      if (std::adjacent_find(begin, end) != end) {
        throw InputError("SpFFT: Duplicate frequency index triplet");
      }
    }
  } else {
    std::vector<IntType> seen_stamp(static_cast<std::size_t>(dim_z), -1);
    for (IntType k = 0; k < out.num_sticks; ++k) {
      const IntType begin = out.entry_offset[static_cast<std::size_t>(k)];
      const IntType end = out.entry_offset[static_cast<std::size_t>(k) + 1];
      for (IntType e = begin; e < end; ++e) {
        const IntType z = out.entry_z[static_cast<std::size_t>(e)];
        if (seen_stamp[static_cast<std::size_t>(z)] == k) {
          throw InputError("SpFFT: Duplicate frequency index triplet");
        }
        seen_stamp[static_cast<std::size_t>(z)] = k;
      }
    }
  }

  if (r2c) {
    std::vector<IntType> ys = {0};
    if (dim_y % 2 == 0) {
      ys.push_back(dim_y / 2);
    }
    for (IntType y : ys) {
      for (IntType x : self_conjugate_xs(dim_x)) {
        const std::int64_t key =
            static_cast<std::int64_t>(y) * static_cast<std::int64_t>(dim_x_freq) + x;
        const auto it =
            std::lower_bound(out.sticks_row_major.begin(), out.sticks_row_major.end(), key);
        if (it != out.sticks_row_major.end() && *it == key) {
          out.self_conjugate_sticks.push_back(
              static_cast<IntType>(it - out.sticks_row_major.begin()));
        }
      }
    }
  }

  return out;
}

}  // namespace spfft::detail
