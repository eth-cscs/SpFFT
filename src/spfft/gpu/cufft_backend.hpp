// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// cuFFT backend (CUDA builds): all stages run as cuFFT executions whose LTO callbacks gather and
// scatter the sparse values and the stick elements (CufftZxy, gpu/cufft.hpp). Local plans run a z
// FFT over the sticks and an xy FFT over the planes; distributed plans run the same FFTs with the
// callbacks reading and writing the exchange buffers directly.

#include <spfft/config.h>

#include <spfft/exceptions.hpp>
#include <spfft/gpu.hpp>
#include <spfft/types.hpp>

#include "spfft/gpu/backend.hpp"
#include "spfft/gpu/cufft.hpp"
#include "spfft/gpu/stick_maps.hpp"
#include "spfft/indices.hpp"
#include "spfft/layout.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

namespace spfft::detail {

template <SupportedFloat T, bool R2C>
class CufftBackend final : public GpuFftBackend<T, R2C>, private PlanLayout {
public:
  using typename GpuFftBackend<T, R2C>::Complex;
  using typename GpuFftBackend<T, R2C>::Space;

  CufftBackend(const GpuContext& ctx, const PlanLayout& layout, const LocalStickData& local,
               const GpuExchangeLayout* exchange)
      : PlanLayout(layout), scale_(scale_factor()) {
    CufftZxyConfig cfg;
    cfg.device_id = ctx.device_id;
    cfg.stream = static_cast<void*>(ctx.stream);
    cfg.allocator = ctx.allocator;
    cfg.r2c = R2C;
    cfg.double_precision = std::is_same_v<T, double>;
    cfg.dim_x = dim_x_;
    cfg.dim_y = dim_y_;
    cfg.dim_z = dim_z_;
    cfg.dim_z_local = dim_z_local_;
    if (exchange) {
      init_distributed(cfg, local, *exchange);
    } else {
      init_local(cfg, local);
    }
    zxy_ = CufftZxy(cfg);
  }

  [[nodiscard]] gpu::FftBackend kind() const noexcept override { return gpu::FftBackend::cuFFT; }

  // cuFFT requires real and complex buffers alike to be aligned to the size of a complex element.
  [[nodiscard]] std::size_t dense_alignment() const noexcept override { return sizeof(Complex); }

  // ----------------------------------------------------------------------------------------------
  // Local plans: the z and xy FFTs share the stick buffer.
  // ----------------------------------------------------------------------------------------------

  // Work: the sticks, and with R2C the nominal input planes of the C2R xy FFT.
  [[nodiscard]] std::size_t sparse_to_dense_work_size() const noexcept override {
    return work_size<Complex>(zxy_.backward_z_size(), R2C ? local_freq_grid_size_ : 0);
  }

  void sparse_to_dense(const Complex* input, Space* output, Complex* work, bool scaled) override {
    WorkParts<Complex> parts(work);
    Complex* sticks = parts.take(zxy_.backward_z_size());
    Complex* planes = parts.take(R2C ? local_freq_grid_size_ : 0);
    zxy_.backward_z(input, sticks, nullptr, scale(scaled));
    zxy_.backward_xy(sticks, output, planes);
  }

  // Work: the planes (the xy FFT output, then the scratch buffer of the z FFT), the sticks and the
  // columns.
  [[nodiscard]] std::size_t dense_to_sparse_work_size() const noexcept override {
    return work_size<Complex>(forward_planes_size(), zxy_.forward_z_size(),
                              zxy_.forward_columns_size());
  }

  void dense_to_sparse(const Space* input, Complex* output, Complex* work, bool scaled) override {
    WorkParts<Complex> parts(work);
    Complex* planes = parts.take(forward_planes_size());
    Complex* sticks = parts.take(zxy_.forward_z_size());
    Complex* columns = parts.take(zxy_.forward_columns_size());
    zxy_.forward_xy(input, sticks, planes, columns);
    zxy_.forward_z(sticks, output, planes, scale(scaled));
  }

  // ----------------------------------------------------------------------------------------------
  // Distributed plans: the callbacks of the z FFTs write or read freq_buf, those of the xy FFTs
  // space_buf.
  // ----------------------------------------------------------------------------------------------

  [[nodiscard]] std::size_t backward_z_work_size() const noexcept override {
    return zxy_.backward_z_size();
  }

  void backward_z(const Complex* input, Complex* freq_buf, Complex* work, bool scaled) override {
    zxy_.backward_z(input, freq_buf, work, scale(scaled));
  }

  // Work: R2C, the nominal input planes of the C2R FFT.
  [[nodiscard]] std::size_t backward_xy_work_size() const noexcept override {
    return R2C ? local_freq_grid_size_ : 0;
  }

  void backward_xy(Complex* space_buf, Space* output, Complex* work) override {
    zxy_.backward_xy(space_buf, output, work);
  }

  // Work: the planes and the columns.
  [[nodiscard]] std::size_t forward_xy_work_size() const noexcept override {
    return work_size<Complex>(local_freq_grid_size_, zxy_.forward_columns_size());
  }

  void forward_xy(const Space* input, Complex* space_buf, Complex* work) override {
    WorkParts<Complex> parts(work);
    Complex* planes = parts.take(local_freq_grid_size_);
    Complex* columns = parts.take(zxy_.forward_columns_size());
    zxy_.forward_xy(input, space_buf, planes, columns);
  }

  [[nodiscard]] std::size_t forward_z_work_size() const noexcept override {
    return zxy_.forward_z_size();
  }

  void forward_z(Complex* freq_buf, Complex* output, Complex* work, bool scaled) override {
    zxy_.forward_z(freq_buf, output, work, scale(scaled));
  }

private:
  [[nodiscard]] double scale(bool scaled) const noexcept { return scaled ? scale_ : 1.0; }

  [[nodiscard]] std::size_t forward_planes_size() const noexcept {
    return std::max(local_freq_grid_size_, zxy_.forward_z_size());
  }

  // The [stick][dim_z] map of this rank's sticks to their input values, -1 elsewhere.
  [[nodiscard]] std::vector<std::int32_t> z_value_map(const LocalStickData& local) const {
    const auto nz = static_cast<std::size_t>(dim_z_);
    std::vector<std::int32_t> map(static_cast<std::size_t>(num_local_sticks_) * nz, -1);
    for (std::size_t k = 0; k < static_cast<std::size_t>(num_local_sticks_); ++k) {
      for (auto e = static_cast<std::size_t>(local.entry_offset[k]);
           e < static_cast<std::size_t>(local.entry_offset[k + 1]); ++e) {
        map[k * nz + static_cast<std::size_t>(local.entry_z[e])] = local.entry_value[e];
      }
    }
    return map;
  }

  // Local plans: the xy sticks are the z sticks.
  void init_local(CufftZxyConfig& cfg, const LocalStickData& local) const {
    const auto nz = static_cast<std::size_t>(dim_z_);
    const auto num_sticks = static_cast<std::size_t>(num_local_sticks_);

    cfg.fwd_xy_sticks = local.sticks_row_major;
    cfg.fwd_value_map = z_value_map(local);

    // Element range of local stick k.
    auto entries = [&](std::size_t k) {
      return std::pair<std::size_t, std::size_t>{
          static_cast<std::size_t>(local.entry_offset[k]),
          static_cast<std::size_t>(local.entry_offset[k + 1])};
    };

    std::vector<std::int64_t> bwd_sticks;
    if constexpr (!R2C) {
      bwd_sticks = cfg.fwd_xy_sticks;
      cfg.bwd_value_map = cfg.fwd_value_map;
    } else {
      // Complete the self-conjugate x planes by Hermitian symmetry. The backward sticks on these
      // planes are those with an entry after the completion, so a stick whose mirror is missing
      // gets one.
      const std::vector<IntType> sc_xs = self_conjugate_xs(dim_x_);
      std::vector<std::vector<std::int32_t>> sc_planes(
          sc_xs.size(), std::vector<std::int32_t>(static_cast<std::size_t>(dim_y_) * nz, -1));
      std::vector<std::int64_t> sticks;
      for (std::size_t k = 0; k < num_sticks; ++k) {
        const std::int64_t key = local.sticks_row_major[k];
        const auto x = static_cast<IntType>(key % dim_x_freq_);
        const auto y = static_cast<std::size_t>(key / dim_x_freq_);
        const auto it = std::find(sc_xs.begin(), sc_xs.end(), x);
        if (it == sc_xs.end()) {
          sticks.push_back(key);
          continue;
        }
        auto& plane = sc_planes[static_cast<std::size_t>(it - sc_xs.begin())];
        const auto [begin, end] = entries(k);
        for (std::size_t e = begin; e < end; ++e) {
          plane[y * nz + static_cast<std::size_t>(local.entry_z[e])] = local.entry_value[e];
        }
      }
      auto row_used = [&](const std::vector<std::int32_t>& plane, std::size_t y) {
        return std::any_of(plane.begin() + static_cast<std::ptrdiff_t>(y * nz),
                           plane.begin() + static_cast<std::ptrdiff_t>((y + 1) * nz),
                           [](std::int32_t m) { return m != -1; });
      };
      for (std::size_t p = 0; p < sc_xs.size(); ++p) {
        symmetrize_self_conjugate_plane(sc_planes[p], dim_y_, dim_z_);
        for (std::size_t y = 0; y < static_cast<std::size_t>(dim_y_); ++y) {
          if (row_used(sc_planes[p], y)) {
            sticks.push_back(static_cast<std::int64_t>(y) * dim_x_freq_ + sc_xs[p]);
          }
        }
      }
      std::sort(sticks.begin(), sticks.end());
      auto stick_of = [&](std::int64_t key) {
        return static_cast<std::size_t>(std::lower_bound(sticks.begin(), sticks.end(), key) -
                                        sticks.begin());
      };

      cfg.bwd_value_map.assign(sticks.size() * nz, -1);
      for (std::size_t k = 0; k < num_sticks; ++k) {
        const std::int64_t key = local.sticks_row_major[k];
        if (std::find(sc_xs.begin(), sc_xs.end(), static_cast<IntType>(key % dim_x_freq_)) !=
            sc_xs.end()) {
          continue;
        }
        const std::size_t s = stick_of(key);
        const auto [begin, end] = entries(k);
        for (std::size_t e = begin; e < end; ++e) {
          cfg.bwd_value_map[s * nz + static_cast<std::size_t>(local.entry_z[e])] =
              local.entry_value[e];
        }
      }
      for (std::size_t p = 0; p < sc_xs.size(); ++p) {
        for (std::size_t y = 0; y < static_cast<std::size_t>(dim_y_); ++y) {
          if (row_used(sc_planes[p], y)) {
            const std::size_t s = stick_of(static_cast<std::int64_t>(y) * dim_x_freq_ + sc_xs[p]);
            std::copy_n(sc_planes[p].begin() + static_cast<std::ptrdiff_t>(y * nz), nz,
                        cfg.bwd_value_map.begin() + static_cast<std::ptrdiff_t>(s * nz));
          }
        }
      }
      bwd_sticks = std::move(sticks);
    }

    cfg.bwd_xy_map.assign(static_cast<std::size_t>(freq_plane_size_), -1);
    for (std::size_t s = 0; s < bwd_sticks.size(); ++s) {
      cfg.bwd_xy_map[static_cast<std::size_t>(bwd_sticks[s])] = static_cast<std::int32_t>(s);
    }
  }

  // Distributed plans: the z FFT callbacks write or read freq_buf, the xy FFT callbacks space_buf
  // (see GpuExchangeLayout).
  void init_distributed(CufftZxyConfig& cfg, const LocalStickData& local,
                        const GpuExchangeLayout& exchange) const {
    const RankDistribution& ranks = exchange.ranks;
    const auto nz = static_cast<std::size_t>(dim_z_);

    // z side. R2C: the self-conjugate sticks are completed along z by Hermitian symmetry.
    cfg.fwd_value_map = z_value_map(local);
    cfg.bwd_value_map = cfg.fwd_value_map;
    if constexpr (R2C) {
      for (IntType k : self_conjugate_local_k_) {
        symmetrize_stick(cfg.bwd_value_map, k, dim_z_);
      }
    }
    // freq_buf holds the block of rank r at freq_displs[r], [stick][z - z_offsets[r]].
    cfg.z_base.resize(nz);
    cfg.z_stride.resize(nz);
    for (std::size_t r = 0; r < ranks.z_per_rank.size(); ++r) {
      for (IntType z = ranks.z_offsets[r]; z < ranks.z_offsets[r] + ranks.z_per_rank[r]; ++z) {
        cfg.z_base[static_cast<std::size_t>(z)] =
            static_cast<std::int64_t>(exchange.freq_displs[r]) + (z - ranks.z_offsets[r]);
        cfg.z_stride[static_cast<std::size_t>(z)] = ranks.z_per_rank[r];
      }
    }

    // xy side: space_buf holds the sticks of rank r at space_displs[r], [stick][dim_z_local], so
    // global stick g (in sticks_by_rank order) is at g * dim_z_local.
    for (std::size_t r = 0; r < ranks.stick_displs.size(); ++r) {
      if (static_cast<std::int64_t>(exchange.space_displs[r]) !=
          static_cast<std::int64_t>(ranks.stick_displs[r]) * dim_z_local_) {
        throw InternalError("SpFFT: unexpected exchange layout");
      }
    }
    cfg.fwd_xy_sticks = ranks.sticks_by_rank;
    cfg.bwd_xy_map.assign(static_cast<std::size_t>(freq_plane_size_), -1);
    for (IntType g = 0; g < num_global_sticks_; ++g) {
      cfg.bwd_xy_map[static_cast<std::size_t>(ranks.sticks_by_rank[static_cast<std::size_t>(g)])] =
          g;
    }
    if constexpr (R2C) {
      symmetrize_xy_map(cfg.bwd_xy_map, dim_x_, dim_y_);
    }
  }

  double scale_ = 1.0;
  CufftZxy zxy_;  // all transforms
};

}  // namespace spfft::detail
