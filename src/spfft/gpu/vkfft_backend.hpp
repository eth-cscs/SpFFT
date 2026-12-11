// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// VkFFT backend: the sparse data is scattered into (gathered from) the dense grid by the kernels of
// gpu/kernels.cu, and VkFFT transforms the grid with zero padding of the unused blocks. Local plans
// run one 3D FFT; distributed plans a z FFT over the sticks and an xy FFT over the planes, with
// pack and unpack kernels around the exchange.

#include <spfft/config.h>

#include <spfft/exceptions.hpp>
#include <spfft/gpu.hpp>
#include <spfft/types.hpp>

#include "spfft/gpu/backend.hpp"
#include "spfft/gpu/buffer.hpp"
#include "spfft/gpu/kernels.hpp"
#include "spfft/gpu/runtime.hpp"
#include "spfft/gpu/stick_maps.hpp"
#include "spfft/gpu/types.hpp"
#include "spfft/gpu/vkfft.hpp"
#include "spfft/layout.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

namespace spfft::detail {

template <SupportedFloat T, bool R2C>
class VkfftBackend final : public GpuFftBackend<T, R2C>, private PlanLayout {
public:
  using typename GpuFftBackend<T, R2C>::Complex;
  using typename GpuFftBackend<T, R2C>::Space;

  VkfftBackend(const GpuContext& ctx, const PlanLayout& layout, const LocalStickData& local,
               const GpuExchangeLayout* exchange)
      : PlanLayout(layout), ctx_(ctx), scale_(static_cast<T>(scale_factor())) {
    if (exchange) {
      init_distributed(local, *exchange);
    } else {
      init_local(local);
    }
  }

  [[nodiscard]] gpu::FftBackend kind() const noexcept override { return gpu::FftBackend::VkFFT; }

  // The kernels access complex dense data as float2 / double2, of alignment 2 * sizeof(T). VkFFT
  // accesses real data as single elements (VkfftApp avoids its bigSequenceEvenR2C algorithm, which
  // reads pairs of reals as one complex value).
  [[nodiscard]] std::size_t dense_alignment() const noexcept override {
    return R2C ? sizeof(T) : 2 * sizeof(T);
  }

  // ----------------------------------------------------------------------------------------------
  // Local plans
  // ----------------------------------------------------------------------------------------------

  [[nodiscard]] std::size_t sparse_to_dense_work_size() const noexcept override {
    return R2C ? local_freq_grid_size_ : 0;
  }

  void sparse_to_dense(const Complex* input, Space* output, Complex* work, bool scaled) override {
    if constexpr (!R2C) {
      // Fill and FFT in place on the output.
      gpu_kernels::launch_fill_box<T>(ax_bwd_, ay_bwd_, az_bwd_, box_map_.data(), input, output,
                                      scaled, scale_, stream());
      if (app_bwd_) {
        app_bwd_.execute(output);
      }
    } else {
      gpu_kernels::launch_fill_box<T>(ax_bwd_, ay_bwd_, az_bwd_, box_map_.data(), input, work,
                                      scaled, scale_, stream());
      if (r2c_unit_x()) {
        if (app_bwd_) {
          app_bwd_.execute(work);
        }
        gpu_kernels::launch_complex_to_real<T>(local_grid_size_, work, output, stream());
      } else {
        app_bwd_.execute(work, nullptr, output);
      }
    }
  }

  [[nodiscard]] std::size_t dense_to_sparse_work_size() const noexcept override {
    return (R2C || app_fwd_) ? local_freq_grid_size_ : 0;
  }

  void dense_to_sparse(const Space* input, Complex* output, Complex* work, bool scaled) override {
    // VkFFT reads but does not write the input buffer of out-of-place transforms.
    const Complex* freq = work;
    if constexpr (R2C) {
      if (r2c_unit_x()) {
        gpu_kernels::launch_real_to_complex<T>(local_grid_size_, input, work, stream());
        if (app_fwd_) {
          app_fwd_.execute(work);
        }
      } else {
        app_fwd_.execute(work, const_cast<Space*>(input), nullptr);
      }
    } else {
      if (app_fwd_) {
        app_fwd_.execute(work, const_cast<Complex*>(input), nullptr);
      } else {
        freq = input;  // 1x1x1 grid
      }
    }
    gpu_kernels::launch_compress_box<T>(ax_bwd_, ay_bwd_, az_bwd_, box_map_.data(), freq, output,
                                        scaled, scale_, stream());
  }

  // ----------------------------------------------------------------------------------------------
  // Distributed plans
  // ----------------------------------------------------------------------------------------------

  [[nodiscard]] std::size_t backward_z_work_size() const noexcept override {
    return z_fused_.ok ? 0 : num_sticks_elems();
  }

  void backward_z(const Complex* input, Complex* freq_buf, Complex* work, bool scaled) override {
    if (z_fused_.ok) {
      gpu_kernels::launch_backward_z_fused<T>(
          az_bwd_, num_local_sticks_, z_fused_.factors, stick_map_.data(), z_twiddles_.data(),
          z_dest_base_.data(), z_dest_stride_.data(), input, freq_buf, scaled, scale_, stream());
      return;
    }
    gpu_kernels::launch_fill_sticks<T>(az_bwd_, num_local_sticks_, stick_map_.data(), input, work,
                                       scaled, scale_, stream());
    if (app_z_bwd_) {
      app_z_bwd_.execute(work);
    }
    gpu_kernels::launch_pack_backward<T>(comm_size_, max_num_xy_planes_, num_xy_planes_gpu_.data(),
                                         xy_plane_offsets_gpu_.data(), num_local_sticks_, dim_z_,
                                         work, freq_buf, stream());
  }

  [[nodiscard]] std::size_t backward_xy_work_size() const noexcept override {
    return R2C ? local_freq_grid_size_ : 0;
  }

  void backward_xy(Complex* space_buf, Space* output, Complex* work) override {
    if constexpr (!R2C) {
      gpu_kernels::launch_unpack_box<T>(ax_bwd_, ay_bwd_, dim_z_local_, xy_map_.data(), space_buf,
                                        output, stream());
      if (app_xy_bwd_) {
        app_xy_bwd_.execute(output);
      }
    } else {
      gpu_kernels::launch_unpack_box<T>(ax_bwd_, ay_bwd_, dim_z_local_, xy_map_.data(), space_buf,
                                        work, stream());
      if (r2c_unit_x()) {
        if (app_xy_bwd_) {
          app_xy_bwd_.execute(work);
        }
        gpu_kernels::launch_complex_to_real<T>(local_grid_size_, work, output, stream());
      } else {
        app_xy_bwd_.execute(work, nullptr, output);
      }
    }
  }

  [[nodiscard]] std::size_t forward_xy_work_size() const noexcept override {
    return (R2C || app_xy_fwd_) ? local_freq_grid_size_ : 0;
  }

  void forward_xy(const Space* input, Complex* space_buf, Complex* work) override {
    const Complex* planes = work;
    if constexpr (R2C) {
      if (r2c_unit_x()) {
        gpu_kernels::launch_real_to_complex<T>(local_grid_size_, input, work, stream());
        if (app_xy_fwd_) {
          app_xy_fwd_.execute(work);
        }
      } else {
        app_xy_fwd_.execute(work, const_cast<Space*>(input), nullptr);
      }
    } else {
      if (app_xy_fwd_) {
        app_xy_fwd_.execute(work, const_cast<Complex*>(input), nullptr);
      } else {
        planes = input;  // 1x1 planes
      }
    }
    gpu_kernels::launch_pack_box<T>(ax_bwd_, ay_bwd_, dim_z_local_, xy_map_.data(), planes,
                                    space_buf, stream());
  }

  [[nodiscard]] std::size_t forward_z_work_size() const noexcept override {
    return num_sticks_elems();
  }

  void forward_z(Complex* freq_buf, Complex* output, Complex* work, bool scaled) override {
    gpu_kernels::launch_unpack_forward<T>(comm_size_, max_num_xy_planes_, num_xy_planes_gpu_.data(),
                                          xy_plane_offsets_gpu_.data(), num_local_sticks_, dim_z_,
                                          freq_buf, work, stream());
    if (app_z_fwd_) {
      app_z_fwd_.execute(work);
    }
    gpu_kernels::launch_compress<T>(num_local_elements_, grid_index_.data(), work, output, scaled,
                                    scale_, stream());
  }

private:
  [[nodiscard]] void* stream() const noexcept { return static_cast<void*>(ctx_.stream); }

  // R2C with dim_x == 1 runs as C2C on y and z, with conversion kernels.
  [[nodiscard]] bool r2c_unit_x() const noexcept { return R2C && dim_x_ == 1; }

  [[nodiscard]] std::size_t num_sticks_elems() const noexcept {
    return static_cast<std::size_t>(num_local_sticks_) * static_cast<std::size_t>(dim_z_);
  }

  // The VkFFT configuration common to all plans.
  // VkFFT coalescedMemory of local plans: 128 bytes (instead of the default 32) makes single
  // precision transforms on 384^3 and 512^3 grids 10-20% faster on an RTX 4070 Ti SUPER, and does
  // not change the smaller ones. Double precision stays at the default (128 bytes is up to 10%
  // slower there), as do ROCm builds and distributed plans, which were not measured.
#ifdef SPFFT_CUDA
  static constexpr std::uint64_t kLocalCoalescedMemory = std::is_same_v<T, float> ? 128 : 0;
#else
  static constexpr std::uint64_t kLocalCoalescedMemory = 0;
#endif

  // Strided batch alignment of the 3D and xy plans: the strided z and y passes run 10-20% faster
  // on a GH200 in double precision where VkFFT batches 64-byte multiples of x columns per block
  // instead of the 3 (540^3) or 11 (90^3) columns it picks for some sizes. Single precision local
  // plans batch 128 bytes (kLocalCoalescedMemory), which is already aligned. Not measured on ROCm.
#ifdef SPFFT_CUDA
  static constexpr std::uint64_t kStridedBatchAlignment = 64;
#else
  static constexpr std::uint64_t kStridedBatchAlignment = 0;
#endif

  [[nodiscard]] VkfftConfig base_config(bool inverse) const {
    VkfftConfig cfg;
    cfg.device_id = ctx_.device_id;
    cfg.stream = static_cast<void*>(ctx_.stream);
    cfg.double_precision = std::is_same_v<T, double>;
    cfg.inverse = inverse;
    cfg.frequency_zero_padding = true;
    return cfg;
  }

  // A 3D FFT of local_z planes (local plans: the 3D FFT of the grid; distributed plans: the xy
  // FFTs of this rank's planes, omitting z). The frequency data has the packed layout of the R2C
  // output; with R2C, the backward transform writes and the forward transform reads the real data
  // from a buffer of its own.
  [[nodiscard]] VkfftConfig grid_config(bool inverse, IntType local_z, bool omit_z,
                                        std::array<ZeroBlock, 3> zeropad) const {
    const bool use_r2c = R2C && !r2c_unit_x();
    VkfftConfig cfg = base_config(inverse);
    cfg.fft_dim = 3;
    cfg.size = {static_cast<std::uint64_t>(dim_x_), static_cast<std::uint64_t>(dim_y_),
                static_cast<std::uint64_t>(local_z)};
    cfg.omit_dimension = {false, false, omit_z};
    cfg.perform_r2c = use_r2c;
    cfg.buffer_bytes = static_cast<std::uint64_t>(local_freq_grid_size_) * sizeof(Complex);
    cfg.zeropad = zeropad;
    const std::array<std::uint64_t, 3> freq_stride = {
        static_cast<std::uint64_t>(dim_x_freq_), static_cast<std::uint64_t>(freq_plane_size_),
        static_cast<std::uint64_t>(local_freq_grid_size_)};
    const std::array<std::uint64_t, 3> space_stride = {
        static_cast<std::uint64_t>(dim_x_), static_cast<std::uint64_t>(plane_size_),
        static_cast<std::uint64_t>(local_grid_size_)};
    const std::uint64_t space_bytes = static_cast<std::uint64_t>(local_grid_size_) * sizeof(Space);
    if (use_r2c) {
      cfg.buffer_stride = freq_stride;
    }
    if (inverse) {
      if (use_r2c) {
        cfg.is_output_formatted = true;
        cfg.output_buffer_bytes = space_bytes;
        cfg.output_buffer_stride = space_stride;
      }
    } else if (!r2c_unit_x()) {
      cfg.is_input_formatted = true;
      cfg.input_buffer_bytes = space_bytes;
      if (use_r2c) {
        cfg.input_buffer_stride = space_stride;
      }
    }
    return cfg;
  }

  void init_local(const LocalStickData& local) {
    // Prepare element -> (stick, z) mappings and mark used coordinates for forward zero blocks.
    std::vector<std::int32_t> elem_stick(static_cast<std::size_t>(num_local_elements_));
    std::vector<std::int32_t> elem_z(static_cast<std::size_t>(num_local_elements_));
    std::vector<char> used_fwd_x(static_cast<std::size_t>(dim_x_freq_), 0);
    std::vector<char> used_fwd_y(static_cast<std::size_t>(dim_y_), 0);
    std::vector<char> used_fwd_z(static_cast<std::size_t>(dim_z_), 0);

    // R2C: element maps of the self-conjugate x planes [y][z], completed by Hermitian symmetry.
    std::vector<IntType> sc_xs;
    std::vector<std::vector<std::int32_t>> sc_planes;
    if constexpr (R2C) {
      sc_xs = self_conjugate_xs(dim_x_);
      sc_planes.assign(sc_xs.size(), std::vector<std::int32_t>(static_cast<std::size_t>(dim_y_) *
                                                                   static_cast<std::size_t>(dim_z_),
                                                               -1));
    }

    for (IntType k = 0; k < num_local_sticks_; ++k) {
      const std::int64_t xy = local.sticks_row_major[static_cast<std::size_t>(k)];
      const IntType y = static_cast<IntType>(xy / dim_x_freq_);
      const IntType x = static_cast<IntType>(xy - static_cast<std::int64_t>(y) * dim_x_freq_);
      used_fwd_x[static_cast<std::size_t>(x)] = 1;
      used_fwd_y[static_cast<std::size_t>(y)] = 1;

      const IntType begin = local.entry_offset[static_cast<std::size_t>(k)];
      const IntType end = local.entry_offset[static_cast<std::size_t>(k) + 1];
      for (IntType e = begin; e < end; ++e) {
        const IntType val_idx = local.entry_value[static_cast<std::size_t>(e)];
        const IntType z = local.entry_z[static_cast<std::size_t>(e)];
        elem_stick[static_cast<std::size_t>(val_idx)] = k;
        elem_z[static_cast<std::size_t>(val_idx)] = z;
        used_fwd_z[static_cast<std::size_t>(z)] = 1;
        if constexpr (R2C) {
          for (std::size_t p = 0; p < sc_xs.size(); ++p) {
            if (x == sc_xs[p]) {
              sc_planes[p][static_cast<std::size_t>(y) * static_cast<std::size_t>(dim_z_) +
                           static_cast<std::size_t>(z)] = val_idx;
            }
          }
        }
      }
    }

    std::vector<char> used_bwd_x = used_fwd_x;
    std::vector<char> used_bwd_y = used_fwd_y;
    std::vector<char> used_bwd_z = used_fwd_z;

    if constexpr (R2C) {
      for (std::size_t p = 0; p < sc_xs.size(); ++p) {
        symmetrize_self_conjugate_plane(sc_planes[p], dim_y_, dim_z_);
        for (IntType y = 0; y < dim_y_; ++y) {
          const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(dim_z_);
          for (IntType z = 0; z < dim_z_; ++z) {
            if (sc_planes[p][row + static_cast<std::size_t>(z)] != -1) {
              used_bwd_x[static_cast<std::size_t>(sc_xs[p])] = 1;
              used_bwd_y[static_cast<std::size_t>(y)] = 1;
              used_bwd_z[static_cast<std::size_t>(z)] = 1;
            }
          }
        }
      }
    }

    const std::array<ZeroBlock, 3> zb_bwd = {
        find_zero_block(dim_x_freq_, used_bwd_x),
        find_zero_block(dim_y_, used_bwd_y),
        find_zero_block(dim_z_, used_bwd_z),
    };
    const std::array<ZeroBlock, 3> zb_fwd = {
        find_zero_block(dim_x_freq_, used_fwd_x),
        find_zero_block(dim_y_, used_fwd_y),
        find_zero_block(dim_z_, used_fwd_z),
    };

    ax_bwd_ = make_box_axis(dim_x_freq_, zb_bwd[0]);
    ay_bwd_ = make_box_axis(dim_y_, zb_bwd[1]);
    az_bwd_ = make_box_axis(dim_z_, zb_bwd[2]);

    const std::size_t box_size = static_cast<std::size_t>(ax_bwd_.nb) *
                                 static_cast<std::size_t>(ay_bwd_.nb) *
                                 static_cast<std::size_t>(az_bwd_.nb);

    // Upload temporary element indexing to build box_map_ on the GPU.
    GpuBuffer<std::int32_t> elem_stick_gpu = ctx_.alloc_gpu<std::int32_t>(elem_stick.size());
    GpuBuffer<std::int32_t> elem_z_gpu = ctx_.alloc_gpu<std::int32_t>(elem_z.size());
    GpuBuffer<std::int64_t> sticks_gpu =
        ctx_.alloc_gpu<std::int64_t>(local.sticks_row_major.size());
    // The copies below read the host vectors above.
    GpuStreamSyncGuard uploads(ctx_.stream);
    gpu_memcpy_async(elem_stick_gpu.data(), elem_stick.data(), elem_stick_gpu.bytes(), kMemcpyH2D,
                     ctx_.stream);
    gpu_memcpy_async(elem_z_gpu.data(), elem_z.data(), elem_z_gpu.bytes(), kMemcpyH2D, ctx_.stream);
    gpu_memcpy_async(sticks_gpu.data(), local.sticks_row_major.data(), sticks_gpu.bytes(),
                     kMemcpyH2D, ctx_.stream);

    box_map_ = ctx_.alloc_gpu<std::int32_t>(box_size);
    gpu_memset_async(box_map_.data(), 0xff, box_map_.bytes(), ctx_.stream);
    // The self-conjugate planes are written separately below, so the scatter skips them.
    const std::int32_t skip_x0 = sc_xs.size() > 0 ? sc_xs[0] : -1;
    const std::int32_t skip_x1 = sc_xs.size() > 1 ? sc_xs[1] : -1;
    gpu_kernels::launch_scatter_box_map(
        num_local_elements_, elem_stick_gpu.data(), elem_z_gpu.data(), sticks_gpu.data(),
        dim_x_freq_, ax_bwd_, ay_bwd_, az_bwd_, skip_x0, skip_x1, box_map_.data(), stream());

    if constexpr (R2C) {
      for (std::size_t p = 0; p < sc_xs.size(); ++p) {
        // A plane without entries is outside the box or already all -1 there.
        if (!used_bwd_x[static_cast<std::size_t>(sc_xs[p])]) {
          continue;
        }
        GpuBuffer<std::int32_t> plane_gpu = ctx_.alloc_gpu<std::int32_t>(sc_planes[p].size());
        gpu_memcpy_async(plane_gpu.data(), sc_planes[p].data(), plane_gpu.bytes(), kMemcpyH2D,
                         ctx_.stream);
        gpu_kernels::launch_write_x_plane(ax_bwd_, ay_bwd_, az_bwd_, dim_z_, sc_xs[p],
                                          plane_gpu.data(), box_map_.data(), stream());
        gpu_stream_synchronize(ctx_.stream);
      }
    }

    uploads.synchronize();

    // 3D FFT plans, skipping a 1x1x1 grid (R2C with dim_x == 1 runs as C2C on y and z).
    const bool need_fft = r2c_unit_x() ? ((dim_y_ > 1) || (dim_z_ > 1))
                                       : ((dim_x_ > 1) || (dim_y_ > 1) || (dim_z_ > 1));
    if (need_fft) {
      VkfftConfig cfg_bwd = grid_config(true, dim_z_, false, zb_bwd);
      VkfftConfig cfg_fwd = grid_config(false, dim_z_, false, zb_fwd);
      cfg_bwd.coalesced_memory = kLocalCoalescedMemory;
      cfg_fwd.coalesced_memory = kLocalCoalescedMemory;
      cfg_bwd.strided_batch_alignment = kStridedBatchAlignment;
      cfg_fwd.strided_batch_alignment = kStridedBatchAlignment;
      app_bwd_ = VkfftApp(cfg_bwd);
      app_fwd_ = VkfftApp(cfg_fwd);
    }
  }

  void init_distributed(const LocalStickData& local, const GpuExchangeLayout& exchange) {
    const RankDistribution& ranks = exchange.ranks;
    comm_size_ = static_cast<IntType>(ranks.stick_counts.size());
    max_num_xy_planes_ = *std::max_element(ranks.z_per_rank.begin(), ranks.z_per_rank.end());

    num_xy_planes_gpu_ = ctx_.alloc_gpu<std::int32_t>(ranks.z_per_rank.size());
    xy_plane_offsets_gpu_ = ctx_.alloc_gpu<std::int32_t>(ranks.z_offsets.size());
    // The plan's setup owning ranks may be destroyed when this constructor throws.
    GpuStreamSyncGuard uploads(ctx_.stream);
    gpu_memcpy_async(num_xy_planes_gpu_.data(), ranks.z_per_rank.data(), num_xy_planes_gpu_.bytes(),
                     kMemcpyH2D, ctx_.stream);
    gpu_memcpy_async(xy_plane_offsets_gpu_.data(), ranks.z_offsets.data(),
                     xy_plane_offsets_gpu_.bytes(), kMemcpyH2D, ctx_.stream);

    init_z_sticks(local, ranks);
    init_xy_planes(ranks.sticks_by_rank);
    uploads.synchronize();
  }

  // Distributed plans: the z sticks of this rank and the 1D z FFT plans.
  void init_z_sticks(const LocalStickData& local, const RankDistribution& ranks) {
    if (num_local_sticks_ == 0) {
      return;
    }
    init_z_fused(ranks);
    std::vector<std::int32_t> z_map(
        static_cast<std::size_t>(num_local_sticks_) * static_cast<std::size_t>(dim_z_), -1);
    std::vector<std::int64_t> val_indices(static_cast<std::size_t>(num_local_elements_));

    for (IntType k = 0; k < num_local_sticks_; ++k) {
      const std::size_t stick_base = static_cast<std::size_t>(k) * static_cast<std::size_t>(dim_z_);
      const IntType begin = local.entry_offset[static_cast<std::size_t>(k)];
      const IntType end = local.entry_offset[static_cast<std::size_t>(k) + 1];
      for (IntType e = begin; e < end; ++e) {
        const IntType val_idx = local.entry_value[static_cast<std::size_t>(e)];
        const IntType z = local.entry_z[static_cast<std::size_t>(e)];
        z_map[stick_base + static_cast<std::size_t>(z)] = val_idx;
        val_indices[static_cast<std::size_t>(val_idx)] =
            static_cast<std::int64_t>(stick_base + static_cast<std::size_t>(z));
      }
    }

    const ZeroBlock z_block_fwd = find_zero_block(dim_z_, used_inner(z_map, dim_z_));
    if constexpr (R2C) {
      for (IntType k : self_conjugate_local_k_) {
        symmetrize_stick(z_map, k, dim_z_);
      }
    }
    const ZeroBlock z_block_bwd = find_zero_block(dim_z_, used_inner(z_map, dim_z_));
    az_bwd_ = make_box_axis(dim_z_, z_block_bwd);

    std::vector<std::int32_t> stick_box(static_cast<std::size_t>(num_local_sticks_) *
                                        static_cast<std::size_t>(az_bwd_.nb));
    for (IntType s = 0; s < num_local_sticks_; ++s) {
      const std::size_t src_row = static_cast<std::size_t>(s) * static_cast<std::size_t>(dim_z_);
      const std::size_t dst_row =
          static_cast<std::size_t>(s) * static_cast<std::size_t>(az_bwd_.nb);
      for (IntType bz = 0; bz < az_bwd_.nb; ++bz) {
        stick_box[dst_row + static_cast<std::size_t>(bz)] =
            z_map[src_row + static_cast<std::size_t>(az_bwd_.storage(bz))];
      }
    }

    stick_map_ = ctx_.alloc_gpu<std::int32_t>(stick_box.size());
    grid_index_ = ctx_.alloc_gpu<std::int64_t>(val_indices.size());
    {
      GpuStreamSyncGuard uploads(ctx_.stream);
      gpu_memcpy_async(stick_map_.data(), stick_box.data(), stick_map_.bytes(), kMemcpyH2D,
                       ctx_.stream);
      gpu_memcpy_async(grid_index_.data(), val_indices.data(), grid_index_.bytes(), kMemcpyH2D,
                       ctx_.stream);
      uploads.synchronize();
    }

    if (dim_z_ > 1) {
      auto make_z_cfg = [&](bool inverse, ZeroBlock zb) {
        VkfftConfig cfg = base_config(inverse);
        cfg.fft_dim = 2;
        cfg.size = {static_cast<std::uint64_t>(dim_z_),
                    static_cast<std::uint64_t>(num_local_sticks_), 1};
        cfg.omit_dimension = {false, true, false};
        cfg.buffer_bytes = static_cast<std::uint64_t>(num_sticks_elems()) * sizeof(Complex);
        cfg.zeropad = {zb, {}, {}};
        return cfg;
      };
      if (!z_fused_.ok) {
        app_z_bwd_ = VkfftApp(make_z_cfg(true, z_block_bwd));
      }
      app_z_fwd_ = VkfftApp(make_z_cfg(false, z_block_fwd));
    }
  }

  // Distributed backward z stage in one kernel (launch_backward_z_fused) where the z FFT has a
  // supported factorization and its sticks fit in the shared memory of a block on this device:
  // fill, z FFT and pack of the exchange buffer, instead of a fill kernel, a VkFFT plan and a
  // pack kernel.
  void init_z_fused(const RankDistribution& ranks) {
    z_fused_ = gpu_kernels::stick_fft_plan(dim_z_, sizeof(Complex),
                                           gpu_max_shared_memory_per_block(ctx_.device_id));
    if (!z_fused_.ok) {
      return;
    }
    // exp(2 pi i m / dim_z), computed in long double.
    std::vector<Complex> twiddles(static_cast<std::size_t>(dim_z_));
    const long double two_pi = 6.283185307179586476925286766559005768L;
    for (IntType m = 0; m < dim_z_; ++m) {
      const long double a = two_pi * static_cast<long double>(m) / static_cast<long double>(dim_z_);
      twiddles[static_cast<std::size_t>(m)] =
          Complex(static_cast<T>(std::cos(a)), static_cast<T>(std::sin(a)));
    }
    // Plane z of rank r goes to the block of r (after the blocks of the ranks before, each
    // num_local_sticks * planes of the rank long), at stick * planes + (z - first plane of r).
    std::vector<std::int64_t> dest_base(static_cast<std::size_t>(dim_z_));
    std::vector<std::int32_t> dest_stride(static_cast<std::size_t>(dim_z_));
    std::int64_t block = 0;
    for (std::size_t r = 0; r < ranks.z_per_rank.size(); ++r) {
      const IntType planes = ranks.z_per_rank[r];
      const IntType first = ranks.z_offsets[r];
      for (IntType z = first; z < first + planes; ++z) {
        dest_base[static_cast<std::size_t>(z)] = block - first;
        dest_stride[static_cast<std::size_t>(z)] = static_cast<std::int32_t>(planes);
      }
      block += static_cast<std::int64_t>(planes) * num_local_sticks_;
    }
    z_twiddles_ = ctx_.alloc_gpu<Complex>(twiddles.size());
    z_dest_base_ = ctx_.alloc_gpu<std::int64_t>(dest_base.size());
    z_dest_stride_ = ctx_.alloc_gpu<std::int32_t>(dest_stride.size());
    GpuStreamSyncGuard uploads(ctx_.stream);
    gpu_memcpy_async(z_twiddles_.data(), twiddles.data(), z_twiddles_.bytes(), kMemcpyH2D,
                     ctx_.stream);
    gpu_memcpy_async(z_dest_base_.data(), dest_base.data(), z_dest_base_.bytes(), kMemcpyH2D,
                     ctx_.stream);
    gpu_memcpy_async(z_dest_stride_.data(), dest_stride.data(), z_dest_stride_.bytes(), kMemcpyH2D,
                     ctx_.stream);
    uploads.synchronize();
  }

  // Distributed plans: the xy planes of this rank and the 2D xy FFT plans.
  void init_xy_planes(const std::vector<std::int64_t>& sticks_by_rank) {
    if (dim_z_local_ == 0) {
      return;
    }
    std::vector<std::int32_t> xy_map(freq_plane_size_, -1);
    for (IntType g = 0; g < num_global_sticks_; ++g) {
      xy_map[static_cast<std::size_t>(sticks_by_rank[static_cast<std::size_t>(g)])] = g;
    }

    auto compute_xy_blocks = [&](const std::vector<std::int32_t>& m) {
      std::vector<char> used_y(static_cast<std::size_t>(dim_y_), 0);
      for (std::size_t i = 0; i < m.size(); ++i) {
        if (m[i] != -1) {
          used_y[i / static_cast<std::size_t>(dim_x_freq_)] = 1;
        }
      }
      return std::pair<ZeroBlock, ZeroBlock>{
          find_zero_block(dim_x_freq_, used_inner(m, dim_x_freq_)),
          find_zero_block(dim_y_, used_y)};
    };

    const auto [x_block_fwd, y_block_fwd] = compute_xy_blocks(xy_map);
    if constexpr (R2C) {
      symmetrize_xy_map(xy_map, dim_x_, dim_y_);
    }
    const auto [x_block_bwd, y_block_bwd] = compute_xy_blocks(xy_map);
    ax_bwd_ = make_box_axis(dim_x_freq_, x_block_bwd);
    ay_bwd_ = make_box_axis(dim_y_, y_block_bwd);

    std::vector<std::int32_t> xy_box(static_cast<std::size_t>(ay_bwd_.nb) *
                                     static_cast<std::size_t>(ax_bwd_.nb));
    for (IntType by = 0; by < ay_bwd_.nb; ++by) {
      const std::size_t src_row =
          static_cast<std::size_t>(ay_bwd_.storage(by)) * static_cast<std::size_t>(dim_x_freq_);
      const std::size_t dst_row =
          static_cast<std::size_t>(by) * static_cast<std::size_t>(ax_bwd_.nb);
      for (IntType bx = 0; bx < ax_bwd_.nb; ++bx) {
        xy_box[dst_row + static_cast<std::size_t>(bx)] =
            xy_map[src_row + static_cast<std::size_t>(ax_bwd_.storage(bx))];
      }
    }

    xy_map_ = ctx_.alloc_gpu<std::int32_t>(xy_box.size());
    {
      GpuStreamSyncGuard uploads(ctx_.stream);
      gpu_memcpy_async(xy_map_.data(), xy_box.data(), xy_map_.bytes(), kMemcpyH2D, ctx_.stream);
      uploads.synchronize();
    }

    const bool need_xy_fft = r2c_unit_x() ? (dim_y_ > 1) : ((dim_x_ > 1) || (dim_y_ > 1));
    if (need_xy_fft) {
      VkfftConfig cfg_bwd = grid_config(true, dim_z_local_, true, {x_block_bwd, y_block_bwd, {}});
      VkfftConfig cfg_fwd = grid_config(false, dim_z_local_, true, {x_block_fwd, y_block_fwd, {}});
      cfg_bwd.strided_batch_alignment = kStridedBatchAlignment;
      cfg_fwd.strided_batch_alignment = kStridedBatchAlignment;
      app_xy_bwd_ = VkfftApp(cfg_bwd);
      app_xy_fwd_ = VkfftApp(cfg_fwd);
    }
  }

  GpuContext ctx_;
  T scale_ = T{1};

  // Box axes of the backward fill / unpack kernels.
  BoxAxis ax_bwd_{};
  BoxAxis ay_bwd_{};
  BoxAxis az_bwd_{};

  // Index maps.
  GpuBuffer<std::int32_t> box_map_;     // local (element map of the box)
  GpuBuffer<std::int64_t> grid_index_;  // distributed forward (value -> stick offset)
  GpuBuffer<std::int32_t> stick_map_;   // distributed backward z sticks
  GpuBuffer<std::int32_t> xy_map_;      // distributed xy planes (stick of each box entry)

  // Distributed backward z stage fused into one kernel (init_z_fused).
  gpu_kernels::StickFftPlan z_fused_;
  GpuBuffer<Complex> z_twiddles_;
  GpuBuffer<std::int64_t> z_dest_base_;
  GpuBuffer<std::int32_t> z_dest_stride_;

  // Distributed plans: exchange layout of the pack and unpack kernels.
  IntType comm_size_ = 0;
  IntType max_num_xy_planes_ = 0;
  GpuBuffer<std::int32_t> num_xy_planes_gpu_;
  GpuBuffer<std::int32_t> xy_plane_offsets_gpu_;

  // VkFFT applications.
  VkfftApp app_bwd_;     // local 3D backward
  VkfftApp app_fwd_;     // local 3D forward
  VkfftApp app_z_bwd_;   // distributed 1D z backward
  VkfftApp app_z_fwd_;   // distributed 1D z forward
  VkfftApp app_xy_bwd_;  // distributed 2D xy backward
  VkfftApp app_xy_fwd_;  // distributed 2D xy forward
};

}  // namespace spfft::detail
