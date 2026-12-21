// SPDX-License-Identifier: BSD-3-Clause

// Included once per Highway target by simd_fft_impl-inl.hpp.
HWY_BEFORE_NAMESPACE();

namespace spfft::detail {
namespace HWY_NAMESPACE {

template <SupportedFloat T>
void z_backward_block_kernel(const SimdFftPlanData<T>& plan, const SimdZContext<T>& ctx,
                             IntType k0_blk, IntType blk_len, const std::complex<T>* batch_in,
                             std::complex<T>* sticks_t, bool apply_scaling,
                             std::complex<T>* simd_slice, std::size_t simd_buf_stride) noexcept {
  using Vec = ComplexVec<T>;
  using Exec = SimdFftExec<T>;
  using Complex = std::complex<T>;
  constexpr IntType kV = Vec::kLanes;
  const std::size_t ld = ctx.ld_sticks;
  const IntType dim_z = plan.length();
  const std::size_t dz = static_cast<std::size_t>(dim_z);
  Complex* buf0 = simd_slice;
  Complex* buf1 = simd_slice + simd_buf_stride;
  const T scale = ctx.scale;

  for (IntType off = 0; off < blk_len; off += kV) {
    const IntType k0 = k0_blk + off;
    const IntType cnt = std::min(kV, blk_len - off);
    if (ctx.use_stick_runs) {
      for (IntType l = 0; l < cnt; ++l) {
        const IntType k = k0 + l;
        const IntType r_begin = ctx.stick_run_offset[static_cast<std::size_t>(k)];
        const IntType r_end = ctx.stick_run_offset[static_cast<std::size_t>(k) + 1];
        for (IntType r = r_begin; r < r_end; ++r) {
          prefetch_l2(batch_in + ctx.stick_runs[static_cast<std::size_t>(r)].val_start);
        }
      }
    }
    std::fill_n(buf0, dz * kV, Complex{});

    if (ctx.use_stick_runs) {
      for (IntType l = 0; l < cnt; ++l) {
        const IntType k = k0 + l;
        const IntType r_begin = ctx.stick_run_offset[static_cast<std::size_t>(k)];
        const IntType r_end = ctx.stick_run_offset[static_cast<std::size_t>(k) + 1];
        for (IntType r = r_begin; r < r_end; ++r) {
          const auto& run = ctx.stick_runs[static_cast<std::size_t>(r)];
          const Complex* src = batch_in + run.val_start;
          Complex* dst = buf0 + static_cast<std::size_t>(run.z_start) * kV + l;
          if (apply_scaling) {
            for (IntType i = 0; i < run.len; ++i) {
              dst[static_cast<std::size_t>(i) * kV] = scale * src[i];
            }
          } else {
            for (IntType i = 0; i < run.len; ++i) {
              dst[static_cast<std::size_t>(i) * kV] = src[i];
            }
          }
        }
      }
    } else {
      for (IntType l = 0; l < cnt; ++l) {
        const IntType k = k0 + l;
        const IntType e_begin = ctx.entry_offset[static_cast<std::size_t>(k)];
        const IntType e_end = ctx.entry_offset[static_cast<std::size_t>(k) + 1];
        if (apply_scaling) {
          for (IntType e = e_begin; e < e_end; ++e) {
            buf0[static_cast<std::size_t>(ctx.entry_z[static_cast<std::size_t>(e)]) * kV + l] =
                scale * batch_in[ctx.entry_value[static_cast<std::size_t>(e)]];
          }
        } else {
          for (IntType e = e_begin; e < e_end; ++e) {
            buf0[static_cast<std::size_t>(ctx.entry_z[static_cast<std::size_t>(e)]) * kV + l] =
                batch_in[ctx.entry_value[static_cast<std::size_t>(e)]];
          }
        }
      }
    }

    if (!ctx.stick_conj_copies.empty()) {
      auto it = std::lower_bound(ctx.stick_conj_copies.begin(), ctx.stick_conj_copies.end(), k0,
                                 [](const StickConjCopy& c, IntType k) { return c.k < k; });
      for (; it != ctx.stick_conj_copies.end() && it->k < k0 + cnt; ++it) {
        const IntType l = it->k - k0;
        buf0[static_cast<std::size_t>(it->dst) * kV + l] =
            std::conj(buf0[static_cast<std::size_t>(it->src) * kV + l]);
      }
    }

    if (cnt == kV || !ctx.is_distributed_exchange) {
      if (ctx.stream_sticks) {
        Exec::template execute_packed_to_strided<+1, true>(plan, buf0, buf1, sticks_t + k0, ld);
      } else {
        Exec::template execute_packed_to_strided<+1, false>(plan, buf0, buf1, sticks_t + k0, ld);
      }
    } else {
      Complex* res = Exec::template execute_packed<+1>(plan, buf0, buf1);
      for (IntType z = 0; z < dim_z; ++z) {
        Vec::load(res + static_cast<std::size_t>(z) * kV)
            .storeu_masked(sticks_t + static_cast<std::size_t>(z) * ld + k0, static_cast<int>(cnt));
      }
    }
  }
}

template <SupportedFloat T>
void z_forward_block_kernel(const SimdFftPlanData<T>& plan, const SimdZContext<T>& ctx,
                            IntType k0_blk, IntType blk_len, const std::complex<T>* sticks_t,
                            std::complex<T>* batch_out, bool apply_scaling,
                            std::complex<T>* simd_slice, std::size_t simd_buf_stride) noexcept {
  using Vec = ComplexVec<T>;
  using Exec = SimdFftExec<T>;
  using Complex = std::complex<T>;
  constexpr IntType kV = Vec::kLanes;
  const std::size_t ld = ctx.ld_sticks;
  const IntType dim_z = plan.length();
  Complex* buf0 = simd_slice;
  Complex* buf1 = simd_slice + simd_buf_stride;
  Complex* tmp = simd_slice + 2 * simd_buf_stride;
  const T scale = ctx.scale;

  for (IntType off = 0; off < blk_len; off += kV) {
    const IntType k0 = k0_blk + off;
    const IntType cnt = std::min(kV, blk_len - off);
    Complex* res = nullptr;
    // Local rows have padding, but forward packing only initializes the occupied sticks.
    // Mask the tail on every backend so unused lanes cannot raise FP exceptions.
    if (cnt == kV) {
      if (ctx.prefetch_sticks) {
        res =
            Exec::template execute_strided_to_packed<-1, true>(plan, sticks_t + k0, ld, buf0, buf1);
      } else {
        res = Exec::template execute_strided_to_packed<-1, false>(plan, sticks_t + k0, ld, buf0,
                                                                  buf1);
      }
    } else {
      for (IntType z = 0; z < dim_z; ++z) {
        Vec::loadu_masked(sticks_t + static_cast<std::size_t>(z) * ld + k0, static_cast<int>(cnt))
            .store(buf0 + static_cast<std::size_t>(z) * kV);
      }
      res = Exec::template execute_packed<-1>(plan, buf0, buf1);
    }

    if (ctx.use_stick_runs) {
      for (IntType l = 0; l < cnt; ++l) {
        const IntType k = k0 + l;
        const IntType r_begin = ctx.stick_run_offset[static_cast<std::size_t>(k)];
        const IntType r_end = ctx.stick_run_offset[static_cast<std::size_t>(k) + 1];
        for (IntType r = r_begin; r < r_end; ++r) {
          const auto& run = ctx.stick_runs[static_cast<std::size_t>(r)];
          const Complex* src = res + static_cast<std::size_t>(run.z_start) * kV + l;
          Complex* dst = batch_out + run.val_start;
          if (ctx.stream_sparse_out && run.len >= kV * 2) {
            if (apply_scaling) {
              for (IntType i = 0; i < run.len; ++i) {
                tmp[i] = scale * src[static_cast<std::size_t>(i) * kV];
              }
            } else {
              for (IntType i = 0; i < run.len; ++i) {
                tmp[i] = src[static_cast<std::size_t>(i) * kV];
              }
            }
            stream_copy_wide(dst, tmp, static_cast<std::size_t>(run.len));
          } else if (apply_scaling) {
            for (IntType i = 0; i < run.len; ++i) {
              dst[i] = scale * src[static_cast<std::size_t>(i) * kV];
            }
          } else {
            for (IntType i = 0; i < run.len; ++i) {
              dst[i] = src[static_cast<std::size_t>(i) * kV];
            }
          }
        }
      }
    } else {
      for (IntType l = 0; l < cnt; ++l) {
        const IntType k = k0 + l;
        const IntType e_begin = ctx.entry_offset[static_cast<std::size_t>(k)];
        const IntType e_end = ctx.entry_offset[static_cast<std::size_t>(k) + 1];
        if (apply_scaling) {
          for (IntType e = e_begin; e < e_end; ++e) {
            batch_out[ctx.entry_value[static_cast<std::size_t>(e)]] =
                scale *
                res[static_cast<std::size_t>(ctx.entry_z[static_cast<std::size_t>(e)]) * kV + l];
          }
        } else {
          for (IntType e = e_begin; e < e_end; ++e) {
            batch_out[ctx.entry_value[static_cast<std::size_t>(e)]] =
                res[static_cast<std::size_t>(ctx.entry_z[static_cast<std::size_t>(e)]) * kV + l];
          }
        }
      }
    }
  }
}

}  // namespace HWY_NAMESPACE
}  // namespace spfft::detail

HWY_AFTER_NAMESPACE();
