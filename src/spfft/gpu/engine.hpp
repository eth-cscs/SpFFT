// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Entry point of the GPU backend for host code. Like gpu/memory.hpp, this header includes no GPU
// runtime headers: GpuPlan is only defined in GPU sources, and GpuEngine forwards to it.

#include <spfft/communicator.hpp>
#include <spfft/options.hpp>
#include <spfft/types.hpp>

#include "spfft/layout.hpp"

#include <complex>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>

namespace spfft::detail {

template <SupportedFloat T, bool R2C>
class GpuPlan;

// True if at least one GPU device is available.
[[nodiscard]] bool has_gpu_device() noexcept;

// GPU engine of Plan3DSparseC2C (R2C = false) and Plan3DSparseR2C (R2C = true). Owns a GpuPlan
// and copies its layout, so the layout getters need no call into GPU code.
template <SupportedFloat T, bool R2C>
class GpuEngine : public PlanLayout {
public:
  using Complex = std::complex<T>;
  using Space = std::conditional_t<R2C, T, Complex>;

  GpuEngine(IntType dim_x, IntType dim_y, IntType dim_z, std::span<const IntType> indices,
            const Options& opts);

  GpuEngine(PlanSetup setup, const Options& opts);

  ~GpuEngine();

  GpuEngine(const GpuEngine&) = delete;
  GpuEngine& operator=(const GpuEngine&) = delete;
  GpuEngine(GpuEngine&&) noexcept;
  GpuEngine& operator=(GpuEngine&&) noexcept;

  void backward(IntType batch_size, const Complex* input, Space* output, ScalingType scaling);
  void backward_multiply_forward(IntType batch_size, const Complex* input, const T* multiplier,
                                 Complex* output, ScalingType scaling);
  void forward(IntType batch_size, const Space* input, Complex* output, ScalingType scaling);

  [[nodiscard]] ProcessingUnit processing_unit() const noexcept { return ProcessingUnit::GPU; }
  [[nodiscard]] IntType num_threads() const noexcept { return 1; }
  [[nodiscard]] std::optional<IntType> gpu_device_id() const noexcept;
  [[nodiscard]] std::optional<void*> gpu_stream() const noexcept;
  [[nodiscard]] std::optional<bool> gpu_direct() const noexcept;

private:
  explicit GpuEngine(std::unique_ptr<GpuPlan<T, R2C>> plan);

  std::unique_ptr<GpuPlan<T, R2C>> plan_;
};

extern template class GpuEngine<float, false>;
extern template class GpuEngine<double, false>;
extern template class GpuEngine<float, true>;
extern template class GpuEngine<double, true>;

}  // namespace spfft::detail
