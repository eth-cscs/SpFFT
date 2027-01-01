// SPDX-License-Identifier: BSD-3-Clause

#include "spfft/gpu/engine.hpp"

#include "spfft/gpu/plan.hpp"
#include "spfft/gpu/runtime.hpp"

#include <memory>
#include <utility>

namespace spfft::detail {

bool has_gpu_device() noexcept { return gpu_device_available(); }

template <SupportedFloat T, bool R2C>
GpuEngine<T, R2C>::GpuEngine(std::unique_ptr<GpuPlan<T, R2C>> plan)
    : PlanLayout(*plan), plan_(std::move(plan)) {}

template <SupportedFloat T, bool R2C>
GpuEngine<T, R2C>::GpuEngine(IntType dim_x, IntType dim_y, IntType dim_z,
                             std::span<const IntType> indices, const Options& opts)
    : GpuEngine(std::make_unique<GpuPlan<T, R2C>>(dim_x, dim_y, dim_z, indices, opts)) {}

template <SupportedFloat T, bool R2C>
GpuEngine<T, R2C>::GpuEngine(PlanSetup setup, const Options& opts)
    : GpuEngine(std::make_unique<GpuPlan<T, R2C>>(std::move(setup), opts)) {}

template <SupportedFloat T, bool R2C>
GpuEngine<T, R2C>::~GpuEngine() = default;

template <SupportedFloat T, bool R2C>
GpuEngine<T, R2C>::GpuEngine(GpuEngine&&) noexcept = default;

template <SupportedFloat T, bool R2C>
GpuEngine<T, R2C>& GpuEngine<T, R2C>::operator=(GpuEngine&&) noexcept = default;

template <SupportedFloat T, bool R2C>
void GpuEngine<T, R2C>::backward(IntType batch_size, const Complex* input, Space* output,
                                 ScalingType scaling) {
  plan_->backward(batch_size, input, output, scaling);
}

template <SupportedFloat T, bool R2C>
void GpuEngine<T, R2C>::forward(IntType batch_size, const Space* input, Complex* output,
                                ScalingType scaling) {
  plan_->forward(batch_size, input, output, scaling);
}

template <SupportedFloat T, bool R2C>
void GpuEngine<T, R2C>::backward_multiply_forward(IntType batch_size, const Complex* input,
                                                  const T* multiplier, Complex* output,
                                                  ScalingType scaling) {
  plan_->backward_multiply_forward(batch_size, input, multiplier, output, scaling);
}

template <SupportedFloat T, bool R2C>
std::optional<IntType> GpuEngine<T, R2C>::gpu_device_id() const noexcept {
  return plan_->device_id();
}

template <SupportedFloat T, bool R2C>
std::optional<void*> GpuEngine<T, R2C>::gpu_stream() const noexcept {
  return plan_->stream();
}

template <SupportedFloat T, bool R2C>
std::optional<bool> GpuEngine<T, R2C>::gpu_direct() const noexcept {
  return plan_->gpu_direct();
}

template class GpuEngine<float, false>;
template class GpuEngine<double, false>;
template class GpuEngine<float, true>;
template class GpuEngine<double, true>;

}  // namespace spfft::detail
