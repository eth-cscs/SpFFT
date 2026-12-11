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
GpuEngine<T, R2C>::GpuEngine(IntType batch_size, IntType dim_x, IntType dim_y, IntType dim_z,
                             std::span<const IntType> indices, ExponentSign sign,
                             const Options& opts)
    : GpuEngine(std::make_unique<GpuPlan<T, R2C>>(batch_size, dim_x, dim_y, dim_z, indices, sign,
                                                  opts)) {}

template <SupportedFloat T, bool R2C>
GpuEngine<T, R2C>::GpuEngine(const Communicator& comm, IntType batch_size, IntType dim_x,
                             IntType dim_y, IntType dim_z, IntType dim_z_local,
                             std::span<const IntType> indices, ExponentSign sign,
                             const Options& opts)
    : GpuEngine(std::make_unique<GpuPlan<T, R2C>>(comm, batch_size, dim_x, dim_y, dim_z,
                                                  dim_z_local, indices, sign, opts)) {}

template <SupportedFloat T, bool R2C>
GpuEngine<T, R2C>::~GpuEngine() = default;

template <SupportedFloat T, bool R2C>
GpuEngine<T, R2C>::GpuEngine(GpuEngine&&) noexcept = default;

template <SupportedFloat T, bool R2C>
GpuEngine<T, R2C>& GpuEngine<T, R2C>::operator=(GpuEngine&&) noexcept = default;

template <SupportedFloat T, bool R2C>
void GpuEngine<T, R2C>::sparse_to_dense(const Complex* input, Space* output, ScalingType scaling) {
  plan_->sparse_to_dense(input, output, scaling);
}

template <SupportedFloat T, bool R2C>
void GpuEngine<T, R2C>::dense_to_sparse(const Space* input, Complex* output, ScalingType scaling) {
  plan_->dense_to_sparse(input, output, scaling);
}

template <SupportedFloat T, bool R2C>
IntType GpuEngine<T, R2C>::device_id() const noexcept {
  return plan_->device_id();
}

template <SupportedFloat T, bool R2C>
void* GpuEngine<T, R2C>::stream() const noexcept {
  return plan_->stream();
}

template <SupportedFloat T, bool R2C>
gpu::FftBackend GpuEngine<T, R2C>::fft_backend() const noexcept {
  return plan_->fft_backend();
}

template class GpuEngine<float, false>;
template class GpuEngine<double, false>;
template class GpuEngine<float, true>;
template class GpuEngine<double, true>;

}  // namespace spfft::detail
