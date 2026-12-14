// SPDX-License-Identifier: BSD-3-Clause

#include <spfft/plan_r2c.hpp>

#include "spfft/engine.hpp"

#include <memory>
#include <optional>
#include <variant>

namespace spfft {

#define SPFFT_DISPATCH(expr) std::visit([&](auto& e) { return e.expr; }, impl_->engine)
#define SPFFT_DISPATCH_CONST(expr) std::visit([&](const auto& e) { return e.expr; }, impl_->engine)

template <SupportedFloat T>
PlanR2C<T>::PlanR2C(IntType batch_size, IntType dim_x, IntType dim_y, IntType dim_z,
                    std::span<const IntType> indices, const Options& opts)
    : impl_(detail::with_memory_alloc_error([&] {
        return std::make_unique<Impl>(opts, batch_size, dim_x, dim_y, dim_z, indices);
      })) {}

template <SupportedFloat T>
PlanR2C<T>::PlanR2C(const Communicator& comm, IntType batch_size, IntType dim_x, IntType dim_y,
                    IntType dim_z, IntType dim_z_local, std::span<const IntType> indices,
                    const Options& opts)
    : impl_(detail::with_memory_alloc_error([&] {
        return detail::make_distributed_impl<Impl, T, true>(opts, comm, batch_size, dim_x, dim_y,
                                                            dim_z, dim_z_local, indices);
      })) {}

template <SupportedFloat T>
PlanR2C<T>::~PlanR2C() = default;

template <SupportedFloat T>
PlanR2C<T>::PlanR2C(PlanR2C&&) noexcept = default;

template <SupportedFloat T>
PlanR2C<T>& PlanR2C<T>::operator=(PlanR2C&&) noexcept = default;

template <SupportedFloat T>
void PlanR2C<T>::backward(const std::complex<T>* input, T* output, ScalingType scaling) {
  detail::with_memory_alloc_error([&] { SPFFT_DISPATCH(backward(input, output, scaling)); });
}

template <SupportedFloat T>
void PlanR2C<T>::forward(const T* input, std::complex<T>* output, ScalingType scaling) {
  detail::with_memory_alloc_error([&] { SPFFT_DISPATCH(forward(input, output, scaling)); });
}

template <SupportedFloat T>
void PlanR2C<T>::backward_multiply_forward(const std::complex<T>* input, const T* multiplier,
                                           std::complex<T>* output, ScalingType scaling) {
  detail::with_memory_alloc_error(
      [&] { SPFFT_DISPATCH(backward_multiply_forward(input, multiplier, output, scaling)); });
}

template <SupportedFloat T>
IntType PlanR2C<T>::batch_size() const noexcept {
  return SPFFT_DISPATCH_CONST(batch_size());
}

template <SupportedFloat T>
IntType PlanR2C<T>::dim_x() const noexcept {
  return SPFFT_DISPATCH_CONST(dim_x());
}

template <SupportedFloat T>
IntType PlanR2C<T>::dim_y() const noexcept {
  return SPFFT_DISPATCH_CONST(dim_y());
}

template <SupportedFloat T>
IntType PlanR2C<T>::dim_z() const noexcept {
  return SPFFT_DISPATCH_CONST(dim_z());
}

template <SupportedFloat T>
IntType PlanR2C<T>::dim_z_local() const noexcept {
  return SPFFT_DISPATCH_CONST(dim_z_local());
}

template <SupportedFloat T>
IntType PlanR2C<T>::local_z_offset() const noexcept {
  return SPFFT_DISPATCH_CONST(local_z_offset());
}

template <SupportedFloat T>
IntType PlanR2C<T>::num_local_elements() const noexcept {
  return SPFFT_DISPATCH_CONST(num_local_elements());
}

template <SupportedFloat T>
std::int64_t PlanR2C<T>::num_global_elements() const noexcept {
  return SPFFT_DISPATCH_CONST(num_global_elements());
}

template <SupportedFloat T>
std::size_t PlanR2C<T>::dense_buffer_size() const noexcept {
  return SPFFT_DISPATCH_CONST(dense_buffer_size());
}

template <SupportedFloat T>
std::size_t PlanR2C<T>::sparse_buffer_size() const noexcept {
  return SPFFT_DISPATCH_CONST(sparse_buffer_size());
}

template <SupportedFloat T>
ProcessingUnit PlanR2C<T>::processing_unit() const noexcept {
  return SPFFT_DISPATCH_CONST(processing_unit());
}

template <SupportedFloat T>
IntType PlanR2C<T>::num_threads() const noexcept {
  return SPFFT_DISPATCH_CONST(num_threads());
}

template <SupportedFloat T>
std::optional<Communicator> PlanR2C<T>::communicator() const noexcept {
  return SPFFT_DISPATCH_CONST(communicator());
}

#undef SPFFT_DISPATCH
#undef SPFFT_DISPATCH_CONST

template class PlanR2C<float>;
template class PlanR2C<double>;

}  // namespace spfft
