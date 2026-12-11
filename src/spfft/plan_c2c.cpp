// SPDX-License-Identifier: BSD-3-Clause

#include <spfft/plan_c2c.hpp>

#include "spfft/engine.hpp"

#include <memory>
#include <optional>
#include <variant>

namespace spfft {

#define SPFFT_DISPATCH(expr) std::visit([&](auto& e) { return e.expr; }, impl_->engine)
#define SPFFT_DISPATCH_CONST(expr) std::visit([&](const auto& e) { return e.expr; }, impl_->engine)

template <SupportedFloat T>
PlanC2C<T>::PlanC2C(IntType batch_size, IntType dim_x, IntType dim_y, IntType dim_z,
                    std::span<const IntType> indices, ExponentSign sparse_to_dense_sign,
                    const Options& opts)
    : impl_(detail::with_memory_alloc_error([&] {
        return std::make_unique<Impl>(opts, batch_size, dim_x, dim_y, dim_z, indices,
                                      sparse_to_dense_sign);
      })) {}

template <SupportedFloat T>
PlanC2C<T>::PlanC2C(const Communicator& comm, IntType batch_size, IntType dim_x, IntType dim_y,
                    IntType dim_z, IntType dim_z_local, std::span<const IntType> indices,
                    ExponentSign sparse_to_dense_sign, const Options& opts)
    : impl_(detail::with_memory_alloc_error([&] {
        return std::make_unique<Impl>(opts, comm, batch_size, dim_x, dim_y, dim_z, dim_z_local,
                                      indices, sparse_to_dense_sign);
      })) {}

template <SupportedFloat T>
PlanC2C<T>::~PlanC2C() = default;

template <SupportedFloat T>
PlanC2C<T>::PlanC2C(PlanC2C&&) noexcept = default;

template <SupportedFloat T>
PlanC2C<T>& PlanC2C<T>::operator=(PlanC2C&&) noexcept = default;

template <SupportedFloat T>
void PlanC2C<T>::sparse_to_dense(const std::complex<T>* input, std::complex<T>* output,
                                 ScalingType scaling) {
  detail::with_memory_alloc_error([&] { SPFFT_DISPATCH(sparse_to_dense(input, output, scaling)); });
}

template <SupportedFloat T>
void PlanC2C<T>::dense_to_sparse(const std::complex<T>* input, std::complex<T>* output,
                                 ScalingType scaling) {
  detail::with_memory_alloc_error([&] { SPFFT_DISPATCH(dense_to_sparse(input, output, scaling)); });
}

template <SupportedFloat T>
ExponentSign PlanC2C<T>::sparse_to_dense_sign() const noexcept {
  return SPFFT_DISPATCH_CONST(sparse_to_dense_sign());
}

template <SupportedFloat T>
IntType PlanC2C<T>::batch_size() const noexcept {
  return SPFFT_DISPATCH_CONST(batch_size());
}

template <SupportedFloat T>
IntType PlanC2C<T>::dim_x() const noexcept {
  return SPFFT_DISPATCH_CONST(dim_x());
}

template <SupportedFloat T>
IntType PlanC2C<T>::dim_y() const noexcept {
  return SPFFT_DISPATCH_CONST(dim_y());
}

template <SupportedFloat T>
IntType PlanC2C<T>::dim_z() const noexcept {
  return SPFFT_DISPATCH_CONST(dim_z());
}

template <SupportedFloat T>
IntType PlanC2C<T>::dim_z_local() const noexcept {
  return SPFFT_DISPATCH_CONST(dim_z_local());
}

template <SupportedFloat T>
IntType PlanC2C<T>::local_z_offset() const noexcept {
  return SPFFT_DISPATCH_CONST(local_z_offset());
}

template <SupportedFloat T>
IntType PlanC2C<T>::num_local_elements() const noexcept {
  return SPFFT_DISPATCH_CONST(num_local_elements());
}

template <SupportedFloat T>
std::int64_t PlanC2C<T>::num_global_elements() const noexcept {
  return SPFFT_DISPATCH_CONST(num_global_elements());
}

template <SupportedFloat T>
std::size_t PlanC2C<T>::dense_buffer_size() const noexcept {
  return SPFFT_DISPATCH_CONST(dense_buffer_size());
}

template <SupportedFloat T>
std::size_t PlanC2C<T>::sparse_buffer_size() const noexcept {
  return SPFFT_DISPATCH_CONST(sparse_buffer_size());
}

template <SupportedFloat T>
ProcessingUnit PlanC2C<T>::processing_unit() const noexcept {
  return SPFFT_DISPATCH_CONST(processing_unit());
}

template <SupportedFloat T>
IntType PlanC2C<T>::num_threads() const noexcept {
  return SPFFT_DISPATCH_CONST(num_threads());
}

template <SupportedFloat T>
std::optional<Communicator> PlanC2C<T>::communicator() const noexcept {
  return SPFFT_DISPATCH_CONST(communicator());
}

#undef SPFFT_DISPATCH
#undef SPFFT_DISPATCH_CONST

template class PlanC2C<float>;
template class PlanC2C<double>;

}  // namespace spfft
