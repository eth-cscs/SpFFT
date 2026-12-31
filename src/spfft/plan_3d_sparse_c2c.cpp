// SPDX-License-Identifier: BSD-3-Clause

#include <spfft/plan_3d_sparse_c2c.hpp>

#include "spfft/engine.hpp"

#include <memory>
#include <optional>
#include <variant>

namespace spfft {

#define SPFFT_DISPATCH(expr) std::visit([&](auto& e) { return e.expr; }, impl_->engine)
#define SPFFT_DISPATCH_CONST(expr) std::visit([&](const auto& e) { return e.expr; }, impl_->engine)

template <SupportedFloat T>
Plan3DSparseC2C<T>::Plan3DSparseC2C(IntType dim_x, IntType dim_y, IntType dim_z,
                                    std::span<const IntType> indices, const Options& opts)
    : impl_(detail::with_memory_alloc_error(
          [&] { return std::make_unique<Impl>(opts, dim_x, dim_y, dim_z, indices); })) {}

template <SupportedFloat T>
Plan3DSparseC2C<T>::Plan3DSparseC2C(const Communicator& comm, IntType dim_x, IntType dim_y,
                                    IntType dim_z, IntType dim_z_local,
                                    std::span<const IntType> indices, const Options& opts)
    : impl_(detail::with_memory_alloc_error([&] {
        return detail::make_distributed_impl<Impl, T, false>(opts, comm, dim_x, dim_y, dim_z,
                                                             dim_z_local, indices);
      })) {}

template <SupportedFloat T>
Plan3DSparseC2C<T>::~Plan3DSparseC2C() = default;

template <SupportedFloat T>
Plan3DSparseC2C<T>::Plan3DSparseC2C(Plan3DSparseC2C&&) noexcept = default;

template <SupportedFloat T>
Plan3DSparseC2C<T>& Plan3DSparseC2C<T>::operator=(Plan3DSparseC2C&&) noexcept = default;

template <SupportedFloat T>
void Plan3DSparseC2C<T>::backward(IntType batch_size, const std::complex<T>* input,
                                  std::complex<T>* output, ScalingType scaling) {
  detail::with_memory_alloc_error(
      [&] { SPFFT_DISPATCH(backward(batch_size, input, output, scaling)); });
}

template <SupportedFloat T>
void Plan3DSparseC2C<T>::forward(IntType batch_size, const std::complex<T>* input,
                                 std::complex<T>* output, ScalingType scaling) {
  detail::with_memory_alloc_error(
      [&] { SPFFT_DISPATCH(forward(batch_size, input, output, scaling)); });
}

template <SupportedFloat T>
void Plan3DSparseC2C<T>::backward_multiply_forward(IntType batch_size, const std::complex<T>* input,
                                                   const T* multiplier, std::complex<T>* output,
                                                   ScalingType scaling) {
  detail::with_memory_alloc_error([&] {
    SPFFT_DISPATCH(backward_multiply_forward(batch_size, input, multiplier, output, scaling));
  });
}

template <SupportedFloat T>
IntType Plan3DSparseC2C<T>::dim_x() const noexcept {
  return SPFFT_DISPATCH_CONST(dim_x());
}

template <SupportedFloat T>
IntType Plan3DSparseC2C<T>::dim_y() const noexcept {
  return SPFFT_DISPATCH_CONST(dim_y());
}

template <SupportedFloat T>
IntType Plan3DSparseC2C<T>::dim_z() const noexcept {
  return SPFFT_DISPATCH_CONST(dim_z());
}

template <SupportedFloat T>
IntType Plan3DSparseC2C<T>::dim_z_local() const noexcept {
  return SPFFT_DISPATCH_CONST(dim_z_local());
}

template <SupportedFloat T>
IntType Plan3DSparseC2C<T>::local_z_offset() const noexcept {
  return SPFFT_DISPATCH_CONST(local_z_offset());
}

template <SupportedFloat T>
IntType Plan3DSparseC2C<T>::num_local_elements() const noexcept {
  return SPFFT_DISPATCH_CONST(num_local_elements());
}

template <SupportedFloat T>
std::int64_t Plan3DSparseC2C<T>::num_global_elements() const noexcept {
  return SPFFT_DISPATCH_CONST(num_global_elements());
}

template <SupportedFloat T>
std::size_t Plan3DSparseC2C<T>::dense_buffer_size(IntType batch_size) const {
  return SPFFT_DISPATCH_CONST(dense_buffer_size(batch_size));
}

template <SupportedFloat T>
std::size_t Plan3DSparseC2C<T>::sparse_buffer_size(IntType batch_size) const {
  return SPFFT_DISPATCH_CONST(sparse_buffer_size(batch_size));
}

template <SupportedFloat T>
ProcessingUnit Plan3DSparseC2C<T>::processing_unit() const noexcept {
  return SPFFT_DISPATCH_CONST(processing_unit());
}

template <SupportedFloat T>
IntType Plan3DSparseC2C<T>::num_threads() const noexcept {
  return SPFFT_DISPATCH_CONST(num_threads());
}

template <SupportedFloat T>
std::optional<Communicator> Plan3DSparseC2C<T>::communicator() const noexcept {
  return SPFFT_DISPATCH_CONST(communicator());
}

template <SupportedFloat T>
std::optional<IntType> Plan3DSparseC2C<T>::gpu_device_id() const noexcept {
  return SPFFT_DISPATCH_CONST(gpu_device_id());
}

template <SupportedFloat T>
std::optional<void*> Plan3DSparseC2C<T>::gpu_stream() const noexcept {
  return SPFFT_DISPATCH_CONST(gpu_stream());
}

template <SupportedFloat T>
std::optional<bool> Plan3DSparseC2C<T>::gpu_direct() const noexcept {
  return SPFFT_DISPATCH_CONST(gpu_direct());
}

#undef SPFFT_DISPATCH
#undef SPFFT_DISPATCH_CONST

template class Plan3DSparseC2C<float>;
template class Plan3DSparseC2C<double>;

}  // namespace spfft
