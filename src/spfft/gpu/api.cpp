// SPDX-License-Identifier: BSD-3-Clause

#include <spfft/config.h>

#include <spfft/exceptions.hpp>
#include <spfft/gpu.hpp>

#include "spfft/access.hpp"
#include "spfft/engine.hpp"
#include "spfft/options_impl.hpp"

#include <optional>
#include <variant>

namespace spfft::gpu {

Backend backend() noexcept {
#if defined(SPFFT_CUDA)
  return Backend::CUDA;
#elif defined(SPFFT_ROCM)
  return Backend::ROCm;
#else
#error "Expected SPFFT_CUDA or SPFFT_ROCM to be defined"
#endif
}

namespace {

template <SupportedFloat T, bool R2C>
std::optional<IntType> engine_device_id(const spfft::detail::Engine<T, R2C>& engine) noexcept {
  if (const auto* gpu = std::get_if<spfft::detail::GpuEngine<T, R2C>>(&engine)) {
    return gpu->device_id();
  }
  return std::nullopt;
}

template <SupportedFloat T, bool R2C>
std::optional<void*> engine_stream(const spfft::detail::Engine<T, R2C>& engine) noexcept {
  if (const auto* gpu = std::get_if<spfft::detail::GpuEngine<T, R2C>>(&engine)) {
    return gpu->stream();
  }
  return std::nullopt;
}

template <SupportedFloat T, bool R2C>
std::optional<bool> engine_gpu_direct(const spfft::detail::Engine<T, R2C>& engine) noexcept {
  if (const auto* gpu = std::get_if<spfft::detail::GpuEngine<T, R2C>>(&engine)) {
    return gpu->gpu_direct();
  }
  return std::nullopt;
}

}  // namespace

namespace detail {

Options& set_stream_raw(Options& opts, void* stream) noexcept {
  spfft::detail::Access::impl(opts).gpu.stream = stream;
  return opts;
}

}  // namespace detail

Options& set_device_id(Options& opts, IntType device_id) {
  if (device_id < 0) {
    throw InputError("SpFFT: GPU device_id must be >= 0");
  }
  spfft::detail::Access::impl(opts).gpu.device_id = device_id;
  return opts;
}

Options& clear_device_id(Options& opts) noexcept {
  spfft::detail::Access::impl(opts).gpu.device_id.reset();
  return opts;
}

std::optional<IntType> device_id(const Options& opts) noexcept {
  return spfft::detail::Access::impl(opts).gpu.device_id;
}

Options& clear_stream(Options& opts) noexcept {
  spfft::detail::Access::impl(opts).gpu.stream.reset();
  return opts;
}

std::optional<void*> stream(const Options& opts) noexcept {
  return spfft::detail::Access::impl(opts).gpu.stream;
}

Options& set_gpu_direct(Options& opts, bool enable) noexcept {
  spfft::detail::Access::impl(opts).gpu.gpu_direct = enable;
  return opts;
}

Options& clear_gpu_direct(Options& opts) noexcept {
  spfft::detail::Access::impl(opts).gpu.gpu_direct.reset();
  return opts;
}

std::optional<bool> gpu_direct(const Options& opts) noexcept {
  return spfft::detail::Access::impl(opts).gpu.gpu_direct;
}

std::optional<IntType> device_id(const Plan3DSparseC2C<float>& plan) noexcept {
  return engine_device_id(spfft::detail::Access::impl(plan).engine);
}

std::optional<IntType> device_id(const Plan3DSparseC2C<double>& plan) noexcept {
  return engine_device_id(spfft::detail::Access::impl(plan).engine);
}

std::optional<IntType> device_id(const Plan3DSparseR2C<float>& plan) noexcept {
  return engine_device_id(spfft::detail::Access::impl(plan).engine);
}

std::optional<IntType> device_id(const Plan3DSparseR2C<double>& plan) noexcept {
  return engine_device_id(spfft::detail::Access::impl(plan).engine);
}

std::optional<void*> stream(const Plan3DSparseC2C<float>& plan) noexcept {
  return engine_stream(spfft::detail::Access::impl(plan).engine);
}

std::optional<void*> stream(const Plan3DSparseC2C<double>& plan) noexcept {
  return engine_stream(spfft::detail::Access::impl(plan).engine);
}

std::optional<void*> stream(const Plan3DSparseR2C<float>& plan) noexcept {
  return engine_stream(spfft::detail::Access::impl(plan).engine);
}

std::optional<void*> stream(const Plan3DSparseR2C<double>& plan) noexcept {
  return engine_stream(spfft::detail::Access::impl(plan).engine);
}

std::optional<bool> gpu_direct(const Plan3DSparseC2C<float>& plan) noexcept {
  return engine_gpu_direct(spfft::detail::Access::impl(plan).engine);
}

std::optional<bool> gpu_direct(const Plan3DSparseC2C<double>& plan) noexcept {
  return engine_gpu_direct(spfft::detail::Access::impl(plan).engine);
}

std::optional<bool> gpu_direct(const Plan3DSparseR2C<float>& plan) noexcept {
  return engine_gpu_direct(spfft::detail::Access::impl(plan).engine);
}

std::optional<bool> gpu_direct(const Plan3DSparseR2C<double>& plan) noexcept {
  return engine_gpu_direct(spfft::detail::Access::impl(plan).engine);
}

}  // namespace spfft::gpu
