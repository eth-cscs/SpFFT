// SPDX-License-Identifier: BSD-3-Clause

#include <spfft/exceptions.hpp>
#include <spfft/options.hpp>

#include "spfft/options_impl.hpp"

#include <memory>
#include <optional>
#include <utility>

namespace spfft {

Options::Options() : impl_(std::make_unique<Impl>()) {}

Options::~Options() = default;

Options::Options(const Options& other) : impl_(std::make_unique<Impl>(*other.impl_)) {}

Options& Options::operator=(const Options& other) {
  if (this != &other) {
    impl_ = std::make_unique<Impl>(*other.impl_);
  }
  return *this;
}

Options::Options(Options&&) noexcept = default;
Options& Options::operator=(Options&&) noexcept = default;

ProcessingUnit Options::processing_unit() const noexcept { return impl_->processing_unit; }

std::optional<IntType> Options::num_threads() const noexcept { return impl_->num_threads; }

std::shared_ptr<Allocator> Options::allocator() const noexcept { return impl_->allocator; }

std::optional<IntType> Options::gpu_device_id() const noexcept { return impl_->gpu.device_id; }

std::optional<void*> Options::gpu_stream() const noexcept { return impl_->gpu.stream; }

std::optional<bool> Options::gpu_direct() const noexcept { return impl_->gpu.gpu_direct; }

Options& Options::set_processing_unit(ProcessingUnit pu) {
  switch (pu) {
    case ProcessingUnit::Auto:
    case ProcessingUnit::Host:
    case ProcessingUnit::GPU:
      impl_->processing_unit = pu;
      return *this;
  }
  throw InputError("SpFFT: Invalid processing unit");
}

Options& Options::set_num_threads(IntType num_threads) {
  if (num_threads < 1) {
    throw InputError("SpFFT: num_threads must be >= 1");
  }
  impl_->num_threads = num_threads;
  return *this;
}

Options& Options::clear_num_threads() noexcept {
  impl_->num_threads.reset();
  return *this;
}

Options& Options::set_allocator(std::shared_ptr<Allocator> allocator) noexcept {
  impl_->allocator = std::move(allocator);
  return *this;
}

Options& Options::set_gpu_device_id(IntType device_id) {
  if (device_id < 0) {
    throw InputError("SpFFT: GPU device_id must be >= 0");
  }
  impl_->gpu.device_id = device_id;
  return *this;
}

Options& Options::clear_gpu_device_id() noexcept {
  impl_->gpu.device_id.reset();
  return *this;
}

Options& Options::set_gpu_stream_raw(void* stream) noexcept {
  impl_->gpu.stream = stream;
  return *this;
}

Options& Options::clear_gpu_stream() noexcept {
  impl_->gpu.stream.reset();
  return *this;
}

Options& Options::set_gpu_direct(bool enable) noexcept {
  impl_->gpu.gpu_direct = enable;
  return *this;
}

Options& Options::clear_gpu_direct() noexcept {
  impl_->gpu.gpu_direct.reset();
  return *this;
}

}  // namespace spfft
