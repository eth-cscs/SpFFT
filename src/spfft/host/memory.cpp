// SPDX-License-Identifier: BSD-3-Clause

#include "spfft/host/memory.hpp"

#include <utility>

namespace spfft::detail {

namespace {

HostPool& default_host_pool() noexcept {
  static HostPool pool;
  return pool;
}

}  // namespace

HostPoolUser::HostPoolUser(bool active) noexcept : active_(active) {
  if (active_) {
    default_host_pool().add_user();
  }
}

HostPoolUser HostPoolUser::acquire() noexcept { return HostPoolUser(true); }

HostPoolUser::~HostPoolUser() noexcept { reset(); }

HostPoolUser::HostPoolUser(HostPoolUser&& other) noexcept
    : active_(std::exchange(other.active_, false)) {}

HostPoolUser& HostPoolUser::operator=(HostPoolUser&& other) noexcept {
  if (this != &other) {
    reset();
    active_ = std::exchange(other.active_, false);
  }
  return *this;
}

void HostPoolUser::reset() noexcept {
  if (active_) {
    default_host_pool().remove_user();
    active_ = false;
  }
}

void* host_allocate(std::size_t size, std::size_t alignment) {
  return default_host_pool().acquire(size, alignment);
}

void host_deallocate(void* ptr) noexcept { default_host_pool().release(ptr); }

}  // namespace spfft::detail
