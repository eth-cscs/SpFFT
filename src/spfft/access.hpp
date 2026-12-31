// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/communicator.hpp>
#include <spfft/options.hpp>

#include <memory>
#include <utility>

namespace spfft::detail {

struct Access {
  static const std::shared_ptr<Communicator::Impl>& impl(const Communicator& comm) noexcept {
    return comm.impl_;
  }

  template <typename... Args>
  static Communicator create_communicator(Args&&... args) {
    return Communicator(std::make_shared<Communicator::Impl>(std::forward<Args>(args)...));
  }

  static const Options::Impl& impl(const Options& opts) noexcept { return *opts.impl_; }
  static Options::Impl& impl(Options& opts) noexcept { return *opts.impl_; }
};

}  // namespace spfft::detail
