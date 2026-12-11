// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/communicator.hpp>
#include <spfft/options.hpp>
#include <spfft/plan_c2c.hpp>
#include <spfft/plan_r2c.hpp>

#include <memory>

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

  template <SupportedFloat T>
  static const typename PlanC2C<T>::Impl& impl(const PlanC2C<T>& plan) noexcept {
    return *plan.impl_;
  }

  template <SupportedFloat T>
  static typename PlanC2C<T>::Impl& impl(PlanC2C<T>& plan) noexcept {
    return *plan.impl_;
  }

  template <SupportedFloat T>
  static const typename PlanR2C<T>::Impl& impl(const PlanR2C<T>& plan) noexcept {
    return *plan.impl_;
  }

  template <SupportedFloat T>
  static typename PlanR2C<T>::Impl& impl(PlanR2C<T>& plan) noexcept {
    return *plan.impl_;
  }
};

}  // namespace spfft::detail
