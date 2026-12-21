// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/communicator.hpp>
#include <spfft/options.hpp>
#include <spfft/plan_3d_sparse_c2c.hpp>
#include <spfft/plan_3d_sparse_r2c.hpp>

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
  static const typename Plan3DSparseC2C<T>::Impl& impl(const Plan3DSparseC2C<T>& plan) noexcept {
    return *plan.impl_;
  }

  template <SupportedFloat T>
  static typename Plan3DSparseC2C<T>::Impl& impl(Plan3DSparseC2C<T>& plan) noexcept {
    return *plan.impl_;
  }

  template <SupportedFloat T>
  static const typename Plan3DSparseR2C<T>::Impl& impl(const Plan3DSparseR2C<T>& plan) noexcept {
    return *plan.impl_;
  }

  template <SupportedFloat T>
  static typename Plan3DSparseR2C<T>::Impl& impl(Plan3DSparseR2C<T>& plan) noexcept {
    return *plan.impl_;
  }
};

}  // namespace spfft::detail
