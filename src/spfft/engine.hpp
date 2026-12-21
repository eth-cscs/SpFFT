// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Backend selection for Plan3DSparseC2C / Plan3DSparseR2C. This is the only place that decides
// between the host (PlanesPlan) and GPU (GpuEngine) engines; the plan implementations dispatch
// through Engine.

#include <spfft/config.h>
#include <spfft/exceptions.hpp>
#include <spfft/options.hpp>
#include <spfft/plan_3d_sparse_c2c.hpp>
#include <spfft/plan_3d_sparse_r2c.hpp>

#include "spfft/host/planes_plan.hpp"

#ifdef SPFFT_GPU
#include "spfft/gpu/engine.hpp"
#endif

#include <memory>
#include <new>
#include <utility>
#include <variant>

namespace spfft {

namespace detail {

// fn(), with std::bad_alloc (e.g. of a std::vector) reported as the documented MemoryAllocError.
template <typename Fn>
decltype(auto) with_memory_alloc_error(Fn&& fn) {
  try {
    return std::forward<Fn>(fn)();
  } catch (const std::bad_alloc&) {
    throw MemoryAllocError("SpFFT: Memory allocation failed");
  }
}

#ifdef SPFFT_GPU

template <SupportedFloat T, bool R2C>
using Engine = std::variant<PlanesPlan<T, R2C>, GpuEngine<T, R2C>>;

[[nodiscard]] inline bool select_gpu(const Options& opts) {
  switch (opts.processing_unit()) {
    case ProcessingUnit::Host:
      return false;
    case ProcessingUnit::GPU:
      return true;
    case ProcessingUnit::Auto:
      return has_gpu_device();
  }
  throw InputError("SpFFT: Invalid processing unit");
}

#else

template <SupportedFloat T, bool R2C>
using Engine = std::variant<PlanesPlan<T, R2C>>;

[[nodiscard]] inline bool select_gpu(const Options& opts) {
  switch (opts.processing_unit()) {
    case ProcessingUnit::Host:
    case ProcessingUnit::Auto:
      return false;
    case ProcessingUnit::GPU:
      throw NotImplementedError("SpFFT: GPU execution is not enabled in this build");
  }
  throw InputError("SpFFT: Invalid processing unit");
}

#endif

template <SupportedFloat T, bool R2C, typename... Args>
[[nodiscard]] Engine<T, R2C> make_selected_engine([[maybe_unused]] bool gpu, const Options& opts,
                                                  Args&&... args) {
#ifdef SPFFT_GPU
  if (gpu) {
    return Engine<T, R2C>(std::in_place_type<GpuEngine<T, R2C>>, std::forward<Args>(args)..., opts);
  }
#endif
  return Engine<T, R2C>(std::in_place_type<PlanesPlan<T, R2C>>, std::forward<Args>(args)..., opts);
}

// Construct the engine selected by opts.processing_unit(). args are the plan constructor
// arguments without the trailing Options.
template <SupportedFloat T, bool R2C, typename... Args>
[[nodiscard]] Engine<T, R2C> make_engine(const Options& opts, Args&&... args) {
  const bool gpu = select_gpu(opts);
  return make_selected_engine<T, R2C>(gpu, opts, std::forward<Args>(args)...);
}

// Complete collective setup before allocating the plan and constructing either backend.
// The final agreement covers all remaining local allocations, including the outer Impl.
template <typename Impl, SupportedFloat T, bool R2C, typename... Args>
[[nodiscard]] std::unique_ptr<Impl> make_distributed_impl(const Options& opts,
                                                          const Communicator& comm,
                                                          Args&&... args) {
#ifdef SPFFT_MPI
  RankAgreement agreement(Access::impl(comm)->comm, "Distributed plan creation");
#else
  RankAgreement agreement;
#endif
  bool gpu = false;
  agreement.run([&] { gpu = select_gpu(opts); });
  // Compare all three properties in the existing collective, before interpreting stick keys.
  const int plan_type = (gpu ? 1 : 0) | (R2C ? 2 : 0) | (std::same_as<T, double> ? 4 : 0);
  agreement.expect_equal(
      plan_type, "SpFFT: Processing unit, transform type or precision differs between MPI ranks");
  agreement.agree();
  auto setup = PlanSetup::make_distributed(R2C, comm, std::forward<Args>(args)...);
  std::unique_ptr<Impl> impl;
  agreement.run([&] { impl = std::make_unique<Impl>(gpu, opts, std::move(setup)); });
  agreement.agree();
  return impl;
}

}  // namespace detail

template <SupportedFloat T>
struct Plan3DSparseC2C<T>::Impl {
  template <typename... Args>
  explicit Impl(const Options& opts, Args&&... args)
      : engine(detail::make_engine<T, false>(opts, std::forward<Args>(args)...)) {}

  Impl(bool gpu, const Options& opts, detail::PlanSetup setup)
      : engine(detail::make_selected_engine<T, false>(gpu, opts, std::move(setup))) {}

  detail::Engine<T, false> engine;
};

template <SupportedFloat T>
struct Plan3DSparseR2C<T>::Impl {
  template <typename... Args>
  explicit Impl(const Options& opts, Args&&... args)
      : engine(detail::make_engine<T, true>(opts, std::forward<Args>(args)...)) {}

  Impl(bool gpu, const Options& opts, detail::PlanSetup setup)
      : engine(detail::make_selected_engine<T, true>(gpu, opts, std::move(setup))) {}

  detail::Engine<T, true> engine;
};

}  // namespace spfft
