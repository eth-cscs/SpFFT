// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Backend selection for PlanC2C / PlanR2C. This is the only place that decides between the host
// (PlanesPlan) and GPU (GpuEngine) engines; the plan implementations dispatch through Engine.

#include <spfft/config.h>
#include <spfft/exceptions.hpp>
#include <spfft/options.hpp>
#include <spfft/plan_c2c.hpp>
#include <spfft/plan_r2c.hpp>

#include "spfft/host/planes_plan.hpp"

#ifdef SPFFT_GPU
#include "spfft/gpu/engine.hpp"
#endif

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
// arguments without the trailing Options, followed by the exponent sign of the sparse-to-dense
// transform.
template <SupportedFloat T, bool R2C, typename... Args>
[[nodiscard]] Engine<T, R2C> make_engine(const Options& opts, Args&&... args) {
  const bool gpu = select_gpu(opts);
  return make_selected_engine<T, R2C>(gpu, opts, std::forward<Args>(args)...);
}

// Distributed plans: the selection fails on all ranks if it fails on any, or if the ranks select
// different engines (their exchanges differ), before the collective calls of the engine
// construction.
template <SupportedFloat T, bool R2C, typename... Args>
[[nodiscard]] Engine<T, R2C> make_engine(const Options& opts, const Communicator& comm,
                                         Args&&... args) {
  bool gpu = false;
#ifdef SPFFT_MPI
  RankAgreement agreement(Access::impl(comm)->comm, "Distributed plan creation");
  agreement.run([&] { gpu = select_gpu(opts); });
  agreement.expect_equal(gpu ? 1 : 0,
                         "SpFFT: The processing unit (host or GPU) of a distributed "
                         "plan differs between MPI ranks");
  agreement.agree();
#else
  gpu = select_gpu(opts);
#endif
  return make_selected_engine<T, R2C>(gpu, opts, comm, std::forward<Args>(args)...);
}

}  // namespace detail

template <SupportedFloat T>
struct PlanC2C<T>::Impl {
  template <typename... Args>
  explicit Impl(const Options& opts, Args&&... args)
      : engine(detail::make_engine<T, false>(opts, std::forward<Args>(args)...)) {}

  detail::Engine<T, false> engine;
};

// R2C plans have a fixed exponent sign of +1 from sparse to dense.
template <SupportedFloat T>
struct PlanR2C<T>::Impl {
  template <typename... Args>
  explicit Impl(const Options& opts, Args&&... args)
      : engine(detail::make_engine<T, true>(opts, std::forward<Args>(args)...,
                                            ExponentSign::Positive)) {}

  detail::Engine<T, true> engine;
};

}  // namespace spfft
