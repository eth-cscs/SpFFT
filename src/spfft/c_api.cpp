// SPDX-License-Identifier: BSD-3-Clause

#include <spfft/config.h>
#include <spfft/errors.h>
#include <spfft/spfft.h>
#include <spfft/spfft.hpp>

#ifdef SPFFT_MPI
#include <spfft/spfft_mpi.h>
#include <spfft/mpi.hpp>

#include "spfft/layout.hpp"
#include "spfft/mpi_util.hpp"
#endif

#include "spfft/allocator_util.hpp"
#include "spfft/c_api_util.hpp"

#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <utility>

std::string& spfft::detail::last_error_message() noexcept {
  thread_local std::string message;
  return message;
}

namespace {

using spfft::detail::require_non_null;
using spfft::detail::run_c_api;

std::span<const int32_t> make_indices_span(int32_t num_elements, const int32_t* indices) {
  if (num_elements < 0) {
    throw spfft::InputError("SpFFT: num_elements must be >= 0");
  }
  if (num_elements == 0) {
    return {};
  }
  require_non_null(indices, "indices");
  if (static_cast<std::size_t>(num_elements) > std::numeric_limits<std::size_t>::max() / 3) {
    throw spfft::InputError("SpFFT: num_elements is too large");
  }
  return {indices, static_cast<std::size_t>(num_elements) * 3};
}

// extra: plan constructor arguments between the indices and the options.
template <typename HandleStruct, typename PlanType, typename... Extra>
SpfftError create_local_plan_impl(HandleStruct** out_plan, int32_t batch_size, int32_t dim_x,
                                  int32_t dim_y, int32_t dim_z, int32_t num_elements,
                                  const int32_t* indices, SpfftConstOptions opts,
                                  Extra... extra) noexcept {
  return run_c_api([&] {
    require_non_null(out_plan, "plan");
    *out_plan = nullptr;
    auto span = make_indices_span(num_elements, indices);
    const spfft::Options default_opts;
    const spfft::Options& effective_opts = opts ? opts->opts : default_opts;
    auto handle = std::make_unique<HandleStruct>(
        HandleStruct{PlanType(batch_size, dim_x, dim_y, dim_z, span, extra..., effective_opts)});
    *out_plan = handle.release();
  });
}

// extra: plan constructor arguments between the indices and the options.
template <typename HandleStruct, typename PlanType, typename... Extra>
SpfftError create_distributed_plan_impl(HandleStruct** out_plan, SpfftConstComm comm,
                                        int32_t batch_size, int32_t dim_x, int32_t dim_y,
                                        int32_t dim_z, int32_t dim_z_local,
                                        int32_t num_local_elements, const int32_t* indices,
                                        SpfftConstOptions opts, Extra... extra) noexcept {
  return run_c_api([&] {
#ifndef SPFFT_MPI
    require_non_null(out_plan, "plan");
    *out_plan = nullptr;
    require_non_null(comm, "comm");
    (void)batch_size;
    (void)dim_x;
    (void)dim_y;
    (void)dim_z;
    (void)dim_z_local;
    (void)num_local_elements;
    (void)indices;
    (void)opts;
    ((void)extra, ...);
    throw spfft::NotImplementedError("SpFFT: Library was built without MPI support");
#else
    // A null comm cannot be agreed on. Fail on all ranks if the other arguments are invalid on any,
    // or a local allocation fails, before the collective calls of the plan creation.
    if (out_plan) {
      *out_plan = nullptr;
    }
    require_non_null(comm, "comm");
    std::span<const int32_t> span;
    std::optional<spfft::Options> default_opts;
    spfft::detail::RankAgreement agreement(spfft::mpi::native_handle(comm->comm),
                                           "Distributed plan creation");
    agreement.run([&] {
      require_non_null(out_plan, "plan");
      span = make_indices_span(num_local_elements, indices);
      if (!opts) {
        default_opts.emplace();
      }
    });
    agreement.agree();
    const spfft::Options& effective_opts = opts ? opts->opts : *default_opts;
    PlanType plan(comm->comm, batch_size, dim_x, dim_y, dim_z, dim_z_local, span, extra...,
                  effective_opts);
    std::unique_ptr<HandleStruct> handle;
    agreement.run([&] { handle = std::make_unique<HandleStruct>(std::move(plan)); });
    agreement.agree();
    *out_plan = handle.release();
#endif
  });
}

template <typename HandleStruct>
SpfftError destroy_handle_impl(HandleStruct* handle) noexcept {
  return run_c_api([&] { delete handle; });
}

// Deduce the buffer types from the C++ operation so real buffers stay scalar and
// interleaved complex buffers use the plan's precision.
template <typename Handle, typename T, typename Plan, typename Input, typename Output>
SpfftError transform_impl(Handle* plan, const T* input, T* output, SpfftScalingType scaling,
                          void (Plan::*operation)(const Input*, Output*,
                                                  spfft::ScalingType)) noexcept {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    (plan->plan.*operation)(reinterpret_cast<const Input*>(input),
                            reinterpret_cast<Output*>(output),
                            static_cast<spfft::ScalingType>(scaling));
  });
}

template <typename Handle, typename T>
SpfftError backward_multiply_forward_impl(Handle* plan, const T* input, const T* multiplier,
                                          T* output, SpfftScalingType scaling) noexcept {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    plan->plan.backward_multiply_forward(reinterpret_cast<const std::complex<T>*>(input),
                                         multiplier, reinterpret_cast<std::complex<T>*>(output),
                                         static_cast<spfft::ScalingType>(scaling));
  });
}

template <typename Handle, typename Result, typename Plan, typename Value>
SpfftError query_impl(const Handle* plan, Result* result, const char* name,
                      Value (Plan::*getter)() const noexcept) noexcept {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(result, name);
    *result = static_cast<Result>((plan->plan.*getter)());
  });
}

template <typename HandleStruct>
SpfftError plan_communicator_impl(const HandleStruct* plan, SpfftComm* comm,
                                  int* has_value) noexcept {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(comm, "comm");
    require_non_null(has_value, "has_value");
    auto opt = plan->plan.communicator();
    if (opt.has_value()) {
      auto handle = std::make_unique<SpfftComm_s>(SpfftComm_s{std::move(*opt)});
      *comm = handle.release();
      *has_value = 1;
    } else {
      *has_value = 0;
    }
  });
}

}  // namespace

extern "C" {

/* ============================================================
 * Errors
 * ============================================================ */

const char* spfft_error_string(SpfftError err) {
  switch (err) {
    case SPFFT_SUCCESS:
      return "Success";
    case SPFFT_GENERIC_ERROR:
      return "Generic error";
    case SPFFT_MEMORY_ALLOC_ERROR:
      return "Memory allocation error";
    case SPFFT_UNKNOWN_ERROR:
      return "Unknown error";
    case SPFFT_INTERNAL_ERROR:
      return "Internal error";
    case SPFFT_INPUT_ERROR:
      return "Invalid input error";
    case SPFFT_GPU_ERROR:
      return "GPU error";
    case SPFFT_GPU_FFT_ERROR:
      return "GPU FFT error";
    case SPFFT_MPI_ERROR:
      return "MPI error";
    case SPFFT_NOT_IMPLEMENTED_ERROR:
      return "Not implemented error";
  }
  return "Unknown error";
}

const char* spfft_last_error_message(void) { return spfft::detail::last_error_message().c_str(); }

/* ============================================================
 * Library Version & Capabilities
 * ============================================================ */

SpfftVersion spfft_version(void) {
  const auto v = spfft::version();
  return SpfftVersion{v.major, v.minor, v.patch};
}

int spfft_has_mpi(void) { return spfft::has_mpi() ? 1 : 0; }

int spfft_has_gpu(void) { return spfft::has_gpu() ? 1 : 0; }

int spfft_has_gpu_device(void) { return spfft::has_gpu_device() ? 1 : 0; }

/* ============================================================
 * Communicator
 * ============================================================ */

SpfftError spfft_comm_destroy(SpfftComm comm) {
#ifndef SPFFT_MPI
  return run_c_api([&] {
    if (comm) {
      throw spfft::NotImplementedError("SpFFT: Library was built without MPI support");
    }
  });
#else
  return destroy_handle_impl(comm);
#endif
}

SpfftError spfft_comm_rank(SpfftConstComm comm, int32_t* rank) {
  return run_c_api([&] {
    require_non_null(comm, "comm");
    require_non_null(rank, "rank");
#ifndef SPFFT_MPI
    throw spfft::NotImplementedError("SpFFT: Library was built without MPI support");
#else
    *rank = comm->comm.rank();
#endif
  });
}

SpfftError spfft_comm_size(SpfftConstComm comm, int32_t* size) {
  return run_c_api([&] {
    require_non_null(comm, "comm");
    require_non_null(size, "size");
#ifndef SPFFT_MPI
    throw spfft::NotImplementedError("SpFFT: Library was built without MPI support");
#else
    *size = comm->comm.size();
#endif
  });
}

#ifdef SPFFT_MPI
SpfftError spfft_mpi_comm_create(SpfftComm* comm, MPI_Comm mpi_comm) {
  return run_c_api([&] {
    require_non_null(comm, "comm");
    *comm = nullptr;
    auto handle =
        std::make_unique<SpfftComm_s>(SpfftComm_s{spfft::mpi::make_communicator(mpi_comm)});
    *comm = handle.release();
  });
}

SpfftError spfft_mpi_comm_create_fortran(SpfftComm* comm, MPI_Fint mpi_comm) {
  return run_c_api([&] {
    require_non_null(comm, "comm");
    *comm = nullptr;
    spfft::detail::check_mpi_usable();
    MPI_Comm c_comm = MPI_Comm_f2c(mpi_comm);
    auto handle = std::make_unique<SpfftComm_s>(SpfftComm_s{spfft::mpi::make_communicator(c_comm)});
    *comm = handle.release();
  });
}

SpfftError spfft_mpi_comm_native_handle(SpfftConstComm comm, MPI_Comm* mpi_comm) {
  return run_c_api([&] {
    require_non_null(comm, "comm");
    require_non_null(mpi_comm, "mpi_comm");
    *mpi_comm = spfft::mpi::native_handle(comm->comm);
  });
}

SpfftError spfft_mpi_comm_native_handle_fortran(SpfftConstComm comm, MPI_Fint* mpi_comm) {
  return run_c_api([&] {
    require_non_null(comm, "comm");
    require_non_null(mpi_comm, "mpi_comm");
    spfft::detail::check_mpi_usable();  // MPI_Comm_c2f is not allowed after MPI_Finalize
    *mpi_comm = MPI_Comm_c2f(spfft::mpi::native_handle(comm->comm));
  });
}
#endif

/* ============================================================
 * Options
 * ============================================================ */

SpfftError spfft_options_create(SpfftOptions* opts) {
  return run_c_api([&] {
    require_non_null(opts, "opts");
    *opts = nullptr;
    auto handle = std::make_unique<SpfftOptions_s>();
    *opts = handle.release();
  });
}

SpfftError spfft_options_destroy(SpfftOptions opts) { return destroy_handle_impl(opts); }

SpfftError spfft_options_set_processing_unit(SpfftOptions opts, SpfftProcessingUnit pu) {
  return run_c_api([&] {
    require_non_null(opts, "opts");
    opts->opts.set_processing_unit(static_cast<spfft::ProcessingUnit>(pu));
  });
}

SpfftError spfft_options_processing_unit(SpfftConstOptions opts, SpfftProcessingUnit* pu) {
  return run_c_api([&] {
    require_non_null(opts, "opts");
    require_non_null(pu, "pu");
    *pu = static_cast<SpfftProcessingUnit>(opts->opts.processing_unit());
  });
}

SpfftError spfft_options_set_num_threads(SpfftOptions opts, int32_t num_threads) {
  return run_c_api([&] {
    require_non_null(opts, "opts");
    opts->opts.set_num_threads(num_threads);
  });
}

SpfftError spfft_options_clear_num_threads(SpfftOptions opts) {
  return run_c_api([&] {
    require_non_null(opts, "opts");
    opts->opts.clear_num_threads();
  });
}

SpfftError spfft_options_num_threads(SpfftConstOptions opts, int32_t* num_threads, int* has_value) {
  return run_c_api([&] {
    require_non_null(opts, "opts");
    require_non_null(num_threads, "num_threads");
    require_non_null(has_value, "has_value");
    auto val = opts->opts.num_threads();
    if (val.has_value()) {
      *num_threads = *val;
      *has_value = 1;
    } else {
      *has_value = 0;
    }
  });
}

SpfftError spfft_options_set_allocator(SpfftOptions opts, const SpfftAllocator* allocator) {
  return run_c_api([&] {
    require_non_null(opts, "opts");
    if (!allocator) {
      opts->opts.set_allocator(nullptr);
      return;
    }
    if (!allocator->allocate || !allocator->deallocate) {
      throw spfft::InputError("SpFFT: Custom allocator allocate and deallocate must be non-NULL");
    }
    opts->opts.set_allocator(std::make_shared<spfft::detail::CAllocatorAdapter>(*allocator));
  });
}

SpfftError spfft_options_allocator(SpfftConstOptions opts, SpfftAllocator* allocator,
                                   int* has_value) {
  return run_c_api([&] {
    require_non_null(opts, "opts");
    require_non_null(allocator, "allocator");
    require_non_null(has_value, "has_value");
    auto alloc = opts->opts.allocator();
    if (const auto* adapter = dynamic_cast<const spfft::detail::CAllocatorAdapter*>(alloc.get())) {
      *allocator = adapter->descriptor();
      *has_value = 1;
    } else {
      *has_value = 0;
    }
  });
}

/* ============================================================
 * Plan3DSparseC2C — float
 * ============================================================ */

SpfftError spfft_plan_3d_sparse_c2c_float_create(SpfftPlan3DSparseC2CFloat* plan,
                                                 int32_t batch_size, int32_t dim_x, int32_t dim_y,
                                                 int32_t dim_z, int32_t num_elements,
                                                 const int32_t* indices, SpfftConstOptions opts) {
  return create_local_plan_impl<SpfftPlan3DSparseC2CFloat_s, spfft::Plan3DSparseC2C<float>>(
      plan, batch_size, dim_x, dim_y, dim_z, num_elements, indices, opts);
}

SpfftError spfft_plan_3d_sparse_c2c_float_create_distributed(
    SpfftPlan3DSparseC2CFloat* plan, SpfftConstComm comm, int32_t batch_size, int32_t dim_x,
    int32_t dim_y, int32_t dim_z, int32_t dim_z_local, int32_t num_local_elements,
    const int32_t* indices, SpfftConstOptions opts) {
  return create_distributed_plan_impl<SpfftPlan3DSparseC2CFloat_s, spfft::Plan3DSparseC2C<float>>(
      plan, comm, batch_size, dim_x, dim_y, dim_z, dim_z_local, num_local_elements, indices, opts);
}

SpfftError spfft_plan_3d_sparse_c2c_float_destroy(SpfftPlan3DSparseC2CFloat plan) {
  return destroy_handle_impl(plan);
}

SpfftError spfft_plan_3d_sparse_c2c_float_backward(SpfftPlan3DSparseC2CFloat plan,
                                                   const float* input, float* output,
                                                   SpfftScalingType scaling) {
  return transform_impl(plan, input, output, scaling, &decltype(plan->plan)::backward);
}

SpfftError spfft_plan_3d_sparse_c2c_float_forward(SpfftPlan3DSparseC2CFloat plan,
                                                  const float* input, float* output,
                                                  SpfftScalingType scaling) {
  return transform_impl(plan, input, output, scaling, &decltype(plan->plan)::forward);
}

SpfftError spfft_plan_3d_sparse_c2c_float_backward_multiply_forward(SpfftPlan3DSparseC2CFloat plan,
                                                                    const float* input,
                                                                    const float* multiplier,
                                                                    float* output,
                                                                    SpfftScalingType scaling) {
  return backward_multiply_forward_impl(plan, input, multiplier, output, scaling);
}

SpfftError spfft_plan_3d_sparse_c2c_float_batch_size(SpfftConstPlan3DSparseC2CFloat plan,
                                                     int32_t* batch_size) {
  return query_impl(plan, batch_size, "batch_size", &decltype(plan->plan)::batch_size);
}

SpfftError spfft_plan_3d_sparse_c2c_float_dim_x(SpfftConstPlan3DSparseC2CFloat plan,
                                                int32_t* dim_x) {
  return query_impl(plan, dim_x, "dim_x", &decltype(plan->plan)::dim_x);
}

SpfftError spfft_plan_3d_sparse_c2c_float_dim_y(SpfftConstPlan3DSparseC2CFloat plan,
                                                int32_t* dim_y) {
  return query_impl(plan, dim_y, "dim_y", &decltype(plan->plan)::dim_y);
}

SpfftError spfft_plan_3d_sparse_c2c_float_dim_z(SpfftConstPlan3DSparseC2CFloat plan,
                                                int32_t* dim_z) {
  return query_impl(plan, dim_z, "dim_z", &decltype(plan->plan)::dim_z);
}

SpfftError spfft_plan_3d_sparse_c2c_float_dim_z_local(SpfftConstPlan3DSparseC2CFloat plan,
                                                      int32_t* dim_z_local) {
  return query_impl(plan, dim_z_local, "dim_z_local", &decltype(plan->plan)::dim_z_local);
}

SpfftError spfft_plan_3d_sparse_c2c_float_local_z_offset(SpfftConstPlan3DSparseC2CFloat plan,
                                                         int32_t* local_z_offset) {
  return query_impl(plan, local_z_offset, "local_z_offset", &decltype(plan->plan)::local_z_offset);
}

SpfftError spfft_plan_3d_sparse_c2c_float_num_local_elements(SpfftConstPlan3DSparseC2CFloat plan,
                                                             int32_t* num_local_elements) {
  return query_impl(plan, num_local_elements, "num_local_elements",
                    &decltype(plan->plan)::num_local_elements);
}

SpfftError spfft_plan_3d_sparse_c2c_float_num_global_elements(SpfftConstPlan3DSparseC2CFloat plan,
                                                              int64_t* num_global_elements) {
  return query_impl(plan, num_global_elements, "num_global_elements",
                    &decltype(plan->plan)::num_global_elements);
}

SpfftError spfft_plan_3d_sparse_c2c_float_dense_buffer_size(SpfftConstPlan3DSparseC2CFloat plan,
                                                            size_t* dense_buffer_size) {
  return query_impl(plan, dense_buffer_size, "dense_buffer_size",
                    &decltype(plan->plan)::dense_buffer_size);
}

SpfftError spfft_plan_3d_sparse_c2c_float_sparse_buffer_size(SpfftConstPlan3DSparseC2CFloat plan,
                                                             size_t* sparse_buffer_size) {
  return query_impl(plan, sparse_buffer_size, "sparse_buffer_size",
                    &decltype(plan->plan)::sparse_buffer_size);
}

SpfftError spfft_plan_3d_sparse_c2c_float_processing_unit(SpfftConstPlan3DSparseC2CFloat plan,
                                                          SpfftProcessingUnit* pu) {
  return query_impl(plan, pu, "pu", &decltype(plan->plan)::processing_unit);
}

SpfftError spfft_plan_3d_sparse_c2c_float_num_threads(SpfftConstPlan3DSparseC2CFloat plan,
                                                      int32_t* num_threads) {
  return query_impl(plan, num_threads, "num_threads", &decltype(plan->plan)::num_threads);
}

SpfftError spfft_plan_3d_sparse_c2c_float_communicator(SpfftConstPlan3DSparseC2CFloat plan,
                                                       SpfftComm* comm, int* has_value) {
  return plan_communicator_impl(plan, comm, has_value);
}

/* ============================================================
 * Plan3DSparseC2C — double
 * ============================================================ */

SpfftError spfft_plan_3d_sparse_c2c_double_create(SpfftPlan3DSparseC2CDouble* plan,
                                                  int32_t batch_size, int32_t dim_x, int32_t dim_y,
                                                  int32_t dim_z, int32_t num_elements,
                                                  const int32_t* indices, SpfftConstOptions opts) {
  return create_local_plan_impl<SpfftPlan3DSparseC2CDouble_s, spfft::Plan3DSparseC2C<double>>(
      plan, batch_size, dim_x, dim_y, dim_z, num_elements, indices, opts);
}

SpfftError spfft_plan_3d_sparse_c2c_double_create_distributed(
    SpfftPlan3DSparseC2CDouble* plan, SpfftConstComm comm, int32_t batch_size, int32_t dim_x,
    int32_t dim_y, int32_t dim_z, int32_t dim_z_local, int32_t num_local_elements,
    const int32_t* indices, SpfftConstOptions opts) {
  return create_distributed_plan_impl<SpfftPlan3DSparseC2CDouble_s, spfft::Plan3DSparseC2C<double>>(
      plan, comm, batch_size, dim_x, dim_y, dim_z, dim_z_local, num_local_elements, indices, opts);
}

SpfftError spfft_plan_3d_sparse_c2c_double_destroy(SpfftPlan3DSparseC2CDouble plan) {
  return destroy_handle_impl(plan);
}

SpfftError spfft_plan_3d_sparse_c2c_double_backward(SpfftPlan3DSparseC2CDouble plan,
                                                    const double* input, double* output,
                                                    SpfftScalingType scaling) {
  return transform_impl(plan, input, output, scaling, &decltype(plan->plan)::backward);
}

SpfftError spfft_plan_3d_sparse_c2c_double_forward(SpfftPlan3DSparseC2CDouble plan,
                                                   const double* input, double* output,
                                                   SpfftScalingType scaling) {
  return transform_impl(plan, input, output, scaling, &decltype(plan->plan)::forward);
}

SpfftError spfft_plan_3d_sparse_c2c_double_backward_multiply_forward(
    SpfftPlan3DSparseC2CDouble plan, const double* input, const double* multiplier, double* output,
    SpfftScalingType scaling) {
  return backward_multiply_forward_impl(plan, input, multiplier, output, scaling);
}

SpfftError spfft_plan_3d_sparse_c2c_double_batch_size(SpfftConstPlan3DSparseC2CDouble plan,
                                                      int32_t* batch_size) {
  return query_impl(plan, batch_size, "batch_size", &decltype(plan->plan)::batch_size);
}

SpfftError spfft_plan_3d_sparse_c2c_double_dim_x(SpfftConstPlan3DSparseC2CDouble plan,
                                                 int32_t* dim_x) {
  return query_impl(plan, dim_x, "dim_x", &decltype(plan->plan)::dim_x);
}

SpfftError spfft_plan_3d_sparse_c2c_double_dim_y(SpfftConstPlan3DSparseC2CDouble plan,
                                                 int32_t* dim_y) {
  return query_impl(plan, dim_y, "dim_y", &decltype(plan->plan)::dim_y);
}

SpfftError spfft_plan_3d_sparse_c2c_double_dim_z(SpfftConstPlan3DSparseC2CDouble plan,
                                                 int32_t* dim_z) {
  return query_impl(plan, dim_z, "dim_z", &decltype(plan->plan)::dim_z);
}

SpfftError spfft_plan_3d_sparse_c2c_double_dim_z_local(SpfftConstPlan3DSparseC2CDouble plan,
                                                       int32_t* dim_z_local) {
  return query_impl(plan, dim_z_local, "dim_z_local", &decltype(plan->plan)::dim_z_local);
}

SpfftError spfft_plan_3d_sparse_c2c_double_local_z_offset(SpfftConstPlan3DSparseC2CDouble plan,
                                                          int32_t* local_z_offset) {
  return query_impl(plan, local_z_offset, "local_z_offset", &decltype(plan->plan)::local_z_offset);
}

SpfftError spfft_plan_3d_sparse_c2c_double_num_local_elements(SpfftConstPlan3DSparseC2CDouble plan,
                                                              int32_t* num_local_elements) {
  return query_impl(plan, num_local_elements, "num_local_elements",
                    &decltype(plan->plan)::num_local_elements);
}

SpfftError spfft_plan_3d_sparse_c2c_double_num_global_elements(SpfftConstPlan3DSparseC2CDouble plan,
                                                               int64_t* num_global_elements) {
  return query_impl(plan, num_global_elements, "num_global_elements",
                    &decltype(plan->plan)::num_global_elements);
}

SpfftError spfft_plan_3d_sparse_c2c_double_dense_buffer_size(SpfftConstPlan3DSparseC2CDouble plan,
                                                             size_t* dense_buffer_size) {
  return query_impl(plan, dense_buffer_size, "dense_buffer_size",
                    &decltype(plan->plan)::dense_buffer_size);
}

SpfftError spfft_plan_3d_sparse_c2c_double_sparse_buffer_size(SpfftConstPlan3DSparseC2CDouble plan,
                                                              size_t* sparse_buffer_size) {
  return query_impl(plan, sparse_buffer_size, "sparse_buffer_size",
                    &decltype(plan->plan)::sparse_buffer_size);
}

SpfftError spfft_plan_3d_sparse_c2c_double_processing_unit(SpfftConstPlan3DSparseC2CDouble plan,
                                                           SpfftProcessingUnit* pu) {
  return query_impl(plan, pu, "pu", &decltype(plan->plan)::processing_unit);
}

SpfftError spfft_plan_3d_sparse_c2c_double_num_threads(SpfftConstPlan3DSparseC2CDouble plan,
                                                       int32_t* num_threads) {
  return query_impl(plan, num_threads, "num_threads", &decltype(plan->plan)::num_threads);
}

SpfftError spfft_plan_3d_sparse_c2c_double_communicator(SpfftConstPlan3DSparseC2CDouble plan,
                                                        SpfftComm* comm, int* has_value) {
  return plan_communicator_impl(plan, comm, has_value);
}

/* ============================================================
 * Plan3DSparseR2C — float
 * ============================================================ */

SpfftError spfft_plan_3d_sparse_r2c_float_create(SpfftPlan3DSparseR2CFloat* plan,
                                                 int32_t batch_size, int32_t dim_x, int32_t dim_y,
                                                 int32_t dim_z, int32_t num_elements,
                                                 const int32_t* indices, SpfftConstOptions opts) {
  return create_local_plan_impl<SpfftPlan3DSparseR2CFloat_s, spfft::Plan3DSparseR2C<float>>(
      plan, batch_size, dim_x, dim_y, dim_z, num_elements, indices, opts);
}

SpfftError spfft_plan_3d_sparse_r2c_float_create_distributed(
    SpfftPlan3DSparseR2CFloat* plan, SpfftConstComm comm, int32_t batch_size, int32_t dim_x,
    int32_t dim_y, int32_t dim_z, int32_t dim_z_local, int32_t num_local_elements,
    const int32_t* indices, SpfftConstOptions opts) {
  return create_distributed_plan_impl<SpfftPlan3DSparseR2CFloat_s, spfft::Plan3DSparseR2C<float>>(
      plan, comm, batch_size, dim_x, dim_y, dim_z, dim_z_local, num_local_elements, indices, opts);
}

SpfftError spfft_plan_3d_sparse_r2c_float_destroy(SpfftPlan3DSparseR2CFloat plan) {
  return destroy_handle_impl(plan);
}

SpfftError spfft_plan_3d_sparse_r2c_float_backward(SpfftPlan3DSparseR2CFloat plan,
                                                   const float* input, float* output,
                                                   SpfftScalingType scaling) {
  return transform_impl(plan, input, output, scaling, &decltype(plan->plan)::backward);
}

SpfftError spfft_plan_3d_sparse_r2c_float_forward(SpfftPlan3DSparseR2CFloat plan,
                                                  const float* input, float* output,
                                                  SpfftScalingType scaling) {
  return transform_impl(plan, input, output, scaling, &decltype(plan->plan)::forward);
}

SpfftError spfft_plan_3d_sparse_r2c_float_backward_multiply_forward(SpfftPlan3DSparseR2CFloat plan,
                                                                    const float* input,
                                                                    const float* multiplier,
                                                                    float* output,
                                                                    SpfftScalingType scaling) {
  return backward_multiply_forward_impl(plan, input, multiplier, output, scaling);
}

SpfftError spfft_plan_3d_sparse_r2c_float_batch_size(SpfftConstPlan3DSparseR2CFloat plan,
                                                     int32_t* batch_size) {
  return query_impl(plan, batch_size, "batch_size", &decltype(plan->plan)::batch_size);
}

SpfftError spfft_plan_3d_sparse_r2c_float_dim_x(SpfftConstPlan3DSparseR2CFloat plan,
                                                int32_t* dim_x) {
  return query_impl(plan, dim_x, "dim_x", &decltype(plan->plan)::dim_x);
}

SpfftError spfft_plan_3d_sparse_r2c_float_dim_y(SpfftConstPlan3DSparseR2CFloat plan,
                                                int32_t* dim_y) {
  return query_impl(plan, dim_y, "dim_y", &decltype(plan->plan)::dim_y);
}

SpfftError spfft_plan_3d_sparse_r2c_float_dim_z(SpfftConstPlan3DSparseR2CFloat plan,
                                                int32_t* dim_z) {
  return query_impl(plan, dim_z, "dim_z", &decltype(plan->plan)::dim_z);
}

SpfftError spfft_plan_3d_sparse_r2c_float_dim_z_local(SpfftConstPlan3DSparseR2CFloat plan,
                                                      int32_t* dim_z_local) {
  return query_impl(plan, dim_z_local, "dim_z_local", &decltype(plan->plan)::dim_z_local);
}

SpfftError spfft_plan_3d_sparse_r2c_float_local_z_offset(SpfftConstPlan3DSparseR2CFloat plan,
                                                         int32_t* local_z_offset) {
  return query_impl(plan, local_z_offset, "local_z_offset", &decltype(plan->plan)::local_z_offset);
}

SpfftError spfft_plan_3d_sparse_r2c_float_num_local_elements(SpfftConstPlan3DSparseR2CFloat plan,
                                                             int32_t* num_local_elements) {
  return query_impl(plan, num_local_elements, "num_local_elements",
                    &decltype(plan->plan)::num_local_elements);
}

SpfftError spfft_plan_3d_sparse_r2c_float_num_global_elements(SpfftConstPlan3DSparseR2CFloat plan,
                                                              int64_t* num_global_elements) {
  return query_impl(plan, num_global_elements, "num_global_elements",
                    &decltype(plan->plan)::num_global_elements);
}

SpfftError spfft_plan_3d_sparse_r2c_float_dense_buffer_size(SpfftConstPlan3DSparseR2CFloat plan,
                                                            size_t* dense_buffer_size) {
  return query_impl(plan, dense_buffer_size, "dense_buffer_size",
                    &decltype(plan->plan)::dense_buffer_size);
}

SpfftError spfft_plan_3d_sparse_r2c_float_sparse_buffer_size(SpfftConstPlan3DSparseR2CFloat plan,
                                                             size_t* sparse_buffer_size) {
  return query_impl(plan, sparse_buffer_size, "sparse_buffer_size",
                    &decltype(plan->plan)::sparse_buffer_size);
}

SpfftError spfft_plan_3d_sparse_r2c_float_processing_unit(SpfftConstPlan3DSparseR2CFloat plan,
                                                          SpfftProcessingUnit* pu) {
  return query_impl(plan, pu, "pu", &decltype(plan->plan)::processing_unit);
}

SpfftError spfft_plan_3d_sparse_r2c_float_num_threads(SpfftConstPlan3DSparseR2CFloat plan,
                                                      int32_t* num_threads) {
  return query_impl(plan, num_threads, "num_threads", &decltype(plan->plan)::num_threads);
}

SpfftError spfft_plan_3d_sparse_r2c_float_communicator(SpfftConstPlan3DSparseR2CFloat plan,
                                                       SpfftComm* comm, int* has_value) {
  return plan_communicator_impl(plan, comm, has_value);
}

/* ============================================================
 * Plan3DSparseR2C — double
 * ============================================================ */

SpfftError spfft_plan_3d_sparse_r2c_double_create(SpfftPlan3DSparseR2CDouble* plan,
                                                  int32_t batch_size, int32_t dim_x, int32_t dim_y,
                                                  int32_t dim_z, int32_t num_elements,
                                                  const int32_t* indices, SpfftConstOptions opts) {
  return create_local_plan_impl<SpfftPlan3DSparseR2CDouble_s, spfft::Plan3DSparseR2C<double>>(
      plan, batch_size, dim_x, dim_y, dim_z, num_elements, indices, opts);
}

SpfftError spfft_plan_3d_sparse_r2c_double_create_distributed(
    SpfftPlan3DSparseR2CDouble* plan, SpfftConstComm comm, int32_t batch_size, int32_t dim_x,
    int32_t dim_y, int32_t dim_z, int32_t dim_z_local, int32_t num_local_elements,
    const int32_t* indices, SpfftConstOptions opts) {
  return create_distributed_plan_impl<SpfftPlan3DSparseR2CDouble_s, spfft::Plan3DSparseR2C<double>>(
      plan, comm, batch_size, dim_x, dim_y, dim_z, dim_z_local, num_local_elements, indices, opts);
}

SpfftError spfft_plan_3d_sparse_r2c_double_destroy(SpfftPlan3DSparseR2CDouble plan) {
  return destroy_handle_impl(plan);
}

SpfftError spfft_plan_3d_sparse_r2c_double_backward(SpfftPlan3DSparseR2CDouble plan,
                                                    const double* input, double* output,
                                                    SpfftScalingType scaling) {
  return transform_impl(plan, input, output, scaling, &decltype(plan->plan)::backward);
}

SpfftError spfft_plan_3d_sparse_r2c_double_forward(SpfftPlan3DSparseR2CDouble plan,
                                                   const double* input, double* output,
                                                   SpfftScalingType scaling) {
  return transform_impl(plan, input, output, scaling, &decltype(plan->plan)::forward);
}

SpfftError spfft_plan_3d_sparse_r2c_double_backward_multiply_forward(
    SpfftPlan3DSparseR2CDouble plan, const double* input, const double* multiplier, double* output,
    SpfftScalingType scaling) {
  return backward_multiply_forward_impl(plan, input, multiplier, output, scaling);
}

SpfftError spfft_plan_3d_sparse_r2c_double_batch_size(SpfftConstPlan3DSparseR2CDouble plan,
                                                      int32_t* batch_size) {
  return query_impl(plan, batch_size, "batch_size", &decltype(plan->plan)::batch_size);
}

SpfftError spfft_plan_3d_sparse_r2c_double_dim_x(SpfftConstPlan3DSparseR2CDouble plan,
                                                 int32_t* dim_x) {
  return query_impl(plan, dim_x, "dim_x", &decltype(plan->plan)::dim_x);
}

SpfftError spfft_plan_3d_sparse_r2c_double_dim_y(SpfftConstPlan3DSparseR2CDouble plan,
                                                 int32_t* dim_y) {
  return query_impl(plan, dim_y, "dim_y", &decltype(plan->plan)::dim_y);
}

SpfftError spfft_plan_3d_sparse_r2c_double_dim_z(SpfftConstPlan3DSparseR2CDouble plan,
                                                 int32_t* dim_z) {
  return query_impl(plan, dim_z, "dim_z", &decltype(plan->plan)::dim_z);
}

SpfftError spfft_plan_3d_sparse_r2c_double_dim_z_local(SpfftConstPlan3DSparseR2CDouble plan,
                                                       int32_t* dim_z_local) {
  return query_impl(plan, dim_z_local, "dim_z_local", &decltype(plan->plan)::dim_z_local);
}

SpfftError spfft_plan_3d_sparse_r2c_double_local_z_offset(SpfftConstPlan3DSparseR2CDouble plan,
                                                          int32_t* local_z_offset) {
  return query_impl(plan, local_z_offset, "local_z_offset", &decltype(plan->plan)::local_z_offset);
}

SpfftError spfft_plan_3d_sparse_r2c_double_num_local_elements(SpfftConstPlan3DSparseR2CDouble plan,
                                                              int32_t* num_local_elements) {
  return query_impl(plan, num_local_elements, "num_local_elements",
                    &decltype(plan->plan)::num_local_elements);
}

SpfftError spfft_plan_3d_sparse_r2c_double_num_global_elements(SpfftConstPlan3DSparseR2CDouble plan,
                                                               int64_t* num_global_elements) {
  return query_impl(plan, num_global_elements, "num_global_elements",
                    &decltype(plan->plan)::num_global_elements);
}

SpfftError spfft_plan_3d_sparse_r2c_double_dense_buffer_size(SpfftConstPlan3DSparseR2CDouble plan,
                                                             size_t* dense_buffer_size) {
  return query_impl(plan, dense_buffer_size, "dense_buffer_size",
                    &decltype(plan->plan)::dense_buffer_size);
}

SpfftError spfft_plan_3d_sparse_r2c_double_sparse_buffer_size(SpfftConstPlan3DSparseR2CDouble plan,
                                                              size_t* sparse_buffer_size) {
  return query_impl(plan, sparse_buffer_size, "sparse_buffer_size",
                    &decltype(plan->plan)::sparse_buffer_size);
}

SpfftError spfft_plan_3d_sparse_r2c_double_processing_unit(SpfftConstPlan3DSparseR2CDouble plan,
                                                           SpfftProcessingUnit* pu) {
  return query_impl(plan, pu, "pu", &decltype(plan->plan)::processing_unit);
}

SpfftError spfft_plan_3d_sparse_r2c_double_num_threads(SpfftConstPlan3DSparseR2CDouble plan,
                                                       int32_t* num_threads) {
  return query_impl(plan, num_threads, "num_threads", &decltype(plan->plan)::num_threads);
}

SpfftError spfft_plan_3d_sparse_r2c_double_communicator(SpfftConstPlan3DSparseR2CDouble plan,
                                                        SpfftComm* comm, int* has_value) {
  return plan_communicator_impl(plan, comm, has_value);
}

}  // extern "C"
