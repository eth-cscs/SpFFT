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
    auto handle = std::make_unique<HandleStruct>(HandleStruct{PlanType(
        comm->comm, batch_size, dim_x, dim_y, dim_z, dim_z_local, span, extra..., effective_opts)});
    *out_plan = handle.release();
#endif
  });
}

template <typename HandleStruct>
SpfftError destroy_handle_impl(HandleStruct* handle) noexcept {
  return run_c_api([&] { delete handle; });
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
 * PlanC2C — float
 * ============================================================ */

SpfftError spfft_plan_c2c_float_create(SpfftPlanC2CFloat* plan, int32_t batch_size, int32_t dim_x,
                                       int32_t dim_y, int32_t dim_z, int32_t num_elements,
                                       const int32_t* indices,
                                       SpfftExponentSign sparse_to_dense_sign,
                                       SpfftConstOptions opts) {
  return create_local_plan_impl<SpfftPlanC2CFloat_s, spfft::PlanC2C<float>>(
      plan, batch_size, dim_x, dim_y, dim_z, num_elements, indices, opts,
      static_cast<spfft::ExponentSign>(sparse_to_dense_sign));
}

SpfftError spfft_plan_c2c_float_create_distributed(
    SpfftPlanC2CFloat* plan, SpfftConstComm comm, int32_t batch_size, int32_t dim_x, int32_t dim_y,
    int32_t dim_z, int32_t dim_z_local, int32_t num_local_elements, const int32_t* indices,
    SpfftExponentSign sparse_to_dense_sign, SpfftConstOptions opts) {
  return create_distributed_plan_impl<SpfftPlanC2CFloat_s, spfft::PlanC2C<float>>(
      plan, comm, batch_size, dim_x, dim_y, dim_z, dim_z_local, num_local_elements, indices, opts,
      static_cast<spfft::ExponentSign>(sparse_to_dense_sign));
}

SpfftError spfft_plan_c2c_float_destroy(SpfftPlanC2CFloat plan) {
  return destroy_handle_impl(plan);
}

SpfftError spfft_plan_c2c_float_sparse_to_dense(SpfftPlanC2CFloat plan, const float* input,
                                                float* output, SpfftScalingType scaling) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    plan->plan.sparse_to_dense(reinterpret_cast<const std::complex<float>*>(input),
                               reinterpret_cast<std::complex<float>*>(output),
                               static_cast<spfft::ScalingType>(scaling));
  });
}

SpfftError spfft_plan_c2c_float_dense_to_sparse(SpfftPlanC2CFloat plan, const float* input,
                                                float* output, SpfftScalingType scaling) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    plan->plan.dense_to_sparse(reinterpret_cast<const std::complex<float>*>(input),
                               reinterpret_cast<std::complex<float>*>(output),
                               static_cast<spfft::ScalingType>(scaling));
  });
}

SpfftError spfft_plan_c2c_float_sparse_to_dense_sign(SpfftConstPlanC2CFloat plan,
                                                     SpfftExponentSign* sign) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(sign, "sign");
    *sign = static_cast<SpfftExponentSign>(plan->plan.sparse_to_dense_sign());
  });
}

SpfftError spfft_plan_c2c_float_batch_size(SpfftConstPlanC2CFloat plan, int32_t* batch_size) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(batch_size, "batch_size");
    *batch_size = plan->plan.batch_size();
  });
}

SpfftError spfft_plan_c2c_float_dim_x(SpfftConstPlanC2CFloat plan, int32_t* dim_x) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(dim_x, "dim_x");
    *dim_x = plan->plan.dim_x();
  });
}

SpfftError spfft_plan_c2c_float_dim_y(SpfftConstPlanC2CFloat plan, int32_t* dim_y) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(dim_y, "dim_y");
    *dim_y = plan->plan.dim_y();
  });
}

SpfftError spfft_plan_c2c_float_dim_z(SpfftConstPlanC2CFloat plan, int32_t* dim_z) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(dim_z, "dim_z");
    *dim_z = plan->plan.dim_z();
  });
}

SpfftError spfft_plan_c2c_float_dim_z_local(SpfftConstPlanC2CFloat plan, int32_t* dim_z_local) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(dim_z_local, "dim_z_local");
    *dim_z_local = plan->plan.dim_z_local();
  });
}

SpfftError spfft_plan_c2c_float_local_z_offset(SpfftConstPlanC2CFloat plan,
                                               int32_t* local_z_offset) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(local_z_offset, "local_z_offset");
    *local_z_offset = plan->plan.local_z_offset();
  });
}

SpfftError spfft_plan_c2c_float_num_local_elements(SpfftConstPlanC2CFloat plan,
                                                   int32_t* num_local_elements) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(num_local_elements, "num_local_elements");
    *num_local_elements = plan->plan.num_local_elements();
  });
}

SpfftError spfft_plan_c2c_float_num_global_elements(SpfftConstPlanC2CFloat plan,
                                                    int64_t* num_global_elements) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(num_global_elements, "num_global_elements");
    *num_global_elements = plan->plan.num_global_elements();
  });
}

SpfftError spfft_plan_c2c_float_dense_buffer_size(SpfftConstPlanC2CFloat plan,
                                                  size_t* dense_buffer_size) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(dense_buffer_size, "dense_buffer_size");
    *dense_buffer_size = plan->plan.dense_buffer_size();
  });
}

SpfftError spfft_plan_c2c_float_sparse_buffer_size(SpfftConstPlanC2CFloat plan,
                                                   size_t* sparse_buffer_size) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(sparse_buffer_size, "sparse_buffer_size");
    *sparse_buffer_size = plan->plan.sparse_buffer_size();
  });
}

SpfftError spfft_plan_c2c_float_processing_unit(SpfftConstPlanC2CFloat plan,
                                                SpfftProcessingUnit* pu) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(pu, "pu");
    *pu = static_cast<SpfftProcessingUnit>(plan->plan.processing_unit());
  });
}

SpfftError spfft_plan_c2c_float_num_threads(SpfftConstPlanC2CFloat plan, int32_t* num_threads) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(num_threads, "num_threads");
    *num_threads = plan->plan.num_threads();
  });
}

SpfftError spfft_plan_c2c_float_communicator(SpfftConstPlanC2CFloat plan, SpfftComm* comm,
                                             int* has_value) {
  return plan_communicator_impl(plan, comm, has_value);
}

/* ============================================================
 * PlanC2C — double
 * ============================================================ */

SpfftError spfft_plan_c2c_double_create(SpfftPlanC2CDouble* plan, int32_t batch_size, int32_t dim_x,
                                        int32_t dim_y, int32_t dim_z, int32_t num_elements,
                                        const int32_t* indices,
                                        SpfftExponentSign sparse_to_dense_sign,
                                        SpfftConstOptions opts) {
  return create_local_plan_impl<SpfftPlanC2CDouble_s, spfft::PlanC2C<double>>(
      plan, batch_size, dim_x, dim_y, dim_z, num_elements, indices, opts,
      static_cast<spfft::ExponentSign>(sparse_to_dense_sign));
}

SpfftError spfft_plan_c2c_double_create_distributed(
    SpfftPlanC2CDouble* plan, SpfftConstComm comm, int32_t batch_size, int32_t dim_x, int32_t dim_y,
    int32_t dim_z, int32_t dim_z_local, int32_t num_local_elements, const int32_t* indices,
    SpfftExponentSign sparse_to_dense_sign, SpfftConstOptions opts) {
  return create_distributed_plan_impl<SpfftPlanC2CDouble_s, spfft::PlanC2C<double>>(
      plan, comm, batch_size, dim_x, dim_y, dim_z, dim_z_local, num_local_elements, indices, opts,
      static_cast<spfft::ExponentSign>(sparse_to_dense_sign));
}

SpfftError spfft_plan_c2c_double_destroy(SpfftPlanC2CDouble plan) {
  return destroy_handle_impl(plan);
}

SpfftError spfft_plan_c2c_double_sparse_to_dense(SpfftPlanC2CDouble plan, const double* input,
                                                 double* output, SpfftScalingType scaling) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    plan->plan.sparse_to_dense(reinterpret_cast<const std::complex<double>*>(input),
                               reinterpret_cast<std::complex<double>*>(output),
                               static_cast<spfft::ScalingType>(scaling));
  });
}

SpfftError spfft_plan_c2c_double_dense_to_sparse(SpfftPlanC2CDouble plan, const double* input,
                                                 double* output, SpfftScalingType scaling) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    plan->plan.dense_to_sparse(reinterpret_cast<const std::complex<double>*>(input),
                               reinterpret_cast<std::complex<double>*>(output),
                               static_cast<spfft::ScalingType>(scaling));
  });
}

SpfftError spfft_plan_c2c_double_sparse_to_dense_sign(SpfftConstPlanC2CDouble plan,
                                                      SpfftExponentSign* sign) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(sign, "sign");
    *sign = static_cast<SpfftExponentSign>(plan->plan.sparse_to_dense_sign());
  });
}

SpfftError spfft_plan_c2c_double_batch_size(SpfftConstPlanC2CDouble plan, int32_t* batch_size) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(batch_size, "batch_size");
    *batch_size = plan->plan.batch_size();
  });
}

SpfftError spfft_plan_c2c_double_dim_x(SpfftConstPlanC2CDouble plan, int32_t* dim_x) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(dim_x, "dim_x");
    *dim_x = plan->plan.dim_x();
  });
}

SpfftError spfft_plan_c2c_double_dim_y(SpfftConstPlanC2CDouble plan, int32_t* dim_y) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(dim_y, "dim_y");
    *dim_y = plan->plan.dim_y();
  });
}

SpfftError spfft_plan_c2c_double_dim_z(SpfftConstPlanC2CDouble plan, int32_t* dim_z) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(dim_z, "dim_z");
    *dim_z = plan->plan.dim_z();
  });
}

SpfftError spfft_plan_c2c_double_dim_z_local(SpfftConstPlanC2CDouble plan, int32_t* dim_z_local) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(dim_z_local, "dim_z_local");
    *dim_z_local = plan->plan.dim_z_local();
  });
}

SpfftError spfft_plan_c2c_double_local_z_offset(SpfftConstPlanC2CDouble plan,
                                                int32_t* local_z_offset) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(local_z_offset, "local_z_offset");
    *local_z_offset = plan->plan.local_z_offset();
  });
}

SpfftError spfft_plan_c2c_double_num_local_elements(SpfftConstPlanC2CDouble plan,
                                                    int32_t* num_local_elements) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(num_local_elements, "num_local_elements");
    *num_local_elements = plan->plan.num_local_elements();
  });
}

SpfftError spfft_plan_c2c_double_num_global_elements(SpfftConstPlanC2CDouble plan,
                                                     int64_t* num_global_elements) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(num_global_elements, "num_global_elements");
    *num_global_elements = plan->plan.num_global_elements();
  });
}

SpfftError spfft_plan_c2c_double_dense_buffer_size(SpfftConstPlanC2CDouble plan,
                                                   size_t* dense_buffer_size) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(dense_buffer_size, "dense_buffer_size");
    *dense_buffer_size = plan->plan.dense_buffer_size();
  });
}

SpfftError spfft_plan_c2c_double_sparse_buffer_size(SpfftConstPlanC2CDouble plan,
                                                    size_t* sparse_buffer_size) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(sparse_buffer_size, "sparse_buffer_size");
    *sparse_buffer_size = plan->plan.sparse_buffer_size();
  });
}

SpfftError spfft_plan_c2c_double_processing_unit(SpfftConstPlanC2CDouble plan,
                                                 SpfftProcessingUnit* pu) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(pu, "pu");
    *pu = static_cast<SpfftProcessingUnit>(plan->plan.processing_unit());
  });
}

SpfftError spfft_plan_c2c_double_num_threads(SpfftConstPlanC2CDouble plan, int32_t* num_threads) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(num_threads, "num_threads");
    *num_threads = plan->plan.num_threads();
  });
}

SpfftError spfft_plan_c2c_double_communicator(SpfftConstPlanC2CDouble plan, SpfftComm* comm,
                                              int* has_value) {
  return plan_communicator_impl(plan, comm, has_value);
}

/* ============================================================
 * PlanR2C — float
 * ============================================================ */

SpfftError spfft_plan_r2c_float_create(SpfftPlanR2CFloat* plan, int32_t batch_size, int32_t dim_x,
                                       int32_t dim_y, int32_t dim_z, int32_t num_elements,
                                       const int32_t* indices, SpfftConstOptions opts) {
  return create_local_plan_impl<SpfftPlanR2CFloat_s, spfft::PlanR2C<float>>(
      plan, batch_size, dim_x, dim_y, dim_z, num_elements, indices, opts);
}

SpfftError spfft_plan_r2c_float_create_distributed(SpfftPlanR2CFloat* plan, SpfftConstComm comm,
                                                   int32_t batch_size, int32_t dim_x, int32_t dim_y,
                                                   int32_t dim_z, int32_t dim_z_local,
                                                   int32_t num_local_elements,
                                                   const int32_t* indices, SpfftConstOptions opts) {
  return create_distributed_plan_impl<SpfftPlanR2CFloat_s, spfft::PlanR2C<float>>(
      plan, comm, batch_size, dim_x, dim_y, dim_z, dim_z_local, num_local_elements, indices, opts);
}

SpfftError spfft_plan_r2c_float_destroy(SpfftPlanR2CFloat plan) {
  return destroy_handle_impl(plan);
}

SpfftError spfft_plan_r2c_float_sparse_to_dense(SpfftPlanR2CFloat plan, const float* input,
                                                float* output, SpfftScalingType scaling) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    plan->plan.sparse_to_dense(reinterpret_cast<const std::complex<float>*>(input), output,
                               static_cast<spfft::ScalingType>(scaling));
  });
}

SpfftError spfft_plan_r2c_float_dense_to_sparse(SpfftPlanR2CFloat plan, const float* input,
                                                float* output, SpfftScalingType scaling) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    plan->plan.dense_to_sparse(input, reinterpret_cast<std::complex<float>*>(output),
                               static_cast<spfft::ScalingType>(scaling));
  });
}

SpfftError spfft_plan_r2c_float_batch_size(SpfftConstPlanR2CFloat plan, int32_t* batch_size) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(batch_size, "batch_size");
    *batch_size = plan->plan.batch_size();
  });
}

SpfftError spfft_plan_r2c_float_dim_x(SpfftConstPlanR2CFloat plan, int32_t* dim_x) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(dim_x, "dim_x");
    *dim_x = plan->plan.dim_x();
  });
}

SpfftError spfft_plan_r2c_float_dim_y(SpfftConstPlanR2CFloat plan, int32_t* dim_y) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(dim_y, "dim_y");
    *dim_y = plan->plan.dim_y();
  });
}

SpfftError spfft_plan_r2c_float_dim_z(SpfftConstPlanR2CFloat plan, int32_t* dim_z) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(dim_z, "dim_z");
    *dim_z = plan->plan.dim_z();
  });
}

SpfftError spfft_plan_r2c_float_dim_z_local(SpfftConstPlanR2CFloat plan, int32_t* dim_z_local) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(dim_z_local, "dim_z_local");
    *dim_z_local = plan->plan.dim_z_local();
  });
}

SpfftError spfft_plan_r2c_float_local_z_offset(SpfftConstPlanR2CFloat plan,
                                               int32_t* local_z_offset) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(local_z_offset, "local_z_offset");
    *local_z_offset = plan->plan.local_z_offset();
  });
}

SpfftError spfft_plan_r2c_float_num_local_elements(SpfftConstPlanR2CFloat plan,
                                                   int32_t* num_local_elements) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(num_local_elements, "num_local_elements");
    *num_local_elements = plan->plan.num_local_elements();
  });
}

SpfftError spfft_plan_r2c_float_num_global_elements(SpfftConstPlanR2CFloat plan,
                                                    int64_t* num_global_elements) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(num_global_elements, "num_global_elements");
    *num_global_elements = plan->plan.num_global_elements();
  });
}

SpfftError spfft_plan_r2c_float_dense_buffer_size(SpfftConstPlanR2CFloat plan,
                                                  size_t* dense_buffer_size) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(dense_buffer_size, "dense_buffer_size");
    *dense_buffer_size = plan->plan.dense_buffer_size();
  });
}

SpfftError spfft_plan_r2c_float_sparse_buffer_size(SpfftConstPlanR2CFloat plan,
                                                   size_t* sparse_buffer_size) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(sparse_buffer_size, "sparse_buffer_size");
    *sparse_buffer_size = plan->plan.sparse_buffer_size();
  });
}

SpfftError spfft_plan_r2c_float_processing_unit(SpfftConstPlanR2CFloat plan,
                                                SpfftProcessingUnit* pu) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(pu, "pu");
    *pu = static_cast<SpfftProcessingUnit>(plan->plan.processing_unit());
  });
}

SpfftError spfft_plan_r2c_float_num_threads(SpfftConstPlanR2CFloat plan, int32_t* num_threads) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(num_threads, "num_threads");
    *num_threads = plan->plan.num_threads();
  });
}

SpfftError spfft_plan_r2c_float_communicator(SpfftConstPlanR2CFloat plan, SpfftComm* comm,
                                             int* has_value) {
  return plan_communicator_impl(plan, comm, has_value);
}

/* ============================================================
 * PlanR2C — double
 * ============================================================ */

SpfftError spfft_plan_r2c_double_create(SpfftPlanR2CDouble* plan, int32_t batch_size, int32_t dim_x,
                                        int32_t dim_y, int32_t dim_z, int32_t num_elements,
                                        const int32_t* indices, SpfftConstOptions opts) {
  return create_local_plan_impl<SpfftPlanR2CDouble_s, spfft::PlanR2C<double>>(
      plan, batch_size, dim_x, dim_y, dim_z, num_elements, indices, opts);
}

SpfftError spfft_plan_r2c_double_create_distributed(SpfftPlanR2CDouble* plan, SpfftConstComm comm,
                                                    int32_t batch_size, int32_t dim_x,
                                                    int32_t dim_y, int32_t dim_z,
                                                    int32_t dim_z_local, int32_t num_local_elements,
                                                    const int32_t* indices,
                                                    SpfftConstOptions opts) {
  return create_distributed_plan_impl<SpfftPlanR2CDouble_s, spfft::PlanR2C<double>>(
      plan, comm, batch_size, dim_x, dim_y, dim_z, dim_z_local, num_local_elements, indices, opts);
}

SpfftError spfft_plan_r2c_double_destroy(SpfftPlanR2CDouble plan) {
  return destroy_handle_impl(plan);
}

SpfftError spfft_plan_r2c_double_sparse_to_dense(SpfftPlanR2CDouble plan, const double* input,
                                                 double* output, SpfftScalingType scaling) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    plan->plan.sparse_to_dense(reinterpret_cast<const std::complex<double>*>(input), output,
                               static_cast<spfft::ScalingType>(scaling));
  });
}

SpfftError spfft_plan_r2c_double_dense_to_sparse(SpfftPlanR2CDouble plan, const double* input,
                                                 double* output, SpfftScalingType scaling) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    plan->plan.dense_to_sparse(input, reinterpret_cast<std::complex<double>*>(output),
                               static_cast<spfft::ScalingType>(scaling));
  });
}

SpfftError spfft_plan_r2c_double_batch_size(SpfftConstPlanR2CDouble plan, int32_t* batch_size) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(batch_size, "batch_size");
    *batch_size = plan->plan.batch_size();
  });
}

SpfftError spfft_plan_r2c_double_dim_x(SpfftConstPlanR2CDouble plan, int32_t* dim_x) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(dim_x, "dim_x");
    *dim_x = plan->plan.dim_x();
  });
}

SpfftError spfft_plan_r2c_double_dim_y(SpfftConstPlanR2CDouble plan, int32_t* dim_y) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(dim_y, "dim_y");
    *dim_y = plan->plan.dim_y();
  });
}

SpfftError spfft_plan_r2c_double_dim_z(SpfftConstPlanR2CDouble plan, int32_t* dim_z) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(dim_z, "dim_z");
    *dim_z = plan->plan.dim_z();
  });
}

SpfftError spfft_plan_r2c_double_dim_z_local(SpfftConstPlanR2CDouble plan, int32_t* dim_z_local) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(dim_z_local, "dim_z_local");
    *dim_z_local = plan->plan.dim_z_local();
  });
}

SpfftError spfft_plan_r2c_double_local_z_offset(SpfftConstPlanR2CDouble plan,
                                                int32_t* local_z_offset) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(local_z_offset, "local_z_offset");
    *local_z_offset = plan->plan.local_z_offset();
  });
}

SpfftError spfft_plan_r2c_double_num_local_elements(SpfftConstPlanR2CDouble plan,
                                                    int32_t* num_local_elements) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(num_local_elements, "num_local_elements");
    *num_local_elements = plan->plan.num_local_elements();
  });
}

SpfftError spfft_plan_r2c_double_num_global_elements(SpfftConstPlanR2CDouble plan,
                                                     int64_t* num_global_elements) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(num_global_elements, "num_global_elements");
    *num_global_elements = plan->plan.num_global_elements();
  });
}

SpfftError spfft_plan_r2c_double_dense_buffer_size(SpfftConstPlanR2CDouble plan,
                                                   size_t* dense_buffer_size) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(dense_buffer_size, "dense_buffer_size");
    *dense_buffer_size = plan->plan.dense_buffer_size();
  });
}

SpfftError spfft_plan_r2c_double_sparse_buffer_size(SpfftConstPlanR2CDouble plan,
                                                    size_t* sparse_buffer_size) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(sparse_buffer_size, "sparse_buffer_size");
    *sparse_buffer_size = plan->plan.sparse_buffer_size();
  });
}

SpfftError spfft_plan_r2c_double_processing_unit(SpfftConstPlanR2CDouble plan,
                                                 SpfftProcessingUnit* pu) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(pu, "pu");
    *pu = static_cast<SpfftProcessingUnit>(plan->plan.processing_unit());
  });
}

SpfftError spfft_plan_r2c_double_num_threads(SpfftConstPlanR2CDouble plan, int32_t* num_threads) {
  return run_c_api([&] {
    require_non_null(plan, "plan");
    require_non_null(num_threads, "num_threads");
    *num_threads = plan->plan.num_threads();
  });
}

SpfftError spfft_plan_r2c_double_communicator(SpfftConstPlanR2CDouble plan, SpfftComm* comm,
                                              int* has_value) {
  return plan_communicator_impl(plan, comm, has_value);
}

}  // extern "C"
