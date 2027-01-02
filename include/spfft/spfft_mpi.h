/* SPDX-License-Identifier: BSD-3-Clause */

#pragma once

/**
 * @file spfft_mpi.h
 * @brief MPI-specific C API. Only installed in builds with MPI support.
 *
 * This is the only public SpFFT C header that includes `<mpi.h>`. It is intentionally not
 * included by `<spfft/spfft.h>`.
 *
 * @code
 * SpfftComm comm;
 * spfft_mpi_comm_create(&comm, MPI_COMM_WORLD);
 *
 * SpfftOptions opts;
 * spfft_options_create(&opts);
 *
 * SpfftPlan3DSparseC2CDouble plan;
 * spfft_plan_3d_sparse_c2c_double_create_distributed(&plan, comm, dim_x, dim_y, dim_z, dim_z_local,
 *                                                    num_local_elements, indices, opts);
 * spfft_comm_destroy(comm);  // the plan keeps its own reference
 * spfft_options_destroy(opts);
 * @endcode
 */

#include <spfft/config.h>

#ifndef SPFFT_MPI
#error "<spfft/spfft_mpi.h>: this SpFFT installation was built without MPI support."
#endif

#include <spfft/errors.h>
#include <spfft/spfft.h>

#include <mpi.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================
 * Communicator
 * ============================================================ */

/**
 * @brief Create a communicator handle from an MPI communicator.
 *
 * Duplicates @p mpi_comm with `MPI_Comm_dup`, so @p mpi_comm may be freed afterwards. This
 * call is collective over @p mpi_comm. Release the handle with spfft_comm_destroy().
 *
 * The duplicate inherits the error handler of @p mpi_comm. With the default of MPI, a failing MPI
 * call ends the program. Set `MPI_ERRORS_RETURN` on @p mpi_comm beforehand to get SPFFT_MPI_ERROR
 * instead.
 *
 * @param[out] comm     New communicator handle.
 * @param[in]  mpi_comm A valid intra-communicator (not `MPI_COMM_NULL`).
 * @return SPFFT_INPUT_ERROR if @p mpi_comm is `MPI_COMM_NULL`, SPFFT_MPI_ERROR if MPI is not
 *         initialized or an MPI call fails.
 */
SPFFT_EXPORT SpfftError spfft_mpi_comm_create(SpfftComm* comm, MPI_Comm mpi_comm);

/**
 * @brief Create a communicator handle from a Fortran MPI communicator handle.
 *
 * Same as spfft_mpi_comm_create() with `MPI_Comm_f2c(mpi_comm)`. Intended for Fortran
 * bindings, which can pass `MPI_Comm%MPI_VAL` (mpi_f08) or an `integer` handle (mpi).
 */
SPFFT_EXPORT SpfftError spfft_mpi_comm_create_fortran(SpfftComm* comm, MPI_Fint mpi_comm);

/**
 * @brief Get the underlying MPI communicator.
 *
 * The returned communicator remains owned by @p comm (and any other handle or plan sharing
 * it) and must not be freed by the caller.
 */
SPFFT_EXPORT SpfftError spfft_mpi_comm_native_handle(SpfftConstComm comm, MPI_Comm* mpi_comm);

/**
 * @brief Get the underlying MPI communicator as a Fortran MPI communicator handle.
 *
 * Same as spfft_mpi_comm_native_handle() converted with `MPI_Comm_c2f`. The returned handle
 * remains owned by @p comm (and any other handle or plan sharing it) and must not be freed by
 * the caller.
 */
SPFFT_EXPORT SpfftError spfft_mpi_comm_native_handle_fortran(SpfftConstComm comm,
                                                             MPI_Fint* mpi_comm);

#ifdef __cplusplus
}
#endif
