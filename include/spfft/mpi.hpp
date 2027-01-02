// SPDX-License-Identifier: BSD-3-Clause

#pragma once

/**
 * @file mpi.hpp
 * @brief MPI-specific API. Only installed in builds with MPI support.
 *
 * This is the only public SpFFT header that includes `<mpi.h>`. It is intentionally not
 * included by `<spfft/spfft.hpp>`.
 *
 * @code
 * #include <spfft/spfft.hpp>
 * #include <spfft/mpi.hpp>
 *
 * auto comm = spfft::mpi::make_communicator(MPI_COMM_WORLD);
 *
 * spfft::Options opts;
 *
 * std::vector<spfft::IntType> indices = ...;  // (x, y, z) triplets
 * spfft::Plan3DSparseC2C<double> plan(comm, dim_x, dim_y, dim_z, dim_z_local, indices, opts);
 * @endcode
 */

#include <spfft/config.h>

#ifndef SPFFT_MPI
#error "<spfft/mpi.hpp>: this SpFFT installation was built without MPI support."
#endif

#include <spfft/communicator.hpp>

#include <mpi.h>

namespace spfft::mpi {

/**
 * @brief Create a Communicator from an MPI communicator.
 *
 * Duplicates @p comm with `MPI_Comm_dup`, so @p comm may be freed afterwards. This call is
 * collective over @p comm. Distributed plans created with the returned Communicator share its
 * underlying MPI communicator without calling `MPI_Comm_dup` again; create separate Communicators
 * if distributed plans will be executed concurrently.
 *
 * The duplicate inherits the error handler of @p comm. With the default of MPI, a failing MPI call
 * ends the program. Set `MPI_ERRORS_RETURN` on @p comm beforehand to get an @c MPIError instead.
 *
 * @param comm A valid intra-communicator (not `MPI_COMM_NULL`).
 * @return Communicator owning the duplicated communicator.
 * @throws InputError If @p comm is `MPI_COMM_NULL` or an inter-communicator.
 * @throws MPIError   If MPI is not initialized or an MPI call fails.
 */
[[nodiscard]] SPFFT_EXPORT Communicator make_communicator(MPI_Comm comm);

/**
 * @brief Return the underlying MPI communicator.
 *
 * The handle remains owned by @p comm (and its copies) and must not be freed by the caller.
 */
[[nodiscard]] SPFFT_EXPORT MPI_Comm native_handle(const Communicator& comm) noexcept;

}  // namespace spfft::mpi
