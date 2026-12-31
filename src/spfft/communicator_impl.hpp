// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/config.h>
#include <spfft/communicator.hpp>

#ifdef SPFFT_MPI
#include <mpi.h>

#include "spfft/mpi_util.hpp"
#endif

#include <utility>

namespace spfft {

struct Communicator::Impl {
#ifdef SPFFT_MPI
  explicit Impl(detail::MpiCommHandle dup_comm) : owner(std::move(dup_comm)), comm(owner.get()) {
    int r = 0;
    int s = 0;
    detail::mpi_check(MPI_Comm_rank(comm, &r), "MPI_Comm_rank");
    detail::mpi_check(MPI_Comm_size(comm, &s), "MPI_Comm_size");
    if (s < 1 || r < 0) {
      throw MPIError("SpFFT: Invalid MPI communicator rank/size");
    }
    rank = static_cast<IntType>(r);
    size = static_cast<IntType>(s);
  }

  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;

  detail::MpiCommHandle owner;  // frees comm
  MPI_Comm comm = MPI_COMM_NULL;
#endif
  IntType rank = 0;
  IntType size = 1;
};

}  // namespace spfft
