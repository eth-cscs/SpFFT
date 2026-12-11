// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>
#include <mpi.h>

#include "gtest_mpi.hpp"

int main(int argc, char* argv[]) {
  int provided = 0;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

  gtest_mpi::InitGoogleTestMPI(&argc, argv);

  int status = RUN_ALL_TESTS();
  int global_status = 0;
  MPI_Allreduce(&status, &global_status, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

  gtest_mpi::FinalizeGoogleTestMPI();
  MPI_Finalize();
  return global_status;
}
