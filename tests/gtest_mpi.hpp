// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <gtest/gtest.h>

namespace gtest_mpi {

// RAII guard invoking remote result gathering at test exit.
// Calls func once on destruction. Not copyable or movable, so that func runs only once;
// CreateTestGuard() returns it by guaranteed copy elision.
struct TestGuard {
  void (*func)() = nullptr;

  explicit TestGuard(void (*f)()) noexcept : func(f) {}
  TestGuard(const TestGuard&) = delete;
  TestGuard& operator=(const TestGuard&) = delete;

  ~TestGuard() {
    if (func) {
      func();
    }
  }
};

// Initialize GoogleTest and MPI listener. MPI_Init / MPI_Init_thread must be called before.
void InitGoogleTestMPI(int* argc, char** argv);

// Releases the MPI resources of InitGoogleTestMPI. Call before MPI_Finalize.
void FinalizeGoogleTestMPI();

// Create a test guard, which must be placed at the start of every MPI test case.
TestGuard CreateTestGuard();

}  // namespace gtest_mpi

// Helper macro for creating a test guard within MPI test cases.
#define GTEST_MPI_GUARD auto gtest_mpi_guard = ::gtest_mpi::CreateTestGuard()
