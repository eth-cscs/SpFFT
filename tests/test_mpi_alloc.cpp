// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>
#include <mpi.h>
#include <spfft/spfft_mpi.h>

#include "gtest_mpi.hpp"

#include <cstddef>
#include <cstdlib>
#include <memory>
#include <new>

namespace {
// The public Allocator controls workspace, not the vectors used for plan metadata.
// Replace ordinary allocation only in this test executable. A failure disarms the
// counter immediately so reporting the error can allocate normally.
thread_local int countdown = 0;
}  // namespace

void* operator new(std::size_t bytes) {
  if (countdown > 0 && --countdown == 0) throw std::bad_alloc();
  if (auto* ptr = std::malloc(bytes ? bytes : 1)) return ptr;
  throw std::bad_alloc();
}

void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }

TEST(DistributedPlan, AllocationFailureOnOneRank) {
  GTEST_MPI_GUARD;
  SpfftComm comm = nullptr;
  ASSERT_EQ(spfft_mpi_comm_create(&comm, MPI_COMM_WORLD), SPFFT_SUCCESS);
  const std::unique_ptr<SpfftComm_s, decltype(&spfft_comm_destroy)> owner(comm, spfft_comm_destroy);
  SpfftOptions opts = nullptr;
  ASSERT_EQ(spfft_options_create(&opts), SPFFT_SUCCESS);
  const std::unique_ptr<SpfftOptions_s, decltype(&spfft_options_destroy)> options(
      opts, spfft_options_destroy);
  ASSERT_EQ(spfft_options_set_processing_unit(opts, SPFFT_PU_HOST), SPFFT_SUCCESS);
  int32_t rank = 0, size = 0;
  ASSERT_EQ(spfft_comm_rank(comm, &rank), SPFFT_SUCCESS);
  ASSERT_EQ(spfft_comm_size(comm, &size), SPFFT_SUCCESS);
  const int32_t index[] = {rank, 0, 0};
  for (int failed = 0; failed < size; ++failed) {
    // Walk successive allocations until plan creation succeeds. This exercises the C
    // handle, the C++ implementation, the metadata gathers and backend construction.
    for (int nth = 1;; ++nth) {
      SpfftPlan3DSparseC2CFloat plan = nullptr;
      countdown = rank == failed ? nth : 0;
      const auto status = spfft_plan_3d_sparse_c2c_float_create_distributed(
          &plan, comm, 1, size, 2, size, 1, 1, index, opts);
      int injected = countdown == 0;
      countdown = 0;
      const std::unique_ptr<SpfftPlan3DSparseC2CFloat_s,
                            decltype(&spfft_plan_3d_sparse_c2c_float_destroy)>
          result(plan, spfft_plan_3d_sparse_c2c_float_destroy);
      ASSERT_EQ(MPI_Bcast(&injected, 1, MPI_INT, failed, MPI_COMM_WORLD), MPI_SUCCESS);
      if (!injected) {
        EXPECT_GT(nth, 1);
        EXPECT_EQ(status, SPFFT_SUCCESS);
        EXPECT_NE(plan, nullptr);
        break;
      }
      EXPECT_EQ(status, SPFFT_MEMORY_ALLOC_ERROR) << "rank " << failed << ", allocation " << nth;
      EXPECT_EQ(plan, nullptr);
    }
  }
}
