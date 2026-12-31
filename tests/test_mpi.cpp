// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>
#include <mpi.h>
#include <spfft/spfft_mpi.h>
#include <spfft/mpi.hpp>
#include <spfft/spfft.hpp>

#ifdef SPFFT_GPU
#include <spfft/spfft_gpu.h>
#if defined(SPFFT_CUDA)
#include <cuda_runtime.h>
#define MPI_TEST_GPU_PREFIX(val) cuda##val
// Pinned host memory (hipHostAlloc / hipFreeHost are deprecated on ROCm).
#define MPI_TEST_GPU_HOST_MALLOC(ptr, size) cudaHostAlloc(ptr, size, cudaHostAllocDefault)
#define MPI_TEST_GPU_HOST_FREE(ptr) cudaFreeHost(ptr)
#elif defined(SPFFT_ROCM)
#include <hip/hip_runtime.h>
#define MPI_TEST_GPU_PREFIX(val) hip##val
#define MPI_TEST_GPU_HOST_MALLOC(ptr, size) hipHostMalloc(ptr, size, hipHostMallocDefault)
#define MPI_TEST_GPU_HOST_FREE(ptr) hipHostFree(ptr)
#endif
#endif

#include "gtest_mpi.hpp"
#include "test_util.hpp"

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

template <typename Plan>
constexpr bool requires_distributed_options =
    std::is_constructible_v<Plan, const spfft::Communicator&, int, int, int, int,
                            std::span<const spfft::IntType>, spfft::Options> &&
    !std::is_constructible_v<Plan, const spfft::Communicator&, int, int, int, int,
                             std::span<const spfft::IntType>>;

static_assert(requires_distributed_options<spfft::Plan3DSparseC2C<float>>);
static_assert(requires_distributed_options<spfft::Plan3DSparseC2C<double>>);
static_assert(requires_distributed_options<spfft::Plan3DSparseR2C<float>>);
static_assert(requires_distributed_options<spfft::Plan3DSparseR2C<double>>);

// Partition a global list of (x, y, z) triplets by (x, y) stick across ranks.
// Mode 0: round-robin sticks across ranks.
// Mode 1: all sticks on rank 0 (tests empty local sticks on ranks > 0).
// Mode 2: all sticks on last rank (tests (0, 0) stick on rank > 0 and empty rank 0).
// Mode 3: each stick on a random rank (the same on all ranks, as the global list is identical).
void split_indices_by_stick(int dim_x, int dim_y, const std::vector<spfft::IntType>& global_idx,
                            int rank, int num_ranks, int mode,
                            std::vector<spfft::IntType>& local_idx,
                            std::vector<std::size_t>& local_to_global) {
  local_idx.clear();
  local_to_global.clear();

  std::map<std::int64_t, int> stick_owner;
  int next_rank = 0;
  std::mt19937 owner_rng(1234);
  std::uniform_int_distribution<int> random_rank(0, num_ranks - 1);
  const std::size_t n = global_idx.size() / 3;
  for (std::size_t i = 0; i < n; ++i) {
    const int sx = test_util::to_storage(dim_x, global_idx[3 * i]);
    const int sy = test_util::to_storage(dim_y, global_idx[3 * i + 1]);
    const std::int64_t key = static_cast<std::int64_t>(sx) * dim_y + sy;
    auto [it, inserted] = stick_owner.emplace(key, 0);
    if (inserted) {
      if (mode == 0) {
        it->second = next_rank;
        next_rank = (next_rank + 1) % num_ranks;
      } else if (mode == 1) {
        it->second = 0;
      } else if (mode == 3) {
        it->second = random_rank(owner_rng);
      } else {
        it->second = num_ranks - 1;
      }
    }
    if (it->second == rank) {
      local_idx.push_back(global_idx[3 * i]);
      local_idx.push_back(global_idx[3 * i + 1]);
      local_idx.push_back(global_idx[3 * i + 2]);
      local_to_global.push_back(i);
    }
  }
}

// Split dim_z across ranks. Mode 0: balanced; Mode 1: all z on rank 0 (tests dim_z_local == 0);
// Mode 2: all z on the last rank; Mode 3: skewed, rank r gets a share proportional to r + 1.
int compute_dim_z_local(int dim_z, int rank, int num_ranks, int z_mode) {
  if (z_mode == 1) {
    return rank == 0 ? dim_z : 0;
  }
  if (z_mode == 2) {
    return rank == num_ranks - 1 ? dim_z : 0;
  }
  if (z_mode == 3) {
    const int total_weight = num_ranks * (num_ranks + 1) / 2;
    const auto end_of = [&](int r) { return dim_z * (r * (r + 1) / 2) / total_weight; };
    return end_of(rank + 1) - end_of(rank);
  }
  const int base = dim_z / num_ranks;
  const int rem = dim_z % num_ranks;
  return base + (rank < rem ? 1 : 0);
}

template <spfft::SupportedFloat T>
void verify_mpi_c2c_with_scaling(const spfft::Communicator& comm, int batch_size, int dim_x,
                                 int dim_y, int dim_z, double radius, int stick_mode, int z_mode,
                                 int num_threads, spfft::ScalingType backward_scaling) {
  const int rank = comm.rank();
  const int size = comm.size();
  const int dim_z_local = compute_dim_z_local(dim_z, rank, size, z_mode);

  auto global_idx = test_util::make_c2c_sphere_indices(dim_x, dim_y, dim_z, radius, true, true, 42);
  const std::size_t global_n = global_idx.size() / 3;

  std::vector<spfft::IntType> local_idx;
  std::vector<std::size_t> local_to_global;
  split_indices_by_stick(dim_x, dim_y, global_idx, rank, size, stick_mode, local_idx,
                         local_to_global);
  const std::size_t local_n = local_to_global.size();

  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::Host).set_num_threads(num_threads);
  spfft::Plan3DSparseC2C<T> plan(comm, dim_x, dim_y, dim_z, dim_z_local, local_idx, opts);

  EXPECT_EQ(plan.dim_x(), dim_x);
  EXPECT_EQ(plan.dim_y(), dim_y);
  EXPECT_EQ(plan.dim_z(), dim_z);
  EXPECT_EQ(plan.dim_z_local(), dim_z_local);
  EXPECT_EQ(plan.num_local_elements(), static_cast<spfft::IntType>(local_n));
  EXPECT_EQ(plan.num_global_elements(), static_cast<std::int64_t>(global_n));
  ASSERT_TRUE(plan.communicator().has_value());
  EXPECT_EQ(plan.communicator()->rank(), rank);
  EXPECT_EQ(plan.communicator()->size(), size);

  const std::size_t plane_size = static_cast<std::size_t>(dim_x) * dim_y;
  const std::size_t local_grid = static_cast<std::size_t>(dim_z_local) * plane_size;
  const std::size_t global_grid = static_cast<std::size_t>(dim_z) * plane_size;
  const int z_off = plan.local_z_offset();

  std::mt19937 rng(777);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  std::vector<std::complex<T>> global_sparse(static_cast<std::size_t>(batch_size) * global_n);
  for (auto& v : global_sparse) {
    v = {static_cast<T>(dist(rng)), static_cast<T>(dist(rng))};
  }

  std::vector<std::complex<T>> local_sparse(plan.sparse_buffer_size(batch_size));
  for (int b = 0; b < batch_size; ++b) {
    for (std::size_t i = 0; i < local_n; ++i) {
      local_sparse[static_cast<std::size_t>(b) * local_n + i] =
          global_sparse[static_cast<std::size_t>(b) * global_n + local_to_global[i]];
    }
  }

  std::vector<std::complex<T>> local_space(plan.dense_buffer_size(batch_size));
  plan.backward(batch_size, local_sparse.empty() ? nullptr : local_sparse.data(),
                local_space.empty() ? nullptr : local_space.data(), backward_scaling);

  for (int b = 0; b < batch_size; ++b) {
    auto ref = test_util::ref_backward_c2c<T>(
        dim_x, dim_y, dim_z, global_idx,
        global_sparse.data() + static_cast<std::size_t>(b) * global_n, backward_scaling);
    if (local_grid > 0) {
      const double err = test_util::rel_l2_error_complex(
          local_space.data() + static_cast<std::size_t>(b) * local_grid,
          ref.data() + static_cast<std::size_t>(z_off) * plane_size, local_grid);
      EXPECT_LT(err, test_util::default_tol<T>());
    }
  }

  std::vector<std::complex<T>> global_space(static_cast<std::size_t>(batch_size) * global_grid);
  for (auto& v : global_space) {
    v = {static_cast<T>(dist(rng)), static_cast<T>(dist(rng))};
  }
  for (int b = 0; b < batch_size; ++b) {
    for (std::size_t i = 0; i < local_grid; ++i) {
      local_space[static_cast<std::size_t>(b) * local_grid + i] =
          global_space[static_cast<std::size_t>(b) * global_grid +
                       static_cast<std::size_t>(z_off) * plane_size + i];
    }
  }

  for (auto scaling : {spfft::ScalingType::None, spfft::ScalingType::Full}) {
    std::vector<std::complex<T>> local_out(plan.sparse_buffer_size(batch_size));
    plan.forward(batch_size, local_space.empty() ? nullptr : local_space.data(),
                 local_out.empty() ? nullptr : local_out.data(), scaling);

    for (int b = 0; b < batch_size; ++b) {
      auto ref = test_util::ref_forward_c2c<T>(
          dim_x, dim_y, dim_z, global_idx,
          global_space.data() + static_cast<std::size_t>(b) * global_grid, scaling);
      if (local_n > 0) {
        std::vector<std::complex<double>> local_ref(local_n);
        for (std::size_t i = 0; i < local_n; ++i) {
          local_ref[i] = ref[local_to_global[i]];
        }
        const double err = test_util::rel_l2_error_complex(
            local_out.data() + static_cast<std::size_t>(b) * local_n, local_ref.data(), local_n);
        EXPECT_LT(err, test_util::default_tol<T>());
      }
    }
  }
}

template <spfft::SupportedFloat T>
void verify_mpi_c2c(const spfft::Communicator& comm, int batch_size, int dim_x, int dim_y,
                    int dim_z, double radius, int stick_mode, int z_mode, int num_threads) {
  for (auto scaling : {spfft::ScalingType::None, spfft::ScalingType::Full}) {
    SCOPED_TRACE(scaling == spfft::ScalingType::None ? "unscaled backward" : "scaled backward");
    verify_mpi_c2c_with_scaling<T>(comm, batch_size, dim_x, dim_y, dim_z, radius, stick_mode,
                                   z_mode, num_threads, scaling);
  }
}

template <spfft::SupportedFloat T>
void verify_mpi_r2c(const spfft::Communicator& comm, int batch_size, int dim_x, int dim_y,
                    int dim_z, double radius, bool omit_conj, int stick_mode, int z_mode,
                    int num_threads) {
  const int rank = comm.rank();
  const int size = comm.size();
  const int dim_z_local = compute_dim_z_local(dim_z, rank, size, z_mode);

  std::vector<spfft::IntType> global_idx;
  std::vector<std::complex<T>> global_sparse;
  for (int b = 0; b < batch_size; ++b) {
    auto [idx_b, vals_b] = test_util::make_r2c_sphere_problem<T>(
        dim_x, dim_y, dim_z, radius, true, omit_conj, false, true, static_cast<unsigned>(500 + b));
    if (b == 0) {
      global_idx = std::move(idx_b);
    }
    global_sparse.insert(global_sparse.end(), vals_b.begin(), vals_b.end());
  }
  const std::size_t global_n = global_idx.size() / 3;

  std::vector<spfft::IntType> local_idx;
  std::vector<std::size_t> local_to_global;
  split_indices_by_stick(dim_x, dim_y, global_idx, rank, size, stick_mode, local_idx,
                         local_to_global);
  const std::size_t local_n = local_to_global.size();

  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::Host).set_num_threads(num_threads);
  spfft::Plan3DSparseR2C<T> plan(comm, dim_x, dim_y, dim_z, dim_z_local, local_idx, opts);

  const std::size_t plane_size = static_cast<std::size_t>(dim_x) * dim_y;
  const std::size_t local_grid = static_cast<std::size_t>(dim_z_local) * plane_size;
  const std::size_t global_grid = static_cast<std::size_t>(dim_z) * plane_size;
  const int z_off = plan.local_z_offset();

  std::vector<std::complex<T>> local_sparse(plan.sparse_buffer_size(batch_size));
  for (int b = 0; b < batch_size; ++b) {
    for (std::size_t i = 0; i < local_n; ++i) {
      local_sparse[static_cast<std::size_t>(b) * local_n + i] =
          global_sparse[static_cast<std::size_t>(b) * global_n + local_to_global[i]];
    }
  }

  std::vector<T> local_space(plan.dense_buffer_size(batch_size));
  plan.backward(batch_size, local_sparse.empty() ? nullptr : local_sparse.data(),
                local_space.empty() ? nullptr : local_space.data());

  for (int b = 0; b < batch_size; ++b) {
    auto ref = test_util::ref_backward_r2c<T>(
        dim_x, dim_y, dim_z, global_idx,
        global_sparse.data() + static_cast<std::size_t>(b) * global_n);
    if (local_grid > 0) {
      const double err = test_util::rel_l2_error_real(
          local_space.data() + static_cast<std::size_t>(b) * local_grid,
          ref.data() + static_cast<std::size_t>(z_off) * plane_size, local_grid);
      EXPECT_LT(err, test_util::default_tol<T>());
    }
  }

  std::mt19937 rng(888);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  std::vector<T> global_space(static_cast<std::size_t>(batch_size) * global_grid);
  for (auto& v : global_space) {
    v = static_cast<T>(dist(rng));
  }
  for (int b = 0; b < batch_size; ++b) {
    for (std::size_t i = 0; i < local_grid; ++i) {
      local_space[static_cast<std::size_t>(b) * local_grid + i] =
          global_space[static_cast<std::size_t>(b) * global_grid +
                       static_cast<std::size_t>(z_off) * plane_size + i];
    }
  }

  std::vector<std::complex<T>> local_out(plan.sparse_buffer_size(batch_size));
  plan.forward(batch_size, local_space.empty() ? nullptr : local_space.data(),
               local_out.empty() ? nullptr : local_out.data(), spfft::ScalingType::Full);

  for (int b = 0; b < batch_size; ++b) {
    auto ref = test_util::ref_forward_r2c<T>(
        dim_x, dim_y, dim_z, global_idx,
        global_space.data() + static_cast<std::size_t>(b) * global_grid, spfft::ScalingType::Full);
    if (local_n > 0) {
      std::vector<std::complex<double>> local_ref(local_n);
      for (std::size_t i = 0; i < local_n; ++i) {
        local_ref[i] = ref[local_to_global[i]];
      }
      const double err = test_util::rel_l2_error_complex(
          local_out.data() + static_cast<std::size_t>(b) * local_n, local_ref.data(), local_n);
      EXPECT_LT(err, test_util::default_tol<T>());
    }
  }
}

// Calls fn(fail) on all ranks, with fail set only on failing_rank, and expects it to throw Error
// on all ranks: the error of the failing rank itself there, and one naming it elsewhere.
template <typename Error, typename Fn>
void expect_error_on_all_ranks_impl(int rank, int failing_rank, Fn&& fn) {
  SCOPED_TRACE(::testing::Message() << "failing rank " << failing_rank);
  try {
    fn(rank == failing_rank);
    ADD_FAILURE() << "expected an exception";
  } catch (const Error& e) {
    const bool names_rank =
        std::string(e.what()).find("rank " + std::to_string(failing_rank)) != std::string::npos;
    EXPECT_EQ(names_rank, rank != failing_rank) << e.what();
  }
}

template <typename T>
class MpiTransformTest : public ::testing::Test {};

using FloatTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(MpiTransformTest, FloatTypes);

TYPED_TEST(MpiTransformTest, C2CDistributed) {
  GTEST_MPI_GUARD;
  auto comm = spfft::mpi::make_communicator(MPI_COMM_WORLD);
  EXPECT_NE(spfft::mpi::native_handle(comm), MPI_COMM_NULL);

  verify_mpi_c2c<TypeParam>(comm, 1, 16, 16, 16, 0.5, 0, 0, 1);
  verify_mpi_c2c<TypeParam>(comm, 3, 17, 19, 13, 0.6, 0, 0, 2);
  verify_mpi_c2c<TypeParam>(comm, 2, 16, 18, 15, 0.5, 0, 0, 2);
  verify_mpi_c2c<TypeParam>(comm, 2, 12, 14, 10, 0.6, 1, 0, 2);  // empty local sticks on ranks > 0
  verify_mpi_c2c<TypeParam>(comm, 2, 12, 14, 10, 0.6, 2, 1, 2);  // all sticks last rank, z on 0
  verify_mpi_c2c<TypeParam>(comm, 1, 8, 8, 2, 1.5, 0, 0, 1);     // dim_z < num_ranks when np=3,4
  verify_mpi_c2c<TypeParam>(comm, 2, 13, 11, 9, 0.7, 3, 3, 3);   // random sticks, skewed z
  verify_mpi_c2c<TypeParam>(comm, 1, 10, 9, 12, 1.5, 3, 2, 2);   // random sticks, z on last rank
  verify_mpi_c2c<TypeParam>(comm, 2, 7, 6, 5, 0.9, 1, 2, 1);     // sticks on 0, z on last rank
  // Pure and split Bluestein lengths across all three axes.
  verify_mpi_c2c<TypeParam>(comm, 2, 46, 23, 29, 0.35, 0, 0, 2);
  verify_mpi_c2c<TypeParam>(comm, 1, 29, 46, 23, 0.35, 3, 3, 2);
}

TYPED_TEST(MpiTransformTest, R2CDistributed) {
  GTEST_MPI_GUARD;
  auto comm = spfft::mpi::make_communicator(MPI_COMM_WORLD);

  verify_mpi_r2c<TypeParam>(comm, 1, 16, 16, 16, 0.5, true, 0, 0, 1);
  verify_mpi_r2c<TypeParam>(comm, 3, 17, 19, 13, 0.6, true, 0, 0, 2);
  verify_mpi_r2c<TypeParam>(comm, 2, 16, 18, 15, 1.5, true, 0, 0, 2);   // includes Nyquist
  verify_mpi_r2c<TypeParam>(comm, 2, 12, 14, 10, 0.6, false, 0, 0, 2);  // redundant conjugate pairs
  verify_mpi_r2c<TypeParam>(comm, 2, 12, 14, 10, 0.6, true, 2, 1, 2);   // (0,0) last rank, z on 0
  verify_mpi_r2c<TypeParam>(comm, 1, 8, 8, 2, 1.5, true, 0, 0, 1);      // dim_z < num_ranks
  verify_mpi_r2c<TypeParam>(comm, 2, 13, 11, 9, 0.7, true, 3, 3, 3);    // random sticks, skewed z
  verify_mpi_r2c<TypeParam>(comm, 1, 10, 9, 12, 1.5, false, 3, 2, 2);   // z on last rank
  verify_mpi_r2c<TypeParam>(comm, 2, 7, 6, 5, 0.9, true, 1, 2, 1);      // sticks on 0, z on last
  // Pure and split Bluestein lengths across all three axes (even and odd dim_x).
  verify_mpi_r2c<TypeParam>(comm, 2, 46, 23, 29, 0.35, true, 0, 0, 2);
  verify_mpi_r2c<TypeParam>(comm, 1, 29, 46, 23, 0.35, true, 3, 3, 2);
}

// RAII wrapper of an MPI communicator created with MPI_Comm_split.
class SplitComm {
public:
  SplitComm(MPI_Comm parent, int color, int key) {
    if (MPI_Comm_split(parent, color, key, &comm_) != MPI_SUCCESS) {
      throw std::runtime_error("MPI_Comm_split failed");
    }
  }
  ~SplitComm() { MPI_Comm_free(&comm_); }
  SplitComm(const SplitComm&) = delete;
  SplitComm& operator=(const SplitComm&) = delete;

  MPI_Comm get() const noexcept { return comm_; }

private:
  MPI_Comm comm_ = MPI_COMM_NULL;
};

// Plans on disjoint sub-communicators run independently, with different parameters per group.
TYPED_TEST(MpiTransformTest, SubCommunicators) {
  GTEST_MPI_GUARD;
  int world_rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
  const int color = world_rank % 2;
  // Reverse the rank order within each group.
  std::optional<spfft::Communicator> comm;
  {
    SplitComm split(MPI_COMM_WORLD, color, -world_rank);
    comm = spfft::mpi::make_communicator(split.get());
  }  // The Communicator holds its own duplicate.
  EXPECT_EQ(comm->rank(), (comm->size() - 1) - world_rank / 2);

  if (color == 0) {
    verify_mpi_c2c<TypeParam>(*comm, 2, 12, 10, 9, 0.6, 0, 3, 2);
    verify_mpi_r2c<TypeParam>(*comm, 1, 9, 8, 7, 0.8, true, 3, 0, 1);
  } else {
    verify_mpi_r2c<TypeParam>(*comm, 2, 10, 11, 6, 0.7, false, 0, 3, 2);
    verify_mpi_c2c<TypeParam>(*comm, 1, 7, 9, 8, 1.5, 3, 0, 1);
  }
}

#ifdef SPFFT_GPU
template <typename ElemT>
class MpiDevBuf {
public:
  MpiDevBuf() noexcept = default;
  explicit MpiDevBuf(std::size_t n) : size_(n) {
    if (n > 0) {
      auto st = MPI_TEST_GPU_PREFIX(Malloc)(reinterpret_cast<void**>(&ptr_), n * sizeof(ElemT));
      if (st != MPI_TEST_GPU_PREFIX(Success)) {
        throw std::runtime_error("GPU Malloc failed in test_mpi");
      }
    }
  }
  ~MpiDevBuf() {
    if (ptr_) {
      (void)MPI_TEST_GPU_PREFIX(Free)(ptr_);
    }
  }
  MpiDevBuf(const MpiDevBuf&) = delete;
  MpiDevBuf& operator=(const MpiDevBuf&) = delete;

  // Copies on stream, so work later enqueued on the same stream sees the data. A null stream is
  // the legacy default stream.
  void upload(const std::vector<ElemT>& h, MPI_TEST_GPU_PREFIX(Stream_t) stream) {
    if (h.size() != size_) {
      throw std::runtime_error("MpiDevBuf::upload: size mismatch");
    }
    if (size_ > 0) {
      check(MPI_TEST_GPU_PREFIX(MemcpyAsync)(ptr_, h.data(), size_ * sizeof(ElemT),
                                             MPI_TEST_GPU_PREFIX(MemcpyHostToDevice), stream),
            "MemcpyAsync H2D");
    }
  }
  std::vector<ElemT> download() const {
    std::vector<ElemT> h(size_);
    if (size_ > 0) {
      check(MPI_TEST_GPU_PREFIX(Memcpy)(h.data(), ptr_, size_ * sizeof(ElemT),
                                        MPI_TEST_GPU_PREFIX(MemcpyDeviceToHost)),
            "Memcpy D2H");
    }
    return h;
  }
  ElemT* data() noexcept { return ptr_; }

private:
  static void check(MPI_TEST_GPU_PREFIX(Error_t) status, const char* what) {
    if (status != MPI_TEST_GPU_PREFIX(Success)) {
      throw std::runtime_error(std::string("GPU ") + what + " failed in test_mpi");
    }
  }

  ElemT* ptr_ = nullptr;
  std::size_t size_ = 0;
};

class MpiStreamGuard {
public:
  explicit MpiStreamGuard(bool create) {
    if (create) {
      auto st = MPI_TEST_GPU_PREFIX(StreamCreateWithFlags)(&stream_,
                                                           MPI_TEST_GPU_PREFIX(StreamNonBlocking));
      if (st != MPI_TEST_GPU_PREFIX(Success)) {
        throw std::runtime_error("GPU StreamCreateWithFlags failed in test_mpi");
      }
      owns_ = true;
    }
  }
  ~MpiStreamGuard() {
    if (owns_) {
      (void)MPI_TEST_GPU_PREFIX(StreamDestroy)(stream_);
    }
  }
  MpiStreamGuard(const MpiStreamGuard&) = delete;
  MpiStreamGuard& operator=(const MpiStreamGuard&) = delete;

  MPI_TEST_GPU_PREFIX(Stream_t) get() const noexcept { return stream_; }
  // Throws rather than ASSERT_*, which would only return from this function.
  void sync() const {
    if (owns_ && MPI_TEST_GPU_PREFIX(StreamSynchronize)(stream_) != MPI_TEST_GPU_PREFIX(Success)) {
      throw std::runtime_error("GPU StreamSynchronize failed in test_mpi");
    }
  }

private:
  MPI_TEST_GPU_PREFIX(Stream_t) stream_ = nullptr;
  bool owns_ = false;
};

// Allocator that fills every buffer with 0x7f bytes (about 3e38 as float, 1e306 as double), so that
// a transform reading memory it did not write gives a wrong result. Records the GPU memory in use.
class PoisonAllocator final : public spfft::Allocator {
public:
  void* allocate(std::size_t size, std::size_t /*alignment*/, spfft::MemoryType memory_type,
                 void* gpu_stream) override {
    void* p = nullptr;
    if (memory_type == spfft::MemoryType::GPU) {
      if (MPI_TEST_GPU_PREFIX(Malloc)(&p, size) != MPI_TEST_GPU_PREFIX(Success)) {
        return nullptr;
      }
      (void)MPI_TEST_GPU_PREFIX(MemsetAsync)(
          p, 0x7f, size, static_cast<MPI_TEST_GPU_PREFIX(Stream_t)>(gpu_stream));
      gpu_bytes_ += size;
      peak_gpu_bytes_ = std::max(peak_gpu_bytes_, gpu_bytes_);
    } else {
      if (MPI_TEST_GPU_HOST_MALLOC(&p, size) != MPI_TEST_GPU_PREFIX(Success)) {
        return nullptr;
      }
      std::memset(p, 0x7f, size);
    }
    return p;
  }

  void deallocate(void* ptr, std::size_t size, std::size_t /*alignment*/,
                  spfft::MemoryType memory_type, void* gpu_stream) noexcept override {
    (void)MPI_TEST_GPU_PREFIX(StreamSynchronize)(
        static_cast<MPI_TEST_GPU_PREFIX(Stream_t)>(gpu_stream));
    if (memory_type == spfft::MemoryType::GPU) {
      (void)MPI_TEST_GPU_PREFIX(Free)(ptr);
      gpu_bytes_ -= size;
    } else {
      (void)MPI_TEST_GPU_HOST_FREE(ptr);
    }
  }

  // Largest GPU memory in use at once since the last call.
  std::size_t take_peak_gpu_bytes() { return std::exchange(peak_gpu_bytes_, gpu_bytes_); }

private:
  std::size_t gpu_bytes_ = 0;
  std::size_t peak_gpu_bytes_ = 0;
};

// The exchange modes to test: host-staged, and GPU-direct (device buffers passed to MPI) in builds
// with SPFFT_GPU_DIRECT, which need a GPU-aware MPI.
std::vector<bool> gpu_direct_modes() {
#ifdef SPFFT_GPU_DIRECT
  return {false, true};
#else
  return {false};
#endif
}

template <spfft::SupportedFloat T>
void verify_mpi_gpu_c2c_with_scaling(const spfft::Communicator& comm, int batch_size, int dim_x,
                                     int dim_y, int dim_z, double radius, int stick_mode,
                                     int z_mode, bool use_dev_ptrs, bool use_user_stream,
                                     spfft::ScalingType backward_scaling, bool gpu_direct,
                                     std::shared_ptr<spfft::Allocator> allocator, double density) {
  const int rank = comm.rank();
  const int size = comm.size();
  const int dim_z_local = compute_dim_z_local(dim_z, rank, size, z_mode);

  // A sphere, or with density > 0 an irregular random pattern (equal on all ranks).
  auto global_idx =
      density > 0 ? test_util::make_random_c2c_indices(dim_x, dim_y, dim_z, density,
                                                       {false, true, true}, 4242)
                  : test_util::make_c2c_sphere_indices(dim_x, dim_y, dim_z, radius, true, true, 42);
  const std::size_t global_n = global_idx.size() / 3;

  std::vector<spfft::IntType> local_idx;
  std::vector<std::size_t> local_to_global;
  split_indices_by_stick(dim_x, dim_y, global_idx, rank, size, stick_mode, local_idx,
                         local_to_global);
  const std::size_t local_n = local_to_global.size();

  MpiStreamGuard user_stream(use_user_stream);

  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::GPU);
  opts.set_allocator(allocator);
  opts.set_gpu_direct(gpu_direct);
  if (use_user_stream) {
    opts.set_gpu_stream(user_stream.get());
  }
  spfft::Plan3DSparseC2C<T> plan(comm, dim_x, dim_y, dim_z, dim_z_local, local_idx, opts);
  EXPECT_EQ(plan.processing_unit(), spfft::ProcessingUnit::GPU);
  EXPECT_EQ(plan.num_threads(), 1);
  EXPECT_EQ(plan.gpu_direct(), std::optional<bool>(gpu_direct));

  const std::size_t plane_size = static_cast<std::size_t>(dim_x) * dim_y;
  const std::size_t local_grid = static_cast<std::size_t>(dim_z_local) * plane_size;
  const std::size_t global_grid = static_cast<std::size_t>(dim_z) * plane_size;
  const int z_off = plan.local_z_offset();

  std::mt19937 rng(777);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  std::vector<std::complex<T>> global_sparse(static_cast<std::size_t>(batch_size) * global_n);
  for (auto& v : global_sparse) {
    v = {static_cast<T>(dist(rng)), static_cast<T>(dist(rng))};
  }

  std::vector<std::complex<T>> local_sparse(plan.sparse_buffer_size(batch_size));
  for (int b = 0; b < batch_size; ++b) {
    for (std::size_t i = 0; i < local_n; ++i) {
      local_sparse[static_cast<std::size_t>(b) * local_n + i] =
          global_sparse[static_cast<std::size_t>(b) * global_n + local_to_global[i]];
    }
  }

  std::vector<std::complex<T>> local_space(plan.dense_buffer_size(batch_size));
  if (use_dev_ptrs) {
    MpiDevBuf<std::complex<T>> d_sparse(plan.sparse_buffer_size(batch_size));
    MpiDevBuf<std::complex<T>> d_space(plan.dense_buffer_size(batch_size));
    d_sparse.upload(local_sparse, user_stream.get());
    plan.backward(batch_size, d_sparse.data(), d_space.data(), backward_scaling);
    user_stream.sync();
    local_space = d_space.download();
    EXPECT_EQ(d_sparse.download(), local_sparse) << "backward modified its input";
  } else {
    const auto input = local_sparse;
    plan.backward(batch_size, local_sparse.empty() ? nullptr : local_sparse.data(),
                  local_space.empty() ? nullptr : local_space.data(), backward_scaling);
    EXPECT_EQ(local_sparse, input) << "backward modified its input";
  }

  for (int b = 0; b < batch_size; ++b) {
    auto ref = test_util::ref_backward_c2c<T>(
        dim_x, dim_y, dim_z, global_idx,
        global_sparse.data() + static_cast<std::size_t>(b) * global_n, backward_scaling);
    if (local_grid > 0) {
      const double err = test_util::rel_l2_error_complex(
          local_space.data() + static_cast<std::size_t>(b) * local_grid,
          ref.data() + static_cast<std::size_t>(z_off) * plane_size, local_grid);
      EXPECT_LT(err, test_util::default_tol<T>());
    }
  }

  std::vector<std::complex<T>> global_space(static_cast<std::size_t>(batch_size) * global_grid);
  for (auto& v : global_space) {
    v = {static_cast<T>(dist(rng)), static_cast<T>(dist(rng))};
  }
  for (int b = 0; b < batch_size; ++b) {
    for (std::size_t i = 0; i < local_grid; ++i) {
      local_space[static_cast<std::size_t>(b) * local_grid + i] =
          global_space[static_cast<std::size_t>(b) * global_grid +
                       static_cast<std::size_t>(z_off) * plane_size + i];
    }
  }

  for (auto scaling : {spfft::ScalingType::None, spfft::ScalingType::Full}) {
    std::vector<std::complex<T>> local_out(plan.sparse_buffer_size(batch_size));
    if (use_dev_ptrs) {
      MpiDevBuf<std::complex<T>> d_space(plan.dense_buffer_size(batch_size));
      MpiDevBuf<std::complex<T>> d_out(plan.sparse_buffer_size(batch_size));
      d_space.upload(local_space, user_stream.get());
      plan.forward(batch_size, d_space.data(), d_out.data(), scaling);
      user_stream.sync();
      local_out = d_out.download();
      EXPECT_EQ(d_space.download(), local_space) << "forward modified its input";
    } else {
      const auto input = local_space;
      plan.forward(batch_size, local_space.empty() ? nullptr : local_space.data(),
                   local_out.empty() ? nullptr : local_out.data(), scaling);
      EXPECT_EQ(local_space, input) << "forward modified its input";
    }

    for (int b = 0; b < batch_size; ++b) {
      auto ref = test_util::ref_forward_c2c<T>(
          dim_x, dim_y, dim_z, global_idx,
          global_space.data() + static_cast<std::size_t>(b) * global_grid, scaling);
      if (local_n > 0) {
        std::vector<std::complex<double>> local_ref(local_n);
        for (std::size_t i = 0; i < local_n; ++i) {
          local_ref[i] = ref[local_to_global[i]];
        }
        const double err = test_util::rel_l2_error_complex(
            local_out.data() + static_cast<std::size_t>(b) * local_n, local_ref.data(), local_n);
        EXPECT_LT(err, test_util::default_tol<T>());
      }
    }
  }
}

template <spfft::SupportedFloat T>
void verify_mpi_gpu_c2c(const spfft::Communicator& comm, int batch_size, int dim_x, int dim_y,
                        int dim_z, double radius, int stick_mode, int z_mode, bool use_dev_ptrs,
                        bool use_user_stream, std::shared_ptr<spfft::Allocator> allocator = nullptr,
                        double density = 0) {
  for (const bool gpu_direct : gpu_direct_modes()) {
    SCOPED_TRACE(gpu_direct ? "GPU-direct" : "host-staged");
    for (auto scaling : {spfft::ScalingType::None, spfft::ScalingType::Full}) {
      SCOPED_TRACE(scaling == spfft::ScalingType::None ? "unscaled backward" : "scaled backward");
      verify_mpi_gpu_c2c_with_scaling<T>(comm, batch_size, dim_x, dim_y, dim_z, radius, stick_mode,
                                         z_mode, use_dev_ptrs, use_user_stream, scaling, gpu_direct,
                                         allocator, density);
    }
  }
}

template <spfft::SupportedFloat T>
void verify_mpi_gpu_r2c_mode(const spfft::Communicator& comm, int batch_size, int dim_x, int dim_y,
                             int dim_z, double radius, bool omit_conj, int stick_mode, int z_mode,
                             bool use_dev_ptrs, bool use_user_stream, bool gpu_direct,
                             std::shared_ptr<spfft::Allocator> allocator,
                             spfft::ScalingType scaling, bool negative_half, double density) {
  const int rank = comm.rank();
  const int size = comm.size();
  const int dim_z_local = compute_dim_z_local(dim_z, rank, size, z_mode);

  // A sphere, or with density > 0 an irregular random pattern (equal on all ranks).
  std::vector<spfft::IntType> global_idx;
  std::vector<std::complex<T>> global_sparse;
  if (density > 0) {
    auto problem = test_util::make_random_r2c_problem<T>(dim_x, dim_y, dim_z, batch_size, density,
                                                         true, false, 4343);
    global_idx = std::move(problem.indices);
    global_sparse = std::move(problem.values);
  } else {
    for (int b = 0; b < batch_size; ++b) {
      auto [idx_b, vals_b] = test_util::make_r2c_sphere_problem<T>(
          dim_x, dim_y, dim_z, radius, true, omit_conj, negative_half, true,
          static_cast<unsigned>(500 + b));
      if (b == 0) {
        global_idx = std::move(idx_b);
      }
      global_sparse.insert(global_sparse.end(), vals_b.begin(), vals_b.end());
    }
  }
  const std::size_t global_n = global_idx.size() / 3;

  std::vector<spfft::IntType> local_idx;
  std::vector<std::size_t> local_to_global;
  split_indices_by_stick(dim_x, dim_y, global_idx, rank, size, stick_mode, local_idx,
                         local_to_global);
  const std::size_t local_n = local_to_global.size();

  MpiStreamGuard user_stream(use_user_stream);

  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::GPU);
  opts.set_allocator(allocator);
  opts.set_gpu_direct(gpu_direct);
  if (use_user_stream) {
    opts.set_gpu_stream(user_stream.get());
  }
  spfft::Plan3DSparseR2C<T> plan(comm, dim_x, dim_y, dim_z, dim_z_local, local_idx, opts);
  EXPECT_EQ(plan.gpu_direct(), std::optional<bool>(gpu_direct));

  const std::size_t plane_size = static_cast<std::size_t>(dim_x) * dim_y;
  const std::size_t local_grid = static_cast<std::size_t>(dim_z_local) * plane_size;
  const std::size_t global_grid = static_cast<std::size_t>(dim_z) * plane_size;
  const int z_off = plan.local_z_offset();

  std::vector<std::complex<T>> local_sparse(plan.sparse_buffer_size(batch_size));
  for (int b = 0; b < batch_size; ++b) {
    for (std::size_t i = 0; i < local_n; ++i) {
      local_sparse[static_cast<std::size_t>(b) * local_n + i] =
          global_sparse[static_cast<std::size_t>(b) * global_n + local_to_global[i]];
    }
  }

  std::vector<T> local_space(plan.dense_buffer_size(batch_size));
  if (use_dev_ptrs) {
    MpiDevBuf<std::complex<T>> d_sparse(plan.sparse_buffer_size(batch_size));
    MpiDevBuf<T> d_space(plan.dense_buffer_size(batch_size));
    d_sparse.upload(local_sparse, user_stream.get());
    plan.backward(batch_size, d_sparse.data(), d_space.data(), scaling);
    user_stream.sync();
    local_space = d_space.download();
    EXPECT_EQ(d_sparse.download(), local_sparse) << "backward modified its input";
  } else {
    const auto input = local_sparse;
    plan.backward(batch_size, local_sparse.empty() ? nullptr : local_sparse.data(),
                  local_space.empty() ? nullptr : local_space.data(), scaling);
    EXPECT_EQ(local_sparse, input) << "backward modified its input";
  }

  for (int b = 0; b < batch_size; ++b) {
    auto ref = test_util::ref_backward_r2c<T>(
        dim_x, dim_y, dim_z, global_idx,
        global_sparse.data() + static_cast<std::size_t>(b) * global_n, scaling);
    if (local_grid > 0) {
      const double err = test_util::rel_l2_error_real(
          local_space.data() + static_cast<std::size_t>(b) * local_grid,
          ref.data() + static_cast<std::size_t>(z_off) * plane_size, local_grid);
      EXPECT_LT(err, test_util::default_tol<T>());
    }
  }

  std::mt19937 rng(888);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  std::vector<T> global_space(static_cast<std::size_t>(batch_size) * global_grid);
  for (auto& v : global_space) {
    v = static_cast<T>(dist(rng));
  }
  for (int b = 0; b < batch_size; ++b) {
    for (std::size_t i = 0; i < local_grid; ++i) {
      local_space[static_cast<std::size_t>(b) * local_grid + i] =
          global_space[static_cast<std::size_t>(b) * global_grid +
                       static_cast<std::size_t>(z_off) * plane_size + i];
    }
  }

  std::vector<std::complex<T>> local_out(plan.sparse_buffer_size(batch_size));
  if (use_dev_ptrs) {
    MpiDevBuf<T> d_space(plan.dense_buffer_size(batch_size));
    MpiDevBuf<std::complex<T>> d_out(plan.sparse_buffer_size(batch_size));
    d_space.upload(local_space, user_stream.get());
    plan.forward(batch_size, d_space.data(), d_out.data(), scaling);
    user_stream.sync();
    local_out = d_out.download();
    EXPECT_EQ(d_space.download(), local_space) << "forward modified its input";
  } else {
    const auto input = local_space;
    plan.forward(batch_size, local_space.empty() ? nullptr : local_space.data(),
                 local_out.empty() ? nullptr : local_out.data(), scaling);
    EXPECT_EQ(local_space, input) << "forward modified its input";
  }

  for (int b = 0; b < batch_size; ++b) {
    auto ref = test_util::ref_forward_r2c<T>(
        dim_x, dim_y, dim_z, global_idx,
        global_space.data() + static_cast<std::size_t>(b) * global_grid, scaling);
    if (local_n > 0) {
      std::vector<std::complex<double>> local_ref(local_n);
      for (std::size_t i = 0; i < local_n; ++i) {
        local_ref[i] = ref[local_to_global[i]];
      }
      const double err = test_util::rel_l2_error_complex(
          local_out.data() + static_cast<std::size_t>(b) * local_n, local_ref.data(), local_n);
      EXPECT_LT(err, test_util::default_tol<T>());
    }
  }
}

template <spfft::SupportedFloat T>
void verify_mpi_gpu_r2c(const spfft::Communicator& comm, int batch_size, int dim_x, int dim_y,
                        int dim_z, double radius, bool omit_conj, int stick_mode, int z_mode,
                        bool use_dev_ptrs, bool use_user_stream,
                        std::shared_ptr<spfft::Allocator> allocator = nullptr,
                        spfft::ScalingType scaling = spfft::ScalingType::Full,
                        bool negative_half = false, double density = 0) {
  for (const bool gpu_direct : gpu_direct_modes()) {
    SCOPED_TRACE(gpu_direct ? "GPU-direct" : "host-staged");
    verify_mpi_gpu_r2c_mode<T>(comm, batch_size, dim_x, dim_y, dim_z, radius, omit_conj, stick_mode,
                               z_mode, use_dev_ptrs, use_user_stream, gpu_direct, allocator,
                               scaling, negative_half, density);
  }
}

TYPED_TEST(MpiTransformTest, C2CDistributedGpu) {
  GTEST_MPI_GUARD;
  auto comm = spfft::mpi::make_communicator(MPI_COMM_WORLD);

  verify_mpi_gpu_c2c<TypeParam>(comm, 1, 16, 16, 16, 0.5, 0, 0, true, false);
  verify_mpi_gpu_c2c<TypeParam>(comm, 3, 17, 19, 13, 0.6, 0, 0, true, true);
  verify_mpi_gpu_c2c<TypeParam>(comm, 2, 16, 18, 15, 0.5, 0, 0, false, false);
  verify_mpi_gpu_c2c<TypeParam>(comm, 2, 12, 14, 10, 0.6, 1, 0, true, false);
  verify_mpi_gpu_c2c<TypeParam>(comm, 2, 12, 14, 10, 0.6, 2, 1, true, true);
  verify_mpi_gpu_c2c<TypeParam>(comm, 1, 8, 8, 2, 1.5, 0, 0, true, false);
  verify_mpi_gpu_c2c<TypeParam>(comm, 1, 6, 6, 1, 1.5, 0, 0, true, false);  // dim_z == 1
  // Long z sticks over all ranks: a runtime-compiled direct length (600 = 2^3 3 5^2, 1536) and a
  // prime one through Bluestein (1537 = 29 * 53).
  verify_mpi_gpu_c2c<TypeParam>(comm, 1, 6, 5, 600, 0.6, 3, 0, true, false);
  verify_mpi_gpu_c2c<TypeParam>(comm, 1, 4, 5, 1536, 0.6, 0, 3, true, false);
  verify_mpi_gpu_c2c<TypeParam>(comm, 1, 4, 5, 1537, 0.6, 0, 0, true, false);
  // y and z axes too long for shared memory: the multi-block passes (the y pass over the local
  // planes, from the exchange buffer).
  verify_mpi_gpu_c2c<TypeParam>(comm, 1, 3, 32768, 5, 2.0, 0, 0, true, false);
  verify_mpi_gpu_c2c<TypeParam>(comm, 1, 3, 16381, 4, 2.0, 1, 1, false, false);
  verify_mpi_gpu_c2c<TypeParam>(comm, 1, 2, 3, 32768, 2.0, 0, 2, true, false);
  // Sticks in 13 of 32 x columns.
  verify_mpi_gpu_c2c<TypeParam>(comm, 2, 32, 20, 12, 0.4, 0, 0, true, false);
  verify_mpi_gpu_c2c<TypeParam>(comm, 1, 32, 20, 12, 0.4, 1, 1, false, true);
  // A single z stick (no xy FFT), on one rank.
  verify_mpi_gpu_c2c<TypeParam>(comm, 2, 1, 1, 16, 1.5, 0, 0, true, false);
  // Irregular random patterns.
  verify_mpi_gpu_c2c<TypeParam>(comm, 2, 11, 9, 13, 0, 0, 0, true, false, nullptr, 0.3);
  verify_mpi_gpu_c2c<TypeParam>(comm, 1, 12, 10, 8, 0, 2, 1, false, false, nullptr, 0.05);
}

TYPED_TEST(MpiTransformTest, R2CDistributedGpu) {
  GTEST_MPI_GUARD;
  auto comm = spfft::mpi::make_communicator(MPI_COMM_WORLD);

  verify_mpi_gpu_r2c<TypeParam>(comm, 1, 16, 16, 16, 0.5, true, 0, 0, true, false);
  verify_mpi_gpu_r2c<TypeParam>(comm, 3, 17, 19, 13, 0.6, true, 0, 0, true, true);
  verify_mpi_gpu_r2c<TypeParam>(comm, 2, 16, 18, 15, 1.5, true, 0, 0, false, false);
  verify_mpi_gpu_r2c<TypeParam>(comm, 2, 12, 14, 10, 0.6, false, 0, 0, true, false);
  verify_mpi_gpu_r2c<TypeParam>(comm, 2, 12, 14, 10, 0.6, true, 2, 1, true, true);
  verify_mpi_gpu_r2c<TypeParam>(comm, 1, 8, 8, 2, 1.5, true, 0, 0, true, false);
  verify_mpi_gpu_r2c<TypeParam>(comm, 1, 1, 6, 6, 1.5, true, 0, 0, true, false);  // dim_x == 1
  verify_mpi_gpu_r2c<TypeParam>(comm, 2, 6, 5, 600, 0.6, true, 3, 0, true, false);
  // Axes too long for shared memory: the multi-block passes.
  verify_mpi_gpu_r2c<TypeParam>(comm, 1, 32768, 2, 4, 0.6, true, 0, 0, true, false);
  verify_mpi_gpu_r2c<TypeParam>(comm, 1, 4, 16381, 3, 2.0, true, 0, 0, true, false);
  // Sticks in 7 of 17 x columns.
  verify_mpi_gpu_r2c<TypeParam>(comm, 2, 32, 20, 12, 0.4, true, 0, 0, true, false);
  // Unscaled, and the negative conjugate half.
  verify_mpi_gpu_r2c<TypeParam>(comm, 2, 12, 14, 10, 0.6, true, 0, 0, true, false, nullptr,
                                spfft::ScalingType::None);
  verify_mpi_gpu_r2c<TypeParam>(comm, 1, 16, 16, 16, 0.5, true, 1, 0, false, false, nullptr,
                                spfft::ScalingType::Full, true);
  // A single z stick (no xy FFT), on one rank.
  verify_mpi_gpu_r2c<TypeParam>(comm, 2, 1, 1, 16, 1.5, true, 0, 0, true, false);
  // Irregular random patterns.
  verify_mpi_gpu_r2c<TypeParam>(comm, 2, 11, 9, 13, 0, true, 0, 0, true, false, nullptr,
                                spfft::ScalingType::Full, false, 0.3);
  verify_mpi_gpu_r2c<TypeParam>(comm, 1, 12, 10, 8, 0, true, 2, 1, false, false, nullptr,
                                spfft::ScalingType::None, false, 0.05);
}

// Enough batches for the pipelined exchange to reuse both of its buffer sets repeatedly.
TYPED_TEST(MpiTransformTest, ManyBatchesGpu) {
  GTEST_MPI_GUARD;
  auto comm = spfft::mpi::make_communicator(MPI_COMM_WORLD);
  auto poison = std::make_shared<PoisonAllocator>();

  verify_mpi_gpu_c2c<TypeParam>(comm, 5, 32, 30, 36, 0.6, 0, 0, true, false);
  verify_mpi_gpu_c2c<TypeParam>(comm, 5, 17, 19, 13, 0.6, 3, 3, true, true);
  verify_mpi_gpu_c2c<TypeParam>(comm, 4, 16, 18, 15, 0.5, 0, 0, false, false, poison);
  verify_mpi_gpu_c2c<TypeParam>(comm, 5, 12, 14, 10, 0.6, 2, 1, false, true, poison);
  verify_mpi_gpu_r2c<TypeParam>(comm, 5, 32, 30, 36, 0.6, true, 0, 0, true, false);
  verify_mpi_gpu_r2c<TypeParam>(comm, 5, 17, 19, 13, 0.6, true, 3, 3, true, true, poison);
  verify_mpi_gpu_r2c<TypeParam>(comm, 4, 12, 14, 10, 0.6, true, 2, 1, false, false, poison);
}

// Compares backward_multiply_forward() on the GPU with separate transforms on the host.
template <spfft::SupportedFloat T, bool R2C>
void verify_mpi_gpu_product(const spfft::Communicator& comm, int batch_size, int dim_x, int dim_y,
                            int dim_z, int stick_mode, int z_mode) {
  SCOPED_TRACE("batch size " + std::to_string(batch_size));
  using C = std::complex<T>;
  using Dense = std::conditional_t<R2C, T, C>;
  using Plan = std::conditional_t<R2C, spfft::Plan3DSparseR2C<T>, spfft::Plan3DSparseC2C<T>>;
  const int dim_z_local = compute_dim_z_local(dim_z, comm.rank(), comm.size(), z_mode);

  std::vector<spfft::IntType> global_idx;
  std::vector<C> global_vals;
  if constexpr (R2C) {
    auto problem =
        test_util::make_random_r2c_problem<T>(dim_x, dim_y, dim_z, batch_size, 0.5, true, false, 5);
    global_idx = std::move(problem.indices);
    global_vals = std::move(problem.values);
  } else {
    global_idx = test_util::make_c2c_sphere_indices(dim_x, dim_y, dim_z, 0.7, true, true, 6);
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    global_vals.resize(batch_size * global_idx.size() / 3);
    for (auto& v : global_vals) {
      v = {static_cast<T>(dist(rng)), static_cast<T>(dist(rng))};
    }
  }
  const std::size_t global_n = global_idx.size() / 3;
  std::vector<spfft::IntType> local_idx;
  std::vector<std::size_t> local_to_global;
  split_indices_by_stick(dim_x, dim_y, global_idx, comm.rank(), comm.size(), stick_mode, local_idx,
                         local_to_global);
  std::vector<C> input;
  for (int b = 0; b < batch_size; ++b) {
    for (const std::size_t i : local_to_global) {
      input.push_back(global_vals[b * global_n + i]);
    }
  }

  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::Host).set_num_threads(1);
  Plan host_plan(comm, dim_x, dim_y, dim_z, dim_z_local, local_idx, opts);
  std::vector<Dense> dense(host_plan.dense_buffer_size(batch_size));
  std::vector<T> field(dense.size() / batch_size);
  for (std::size_t i = 0; i < field.size(); ++i) {
    field[i] = static_cast<T>(std::cos(0.3 * i + host_plan.local_z_offset()) + 0.5);
  }
  std::vector<C> reference(input.size());
  host_plan.backward(batch_size, input.data(), dense.data());
  for (std::size_t i = 0; i < dense.size(); ++i) {
    dense[i] *= field[i % field.size()];
  }
  host_plan.forward(batch_size, dense.data(), reference.data(), spfft::ScalingType::Full);
  const std::vector<std::complex<double>> expected(reference.begin(), reference.end());

  opts.set_processing_unit(spfft::ProcessingUnit::GPU);
  opts.set_allocator(std::make_shared<PoisonAllocator>());
  for (const bool gpu_direct : gpu_direct_modes()) {
    SCOPED_TRACE(gpu_direct ? "GPU-direct" : "host-staged");
    for (const bool use_user_stream : {false, true}) {
      SCOPED_TRACE(use_user_stream ? "user stream" : "plan stream");
      MpiStreamGuard stream(use_user_stream);
      opts.set_gpu_direct(gpu_direct).clear_gpu_stream();
      if (use_user_stream) {
        opts.set_gpu_stream(stream.get());
      }
      Plan plan(comm, dim_x, dim_y, dim_z, dim_z_local, local_idx, opts);

      std::vector<C> output(input.size());
      plan.backward_multiply_forward(batch_size, input.data(), field.data(), output.data(),
                                     spfft::ScalingType::Full);
      EXPECT_LT(test_util::rel_l2_error_complex(output.data(), expected.data(), output.size()),
                test_util::default_tol<T>())
          << "host pointers";

      MpiDevBuf<C> d_input(input.size()), d_output(input.size());
      MpiDevBuf<T> d_field(field.size());
      d_input.upload(input, stream.get());
      d_field.upload(field, stream.get());
      plan.backward_multiply_forward(batch_size, d_input.data(), d_field.data(), d_output.data(),
                                     spfft::ScalingType::Full);
      stream.sync();
      output = d_output.download();
      EXPECT_LT(test_util::rel_l2_error_complex(output.data(), expected.data(), output.size()),
                test_util::default_tol<T>())
          << "device pointers";
    }
  }
}

// Odd and even numbers of batches, since the batches are pipelined in pairs.
TYPED_TEST(MpiTransformTest, ManyBatchesProductGpu) {
  GTEST_MPI_GUARD;
  auto comm = spfft::mpi::make_communicator(MPI_COMM_WORLD);

  for (int batch_size = 1; batch_size <= 5; ++batch_size) {
    verify_mpi_gpu_product<TypeParam, false>(comm, batch_size, 17, 19, 13, 0, 0);
    verify_mpi_gpu_product<TypeParam, true>(comm, batch_size, 16, 18, 15, 0, 0);
  }
  verify_mpi_gpu_product<TypeParam, false>(comm, 5, 32, 30, 36, 3, 3);
  verify_mpi_gpu_product<TypeParam, true>(comm, 5, 32, 30, 36, 3, 3);
  verify_mpi_gpu_product<TypeParam, false>(comm, 5, 12, 14, 10, 2, 1);  // sticks last, z on rank 0
  verify_mpi_gpu_product<TypeParam, true>(comm, 4, 12, 14, 10, 1, 2);   // sticks on 0, z last
}

// All 605 xy planes on the last rank. The xy transforms run on the plan's poisoned buffers (host
// pointers for C2C, which would otherwise transform the output buffer in place), so reading the
// grid where no stick or x frequency was written fails.
TYPED_TEST(MpiTransformTest, ManyXYPlanesGpu) {
  GTEST_MPI_GUARD;
  auto comm = spfft::mpi::make_communicator(MPI_COMM_WORLD);
  auto poison = std::make_shared<PoisonAllocator>();

  verify_mpi_gpu_c2c<TypeParam>(comm, 1, 64, 64, 605, 0.5, 0, 2, false, false, poison);
  verify_mpi_gpu_r2c<TypeParam>(comm, 1, 64, 64, 605, 0.5, true, 0, 2, true, false, poison);
}
#endif

#ifdef SPFFT_GPU
// Host buffers are copied one batch at a time, so that the GPU memory in use is the same for all
// batch sizes above 1, which use two sets of exchange buffers.
TYPED_TEST(MpiTransformTest, HostBuffersVaryingBatchSizeGpu) {
  GTEST_MPI_GUARD;
  using T = TypeParam;
  using C = std::complex<T>;
  auto comm = spfft::mpi::make_communicator(MPI_COMM_WORLD);
  const auto global_idx = test_util::make_c2c_sphere_indices(18, 16, 20, 0.8, true, true, 3);
  std::vector<spfft::IntType> idx;
  std::vector<std::size_t> local_to_global;
  split_indices_by_stick(18, 16, global_idx, comm.rank(), comm.size(), 0, idx, local_to_global);
  const int dz_local = compute_dim_z_local(20, comm.rank(), comm.size(), 0);
  for (bool direct : gpu_direct_modes()) {
    auto alloc = std::make_shared<PoisonAllocator>();
    spfft::Options opts;
    opts.set_processing_unit(spfft::ProcessingUnit::GPU).set_gpu_direct(direct);
    opts.set_allocator(alloc);
    spfft::Plan3DSparseC2C<T> plan(comm, 18, 16, 20, dz_local, idx, opts);
    EXPECT_LT(test_util::varying_batch_size_error<T>(plan, 7), test_util::default_tol<T>());

    if (comm.size() == 1) {
      continue;  // runs as a local plan, which copies several batches together (see test_gpu.cpp)
    }
    std::vector<C> sparse(plan.sparse_buffer_size(16)), dense(plan.dense_buffer_size(16));
    const auto peak = [&](int batch_size) {
      (void)alloc->take_peak_gpu_bytes();
      plan.backward(batch_size, sparse.data(), dense.data());
      const std::size_t backward = alloc->take_peak_gpu_bytes();
      plan.forward(batch_size, dense.data(), sparse.data());
      return std::pair(backward, alloc->take_peak_gpu_bytes());
    };
    const auto two = peak(2);
    EXPECT_GT(two.first, 0u);
    EXPECT_GT(two.second, 0u);
    EXPECT_EQ(peak(16), two);
  }
}
#endif

TYPED_TEST(MpiTransformTest, BackwardMultiplyForward) {
  GTEST_MPI_GUARD;
  using T = TypeParam;
  auto comm = spfft::mpi::make_communicator(MPI_COMM_WORLD);
  std::vector<spfft::IntType> idx;
  if (comm.rank() == comm.size() - 1) {
    idx = {0, 0, 0, 1, 1, 1, 3, 0, 1};
  }
  const auto local = compute_dim_z_local(2, comm.rank(), comm.size(), 0);
  auto check = [&](const spfft::Options& opts) {
    spfft::Plan3DSparseC2C<T> complex_plan(comm, 8, 5, 2, local, idx, opts);
    spfft::Plan3DSparseR2C<T> real_plan(comm, 8, 5, 2, local, idx, opts);
    EXPECT_LT(test_util::product_error<T>(complex_plan, 2, spfft::ScalingType::Full),
              test_util::default_tol<T>());
    EXPECT_LT(test_util::product_error<T>(real_plan, 2, spfft::ScalingType::None),
              test_util::default_tol<T>());
    EXPECT_LT(test_util::varying_batch_size_error<T>(complex_plan, 5), test_util::default_tol<T>());
    EXPECT_LT(test_util::varying_batch_size_error<T>(real_plan, 5), test_util::default_tol<T>());
  };
  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::Host).set_num_threads(2);
  check(opts);
#ifdef SPFFT_GPU
  {
    spfft::Plan3DSparseC2C<T> host_plan(comm, 8, 5, 2, local, idx, opts);
    EXPECT_FALSE(host_plan.gpu_direct().has_value());
  }
  opts.set_processing_unit(spfft::ProcessingUnit::GPU);
  for (bool direct : gpu_direct_modes()) {
    opts.set_gpu_direct(direct);
    check(opts);
  }
  // C API gpu_direct query on distributed GPU and host plans.
  if constexpr (std::is_same_v<T, double>) {
    SpfftComm c_comm = nullptr;
    ASSERT_EQ(spfft_mpi_comm_create(&c_comm, MPI_COMM_WORLD), SPFFT_SUCCESS);
    SpfftOptions c_opts = nullptr;
    ASSERT_EQ(spfft_options_create(&c_opts), SPFFT_SUCCESS);
    ASSERT_EQ(spfft_options_set_processing_unit(c_opts, SPFFT_PU_GPU), SPFFT_SUCCESS);
    ASSERT_EQ(spfft_gpu_options_set_gpu_direct(c_opts, 0), SPFFT_SUCCESS);
    SpfftPlan3DSparseC2CDouble c_plan = nullptr;
    ASSERT_EQ(spfft_plan_3d_sparse_c2c_double_create_distributed(
                  &c_plan, c_comm, 8, 5, 2, local, static_cast<int32_t>(idx.size() / 3),
                  idx.empty() ? nullptr : idx.data(), c_opts),
              SPFFT_SUCCESS);
    int enable = -1;
    int has_val = -1;
    EXPECT_EQ(spfft_gpu_plan_3d_sparse_c2c_double_gpu_direct(c_plan, &enable, &has_val),
              SPFFT_SUCCESS);
    EXPECT_EQ(has_val, 1);
    EXPECT_EQ(enable, 0);
    EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_destroy(c_plan), SPFFT_SUCCESS);
    EXPECT_EQ(spfft_options_destroy(c_opts), SPFFT_SUCCESS);
    EXPECT_EQ(spfft_comm_destroy(c_comm), SPFFT_SUCCESS);
  }
#endif
}

TEST(MpiEdgeAndErrors, GlobalEmptyAndParameterValidation) {
  GTEST_MPI_GUARD;
  const spfft::Options opts;
  auto comm = spfft::mpi::make_communicator(MPI_COMM_WORLD);
  const int rank = comm.rank();
  const int size = comm.size();
  const int dz_local = compute_dim_z_local(8, rank, size, 0);

  EXPECT_THROW(static_cast<void>(spfft::mpi::make_communicator(MPI_COMM_NULL)), spfft::InputError);

  // Global empty distributed plan
  {
    spfft::Plan3DSparseC2C<double> empty_plan(comm, 6, 6, 8, dz_local, {}, opts);
    std::vector<std::complex<double>> space(empty_plan.dense_buffer_size(2), {5.0, 5.0});
    empty_plan.backward(2, nullptr, space.empty() ? nullptr : space.data());
    for (const auto& v : space) {
      EXPECT_EQ(v, (std::complex<double>{0.0, 0.0}));
    }
    empty_plan.forward(2, space.empty() ? nullptr : space.data(), nullptr);
  }

  // Sum of dim_z_local != dim_z -> InputError on all ranks
  EXPECT_THROW((spfft::Plan3DSparseC2C<double>(comm, 6, 6, 8, dz_local + 1, {}, opts)),
               spfft::InputError);

  if (size > 1) {
    // Mismatched dim_x across ranks -> InputError on all ranks
    EXPECT_THROW(
        (spfft::Plan3DSparseC2C<double>(comm, rank == 0 ? 6 : 8, 6, 8, dz_local, {}, opts)),
        spfft::InputError);

    // Split (x, y) stick column across ranks -> InputError on all ranks
    std::vector<spfft::IntType> split_idx = {1, 2, rank % 8};
    EXPECT_THROW((spfft::Plan3DSparseC2C<double>(comm, 6, 6, 8, dz_local, split_idx, opts)),
                 spfft::InputError);

    // Mismatched dim_y or dim_z across ranks -> InputError on all ranks
    EXPECT_THROW(
        (spfft::Plan3DSparseR2C<double>(comm, 6, rank == size - 1 ? 7 : 6, 8, dz_local, {}, opts)),
        spfft::InputError);
    EXPECT_THROW((spfft::Plan3DSparseR2C<float>(
                     comm, 6, 6, rank == 0 ? 9 : 8,
                     compute_dim_z_local(rank == 0 ? 9 : 8, rank, size, 0), {}, opts)),
                 spfft::InputError);

    // Split R2C stick column across ranks -> InputError on all ranks
    std::vector<spfft::IntType> r2c_split_idx = {0, 0, rank % 8};
    EXPECT_THROW((spfft::Plan3DSparseR2C<double>(comm, 6, 6, 8, dz_local, r2c_split_idx, opts)),
                 spfft::InputError);
  }

  // Invalid local arguments on all ranks -> InputError without a collective call
  EXPECT_THROW((spfft::Plan3DSparseC2C<double>(comm, 6, 6, 8, -1, {}, opts)), spfft::InputError);
  EXPECT_THROW((spfft::Plan3DSparseR2C<double>(comm, 6, 0, 8, dz_local, {}, opts)),
               spfft::InputError);

  // Invalid input on a single rank -> the same error type on all ranks, instead of the other
  // ranks waiting forever in a collective call. The failing rank reports its own error, the
  // others name the failing rank.
  const auto expect_error_on_all_ranks = [&](int failing_rank, auto&& create) {
    expect_error_on_all_ranks_impl<spfft::InputError>(rank, failing_rank, create);
  };
  for (int failing_rank : {0, size - 1}) {
    // Index out of range
    expect_error_on_all_ranks(failing_rank, [&](bool fail) {
      const std::vector<spfft::IntType> idx =
          fail ? std::vector<spfft::IntType>{6, 0, 0} : std::vector<spfft::IntType>{};
      spfft::Plan3DSparseC2C<double> plan(comm, 6, 6, 8, dz_local, idx, opts);
    });
    // Duplicate index
    expect_error_on_all_ranks(failing_rank, [&](bool fail) {
      const std::vector<spfft::IntType> idx =
          fail ? std::vector<spfft::IntType>{1, 1, 1, 1, 1, 1} : std::vector<spfft::IntType>{};
      spfft::Plan3DSparseC2C<float>(comm, 6, 6, 8, dz_local, idx, opts);
    });
    // Negative R2C x index
    expect_error_on_all_ranks(failing_rank, [&](bool fail) {
      const std::vector<spfft::IntType> idx =
          fail ? std::vector<spfft::IntType>{-1, 0, 0} : std::vector<spfft::IntType>{};
      spfft::Plan3DSparseR2C<double>(comm, 6, 6, 8, dz_local, idx, opts);
    });
    // Invalid dim_x or dim_z_local
    expect_error_on_all_ranks(failing_rank, [&](bool fail) {
      spfft::Plan3DSparseR2C<float>(comm, fail ? 0 : 6, 6, 8, dz_local, {}, opts);
    });
    expect_error_on_all_ranks(failing_rank, [&](bool fail) {
      spfft::Plan3DSparseC2C<double>(comm, 6, 6, 8, fail ? -1 : dz_local, {}, opts);
    });
    // The dense buffer size overflows only on the rank with the most z-planes; all ranks detect
    // it alike.
    constexpr spfft::IntType kLarge = 1 << 30;  // plane size 2^60, 16 planes overflow 64 bits
    EXPECT_THROW((spfft::Plan3DSparseC2C<double>(comm, kLarge, kLarge, 16 + size - 1,
                                                 rank == failing_rank ? 16 : 1, {}, opts)),
                 spfft::InputError);
  }

  // The communicator is still usable after all the failed plan creations.
  verify_mpi_c2c<double>(comm, 1, 6, 6, 8, 0.8, 0, 0, 1);
}

// Host allocator whose allocations can be made to fail.
// Allocator that fails (returns nullptr) while fail is set.
class SwitchableAllocator final : public spfft::Allocator {
public:
  void* allocate(std::size_t size, std::size_t alignment, spfft::MemoryType memory_type,
                 void* /*gpu_stream*/) override {
    if (fail) {
      return nullptr;
    }
#ifdef SPFFT_GPU
    // GPU runtime allocations are aligned to at least 256 bytes.
    void* ptr = nullptr;
    if (memory_type == spfft::MemoryType::GPU) {
      return MPI_TEST_GPU_PREFIX(Malloc)(&ptr, size) == MPI_TEST_GPU_PREFIX(Success) ? ptr
                                                                                     : nullptr;
    }
    if (memory_type == spfft::MemoryType::Pinned) {
      return MPI_TEST_GPU_HOST_MALLOC(&ptr, size) == MPI_TEST_GPU_PREFIX(Success) ? ptr : nullptr;
    }
#else
    (void)memory_type;
#endif
    const std::size_t align = std::max(alignment, alignof(void*));
    return std::aligned_alloc(align, ((size + align - 1) / align) * align);
  }
  void deallocate(void* ptr, std::size_t /*size*/, std::size_t /*alignment*/,
                  spfft::MemoryType memory_type, void* gpu_stream) noexcept override {
#ifdef SPFFT_GPU
    if (memory_type != spfft::MemoryType::Host) {
      // Work on gpu_stream may still use ptr.
      (void)MPI_TEST_GPU_PREFIX(StreamSynchronize)(
          static_cast<MPI_TEST_GPU_PREFIX(Stream_t)>(gpu_stream));
      if (memory_type == spfft::MemoryType::GPU) {
        (void)MPI_TEST_GPU_PREFIX(Free)(ptr);
      } else {
        (void)MPI_TEST_GPU_HOST_FREE(ptr);
      }
      return;
    }
#else
    (void)memory_type;
    (void)gpu_stream;
#endif
    std::free(ptr);
  }

  bool fail = false;
};

// Makes the transforms of a distributed plan fail on a single rank at a time, and expects them to
// fail on all ranks, with the ranks still in step afterwards. Every rank holds sticks and z-planes,
// so that every rank's buffers are non-empty.
template <spfft::SupportedFloat T, bool R2C>
void verify_transform_failure_on_one_rank(const spfft::Communicator& comm,
                                          spfft::ProcessingUnit pu) {
  using C = std::complex<T>;
  using Dense = std::conditional_t<R2C, T, C>;
  using Plan = std::conditional_t<R2C, spfft::Plan3DSparseR2C<T>, spfft::Plan3DSparseC2C<T>>;
  const int rank = comm.rank();
  const int size = comm.size();
  constexpr int dx = 9, dy = 8, dz = 8;
  constexpr int batch = 2;
  const int dz_local = compute_dim_z_local(dz, rank, size, 0);

  std::vector<spfft::IntType> global_idx;
  std::vector<C> global_vals;
  if constexpr (R2C) {
    auto problem = test_util::make_random_r2c_problem<T>(dx, dy, dz, batch, 0.8, true, false, 5);
    global_idx = std::move(problem.indices);
    global_vals = std::move(problem.values);
  } else {
    global_idx = test_util::make_c2c_sphere_indices(dx, dy, dz, 1.0, true, true, 6);
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    global_vals.resize(batch * global_idx.size() / 3);
    for (auto& v : global_vals) {
      v = {static_cast<T>(dist(rng)), static_cast<T>(dist(rng))};
    }
  }
  const std::size_t global_n = global_idx.size() / 3;
  std::vector<spfft::IntType> local_idx;
  std::vector<std::size_t> local_to_global;
  split_indices_by_stick(dx, dy, global_idx, rank, size, 0, local_idx, local_to_global);
  ASSERT_FALSE(local_to_global.empty());
  ASSERT_GT(dz_local, 0);

  auto alloc = std::make_shared<SwitchableAllocator>();
  spfft::Options opts;
  opts.set_processing_unit(pu);
  opts.set_allocator(alloc);
#ifdef SPFFT_GPU
#endif
  auto plan = std::make_unique<Plan>(comm, dx, dy, dz, dz_local, local_idx, opts);

  std::vector<C> sparse(plan->sparse_buffer_size(batch));
  for (int b = 0; b < batch; ++b) {
    for (std::size_t i = 0; i < local_to_global.size(); ++i) {
      sparse[b * local_to_global.size() + i] = global_vals[b * global_n + local_to_global[i]];
    }
  }
  std::vector<Dense> dense(plan->dense_buffer_size(batch));
  std::vector<C> back(plan->sparse_buffer_size(batch));
  const auto invalid_scaling = static_cast<spfft::ScalingType>(9);

  std::vector<T> field(plan->dense_buffer_size(batch) / batch, T(1));
  for (int failing_rank : {0, size - 1}) {
    using spfft::InputError;
    expect_error_on_all_ranks_impl<InputError>(rank, failing_rank, [&](bool fail) {
      plan->backward_multiply_forward(batch, sparse.data(), fail ? nullptr : field.data(),
                                      back.data());
    });
    expect_error_on_all_ranks_impl<InputError>(rank, failing_rank, [&](bool fail) {
      plan->backward(batch, fail ? nullptr : sparse.data(), dense.data());
    });
    expect_error_on_all_ranks_impl<InputError>(rank, failing_rank, [&](bool fail) {
      plan->backward(batch, sparse.data(), fail ? nullptr : dense.data());
    });
    expect_error_on_all_ranks_impl<InputError>(rank, failing_rank, [&](bool fail) {
      plan->forward(batch, fail ? nullptr : dense.data(), back.data());
    });
    expect_error_on_all_ranks_impl<InputError>(rank, failing_rank, [&](bool fail) {
      plan->forward(batch, dense.data(), back.data(),
                    fail ? invalid_scaling : spfft::ScalingType::Full);
    });
    expect_error_on_all_ranks_impl<InputError>(rank, failing_rank, [&](bool fail) {
      // Aliased input and output
      plan->backward(batch, fail ? reinterpret_cast<const C*>(dense.data()) : sparse.data(),
                     dense.data());
    });
    expect_error_on_all_ranks_impl<InputError>(rank, failing_rank, [&](bool fail) {
      plan->backward(fail ? 0 : batch, sparse.data(), dense.data());
    });
    expect_error_on_all_ranks_impl<InputError>(rank, failing_rank, [&](bool fail) {
      plan->forward(fail ? -1 : batch, dense.data(), back.data());
    });
    expect_error_on_all_ranks_impl<InputError>(rank, failing_rank, [&](bool fail) {
      plan->backward_multiply_forward(fail ? 0 : batch, sparse.data(), field.data(), back.data());
    });
    // Valid but differing batch sizes, directions or scaling types: InputError on all ranks.
    if (size > 1) {
      const int batch_size = rank == failing_rank ? 1 : batch;
      EXPECT_THROW(plan->backward(batch_size, sparse.data(), dense.data()), InputError);
      EXPECT_THROW(plan->forward(batch_size, dense.data(), back.data()), InputError);
      EXPECT_THROW(
          plan->backward_multiply_forward(batch_size, sparse.data(), field.data(), back.data()),
          InputError);
      if (rank == failing_rank) {
        EXPECT_THROW(plan->forward(batch, dense.data(), back.data()), InputError);
      } else {
        EXPECT_THROW(plan->backward(batch, sparse.data(), dense.data()), InputError);
      }
      const auto scaling =
          rank == failing_rank ? spfft::ScalingType::None : spfft::ScalingType::Full;
      EXPECT_THROW(plan->backward(batch, sparse.data(), dense.data(), scaling), InputError);
      EXPECT_THROW(plan->forward(batch, dense.data(), back.data(), scaling), InputError);
    }
    expect_error_on_all_ranks_impl<spfft::MemoryAllocError>(rank, failing_rank, [&](bool fail) {
      alloc->fail = fail;
      plan->forward(batch, dense.data(), back.data());
    });
    expect_error_on_all_ranks_impl<spfft::MemoryAllocError>(rank, failing_rank, [&](bool fail) {
      alloc->fail = fail;
      plan->backward_multiply_forward(batch, sparse.data(), field.data(), back.data());
    });
    alloc->fail = false;

    // The ranks are still in step: a round trip on the same plan is exact.
    std::fill(back.begin(), back.end(), C{});
    plan->backward(batch, sparse.data(), dense.data());
    plan->forward(batch, dense.data(), back.data(), spfft::ScalingType::Full);
    EXPECT_LT(
        test_util::rel_l2_error_complex(
            back.data(), std::vector<std::complex<double>>(sparse.begin(), sparse.end()).data(),
            back.size()),
        test_util::default_tol<T>());
  }
}

TYPED_TEST(MpiTransformTest, TransformFailureOnOneRank) {
  GTEST_MPI_GUARD;
  auto comm = spfft::mpi::make_communicator(MPI_COMM_WORLD);
  verify_transform_failure_on_one_rank<TypeParam, false>(comm, spfft::ProcessingUnit::Host);
  verify_transform_failure_on_one_rank<TypeParam, true>(comm, spfft::ProcessingUnit::Host);
#ifdef SPFFT_GPU
  verify_transform_failure_on_one_rank<TypeParam, false>(comm, spfft::ProcessingUnit::GPU);
  verify_transform_failure_on_one_rank<TypeParam, true>(comm, spfft::ProcessingUnit::GPU);
#endif
}

// Local creation failures and incompatible plans must fail creation on all ranks.
TEST(MpiEdgeAndErrors, CreationMismatchOnOneRank) {
  GTEST_MPI_GUARD;
  auto comm = spfft::mpi::make_communicator(MPI_COMM_WORLD);
  const int rank = comm.rank();
  const int size = comm.size();
  constexpr int dx = 8, dy = 8, dz = 8;
  const int dz_local = compute_dim_z_local(dz, rank, size, 0);
  auto global_idx = test_util::make_c2c_sphere_indices(dx, dy, dz, 0.8, true, true, 42);
  std::vector<spfft::IntType> local_idx;
  std::vector<std::size_t> local_to_global;
  split_indices_by_stick(dx, dy, global_idx, rank, size, 0, local_idx, local_to_global);
  const auto num_local = static_cast<int32_t>(local_to_global.size());
  const int32_t* idx = local_idx.empty() ? nullptr : local_idx.data();

  // C API: a null plan pointer on the last rank.
  SpfftComm c_comm = nullptr;
  ASSERT_EQ(spfft_mpi_comm_create(&c_comm, MPI_COMM_WORLD), SPFFT_SUCCESS);
  SpfftPlan3DSparseC2CDouble plan = nullptr;
  const SpfftError err = spfft_plan_3d_sparse_c2c_double_create_distributed(
      rank == size - 1 ? nullptr : &plan, c_comm, dx, dy, dz, dz_local, num_local, idx, nullptr);
  EXPECT_EQ(err, SPFFT_INPUT_ERROR);
  EXPECT_EQ(plan, nullptr);
  EXPECT_EQ(spfft_comm_destroy(c_comm), SPFFT_SUCCESS);

  if (size > 1) {
    const spfft::Options opts;
    // Empty indices are valid for both transform types, so only the plan type differs.
    if (rank == 0) {
      EXPECT_THROW(spfft::Plan3DSparseR2C<double>(comm, dx, dy, dz, dz_local, {}, opts),
                   spfft::InputError);
      EXPECT_THROW(spfft::Plan3DSparseC2C<float>(comm, dx, dy, dz, dz_local, {}, opts),
                   spfft::InputError);
    } else {
      EXPECT_THROW(spfft::Plan3DSparseC2C<double>(comm, dx, dy, dz, dz_local, {}, opts),
                   spfft::InputError);
      EXPECT_THROW(spfft::Plan3DSparseC2C<double>(comm, dx, dy, dz, dz_local, {}, opts),
                   spfft::InputError);
    }
  }

#ifdef SPFFT_GPU
  if (size > 1) {
    spfft::Options opts;
    opts.set_processing_unit(rank == 0 ? spfft::ProcessingUnit::Host : spfft::ProcessingUnit::GPU);
    EXPECT_THROW(spfft::Plan3DSparseC2C<double>(comm, dx, dy, dz, dz_local, local_idx, opts),
                 spfft::InputError);
  }
#endif
}

TEST(MpiEdgeAndErrors, CApiDistributedR2CFloat) {
  GTEST_MPI_GUARD;
  auto comm = spfft::mpi::make_communicator(MPI_COMM_WORLD);
  const int rank = comm.rank();
  const int size = comm.size();
  constexpr int dx = 10, dy = 9, dz = 8;
  const int dz_local = compute_dim_z_local(dz, rank, size, 3);

  auto [global_idx, global_vals] =
      test_util::make_r2c_sphere_problem<float>(dx, dy, dz, 0.8, true, true, false, true);
  std::vector<spfft::IntType> local_idx;
  std::vector<std::size_t> local_to_global;
  split_indices_by_stick(dx, dy, global_idx, rank, size, 3, local_idx, local_to_global);
  std::vector<std::complex<float>> local_vals;
  for (std::size_t g : local_to_global) {
    local_vals.push_back(global_vals[g]);
  }

  SpfftComm c_comm = nullptr;
  ASSERT_EQ(spfft_mpi_comm_create(&c_comm, MPI_COMM_WORLD), SPFFT_SUCCESS);
  SpfftOptions opts = nullptr;
  ASSERT_EQ(spfft_options_create(&opts), SPFFT_SUCCESS);
  ASSERT_EQ(spfft_options_set_processing_unit(opts, SPFFT_PU_HOST), SPFFT_SUCCESS);
  SpfftPlan3DSparseR2CFloat plan = nullptr;
  ASSERT_EQ(spfft_plan_3d_sparse_r2c_float_create_distributed(
                &plan, c_comm, dx, dy, dz, dz_local, static_cast<int32_t>(local_to_global.size()),
                local_idx.empty() ? nullptr : local_idx.data(), opts),
            SPFFT_SUCCESS);
  EXPECT_EQ(spfft_options_destroy(opts), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_comm_destroy(c_comm), SPFFT_SUCCESS);

  int32_t z_offset = -1, z_local = -1;
  int64_t num_global = 0;
  EXPECT_EQ(spfft_plan_3d_sparse_r2c_float_local_z_offset(plan, &z_offset), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_3d_sparse_r2c_float_dim_z_local(plan, &z_local), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_3d_sparse_r2c_float_num_global_elements(plan, &num_global), SPFFT_SUCCESS);
  int expected_z_offset = 0;
  for (int r = 0; r < rank; ++r) {
    expected_z_offset += compute_dim_z_local(dz, r, size, 3);
  }
  EXPECT_EQ(z_local, dz_local);
  EXPECT_EQ(z_offset, expected_z_offset);
  EXPECT_EQ(num_global, static_cast<int64_t>(global_vals.size()));

  const std::size_t plane = static_cast<std::size_t>(dx) * dy;
  std::vector<float> dense(static_cast<std::size_t>(dz_local) * plane);
  EXPECT_EQ(
      spfft_plan_3d_sparse_r2c_float_backward(
          plan, 1, local_vals.empty() ? nullptr : reinterpret_cast<const float*>(local_vals.data()),
          dense.empty() ? nullptr : dense.data(), SPFFT_NO_SCALING),
      SPFFT_SUCCESS);
  const auto ref = test_util::ref_backward_r2c<float>(dx, dy, dz, global_idx, global_vals.data());
  if (!dense.empty()) {
    EXPECT_LT(
        test_util::rel_l2_error_real(
            dense.data(), ref.data() + static_cast<std::size_t>(z_offset) * plane, dense.size()),
        1e-5);
  }

  std::vector<std::complex<float>> back(local_vals.size());
  EXPECT_EQ(spfft_plan_3d_sparse_r2c_float_forward(
                plan, 1, dense.empty() ? nullptr : dense.data(),
                back.empty() ? nullptr : reinterpret_cast<float*>(back.data()), SPFFT_FULL_SCALING),
            SPFFT_SUCCESS);
  if (!back.empty()) {
    std::vector<std::complex<double>> expected(local_vals.begin(), local_vals.end());
    EXPECT_LT(test_util::rel_l2_error_complex(back.data(), expected.data(), back.size()), 1e-5);
  }
  EXPECT_EQ(spfft_plan_3d_sparse_r2c_float_destroy(plan), SPFFT_SUCCESS);
}

TEST(MpiEdgeAndErrors, CommunicatorLifetimeAndCMpiApi) {
  GTEST_MPI_GUARD;
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  const int dz_local = compute_dim_z_local(8, rank, size, 0);

  // Plan remains valid after temporary Communicator is destroyed
  {
    std::unique_ptr<spfft::Plan3DSparseC2C<double>> plan;
    {
      auto temp_comm = spfft::mpi::make_communicator(MPI_COMM_WORLD);
      std::vector<spfft::IntType> idx =
          (rank == 0) ? std::vector<spfft::IntType>{0, 0, 0} : std::vector<spfft::IntType>{};
      const spfft::Options opts;
      plan =
          std::make_unique<spfft::Plan3DSparseC2C<double>>(temp_comm, 4, 4, 8, dz_local, idx, opts);
    }
    std::vector<std::complex<double>> sparse(plan->sparse_buffer_size(1), {2.0, 0.0});
    std::vector<std::complex<double>> space(plan->dense_buffer_size(1));
    plan->backward(1, sparse.empty() ? nullptr : sparse.data(),
                   space.empty() ? nullptr : space.data());
    for (const auto& v : space) {
      EXPECT_LT(std::abs(v - std::complex<double>{2.0, 0.0}), 1e-12);
    }
  }

  // C MPI API
  {
    SpfftComm c_comm = nullptr;
    ASSERT_EQ(spfft_mpi_comm_create(&c_comm, MPI_COMM_WORLD), SPFFT_SUCCESS);
    int32_t c_rank = -1, c_size = -1;
    EXPECT_EQ(spfft_comm_rank(c_comm, &c_rank), SPFFT_SUCCESS);
    EXPECT_EQ(spfft_comm_size(c_comm, &c_size), SPFFT_SUCCESS);
    EXPECT_EQ(c_rank, rank);
    EXPECT_EQ(c_size, size);

    MPI_Comm native = MPI_COMM_NULL;
    EXPECT_EQ(spfft_mpi_comm_native_handle(c_comm, &native), SPFFT_SUCCESS);
    EXPECT_NE(native, MPI_COMM_NULL);

    MPI_Fint f_handle = 0;
    EXPECT_EQ(spfft_mpi_comm_native_handle_fortran(c_comm, &f_handle), SPFFT_SUCCESS);
    SpfftComm c_comm_f = nullptr;
    EXPECT_EQ(spfft_mpi_comm_create_fortran(&c_comm_f, f_handle), SPFFT_SUCCESS);
    EXPECT_EQ(spfft_comm_destroy(c_comm_f), SPFFT_SUCCESS);

    std::vector<int32_t> idx = (rank == 0) ? std::vector<int32_t>{0, 0, 0} : std::vector<int32_t>{};
    SpfftPlan3DSparseC2CDouble c_plan = nullptr;
    ASSERT_EQ(spfft_plan_3d_sparse_c2c_double_create_distributed(
                  &c_plan, c_comm, 4, 4, 8, dz_local, static_cast<int32_t>(idx.size() / 3),
                  idx.empty() ? nullptr : idx.data(), nullptr),
              SPFFT_SUCCESS);
    EXPECT_EQ(spfft_comm_destroy(c_comm), SPFFT_SUCCESS);

    SpfftComm queried_comm = nullptr;
    int has_val = 0;
    EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_communicator(c_plan, &queried_comm, &has_val),
              SPFFT_SUCCESS);
    EXPECT_EQ(has_val, 1);
    ASSERT_NE(queried_comm, nullptr);
    EXPECT_EQ(spfft_comm_rank(queried_comm, &c_rank), SPFFT_SUCCESS);
    EXPECT_EQ(c_rank, rank);
    EXPECT_EQ(spfft_comm_destroy(queried_comm), SPFFT_SUCCESS);
    EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_destroy(c_plan), SPFFT_SUCCESS);
  }
}

TEST(MpiEdgeCases, RankAgreementUnknownErrorCode) {
  GTEST_MPI_GUARD;
  int rank = 0, size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size < 2) {
    GTEST_SKIP() << "Requires at least 2 MPI ranks";
  }

  struct ThrowingHostAllocator final : public spfft::Allocator {
    bool should_throw = false;
    void* allocate(std::size_t size_bytes, std::size_t alignment, spfft::MemoryType /*type*/,
                   void* /*gpu_stream*/) override {
      if (should_throw) {
        throw std::runtime_error("custom non-SpFFT failure");
      }
      const std::size_t align = std::max(alignment, alignof(void*));
      const std::size_t rounded = ((size_bytes + align - 1) / align) * align;
      return std::aligned_alloc(align, rounded);
    }
    void deallocate(void* ptr, std::size_t /*size_bytes*/, std::size_t /*alignment*/,
                    spfft::MemoryType /*type*/, void* /*gpu_stream*/) noexcept override {
      std::free(ptr);
    }
  };

  auto alloc = std::make_shared<ThrowingHostAllocator>();
  auto comm = spfft::mpi::make_communicator(MPI_COMM_WORLD);
  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::Host).set_allocator(alloc);

  const int dz_local = compute_dim_z_local(8, rank, size, 0);
  const std::vector<spfft::IntType> idx =
      (rank == 0) ? std::vector<spfft::IntType>{0, 0, 0} : std::vector<spfft::IntType>{};
  spfft::Plan3DSparseC2C<double> plan(comm, 4, 4, 8, dz_local, idx, opts);
  std::vector<std::complex<double>> sparse(plan.sparse_buffer_size(1), {1.0, 0.0});
  std::vector<std::complex<double>> space(plan.dense_buffer_size(1));

  // Make rank 0 throw a non-SpFFT std::runtime_error during backward workspace allocation.
  alloc->should_throw = (rank == 0);
  SpfftError observed = SPFFT_SUCCESS;
  try {
    plan.backward(1, sparse.empty() ? nullptr : sparse.data(),
                  space.empty() ? nullptr : space.data());
  } catch (const spfft::GenericError& e) {
    observed = e.error_code();
  } catch (const std::runtime_error&) {
    observed = SPFFT_UNKNOWN_ERROR;
  }
  EXPECT_EQ(observed, SPFFT_UNKNOWN_ERROR);
}

}  // namespace
