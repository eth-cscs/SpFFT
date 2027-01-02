// SPDX-License-Identifier: BSD-3-Clause

// Distributed complex-to-complex transform.
//
// The dense grid is split into z-slabs, the sparse frequencies into z-columns ("sticks"): all
// frequencies with the same (x, y) must be on the same rank. Run with any number of ranks, e.g.
//   mpiexec -n 3 ./example_c2c_mpi

#include <spfft/mpi.hpp>
#include <spfft/spfft.hpp>

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

namespace {

int run() {
  // [communicator]
  auto comm = spfft::mpi::make_communicator(MPI_COMM_WORLD);
  const spfft::IntType rank = comm.rank();
  const spfft::IntType size = comm.size();
  // [communicator]

  const spfft::IntType dim_x = 16, dim_y = 16, dim_z = 16;
  const spfft::IntType radius = 6;

  // [distribute]
  // Space domain: split the z-slices into contiguous slabs.
  const spfft::IntType dim_z_local = dim_z / size + (rank < dim_z % size ? 1 : 0);

  // Frequency domain: assign each (x, y) column of the sphere to one rank, round-robin.
  std::vector<spfft::IntType> indices;
  spfft::IntType column = 0;
  for (spfft::IntType y = -radius; y <= radius; ++y) {
    for (spfft::IntType x = -radius; x <= radius; ++x) {
      if (x * x + y * y > radius * radius) continue;
      if (column++ % size != rank) continue;
      for (spfft::IntType z = -radius; z <= radius; ++z) {
        if (x * x + y * y + z * z <= radius * radius) indices.insert(indices.end(), {x, y, z});
      }
    }
  }
  // [distribute]

  // [create-plan]
  const spfft::Options opts;
  spfft::Plan3DSparseC2C<double> plan(comm, dim_x, dim_y, dim_z, dim_z_local, indices, opts);
  // [create-plan]

  std::vector<std::complex<double>> freq(plan.sparse_buffer_size(1));
  for (std::size_t i = 0; i < freq.size(); ++i) {
    freq[i] = {1.0 + static_cast<double>(rank), 0.01 * static_cast<double>(i)};
  }

  // [execute]
  // This rank's slab: dim_z_local() slices starting at global z-index local_z_offset().
  std::vector<std::complex<double>> slab(plan.dense_buffer_size(1));
  std::vector<std::complex<double>> freq_back(plan.sparse_buffer_size(1));

  // Collective over the communicator: all ranks must call the same transforms in the same order,
  // with the same batch size and scaling. This is not checked.
  plan.backward(1, freq.data(), slab.data());
  plan.forward(1, slab.data(), freq_back.data(), spfft::ScalingType::Full);
  // [execute]

  double local_error = 0.0;
  for (std::size_t i = 0; i < freq.size(); ++i) {
    local_error = std::max(local_error, std::abs(freq[i] - freq_back[i]));
  }
  double max_error = 0.0;
  MPI_Allreduce(&local_error, &max_error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

  std::printf("rank %d: z-slab [%d, %d), %d sparse elements\n", rank, plan.local_z_offset(),
              plan.local_z_offset() + plan.dim_z_local(), plan.num_local_elements());
  if (rank == 0) {
    std::printf("%lld sparse elements in total, max round-trip error %.3e\n",
                static_cast<long long>(plan.num_global_elements()), max_error);
  }
  return max_error < 1e-12 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  // Plans may use several threads, but only this one calls SpFFT, and therefore MPI.
  int provided = MPI_THREAD_SINGLE;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
  if (provided < MPI_THREAD_FUNNELED) {
    std::fprintf(stderr, "MPI does not support MPI_THREAD_FUNNELED\n");
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  int status = 1;
  try {
    // All SpFFT objects are destroyed inside run(), before MPI_Finalize().
    status = run();
  } catch (const spfft::GenericError& e) {
    std::fprintf(stderr, "SpFFT error %d: %s\n", static_cast<int>(e.error_code()), e.what());
    // An error in a transform is only reported on the failing rank. Others may be waiting for it.
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  MPI_Finalize();
  return status;
}
