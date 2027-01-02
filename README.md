# SpFFT

[![CI](https://github.com/eth-cscs/SpFFT/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/eth-cscs/SpFFT/actions/workflows/ci.yml?query=branch%3Adevelop)
[![conda-forge](https://img.shields.io/conda/vn/conda-forge/spfft.svg?style=flat)](https://anaconda.org/conda-forge/spfft)
[![Documentation](https://readthedocs.org/projects/spfft/badge/?version=latest)](https://spfft.readthedocs.io/en/latest/)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE)

SpFFT is a library for 3D Fast Fourier Transforms between a **sparse set of frequencies** and a
**dense grid** in space. Only the frequencies you list are stored and transformed; all others are
implicitly zero. It runs on CPUs and GPUs (CUDA and ROCm), on a single process or distributed
with MPI, and has C++20, C and Fortran APIs.

SpFFT was written for computational materials science codes, where wave functions and densities
are expanded in plane waves inside a cutoff sphere. Such a sphere fills only a fraction of the
FFT grid, and a sparse transform skips the work on the columns that are all zero.

![Backward 3D FFT from sparse frequency z-columns to dense spatial z-slabs and forward FFT in reverse. Blue, orange and green identify MPI ranks 0, 1 and 2.](docs/images/sparse_to_dense.svg)

## Features

- **Sparse frequency domain.** Frequencies are given as arbitrary `(x, y, z)` index triplets, in
  standard (`0 … n-1`) or centered (negative frequencies allowed) indexing.
- **Complex-to-complex and real-to-complex transforms** (`Plan3DSparseC2C`, `Plan3DSparseR2C`) in
  single and double precision. R2C plans use the full Hermitian symmetry of real data and
  reconstruct omitted conjugate values on the self-conjugate planes.
- **Batches**: one plan executes several transforms sharing a grid and index set in one call.
- **CPU and GPU execution** through one interface. The host backend uses built-in SIMD FFT kernels
  (via [Google Highway](https://github.com/google/highway)) and OpenMP; the GPU backend (CUDA or
  ROCm) uses its own FFT kernels, which read and write the sparse data directly and transform the
  grid in place. Input and output may be in host or device memory, and work can be submitted
  asynchronously to a user stream.
- **MPI distribution**: the space grid is split into z-slabs and the frequencies into z-columns.
  Optional GPU-aware MPI. Transforms communicate nothing but the data itself.
- **Plans you create once and reuse**: all setup (index analysis, FFT plans, persistent buffers)
  happens at plan creation. Transforms read from and write to buffers you own.
- **Custom allocators** for host, pinned and device memory, e.g. to draw scratch memory from a pool
  shared between plans.
- **C++20 API** with exceptions and RAII, and a **C API** and a **Fortran API** with the same features
  and error codes.
- MPI and GPU support are optional at build time; `ProcessingUnit::Auto` lets the same code run
  with any build.

## Example

Both local and distributed C++ plans require an explicit `spfft::Options` argument.
A default-constructed object selects the execution backend automatically.

```cpp
#include <spfft/spfft.hpp>

#include <complex>
#include <vector>

int main() {
  const spfft::IntType dim_x = 16, dim_y = 16, dim_z = 16;
  const spfft::IntType radius = 6;

  // All frequencies inside a sphere, as (x, y, z) triplets in centered indexing.
  std::vector<spfft::IntType> indices;
  for (spfft::IntType z = -radius; z <= radius; ++z)
    for (spfft::IntType y = -radius; y <= radius; ++y)
      for (spfft::IntType x = -radius; x <= radius; ++x)
        if (x * x + y * y + z * z <= radius * radius) indices.insert(indices.end(), {x, y, z});

  // Runs on the GPU if the build supports it and one is available, otherwise on the host.
  const spfft::Options opts;

  spfft::Plan3DSparseC2C<double> plan(dim_x, dim_y, dim_z, indices, opts);

  const spfft::IntType batch_size = 1;  // number of transforms per call
  std::vector<std::complex<double>> freq(plan.sparse_buffer_size(batch_size));
  std::vector<std::complex<double>> space(plan.dense_buffer_size(batch_size));

  // Frequency -> space (unscaled), and back with 1 / (dim_x * dim_y * dim_z) scaling.
  plan.backward(batch_size, freq.data(), space.data());
  plan.forward(batch_size, space.data(), freq.data(), spfft::ScalingType::Full);
}
```

Element `i` of the sparse buffer belongs to triplet `i` of `indices`. The dense buffer is stored
row-major as `[batch][z][y][x]`, with `x` varying fastest.

The same in C:

```c
#include <spfft/spfft.h>

SpfftOptions opts = NULL;
SpfftPlan3DSparseC2CDouble plan = NULL;
const int32_t indices[] = {0, 0, 0, 1, 0, 0, 0, -1, 2};

spfft_options_create(&opts);
spfft_plan_3d_sparse_c2c_double_create(&plan, 16, 16, 16, 3, indices, opts);

/* freq and space: double arrays of 2 * n elements, with n from
   spfft_plan_3d_sparse_c2c_double_{sparse,dense}_buffer_size(plan, batch_size, &n). Complex values
   are interleaved (real, imag) pairs. */
const int32_t batch_size = 1;
spfft_plan_3d_sparse_c2c_double_backward(plan, batch_size, freq, space, SPFFT_NO_SCALING);
spfft_plan_3d_sparse_c2c_double_forward(plan, batch_size, space, freq, SPFFT_FULL_SCALING);

spfft_plan_3d_sparse_c2c_double_destroy(plan);
spfft_options_destroy(opts);
```

C functions that can fail return an `SpfftError`; see [`examples/c_api.c`](examples/c_api.c) for a complete
program with error handling.

## Applying a real field in space

Both plan types (`Plan3DSparseC2C`, `Plan3DSparseR2C`, and their C API equivalents) support a
combined backward transform, pointwise real multiplication and forward transform. The plan manages
the intermediate grid. The multiplier contains one real value per local grid point in `[z][y][x]`
order and is shared across batches.

```cpp
std::vector<double> field(plan.dense_buffer_size(1), 1.0);
std::vector<std::complex<double>> result(plan.sparse_buffer_size(batch_size));
plan.backward_multiply_forward(batch_size, freq.data(), field.data(), result.data(),
                               spfft::ScalingType::Full);
```

The three buffers must be disjoint. Scaling applies to the forward result only.
The CPU backend processes one plane per worker. The GPU backend multiplies each sample
as the forward X transform loads it.

### Benchmarking the combined call

Configure with `-DSPFFT_BUILD_BENCHMARKS=ON` and build the `bench_spfft` target.
For example, compare the two call patterns on the SIRIUS Si512 wave-function grid
using eight CPU threads or a GPU with device buffers.

```sh
bench=build/bin/bench_spfft
"$bench" --compare-product --case Si512-wf -t c2c -T 8 -w 10 -n 100
"$bench" --compare-product --case Si512-wf -t c2c --gpu -w 10 -n 100
```

Use `-t r2c` for real transforms, `-P float` for single precision, `-b 8` for eight
transforms per call (times are for the whole call) and `--json` for machine-readable results. Each pair times the combined call and a separate backward
transform, in-place multiplication and scaled forward transform. Both paths share a plan,
input coefficients and a deterministic real field. The benchmark checks the sparse outputs
before timing and alternates the execution order. GPU runs use stream 0 and wait once per
complete operation. Setup and input uploads are excluded. MPI runs use the slowest rank
for each sample. Speedup is the separate median divided by the combined median.

## Distributed transforms

A distributed plan takes a communicator and the local part of both domains:

<img src="docs/_static/distribution.svg" alt="Left, the (x, y) plane of a sphere of frequencies, each z-column colored by its rank. Right, the dense grid split into z-slabs, one per rank." width="80%" />

- **Space domain:** each rank holds `dim_z_local` consecutive z-slices of the dense grid, in rank
  order.
- **Frequency domain:** each rank holds any subset of the frequencies, as long as all frequencies
  with the same `(x, y)` (a z-column) are on the same rank.

```cpp
#include <spfft/mpi.hpp>
#include <spfft/spfft.hpp>

auto comm = spfft::mpi::make_communicator(MPI_COMM_WORLD);  // duplicates the communicator
const spfft::Options opts;
spfft::Plan3DSparseC2C<double> plan(comm, dim_x, dim_y, dim_z, dim_z_local, local_indices, opts);
plan.backward(batch_size, freq.data(), slab.data());  // collective
```

Prepare the options and local indices on every rank before entering the collective constructor.

You choose both data splits. Plan creation and transforms are collective. All ranks must call the same
transforms in the same order, with the same batch size and scaling. For performance, this is **not
checked**, and a mismatch may deadlock or give wrong results. Destroy all SpFFT objects holding a
communicator before `MPI_Finalize()`.

## Requirements

- CMake 3.24 or newer
- A C++20 compiler
- [Google Highway](https://github.com/google/highway) (downloaded automatically via `FetchContent`
  if not installed)
- Optional:
  - MPI, for distributed plans
  - OpenMP, for multi-threaded host execution (the default, see `SPFFT_THREAD_BACKEND`)
  - A Fortran 2008 compiler, for the Fortran interface
  - CUDA 12.8 or newer, or ROCm with HIP and hipRTC, for GPU execution. GPU builds need the
    NVRTC (or hipRTC) library at runtime.

## Building and installing

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSPFFT_GPU_BACKEND=CUDA
cmake --build build --parallel
cmake --install build --prefix /path/to/install
```

The repository has [CMake presets](CMakePresets.json) for common configurations: `default`,
`debug`, `static`, `no-mpi`, `cuda`, `rocm` and `ci`. They build the tests and examples:

```sh
cmake --preset default
cmake --build --preset default
ctest --preset default
```

### CMake options

| Option | Default | Description |
| --- | --- | --- |
| `SPFFT_GPU_BACKEND` | `OFF` | GPU backend: `OFF`, `CUDA` or `ROCM`. |
| `SPFFT_GPU_AOT_MIN_LENGTH` | `16` | Smallest FFT length compiled ahead of time for GPU builds. |
| `SPFFT_GPU_AOT_MAX_LENGTH` | `1024` | Largest FFT length compiled ahead of time for GPU builds. |
| `SPFFT_GPU_AOT_PRIMES` | `2;3;5` | Prime factors (up to 31) of the FFT lengths compiled ahead of time. Set to `OFF` to compile all GPU kernels at runtime. |
| `SPFFT_MPI` | `ON` | Build with MPI support (distributed plans). |
| `SPFFT_THREAD_BACKEND` | `OPENMP` | Threading of host transforms: `OPENMP`, `NATIVE` (experimental built-in thread pool) or `OFF` (single-threaded). |
| `SPFFT_FORTRAN` | `OFF` | Build the Fortran interface. |
| `SPFFT_GPU_DIRECT` | `OFF` | Use GPU-aware MPI by default for distributed GPU plans. `Options::set_gpu_direct()` overrides it per plan. |
| `BUILD_SHARED_LIBS` | `ON` | Build a shared library. |
| `SPFFT_FETCH_DEPS` | `ON` | Download missing dependencies (`Highway`, `GoogleTest`) via `FetchContent`. Set to `OFF` to disable all downloads and require `find_package()`. |
| `SPFFT_FETCH_HIGHWAY` | `ON` | Download Google Highway v1.4.0 if not found via `find_package(hwy CONFIG)` (forced `OFF` when `SPFFT_FETCH_DEPS` is `OFF`). |
| `SPFFT_FETCH_GOOGLETEST` | `ON` | Download GoogleTest v1.15.2 if not found via `find_package(GTest)` (forced `OFF` when `SPFFT_FETCH_DEPS` is `OFF`). |
| `SPFFT_MULTI_ARCH` | `ON` | Build CPU SIMD kernels for multiple fixed-width architectures with runtime dispatch via Google Highway. When `OFF`, build for a single architecture configured via `CMAKE_CXX_FLAGS`. |
| `SPFFT_BUILD_TESTS` | `OFF` | Build the tests. |
| `SPFFT_BUILD_EXAMPLES` | `OFF` | Build the examples; they run as tests if `SPFFT_BUILD_TESTS` is `ON`. |
| `SPFFT_BUILD_BENCHMARKS` | `OFF` | Build the benchmarks. |
| `SPFFT_BUILD_DOCS` | `OFF` | Add the `docs` target (requires Doxygen and Sphinx). |
| `SPFFT_INSTALL` | `ON` (top level) | Add install rules. |
| `SPFFT_WARNINGS` | `ON` (top level) | Enable compiler warnings. |

To build offline without downloading dependencies, pass `-DSPFFT_FETCH_DEPS=OFF` and point CMake
at installed packages via `CMAKE_PREFIX_PATH`, `hwy_ROOT`, or `GTest_ROOT`.

For CUDA (and ROCm on CMake 3.28 or newer), SpFFT defaults to targeting the GPUs visible
during configuration (`CMAKE_CUDA_ARCHITECTURES=native` / `CMAKE_HIP_ARCHITECTURES=native`).
When building without a GPU or targeting other machines, set the target architectures explicitly,
for example `-DCMAKE_CUDA_ARCHITECTURES="80;90"` or `-DCMAKE_HIP_ARCHITECTURES=gfx942`. Each
additional architecture increases build time and library size because common FFT lengths are
compiled ahead of time. Other lengths are compiled with NVRTC or hipRTC at plan creation.

The GPU backend computes a transform in three passes of 1D FFTs along z, y and x, each fused with
the scatter or gather of its pass: the z pass reads the sparse values and writes each stick into
its column of the dense grid (or, for distributed plans, the MPI exchange buffer), and the y and x
passes transform the grid in place. See [GPU execution](docs/concepts/gpu.md).

### Using SpFFT in a CMake project

```cmake
find_package(SpFFT 2 REQUIRED)            # or: COMPONENTS MPI
target_link_libraries(my_app PRIVATE SpFFT::spfft)
target_link_libraries(my_app PRIVATE SpFFT::mpi)  # for distributed plans
target_link_libraries(my_app PRIVATE SpFFT::fortran)  # Fortran modules (SPFFT_FORTRAN=ON)
```

SpFFT can also be included with `add_subdirectory()` or `FetchContent`, which provide the same
targets. `pkg-config` files (`spfft.pc`, and `spfft_fortran.pc` when `SPFFT_FORTRAN=ON`) are
installed as well.

### Headers

| Header | Contents |
| --- | --- |
| `<spfft/spfft.hpp>` | C++ API: plans, options, allocator, exceptions. Never includes MPI or GPU headers. |
| `<spfft/mpi.hpp>` | Communicator creation from an `MPI_Comm` (MPI builds only). |
| `<spfft/gpu.hpp>` | Query of the GPU backend, CUDA or ROCm (GPU builds only). |
| `<spfft/spfft.h>` | C API: plans, options, allocator, errors. |
| `<spfft/spfft_mpi.h>` | C API for communicators (MPI builds only). |
| `<spfft/spfft_gpu.h>` | C API for GPU options, plan queries and backend (GPU builds only). |

The Fortran modules are `spfft`, `spfft_mpi` and `spfft_gpu`.

## Examples

The programs in [`examples/`](examples/) are compiled and run as tests:

| Example | Shows |
| --- | --- |
| [`c2c_local.cpp`](examples/c2c_local.cpp) | Local complex-to-complex transform of a sphere of frequencies. |
| [`r2c_local.cpp`](examples/r2c_local.cpp) | Real-to-complex transform with Hermitian symmetry. |
| [`c2c_mpi.cpp`](examples/c2c_mpi.cpp) | Distributed transform with z-slabs and z-columns. |
| [`allocator.cpp`](examples/allocator.cpp) | A custom allocator. |
| [`c_api.c`](examples/c_api.c) | The C API with error handling. |
| [`fortran_c2c_local.f90`](examples/fortran_c2c_local.f90) | Local transform with the Fortran API. |
| [`fortran_c2c_mpi.f90`](examples/fortran_c2c_mpi.f90) | Distributed transform with the Fortran API. |

## Documentation

The documentation is available at
[spfft.readthedocs.io](https://spfft.readthedocs.io/en/latest/). It covers the transform
definitions, index formats, data layout, real-to-complex transforms, MPI distribution, GPU streams,
memory and errors, and has the full C++, C and Fortran API reference. The sources are in
[`docs/`](docs/); see [`docs/README.md`](docs/README.md) to build it locally.

## Migrating from SpFFT 1.x

SpFFT 2 is a new API. A 1.x `Transform` becomes a `Plan3DSparseC2C` or `Plan3DSparseR2C`
(`backward()` and `forward()` keep their names), and settings such as the processing unit and
thread count move to `spfft::Options`. The transforms themselves are the same. See the
[migration guide](docs/migration-v1.md).

## License

SpFFT is distributed under the [BSD 3-Clause License](LICENSE).

## Acknowledgements

This work was supported by:

| ![ethz](docs/images/logo_ethz.png) | [**Swiss Federal Institute of Technology in Zurich**](https://www.ethz.ch/) |
| :---: | :---: |
| ![cscs](docs/images/logo_cscs.png) | [**Swiss National Supercomputing Centre**](https://www.cscs.ch/) |
| ![max](docs/images/logo_max.png) | [**MAterials design at the eXascale**](http://www.max-centre.eu) <br> (Horizon2020, grant agreement MaX CoE, No. 824143) |
