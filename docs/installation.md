# Installation

## Requirements

- CMake 3.24 or newer
- A C++20 compiler
- [FFTW 3](https://www.fftw.org/), single and double precision (`fftw3` and `fftw3f`)
- Optional:
  - MPI, for distributed plans
  - OpenMP, for multi-threaded host execution
  - CUDA 12.6 or newer, or ROCm (HIP and hipRTC), for GPU execution.
    [VkFFT](https://github.com/DTolm/VkFFT) is downloaded automatically if it is not found. CUDA
    builds need the shared cuFFT, nvJitLink and NVRTC libraries at runtime.

## Building

```console
$ cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSPFFT_GPU_BACKEND=CUDA
$ cmake --build build --parallel
$ cmake --install build --prefix /path/to/install
```

The repository also has [CMake presets](https://cmake.org/cmake/help/latest/manual/cmake-presets.7.html)
for common configurations: `default`, `debug`, `static`, `no-mpi`, `cuda`, `rocm` and `ci`.

```console
$ cmake --preset cuda
$ cmake --build --preset cuda
$ ctest --preset cuda
```

### Options

| Option | Default | Description |
| --- | --- | --- |
| `SPFFT_GPU_BACKEND` | `OFF` | GPU backend: `OFF`, `CUDA` or `ROCM`. |
| `SPFFT_MPI` | `ON` | Build with MPI support (distributed plans). |
| `SPFFT_OMP` | `ON` | Build with OpenMP support (multi-threaded host execution). |
| `SPFFT_GPU_DIRECT` | `OFF` | Use GPU-aware MPI by default for distributed GPU plans. |
| `BUILD_SHARED_LIBS` | `ON` | Build a shared library. |
| `SPFFT_FETCH_DEPS` | `ON` | Download missing dependencies (`VkFFT`, `GoogleTest`) via `FetchContent`. Set to `OFF` to disable all downloads and require `find_package()`. |
| `SPFFT_FETCH_VKFFT` | `ON` | Download VkFFT v1.3.4 if not found via `find_package(VkFFT)` (forced `OFF` when `SPFFT_FETCH_DEPS` is `OFF`). |
| `SPFFT_FETCH_GOOGLETEST` | `ON` | Download GoogleTest v1.15.2 if not found via `find_package(GTest)` (forced `OFF` when `SPFFT_FETCH_DEPS` is `OFF`). |
| `SPFFT_BUILD_TESTS` | `OFF` | Build the tests. |
| `SPFFT_BUILD_EXAMPLES` | `OFF` | Build the [examples](examples/c2c_local.md). They run as tests if `SPFFT_BUILD_TESTS` is also `ON`. |
| `SPFFT_BUILD_BENCHMARKS` | `OFF` | Build the benchmarks. |
| `SPFFT_BUILD_DOCS` | `OFF` | Add the `docs` target, which builds this documentation. |
| `SPFFT_INSTALL` | `ON` (top level) | Add install rules. |
| `SPFFT_WARNINGS` | `ON` (top level) | Enable compiler warnings. |

To build offline without downloading dependencies, pass `-DSPFFT_FETCH_DEPS=OFF` and point CMake
at installed packages via `CMAKE_PREFIX_PATH`, `VkFFT_ROOT`, or `GTest_ROOT`.

For CUDA, `CMAKE_CUDA_ARCHITECTURES` defaults to `all-major`. Only a small part of the library is
compiled ahead of time (VkFFT compiles its kernels at runtime with NVRTC, cuFFT links its
callbacks at plan creation), so this costs little build time. The `cuda` preset uses `native`
instead.

## Using SpFFT from CMake

An installed SpFFT provides a CMake package:

```cmake
find_package(SpFFT 2 REQUIRED)
target_link_libraries(my_app PRIVATE SpFFT::spfft)

# For distributed plans (<spfft/mpi.hpp> or <spfft/spfft_mpi.h>):
target_link_libraries(my_app PRIVATE SpFFT::mpi)
```

The package sets `SpFFT_MPI`, `SpFFT_OMP`, `SpFFT_GPU`, `SpFFT_CUDA` and `SpFFT_ROCM` to describe
the installed build. Use components to require a feature:

```cmake
find_package(SpFFT 2 REQUIRED COMPONENTS MPI)
```

SpFFT can also be added with `add_subdirectory()` or
[FetchContent](https://cmake.org/cmake/help/latest/module/FetchContent.html), which provide the
same targets.

A `pkg-config` file (`spfft.pc`) is installed as well.

## Headers

| Header | Contents |
| --- | --- |
| `<spfft/spfft.hpp>` | C++ API: plans, options, allocator, exceptions. Never includes MPI or GPU headers. |
| `<spfft/mpi.hpp>` | `spfft::mpi::make_communicator()`. Only installed in builds with MPI. |
| `<spfft/gpu.hpp>` | GPU options (device, stream, GPU-aware MPI) and plan queries. Only installed in builds with GPU support. |
| `<spfft/spfft.h>` | C API. |
| `<spfft/spfft_mpi.h>` | C API for communicators. Only installed in builds with MPI. |
| `<spfft/spfft_gpu.h>` | C API for GPU options. Only installed in builds with GPU support. |

Including a feature header from a build without that feature fails at compile time. Code that
should work with any build can check the features at runtime with `spfft::has_mpi()` and
`spfft::has_gpu()`, and select the processing unit with `spfft::ProcessingUnit::Auto`.
