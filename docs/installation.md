# Installation

## Requirements

- CMake 3.24 or newer
- A C++20 compiler
- [FFTW 3](https://www.fftw.org/), single and double precision (`fftw3` and `fftw3f`), or the
  FFTW3 interface of [Intel oneMKL](https://www.intel.com/content/www/us/en/developer/tools/oneapi/onemkl.html)
- Optional:
  - MPI, for distributed plans
  - OpenMP, for multi-threaded host execution
  - CUDA 12.0 or newer, or ROCm (HIP and hipRTC), for GPU execution. GPU builds need the NVRTC
    (or hipRTC) library at runtime.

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
| `SPFFT_FFTW_PROVIDER` | `FFTW` | Library providing the FFTW3 interface of the host backend: `FFTW` or `MKL` (see [below](#intel-onemkl)). |
| `SPFFT_MPI` | `ON` | Build with MPI support (distributed plans). |
| `SPFFT_OMP` | `ON` | Build with OpenMP support (multi-threaded host execution). |
| `SPFFT_GPU_DIRECT` | `ON` | Use GPU-aware MPI by default for distributed GPU plans. |
| `BUILD_SHARED_LIBS` | `ON` | Build a shared library. |
| `SPFFT_FETCH_DEPS` | `ON` | Download missing dependencies (`Highway`, `GoogleTest`) via `FetchContent`. Set to `OFF` to disable all downloads and require `find_package()`. |
| `SPFFT_FETCH_HIGHWAY` | `ON` | Download Google Highway v1.4.0 if not found via `find_package(hwy CONFIG)` (forced `OFF` when `SPFFT_FETCH_DEPS` is `OFF`). |
| `SPFFT_FETCH_GOOGLETEST` | `ON` | Download GoogleTest v1.15.2 if not found via `find_package(GTest)` (forced `OFF` when `SPFFT_FETCH_DEPS` is `OFF`). |
| `SPFFT_BUILD_TESTS` | `OFF` | Build the tests. |
| `SPFFT_BUILD_EXAMPLES` | `OFF` | Build the [examples](examples/c2c_local.md). They run as tests if `SPFFT_BUILD_TESTS` is also `ON`. |
| `SPFFT_BUILD_BENCHMARKS` | `OFF` | Build the benchmarks. |
| `SPFFT_BUILD_DOCS` | `OFF` | Add the `docs` target, which builds this documentation. |
| `SPFFT_INSTALL` | `ON` (top level) | Add install rules. |
| `SPFFT_WARNINGS` | `ON` (top level) | Enable compiler warnings. |
| `SPFFT_MULTI_ARCH` | `ON` | Build CPU SIMD kernels for multiple fixed-width architectures with runtime dispatch via Google Highway. When `OFF`, build for a single architecture configured via `CMAKE_CXX_FLAGS` (e.g., `-march=native`). |

To build offline without downloading dependencies, pass `-DSPFFT_FETCH_DEPS=OFF` and point CMake
at installed packages via `CMAKE_PREFIX_PATH`, `hwy_ROOT`, or `GTest_ROOT`.

For CUDA, SpFFT defaults to `CMAKE_CUDA_ARCHITECTURES=native`, targeting the GPUs visible
during configuration. When building without a GPU or targeting other machines, set the target
architectures explicitly, for example `-DCMAKE_CUDA_ARCHITECTURES="80;90"`. Each additional
architecture increases build time and library size because common FFT lengths are compiled
ahead of time. Other lengths are compiled with NVRTC at plan creation.

### Intel oneMKL

With `-DSPFFT_FFTW_PROVIDER=MKL`, the host backend uses the FFTW3 interface of Intel oneMKL
instead of FFTW. SpFFT finds oneMKL through its CMake package (`MKLConfig.cmake`): point CMake at
it with `MKL_DIR`, `MKL_ROOT` or the `MKLROOT` environment variable (set by oneMKL's `vars.sh`).

```console
$ cmake -S . -B build -DSPFFT_FFTW_PROVIDER=MKL -DMKL_ROOT=/opt/intel/oneapi/mkl/latest
```

SpFFT threads the host transforms itself with OpenMP, so it links the sequential threading layer
of oneMKL (`MKL_THREADING=sequential`) and its 32-bit integer interface (`MKL_INTERFACE=lp64`) by
default. Both can be overridden with the variables of `MKLConfig.cmake`. Whatever layer is linked,
SpFFT runs its FFTs single-threaded in each of its threads (`mkl_set_num_threads_local(1)`, restored
afterwards), so an application can use a threaded MKL layer for other functions, such as BLAS.

An application that links a threaded MKL layer should build SpFFT with the same layer, so that only
one layer is loaded, and choose the layer that matches the OpenMP runtime of the compiler:
`MKL_THREADING=gnu_thread` with GCC, `intel_thread` with Intel compilers. With `intel_thread` and
GCC, the process loads two OpenMP runtimes, and SpFFT's threads can end up sharing a single core
when thread binding is enabled (`OMP_PROC_BIND`).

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
