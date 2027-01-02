# Installation

## Requirements

- CMake 3.24 or newer
- A C++20 compiler
- [Google Highway](https://github.com/google/highway) (downloaded automatically via `FetchContent`
  if not installed)
- Optional:
  - MPI, for distributed plans
  - OpenMP, for multi-threaded host execution (the default, see [Threading](#threading))
  - A Fortran 2008 compiler, for the Fortran interface
  - CUDA 12.8 or newer, or ROCm (HIP and hipRTC), for GPU execution. GPU builds need the NVRTC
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
| `SPFFT_GPU_AOT_MIN_LENGTH` | `16` | Smallest FFT length compiled ahead of time for GPU builds. |
| `SPFFT_GPU_AOT_MAX_LENGTH` | `1024` | Largest FFT length compiled ahead of time for GPU builds. |
| `SPFFT_GPU_AOT_PRIMES` | `2;3;5` | Semicolon-separated prime factors (up to 31). All lengths in the range above without any other prime factor are compiled ahead of time. Set to an empty string or `OFF` to compile all GPU kernels at runtime. |
| `SPFFT_MPI` | `ON` | Build with MPI support (distributed plans). |
| `SPFFT_THREAD_BACKEND` | `OPENMP` | Threading of host transforms: `OPENMP`, `NATIVE` or `OFF` (single-threaded). See [Threading](#threading). |
| `SPFFT_FORTRAN` | `OFF` | Build the [Fortran interface](api/fortran.md). |
| `SPFFT_GPU_DIRECT` | `OFF` | Use GPU-aware MPI by default for distributed GPU plans. `Options::set_gpu_direct()` overrides it per plan. |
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

For CUDA (and ROCm on CMake 3.28 or newer), SpFFT defaults to targeting the GPUs visible during
configuration (`CMAKE_CUDA_ARCHITECTURES=native` / `CMAKE_HIP_ARCHITECTURES=native`). When
building without a GPU or targeting other machines, set the target architectures explicitly, for
example `-DCMAKE_CUDA_ARCHITECTURES="80;90"` or `-DCMAKE_HIP_ARCHITECTURES=gfx942`. Each
additional architecture increases build time and library size because the FFT lengths
selected by the `SPFFT_GPU_AOT_*` options are compiled ahead of time. Other lengths are compiled
with NVRTC or hipRTC at plan creation.

The defaults select 76 lengths. To reduce build time and library size, narrow the range or the prime
factors: for example, `-DSPFFT_GPU_AOT_PRIMES=2` compiles only the powers of two from 16 to 1024, and
`-DSPFFT_GPU_AOT_PRIMES=OFF` disables ahead-of-time compilation. Conversely,
`-DSPFFT_GPU_AOT_PRIMES="2;3;5;7"` adds the lengths with a factor of 7, for a total of 130.

### Threading

Host transforms use OpenMP by default. Where OpenMP is not available, for example with AppleClang,
`-DSPFFT_THREAD_BACKEND=NATIVE` selects a built-in thread pool instead. It is experimental and
differs from OpenMP:

- Plans without a thread count set through `Options::set_num_threads()` use all CPUs available to the
  process. `OMP_NUM_THREADS` and the other `OMP_*` variables have no effect.
- All plans share the threads. They are created with the first plan that uses more than one thread and
  end with the last one, so keep one such plan alive if you repeatedly create and destroy plans.
- If plans execute concurrently, a transform may run with fewer threads than requested.
- Idle threads wait actively for 2 ms before they sleep. An application that uses OpenMP itself should
  prefer the `OPENMP` backend, since the threads of both would compete for the CPUs.

## Using SpFFT from CMake

An installed SpFFT provides a CMake package:

```cmake
find_package(SpFFT 2 REQUIRED)
target_link_libraries(my_app PRIVATE SpFFT::spfft)

# For distributed plans (<spfft/mpi.hpp> or <spfft/spfft_mpi.h>):
target_link_libraries(my_app PRIVATE SpFFT::mpi)
```

The package sets `SPFFT_MPI`, `SPFFT_OMP`, `SPFFT_NATIVE_THREADS`, `SPFFT_GPU`, `SPFFT_CUDA`,
`SPFFT_ROCM`, `SPFFT_GPU_DIRECT`, `SPFFT_MULTI_ARCH`, `SPFFT_FORTRAN` and `SPFFT_STATIC` to describe the
installed build. Use components (`MPI`, `OMP`, `GPU`, `CUDA`, `ROCM`, `FORTRAN`) to require a
feature:

```cmake
find_package(SpFFT 2 REQUIRED COMPONENTS MPI)
```

SpFFT can also be added with `add_subdirectory()` or
[FetchContent](https://cmake.org/cmake/help/latest/module/FetchContent.html), which provide the
same targets.

SpFFT is a shared library by default. To build only SpFFT as a static library, set
`BUILD_SHARED_LIBS` in a [`block()`](https://cmake.org/cmake/help/latest/command/block.html) (CMake
3.25 or newer) or a function:

```cmake
block()
  set(BUILD_SHARED_LIBS OFF)
  add_subdirectory(SpFFT)
endblock()

target_link_libraries(my_app PRIVATE SpFFT::spfft)
```

A static SpFFT can be linked into shared libraries, because it is compiled as position-independent
code unless `CMAKE_POSITION_INDEPENDENT_CODE` is `OFF`.

A `pkg-config` file (`spfft.pc`) is installed as well.

## Using SpFFT from Fortran

Builds with `SPFFT_FORTRAN=ON` provide the target `SpFFT::fortran`, with the modules `spfft`,
`spfft_mpi` (builds with MPI) and `spfft_gpu` (builds with GPU support):

```cmake
find_package(SpFFT 2 REQUIRED COMPONENTS FORTRAN)
target_link_libraries(my_app PRIVATE SpFFT::fortran)
```

Linking a static SpFFT also requires the C++ runtime, so the project must enable `CXX` as well. For
`pkg-config`, use `spfft_fortran.pc`.

Fortran module files work only with the compiler that created them, and sometimes only with the same
version. Build SpFFT with the Fortran compiler of the application, or compile the module sources
installed in `share/spfft/fortran` as part of the application and link `SpFFT::spfft`.

```{note}
The modules are valid Fortran 2008. However, with `-std=f2008`, gfortran warns in procedures with
local variables of the SpFFT types that "the structure constructor has been finalized". The warning
is harmless, as only an empty object is finalized, but it is an error with `-Werror`. Use
`-std=f2018` or the default `-std=gnu` to avoid it.
```

## Headers

| Header | Contents |
| --- | --- |
| `<spfft/spfft.hpp>` | C++ API: plans, options, allocator, exceptions. Never includes MPI or GPU headers. |
| `<spfft/mpi.hpp>` | `spfft::mpi::make_communicator()`. Only installed in builds with MPI. |
| `<spfft/gpu.hpp>` | Query of the GPU backend (CUDA or ROCm). Only installed in builds with GPU support. |
| `<spfft/spfft.h>` | C API. |
| `<spfft/spfft_mpi.h>` | C API for communicators. Only installed in builds with MPI. |
| `<spfft/spfft_gpu.h>` | C API for GPU options, plan queries and backend. Only installed in builds with GPU support. |

Including a feature header from a build without that feature fails at compile time. Code that
should work with any build can check the features at runtime with `spfft::has_mpi()`,
`spfft::has_gpu()`, and `spfft::has_gpu_device()`, and select the processing unit with
`spfft::ProcessingUnit::Auto`.
