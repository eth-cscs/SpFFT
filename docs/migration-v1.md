# Migrating from SpFFT 1.x

SpFFT 2 is a new API: it requires C++20, separates plan types and moves configuration into
`spfft::Options`. The transforms themselves are the same. A 1.x `Transform` becomes a
`Plan3DSparseC2C` or `Plan3DSparseR2C`, whose `backward()` and `forward()` keep their names and
exponent signs.

## Equivalents

| SpFFT 1.x | SpFFT 2 |
| --- | --- |
| `spfft::Transform` / `spfft::TransformFloat` | `spfft::Plan3DSparseC2C<double>` / `<float>`, `spfft::Plan3DSparseR2C<double>` / `<float>` |
| `SPFFT_TRANS_C2C` / `SPFFT_TRANS_R2C` | the plan class |
| `transform.backward(input, output)` | `plan.backward(batch_size, input, output)` |
| `transform.forward(input, output, scaling)` | `plan.forward(batch_size, input, output, scaling)` |
| `SPFFT_INDEX_TRIPLETS` | always `(x, y, z)` triplets |
| `maxNumThreads` argument | `Options::set_num_threads()` |
| `SPFFT_PU_HOST` / `SPFFT_PU_GPU` argument | `Options::set_processing_unit()`, which also accepts `ProcessingUnit::Auto` |
| `MPI_Comm` argument | `spfft::Communicator` from `spfft::mpi::make_communicator()` |
| exchange type (`SPFFT_EXCH_*`) | none: SpFFT chooses the communication scheme |
| `localZLength` | `dim_z_local` |
| `const T*` / `T*` with interleaved complex values | `const std::complex<T>*` / `std::complex<T>*` |
| `spfft::Grid` for shared memory between transforms | a shared `spfft::Allocator` (see [Memory and allocators](concepts/memory.md)) |

## Example

```cpp
// SpFFT 1.x
spfft::Transform transform(num_threads, SPFFT_PU_HOST, SPFFT_TRANS_C2C, dim_x, dim_y, dim_z,
                           num_elements, SPFFT_INDEX_TRIPLETS, indices.data());
transform.backward(reinterpret_cast<const double*>(freq), reinterpret_cast<double*>(space));
transform.forward(reinterpret_cast<const double*>(space), reinterpret_cast<double*>(freq),
                  SPFFT_FULL_SCALING);
```

```cpp
// SpFFT 2
spfft::Options opts;
opts.set_processing_unit(spfft::ProcessingUnit::Host).set_num_threads(num_threads);

spfft::Plan3DSparseC2C<double> plan(dim_x, dim_y, dim_z, indices, opts);
plan.backward(/*batch_size=*/1, freq, space);
plan.forward(/*batch_size=*/1, space, freq, spfft::ScalingType::Full);
```

## Fortran

The Fortran module is still called `spfft`, but has derived types instead of C pointers. It is built
with `SPFFT_FORTRAN=ON`; see the [Fortran API](api/fortran.md).

| SpFFT 1.x | SpFFT 2 |
| --- | --- |
| `type(c_ptr)` transform handle | `type(spfft_plan_c2c_double)` and the other plan types |
| `errorCode = spfft_transform_create_independent(...)` | `call plan%create(..., ierr=ierr)` |
| `errorCode = spfft_transform_backward_ptr(transform, input, output)` | `call plan%backward(batch_size, input, output)` |
| space domain pointer from `spfft_transform_get_space_domain()` | an array that you allocate |
| `spfft_grid_create_distributed(..., comm, ...)` | `spfft_mpi_comm_create()` from the module `spfft_mpi` |

## CMake options

`SPFFT_MPI`, `SPFFT_FORTRAN`, `SPFFT_GPU_BACKEND` and `SPFFT_BUILD_TESTS` keep their
names and defaults. These options changed; setting a removed one prints a warning and has no other
effect:

| SpFFT 1.x | SpFFT 2 |
| --- | --- |
| `SPFFT_OMP` | `SPFFT_THREAD_BACKEND`: `OPENMP` (default) for `ON` and `OFF` for `OFF`. `SPFFT_OMP` still works, but is deprecated |
| `SPFFT_STATIC=ON` | `BUILD_SHARED_LIBS=OFF` |
| `SPFFT_SINGLE_PRECISION` | none: single precision is always available |
| `SPFFT_FFTW_LIB` | none: the host FFT is built in, no FFTW library is needed |
| `SPFFT_BUNDLED_LIBS` | `SPFFT_FETCH_DEPS`, which also covers Highway, a dependency of the library itself |
| `SPFFT_BUNDLED_GOOGLETEST` | `SPFFT_FETCH_GOOGLETEST` |
| `SPFFT_BUNDLED_JSON`, `SPFFT_BUNDLED_CLI11` | none: no longer used |
| `SPFFT_GPU_DIRECT` | same name and default (`OFF`), but only sets the default for `Options::set_gpu_direct()` |
| `SPFFT_INSTALL` | same name, but `OFF` by default when SpFFT is a subproject |

As in 1.x, SpFFT is a shared library by default, also as a subproject, and `find_package(SpFFT)` sets
variables such as `SPFFT_MPI` and `SPFFT_OMP` that describe the build. See
[Installation](installation.md#options) for all options.

## Other changes

- **Batches.** Every call executes `batch_size` transforms with the same plan; see
  [Transforms](concepts/transforms.md#batches).
- **Scaling** is available for both directions.
- **Buffers** are always yours: transforms read from and write to the buffers you pass, which on a
  GPU can be in host or device memory. See [GPU execution](concepts/gpu.md).
- **Errors on one MPI rank** during plan creation are reported on all ranks. Transforms only report
  them on the failing rank; see [Errors](concepts/errors.md#distributed-plans).
- **MPI** support lives in a separate header (`<spfft/mpi.hpp>`), and GPU streams are passed as
  opaque pointers, so `<spfft/spfft.hpp>` never pulls in MPI or GPU headers.
