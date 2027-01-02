# Errors

## C++: exceptions

The C++ API reports errors by throwing exceptions derived from `spfft::GenericError`, which derives
from `std::runtime_error`. Each exception type corresponds to an error code of the C API, returned
by `error_code()`:

| Exception | Error code | Raised when |
| --- | --- | --- |
| `GenericError` | `SPFFT_GENERIC_ERROR` | Base class of all SpFFT exceptions. |
| `InputError` | `SPFFT_INPUT_ERROR` | A parameter or index is invalid. |
| `MemoryAllocError` | `SPFFT_MEMORY_ALLOC_ERROR` | An allocation failed. |
| `NotImplementedError` | `SPFFT_NOT_IMPLEMENTED_ERROR` | A feature is missing from this build, e.g. `ProcessingUnit::GPU` without GPU support. |
| `MPIError` | `SPFFT_MPI_ERROR` | MPI is not initialized, or an MPI call failed and [MPI returned the error](#mpi-errors). |
| `GPUError` | `SPFFT_GPU_ERROR` | A GPU runtime call failed. |
| `GPUFFTError` | `SPFFT_GPU_FFT_ERROR` | Runtime compilation of GPU FFT kernels failed. Derives from `GPUError`. |
| `InternalError` | `SPFFT_INTERNAL_ERROR` | An internal error occurred. Please report it. |

Each function's reference documentation lists the exceptions it can throw. Functions marked
`noexcept` never throw.

```cpp
try {
  const spfft::Options opts;
  spfft::Plan3DSparseC2C<double> plan(dim_x, dim_y, dim_z, indices, opts);
  // ...
} catch (const spfft::InputError& e) {
  // invalid parameters
} catch (const spfft::GenericError& e) {
  std::fprintf(stderr, "SpFFT error %d: %s\n", static_cast<int>(e.error_code()), e.what());
}
```

## C: error codes

C functions that can fail return an `SpfftError`. `SPFFT_SUCCESS` (0) means success.
`spfft_error_string()` returns a short description of a code. After a failed call,
`spfft_last_error_message()` returns the detailed message, until the next successful call on the same
thread clears it:

```{literalinclude} ../../examples/c_api.c
:language: c
:start-after: "/* [error-check] */"
:end-before: "/* [error-check] */"
```

C functions never throw; exceptions are converted to error codes at the API boundary (an unexpected
non-SpFFT exception maps to `SPFFT_UNKNOWN_ERROR`).

## Fortran: optional error codes

Procedures of the Fortran API have an optional last argument `ierr` for the error code. Without it,
an error is printed and stops the program. With it, the program can handle the error itself:

```{literalinclude} ../../examples/fortran_c2c_local.f90
:language: fortran
:start-after: "! [create-plan]"
:end-before: "! [create-plan]"
:dedent: 2
```

## MPI errors

By default, MPI ends the program when one of its calls fails, before SpFFT can report the error. To
get an `MPIError` (`SPFFT_MPI_ERROR` in C and Fortran) instead, set the error handler
`MPI_ERRORS_RETURN` on your communicator with `MPI_Comm_set_errhandler()` **before** you create the
SpFFT communicator from it. SpFFT works on a duplicate, which inherits the error handler.

## Distributed plans

### Plan creation

If creating a distributed plan fails on one rank, it fails on all ranks, so no rank is left blocked
in a collective MPI call:

- the failing rank throws its own exception;
- the other ranks throw an exception **of the same type** whose message names the failing rank.

In the C API, all ranks return the same error code. A failed plan creation does not create a plan
on any rank, so the error can be handled consistently, e.g. by retrying with different
parameters or by aborting.

### Transforms

Transforms do **not** check for errors on other ranks, since this would require additional
communication in every call. Each rank validates its own arguments, and an error is only reported on
the rank where it occurs. The other ranks may then wait forever for its data.

```{warning}
All ranks must call the same transforms in the same order, with the same `batch_size` and `scaling`.
This is not checked. A mismatch is undefined behavior: ranks may deadlock or compute wrong results.
```

After an error in a transform on some ranks only, the ranks are out of step. The plan, and all other
plans sharing its communicator, must not be used for further transforms. Since other ranks may be
blocked, typically the only option is to end the program with `MPI_Abort()`.
