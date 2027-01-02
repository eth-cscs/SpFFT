# C API

```c
#include <spfft/spfft.h>      /* plans, options, allocator, errors */
#include <spfft/spfft_mpi.h>  /* builds with MPI only */
#include <spfft/spfft_gpu.h>  /* builds with GPU support only */
```

The C API has the same features as the C++ API.

- **Handles.** Plans, options and communicators are opaque handles. Create them with the
  `_create` function and release them with the matching `_destroy` function. Destroying a `NULL`
  handle does nothing. On failure, a `_create` function sets the handle to `NULL`.
- **Errors.** Functions that can fail return an `SpfftError`. See [Errors](../concepts/errors.md).
- **Naming.** Plan functions are named `spfft_plan_3d_sparse_<type>_<precision>_<operation>`, with
  `<type>` one of `c2c` and `r2c` and `<precision>` one of `float` and `double`, e.g.
  `spfft_plan_3d_sparse_r2c_double_backward()`. The four variants have the same functions.
- **Complex values** are interleaved `(real, imag)` pairs; see [Data layout](../concepts/layout.md#c-api).
- **Options** may be `NULL` at plan creation to use the defaults. Getters of optional settings
  have a `has_value` output, set to 1 if the setting is configured and 0 otherwise.

The C API never throws: exceptions are converted to error codes at the API boundary.

## Plans and options

```{doxygenfile} spfft.h
```

## MPI

```{doxygenfile} spfft_mpi.h
```

## GPU

```{doxygenfile} spfft_gpu.h
```

## Errors

```{doxygenfile} errors.h
```

## Enumerations

```{doxygenfile} enums.h
```
