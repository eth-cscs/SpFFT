# Fortran API

```fortran
use spfft      ! plans, options, communicator type, errors
use spfft_mpi  ! builds with MPI only
use spfft_gpu  ! builds with GPU support only
```

The Fortran modules are a thin layer on top of the [C API](c.md) with the same features. They are
built with `SPFFT_FORTRAN=ON`; see [Installation](../installation.md#using-spfft-from-fortran).

```{literalinclude} ../../examples/fortran_c2c_local.f90
:language: fortran
:start-after: "! [execute]"
:end-before: "! [execute]"
:dedent: 2
```

## Conventions

- **Arrays** are contiguous and may have any rank. The dense grid has the natural Fortran order
  `(dim_x, dim_y, dim_z_local, batch_size)`, the sparse values `(num_local_elements, batch_size)`.
  Sizes are not checked.
- **Indices** are an `integer(c_int32_t)` array of shape `(3, n)` with one `(x, y, z)` triplet per
  column. They are [frequencies](../concepts/indexing.md), not array subscripts, so they start at 0
  and may be negative.
- **Errors.** Every procedure that can fail has an optional last argument `ierr`, which is set to an
  error code such as `SPFFT_SUCCESS` or `SPFFT_INPUT_ERROR`. Without `ierr`, an error is printed and
  stops the program with `error stop`.
- **Lifetime.** Plans, options and communicators release their resources when they are finalized,
  e.g. as local variables at the end of a procedure, or by calling `destroy()`. Fortran does not
  finalize variables of the main program and of modules at the end of the program, so call
  `destroy()` for them. Communicators and distributed plans must be destroyed before `MPI_Finalize`.
- **No copies.** Assigning an object that holds a handle stops the program. To move the handle, use
  `call b%adopt_c_handle(a%release_c_handle())`.

## Plans

The plan types are `spfft_plan_c2c_float`, `spfft_plan_c2c_double`, `spfft_plan_r2c_float` and
`spfft_plan_r2c_double`. All have the same procedures. Arguments in brackets are optional.

| Procedure | Description |
| --- | --- |
| `create(dim_x, dim_y, dim_z, indices [, opts, ierr])` | Create a local plan. |
| `create_distributed(comm, dim_x, dim_y, dim_z, dim_z_local, indices [, opts, ierr])` | Create a [distributed plan](../concepts/distribution.md). |
| `destroy([ierr])` | Release the plan. |
| `backward(batch_size, input, output [, scaling, ierr])` | Transform from sparse frequencies to the dense grid. |
| `forward(batch_size, input, output [, scaling, ierr])` | Transform from the dense grid to sparse frequencies. |
| `backward_multiply_forward(batch_size, input, multiplier, output [, scaling, ierr])` | Backward transform, multiplication by a real field and forward transform. |

`batch_size` is the number of transforms of the call. `scaling` is `SPFFT_NO_SCALING` (default) or `SPFFT_FULL_SCALING`.

The variants `backward_ptr`, `forward_ptr` and `backward_multiply_forward_ptr` take addresses of type
`c_ptr` instead of arrays, for example of GPU memory.

These functions return the properties of a plan, with an optional argument `ierr`: `dim_x`,
`dim_y`, `dim_z`, `dim_z_local`, `local_z_offset`, `num_local_elements`, `num_global_elements`,
`processing_unit` and `num_threads`. `dense_buffer_size(batch_size [, ierr])` and
`sparse_buffer_size(batch_size [, ierr])` return the number of elements of the buffers. The local slice `k` of a distributed plan, counted from 1, is the global slice
`local_z_offset() + k`.

`get_communicator(comm, has_value [, ierr])` returns the communicator of a distributed plan.

## Options

Call `create()` on an `spfft_options` object before changing settings. Plans created without `opts`
use the defaults.

| Procedure | Description |
| --- | --- |
| `create([ierr])`, `destroy([ierr])` | Create default options, release them. |
| `set_processing_unit(processing_unit [, ierr])` | `SPFFT_PU_AUTO`, `SPFFT_PU_HOST` or `SPFFT_PU_GPU`. |
| `processing_unit([ierr])` | Return the processing unit. |
| `set_num_threads(num_threads [, ierr])`, `clear_num_threads([ierr])` | Number of CPU threads. |
| `get_num_threads(num_threads, has_value [, ierr])` | Get the number of CPU threads. |
| `set_allocator(allocate_fn, deallocate_fn [, user_data, ierr])`, `clear_allocator([ierr])` | [Custom allocator](../concepts/memory.md), with the interfaces `spfft_alloc_func` and `spfft_dealloc_func` and memory-type constants `SPFFT_MEM_HOST`, `SPFFT_MEM_PINNED` and `SPFFT_MEM_GPU`. |
| `get_allocator(allocate_fn, deallocate_fn, user_data, has_value [, ierr])` | Get the custom allocator. |

## MPI

The module `spfft_mpi` creates `spfft_comm` objects from the integer handle of an MPI communicator:
the handle itself with the `mpi` module, or its component `mpi_val` with the `mpi_f08` module.

```{literalinclude} ../../examples/fortran_c2c_mpi.f90
:language: fortran
:start-after: "! [communicator]"
:end-before: "! [communicator]"
:dedent: 4
```

| Procedure | Description |
| --- | --- |
| `spfft_mpi_comm_create(comm, mpi_comm [, ierr])` | Create `comm` from a duplicate of `mpi_comm`. Collective. |
| `spfft_mpi_comm_native_handle(comm, mpi_comm [, ierr])` | Get the MPI communicator, which remains owned by `comm`. |
| `comm%rank([ierr])`, `comm%size([ierr])` | Rank of the process and number of processes. |
| `comm%destroy([ierr])` | Release the communicator. Plans created with it stay valid. |

## GPU

The module `spfft_gpu` has the [GPU options](../concepts/gpu.md) and plan queries. Streams are of
type `c_ptr`. The getters set `has_value` to `.false.` if there is no value.

| Procedure | Description |
| --- | --- |
| `spfft_gpu_backend()` | `SPFFT_GPU_BACKEND_CUDA` or `SPFFT_GPU_BACKEND_ROCM`. |
| `spfft_gpu_options_set_device_id(opts, device_id [, ierr])` | Set the GPU device. |
| `spfft_gpu_options_set_stream(opts, stream [, ierr])` | Set the GPU stream for asynchronous execution. |
| `spfft_gpu_options_set_gpu_direct(opts, enable [, ierr])` | Enable or disable GPU-aware MPI. |
| `spfft_gpu_options_clear_<setting>(opts [, ierr])` | Revert `device_id`, `stream` or `gpu_direct` to the default. |
| `spfft_gpu_options_<setting>(opts, value, has_value [, ierr])` | Get a setting. |
| `spfft_gpu_plan_<setting>(plan, value, has_value [, ierr])` | Get the value used by a plan. |

## Library and errors

| Function | Description |
| --- | --- |
| `spfft_version()` | Library version (`type(spfft_version_type)`), with the components `major`, `minor` and `patch`. |
| `spfft_has_mpi()`, `spfft_has_gpu()`, `spfft_has_gpu_device()` | Features of the library, and whether a GPU is available. |
| `spfft_error_string(err)` | Short description of an error code. |
| `spfft_last_error_message()` | Detailed message of the last SpFFT call on the calling thread. |

## C handles

For code that mixes Fortran and C, plans, options and communicators have the procedures `c_handle()`
(returns the C handle), `adopt_c_handle(handle)` (takes ownership of a C handle) and
`release_c_handle()` (returns the C handle and gives up its ownership).
