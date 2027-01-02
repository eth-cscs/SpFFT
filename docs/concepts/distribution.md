# MPI distribution

A distributed plan splits both domains over the ranks of an MPI communicator:

- **Space domain: z-slabs.** Each rank holds `dim_z_local` consecutive z-slices of the dense grid,
  starting at global slice `local_z_offset()`. The slabs are in rank order: rank 0 holds the first
  slices, the last rank the last ones.
- **Frequency domain: z-columns.** Each rank holds a subset of the sparse frequencies. All
  frequencies with the same `(x, y)`, a z-column, must be on the same rank. Apart from that, the
  frequencies can be split in any way you like.

```{image} ../_static/distribution.svg
:alt: Left, the (x, y) plane of a sphere of frequencies, each z-column colored by its rank. Right, the dense grid split into three z-slabs for ranks 0, 1 and 2.
:class: diagram
:width: 100%
```

You choose both splits; SpFFT does not redistribute data. Each rank passes its own `dim_z_local`
and index set at plan creation:

```{literalinclude} ../../examples/c2c_mpi.cpp
:language: cpp
:start-after: "// [distribute]"
:end-before: "// [distribute]"
:dedent: 2
```

## Rules

- `dim_z_local >= 0` on every rank, and the values sum to `dim_z` over all ranks.
- A rank may hold no slices (`dim_z_local == 0`) or no frequencies (empty index set).
- A z-column split over several ranks throws `spfft::InputError` on all ranks.
- `dim_x`, `dim_y` and `dim_z` must be the same on all ranks. A mismatch throws
  `spfft::InputError` at plan creation.
- The processing unit, the transform type (C2C or R2C) and the precision must be the same on all
  ranks. A mismatch throws `spfft::InputError` at plan creation. With `ProcessingUnit::Auto`, this
  happens if only some ranks have a GPU; select `Host` explicitly
  in that case.
- With more than one rank, the exchange buffers of a rank are limited to 2³¹ − 1 complex values per
  transform, since MPI counts are of type `int`: both `dim_z` times the number of z-columns on the
  rank, and `dim_z_local` times the number of z-columns on all ranks. Plan creation throws
  `spfft::InputError` beyond that. More ranks reduce both; the batch size does not matter.
- Plan creation, `backward()`, `forward()` and `backward_multiply_forward()` are **collective**:
  every rank of the communicator has to call them, in the same order.
- The `batch_size` and `scaling` of every transform call must be the same on all ranks.

```{warning}
For performance, transforms do not check that their calls match between ranks. Different functions,
call orders, batch sizes or scaling types on different ranks are undefined behavior: ranks may
deadlock or compute wrong results.
```

For load balance, give every rank about the same number of slices and about the same number of
frequencies. Space-domain work scales with `dim_z_local`, frequency-domain work with the number
of local frequencies and z-columns.

## Communicators

Distributed plans take a `spfft::Communicator`, which is created from an `MPI_Comm` with
`spfft::mpi::make_communicator()` from `<spfft/mpi.hpp>`:

```{literalinclude} ../../examples/c2c_mpi.cpp
:language: cpp
:start-after: "// [communicator]"
:end-before: "// [communicator]"
:dedent: 2
```

- `make_communicator()` duplicates the MPI communicator (`MPI_Comm_dup`), so SpFFT's messages never
  mix with the application's. It is collective.
- Copies of a `Communicator` and plans created with it share the duplicated communicator. It is
  freed when the last of them is destroyed, which **must happen before `MPI_Finalize()`**.
- Plans that share a communicator must not execute concurrently. Create a separate
  `Communicator` for each plan that runs concurrently with another, and initialize MPI with
  `MPI_THREAD_MULTIPLE` (see [MPI thread support](#mpi-thread-support)).
- `spfft::mpi::native_handle()` returns the underlying `MPI_Comm`, e.g. to get it from
  `plan.communicator()`.

In the C API, communicators are created with `spfft_mpi_comm_create()` (or
`spfft_mpi_comm_create_fortran()` for a Fortran handle) and released with `spfft_comm_destroy()`.
A plan keeps its own reference, so the handle can be destroyed right after plan creation.

The communicator class is declared in every build, so that plan headers never need `<mpi.h>`. Only
builds with MPI install `<spfft/mpi.hpp>` and can create one; distributed plans in a build without
MPI therefore fail at compile time.

## MPI thread support

SpFFT calls MPI only from the thread that calls SpFFT, never from its own worker threads. Initialize
MPI with `MPI_Init_thread()` and the level that matches your use. SpFFT does not check it.

| Use | Required level |
| --- | --- |
| Only the main thread calls SpFFT, with any number of threads per plan | `MPI_THREAD_FUNNELED` |
| Other threads call SpFFT, but never while another thread is in an MPI call | `MPI_THREAD_SERIALIZED` |
| Distributed plans run concurrently on different threads | `MPI_THREAD_MULTIPLE` |

## Errors on one rank

Distributed C++ plans require an explicit `spfft::Options` argument. Prepare it and the local
indices before calling the constructor. If preparation fails on any rank, the application must
coordinate that failure so that no rank enters the constructor alone. SpFFT's collective error
handling begins when all ranks enter the constructor.

If plan creation fails on one rank, it fails on **all** ranks, so no rank is left waiting in a
collective call. The failing rank throws its own error; the other ranks throw an error of the same
type that names the failing rank. In the C API all ranks return the same error code.

Transforms only report an error on the rank where it occurs, and the other ranks may wait forever
for its data. Typically, the application has to call `MPI_Abort()`. See
[Errors](errors.md#distributed-plans).

## GPU-aware MPI

Distributed GPU plans send the data through host memory by default, which works with any MPI. With a
GPU-aware MPI (e.g. with GPUDirect), use `opts.set_gpu_direct(true)` to pass device pointers to MPI
directly instead. The build option `SPFFT_GPU_DIRECT=ON` changes the default.

## Batches on GPUs

With a batch size above 1, distributed GPU plans overlap the MPI exchange of one transform with the
FFTs of others in the batch, with or without GPU-aware MPI. This is usually faster than one call per
transform.

It needs scratch memory for the exchange buffers of two transforms instead of one, independent of
the batch size. This applies to device memory and, unless GPU-direct is enabled, also to the pinned
host memory that the data is sent through.
