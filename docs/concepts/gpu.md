# GPU execution

Builds with `SPFFT_GPU_BACKEND=CUDA` or `ROCM` can execute plans on a GPU, with FFT kernels of
SpFFT that work on the sparse data directly (see [GPU FFT](#gpu-fft)).

## Selecting the processing unit

The processing unit is a runtime option, available in every build:

| `spfft::ProcessingUnit` | Plan executes on |
| --- | --- |
| `Auto` (default) | The GPU, if the build has GPU support and a device is available; otherwise the host. |
| `Host` | The host. |
| `GPU` | The GPU. Throws `spfft::NotImplementedError` in builds without GPU support. |

`plan.processing_unit()` returns what was selected (`Host` or `GPU`, never `Auto`).
`spfft::has_gpu()` reports compile-time GPU support, `spfft::has_gpu_device()` checks whether a
GPU device is available at runtime, and `spfft::gpu::backend()` (in `<spfft/gpu.hpp>`) reports
whether the library was built with `CUDA` or `ROCm`. Code that uses `Auto` and only host pointers
works unchanged with any build.

## Host and device pointers

On a GPU, the buffer pointers of a transform (`input`, `output`, and `multiplier` in
`backward_multiply_forward()`) may each point to host or device memory. SpFFT detects the location
of each pointer and copies host data as needed. Device memory avoids these copies; pinned host
memory makes them faster, in particular for the sparse data of distributed plans with a batch size
above 1, where the copies then overlap with MPI communication. Device memory must belong to the
plan's device (or be managed memory): device memory of another GPU throws `spfft::InputError`.

The device memory for these copies is limited, whatever the batch size. The dense grid is copied one
transform at a time. So are the sparse values, except that local plans copy those of several
transforms together, up to 16 MiB.

## Streams and synchronization

GPU-specific options are members of `spfft::Options`. They exist in every build and are ignored by
plans that execute on the host. No CUDA or HIP headers are needed: stream handles are passed as
opaque pointers.

```cpp
#include <spfft/spfft.hpp>

spfft::Options opts;
opts.set_processing_unit(spfft::ProcessingUnit::GPU)
    .set_gpu_device_id(0)
    .set_gpu_stream(stream);  // cudaStream_t or hipStream_t

spfft::Plan3DSparseC2C<double> plan(dim_x, dim_y, dim_z, indices, opts);
```

**No stream set (default).**
: The plan uses its own stream, which first waits for work previously submitted to the default
  stream. `backward()`, `forward()` and `backward_multiply_forward()` return only after the
  transform has finished.

**Stream set** (including `nullptr` for the default stream).
: Work on device pointers is submitted to that stream and the call returns without waiting. Device
  inputs must be ready in stream order. The host waits only where it must: for host input or
  output pointers and around MPI communication. The stream must belong to the plan's device (a
  stream from another GPU throws `spfft::InputError` at plan creation) and stay valid as long as
  any plan created with these options exists and has work pending.

`opts.clear_gpu_stream()` returns to the default behavior. `opts.gpu_stream()` tells the two apart:
`std::nullopt` means no stream is set, `nullptr` means the default stream.

## Device

If no device is set with `opts.set_gpu_device_id()`, a plan uses the device that is active when it
is created. `plan.gpu_device_id()` and `plan.gpu_stream()` return the device and stream of a plan
(`std::nullopt` for host plans), and `plan.gpu_direct()` returns whether a distributed GPU plan uses
GPU-aware MPI (`std::nullopt` for host and local plans).

## GPU FFT

See [Tuning the GPU FFT](gpu-tuning.md) to inspect the selected kernels, benchmark alternatives
and add architecture-specific rules.

A transform runs as three passes of 1D FFTs, each fused with the scatter or gather of its pass.
Backward:

1. **z**: each block gathers the sparse values of one or more z-columns, transforms them, and
   writes them directly into their columns of the dense `[z][y][x]` output (distributed plans:
   into the MPI exchange buffer). Missing values are zeros on load.
2. **y**: the x columns that hold z-columns are transformed in place (distributed plans: from the
   exchange buffer into the output).
3. **x**: the rows are transformed in place, reading only the x frequencies that hold
   z-columns.

The forward transform runs the passes in reverse order: the x pass stores only the occupied x
frequencies, the y pass only the occupied z-columns, and the z pass scatters the (scaled) values
to the output. No pass reads a part of the grid that was not written before, so the grid is never
cleared, and backward transforms need no grid buffer besides the output (except R2C with an odd
`dim_x` or values on the Nyquist plane, whose half spectrum is wider than the real output).

The 1D FFT of a line depends on the prime factors of its length:

- **Prime factors up to 31**: a mixed-radix Stockham FFT, with the butterflies of each stage in
  registers.
- **A larger prime factor P**: a convolution, computed with two Stockham FFTs by one of two
  algorithms:
  - **Rader's algorithm** turns the P-point DFT into a cyclic convolution of length P − 1. It is
    only possible if P − 1 has no large prime factor itself.
  - **Bluestein's algorithm** works for any length N, with a convolution of a padded length of at
    least 2N − 1 that has only small prime factors.

Where both are possible, the planner picks the one it expects to be faster, from the radices and
the estimated work, or from rules measured on the architecture. Rader is not always the better
choice: its FFT is shorter, but often needs wider butterflies. A length with both small factors and a
large prime is either split into shorter interleaved Rader or Bluestein transforms, followed by a
Stockham stage over the split, or padded as a whole with Bluestein. The choice differs between
architectures; [trace a plan](gpu-tuning.md) to see it. A line is
transformed by one block where it fits in the block's shared memory, and by a sequence of
multi-block Cooley–Tukey stages through a scratch buffer of a few MiB otherwise (Stockham or
Bluestein, never Rader). Kernels of common lengths (by default, all lengths from 16 to 1024
with prime factors up to 5, configurable via the `SPFFT_GPU_AOT_*` [build
options](../installation.md#options)) are compiled ahead of time; the others are compiled with NVRTC
or hipRTC when a plan is created, and cached for the lifetime of the process, so later plans with
the same lengths do not compile again.

The index maps that drive the gathers are compact where the input allows it: when the values of
each z-column are consecutive in the input, z ascending in storage order (`0, 1, …, -2, -1`), a
z-column is described by its zero gap instead of a map entry per z. Inputs in another order work
as well, with a larger map.

R2C plans compute an even x length through a complex FFT of half the length where that is a
single-block Stockham FFT. Other x lengths use a complex FFT of the full length, which transforms
two real rows at once for Rader and Bluestein lengths (where shared memory allows), and for odd
Stockham lengths in backward transforms.

## Memory

Plans allocate GPU scratch memory during each transform, and may allocate persistent buffers at
plan creation. The default allocator serves device memory from a pool of `cudaMalloc` /
`hipMalloc` blocks per device. Freed blocks are reused in stream order, without blocking the host,
and are returned to the GPU runtime once no GPU plan on the device that uses the default allocator
and has sticks exists. Unlike stream-ordered
allocations (`cudaMallocAsync` / `hipMallocAsync`), these blocks can be shared through CUDA / HIP
IPC, which GPU-aware MPI uses between processes on a node. Pinned host memory, used to stage MPI
exchanges without GPU-direct, is pooled the same way, so releasing it at the end of a transform
does not wait for the transform to finish. A custom allocator can provide the memory instead. See
[Memory and allocators](memory.md).

## C API

The same options and plan queries are available in C from `<spfft/spfft_gpu.h>` (only installed in
builds with GPU support): `spfft_gpu_options_set_device_id()`, `spfft_gpu_options_set_stream()`,
`spfft_gpu_options_set_gpu_direct()` and the matching getters.
