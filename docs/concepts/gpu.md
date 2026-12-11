# GPU execution

Builds with `SPFFT_GPU_BACKEND=CUDA` or `ROCM` can execute plans on a GPU. The FFTs are computed by
[VkFFT](https://github.com/DTolm/VkFFT), whose kernels are compiled at runtime (NVRTC or hipRTC)
when a plan is created, or in CUDA builds by cuFFT (see [FFT backends](#fft-backends)).

## Selecting the processing unit

The processing unit is a runtime option, available in every build:

| `spfft::ProcessingUnit` | Plan executes on |
| --- | --- |
| `Auto` (default) | The GPU, if the build has GPU support and a device is available; otherwise the host. |
| `Host` | The host. |
| `GPU` | The GPU. Throws `spfft::NotImplementedError` in builds without GPU support. |

`plan.processing_unit()` returns what was selected (`Host` or `GPU`, never `Auto`). Code that
uses `Auto` and only host pointers works unchanged with any build.

## Host and device pointers

On a GPU, the `input` and `output` pointers of a transform may each point to host or device
memory. SpFFT detects the location of each pointer and copies host data as needed. Device memory
avoids these copies; pinned host memory makes them faster. Device memory must belong to the plan's
device (or be managed memory): device memory of another GPU throws `spfft::InputError`.

## Streams and synchronization

GPU-specific options are set with free functions from `<spfft/gpu.hpp>`, which is only installed
in builds with GPU support. It does not need CUDA or HIP headers: stream handles are passed as
opaque pointers.

```cpp
#include <spfft/spfft.hpp>
#include <spfft/gpu.hpp>

spfft::Options opts;
opts.set_processing_unit(spfft::ProcessingUnit::GPU);
spfft::gpu::set_device_id(opts, 0);
spfft::gpu::set_stream(opts, stream);  // cudaStream_t or hipStream_t

spfft::PlanC2C<double> plan(batch_size, dim_x, dim_y, dim_z, indices,
                            spfft::ExponentSign::Positive, opts);
```

**No stream set (default).**
: The plan uses its own stream, which first waits for work previously submitted to the default
  stream. `sparse_to_dense()` and `dense_to_sparse()` return only after the transform has
  finished.

**Stream set** (including `nullptr` for the default stream).
: Work on device pointers is submitted to that stream and the call returns without waiting. Device
  inputs must be ready in stream order. The host waits only where it must: for host input or
  output pointers and around MPI communication. The stream must stay valid as long as any plan
  created with these options exists and has work pending.

`spfft::gpu::clear_stream()` returns to the default behavior. `spfft::gpu::stream(opts)` tells the
two apart: `std::nullopt` means no stream is set, `nullptr` means the default stream.

## Device

If no device is set with `spfft::gpu::set_device_id()`, a plan uses the device that is active
when it is created. `spfft::gpu::device_id(plan)` and `spfft::gpu::stream(plan)` return the device
and stream of a plan (`std::nullopt` for host plans).

## FFT backends

The FFT library is selected per plan at runtime with `spfft::gpu::set_fft_backend()`:

| `spfft::gpu::FftBackend` | Plans use |
| --- | --- |
| `Auto` (default) | VkFFT. |
| `VkFFT` | VkFFT. Available in every GPU build. |
| `cuFFT` | cuFFT with LTO callbacks. Only in CUDA builds: plan creation throws `spfft::NotImplementedError` in ROCm builds. |

```cpp
spfft::gpu::set_fft_backend(opts, spfft::gpu::FftBackend::VkFFT);
spfft::PlanR2C<double> plan(batch_size, dim_x, dim_y, dim_z, indices, opts);
spfft::gpu::fft_backend(plan);  // FftBackend::VkFFT
```

`spfft::gpu::fft_backend(plan)` returns the backend a plan uses (never `Auto`), or `std::nullopt`
for host plans.

VkFFT is the default because it is faster than cuFFT on most problems: measured in single
precision without MPI on an RTX 4070 Ti SUPER, it is 1.4-3x faster on grids up to 128³ and on
sparse problems, and at most about 15% slower (forward plus backward) on large dense ones.

Both backends compute the same transforms and accept the same buffers, except that
cuFFT requires the dense device buffers to be aligned to the size of a complex element; other
device buffers are staged through an aligned copy.

## Memory

Plans allocate GPU scratch memory during each transform, and may allocate persistent buffers at
plan creation. The default allocator serves device memory from a pool of `cudaMalloc` /
`hipMalloc` blocks per device. Freed blocks are reused in stream order, without blocking the host,
and are returned to the GPU runtime once no plan on the device exists. Unlike stream-ordered
allocations (`cudaMallocAsync` / `hipMallocAsync`), these blocks can be shared through CUDA / HIP
IPC, which GPU-aware MPI uses between processes on a node. Pinned host memory, used to stage MPI
exchanges without GPU-direct, is pooled the same way, so releasing it at the end of a transform
does not wait for the transform to finish. A custom allocator can provide the memory instead. See
[Memory and allocators](memory.md).

## C API

The same options are available in C from `<spfft/spfft_gpu.h>`:
`spfft_gpu_options_set_device_id()`, `spfft_gpu_options_set_stream()`,
`spfft_gpu_options_set_gpu_direct()`, `spfft_gpu_options_set_fft_backend()` and the matching
getters.
