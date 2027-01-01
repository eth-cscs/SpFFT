# Memory and allocators

You allocate the input and output buffers of a transform yourself, using the sizes reported by
the plan. SpFFT allocates only its own internal memory:

- **persistent buffers**, allocated at plan creation and freed when the plan is destroyed;
- **scratch memory**, requested at the start of each transform and released before it returns
  (on a GPU stream, released in stream order).

Both come from the plan's allocator. The default allocator takes memory from the system
allocator on the host and from the GPU runtime for pinned host and device memory, and pools it for
reuse (see [below](#sharing-an-allocator-between-plans)).

Distributed GPU plans need scratch memory for two sets of exchange buffers instead of one if the
batch size is above 1 (see [Batches on GPUs](distribution.md#batches-on-gpus)).

## Custom allocators

Derive from `spfft::Allocator` to supply memory from a pool (e.g. Umpire or RMM), to share scratch
memory between plans, or to track memory use, and pass it to `spfft::Options::set_allocator()`:

```{literalinclude} ../../examples/allocator.cpp
:language: cpp
:start-after: "// [allocator]"
:end-before: "// [allocator]"
```

```{literalinclude} ../../examples/allocator.cpp
:language: cpp
:start-after: "// [use-allocator]"
:end-before: "// [use-allocator]"
:dedent: 4
```

### Requirements

`allocate(size, alignment, memory_type, gpu_stream)`
: Return at least `size` bytes aligned to `alignment` (a power of two) in the requested
  `spfft::MemoryType`: `Host`, `Pinned` (page-locked host memory) or `GPU`. `size` is never 0.
  Throw `spfft::MemoryAllocError` or return `nullptr` on failure; SpFFT throws
  `MemoryAllocError` for `nullptr`.

`deallocate(ptr, size, alignment, memory_type, gpu_stream)`
: Free memory returned by `allocate()`; it receives the same arguments. Must not throw. For
  GPU and pinned memory, work submitted to `gpu_stream` may still use `ptr`, also when it is
  `nullptr` (the default stream): free it in stream order (e.g. `cudaFreeAsync`) or synchronize
  the stream before reusing it elsewhere.

`gpu_stream`
: The plan's GPU stream as `void*` (`cudaStream_t` / `hipStream_t`), or `nullptr` for host memory
  and the default stream.

**Thread safety.** An allocator shared by plans that execute concurrently must be thread-safe.

**GPU-direct.** GPU-aware MPI implementations typically transfer GPU memory between processes on
a node through CUDA / HIP IPC, which needs IPC-exportable allocations: plain `cudaMalloc` /
`hipMalloc` memory (as SpFFT's default allocator uses), or memory pools created as exportable.
The default pools of `cudaMallocAsync` / `hipMallocAsync` are not.

**Lifetime.** Options and plans hold the allocator in a `std::shared_ptr`, so it lives as long as
any plan using it.

## Sharing an allocator between plans

Plans share a custom allocator when they are created from the same `spfft::Options`, or from
options given the same `std::shared_ptr<spfft::Allocator>`. Each plan keeps its own reference; changing the
options later does not affect plans already created.

```{literalinclude} ../../examples/allocator.cpp
:language: cpp
:start-after: "// [share-allocator]"
:end-before: "// [share-allocator]"
:dedent: 4
```

Sharing does not by itself reduce memory use. Scratch memory is requested at the start of each
transform and released before it returns, so plans hold no scratch memory between transforms
whatever allocator they use. Plans that execute one after another therefore never need their
scratch memory at the same time. Peak memory is the persistent buffers of all plans plus the
scratch memory of the transforms running at that moment. Unlike SpFFT 1.x's `spfft::Grid`, there
is no preallocated block that plans must share to save memory. An allocator that pools memory, such
as the default one, additionally holds the released memory it keeps for reuse.

A shared allocator is useful when it keeps released memory and hands it out again, as a pool
does. The next transform, of the same plan or another one, then reuses that memory instead of
allocating new memory from the system or the GPU runtime. A shared allocator also lets you draw
SpFFT's memory from the same pool as the rest of your application, put a limit on it, or measure
it across all plans.

**The default allocator is always shared.** A plan whose options have no allocator set uses the
single, process-wide default allocator. This holds even when the plans are created from separate
`spfft::Options` objects, so plans that use the default allocator need no shared options:

- **GPU and pinned memory** come from one pool per device, shared by all plans on that device.
  Memory released by one plan is reused by the others, in stream order (see [GPU execution](gpu.md)).
  The pooled memory is returned to the GPU runtime once no GPU plan on the device that uses the
  default allocator and has sticks exists.
- **Host memory** comes from a process-wide pool shared by all host plans using the default
  allocator. Released scratch memory stays cached and is reused across transforms. The cache holds
  at most 64 blocks and about twice the peak scratch memory in use at a time (at least 1 MiB, and
  always the last released block); the least recently used blocks are freed first. Destroying a plan
  frees the cached blocks that no remaining plan can reuse, and lowers the peak to at most the total
  scratch memory of the remaining plans. All cached blocks are freed if the pool itself fails to
  allocate memory, and once no host plan that needs scratch memory from the default allocator exists
  (a plan without any sticks needs none).

In C, pass the same callbacks and `user_data` to `spfft_options_set_allocator()`, or create all
plans from the same `SpfftOptions`. The pool state lives behind `user_data`, which the plans share.

## C API

In C, an allocator is a `SpfftAllocator` struct of two callbacks and a `user_data` pointer, set
with `spfft_options_set_allocator()`. The struct is copied, but the callbacks and `user_data` must
stay valid until all plans created with these options are destroyed.
