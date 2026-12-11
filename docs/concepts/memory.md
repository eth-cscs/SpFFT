# Memory and allocators

You allocate the input and output buffers of a transform yourself, using the sizes reported by
the plan. SpFFT allocates only its own internal memory:

- **persistent buffers**, allocated at plan creation and freed when the plan is destroyed;
- **scratch memory**, requested at the start of each transform and released before it returns
  (on a GPU stream, released in stream order).

Both come from the plan's allocator. The default allocator uses the system allocator on the host
and the GPU runtime for pinned host and device memory.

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

## C API

In C, an allocator is a `SpfftAllocator` struct of two callbacks and a `user_data` pointer, set
with `spfft_options_set_allocator()`. The struct is copied, but the callbacks and `user_data` must
stay valid until all plans created with these options are destroyed.
