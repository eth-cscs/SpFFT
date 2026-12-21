# C++ API

```cpp
#include <spfft/spfft.hpp>   // plans, options, allocator, exceptions
#include <spfft/mpi.hpp>     // builds with MPI only
#include <spfft/gpu.hpp>     // builds with GPU support only
```

All symbols are in the namespace `spfft`. The plans are instantiated for `float` and `double`.

## Plans

Local and distributed constructors both require `const spfft::Options&` as their final
argument. To use the standard settings, declare `const spfft::Options opts;` and pass `opts`.

```{doxygenclass} spfft::Plan3DSparseC2C
:members:
```

```{doxygenclass} spfft::Plan3DSparseR2C
:members:
```

## Options

```{doxygenclass} spfft::Options
:members:
```

```{doxygenenum} spfft::ProcessingUnit
```

```{doxygenenum} spfft::ScalingType
```

## MPI

```{doxygenclass} spfft::Communicator
:members:
```

```{doxygenfunction} spfft::mpi::make_communicator
```

```{doxygenfunction} spfft::mpi::native_handle
```

## GPU

Declared in `<spfft/gpu.hpp>`, which is only installed in builds with GPU support.

```{doxygenenum} spfft::gpu::Backend
```

```{doxygenfunction} spfft::gpu::backend
```

```{doxygenfunction} spfft::gpu::set_device_id
```

```{doxygenfunction} spfft::gpu::clear_device_id
```

```{doxygenfunction} spfft::gpu::device_id(const Options &opts) noexcept
```

```{doxygenfunction} spfft::gpu::set_stream(Options &opts, StreamT stream) noexcept
```

```{doxygenfunction} spfft::gpu::set_stream(Options &opts, std::nullptr_t) noexcept
```

```{doxygenfunction} spfft::gpu::clear_stream
```

```{doxygenfunction} spfft::gpu::stream(const Options &opts) noexcept
```

```{doxygenfunction} spfft::gpu::set_gpu_direct
```

```{doxygenfunction} spfft::gpu::clear_gpu_direct
```

```{doxygenfunction} spfft::gpu::gpu_direct(const Options &opts) noexcept
```

```{doxygenconcept} spfft::gpu::StreamHandle
```

### Plan queries

These functions are overloaded for `Plan3DSparseC2C<float>`, `Plan3DSparseC2C<double>`,
`Plan3DSparseR2C<float>` and `Plan3DSparseR2C<double>`.

```{doxygenfunction} spfft::gpu::device_id(const Plan3DSparseC2C<double> &plan) noexcept
```

```{doxygenfunction} spfft::gpu::stream(const Plan3DSparseC2C<double> &plan) noexcept
```

```{doxygenfunction} spfft::gpu::gpu_direct(const Plan3DSparseC2C<double> &plan) noexcept
```

## Memory

```{doxygenclass} spfft::Allocator
:members:
:protected-members:
```

```{doxygenenum} spfft::MemoryType
```

## Exceptions

See [Errors](../concepts/errors.md) for how errors are reported.

```{doxygenclass} spfft::GenericError
:members:
```

```{doxygenclass} spfft::InputError
```

```{doxygenclass} spfft::MemoryAllocError
```

```{doxygenclass} spfft::NotImplementedError
```

```{doxygenclass} spfft::MPIError
```

```{doxygenclass} spfft::GPUError
```

```{doxygenclass} spfft::GPUFFTError
```

```{doxygenclass} spfft::InternalError
```

## Types and library information

```{doxygentypedef} spfft::IntType
```

```{doxygenconcept} spfft::SupportedFloat
```

```{doxygenstruct} spfft::Version
:members:
```

```{doxygenfunction} spfft::version
```

```{doxygenfunction} spfft::has_mpi
```

```{doxygenfunction} spfft::has_gpu
```

```{doxygenfunction} spfft::has_gpu_device
```
