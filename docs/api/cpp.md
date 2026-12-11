# C++ API

```cpp
#include <spfft/spfft.hpp>   // plans, options, allocator, exceptions
#include <spfft/mpi.hpp>     // builds with MPI only
#include <spfft/gpu.hpp>     // builds with GPU support only
```

All symbols are in the namespace `spfft`. The plans are instantiated for `float` and `double`.

## Plans

```{doxygenclass} spfft::PlanC2C
:members:
```

```{doxygenclass} spfft::PlanR2C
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

```{doxygenenum} spfft::ExponentSign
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

```{doxygenfunction} spfft::gpu::gpu_direct
```

```{doxygenfunction} spfft::gpu::set_fft_backend
```

```{doxygenfunction} spfft::gpu::fft_backend(const Options &opts) noexcept
```

```{doxygenenum} spfft::gpu::FftBackend
```

```{doxygenconcept} spfft::gpu::StreamHandle
```

### Plan queries

These functions are overloaded for `PlanC2C<float>`, `PlanC2C<double>`, `PlanR2C<float>` and
`PlanR2C<double>`.

```{doxygenfunction} spfft::gpu::device_id(const PlanC2C<double> &plan) noexcept
```

```{doxygenfunction} spfft::gpu::stream(const PlanC2C<double> &plan) noexcept
```

```{doxygenfunction} spfft::gpu::fft_backend(const PlanC2C<double> &plan) noexcept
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
