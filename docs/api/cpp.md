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

```{doxygenconcept} spfft::StreamHandle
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

The GPU options and plan queries are members of `spfft::Options` and the plan classes. The following
is declared in `<spfft/gpu.hpp>`, which is only installed in builds with GPU support.

```{doxygenenum} spfft::gpu::Backend
```

```{doxygenfunction} spfft::gpu::backend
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
