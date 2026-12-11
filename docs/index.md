# SpFFT

SpFFT computes 3D Fast Fourier Transforms between a **sparse set of frequencies** and a **dense
grid** in space. Only the frequencies you list are stored and transformed. All others are
implicitly zero. A typical example is the plane-wave coefficients inside a cutoff sphere in
electronic-structure codes.

- Complex-to-complex (`PlanC2C`) and real-to-complex (`PlanR2C`) transforms in single and double
  precision, with optional batching.
- Runs on CPUs (FFTW, OpenMP) and GPUs (CUDA and ROCm, through VkFFT, or cuFFT on CUDA).
- Distributed over MPI: the frequencies are split into z-columns and the space grid into z-slabs.
- C++20 API and a C API, with the same features.

```cpp
#include <spfft/spfft.hpp>

// Sparse frequencies as (x, y, z) triplets.
std::vector<spfft::IntType> indices = {0, 0, 0, 1, 0, 0, 0, -1, 2};

spfft::PlanC2C<double> plan(/*batch_size=*/1, 16, 16, 16, indices,
                            spfft::ExponentSign::Positive);

std::vector<std::complex<double>> freq(plan.sparse_buffer_size());
std::vector<std::complex<double>> space(plan.dense_buffer_size());

// Frequency -> space, and back with 1 / (16 * 16 * 16) scaling.
plan.sparse_to_dense(freq.data(), space.data());
plan.dense_to_sparse(space.data(), freq.data(), spfft::ScalingType::Full);
```

Start with [Installation](installation.md), then read [Transforms](concepts/transforms.md) and
[Data layout](concepts/layout.md). Together they cover everything needed to use a local plan.

```{toctree}
:hidden:
:caption: Getting started

installation
concepts/transforms
```

```{toctree}
:hidden:
:caption: Concepts

concepts/indexing
concepts/layout
concepts/r2c
concepts/distribution
concepts/gpu
concepts/memory
concepts/errors
```

```{toctree}
:hidden:
:caption: Examples

examples/c2c_local
examples/r2c_local
examples/c_api
examples/mpi
examples/allocator
```

```{toctree}
:hidden:
:caption: Reference

api/cpp
api/c
migration-v1
```
