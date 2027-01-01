# SpFFT

SpFFT computes 3D Fast Fourier Transforms between a **sparse set of frequencies** and a **dense
grid** in space. Only the frequencies you list are stored and transformed. All others are
implicitly zero. A typical example is the plane-wave coefficients inside a cutoff sphere in
electronic-structure codes.

- Complex-to-complex (`Plan3DSparseC2C`) and real-to-complex (`Plan3DSparseR2C`) transforms in
  single and double precision, with optional batching.
- Runs on CPUs (built-in SIMD FFT kernels via Google Highway, OpenMP) and GPUs (CUDA and ROCm,
  with FFT kernels that work on the sparse data directly).
- Distributed over MPI: the frequencies are split into z-columns and the space grid into z-slabs.
- C++20, C and Fortran APIs, with the same features.

```cpp
#include <spfft/spfft.hpp>
#include <complex>
#include <vector>

// Sparse frequencies as (x, y, z) triplets.
std::vector<spfft::IntType> indices = {0, 0, 0, 1, 0, 0, 0, -1, 2};

const spfft::Options opts;
spfft::Plan3DSparseC2C<double> plan(16, 16, 16, indices, opts);

const spfft::IntType batch_size = 1;  // number of transforms per call
std::vector<std::complex<double>> freq(plan.sparse_buffer_size(batch_size));
std::vector<std::complex<double>> space(plan.dense_buffer_size(batch_size));

// Frequency -> space, and back with 1 / (16 * 16 * 16) scaling.
plan.backward(batch_size, freq.data(), space.data());
plan.forward(batch_size, space.data(), freq.data(), spfft::ScalingType::Full);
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
concepts/gpu-tuning
concepts/memory
concepts/errors
```

```{toctree}
:hidden:
:caption: Examples

examples/c2c_local
examples/r2c_local
examples/c_api
examples/fortran
examples/mpi
examples/allocator
```

```{toctree}
:hidden:
:caption: Reference

api/cpp
api/c
api/fortran
migration-v1
```
