# Migrating from SpFFT 1.x

SpFFT 2 is a new API: it requires C++20, separates plan types and moves configuration into
`spfft::Options`. The transforms themselves are the same. A 1.x `Transform` becomes a
`PlanC2C` or `PlanR2C`, and `backward()` / `forward()` become `sparse_to_dense()` /
`dense_to_sparse()`.

## Equivalents

| SpFFT 1.x | SpFFT 2 |
| --- | --- |
| `spfft::Transform` / `spfft::TransformFloat` | `spfft::PlanC2C<double>` / `<float>`, `spfft::PlanR2C<double>` / `<float>` |
| `SPFFT_TRANS_C2C` / `SPFFT_TRANS_R2C` | the plan class |
| `transform.backward(input, output)` | `plan.sparse_to_dense(input, output)` |
| `transform.forward(input, output, scaling)` | `plan.dense_to_sparse(input, output, scaling)` |
| sign of the C2C exponent fixed to $+1$ in `backward()` | `spfft::ExponentSign::Positive` (or `Negative`) at plan creation |
| `SPFFT_INDEX_TRIPLETS` | always `(x, y, z)` triplets |
| `maxNumThreads` argument | `Options::set_num_threads()` |
| `SPFFT_PU_HOST` / `SPFFT_PU_GPU` argument | `Options::set_processing_unit()`, which also accepts `ProcessingUnit::Auto` |
| `MPI_Comm` argument | `spfft::Communicator` from `spfft::mpi::make_communicator()` |
| exchange type (`SPFFT_EXCH_*`) | none: SpFFT chooses the communication scheme |
| `localZLength` | `dim_z_local` |
| `const T*` / `T*` with interleaved complex values | `const std::complex<T>*` / `std::complex<T>*` |
| `spfft::Grid` for shared memory between transforms | a shared `spfft::Allocator` (see [Memory and allocators](concepts/memory.md)) |

## Example

```cpp
// SpFFT 1.x
spfft::Transform transform(num_threads, SPFFT_PU_HOST, SPFFT_TRANS_C2C, dim_x, dim_y, dim_z,
                           num_elements, SPFFT_INDEX_TRIPLETS, indices.data());
transform.backward(reinterpret_cast<const double*>(freq), reinterpret_cast<double*>(space));
transform.forward(reinterpret_cast<const double*>(space), reinterpret_cast<double*>(freq),
                  SPFFT_FULL_SCALING);
```

```cpp
// SpFFT 2
spfft::Options opts;
opts.set_processing_unit(spfft::ProcessingUnit::Host).set_num_threads(num_threads);

spfft::PlanC2C<double> plan(/*batch_size=*/1, dim_x, dim_y, dim_z, indices,
                            spfft::ExponentSign::Positive, opts);
plan.sparse_to_dense(freq, space);
plan.dense_to_sparse(space, freq, spfft::ScalingType::Full);
```

## Other changes

- **Batches.** One plan can execute several transforms per call (`batch_size`); see
  [Transforms](concepts/transforms.md#batches).
- **Scaling** is available for both directions.
- **Buffers** are always yours: transforms read from and write to the buffers you pass, which on a
  GPU can be in host or device memory. See [GPU execution](concepts/gpu.md).
- **Errors on one MPI rank** are reported on all ranks; see [Errors](concepts/errors.md).
- **Optional features** live in separate headers (`<spfft/mpi.hpp>`, `<spfft/gpu.hpp>`), so
  `<spfft/spfft.hpp>` never pulls in MPI or GPU headers.
