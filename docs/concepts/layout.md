# Data layout

## Dense buffers

The dense space-domain grid is stored in row-major order with dimensions `[batch][z][y][x]`: `x`
varies fastest and the batch index slowest. There is no padding.

```cpp
offset = b * (dim_z_local * dim_y * dim_x)
       + z * (dim_y * dim_x)
       + y * dim_x
       + x;
```

Here `z` is the local slice index, `0 <= z < dim_z_local`. For local plans `dim_z_local == dim_z`;
for distributed plans the local slice `z` is the global slice `local_z_offset() + z` (see
[MPI distribution](distribution.md)).

| Plan | Element type | Elements (`dense_buffer_size(batch_size)`) |
| --- | --- | --- |
| `Plan3DSparseC2C<T>` | `std::complex<T>` | `batch_size * dim_z_local * dim_y * dim_x` |
| `Plan3DSparseR2C<T>` | `T` | `batch_size * dim_z_local * dim_y * dim_x` |

The real grid of a `Plan3DSparseR2C` is not padded as in some FFT libraries: it is exactly
`dim_x` values wide.

## Sparse buffers

Sparse frequency-domain buffers are flat arrays of `std::complex<T>` with layout
`[batch][element]`:

```cpp
offset = b * num_local_elements + i;
```

Element `i` holds the value of the frequency given by triplet `i` of the index array (see
[Frequency indices](indexing.md)). `sparse_buffer_size(batch_size)`
is `batch_size * num_local_elements`.

## C API

The C API uses the same layouts with `float*` / `double*` pointers. Complex values are interleaved
`(real, imag)` pairs, compatible with C99 `double _Complex` and C++ `std::complex<double>`, so a
complex buffer of `n` elements is an array of `2 * n` reals. The buffer size functions return
the number of elements, not of reals:

```{literalinclude} ../../examples/c_api.c
:language: c
:start-after: "/* [execute] */"
:end-before: "/* [execute] */"
:dedent: 2
```

## Fortran API

Fortran arrays are column-major, so the same layouts are arrays with the dimensions in natural order:

```fortran
complex(c_double) :: dense(dim_x, dim_y, dim_z_local, batch_size)  ! real(c_double) for R2C plans
complex(c_double) :: sparse(num_local_elements, batch_size)
```

## Memory location

On the host, all buffers are ordinary host memory. On a GPU, each buffer can be in host or device
memory; the library detects the location of each pointer. See [GPU execution](gpu.md).
