# Fortran examples

The [Fortran API](../api/fortran.md) requires a build with `SPFFT_FORTRAN=ON`.

## Local transform

A complex-to-complex round trip of a sphere of frequencies.

```{literalinclude} ../../examples/fortran_c2c_local.f90
:language: fortran
:caption: examples/fortran_c2c_local.f90
```

## MPI

A distributed transform with the `mpi_f08` module. See
[MPI distribution](../concepts/distribution.md).

```{literalinclude} ../../examples/fortran_c2c_mpi.f90
:language: fortran
:caption: examples/fortran_c2c_mpi.f90
```
