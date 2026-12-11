# MPI example

A distributed complex-to-complex transform. The space grid is split into z-slabs, and the z-columns
of a sphere of frequencies are dealt out to the ranks round-robin. See
[MPI distribution](../concepts/distribution.md).

```{literalinclude} ../../examples/c2c_mpi.cpp
:language: cpp
:caption: examples/c2c_mpi.cpp
```

Run it on any number of ranks:

```console
$ mpiexec -n 3 ./build/default/examples/example_c2c_mpi
```
