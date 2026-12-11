# Complex-to-complex example

Transforms the frequencies inside a sphere to a $16^3$ grid and back on the host, and checks
that the round trip reproduces the input. See [Transforms](../concepts/transforms.md) and
[Frequency indices](../concepts/indexing.md).

```{literalinclude} ../../examples/c2c_local.cpp
:language: cpp
:caption: examples/c2c_local.cpp
```

All examples are built with `-DSPFFT_BUILD_EXAMPLES=ON` (on in all CMake presets) and run as
tests when the tests are built too:

```console
$ cmake --preset default
$ cmake --build --preset default
$ ./build/default/examples/example_c2c_local
```
