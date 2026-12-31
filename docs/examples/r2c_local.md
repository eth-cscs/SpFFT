# Real-to-complex example

A round trip between Hermitian frequency coefficients and a real grid. Only frequencies with
$k_x \ge 0$ are passed to the plan. See [Real-to-complex transforms](../concepts/r2c.md).

The example passes a default-constructed `spfft::Options` object to the plan. This selects a GPU
when the build supports it and one is available. The buffers are ordinary host memory, which
SpFFT copies to and from the device as needed.

```{literalinclude} ../../examples/r2c_local.cpp
:language: cpp
:caption: examples/r2c_local.cpp
```
