# C API example

The complex-to-complex round trip with the C API. Functions that can fail return an
`SpfftError`, and every handle created with a `_create` function is released with the matching
`_destroy` function. See [Errors](../concepts/errors.md) and [Data layout](../concepts/layout.md#c-api).

```{literalinclude} ../../examples/c_api.c
:language: c
:caption: examples/c_api.c
```
