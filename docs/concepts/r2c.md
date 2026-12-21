# Real-to-complex transforms

When the space-domain data is real, its frequency coefficients are conjugate-symmetric:

$$
\hat{f}(k_x, k_y, k_z) = \hat{f}^*(-k_x, -k_y, -k_z)
$$

so half of them are redundant. `spfft::Plan3DSparseR2C` therefore only stores frequencies with
$k_x \ge 0$:

- `x` must be in $[0,\ \lfloor N_x / 2 \rfloor]$. Negative `x` throw `spfft::InputError`.
- `y` and `z` may use standard or centered indexing (see [Frequency indices](indexing.md)).
- The dense buffer holds `dim_x` real values per row, without padding.
- As for `Plan3DSparseC2C`, the exponent signs are fixed: $+1$ for `backward()` (complex → real)
  and $-1$ for `forward()` (real → complex).

## Self-conjugate planes

The frequencies with $k_x \ge 0$ still contain some redundancy. On the plane $k_x = 0$ and, when
$N_x$ is even, on the Nyquist plane $k_x = N_x / 2$, a frequency and its conjugate partner are
both stored, because $-0 = 0$ and $-N_x/2 \equiv N_x/2$:

$$
\hat{f}(k_x, k_y, k_z) = \hat{f}^*(k_x, -k_y, -k_z) \quad \text{for } k_x \in \{0, N_x/2\}
$$

On these planes SpFFT reconstructs omitted conjugates from Hermitian symmetry, by z-column:

- **Columns at $\pm k_y$** ($k_y \ne 0$ and, for even $N_y$, $k_y \ne N_y / 2$): you may leave out
  the whole z-column at $-k_y$ when the column at $+k_y$ is given, or vice versa. If you give both
  columns, nothing is reconstructed in them, so they must hold the same pairs: each value
  $(k_x, k_y, k_z)$ in one needs its partner $(k_x, -k_y, -k_z)$ in the other. Other inputs are not
  supported, and their results depend on the processing unit.
- **The self-conjugate columns** at $k_y = 0$ and (for even $N_y$) $k_y = N_y / 2$: you may leave
  out the value at $-k_z$ when $+k_z$ is given, or vice versa, value by value.

Values given together with their partner must be consistent (conjugates of each other), as they
are for coefficients of real data.

Exact duplicate triplets are an error in both cases.

```{tip}
If your index set comes from a sphere or another symmetric shape, the simplest choice is to keep
all frequencies with $k_x \ge 0$, as in the example below. The frequencies with $k_x = 0$ then
include both partners of each pair.
```

## Example

```{literalinclude} ../../examples/r2c_local.cpp
:language: cpp
:start-after: "// [create-indices]"
:end-before: "// [create-indices]"
:dedent: 4
```

The full program is in [Real-to-complex example](../examples/r2c_local.md).
