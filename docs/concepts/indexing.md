# Frequency indices

The sparse frequencies of a plan are given as a flat array of `(x, y, z)` triplets:

```cpp
indices[3 * i + 0] = x;
indices[3 * i + 1] = y;
indices[3 * i + 2] = z;
```

The number of frequencies is `indices.size() / 3` (in the C API it is passed separately). The
order of the triplets defines the order of the values in the sparse buffers: element `i` of a
sparse buffer belongs to triplet `i`.

## Standard and centered indexing

Each index can be given in one of two ranges, for a dimension of size $n$:

| Format | Range | Example, $n = 8$ |
| --- | --- | --- |
| Standard | $[0,\ n - 1]$ | `0 1 2 3 4 5 6 7` |
| Centered | $[\lfloor n/2 \rfloor - n + 1,\ \lfloor n/2 \rfloor]$ | `-3 -2 -1 0 1 2 3 4` |

Both describe the same frequencies: a negative centered index $k$ is the standard index $k + n$.

The format is detected **separately for each dimension**: if any index of a dimension is negative,
all indices of that dimension must be in the centered range, otherwise they must all be in the
standard range. Within one dimension, mixing a negative index with a standard index above
$\lfloor n/2 \rfloor$ is an error.

```{note}
In a `Plan3DSparseR2C`, `x` must always be in $[0,\ \lfloor N_x/2 \rfloor]$; see
[Real-to-complex transforms](r2c.md). `y` and `z` may use either format.
```

## Rules

- Every index must be inside its range, otherwise plan creation throws `spfft::InputError`
  (`SPFFT_INPUT_ERROR` in C).
- Each triplet may appear only once. Duplicates throw `spfft::InputError`.
- The index set may be empty, including on some ranks of a distributed plan.
- In a distributed plan, all frequencies with the same `(x, y)` must be on the same rank; see
  [MPI distribution](distribution.md).

## Choosing the index set

SpFFT does not require any particular shape. For plane-wave codes, the set is usually all
frequencies inside a sphere:

```{literalinclude} ../../examples/c2c_local.cpp
:language: cpp
:start-after: "// [create-indices]"
:end-before: "// [create-indices]"
:dedent: 4
```

Internally, frequencies are grouped into z-columns ("sticks"): all frequencies with the same
`(x, y)`. The fewer distinct columns an index set has, the less work the transform does in the z
direction.
