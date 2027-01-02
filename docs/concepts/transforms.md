# Transforms

A plan is created once for a grid size and a set of sparse frequencies, and can then execute
transforms any number of times. Creating a plan does the expensive setup: it analyzes the index
set, creates the FFT plans and allocates persistent buffers.

There are two plan types, each for `float` and `double`:

`spfft::Plan3DSparseC2C<T>`
: Complex frequencies to and from a complex grid.

`spfft::Plan3DSparseR2C<T>`
: Complex frequencies to and from a real grid. Only half of the frequencies are stored. See
  [Real-to-complex transforms](r2c.md).

## Definitions

With grid dimensions $N_x, N_y, N_z$, each plan computes two unnormalized discrete Fourier
transforms:

**Backward** (`backward()`, frequency → space)

$$
f(x, y, z) = \sum_{(k_x, k_y, k_z)} \hat{f}(k_x, k_y, k_z)\,
e^{2\pi i \left(\frac{k_x x}{N_x} + \frac{k_y y}{N_y} + \frac{k_z z}{N_z}\right)}
$$

**Forward** (`forward()`, space → frequency)

$$
\hat{f}(k_x, k_y, k_z) = \sum_{x, y, z} f(x, y, z)\,
e^{-2\pi i \left(\frac{k_x x}{N_x} + \frac{k_y y}{N_y} + \frac{k_z z}{N_z}\right)}
$$

The sum over $k$ runs over the sparse frequencies of the plan; all other frequencies are zero.
The forward transform computes only the frequencies of the plan.

### Exponent sign

The exponent signs are fixed: $+1$ for `backward()` and $-1$ for `forward()`.

For the opposite convention with `Plan3DSparseC2C`, create the plan with negated frequency
indices: a value stored at $-k$ contributes $e^{+2\pi i (-k) x / N} = e^{-2\pi i k x / N}$, so
both transforms change their sign, at no extra cost. The order of the sparse values stays the
same. Negate each index modulo the grid size, in
[standard indexing](indexing.md#standard-and-centered-indexing):

```cpp
// (k mod n) for k in standard or centered indexing, then negated: (n - k) mod n.
auto negate = [](spfft::IntType k, spfft::IntType n) { return (n - (k % n + n) % n) % n; };
for (std::size_t i = 0; i < indices.size(); i += 3) {
  indices[i] = negate(indices[i], dim_x);
  indices[i + 1] = negate(indices[i + 1], dim_y);
  indices[i + 2] = negate(indices[i + 2], dim_z);
}
```

Simply flipping the sign of centered indices fails for even $n$: the frequency $n / 2$ becomes
$-n / 2$, outside the centered range, and plan creation throws `spfft::InputError`. Distributed
plans are not affected otherwise: the negated z-columns of a rank still form whole columns.

`Plan3DSparseR2C` only accepts $x \ge 0$, so its indices cannot be negated. Conjugate the sparse
values instead (the input of `backward()`, the output of `forward()`): for real $f$,
$\sum_x f(x)\, e^{+2\pi i k x / N} = \hat{f}^*(k)$.

### Scaling

Both transforms take an optional `spfft::ScalingType`. `ScalingType::Full` scales the output by
$1 / (N_x N_y N_z)$; the default `ScalingType::None` leaves it unscaled. A round trip
`backward()` followed by `forward(..., ScalingType::Full)` reproduces the input.

## Applying a real field in space

Both plan types provide `backward_multiply_forward(input, multiplier, output, scaling)`, which
performs an unscaled backward transform, multiplies the dense grid pointwise by a real field, and
executes a forward transform with `scaling`:

```cpp
std::vector<double> field(plan.dense_buffer_size(1), 1.0);
std::vector<std::complex<double>> result(plan.sparse_buffer_size(batch_size));
plan.backward_multiply_forward(batch_size, freq.data(), field.data(), result.data(),
                               spfft::ScalingType::Full);
```

- `multiplier` holds one real value per local grid point (`dim_z_local() * dim_y() * dim_x()`
  elements) in `[z][y][x]` order and is shared across all transforms in a batch.
- The intermediate dense grid is managed by the plan. On the CPU, each worker processes one plane at
  a time; on the GPU, the forward x pass applies the multiplication as it loads each sample.
- `input`, `multiplier` and `output` must be disjoint. `scaling` applies once to the forward output.

## Batches

The `batch_size` given to every call is the number of transforms executed together. It is not a
property of the plan, so one plan can be used with different batch sizes. All ranks of a distributed
plan must pass the same `batch_size` and `scaling`. This is not checked, and a mismatch is undefined
behavior (see [MPI distribution](distribution.md#rules)). All transforms of a batch share the grid
and the index set, and their data is stored one after another in the buffers (see
[Data layout](layout.md)). Use a batch rather than separate calls when several data sets share a
grid and an index set, for example several wave functions.

Distributed GPU plans overlap MPI communication and FFTs within a batch, at the cost of more scratch
memory (see [Batches on GPUs](distribution.md#batches-on-gpus)).

## Local and distributed plans

Each plan type has two constructors:

- **Local plans** hold the whole grid on one process.
- **Distributed plans** take a `spfft::Communicator` and split the grid over MPI ranks. See
  [MPI distribution](distribution.md).

Both constructors require a `spfft::Options` argument. Pass a default-constructed object to
select a GPU when the build supports it and one is available, or the host otherwise.
See [GPU execution](gpu.md).

## Rules for executing transforms

- Transforms are **out-of-place**: `input` and `output` (and `multiplier` in
  `backward_multiply_forward()`) must not overlap.
- A pointer may be `nullptr` if its buffer size is 0, for example on a rank without local data.
- Calls on the **same plan** must not run concurrently. Different plans may run concurrently on
  different threads. Distributed plans that run concurrently need separate communicators and
  `MPI_THREAD_MULTIPLE` (see [MPI thread support](distribution.md#mpi-thread-support)). An allocator
  shared by concurrent plans must be thread-safe.
- Plans are **move-only**. A moved-from plan may only be destroyed or assigned to.

## Querying a plan

A plan reports everything needed to allocate and interpret buffers:

| Function | Meaning |
| --- | --- |
| `dim_x()`, `dim_y()`, `dim_z()` | Global grid dimensions. |
| `dim_z_local()`, `local_z_offset()` | This rank's z-slab of the dense grid. |
| `num_local_elements()` | Sparse frequencies per transform on this rank. |
| `num_global_elements()` | Sparse frequencies per transform on all ranks. |
| `dense_buffer_size(batch_size)` | Elements in the dense buffer of `batch_size` transforms (complex for C2C, real for R2C). |
| `sparse_buffer_size(batch_size)` | Complex elements in the sparse buffer of `batch_size` transforms. |
| `processing_unit()` | `Host` or `GPU` (resolved, never `Auto`). |
| `num_threads()` | Maximum number of CPU threads used by the plan. |
| `communicator()` | Communicator of a distributed plan, `std::nullopt` for local plans. |
| `gpu_device_id()`, `gpu_stream()` | GPU device and stream of a GPU plan, `std::nullopt` for host plans. |
| `gpu_direct()` | Whether a distributed GPU plan uses GPU-aware MPI, `std::nullopt` for host and local plans. |
