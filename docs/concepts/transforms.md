# Transforms

A plan is created once for a grid size and a set of sparse frequencies, and can then execute
transforms any number of times. Creating a plan does the expensive setup: it analyzes the index
set, creates the FFT plans and allocates persistent buffers.

There are two plan types, each for `float` and `double`:

`spfft::PlanC2C<T>`
: Complex frequencies to and from a complex grid.

`spfft::PlanR2C<T>`
: Complex frequencies to and from a real grid. Only half of the frequencies are stored. See
  [Real-to-complex transforms](r2c.md).

## Definitions

With grid dimensions $N_x, N_y, N_z$, each plan computes two unnormalized discrete Fourier
transforms:

**Sparse to dense** (`sparse_to_dense()`)

$$
f(x, y, z) = \sum_{(k_x, k_y, k_z)} \hat{f}(k_x, k_y, k_z)\,
e^{\sigma 2\pi i \left(\frac{k_x x}{N_x} + \frac{k_y y}{N_y} + \frac{k_z z}{N_z}\right)}
$$

**Dense to sparse** (`dense_to_sparse()`)

$$
\hat{f}(k_x, k_y, k_z) = \sum_{x, y, z} f(x, y, z)\,
e^{-\sigma 2\pi i \left(\frac{k_x x}{N_x} + \frac{k_y y}{N_y} + \frac{k_z z}{N_z}\right)}
$$

The sum over $k$ runs over the sparse frequencies of the plan; all other frequencies are zero.
Dense to sparse computes only the frequencies of the plan.

### Exponent sign

For `PlanC2C`, the sign $\sigma$ is chosen at plan creation with `spfft::ExponentSign`:

| `ExponentSign` | `sparse_to_dense()` | `dense_to_sparse()` |
| --- | --- | --- |
| `Positive` | $e^{+2\pi i\ldots}$: the usual backward transform (frequency → space) | $e^{-2\pi i\ldots}$: the usual forward transform (space → frequency) |
| `Negative` | $e^{-2\pi i\ldots}$ | $e^{+2\pi i\ldots}$ |

`PlanR2C` always uses $\sigma = +1$. For the opposite convention, conjugate the sparse values:
for real $f$, $\sum_x f(x)\, e^{+2\pi i k x / N} = \hat{f}^*(k)$.

### Scaling

Both transforms take an optional `spfft::ScalingType`. `ScalingType::Full` scales the output by
$1 / (N_x N_y N_z)$; the default `ScalingType::None` leaves it unscaled. A round trip
`sparse_to_dense()` followed by `dense_to_sparse(..., ScalingType::Full)` reproduces the input.

## Batches

The `batch_size` given at plan creation is the number of transforms executed together by every
call. All transforms of a batch share the grid and the index set, and their data is stored one
after another in the buffers (see [Data layout](layout.md)). Use a batch rather than separate
calls when several data sets share a grid and an index set, for example several wave functions.

## Local and distributed plans

Each plan type has two constructors:

- **Local plans** hold the whole grid on one process.
- **Distributed plans** take a `spfft::Communicator` and split the grid over MPI ranks. See
  [MPI distribution](distribution.md).

Both execute on the host or on a GPU, depending on the `spfft::Options` they are created with. See
[GPU execution](gpu.md).

## Rules for executing transforms

- Transforms are **out-of-place**: `input` and `output` must not overlap.
- A pointer may be `nullptr` if its buffer size is 0, for example on a rank without local data.
- Calls on the **same plan** must not run concurrently. Different plans may run concurrently on
  different threads. Distributed plans that run concurrently need separate communicators, and an
  allocator shared by such plans must be thread-safe.
- Plans are **move-only**. A moved-from plan may only be destroyed or assigned to.

## Querying a plan

A plan reports everything needed to allocate and interpret buffers:

| Function | Meaning |
| --- | --- |
| `dense_buffer_size()` | Elements in the dense buffer (complex for C2C, real for R2C). |
| `sparse_buffer_size()` | Complex elements in the sparse buffer. |
| `num_local_elements()` | Sparse frequencies per transform on this rank. |
| `num_global_elements()` | Sparse frequencies per transform on all ranks. |
| `dim_z_local()`, `local_z_offset()` | This rank's z-slab of the dense grid. |
| `processing_unit()` | `Host` or `GPU` (resolved, never `Auto`). |
| `num_threads()` | CPU threads used by the plan. |
| `communicator()` | Communicator of a distributed plan, `std::nullopt` for local plans. |
