// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/config.h>
#include <spfft/communicator.hpp>
#include <spfft/options.hpp>
#include <spfft/types.hpp>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>

namespace spfft {

/**
 * @brief Sparse real-to-complex 3D FFT plan exploiting Hermitian symmetry.
 *
 * Computes the unnormalized 3D real-to-complex / complex-to-real Discrete Fourier Transform:
 * - **Backward** (`backward()`, complex frequency -> real space):
 *   @f$ f(x, y, z) = \sum_{k_x, k_y, k_z} \hat{f}(k_x, k_y, k_z)\, e^{+2\pi i (k_x x / N_x + k_y y
 * / N_y + k_z z / N_z)} @f$.
 * - **Forward** (`forward()`, real space -> complex frequency):
 *   @f$ \hat{f}(k_x, k_y, k_z) = \sum_{x, y, z} f(x, y, z)\, e^{-2\pi i (k_x x / N_x + k_y y / N_y
 * + k_z z / N_z)} @f$.
 *
 * Either transform is optionally scaled by @f$ 1 / (N_x N_y N_z) @f$ when @c ScalingType::Full
 * is requested. The exponent signs are fixed; for the opposite convention, conjugate the sparse
 * values (@f$ \sum_x f(x)\, e^{+2\pi i k x / N} = \hat{f}^*(k) @f$ for real @f$ f @f$): the
 * input of `backward()` and the output of `forward()`.
 *
 * Because real-valued space-domain data has conjugate-symmetric frequency coefficients
 * (@f$ \hat{f}(k_x, k_y, k_z) = \hat{f}^*(-k_x, -k_y, -k_z) @f$), only indices with
 * `x in [0, dim_x / 2]` are stored. The planes `x = 0` and, when `dim_x` is even, the Nyquist
 * plane `x = dim_x / 2` hold the conjugates of their own frequencies. On these planes, redundant
 * conjugate z-columns (at `-y` when `+y` is given) and the redundant halves (`-z` when `+z` is
 * given) of the self-conjugate z-columns at `y = 0` and, when `dim_y` is even, `y = dim_y / 2`
 * may be omitted and are reconstructed automatically from Hermitian symmetry. When both z-columns
 * at `+y` and `-y` are given, nothing is reconstructed in them, so each must hold the partner
 * `(x, -y, -z)` of every value `(x, y, z)` of the other (otherwise the results are undefined).
 * Providing redundant conjugate pairs is also allowed (exact duplicate `(x, y, z)` triplets still
 * throw
 * @c InputError).
 *
 * ## Memory layout
 *
 * **Dense real space-domain buffers** (input of forward, output of backward) are
 * stored tightly packed in row-major order with dimensions `[batch][z][y][x]`, where `x` is the
 * fastest-varying (contiguous) dimension and `batch` is the slowest:
 *
 * @code
 * offset = b * (dim_z_local * dim_y * dim_x)
 *        + z * (dim_y * dim_x)
 *        + y * dim_x
 *        + x;
 * @endcode
 *
 * For non-MPI plans, `dim_z_local == dim_z`.
 *
 * **Sparse complex frequency-domain buffers** (output of forward, input of backward)
 * are flat arrays laid out as `[batch][element]`:
 *
 * @code
 * offset = b * num_local_elements + i;
 * @endcode
 *
 * ## Indexing & MPI distribution
 *
 * The @p indices span stores `3 * num_local_elements()` values of type @c IntType as
 * contiguous `(x, y, z)` triplets: `indices[3*i] = x`, `indices[3*i + 1] = y`,
 * `indices[3*i + 2] = z`. `x` must be in `[0, dim_x / 2]`; `y` and `z` support both
 * standard indexing `[0, n - 1]` and centered indexing `[floor(n / 2) - n + 1, floor(n / 2)]`.
 *
 * For distributed (MPI) plans, the space domain is slab-decomposed along `z` (each rank
 * holds `dim_z_local` contiguous slices starting at `local_z_offset()`, with `dim_z_local >= 0`),
 * and the frequency domain is pencil-decomposed along `z`: all sparse elements belonging to the
 * same `(x, y)` z-column must reside on the same MPI rank. Empty local inputs (`dim_z_local == 0`
 * or `indices.empty()`) are valid. Exact duplicate `(x, y, z)` triplets or `(x, y)` columns split
 * across ranks throw @c InputError. If creating a distributed plan fails on any rank, it throws on
 * all ranks: the error of the failing rank there, and an error of the same type naming that rank
 * elsewhere.
 *
 * @warning Transforms of a distributed plan are collective, but do **not** check for consistency
 * between ranks, to avoid additional communication. All ranks must call the same transform
 * functions in the same order, with the same `batch_size` and `scaling`. Otherwise the behavior is
 * undefined: ranks may deadlock or compute wrong results. Invalid arguments and other errors are
 * only reported on the rank where they occur, while the other ranks may wait forever for its data.
 * After an error in a transform on some ranks only, the plan and all others sharing its
 * communicator must not be used for further transforms; typically, call `MPI_Abort()`.
 *
 * Transforms are out-of-place: `input` and `output` buffers must not alias or overlap.
 *
 * ## GPU execution
 *
 * When executing on GPU, buffer pointers passed to `backward()`, `forward()`, or
 * `backward_multiply_forward()` may reside in either host or device memory (automatically detected
 * by the library). Device memory must be memory of the plan's device or managed memory; device
 * memory of another GPU throws @c InputError.
 * - If no stream is configured in `Options`, the library manages its own stream and
 * all transforms synchronize before returning.
 * - If a stream is explicitly configured (including `nullptr` for the default stream 0), execution
 *   on device pointers is enqueued asynchronously on that stream, with host synchronization for
 *   host I/O pointers and around MPI collectives. Any user-provided stream must remain valid for
 *   the lifetime of the plan and any pending execution on it.
 *
 * GPU device and stream are configured with Options::set_gpu_device_id() and
 * Options::set_gpu_stream().
 *
 * Scratch workspace memory is requested transiently from the configured @c Allocator during
 * transform execution (and persistent internal buffers may be allocated at plan creation).
 * Distributed GPU plans overlap MPI exchanges and FFTs within a batch. For batch sizes above 1,
 * this needs scratch memory for two sets of exchange buffers instead of one, independent of the
 * batch size.
 *
 * ## Thread safety & ownership
 *
 * Concurrent transform calls on the same plan instance are not thread-safe. Distinct plans may be
 * constructed and executed concurrently. For distributed plans, this requires separate
 * @c Communicator instances and MPI initialized with `MPI_THREAD_MULTIPLE`. Any shared
 * @c Allocator must be thread-safe.
 *
 * This class is move-only (not copyable). A moved-from plan may only be destroyed or assigned to;
 * calling member functions on a moved-from plan is undefined behavior.
 *
 * @tparam T Value type (@c float or @c double).
 */
template <SupportedFloat T>
class SPFFT_EXPORT Plan3DSparseR2C {
public:
  using ValueType = T;

  /**
   * @brief Create a local (non-MPI) real-to-complex plan.
   * @param dim_x      Full grid size along x (must be >= 1).
   * @param dim_y      Full grid size along y (must be >= 1).
   * @param dim_z      Full grid size along z (must be >= 1).
   * @param indices    Sparse frequency-domain indices as contiguous `(x, y, z)` triplets (may be
   *                   empty), with `x in [0, dim_x / 2]`. The number of elements is
   *                   `indices.size() / 3`.
   * @param opts       Required execution options. Pass a default-constructed @c Options object
   *                   to use the standard settings.
   * @throws InputError          If any parameter or index is invalid, if `indices.size()` is not a
   *                             multiple of 3, if `indices.size() / 3` exceeds `IntType` max, or
   *                             if duplicate triplets are provided.
   * @throws NotImplementedError If `ProcessingUnit::GPU` is requested on a build without GPU
   *                             support.
   * @throws MemoryAllocError    If internal buffer allocation fails.
   * @throws GPUError            If a GPU runtime error occurs.
   * @throws GPUFFTError         If runtime compilation of GPU FFT kernels fails.
   */
  Plan3DSparseR2C(IntType dim_x, IntType dim_y, IntType dim_z, std::span<const IntType> indices,
                  const Options& opts);

  /**
   * @brief Create a distributed (MPI) real-to-complex plan.
   *
   * The space-domain z-dimension is slab-decomposed across MPI ranks (rank `r` owns
   * `dim_z_local` contiguous z-slices starting at `local_z_offset()`). In frequency space,
   * all sparse indices sharing the same `(x, y)` z-column must belong to the same rank.
   *
   * Requires a Communicator, which can only be created with spfft::mpi::make_communicator()
   * from `<spfft/mpi.hpp>` in builds with MPI support.
   *
   * @param comm        Communicator. The plan shares a reference to @p comm's underlying MPI
   *                    communicator without calling `MPI_Comm_dup` again. Create separate
   *                    Communicators to execute distributed plans concurrently.
   * @param dim_x       Full grid size along x (must be >= 1).
   * @param dim_y       Full grid size along y (must be >= 1).
   * @param dim_z       Full (global) grid size along z (must be >= 1).
   * @param dim_z_local Number of z-slices assigned to this rank (`>= 0`, sum across ranks ==
   *                    `dim_z`).
   * @param indices     Sparse frequency-domain indices on this rank as contiguous `(x, y, z)`
   *                    triplets (may be empty), with `x in [0, dim_x / 2]`. The number of local
   *                    elements is `indices.size() / 3`.
   * @param opts        Required execution options. Prepare them on each rank before entering
   *                    the collective constructor. The caller handles argument preparation errors.
   * @throws InputError          If any parameter or index is invalid, if `indices.size()` is not a
   *                             multiple of 3, if `indices.size() / 3` exceeds `IntType` max, if
   *                             duplicate triplets are provided, if an `(x, y)` column is split
   *                             across ranks, if the processing unit, transform type or
   *                             precision differs between ranks, or if a rank exchanges more
   *                             than 2^31 - 1 complex values per transform.
   * @throws NotImplementedError If `ProcessingUnit::GPU` is requested on a build without GPU
   *                             support, or if the library was built without MPI support.
   * @throws MemoryAllocError    If internal buffer allocation fails.
   * @throws MPIError            If an MPI call fails and the error handler of the communicator
   *                             returns errors (by default, MPI ends the program).
   * @throws GPUError            If a GPU runtime error occurs.
   * @throws GPUFFTError         If runtime compilation of GPU FFT kernels fails.
   */
  Plan3DSparseR2C(const Communicator& comm, IntType dim_x, IntType dim_y, IntType dim_z,
                  IntType dim_z_local, std::span<const IntType> indices, const Options& opts);

  ~Plan3DSparseR2C();

  Plan3DSparseR2C(Plan3DSparseR2C&&) noexcept;
  Plan3DSparseR2C& operator=(Plan3DSparseR2C&&) noexcept;

  Plan3DSparseR2C(const Plan3DSparseR2C&) = delete;
  Plan3DSparseR2C& operator=(const Plan3DSparseR2C&) = delete;

  /**
   * @brief Execute the backward (complex frequency -> real space) transform.
   *
   * Must be out-of-place (`input` and `output` must not alias or overlap). Either pointer may be
   * @c nullptr if its corresponding buffer size is 0.
   *
   * @param batch_size Number of transforms to execute (must be >= 1). Must be the same on all
   *                   ranks of a distributed plan, which is not checked.
   * @param input      Sparse complex input in `[batch][element]` order, with
   *                   `sparse_buffer_size(batch_size)` complex elements (host or device
   *                   memory on GPU).
   * @param output     Dense real output in `[batch][z][y][x]` order, with
   *                   `dense_buffer_size(batch_size)` real elements (host or device memory
   *                   on GPU).
   * @param scaling    Scaling to apply to the output. Must be the same on all ranks of a
   *                   distributed plan, which is not checked.
   * @throws InputError       If @p batch_size or @p scaling is invalid, or if @p input or
   *                          @p output is null for a non-zero buffer size.
   * @throws MemoryAllocError If scratch workspace allocation fails.
   * @throws MPIError         If an MPI call fails.
   * @throws GPUError         If a GPU runtime error occurs.
   */
  void backward(IntType batch_size, const std::complex<T>* input, T* output,
                ScalingType scaling = ScalingType::None);

  /**
   * @brief Execute the forward (real space -> complex frequency) transform.
   *
   * Must be out-of-place (`input` and `output` must not alias or overlap). Either pointer may be
   * @c nullptr if its corresponding buffer size is 0.
   *
   * @param batch_size Number of transforms to execute (must be >= 1). Must be the same on all
   *                   ranks of a distributed plan, which is not checked.
   * @param input      Dense real input in `[batch][z][y][x]` order, with
   *                   `dense_buffer_size(batch_size)` real elements (host or device memory
   *                   on GPU).
   * @param output     Sparse complex output in `[batch][element]` order, with
   *                   `sparse_buffer_size(batch_size)` complex elements (host or device
   *                   memory on GPU).
   * @param scaling    Scaling to apply to the output. Must be the same on all ranks of a
   *                   distributed plan, which is not checked.
   * @throws InputError       If @p batch_size or @p scaling is invalid, or if @p input or
   *                          @p output is null for a non-zero buffer size.
   * @throws MemoryAllocError If scratch workspace allocation fails.
   * @throws MPIError         If an MPI call fails.
   * @throws GPUError         If a GPU runtime error occurs.
   */
  void forward(IntType batch_size, const T* input, std::complex<T>* output,
               ScalingType scaling = ScalingType::None);

  /**
   * @brief Transform to space, multiply pointwise by a real field, then transform back.
   *
   * Equivalent to an unscaled backward(), multiplication, and forward() with @p scaling.
   * The same field is used for every batch. All buffers must be disjoint and may be null
   * only when their local size is zero. GPU plans accept host or device pointers.
   *
   * @param batch_size Number of transforms to execute (must be >= 1). Must be the same on all
   *                   ranks of a distributed plan, which is not checked.
   * @param input Sparse input of sparse_buffer_size(batch_size) complex elements.
   * @param multiplier Real field of dim_z_local() * dim_y() * dim_x() elements in [z][y][x] order.
   * @param output Sparse output of sparse_buffer_size(batch_size) complex elements.
   * @param scaling Scaling applied once to the forward result. Must be the same on all ranks of
   *                a distributed plan, which is not checked.
   * @throws InputError For an invalid batch size or scaling, invalid pointers or
   *                    overlapping buffers.
   * @throws MemoryAllocError If scratch allocation fails.
   * @throws MPIError If an MPI call fails.
   * @throws GPUError If a GPU runtime error occurs.
   */
  void backward_multiply_forward(IntType batch_size, const std::complex<T>* input,
                                 const T* multiplier, std::complex<T>* output,
                                 ScalingType scaling = ScalingType::None);

  /** @brief Global grid dimension along x. */
  [[nodiscard]] IntType dim_x() const noexcept;

  /** @brief Global grid dimension along y. */
  [[nodiscard]] IntType dim_y() const noexcept;

  /** @brief Global grid dimension along z. */
  [[nodiscard]] IntType dim_z() const noexcept;

  /** @brief Number of space-domain z-slices owned by this rank (`dim_z()` for local plans). */
  [[nodiscard]] IntType dim_z_local() const noexcept;

  /** @brief Global starting z-index of this rank's space-domain slab (`0` for local plans). */
  [[nodiscard]] IntType local_z_offset() const noexcept;

  /** @brief Number of sparse frequency-domain elements per transform on this rank. */
  [[nodiscard]] IntType num_local_elements() const noexcept;

  /** @brief Total number of sparse frequency-domain elements per transform across all ranks. */
  [[nodiscard]] std::int64_t num_global_elements() const noexcept;

  /**
   * @brief Number of real elements in the dense buffer of @p batch_size transforms
   *        (`batch_size * dim_z_local * dim_y * dim_x`).
   * @throws InputError If @p batch_size is < 1 or the size overflows.
   */
  [[nodiscard]] std::size_t dense_buffer_size(IntType batch_size) const;

  /**
   * @brief Number of complex elements in the sparse buffer of @p batch_size transforms
   *        (`batch_size * num_local_elements`).
   * @throws InputError If @p batch_size is < 1 or the size overflows.
   */
  [[nodiscard]] std::size_t sparse_buffer_size(IntType batch_size) const;

  /** @brief Resolved processing unit used by this plan (`Host` or `GPU`, never `Auto`). */
  [[nodiscard]] ProcessingUnit processing_unit() const noexcept;

  /** @brief Maximum number of CPU threads used by this plan (always 1 for GPU plans or builds
   * without multi-threading support). A transform may run with fewer. */
  [[nodiscard]] IntType num_threads() const noexcept;

  /**
   * @brief Communicator used by this plan, or @c std::nullopt for local plans.
   *
   * Use spfft::mpi::native_handle() to obtain the underlying `MPI_Comm`.
   */
  [[nodiscard]] std::optional<Communicator> communicator() const noexcept;

  /** @brief GPU device ordinal bound to this plan, or @c std::nullopt if it executes on host. */
  [[nodiscard]] std::optional<IntType> gpu_device_id() const noexcept;

  /**
   * @brief GPU stream used by this plan as @c void*, or @c std::nullopt if it executes on host.
   *
   * For GPU plans, the returned value may be @c nullptr if the plan uses the default stream
   * (stream 0), or the non-null user/library stream handle otherwise.
   */
  [[nodiscard]] std::optional<void*> gpu_stream() const noexcept;

  /**
   * @brief Whether this distributed GPU plan uses GPU-aware MPI (GPUDirect), or @c std::nullopt
   *        if it executes on host or is a local (non-MPI) plan.
   */
  [[nodiscard]] std::optional<bool> gpu_direct() const noexcept;

private:
  struct SPFFT_NO_EXPORT Impl;
  std::unique_ptr<Impl> impl_;
};

extern template class Plan3DSparseR2C<float>;
extern template class Plan3DSparseR2C<double>;

}  // namespace spfft
