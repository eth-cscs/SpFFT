/* SPDX-License-Identifier: BSD-3-Clause */

#pragma once

#include <spfft/config.h>
#include <spfft/enums.h>
#include <spfft/errors.h>

#include <stddef.h>
#include <stdint.h>

/*
 * Feature-specific C APIs are declared in separate headers, so that this header never
 * requires MPI or GPU headers:
 *   #include <spfft/spfft_mpi.h>  (builds with MPI support)
 *   #include <spfft/spfft_gpu.h>  (builds with CUDA or HIP support)
 */

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @name Opaque handle types
 * Handles are created with the corresponding `_create` function and must be
 * freed with the matching `_destroy` function. On failure, `_create` functions
 * set the output handle to NULL (if the output pointer is non-NULL). Passing
 * NULL to any `_destroy` function is a safe no-op returning SPFFT_SUCCESS.
 * @{
 */
typedef struct SpfftComm_s* SpfftComm;
typedef const struct SpfftComm_s* SpfftConstComm;
typedef struct SpfftOptions_s* SpfftOptions;
typedef const struct SpfftOptions_s* SpfftConstOptions;
typedef struct SpfftPlan3DSparseC2CFloat_s* SpfftPlan3DSparseC2CFloat;
typedef const struct SpfftPlan3DSparseC2CFloat_s* SpfftConstPlan3DSparseC2CFloat;
typedef struct SpfftPlan3DSparseC2CDouble_s* SpfftPlan3DSparseC2CDouble;
typedef const struct SpfftPlan3DSparseC2CDouble_s* SpfftConstPlan3DSparseC2CDouble;
typedef struct SpfftPlan3DSparseR2CFloat_s* SpfftPlan3DSparseR2CFloat;
typedef const struct SpfftPlan3DSparseR2CFloat_s* SpfftConstPlan3DSparseR2CFloat;
typedef struct SpfftPlan3DSparseR2CDouble_s* SpfftPlan3DSparseR2CDouble;
typedef const struct SpfftPlan3DSparseR2CDouble_s* SpfftConstPlan3DSparseR2CDouble;
/** @} */

/* ============================================================
 * Library Version & Capabilities
 * ============================================================ */

/** @brief Semantic version of the SpFFT library. */
typedef struct SpfftVersion {
  int32_t major;
  int32_t minor;
  int32_t patch;
} SpfftVersion;

/** @brief Return the runtime version of the linked SpFFT library. */
SPFFT_EXPORT SpfftVersion spfft_version(void);

/** @brief Return 1 if the library was built with MPI support, 0 otherwise. */
SPFFT_EXPORT int spfft_has_mpi(void);

/** @brief Return 1 if the library was built with GPU (CUDA or HIP) support, 0 otherwise. */
SPFFT_EXPORT int spfft_has_gpu(void);

/** @brief Return 1 if the library was built with GPU support and at least one GPU device is
 *         available at runtime, 0 otherwise. */
SPFFT_EXPORT int spfft_has_gpu_device(void);

/* ============================================================
 * Custom Allocator
 * ============================================================ */

/**
 * @brief Allocation callback for custom C allocators.
 *
 * Plans request scratch workspace transiently during transform execution and may also
 * allocate persistent internal buffers at plan creation. SpFFT never calls this callback with
 * `size == 0`.
 *
 * @param[in] size        Number of bytes to allocate (always > 0).
 * @param[in] alignment   Minimum alignment in bytes (power of two).
 * @param[in] memory_type Memory space (host, pinned host, or GPU).
 * @param[in] gpu_stream  Active GPU stream handle for stream-ordered GPU or pinned host
 *                        allocations, or NULL if no stream applies (or default stream 0).
 * @param[in] user_data   Opaque user context pointer from SpfftAllocator.
 * @return Pointer to allocated memory, or NULL on allocation failure.
 */
typedef void* (*SpfftAllocFunc)(size_t size, size_t alignment, SpfftMemoryType memory_type,
                                void* gpu_stream, void* user_data);

/**
 * @brief Deallocation callback for custom C allocators.
 *
 * For `SPFFT_MEM_GPU` and `SPFFT_MEM_PINNED`, @p ptr may still be referenced by work enqueued on
 * @p gpu_stream, also when it is NULL (the default stream 0, e.g. after
 * spfft_gpu_options_set_stream() with NULL). The allocator must ensure @p ptr is not freed on the
 * host or reused on another stream before preceding work on
 * @p gpu_stream completes (e.g. via stream-ordered free or stream synchronization).
 *
 * This callback may also be invoked during plan destruction (`spfft_plan_*_destroy()`).
 *
 * @param[in] ptr         Pointer returned by SpfftAllocFunc (may be NULL).
 * @param[in] size        Size in bytes originally passed to SpfftAllocFunc.
 * @param[in] alignment   Alignment in bytes originally passed to SpfftAllocFunc.
 * @param[in] memory_type Memory space originally passed to SpfftAllocFunc.
 * @param[in] gpu_stream  GPU stream on which preceding work using @p ptr was enqueued, or NULL.
 * @param[in] user_data   Opaque user context pointer from SpfftAllocator.
 */
typedef void (*SpfftDeallocFunc)(void* ptr, size_t size, size_t alignment,
                                 SpfftMemoryType memory_type, void* gpu_stream, void* user_data);

/**
 * @brief Custom allocator descriptor for SpFFT plans.
 *
 * Both @c allocate and @c deallocate must be non-NULL when registering a custom allocator.
 * Callbacks and @c user_data must remain valid until all plans created with these options have
 * been destroyed.
 */
typedef struct SpfftAllocator {
  SpfftAllocFunc allocate;
  SpfftDeallocFunc deallocate;
  void* user_data;
} SpfftAllocator;

/**
 * @name Communicator
 * Opaque handle to the MPI communicator used by distributed plans. Handles can only be
 * created with spfft_mpi_comm_create() or spfft_mpi_comm_create_fortran() from
 * `<spfft/spfft_mpi.h>`, which exists only in builds with MPI support. The underlying
 * communicator is shared by all handles and plans referring to it and released with
 * `MPI_Comm_free` when the last of them is destroyed. This must happen before `MPI_Finalize` is
 * called.
 *
 * In builds without MPI support, spfft_comm_destroy(NULL) returns SPFFT_SUCCESS and all
 * other communicator functions return SPFFT_NOT_IMPLEMENTED_ERROR (or SPFFT_INPUT_ERROR for
 * NULL handles).
 * @{
 */

/** @brief Destroy a communicator handle (may be NULL). Plans created with it stay valid. */
SPFFT_EXPORT SpfftError spfft_comm_destroy(SpfftComm comm);

/** @brief Rank of the calling process within @p comm. */
SPFFT_EXPORT SpfftError spfft_comm_rank(SpfftConstComm comm, int32_t* rank);

/** @brief Number of processes in @p comm. */
SPFFT_EXPORT SpfftError spfft_comm_size(SpfftConstComm comm, int32_t* size);

/** @} */

/**
 * @name Options
 * Options that only apply to GPU builds are set with the functions in `<spfft/spfft_gpu.h>`.
 *
 * For optional getters taking a `has_value` out-parameter, `*has_value` is set to 1 if the
 * option is configured and 0 otherwise; when `*has_value == 0`, the value out-parameter is
 * left unmodified.
 * @{
 */

/** @brief Create a default options object. */
SPFFT_EXPORT SpfftError spfft_options_create(SpfftOptions* opts);

/** @brief Destroy an options object (may be NULL). */
SPFFT_EXPORT SpfftError spfft_options_destroy(SpfftOptions opts);

/**
 * @brief Set the processing unit.
 *
 * This is a runtime choice available in every build. Requesting SPFFT_PU_GPU from a build
 * without GPU support makes plan creation return SPFFT_NOT_IMPLEMENTED_ERROR.
 */
SPFFT_EXPORT SpfftError spfft_options_set_processing_unit(SpfftOptions opts,
                                                          SpfftProcessingUnit pu);

/** @brief Get the processing unit. */
SPFFT_EXPORT SpfftError spfft_options_processing_unit(SpfftConstOptions opts,
                                                      SpfftProcessingUnit* pu);

/**
 * @brief Set the number of CPU threads for host execution (must be >= 1).
 *
 * Ignored for GPU plans and capped to 1 in builds without multi-threading support.
 */
SPFFT_EXPORT SpfftError spfft_options_set_num_threads(SpfftOptions opts, int32_t num_threads);

/** @brief Clear any previously configured CPU thread count (revert to library default). */
SPFFT_EXPORT SpfftError spfft_options_clear_num_threads(SpfftOptions opts);

/** @brief Get the configured CPU thread count (`has_value` is 1 if set, 0 otherwise). */
SPFFT_EXPORT SpfftError spfft_options_num_threads(SpfftConstOptions opts, int32_t* num_threads,
                                                  int* has_value);

/**
 * @brief Set a custom allocator for transient scratch and internal allocations.
 * @param[in] opts      Options handle.
 * @param[in] allocator Pointer to allocator descriptor (copied internally), or NULL to
 *                      revert to the library default allocator.
 */
SPFFT_EXPORT SpfftError spfft_options_set_allocator(SpfftOptions opts,
                                                    const SpfftAllocator* allocator);

/**
 * @brief Get the configured custom allocator (`has_value` is 1 if a custom allocator is set,
 *        0 if the library default is used).
 */
SPFFT_EXPORT SpfftError spfft_options_allocator(SpfftConstOptions opts, SpfftAllocator* allocator,
                                                int* has_value);

/** @} */

/**
 * @name Plan3DSparseC2C, single precision
 * Dense buffers are in row-major [batch][z][y][x] order (x fastest):
 *
 * @code
 * offset = b*(dim_z_local*dim_y*dim_x) + z*(dim_y*dim_x) + y*dim_x + x
 * @endcode
 *
 * Complex values are interleaved (real, imag) pairs (binary-compatible with C99 `float _Complex`),
 * so the float array has 2 * dense_buffer_size elements.
 *
 * Sparse buffers are [batch][element] order:
 *
 * @code
 * offset = b*num_local_elements + i
 * @endcode
 *
 * with 2 floats per complex element (2 * sparse_buffer_size floats).
 *
 * Indices are contiguous `(x, y, z)` triplets, in standard `[0, n - 1]` or centered
 * `[floor(n / 2) - n + 1, floor(n / 2)]` indexing for each dimension `n`:
 *
 * @code
 * indices[3*i]=x, indices[3*i+1]=y, indices[3*i+2]=z
 * @endcode
 *
 * Duplicate triplets or (x, y) z-columns split across MPI ranks return SPFFT_INPUT_ERROR. If
 * creating a distributed plan fails on any rank, it fails on all ranks with the same error code.
 * The processing unit, transform type and precision must be the same on all ranks.
 *
 * Empty local inputs (dim_z_local == 0 or num_local_elements == 0) are valid; `indices` may be NULL
 * when num_local_elements == 0, and `input`/`output` may be NULL when their buffer size is 0.
 *
 * @warning Transforms of a distributed plan are collective, but do **not** check for consistency
 * between ranks, to avoid additional communication. All ranks must call the same transform
 * functions in the same order, with the same `batch_size` and `scaling`. Otherwise the behavior is
 * undefined: ranks may deadlock or compute wrong results. Invalid arguments and other errors are
 * only returned on the rank where they occur, while the other ranks may wait forever for its data.
 * After an error in a transform on some ranks only, the plan and all others sharing its
 * communicator must not be used for further transforms; typically, call `MPI_Abort()`.
 *
 * The backward transform (sparse frequency -> dense space) uses the exponent sign +1 and the
 * forward transform (dense space -> sparse frequency) the exponent sign -1. Both transforms
 * optionally scale their output by `1 / (dim_x * dim_y * dim_z)`.
 *
 * Every transform call executes `batch_size` transforms (must be >= 1, and the same on all ranks of
 * a distributed plan). The buffer size functions return the sizes for a given `batch_size`.
 * Distributed GPU plans overlap MPI exchanges and FFTs within a batch. For batch sizes above 1,
 * this needs scratch memory for two sets of exchange buffers instead of one, independent of the
 * batch size.
 *
 * Transforms are out-of-place: `input` and `output` must not alias or overlap.
 *
 * `opts` may be NULL to use default options.
 *
 * On GPU, input/output pointers may reside in host or device memory (automatically detected).
 * Device memory must be memory of the plan's device or managed memory; device memory of another
 * GPU returns SPFFT_INPUT_ERROR.
 *
 * If no stream is configured in `opts`, backward/forward synchronize before
 * returning. If a stream is explicitly configured (including NULL for default stream 0), execution
 * on device pointers is enqueued asynchronously on that stream, with host synchronization for host
 * I/O pointers and around MPI collectives.
 *
 * Concurrent backward/forward calls on the same plan are not thread-safe. Distinct
 * plans may execute concurrently (distributed plans require separate communicators,
 * each from its own spfft_mpi_comm_create() call, and MPI initialized with
 * `MPI_THREAD_MULTIPLE`).
 * @{
 */

/**
 * @brief Create a local plan from @p num_elements index triplets. @p opts may be NULL to use the
 *        default options.
 */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_float_create(SpfftPlan3DSparseC2CFloat* plan,
                                                              int32_t dim_x, int32_t dim_y,
                                                              int32_t dim_z, int32_t num_elements,
                                                              const int32_t* indices,
                                                              SpfftConstOptions opts);

/**
 * @brief Create a distributed plan.
 *
 * @p comm is created with spfft_mpi_comm_create() or spfft_mpi_comm_create_fortran() and may be
 * destroyed right after this call; the plan shares a reference to its underlying MPI communicator
 * (no extra `MPI_Comm_dup`). Create separate communicators to execute distributed plans
 * concurrently. `dim_z_local` must be >= 0 (sum across ranks == `dim_z`).
 */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_float_create_distributed(
    SpfftPlan3DSparseC2CFloat* plan, SpfftConstComm comm, int32_t dim_x, int32_t dim_y,
    int32_t dim_z, int32_t dim_z_local, int32_t num_local_elements, const int32_t* indices,
    SpfftConstOptions opts);

/** @brief Destroy a plan handle (may be NULL). */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_float_destroy(SpfftPlan3DSparseC2CFloat plan);

/**
 * @brief Execute the backward transform. @p input is the sparse buffer, @p output the
 *        dense buffer.
 */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_float_backward(SpfftPlan3DSparseC2CFloat plan,
                                                                int32_t batch_size,
                                                                const float* input, float* output,
                                                                SpfftScalingType scaling);

/**
 * @brief Execute the forward transform. @p input is the dense buffer, @p output the
 *        sparse buffer.
 */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_float_forward(SpfftPlan3DSparseC2CFloat plan,
                                                               int32_t batch_size,
                                                               const float* input, float* output,
                                                               SpfftScalingType scaling);

/**
 * @brief Transform to space, multiply pointwise by a real field, then transform back.
 *
 * Equivalent to an unscaled backward transform, multiplication by @p multiplier
 * (`dim_z_local * dim_y * dim_x` real floats in `[z][y][x]` order, reused for every batch), and a
 * forward transform with @p scaling. All three buffers must be disjoint.
 */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_float_backward_multiply_forward(
    SpfftPlan3DSparseC2CFloat plan, int32_t batch_size, const float* input, const float* multiplier,
    float* output, SpfftScalingType scaling);

SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_float_dim_x(SpfftConstPlan3DSparseC2CFloat plan,
                                                             int32_t* dim_x);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_float_dim_y(SpfftConstPlan3DSparseC2CFloat plan,
                                                             int32_t* dim_y);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_float_dim_z(SpfftConstPlan3DSparseC2CFloat plan,
                                                             int32_t* dim_z);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_float_dim_z_local(
    SpfftConstPlan3DSparseC2CFloat plan, int32_t* dim_z_local);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_float_local_z_offset(
    SpfftConstPlan3DSparseC2CFloat plan, int32_t* local_z_offset);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_float_num_local_elements(
    SpfftConstPlan3DSparseC2CFloat plan, int32_t* num_local_elements);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_float_num_global_elements(
    SpfftConstPlan3DSparseC2CFloat plan, int64_t* num_global_elements);
/** @brief Dense buffer size in complex elements (2 * size float values). */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_float_dense_buffer_size(
    SpfftConstPlan3DSparseC2CFloat plan, int32_t batch_size, size_t* dense_buffer_size);
/** @brief Sparse buffer size in complex elements (2 * size float values). */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_float_sparse_buffer_size(
    SpfftConstPlan3DSparseC2CFloat plan, int32_t batch_size, size_t* sparse_buffer_size);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_float_processing_unit(
    SpfftConstPlan3DSparseC2CFloat plan, SpfftProcessingUnit* pu);
/** @brief Maximum number of CPU threads used by this plan (always 1 for GPU plans or
 *         single-threaded builds). A transform may run with fewer. */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_float_num_threads(
    SpfftConstPlan3DSparseC2CFloat plan, int32_t* num_threads);
/**
 * @brief Communicator of a distributed plan. If `*has_value == 1`, @p comm is a new handle
 *        that must be released with spfft_comm_destroy(); local plans set `*has_value = 0`
 *        and leave `*comm` unmodified.
 */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_float_communicator(
    SpfftConstPlan3DSparseC2CFloat plan, SpfftComm* comm, int* has_value);

/** @} */

/**
 * @name Plan3DSparseC2C, double precision
 * Same memory layout and semantics as Plan3DSparseC2C float (see above) with double-precision
 * values.
 * @{
 */

/**
 * @brief Create a local plan from @p num_elements index triplets. @p opts may be NULL to use the
 *        default options.
 */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_double_create(SpfftPlan3DSparseC2CDouble* plan,
                                                               int32_t dim_x, int32_t dim_y,
                                                               int32_t dim_z, int32_t num_elements,
                                                               const int32_t* indices,
                                                               SpfftConstOptions opts);

/**
 * @brief Create a distributed plan. Shares a reference to @p comm's underlying MPI communicator
 *        (no extra `MPI_Comm_dup`). See spfft_plan_3d_sparse_c2c_float_create_distributed().
 */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_double_create_distributed(
    SpfftPlan3DSparseC2CDouble* plan, SpfftConstComm comm, int32_t dim_x, int32_t dim_y,
    int32_t dim_z, int32_t dim_z_local, int32_t num_local_elements, const int32_t* indices,
    SpfftConstOptions opts);

/** @brief Destroy a plan handle (may be NULL). */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_double_destroy(SpfftPlan3DSparseC2CDouble plan);

/**
 * @brief Execute the backward transform. @p input is the sparse buffer, @p output the
 *        dense buffer.
 */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_double_backward(SpfftPlan3DSparseC2CDouble plan,
                                                                 int32_t batch_size,
                                                                 const double* input,
                                                                 double* output,
                                                                 SpfftScalingType scaling);

/**
 * @brief Execute the forward transform. @p input is the dense buffer, @p output the
 *        sparse buffer.
 */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_double_forward(SpfftPlan3DSparseC2CDouble plan,
                                                                int32_t batch_size,
                                                                const double* input, double* output,
                                                                SpfftScalingType scaling);

/**
 * @brief Transform to space, multiply pointwise by a real field, then transform back.
 *
 * Equivalent to an unscaled backward transform, multiplication by @p multiplier
 * (`dim_z_local * dim_y * dim_x` real doubles in `[z][y][x]` order, reused for every batch), and
 * a forward transform with @p scaling. All three buffers must be disjoint.
 */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_double_backward_multiply_forward(
    SpfftPlan3DSparseC2CDouble plan, int32_t batch_size, const double* input,
    const double* multiplier, double* output, SpfftScalingType scaling);

SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_double_dim_x(SpfftConstPlan3DSparseC2CDouble plan,
                                                              int32_t* dim_x);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_double_dim_y(SpfftConstPlan3DSparseC2CDouble plan,
                                                              int32_t* dim_y);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_double_dim_z(SpfftConstPlan3DSparseC2CDouble plan,
                                                              int32_t* dim_z);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_double_dim_z_local(
    SpfftConstPlan3DSparseC2CDouble plan, int32_t* dim_z_local);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_double_local_z_offset(
    SpfftConstPlan3DSparseC2CDouble plan, int32_t* local_z_offset);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_double_num_local_elements(
    SpfftConstPlan3DSparseC2CDouble plan, int32_t* num_local_elements);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_double_num_global_elements(
    SpfftConstPlan3DSparseC2CDouble plan, int64_t* num_global_elements);
/** @brief Dense buffer size in complex elements (2 * size double values). */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_double_dense_buffer_size(
    SpfftConstPlan3DSparseC2CDouble plan, int32_t batch_size, size_t* dense_buffer_size);
/** @brief Sparse buffer size in complex elements (2 * size double values). */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_double_sparse_buffer_size(
    SpfftConstPlan3DSparseC2CDouble plan, int32_t batch_size, size_t* sparse_buffer_size);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_double_processing_unit(
    SpfftConstPlan3DSparseC2CDouble plan, SpfftProcessingUnit* pu);
/** @brief Maximum number of CPU threads used by this plan (always 1 for GPU plans or
 *         single-threaded builds). A transform may run with fewer. */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_double_num_threads(
    SpfftConstPlan3DSparseC2CDouble plan, int32_t* num_threads);
/**
 * @brief Communicator of a distributed plan. If `*has_value == 1`, @p comm is a new handle
 *        that must be released with spfft_comm_destroy(); local plans set `*has_value = 0`
 *        and leave `*comm` unmodified.
 */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_c2c_double_communicator(
    SpfftConstPlan3DSparseC2CDouble plan, SpfftComm* comm, int* has_value);

/** @} */

/**
 * @name Plan3DSparseR2C, single precision
 * Dense real buffers are tightly packed in row-major [batch][z][y][x] order:
 *
 * @code
 * offset = b*(dim_z_local*dim_y*dim_x) + z*(dim_y*dim_x) + y*dim_x + x
 * @endcode
 *
 * with dense_buffer_size float elements.
 *
 * Sparse complex buffers are [batch][element] order:
 *
 * @code
 * offset = b*num_local_elements + i
 * @endcode
 *
 * with 2 floats per complex element (2 * sparse_buffer_size floats, binary-compatible with
 * C99 `float _Complex`).
 *
 * Indices are contiguous (x, y, z) triplets with x in [0, dim_x / 2] and y, z in standard
 * [0, n - 1] or centered [floor(n / 2) - n + 1, floor(n / 2)] indexing:
 *
 * @code
 * indices[3*i]=x, indices[3*i+1]=y, indices[3*i+2]=z
 * @endcode
 *
 * On the x = 0 plane and, when dim_x is even, the Nyquist plane x = dim_x / 2, omitted
 * conjugate z-columns (at -y when +y is given) and omitted halves (-z when +z is given) of the
 * self-conjugate z-columns at y = 0 and y = dim_y / 2 are reconstructed from Hermitian symmetry;
 * when both z-columns at +y and -y are given, nothing is reconstructed in them, so each must hold
 * the partner (x, -y, -z) of every value (x, y, z) of the other (otherwise the results are
 * undefined). Providing redundant conjugate pairs is also allowed.
 *
 * Exact duplicate triplets or (x, y) z-columns split across MPI ranks return SPFFT_INPUT_ERROR.
 *
 * The backward transform (complex -> real) uses the exponent sign +1 and the forward transform
 * (real -> complex) the exponent sign -1. Batch size, empty local inputs, out-of-place
 * requirement, NULL `opts`, scaling, GPU stream/sync semantics, thread safety and failures of
 * distributed plans follow the same rules as Plan3DSparseC2C (see above).
 * @{
 */

/**
 * @brief Create a local plan from @p num_elements index triplets. @p opts may be NULL to use the
 *        default options.
 */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_float_create(SpfftPlan3DSparseR2CFloat* plan,
                                                              int32_t dim_x, int32_t dim_y,
                                                              int32_t dim_z, int32_t num_elements,
                                                              const int32_t* indices,
                                                              SpfftConstOptions opts);

/**
 * @brief Create a distributed plan. Shares a reference to @p comm's underlying MPI communicator
 *        (no extra `MPI_Comm_dup`). See spfft_plan_3d_sparse_c2c_float_create_distributed().
 */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_float_create_distributed(
    SpfftPlan3DSparseR2CFloat* plan, SpfftConstComm comm, int32_t dim_x, int32_t dim_y,
    int32_t dim_z, int32_t dim_z_local, int32_t num_local_elements, const int32_t* indices,
    SpfftConstOptions opts);

/** @brief Destroy a plan handle (may be NULL). */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_float_destroy(SpfftPlan3DSparseR2CFloat plan);

/**
 * @brief Execute the backward transform. @p input is the sparse buffer, @p output the
 *        dense buffer.
 */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_float_backward(SpfftPlan3DSparseR2CFloat plan,
                                                                int32_t batch_size,
                                                                const float* input, float* output,
                                                                SpfftScalingType scaling);

/**
 * @brief Execute the forward transform. @p input is the dense buffer, @p output the
 *        sparse buffer.
 */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_float_forward(SpfftPlan3DSparseR2CFloat plan,
                                                               int32_t batch_size,
                                                               const float* input, float* output,
                                                               SpfftScalingType scaling);

/**
 * @brief Transform to space, multiply pointwise by a real field, then transform back.
 *
 * Equivalent to an unscaled backward transform, multiplication by @p multiplier
 * (`dim_z_local * dim_y * dim_x` real floats in `[z][y][x]` order, reused for every batch), and a
 * forward transform with @p scaling. All three buffers must be disjoint.
 */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_float_backward_multiply_forward(
    SpfftPlan3DSparseR2CFloat plan, int32_t batch_size, const float* input, const float* multiplier,
    float* output, SpfftScalingType scaling);

SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_float_dim_x(SpfftConstPlan3DSparseR2CFloat plan,
                                                             int32_t* dim_x);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_float_dim_y(SpfftConstPlan3DSparseR2CFloat plan,
                                                             int32_t* dim_y);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_float_dim_z(SpfftConstPlan3DSparseR2CFloat plan,
                                                             int32_t* dim_z);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_float_dim_z_local(
    SpfftConstPlan3DSparseR2CFloat plan, int32_t* dim_z_local);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_float_local_z_offset(
    SpfftConstPlan3DSparseR2CFloat plan, int32_t* local_z_offset);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_float_num_local_elements(
    SpfftConstPlan3DSparseR2CFloat plan, int32_t* num_local_elements);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_float_num_global_elements(
    SpfftConstPlan3DSparseR2CFloat plan, int64_t* num_global_elements);
/** @brief Dense buffer size in real float elements. */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_float_dense_buffer_size(
    SpfftConstPlan3DSparseR2CFloat plan, int32_t batch_size, size_t* dense_buffer_size);
/** @brief Sparse buffer size in complex elements (2 * size float values). */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_float_sparse_buffer_size(
    SpfftConstPlan3DSparseR2CFloat plan, int32_t batch_size, size_t* sparse_buffer_size);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_float_processing_unit(
    SpfftConstPlan3DSparseR2CFloat plan, SpfftProcessingUnit* pu);
/** @brief Maximum number of CPU threads used by this plan (always 1 for GPU plans or
 *         single-threaded builds). A transform may run with fewer. */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_float_num_threads(
    SpfftConstPlan3DSparseR2CFloat plan, int32_t* num_threads);
/**
 * @brief Communicator of a distributed plan. If `*has_value == 1`, @p comm is a new handle
 *        that must be released with spfft_comm_destroy(); local plans set `*has_value = 0`
 *        and leave `*comm` unmodified.
 */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_float_communicator(
    SpfftConstPlan3DSparseR2CFloat plan, SpfftComm* comm, int* has_value);

/** @} */

/**
 * @name Plan3DSparseR2C, double precision
 * Same memory layout and semantics as Plan3DSparseR2C float (see above) with double-precision
 * values.
 * @{
 */

/**
 * @brief Create a local plan from @p num_elements index triplets. @p opts may be NULL to use the
 *        default options.
 */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_double_create(SpfftPlan3DSparseR2CDouble* plan,
                                                               int32_t dim_x, int32_t dim_y,
                                                               int32_t dim_z, int32_t num_elements,
                                                               const int32_t* indices,
                                                               SpfftConstOptions opts);

/**
 * @brief Create a distributed plan. Shares a reference to @p comm's underlying MPI communicator
 *        (no extra `MPI_Comm_dup`). See spfft_plan_3d_sparse_c2c_float_create_distributed().
 */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_double_create_distributed(
    SpfftPlan3DSparseR2CDouble* plan, SpfftConstComm comm, int32_t dim_x, int32_t dim_y,
    int32_t dim_z, int32_t dim_z_local, int32_t num_local_elements, const int32_t* indices,
    SpfftConstOptions opts);

/** @brief Destroy a plan handle (may be NULL). */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_double_destroy(SpfftPlan3DSparseR2CDouble plan);

/**
 * @brief Execute the backward transform. @p input is the sparse buffer, @p output the
 *        dense buffer.
 */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_double_backward(SpfftPlan3DSparseR2CDouble plan,
                                                                 int32_t batch_size,
                                                                 const double* input,
                                                                 double* output,
                                                                 SpfftScalingType scaling);

/**
 * @brief Execute the forward transform. @p input is the dense buffer, @p output the
 *        sparse buffer.
 */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_double_forward(SpfftPlan3DSparseR2CDouble plan,
                                                                int32_t batch_size,
                                                                const double* input, double* output,
                                                                SpfftScalingType scaling);

/**
 * @brief Transform to space, multiply pointwise by a real field, then transform back.
 *
 * Equivalent to an unscaled backward transform, multiplication by @p multiplier
 * (`dim_z_local * dim_y * dim_x` real doubles in `[z][y][x]` order, reused for every batch), and
 * a forward transform with @p scaling. All three buffers must be disjoint.
 */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_double_backward_multiply_forward(
    SpfftPlan3DSparseR2CDouble plan, int32_t batch_size, const double* input,
    const double* multiplier, double* output, SpfftScalingType scaling);

SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_double_dim_x(SpfftConstPlan3DSparseR2CDouble plan,
                                                              int32_t* dim_x);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_double_dim_y(SpfftConstPlan3DSparseR2CDouble plan,
                                                              int32_t* dim_y);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_double_dim_z(SpfftConstPlan3DSparseR2CDouble plan,
                                                              int32_t* dim_z);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_double_dim_z_local(
    SpfftConstPlan3DSparseR2CDouble plan, int32_t* dim_z_local);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_double_local_z_offset(
    SpfftConstPlan3DSparseR2CDouble plan, int32_t* local_z_offset);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_double_num_local_elements(
    SpfftConstPlan3DSparseR2CDouble plan, int32_t* num_local_elements);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_double_num_global_elements(
    SpfftConstPlan3DSparseR2CDouble plan, int64_t* num_global_elements);
/** @brief Dense buffer size in real double elements. */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_double_dense_buffer_size(
    SpfftConstPlan3DSparseR2CDouble plan, int32_t batch_size, size_t* dense_buffer_size);
/** @brief Sparse buffer size in complex elements (2 * size double values). */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_double_sparse_buffer_size(
    SpfftConstPlan3DSparseR2CDouble plan, int32_t batch_size, size_t* sparse_buffer_size);
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_double_processing_unit(
    SpfftConstPlan3DSparseR2CDouble plan, SpfftProcessingUnit* pu);
/** @brief Maximum number of CPU threads used by this plan (always 1 for GPU plans or
 *         single-threaded builds). A transform may run with fewer. */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_double_num_threads(
    SpfftConstPlan3DSparseR2CDouble plan, int32_t* num_threads);
/**
 * @brief Communicator of a distributed plan. If `*has_value == 1`, @p comm is a new handle
 *        that must be released with spfft_comm_destroy(); local plans set `*has_value = 0`
 *        and leave `*comm` unmodified.
 */
SPFFT_EXPORT SpfftError spfft_plan_3d_sparse_r2c_double_communicator(
    SpfftConstPlan3DSparseR2CDouble plan, SpfftComm* comm, int* has_value);

/** @} */

#ifdef __cplusplus
}
#endif
