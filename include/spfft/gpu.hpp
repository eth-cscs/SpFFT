// SPDX-License-Identifier: BSD-3-Clause

#pragma once

/**
 * @file gpu.hpp
 * @brief GPU-specific API. Only installed in builds with GPU support (CUDA or HIP).
 *
 * The API is the same for both backends: GPU handles are passed as opaque pointers, so
 * neither CUDA nor HIP headers are required. It is intentionally not included by
 * `<spfft/spfft.hpp>`.
 *
 * Code that should run with any SpFFT build can use spfft::ProcessingUnit::Auto from the
 * core headers and never include this header. Code that requires a GPU includes it and
 * fails to compile against builds without GPU support.
 *
 * @code
 * #include <spfft/spfft.hpp>
 * #include <spfft/gpu.hpp>
 *
 * spfft::Options opts;
 * opts.set_processing_unit(spfft::ProcessingUnit::GPU);
 * spfft::gpu::set_device_id(opts, 0);
 * spfft::gpu::set_stream(opts, stream);  // cudaStream_t or hipStream_t
 *
 * std::vector<spfft::IntType> indices = ...;  // (x, y, z) triplets
 * spfft::Plan3DSparseC2C<double> plan(batch_size, dim_x, dim_y, dim_z, indices, opts);
 * @endcode
 */

#include <spfft/config.h>

#ifndef SPFFT_GPU
#error "<spfft/gpu.hpp>: this SpFFT installation was built without GPU support."
#endif

#include <spfft/options.hpp>
#include <spfft/plan_3d_sparse_c2c.hpp>
#include <spfft/plan_3d_sparse_r2c.hpp>
#include <spfft/types.hpp>

#include <concepts>
#include <cstddef>
#include <optional>
#include <type_traits>

namespace spfft::gpu {

/** @brief GPU backend compiled into the library. */
enum class Backend {
  CUDA = 1, /**< NVIDIA CUDA backend. */
  ROCm = 2  /**< AMD ROCm / HIP backend. */
};

/** @brief Return the GPU backend compiled into the linked SpFFT library. */
[[nodiscard]] SPFFT_EXPORT Backend backend() noexcept;

namespace detail {
SPFFT_EXPORT Options& set_stream_raw(Options& opts, void* stream) noexcept;
}  // namespace detail

/**
 * @brief Non-const, non-volatile opaque (incomplete) struct pointer or @c void* usable as a GPU
 *        stream handle (e.g. @c cudaStream_t, @c hipStream_t, or @c void*).
 *
 * Complete class/struct pointers are rejected at compile time so unrelated C++ objects cannot be
 * passed by mistake.
 */
template <typename T>
concept StreamHandle =
    std::is_pointer_v<T> && !std::is_const_v<std::remove_pointer_t<T>> &&
    !std::is_volatile_v<std::remove_pointer_t<T>> &&
    (std::is_void_v<std::remove_pointer_t<T>> || (std::is_class_v<std::remove_pointer_t<T>> &&
                                                  !requires { sizeof(std::remove_pointer_t<T>); }));

/* ------------------------------------------------------------------------------------------
 * Options
 * ------------------------------------------------------------------------------------------ */

/**
 * @brief Set the GPU device ID to bind plans to.
 *
 * If unset, a plan uses the GPU device that is active when the plan is created.
 *
 * @param opts      Options to modify.
 * @param device_id Non-negative GPU device ordinal.
 * @return Reference to @p opts.
 * @throws InputError If @p device_id < 0.
 */
SPFFT_EXPORT Options& set_device_id(Options& opts, IntType device_id);

/**
 * @brief Clear any previously configured GPU device ID (revert to active device).
 * @return Reference to @p opts.
 */
SPFFT_EXPORT Options& clear_device_id(Options& opts) noexcept;

/** @brief Return the GPU device ID, or @c std::nullopt if unset (uses current device). */
[[nodiscard]] SPFFT_EXPORT std::optional<IntType> device_id(const Options& opts) noexcept;

/**
 * @brief Set the GPU stream for asynchronous execution.
 *
 * Accepts any non-const opaque struct pointer stream handle or @c void* (e.g. @c cudaStream_t,
 * @c hipStream_t, or @c void*).
 *
 * When a stream is explicitly configured (including @c nullptr for the default stream 0),
 * execution on device pointers is enqueued asynchronously on @p stream, with host synchronization
 * for host I/O pointers and around MPI collectives. Device inputs must then be ready in stream
 * order on @p stream. When unset (default), the library manages its own stream, which waits for
 * work previously enqueued on the default stream, and synchronizes before `backward()` /
 * `forward()` returns.
 *
 * Any non-null stream passed here must belong to the plan's GPU device (passing a stream from
 * another device throws @c InputError at plan creation) and must remain valid for the lifetime of
 * all plans created with @p opts (and any pending execution on those plans).
 *
 * @return Reference to @p opts.
 */
template <StreamHandle StreamT>
Options& set_stream(Options& opts, StreamT stream) noexcept {
  return detail::set_stream_raw(opts, static_cast<void*>(stream));
}

/**
 * @brief Explicitly select the default GPU stream (stream 0).
 * @return Reference to @p opts.
 */
inline Options& set_stream(Options& opts, std::nullptr_t) noexcept {
  return detail::set_stream_raw(opts, nullptr);
}

/**
 * @brief Clear any previously configured GPU stream (revert to library default).
 * @return Reference to @p opts.
 */
SPFFT_EXPORT Options& clear_stream(Options& opts) noexcept;

/**
 * @brief Return the configured GPU stream as @c void*, or @c std::nullopt if unset.
 *
 * A configured value of @c nullptr explicitly selects the default GPU stream (stream 0),
 * whereas @c std::nullopt leaves stream management to the library (synchronous execution).
 */
[[nodiscard]] SPFFT_EXPORT std::optional<void*> stream(const Options& opts) noexcept;

/**
 * @brief Enable or disable GPU-aware MPI (GPUDirect) for distributed GPU plans.
 *
 * Has no effect on local plans or in builds without MPI support. When unset (library default),
 * GPU-aware MPI is enabled, unless the library was built with `SPFFT_GPU_DIRECT=OFF`.
 *
 * @param opts   Options to modify.
 * @param enable @c true to pass GPU pointers directly to MPI, @c false to stage via host.
 * @return Reference to @p opts.
 */
SPFFT_EXPORT Options& set_gpu_direct(Options& opts, bool enable) noexcept;

/**
 * @brief Clear any previously configured GPU-aware MPI setting (revert to library default).
 * @return Reference to @p opts.
 */
SPFFT_EXPORT Options& clear_gpu_direct(Options& opts) noexcept;

/**
 * @brief Return whether GPU-aware MPI (GPUDirect) is explicitly enabled/disabled,
 *        or @c std::nullopt to use the library default.
 */
[[nodiscard]] SPFFT_EXPORT std::optional<bool> gpu_direct(const Options& opts) noexcept;

/* ------------------------------------------------------------------------------------------
 * Plan queries
 * ------------------------------------------------------------------------------------------ */

/**
 * @brief GPU device ordinal bound to @p plan, or @c std::nullopt if it executes on host.
 * @{
 */
[[nodiscard]] SPFFT_EXPORT std::optional<IntType> device_id(
    const Plan3DSparseC2C<float>& plan) noexcept;
[[nodiscard]] SPFFT_EXPORT std::optional<IntType> device_id(
    const Plan3DSparseC2C<double>& plan) noexcept;
[[nodiscard]] SPFFT_EXPORT std::optional<IntType> device_id(
    const Plan3DSparseR2C<float>& plan) noexcept;
[[nodiscard]] SPFFT_EXPORT std::optional<IntType> device_id(
    const Plan3DSparseR2C<double>& plan) noexcept;
/** @} */

/**
 * @brief Active GPU stream used by @p plan as @c void*, or @c std::nullopt if it executes on host.
 *
 * For GPU plans, the returned value may be @c nullptr if the plan uses the default stream (stream
 * 0), or the non-null user/library stream handle otherwise.
 * @{
 */
[[nodiscard]] SPFFT_EXPORT std::optional<void*> stream(const Plan3DSparseC2C<float>& plan) noexcept;
[[nodiscard]] SPFFT_EXPORT std::optional<void*> stream(
    const Plan3DSparseC2C<double>& plan) noexcept;
[[nodiscard]] SPFFT_EXPORT std::optional<void*> stream(const Plan3DSparseR2C<float>& plan) noexcept;
[[nodiscard]] SPFFT_EXPORT std::optional<void*> stream(
    const Plan3DSparseR2C<double>& plan) noexcept;
/** @} */

/**
 * @brief Whether a distributed GPU @p plan uses GPU-aware MPI (GPUDirect), or @c std::nullopt
 *        if @p plan executes on host or is a local (non-MPI) plan.
 * @{
 */
[[nodiscard]] SPFFT_EXPORT std::optional<bool> gpu_direct(
    const Plan3DSparseC2C<float>& plan) noexcept;
[[nodiscard]] SPFFT_EXPORT std::optional<bool> gpu_direct(
    const Plan3DSparseC2C<double>& plan) noexcept;
[[nodiscard]] SPFFT_EXPORT std::optional<bool> gpu_direct(
    const Plan3DSparseR2C<float>& plan) noexcept;
[[nodiscard]] SPFFT_EXPORT std::optional<bool> gpu_direct(
    const Plan3DSparseR2C<double>& plan) noexcept;
/** @} */

}  // namespace spfft::gpu
