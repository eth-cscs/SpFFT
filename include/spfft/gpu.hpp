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
 * spfft::gpu::set_fft_backend(opts, spfft::gpu::FftBackend::VkFFT);  // optional
 *
 * std::vector<spfft::IntType> indices = ...;  // (x, y, z) triplets
 * spfft::PlanC2C<double> plan(batch_size, dim_x, dim_y, dim_z, indices,
 *                             spfft::ExponentSign::Positive, opts);
 * @endcode
 */

#include <spfft/config.h>

#ifndef SPFFT_GPU
#error "<spfft/gpu.hpp>: this SpFFT installation was built without GPU support."
#endif

#include <spfft/options.hpp>
#include <spfft/plan_c2c.hpp>
#include <spfft/plan_r2c.hpp>
#include <spfft/types.hpp>

#include <concepts>
#include <cstddef>
#include <optional>
#include <type_traits>

namespace spfft::gpu {

namespace detail {
SPFFT_EXPORT Options& set_stream_raw(Options& opts, void* stream) noexcept;
}  // namespace detail

/**
 * @brief FFT library that computes the transforms of GPU plans.
 *
 * Selected per plan at runtime with set_fft_backend(). The enumerator values match
 * @c SpfftGpuFftBackend of the C API.
 */
enum class FftBackend {
  Auto = 0,  /**< VkFFT, which is faster than cuFFT on most problems. */
  VkFFT = 1, /**< VkFFT, with kernels compiled at runtime. Available in every GPU build. */
  cuFFT = 2  /**< cuFFT with LTO callbacks. Only in CUDA builds. */
};

/**
 * @brief Non-const, non-volatile opaque struct pointer or @c void* usable as a GPU stream handle
 * (e.g.
 *        @c cudaStream_t, @c hipStream_t, or @c void*).
 */
template <typename T>
concept StreamHandle =
    std::is_pointer_v<T> && !std::is_const_v<std::remove_pointer_t<T>> &&
    !std::is_volatile_v<std::remove_pointer_t<T>> &&
    (std::is_class_v<std::remove_pointer_t<T>> || std::is_void_v<std::remove_pointer_t<T>>);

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
 * work previously enqueued on the default stream, and synchronizes before `sparse_to_dense()` /
 * `dense_to_sparse()` returns.
 *
 * Any non-null stream passed here must remain valid for the lifetime of all plans created with
 * @p opts (and any pending execution on those plans).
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
 * GPU-aware MPI is disabled unless enabled as the build's default.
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

/**
 * @brief Select the FFT library of GPU plans.
 *
 * Plans created with @p opts use @p backend. Requesting a backend that is not part of the build
 * makes plan construction throw NotImplementedError.
 *
 * @param opts    Options to modify.
 * @param backend The FFT backend (defaults to FftBackend::Auto).
 * @return Reference to @p opts.
 * @throws InputError If @p backend is not a valid FftBackend enumerator.
 */
SPFFT_EXPORT Options& set_fft_backend(Options& opts, FftBackend backend);

/** @brief Return the requested FFT backend (defaults to FftBackend::Auto). */
[[nodiscard]] SPFFT_EXPORT FftBackend fft_backend(const Options& opts) noexcept;

/* ------------------------------------------------------------------------------------------
 * Plan queries
 * ------------------------------------------------------------------------------------------ */

/**
 * @brief GPU device ordinal bound to @p plan, or @c std::nullopt if it executes on host.
 * @{
 */
[[nodiscard]] SPFFT_EXPORT std::optional<IntType> device_id(const PlanC2C<float>& plan) noexcept;
[[nodiscard]] SPFFT_EXPORT std::optional<IntType> device_id(const PlanC2C<double>& plan) noexcept;
[[nodiscard]] SPFFT_EXPORT std::optional<IntType> device_id(const PlanR2C<float>& plan) noexcept;
[[nodiscard]] SPFFT_EXPORT std::optional<IntType> device_id(const PlanR2C<double>& plan) noexcept;
/** @} */

/**
 * @brief Active GPU stream used by @p plan as @c void*, or @c std::nullopt if it executes on host.
 *
 * For GPU plans, the returned value may be @c nullptr if the plan uses the default stream (stream
 * 0), or the non-null user/library stream handle otherwise.
 * @{
 */
[[nodiscard]] SPFFT_EXPORT std::optional<void*> stream(const PlanC2C<float>& plan) noexcept;
[[nodiscard]] SPFFT_EXPORT std::optional<void*> stream(const PlanC2C<double>& plan) noexcept;
[[nodiscard]] SPFFT_EXPORT std::optional<void*> stream(const PlanR2C<float>& plan) noexcept;
[[nodiscard]] SPFFT_EXPORT std::optional<void*> stream(const PlanR2C<double>& plan) noexcept;
/** @} */

/**
 * @brief FFT backend used by @p plan (never FftBackend::Auto), or @c std::nullopt if it executes
 *        on host.
 * @{
 */
[[nodiscard]] SPFFT_EXPORT std::optional<FftBackend> fft_backend(
    const PlanC2C<float>& plan) noexcept;
[[nodiscard]] SPFFT_EXPORT std::optional<FftBackend> fft_backend(
    const PlanC2C<double>& plan) noexcept;
[[nodiscard]] SPFFT_EXPORT std::optional<FftBackend> fft_backend(
    const PlanR2C<float>& plan) noexcept;
[[nodiscard]] SPFFT_EXPORT std::optional<FftBackend> fft_backend(
    const PlanR2C<double>& plan) noexcept;
/** @} */

}  // namespace spfft::gpu
