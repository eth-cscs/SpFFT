// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/config.h>
#include <spfft/enums.h>
#include <spfft/allocator.hpp>
#include <spfft/types.hpp>

#include <cstddef>
#include <memory>
#include <optional>
#include <type_traits>

namespace spfft {

/** @brief Processing unit selection for plan execution. */
enum class ProcessingUnit {
  Auto = SPFFT_PU_AUTO, /**< Let the library choose (GPU if built with GPU support and a GPU device
                           is available at runtime, otherwise host). */
  Host = SPFFT_PU_HOST, /**< Execute on the CPU. */
  GPU = SPFFT_PU_GPU    /**< Execute on the GPU. */
};

/**
 * @brief Pointer types accepted as GPU stream handle: non-const, non-volatile pointers to an opaque
 *        struct (e.g. @c cudaStream_t or @c hipStream_t) and @c void*.
 */
template <typename T>
concept StreamHandle =
    std::is_pointer_v<T> && !std::is_const_v<std::remove_pointer_t<T>> &&
    !std::is_volatile_v<std::remove_pointer_t<T>> &&
    (std::is_class_v<std::remove_pointer_t<T>> || std::is_void_v<std::remove_pointer_t<T>>);

/**
 * @brief ABI-stable configuration options for SpFFT plans.
 *
 * Setters return a reference to @c *this so calls can be chained:
 * @code
 * spfft::Options opts;
 * opts.set_processing_unit(spfft::ProcessingUnit::Host)
 *     .set_num_threads(8)
 *     .set_allocator(my_pool);
 * @endcode
 *
 * The GPU options (`set_gpu_*()`) exist in every build and are ignored by plans that execute on
 * the host. GPU streams are passed as opaque pointers, so no CUDA or HIP headers are required.
 *
 * A moved-from Options object may only be destroyed or assigned to; calling member functions on a
 * moved-from instance is undefined behavior.
 */
class SPFFT_EXPORT Options {
public:
  Options();
  ~Options();

  Options(const Options&);
  Options& operator=(const Options&);
  Options(Options&&) noexcept;
  Options& operator=(Options&&) noexcept;

  /** @brief Return the selected processing unit (defaults to ProcessingUnit::Auto). */
  [[nodiscard]] ProcessingUnit processing_unit() const noexcept;

  /** @brief Return the CPU thread count, or @c std::nullopt if unset. */
  [[nodiscard]] std::optional<IntType> num_threads() const noexcept;

  /** @brief Return the custom allocator, or @c nullptr if the library default is used. */
  [[nodiscard]] std::shared_ptr<Allocator> allocator() const noexcept;

  /** @brief Return the GPU device ID, or @c std::nullopt if unset (uses the active device). */
  [[nodiscard]] std::optional<IntType> gpu_device_id() const noexcept;

  /**
   * @brief Return the configured GPU stream as @c void*, or @c std::nullopt if unset.
   *
   * A configured value of @c nullptr explicitly selects the default GPU stream (stream 0),
   * whereas @c std::nullopt leaves stream management to the library (synchronous execution).
   */
  [[nodiscard]] std::optional<void*> gpu_stream() const noexcept;

  /**
   * @brief Return whether GPU-aware MPI (GPUDirect) is explicitly enabled/disabled,
   *        or @c std::nullopt to use the library default.
   */
  [[nodiscard]] std::optional<bool> gpu_direct() const noexcept;

  /**
   * @brief Set the processing unit.
   *
   * This is a runtime choice, so that applications can select it e.g. from an input file
   * with any SpFFT build. Requesting ProcessingUnit::GPU from a build without GPU support
   * makes plan construction throw NotImplementedError.
   *
   * @param pu The processing unit to use.
   * @return Reference to @c *this.
   * @throws InputError If @p pu is not a valid ProcessingUnit enumerator.
   */
  Options& set_processing_unit(ProcessingUnit pu);

  /**
   * @brief Set the number of CPU threads to use for host execution.
   *
   * Ignored for GPU plans and capped to 1 in builds without multi-threading support.
   *
   * @param num_threads Thread count (must be >= 1).
   * @return Reference to @c *this.
   * @throws InputError If @p num_threads < 1.
   */
  Options& set_num_threads(IntType num_threads);

  /**
   * @brief Clear any previously configured CPU thread count (revert to library default).
   * @return Reference to @c *this.
   */
  Options& clear_num_threads() noexcept;

  /**
   * @brief Set a custom allocator for transient scratch and internal buffer allocations.
   * @param allocator Allocator instance, or @c nullptr to use the library default.
   * @return Reference to @c *this.
   */
  Options& set_allocator(std::shared_ptr<Allocator> allocator) noexcept;

  /**
   * @brief Set the GPU device ID to bind plans to.
   *
   * If unset, a GPU plan uses the GPU device that is active when the plan is created.
   *
   * @param device_id Non-negative GPU device ordinal.
   * @return Reference to @c *this.
   * @throws InputError If @p device_id < 0.
   */
  Options& set_gpu_device_id(IntType device_id);

  /**
   * @brief Clear any previously configured GPU device ID (revert to active device).
   * @return Reference to @c *this.
   */
  Options& clear_gpu_device_id() noexcept;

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
   * all GPU plans created with these options (and any pending execution on those plans).
   *
   * @param stream GPU stream handle.
   * @return Reference to @c *this.
   */
  template <StreamHandle StreamT>
  Options& set_gpu_stream(StreamT stream) noexcept {
    return set_gpu_stream_raw(static_cast<void*>(stream));
  }

  /**
   * @brief Explicitly select the default GPU stream (stream 0).
   * @return Reference to @c *this.
   */
  Options& set_gpu_stream(std::nullptr_t) noexcept { return set_gpu_stream_raw(nullptr); }

  /**
   * @brief Clear any previously configured GPU stream (revert to library default).
   * @return Reference to @c *this.
   */
  Options& clear_gpu_stream() noexcept;

  /**
   * @brief Enable or disable GPU-aware MPI (GPUDirect) for distributed GPU plans.
   *
   * Has no effect on local plans or in builds without MPI support. When unset (library default),
   * GPU-aware MPI is disabled, unless the library was built with `SPFFT_GPU_DIRECT=ON`.
   *
   * @param enable @c true to pass GPU pointers directly to MPI, @c false to stage via host.
   * @return Reference to @c *this.
   */
  Options& set_gpu_direct(bool enable) noexcept;

  /**
   * @brief Clear any previously configured GPU-aware MPI setting (revert to library default).
   * @return Reference to @c *this.
   */
  Options& clear_gpu_direct() noexcept;

private:
  friend struct detail::Access;

  Options& set_gpu_stream_raw(void* stream) noexcept;

  struct SPFFT_NO_EXPORT Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace spfft
