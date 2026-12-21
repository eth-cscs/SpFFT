// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/config.h>
#include <spfft/enums.h>
#include <spfft/allocator.hpp>
#include <spfft/types.hpp>

#include <memory>
#include <optional>

namespace spfft {

/** @brief Processing unit selection for plan execution. */
enum class ProcessingUnit {
  Auto = SPFFT_PU_AUTO, /**< Let the library choose (GPU if built with GPU support and a GPU device
                           is available at runtime, otherwise host). */
  Host = SPFFT_PU_HOST, /**< Execute on the CPU. */
  GPU = SPFFT_PU_GPU    /**< Execute on the GPU. */
};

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
 * Options that only apply to GPU builds are set through free functions in `<spfft/gpu.hpp>`,
 * which only exists in builds with GPU support.
 *
 * A moved-from Options object may only be destroyed or assigned to; calling member or free
 * functions on a moved-from instance is undefined behavior.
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
   * Ignored for GPU plans and capped to 1 in builds without OpenMP support.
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

private:
  friend struct detail::Access;

  struct SPFFT_NO_EXPORT Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace spfft
