// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#if !defined(__cpp_concepts) || __cpp_concepts < 201907L
#error "The SpFFT C++ API requires C++20."
#endif

#include <spfft/config.h>
#include <spfft/enums.h>

#include <compare>
#include <concepts>
#include <cstdint>

namespace spfft {

/** @brief Signed 32-bit integer type used throughout the SpFFT API. */
using IntType = std::int32_t;

/** @brief Floating-point types supported as plan value types. */
template <typename T>
concept SupportedFloat = std::same_as<T, float> || std::same_as<T, double>;

/** @brief Scaling applied to the output of a transform. */
enum class ScalingType {
  None = SPFFT_NO_SCALING,  /**< No scaling (default). */
  Full = SPFFT_FULL_SCALING /**< Scale output by 1 / (dim_x * dim_y * dim_z). */
};

/**
 * @brief Sign of the exponent in the sparse-to-dense transform of a PlanC2C.
 *
 * The dense-to-sparse transform uses the opposite sign. With @c Positive, sparse-to-dense is the
 * conventional backward (frequency -> space) transform and dense-to-sparse the forward transform.
 */
enum class ExponentSign {
  Negative = SPFFT_EXPONENT_NEGATIVE, /**< @f$ e^{-2\pi i \ldots} @f$ */
  Positive = SPFFT_EXPONENT_POSITIVE  /**< @f$ e^{+2\pi i \ldots} @f$ */
};

/** @brief Semantic version of the SpFFT library. */
struct Version {
  IntType major;
  IntType minor;
  IntType patch;

  auto operator<=>(const Version&) const = default;
};

/** @brief Return the runtime version of the linked SpFFT library. */
[[nodiscard]] SPFFT_EXPORT Version version() noexcept;

/** @brief Return @c true if the library was built with MPI support. */
[[nodiscard]] SPFFT_EXPORT bool has_mpi() noexcept;

/** @brief Return @c true if the library was built with GPU (CUDA or HIP) support. */
[[nodiscard]] SPFFT_EXPORT bool has_gpu() noexcept;

namespace detail {
/** @brief Internal accessor granting the library implementation access to opaque types. */
struct Access;
}  // namespace detail

}  // namespace spfft
