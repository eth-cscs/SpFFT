// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/config.h>
#include <spfft/errors.h>

#include <stdexcept>
#include <string>

namespace spfft {

// The error_code() functions are defined in the library, so that it holds the vtables and type
// information of the exceptions (their key functions).

/**
 * @brief Generic error. Base class for all SpFFT exceptions.
 *
 * Inherits from @c std::runtime_error so exception copies are guaranteed @c noexcept.
 */
class SPFFT_EXPORT GenericError : public std::runtime_error {
public:
  GenericError() : std::runtime_error("SpFFT: Generic error") {}

  explicit GenericError(const char* msg) : std::runtime_error(msg) {}

  explicit GenericError(const std::string& msg) : std::runtime_error(msg) {}

  /** @brief The SpfftError code of the exception. */
  virtual SpfftError error_code() const noexcept;
};

/** @brief Invalid or out-of-range input parameter. */
class SPFFT_EXPORT InputError : public GenericError {
public:
  InputError() : GenericError("SpFFT: Input error") {}

  explicit InputError(const char* msg) : GenericError(msg) {}

  explicit InputError(const std::string& msg) : GenericError(msg) {}

  SpfftError error_code() const noexcept override;
};

/** @brief Internal library error. */
class SPFFT_EXPORT InternalError : public GenericError {
public:
  InternalError() : GenericError("SpFFT: Internal error") {}

  explicit InternalError(const char* msg) : GenericError(msg) {}

  explicit InternalError(const std::string& msg) : GenericError(msg) {}

  SpfftError error_code() const noexcept override;
};

/** @brief Memory allocation failure. */
class SPFFT_EXPORT MemoryAllocError : public GenericError {
public:
  MemoryAllocError() : GenericError("SpFFT: Memory allocation error") {}

  explicit MemoryAllocError(const char* msg) : GenericError(msg) {}

  explicit MemoryAllocError(const std::string& msg) : GenericError(msg) {}

  SpfftError error_code() const noexcept override;
};

/** @brief Requested feature is not implemented. */
class SPFFT_EXPORT NotImplementedError : public GenericError {
public:
  NotImplementedError() : GenericError("SpFFT: Not implemented") {}

  explicit NotImplementedError(const char* msg) : GenericError(msg) {}

  explicit NotImplementedError(const std::string& msg) : GenericError(msg) {}

  SpfftError error_code() const noexcept override;
};

/** @brief MPI error. */
class SPFFT_EXPORT MPIError : public GenericError {
public:
  MPIError() : GenericError("SpFFT: MPI error") {}

  explicit MPIError(const char* msg) : GenericError(msg) {}

  explicit MPIError(const std::string& msg) : GenericError(msg) {}

  SpfftError error_code() const noexcept override;
};

/** @brief GPU runtime error. Base class for GPU-related exceptions. */
class SPFFT_EXPORT GPUError : public GenericError {
public:
  GPUError() : GenericError("SpFFT: GPU error") {}

  explicit GPUError(const char* msg) : GenericError(msg) {}

  explicit GPUError(const std::string& msg) : GenericError(msg) {}

  SpfftError error_code() const noexcept override;
};

/** @brief GPU FFT error: the runtime compilation of the FFT kernels failed. */
class SPFFT_EXPORT GPUFFTError : public GPUError {
public:
  GPUFFTError() : GPUError("SpFFT: GPU FFT error") {}

  explicit GPUFFTError(const char* msg) : GPUError(msg) {}

  explicit GPUFFTError(const std::string& msg) : GPUError(msg) {}

  SpfftError error_code() const noexcept override;
};

}  // namespace spfft
