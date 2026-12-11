// SPDX-License-Identifier: BSD-3-Clause

#include <spfft/allocator.hpp>
#include <spfft/exceptions.hpp>

// Key functions of the exported polymorphic classes of the public headers: their vtables and type
// information are emitted (and exported) here, once.

namespace spfft {

Allocator::~Allocator() = default;

SpfftError GenericError::error_code() const noexcept { return SpfftError::SPFFT_GENERIC_ERROR; }

SpfftError InputError::error_code() const noexcept { return SpfftError::SPFFT_INPUT_ERROR; }

SpfftError InternalError::error_code() const noexcept { return SpfftError::SPFFT_INTERNAL_ERROR; }

SpfftError MemoryAllocError::error_code() const noexcept {
  return SpfftError::SPFFT_MEMORY_ALLOC_ERROR;
}

SpfftError NotImplementedError::error_code() const noexcept {
  return SpfftError::SPFFT_NOT_IMPLEMENTED_ERROR;
}

SpfftError MPIError::error_code() const noexcept { return SpfftError::SPFFT_MPI_ERROR; }

SpfftError GPUError::error_code() const noexcept { return SpfftError::SPFFT_GPU_ERROR; }

SpfftError GPUFFTError::error_code() const noexcept { return SpfftError::SPFFT_GPU_FFT_ERROR; }

}  // namespace spfft
