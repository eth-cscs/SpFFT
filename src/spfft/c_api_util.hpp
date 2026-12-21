// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Shared by the C API sources (c_api.cpp, gpu/c_api.cpp): the definitions of the opaque handles
// and the conversion of C++ exceptions into SpfftError codes at the C interface boundary.

#include <spfft/errors.h>
#include <spfft/spfft.h>
#include <spfft/exceptions.hpp>
#include <spfft/spfft.hpp>

#include <exception>
#include <new>
#include <string>

struct SpfftComm_s {
  spfft::Communicator comm;
};

struct SpfftOptions_s {
  spfft::Options opts;
};

struct SpfftPlan3DSparseC2CFloat_s {
  spfft::Plan3DSparseC2C<float> plan;
};

struct SpfftPlan3DSparseC2CDouble_s {
  spfft::Plan3DSparseC2C<double> plan;
};

struct SpfftPlan3DSparseR2CFloat_s {
  spfft::Plan3DSparseR2C<float> plan;
};

struct SpfftPlan3DSparseR2CDouble_s {
  spfft::Plan3DSparseR2C<double> plan;
};

namespace spfft::detail {

// Message of the last error on the calling thread, as returned by spfft_last_error_message().
// Defined in c_api.cpp.
std::string& last_error_message() noexcept;

// Record message as the last error of the calling thread; an empty message if message is null or
// storing it fails.
inline void set_last_error_message(const char* message) noexcept {
  try {
    last_error_message() = message ? message : "";
  } catch (...) {
    last_error_message().clear();
  }
}

// Run fn, converting any exception into an error code and recording its message.
template <typename Fn>
SpfftError run_c_api(Fn&& fn) noexcept {
  try {
    fn();
    last_error_message().clear();
    return SPFFT_SUCCESS;
  } catch (const spfft::GenericError& e) {
    set_last_error_message(e.what());
    return e.error_code();
  } catch (const std::bad_alloc& e) {
    set_last_error_message(e.what());
    return SPFFT_MEMORY_ALLOC_ERROR;
  } catch (const std::exception& e) {
    set_last_error_message(e.what());
    return SPFFT_UNKNOWN_ERROR;
  } catch (...) {
    set_last_error_message("SpFFT: Unknown error");
    return SPFFT_UNKNOWN_ERROR;
  }
}

inline void require_non_null(const void* ptr, const char* name) {
  if (!ptr) {
    throw spfft::InputError(std::string("SpFFT: ") + name + " must not be NULL");
  }
}

}  // namespace spfft::detail
