// SPDX-License-Identifier: BSD-3-Clause

#include <spfft/config.h>
#include <spfft/types.hpp>

#ifdef SPFFT_GPU
#include "spfft/gpu/engine.hpp"
#endif

namespace spfft {

Version version() noexcept {
  return Version{SPFFT_VERSION_MAJOR, SPFFT_VERSION_MINOR, SPFFT_VERSION_PATCH};
}

bool has_mpi() noexcept {
#ifdef SPFFT_MPI
  return true;
#else
  return false;
#endif
}

bool has_gpu() noexcept {
#ifdef SPFFT_GPU
  return true;
#else
  return false;
#endif
}

bool has_gpu_device() noexcept {
#ifdef SPFFT_GPU
  return detail::has_gpu_device();
#else
  return false;
#endif
}

}  // namespace spfft
