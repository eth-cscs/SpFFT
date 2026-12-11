// SPDX-License-Identifier: BSD-3-Clause

#include "spfft/host/fftw_plan.hpp"

namespace spfft::detail {

std::mutex& global_fftw_mutex() noexcept {
  static std::mutex mutex;
  return mutex;
}

}  // namespace spfft::detail
