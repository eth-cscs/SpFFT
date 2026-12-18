// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/allocator.hpp>
#include <spfft/options.hpp>
#include <spfft/types.hpp>

#include <memory>
#include <optional>

namespace spfft::detail::gpu_fft {
struct Tuning;
}
namespace spfft {

// GPU settings, set through the spfft::gpu functions. Present in every build so that the options
// need no SPFFT_GPU guards; only the GPU backend reads them.
struct GpuOptions {
  std::shared_ptr<const spfft::detail::gpu_fft::Tuning> tuning;
  std::optional<IntType> device_id = std::nullopt;
  std::optional<void*> stream = std::nullopt;
  std::optional<bool> gpu_direct = std::nullopt;
};

struct Options::Impl {
  ProcessingUnit processing_unit = ProcessingUnit::Auto;
  std::optional<IntType> num_threads = std::nullopt;
  std::shared_ptr<Allocator> allocator = nullptr;
  GpuOptions gpu;
};

}  // namespace spfft
