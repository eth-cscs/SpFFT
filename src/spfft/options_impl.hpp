// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/allocator.hpp>
#include <spfft/options.hpp>
#include <spfft/types.hpp>

#include <memory>
#include <optional>

namespace spfft {

// GPU settings, set through the spfft::gpu functions. Present in every build so that the options
// need no SPFFT_GPU guards; only the GPU backend reads them.
struct GpuOptions {
  std::optional<IntType> device_id = std::nullopt;
  std::optional<void*> stream = std::nullopt;
  std::optional<bool> gpu_direct = std::nullopt;
  int fft_backend = 0;  // spfft::gpu::FftBackend (<spfft/gpu.hpp> exists in GPU builds only)
};

struct Options::Impl {
  ProcessingUnit processing_unit = ProcessingUnit::Auto;
  std::optional<IntType> num_threads = std::nullopt;
  std::shared_ptr<Allocator> allocator = nullptr;
  GpuOptions gpu;
};

}  // namespace spfft
