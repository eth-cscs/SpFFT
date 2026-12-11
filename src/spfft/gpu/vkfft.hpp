// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/config.h>

#include "spfft/gpu/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace spfft::detail {

// Description of a (batched) GPU FFT, in VkFFT conventions: axis 0 is the fastest. Axes with
// omit_dimension set are not transformed (batch axes). R2C transforms have real axis-0 size
// size[0] and complex axis-0 size size[0] / 2 + 1.
//
// With frequency_zero_padding, the frequency domain data in the zero block zeropad[i] of any
// axis i is zero: the backward transform does not read it (the buffer there may hold anything),
// and the forward transform need not write it.
//
// Buffers (bound at execute()): an in-place transform runs on `buffer`. With is_input_formatted,
// the forward transform reads `input_buffer` and writes `buffer`; with is_output_formatted, the
// backward transform reads `buffer` and writes `output_buffer`. All layouts are packed; the
// stride fields only describe them for VkFFT.
struct VkfftConfig {
  int device_id = 0;
  void* stream = nullptr;  // cudaStream_t or hipStream_t
  int fft_dim = 3;         // 1, 2, or 3
  std::array<std::uint64_t, 3> size = {1, 1, 1};
  std::array<bool, 3> omit_dimension = {false, false, false};
  bool double_precision = false;
  bool perform_r2c = false;
  bool inverse = false;
  bool is_input_formatted = false;
  bool is_output_formatted = false;
  std::uint64_t buffer_bytes = 0;
  std::uint64_t input_buffer_bytes = 0;
  std::uint64_t output_buffer_bytes = 0;
  std::array<std::uint64_t, 3> buffer_stride = {0, 0, 0};
  std::array<std::uint64_t, 3> input_buffer_stride = {0, 0, 0};
  std::array<std::uint64_t, 3> output_buffer_stride = {0, 0, 0};
  bool frequency_zero_padding = false;
  std::array<ZeroBlock, 3> zeropad = {};
  std::uint64_t coalesced_memory = 0;  // bytes; 0: the VkFFT default
  // If nonzero (bytes), the number of FFTs VkFFT batches per thread block on each strided axis
  // (along axis 0) is rounded down to a multiple of strided_batch_alignment / sizeof(complex), and
  // at least that, so that the rows each block reads and writes are whole multiples of the
  // alignment. The plan is created again where VkFFT chose another batch.
  std::uint64_t strided_batch_alignment = 0;
};

// Move-only RAII wrapper around a VkFFT plan (gpu/vkfft.cpp), so that the VkFFT headers are only
// seen by a single TU.
class VkfftApp {
public:
  VkfftApp() noexcept;
  explicit VkfftApp(const VkfftConfig& cfg);
  ~VkfftApp() noexcept;

  VkfftApp(VkfftApp&&) noexcept;
  VkfftApp& operator=(VkfftApp&&) noexcept;

  VkfftApp(const VkfftApp&) = delete;
  VkfftApp& operator=(const VkfftApp&) = delete;

  [[nodiscard]] explicit operator bool() const noexcept { return impl_ != nullptr; }

  // Enqueue the transform on the configured stream.
  void execute(void* buffer, void* input_buffer = nullptr, void* output_buffer = nullptr);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace spfft::detail
