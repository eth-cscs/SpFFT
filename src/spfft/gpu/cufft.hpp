// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/config.h>

#include <spfft/allocator.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace spfft::detail {

// Transform as a few cuFFT executions with LTO callbacks and no other kernels (gpu/cufft.cpp,
// callbacks in gpu/cufft_zxy_load.cu and gpu/cufft_zxy_store.cu): a z FFT over this rank's
// frequency sticks and an xy FFT over its planes (forward: when few x columns hold sticks, an x FFT
// and a y FFT over those columns only). The callbacks gather and scatter the sparse values and the
// stick elements. Stick keys are y * dim_x_freq + x.
//
// Local plans: the z and xy FFTs share a stick buffer. Distributed plans: the z FFT callbacks
// write (backward) or read (forward) the exchange buffer of this rank's sticks, and the xy FFT
// callbacks read or write the exchange buffer of all sticks on this rank's planes, so the plan
// only runs the exchange in between.
struct CufftZxyConfig {
  int device_id = 0;
  void* stream = nullptr;
  std::shared_ptr<Allocator> allocator;  // the persistent device buffers of the plan
  bool r2c = false;
  bool double_precision = false;
  std::int32_t dim_x = 1;
  std::int32_t dim_y = 1;
  std::int32_t dim_z = 1;
  std::int32_t dim_z_local = 1;  // xy planes of this rank (dim_z for local plans)

  // z FFTs over this rank's sticks, [stick][dim_z] value maps. Backward: an input value index, -1
  // for zero, or -(i + 2) for the conjugate of input value i (R2C symmetry). Forward: an output
  // value index or -1. The backward and forward sticks may differ (local R2C plans complete the
  // self-conjugate planes with sticks of their own).
  std::vector<std::int32_t> bwd_value_map;
  std::vector<std::int32_t> fwd_value_map;

  // xy FFTs. Backward: [dim_y][dim_x_freq] -> xy stick, -1 or -(stick + 2) for the conjugate of a
  // stick (R2C symmetry). Forward: the key of each xy stick. Local plans: the xy sticks are the z
  // sticks (forward: with ascending keys).
  std::vector<std::int32_t> bwd_xy_map;
  std::vector<std::int64_t> fwd_xy_sticks;

  // Distributed plans: the exchange buffer of this rank's sticks holds (stick s, z) at
  // z_base[z] + s * z_stride[z]; the one of the xy planes holds (xy stick g, plane z) at
  // g * dim_z_local + z. Empty for local plans.
  std::vector<std::int64_t> z_base;
  std::vector<std::int64_t> z_stride;
};

class CufftZxy {
public:
  CufftZxy() noexcept;
  explicit CufftZxy(const CufftZxyConfig& cfg);
  ~CufftZxy() noexcept;

  CufftZxy(CufftZxy&&) noexcept;
  CufftZxy& operator=(CufftZxy&&) noexcept;

  CufftZxy(const CufftZxy&) = delete;
  CufftZxy& operator=(const CufftZxy&) = delete;

  [[nodiscard]] explicit operator bool() const noexcept { return impl_ != nullptr; }

  // Complex elements of the z stick buffers: [stick][dim_z] backward, [dim_z][stick] forward.
  // Local plans: the stick buffers of the stages. Distributed plans: the scratch buffers of the z
  // FFTs (their nominal data, which the callbacks ignore).
  [[nodiscard]] std::size_t backward_z_size() const noexcept;
  [[nodiscard]] std::size_t forward_z_size() const noexcept;
  // Complex elements of the columns buffer of forward_xy(), 0 if unused.
  [[nodiscard]] std::size_t forward_columns_size() const noexcept;

  // All buffers are on the device; dense data is aligned to the size of a complex element. Each
  // stage is enqueued on the stream.

  // Backward z FFT of the sparse input, each value multiplied by scale. Local: into sticks
  // (backward_z_size()); scratch is unused. Distributed: into the exchange buffer sticks, with
  // scratch (backward_z_size()).
  void backward_z(const void* input, void* sticks, void* scratch, double scale);
  // Backward xy FFT of the xy sticks (local: the sticks of backward_z()) to the dense output.
  // R2C: planes (dim_z_local * dim_y * dim_x_freq) is the nominal input of the C2R FFT.
  void backward_xy(const void* sticks, void* output, void* planes);
  // Forward xy FFT of the dense input (unchanged) into the xy sticks (local: forward_z_size()).
  // Work buffers: planes (dim_z_local * dim_y * dim_x_freq) and columns (forward_columns_size()).
  void forward_xy(const void* input, void* sticks, void* planes, void* columns);
  // Forward z FFT of the z sticks (local: those of forward_xy(), unchanged) to the sparse output,
  // scaled by scale. scratch: forward_z_size().
  void forward_z(const void* sticks, void* output, void* scratch, double scale);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace spfft::detail
