// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// The transform stages of GPU plans. GpuPlan (gpu/plan.hpp) validates the arguments, stages host
// data, allocates the transient buffers and runs the MPI exchange; GpuFft computes the stages on
// device buffers (gpu/fft.cpp).

#include <spfft/config.h>

#include <spfft/allocator.hpp>
#include <spfft/types.hpp>

#include "spfft/gpu/buffer.hpp"
#include "spfft/gpu/memory.hpp"
#include "spfft/gpu/runtime.hpp"
#include "spfft/indices.hpp"
#include "spfft/layout.hpp"

#include <complex>
#include <cstddef>
#include <memory>
#include <span>
#include <type_traits>

namespace spfft::detail::gpu_fft {
struct Tuning;
}
namespace spfft::detail {

// Device, stream and allocator of a GPU plan.
struct GpuContext {
  int device_id = 0;
  GpuStream stream = nullptr;
  std::shared_ptr<Allocator> allocator;
  std::shared_ptr<const spfft::detail::gpu_fft::Tuning> tuning;

  template <typename ElemT>
  [[nodiscard]] GpuBuffer<ElemT> alloc_gpu(std::size_t count) const {
    return GpuBuffer<ElemT>(allocator, count, MemoryType::GPU, stream, kGpuAlignment, device_id);
  }
};

// Exchange buffers of a distributed plan (see GpuPlan::init_exchange):
// - freq_buf, this rank's sticks: the block of rank r at freq_displs[r] holds the z_per_rank[r]
//   planes of rank r, [plane][stick].
// - space_buf, all sticks on this rank's planes: the block of the sticks of rank r at
//   space_displs[r] holds [plane][stick of r].
struct GpuExchangeLayout {
  const RankDistribution& ranks;
  std::span<const int> freq_displs;
  std::span<const int> space_displs;
};

// The transform stages of a GPU plan: sparse 3D FFTs as three passes of 1D FFTs along z, y and x
// (backward; forward in reverse), each fused with the scatter or gather of its pass, without
// clearing or transposing the grid.
//
// All pointers are device pointers, all work is enqueued on the plan's stream, and dense data
// is aligned to dense_alignment(). Work buffers have at least the size the corresponding
// *_work_size() returns (may be nullptr if that is 0); their contents are undefined on entry and
// on return. scaled selects the scaling 1 / (dim_x * dim_y * dim_z).
//
// Local plans run backward() / forward(). Distributed plans run, per batch, backward_z(), the
// exchange freq_buf -> space_buf, and backward_xy() for backward, and forward_xy(), the exchange
// space_buf -> freq_buf, and forward_z() for forward. The z stages are only called on ranks with
// sticks, the xy stages only on ranks with planes.
template <SupportedFloat T, bool R2C>
class GpuFft {
public:
  using Complex = std::complex<T>;
  using Space = std::conditional_t<R2C, T, Complex>;

  // local describes this rank's sticks; exchange is nullptr for local plans.
  GpuFft(const GpuContext& ctx, const PlanLayout& layout, const LocalStickData& local,
         const GpuExchangeLayout* exchange);
  ~GpuFft();

  GpuFft(const GpuFft&) = delete;
  GpuFft& operator=(const GpuFft&) = delete;

  // Alignment in bytes required of the dense buffers: the kernels access them as complex values.
  [[nodiscard]] static constexpr std::size_t dense_alignment() noexcept { return 2 * sizeof(T); }

  // Local plans: one batch, from the sparse input to the dense output and back. The inputs are not
  // modified.
  [[nodiscard]] std::size_t backward_work_size() const noexcept;
  void backward(const Complex* input, Space* output, Complex* work, bool scaled);
  [[nodiscard]] std::size_t forward_work_size() const noexcept;
  void forward(const Space* input, Complex* output, Complex* work, bool scaled,
               const T* multiplier = nullptr);

  // Distributed plans: the stages of one batch. The inputs are not modified.
  [[nodiscard]] std::size_t backward_z_work_size() const noexcept;
  void backward_z(const Complex* input, Complex* freq_buf, Complex* work, bool scaled);
  [[nodiscard]] std::size_t backward_xy_work_size() const noexcept;
  void backward_xy(const Complex* space_buf, Space* output, Complex* work);
  [[nodiscard]] std::size_t forward_xy_work_size() const noexcept;
  void forward_xy(const Space* input, Complex* space_buf, Complex* work,
                  const T* multiplier = nullptr);
  [[nodiscard]] std::size_t forward_z_work_size() const noexcept;
  void forward_z(const Complex* freq_buf, Complex* output, Complex* work, bool scaled);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

extern template class GpuFft<float, false>;
extern template class GpuFft<double, false>;
extern template class GpuFft<float, true>;
extern template class GpuFft<double, true>;

}  // namespace spfft::detail
