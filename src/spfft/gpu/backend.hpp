// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Interface of the GPU FFT backends (VkFFT: gpu/vkfft_backend.hpp, cuFFT: gpu/cufft_backend.hpp).
// GpuPlan (gpu/plan.hpp) validates the arguments, stages host data, allocates the buffers and runs
// the MPI exchange; a backend computes the transform stages on device buffers. The backend is
// selected at plan creation with spfft::gpu::set_fft_backend().

#include <spfft/config.h>

#include <spfft/allocator.hpp>
#include <spfft/gpu.hpp>
#include <spfft/types.hpp>

#include "spfft/gpu/buffer.hpp"
#include "spfft/gpu/memory.hpp"
#include "spfft/gpu/runtime.hpp"
#include "spfft/layout.hpp"

#include <complex>
#include <cstddef>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>

namespace spfft::detail {

// Device, stream and allocator of a GPU plan.
struct GpuContext {
  int device_id = 0;
  GpuStream stream = nullptr;
  std::shared_ptr<Allocator> allocator;

  template <typename ElemT>
  [[nodiscard]] GpuBuffer<ElemT> alloc_gpu(std::size_t count) const {
    return GpuBuffer<ElemT>(allocator, count, MemoryType::GPU, stream, kGpuAlignment, device_id);
  }
};

// Exchange buffers of a distributed plan (see GpuPlan::init_exchange):
// - freq_buf, this rank's sticks: the block of rank r at freq_displs[r] holds [stick][z] for the
//   z_per_rank[r] planes of rank r.
// - space_buf, all sticks on this rank's planes: the sticks of rank r at space_displs[r] hold
//   [stick][dim_z_local], in sticks_by_rank order.
struct GpuExchangeLayout {
  const RankDistribution& ranks;
  std::span<const int> freq_displs;
  std::span<const int> space_displs;
};

// Number of elements of ElemT that keeps the next part of a work buffer aligned to kGpuAlignment.
template <typename ElemT>
[[nodiscard]] constexpr std::size_t aligned_count(std::size_t count) noexcept {
  constexpr std::size_t step = kGpuAlignment / sizeof(ElemT);
  static_assert(step * sizeof(ElemT) == kGpuAlignment);
  return (count + step - 1) / step * step;
}

// Consecutive parts of a work buffer, each aligned to kGpuAlignment.
template <typename ElemT>
class WorkParts {
public:
  explicit WorkParts(ElemT* work) noexcept : next_(work) {}

  // The next part of count elements, nullptr if count is 0.
  [[nodiscard]] ElemT* take(std::size_t count) noexcept {
    if (count == 0) {
      return nullptr;
    }
    ElemT* part = next_;
    next_ += aligned_count<ElemT>(count);
    return part;
  }

private:
  ElemT* next_;
};

// Total size of work buffer parts of the given sizes (see WorkParts).
template <typename ElemT, typename... Counts>
[[nodiscard]] constexpr std::size_t work_size(Counts... counts) noexcept {
  return (std::size_t{0} + ... + aligned_count<ElemT>(static_cast<std::size_t>(counts)));
}

// The transform stages of a GPU plan. All pointers are device pointers, all work is enqueued on
// the plan's stream, and dense data is aligned to dense_alignment(). Work buffers have at least the
// size the corresponding *_work_size() returns (may be nullptr if that is 0); their contents are
// undefined on entry and on return. scaled selects the scaling 1 / (dim_x * dim_y * dim_z).
//
// Local plans run sparse_to_dense() / dense_to_sparse(). Distributed plans run, per batch,
// backward_z(), the exchange freq_buf -> space_buf, and backward_xy() for sparse-to-dense, and
// forward_xy(), the exchange space_buf -> freq_buf, and forward_z() for dense-to-sparse. The z
// stages are only called on ranks with sticks, the xy stages only on ranks with planes.
template <SupportedFloat T, bool R2C>
class GpuFftBackend {
public:
  using Complex = std::complex<T>;
  using Space = std::conditional_t<R2C, T, Complex>;

  virtual ~GpuFftBackend() = default;

  GpuFftBackend() = default;
  GpuFftBackend(const GpuFftBackend&) = delete;
  GpuFftBackend& operator=(const GpuFftBackend&) = delete;

  [[nodiscard]] virtual gpu::FftBackend kind() const noexcept = 0;

  // Alignment in bytes the backend requires of the dense buffers.
  [[nodiscard]] virtual std::size_t dense_alignment() const noexcept = 0;

  // Local plans: one batch, from the sparse input to the dense output and back. The inputs are not
  // modified.
  [[nodiscard]] virtual std::size_t sparse_to_dense_work_size() const noexcept = 0;
  virtual void sparse_to_dense(const Complex* input, Space* output, Complex* work, bool scaled) = 0;
  [[nodiscard]] virtual std::size_t dense_to_sparse_work_size() const noexcept = 0;
  virtual void dense_to_sparse(const Space* input, Complex* output, Complex* work, bool scaled) = 0;

  // Distributed plans: the stages of one batch. backward_xy() may overwrite space_buf, forward_z()
  // freq_buf; the other inputs are not modified.
  [[nodiscard]] virtual std::size_t backward_z_work_size() const noexcept = 0;
  virtual void backward_z(const Complex* input, Complex* freq_buf, Complex* work, bool scaled) = 0;
  [[nodiscard]] virtual std::size_t backward_xy_work_size() const noexcept = 0;
  virtual void backward_xy(Complex* space_buf, Space* output, Complex* work) = 0;
  [[nodiscard]] virtual std::size_t forward_xy_work_size() const noexcept = 0;
  virtual void forward_xy(const Space* input, Complex* space_buf, Complex* work) = 0;
  [[nodiscard]] virtual std::size_t forward_z_work_size() const noexcept = 0;
  virtual void forward_z(Complex* freq_buf, Complex* output, Complex* work, bool scaled) = 0;
};

// The backend a plan uses for the requested one (never Auto). Auto is VkFFT: after tuning, it is
// faster than cuFFT on most problems and at most about 15% slower (forward plus backward, single
// precision, without MPI). Throws NotImplementedError if the backend is not part of this build
// and InputError for an invalid value.
[[nodiscard]] gpu::FftBackend resolve_fft_backend(gpu::FftBackend requested);

// Create the backend of a plan with the given layout. local describes this rank's sticks;
// exchange is nullptr for local plans. backend must be resolved (see resolve_fft_backend()).
template <SupportedFloat T, bool R2C>
[[nodiscard]] std::unique_ptr<GpuFftBackend<T, R2C>> make_gpu_fft_backend(
    gpu::FftBackend backend, const GpuContext& ctx, const PlanLayout& layout,
    const LocalStickData& local, const GpuExchangeLayout* exchange);

}  // namespace spfft::detail
