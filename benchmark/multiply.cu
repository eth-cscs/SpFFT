// SPDX-License-Identifier: BSD-3-Clause

#include "multiply.hpp"

#if defined(SPFFT_BENCH_CUDA)
#include <cuda_runtime.h>
#define BENCH_GPU(val) cuda##val
#else
#include <hip/hip_runtime.h>
#define BENCH_GPU(val) hip##val
#endif

#include <stdexcept>
#include <string>
#include <type_traits>

namespace spfft_bench {

template <typename T, typename Value>
__global__ void multiply_kernel(Value* grid, const T* field, std::size_t count) {
  const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    auto v = grid[i];
    if constexpr (std::is_same_v<Value, T>) {
      v *= field[i];
    } else {
      v.x *= field[i];
      v.y *= field[i];
    }
    grid[i] = v;
  }
}

template <typename T>
void multiply_gpu(void* grid, const T* field, std::size_t count, bool real) {
  if (!count) return;
  constexpr unsigned threads = 256;
  const auto blocks = static_cast<unsigned>((count + threads - 1) / threads);
  if (real) {
    multiply_kernel<<<blocks, threads>>>(static_cast<T*>(grid), field, count);
  } else {
    using Pair = std::conditional_t<std::is_same_v<T, float>, float2, double2>;
    multiply_kernel<<<blocks, threads>>>(static_cast<Pair*>(grid), field, count);
  }
  const auto status = BENCH_GPU(GetLastError)();
  if (status != BENCH_GPU(Success)) {
    throw std::runtime_error(std::string("multiply_kernel: ") + BENCH_GPU(GetErrorString)(status));
  }
}

template void multiply_gpu(void*, const float*, std::size_t, bool);
template void multiply_gpu(void*, const double*, std::size_t, bool);

}  // namespace spfft_bench
