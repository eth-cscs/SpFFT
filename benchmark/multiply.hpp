// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>

namespace spfft_bench {

// In-place baseline on stream 0. The grid contains real samples or interleaved complex pairs.
template <typename T>
void multiply_gpu(void* grid, const T* field, std::size_t count, bool real);

}  // namespace spfft_bench
