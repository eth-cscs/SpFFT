// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/config.h>
#include <spfft/enums.h>

#include <cstddef>

namespace spfft {

/** @brief Memory space requested from an Allocator. */
enum class MemoryType {
  Host = SPFFT_MEM_HOST,     /**< Regular pageable host memory. */
  Pinned = SPFFT_MEM_PINNED, /**< Page-locked (pinned) host memory for fast GPU transfers. */
  GPU = SPFFT_MEM_GPU        /**< GPU device memory. */
};

/**
 * @brief Abstract memory allocator interface for SpFFT scratch and buffer allocations.
 *
 * Plans request workspace memory transiently during @c sparse_to_dense() / @c dense_to_sparse()
 * execution through the configured Allocator, and may also allocate persistent internal buffers
 * at plan creation (freed on plan destruction). Supplying a pool-backed or stream-ordered
 * allocator (e.g., Umpire, RMM, or @c cudaMallocAsync / @c hipMallocAsync) allows multiple plans
 * to share scratch memory without a dedicated grid object.
 *
 * With GPU-direct exchanges, GPU-aware MPI implementations typically transfer GPU memory between
 * processes on a node through CUDA / HIP IPC, which needs IPC-exportable allocations: plain
 * @c cudaMalloc / @c hipMalloc memory, or memory pools created as exportable. The default memory
 * pools of @c cudaMallocAsync / @c hipMallocAsync are not.
 *
 * Implementations must be thread-safe if plans sharing the same Allocator instance
 * are executed concurrently from multiple host threads.
 */
class SPFFT_EXPORT Allocator {
public:
  Allocator() = default;
  virtual ~Allocator();  // defined in the library (key function)

  /**
   * @brief Allocate at least @p size bytes in the requested memory space.
   *
   * SpFFT never calls allocate() with @p size == 0. Returning @c nullptr is treated as an
   * allocation failure and causes SpFFT to throw MemoryAllocError.
   *
   * @param size        Number of bytes to allocate (always > 0).
   * @param alignment   Minimum alignment in bytes (always a power of two).
   * @param memory_type Memory space to allocate from (Host, Pinned, or GPU).
   * @param gpu_stream  Active GPU stream (@c cudaStream_t / @c hipStream_t cast to @c void*)
   *                    for stream-ordered GPU or pinned host allocations, or @c nullptr if no
   *                    stream applies (e.g. pageable host allocations or default stream 0).
   * @return Non-null pointer to the allocated memory (aligned to at least @p alignment bytes).
   * @throws MemoryAllocError on allocation failure.
   */
  virtual void* allocate(std::size_t size, std::size_t alignment, MemoryType memory_type,
                         void* gpu_stream) = 0;

  /**
   * @brief Free memory previously obtained from allocate().
   *
   * For GPU and pinned memory, @p ptr may still be referenced by work enqueued on @p gpu_stream,
   * also when it is @c nullptr (the default stream 0, e.g. after @c spfft::gpu::set_stream()
   * with @c nullptr).
   * Implementations must ensure @p ptr is not freed on the host or reused on another stream
   * before preceding work on @p gpu_stream completes (e.g. via stream-ordered free or stream
   * synchronization).
   *
   * May also be invoked during plan destruction for persistent internal buffers.
   *
   * @param ptr         Pointer returned by a prior call to allocate() (may be @c nullptr).
   * @param size        Size in bytes originally passed to allocate().
   * @param alignment   Alignment in bytes originally passed to allocate().
   * @param memory_type Memory space originally passed to allocate().
   * @param gpu_stream  GPU stream on which any preceding work using @p ptr was enqueued,
   *                    or @c nullptr.
   */
  virtual void deallocate(void* ptr, std::size_t size, std::size_t alignment,
                          MemoryType memory_type, void* gpu_stream) noexcept = 0;

protected:
  Allocator(const Allocator&) = default;
  Allocator& operator=(const Allocator&) = default;
  Allocator(Allocator&&) noexcept = default;
  Allocator& operator=(Allocator&&) noexcept = default;
};

}  // namespace spfft
