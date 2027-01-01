// SPDX-License-Identifier: BSD-3-Clause

// Custom allocator.
//
// Plans get their scratch memory from an Allocator. Pass one to Options to plug in a memory pool,
// or, as here, to track how much memory the plans sharing it use.

#include <spfft/spfft.hpp>

#include <atomic>
#include <complex>
#include <cstdio>
#include <initializer_list>
#include <memory>
#include <new>
#include <vector>

// [allocator]
class CountingAllocator final : public spfft::Allocator {
public:
  void* allocate(std::size_t size, std::size_t alignment, spfft::MemoryType memory_type,
                 void* /*gpu_stream*/) override {
    if (memory_type != spfft::MemoryType::Host) {
      throw spfft::MemoryAllocError("CountingAllocator only provides host memory");
    }
    void* ptr = ::operator new(size, std::align_val_t(alignment));
    const std::size_t current = (current_ += size);
    std::size_t peak = peak_.load();
    while (current > peak && !peak_.compare_exchange_weak(peak, current)) {
    }
    return ptr;
  }

  void deallocate(void* ptr, std::size_t size, std::size_t alignment,
                  spfft::MemoryType /*memory_type*/, void* /*gpu_stream*/) noexcept override {
    if (ptr == nullptr) return;
    ::operator delete(ptr, std::align_val_t(alignment));
    current_ -= size;
  }

  std::size_t peak() const noexcept { return peak_; }

private:
  // Atomic, because plans sharing an allocator may run concurrently on different threads.
  std::atomic<std::size_t> current_{0};
  std::atomic<std::size_t> peak_{0};
};
// [allocator]

int main() {
  try {
    // [use-allocator]
    auto allocator = std::make_shared<CountingAllocator>();

    spfft::Options opts;
    opts.set_processing_unit(spfft::ProcessingUnit::Host).set_allocator(allocator);
    // [use-allocator]

    const std::vector<spfft::IntType> indices = {0, 0, 0, 1, 2, 3, -1, -2, -3};

    // [share-allocator]
    // Both plans are created from the same options, so they share the allocator.
    spfft::Plan3DSparseC2C<float> small_plan(32, 32, 32, indices, opts);
    spfft::Plan3DSparseC2C<float> large_plan(64, 64, 64, indices, opts);
    // [share-allocator]

    const spfft::IntType batch_size = 4;
    for (spfft::Plan3DSparseC2C<float>* plan : {&small_plan, &large_plan}) {
      std::vector<std::complex<float>> freq(plan->sparse_buffer_size(batch_size), {1.0F, 0.0F});
      std::vector<std::complex<float>> space(plan->dense_buffer_size(batch_size));
      plan->backward(batch_size, freq.data(), space.data());
    }

    std::printf("peak memory allocated through the custom allocator: %zu bytes\n",
                allocator->peak());
    return 0;
  } catch (const spfft::GenericError& e) {
    std::fprintf(stderr, "SpFFT error %d: %s\n", static_cast<int>(e.error_code()), e.what());
    return 1;
  }
}
