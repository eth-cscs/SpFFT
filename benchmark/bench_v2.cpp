// SPDX-License-Identifier: BSD-3-Clause

#include "harness.hpp"

#include <spfft/spfft.hpp>
#ifdef SPFFT_BENCH_MPI
#include <spfft/mpi.hpp>
#endif
#ifdef SPFFT_BENCH_GPU
#include <spfft/gpu.hpp>
#endif

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// Simple RAII host memory pool implementing spfft::Allocator so transient scratch workspaces are
// reused across transform calls without repeated OS mmap/munmap page faults.
class HostPoolAllocator final : public spfft::Allocator {
public:
  HostPoolAllocator() = default;

  ~HostPoolAllocator() override {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& blk : free_blocks_) {
      std::free(blk.ptr);
    }
    free_blocks_.clear();
  }

  HostPoolAllocator(const HostPoolAllocator&) = delete;
  HostPoolAllocator& operator=(const HostPoolAllocator&) = delete;

  void* allocate(std::size_t size, std::size_t alignment, spfft::MemoryType memory_type,
                 void* /*gpu_stream*/) override {
    if (memory_type != spfft::MemoryType::Host) {
      throw spfft::NotImplementedError("HostPoolAllocator only supports Host memory");
    }
    const std::size_t eff_align = std::max(alignment, alignof(void*));
    const std::size_t alloc_size = ((size + eff_align - 1) / eff_align) * eff_align;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (auto it = free_blocks_.begin(); it != free_blocks_.end(); ++it) {
        if (it->size == alloc_size && it->alignment >= eff_align) {
          void* ptr = it->ptr;
          free_blocks_.erase(it);
          return ptr;
        }
      }
    }
    void* ptr = std::aligned_alloc(eff_align, alloc_size);
    if (!ptr) {
      throw spfft::MemoryAllocError("HostPoolAllocator: aligned_alloc failed");
    }
    return ptr;
  }

  void deallocate(void* ptr, std::size_t size, std::size_t alignment,
                  spfft::MemoryType /*memory_type*/, void* /*gpu_stream*/) noexcept override {
    if (!ptr) {
      return;
    }
    const std::size_t eff_align = std::max(alignment, alignof(void*));
    const std::size_t alloc_size = ((size + eff_align - 1) / eff_align) * eff_align;
    std::lock_guard<std::mutex> lock(mutex_);
    free_blocks_.push_back({ptr, alloc_size, eff_align});
  }

private:
  struct Block {
    void* ptr;
    std::size_t size;
    std::size_t alignment;
  };

  std::mutex mutex_;
  std::vector<Block> free_blocks_;
};

template <typename T, bool R2C>
class V2PlanRunner {
public:
  using Complex = std::complex<T>;
  using Space = std::conditional_t<R2C, T, Complex>;
  using PlanT = std::conditional_t<R2C, spfft::PlanR2C<T>, spfft::PlanC2C<T>>;

  V2PlanRunner(const spfft_bench::Problem& p, const spfft_bench::BenchConfig& cfg)
      : plan_(create_plan(p, cfg)) {}

  // The harness (shared with the v1 benchmark) calls frequency -> space "backward" and
  // space -> frequency "forward".
  void backward(const Complex* in, Space* out) { plan_.sparse_to_dense(in, out); }

  void forward(const Space* in, Complex* out) {
    plan_.dense_to_sparse(in, out, spfft::ScalingType::Full);
  }

private:
  static PlanT create_plan(const spfft_bench::Problem& p, const spfft_bench::BenchConfig& cfg) {
    spfft::Options opts;
    if (cfg.use_gpu) {
#ifdef SPFFT_BENCH_GPU
      opts.set_processing_unit(spfft::ProcessingUnit::GPU);
      spfft::gpu::set_gpu_direct(opts, cfg.gpu_direct);
      spfft::gpu::set_fft_backend(opts, cfg.fft_backend == "vkfft" ? spfft::gpu::FftBackend::VkFFT
                                        : cfg.fft_backend == "cufft"
                                            ? spfft::gpu::FftBackend::cuFFT
                                            : spfft::gpu::FftBackend::Auto);
#else
      throw std::runtime_error("GPU benchmark requires GPU build");
#endif
    } else {
      opts.set_processing_unit(spfft::ProcessingUnit::Host).set_num_threads(cfg.num_threads);
      if (cfg.use_pool) {
        opts.set_allocator(std::make_shared<HostPoolAllocator>());
      }
    }
    std::span<const spfft::IntType> indices(p.triplets.data(), p.triplets.size());
    if (p.distributed()) {
#ifdef SPFFT_BENCH_MPI
      auto comm = spfft::mpi::make_communicator(MPI_COMM_WORLD);
      if constexpr (R2C) {
        return PlanT(comm, 1, p.dim_x, p.dim_y, p.dim_z, p.num_local_xy_planes, indices, opts);
      } else {
        return PlanT(comm, 1, p.dim_x, p.dim_y, p.dim_z, p.num_local_xy_planes, indices,
                     spfft::ExponentSign::Positive, opts);
      }
#else
      throw std::runtime_error("Distributed benchmark requires MPI build");
#endif
    }
    if constexpr (R2C) {
      return PlanT(1, p.dim_x, p.dim_y, p.dim_z, indices, opts);
    } else {
      return PlanT(1, p.dim_x, p.dim_y, p.dim_z, indices, spfft::ExponentSign::Positive, opts);
    }
  }

  PlanT plan_;
};

template <typename T, bool R2C>
spfft_bench::BenchResult run_typed(const spfft_bench::BenchConfig& cfg,
                                   const spfft_bench::Problem& p) {
  const std::string lib_name =
      cfg.use_gpu ? "spfft_v2_gpu" : (cfg.use_pool ? "spfft_v2_pool" : "spfft_v2");
  return spfft_bench::execute_benchmark<T, R2C>(
      cfg, p, lib_name,
      [&](const spfft_bench::Problem& prob) { return V2PlanRunner<T, R2C>(prob, cfg); });
}

}  // namespace

int main(int argc, char** argv) {
  try {
    spfft_bench::MpiGuard mpi(argc, argv);
    const auto cfg = spfft_bench::parse_args(argc, argv);
    if (cfg.help) {
      return 0;
    }
    const auto global_prob = spfft_bench::make_problem(cfg.problem);
    const auto prob = spfft_bench::distribute(global_prob, mpi.rank(), mpi.size());

    spfft_bench::BenchResult res;
    if (cfg.precision == spfft_bench::Precision::Double) {
      res = cfg.problem.r2c ? run_typed<double, true>(cfg, prob)
                            : run_typed<double, false>(cfg, prob);
    } else {
      res =
          cfg.problem.r2c ? run_typed<float, true>(cfg, prob) : run_typed<float, false>(cfg, prob);
    }
    spfft_bench::print_result(res, cfg.json_output, mpi.rank());
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}
