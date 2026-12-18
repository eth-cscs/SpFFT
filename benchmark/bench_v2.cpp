// SPDX-License-Identifier: BSD-3-Clause

#include "harness.hpp"

#include <spfft/spfft.hpp>
#ifdef SPFFT_BENCH_MPI
#include <spfft/mpi.hpp>
#endif
#ifdef SPFFT_BENCH_GPU
#include <spfft/gpu.hpp>
#include "multiply.hpp"
#include "tuning.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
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
  void backward(const Complex* in, Space* out) { plan_.backward(in, out); }

  void forward(const Space* in, Complex* out) { plan_.forward(in, out, spfft::ScalingType::Full); }

  void combined(const Complex* in, const T* field, Complex* out) {
    plan_.backward_multiply_forward(in, field, out, spfft::ScalingType::Full);
  }

private:
  static PlanT create_plan(const spfft_bench::Problem& p, const spfft_bench::BenchConfig& cfg) {
    spfft::Options opts;
    if (cfg.use_gpu) {
#ifdef SPFFT_BENCH_GPU
      opts.set_processing_unit(spfft::ProcessingUnit::GPU);
      spfft::gpu::set_gpu_direct(opts, cfg.gpu_direct);
      spfft_bench::tune(opts);
      // Order both transforms and the separate multiply on stream 0, with one final wait.
      if (cfg.compare_product || cfg.gpu_events) spfft::gpu::set_stream(opts, nullptr);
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
        return PlanT(comm, 1, p.dim_x, p.dim_y, p.dim_z, p.num_local_xy_planes, indices, opts);
      }
#else
      throw std::runtime_error("Distributed benchmark requires MPI build");
#endif
    }
    if constexpr (R2C) {
      return PlanT(1, p.dim_x, p.dim_y, p.dim_z, indices, opts);
    } else {
      return PlanT(1, p.dim_x, p.dim_y, p.dim_z, indices, opts);
    }
  }

  PlanT plan_;
};

template <typename T, bool R2C>
spfft_bench::BenchResult compare_product(const spfft_bench::BenchConfig& cfg,
                                         const spfft_bench::Problem& p,
                                         const std::string& lib_name) {
  using namespace spfft_bench;
  using Clock = std::chrono::steady_clock;
  using Complex = std::complex<T>;
  using Space = typename V2PlanRunner<T, R2C>::Space;
  V2PlanRunner<T, R2C> plan(p, cfg);
  auto res = make_result(cfg, p, lib_name);
  const auto n = static_cast<std::size_t>(p.num_values());
  const auto plane = static_cast<std::size_t>(p.dim_x) * p.dim_y;
  const auto points = plane * p.num_local_xy_planes;
  AlignedBuffer<Complex> input(n), output(n), reference(n);
  AlignedBuffer<T> field(points);
  AlignedBuffer<Space> grid(cfg.use_gpu ? 0 : points);
  for (std::size_t i = 0; i < n; ++i) input[i] = static_cast<Complex>(p.values[i]);
  for (std::size_t i = 0; i < points; ++i)
    field[i] = static_cast<T>(det_unit_val(plane * p.xy_plane_offset + i));

  auto* in = input.data();
  auto* out = output.data();
  auto* factors = field.data();
  auto* space = grid.data();
#ifdef SPFFT_BENCH_GPU
  BenchDeviceBuffer<Complex> d_input(cfg.use_gpu ? n : 0), d_output(cfg.use_gpu ? n : 0);
  BenchDeviceBuffer<T> d_field(cfg.use_gpu ? points : 0);
  BenchDeviceBuffer<Space> d_grid(cfg.use_gpu ? points : 0);
  if (cfg.use_gpu) {
    d_input.upload(in);
    d_field.upload(factors);
    in = d_input.data();
    out = d_output.data();
    factors = d_field.data();
    space = d_grid.data();
  }
#endif
  auto run = [&](bool combined) {
    if (combined) {
      plan.combined(in, factors, out);
    } else {
      plan.backward(in, space);
#ifdef SPFFT_BENCH_GPU
      if (cfg.use_gpu) {
        multiply_gpu(space, factors, points, R2C);
      } else
#endif
      {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(cfg.num_threads) if (cfg.num_threads > 1)
#endif
        for (std::size_t i = 0; i < points; ++i) space[i] *= factors[i];
      }
      plan.forward(space, out);
    }
#ifdef SPFFT_BENCH_GPU
    if (cfg.use_gpu) {
      const auto status = SPFFT_BENCH_GPU_PREFIX(StreamSynchronize)(nullptr);
      if (status != SPFFT_BENCH_GPU_PREFIX(Success)) {
        throw std::runtime_error(SPFFT_BENCH_GPU_PREFIX(GetErrorString)(status));
      }
    }
#endif
  };

  // Check the complete sparse result outside the timed region.
  run(false);
#ifdef SPFFT_BENCH_GPU
  if (cfg.use_gpu) d_output.download(output.data());
#endif
  std::copy_n(output.data(), n, reference.data());
  run(true);
#ifdef SPFFT_BENCH_GPU
  if (cfg.use_gpu) d_output.download(output.data());
#endif
  res.product_error = roundtrip_rel_l2(output.data(), reference.data(), p);
  if (!(res.product_error <= (std::is_same_v<T, float> ? 1e-5 : 1e-12))) {
    throw std::runtime_error("Combined product disagrees with separate transforms");
  }

  CacheFlusher flusher(cfg.flush_cache);
  std::vector<double> separate, combined;
  separate.reserve(cfg.iters);
  combined.reserve(cfg.iters);
  for (int i = 0; i < cfg.warmup; ++i) {
    run(false);
    run(true);
  }
  auto measure = [&](bool fused) {
    flusher.flush();
    mpi_barrier_if_needed(p.num_ranks);
    const auto start = Clock::now();
    run(fused);
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    (fused ? combined : separate).push_back(mpi_max_double(ms, p.num_ranks));
  };
  // Alternate which implementation goes first to balance cache and clock effects.
  for (int i = 0; i < cfg.iters; ++i) {
    measure(i % 2 == 0);
    measure(i % 2 != 0);
  }
  res.product_iters = cfg.iters;
  res.separate_ms = median_ms(std::move(separate));
  res.combined_ms = median_ms(std::move(combined));
  return res;
}

template <typename T, bool R2C>
spfft_bench::BenchResult run_typed(const spfft_bench::BenchConfig& cfg,
                                   const spfft_bench::Problem& p) {
  const std::string lib_name =
      cfg.use_gpu ? "spfft_v2_gpu" : (cfg.use_pool ? "spfft_v2_pool" : "spfft_v2");
  if (cfg.compare_product) return compare_product<T, R2C>(cfg, p, lib_name);
  return spfft_bench::execute_benchmark<T, R2C>(
      cfg, p, lib_name,
      [&](const spfft_bench::Problem& prob) { return V2PlanRunner<T, R2C>(prob, cfg); });
}

}  // namespace

int main(int argc, char** argv) {
  try {
    spfft_bench::MpiGuard mpi(argc, argv);
    auto cfg = spfft_bench::parse_args(argc, argv, /*allow_product=*/true);
    cfg.gpu_events = cfg.use_gpu && std::getenv("SPFFT_BENCH_TUNE");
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
