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
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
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
  using PlanT = std::conditional_t<R2C, spfft::Plan3DSparseR2C<T>, spfft::Plan3DSparseC2C<T>>;

#ifdef SPFFT_BENCH_GPU
  using Tuning = spfft::detail::gpu_fft::Tuning;
#else
  struct Tuning;
#endif

  // tuning: replaces SPFFT_BENCH_TUNE of the environment.
  V2PlanRunner(const spfft_bench::Problem& p, const spfft_bench::BenchConfig& cfg,
               const std::shared_ptr<const Tuning>& tuning = nullptr)
      : plan_(create_plan(p, cfg, tuning)) {}

  // The harness (shared with the v1 benchmark) calls frequency -> space "backward" and
  // space -> frequency "forward".
  void backward(const Complex* in, Space* out) { plan_.backward(in, out); }

  void forward(const Space* in, Complex* out) { plan_.forward(in, out, spfft::ScalingType::Full); }

  void combined(const Complex* in, const T* field, Complex* out) {
    plan_.backward_multiply_forward(in, field, out, spfft::ScalingType::Full);
  }

private:
  static PlanT create_plan(const spfft_bench::Problem& p, const spfft_bench::BenchConfig& cfg,
                           [[maybe_unused]] const std::shared_ptr<const Tuning>& tuning) {
    spfft::Options opts;
    if (cfg.use_gpu) {
#ifdef SPFFT_BENCH_GPU
      opts.set_processing_unit(spfft::ProcessingUnit::GPU);
      spfft::gpu::set_gpu_direct(opts, cfg.gpu_direct);
      if (tuning) {
        spfft_bench::set_tuning(opts, tuning);
      } else {
        spfft_bench::set_tuning(opts);
      }
      // Order both transforms and the separate multiply on stream 0, with one final wait.
      if (cfg.compare_product || cfg.gpu_events || tuning) spfft::gpu::set_stream(opts, nullptr);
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

#ifdef SPFFT_BENCH_GPU
std::string json_string(std::string_view s) {
  std::string out = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') {
      out += '\\';
      out += c;
    } else if (static_cast<unsigned char>(c) < 0x20) {
      out += ' ';
    } else {
      out += c;
    }
  }
  return out + "\"";
}

// Times one pass of a transform. The other passes run once per transform, to give the timed pass
// its regular input, and the timed pass then runs repeatedly.
class PassTimer {
public:
  // max_growth: largest factor by which the values may grow before the transform starts over.
  PassTimer(int axis, int dim, double max_growth) : axis_(axis) {
    // Repeating an in-place pass multiplies the values by up to sqrt(2 dim), including the
    // doubled spectrum of a real transform.
    const double growth = 0.5 * std::log10(2.0 * std::max(dim, 2));
    in_place_runs_ = std::max(2, static_cast<int>(std::log10(max_growth) / growth));
  }

  // For Tuning::launch. Runs every pass once outside median().
  void launch(const spfft::detail::gpu_fft::PassLaunch& pass) {
    if (!samples_ || pass.axis != axis_ || pass.forward != forward_) {
      pass.run();
      return;
    }
    pass.run();  // untimed, follows a different pass
    for (int i = 1; samples_->size() < iters_ && (!pass.in_place || i < in_place_runs_); ++i) {
      if (warmup_ > 0) {
        --warmup_;
        pass.run();
        continue;
      }
      start_.record();
      pass.run();
      samples_->push_back(stop_.elapsed_since(start_));
    }
  }

  // Median time of the pass in milliseconds. transform runs the given direction once.
  template <typename F>
  double median(bool forward, int warmup, int iters, F&& transform) {
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(iters));
    samples_ = &samples;
    forward_ = forward;
    warmup_ = warmup;
    iters_ = static_cast<std::size_t>(iters);
    try {
      while (samples.size() < iters_) {
        const auto progress = std::pair(samples.size(), warmup_);
        transform();
        if (progress == std::pair(samples.size(), warmup_))
          throw std::runtime_error("The timed pass is empty");
      }
    } catch (...) {
      samples_ = nullptr;
      throw;
    }
    samples_ = nullptr;
    return spfft_bench::median_ms(std::move(samples));
  }

private:
  int axis_;
  int in_place_runs_;
  bool forward_ = false;
  int warmup_ = 0;
  std::size_t iters_ = 0;
  std::vector<double>* samples_ = nullptr;  // set while median() runs
  spfft_bench::BenchEvent start_, stop_;
};

// Calls task(i) for every i < count on up to num_threads threads. task must not throw.
void parallel_for(int num_threads, std::size_t count,
                  const std::function<void(std::size_t)>& task) {
  std::atomic<std::size_t> next{0};
  std::vector<std::jthread> threads;
  const auto size = std::min(static_cast<std::size_t>(num_threads), count);
  threads.reserve(size);
  for (std::size_t t = 0; t < size; ++t) {
    threads.emplace_back([&] {
      for (std::size_t i = next++; i < count; i = next++) task(i);
    });
  }
}

// The input and output buffers of a tuning sweep, reused by all batches for the same problem.
template <typename T, bool R2C>
struct SweepBuffers {
  using Complex = std::complex<T>;
  using Space = typename V2PlanRunner<T, R2C>::Space;

  explicit SweepBuffers(const spfft_bench::Problem& p)
      : freq(static_cast<std::size_t>(p.num_values())),
        freq_out(freq.size()),
        d_freq(freq.size()),
        d_freq_out(freq.size()),
        d_space(num_points(p)),
        d_space_out(num_points(p)) {
    using spfft_bench::det_unit_val;
    for (std::size_t i = 0; i < freq.size(); ++i) freq[i] = static_cast<Complex>(p.values[i]);
    spfft_bench::AlignedBuffer<Space> space(num_points(p));
    for (std::size_t i = 0; i < space.size(); ++i) {
      if constexpr (R2C) {
        space[i] = static_cast<T>(det_unit_val(i));
      } else {
        space[i] =
            Complex(static_cast<T>(det_unit_val(2 * i)), static_cast<T>(det_unit_val(2 * i + 1)));
      }
    }
    d_freq.upload(freq.data());
    d_space.upload(space.data());
  }

  spfft_bench::AlignedBuffer<Complex> freq, freq_out;
  spfft_bench::BenchDeviceBuffer<Complex> d_freq, d_freq_out;
  spfft_bench::BenchDeviceBuffer<Space> d_space, d_space_out;

private:
  static std::size_t num_points(const spfft_bench::Problem& p) {
    return static_cast<std::size_t>(p.dim_x) * p.dim_y * p.num_local_xy_planes;
  }
};

// Time every SPFFT_BENCH_TUNE string of specs in this process, so that the GPU context is
// initialized once. Each round creates the plans in a new random order and times them on stream
// zero with GPU events. One plan exists at a time. The first plan compiles the runtime kernels of
// all strings in parallel, before anything is timed; later plans find them in the cache. After
// every round but the last, cfg.drop removes strings that are clearly slower than the fastest one,
// except for the first string, the reference of the caller. Prints one JSON line per string, with
// the median time of every round and the trace records of the plan. With cfg.tune_axis, the times
// are those of one pass instead of the whole transform.
template <typename T, bool R2C>
void run_sweep(const spfft_bench::BenchConfig& cfg, const spfft_bench::Problem& p,
               SweepBuffers<T, R2C>& buffers, const std::vector<std::string>& specs) {
  using namespace spfft_bench;
  using Clock = std::chrono::steady_clock;
  using Runner = V2PlanRunner<T, R2C>;
  auto& [freq, freq_out, d_freq, d_freq_out, d_space, d_space_out] = buffers;

  struct Candidate {
    std::string error, trace;
    double setup_ms = 0, roundtrip_err = 0;
    std::vector<double> bwd, fwd;
    bool dropped = false;
    // Median over the rounds so far, summed over the timed directions.
    [[nodiscard]] double time() const {
      return (bwd.empty() ? 0 : median_ms(bwd)) + (fwd.empty() ? 0 : median_ms(fwd));
    }
  };
  std::vector<Candidate> results(specs.size());
  const bool time_bwd = cfg.direction != Direction::Forward;
  const bool time_fwd = cfg.direction != Direction::Backward;
  BenchEvent start, stop;
  auto median = [&](auto&& run) {
    for (int w = 0; w < cfg.warmup; ++w) run();
    std::vector<double> samples;
    for (int it = 0; it < cfg.iters; ++it) {
      start.record();
      run();
      samples.push_back(stop.elapsed_since(start));
    }
    return median_ms(std::move(samples));
  };

  const int dims[] = {static_cast<int>(p.dim_x), static_cast<int>(p.dim_y),
                      static_cast<int>(p.dim_z)};
  const bool pass_only = cfg.tune_axis >= 0;
  // Keep repeated in-place passes far from overflow, also for large input values.
  PassTimer timer(cfg.tune_axis, pass_only ? dims[cfg.tune_axis] : 0,
                  std::is_same_v<T, double> ? 1e200 : 1e24);

  std::mt19937 rng(0);
  std::vector<std::size_t> order(specs.size());
  std::iota(order.begin(), order.end(), std::size_t(0));

  const int cpus = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  const int compile_threads = cfg.compile_threads > 0 ? cfg.compile_threads : std::min(cpus, 16);
  std::ostringstream unused_trace;
  std::vector<std::shared_ptr<const typename Runner::Tuning>> candidates;
  for (const auto& spec : specs) {
    try {
      candidates.push_back(make_tuning(spec, unused_trace));
    } catch (const std::exception&) {
      // Reported below.
    }
  }
  double compile_ms = 0;
  bool compiled = false;

  for (int round = 0; round < cfg.rounds; ++round) {
    std::shuffle(order.begin(), order.end(), rng);
    for (std::size_t i : order) {
      auto& c = results[i];
      if (!c.error.empty() || c.dropped) continue;
      try {
        std::ostringstream trace;
        const auto tuning = make_tuning(specs[i], trace);
        if (pass_only) tuning->launch = [&timer](const auto& pass) { timer.launch(pass); };
        if (!compiled) {
          tuning->candidates = candidates;
          tuning->parallel_for = [&](std::size_t count, const auto& task) {
            const auto start = Clock::now();
            parallel_for(compile_threads, count, task);
            compile_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            compiled = true;
          };
        }
        compile_ms = 0;
        const auto t0 = Clock::now();
        Runner plan(p, cfg, tuning);
        if (round == 0) {
          c.setup_ms =
              std::chrono::duration<double, std::milli>(Clock::now() - t0).count() - compile_ms;
          c.trace = trace.str();
          plan.backward(d_freq.data(), d_space_out.data());
          plan.forward(d_space_out.data(), d_freq_out.data());
          d_freq_out.download(freq_out.data());
          c.roundtrip_err = roundtrip_rel_l2(freq_out.data(), freq.data(), p);
          if (!std::isfinite(c.roundtrip_err)) {
            throw std::runtime_error("non-finite roundtrip error");
          }
        }
        auto time = [&](bool forward, auto&& run) {
          return pass_only ? timer.median(forward, cfg.warmup, cfg.iters, run) : median(run);
        };
        if (time_bwd)
          c.bwd.push_back(time(false, [&] { plan.backward(d_freq.data(), d_space_out.data()); }));
        if (time_fwd)
          c.fwd.push_back(time(true, [&] { plan.forward(d_space.data(), d_freq_out.data()); }));
      } catch (const std::exception& e) {
        c.error = e.what();
      }
    }
    if (!cfg.drop.active() || round + 1 == cfg.rounds) continue;
    const auto active = [](const Candidate& c) { return c.error.empty() && !c.dropped; };
    double best = std::numeric_limits<double>::infinity();
    for (const auto& c : results) {
      if (active(c)) best = std::min(best, c.time());
    }
    const double limit = best * (1 + (round == 0 ? cfg.drop.first : cfg.drop.later));
    for (std::size_t i = 1; i < results.size(); ++i) {
      if (active(results[i]) && results[i].time() > limit) results[i].dropped = true;
    }
  }

  const auto header = make_result(cfg, p, "spfft_v2_gpu");
  const std::string grid =
      std::to_string(p.dim_x) + "x" + std::to_string(p.dim_y) + "x" + std::to_string(p.dim_z);
  for (std::size_t i = 0; i < specs.size(); ++i) {
    const auto& c = results[i];
    std::ostringstream line;
    line.precision(9);
    auto number = [&](double v) {
      if (std::isfinite(v)) {
        line << v;
      } else {
        line << "null";
      }
    };
    auto list = [&](const char* key, const std::vector<double>& values) {
      line << ",\"" << key << "\":[";
      for (std::size_t k = 0; k < values.size(); ++k) {
        if (k) line << ",";
        number(values[k]);
      }
      line << "]";
    };
    line << "{\"tune\":" << json_string(specs[i]) << ",\"grid\":\"" << grid << "\",\"type\":\""
         << (header.r2c ? "r2c" : "c2c") << "\",\"precision\":\""
         << (std::is_same_v<T, double> ? "double" : "float")
         << "\",\"ok\":" << (c.error.empty() ? "true" : "false");
    if (!c.error.empty()) {
      line << ",\"error\":" << json_string(c.error);
    } else {
      line << ",\"setup_ms\":";
      number(c.setup_ms);
      line << ",\"roundtrip_err\":";
      number(c.roundtrip_err);
      if (cfg.drop.active()) line << ",\"dropped\":" << (c.dropped ? "true" : "false");
      if (pass_only) line << ",\"timed_axis\":\"" << "xyz"[cfg.tune_axis] << "\"";
      list(pass_only ? "bwd_pass_median_ms" : "bwd_median_ms", c.bwd);
      list(pass_only ? "fwd_pass_median_ms" : "fwd_median_ms", c.fwd);
      line << ",\"stages\":[";
      std::istringstream records(c.trace);
      bool first = true;
      for (std::string record; std::getline(records, record);) {
        line << (first ? "" : ",") << record;
        first = false;
      }
      line << "]";
    }
    std::cout << line.str() << "}\n";
  }
}

// The problem of a tuning sweep with its buffers.
class SweepSession {
public:
  virtual ~SweepSession() = default;
  // Answers one batch, see run_sweep.
  virtual void run(const spfft_bench::BenchConfig& cfg, const std::vector<std::string>& specs) = 0;
};

template <typename T, bool R2C>
class TypedSweepSession final : public SweepSession {
public:
  explicit TypedSweepSession(const spfft_bench::ProblemConfig& config)
      : problem_(spfft_bench::distribute(spfft_bench::make_problem(config), 0, 1)),
        buffers_(problem_) {}

  void run(const spfft_bench::BenchConfig& cfg, const std::vector<std::string>& specs) override {
    run_sweep<T, R2C>(cfg, problem_, buffers_, specs);
  }

private:
  spfft_bench::Problem problem_;
  SweepBuffers<T, R2C> buffers_;
};

std::unique_ptr<SweepSession> make_session(const spfft_bench::BenchConfig& cfg) {
  const auto& problem = cfg.problem;
  if (cfg.precision == spfft_bench::Precision::Double) {
    if (problem.r2c) return std::make_unique<TypedSweepSession<double, true>>(problem);
    return std::make_unique<TypedSweepSession<double, false>>(problem);
  }
  if (problem.r2c) return std::make_unique<TypedSweepSession<float, true>>(problem);
  return std::make_unique<TypedSweepSession<float, false>>(problem);
}

// --tune-serve: answer batches of tuning strings from stdin in one process, so that a caller
// that chooses the next candidates from earlier results initializes the GPU only once.
//
// A batch is a line "@batch <rounds> <count> [<axis> [<drop>]]" followed by count strings. An axis
// (x, y or z) times only that pass, "all" whole transforms. drop takes the values of --drop. The
// defaults are those of the job. The reply is the output of run_sweep followed by "@end".
//
// A line "@job <options>" has no reply. It sets the options of the following batches: those of the
// command line, changed by the given ones. The problem is kept if the options leave it unchanged.
// The process ends at the end of the input, or with an error message for an invalid job or batch.
void serve(const spfft_bench::BenchConfig& defaults) {
  auto cfg = defaults;
  std::unique_ptr<SweepSession> session;  // created by the first batch that needs it
  for (std::string line; std::getline(std::cin, line);) {
    std::istringstream header(line);
    std::string tag;
    header >> tag;
    if (tag == "@job") {
      std::vector<std::string> words{tag};
      for (std::string word; header >> word;) words.push_back(word);
      std::vector<const char*> argv;
      for (const auto& word : words) argv.push_back(word.c_str());
      auto job = spfft_bench::parse_args(static_cast<int>(argv.size()), argv.data(),
                                         /*allow_product=*/true, defaults);
      if (job.help || !job.tune_serve)
        throw std::runtime_error("Invalid options in '" + line + "'");
      // Free the old buffers before the next problem allocates its own.
      if (job.problem != cfg.problem || job.precision != cfg.precision) session.reset();
      cfg = std::move(job);
      continue;
    }
    int rounds = 0, count = 0;
    if (tag != "@batch" || !(header >> rounds >> count) || rounds < 1 || count < 1)
      throw std::runtime_error(
          "Expected '@batch <rounds> <count> [<axis> [<drop>]]' or '@job <options>', got '" + line +
          "'");
    std::vector<std::string> specs(static_cast<std::size_t>(count));
    for (auto& spec : specs) {
      if (!std::getline(std::cin, spec)) throw std::runtime_error("Incomplete batch");
    }
    auto batch = cfg;
    batch.rounds = rounds;
    if (std::string axis; header >> axis)
      batch.tune_axis = axis == "all" ? -1 : spfft_bench::parse_axis(axis);
    if (std::string drop; header >> drop) batch.drop = spfft_bench::parse_drop(drop);
    if (!session) session = make_session(cfg);
    session->run(batch, specs);
    std::cout << "@end" << std::endl;
  }
}

std::vector<std::string> read_tune_list(const std::string& path) {
  std::ifstream file;
  if (path != "-") {
    file.open(path);
    if (!file) throw std::runtime_error("Cannot open " + path);
  }
  std::istream& in = path == "-" ? std::cin : file;
  std::vector<std::string> specs;
  for (std::string line; std::getline(in, line);) specs.push_back(line);
  if (specs.empty()) throw std::runtime_error("Empty --tune-list");
  return specs;
}
#endif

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
#ifdef SPFFT_BENCH_GPU
    if (cfg.tune_serve || !cfg.tune_list.empty()) {
      if (mpi.size() > 1)
        throw std::runtime_error("--tune-list and --tune-serve support a single rank");
      if (cfg.tune_serve) {
        serve(cfg);
      } else {
        make_session(cfg)->run(cfg, read_tune_list(cfg.tune_list));
      }
      return 0;
    }
#endif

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
