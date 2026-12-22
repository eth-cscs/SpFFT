// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "problem.hpp"

#ifdef SPFFT_BENCH_MPI
#include <mpi.h>
#endif

#ifdef SPFFT_BENCH_GPU
#if defined(SPFFT_BENCH_CUDA)
#include <cuda_runtime.h>
#define SPFFT_BENCH_GPU_PREFIX(val) cuda##val
#elif defined(SPFFT_BENCH_ROCM)
#include <hip/hip_runtime.h>
#define SPFFT_BENCH_GPU_PREFIX(val) hip##val
#endif
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace spfft_bench {

#ifdef SPFFT_BENCH_MPI
inline void check_mpi(int rc, const char* call) {
  if (rc != MPI_SUCCESS) {
    throw std::runtime_error(std::string(call) + " failed with MPI error code " +
                             std::to_string(rc));
  }
}

class MpiGuard {
public:
  MpiGuard(int& argc, char**& argv) {
    int initialized = 0;
    check_mpi(MPI_Initialized(&initialized), "MPI_Initialized");
    if (!initialized) {
      check_mpi(MPI_Init(&argc, &argv), "MPI_Init");
      owns_init_ = true;
    }
    check_mpi(MPI_Comm_rank(MPI_COMM_WORLD, &rank_), "MPI_Comm_rank");
    check_mpi(MPI_Comm_size(MPI_COMM_WORLD, &size_), "MPI_Comm_size");
  }

  ~MpiGuard() {
    if (owns_init_) {
      int finalized = 0;
      if (MPI_Finalized(&finalized) == MPI_SUCCESS && !finalized) {
        MPI_Finalize();
      }
    }
  }

  MpiGuard(const MpiGuard&) = delete;
  MpiGuard& operator=(const MpiGuard&) = delete;

  [[nodiscard]] int rank() const noexcept { return rank_; }
  [[nodiscard]] int size() const noexcept { return size_; }

private:
  bool owns_init_ = false;
  int rank_ = 0;
  int size_ = 1;
};
#else
class MpiGuard {
public:
  MpiGuard(int& /*argc*/, char**& /*argv*/) noexcept {}
  [[nodiscard]] int rank() const noexcept { return 0; }
  [[nodiscard]] int size() const noexcept { return 1; }
};
#endif

// 64-byte aligned RAII buffer for caller inputs/outputs.
template <typename T>
class AlignedBuffer {
public:
  static constexpr std::size_t kAlignment = 64;

  AlignedBuffer() noexcept = default;

  explicit AlignedBuffer(std::size_t count) : count_(count) {
    if (count_ == 0) {
      return;
    }
    const std::size_t bytes = count_ * sizeof(T);
    const std::size_t alloc_bytes = ((bytes + kAlignment - 1) / kAlignment) * kAlignment;
    void* raw = std::aligned_alloc(kAlignment, alloc_bytes);
    if (!raw) {
      throw std::bad_alloc();
    }
    data_ = static_cast<T*>(raw);
    std::fill_n(data_, count_, T{});
  }

  ~AlignedBuffer() { std::free(data_); }

  AlignedBuffer(const AlignedBuffer&) = delete;
  AlignedBuffer& operator=(const AlignedBuffer&) = delete;

  AlignedBuffer(AlignedBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)), count_(std::exchange(other.count_, 0)) {}

  AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
    if (this != &other) {
      std::free(data_);
      data_ = std::exchange(other.data_, nullptr);
      count_ = std::exchange(other.count_, 0);
    }
    return *this;
  }

  [[nodiscard]] T* data() noexcept { return data_; }
  [[nodiscard]] const T* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t size() const noexcept { return count_; }
  T& operator[](std::size_t i) noexcept { return data_[i]; }
  const T& operator[](std::size_t i) const noexcept { return data_[i]; }

private:
  T* data_ = nullptr;
  std::size_t count_ = 0;
};

// Evicts CPU caches (including large L3 such as 96 MiB 3D V-Cache) via a 256 MiB sweep.
class CacheFlusher {
public:
  explicit CacheFlusher(bool enabled) {
    if (enabled) {
      constexpr std::size_t kBytes = 256ull * 1024ull * 1024ull;
      buf_ = AlignedBuffer<std::uint64_t>(kBytes / sizeof(std::uint64_t));
    }
  }

  void flush() {
    if (buf_.size() == 0) {
      return;
    }
    ++epoch_;
    const std::uint64_t val = epoch_;
    std::uint64_t* p = buf_.data();
    const std::size_t n = buf_.size();
    for (std::size_t i = 0; i < n; i += 8) {
      p[i] = val;
    }
    sink_ += p[0] + p[n - 8];
  }

  [[nodiscard]] std::uint64_t sink() const noexcept { return sink_; }

private:
  AlignedBuffer<std::uint64_t> buf_;
  std::uint64_t epoch_ = 0;
  volatile std::uint64_t sink_ = 0;
};

enum class Precision { Double, Float };
enum class Direction { Both, Backward, Forward };

// Early dropping of slow configurations in a tuning sweep, as fractions by which a configuration
// may be slower than the fastest one after the first and after later rounds. 0 disables it.
struct DropRule {
  double first = 0;
  double later = 0;
  [[nodiscard]] bool active() const noexcept { return first > 0; }
};

struct BenchConfig {
  ProblemConfig problem;
  Precision precision = Precision::Double;
  Direction direction = Direction::Both;
  int num_threads = 1;
  int warmup = 2;
  int iters = 10;
  bool compare_product = false;
  bool flush_cache = false;
  bool use_pool = false;
  bool help = false;  // --help: usage printed, nothing to run
  bool use_gpu = false;
  bool gpu_events = false;
  bool gpu_direct = true;
  std::string exchange = "default";
  bool json_output = false;
  // GPU tuning sweep: SPFFT_BENCH_TUNE strings, one per line, timed in one process.
  std::string tune_list;
  int rounds = 1;
  bool tune_serve = false;  // read batches of tuning strings from stdin, see bench_v2.cpp
  int tune_axis = -1;       // time only the pass of this axis (0 = x), -1 for whole transforms
  DropRule drop;
  int compile_threads = 0;  // for the runtime kernels of a sweep, 0 for the default
};

inline std::vector<std::string> split_csv(std::string_view s) {
  std::vector<std::string> out;
  std::size_t start = 0;
  while (start <= s.size()) {
    const std::size_t pos = s.find(',', start);
    if (pos == std::string_view::npos) {
      out.emplace_back(s.substr(start));
      break;
    }
    out.emplace_back(s.substr(start, pos - start));
    start = pos + 1;
  }
  return out;
}

inline void print_usage(const char* prog) {
  std::cerr
      << "Usage: " << prog << " [options]\n"
      << "  --case <name>        Named SIRIUS case (Si64-wf, Si216-wf, Si512-wf, Si512-wf-k,\n"
      << "                       Si1728-wf, Si4096-wf, Si216-wf-80Ry, slab-wf, Si216-rho,\n"
      << "                       Si512-rho, Si1728-rho, Si4096-rho)\n"
      << "  -d <N|Nx,Ny,Nz>      Grid dimensions (default: 128)\n"
      << "  -p <pattern>         sphere | cylinder | full | sirius-wf | sirius-rho\n"
      << "  -r <radius>          Sphere radius fraction (default: 0.5)\n"
      << "  -s <sparsity>        Cylinder sparsity fraction (default: 0.5)\n"
      << "  --cell <a|ax,ay,az>  SIRIUS cell edges in bohr\n"
      << "  --cutoff <val>       SIRIUS cutoff in a.u.^-1\n"
      << "  --k <kx,ky,kz>       SIRIUS k-point\n"
      << "  --order <ord>        auto | grid | sirius | shuffled\n"
      << "  -t <type>            c2c | r2c (default: c2c)\n"
      << "  -P <prec>            double | float (default: double)\n"
      << "  -D <dir>             both | backward | forward (default: both)\n"
      << "  -T <threads>         OpenMP threads per rank (default: 1)\n"
      << "  -w <warmup>          Warmup iterations (default: 2)\n"
      << "  -n <iters>           Timed iterations (default: 10)\n"
      << "  --flush              Flush L3 cache before every timed iteration\n"
      << "  --compare-product   (v2 only) Compare backward/multiply/forward with the combined "
         "call\n"
      << "  --pool               (v2 only) Use pooling spfft::Allocator\n"
      << "  --gpu                (GPU builds) Execute on GPU with device buffers\n"
      << "  --no-gpu-direct      (GPU+MPI builds) Stage MPI exchanges through host memory\n"
      << "  --exchange <type>    (v1 MPI only) default | buffered | compact | unbuffered\n"
      << "  --json               Emit compact JSON output line\n"
      << "  --tune-list <file>   (v2 GPU only) Time each SPFFT_BENCH_TUNE string in the file\n"
      << "                       (one per line, empty for the default; - for stdin) and\n"
      << "                       print one JSON line per string\n"
      << "  --rounds <n>         Interleaved rounds for --tune-list (default: 1)\n"
      << "  --tune-serve         (v2 GPU only) Like --tune-list, for batches read from stdin:\n"
      << "                       '@batch <rounds> <count> [<axis> [<drop>]]' and count\n"
      << "                       strings; each batch answers with count JSON lines and '@end'.\n"
      << "                       '@job <options>' changes the options of the following batches,\n"
      << "                       starting from those of the command line\n"
      << "  --tune-axis <x|y|z>  Time only the pass of this axis with --tune-list or\n"
      << "                       --tune-serve (default: whole transforms)\n"
      << "  --drop <first,later> Drop a string if it is slower than the fastest one by more than\n"
      << "                       the fraction first after round 1 or later after another round.\n"
      << "                       Always keeps the first string (default: none)\n"
      << "  --compile-threads <n> Threads for the runtime kernels of a sweep (default: the CPUs,\n"
      << "                       at most 16)\n";
}

inline int parse_axis(std::string_view s) {
  if (s.size() != 1 || s[0] < 'x' || s[0] > 'z') {
    throw std::runtime_error("Expected axis x, y or z, got '" + std::string(s) + "'");
  }
  return s[0] - 'x';
}

// "none" or "<first>,<later>", e.g. 0.1,0.05.
inline DropRule parse_drop(const std::string& s) {
  if (s == "none") return {};
  std::istringstream in(s);
  DropRule rule;
  char comma = 0;
  if (!(in >> rule.first >> comma >> rule.later) || comma != ',' || !in.eof() || rule.first <= 0 ||
      rule.later <= 0) {
    throw std::runtime_error("Expected 'none' or two positive numbers '<first>,<later>', got '" +
                             s + "'");
  }
  return rule;
}

// cfg: the defaults of options that argv does not set.
inline BenchConfig parse_args(int argc, const char* const* argv, bool allow_product = false,
                              BenchConfig cfg = {}) {
  auto need_val = [&](int& i, std::string_view opt) -> std::string_view {
    if (i + 1 >= argc) {
      throw std::runtime_error("Missing value for option " + std::string(opt));
    }
    return argv[++i];
  };

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      // Returns instead of exiting, so that MPI is finalized.
      print_usage(argv[0]);
      cfg.help = true;
      return cfg;
    } else if (arg == "--case") {
      apply_named_case(cfg.problem, need_val(i, arg));
    } else if (arg == "-d") {
      auto parts = split_csv(need_val(i, arg));
      if (parts.size() == 1) {
        cfg.problem.dim_x = cfg.problem.dim_y = cfg.problem.dim_z = std::stoi(parts[0]);
      } else if (parts.size() == 3) {
        cfg.problem.dim_x = std::stoi(parts[0]);
        cfg.problem.dim_y = std::stoi(parts[1]);
        cfg.problem.dim_z = std::stoi(parts[2]);
      } else {
        throw std::runtime_error("Invalid -d value");
      }
    } else if (arg == "-p") {
      const auto v = need_val(i, arg);
      if (v == "sphere") {
        cfg.problem.pattern = Pattern::Sphere;
      } else if (v == "cylinder") {
        cfg.problem.pattern = Pattern::Cylinder;
      } else if (v == "full") {
        cfg.problem.pattern = Pattern::Full;
      } else if (v == "sirius-wf") {
        cfg.problem.pattern = Pattern::SiriusWf;
      } else if (v == "sirius-rho") {
        cfg.problem.pattern = Pattern::SiriusRho;
      } else {
        throw std::runtime_error("Unknown pattern: " + std::string(v));
      }
    } else if (arg == "-r") {
      cfg.problem.radius = std::stod(std::string(need_val(i, arg)));
    } else if (arg == "-s") {
      cfg.problem.sparsity = std::stod(std::string(need_val(i, arg)));
    } else if (arg == "--cell") {
      auto parts = split_csv(need_val(i, arg));
      if (parts.size() == 1) {
        const double a = std::stod(parts[0]);
        cfg.problem.cell = {a, a, a};
      } else if (parts.size() == 3) {
        cfg.problem.cell = {std::stod(parts[0]), std::stod(parts[1]), std::stod(parts[2])};
      } else {
        throw std::runtime_error("Invalid --cell value");
      }
    } else if (arg == "--cutoff") {
      cfg.problem.cutoff = std::stod(std::string(need_val(i, arg)));
    } else if (arg == "--k") {
      auto parts = split_csv(need_val(i, arg));
      if (parts.size() != 3) {
        throw std::runtime_error("Invalid --k value");
      }
      cfg.problem.k = {std::stod(parts[0]), std::stod(parts[1]), std::stod(parts[2])};
    } else if (arg == "--order") {
      const auto v = need_val(i, arg);
      if (v == "auto") {
        cfg.problem.order = Order::Auto;
      } else if (v == "grid") {
        cfg.problem.order = Order::Grid;
      } else if (v == "sirius") {
        cfg.problem.order = Order::Sirius;
      } else if (v == "shuffled") {
        cfg.problem.order = Order::Shuffled;
      } else {
        throw std::runtime_error("Unknown order: " + std::string(v));
      }
    } else if (arg == "-t" || arg == "--type") {
      const auto v = need_val(i, arg);
      if (v == "c2c") {
        cfg.problem.r2c = false;
      } else if (v == "r2c") {
        cfg.problem.r2c = true;
      } else {
        throw std::runtime_error("Unknown type: " + std::string(v));
      }
    } else if (arg == "-P" || arg == "--precision") {
      const auto v = need_val(i, arg);
      if (v == "double") {
        cfg.precision = Precision::Double;
      } else if (v == "float") {
        cfg.precision = Precision::Float;
      } else {
        throw std::runtime_error("Unknown precision: " + std::string(v));
      }
    } else if (arg == "-D" || arg == "--dir") {
      const auto v = need_val(i, arg);
      if (v == "both") {
        cfg.direction = Direction::Both;
      } else if (v == "backward") {
        cfg.direction = Direction::Backward;
      } else if (v == "forward") {
        cfg.direction = Direction::Forward;
      } else {
        throw std::runtime_error("Unknown direction: " + std::string(v));
      }
    } else if (arg == "-T" || arg == "--threads") {
      cfg.num_threads = std::stoi(std::string(need_val(i, arg)));
    } else if (arg == "-w" || arg == "--warmup") {
      cfg.warmup = std::stoi(std::string(need_val(i, arg)));
    } else if (arg == "-n" || arg == "--iters") {
      cfg.iters = std::stoi(std::string(need_val(i, arg)));
    } else if (arg == "--flush") {
      cfg.flush_cache = true;
    } else if (arg == "--compare-product" && allow_product) {
      cfg.compare_product = true;
    } else if (arg == "--pool") {
      cfg.use_pool = true;
    } else if (arg == "--gpu") {
      cfg.use_gpu = true;
    } else if (arg == "--no-gpu-direct") {
      cfg.gpu_direct = false;
    } else if (arg == "--exchange") {
      cfg.exchange = std::string(need_val(i, arg));
    } else if (arg == "--json") {
      cfg.json_output = true;
    } else if (arg == "--tune-list" && allow_product) {
      cfg.tune_list = std::string(need_val(i, arg));
    } else if (arg == "--tune-serve" && allow_product) {
      cfg.tune_serve = true;
    } else if (arg == "--tune-axis" && allow_product) {
      cfg.tune_axis = parse_axis(need_val(i, arg));
    } else if (arg == "--drop" && allow_product) {
      cfg.drop = parse_drop(std::string(need_val(i, arg)));
    } else if (arg == "--compile-threads" && allow_product) {
      cfg.compile_threads = std::stoi(std::string(need_val(i, arg)));
      if (cfg.compile_threads < 1) {
        throw std::runtime_error("--compile-threads must be at least 1");
      }
    } else if (arg == "--rounds") {
      cfg.rounds = std::stoi(std::string(need_val(i, arg)));
    } else {
      throw std::runtime_error("Unknown option: " + std::string(arg));
    }
  }
  if (cfg.compare_product && cfg.direction != Direction::Both) {
    throw std::runtime_error("--compare-product requires both transform directions");
  }
  if (cfg.iters < 1) {
    throw std::runtime_error("-n must be at least 1");
  }
  if (cfg.rounds < 1) {
    throw std::runtime_error("--rounds must be at least 1");
  }
  if ((!cfg.tune_list.empty() || cfg.tune_serve) && (!cfg.use_gpu || cfg.compare_product)) {
    throw std::runtime_error(
        "--tune-list and --tune-serve require --gpu and exclude --compare-product");
  }
  if (!cfg.tune_list.empty() && cfg.tune_serve) {
    throw std::runtime_error("--tune-list and --tune-serve exclude each other");
  }
  if ((cfg.tune_axis >= 0 || cfg.drop.active() || cfg.compile_threads > 0) &&
      cfg.tune_list.empty() && !cfg.tune_serve) {
    throw std::runtime_error(
        "--tune-axis, --drop and --compile-threads require --tune-list or --tune-serve");
  }
  if (cfg.warmup < 0) {
    throw std::runtime_error("-w must not be negative");
  }
  // The GPU runs use neither: do not report them as used.
  if (cfg.use_gpu && (cfg.use_pool || cfg.flush_cache)) {
    std::cerr << "Warning: --pool and --flush apply to host runs only and are ignored with --gpu\n";
    cfg.use_pool = false;
    cfg.flush_cache = false;
  }
  return cfg;
}

// Fast deterministic hash in [-1, 1) keyed by global index (identical across local and MPI runs).
[[nodiscard]] inline double det_unit_val(std::uint64_t idx) noexcept {
  std::uint64_t z = idx + 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  z = z ^ (z >> 31);
  // Top 24 bits -> float in [-1, 1), matching spfft_test's shared single-precision input values.
  const float u = static_cast<float>(z >> 40) * (2.0f / 16777216.0f) - 1.0f;
  return static_cast<double>(u);
}

[[nodiscard]] inline double mpi_sum_double(double local_val, int num_ranks) {
#ifdef SPFFT_BENCH_MPI
  if (num_ranks > 1) {
    double global_val = 0.0;
    check_mpi(MPI_Allreduce(&local_val, &global_val, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD),
              "MPI_Allreduce(SUM)");
    return global_val;
  }
#else
  (void)num_ranks;
#endif
  return local_val;
}

[[nodiscard]] inline double mpi_max_double(double local_val, int num_ranks) {
#ifdef SPFFT_BENCH_MPI
  if (num_ranks > 1) {
    double global_val = 0.0;
    check_mpi(MPI_Allreduce(&local_val, &global_val, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD),
              "MPI_Allreduce(MAX)");
    return global_val;
  }
#else
  (void)num_ranks;
#endif
  return local_val;
}

inline void mpi_barrier_if_needed(int num_ranks) {
#ifdef SPFFT_BENCH_MPI
  if (num_ranks > 1) {
    check_mpi(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier");
  }
#else
  (void)num_ranks;
#endif
}

struct Checksum {
  double l2_norm = 0.0;
  double weighted_re = 0.0;
  double weighted_im = 0.0;
};

template <typename T>
Checksum space_checksum_c2c(const std::complex<T>* data, const Problem& p) {
  const std::size_t plane = static_cast<std::size_t>(p.dim_x) * static_cast<std::size_t>(p.dim_y);
  double norm_sq = 0.0;
  double wre = 0.0;
  double wim = 0.0;
  for (int lz = 0; lz < p.num_local_xy_planes; ++lz) {
    const std::uint64_t gz = static_cast<std::uint64_t>(p.xy_plane_offset + lz);
    const std::uint64_t base = gz * plane;
    const std::complex<T>* row = data + static_cast<std::size_t>(lz) * plane;
    for (std::size_t i = 0; i < plane; ++i) {
      const double re = static_cast<double>(row[i].real());
      const double im = static_cast<double>(row[i].imag());
      norm_sq += re * re + im * im;
      const double w = det_unit_val((base + i) ^ 0x5555555555555555ull);
      wre += w * re;
      wim += w * im;
    }
  }
  Checksum cs;
  cs.l2_norm = std::sqrt(mpi_sum_double(norm_sq, p.num_ranks));
  cs.weighted_re = mpi_sum_double(wre, p.num_ranks);
  cs.weighted_im = mpi_sum_double(wim, p.num_ranks);
  return cs;
}

template <typename T>
Checksum space_checksum_r2c(const T* data, const Problem& p) {
  const std::size_t plane = static_cast<std::size_t>(p.dim_x) * static_cast<std::size_t>(p.dim_y);
  double norm_sq = 0.0;
  double wre = 0.0;
  for (int lz = 0; lz < p.num_local_xy_planes; ++lz) {
    const std::uint64_t gz = static_cast<std::uint64_t>(p.xy_plane_offset + lz);
    const std::uint64_t base = gz * plane;
    const T* row = data + static_cast<std::size_t>(lz) * plane;
    for (std::size_t i = 0; i < plane; ++i) {
      const double re = static_cast<double>(row[i]);
      norm_sq += re * re;
      const double w = det_unit_val((base + i) ^ 0x5555555555555555ull);
      wre += w * re;
    }
  }
  Checksum cs;
  cs.l2_norm = std::sqrt(mpi_sum_double(norm_sq, p.num_ranks));
  cs.weighted_re = mpi_sum_double(wre, p.num_ranks);
  cs.weighted_im = 0.0;
  return cs;
}

template <typename T>
Checksum freq_checksum(const std::complex<T>* data, const Problem& p) {
  double norm_sq = 0.0;
  double wre = 0.0;
  double wim = 0.0;
  const int n = p.num_values();
  for (int i = 0; i < n; ++i) {
    const double re = static_cast<double>(data[i].real());
    const double im = static_cast<double>(data[i].imag());
    norm_sq += re * re + im * im;
    const int x = p.triplets[3 * i];
    const int y = p.triplets[3 * i + 1];
    const int z = p.triplets[3 * i + 2];
    const std::uint64_t key = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(x)) << 42) ^
                              (static_cast<std::uint64_t>(static_cast<std::uint32_t>(y)) << 21) ^
                              static_cast<std::uint64_t>(static_cast<std::uint32_t>(z));
    const double w = det_unit_val(key ^ 0xaaaaaaaaaaaaaaaaull);
    wre += w * re;
    wim += w * im;
  }
  Checksum cs;
  cs.l2_norm = std::sqrt(mpi_sum_double(norm_sq, p.num_ranks));
  cs.weighted_re = mpi_sum_double(wre, p.num_ranks);
  cs.weighted_im = mpi_sum_double(wim, p.num_ranks);
  return cs;
}

template <typename T>
double roundtrip_rel_l2(const std::complex<T>* actual, const std::complex<T>* expected,
                        const Problem& p) {
  double diff_sq = 0.0;
  double ref_sq = 0.0;
  const int n = p.num_values();
  for (int i = 0; i < n; ++i) {
    const double dr =
        static_cast<double>(actual[i].real()) - static_cast<double>(expected[i].real());
    const double di =
        static_cast<double>(actual[i].imag()) - static_cast<double>(expected[i].imag());
    const double rr = static_cast<double>(expected[i].real());
    const double ri = static_cast<double>(expected[i].imag());
    diff_sq += dr * dr + di * di;
    ref_sq += rr * rr + ri * ri;
  }
  const double g_diff = mpi_sum_double(diff_sq, p.num_ranks);
  const double g_ref = mpi_sum_double(ref_sq, p.num_ranks);
  return std::sqrt(g_diff) / std::max(1.0, std::sqrt(g_ref));
}

[[nodiscard]] inline double median_ms(std::vector<double> samples) {
  if (samples.empty()) {
    return 0.0;
  }
  std::sort(samples.begin(), samples.end());
  const std::size_t n = samples.size();
  if (n % 2 == 1) {
    return samples[n / 2];
  }
  return 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
}

struct BenchResult {
  std::string library;
  std::string case_name;
  int dim_x = 0;
  int dim_y = 0;
  int dim_z = 0;
  long long num_global_values = 0;
  double fill_pct = 0.0;
  bool r2c = false;
  Precision precision = Precision::Double;
  int num_ranks = 1;
  int num_threads = 1;
  bool use_pool = false;
  bool flush_cache = false;

  int product_iters = 0;
  double separate_ms = 0.0;
  double combined_ms = 0.0;
  double product_error = 0.0;
  double setup_ms = 0.0;
  double bwd_median_ms = 0.0;
  double bwd_min_ms = 0.0;
  double fwd_median_ms = 0.0;
  double fwd_min_ms = 0.0;
  double roundtrip_err = 0.0;
  Checksum bwd_cs;
  Checksum fwd_cs;
};

#ifdef SPFFT_BENCH_GPU
// Tuning runs submit work on stream zero. Record both events on that same stream.
class BenchEvent {
public:
  BenchEvent() { check(SPFFT_BENCH_GPU_PREFIX(EventCreate)(&event_)); }
  BenchEvent(const BenchEvent&) = delete;
  BenchEvent& operator=(const BenchEvent&) = delete;
  ~BenchEvent() { (void)SPFFT_BENCH_GPU_PREFIX(EventDestroy)(event_); }
  void record() { check(SPFFT_BENCH_GPU_PREFIX(EventRecord)(event_, nullptr)); }
  double elapsed_since(const BenchEvent& start) {
    record();
    check(SPFFT_BENCH_GPU_PREFIX(EventSynchronize)(event_));
    float ms = 0;
    check(SPFFT_BENCH_GPU_PREFIX(EventElapsedTime)(&ms, start.event_, event_));
    return ms;
  }

private:
  static void check(SPFFT_BENCH_GPU_PREFIX(Error_t) status) {
    if (status != SPFFT_BENCH_GPU_PREFIX(Success))
      throw std::runtime_error(SPFFT_BENCH_GPU_PREFIX(GetErrorString)(status));
  }
  SPFFT_BENCH_GPU_PREFIX(Event_t) event_ {};
};

template <typename T>
class BenchDeviceBuffer {
public:
  BenchDeviceBuffer() noexcept = default;
  explicit BenchDeviceBuffer(std::size_t count) : count_(count) {
    if (count_ > 0) {
      auto st =
          SPFFT_BENCH_GPU_PREFIX(Malloc)(reinterpret_cast<void**>(&data_), count_ * sizeof(T));
      if (st != SPFFT_BENCH_GPU_PREFIX(Success)) {
        throw std::runtime_error(std::string("GPU Malloc failed: ") +
                                 SPFFT_BENCH_GPU_PREFIX(GetErrorString)(st));
      }
    }
  }
  ~BenchDeviceBuffer() {
    if (data_) {
      (void)SPFFT_BENCH_GPU_PREFIX(Free)(data_);
    }
  }
  BenchDeviceBuffer(const BenchDeviceBuffer&) = delete;
  BenchDeviceBuffer& operator=(const BenchDeviceBuffer&) = delete;

  void upload(const T* src) {
    if (count_ > 0) {
      auto st = SPFFT_BENCH_GPU_PREFIX(Memcpy)(data_, src, count_ * sizeof(T),
                                               SPFFT_BENCH_GPU_PREFIX(MemcpyHostToDevice));
      if (st != SPFFT_BENCH_GPU_PREFIX(Success)) {
        throw std::runtime_error("GPU Memcpy H2D failed");
      }
    }
  }

  void download(T* dst) const {
    if (count_ > 0) {
      auto st = SPFFT_BENCH_GPU_PREFIX(Memcpy)(dst, data_, count_ * sizeof(T),
                                               SPFFT_BENCH_GPU_PREFIX(MemcpyDeviceToHost));
      if (st != SPFFT_BENCH_GPU_PREFIX(Success)) {
        throw std::runtime_error("GPU Memcpy D2H failed");
      }
    }
  }

  [[nodiscard]] T* data() noexcept { return data_; }
  [[nodiscard]] const T* data() const noexcept { return data_; }

private:
  T* data_ = nullptr;
  std::size_t count_ = 0;
};
#endif

inline BenchResult make_result(const BenchConfig& cfg, const Problem& p,
                               std::string_view lib_name) {
  BenchResult res;
  res.library = std::string(lib_name);
  res.case_name =
      cfg.problem.case_name.empty() ? pattern_name(cfg.problem.pattern) : cfg.problem.case_name;
  res.dim_x = p.dim_x;
  res.dim_y = p.dim_y;
  res.dim_z = p.dim_z;
  res.num_global_values = p.num_global_values;
  const double domain_size = static_cast<double>(p.dim_x_freq) * static_cast<double>(p.dim_y) *
                             static_cast<double>(p.dim_z);
  res.fill_pct = 100.0 * static_cast<double>(p.num_global_values) / domain_size;
  res.r2c = cfg.problem.r2c;
  res.precision = cfg.precision;
  res.num_ranks = p.num_ranks;
  res.num_threads = cfg.use_gpu ? 1 : cfg.num_threads;
  res.use_pool = cfg.use_pool;
  res.flush_cache = cfg.flush_cache;

  return res;
}

template <typename T, bool R2C, typename PlanFactory>
BenchResult execute_benchmark(const BenchConfig& cfg, const Problem& p, std::string_view lib_name,
                              PlanFactory&& make_plan) {
  using Clock = std::chrono::steady_clock;
  using Complex = std::complex<T>;
  using Space = std::conditional_t<R2C, T, Complex>;

  auto res = make_result(cfg, p, lib_name);
  const std::size_t num_freq = static_cast<std::size_t>(p.num_values());
  const std::size_t num_space = static_cast<std::size_t>(p.num_local_xy_planes) *
                                static_cast<std::size_t>(p.dim_y) *
                                static_cast<std::size_t>(p.dim_x);

  AlignedBuffer<Complex> freq_in(num_freq);
  AlignedBuffer<Complex> freq_out(num_freq);
  AlignedBuffer<Space> space_in(num_space);
  AlignedBuffer<Space> space_out(num_space);

  for (std::size_t i = 0; i < num_freq; ++i) {
    freq_in[i] = Complex(static_cast<T>(p.values[i].real()), static_cast<T>(p.values[i].imag()));
  }

  // Deterministic space input for forward timing.
  const std::size_t plane = static_cast<std::size_t>(p.dim_x) * static_cast<std::size_t>(p.dim_y);
  for (int lz = 0; lz < p.num_local_xy_planes; ++lz) {
    const std::uint64_t gz = static_cast<std::uint64_t>(p.xy_plane_offset + lz);
    const std::uint64_t base = gz * plane;
    Space* dst = space_in.data() + static_cast<std::size_t>(lz) * plane;
    for (std::size_t i = 0; i < plane; ++i) {
      if constexpr (R2C) {
        dst[i] = static_cast<T>(det_unit_val(base + i));
      } else {
        dst[i] = Complex(static_cast<T>(det_unit_val(2 * (base + i))),
                         static_cast<T>(det_unit_val(2 * (base + i) + 1)));
      }
    }
  }

  mpi_barrier_if_needed(p.num_ranks);
  const auto t_setup_0 = Clock::now();
  auto plan = make_plan(p);
  const double setup_local_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - t_setup_0).count();
  res.setup_ms = mpi_max_double(setup_local_ms, p.num_ranks);

#ifdef SPFFT_BENCH_GPU
  if (cfg.use_gpu) {
    BenchDeviceBuffer<Complex> d_freq_in(num_freq);
    BenchDeviceBuffer<Complex> d_freq_out(num_freq);
    BenchDeviceBuffer<Space> d_space_in(num_space);
    BenchDeviceBuffer<Space> d_space_out(num_space);
    d_freq_in.upload(freq_in.data());
    d_space_in.upload(space_in.data());

    plan.backward(d_freq_in.data(), d_space_out.data());
    d_space_out.download(space_out.data());
    if constexpr (R2C) {
      res.bwd_cs = space_checksum_r2c(space_out.data(), p);
    } else {
      res.bwd_cs = space_checksum_c2c(space_out.data(), p);
    }
    plan.forward(d_space_out.data(), d_freq_out.data());
    d_freq_out.download(freq_out.data());
    res.roundtrip_err = roundtrip_rel_l2(freq_out.data(), freq_in.data(), p);

    plan.forward(d_space_in.data(), d_freq_out.data());
    d_freq_out.download(freq_out.data());
    res.fwd_cs = freq_checksum(freq_out.data(), p);

    std::optional<BenchEvent> start, stop;
    if (cfg.gpu_events) {
      if (!std::isfinite(res.roundtrip_err) || res.roundtrip_err > (sizeof(T) == 4 ? 1e-4 : 1e-10))
        throw std::runtime_error("GPU tuning roundtrip failed");
      start.emplace();
      stop.emplace();
    }
    auto measure = [&](auto run) {
      if (start) {
        start->record();
        run();
        return stop->elapsed_since(*start);
      }
      const auto t0 = Clock::now();
      run();
      return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };
    if (cfg.direction == Direction::Both || cfg.direction == Direction::Backward) {
      for (int w = 0; w < cfg.warmup; ++w) {
        plan.backward(d_freq_in.data(), d_space_out.data());
      }
      std::vector<double> samples;
      samples.reserve(static_cast<std::size_t>(cfg.iters));
      for (int it = 0; it < cfg.iters; ++it) {
        mpi_barrier_if_needed(p.num_ranks);
        const double elapsed_ms =
            measure([&] { plan.backward(d_freq_in.data(), d_space_out.data()); });
        samples.push_back(mpi_max_double(elapsed_ms, p.num_ranks));
      }
      res.bwd_median_ms = median_ms(samples);
      res.bwd_min_ms = *std::min_element(samples.begin(), samples.end());
    }

    if (cfg.direction == Direction::Both || cfg.direction == Direction::Forward) {
      for (int w = 0; w < cfg.warmup; ++w) {
        plan.forward(d_space_in.data(), d_freq_out.data());
      }
      std::vector<double> samples;
      samples.reserve(static_cast<std::size_t>(cfg.iters));
      for (int it = 0; it < cfg.iters; ++it) {
        mpi_barrier_if_needed(p.num_ranks);
        const double elapsed_ms =
            measure([&] { plan.forward(d_space_in.data(), d_freq_out.data()); });
        samples.push_back(mpi_max_double(elapsed_ms, p.num_ranks));
      }
      res.fwd_median_ms = median_ms(samples);
      res.fwd_min_ms = *std::min_element(samples.begin(), samples.end());
    }
    return res;
  }
#else
  if (cfg.use_gpu) {
    throw std::runtime_error("GPU benchmark requires a GPU-enabled build");
  }
#endif

  // Correctness & roundtrip check: backward(freq_in -> space_out), then forward(space_out ->
  // freq_out).
  plan.backward(freq_in.data(), space_out.data());
  if constexpr (R2C) {
    res.bwd_cs = space_checksum_r2c(space_out.data(), p);
  } else {
    res.bwd_cs = space_checksum_c2c(space_out.data(), p);
  }
  plan.forward(space_out.data(), freq_out.data());
  res.roundtrip_err = roundtrip_rel_l2(freq_out.data(), freq_in.data(), p);

  // Check forward on deterministic dense input.
  plan.forward(space_in.data(), freq_out.data());
  res.fwd_cs = freq_checksum(freq_out.data(), p);

  CacheFlusher flusher(cfg.flush_cache);

  if (cfg.direction == Direction::Both || cfg.direction == Direction::Backward) {
    for (int w = 0; w < cfg.warmup; ++w) {
      plan.backward(freq_in.data(), space_out.data());
    }
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(cfg.iters));
    for (int it = 0; it < cfg.iters; ++it) {
      flusher.flush();
      mpi_barrier_if_needed(p.num_ranks);
      const auto t0 = Clock::now();
      plan.backward(freq_in.data(), space_out.data());
      const double elapsed_ms =
          std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      samples.push_back(mpi_max_double(elapsed_ms, p.num_ranks));
    }
    res.bwd_median_ms = median_ms(samples);
    res.bwd_min_ms = *std::min_element(samples.begin(), samples.end());
  }

  if (cfg.direction == Direction::Both || cfg.direction == Direction::Forward) {
    for (int w = 0; w < cfg.warmup; ++w) {
      plan.forward(space_in.data(), freq_out.data());
    }
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(cfg.iters));
    for (int it = 0; it < cfg.iters; ++it) {
      flusher.flush();
      mpi_barrier_if_needed(p.num_ranks);
      const auto t0 = Clock::now();
      plan.forward(space_in.data(), freq_out.data());
      const double elapsed_ms =
          std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      samples.push_back(mpi_max_double(elapsed_ms, p.num_ranks));
    }
    res.fwd_median_ms = median_ms(samples);
    res.fwd_min_ms = *std::min_element(samples.begin(), samples.end());
  }

  return res;
}

inline void print_result(const BenchResult& r, bool json_output, int rank) {
  if (rank != 0) {
    return;
  }
  if (json_output) {
    std::cout << std::setprecision(15) << "{"
              << "\"library\":\"" << r.library << "\","
              << "\"case\":\"" << r.case_name << "\","
              << "\"grid\":\"" << r.dim_x << "x" << r.dim_y << "x" << r.dim_z << "\","
              << "\"values\":" << r.num_global_values << ","
              << "\"fill_pct\":" << std::setprecision(4) << r.fill_pct << ","
              << "\"type\":\"" << (r.r2c ? "r2c" : "c2c") << "\","
              << "\"precision\":\"" << (r.precision == Precision::Double ? "double" : "float")
              << "\","
              << "\"ranks\":" << r.num_ranks << ","
              << "\"threads\":" << r.num_threads << ","
              << "\"pool\":" << (r.use_pool ? "true" : "false") << ","
              << "\"flush\":" << (r.flush_cache ? "true" : "false") << "," << std::setprecision(6);
    if (r.product_iters) {
      std::cout << "\"iterations\":" << r.product_iters
                << ",\"separate_median_ms\":" << r.separate_ms
                << ",\"combined_median_ms\":" << r.combined_ms
                << ",\"speedup\":" << r.separate_ms / r.combined_ms
                << ",\"product_rel_l2\":" << r.product_error << "}\n";
      return;
    }
    std::cout << "\"setup_ms\":" << r.setup_ms << ","
              << "\"bwd_median_ms\":" << r.bwd_median_ms << ","
              << "\"bwd_min_ms\":" << r.bwd_min_ms << ","
              << "\"fwd_median_ms\":" << r.fwd_median_ms << ","
              << "\"fwd_min_ms\":" << r.fwd_min_ms << "," << std::setprecision(15)
              << "\"roundtrip_err\":" << r.roundtrip_err << ","
              << "\"bwd_norm\":" << r.bwd_cs.l2_norm << ","
              << "\"bwd_wre\":" << r.bwd_cs.weighted_re << ","
              << "\"bwd_wim\":" << r.bwd_cs.weighted_im << ","
              << "\"fwd_norm\":" << r.fwd_cs.l2_norm << ","
              << "\"fwd_wre\":" << r.fwd_cs.weighted_re << ","
              << "\"fwd_wim\":" << r.fwd_cs.weighted_im << "}\n";
    return;
  }

  std::cout << std::fixed << std::setprecision(3);
  std::cout << "[" << r.library << "] " << r.case_name << " (" << r.dim_x << "x" << r.dim_y << "x"
            << r.dim_z << ", " << std::setprecision(2) << r.fill_pct << "% fill, "
            << (r.r2c ? "R2C" : "C2C") << ", "
            << (r.precision == Precision::Double ? "double" : "float") << ", ranks=" << r.num_ranks
            << ", threads=" << r.num_threads << (r.use_pool ? ", pool" : "") << ")\n";
  if (r.product_iters) {
    std::cout << std::setprecision(5) << "  median over " << r.product_iters
              << " pairs | separate: " << r.separate_ms << " ms | combined: " << r.combined_ms
              << " ms | speedup: " << std::setprecision(3) << r.separate_ms / r.combined_ms
              << "x | relative L2: " << std::scientific << r.product_error << "\n";
    return;
  }
  std::cout << std::setprecision(3) << "  setup: " << r.setup_ms
            << " ms | bwd median: " << r.bwd_median_ms << " ms (min " << r.bwd_min_ms
            << " ms) | fwd median: " << r.fwd_median_ms << " ms (min " << r.fwd_min_ms << " ms)\n";
  std::cout << std::scientific << std::setprecision(3) << "  roundtrip rel L2: " << r.roundtrip_err
            << " | bwd norm: " << std::setprecision(10) << r.bwd_cs.l2_norm
            << " | fwd norm: " << r.fwd_cs.l2_norm << "\n";
}

}  // namespace spfft_bench
