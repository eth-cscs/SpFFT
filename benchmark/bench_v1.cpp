// SPDX-License-Identifier: BSD-3-Clause

#include "harness.hpp"

#include <spfft/spfft.hpp>

#include <complex>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {

#ifdef SPFFT_BENCH_MPI
SpfftExchangeType parse_exchange(const std::string& name) {
  if (name == "default") {
    return SPFFT_EXCH_DEFAULT;
  }
  if (name == "buffered") {
    return SPFFT_EXCH_BUFFERED;
  }
  if (name == "compact") {
    return SPFFT_EXCH_COMPACT_BUFFERED;
  }
  if (name == "unbuffered") {
    return SPFFT_EXCH_UNBUFFERED;
  }
  throw std::runtime_error("Unknown SpFFT v1 exchange type: " + name);
}
#endif

template <typename T, bool R2C>
class V1PlanRunner {
public:
  using Complex = std::complex<T>;
  using Space = std::conditional_t<R2C, T, Complex>;
  using TransformT =
      std::conditional_t<std::is_same_v<T, double>, spfft::Transform, spfft::TransformFloat>;

  V1PlanRunner(const spfft_bench::Problem& p, const spfft_bench::BenchConfig& cfg)
      : transform_(create_transform(p, cfg)) {}

  void backward(const Complex* in, Space* out) {
    transform_.backward(reinterpret_cast<const T*>(in), reinterpret_cast<T*>(out));
  }

  void forward(const Space* in, Complex* out) {
    transform_.forward(reinterpret_cast<const T*>(in), reinterpret_cast<T*>(out),
                       SPFFT_FULL_SCALING);
  }

private:
  static TransformT create_transform(const spfft_bench::Problem& p,
                                     const spfft_bench::BenchConfig& cfg) {
    const SpfftTransformType trans_type = R2C ? SPFFT_TRANS_R2C : SPFFT_TRANS_C2C;
    const SpfftProcessingUnitType pu = cfg.use_gpu ? SPFFT_PU_GPU : SPFFT_PU_HOST;
    if (p.distributed()) {
#ifdef SPFFT_BENCH_MPI
      return TransformT(cfg.num_threads, MPI_COMM_WORLD, parse_exchange(cfg.exchange), pu,
                        trans_type, p.dim_x, p.dim_y, p.dim_z, p.num_local_xy_planes,
                        p.num_values(), SPFFT_INDEX_TRIPLETS, p.triplets.data());
#else
      throw std::runtime_error("Distributed benchmark requires MPI build");
#endif
    }
    return TransformT(cfg.num_threads, pu, trans_type, p.dim_x, p.dim_y, p.dim_z, p.num_values(),
                      SPFFT_INDEX_TRIPLETS, p.triplets.data());
  }

  TransformT transform_;
};

template <typename T, bool R2C>
spfft_bench::BenchResult run_typed(const spfft_bench::BenchConfig& cfg,
                                   const spfft_bench::Problem& p) {
  const std::string lib_name = cfg.use_gpu ? "spfft_v1_gpu" : "spfft_v1";
  return spfft_bench::execute_benchmark<T, R2C>(
      cfg, p, lib_name,
      [&](const spfft_bench::Problem& prob) { return V1PlanRunner<T, R2C>(prob, cfg); });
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
