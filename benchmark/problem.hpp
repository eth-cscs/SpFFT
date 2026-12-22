// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <complex>
#include <string>
#include <string_view>
#include <vector>

namespace spfft_bench {

// Index pattern of the sparse frequency-domain input (matching ../spfft_test).
enum class Pattern {
  Sphere,     // all (x, y, z) within sphere of radius `radius * dim / 2`
  Cylinder,   // full z-sticks for x < sparsity * dimXFreq
  Full,       // dense grid
  SiriusWf,   // SIRIUS wave functions |G+k| <= cutoff on coarse grid sized for 2 * cutoff
  SiriusRho,  // SIRIUS density / potential |G| <= cutoff on fine grid sized for cutoff
};

// Order of the input frequency values.
enum class Order {
  Auto,      // Sirius for SIRIUS patterns, Grid otherwise
  Grid,      // storage order: x outer, then y, z inner
  Sirius,    // SIRIUS z-columns: (0, 0) first, then sticks by decreasing length
  Shuffled,  // random permutation
};

struct ProblemConfig {
  int dim_x = 128;
  int dim_y = 128;
  int dim_z = 128;
  Pattern pattern = Pattern::Sphere;
  double radius = 0.5;
  double sparsity = 0.5;
  Order order = Order::Auto;
  std::array<double, 3> cell = {30.78, 30.78, 30.78};
  double cutoff = 6.32;
  std::array<double, 3> k = {0.0, 0.0, 0.0};
  unsigned seed = 42;
  bool r2c = false;
  std::string case_name;

  bool operator==(const ProblemConfig&) const = default;
};

struct Problem {
  ProblemConfig config;
  int dim_x = 0;
  int dim_y = 0;
  int dim_z = 0;
  int dim_x_freq = 0;

  // Centered (x, y, z) frequency index triplets and complex values.
  std::vector<int> triplets;
  std::vector<std::complex<double>> values;

  int num_sticks = 0;

  // MPI distribution fields (single rank holds the entire problem).
  int rank = 0;
  int num_ranks = 1;
  int num_local_xy_planes = 0;
  int xy_plane_offset = 0;
  long long num_global_values = 0;

  [[nodiscard]] int num_values() const noexcept { return static_cast<int>(values.size()); }
  [[nodiscard]] bool distributed() const noexcept { return num_ranks > 1; }
};

// Apply a named preset from ../spfft_test/tools/bench_sirius.sh (throws on unknown name).
void apply_named_case(ProblemConfig& cfg, std::string_view name);

// Generate the global problem.
[[nodiscard]] Problem make_problem(const ProblemConfig& cfg);

// Distribute a global problem across MPI ranks (SIRIUS z-column load balancing + z-slab planes).
[[nodiscard]] Problem distribute(const Problem& global_problem, int rank, int num_ranks);

[[nodiscard]] std::string pattern_name(Pattern p);
[[nodiscard]] std::string order_name(Order o);

}  // namespace spfft_bench
