// SPDX-License-Identifier: BSD-3-Clause

#include "problem.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numbers>
#include <numeric>
#include <random>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace spfft_bench {

namespace {

[[nodiscard]] int to_storage_index(int dim, int index) noexcept {
  return index < 0 ? dim + index : index;
}

[[nodiscard]] int to_centered_index(int dim, int i) noexcept { return i > dim / 2 ? i - dim : i; }

// Smallest n' >= n with no prime factors other than 2, 3, 5 (SIRIUS fft::Grid::find_grid_size).
[[nodiscard]] int sirius_grid_size(int n) noexcept {
  for (;; ++n) {
    int m = n;
    for (int k = 2; k <= 5; ++k) {
      while (m % k == 0) {
        m /= k;
      }
    }
    if (m == 1) {
      return n;
    }
  }
}

[[nodiscard]] int sirius_dim(double gmax, double a) noexcept {
  return sirius_grid_size(static_cast<int>(gmax * a / std::numbers::pi) + 3);
}

[[nodiscard]] bool is_sirius(Pattern p) noexcept {
  return p == Pattern::SiriusWf || p == Pattern::SiriusRho;
}

// Enforce Hermitian consistency on x = 0 and (for even dim_x) x = dim_x / 2 planes for R2C.
void make_hermitian_consistent(Problem& p) {
  auto key = [&](int xs, int ys, int zs) {
    return (static_cast<long long>(xs) * p.dim_y + ys) * p.dim_z + zs;
  };
  auto mirror = [](int dim, int s) { return s == 0 ? 0 : dim - s; };

  std::unordered_map<long long, int> index;
  std::vector<int> candidates;
  const int n = p.num_values();
  for (int i = 0; i < n; ++i) {
    const int xs = to_storage_index(p.dim_x, p.triplets[3 * i]);
    if (xs != 0 && 2 * xs != p.dim_x) {
      continue;
    }
    const int ys = to_storage_index(p.dim_y, p.triplets[3 * i + 1]);
    const int zs = to_storage_index(p.dim_z, p.triplets[3 * i + 2]);
    index[key(xs, ys, zs)] = i;
    candidates.push_back(i);
  }
  for (int i : candidates) {
    const int xs = to_storage_index(p.dim_x, p.triplets[3 * i]);
    const int ys = to_storage_index(p.dim_y, p.triplets[3 * i + 1]);
    const int zs = to_storage_index(p.dim_z, p.triplets[3 * i + 2]);
    const auto it = index.find(key(mirror(p.dim_x, xs), mirror(p.dim_y, ys), mirror(p.dim_z, zs)));
    if (it == index.end()) {
      continue;
    }
    if (it->second == i) {
      p.values[i].imag(0.0);
    } else if (it->second > i) {
      p.values[it->second] = std::conj(p.values[i]);
    }
  }
}

void sirius_order(Problem& p) {
  const int n = static_cast<int>(p.triplets.size() / 3);
  std::map<std::pair<int, int>, int> stick_length;
  for (int i = 0; i < n; ++i) {
    ++stick_length[{p.triplets[3 * i], p.triplets[3 * i + 1]}];
  }
  std::vector<int> perm(n);
  std::iota(perm.begin(), perm.end(), 0);
  std::vector<std::tuple<bool, int, int, int, int>> keys(n);
  for (int i = 0; i < n; ++i) {
    const int x = p.triplets[3 * i];
    const int y = p.triplets[3 * i + 1];
    const bool origin = (x == 0 && y == 0);
    keys[i] = std::make_tuple(!origin, -stick_length[{x, y}], x, y,
                              to_storage_index(p.dim_z, p.triplets[3 * i + 2]));
  }
  std::sort(perm.begin(), perm.end(), [&](int a, int b) { return keys[a] < keys[b]; });
  std::vector<int> sorted(p.triplets.size());
  for (int i = 0; i < n; ++i) {
    for (int k = 0; k < 3; ++k) {
      sorted[3 * i + k] = p.triplets[3 * perm[i] + k];
    }
  }
  p.triplets = std::move(sorted);
}

[[nodiscard]] int count_unique_sticks(const Problem& p) {
  std::vector<long long> xy;
  const int n = p.num_values();
  xy.reserve(n);
  for (int i = 0; i < n; ++i) {
    const int xs = to_storage_index(p.dim_x, p.triplets[3 * i]);
    const int ys = to_storage_index(p.dim_y, p.triplets[3 * i + 1]);
    xy.push_back(static_cast<long long>(xs) * p.dim_y + ys);
  }
  std::sort(xy.begin(), xy.end());
  xy.erase(std::unique(xy.begin(), xy.end()), xy.end());
  return static_cast<int>(xy.size());
}

}  // namespace

std::string pattern_name(Pattern p) {
  switch (p) {
    case Pattern::Sphere:
      return "sphere";
    case Pattern::Cylinder:
      return "cylinder";
    case Pattern::Full:
      return "full";
    case Pattern::SiriusWf:
      return "sirius-wf";
    case Pattern::SiriusRho:
      return "sirius-rho";
  }
  return "?";
}

std::string order_name(Order o) {
  switch (o) {
    case Order::Auto:
      return "auto";
    case Order::Grid:
      return "grid";
    case Order::Sirius:
      return "sirius";
    case Order::Shuffled:
      return "shuffled";
  }
  return "?";
}

void apply_named_case(ProblemConfig& cfg, std::string_view name) {
  cfg.case_name = std::string(name);
  cfg.k = {0.0, 0.0, 0.0};
  if (name == "Si64-wf") {
    cfg.pattern = Pattern::SiriusWf;
    cfg.cell = {20.52, 20.52, 20.52};
    cfg.cutoff = 6.32;
  } else if (name == "Si216-wf") {
    cfg.pattern = Pattern::SiriusWf;
    cfg.cell = {30.78, 30.78, 30.78};
    cfg.cutoff = 6.32;
  } else if (name == "Si512-wf") {
    cfg.pattern = Pattern::SiriusWf;
    cfg.cell = {41.04, 41.04, 41.04};
    cfg.cutoff = 6.32;
  } else if (name == "Si512-wf-k") {
    cfg.pattern = Pattern::SiriusWf;
    cfg.cell = {41.04, 41.04, 41.04};
    cfg.cutoff = 6.32;
    cfg.k = {0.25, 0.25, 0.25};
  } else if (name == "Si1728-wf") {
    cfg.pattern = Pattern::SiriusWf;
    cfg.cell = {61.56, 61.56, 61.56};
    cfg.cutoff = 6.32;
  } else if (name == "Si4096-wf") {
    cfg.pattern = Pattern::SiriusWf;
    cfg.cell = {82.08, 82.08, 82.08};
    cfg.cutoff = 6.32;
  } else if (name == "Si216-wf-80Ry") {
    cfg.pattern = Pattern::SiriusWf;
    cfg.cell = {30.78, 30.78, 30.78};
    cfg.cutoff = 8.94;
  } else if (name == "slab-wf") {
    cfg.pattern = Pattern::SiriusWf;
    cfg.cell = {30.78, 30.78, 92.0};
    cfg.cutoff = 6.32;
  } else if (name == "Si216-rho") {
    cfg.pattern = Pattern::SiriusRho;
    cfg.cell = {30.78, 30.78, 30.78};
    cfg.cutoff = 20.0;
  } else if (name == "Si512-rho") {
    cfg.pattern = Pattern::SiriusRho;
    cfg.cell = {41.04, 41.04, 41.04};
    cfg.cutoff = 20.0;
  } else if (name == "Si1728-rho") {
    cfg.pattern = Pattern::SiriusRho;
    cfg.cell = {61.56, 61.56, 61.56};
    cfg.cutoff = 20.0;
  } else if (name == "Si4096-rho") {
    cfg.pattern = Pattern::SiriusRho;
    cfg.cell = {82.08, 82.08, 82.08};
    cfg.cutoff = 20.0;
  } else {
    throw std::runtime_error("Unknown named case: " + std::string(name));
  }
}

Problem make_problem(const ProblemConfig& cfg) {
  Problem p;
  p.config = cfg;
  p.dim_x = cfg.dim_x;
  p.dim_y = cfg.dim_y;
  p.dim_z = cfg.dim_z;

  if (cfg.r2c && (cfg.k[0] != 0.0 || cfg.k[1] != 0.0 || cfg.k[2] != 0.0)) {
    throw std::runtime_error("r2c requires k = 0");
  }
  if (p.config.order == Order::Auto) {
    p.config.order = is_sirius(cfg.pattern) ? Order::Sirius : Order::Grid;
  }

  std::array<double, 3> k = {0.0, 0.0, 0.0};
  if (is_sirius(cfg.pattern)) {
    double gmax = 0.0;
    if (cfg.pattern == Pattern::SiriusWf) {
      gmax = 2.0 * cfg.cutoff;
      k = cfg.k;
    } else {
      gmax = cfg.cutoff;
      if (cfg.k[0] != 0.0 || cfg.k[1] != 0.0 || cfg.k[2] != 0.0) {
        throw std::runtime_error("sirius-rho has no k-point");
      }
    }
    for (int d = 0; d < 3; ++d) {
      if (!(cfg.cell[d] > 0.0)) {
        throw std::runtime_error("cell edges must be positive");
      }
    }
    if (!(cfg.cutoff > 0.0)) {
      throw std::runtime_error("cutoff must be positive");
    }
    p.dim_x = p.config.dim_x = sirius_dim(gmax, cfg.cell[0]);
    p.dim_y = p.config.dim_y = sirius_dim(gmax, cfg.cell[1]);
    p.dim_z = p.config.dim_z = sirius_dim(gmax, cfg.cell[2]);
  }

  p.dim_x_freq = cfg.r2c ? (p.dim_x / 2 + 1) : p.dim_x;

  constexpr double kTwoPi = 2.0 * std::numbers::pi;
  for (int xs = 0; xs < p.dim_x_freq; ++xs) {
    const int x = to_centered_index(p.dim_x, xs);
    for (int ys = 0; ys < p.dim_y; ++ys) {
      const int y = to_centered_index(p.dim_y, ys);
      if (cfg.pattern == Pattern::Cylinder && xs >= cfg.sparsity * p.dim_x_freq) {
        continue;
      }
      if (cfg.r2c && x == 0 && y < 0) {
        continue;
      }
      for (int zs = 0; zs < p.dim_z; ++zs) {
        const int z = to_centered_index(p.dim_z, zs);
        if (cfg.r2c && x == 0 && y == 0 && z < 0) {
          continue;
        }
        if (cfg.pattern == Pattern::Sphere) {
          const double rx = 2.0 * x / p.dim_x;
          const double ry = 2.0 * y / p.dim_y;
          const double rz = 2.0 * z / p.dim_z;
          if (rx * rx + ry * ry + rz * rz > cfg.radius * cfg.radius) {
            continue;
          }
        } else if (is_sirius(cfg.pattern)) {
          const double gx = (x + k[0]) * kTwoPi / cfg.cell[0];
          const double gy = (y + k[1]) * kTwoPi / cfg.cell[1];
          const double gz = (z + k[2]) * kTwoPi / cfg.cell[2];
          if (std::sqrt(gx * gx + gy * gy + gz * gz) > cfg.cutoff) {
            continue;
          }
        }
        p.triplets.push_back(x);
        p.triplets.push_back(y);
        p.triplets.push_back(z);
      }
    }
  }
  if (p.triplets.empty()) {
    throw std::runtime_error("index pattern selects no values");
  }

  const int n = static_cast<int>(p.triplets.size() / 3);
  std::mt19937 rng(cfg.seed);

  if (p.config.order == Order::Sirius) {
    sirius_order(p);
  } else if (p.config.order == Order::Shuffled) {
    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int> shuffled(p.triplets.size());
    for (int i = 0; i < n; ++i) {
      for (int d = 0; d < 3; ++d) {
        shuffled[3 * i + d] = p.triplets[3 * perm[i] + d];
      }
    }
    p.triplets = std::move(shuffled);
  }

  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  p.values.resize(n);
  for (auto& v : p.values) {
    // Same single-precision random numbers in both float and double benchmarks (as in spfft_test).
    v = {static_cast<double>(dist(rng)), static_cast<double>(dist(rng))};
  }
  if (cfg.r2c) {
    make_hermitian_consistent(p);
  }

  p.num_sticks = count_unique_sticks(p);
  p.num_local_xy_planes = p.dim_z;
  p.xy_plane_offset = 0;
  p.num_global_values = n;
  return p;
}

Problem distribute(const Problem& g, int rank, int num_ranks) {
  if (num_ranks <= 1) {
    return g;
  }
  Problem p;
  p.config = g.config;
  p.dim_x = g.dim_x;
  p.dim_y = g.dim_y;
  p.dim_z = g.dim_z;
  p.dim_x_freq = g.dim_x_freq;
  p.rank = rank;
  p.num_ranks = num_ranks;
  p.num_global_values = g.num_values();

  const int base = g.dim_z / num_ranks;
  const int extra = g.dim_z % num_ranks;
  p.num_local_xy_planes = base + (rank < extra ? 1 : 0);
  p.xy_plane_offset = rank * base + std::min(rank, extra);

  // Map each unique (xs, ys) stick to a compact stick id in sorted order.
  std::map<long long, int> xy_to_stick;
  const int n = g.num_values();
  std::vector<int> value_stick(n);
  for (int i = 0; i < n; ++i) {
    const int xs = to_storage_index(g.dim_x, g.triplets[3 * i]);
    const int ys = to_storage_index(g.dim_y, g.triplets[3 * i + 1]);
    xy_to_stick[static_cast<long long>(xs) * g.dim_y + ys] = 0;
  }
  int num_sticks = 0;
  for (auto& kv : xy_to_stick) {
    kv.second = num_sticks++;
  }
  std::vector<int> length(num_sticks, 0);
  for (int i = 0; i < n; ++i) {
    const int xs = to_storage_index(g.dim_x, g.triplets[3 * i]);
    const int ys = to_storage_index(g.dim_y, g.triplets[3 * i + 1]);
    const int s = xy_to_stick[static_cast<long long>(xs) * g.dim_y + ys];
    value_stick[i] = s;
    ++length[s];
  }

  // Longest sticks first to least-loaded rank (SIRIUS Gvec::distribute_z_columns).
  std::vector<int> order(num_sticks);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return length[a] > length[b]; });
  std::vector<long long> load(num_ranks, 0);
  std::vector<int> owner(num_sticks);
  for (int s : order) {
    const int r = static_cast<int>(std::min_element(load.begin(), load.end()) - load.begin());
    owner[s] = r;
    load[r] += length[s];
  }

  for (int i = 0; i < n; ++i) {
    if (owner[value_stick[i]] != rank) {
      continue;
    }
    p.triplets.push_back(g.triplets[3 * i]);
    p.triplets.push_back(g.triplets[3 * i + 1]);
    p.triplets.push_back(g.triplets[3 * i + 2]);
    p.values.push_back(g.values[i]);
  }
  p.num_sticks = count_unique_sticks(p);
  return p;
}

}  // namespace spfft_bench
