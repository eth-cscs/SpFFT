// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/spfft.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace test_util {

inline constexpr int kForward = -1;
inline constexpr int kBackward = 1;

inline spfft::IntType to_storage(spfft::IntType dim, spfft::IntType idx) noexcept {
  return idx < 0 ? (dim + idx) : idx;
}

inline spfft::IntType to_centered(spfft::IntType dim, spfft::IntType idx) noexcept {
  return idx > dim / 2 ? (idx - dim) : idx;
}

namespace ref_fft_detail {

// Iterative bit-reversal radix-2 Cooley-Tukey FFT in double precision (m must be a power of two).
inline void radix2_fft_inplace(std::complex<double>* a, std::size_t m, int sign) {
  for (std::size_t i = 1, j = 0; i < m; ++i) {
    std::size_t bit = m >> 1;
    for (; j & bit; bit >>= 1) {
      j ^= bit;
    }
    j ^= bit;
    if (i < j) {
      std::swap(a[i], a[j]);
    }
  }
  for (std::size_t len = 2; len <= m; len <<= 1) {
    const std::size_t half = len >> 1;
    const double base_ang =
        static_cast<double>(sign) * 2.0 * std::numbers::pi / static_cast<double>(len);
    for (std::size_t k = 0; k < half; ++k) {
      const double ang = base_ang * static_cast<double>(k);
      const std::complex<double> w(std::cos(ang), std::sin(ang));
      for (std::size_t i = k; i < m; i += len) {
        const std::complex<double> u = a[i];
        const std::complex<double> v = a[i + half] * w;
        a[i] = u + v;
        a[i + half] = u - v;
      }
    }
  }
}

// Self-contained double-precision 1D reference FFT for any length n >= 1:
// radix-2 Cooley-Tukey for powers of two, power-of-two Bluestein otherwise.
struct RefFft1D {
  std::size_t n = 0;
  std::size_t m = 0;
  int sign = kForward;
  bool is_pow2 = false;
  std::vector<std::complex<double>> chirp;
  std::vector<std::complex<double>> kernel_spec;
  std::vector<std::complex<double>> scratch;

  RefFft1D(int len, int s) : n(static_cast<std::size_t>(len)), sign(s) {
    if (n <= 1) return;
    is_pow2 = (n & (n - 1)) == 0;
    if (is_pow2) return;
    m = 1;
    while (m < 2 * n - 1) {
      m <<= 1;
    }
    chirp.resize(n);
    kernel_spec.assign(m, std::complex<double>{0.0, 0.0});
    scratch.resize(m);
    const std::uint64_t two_n = 2ULL * static_cast<std::uint64_t>(n);
    for (std::size_t j = 0; j < n; ++j) {
      const std::uint64_t j2 =
          (static_cast<std::uint64_t>(j) * static_cast<std::uint64_t>(j)) % two_n;
      const double ang = static_cast<double>(sign) * std::numbers::pi * static_cast<double>(j2) /
                         static_cast<double>(n);
      const std::complex<double> b(std::cos(ang), std::sin(ang));
      chirp[j] = b;
      const std::complex<double> hb = std::conj(b);
      kernel_spec[j] = hb;
      if (j > 0) {
        kernel_spec[m - j] = hb;
      }
    }
    radix2_fft_inplace(kernel_spec.data(), m, kForward);
    const double inv_m = 1.0 / static_cast<double>(m);
    for (auto& v : kernel_spec) {
      v *= inv_m;
    }
  }

  void execute(std::complex<double>* data) {
    if (n <= 1) return;
    if (is_pow2) {
      radix2_fft_inplace(data, n, sign);
      return;
    }
    for (std::size_t j = 0; j < n; ++j) {
      scratch[j] = data[j] * chirp[j];
    }
    std::fill(scratch.begin() + static_cast<std::ptrdiff_t>(n), scratch.end(),
              std::complex<double>{0.0, 0.0});
    radix2_fft_inplace(scratch.data(), m, kForward);
    for (std::size_t q = 0; q < m; ++q) {
      scratch[q] *= kernel_spec[q];
    }
    radix2_fft_inplace(scratch.data(), m, kBackward);
    for (std::size_t k = 0; k < n; ++k) {
      data[k] = scratch[k] * chirp[k];
    }
  }
};

}  // namespace ref_fft_detail

// Compute dense double-precision 3D C2C FFT (row-major [z][y][x]).
inline std::vector<std::complex<double>> dense_fft_3d(int dim_x, int dim_y, int dim_z,
                                                      const std::vector<std::complex<double>>& in,
                                                      int sign) {
  std::vector<std::complex<double>> out = in;
  if (out.empty()) {
    return out;
  }
  const std::size_t nx = static_cast<std::size_t>(dim_x);
  const std::size_t ny = static_cast<std::size_t>(dim_y);
  const std::size_t nz = static_cast<std::size_t>(dim_z);
  const std::size_t plane = nx * ny;

  // X transforms (contiguous rows).
  if (nx > 1) {
    ref_fft_detail::RefFft1D fx(dim_x, sign);
    for (std::size_t zy = 0; zy < nz * ny; ++zy) {
      fx.execute(out.data() + zy * nx);
    }
  }

  // Y transforms (stride nx).
  if (ny > 1) {
    ref_fft_detail::RefFft1D fy(dim_y, sign);
    std::vector<std::complex<double>> line(ny);
    for (std::size_t z = 0; z < nz; ++z) {
      std::complex<double>* zp = out.data() + z * plane;
      for (std::size_t x = 0; x < nx; ++x) {
        for (std::size_t y = 0; y < ny; ++y) line[y] = zp[y * nx + x];
        fy.execute(line.data());
        for (std::size_t y = 0; y < ny; ++y) zp[y * nx + x] = line[y];
      }
    }
  }

  // Z transforms (stride nx * ny).
  if (nz > 1) {
    ref_fft_detail::RefFft1D fz(dim_z, sign);
    std::vector<std::complex<double>> line(nz);
    for (std::size_t xy = 0; xy < plane; ++xy) {
      for (std::size_t z = 0; z < nz; ++z) line[z] = out[z * plane + xy];
      fz.execute(line.data());
      for (std::size_t z = 0; z < nz; ++z) out[z * plane + xy] = line[z];
    }
  }

  return out;
}

inline double scaling_factor(int dim_x, int dim_y, int dim_z, spfft::ScalingType scaling) noexcept {
  return scaling == spfft::ScalingType::Full
             ? 1.0 / (static_cast<double>(dim_x) * static_cast<double>(dim_y) *
                      static_cast<double>(dim_z))
             : 1.0;
}

// Reference backward C2C for a single batch.
template <typename T>
inline std::vector<std::complex<double>> ref_backward_c2c(
    int dim_x, int dim_y, int dim_z, const std::vector<spfft::IntType>& indices,
    const std::complex<T>* sparse_in, spfft::ScalingType scaling = spfft::ScalingType::None) {
  const std::size_t grid_size = static_cast<std::size_t>(dim_x) * static_cast<std::size_t>(dim_y) *
                                static_cast<std::size_t>(dim_z);
  std::vector<std::complex<double>> freq(grid_size, {0.0, 0.0});
  const std::size_t num_elems = indices.size() / 3;
  for (std::size_t i = 0; i < num_elems; ++i) {
    const int sx = to_storage(dim_x, indices[3 * i]);
    const int sy = to_storage(dim_y, indices[3 * i + 1]);
    const int sz = to_storage(dim_z, indices[3 * i + 2]);
    const std::size_t off = (static_cast<std::size_t>(sz) * static_cast<std::size_t>(dim_y) + sy) *
                                static_cast<std::size_t>(dim_x) +
                            sx;
    freq[off] = {static_cast<double>(sparse_in[i].real()),
                 static_cast<double>(sparse_in[i].imag())};
  }
  auto dense = dense_fft_3d(dim_x, dim_y, dim_z, freq, kBackward);
  const double factor = scaling_factor(dim_x, dim_y, dim_z, scaling);
  for (auto& v : dense) {
    v *= factor;
  }
  return dense;
}

// Reference backward R2C for a single batch: completes Hermitian symmetry from the
// x in [0, dim_x / 2] half (including omitted conjugates on the self-conjugate planes x = 0 and
// x = dim_x / 2), runs dense 3D C2C backward, verifies imaginary part is ~0, and returns real part.
template <typename T>
inline std::vector<double> ref_backward_r2c(int dim_x, int dim_y, int dim_z,
                                            const std::vector<spfft::IntType>& indices,
                                            const std::complex<T>* sparse_in,
                                            spfft::ScalingType scaling = spfft::ScalingType::None) {
  const std::size_t grid_size = static_cast<std::size_t>(dim_x) * static_cast<std::size_t>(dim_y) *
                                static_cast<std::size_t>(dim_z);
  std::vector<std::complex<double>> freq(grid_size, {0.0, 0.0});
  auto at = [&](int x, int y, int z) -> std::complex<double>& {
    return freq[(static_cast<std::size_t>(z) * static_cast<std::size_t>(dim_y) + y) *
                    static_cast<std::size_t>(dim_x) +
                x];
  };

  const std::size_t num_elems = indices.size() / 3;
  for (std::size_t i = 0; i < num_elems; ++i) {
    const int sx = to_storage(dim_x, indices[3 * i]);
    const int sy = to_storage(dim_y, indices[3 * i + 1]);
    const int sz = to_storage(dim_z, indices[3 * i + 2]);
    const std::complex<double> val{static_cast<double>(sparse_in[i].real()),
                                   static_cast<double>(sparse_in[i].imag())};
    at(sx, sy, sz) = val;
    at((dim_x - sx) % dim_x, (dim_y - sy) % dim_y, (dim_z - sz) % dim_z) = std::conj(val);
  }

  auto dense = dense_fft_3d(dim_x, dim_y, dim_z, freq, kBackward);
  std::vector<double> real_out(grid_size);
  double max_imag = 0.0;
  double max_real = 0.0;
  const double factor = scaling_factor(dim_x, dim_y, dim_z, scaling);
  for (std::size_t i = 0; i < grid_size; ++i) {
    real_out[i] = dense[i].real() * factor;
    max_imag = std::max(max_imag, std::abs(dense[i].imag()));
    max_real = std::max(max_real, std::abs(dense[i].real()));
  }
  const double imag_tol = std::is_same_v<T, float> ? 1e-4 : 1e-10;
  if (max_imag > imag_tol * std::max(1.0, max_real)) {
    throw std::runtime_error("Reference R2C backward result has non-zero imaginary part: " +
                             std::to_string(max_imag));
  }
  return real_out;
}

// Reference forward C2C for a single batch.
template <typename T>
inline std::vector<std::complex<double>> ref_forward_c2c(int dim_x, int dim_y, int dim_z,
                                                         const std::vector<spfft::IntType>& indices,
                                                         const std::complex<T>* space_in,
                                                         spfft::ScalingType scaling) {
  const std::size_t grid_size = static_cast<std::size_t>(dim_x) * static_cast<std::size_t>(dim_y) *
                                static_cast<std::size_t>(dim_z);
  std::vector<std::complex<double>> dense_in(grid_size);
  for (std::size_t i = 0; i < grid_size; ++i) {
    dense_in[i] = {static_cast<double>(space_in[i].real()),
                   static_cast<double>(space_in[i].imag())};
  }
  auto dense_freq = dense_fft_3d(dim_x, dim_y, dim_z, dense_in, kForward);
  const double factor = scaling_factor(dim_x, dim_y, dim_z, scaling);
  const std::size_t num_elems = indices.size() / 3;
  std::vector<std::complex<double>> out(num_elems);
  for (std::size_t i = 0; i < num_elems; ++i) {
    const int sx = to_storage(dim_x, indices[3 * i]);
    const int sy = to_storage(dim_y, indices[3 * i + 1]);
    const int sz = to_storage(dim_z, indices[3 * i + 2]);
    const std::size_t off = (static_cast<std::size_t>(sz) * static_cast<std::size_t>(dim_y) + sy) *
                                static_cast<std::size_t>(dim_x) +
                            sx;
    out[i] = dense_freq[off] * factor;
  }
  return out;
}

// Reference forward R2C for a single batch.
template <typename T>
inline std::vector<std::complex<double>> ref_forward_r2c(int dim_x, int dim_y, int dim_z,
                                                         const std::vector<spfft::IntType>& indices,
                                                         const T* space_in,
                                                         spfft::ScalingType scaling) {
  const std::size_t grid_size = static_cast<std::size_t>(dim_x) * static_cast<std::size_t>(dim_y) *
                                static_cast<std::size_t>(dim_z);
  std::vector<std::complex<double>> dense_in(grid_size);
  for (std::size_t i = 0; i < grid_size; ++i) {
    dense_in[i] = {static_cast<double>(space_in[i]), 0.0};
  }
  auto dense_freq = dense_fft_3d(dim_x, dim_y, dim_z, dense_in, kForward);
  const double factor = scaling_factor(dim_x, dim_y, dim_z, scaling);
  const std::size_t num_elems = indices.size() / 3;
  std::vector<std::complex<double>> out(num_elems);
  for (std::size_t i = 0; i < num_elems; ++i) {
    const int sx = to_storage(dim_x, indices[3 * i]);
    const int sy = to_storage(dim_y, indices[3 * i + 1]);
    const int sz = to_storage(dim_z, indices[3 * i + 2]);
    const std::size_t off = (static_cast<std::size_t>(sz) * static_cast<std::size_t>(dim_y) + sy) *
                                static_cast<std::size_t>(dim_x) +
                            sx;
    out[i] = dense_freq[off] * factor;
  }
  return out;
}

// ||diff|| / ||ref||, or ||diff|| for a zero reference. Not clamped to an absolute error for small
// references: scaled transforms have references far below 1, where that would hide large errors.
inline double relative_or_absolute(double diff_sq, double ref_sq) {
  const double ref_norm = std::sqrt(ref_sq);
  return ref_norm > 0.0 ? std::sqrt(diff_sq) / ref_norm : std::sqrt(diff_sq);
}

template <typename T>
inline double rel_l2_error_complex(const std::complex<T>* actual, const std::complex<double>* ref,
                                   std::size_t n) {
  double diff_sq = 0.0;
  double ref_sq = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const std::complex<double> a{static_cast<double>(actual[i].real()),
                                 static_cast<double>(actual[i].imag())};
    const std::complex<double> d = a - ref[i];
    diff_sq += std::norm(d);
    ref_sq += std::norm(ref[i]);
  }
  return relative_or_absolute(diff_sq, ref_sq);
}

template <typename T>
inline double rel_l2_error_real(const T* actual, const double* ref, std::size_t n) {
  double diff_sq = 0.0;
  double ref_sq = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = static_cast<double>(actual[i]) - ref[i];
    diff_sq += d * d;
    ref_sq += ref[i] * ref[i];
  }
  return relative_or_absolute(diff_sq, ref_sq);
}

template <typename T>
inline constexpr double default_tol() {
  return std::is_same_v<T, float> ? 1e-5 : 1e-12;
}

// Compare the combined operation with its three separate steps, including a distinct
// field on each slab and different coefficients for every batch.
template <typename T, typename Plan>
double product_error(Plan& plan, spfft::IntType batch_size, spfft::ScalingType scaling) {
  using C = std::complex<T>;
  using Space = std::conditional_t<std::is_same_v<Plan, spfft::Plan3DSparseR2C<T>>, T, C>;
  std::vector<C> input(plan.sparse_buffer_size(batch_size)), result(input.size()),
      reference(input.size());
  std::vector<Space> grid(plan.dense_buffer_size(batch_size));
  std::vector<T> field(plan.dense_buffer_size(1));
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = C(T(i + 1), i % plan.num_local_elements() == 0 ? T(0) : T(-0.3));
  }
  for (std::size_t i = 0; i < field.size(); ++i) {
    field[i] = T(std::cos(0.3 * i + plan.local_z_offset()) + 0.5);
  }
  plan.backward(batch_size, input.data(), grid.data());
  for (std::size_t i = 0; i < grid.size(); ++i) {
    grid[i] *= field[i % field.size()];
  }
  plan.forward(batch_size, grid.data(), reference.data(), scaling);
  plan.backward_multiply_forward(batch_size, input.data(), field.data(), result.data(), scaling);
  const std::vector<std::complex<double>> expected(reference.begin(), reference.end());
  return rel_l2_error_complex(result.data(), expected.data(), result.size());
}

// Execute one plan with varying batch sizes up to max_batch and return the largest relative error
// compared to executing its transforms one at a time, or infinity if a transform writes behind its
// output.
template <typename T, typename Plan>
double varying_batch_size_error(Plan& plan, int max_batch) {
  using C = std::complex<T>;
  using Dense = std::conditional_t<std::is_same_v<Plan, spfft::Plan3DSparseR2C<T>>, T, C>;
  const std::size_t n = plan.sparse_buffer_size(1);
  const std::size_t grid = plan.dense_buffer_size(1);
  std::vector<C> input(plan.sparse_buffer_size(max_batch));
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = C(T(i % 17) - T(8), i % n == 0 ? T(0) : T(i % 5));
  }
  std::vector<T> field(grid);
  for (std::size_t i = 0; i < grid; ++i) {
    field[i] = T(1) + T(i % 3);
  }

  std::vector<Dense> ref_dense(plan.dense_buffer_size(max_batch));
  std::vector<C> ref_sparse(input.size()), ref_product(input.size());
  for (int b = 0; b < max_batch; ++b) {
    plan.backward(1, input.data() + b * n, ref_dense.data() + b * grid);
    plan.forward(1, ref_dense.data() + b * grid, ref_sparse.data() + b * n,
                 spfft::ScalingType::Full);
    plan.backward_multiply_forward(1, input.data() + b * n, field.data(),
                                   ref_product.data() + b * n);
  }

  double max_error = 0;
  const auto compare = [&](const auto& result, const auto& reference, auto sentinel) {
    double diff_sq = 0, ref_sq = 0;
    for (std::size_t i = 0; i + 1 < result.size(); ++i) {
      diff_sq += static_cast<double>(std::norm(result[i] - reference[i]));
      ref_sq += static_cast<double>(std::norm(reference[i]));
    }
    max_error =
        std::max(max_error, result.back() == sentinel ? relative_or_absolute(diff_sq, ref_sq)
                                                      : std::numeric_limits<double>::infinity());
  };
  for (int batch_size : {max_batch, 1, 3, max_batch / 2 + 1, 2, max_batch}) {
    // One more element, which must not be written.
    const Dense dense_sentinel(T(-99));
    const C sparse_sentinel(T(-99), T(99));
    std::vector<Dense> dense(plan.dense_buffer_size(batch_size) + 1, dense_sentinel);
    std::vector<C> sparse(plan.sparse_buffer_size(batch_size) + 1, sparse_sentinel);
    std::vector<C> product(sparse);
    plan.backward(batch_size, input.data(), dense.data());
    plan.forward(batch_size, dense.data(), sparse.data(), spfft::ScalingType::Full);
    plan.backward_multiply_forward(batch_size, input.data(), field.data(), product.data());
    compare(dense, ref_dense, dense_sentinel);
    compare(sparse, ref_sparse, sparse_sentinel);
    compare(product, ref_product, sparse_sentinel);
  }
  return max_error;
}

// Generate C2C sphere indices (either centered or standard, optionally shuffled).
inline std::vector<spfft::IntType> make_c2c_sphere_indices(int dim_x, int dim_y, int dim_z,
                                                           double radius_frac, bool centered,
                                                           bool shuffle, unsigned seed = 123) {
  std::vector<spfft::IntType> triplets;
  const double rx = std::max(1.0, radius_frac * 0.5 * dim_x);
  const double ry = std::max(1.0, radius_frac * 0.5 * dim_y);
  const double rz = std::max(1.0, radius_frac * 0.5 * dim_z);

  std::vector<std::array<spfft::IntType, 3>> pts;
  for (int x = 0; x < dim_x; ++x) {
    const int cx = to_centered(dim_x, x);
    for (int y = 0; y < dim_y; ++y) {
      const int cy = to_centered(dim_y, y);
      for (int z = 0; z < dim_z; ++z) {
        const int cz = to_centered(dim_z, z);
        const double d = (cx * cx) / (rx * rx) + (cy * cy) / (ry * ry) + (cz * cz) / (rz * rz);
        if (d <= 1.0) {
          if (centered) {
            pts.push_back({cx, cy, cz});
          } else {
            pts.push_back({x, y, z});
          }
        }
      }
    }
  }
  if (shuffle) {
    std::mt19937 rng(seed);
    std::shuffle(pts.begin(), pts.end(), rng);
  }
  triplets.reserve(pts.size() * 3);
  for (const auto& p : pts) {
    triplets.push_back(p[0]);
    triplets.push_back(p[1]);
    triplets.push_back(p[2]);
  }
  return triplets;
}

// Generate R2C indices (x in [0, dim_x / 2]) and Hermitian-consistent complex values.
// With omit_conjugates, only one half of each conjugate pair on the self-conjugate planes
// (x = 0 and, for even dim_x, x = dim_x / 2) is kept: the y > 0 half, or the y < 0 half with
// negative_half, and on the self-conjugate columns y = 0 and y = dim_y / 2 likewise along z.
// Uses a fixed shuffle seed so multiple batches share identical index ordering.
template <typename T>
inline std::pair<std::vector<spfft::IntType>, std::vector<std::complex<T>>> make_r2c_sphere_problem(
    int dim_x, int dim_y, int dim_z, double radius_frac, bool centered_yz, bool omit_conjugates,
    bool negative_half, bool shuffle, unsigned seed = 456) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);

  const std::size_t grid_size = static_cast<std::size_t>(dim_x) * static_cast<std::size_t>(dim_y) *
                                static_cast<std::size_t>(dim_z);
  std::vector<std::complex<double>> real_signal(grid_size);
  for (std::size_t i = 0; i < grid_size; ++i) {
    real_signal[i] = {dist(rng), 0.0};
  }
  auto spectrum = dense_fft_3d(dim_x, dim_y, dim_z, real_signal, kForward);
  const double inv_n = 1.0 / static_cast<double>(grid_size);
  for (auto& v : spectrum) {
    v *= inv_n;
  }

  const double rx = std::max(1.0, radius_frac * 0.5 * dim_x);
  const double ry = std::max(1.0, radius_frac * 0.5 * dim_y);
  const double rz = std::max(1.0, radius_frac * 0.5 * dim_z);

  struct Entry {
    spfft::IntType x, y, z;
    std::complex<T> val;
  };
  std::vector<Entry> entries;

  const int dim_x_freq = dim_x / 2 + 1;
  for (int x = 0; x < dim_x_freq; ++x) {
    for (int y = 0; y < dim_y; ++y) {
      const int cy = to_centered(dim_y, y);
      for (int z = 0; z < dim_z; ++z) {
        const int cz = to_centered(dim_z, z);
        const double d = (x * x) / (rx * rx) + (cy * cy) / (ry * ry) + (cz * cz) / (rz * rz);
        if (d > 1.0) {
          continue;
        }
        const bool self_conjugate_x = (x == 0 || (dim_x % 2 == 0 && x == dim_x / 2));
        if (omit_conjugates && self_conjugate_x) {
          // Centered indexing maps y = dim_y / 2 and z = dim_z / 2 to positive frequencies.
          const bool self_conjugate_y = (cy == 0 || (dim_y % 2 == 0 && y == dim_y / 2));
          const bool self_conjugate_z = (cz == 0 || (dim_z % 2 == 0 && z == dim_z / 2));
          if (!negative_half) {
            if (!self_conjugate_y && cy < 0) continue;
            if (self_conjugate_y && cz < 0) continue;
          } else {
            if (!self_conjugate_y && cy > 0) continue;
            if (self_conjugate_y && !self_conjugate_z && cz > 0) continue;
          }
        }
        const std::size_t off =
            (static_cast<std::size_t>(z) * static_cast<std::size_t>(dim_y) + y) *
                static_cast<std::size_t>(dim_x) +
            x;
        const int mx = (dim_x - x) % dim_x;
        const int my = (dim_y - y) % dim_y;
        const int mz = (dim_z - z) % dim_z;
        T re = static_cast<T>(spectrum[off].real());
        T im = (mx == x && my == y && mz == z) ? T{0} : static_cast<T>(spectrum[off].imag());
        entries.push_back({x, centered_yz ? cy : y, centered_yz ? cz : z, {re, im}});
      }
    }
  }

  if (shuffle) {
    std::mt19937 shuffle_rng(999);
    std::shuffle(entries.begin(), entries.end(), shuffle_rng);
  }

  std::vector<spfft::IntType> indices;
  std::vector<std::complex<T>> values;
  indices.reserve(entries.size() * 3);
  values.reserve(entries.size());
  for (const auto& e : entries) {
    indices.push_back(e.x);
    indices.push_back(e.y);
    indices.push_back(e.z);
    values.push_back(e.val);
  }
  return {std::move(indices), std::move(values)};
}

// Generate a random C2C index set: every grid point is kept with probability density. Each axis
// uses centered (centered[axis]) or standard indexing. The triplets are in random order.
inline std::vector<spfft::IntType> make_random_c2c_indices(int dim_x, int dim_y, int dim_z,
                                                           double density,
                                                           std::array<bool, 3> centered,
                                                           unsigned seed) {
  std::mt19937 rng(seed);
  std::bernoulli_distribution keep(density);
  const std::array<int, 3> dims = {dim_x, dim_y, dim_z};
  std::vector<std::array<spfft::IntType, 3>> pts;
  for (int z = 0; z < dim_z; ++z) {
    for (int y = 0; y < dim_y; ++y) {
      for (int x = 0; x < dim_x; ++x) {
        if (!keep(rng)) {
          continue;
        }
        std::array<spfft::IntType, 3> p = {x, y, z};
        for (int a = 0; a < 3; ++a) {
          if (centered[a]) {
            p[a] = to_centered(dims[a], p[a]);
          }
        }
        pts.push_back(p);
      }
    }
  }
  std::shuffle(pts.begin(), pts.end(), rng);
  std::vector<spfft::IntType> triplets;
  triplets.reserve(pts.size() * 3);
  for (const auto& p : pts) {
    triplets.insert(triplets.end(), p.begin(), p.end());
  }
  return triplets;
}

// Sparse R2C problem: indices shared by all batches and batch-major values.
template <typename T>
struct R2CProblem {
  std::vector<spfft::IntType> indices;
  std::vector<std::complex<T>> values;
};

// Generate a random R2C problem on the half grid x in [0, dim_x / 2], with values taken from the
// spectra of random real signals (one per batch). Points are kept with probability density.
//
// Honors the documented R2C input contract while exercising all of its freedom:
// - On the self-conjugate planes (x = 0 and, for even dim_x, the Nyquist plane x = dim_x / 2),
//   points are selected in conjugate pairs, so a kept column is consistent with its mirror.
// - On the self-conjugate planes, each conjugate column pair (y, -y) is randomly kept whole, or
//   reduced to only one of its columns; on the self-conjugate columns y = 0 and, for even dim_y,
//   y = dim_y / 2, each conjugate pair (z, -z) is randomly reduced to a single element. The
//   library reconstructs the omitted halves.
// The y and z axes use centered or standard indexing; the entries are in random order.
template <typename T>
inline R2CProblem<T> make_random_r2c_problem(int dim_x, int dim_y, int dim_z, int batch_size,
                                             double density, bool centered_y, bool centered_z,
                                             unsigned seed) {
  std::mt19937 rng(seed);
  std::bernoulli_distribution keep(density);
  std::uniform_int_distribution<int> omission(0, 2);  // 0: keep both, 1/2: drop one side

  const std::size_t grid_size = static_cast<std::size_t>(dim_x) * static_cast<std::size_t>(dim_y) *
                                static_cast<std::size_t>(dim_z);
  auto offset = [&](int x, int y, int z) {
    return (static_cast<std::size_t>(z) * static_cast<std::size_t>(dim_y) + y) *
               static_cast<std::size_t>(dim_x) +
           x;
  };
  const int dim_x_freq = dim_x / 2 + 1;
  const int x_nyquist = (dim_x % 2 == 0) ? dim_x / 2 : -1;

  std::vector<char> selected(grid_size, 0);
  for (int x = 0; x < dim_x_freq; ++x) {
    const bool self_conjugate_plane = (x == 0 || x == x_nyquist);
    for (int y = 0; y < dim_y; ++y) {
      for (int z = 0; z < dim_z; ++z) {
        if (!self_conjugate_plane) {
          selected[offset(x, y, z)] = keep(rng) ? 1 : 0;
          continue;
        }
        const int my = (dim_y - y) % dim_y;
        const int mz = (dim_z - z) % dim_z;
        if (std::make_pair(my, mz) < std::make_pair(y, z)) {
          continue;  // decided together with its mirror
        }
        const char s = keep(rng) ? 1 : 0;
        selected[offset(x, y, z)] = s;
        selected[offset(x, my, mz)] = s;
      }
    }
  }

  // Omit redundant conjugates on the self-conjugate planes.
  for (int x = 0; x < dim_x_freq; ++x) {
    if (x != 0 && x != x_nyquist) {
      continue;
    }
    for (int y = 0; y < dim_y; ++y) {
      const int my = (dim_y - y) % dim_y;
      if (y < my) {
        const int mode = omission(rng);
        if (mode != 0) {
          const int drop_y = mode == 1 ? my : y;
          for (int z = 0; z < dim_z; ++z) {
            selected[offset(x, drop_y, z)] = 0;
          }
        }
      } else if (y == my) {
        for (int z = 0; z < dim_z; ++z) {
          const int mz = (dim_z - z) % dim_z;
          if (z < mz) {
            const int mode = omission(rng);
            if (mode != 0) {
              selected[offset(x, y, mode == 1 ? mz : z)] = 0;
            }
          }
        }
      }
    }
  }

  struct Entry {
    int x, y, z;
  };
  std::vector<Entry> entries;
  for (int z = 0; z < dim_z; ++z) {
    for (int y = 0; y < dim_y; ++y) {
      for (int x = 0; x < dim_x_freq; ++x) {
        if (selected[offset(x, y, z)]) {
          entries.push_back({x, y, z});
        }
      }
    }
  }
  std::shuffle(entries.begin(), entries.end(), rng);

  R2CProblem<T> problem;
  problem.indices.reserve(entries.size() * 3);
  for (const auto& e : entries) {
    problem.indices.push_back(e.x);
    problem.indices.push_back(centered_y ? to_centered(dim_y, e.y) : e.y);
    problem.indices.push_back(centered_z ? to_centered(dim_z, e.z) : e.z);
  }

  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  problem.values.reserve(static_cast<std::size_t>(batch_size) * entries.size());
  for (int b = 0; b < batch_size; ++b) {
    std::vector<std::complex<double>> signal(grid_size);
    for (auto& v : signal) {
      v = {dist(rng), 0.0};
    }
    const auto spectrum = dense_fft_3d(dim_x, dim_y, dim_z, signal, kForward);
    const double inv_n = 1.0 / static_cast<double>(grid_size);
    for (const auto& e : entries) {
      const std::complex<double> v = spectrum[offset(e.x, e.y, e.z)] * inv_n;
      const bool self_conjugate = ((dim_x - e.x) % dim_x == e.x) &&
                                  ((dim_y - e.y) % dim_y == e.y) && ((dim_z - e.z) % dim_z == e.z);
      problem.values.push_back(
          {static_cast<T>(v.real()), self_conjugate ? T{0} : static_cast<T>(v.imag())});
    }
  }
  return problem;
}

}  // namespace test_util
