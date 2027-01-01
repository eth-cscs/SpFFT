// SPDX-License-Identifier: BSD-3-Clause

// Local real-to-complex transform.
//
// Real space-domain data has conjugate-symmetric frequency coefficients, so a Plan3DSparseR2C only
// takes the frequencies with x >= 0. This example builds a Hermitian set of coefficients inside a
// sphere, transforms them to a real grid and back, and checks the round trip.

#include <spfft/spfft.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

int main() {
  try {
    const spfft::IntType dim_x = 16, dim_y = 16, dim_z = 16;
    const spfft::IntType radius = 6;

    // [create-indices]
    // Only x in [0, dim_x / 2] is stored. y and z use centered indexing here.
    std::vector<spfft::IntType> indices;
    std::vector<std::complex<double>> freq;
    for (spfft::IntType z = -radius; z <= radius; ++z) {
      for (spfft::IntType y = -radius; y <= radius; ++y) {
        for (spfft::IntType x = 0; x <= radius; ++x) {
          const spfft::IntType r2 = x * x + y * y + z * z;
          if (r2 <= radius * radius) {
            indices.insert(indices.end(), {x, y, z});
            // A Gaussian shifted in space: f(-k) == conj(f(k)), as required for real data.
            const double phase = 0.3 * x + 0.2 * y - 0.1 * z;
            freq.push_back(std::exp(-0.05 * r2) * std::polar(1.0, phase));
          }
        }
      }
    }
    // [create-indices]

    // [create-plan]
    const spfft::Options opts;
    spfft::Plan3DSparseR2C<double> plan(dim_x, dim_y, dim_z, indices, opts);
    // [create-plan]

    // [execute]
    std::vector<double> space(plan.dense_buffer_size(1));  // real values
    std::vector<std::complex<double>> freq_back(plan.sparse_buffer_size(1));

    plan.backward(1, freq.data(), space.data());
    plan.forward(1, space.data(), freq_back.data(), spfft::ScalingType::Full);
    // [execute]

    double max_error = 0.0;
    for (std::size_t i = 0; i < freq.size(); ++i) {
      max_error = std::max(max_error, std::abs(freq[i] - freq_back[i]));
    }
    std::printf("%d sparse elements on %s, max round-trip error %.3e\n", plan.num_local_elements(),
                plan.processing_unit() == spfft::ProcessingUnit::GPU ? "GPU" : "host", max_error);
    return max_error < 1e-12 ? 0 : 1;
  } catch (const spfft::GenericError& e) {
    std::fprintf(stderr, "SpFFT error %d: %s\n", static_cast<int>(e.error_code()), e.what());
    return 1;
  }
}
