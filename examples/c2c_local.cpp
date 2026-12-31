// SPDX-License-Identifier: BSD-3-Clause

// Local complex-to-complex transform of the frequencies inside a sphere.
//
// Builds the sparse set of all frequencies within a cutoff radius (centered indexing), transforms
// them to the dense space-domain grid and back, and checks that the round trip reproduces the
// input.

#include <spfft/spfft.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

int main() {
  try {
    // [create-indices]
    const spfft::IntType dim_x = 16, dim_y = 16, dim_z = 16;
    const spfft::IntType radius = 6;

    // Sparse frequencies as (x, y, z) triplets. Centered indexing allows negative frequencies:
    // each index is in [floor(n / 2) - n + 1, floor(n / 2)].
    std::vector<spfft::IntType> indices;
    for (spfft::IntType z = -radius; z <= radius; ++z) {
      for (spfft::IntType y = -radius; y <= radius; ++y) {
        for (spfft::IntType x = -radius; x <= radius; ++x) {
          if (x * x + y * y + z * z <= radius * radius) {
            indices.insert(indices.end(), {x, y, z});
          }
        }
      }
    }
    // [create-indices]

    // [create-plan]
    spfft::Options opts;
    opts.set_processing_unit(spfft::ProcessingUnit::Host);

    spfft::Plan3DSparseC2C<double> plan(dim_x, dim_y, dim_z, indices, opts);
    // [create-plan]

    // [execute]
    // Number of transforms per call.
    const spfft::IntType batch_size = 1;
    std::vector<std::complex<double>> freq(plan.sparse_buffer_size(batch_size));
    std::vector<std::complex<double>> space(plan.dense_buffer_size(batch_size));
    for (std::size_t i = 0; i < freq.size(); ++i) {
      freq[i] = {std::cos(0.1 * static_cast<double>(i)), std::sin(0.2 * static_cast<double>(i))};
    }

    // Frequency -> space (backward): unscaled.
    plan.backward(batch_size, freq.data(), space.data());

    // Space -> frequency (forward): scaled by 1 / (dim_x * dim_y * dim_z), which makes the round
    // trip the identity.
    std::vector<std::complex<double>> freq_back(plan.sparse_buffer_size(batch_size));
    plan.forward(batch_size, space.data(), freq_back.data(), spfft::ScalingType::Full);
    // [execute]

    double max_error = 0.0;
    for (std::size_t i = 0; i < freq.size(); ++i) {
      max_error = std::max(max_error, std::abs(freq[i] - freq_back[i]));
    }
    std::printf("%d sparse elements, max round-trip error %.3e\n", plan.num_local_elements(),
                max_error);
    return max_error < 1e-12 ? 0 : 1;
  } catch (const spfft::GenericError& e) {
    std::fprintf(stderr, "SpFFT error %d: %s\n", static_cast<int>(e.error_code()), e.what());
    return 1;
  }
}
