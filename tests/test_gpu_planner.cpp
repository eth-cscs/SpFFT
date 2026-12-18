// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>
#include <spfft/exceptions.hpp>
#include "spfft/gpu/tuning/profiles.hpp"

namespace {
using namespace spfft::detail::gpu_fft;
const DeviceLimits cuda{49152, 227328, 1024, 32, 2147483647, 65535, false, "sm_90"};
const DeviceLimits amd{65536, 65536, 1024, 64, 2147483647, 65535, true, "gfx942:sramecc+:xnack-"};

TEST(GpuPlanner, ArchitectureAndBackendFallback) {
  EXPECT_EQ(amd.architecture(), "gfx942");
  PassRequest q{0, 314, 16, 4096, 64, 0, false, true};
  auto unknown = cuda;
  unknown.target = "sm_999";
  EXPECT_EQ(select_pass(unknown, q).algorithm.length, 729);
  EXPECT_EQ(select_pass(cuda, q).algorithm.length, 312);
  q.axis = 1;
  EXPECT_EQ(select_pass(cuda, q).algorithm.length, 729);
  q.forward = false;
  EXPECT_EQ(select_pass(cuda, q), select_pass(unknown, q));
  q.n = 270;
  EXPECT_EQ(select_pass(amd, q).stages.front().params.order.radix[0], 5);
  EXPECT_EQ(select_pass(cuda, q).stages.front().params.order.radix[0], 6);
}

TEST(GpuPlanner, IndependentOverrides) {
  PassRequest q{0, 270, 16, 200, 1, 0, false, true};
  auto base = select_pass(cuda, q);
  Tuning tuning;
  ParameterRule params;
  tuning.parameters = [&](auto&, auto&, auto&, int) { return params; };
  params.order = {5, 6, 3, 3};
  auto variant = select_pass(cuda, q, &tuning);
  EXPECT_EQ(base.algorithm, variant.algorithm);
  EXPECT_NE(config_expression(base.stages.front().params),
            config_expression(variant.stages.front().params));
  params.order = {5, 6, 3};
  EXPECT_THROW(select_pass(cuda, q, &tuning), spfft::InputError);
  params.order.clear();
  params.batch = 1024;
  EXPECT_THROW(select_pass(cuda, q, &tuning), spfft::InputError);
  params.batch = 0;
  q.n = 314;
  tuning.algorithm = [](auto&, auto&) { return AlgorithmRule{Method::Rader, 0, 1, {}}; };
  EXPECT_EQ(select_pass(cuda, q, &tuning).algorithm.length, 312);
  params.threads = 25;
  EXPECT_THROW(select_pass(cuda, q, &tuning), spfft::InputError);
  q.n = 270;
  EXPECT_THROW(select_pass(cuda, q, &tuning), spfft::InputError);
}

TEST(GpuPlanner, ResourceLimits) {
  for (auto& dev : {cuda, amd})
    for (int bytes : {8, 16})
      for (bool forward : {true, false})
        for (int axis : {0, 1, 2}) {
          for (int n : {1, 94, 262, 270, 314, 360, 400, 729, 1002, 4096, 16381, 32768}) {
            auto s = select_pass(dev, {axis, n, bytes, 257, 1, 0, false, forward});
            EXPECT_EQ(s.multi, s.stages.size() > 1);
            if (n == 94) {
              EXPECT_EQ(s.algorithm.length, 216);
            }
            if (n == 262 && bytes == 16 && !dev.amd) {
              EXPECT_EQ(s.algorithm.length, 625);
            }
            if (n == 1002 && !dev.amd) {
              EXPECT_EQ(s.algorithm.length, 2048);
            }
            for (const auto& stage : s.stages) {
              EXPECT_LE(std::size_t(stage.shared), dev.shared_optin);
              EXPECT_LE(stage.params.threads * stage.params.batch, dev.threads);
              EXPECT_EQ(stage.params.order.remainder, 1);
            }
          }
        }
}
}  // namespace
