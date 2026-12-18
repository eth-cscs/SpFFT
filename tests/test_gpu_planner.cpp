// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>
#include <algorithm>
#include <climits>
#include <span>
#include <spfft/exceptions.hpp>
#include <vector>
#include "spfft/gpu/tuning/profiles.hpp"

namespace {
using namespace spfft::detail::gpu_fft;
const DeviceLimits cuda{49152, 227328, 1024, 32, 2147483647, 65535, 132, false, "sm_90"};
const DeviceLimits amd{
    65536, 65536, 1024, 64, 2147483647, 65535, 228, true, "gfx942:sramecc+:xnack-"};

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

// Warp-sized x rows run one per block only where they fill a 32-wide warp. Vendor-measured
// choices such as the MI300A radix orders follow the vendor, not the warp width.
TEST(GpuPlanner, WarpWidth) {
  auto wave32 = amd;
  wave32.warp = 32;
  wave32.target = "gfx1100";
  PassRequest q{0, 256, 16, 4096, 1, 0, false, true};
  EXPECT_EQ(select_pass(cuda, q).stages.front().params.threads, 32);
  EXPECT_EQ(select_pass(cuda, q).stages.front().params.batch, 1);
  EXPECT_EQ(select_pass(wave32, q).stages.front().params.batch, 1);
  EXPECT_EQ(select_pass(amd, q).stages.front().params.batch, 4);
  q.n = 270;
  EXPECT_EQ(select_pass(wave32, q).stages.front().params.order,
            select_pass(amd, q).stages.front().params.order);
}

TEST(GpuPlanner, ArchitectureFamily) {
  EXPECT_EQ(architecture_family("sm_90"), std::make_pair(std::string_view("sm_9"), 0));
  EXPECT_EQ(architecture_family("sm_100"), std::make_pair(std::string_view("sm_10"), 0));
  EXPECT_EQ(architecture_family("gfx90a"), std::make_pair(std::string_view("gfx90"), 10));
  EXPECT_EQ(architecture_family("gfx1101"), std::make_pair(std::string_view("gfx110"), 1));
  EXPECT_EQ(architecture_family("gfx94x").second, -1);

  // A later revision of a profiled family inherits its profile; other families and earlier
  // revisions keep the backend policy.
  PassRequest q{0, 314, 16, 4096, 64, 0, false, true};
  auto device = cuda;
  for (auto [target, profiled] : {std::pair{"sm_90", true},
                                  {"sm_92", true},
                                  {"sm_9", false},
                                  {"sm_89", false},
                                  {"sm_100", false},
                                  {"sm_900", false}}) {
    device.target = target;
    const auto* entry = find_profile(device);
    EXPECT_EQ(entry != nullptr, profiled) << target;
    if (entry) {
      EXPECT_EQ(entry->architecture, "sm_90");
    }
    EXPECT_EQ(select_pass(device, q).algorithm.length, profiled ? 312 : 729) << target;
  }
}

// Every table entry must be reachable and must plan successfully for each pass it matches.
TEST(GpuPlanner, RuleTables) {
  struct Table {
    DeviceLimits device;
    std::span<const AlgorithmEntry> algorithms;
    std::span<const ParameterEntry> parameters;
  };
  std::vector<Table> tables{{cuda, backend_algorithms(cuda), {}},
                            {amd, backend_algorithms(amd), {}}};
  for (const auto& p : profiles) {
    auto device = architecture_family(p.architecture).first.starts_with("gfx") ? amd : cuda;
    device.target = p.architecture;
    ASSERT_EQ(find_profile(device), &p);
    tables.push_back({device, p.algorithms, p.parameters});
  }

  // Requests a match accepts, over all unconstrained fields and both ends of the line range.
  const auto requests = [](const DeviceLimits& device, const PassMatch& m) {
    std::vector<PassRequest> result;
    const long long scale = m.per_multiprocessor ? device.multiprocessors : 1;
    const int low = int(std::min<long long>(m.min_lines * scale, INT_MAX));
    const int high = int(std::min<long long>(m.max_lines * scale, 1 << 16));
    for (int axis : {0, 1, 2})
      for (int bytes : {8, 16})
        for (int forward : {0, 1})
          for (int real : {0, 1})
            for (int lines : {low, std::max(low, high)}) {
              PassRequest q{axis, m.n, bytes, lines, 64, 0, bool(real), bool(forward)};
              if (m(device, q)) result.push_back(q);
            }
    return result;
  };

  for (const auto& t : tables) {
    for (const auto& entry : t.algorithms) {
      EXPECT_GT(entry.match.n, 0);
      bool reached = false;
      for (const auto& q : requests(t.device, entry.match)) {
        reached |= find_entry(t.algorithms, t.device, q) == &entry;
        EXPECT_NO_THROW(select_pass(t.device, q)) << t.device.target << " n=" << q.n;
      }
      EXPECT_TRUE(reached) << t.device.target << " algorithm entry n=" << entry.match.n;
    }
    for (const auto& entry : t.parameters) {
      EXPECT_GT(entry.match.n, 0);
      bool reached = false;
      for (const auto& q : requests(t.device, entry.match)) {
        // The rule applies only where planning resolves the stage it names.
        Selection s;
        ASSERT_NO_THROW(s = select_pass(t.device, q)) << t.device.target << " n=" << q.n;
        for (const auto& stage : s.stages)
          reached |= find_entry(t.parameters, t.device, q, s.algorithm, stage.length) == &entry;
      }
      EXPECT_TRUE(reached) << t.device.target << " parameter entry n=" << entry.match.n;
    }
  }
}

// The parameter entry from docs/concepts/gpu-tuning.md.
TEST(GpuPlanner, ParameterEntry) {
  const ParameterEntry table[] = {{{.n = 270, .axis = 0, .bytes = 16, .forward = 1, .real = 0},
                                   {.length = 270, .split = 1, .stage = 270},
                                   {.order = {5, 6, 3, 3}}}};
  Tuning tuning;
  tuning.parameters = [&](const auto& dev, const auto& q, const auto& a, int stage) {
    const auto* e = find_entry(table, dev, q, a, stage);
    return e ? e->rule : parameter_rule(dev, q, a, stage);
  };
  PassRequest q{0, 270, 16, 200, 1, 0, false, true};
  EXPECT_EQ(select_pass(cuda, q, &tuning).stages.front().params.order.radix[0], 5);
  q.forward = false;
  EXPECT_EQ(select_pass(cuda, q, &tuning), select_pass(cuda, q));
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
