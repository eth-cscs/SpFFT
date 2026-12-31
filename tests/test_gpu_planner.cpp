// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>
#include <algorithm>
#include <climits>
#include <span>
#include <spfft/exceptions.hpp>
#include <vector>

#include "spfft/gpu/fft_aot.hpp"
#include "spfft/gpu/tuning/registry.hpp"

namespace {
using namespace spfft::detail::gpu_fft;
const DeviceLimits cuda{49152, 227328, 1024, 32, 2147483647, 65535, 132, false, "sm_90"};
const DeviceLimits amd{
    65536, 65536, 1024, 64, 2147483647, 65535, 228, true, "gfx942:sramecc+:xnack-"};

// The plan using only the backend default profile (no architecture-specific rules).
Selection baseline(const DeviceLimits& device, const PassRequest& q) {
  const Profile& prof = device.amd
                            ? (device.warp == 32 ? profiles::rocm_wave32 : profiles::rocm_wave64)
                            : profiles::cuda_default;
  return select_pass(device, q, prof);
}

TEST(GpuPlanner, NativeCodeMatching) {
  // CUDA machine code runs on the same major version at an equal or higher minor version.
  EXPECT_TRUE(has_native_code("sm_80", "sm_80", false));
  EXPECT_TRUE(has_native_code("sm_80", "sm_86", false));
  EXPECT_FALSE(has_native_code("sm_86", "sm_80", false));
  EXPECT_FALSE(has_native_code("sm_80", "sm_90", false));
  EXPECT_TRUE(has_native_code("sm_100", "sm_103", false));
  EXPECT_FALSE(has_native_code("sm_90", "sm_100", false));
  // Arch-specific targets run only on their exact architecture, family targets like plain ones.
  EXPECT_TRUE(has_native_code("sm_90a", "sm_90", false));
  EXPECT_FALSE(has_native_code("sm_100a", "sm_103", false));
  EXPECT_TRUE(has_native_code("sm_100f", "sm_103", false));
  // Lists, and catalogs with PTX only (empty list).
  EXPECT_TRUE(has_native_code("sm_70,sm_90", "sm_90", false));
  EXPECT_FALSE(has_native_code("", "sm_90", false));
  // ROCm code objects run only on their exact architecture.
  EXPECT_TRUE(has_native_code("gfx90a,gfx942", "gfx942", true));
  EXPECT_FALSE(has_native_code("gfx90a", "gfx942", true));
  EXPECT_FALSE(has_native_code("gfx942", "gfx94", true));
  EXPECT_FALSE(has_native_code("", "gfx942", true));
}

TEST(GpuPlanner, ArchitectureAndBackendFallback) {
  EXPECT_EQ(amd.architecture(), "gfx942");
  PassRequest q{0, 314, 16, 4096, 64, 0, false, true};
  auto unknown = cuda;
  unknown.target = "sm_999";
  EXPECT_EQ(select_pass(unknown, q), baseline(cuda, q));
  EXPECT_EQ(select_pass(cuda, q).algorithm.length, 312);
  q.axis = 1;
  EXPECT_EQ(select_pass(cuda, q).algorithm.length, 729);
  EXPECT_NE(select_pass(unknown, q).algorithm.length, 729);
  q.forward = false;
  EXPECT_EQ(select_pass(cuda, q), select_pass(unknown, q));
  // The balanced radices belong to the gfx942 profile.
  q.n = 270;
  auto mi250 = amd;
  mi250.target = "gfx90a";
  EXPECT_EQ(select_pass(amd, q).stages.front().params.order.radix[0], 5);
  EXPECT_EQ(select_pass(mi250, q).stages.front().params.order.radix[0], 6);
  EXPECT_EQ(select_pass(cuda, q).stages.front().params.order.radix[0], 6);
}

// Warp-sized x rows run one per block only where they fill a 32-wide warp.
TEST(GpuPlanner, WarpWidth) {
  auto wave32 = amd;
  wave32.warp = 32;
  wave32.target = "gfx1100";
  EXPECT_EQ(resolve_profile(wave32).id, "rocm_wave32");
  EXPECT_EQ(resolve_profile(wave32).policy.warp, 32);
  // The two-stage policy of the sm_90 profile covers the length, but not that of the backend.
  auto generic = cuda;
  generic.target = "sm_80";
  PassRequest q{0, 256, 16, 4096, 1, 0, false, true};
  EXPECT_EQ(select_pass(generic, q).stages.front().params.threads, 32);
  EXPECT_EQ(select_pass(generic, q).stages.front().params.batch, 1);
  EXPECT_EQ(select_pass(wave32, q).stages.front().params.batch, 1);
  EXPECT_EQ(select_pass(amd, q).stages.front().params.batch, 4);
}

// A z pass with few sticks gives butterflies of a smaller radix their own threads, within a
// budget of threads in total that scales with the number of SMs or CUs. On AMD GPUs, so does a
// y pass with very few lines, within a fixed budget, and powers of two are included.
TEST(GpuPlanner, FewLineThreadsScaleWithDevice) {
  const PassRequest q{2, 96, 16, 897, 64, 0, true, false};
  // The sm_90 profile has measured entries for these lengths. Without a profile of its own, a
  // device uses the same policy and no entries.
  auto generic = cuda;
  generic.target = "sm_80";
  auto device = generic;
  EXPECT_EQ(select_pass(device, q).stages.front().params.threads, 48);
  device.multiprocessors = 33;
  EXPECT_EQ(select_pass(device, q).stages.front().params.threads, 16);
  device.multiprocessors = 8;
  EXPECT_EQ(select_pass(device, q).stages.front().params.threads, 12);
  // The balanced policy of the gfx942 profile already starts with many threads.
  EXPECT_EQ(select_pass(amd, q).stages.front().params.threads, 24);
  auto generic_amd = amd;
  generic_amd.target = "gfx90a";
  device = generic_amd;
  EXPECT_EQ(select_pass(device, q).stages.front().params.threads, 48);
  device.multiprocessors = 57;
  EXPECT_EQ(select_pass(device, q).stages.front().params.threads, 16);
  device.multiprocessors = 8;
  EXPECT_EQ(select_pass(device, q).stages.front().params.threads, 12);

  const PassRequest z32{2, 32, 16, 197, 64, 0, false, false};
  EXPECT_EQ(select_pass(generic, z32).stages.front().params.threads, 4);
  EXPECT_EQ(select_pass(generic_amd, z32).stages.front().params.threads, 8);

  PassRequest y{1, 32, 16, 17, 64, 0, false, false};
  EXPECT_EQ(select_pass(generic, y).stages.front().params.threads, 4);
  EXPECT_EQ(select_pass(generic_amd, y).stages.front().params.threads, 8);
  y.lines = 41;
  EXPECT_EQ(select_pass(generic_amd, y).stages.front().params.threads, 4);

  // AMD y-pass few-line options exceeding the fixed thread budget (320) are omitted from the
  // catalog and never selected.
  for (int n : {972, 1024}) {
    const auto p =
        defaults(PassRequest{1, n, 16, 10, 1, 0, false, true}, n, 1, n, profiles::rocm_wave64);
    EXPECT_EQ(few_line_option(profiles::rocm_wave64.policy, p, 1, n, 0), 0) << n;
  }
}

TEST(GpuPlanner, ArchitectureFamily) {
  EXPECT_EQ(architecture_family("sm_90"), std::make_pair(std::string_view("sm_9"), 0));
  EXPECT_EQ(architecture_family("sm_100"), std::make_pair(std::string_view("sm_10"), 0));
  EXPECT_EQ(architecture_family("gfx90a"), std::make_pair(std::string_view("gfx90"), 10));
  EXPECT_EQ(architecture_family("gfx1101"), std::make_pair(std::string_view("gfx110"), 1));
  EXPECT_EQ(architecture_family("gfx94x").second, -1);

  // A later revision of a profiled family inherits its profile; other families and earlier
  // revisions keep the backend default profile.
  PassRequest q{0, 262, 16, 4096, 64, 0, false, true};
  EXPECT_NE(select_pass(cuda, q), baseline(cuda, q));
  auto device = cuda;
  for (auto [target, expected_id] : {std::pair{"sm_90", "sm_90"},
                                     {"sm_92", "sm_90"},
                                     {"sm_9", "cuda_default"},
                                     {"sm_89", "cuda_default"},
                                     {"sm_100", "cuda_default"},
                                     {"sm_900", "cuda_default"}}) {
    device.target = target;
    const Profile& prof = resolve_profile(device);
    EXPECT_EQ(prof.id, expected_id) << target;
    const bool is_sm90 = std::string_view(expected_id) == "sm_90";
    EXPECT_EQ(select_pass(device, q), is_sm90 ? select_pass(cuda, q) : baseline(cuda, q)) << target;
  }

  auto amd_dev = amd;
  for (auto [target, warp, expected_id] :
       {std::tuple{"gfx942:sramecc+:xnack-", 64, "gfx942"}, std::tuple{"gfx943", 64, "gfx942"},
        std::tuple{"gfx90a", 64, "rocm_wave64"}, std::tuple{"gfx1030", 32, "rocm_wave32"},
        std::tuple{"gfx1100", 32, "rocm_wave32"}, std::tuple{"gfx1201", 32, "rocm_wave32"}}) {
    amd_dev.target = target;
    amd_dev.warp = warp;
    EXPECT_EQ(resolve_profile(amd_dev).id, expected_id) << target;
  }
}

TEST(GpuPlanner, ProfileOverride) {
  PassRequest q{0, 262, 16, 4096, 64, 0, false, true};
  Tuning override_base;
  override_base.profile = "cuda_default";
  auto sm80 = cuda;
  sm80.target = "sm_80";
  EXPECT_EQ(select_pass(cuda, q, &override_base), select_pass(sm80, q));
  EXPECT_EQ(select_pass(cuda, q, profiles::cuda_default), select_pass(sm80, q));
  EXPECT_NE(select_pass(cuda, q, &override_base), select_pass(cuda, q));

  // Direct Profile overload also supports synthetic/unregistered profiles for isolated testing.
  Profile no_bank_pad = profiles::cuda_default;
  no_bank_pad.id = "custom_no_pad";
  no_bank_pad.policy.pad_fp64_bank_conflicts = false;
  const PassRequest q96{0, 96, 16, 4096, 64, 0, false, true};
  EXPECT_GT(select_pass(cuda, q96, profiles::cuda_default).stages.front().params.stride, 96);
  EXPECT_EQ(select_pass(cuda, q96, no_bank_pad).stages.front().params.stride, 96);

  Tuning unknown;
  unknown.profile = "does_not_exist";
  EXPECT_THROW((void)select_pass(cuda, q, &unknown), spfft::InputError);
}

// Every table entry must be reachable and must plan successfully for each pass it matches.
TEST(GpuPlanner, RuleTables) {
  // Requests a match accepts, over all unconstrained fields and both ends of the line range.
  const auto requests = [](const DeviceLimits& device, const PassMatch& m) {
    std::vector<PassRequest> result;
    const long long scale = m.per_multiprocessor ? device.multiprocessors : 1;
    const int low = int(std::min<long long>(std::max(1LL, m.min_lines * scale), INT_MAX));
    const int high = int(std::min<long long>(m.max_lines * scale, 1 << 16));
    std::vector<int> lengths;
    if (m.n != any) {
      lengths.push_back(m.n);
    } else {
      for (int n = 1; n <= 2048; ++n) lengths.push_back(n);
    }
    for (int n : lengths)
      for (int axis : {0, 1, 2})
        for (int bytes : {8, 16})
          for (int forward : {0, 1})
            for (int real : {0, 1})
              for (int lines : {low, std::max(low, high)}) {
                PassRequest q{axis, n, bytes, lines, 64, 0, bool(real), bool(forward)};
                if (m(device, q)) result.push_back(q);
              }
    return result;
  };

  for (const Profile* p : all_profiles()) {
    const auto reg = std::find_if(registered_profiles().begin(), registered_profiles().end(),
                                  [p](const ProfileRegistration& r) { return r.profile == p; });
    ASSERT_NE(reg, registered_profiles().end()) << p->id;
    auto device = reg->vendor == Vendor::Rocm ? amd : cuda;
    device.warp = p->policy.warp;
    if (reg->kind == MatchKind::Exact || reg->kind == MatchKind::Family) {
      device.target = std::string(reg->pattern);
    } else if (reg->kind == MatchKind::Prefix) {
      device.target = std::string(reg->pattern) + "00";
    } else {
      device.target = reg->vendor == Vendor::Rocm ? "gfx000" : "sm_00";
    }
    ASSERT_EQ(&resolve_profile(device), p) << p->id;
    const auto name = p->id;
    std::vector<RadixOrder> orders(p->orders.begin(), p->orders.end());
    orders.insert(orders.end(), p->direct_orders.begin(), p->direct_orders.end());
    for (const auto& order : orders) {
      int product = 1;
      for (int r : order.radices) {
        EXPECT_TRUE(r >= 2 && r <= 31) << name << " order " << order.n;
        product *= r;
      }
      EXPECT_EQ(product, order.n) << name;
    }
    for (const auto& entry : p->algorithms) {
      EXPECT_NE(entry.match.n, any) << name;
      bool reached = false;
      for (const auto& q : requests(device, entry.match)) {
        reached |= find_entry(p->algorithms, device, q) == &entry;
        EXPECT_NO_THROW(select_pass(device, q)) << name << " n=" << q.n;
      }
      EXPECT_TRUE(reached) << name << " algorithm entry n=" << entry.match.n;
    }
    for (const auto& entry : p->parameters) {
      bool reached = false;
      for (const auto& q : requests(device, entry.match)) {
        // The rule applies only where planning resolves the stage it names.
        Selection s{};
        ASSERT_NO_THROW(s = select_pass(device, q)) << name << " n=" << q.n;
        for (const auto& stage : s.stages)
          reached |= find_entry(p->parameters, device, q, s, stage.length) == &entry;
      }
      EXPECT_TRUE(reached) << name << " parameter entry for stage " << entry.stage.stage;
    }
  }
}

// Every precompiled length resolves to a catalog configuration on profiled architectures and
// baseline devices (including wave32 RDNA), with few or many lines, so these passes need no
// runtime compilation.
TEST(GpuPlanner, CatalogCoversPlans) {
  auto sm80 = cuda;
  sm80.target = "sm_80";
  auto mi250 = amd;
  mi250.target = "gfx90a";
  auto rdna = amd;
  rdna.warp = 32;
  rdna.target = "gfx1100";
  std::vector<int> lengths(aot_lengths.begin(), aot_lengths.end());
  // The gfx942 entries for 527 ask for more FP64 lines than fit in shared memory.
  lengths.push_back(527);
  for (const auto& device : {cuda, amd, sm80, mi250, rdna}) {
    const Profile& profile = resolve_profile(device);
    for (int n : lengths)
      for (int axis : {0, 1, 2})
        for (int bytes : {8, 16})
          for (bool forward : {false, true})
            for (bool real : {false, true})
              for (int lines : {10, 1000, 100000}) {
                const PassRequest q{axis, n, bytes, lines, 64, 0, real, forward};
                const auto s = select_pass(device, q);
                const auto key = direct_kernel_key(q, s);
                if (!key) continue;
                // Only complex y and forward z kernels serve both C2C and R2C plans.
                const bool shared_r2c = !key->real && (axis == 1 || (axis == 2 && forward));
                bool found = false;
                for (bool plan_real : {false, true}) {
                  if (key->real ? !plan_real : (!shared_r2c && plan_real)) continue;
                  auto c = q;
                  c.real = plan_real;
                  for (int v = 0; v < 1 + line_thread_options(profile.policy, axis); ++v)
                    found |= resolve_direct_parameters(profile, c, s.n, v) == key->params;
                }
                EXPECT_TRUE(found)
                    << device.target << " (" << profile.id << ") n=" << n << " axis=" << axis
                    << " bytes=" << bytes << " forward=" << forward << " real=" << real
                    << " lines=" << lines;
              }
  }
}

// The sm_90 policies for direct FFTs, on lengths without entries of their own.
TEST(GpuPlanner, DirectPolicies) {
  const auto params = [](int axis, int n, bool real, bool forward, const DeviceLimits& dev) {
    return select_pass(dev, PassRequest{axis, n, 16, 8000, 1, 0, real, forward})
        .stages.front()
        .params;
  };
  const auto order = [](const Parameters& p) {
    return std::vector<int>(p.order.radix, p.order.radix + p.order.count);
  };
  using Order = std::vector<int>;
  auto generic = cuda;
  generic.target = "sm_80";

  // Two stages: a thread per butterfly of the smaller radix, the wider one last in backward
  // passes. Real x keeps the forward order.
  const auto two = params(1, 84, false, true, cuda);
  EXPECT_EQ(order(two), (Order{12, 7}));
  EXPECT_EQ(two.threads, 12);
  EXPECT_EQ(two.batch, 8);
  EXPECT_EQ(order(params(1, 84, false, false, cuda)), (Order{7, 12}));
  EXPECT_EQ(order(params(0, 168, true, false, cuda)), (Order{12, 7}));
  EXPECT_EQ(order(params(1, 84, false, true, generic)).size(), 3u);

  // Backward z passes of real transforms keep three small radices, but not a radix of 11 or 13.
  EXPECT_EQ(order(params(2, 84, true, false, cuda)).size(), 3u);
  EXPECT_EQ(order(params(2, 84, false, false, cuda)), (Order{7, 12}));
  EXPECT_EQ(order(params(2, 110, true, false, cuda)), (Order{10, 11}));

  // Lengths with a radix order of their own do not use the policy.
  EXPECT_EQ(order(params(1, 75, false, true, cuda)), (Order{5, 3, 5}));

  // A radix of 17 or more goes last in backward passes below length 100.
  EXPECT_EQ(order(params(1, 57, false, true, cuda)), (Order{19, 3}));
  EXPECT_EQ(order(params(1, 57, false, false, cuda)), (Order{3, 19}));
  EXPECT_EQ(order(params(1, 57, false, false, generic)), (Order{19, 3}));

  // Whole warps with a radix of 11 or more.
  const auto partial = params(1, 145, false, true, generic);
  const auto whole = params(1, 145, false, true, cuda);
  EXPECT_NE(partial.threads * partial.batch % cuda.warp, 0);
  EXPECT_EQ(whole.threads * whole.batch % cuda.warp, 0);

  // Single-radix x passes.
  EXPECT_EQ(params(0, 13, false, true, cuda).batch, 16);
  EXPECT_GT(params(0, 13, false, true, generic).batch, 16);
}

// The gfx942 policies: balanced radices, and the choice between Rader and Bluestein.
TEST(GpuPlanner, BalancedPolicies) {
  using Order = std::vector<int>;
  const auto list = [](const Radices& r) { return Order(r.begin(), r.end()); };
  EXPECT_EQ(list(balanced_radices(512, 8)), (Order{8, 8, 8}));
  EXPECT_EQ(list(balanced_radices(120, 8)), (Order{4, 5, 6}));
  EXPECT_EQ(list(balanced_radices(810, 10)), (Order{9, 9, 10}));
  EXPECT_EQ(list(balanced_radices(494, 10)), (Order{2, 13, 19}));
  for (int n = 2; n <= 2048; ++n) {
    if (Factors(n).remainder != 1) continue;
    int product = 1;
    for (int r : balanced_radices(n, 8)) product *= r;
    ASSERT_EQ(product, n);
  }

  const auto params = [](int axis, int n, int bytes, bool forward) {
    return select_pass(amd, PassRequest{axis, n, bytes, 100000, 1, 0, false, forward})
        .stages.front()
        .params;
  };
  const auto order = [](const Parameters& p) {
    return Order(p.order.radix, p.order.radix + p.order.count);
  };
  // The wider of two radices comes first in forward y and z, and last in forward complex x.
  EXPECT_EQ(order(params(1, 48, 16, true)), (Order{8, 6}));
  EXPECT_EQ(order(params(1, 48, 16, false)), (Order{6, 8}));
  EXPECT_EQ(order(params(0, 48, 16, true)), (Order{6, 8}));
  EXPECT_EQ(order(params(0, 48, 16, false)), (Order{8, 6}));
  // Rows of 128 bytes in y and z, with one thread per butterfly of the smallest radix.
  const auto y = params(1, 120, 16, true);
  EXPECT_EQ(order(y), (Order{4, 6, 5}));
  EXPECT_EQ(y.threads, 30);
  EXPECT_EQ(y.batch, 8);
  EXPECT_EQ(params(1, 120, 8, true).batch, 16);

  // FP64 tiles with a radix of 23 or more limit the threads per block to avoid register spills.
  for (const auto& [n, limit] : {std::pair{575, 768}, std::pair{580, 512}, std::pair{775, 512}}) {
    for (int axis : {1, 2}) {
      for (bool forward : {false, true}) {
        const auto p = params(axis, n, 16, forward);
        EXPECT_LE(p.threads * p.batch, limit) << n;
        EXPECT_GT(p.threads * (p.batch + 1), limit) << n;
        if (axis == 1) {  // no limit in FP32
          const auto f = params(axis, n, 8, forward);
          EXPECT_GT(f.threads * f.batch, limit) << n;
        }
      }
    }
  }

  // Short Rader tiles use more threads than one per butterfly of their order.
  EXPECT_EQ(params(2, 37, 16, true).threads, 18);  // 36 = 6 x 6
  EXPECT_EQ(params(2, 37, 16, true).batch, 8);
  EXPECT_EQ(params(0, 41, 16, false).threads, 24);  // 40 = 5 x 8
  EXPECT_EQ(params(1, 74, 8, true).threads, 24);    // two subtransforms of 36, not in x
  EXPECT_EQ(params(0, 74, 8, true).threads, 12);
  EXPECT_EQ(params(0, 61, 16, true).threads, 20);  // 60 = 3 x 4 x 5
  EXPECT_EQ(params(1, 71, 16, true).threads, 35);  // 70 = 2 x 5 x 7, not in x
  EXPECT_EQ(params(0, 71, 16, true).threads, 14);
  EXPECT_EQ(params(1, 193, 16, true).threads, 48);  // 192 = 4 x 6 x 8
  EXPECT_EQ(params(1, 386, 16, true).threads, 64);  // two subtransforms of 192
  EXPECT_EQ(params(1, 197, 16, true).threads, 28);  // 196 = 4 x 7 x 7, a larger step

  // Few lines raise the thread count, and the rows per block follow from it.
  const auto few = select_pass(amd, PassRequest{2, 62, 16, 99, 64, 0, false, true});
  EXPECT_EQ(few.stages.front().params.threads, 31);
  EXPECT_EQ(few.stages.front().params.batch, 8);

  // Rader if the prime factors of P - 1 are small enough, Bluestein with a listed length otherwise.
  const auto algorithm = [](const DeviceLimits& dev, int n) {
    return select_pass(dev, PassRequest{1, n, 16, 100000, 1, 0, false, true}).algorithm;
  };
  EXPECT_EQ(algorithm(amd, 157).length, 156);  // 156 = 12 x 13
  EXPECT_NE(algorithm(amd, 157).generator, 0);
  EXPECT_EQ(algorithm(amd, 167), (Algorithm{336}));  // 166 = 2 x 83
  EXPECT_EQ(algorithm(amd, 47), (Algorithm{96}));    // below the first listed length
  for (int m : resolve_profile(amd).paddings) EXPECT_EQ(Factors(m).remainder, 1) << m;
}

// The parameter entry from docs/concepts/gpu-tuning.md.
TEST(GpuPlanner, ParameterEntry) {
  const ParameterEntry table[] = {{{.n = 270, .axis = 0, .bytes = 16, .forward = 1, .real = 0},
                                   {.length = 270, .split = 1, .stage = 270},
                                   {.order = {5, 6, 3, 3}}}};
  Tuning tuning;
  tuning.parameters = [&](const auto& dev, const auto& q, const auto& s, int stage) {
    const auto* e = find_entry(table, dev, q, s, stage);
    return e ? e->rule : parameter_rule(dev, q, s, stage);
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
  // Profile rules are reduced to fit the device; exact benchmark overrides fail instead.
  params.batch = 1024;
  const auto reduced = select_pass(cuda, q, &tuning).stages.front().params;
  EXPECT_LT(reduced.batch, 1024);
  EXPECT_LE(reduced.batch * reduced.threads, cuda.threads);
  params.exact = true;
  EXPECT_THROW(select_pass(cuda, q, &tuning), spfft::InputError);
  params.exact = false;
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
            const PassRequest q{axis, n, bytes, 257, 1, 0, false, forward};
            auto s = select_pass(dev, q);
            EXPECT_EQ(s.multi, s.stages.size() > 1);
            // The planner's own choice, where no profile rule or policy overrides it.
            if (n == 94 && !dev.amd && algorithm_rule(dev, q).method == Method::Automatic) {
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
