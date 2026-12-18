// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <charconv>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include "spfft/access.hpp"
#include "spfft/gpu/tuning/profiles.hpp"
#include "spfft/options_impl.hpp"

namespace spfft_bench {
// SPFFT_BENCH_TUNE is read only by the v2 GPU benchmark. An empty value traces the
// normal policies with GPU event timing. An unset variable preserves ordinary timing.
// Example: axis=x,forward,rader,batch=4 pins a decomposition and a launch parameter.
// The default scope is x in both directions. The rtc switch applies to the entire plan.
// See docs/concepts/gpu-tuning.md for the full syntax, constraints and JSON fields.
inline void tune(spfft::Options& options) {
  using namespace spfft::detail::gpu_fft;
  const char* input = std::getenv("SPFFT_BENCH_TUNE");
  if (!input) return;
  auto tuning = std::make_shared<Tuning>();
  ParameterRule params;
  AlgorithmRule algo;
  int axis = 0, direction = -1;
  std::set<std::string> seen;
  std::istringstream fields(input);
  for (std::string item; std::getline(fields, item, ',');) {
    const auto pos = item.find('=');
    const auto key = item.substr(0, pos);
    const auto value = item.substr(pos + 1);
    auto group = key;
    if (key == "rader" || key == "bluestein" || key == "full" || key == "parts") group = "method";
    if (key == "forward" || key == "backward") group = "direction";
    if (key == "unpair") group = "pair";
    if (key == "unpad") group = "pad";
    if (!seen.insert(group).second)
      throw std::invalid_argument("Conflicting tuning option " + item);
    auto number = [](const std::string& s) {
      int n;
      const auto end = s.data() + s.size();
      auto [ptr, err] = std::from_chars(s.data(), end, n);
      if (err != std::errc{} || ptr != end || n <= 0)
        throw std::invalid_argument("Expected a positive tuning value");
      return n;
    };
    if (item == "rtc")
      tuning->force_rtc = true;
    else if (item == "forward")
      direction = 1;
    else if (item == "backward")
      direction = 0;
    else if (item == "rader")
      algo.method = Method::Rader;
    else if (item == "full")
      algo.method = Method::Full;
    else if (item == "pair" || item == "unpair")
      params.pair = item == "pair";
    else if (item == "pad" || item == "unpad")
      params.pad = item == "pad";
    else if (key == "axis" && value.size() == 1 && value[0] >= 'x' && value[0] <= 'z')
      axis = value[0] - 'x';
    else if (key == "threads")
      params.threads = number(value);
    else if (key == "batch")
      params.batch = number(value);
    else if (key == "bluestein") {
      algo.method = Method::Bluestein;
      algo.padding = number(value);
    } else if (key == "split")
      algo.split = number(value);
    else if (key == "order" || key == "outer" || key == "parts") {
      if (key == "parts") algo.method = Method::Multi;
      auto& list = key == "parts" ? algo.parts : key == "outer" ? params.outer : params.order;
      if (value.empty() || value.back() == 'x') throw std::invalid_argument("Invalid tuning order");
      std::istringstream values(value);
      for (std::string v; std::getline(values, v, 'x');) list.push_back(number(v));

    } else
      throw std::invalid_argument("Unknown tuning option " + item);
  }
  if (algo.split != 1 && algo.method != Method::Bluestein)
    throw std::invalid_argument("split requires bluestein");
  auto matches = [=](const PassRequest& q) {
    return axis == q.axis && (direction < 0 || q.forward == direction);
  };
  // Install only the requested callbacks. Unmatched passes retain their profile.
  // A matching parameter rule applies to every stage, with omitted fields supplied
  // by the baseline geometry and radix order in the planner.
  if (algo.method != Method::Automatic)
    tuning->algorithm = [=](const auto& dev, const auto& q) {
      return matches(q) ? algo : algorithm_rule(dev, q);
    };
  const bool modified = params.threads || params.batch || params.pad || params.pair ||
                        !params.order.empty() || !params.outer.empty();
  if (modified)
    tuning->parameters = [=](const auto& dev, const auto& q, const auto& a, int r) {
      return matches(q) ? params : parameter_rule(dev, q, a, r);
    };
  tuning->trace = [matches, algo, modified](const DeviceLimits& dev, const PassRequest& q,
                                            const Selection& s, bool aot) {
    const auto* entry = find_profile(dev);
    const auto rules = entry ? entry->profile : Profile{};
    const bool pinned = matches(q) && algo.method != Method::Automatic;
    const auto source = pinned                                               ? "benchmark"
                        : rules.algorithm && rules.algorithm(dev, q)         ? "architecture"
                        : algorithm_rule(dev, q).method != Method::Automatic ? "backend"
                                                                             : "default";
    for (const auto& stage : s.stages) {
      const auto& p = stage.params;
      auto order = [](const Factors& f) {
        std::string out;
        for (int i = 0; i < f.count; ++i) out += (i ? "x" : "") + std::to_string(f.radix[i]);
        return out;
      };
      std::ostringstream record;
      record << "{\"target\":\"" << dev.target << "\",\"profile\":\""
             << (entry ? entry->architecture : std::string_view{})
             << "\",\"policy\":1,\"axis\":" << q.axis << ",\"algorithm_rule\":\"" << source << "\""
             << ",\"parameter_rule\":\""
             << (matches(q) && modified ? "benchmark"
                 : rules.parameters && rules.parameters(dev, q, s.algorithm, stage.length)
                     ? "architecture"
                     : "backend")
             << "\""
             << ",\"forward\":" << q.forward << ",\"bytes\":" << q.bytes << ",\"real\":" << q.real
             << ",\"n\":" << q.n << ",\"lines\":" << q.lines << ",\"band\":" << q.band
             << ",\"fft\":" << s.n << ",\"length\":" << s.algorithm.length
             << ",\"split\":" << s.algorithm.radix << ",\"stage\":" << stage.length
             << ",\"paired\":" << s.paired << ",\"threads\":" << p.threads
             << ",\"batch\":" << p.batch << ",\"stride\":" << p.stride << ",\"order\":\""
             << order(p.order) << "\",\"outer\":\"" << order(p.outer)
             << "\",\"shared\":" << stage.shared
             << ",\"scratch_bytes\":" << s.scratch_elements * q.bytes << ",\"warp\":" << dev.warp
             << ",\"multiprocessors\":" << dev.multiprocessors << ",\"compiler\":\"" << __VERSION__
             << "\""
             << ",\"aot\":" << aot << "}\n";
      std::cerr << record.str();
    }
  };
  spfft::detail::Access::impl(options).gpu.tuning = std::move(tuning);
}
}  // namespace spfft_bench
