/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../common/ann_types.hpp"
#include "cuvs_ann_bench_param_parser.h"
#include "cuvs_directional_wrapper.h"

#include <cuvs/preprocessing/quantize/rabitq.hpp>

#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace cuvs::bench {

template <typename T>
void parse_directional_build_param(const nlohmann::json& conf,
                                   typename cuvs_directional<T>::build_param& param)
{
  // graph_degree, intermediate_graph_degree, graph_build_algo, ... configure the CAGRA graph.
  ::parse_build_param<T, uint32_t>(conf, param.cagra);

  auto& p = param.directional;
  if (conf.contains("k_ranks")) { p.k_ranks = conf.at("k_ranks"); }
  if (conf.contains("rotator")) {
    const std::string rotator = conf.at("rotator");
    if (rotator == "fht_kac") {
      p.rotator = cuvs::preprocessing::quantize::rabitq::rotator_kind::fht_kac;
    } else if (rotator == "matmul") {
      p.rotator = cuvs::preprocessing::quantize::rabitq::rotator_kind::matmul;
    } else {
      throw std::runtime_error("cuvs_directional: rotator must be 'fht_kac' or 'matmul', got '" +
                               rotator + "'");
    }
  }
  if (conf.contains("seed")) { p.seed = conf.at("seed"); }
  if (conf.contains("max_batch_size")) { p.max_batch_size = conf.at("max_batch_size"); }
  if (conf.contains("index_memory_type")) {
    const std::string mem = conf.at("index_memory_type");
    if (mem == "device") {
      p.memory_type = raft::memory_type::device;
    } else if (mem == "pinned") {
      p.memory_type = raft::memory_type::pinned;
    } else {
      throw std::runtime_error(
        "cuvs_directional: index_memory_type must be 'device' or 'pinned', got '" + mem + "'");
    }
  }
}

template <typename T>
void parse_directional_search_param(const nlohmann::json& conf,
                                    typename cuvs_directional<T>::search_param& param)
{
  param.p.beam_width = conf.at("beam_width");
  if (conf.contains("rerank")) { param.p.rerank = conf.at("rerank"); }
  if (conf.contains("adaptive_gamma")) { param.p.adaptive_gamma = conf.at("adaptive_gamma"); }
  if (conf.contains("max_iterations")) { param.p.max_iterations = conf.at("max_iterations"); }
}

template <typename T>
auto create_algo(const std::string& algo_name,
                 const std::string& distance,
                 int dim,
                 const nlohmann::json& conf) -> std::unique_ptr<cuvs::bench::algo<T>>
{
  [[maybe_unused]] cuvs::bench::Metric metric = parse_metric(distance);
  std::unique_ptr<cuvs::bench::algo<T>> a;

  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
    if (algo_name == "cuvs_directional") {
      typename cuvs_directional<T>::build_param param;
      parse_directional_build_param<T>(conf, param);
      a = std::make_unique<cuvs_directional<T>>(metric, dim, param);
    }
  }

  if (!a) { throw std::runtime_error("invalid algo: '" + algo_name + "'"); }
  return a;
}

template <typename T>
auto create_search_param(const std::string& algo_name, const nlohmann::json& conf)
  -> std::unique_ptr<typename cuvs::bench::algo<T>::search_param>
{
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
    if (algo_name == "cuvs_directional") {
      auto param = std::make_unique<typename cuvs_directional<T>::search_param>();
      parse_directional_search_param<T>(conf, *param);
      return param;
    }
  }

  throw std::runtime_error("invalid algo: '" + algo_name + "'");
}

}  // namespace cuvs::bench

REGISTER_ALGO_INSTANCE(float);
REGISTER_ALGO_INSTANCE(half);

#ifdef ANN_BENCH_BUILD_MAIN
#include "../common/benchmark.hpp"
/*
[NOTE] Dear developer,

Please don't modify the content of the `main` function; this will make the behavior of the benchmark
executable differ depending on the cmake flags and will complicate the debugging. In particular,
don't try to setup an RMM memory resource here; it will anyway be modified by the memory resource
set on per-algorithm basis. For example, see `cuvs/cuvs_ann_bench_utils.h`.
*/
int main(int argc, char** argv) { return cuvs::bench::run_main(argc, argv); }
#endif
