/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../common/benchmark.hpp"
#include "cuvs_cluster_bench_param_parser.h"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace cuvs::bench::cluster {

template <typename T>
auto create_algo(const std::string& name, const nlohmann::json& param, const raft::resources& res)
  -> std::unique_ptr<algo<T>>
{
  if (name == "cuvs_kmeans") {
    if constexpr (std::is_same_v<T, float>) {
      cuvs_kmeans::param_type p;
      parse_param(param, p);
      return std::make_unique<cuvs_kmeans>(res, p);
    } else {
      throw std::runtime_error("cuvs_kmeans supports only dtype 'float'");
    }
  }
  if (name == "cuvs_kmeans_balanced") {
    typename cuvs_kmeans_balanced<T>::param_type p;
    parse_param(param, p);
    return std::make_unique<cuvs_kmeans_balanced<T>>(res, p, param.at("n_clusters").get<int64_t>());
  }
  if (name == "cuvs_superkmeans") {
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
      typename cuvs_superkmeans<T>::param_type p;
      parse_param(param, p);
      const auto n_clusters = param.at("n_clusters").get<int64_t>();
      if (n_clusters <= 256) {
        throw std::invalid_argument("cuvs_superkmeans requires more than 256 clusters");
      }
      return std::make_unique<cuvs_superkmeans<T>>(res, p, n_clusters);
    } else {
      throw std::invalid_argument("cuvs_superkmeans supports only dtypes 'float' and 'half'");
    }
  }
  throw std::runtime_error("invalid algo: '" + name + "'");
}

}  // namespace cuvs::bench::cluster

int main(int argc, char** argv) { return cuvs::bench::cluster::run_main(argc, argv); }
