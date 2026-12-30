/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/util/cudart_utils.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace cuvs::cluster_test {

/**
 * @brief Host-side Adjusted Rand Index (Hubert & Arabie 1985) matching
 *        `raft::stats::adjusted_rand_index` without compiling device histogram kernels.
 */
template <typename T>
double adjusted_rand_index(const T* first_cluster_array,
                           const T* second_cluster_array,
                           int64_t size,
                           cudaStream_t stream)
{
  if (size < 2) { return 1.0; }

  const auto n = static_cast<std::size_t>(size);
  std::vector<T> h_first(n);
  std::vector<T> h_second(n);
  raft::update_host(h_first.data(), first_cluster_array, n, stream);
  raft::update_host(h_second.data(), second_cluster_array, n, stream);
  RAFT_CUDA_TRY(cudaStreamSynchronize(stream));

  std::unordered_map<T, std::size_t> map_first;
  std::unordered_map<T, std::size_t> map_second;
  std::vector<std::size_t> idx_first(n);
  std::vector<std::size_t> idx_second(n);

  for (std::size_t i = 0; i < n; ++i) {
    auto [it1, ins1] = map_first.emplace(h_first[i], map_first.size());
    idx_first[i]     = it1->second;
    auto [it2, ins2] = map_second.emplace(h_second[i], map_second.size());
    idx_second[i]    = it2->second;
  }

  const std::size_t n_first  = map_first.size();
  const std::size_t n_second = map_second.size();
  if (n_first == n_second && (n_first == 1 || static_cast<int64_t>(n_first) == size)) {
    return 1.0;
  }

  std::vector<int64_t> row_sums(n_first, 0);
  std::vector<int64_t> col_sums(n_second, 0);
  auto comb2 = [](int64_t v) -> double {
    return static_cast<double>(v) * static_cast<double>(v - 1) * 0.5;
  };

  double sum_comb_c = 0.0;
  if (n_first <= (std::size_t{1} << 20) / std::max<std::size_t>(n_second, 1)) {
    std::vector<int64_t> contingency(n_first * n_second, 0);
    for (std::size_t i = 0; i < n; ++i) {
      ++contingency[idx_first[i] * n_second + idx_second[i]];
      ++row_sums[idx_first[i]];
      ++col_sums[idx_second[i]];
    }
    for (int64_t c : contingency) {
      if (c > 1) { sum_comb_c += comb2(c); }
    }
  } else {
    std::unordered_map<std::uint64_t, int64_t> contingency;
    contingency.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
      const std::uint64_t key = (static_cast<std::uint64_t>(idx_first[i]) << 32) |
                                static_cast<std::uint64_t>(idx_second[i]);
      ++contingency[key];
      ++row_sums[idx_first[i]];
      ++col_sums[idx_second[i]];
    }
    for (const auto& [k, c] : contingency) {
      if (c > 1) { sum_comb_c += comb2(c); }
    }
  }

  double sum_comb_a = 0.0;
  for (int64_t r : row_sums) {
    if (r > 1) { sum_comb_a += comb2(r); }
  }
  double sum_comb_b = 0.0;
  for (int64_t c : col_sums) {
    if (c > 1) { sum_comb_b += comb2(c); }
  }

  const double n_choose_two   = comb2(size);
  const double expected_index = (sum_comb_a * sum_comb_b) / n_choose_two;
  const double max_index      = 0.5 * (sum_comb_a + sum_comb_b);
  const double denom          = max_index - expected_index;
  if (denom == 0.0) { return (sum_comb_c == expected_index) ? 1.0 : 0.0; }
  return (sum_comb_c - expected_index) / denom;
}

}  // namespace cuvs::cluster_test
