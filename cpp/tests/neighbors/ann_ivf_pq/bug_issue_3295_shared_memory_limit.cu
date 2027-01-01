/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/ivf_pq.hpp>

#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/random/rng.cuh>

#include <cstdint>
#include <exception>
#include <string>
#include <thread>
#include <vector>

namespace cuvs::neighbors::ivf_pq {

/**
 * Regression test for issue #3295: the search caches its launch configurations, and all of them
 * share the dynamic shared memory limit of the kernel. Selecting a configuration for a smaller
 * dimension must not lower that limit for the cached ones.
 */
class ivf_pq_shared_memory_limit_test : public ::testing::Test {
 protected:
  constexpr static int64_t n_rows    = 512;
  constexpr static int64_t n_queries = 5;
  constexpr static int64_t k         = 12;

  auto build_index(int64_t dim) -> index<int64_t>
  {
    auto dataset = raft::make_device_matrix<float, int64_t>(handle, n_rows, dim);
    raft::random::RngState rng(1234ULL);
    raft::random::uniform(handle, rng, dataset.data_handle(), dataset.size(), 0.1f, 1.0f);
    index_params params;
    params.metric  = cuvs::distance::DistanceType::InnerProduct;
    params.n_lists = 8;
    params.pq_dim  = 8;
    params.pq_bits = 8;
    return build(handle, params, raft::make_const_mdspan(dataset.view()));
  }

  static auto search_index(raft::resources const& res, const index<int64_t>& idx)
    -> std::vector<float>
  {
    auto queries   = raft::make_device_matrix<float, int64_t>(res, n_queries, idx.dim());
    auto neighbors = raft::make_device_matrix<int64_t, int64_t>(res, n_queries, k);
    auto distances = raft::make_device_matrix<float, int64_t>(res, n_queries, k);
    raft::random::RngState rng(4321ULL);
    raft::random::uniform(res, rng, queries.data_handle(), queries.size(), 0.1f, 1.0f);
    search_params params;
    params.n_probes = 2;
    search(res,
           params,
           idx,
           raft::make_const_mdspan(queries.view()),
           neighbors.view(),
           distances.view());
    std::vector<float> result(distances.size());
    raft::copy(
      result.data(), distances.data_handle(), result.size(), raft::resource::get_cuda_stream(res));
    raft::resource::sync_stream(res);
    return result;
  }

  raft::resources handle;
};

TEST_F(ivf_pq_shared_memory_limit_test, ReuseCachedLaunch)
{
  auto large = build_index(64);
  auto small = build_index(32);

  auto expected = search_index(handle, large);
  search_index(handle, small);
  EXPECT_EQ(expected, search_index(handle, large));
}

TEST_F(ivf_pq_shared_memory_limit_test, ConcurrentSearch)
{
  std::vector<index<int64_t>> indexes;
  for (int64_t dim : {32, 64, 96, 128}) {
    indexes.push_back(build_index(dim));
  }
  raft::resource::sync_stream(handle);

  std::vector<std::string> errors(indexes.size());
  std::vector<std::thread> threads;
  for (size_t t = 0; t < indexes.size(); t++) {
    threads.emplace_back([&, t]() {
      try {
        for (int i = 0; i < 50; i++) {
          // New resources have an empty cache, so every search selects its configuration again.
          raft::resources res;
          search_index(res, indexes[t]);
          search_index(res, indexes[t]);
        }
      } catch (const std::exception& e) {
        errors[t] = e.what();
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  for (const auto& error : errors) {
    EXPECT_TRUE(error.empty()) << error;
  }
}

}  // namespace cuvs::neighbors::ivf_pq
