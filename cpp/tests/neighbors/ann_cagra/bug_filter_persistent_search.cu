/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include "../cagra_padded_build_helpers.cuh"

#include <cuvs/core/bitset.hpp>
#include <cuvs/neighbors/cagra.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/random/rng.cuh>
#include <raft/util/cudart_utils.hpp>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

namespace cuvs::neighbors::cagra {

/**
 * Persistent search must apply a bitset filter.
 *
 * The persistent kernel receives the filter payload once, in its launch parameters, and serves
 * searches from it until it exits; the other search kernels receive it on every launch.
 */
TEST(AnnCagraFilterPersistentSearch, ReturnsOnlyAllowedRows)
{
  constexpr int64_t n_rows    = 2000;
  constexpr int64_t n_removed = 1000;
  constexpr int64_t dim       = 16;
  constexpr int64_t n_queries = 10;
  constexpr int64_t k         = 10;

  raft::resources res;
  auto stream = raft::resource::get_cuda_stream(res);
  raft::random::RngState rng(1234ULL);
  auto dataset = raft::make_device_matrix<float, int64_t>(res, n_rows, dim);
  auto queries = raft::make_device_matrix<float, int64_t>(res, n_queries, dim);
  raft::random::uniform(res, rng, dataset.data_handle(), dataset.size(), 0.0f, 1.0f);
  raft::random::uniform(res, rng, queries.data_handle(), queries.size(), 0.0f, 1.0f);

  cuvs::neighbors::test::padded_device_matrix_for_cagra<float> padded(
    res, raft::make_const_mdspan(dataset.view()));
  auto index = cagra::build(res, cagra::index_params{}, padded.view);

  // Filter out the first n_removed rows.
  std::vector<int64_t> removed(n_removed);
  std::iota(removed.begin(), removed.end(), 0);
  auto removed_device = raft::make_device_vector<int64_t, int64_t>(res, n_removed);
  raft::update_device(removed_device.data_handle(), removed.data(), n_removed, stream);
  cuvs::core::bitset<std::uint32_t, int64_t> allowed(res, removed_device.view(), n_rows);

  cagra::search_params params;
  params.algo                = search_algo::SINGLE_CTA;
  params.persistent          = true;
  params.persistent_lifetime = 0.5f;
  auto neighbors             = raft::make_device_matrix<int64_t, int64_t>(res, n_queries, k);
  auto distances             = raft::make_device_matrix<float, int64_t>(res, n_queries, k);
  cagra::search(res,
                params,
                index,
                raft::make_const_mdspan(queries.view()),
                neighbors.view(),
                distances.view(),
                cuvs::neighbors::filtering::bitset_filter(allowed.view()));

  std::vector<int64_t> neighbors_host(n_queries * k);
  raft::update_host(neighbors_host.data(), neighbors.data_handle(), neighbors_host.size(), stream);
  raft::resource::sync_stream(res);
  const auto num_disallowed =
    std::count_if(neighbors_host.begin(), neighbors_host.end(), [](int64_t id) {
      return id < n_removed || id >= n_rows;
    });
  EXPECT_EQ(num_disallowed, 0);
}

}  // namespace cuvs::neighbors::cagra
