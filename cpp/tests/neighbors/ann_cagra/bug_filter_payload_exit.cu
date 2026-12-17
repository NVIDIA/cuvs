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

#include <rmm/cuda_stream.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <vector>

namespace cuvs::neighbors::cagra {

namespace {

void search_with_bitset_filter()
{
  constexpr int64_t n_samples = 1000;
  constexpr int64_t n_dim     = 16;
  constexpr int64_t n_queries = 10;
  constexpr int64_t k         = 10;

  rmm::cuda_stream stream;  // destroyed on return, before the process exits
  raft::resources res;
  raft::resource::set_cuda_stream(res, stream);
  raft::random::RngState r(1234ULL);
  auto dataset = raft::make_device_matrix<float, int64_t>(res, n_samples, n_dim);
  auto queries = raft::make_device_matrix<float, int64_t>(res, n_queries, n_dim);
  raft::random::uniform(res, r, dataset.data_handle(), n_samples * n_dim, 0.0f, 1.0f);
  raft::random::uniform(res, r, queries.data_handle(), n_queries * n_dim, 0.0f, 1.0f);
  auto neighbors = raft::make_device_matrix<int64_t, int64_t>(res, n_queries, k);
  auto distances = raft::make_device_matrix<float, int64_t>(res, n_queries, k);

  cuvs::neighbors::test::padded_device_matrix_for_cagra<float> padded(
    res, raft::make_const_mdspan(dataset.view()));
  auto index = cagra::build(res, cagra::index_params{}, padded.view);
  cuvs::core::bitset<std::uint32_t, int64_t> allowed(res, n_samples);
  cagra::search(res,
                cagra::search_params{},
                index,
                raft::make_const_mdspan(queries.view()),
                neighbors.view(),
                distances.view(),
                cuvs::neighbors::filtering::bitset_filter(allowed.view()));
  raft::resource::sync_stream(res);
}

}  // namespace

/**
 * A bitset-filtered search must leave nothing that uses its stream after it returns.
 *
 * CAGRA used to cache the filter's device payload in a function-local static and free it during
 * exit(), on the stream of the first search, which crashed if that stream was already destroyed.
 * The child searches on its own stream, destroys the stream, exits, and must exit cleanly. The
 * crash was probabilistic, about 4 runs in 10, so a single run may miss a regression.
 */
TEST(AnnCagraBugFilterPayloadExit, ExitsCleanlyAfterBitsetFilteredSearch)
{
  // Run the child as a fresh process: this one has already initialized CUDA.
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
    {
      search_with_bitset_filter();
      std::exit(0);
    },
    ::testing::ExitedWithCode(0),
    "");
}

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

  // The persistent runner is chosen by a hash that includes the filter payload, so a search with a
  // different filter must not reuse the first filter's runner.
  std::iota(removed.begin(), removed.end(), n_rows - n_removed);
  raft::update_device(removed_device.data_handle(), removed.data(), n_removed, stream);
  cuvs::core::bitset<std::uint32_t, int64_t> allowed_low(res, removed_device.view(), n_rows);
  cagra::search(res,
                params,
                index,
                raft::make_const_mdspan(queries.view()),
                neighbors.view(),
                distances.view(),
                cuvs::neighbors::filtering::bitset_filter(allowed_low.view()));
  raft::update_host(neighbors_host.data(), neighbors.data_handle(), neighbors_host.size(), stream);
  raft::resource::sync_stream(res);
  const auto num_disallowed_low =
    std::count_if(neighbors_host.begin(), neighbors_host.end(), [](int64_t id) {
      return id < 0 || id >= n_rows - n_removed;
    });
  EXPECT_EQ(num_disallowed_low, 0);
}

}  // namespace cuvs::neighbors::cagra
