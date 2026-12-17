/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// A bitset-filtered CAGRA search must leave nothing that uses its stream after it returns. CAGRA
// used to cache the filter's device payload in a function-local static and free it during exit(),
// on the stream of the first search, which crashed if that stream was already destroyed. The test
// searches on its own stream in a child process, destroys the stream, exits, and expects a clean
// exit.

#include <gtest/gtest.h>

#include "../cagra_padded_build_helpers.cuh"

#include <cuvs/core/bitset.hpp>
#include <cuvs/neighbors/cagra.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/random/rng.cuh>

#include <rmm/cuda_stream.hpp>

#include <cstdint>
#include <cstdlib>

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

}  // namespace cuvs::neighbors::cagra
