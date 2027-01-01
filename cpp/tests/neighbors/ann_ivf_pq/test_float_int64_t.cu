/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../ann_ivf_pq.cuh"

#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/random/rng.cuh>

#include <vector>

namespace cuvs::neighbors::ivf_pq {

using f32_f32_i64             = ivf_pq_test<float, float, int64_t>;
using f32_f32_i64_flat_layout = ivf_pq_flat_layout_test<float, float, int64_t>;
using f32_f32_i64_filter      = ivf_pq_filter_test<float, float, int64_t>;

TEST_BUILD_HOST_INPUT_SEARCH(f32_f32_i64)
TEST_BUILD_HOST_INPUT_OVERLAP_SEARCH(f32_f32_i64)
TEST_BUILD_EXTEND_SEARCH(f32_f32_i64)
TEST_BUILD_SERIALIZE_SEARCH(f32_f32_i64)
TEST_BUILD_PRECOMPUTED(f32_f32_i64)
INSTANTIATE(f32_f32_i64,
            defaults() + small_dims() + big_dims_moderate_lut() + enum_variety_l2() +
              enum_variety_l2sqrt() + enum_variety_ip() + enum_variety_cosine());

TEST_FLAT_LAYOUT_CODES(f32_f32_i64_flat_layout)
INSTANTIATE(f32_f32_i64_flat_layout, flat_layout_tests());

TEST_BUILD_SEARCH(f32_f32_i64_filter)
INSTANTIATE(f32_f32_i64_filter,
            defaults() + small_dims() + big_dims_moderate_lut() + enum_variety_l2() +
              enum_variety_l2sqrt() + enum_variety_ip() + enum_variety_cosine());

/**
 * The search caches its launch configurations in the resources. These three indexes need different
 * kernels, but the sizes that describe their launch configurations are all the same.
 */
TEST(ivf_pq_search_cache, DifferentMetrics)
{
  constexpr int64_t kRows    = 512;
  constexpr int64_t kQueries = 5;
  constexpr int64_t kTopK    = 12;

  raft::resources handle;
  auto uniform_matrix = [](raft::resources const& res, int64_t n_rows, int64_t dim) {
    auto x = raft::make_device_matrix<float, int64_t>(res, n_rows, dim);
    raft::random::RngState rng(1234ULL);
    raft::random::uniform(res, rng, x.data_handle(), x.size(), 0.1f, 1.0f);
    return x;
  };
  auto search_index = [&](raft::resources const& res, const index<int64_t>& idx) {
    auto queries   = uniform_matrix(res, kQueries, idx.dim());
    auto neighbors = raft::make_device_matrix<int64_t, int64_t>(res, kQueries, kTopK);
    auto distances = raft::make_device_matrix<float, int64_t>(res, kQueries, kTopK);
    search_params params;
    params.n_probes = 4;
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
  };

  for (auto [metric, dim] : {std::pair{distance::DistanceType::InnerProduct, 32},
                             std::pair{distance::DistanceType::CosineExpanded, 32},
                             std::pair{distance::DistanceType::L2Expanded, 64}}) {
    index_params params;
    params.metric  = metric;
    params.n_lists = 8;
    params.pq_dim  = 8;
    params.pq_bits = 8;
    auto dataset   = uniform_matrix(handle, kRows, dim);
    auto idx       = build(handle, params, raft::make_const_mdspan(dataset.view()));
    raft::resource::sync_stream(handle);

    // New resources have an empty cache.
    raft::resources fresh;
    EXPECT_EQ(search_index(fresh, idx), search_index(handle, idx)) << "metric " << int(metric);
  }
}

}  // namespace cuvs::neighbors::ivf_pq
