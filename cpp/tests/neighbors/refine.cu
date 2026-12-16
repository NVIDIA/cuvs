/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../test_utils.cuh"
#include "ann_utils.cuh"
#include "refine_helper.cuh"

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/refine.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/itertools.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <cuda/stream>

#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <vector>

namespace cuvs::neighbors {

template <typename DataT, typename DistanceT, typename IdxT>
class RefineTest : public ::testing::TestWithParam<RefineInputs<IdxT>> {
 public:
  RefineTest()
    : stream_(raft::resource::get_cuda_stream(handle_)),
      data(handle_, ::testing::TestWithParam<RefineInputs<IdxT>>::GetParam())
  {
  }

 protected:
 public:  // tamas remove
  void testRefine()
  {
    std::vector<IdxT> indices(data.p.n_queries * data.p.k);
    std::vector<DistanceT> distances(data.p.n_queries * data.p.k);

    if (data.p.host_data) {
      cuvs::neighbors::refine(handle_,
                              data.dataset_host.view(),
                              data.queries_host.view(),
                              data.candidates_host.view(),
                              data.refined_indices_host.view(),
                              data.refined_distances_host.view(),
                              data.p.metric);
      raft::copy(indices.data(),
                 data.refined_indices_host.data_handle(),
                 data.refined_indices_host.size(),
                 stream_);
      raft::copy(distances.data(),
                 data.refined_distances_host.data_handle(),
                 data.refined_distances_host.size(),
                 stream_);

    } else {
      cuvs::neighbors::refine(handle_,
                              data.dataset.view(),
                              data.queries.view(),
                              data.candidates.view(),
                              data.refined_indices.view(),
                              data.refined_distances.view(),
                              data.p.metric);
      raft::update_host(distances.data(),
                        data.refined_distances.data_handle(),
                        data.refined_distances.size(),
                        stream_);
      raft::update_host(
        indices.data(), data.refined_indices.data_handle(), data.refined_indices.size(), stream_);
    }
    raft::resource::sync_stream(handle_);

    double min_recall = 1;

    ASSERT_TRUE(cuvs::neighbors::eval_neighbours(data.true_refined_indices_host,
                                                 indices,
                                                 data.true_refined_distances_host,
                                                 distances,
                                                 data.p.n_queries,
                                                 data.p.k,
                                                 0.001,
                                                 min_recall));
  }

 public:
  raft::resources handle_;
  cuda::stream_ref stream_;
  RefineHelper<DataT, DistanceT, IdxT> data;
};

const std::vector<RefineInputs<int64_t>> inputs =
  raft::util::itertools::product<RefineInputs<int64_t>>(
    {static_cast<int64_t>(137)},
    {static_cast<int64_t>(1000)},
    {static_cast<int64_t>(16)},
    {static_cast<int64_t>(1), static_cast<int64_t>(10), static_cast<int64_t>(33)},
    {static_cast<int64_t>(33)},
    {cuvs::distance::DistanceType::L2Expanded, cuvs::distance::DistanceType::InnerProduct},
    {false, true});

typedef RefineTest<float, float, std::int64_t> RefineTestF;
TEST_P(RefineTestF, AnnRefine) { this->testRefine(); }

INSTANTIATE_TEST_CASE_P(RefineTest, RefineTestF, ::testing::ValuesIn(inputs));

typedef RefineTest<uint8_t, float, std::int64_t> RefineTestF_uint8;
TEST_P(RefineTestF_uint8, AnnRefine) { this->testRefine(); }
INSTANTIATE_TEST_CASE_P(RefineTest, RefineTestF_uint8, ::testing::ValuesIn(inputs));

typedef RefineTest<int8_t, float, std::int64_t> RefineTestF_int8;
TEST_P(RefineTestF_int8, AnnRefine) { this->testRefine(); }
INSTANTIATE_TEST_CASE_P(RefineTest, RefineTestF_int8, ::testing::ValuesIn(inputs));
namespace {

template <typename IdxT>
void test_refine_candidate_boundaries()
{
  raft::resources handle;
  const auto stream              = raft::resource::get_cuda_stream(handle);
  constexpr int64_t dim          = 7;
  using Metric                   = cuvs::distance::DistanceType;
  auto queries                   = raft::make_device_matrix<float, int64_t>(handle, 1, dim);
  const std::vector<float> query = {-1, 0, 0, 0, 0, 0, 0};
  raft::copy(queries.data_handle(), query.data(), query.size(), stream);
  for (int64_t count :
       {1, 63, 64, 65, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 8193, 16384}) {
    SCOPED_TRACE(count);
    const int64_t k = std::min<int64_t>(count, 256);
    auto dataset    = raft::make_device_matrix<float, int64_t>(handle, count, dim);
    auto candidates = raft::make_device_matrix<IdxT, int64_t>(handle, 1, count);
    auto indices    = raft::make_device_matrix<IdxT, int64_t>(handle, 1, k);
    auto distances  = raft::make_device_matrix<float, int64_t>(handle, 1, k);
    std::vector<float> rows(count * dim);
    std::vector<IdxT> input_ids(count);
    for (int64_t i = 0; i < count; ++i) {
      rows[i * dim] = static_cast<float>(i);
      input_ids[i]  = static_cast<IdxT>(count - 1 - i);
    }
    raft::copy(dataset.data_handle(), rows.data(), rows.size(), stream);
    raft::copy(candidates.data_handle(), input_ids.data(), input_ids.size(), stream);
    for (auto metric : {Metric::L2Unexpanded, Metric::InnerProduct}) {
      refine(handle,
             raft::make_const_mdspan(dataset.view()),
             raft::make_const_mdspan(queries.view()),
             raft::make_const_mdspan(candidates.view()),
             indices.view(),
             distances.view(),
             metric);
      std::vector<IdxT> actual_ids(k);
      std::vector<float> actual_scores(k);
      raft::copy(actual_ids.data(), indices.data_handle(), actual_ids.size(), stream);
      raft::copy(actual_scores.data(), distances.data_handle(), actual_scores.size(), stream);
      raft::resource::sync_stream(handle);
      for (int64_t rank = 0; rank < k; ++rank) {
        const float expected =
          metric == Metric::InnerProduct ? -float(rank) : float((rank + 1) * (rank + 1));
        EXPECT_EQ(actual_ids[rank], static_cast<IdxT>(rank));
        EXPECT_FLOAT_EQ(actual_scores[rank], expected);
      }
    }
  }
}

TEST(DeviceRefine, MergesPartialTilesAtFullOutputWidth)
{
  raft::resources handle;
  const auto stream       = raft::resource::get_cuda_stream(handle);
  constexpr int64_t count = 32771;
  auto dataset            = raft::make_device_matrix<float, int64_t>(handle, count, 1);
  auto queries            = raft::make_device_matrix<float, int64_t>(handle, 1, 1);
  auto candidates         = raft::make_device_matrix<int64_t, int64_t>(handle, 1, count);
  auto indices            = raft::make_device_matrix<int64_t, int64_t>(handle, 1, count);
  auto distances          = raft::make_device_matrix<float, int64_t>(handle, 1, count);
  const float query       = 1;
  std::vector<float> rows(count);
  std::vector<int64_t> input_ids(count);
  for (int64_t i = 0; i < count; ++i) {
    rows[i]      = static_cast<float>(i);
    input_ids[i] = i;
  }
  input_ids.front() = ivf::kInvalidRecord<int64_t>;
  input_ids.back()  = raft::upper_bound<int64_t>();
  raft::copy(dataset.data_handle(), rows.data(), rows.size(), stream);
  raft::copy(queries.data_handle(), &query, 1, stream);
  raft::copy(candidates.data_handle(), input_ids.data(), input_ids.size(), stream);
  refine(handle,
         raft::make_const_mdspan(dataset.view()),
         raft::make_const_mdspan(queries.view()),
         raft::make_const_mdspan(candidates.view()),
         indices.view(),
         distances.view(),
         cuvs::distance::DistanceType::InnerProduct);
  std::vector<int64_t> actual_ids(count);
  std::vector<float> actual_scores(count);
  raft::copy(actual_ids.data(), indices.data_handle(), actual_ids.size(), stream);
  raft::copy(actual_scores.data(), distances.data_handle(), actual_scores.size(), stream);
  raft::resource::sync_stream(handle);
  for (int64_t rank = 0; rank < count - 2; ++rank) {
    const auto expected = count - 2 - rank;
    ASSERT_EQ(actual_ids[rank], expected);
    ASSERT_FLOAT_EQ(actual_scores[rank], static_cast<float>(expected));
  }
  for (int64_t rank = count - 2; rank < count; ++rank) {
    EXPECT_EQ(actual_ids[rank], raft::upper_bound<int64_t>());
    EXPECT_EQ(actual_scores[rank], -std::numeric_limits<float>::infinity());
  }
}

TEST(DeviceRefine, InnerProductRecoversFromLaneOverflow)
{
  raft::resources handle;
  const auto stream     = raft::resource::get_cuda_stream(handle);
  auto dataset          = raft::make_device_matrix<float, int64_t>(handle, 2, 9);
  auto queries          = raft::make_device_matrix<float, int64_t>(handle, 1, 9);
  auto candidates       = raft::make_device_matrix<int64_t, int64_t>(handle, 1, 2);
  auto indices          = raft::make_device_matrix<int64_t, int64_t>(handle, 1, 1);
  auto distances        = raft::make_device_matrix<float, int64_t>(handle, 1, 1);
  constexpr float large = 0x1p127f;
  const float rows[]  = {large, -large, 0, 0, large, -large, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0.5f};
  const float query[] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
  const int64_t input_ids[] = {0, 1};
  raft::copy(dataset.data_handle(), rows, 18, stream);
  raft::copy(queries.data_handle(), query, 9, stream);
  raft::copy(candidates.data_handle(), input_ids, 2, stream);
  refine(handle,
         raft::make_const_mdspan(dataset.view()),
         raft::make_const_mdspan(queries.view()),
         raft::make_const_mdspan(candidates.view()),
         indices.view(),
         distances.view(),
         cuvs::distance::DistanceType::InnerProduct);
  float score;
  int64_t id;
  raft::copy(&score, distances.data_handle(), 1, stream);
  raft::copy(&id, indices.data_handle(), 1, stream);
  raft::resource::sync_stream(handle);
  EXPECT_EQ(id, 0);
  EXPECT_FLOAT_EQ(score, 1.0f);
}

TEST(DeviceRefine, DistancesOverlapInput)
{
  raft::resources handle;
  const auto stream         = raft::resource::get_cuda_stream(handle);
  auto dataset              = raft::make_device_matrix<float, int64_t>(handle, 3, 1);
  auto query_storage        = raft::make_device_vector<float, int64_t>(handle, 3);
  auto candidates           = raft::make_device_matrix<int64_t, int64_t>(handle, 2, 1);
  auto indices              = raft::make_device_matrix<int64_t, int64_t>(handle, 2, 1);
  const float rows[]        = {9, 2, 3};
  const float queries[]     = {1, 4, 0};
  const float expected[]    = {1, 4};
  const int64_t input_ids[] = {1, 1};
  const auto query_view =
    raft::make_device_matrix_view<const float, int64_t>(query_storage.data_handle(), 2, 1);
  raft::copy(candidates.data_handle(), input_ids, 2, stream);

  for (auto* input : {dataset.data_handle(), query_storage.data_handle()}) {
    raft::copy(dataset.data_handle(), rows, 3, stream);
    raft::copy(query_storage.data_handle(), queries, 3, stream);
    auto distances = raft::make_device_matrix_view<float, int64_t>(input + 1, 2, 1);
    refine(handle,
           raft::make_const_mdspan(dataset.view()),
           query_view,
           raft::make_const_mdspan(candidates.view()),
           indices.view(),
           distances);
    float actual_scores[2];
    int64_t actual_ids[2];
    raft::copy(actual_scores, distances.data_handle(), 2, stream);
    raft::copy(actual_ids, indices.data_handle(), 2, stream);
    raft::resource::sync_stream(handle);
    for (int i = 0; i < 2; ++i) {
      EXPECT_FLOAT_EQ(actual_scores[i], expected[i]);
      EXPECT_EQ(actual_ids[i], 1);
    }
  }
}

TEST(DeviceRefine, IndicesOverlapVectors)
{
  raft::resources handle;
  const auto stream            = raft::resource::get_cuda_stream(handle);
  constexpr int64_t n          = 8192;
  constexpr int64_t shared_row = n / 2;
  // Two floats per row keep the partially overlapping int64_t output aligned.
  auto dataset    = raft::make_device_matrix<float, int64_t>(handle, shared_row + n, 2);
  auto queries    = raft::make_device_matrix<float, int64_t>(handle, shared_row + n, 2);
  auto candidates = raft::make_device_matrix<int64_t, int64_t>(handle, n, 1);
  auto distances  = raft::make_device_matrix<float, int64_t>(handle, n, 1);
  const std::vector<float> rows(dataset.size(), 2.0f), query_values(queries.size(), 5.0f);
  const std::vector<int64_t> input_ids(n, shared_row);
  raft::copy(candidates.data_handle(), input_ids.data(), n, stream);
  for (auto* storage : {dataset.data_handle(), queries.data_handle()}) {
    raft::copy(dataset.data_handle(), rows.data(), rows.size(), stream);
    raft::copy(queries.data_handle(), query_values.data(), query_values.size(), stream);
    auto indices = raft::make_device_matrix_view<int64_t, int64_t>(
      reinterpret_cast<int64_t*>(storage + 2 * shared_row), n, 1);
    refine(handle,
           raft::make_const_mdspan(dataset.view()),
           raft::make_device_matrix_view<const float, int64_t>(queries.data_handle(), n, 2),
           raft::make_const_mdspan(candidates.view()),
           indices,
           distances.view());
    std::vector<int64_t> ids(n);
    std::vector<float> scores(n);
    raft::copy(ids.data(), indices.data_handle(), n, stream);
    raft::copy(scores.data(), distances.data_handle(), n, stream);
    raft::resource::sync_stream(handle);
    for (int64_t i = 0; i < n; ++i) {
      ASSERT_EQ(ids[i], shared_row);
      ASSERT_EQ(scores[i], 18.0f) << i;
    }
  }
}

TEST(DeviceRefine, OutputsOverlapCandidates)
{
  raft::resources handle;
  const auto stream = raft::resource::get_cuda_stream(handle);
  // Exercise the single-tile write and the final merge with a full-width output.
  for (int64_t count : {64, 8194}) {
    SCOPED_TRACE(count);
    auto dataset    = raft::make_device_matrix<float, int64_t>(handle, count, 1);
    auto candidates = raft::make_device_matrix<uint32_t, int64_t>(handle, 1, count);
    auto indices    = raft::make_device_matrix<uint32_t, int64_t>(handle, 1, count);
    auto distances  = raft::make_device_matrix<float, int64_t>(handle, 1, count);
    std::vector<float> rows(count);
    std::vector<uint32_t> input_ids(count);
    for (int64_t i = 0; i < count; ++i) {
      rows[i]      = static_cast<float>(i);
      input_ids[i] = i ^ 1;  // Each pair must read its IDs in reverse order.
    }
    raft::copy(dataset.data_handle(), rows.data(), count, stream);
    for (bool alias_distances : {true, false}) {
      SCOPED_TRACE(alias_distances);
      raft::copy(candidates.data_handle(), input_ids.data(), count, stream);
      auto out_ids    = alias_distances ? indices.view() : candidates.view();
      auto out_scores = alias_distances
                          ? raft::make_device_matrix_view<float, int64_t>(
                              reinterpret_cast<float*>(candidates.data_handle()), 1, count)
                          : distances.view();
      refine(handle,
             raft::make_const_mdspan(dataset.view()),
             raft::make_device_matrix_view<const float, int64_t>(dataset.data_handle(), 1, 1),
             raft::make_const_mdspan(candidates.view()),
             out_ids,
             out_scores);
      std::vector<uint32_t> ids(count);
      std::vector<float> scores(count);
      raft::copy(ids.data(), out_ids.data_handle(), count, stream);
      raft::copy(scores.data(), out_scores.data_handle(), count, stream);
      raft::resource::sync_stream(handle);
      for (int64_t i = 0; i < count; ++i) {
        ASSERT_EQ(ids[i], i);
        ASSERT_EQ(scores[i], static_cast<float>(i * i));
      }
    }
  }
}

TEST(DeviceRefine, LimitedWorkspace)
{
  auto upstream = rmm::mr::get_current_device_resource_ref();
  bool rejected = false;
  raft::resources handle;
  const auto stream       = raft::resource::get_cuda_stream(handle);
  constexpr int64_t count = 8193;  // Exceeds the largest direct tile (8192).
  constexpr int64_t dim   = 32;
  constexpr int64_t k     = 256;
  auto dataset            = raft::make_device_matrix<float, int64_t>(handle, count, dim);
  auto candidates         = raft::make_device_matrix<int64_t, int64_t>(handle, 1, count);
  auto indices            = raft::make_device_matrix<int64_t, int64_t>(handle, 1, k);
  auto distances          = raft::make_device_matrix<float, int64_t>(handle, 1, k);
  // The fallback writes 64-bit IDs after the scan has finished reading this query.
  static_assert(dim * sizeof(float) <= k * sizeof(int64_t));
  auto queries = raft::make_device_matrix_view<float, int64_t>(
    reinterpret_cast<float*>(indices.data_handle()), 1, dim);
  std::vector<float> rows(count * dim, 0.0f);
  std::vector<float> query(dim, 0.0f);
  std::vector<int64_t> input_ids(count);
  for (int64_t i = 0; i < count; ++i) {
    rows[i * dim] = static_cast<float>(i);
    input_ids[i]  = i;
  }
  raft::copy(dataset.data_handle(), rows.data(), rows.size(), stream);
  raft::copy(queries.data_handle(), query.data(), query.size(), stream);
  raft::copy(candidates.data_handle(), input_ids.data(), input_ids.size(), stream);
  rmm::mr::callback_memory_resource workspace{
    [&](cuda::stream_ref s, size_t bytes, size_t alignment, void*) -> void* {
      if (bytes != 0 && !rejected) {
        rejected = true;
        throw rmm::bad_alloc("Reject the first refine workspace allocation");
      }
      return upstream.allocate(s, bytes, alignment);
    },
    [&upstream](cuda::stream_ref s, void* ptr, size_t bytes, size_t alignment, void*) {
      upstream.deallocate(s, ptr, bytes, alignment);
    }};
  raft::resource::set_workspace_resource(handle, raft::mr::device_resource{workspace});
  refine(handle,
         raft::make_const_mdspan(dataset.view()),
         raft::make_const_mdspan(queries),
         raft::make_const_mdspan(candidates.view()),
         indices.view(),
         distances.view());
  ASSERT_TRUE(rejected);
  std::vector<float> scores(k);
  std::vector<int64_t> ids(k);
  raft::copy(scores.data(), distances.data_handle(), k, stream);
  raft::copy(ids.data(), indices.data_handle(), k, stream);
  raft::resource::sync_stream(handle);
  for (int64_t i = 0; i < k; ++i) {
    EXPECT_EQ(ids[i], i);
    EXPECT_FLOAT_EQ(scores[i], static_cast<float>(i * i));
  }
}

TEST(DeviceRefine, MissingCandidates)
{
  raft::resources handle;
  const auto stream         = raft::resource::get_cuda_stream(handle);
  constexpr int64_t missing = std::numeric_limits<int64_t>::max();
  auto dataset              = raft::make_device_matrix<float, int64_t>(handle, 2, 1);
  auto queries              = raft::make_device_matrix<float, int64_t>(handle, 2, 1);
  auto candidates           = raft::make_device_matrix<int64_t, int64_t>(handle, 2, 3);
  auto indices              = raft::make_device_matrix<int64_t, int64_t>(handle, 2, 3);
  auto distances            = raft::make_device_matrix<float, int64_t>(handle, 2, 3);
  const float rows[]        = {2, 3};
  const float query[]       = {1, 1};
  const int64_t input_ids[] = {-1, 0, missing, -1, missing, -1};
  raft::copy(dataset.data_handle(), rows, 2, stream);
  raft::copy(queries.data_handle(), query, 2, stream);
  raft::copy(candidates.data_handle(), input_ids, 6, stream);
  using Metric = cuvs::distance::DistanceType;
  for (auto metric : {Metric::L2Unexpanded, Metric::InnerProduct}) {
    refine(handle,
           raft::make_const_mdspan(dataset.view()),
           raft::make_const_mdspan(queries.view()),
           raft::make_const_mdspan(candidates.view()),
           indices.view(),
           distances.view(),
           metric);
    int64_t actual_ids[6];
    float actual_scores[6];
    raft::copy(actual_ids, indices.data_handle(), 6, stream);
    raft::copy(actual_scores, distances.data_handle(), 6, stream);
    raft::resource::sync_stream(handle);
    EXPECT_EQ(actual_ids[0], 0);
    EXPECT_FLOAT_EQ(actual_scores[0], metric == Metric::InnerProduct ? 2 : 1);
    const auto inf = std::numeric_limits<float>::infinity();
    for (int i = 1; i < 6; ++i) {
      EXPECT_EQ(actual_ids[i], missing);
      EXPECT_EQ(actual_scores[i], metric == Metric::InnerProduct ? -inf : inf);
    }
  }
}

TEST(DeviceRefine, CandidateBoundariesInt64) { test_refine_candidate_boundaries<int64_t>(); }
TEST(DeviceRefine, CandidateBoundariesUint32) { test_refine_candidate_boundaries<uint32_t>(); }

}  // namespace
}  // namespace cuvs::neighbors
