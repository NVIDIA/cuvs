/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include "../../../src/neighbors/all_neighbors/all_neighbors_batched.cuh"
#include "../all_neighbors.cuh"

namespace cuvs::neighbors::all_neighbors {

TEST(AllNeighborsAssignment, BoundsPartialAndEmptyBatches)
{
  raft::resources res;
  constexpr int64_t n_clusters = 8;
  constexpr int64_t batch_rows = 2;
  constexpr int64_t capacity   = n_clusters * batch_rows;
  // Pad both allocations so a write past the logical end is detectable without corrupting memory.
  std::vector<float> data(capacity);
  for (int64_t i = 0; i < capacity; ++i) {
    data[i] = static_cast<float>(i % n_clusters);
  }
  auto centroids = raft::make_device_matrix<float, int64_t>(res, n_clusters, 1);
  raft::copy(res,
             centroids.view(),
             raft::make_host_matrix_view<const float, int64_t>(data.data(), n_clusters, 1));

  for (int64_t rows : {9, 12, 13, 16}) {
    SCOPED_TRACE(rows);
    std::vector<int64_t> labels(capacity, -1);
    auto assign = [&](size_t first_batch, size_t count) {
      detail::single_gpu_assign_clusters(
        res,
        /*overlap_factor=*/1,
        count,
        batch_rows,
        first_batch * batch_rows,
        raft::make_host_matrix_view<const float, int64_t>(data.data(), rows, 1),
        centroids.view(),
        cuvs::distance::DistanceType::L2Unexpanded,
        raft::make_host_matrix_view<int64_t, int64_t>(labels.data(), rows, 1));
    };
    // Simulate the 3/3/2 batch split of three ranks on a single GPU.
    assign(0, 3);
    assign(3, 3);
    assign(6, 2);
    raft::resource::sync_stream(res);
    for (int64_t i = 0; i < capacity; ++i) {
      EXPECT_EQ(labels[i], i < rows ? i % n_clusters : -1) << "row " << i;
    }
  }
}

typedef AllNeighborsTest<float, float> AllNeighborsTestF;
TEST_P(AllNeighborsTestF, AllNeighbors) { this->run(); }

INSTANTIATE_TEST_CASE_P(AllNeighborsSingleTest,
                        AllNeighborsTestF,
                        ::testing::ValuesIn(inputsSingle));
INSTANTIATE_TEST_CASE_P(AllNeighborsSingleTestDataTransfer,
                        AllNeighborsTestF,
                        ::testing::ValuesIn(inputsSingleDataTransfer));

INSTANTIATE_TEST_CASE_P(AllNeighborsBatchTestLow,
                        AllNeighborsTestF,
                        ::testing::ValuesIn(inputsBatchLow));
INSTANTIATE_TEST_CASE_P(AllNeighborsBatchTestMed,
                        AllNeighborsTestF,
                        ::testing::ValuesIn(inputsBatchMed));
INSTANTIATE_TEST_CASE_P(AllNeighborsBatchTestHigh,
                        AllNeighborsTestF,
                        ::testing::ValuesIn(inputsBatchHigh));

INSTANTIATE_TEST_CASE_P(AllNeighborsSingleMutualTest,
                        AllNeighborsTestF,
                        ::testing::ValuesIn(mutualReachSingle));
INSTANTIATE_TEST_CASE_P(AllNeighborsSingleMutualTestDataTransfer,
                        AllNeighborsTestF,
                        ::testing::ValuesIn(mutualReachSingleDataTransfer));

INSTANTIATE_TEST_CASE_P(AllNeighborsBatchMutualTestLow,
                        AllNeighborsTestF,
                        ::testing::ValuesIn(mutualReachBatchLow));
INSTANTIATE_TEST_CASE_P(AllNeighborsBatchMutualTestMed,
                        AllNeighborsTestF,
                        ::testing::ValuesIn(mutualReachBatchMed));
INSTANTIATE_TEST_CASE_P(AllNeighborsBatchMutualTestHigh,
                        AllNeighborsTestF,
                        ::testing::ValuesIn(mutualReachBatchHigh));
}  // namespace cuvs::neighbors::all_neighbors
