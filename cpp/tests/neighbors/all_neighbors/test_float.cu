/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include "../../../src/neighbors/all_neighbors/all_neighbors_merge.cuh"
#include "../all_neighbors.cuh"

#include <vector>

namespace cuvs::neighbors::all_neighbors {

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

TEST(AllNeighborsMergeSubgraphsTest, HighDegreeDynamicSmemOptIn)
{
  raft::device_resources res;
  auto stream = raft::resource::get_cuda_stream(res);

  constexpr size_t n_rows = 32;
  std::vector<int64_t> h_inv(n_rows);
  for (size_t i = 0; i < n_rows; ++i) {
    h_inv[i] = static_cast<int64_t>(i);
  }
  rmm::device_uvector<int64_t> d_inv(n_rows, stream);
  raft::copy(d_inv.data(), h_inv.data(), n_rows, stream);

  for (size_t k : {size_t{512}, size_t{584}, size_t{585}, size_t{1023}, size_t{1024}}) {
    for (bool select_min : {true, false}) {
      std::vector<float> h_gd(n_rows * k);
      std::vector<int64_t> h_gn(n_rows * k);
      std::vector<float> h_bd(n_rows * k);
      std::vector<int64_t> h_bn(n_rows * k);

      for (size_t r = 0; r < n_rows; ++r) {
        for (size_t j = 0; j < k; ++j) {
          h_gd[r * k + j] = static_cast<float>(2 * (k - j));
          h_gn[r * k + j] = static_cast<int64_t>(r * 10000 + 2 * j);
          h_bd[r * k + j] = static_cast<float>(2 * (k - j) - 1);
          h_bn[r * k + j] = static_cast<int64_t>(r * 10000 + 2 * j + 1);
        }
      }

      rmm::device_uvector<float> d_gd(n_rows * k, stream);
      rmm::device_uvector<int64_t> d_gn(n_rows * k, stream);
      rmm::device_uvector<float> d_bd(n_rows * k, stream);
      rmm::device_uvector<int64_t> d_bn(n_rows * k, stream);
      raft::copy(d_gd.data(), h_gd.data(), n_rows * k, stream);
      raft::copy(d_gn.data(), h_gn.data(), n_rows * k, stream);
      raft::copy(d_bd.data(), h_bd.data(), n_rows * k, stream);
      raft::copy(d_bn.data(), h_bn.data(), n_rows * k, stream);
      raft::resource::sync_stream(res);

      detail::merge_subgraphs<float, int64_t, false>(res,
                                                     k,
                                                     n_rows,
                                                     d_inv.data(),
                                                     d_gd.data(),
                                                     d_bd.data(),
                                                     d_gn.data(),
                                                     d_bn.data(),
                                                     select_min);
      ASSERT_EQ(cudaGetLastError(), cudaSuccess) << "k=" << k << " select_min=" << select_min;

      std::vector<float> out_d(n_rows * k);
      std::vector<int64_t> out_n(n_rows * k);
      raft::copy(out_d.data(), d_gd.data(), n_rows * k, stream);
      raft::copy(out_n.data(), d_gn.data(), n_rows * k, stream);
      raft::resource::sync_stream(res);

      for (size_t r = 0; r < n_rows; ++r) {
        for (size_t j = 0; j < k; ++j) {
          float expected_d = select_min ? static_cast<float>(j + 1) : static_cast<float>(2 * k - j);
          ASSERT_FLOAT_EQ(out_d[r * k + j], expected_d)
            << "k=" << k << " select_min=" << select_min << " row=" << r << " col=" << j;
        }
      }
    }
  }

  rmm::device_uvector<float> dummy_d(1, stream);
  rmm::device_uvector<int64_t> dummy_n(1, stream);
  detail::merge_subgraphs<float, int64_t, false>(res,
                                                 585,
                                                 0,
                                                 d_inv.data(),
                                                 dummy_d.data(),
                                                 dummy_d.data(),
                                                 dummy_n.data(),
                                                 dummy_n.data(),
                                                 true);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  EXPECT_THROW((detail::merge_subgraphs<float, int64_t, false>(res,
                                                               1025,
                                                               1,
                                                               d_inv.data(),
                                                               dummy_d.data(),
                                                               dummy_d.data(),
                                                               dummy_n.data(),
                                                               dummy_n.data(),
                                                               true)),
               raft::logic_error);
}

}  // namespace cuvs::neighbors::all_neighbors
