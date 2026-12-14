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
#include <raft/core/resources.hpp>
#include <raft/util/itertools.hpp>

#include <cuda/stream>

#include <gtest/gtest.h>

#include <algorithm>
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

    // eval_neighbours compares distances only where an index differs from the reference. Check the
    // cosine distance at every position, so that right ids with wrong values fail too.
    if (data.p.metric == cuvs::distance::DistanceType::CosineExpanded) {
      // naive_knn does not ask select_k for sorted output, so the order inside a reference row is
      // not guaranteed, while refine returns its rows in ascending order. Compare with a sorted
      // copy.
      std::vector<DistanceT> expected(data.true_refined_distances_host);
      for (int64_t row = 0; row < data.p.n_queries; row++) {
        std::sort(expected.begin() + row * data.p.k, expected.begin() + (row + 1) * data.p.k);
      }
      for (size_t i = 0; i < distances.size(); i++) {
        ASSERT_NEAR(distances[i], expected[i], 0.001) << "position " << i;
      }
      // Two neighbors closer than the tolerance could trade places and still pass the check above,
      // so check the order of each returned row as well.
      for (int64_t row = 0; row < data.p.n_queries; row++) {
        auto first = distances.begin() + row * data.p.k;
        ASSERT_TRUE(std::is_sorted(first, first + data.p.k)) << "row " << row;
      }
    }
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

// CosineExpanded is tested with host data only. The host implementation takes a different code
// path when n_queries is smaller than the number of OpenMP threads, so use few and many queries.
const std::vector<RefineInputs<int64_t>> inputs_cosine =
  raft::util::itertools::product<RefineInputs<int64_t>>(
    {static_cast<int64_t>(1), static_cast<int64_t>(3), static_cast<int64_t>(137)},
    {static_cast<int64_t>(1000)},
    {static_cast<int64_t>(16)},
    {static_cast<int64_t>(1), static_cast<int64_t>(10), static_cast<int64_t>(33)},
    {static_cast<int64_t>(33)},
    {cuvs::distance::DistanceType::CosineExpanded},
    {true});

typedef RefineTest<float, float, std::int64_t> RefineTestF;
TEST_P(RefineTestF, AnnRefine) { this->testRefine(); }

INSTANTIATE_TEST_CASE_P(RefineTest, RefineTestF, ::testing::ValuesIn(inputs));
INSTANTIATE_TEST_CASE_P(RefineCosineTest, RefineTestF, ::testing::ValuesIn(inputs_cosine));

typedef RefineTest<uint8_t, float, std::int64_t> RefineTestF_uint8;
TEST_P(RefineTestF_uint8, AnnRefine) { this->testRefine(); }
INSTANTIATE_TEST_CASE_P(RefineTest, RefineTestF_uint8, ::testing::ValuesIn(inputs));
INSTANTIATE_TEST_CASE_P(RefineCosineTest, RefineTestF_uint8, ::testing::ValuesIn(inputs_cosine));

typedef RefineTest<int8_t, float, std::int64_t> RefineTestF_int8;
TEST_P(RefineTestF_int8, AnnRefine) { this->testRefine(); }
INSTANTIATE_TEST_CASE_P(RefineTest, RefineTestF_int8, ::testing::ValuesIn(inputs));
INSTANTIATE_TEST_CASE_P(RefineCosineTest, RefineTestF_int8, ::testing::ValuesIn(inputs_cosine));
}  // namespace cuvs::neighbors
