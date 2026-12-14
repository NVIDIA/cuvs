/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../test_utils.cuh"

#include <cuvs/cluster/kmeans.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/ivf_pq.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/random/rng.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cuvs::neighbors::ivf_pq {

using cuvs::distance::DistanceType;

struct assignment_inputs {
  DistanceType metric;
  int64_t dim;
};

class IvfPqAssignment : public ::testing::TestWithParam<assignment_inputs> {
 protected:
  static constexpr int64_t kRows   = 20000;
  static constexpr uint32_t kLists = 256;
  raft::device_resources res_;

  auto make_dataset(int64_t dim) -> raft::device_matrix<float, int64_t>
  {
    auto data = raft::make_device_matrix<float, int64_t>(res_, kRows, dim);
    raft::random::RngState rng(7);
    raft::random::normal(res_, rng, data.data_handle(), kRows * dim, 0.0f, 1.0f);
    return data;
  }

  auto make_params(DistanceType metric) -> index_params
  {
    index_params params;
    params.metric                   = metric;
    params.n_lists                  = kLists;
    params.kmeans_n_iters           = 10;
    params.kmeans_trainset_fraction = 1.0;
    return params;
  }

  // The labels `transform` returns for the dataset.
  auto transform_labels(const index<int64_t>& idx,
                        raft::device_matrix_view<const float, int64_t, raft::row_major> data)
    -> std::vector<uint32_t>
  {
    auto labels = raft::make_device_vector<uint32_t, int64_t>(res_, kRows);
    auto codes  = raft::make_device_matrix<uint8_t, int64_t>(
      res_, kRows, raft::ceildiv<int64_t>(idx.pq_dim() * idx.pq_bits(), 8));
    transform(res_, idx, data, labels.view(), codes.view());
    return to_host(labels.view());
  }

  // The labels of an exhaustive scan of the index's cluster centers (an inner-product index
  // assigns by L2, as its build does).
  auto exhaustive_labels(const index<int64_t>& idx,
                         raft::device_matrix_view<const float, int64_t, raft::row_major> data)
    -> std::vector<uint32_t>
  {
    auto centers = raft::make_device_matrix<float, int64_t>(res_, idx.n_lists(), idx.dim());
    helpers::extract_centers(res_, idx, centers.view());
    cuvs::cluster::kmeans::balanced_params kp;
    kp.metric =
      idx.metric() == DistanceType::InnerProduct ? DistanceType::L2Expanded : idx.metric();
    auto labels = raft::make_device_vector<uint32_t, int64_t>(res_, kRows);
    cuvs::cluster::kmeans::predict(
      res_, kp, data, raft::make_const_mdspan(centers.view()), labels.view());
    return to_host(labels.view());
  }

  auto to_host(raft::device_vector_view<uint32_t, int64_t> labels) -> std::vector<uint32_t>
  {
    std::vector<uint32_t> out(labels.extent(0));
    raft::update_host(
      out.data(), labels.data_handle(), out.size(), raft::resource::get_cuda_stream(res_));
    raft::resource::sync_stream(res_);
    return out;
  }

  static auto agreement(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) -> double
  {
    int64_t same = 0;
    for (size_t i = 0; i < a.size(); i++) {
      same += a[i] == b[i];
    }
    return static_cast<double>(same) / static_cast<double>(a.size());
  }
};

// Without the opt-in, transform assigns exactly as before.
TEST_P(IvfPqAssignment, OffByDefault)
{
  const auto p   = GetParam();
  auto data      = make_dataset(p.dim);
  auto data_view = raft::make_const_mdspan(data.view());
  auto idx       = build(res_, make_params(p.metric), data_view);
  auto reference = exhaustive_labels(idx, data_view);
  EXPECT_EQ(transform_labels(idx, data_view), reference);
}

// Probing every group of centers is an exhaustive scan, which agrees with the exhaustive labels up
// to ties and the lower precision of the scoring.
TEST_P(IvfPqAssignment, ProbeAllMatchesExhaustive)
{
  const auto p   = GetParam();
  auto data      = make_dataset(p.dim);
  auto data_view = raft::make_const_mdspan(data.view());
  auto params    = make_params(p.metric);
  ivf_assignment_params assignment;
  assignment.n_probes = kLists;
  params.assignment   = assignment;
  auto idx            = build(res_, params, data_view);
  EXPECT_GE(agreement(transform_labels(idx, data_view), exhaustive_labels(idx, data_view)), 0.999);
}

// Half of the groups probed is approximate but still agrees with the exhaustive labels on nearly
// all vectors (about 0.98 measured on this noise data).
TEST_P(IvfPqAssignment, FewProbesMostlyMatch)
{
  const auto p   = GetParam();
  auto data      = make_dataset(p.dim);
  auto data_view = raft::make_const_mdspan(data.view());
  auto params    = make_params(p.metric);
  ivf_assignment_params assignment;
  assignment.n_probes = 8;
  params.assignment   = assignment;
  auto idx            = build(res_, params, data_view);
  const double agree =
    agreement(transform_labels(idx, data_view), exhaustive_labels(idx, data_view));
  RecordProperty("agreement", std::to_string(agree));
  EXPECT_GE(agree, 0.95);
}

// One probe is visibly approximate, which shows that the opt-in is what assigns the vectors (the
// other tests would also pass if it were ignored).
TEST_P(IvfPqAssignment, OneProbeIsApproximate)
{
  const auto p   = GetParam();
  auto data      = make_dataset(p.dim);
  auto data_view = raft::make_const_mdspan(data.view());
  auto params    = make_params(p.metric);
  ivf_assignment_params assignment;
  assignment.n_probes = 1;
  params.assignment   = assignment;
  auto idx            = build(res_, params, data_view);
  const double agree =
    agreement(transform_labels(idx, data_view), exhaustive_labels(idx, data_view));
  RecordProperty("agreement", std::to_string(agree));
  EXPECT_LT(agree, 0.999);
  EXPECT_GT(agree, 0.1);
}

INSTANTIATE_TEST_CASE_P(IvfPqAssignment,
                        IvfPqAssignment,
                        ::testing::Values(assignment_inputs{DistanceType::L2Expanded, 64},
                                          assignment_inputs{DistanceType::L2SqrtExpanded, 64},
                                          assignment_inputs{DistanceType::InnerProduct, 64},
                                          assignment_inputs{DistanceType::CosineExpanded, 64},
                                          assignment_inputs{DistanceType::L2Expanded, 100}));

class IvfPqAssignmentBuild : public IvfPqAssignment {};

// build refuses the opt-in for a dimension the assignment cannot serve.
TEST_F(IvfPqAssignmentBuild, DimensionNotDivisibleByFourThrows)
{
  auto data         = make_dataset(30);
  auto params       = make_params(DistanceType::L2Expanded);
  params.assignment = ivf_assignment_params{};
  EXPECT_THROW(build(res_, params, raft::make_const_mdspan(data.view())), raft::logic_error);
}

}  // namespace cuvs::neighbors::ivf_pq
