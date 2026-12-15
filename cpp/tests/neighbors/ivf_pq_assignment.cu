/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../src/neighbors/ivf_pq/ivf_pq_assignment.cuh"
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
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <variant>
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

  // The list each vector of an index that was extended with row-number ids is stored in.
  auto list_labels(const index<int64_t>& idx) -> std::vector<uint32_t>
  {
    std::vector<uint32_t> out(kRows, std::numeric_limits<uint32_t>::max());
    auto stream = raft::resource::get_cuda_stream(res_);
    for (uint32_t l = 0; l < idx.n_lists(); l++) {
      const auto& list = idx.lists()[l];
      if (!list) { continue; }
      std::vector<int64_t> ids(list->get_size());
      raft::update_host(ids.data(), list->indices_ptr(), ids.size(), stream);
      raft::resource::sync_stream(res_);
      for (auto id : ids) {
        out[id] = l;
      }
    }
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

// extend places the vectors into the lists, by the approximate assignment if the index has one.
class IvfPqAssignmentExtend : public IvfPqAssignment {
 protected:
  // Builds an empty index with the given number of probes (0: no opt-in) and extends it.
  auto build_and_extend(const assignment_inputs& p,
                        raft::device_matrix_view<const float, int64_t, raft::row_major> data,
                        uint32_t n_probes,
                        bool in_place) -> index<int64_t>
  {
    auto params              = make_params(p.metric);
    params.add_data_on_build = false;
    if (n_probes != 0) {
      ivf_assignment_params assignment;
      assignment.n_probes = n_probes;
      params.assignment   = assignment;
    }
    // The index is trained on the data, but left empty.
    auto idx = build(res_, params, data);
    if (in_place) {
      extend(res_, data, std::nullopt, &idx);
      return idx;
    }
    return extend(res_, data, std::nullopt, idx);
  }
};

TEST_P(IvfPqAssignmentExtend, OffByDefault)
{
  const auto p   = GetParam();
  auto data      = make_dataset(p.dim);
  auto data_view = raft::make_const_mdspan(data.view());
  auto idx       = build_and_extend(p, data_view, 0, true);
  EXPECT_EQ(list_labels(idx), exhaustive_labels(idx, data_view));
}

TEST_P(IvfPqAssignmentExtend, ProbeAllMatchesExhaustive)
{
  const auto p   = GetParam();
  auto data      = make_dataset(p.dim);
  auto data_view = raft::make_const_mdspan(data.view());
  auto idx       = build_and_extend(p, data_view, kLists, true);
  EXPECT_GE(agreement(list_labels(idx), exhaustive_labels(idx, data_view)), 0.999);
}

// One probe is visibly approximate, in place and on the copy that the non-in-place extend returns
// (which has to keep the setting of the index it copies).
TEST_P(IvfPqAssignmentExtend, OneProbeIsApproximate)
{
  const auto p   = GetParam();
  auto data      = make_dataset(p.dim);
  auto data_view = raft::make_const_mdspan(data.view());
  for (bool in_place : {true, false}) {
    auto idx           = build_and_extend(p, data_view, 1, in_place);
    const double agree = agreement(list_labels(idx), exhaustive_labels(idx, data_view));
    RecordProperty(in_place ? "agreement_in_place" : "agreement_copy", std::to_string(agree));
    EXPECT_LT(agree, 0.999) << (in_place ? "in place" : "copy");
    EXPECT_GT(agree, 0.1) << (in_place ? "in place" : "copy");
  }
}

INSTANTIATE_TEST_CASE_P(IvfPqAssignmentExtend,
                        IvfPqAssignmentExtend,
                        ::testing::Values(assignment_inputs{DistanceType::L2Expanded, 64},
                                          assignment_inputs{DistanceType::InnerProduct, 64},
                                          assignment_inputs{DistanceType::CosineExpanded, 64}));

class IvfPqAssignmentBuild : public IvfPqAssignment {};

// build refuses the opt-in for a dimension the assignment cannot serve.
TEST_F(IvfPqAssignmentBuild, DimensionNotDivisibleByFourThrows)
{
  auto data         = make_dataset(30);
  auto params       = make_params(DistanceType::L2Expanded);
  params.assignment = ivf_assignment_params{};
  EXPECT_THROW(build(res_, params, raft::make_const_mdspan(data.view())), raft::logic_error);
}

// With the opt-in, build assigns the dataset it adds by the approximate assignment too, using the
// index it made for the trainset.
TEST_F(IvfPqAssignmentBuild, DatasetListsFollowTheOptIn)
{
  auto data         = make_dataset(64);
  auto data_view    = raft::make_const_mdspan(data.view());
  auto params       = make_params(DistanceType::L2Expanded);
  params.assignment = ivf_assignment_params{};
  std::get<ivf_assignment_params>(*params.assignment).n_probes = 1;
  auto idx                                                     = build(res_, params, data_view);
  auto agree = agreement(list_labels(idx), exhaustive_labels(idx, data_view));
  EXPECT_LT(agree, 0.999);
  EXPECT_GT(agree, 0.1);
}

// An index keeps its approximate-assignment setting through serialize and deserialize, and the
// loaded index rebuilds what it needs for it.
class IvfPqAssignmentSerialize : public IvfPqAssignment {
 protected:
  auto round_trip(const index<int64_t>& idx) -> index<int64_t>
  {
    std::stringstream stream;
    serialize(res_, stream, idx);
    index<int64_t> loaded(res_);
    deserialize(res_, stream, &loaded);
    return loaded;
  }

  // Builds an index on the data, round-trips it, and returns how well the labels that transform
  // gives for the data with the loaded index agree with the exhaustive assignment.
  auto loaded_agreement(const std::optional<std::variant<ivf_assignment_params>>& assignment)
    -> double
  {
    auto data         = make_dataset(64);
    auto data_view    = raft::make_const_mdspan(data.view());
    auto params       = make_params(DistanceType::L2Expanded);
    params.assignment = assignment;
    auto loaded       = round_trip(build(res_, params, data_view));
    return agreement(transform_labels(loaded, data_view), exhaustive_labels(loaded, data_view));
  }
};

TEST_F(IvfPqAssignmentSerialize, OffStaysOff) { EXPECT_EQ(loaded_agreement(std::nullopt), 1.0); }

TEST_F(IvfPqAssignmentSerialize, OptInSurvives)
{
  ivf_assignment_params assignment;
  assignment.n_probes = 1;
  auto agree          = loaded_agreement(assignment);
  EXPECT_LT(agree, 0.999);
  EXPECT_GT(agree, 0.1);
}

TEST_F(IvfPqAssignmentSerialize, ParamsSurvive)
{
  ivf_assignment_params assignment;
  assignment.n_lists        = 7;
  assignment.n_probes       = 3;
  assignment.kmeans_n_iters = 5;
  auto data                 = make_dataset(64);
  auto params               = make_params(DistanceType::L2Expanded);
  params.assignment         = assignment;
  auto loaded               = round_trip(build(res_, params, raft::make_const_mdspan(data.view())));
  const auto& state         = detail::assignment_access::get(loaded);
  ASSERT_TRUE(state);
  EXPECT_EQ(state->params.n_lists, 7u);
  EXPECT_EQ(state->params.n_probes, 3u);
  EXPECT_EQ(state->params.kmeans_n_iters, 5u);
}

// An index made from precomputed centers and codebooks takes the opt-in too: extend places the
// vectors by the approximate assignment.
TEST_F(IvfPqAssignmentBuild, FromComponentsFollowsTheOptIn)
{
  auto data                = make_dataset(64);
  auto data_view           = raft::make_const_mdspan(data.view());
  auto params              = make_params(DistanceType::L2Expanded);
  params.add_data_on_build = false;
  auto trained             = build(res_, params, data_view);

  params.assignment                                            = ivf_assignment_params{};
  std::get<ivf_assignment_params>(*params.assignment).n_probes = 1;
  auto idx                                                     = build(res_,
                   params,
                   trained.dim(),
                   trained.pq_centers(),
                   trained.centers(),
                   trained.centers_rot(),
                   trained.rotation_matrix());
  extend(res_, data_view, std::nullopt, &idx);
  auto agree = agreement(list_labels(idx), exhaustive_labels(idx, data_view));
  EXPECT_LT(agree, 0.999);
  EXPECT_GT(agree, 0.1);
}

// The constructor that takes index_params refuses a dimension the assignment cannot serve, and
// keeps the opt-in otherwise.
TEST_F(IvfPqAssignmentBuild, ConstructorFollowsTheOptIn)
{
  auto params       = make_params(DistanceType::L2Expanded);
  params.assignment = ivf_assignment_params{};
  EXPECT_THROW(index<int64_t>(res_, params, 30), raft::logic_error);
  index<int64_t> idx(res_, params, 64);
  EXPECT_TRUE(detail::assignment_access::get(idx));
}

}  // namespace cuvs::neighbors::ivf_pq
