/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include "../ann_jasper.cuh"

#include <raft/core/error.hpp>

#include <cstdint>
#include <vector>

namespace cuvs::neighbors::jasper {

// ---------------------------------------------------------------------------------------------
// Build and search across sizes, dimensions, degrees and metrics.
// ---------------------------------------------------------------------------------------------

using AnnJasperBuildTest = AnnJasperTest;
TEST_P(AnnJasperBuildTest, BuildSearch) { this->test_build_search(); }
INSTANTIATE_TEST_CASE_P(AnnJasperTest, AnnJasperBuildTest, ::testing::ValuesIn(generate_inputs()));

// ---------------------------------------------------------------------------------------------
// Updates.
// ---------------------------------------------------------------------------------------------

using AnnJasperUpdateTest = AnnJasperTest;
TEST_P(AnnJasperUpdateTest, Extend) { this->test_extend(); }
TEST_P(AnnJasperUpdateTest, Remove) { this->test_remove(false); }
TEST_P(AnnJasperUpdateTest, RemoveWithFilter) { this->test_remove(true); }
TEST_P(AnnJasperUpdateTest, Consolidate) { this->test_consolidate(); }
TEST_P(AnnJasperUpdateTest, Compact) { this->test_compact(); }
TEST_P(AnnJasperUpdateTest, UpdateCycles) { this->test_update_cycles(); }
TEST_P(AnnJasperUpdateTest, Serialize) { this->test_serialize(); }
INSTANTIATE_TEST_CASE_P(AnnJasperTest,
                        AnnJasperUpdateTest,
                        ::testing::ValuesIn(generate_update_inputs()));

// ---------------------------------------------------------------------------------------------
// Edge cases and argument validation, on a small index.
// ---------------------------------------------------------------------------------------------

using AnnJasperEdgeTest = AnnJasperTest;

TEST_P(AnnJasperEdgeTest, InvalidParams)
{
  auto params   = make_index_params();
  params.metric = cuvs::distance::DistanceType::CosineExpanded;
  EXPECT_THROW(build_prefix(ps_.n_rows, params), raft::logic_error);

  params              = make_index_params();
  params.graph_degree = 48;
  EXPECT_THROW(build_prefix(ps_.n_rows, params), raft::logic_error);

  params                  = make_index_params();
  params.build_beam_width = 500;
  EXPECT_THROW(build_prefix(ps_.n_rows, params), raft::logic_error);

  params       = make_index_params();
  params.alpha = 0.5f;
  EXPECT_THROW(build_prefix(ps_.n_rows, params), raft::logic_error);

  params              = make_index_params();
  params.build_passes = 0;
  EXPECT_THROW(build_prefix(ps_.n_rows, params), raft::logic_error);

  auto idx = build_prefix(ps_.n_rows, make_index_params());
  // beam_width below k.
  EXPECT_THROW(run_search(idx, 32, 16), raft::logic_error);
  // Queries with the wrong dimension.
  auto bad_queries = raft::make_device_matrix<half, int64_t>(res_, kQueries, ps_.dim + 1);
  auto neighbors   = raft::make_device_matrix<uint32_t, int64_t>(res_, kQueries, ps_.k);
  auto distances   = raft::make_device_matrix<float, int64_t>(res_, kQueries, ps_.k);
  EXPECT_THROW(search(res_,
                      search_params{},
                      idx,
                      raft::make_const_mdspan(bad_queries.view()),
                      neighbors.view(),
                      distances.view()),
               raft::logic_error);
}

TEST_P(AnnJasperEdgeTest, EmptyExtend)
{
  auto idx    = build_prefix(ps_.n_rows, make_index_params());
  auto before = run_search(idx, ps_.k, ps_.beam_width);
  extend_rows(idx, ps_.n_rows, ps_.n_rows);
  ASSERT_EQ(idx.size(), static_cast<uint32_t>(ps_.n_rows));
  ASSERT_EQ(idx.next_id(), static_cast<uint32_t>(ps_.n_rows));
  auto after = run_search(idx, ps_.k, ps_.beam_width);
  ASSERT_EQ(before.ids, after.ids);
}

TEST_P(AnnJasperEdgeTest, InvalidRemove)
{
  auto idx = build_prefix(ps_.n_rows, make_index_params());
  remove_ids(idx, {3, 5});
  const auto size = idx.size();

  // Never assigned, including the reserved sentinel values.
  EXPECT_THROW(remove_ids(idx, {static_cast<uint32_t>(ps_.n_rows)}), raft::logic_error);
  EXPECT_THROW(remove_ids(idx, {kNotFound}), raft::logic_error);
  EXPECT_THROW(remove_ids(idx, {kNotFound - 1}), raft::logic_error);
  // Duplicates within a batch.
  EXPECT_THROW(remove_ids(idx, {7, 8, 7}), raft::logic_error);
  // Already removed, alone or mixed with valid IDs.
  EXPECT_THROW(remove_ids(idx, {3}), raft::logic_error);
  EXPECT_THROW(remove_ids(idx, {9, 5}), raft::logic_error);
  // A failed call leaves the index unchanged.
  ASSERT_EQ(idx.size(), size);
  ASSERT_EQ(idx.n_deleted(), 2u);

  // After compaction, IDs of compacted-away vectors are unknown.
  compact(res_, &idx);
  EXPECT_THROW(remove_ids(idx, {3}), raft::logic_error);
  ASSERT_EQ(idx.size(), size);
  remove_ids(idx, {9});
  ASSERT_EQ(idx.size(), size - 1);
  auto got = run_search(idx, ps_.k, ps_.beam_width);
  expect_none_of(got, {3, 5, 9});
}

TEST_P(AnnJasperEdgeTest, RemoveAllThenExtend)
{
  auto idx = build_prefix(ps_.n_rows, make_index_params());
  remove_ids(idx, iota_ids(0, ps_.n_rows));
  ASSERT_EQ(idx.size(), 0u);
  auto got = run_search(idx, ps_.k, ps_.beam_width);
  for (auto id : got.ids) {
    ASSERT_EQ(id, kNotFound);
  }

  // Extending an index with no live vectors starts a new graph.
  extend_rows(idx, ps_.n_rows, 2 * ps_.n_rows);
  got = run_search(idx, ps_.k, ps_.beam_width);
  EXPECT_TRUE(check_recall(got, iota_ids(ps_.n_rows, 2 * ps_.n_rows), ps_.k, ps_.min_recall));

  compact(res_, &idx);
  ASSERT_EQ(idx.n_slots(), static_cast<uint32_t>(ps_.n_rows));
  got = run_search(idx, ps_.k, ps_.beam_width);
  EXPECT_TRUE(check_recall(got, iota_ids(ps_.n_rows, 2 * ps_.n_rows), ps_.k, ps_.min_recall));
}

TEST_P(AnnJasperEdgeTest, CompactEverything)
{
  auto idx = build_prefix(ps_.n_rows, make_index_params());
  remove_ids(idx, iota_ids(0, ps_.n_rows));
  compact(res_, &idx);
  ASSERT_EQ(idx.n_slots(), 0u);
  ASSERT_EQ(idx.size(), 0u);
  ASSERT_EQ(idx.next_id(), static_cast<uint32_t>(ps_.n_rows));
  auto got = run_search(idx, ps_.k, ps_.beam_width);
  for (auto id : got.ids) {
    ASSERT_EQ(id, kNotFound);
  }
  extend_rows(idx, ps_.n_rows, 2 * ps_.n_rows);
  got = run_search(idx, ps_.k, ps_.beam_width);
  EXPECT_TRUE(check_recall(got, iota_ids(ps_.n_rows, 2 * ps_.n_rows), ps_.k, ps_.min_recall));
}

TEST_P(AnnJasperEdgeTest, KAboveLiveCount)
{
  // With 20 vectors and k = 32, each row holds at most 20 results followed by "not found".
  // Robust prune does not guarantee that every vector is reachable, so only most must be found:
  // measured 100% for L2 and 85% for inner product, whose pruning leaves more nodes without
  // in-edges.
  constexpr int kRows = 20;
  constexpr int kK    = 32;
  auto idx            = build_prefix(kRows, make_index_params());
  auto got            = run_search(idx, kK, 64);
  size_t total_found  = 0;
  for (int q = 0; q < kQueries; q++) {
    std::set<uint32_t> found;
    int j = 0;
    for (; j < kK && got.ids[q * kK + j] != kNotFound; j++) {
      ASSERT_LT(got.ids[q * kK + j], static_cast<uint32_t>(kRows)) << "query " << q;
      found.insert(got.ids[q * kK + j]);
    }
    ASSERT_EQ(found.size(), static_cast<size_t>(j)) << "duplicate results for query " << q;
    for (; j < kK; j++) {
      ASSERT_EQ(got.ids[q * kK + j], kNotFound) << "query " << q << " position " << j;
    }
    total_found += found.size();
  }
  const double min_found = is_ip() ? 0.75 : 0.9;
  EXPECT_GE(total_found, static_cast<size_t>(min_found * kQueries * kRows));
}

TEST_P(AnnJasperEdgeTest, EmptyBuild)
{
  auto idx = build_prefix(0, make_index_params());
  ASSERT_EQ(idx.size(), 0u);
  auto got = run_search(idx, ps_.k, ps_.beam_width);
  for (auto id : got.ids) {
    ASSERT_EQ(id, kNotFound);
  }
  extend_rows(idx, 0, ps_.n_rows);
  got = run_search(idx, ps_.k, ps_.beam_width);
  EXPECT_TRUE(check_recall(got, iota_ids(0, ps_.n_rows), ps_.k, ps_.min_recall));
}

TEST_P(AnnJasperEdgeTest, BuildPasses)
{
  // One pass (alpha only) and three passes (alpha 1.0, then alpha twice) both build a usable graph.
  for (uint32_t passes : {1u, 3u}) {
    auto params         = make_index_params();
    params.build_passes = passes;
    auto idx            = build_prefix(ps_.n_rows, params);
    ASSERT_EQ(idx.size(), static_cast<uint32_t>(ps_.n_rows));
    auto got = run_search(idx, ps_.k, ps_.beam_width);
    EXPECT_TRUE(check_recall(got, iota_ids(0, ps_.n_rows), ps_.k, ps_.min_recall))
      << "build_passes = " << passes;
  }
}

INSTANTIATE_TEST_CASE_P(
  AnnJasperTest,
  AnnJasperEdgeTest,
  ::testing::Values(
    AnnJasperInputs{1000, 16, 32, cuvs::distance::DistanceType::L2Expanded, 10, 64, 0.9},
    AnnJasperInputs{1000, 16, 32, cuvs::distance::DistanceType::InnerProduct, 10, 64, 0.8}));

}  // namespace cuvs::neighbors::jasper
