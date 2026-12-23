/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Randomized property tests of IVF-Flat range search with `range_select::best`, on the 200 seeded
// cases of test_properties.cu (random shapes, metrics, tie-heavy data, radii at pair distances),
// for max_k = 1, one between 2 and the largest row, one above every row, and 0 (whole rows):
// - the rows are, bit for bit, the uncapped answer ranked on the host (by distance, ties by the
//   smaller index) and cut to max_k, and the search's uncapped best rows cut on the host (the
//   selection does not depend on the cap's staging bound); they are the brute-force top-k of the
//   in-range pairs up to the per-pair error bounds (none for exact integer arithmetic);
// - exact counts, and `truncated` iff count > max_k, in both forms;
// - the same bytes from the caller-owned form (n_queries * max_k slots), from a 1 MiB workspace
//   (the owning form searches queries again, with the bound of their kept pairs under a cap),
//   under a permutation of the queries and for a query alone or a sub-batch: best rows are
//   deterministic and batch-invariant, also when truncated.

#include "../range_property_utils.cuh"
#include "ivf_flat_range_test.cuh"

#include <raft/core/resource/device_memory_resource.hpp>

#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/memory_resource>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace cuvs::neighbors::ivf_flat {

namespace {

namespace rp = cuvs::neighbors::range_property;

constexpr int64_t kCases = 200;

class RangeIvfFlatBestProperty : public ::testing::TestWithParam<int64_t> {};

// One seeded case: the best rows under every cap are the host ranking of the uncapped answer, with
// exact counts and statuses in both forms, and are deterministic and batch-invariant.
TEST_P(RangeIvfFlatBestProperty, Invariants)
{
  const auto c = rp::make_case(uint64_t(GetParam()),
                               {DistanceType::L2Expanded,
                                DistanceType::L2Expanded,
                                DistanceType::InnerProduct,
                                DistanceType::CosineExpanded,
                                DistanceType::L2SqrtExpanded});
  SCOPED_TRACE(::testing::Message() << "case " << c);
  raft::resources res;
  auto stream        = raft::resource::get_cuda_stream(res);
  const int64_t n    = c.n_rows;
  const int64_t nq   = c.n_queries;
  const auto rows    = rp::make_rows(c, n, c.seed + 1);
  const auto queries = rp::make_queries(c, rows);
  auto d_rows        = raft::make_device_matrix<float, int64_t>(res, n, c.dim);
  raft::update_device(d_rows.data_handle(), rows.data(), rows.size(), stream);
  index_params ip;
  ip.n_lists                  = c.n_lists;
  ip.metric                   = c.metric;
  ip.kmeans_trainset_fraction = 1.0;
  ip.kmeans_n_iters           = 10;
  const auto idx              = build(res, ip, raft::make_const_mdspan(d_rows.view()));

  std::vector<double> bounds;
  std::vector<double> dist;
  {
    const rp::device_batch qb(res, queries, c.dim, {0.f});
    dist = rt::brute_force_distances<float>(
      res, d_rows.data_handle(), n, qb.queries.data_handle(), nq, c.dim, c.metric, &bounds);
  }
  const auto radii = rp::make_radii(c, dist);
  const rp::device_batch b(res, queries, c.dim, radii);
  if (c.exact_arithmetic()) { std::fill(bounds.begin(), bounds.end(), 0.0); }

  const auto full   = rp::search_owning(res, range_search_params{}, idx, b).rows;
  const auto counts = rp::row_lengths(full);
  range_search_params whole;
  whole.select     = cuvs::neighbors::range_select::best;
  const auto rows0 = rp::search_owning(res, whole, idx, b).rows;
  rt::expect_identical(rows0, rt::best_rows(full, 0, c.metric));

  raft::resources small;
  raft::resource::set_workspace_to_pool_resource(small, size_t{1} << 20);
  std::mt19937_64 rng(c.seed + 5);
  auto caps = rp::caps_for(counts, c.seed + 2);
  caps.push_back(0);
  for (int64_t k : caps) {
    SCOPED_TRACE(::testing::Message() << "max_k " << k);
    range_search_params p;
    p.select        = cuvs::neighbors::range_select::best;
    p.max_k         = k;
    const auto own  = rp::search_owning(res, p, idx, b, true);
    const auto want = rt::best_rows(full, k, c.metric);
    rt::expect_identical(own.rows, want);
    rt::expect_identical(rt::best_rows(rows0, k, c.metric), own.rows);
    EXPECT_EQ(rt::check_best(own.rows, counts, k, dist, bounds, n, c.metric, radii), 0);
    EXPECT_EQ(own.totals, counts);
    for (int64_t q = 0; q < nq; q++) {
      EXPECT_EQ(own.status[q], rp::capped_status(counts[q], k)) << q;
    }
    rt::expect_identical(rp::search_owning(small, p, idx, b).rows, want);
    if (k > 0) {
      const auto r = rp::search_caller(res, p, idx, b, 0, nq * k, true);
      EXPECT_EQ(rp::check_offsets(r.rows.offsets, counts, 0, k), 0);
      EXPECT_EQ(r.totals, counts);
      for (int64_t q = 0; q < nq; q++) {
        ASSERT_EQ(r.status[q], rp::capped_status(counts[q], k)) << q;
        ASSERT_TRUE(rp::same_row(r.rows, q, want, q)) << q;
      }
    }
    // permutation and batch invariance, also of truncated rows
    const auto perm = rp::permutation(nq, c.seed + 3 + k);
    const rp::device_batch bp(
      res, rp::gather(queries, c.dim, perm), c.dim, rp::gather_radii(radii, perm));
    rt::expect_identical(rp::search_owning(res, p, idx, bp).rows, rp::gather_rows(want, perm));
    const int64_t q0                                     = int64_t(rng() % nq);
    const int64_t m                                      = 1 + int64_t(rng() % (nq - q0));
    const std::vector<std::pair<int64_t, int64_t>> spans = {{q0, 1}, {q0, m}};
    for (auto [first, len] : spans) {
      SCOPED_TRACE(::testing::Message() << "queries [" << first << ", " << first + len << ")");
      std::vector<int64_t> sub(len);
      std::iota(sub.begin(), sub.end(), first);
      rt::expect_identical(rp::search_owning(res, p, idx, b, first, len).rows,
                           rp::gather_rows(want, sub));
    }
    // every query alone (the one-query paths of the plan scan and the finalization), for the
    // smallest cap and without one: its row's bytes, count and status, owning and caller-owned
    if (k == 0 || k == caps.front()) {
      for (int64_t q = 0; q < nq; q++) {
        SCOPED_TRACE(::testing::Message() << "query " << q << " alone");
        const std::vector<int64_t> one_q = {q};
        const auto alone                 = rp::search_owning(res, p, idx, b, q, 1, true);
        rt::expect_identical(alone.rows, rp::gather_rows(want, one_q));
        EXPECT_EQ(alone.totals[0], counts[q]);
        EXPECT_EQ(alone.status[0], rp::capped_status(counts[q], k));
        if (k > 0) {
          const rp::device_batch bq(
            res, rp::gather(queries, c.dim, one_q), c.dim, rp::gather_radii(radii, one_q));
          const auto r = rp::search_caller(res, p, idx, bq, 1, 1 + k, true);
          ASSERT_EQ(r.status[0], rp::capped_status(counts[q], k));
          EXPECT_TRUE(rp::same_row(r.rows, 0, rp::gather_rows(want, one_q), 0));
          EXPECT_EQ(r.totals[0], counts[q]);
        }
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Seeds, RangeIvfFlatBestProperty, ::testing::Range<int64_t>(0, kCases));

/**
 * A workspace limit far above the memory behind it (4 GiB over 48 MiB, as when the device holds
 * less than the limit implies: a large index, another process, a sanitizer's shadow memory): the
 * best-k staging sized from the free workspace cannot be allocated whole, and the owning form's
 * rows are still the uncapped answer ranked on the host, bit for bit.
 */
TEST(RangeIvfFlatBestWorkspace, LimitAboveTheMemory)
{
  for (uint64_t seed : {1, 2, 3, 4, 5, 8}) {
    const auto c = rp::make_case(seed,
                                 {DistanceType::L2Expanded,
                                  DistanceType::L2Expanded,
                                  DistanceType::InnerProduct,
                                  DistanceType::CosineExpanded,
                                  DistanceType::L2SqrtExpanded});
    SCOPED_TRACE(::testing::Message() << "case " << c);
    raft::resources res;
    auto stream        = raft::resource::get_cuda_stream(res);
    const auto rows    = rp::make_rows(c, c.n_rows, c.seed + 1);
    const auto queries = rp::make_queries(c, rows);
    auto d_rows        = raft::make_device_matrix<float, int64_t>(res, c.n_rows, c.dim);
    raft::update_device(d_rows.data_handle(), rows.data(), rows.size(), stream);
    index_params ip;
    ip.n_lists                  = c.n_lists;
    ip.metric                   = c.metric;
    ip.kmeans_trainset_fraction = 1.0;
    ip.kmeans_n_iters           = 10;
    const auto idx              = build(res, ip, raft::make_const_mdspan(d_rows.view()));
    std::vector<double> dist;
    {
      const rp::device_batch qb(res, queries, c.dim, {0.f});
      dist = rt::brute_force_distances<float>(res,
                                              d_rows.data_handle(),
                                              c.n_rows,
                                              qb.queries.data_handle(),
                                              c.n_queries,
                                              c.dim,
                                              c.metric);
    }
    const auto radii = rp::make_radii(c, dist);
    const rp::device_batch b(res, queries, c.dim, radii);
    const auto full = rp::search_owning(res, range_search_params{}, idx, b).rows;

    raft::resources tight;
    raft::resource::set_workspace_resource(
      tight,
      rmm::mr::limiting_resource_adaptor(rmm::mr::cuda_memory_resource{}, size_t{48} << 20),
      size_t{4} << 30);
    auto caps = rp::caps_for(rp::row_lengths(full), c.seed + 2);
    caps.push_back(0);
    for (int64_t k : caps) {
      SCOPED_TRACE(::testing::Message() << "max_k " << k);
      range_search_params p;
      p.select = cuvs::neighbors::range_select::best;
      p.max_k  = k;
      rt::expect_identical(rp::search_owning(tight, p, idx, b).rows,
                           rt::best_rows(full, k, c.metric));
    }
  }
}

/**
 * Several large queries in one call under a workspace limit far above the memory behind it (4 GiB
 * over 48 MiB): the call's staging is halved until it can be allocated, and the queries' pairs,
 * which interleave, then complete no row in that call. The owning form packs its next calls to
 * the staging the call got, so every query completes with the answer of an unconstrained search.
 */
TEST(RangeIvfFlatWorkspace, LargeQueriesInOneCall)
{
  raft::resources res;
  auto stream       = raft::resource::get_cuda_stream(res);
  const int64_t n   = 1'000'000;
  const int64_t dim = 8;
  const int64_t n_q = 4;
  std::mt19937_64 rng(7);
  std::uniform_real_distribution<float> u(0.f, 1.f);
  std::vector<float> rows(n * dim);
  for (auto& x : rows) {
    x = u(rng);
  }
  // the same query, near the center: about 3/4 of the rows within the radius
  std::vector<float> queries(n_q * dim, 0.5f);
  std::vector<float> d2(n);
  for (int64_t i = 0; i < n; i++) {
    float s = 0;
    for (int64_t k = 0; k < dim; k++) {
      const float t = rows[i * dim + k] - 0.5f;
      s += t * t;
    }
    d2[i] = s;
  }
  std::vector<float> sorted = d2;
  std::nth_element(sorted.begin(), sorted.begin() + 3 * n / 4, sorted.end());
  const float radius = sorted[3 * n / 4];
  auto d_rows        = raft::make_device_matrix<float, int64_t>(res, n, dim);
  raft::update_device(d_rows.data_handle(), rows.data(), rows.size(), stream);
  index_params ip;
  ip.n_lists                  = 64;
  ip.metric                   = DistanceType::L2Expanded;
  ip.kmeans_trainset_fraction = 0.1;
  ip.kmeans_n_iters           = 5;
  const auto idx              = build(res, ip, raft::make_const_mdspan(d_rows.view()));
  const rp::device_batch b(res, queries, dim, {radius});
  const auto full = rp::search_owning(res, range_search_params{}, idx, b).rows;
  for (int64_t q = 0; q < n_q; q++) {
    ASSERT_GT(full.offsets[q + 1] - full.offsets[q], n / 2) << q;
  }

  raft::resources tight;
  raft::resource::set_workspace_resource(
    tight,
    rmm::mr::limiting_resource_adaptor(rmm::mr::cuda_memory_resource{}, size_t{48} << 20),
    size_t{4} << 30);
  for (bool best : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "best " << best);
    range_search_params p;
    if (best) { p.select = cuvs::neighbors::range_select::best; }
    const auto own = rp::search_owning(tight, p, idx, b).rows;
    rt::expect_identical(own, best ? rt::best_rows(full, 0, DistanceType::L2Expanded) : full);
  }
}

/**
 * A call with `best` and no query stages nothing (not half the free workspace): its workspace peak
 * stays far below one staging, in the caller-owned and the owning forms, capped or not, and it
 * returns an empty result (the caller-owned form's offsets {n_in} and n_neighbors n_in, the owning
 * form's empty rows).
 */
TEST(RangeIvfFlatBestWorkspace, EmptyCallStagesNothing)
{
  const auto c = rp::make_case(1, {DistanceType::L2Expanded});
  SCOPED_TRACE(::testing::Message() << "case " << c);
  raft::resources res;
  auto stream     = raft::resource::get_cuda_stream(res);
  const auto rows = rp::make_rows(c, c.n_rows, c.seed + 1);
  auto d_rows     = raft::make_device_matrix<float, int64_t>(res, c.n_rows, c.dim);
  raft::update_device(d_rows.data_handle(), rows.data(), rows.size(), stream);
  index_params ip;
  ip.n_lists                  = c.n_lists;
  ip.metric                   = c.metric;
  ip.kmeans_trainset_fraction = 1.0;
  ip.kmeans_n_iters           = 10;
  const auto idx              = build(res, ip, raft::make_const_mdspan(d_rows.view()));
  const rp::device_batch none(res, std::vector<float>{}, c.dim, std::vector<float>{1.f});
  // the workspace peak of `run` on resources whose workspace (256 MiB) counts its bytes: one
  // staging with `best` takes half of it (sink and ranking scratch)
  constexpr size_t kLimit = size_t{256} << 20;
  auto workspace_peak     = [&](auto&& run) {
    rmm::mr::cuda_memory_resource upstream;
    rmm::mr::statistics_resource_adaptor stats{upstream};
    {
      raft::resources counted;
      raft::resource::set_workspace_resource(
        counted, cuda::mr::any_device_resource{cuda::mr::device_resource_ref{stats}}, kLimit);
      run(counted);
      raft::resource::sync_stream(counted);
    }
    return stats.get_bytes_counter().peak;
  };
  for (int64_t k : {int64_t{0}, int64_t{2}}) {
    SCOPED_TRACE(::testing::Message() << "max_k " << k);
    range_search_params p;
    p.select = cuvs::neighbors::range_select::best;
    p.max_k  = k;
    rp::search_out e, eo;
    const auto caller_peak = workspace_peak(
      [&](raft::resources const& r) { e = rp::search_caller(r, p, idx, none, 3, 16); });
    EXPECT_LT(caller_peak, int64_t(kLimit / 16));
    EXPECT_EQ(e.rows.offsets, std::vector<int64_t>{3});
    EXPECT_EQ(e.n_neighbors, 3);
    EXPECT_TRUE(e.status.empty());
    const auto owning_peak = workspace_peak(
      [&](raft::resources const& r) { eo = rp::search_owning(r, p, idx, none, true); });
    EXPECT_LT(owning_peak, int64_t(kLimit / 16));
    EXPECT_EQ(eo.rows.offsets, std::vector<int64_t>{0});
    EXPECT_TRUE(eo.rows.indices.empty());
    EXPECT_TRUE(eo.totals.empty());
    EXPECT_TRUE(eo.status.empty());
  }
}

}  // namespace

}  // namespace cuvs::neighbors::ivf_flat
