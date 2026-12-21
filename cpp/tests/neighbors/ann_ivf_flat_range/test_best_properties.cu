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
  }
}

INSTANTIATE_TEST_SUITE_P(Seeds, RangeIvfFlatBestProperty, ::testing::Range<int64_t>(0, kCases));

}  // namespace

}  // namespace cuvs::neighbors::ivf_flat
