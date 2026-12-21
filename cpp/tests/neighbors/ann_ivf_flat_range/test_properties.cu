/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Randomized property tests of IVF-Flat range search: 200 seeded cases of random shape (odd and
// even dimensions up to 320, 1 to 64 lists, up to 3000 rows and 33 queries), metric (L2, L2 sqrt,
// inner product, cosine) and data (Gaussian, clustered, duplicated rows, small integers), with
// radii placed exactly at pair distances, checked against brute force. Every list is probed, so
// the answer is exact up to the fp32 rounding of each pair's distance (its error bound is the tie
// band; none for integer data under L2 and inner product, whose fp32 arithmetic is exact).
// Properties: the uncapped answer, its caller-owned and count-only forms; the result cap with
// `range_select::any` (rows of min(count, max_k) pairs of the uncapped row, exact counts,
// `truncated` iff count > max_k in both forms' statuses); invariance under a permutation of the
// queries, under batching (single queries, a sub-batch, owning-form re-runs), and under an infinite
// probe margin; and monotonicity in the radius (with every list probed). Truncated `any` rows hold
// an unspecified (nondeterministic) subset, so only their size and membership are compared. A case
// is reproduced with
// --gtest_filter=Seeds/RangeIvfFlatProperty.Invariants/<seed>.

#include "../range_property_utils.cuh"
#include "ivf_flat_range_test.cuh"

#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace cuvs::neighbors::ivf_flat {

namespace {

namespace rp = cuvs::neighbors::range_property;

constexpr int64_t kCases = 200;

class RangeIvfFlatProperty : public ::testing::TestWithParam<int64_t> {};

// One seeded case: the answer matches brute force in every form and under the cap, is invariant
// under query order, batching, re-runs and an infinite margin, and is monotone in the radius.
TEST_P(RangeIvfFlatProperty, Invariants)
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

  // brute force; the radii depend on the distances, so the batch is uploaded twice
  std::vector<double> bounds;
  std::vector<double> dist;
  {
    const rp::device_batch qb(res, queries, c.dim, {0.f});
    dist = rt::brute_force_distances<float>(
      res, d_rows.data_handle(), n, qb.queries.data_handle(), nq, c.dim, c.metric, &bounds);
  }
  const auto radii = rp::make_radii(c, dist);
  const rp::device_batch b(res, queries, c.dim, radii);
  const std::vector<double> band = c.exact_arithmetic() ? std::vector<double>{} : bounds;

  // 1. the uncapped answer against brute force
  const auto full = rp::search_owning(res, range_search_params{}, idx, b).rows;
  {
    SCOPED_TRACE("uncapped answer against brute force");
    const auto a = rp::check_answer(full, dist, n, c.metric, radii, band, bounds);
    EXPECT_EQ(a.false_pairs, 0) << a;
    EXPECT_EQ(a.missed, 0) << a;
    EXPECT_EQ(a.bad_dist, 0) << a;
    EXPECT_EQ(a.unsorted, 0) << a;
  }
  const auto counts   = rp::row_lengths(full);
  const int64_t total = full.offsets.back();

  // 2. the caller-owned form, appended at a random slot: the same rows, absolute offsets; then a
  // count-only call (capacity == n_neighbors): exact offsets, nothing written
  {
    SCOPED_TRACE("caller-owned and count-only forms");
    const int64_t n_in = int64_t(c.seed % 7);
    for (int64_t capacity : {n_in + total, n_in}) {
      const auto r = rp::search_caller(res, range_search_params{}, idx, b, n_in, capacity, true);
      EXPECT_EQ(rp::check_offsets(r.rows.offsets, counts, n_in, 0), 0) << "capacity " << capacity;
      EXPECT_EQ(r.n_neighbors, n_in + total);
      EXPECT_EQ(r.totals, counts);
      for (int64_t q = 0; q < nq; q++) {
        if (capacity > n_in) {
          ASSERT_EQ(r.status[q], range_status::complete) << q;
          ASSERT_TRUE(rp::same_row(r.rows, q, full, q)) << q;
        } else {
          EXPECT_EQ(r.status[q], counts[q] == 0 ? range_status::complete : range_status::overflow)
            << q;
        }
      }
    }
  }

  // 3. the owning form's re-runs (a capacity hint of one pair) and an infinite margin (every list)
  {
    SCOPED_TRACE("owning re-runs and an infinite margin");
    range_search_params p;
    p.capacity_hint = 1;
    rt::expect_identical(rp::search_owning(res, p, idx, b).rows, full);
    auto inf          = raft::make_device_vector<float, int64_t>(res, 1);
    const float h_inf = std::numeric_limits<float>::infinity();
    raft::update_device(inf.data_handle(), &h_inf, 1, stream);
    rt::expect_identical(
      rp::search_owning(
        res, range_search_params{}, idx, b, 0, nq, false, raft::make_const_mdspan(inf.view()))
        .rows,
      full);
  }

  // 4. the result cap (range_select::any): rows of min(count, k) pairs of the uncapped rows (the
  // uncapped rows when count <= k), exact counts, statuses `truncated` iff count > k, in both
  // forms (the caller-owned one with n_queries * k slots, which always suffice)
  const auto caps = rp::caps_for(counts, c.seed + 2);
  for (int64_t k : caps) {
    SCOPED_TRACE(::testing::Message() << "max_k " << k);
    range_search_params p;
    p.max_k        = k;
    const auto own = rp::search_owning(res, p, idx, b, true);
    EXPECT_EQ(rp::check_capped_rows(own.rows, full, k), 0);
    EXPECT_EQ(own.totals, counts);
    const auto r = rp::search_caller(res, p, idx, b, 0, nq * k, true);
    EXPECT_EQ(rp::check_offsets(r.rows.offsets, counts, 0, k), 0);
    EXPECT_EQ(r.totals, counts);
    for (int64_t q = 0; q < nq; q++) {
      EXPECT_EQ(own.status[q], rp::capped_status(counts[q], k)) << q;
      EXPECT_EQ(r.status[q], rp::capped_status(counts[q], k)) << q;
    }
    EXPECT_EQ(rp::check_capped_rows(r.rows, full, k), 0);
    if (k > rp::max_of(counts)) { rt::expect_identical(own.rows, full); }
  }

  // 5. a permutation of the queries permutes the rows (uncapped, bit for bit) and the counts and
  // statuses (capped); capped rows of at most k pairs are the uncapped rows
  {
    SCOPED_TRACE("query permutation");
    const auto perm = rp::permutation(nq, c.seed + 3);
    const rp::device_batch bp(
      res, rp::gather(queries, c.dim, perm), c.dim, rp::gather_radii(radii, perm));
    rt::expect_identical(rp::search_owning(res, range_search_params{}, idx, bp).rows,
                         rp::gather_rows(full, perm));
    range_search_params p;
    p.max_k        = caps[caps.size() / 2];
    const auto own = rp::search_owning(res, p, idx, bp, true);
    EXPECT_EQ(rp::check_capped_rows(own.rows, full, p.max_k, perm), 0);
    for (int64_t i = 0; i < nq; i++) {
      EXPECT_EQ(own.totals[i], counts[perm[i]]) << i;
      EXPECT_EQ(own.status[i], rp::capped_status(counts[perm[i]], p.max_k)) << i;
    }
  }

  // 6. threshold monotonicity (every list is probed, so the answer is monotone in the radius): the
  // rows at looser radii hold every pair of the rows, with the same distances
  {
    SCOPED_TRACE("threshold monotonicity");
    const rp::device_batch bl(res, queries, c.dim, rp::looser_radii(radii, c.metric));
    EXPECT_EQ(
      rp::check_subset(full, rp::search_owning(res, range_search_params{}, idx, bl).rows, true), 0);
  }

  // 7. batch invariance: a query alone and a sub-batch get the rows (and capped counts and
  // statuses) they get in the whole batch
  {
    SCOPED_TRACE("batch invariance");
    std::mt19937_64 rng(c.seed + 4);
    const int64_t q0 = int64_t(rng() % nq);
    const int64_t m  = 1 + int64_t(rng() % (nq - q0));
    std::vector<int64_t> order(m);
    std::iota(order.begin(), order.end(), q0);
    const std::vector<std::pair<int64_t, int64_t>> spans = {{q0, 1}, {q0, m}};
    for (auto [first, len] : spans) {
      SCOPED_TRACE(::testing::Message() << "queries [" << first << ", " << first + len << ")");
      const std::vector<int64_t> sub(order.begin(), order.begin() + len);
      rt::expect_identical(rp::search_owning(res, range_search_params{}, idx, b, first, len).rows,
                           rp::gather_rows(full, sub));
      range_search_params p;
      p.max_k        = caps.front();
      const auto own = rp::search_owning(res, p, idx, b, first, len, true);
      EXPECT_EQ(rp::check_capped_rows(own.rows, full, p.max_k, sub), 0);
      for (int64_t i = 0; i < len; i++) {
        EXPECT_EQ(own.totals[i], counts[first + i]) << i;
        EXPECT_EQ(own.status[i], rp::capped_status(counts[first + i], p.max_k)) << i;
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Seeds, RangeIvfFlatProperty, ::testing::Range<int64_t>(0, kCases));

}  // namespace

}  // namespace cuvs::neighbors::ivf_flat
