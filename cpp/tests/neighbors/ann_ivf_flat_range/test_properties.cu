/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Randomized property tests of IVF-Flat range search: 200 seeded cases of random shape (odd and
// even dimensions up to 320, 1 to 64 lists, up to 3000 rows and 33 queries), metric (L2, L2 sqrt,
// inner product, cosine) and data (Gaussian, clustered, duplicated rows, small integers), with
// radii placed exactly at pair distances, checked against brute force. Without a probe margin
// every list is probed, so the answer is exact up to the fp32 rounding of each pair's distance
// (its error bound is the tie band; none for integer data under L2 and inner product, whose fp32
// arithmetic is exact). Truncated `any` rows hold an unspecified (nondeterministic) subset, so
// only their size and membership are compared. A case is reproduced with
// --gtest_filter=Seeds/RangeIvfFlatProperty.Invariants/<seed>.

#include "../range_property_utils.cuh"
#include "ivf_flat_range_test.cuh"

#include <raft/util/integer_utils.hpp>

#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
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
    // every query alone (the one-query paths of the plan scan and the finalization): the bytes
    // of its row in the batch, its count and status, owning and caller-owned forms, with every
    // list probed and with a finite probe margin
    auto margin = raft::make_device_vector<float, int64_t>(res, 1);
    {
      const float h = 0.25f;
      raft::update_device(margin.data_handle(), &h, 1, stream);
    }
    const auto mv = std::make_optional(raft::make_const_mdspan(margin.view()));
    const auto fm = rp::search_owning(res, range_search_params{}, idx, b, 0, nq, false, mv).rows;
    for (int64_t q = 0; q < nq; q++) {
      SCOPED_TRACE(::testing::Message() << "query " << q << " alone");
      const std::vector<int64_t> one_q = {q};
      const auto alone = rp::search_owning(res, range_search_params{}, idx, b, q, 1, true);
      rt::expect_identical(alone.rows, rp::gather_rows(full, one_q));
      EXPECT_EQ(alone.totals[0], counts[q]);
      EXPECT_EQ(alone.status[0], range_status::complete);
      rt::expect_identical(
        rp::search_owning(res, range_search_params{}, idx, b, q, 1, false, mv).rows,
        rp::gather_rows(fm, one_q));
      const rp::device_batch bq(
        res, rp::gather(queries, c.dim, one_q), c.dim, rp::gather_radii(radii, one_q));
      const auto r = rp::search_caller(res, range_search_params{}, idx, bq, 2, 2 + counts[q], true);
      EXPECT_EQ(r.status[0], range_status::complete);
      EXPECT_EQ(r.totals[0], counts[q]);
      EXPECT_EQ(r.n_neighbors, 2 + counts[q]);
      EXPECT_TRUE(rp::same_row(r.rows, 0, rp::gather_rows(full, one_q), 0));
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Seeds, RangeIvfFlatProperty, ::testing::Range<int64_t>(0, kCases));

/** An index and data of the one-query invariance test (RangeIvfFlatOneQuery). */
struct one_query_case {
  int64_t n_rows;
  uint32_t dim;
  uint32_t n_lists;
  DistanceType metric;
  int64_t neighbors;           ///< radii at about this many neighbors per query
  std::vector<int64_t> sizes;  ///< the batches the queries are searched in
};

class RangeIvfFlatOneQuery : public ::testing::TestWithParam<one_query_case> {};

/**
 * A query searched alone (the one-query paths of the plan scan and the finalization, shared with
 * the bit-plane index) gives the bytes of its row in batches of 2 to 128 queries, with its status
 * and count, owning and caller-owned forms: `any` uncapped and capped, `best`, every list and a
 * finite margin, a filter, rows below and above one CTA tile of pairs, 64 or 5,000 lists (a plan
 * scan of several tiles); and a caller-owned output one slot short of its row (overflow) alone and
 * in a batch.
 */
TEST_P(RangeIvfFlatOneQuery, MatchesBatched)
{
  const auto p = GetParam();
  raft::resources res;
  raft::resource::set_workspace_to_pool_resource(res, size_t{2} << 30);
  auto stream      = raft::resource::get_cuda_stream(res);
  const int64_t nq = 48;
  // clustered rows; queries near rows, and a few fresh points
  std::mt19937_64 rng(p.dim * 7 + p.n_lists);
  std::normal_distribution<float> normal(0.f, 1.f);
  std::vector<float> centers(32 * p.dim), data(p.n_rows * p.dim), queries(nq * p.dim);
  for (auto& v : centers) {
    v = 3.f * normal(rng);
  }
  for (int64_t i = 0; i < p.n_rows; i++) {
    const int64_t c = int64_t(rng() % 32);
    for (uint32_t d = 0; d < p.dim; d++) {
      data[i * p.dim + d] = centers[c * p.dim + d] + normal(rng);
    }
  }
  for (int64_t q = 0; q < nq; q++) {
    const int64_t src = int64_t(rng() % p.n_rows);
    for (uint32_t d = 0; d < p.dim; d++) {
      queries[q * p.dim + d] =
        q % 4 == 3 ? 3.f * normal(rng) : data[src * p.dim + d] + 0.2f * normal(rng);
    }
  }
  auto d_rows = raft::make_device_matrix<float, int64_t>(res, p.n_rows, p.dim);
  raft::update_device(d_rows.data_handle(), data.data(), data.size(), stream);
  index_params ip;
  ip.n_lists                  = p.n_lists;
  ip.metric                   = p.metric;
  ip.kmeans_trainset_fraction = 1.0;
  ip.kmeans_n_iters           = 10;
  const auto idx              = build(res, ip, raft::make_const_mdspan(d_rows.view()));
  std::vector<double> dist;
  {
    const rp::device_batch qb(res, queries, p.dim, {0.f});
    dist = rt::brute_force_distances<float>(
      res, d_rows.data_handle(), p.n_rows, qb.queries.data_handle(), nq, p.dim, p.metric);
  }
  auto radii = rt::kth_radii(dist, p.n_rows, nq, p.metric, p.neighbors);
  for (int64_t q = 0; q < nq; q += 17) {  // a few empty answers
    radii[q] = p.metric == DistanceType::InnerProduct ? 1e30f : -1.0f;
  }
  const std::vector<int64_t> check = {0, 1, 5, 17, 23, 42};
  std::vector<uint32_t> words(raft::div_rounding_up_safe<int64_t>(p.n_rows, 32), 0);
  for (int64_t i = 0; i < p.n_rows; i++) {
    if (i % 3 != 0) { words[i / 32] |= 1u << (i % 32); }
  }
  cuvs::core::bitset<uint32_t, int64_t> bs(res, p.n_rows);
  raft::update_device(bs.data(), words.data(), words.size(), stream);
  const cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> filter(bs.view());
  const cuvs::neighbors::filtering::none_sample_filter none{};
  const rp::device_batch all(res, queries, p.dim, radii);
  int64_t mode    = 0;
  auto check_mode = [&](range_search_params sp,
                        bool capped_any,
                        std::optional<float> margin,
                        bool filtered) {
    SCOPED_TRACE(::testing::Message()
                 << "mode " << mode << ": select " << static_cast<int>(sp.select) << " max_k "
                 << sp.max_k << " margin " << (margin.has_value() ? *margin : -1.f) << " filter "
                 << filtered);
    rp::invariance_inputs in;
    in.queries      = &queries;
    in.dim          = p.dim;
    in.radii        = &radii;
    in.margin       = margin;
    in.capped_any   = capped_any;
    in.exact_counts = true;
    rt::host_csr full;
    if (capped_any) {
      auto u  = sp;
      u.max_k = 0;
      auto mv = raft::make_device_vector<float, int64_t>(res, 1);
      std::optional<raft::device_vector_view<const float, int64_t>> mo;
      if (margin.has_value()) {
        const float h = *margin;
        raft::update_device(mv.data_handle(), &h, 1, stream);
        mo = raft::make_const_mdspan(mv.view());
      }
      auto csr = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, nq, p.n_rows);
      if (filtered) {
        range_search(res, u, idx, all.queries_view(0, nq), all.radii_view(0, nq), mo, csr, filter);
      } else {
        range_search(res, u, idx, all.queries_view(0, nq), all.radii_view(0, nq), mo, csr);
      }
      full    = rt::to_host_csr(res, csr);
      in.full = &full;
    }
    const auto bad =
      filtered ? rp::check_one_query_invariance(res, sp, idx, in, check, p.sizes, filter, 91 + mode)
               : rp::check_one_query_invariance(res, sp, idx, in, check, p.sizes, none, 91 + mode);
    EXPECT_EQ(bad.first, 0);
    EXPECT_GT(bad.second, 0) << "no pair compared: the radii give empty rows";
    mode++;
  };
  range_search_params sp;
  // a finite probe margin: the first of these whose rows hold pairs (in the units of the metric's
  // probe gaps)
  float margin = 0.f;
  for (float m : {0.f, 0.25f, 1.f, 4.f, 16.f, 64.f, 256.f}) {
    margin  = m;
    auto mv = raft::make_device_vector<float, int64_t>(res, 1);
    raft::update_device(mv.data_handle(), &m, 1, stream);
    auto csr = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, nq, p.n_rows);
    range_search(res,
                 sp,
                 idx,
                 all.queries_view(0, nq),
                 all.radii_view(0, nq),
                 raft::make_const_mdspan(mv.view()),
                 csr);
    const auto rows = rt::to_host_csr(res, csr);
    int64_t pairs   = 0;  // of the queries the check searches
    for (int64_t q : check) {
      pairs += rows.offsets[q + 1] - rows.offsets[q];
    }
    if (pairs > 0) { break; }
  }
  check_mode(sp, false, std::nullopt, false);  // any, uncapped, every list
  check_mode(sp, false, margin, false);        // a finite margin
  for (int64_t k : {int64_t{10}, p.neighbors}) {
    auto c  = sp;
    c.max_k = k;
    check_mode(c, true, std::nullopt, false);  // capped any
    c.select = cuvs::neighbors::range_select::best;
    check_mode(c, false, std::nullopt, false);  // best
  }
  check_mode(sp, false, std::nullopt, true);  // filtered
  {
    auto c   = sp;
    c.max_k  = 10;
    c.select = cuvs::neighbors::range_select::best;
    check_mode(c, false, margin, true);  // filtered best with a margin
  }

  // overflow: a caller-owned output one slot short of the query's row (the staging still holds the
  // row), alone and in a batch whose other queries find nothing (so the row starts at the same
  // slot): `overflow`, with an exact count and row length
  {
    SCOPED_TRACE("overflow");
    auto csr = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, nq, p.n_rows);
    range_search(res, sp, idx, all.queries_view(0, nq), all.radii_view(0, nq), std::nullopt, csr);
    const auto full = rt::to_host_csr(res, csr);
    int64_t checked = 0;
    for (int64_t q : check) {
      const int64_t cnt = full.offsets[q + 1] - full.offsets[q];
      if (cnt == 0) { continue; }
      for (int64_t m : {int64_t{1}, int64_t{16}}) {
        const int64_t pos = m / 2;
        std::vector<int64_t> order(m, q);
        std::vector<float> r(m, p.metric == DistanceType::InnerProduct ? 1e30f : -1.0f);
        r[pos] = radii[q];
        const rp::device_batch b(res, rp::gather(queries, p.dim, order), p.dim, r);
        const int64_t n_in = 2, capacity = n_in + cnt - 1;
        auto offs         = raft::make_device_vector<int64_t, int64_t>(res, m + 1);
        auto inds         = raft::make_device_vector<int64_t, int64_t>(res, capacity);
        auto dsts         = raft::make_device_vector<float, int64_t>(res, capacity);
        auto nn           = raft::make_device_scalar<int64_t>(res, n_in);
        auto status       = raft::make_device_vector<range_status, int64_t>(res, m);
        auto tot          = raft::make_device_vector<int64_t, int64_t>(res, m);
        auto c            = sp;
        c.total_neighbors = tot.view();
        range_search(res,
                     c,
                     idx,
                     b.queries_view(0, m),
                     b.radii_view(0, m),
                     std::nullopt,
                     offs.view(),
                     inds.view(),
                     std::make_optional(dsts.view()),
                     nn.view(),
                     std::make_optional(status.view()));
        const auto hs = rp::to_host(res, status.data_handle(), m);
        const auto ht = rp::to_host(res, tot.data_handle(), m);
        const auto ho = rp::to_host(res, offs.data_handle(), m + 1);
        EXPECT_EQ(hs[pos], range_status::overflow) << "query " << q << " in " << m;
        EXPECT_EQ(ht[pos], cnt) << "query " << q << " in " << m;
        EXPECT_EQ(ho[pos + 1] - ho[pos], cnt) << "query " << q << " in " << m;
        EXPECT_EQ(rp::to_host(res, nn.data_handle(), 1)[0], n_in + cnt);
        checked++;
      }
    }
    EXPECT_GT(checked, 0);
  }
}

INSTANTIATE_TEST_SUITE_P(
  RangeIvfFlatOneQuery,
  RangeIvfFlatOneQuery,
  ::testing::Values(one_query_case{20000, 96, 64, DistanceType::L2Expanded, 40, {2, 16, 128}},
                    one_query_case{20000, 96, 64, DistanceType::InnerProduct, 40, {2, 16}},
                    one_query_case{12000, 128, 64, DistanceType::CosineExpanded, 40, {2, 16}},
                    one_query_case{
                      20000, 64, 5000, DistanceType::L2SqrtExpanded, 300, {2, 16, 128}},
                    one_query_case{20000, 96, 5000, DistanceType::L2Expanded, 3000, {2, 16}}));

}  // namespace

}  // namespace cuvs::neighbors::ivf_flat
