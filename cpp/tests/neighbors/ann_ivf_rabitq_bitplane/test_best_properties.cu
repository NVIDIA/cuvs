/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Randomized property tests of the bit-plane IVF-RaBitQ range search with `range_select::best`, on
// the 200 seeded cases of test_range_properties.cu (random shapes, metrics, tie-heavy data, level
// schedules, radii at pair distances; certified probing at a failure probability of 1e-12). With
// the Haar rotation:
// - the best rows are the uncapped exact-mode answer ranked on the host (by distance, ties by the
//   smaller index) and cut to max_k, bit for bit: max_k = 1, one between 2 and the largest row, one
//   above every row, and 0 (whole rows ranked), with and without `exact_totals`; the same rows the
//   search returns without a cap, cut on the host (pruning before the exact level, which needs a
//   cap and a refine level, changes no row); and the brute-force top-k of the in-range pairs up to
//   the per-pair fp32 error bounds;
// - counts exact with `exact_totals` (or no cap, or max_k >= count), else in [max_k, count];
//   `truncated` iff count > max_k (either at count == max_k without exact totals);
// - the same bytes from the caller-owned form (n_queries * max_k slots), from tiny candidate
//   buffers (owning-form re-runs), from other internal batch sizes, under a permutation of the
//   queries and for a query alone or a sub-batch (also truncated rows: best is deterministic), and
//   from a second index of the same rows whose level count differs (one level: no pruning).
// With fht_kac (Haar-model bounds), only the row structure, counts and statuses are checked.
// IvfRabitqRangeBestFailingBounds checks the structure of best rows when code bounds fail often
// (failure probabilities up to 0.5): valid, distinct, in-range indices, sorted from the best, as
// many as the row's own count allows.

#include "../../../src/neighbors/ivf_rabitq/bitplane/search.cuh"
#include "../range_property_utils.cuh"
#include "bitplane_test_data.cuh"

#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace cuvs::neighbors::ivf_rabitq {

namespace {

namespace rp = cuvs::neighbors::range_property;
namespace rt = cuvs::neighbors::range_test;
using cuvs::distance::DistanceType;

constexpr int64_t kCases = 200;

/** A level schedule of 1 to 8 bits: one level, or several (pruning needs a refine level). */
auto random_index_params(const rp::range_case& c, uint64_t seed, bool haar, bool one_level)
  -> bitplane_index_params
{
  std::mt19937_64 rng(seed);
  bitplane_index_params ip;
  ip.metric  = c.metric;
  ip.n_lists = c.n_lists;
  ip.level_bits.push_back(rp::pick<uint32_t>(rng, {1, 2, 4}));
  uint32_t bits = ip.level_bits[0];
  for (uint32_t extra = one_level ? 0 : 1 + uint32_t(rng() % 3); extra > 0 && bits < 8; extra--) {
    const uint32_t b = std::min<uint32_t>(1 + uint32_t(rng() % 4), 8 - bits);
    ip.level_bits.push_back(b);
    bits += b;
  }
  ip.bits_per_dim   = bits;
  ip.level0_factors = rng() % 5 == 0 ? factor_dtype::float16 : factor_dtype::float32;
  ip.kmeans_type    = rng() % 4 == 0 ? cuvs::cluster::kmeans::kmeans_type::KMeans
                                     : cuvs::cluster::kmeans::kmeans_type::KMeansBalanced;
  ip.kmeans_n_iters = 10;
  ip.rotation       = haar ? rotation_kind::haar : rotation_kind::fht_kac;
  ip.seed           = seed;
  return ip;
}

class IvfRabitqRangeBestProperty : public ::testing::TestWithParam<int64_t> {};

/** One seeded case: the `best` properties listed at the top of this file. */
TEST_P(IvfRabitqRangeBestProperty, Invariants)
{
  const auto c = rp::make_case(uint64_t(GetParam()),
                               {DistanceType::L2Expanded,
                                DistanceType::L2Expanded,
                                DistanceType::InnerProduct,
                                DistanceType::CosineExpanded});
  std::mt19937_64 rng(c.seed + 60);
  const bool haar      = rng() % 7 != 0;
  const bool one_level = rng() % 4 == 0;
  const auto ip        = random_index_params(c, c.seed + 61, haar, one_level);
  SCOPED_TRACE(::testing::Message()
               << "case " << c << " levels " << ip.level_bits.size() << " haar " << haar);
  raft::resources res;
  auto stream        = raft::resource::get_cuda_stream(res);
  const int64_t n    = c.n_rows;
  const int64_t nq   = c.n_queries;
  const auto rows    = rp::make_rows(c, n, c.seed + 1);
  const auto queries = rp::make_queries(c, rows);
  auto d_rows        = raft::make_device_matrix<float, int64_t>(res, n, c.dim);
  raft::update_device(d_rows.data_handle(), rows.data(), rows.size(), stream);
  const auto index = build(res, ip, raft::make_const_mdspan(d_rows.view()));

  std::vector<double> bounds;
  std::vector<double> dist;
  {
    const rp::device_batch qb(res, queries, c.dim, {0.f});
    dist = rt::brute_force_distances<float>(
      res, d_rows.data_handle(), n, qb.queries.data_handle(), nq, c.dim, c.metric, &bounds);
  }
  const auto radii = rp::make_radii(c, dist);
  const rp::device_batch b(res, queries, c.dim, radii);

  range_search_params ex;
  ex.failure_probability = 1e-12;
  ex.exact               = true;
  const auto full        = rp::search_owning(res, ex, index, b).rows;
  const auto counts      = rp::row_lengths(full);
  range_search_params best;
  best.failure_probability = 1e-12;
  best.select              = cuvs::neighbors::range_select::best;
  const auto rows0         = rp::search_owning(res, best, index, b).rows;
  if (haar) { rt::expect_identical(rows0, rt::best_rows(full, 0, c.metric)); }

  // a second index of the same rows with the other kind of level schedule (Haar, every other case)
  std::optional<bitplane_index<float, int64_t>> index2;
  if (haar && c.seed % 2 == 1) {
    auto ip2    = random_index_params(c, c.seed + 62, true, !one_level);
    ip2.n_lists = std::min<uint32_t>(uint32_t(n), rp::pick<uint32_t>(rng, {1, 3, 8, 16, 32, 64}));
    index2.emplace(build(res, ip2, raft::make_const_mdspan(d_rows.view())));
  }

  auto caps = rp::caps_for(counts, c.seed + 2);
  caps.push_back(0);
  for (int64_t k : caps) {
    for (bool exact_totals : {true, false}) {
      if (k == 0 && !exact_totals) { continue; }
      SCOPED_TRACE(::testing::Message() << "max_k " << k << " exact_totals " << exact_totals);
      auto p          = best;
      p.max_k         = k;
      p.exact_totals  = exact_totals;
      const auto own  = rp::search_owning(res, p, index, b, true);
      const auto want = haar ? rt::best_rows(full, k, c.metric) : own.rows;
      rt::expect_identical(own.rows, want);
      rt::expect_identical(rt::best_rows(rows0, k, c.metric), own.rows);
      if (haar) {
        EXPECT_EQ(rt::check_best(own.rows, counts, k, dist, bounds, n, c.metric, radii), 0);
      }
      // counts and statuses: exact without a cap, with exact totals, or when the cap holds the row
      for (int64_t q = 0; q < nq; q++) {
        const bool exact_count = exact_totals || k == 0 || k >= counts[q];
        if (exact_count) {
          EXPECT_EQ(own.totals[q], counts[q]) << q;
        } else {
          EXPECT_GE(own.totals[q], k) << q;
          EXPECT_LE(own.totals[q], counts[q]) << q;
        }
        if (exact_totals || counts[q] != k) {
          EXPECT_EQ(own.status[q], rp::capped_status(counts[q], k)) << q;
        }
        ASSERT_EQ(own.rows.offsets[q + 1] - own.rows.offsets[q],
                  k > 0 ? std::min(counts[q], k) : counts[q])
          << q;
      }
      if (k > 0) {
        const auto r = rp::search_caller(res, p, index, b, 0, nq * k, true);
        EXPECT_EQ(rp::check_offsets(r.rows.offsets, counts, 0, k), 0);
        for (int64_t q = 0; q < nq; q++) {
          ASSERT_TRUE(rp::written(r, q)) << q;
          ASSERT_TRUE(rp::same_row(r.rows, q, want, q)) << q;
          EXPECT_EQ(r.totals[q], own.totals[q]) << q;
        }
      }
      // re-runs (tiny candidate buffers) and internal batches
      {
        auto pr          = p;
        pr.band_capacity = 1 + int64_t(rng() % 64);
        rt::expect_identical(rp::search_owning(res, pr, index, b).rows, want);
        pr           = p;
        pr.max_batch = 1 + int64_t(rng() % nq);
        rt::expect_identical(rp::search_owning(res, pr, index, b).rows, want);
      }
      // permutation and batch invariance, also of truncated rows
      const auto perm = rp::permutation(nq, c.seed + 3 + k);
      const rp::device_batch bp(
        res, rp::gather(queries, c.dim, perm), c.dim, rp::gather_radii(radii, perm));
      rt::expect_identical(rp::search_owning(res, p, index, bp).rows, rp::gather_rows(want, perm));
      const int64_t q0                                     = int64_t(rng() % nq);
      const int64_t m                                      = 1 + int64_t(rng() % (nq - q0));
      const std::vector<std::pair<int64_t, int64_t>> spans = {{q0, 1}, {q0, m}};
      for (auto [first, len] : spans) {
        SCOPED_TRACE(::testing::Message() << "queries [" << first << ", " << first + len << ")");
        std::vector<int64_t> sub(len);
        std::iota(sub.begin(), sub.end(), first);
        rt::expect_identical(rp::search_owning(res, p, index, b, first, len).rows,
                             rp::gather_rows(want, sub));
      }
      // every query alone (the one-query paths of the rotation, the plan scan and the
      // finalization), for the smallest cap and without one: its row's bytes, count and status, in
      // the owning and caller-owned forms
      if (exact_totals && (k == 0 || k == caps.front())) {
        for (int64_t q = 0; q < nq; q++) {
          SCOPED_TRACE(::testing::Message() << "query " << q << " alone");
          const std::vector<int64_t> one_q = {q};
          const auto alone                 = rp::search_owning(res, p, index, b, q, 1, true);
          rt::expect_identical(alone.rows, rp::gather_rows(want, one_q));
          EXPECT_EQ(alone.totals[0], own.totals[q]);
          EXPECT_EQ(alone.status[0], own.status[q]);
          if (k > 0) {
            const rp::device_batch bq(
              res, rp::gather(queries, c.dim, one_q), c.dim, rp::gather_radii(radii, one_q));
            const auto r = rp::search_caller(res, p, index, bq, 1, 1 + k, true);
            ASSERT_TRUE(rp::written(r, 0));
            EXPECT_TRUE(rp::same_row(r.rows, 0, rp::gather_rows(want, one_q), 0));
            EXPECT_EQ(r.totals[0], own.totals[q]);
          }
        }
      }
      if (index2.has_value()) {
        SCOPED_TRACE("second index");
        rt::expect_identical(rp::search_owning(res, p, *index2, b).rows, want);
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Seeds, IvfRabitqRangeBestProperty, ::testing::Range<int64_t>(0, kCases));

/**
 * A workspace limit far above the memory behind it (4 GiB over 48 MiB, as when the device holds
 * less than the limit implies: a large index, another process, a sanitizer's shadow memory): the
 * best-k staging sized from the free workspace (2^20 slots per query, of at least two queries)
 * cannot be allocated whole, and the owning form's rows are still the uncapped exact-mode answer
 * ranked on the host, bit for bit (Haar rotation).
 */
TEST(IvfRabitqRangeBestWorkspace, LimitAboveTheMemory)
{
  for (uint64_t seed : {1, 2, 3, 4, 5, 8}) {
    auto c = rp::make_case(seed,
                           {DistanceType::L2Expanded,
                            DistanceType::L2Expanded,
                            DistanceType::InnerProduct,
                            DistanceType::CosineExpanded});
    // one query's staging (32 MiB) can fit in the 48 MiB
    c.n_queries   = std::max<int64_t>(c.n_queries, 2);
    const auto ip = random_index_params(c, c.seed + 61, true, c.seed % 2 == 0);
    SCOPED_TRACE(::testing::Message() << "case " << c << " levels " << ip.level_bits.size());
    raft::resources res;
    auto stream        = raft::resource::get_cuda_stream(res);
    const auto rows    = rp::make_rows(c, c.n_rows, c.seed + 1);
    const auto queries = rp::make_queries(c, rows);
    auto d_rows        = raft::make_device_matrix<float, int64_t>(res, c.n_rows, c.dim);
    raft::update_device(d_rows.data_handle(), rows.data(), rows.size(), stream);
    const auto index = build(res, ip, raft::make_const_mdspan(d_rows.view()));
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
    range_search_params ex;
    ex.failure_probability = 1e-12;
    ex.exact               = true;
    const auto full        = rp::search_owning(res, ex, index, b).rows;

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
      p.failure_probability = 1e-12;
      p.select              = cuvs::neighbors::range_select::best;
      p.max_k               = k;
      rt::expect_identical(rp::search_owning(tight, p, index, b).rows,
                           rt::best_rows(full, k, c.metric));
    }
  }
}

/**
 * The structure of best rows, whatever the code levels decided: every row (of a written status,
 * if `status` is given) holds min(totals[q], k) pairs (its own count, capped) of distinct dataset
 * indices in [0, n), each in range by brute force up to its fp32 error bound and with its distance
 * within that bound, sorted from the best (by distance, ties by the smaller index). Returns the
 * number of failing rows.
 */
auto check_best_structure(const rt::host_csr& got,
                          const std::vector<range_status>* status,
                          const std::vector<int64_t>& totals,
                          int64_t k,
                          const std::vector<double>& dist,
                          const std::vector<double>& bounds,
                          int64_t n,
                          DistanceType metric,
                          const std::vector<float>& radii) -> int64_t
{
  int64_t bad = 0;
  std::vector<char> seen(n);
  for (int64_t q = 0; q < got.n_rows(); q++) {
    if (status != nullptr && (*status)[q] != range_status::complete &&
        (*status)[q] != range_status::truncated) {
      continue;
    }
    const double r = radii[radii.size() == 1 ? 0 : q];
    std::fill(seen.begin(), seen.end(), 0);
    std::string why;
    const int64_t len = got.offsets[q + 1] - got.offsets[q];
    if (len != std::min(totals[q], k)) {
      why = "length " + std::to_string(len) + " != min(its count " + std::to_string(totals[q]) +
            ", max_k)";
    }
    for (int64_t i = got.offsets[q]; why.empty() && i < got.offsets[q + 1]; i++) {
      const int64_t x = got.indices[i];
      if (x < 0 || x >= n) {
        why = "index " + std::to_string(x) + " is not a row";
        break;
      }
      if (seen[x] != 0) {
        why = "index " + std::to_string(x) + " twice";
        break;
      }
      seen[x]        = 1;
      const double d = dist[q * n + x];
      const double t = bounds[q * n + x] + 0x1p-23 * std::abs(d) + 1e-30;
      if (!rt::within(metric, d, r) && !(std::abs(d - r) <= t)) {
        why = "index " + std::to_string(x) + " is out of range";
      } else if (!(std::abs(double(got.distances[i]) - d) <= t)) {
        why = "index " + std::to_string(x) + " has distance " + std::to_string(got.distances[i]) +
              ", not " + std::to_string(d);
      } else if (i > got.offsets[q]) {
        const uint32_t a = rt::best_rank(got.distances[i - 1], metric);
        const uint32_t b = rt::best_rank(got.distances[i], metric);
        if (!(a < b || (a == b && got.indices[i - 1] < x))) {
          why = "not sorted from the best at " + std::to_string(i - got.offsets[q]);
        }
      }
    }
    if (!why.empty()) {
      if (bad < 3) {
        ADD_FAILURE() << "row " << q << " (status " << (status != nullptr ? int((*status)[q]) : -1)
                      << "): " << why;
      }
      bad++;
    }
  }
  return bad;
}

/**
 * Fills the free workspace of `res` (a pool, which hands the same memory out again) with all-ones
 * bytes, so that a staging slot a search reads without writing shows as index -1 (NaN).
 */
void poison_workspace(raft::resources const& res)
{
  auto stream        = raft::resource::get_cuda_stream(res);
  const size_t bytes = raft::resource::get_workspace_free_bytes(res) / 4096 * 4096;
  rmm::device_uvector<uint8_t> junk(bytes, stream, raft::resource::get_workspace_resource_ref(res));
  RAFT_CUDA_TRY(cudaMemsetAsync(junk.data(), 0xff, bytes, stream.get()));
}

class IvfRabitqRangeBestFailingBounds : public ::testing::TestWithParam<int64_t> {};

/**
 * Best rows keep their structure when code bounds fail (failure probabilities from the default
 * 1e-5 to 0.5, so that decisions and pruning trust wrong intervals): every row of the owning form
 * and every written row of the caller-owned form passes check_best_structure (no other query's
 * pair, unwritten slot, out-of-range pair or short row), in a poisoned pool workspace and with
 * all-ones caller buffers. Caps of 1, 2 to 4 and 5 to 16 pairs, with and without exact totals, on
 * refine levels (pruning on) or, every other case, only 1-bit levels; those coarse cases are also
 * searched with radii at the 1st to 5th percentile of each query's distances, max_k 1 or 2 and
 * p = 0.5. A failing bound may decide or prune a pair wrongly, so the rows are asserted to be the
 * exact-mode answer ranked on the host only at the default failure probability.
 */
TEST_P(IvfRabitqRangeBestFailingBounds, RowsKeepTheirStructure)
{
  const auto c = rp::make_case(uint64_t(GetParam()),
                               {DistanceType::L2Expanded,
                                DistanceType::L2Expanded,
                                DistanceType::InnerProduct,
                                DistanceType::CosineExpanded});
  std::mt19937_64 rng(c.seed + 70);
  // a random schedule with refine levels, or (every other case) a coarse one of 1-bit levels, whose
  // wide intervals let failing bounds accept, prune and reject many pairs
  auto ip = random_index_params(c, c.seed + 71, true, false);
  if (c.seed % 2 == 1) {
    ip.level_bits   = rng() % 2 == 0 ? std::vector<uint32_t>{1, 1} : std::vector<uint32_t>{1, 1, 1};
    ip.bits_per_dim = uint32_t(ip.level_bits.size());
  }
  SCOPED_TRACE(::testing::Message() << "case " << c << " levels " << ip.level_bits.size()
                                    << " bits " << ip.bits_per_dim);
  raft::resources res;
  auto stream        = raft::resource::get_cuda_stream(res);
  const int64_t n    = c.n_rows;
  const int64_t nq   = c.n_queries;
  const auto rows    = rp::make_rows(c, n, c.seed + 1);
  const auto queries = rp::make_queries(c, rows);
  auto d_rows        = raft::make_device_matrix<float, int64_t>(res, n, c.dim);
  raft::update_device(d_rows.data_handle(), rows.data(), rows.size(), stream);
  const auto index = build(res, ip, raft::make_const_mdspan(d_rows.view()));
  std::vector<double> bounds;
  std::vector<double> dist;
  {
    const rp::device_batch qb(res, queries, c.dim, {0.f});
    dist = rt::brute_force_distances<float>(
      res, d_rows.data_handle(), n, qb.queries.data_handle(), nq, c.dim, c.metric, &bounds);
  }
  const auto radii = rp::make_radii(c, dist);
  const rp::device_batch b(res, queries, c.dim, radii);
  // a pool workspace, poisoned before every best search (see poison_workspace)
  raft::resources pres;
  raft::resource::set_workspace_to_pool_resource(pres, size_t{64} << 20);
  const std::vector<int64_t> caps = {1, 2 + int64_t(rng() % 3), 5 + int64_t(rng() % 12)};

  // the exact-mode answer at the default failure probability (the rows are held to it only there)
  range_search_params ex;
  ex.failure_probability = 1e-5;
  ex.exact               = true;
  const auto full        = rp::search_owning(res, ex, index, b).rows;
  for (double fp : {1e-5, 0.05, 0.2, 0.35, 0.5 - 1e-9}) {
    for (int64_t k : caps) {
      for (bool exact_totals : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "failure_probability " << fp << " max_k " << k
                                          << " exact_totals " << exact_totals);
        range_search_params p;
        p.failure_probability = fp;
        p.select              = cuvs::neighbors::range_select::best;
        p.max_k               = k;
        p.exact_totals        = exact_totals;
        poison_workspace(pres);
        const auto own = rp::search_owning(pres, p, index, b, true);
        EXPECT_EQ(
          check_best_structure(own.rows, nullptr, own.totals, k, dist, bounds, n, c.metric, radii),
          0)
          << "owning form";
        poison_workspace(pres);
        const auto r = rp::search_caller(pres, p, index, b, 0, nq * k, true);
        EXPECT_EQ(
          check_best_structure(r.rows, &r.status, r.totals, k, dist, bounds, n, c.metric, radii), 0)
          << "caller-owned form";
        // decisions: the exact-mode answer ranked (at the default failure probability)
        if (fp <= 1e-5) {
          const auto want = rt::best_rows(full, k, c.metric);
          int64_t differ  = 0;
          for (int64_t q = 0; q < nq; q++) {
            differ += rp::same_row(own.rows, q, want, q) ? 0 : 1;
          }
          EXPECT_EQ(differ, 0) << "owning rows that are not the exact-mode answer ranked";
        }
      }
    }
  }

  // the coarse schedules again, with radii at the 1st to 5th percentile of each query's distances
  // (many candidates near both the radius and the max_k-th bound), max_k 1 or 2 and p = 0.5: the
  // shape in which a failing bound can let a pair be pruned against an out-of-range witness
  if (c.seed % 2 == 1) {
    std::vector<float> near(nq);
    std::vector<double> row;
    for (int64_t q = 0; q < nq; q++) {
      row.clear();
      for (int64_t x = 0; x < n; x++) {
        if (!std::isnan(dist[q * n + x])) { row.push_back(dist[q * n + x]); }
      }
      if (row.empty()) {
        near[q] = std::numeric_limits<float>::quiet_NaN();
        continue;
      }
      std::sort(row.begin(), row.end());
      if (rt::similarity(c.metric)) { std::reverse(row.begin(), row.end()); }
      const double pct = 0.01 * double(1 + rng() % 5);
      near[q]          = static_cast<float>(row[std::min<size_t>(row.size() - 1, size_t(pct * n))]);
    }
    const rp::device_batch bn(res, queries, c.dim, near);
    for (int64_t k : {int64_t{1}, int64_t{2}}) {
      for (bool exact_totals : {false, true}) {
        SCOPED_TRACE(::testing::Message()
                     << "radii near the best, max_k " << k << " exact_totals " << exact_totals);
        range_search_params p;
        p.failure_probability = 0.5 - 1e-9;
        p.select              = cuvs::neighbors::range_select::best;
        p.max_k               = k;
        p.exact_totals        = exact_totals;
        poison_workspace(pres);
        const auto own = rp::search_owning(pres, p, index, bn, true);
        EXPECT_EQ(
          check_best_structure(own.rows, nullptr, own.totals, k, dist, bounds, n, c.metric, near),
          0)
          << "owning form";
        poison_workspace(pres);
        const auto r = rp::search_caller(pres, p, index, bn, 0, nq * k, true);
        EXPECT_EQ(
          check_best_structure(r.rows, &r.status, r.totals, k, dist, bounds, n, c.metric, near), 0)
          << "caller-owned form";
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Seeds,
                         IvfRabitqRangeBestFailingBounds,
                         ::testing::Range<int64_t>(0, kCases));

/**
 * The staging of a call with `best` is at most its queries' check buffers: n_queries x the band
 * capacity (an explicit one exactly, else the default share between 2^14 and 2^20 per query),
 * whatever the free workspace. A bound made too low (the test control) only costs
 * re-runs or statuses: the caller-owned form writes no wrong row (the rows that do not fit are not
 * written), and the owning form searches those queries again, with the uncapped exact-mode answer
 * ranked as the result (Haar rotation), bit for bit. A call without a query stages nothing.
 */
TEST(IvfRabitqRangeBestStaging, BoundedByTheCheckBuffers)
{
  namespace bp  = detail::bitplane;
  const auto c  = rp::make_case(11, {DistanceType::L2Expanded});
  const auto ip = random_index_params(c, c.seed + 61, true, false);
  SCOPED_TRACE(::testing::Message() << "case " << c << " levels " << ip.level_bits.size());
  raft::resources res;
  auto stream        = raft::resource::get_cuda_stream(res);
  const int64_t n    = c.n_rows;
  const int64_t nq   = c.n_queries;
  const auto rows    = rp::make_rows(c, n, c.seed + 1);
  const auto queries = rp::make_queries(c, rows);
  auto d_rows        = raft::make_device_matrix<float, int64_t>(res, n, c.dim);
  raft::update_device(d_rows.data_handle(), rows.data(), rows.size(), stream);
  const auto index = build(res, ip, raft::make_const_mdspan(d_rows.view()));
  std::vector<double> dist;
  {
    const rp::device_batch qb(res, queries, c.dim, {0.f});
    dist = rt::brute_force_distances<float>(
      res, d_rows.data_handle(), n, qb.queries.data_handle(), nq, c.dim, c.metric);
  }
  const auto radii = rp::make_radii(c, dist);
  const rp::device_batch b(res, queries, c.dim, radii);
  range_search_params ex;
  ex.failure_probability = 1e-12;
  ex.exact               = true;
  const auto full        = rp::search_owning(res, ex, index, b).rows;
  const int64_t total    = full.offsets.back() - full.offsets.front();
  ASSERT_GT(total, nq) << "the case needs queries with more than one pair";
  range_search_params best;
  best.failure_probability = 1e-12;
  best.select              = cuvs::neighbors::range_select::best;
  auto& tc                 = bp::best_staging_test_control();

  // the default share: n_queries x [2^14, 2^20] at most
  const auto ranked = rt::best_rows(full, 0, c.metric);
  tc                = {};
  const auto r      = rp::search_caller(res, best, index, b, 0, std::max<int64_t>(total, 1));
  EXPECT_EQ(tc.calls, 1);
  EXPECT_LE(tc.last, tc.last_bound);
  EXPECT_EQ(tc.last_bound % uint64_t(nq), 0u);
  EXPECT_GE(tc.last_bound / uint64_t(nq), uint64_t(bp::kMinDefaultBandCapacity));
  EXPECT_LE(tc.last_bound / uint64_t(nq), uint64_t(bp::kMaxDefaultBandCapacity));
  rt::expect_identical(r.rows, ranked);

  // an explicit band capacity: exactly n_queries x band_capacity slots, which the call's pairs
  // never overflow (a query whose pairs do not fit its check buffer is `incomplete`), on the
  // caller-owned and the trace paths
  for (int64_t bc : {int64_t{1}, int64_t{4096}}) {
    SCOPED_TRACE(::testing::Message() << "band_capacity " << bc);
    auto p          = best;
    p.band_capacity = bc;
    tc              = {};
    const auto rb   = rp::search_caller(res, p, index, b, 0, std::max<int64_t>(total, 1));
    EXPECT_EQ(tc.calls, 1);
    EXPECT_EQ(tc.last_bound, uint64_t(nq) * uint64_t(bc));
    EXPECT_EQ(tc.last, uint64_t(nq) * uint64_t(bc));
    int64_t incomplete = 0;
    for (int64_t q = 0; q < nq; q++) {
      EXPECT_NE(rb.status[q], range_status::overflow) << "query " << q;
      if (rp::written(rb, q)) { EXPECT_TRUE(rp::same_row(rb.rows, q, ranked, q)) << "query " << q; }
      if (rb.status[q] == range_status::incomplete) { incomplete++; }
    }
    // one pair per query (and more pairs than queries, asserted above): some check buffer is full
    if (bc == 1) { EXPECT_GT(incomplete, 0) << "no query filled its check buffer"; }
    tc = {};
    const auto tr =
      bp::trace_range_search(res, p, index, b.queries_view(0, nq), b.radii_view(0, nq));
    EXPECT_EQ(tc.calls, 1);
    EXPECT_EQ(tc.last, uint64_t(nq) * uint64_t(bc));
    EXPECT_LE(uint64_t(tr.staged), tc.last) << "pairs pushed to the sink, staged or lost";
  }

  // a bound of one pair per query: no wrong row, the owning form's re-runs give the answer
  const auto counts = rp::row_lengths(full);
  for (int64_t k : {int64_t{0}, int64_t{2}}) {
    SCOPED_TRACE(::testing::Message() << "max_k " << k);
    const auto want = rt::best_rows(full, k, c.metric);
    // the pairs the exact level stages at least (pruning keeps a capped query's max_k best)
    int64_t staged_min = 0;
    for (auto cnt : counts) {
      staged_min += k > 0 ? std::min(cnt, k) : cnt;
    }
    auto p         = best;
    p.max_k        = k;
    tc             = {};
    tc.pq          = 1;
    const auto low = rp::search_caller(res, p, index, b, 0, k > 0 ? nq * k : total);
    EXPECT_EQ(tc.last, uint64_t(nq));
    int64_t not_written = 0;
    for (int64_t q = 0; q < nq; q++) {
      if (rp::written(low, q)) {
        EXPECT_TRUE(rp::same_row(low.rows, q, want, q)) << "query " << q;
      } else {
        EXPECT_TRUE(low.status[q] == range_status::overflow ||
                    low.status[q] == range_status::incomplete)
          << "query " << q;
        not_written++;
      }
    }
    if (staged_min > nq) { EXPECT_GT(not_written, 0) << "the low bound left no query out"; }
    tc          = {};
    tc.pq       = 1;
    tc.pq_calls = 1;
    rt::expect_identical(rp::search_owning(res, p, index, b).rows, want);
    if (staged_min > nq) {
      EXPECT_GT(tc.calls, 1) << "the owning form searched the queries the low bound left out again";
    }
  }

  // a call without a query stages nothing (not the workspace budget) and returns an empty result:
  // the caller-owned form's offsets {n_in} and n_neighbors n_in, the owning form's empty rows (an
  // uncapped owning call searches once, over no query; a capped one does not search)
  const rp::device_batch none(res, std::vector<float>{}, c.dim, std::vector<float>{radii.front()});
  for (int64_t k : {int64_t{0}, int64_t{2}}) {
    SCOPED_TRACE(::testing::Message() << "no query, max_k " << k);
    auto p       = best;
    p.max_k      = k;
    tc           = {};
    const auto e = rp::search_caller(res, p, index, none, 3, 16);
    EXPECT_EQ(tc.calls, 1);
    EXPECT_EQ(tc.last, 0u);
    EXPECT_EQ(e.rows.offsets, std::vector<int64_t>{3});
    EXPECT_EQ(e.n_neighbors, 3);
    EXPECT_TRUE(e.status.empty());
    tc            = {};
    const auto eo = rp::search_owning(res, p, index, none, true);
    EXPECT_EQ(tc.calls, k > 0 ? 0 : 1);
    EXPECT_EQ(tc.last, 0u);
    EXPECT_EQ(eo.rows.offsets, std::vector<int64_t>{0});
    EXPECT_TRUE(eo.rows.indices.empty());
    EXPECT_TRUE(eo.totals.empty());
    EXPECT_TRUE(eo.status.empty());
  }
  tc = {};
}

}  // namespace

}  // namespace cuvs::neighbors::ivf_rabitq
