/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * The decision band of the bit-plane range search (range_search_params::eta): eta = 0 is the
 * search without it; against brute force, every returned pair has s >= t - eta and every pair left
 * out has s < t + eta, with the exact comparison (`exact`, `range_select::best`) still exact; and
 * with a wide enough band no pair needs its row.
 */

#include "../../../src/neighbors/ivf_rabitq/bitplane/search.cuh"
#include "../range_test_utils.cuh"
#include "bitplane_test_data.cuh"
#include "row_file_test_utils.cuh"

#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>

#include <raft/core/device_csr_matrix.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace cuvs::neighbors::ivf_rabitq {

namespace {

namespace rt = cuvs::neighbors::range_test;
using cuvs::distance::DistanceType;

auto search(raft::resources const& res,
            const range_search_params& sp,
            const bitplane_index<float, int64_t>& index,
            raft::device_matrix_view<const float, int64_t> queries,
            raft::device_vector_view<const float, int64_t> radii) -> rt::host_csr
{
  auto csr = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(
    res, queries.extent(0), index.size());
  range_search(res, sp, index, queries, radii, std::nullopt, csr);
  return rt::to_host_csr(res, csr);
}

/** The radius `r` moved by `e` in the direction of "more pairs in range" (e < 0: fewer). */
auto widened(DistanceType m, double r, double e) -> double
{
  return rt::similarity(m) ? r - e : r + e;
}

/** Queries near rows of `data` (every 151st row, perturbed). */
auto near_rows(const std::vector<float>& data, int64_t nq, uint32_t dim) -> std::vector<float>
{
  const auto noise = test::clustered_data(nq, dim, 1, 202);
  std::vector<float> q;
  for (int64_t i = 0; i < nq; i++) {
    for (uint32_t d = 0; d < dim; d++) {
      q.push_back(data[(i * 151) * dim + d] + 0.05f * noise[i * dim + d]);
    }
  }
  return q;
}

/** A small clustered set, its queries and their radii (the k-th best fp64 distance). */
struct eta_set {
  int64_t n = 4000, nq = 24;
  uint32_t dim = 64;
  DistanceType metric;
  std::vector<float> data, queries;
  raft::device_matrix<float, int64_t> d_data, d_queries;
  std::vector<double> dist, bound;  // fp64 distances [nq, n] and the fp32 error bound of each
  std::vector<float> radii;
  std::optional<raft::device_vector<float, int64_t>> d_radii;
  std::optional<bitplane_index<float, int64_t>> index;

  eta_set(raft::resources const& res, DistanceType m, int64_t k)
    : metric{m},
      data{test::clustered_data(n, dim, 16, 101)},
      queries{near_rows(data, nq, dim)},
      d_data{test::to_device(res, data, n, dim)},
      d_queries{test::to_device(res, queries, nq, dim)}
  {
    dist = rt::brute_force_distances<float>(
      res, d_data.data_handle(), n, d_queries.data_handle(), nq, dim, m, &bound);
    radii = rt::kth_radii(dist, n, nq, m, k);
    d_radii.emplace(test::to_device(res, radii));
    bitplane_index_params ip;
    ip.metric       = m;
    ip.n_lists      = 16;
    ip.bits_per_dim = 6;
    index.emplace(build(res, ip, raft::make_const_mdspan(d_data.view())));
  }
  [[nodiscard]] auto qv() const { return raft::make_const_mdspan(d_queries.view()); }
  [[nodiscard]] auto rv() const { return raft::make_const_mdspan(d_radii->view()); }

  /**
   * Checks the band contract of `got` at `eta`: every returned pair is within the radius widened
   * by `in_eta`, every pair not returned is outside the radius tightened by eta (up to each pair's
   * fp32 error bound; `left_out` false: the returned pairs only, as under a cap). Returns the
   * number of returned pairs.
   */
  auto check(const rt::host_csr& got, double eta, double in_eta, bool left_out = true) const
    -> int64_t
  {
    int64_t returned = 0;
    for (int64_t q = 0; q < nq; q++) {
      std::vector<bool> ret(n, false);
      for (int64_t i = got.offsets[q]; i < got.offsets[q + 1]; i++) {
        ret[got.indices[i]] = true;
        returned++;
      }
      const double r = radii[q];
      for (int64_t x = 0; x < n; x++) {
        const double d = dist[q * n + x], e = bound[q * n + x] + 1e-12 * (1 + std::abs(r));
        if (std::isnan(d)) { continue; }
        if (ret[x]) {
          EXPECT_TRUE(rt::within(metric, d, widened(metric, r, in_eta + e)))
            << "query " << q << " row " << x << ": returned, d " << d << ", r " << r;
        } else if (left_out) {
          EXPECT_FALSE(rt::within(metric, d, widened(metric, r, -eta - e)))
            << "query " << q << " row " << x << ": left out, d " << d << ", r " << r;
        }
      }
    }
    return returned;
  }
};

constexpr DistanceType kMetrics[] = {
  DistanceType::InnerProduct, DistanceType::L2Expanded, DistanceType::CosineExpanded};

/** A band of about `f` times the spread of the radii's scale for metric `m`. */
auto band(const eta_set& s, double f) -> float
{
  double lo = s.radii[0], hi = s.radii[0];
  for (const float r : s.radii) {
    lo = std::min(lo, double(r));
    hi = std::max(hi, double(r));
  }
  return static_cast<float>(f * std::max(1e-3, std::max(std::abs(lo), std::abs(hi))));
}

/**
 * Two capped `any` answers of one search, against its uncapped answer `u`: which pairs a truncated
 * row holds is not deterministic (range_search.hpp "Result cap"), so the rows agree in size
 * (min(count, k)), a row of at most k pairs is the uncapped row in both, and a truncated row holds
 * pairs of the uncapped row (the same distance bits), by increasing index. Counts the truncated
 * rows and those whose pairs differ between `a` and `b`.
 */
void expect_capped_any(const rt::host_csr& a,
                       const rt::host_csr& b,
                       const rt::host_csr& u,
                       int64_t k,
                       int64_t& truncated,
                       int64_t& differing)
{
  ASSERT_EQ(a.offsets, b.offsets);
  ASSERT_EQ(a.n_rows(), u.n_rows());
  for (int64_t q = 0; q < a.n_rows(); q++) {
    const int64_t n  = a.offsets[q + 1] - a.offsets[q];
    const int64_t cu = u.offsets[q + 1] - u.offsets[q];
    ASSERT_EQ(n, std::min(cu, k)) << "query " << q;
    std::map<int64_t, float> want;
    for (int64_t e = u.offsets[q]; e < u.offsets[q + 1]; e++) {
      want[u.indices[e]] = u.distances[e];
    }
    for (const auto* r : {&a, &b}) {
      for (int64_t e = r->offsets[q]; e < r->offsets[q + 1]; e++) {
        const auto it = want.find(r->indices[e]);
        ASSERT_TRUE(it != want.end()) << "query " << q << ": a pair outside the uncapped row";
        EXPECT_EQ(std::memcmp(&it->second, &r->distances[e], sizeof(float)), 0) << "query " << q;
        if (e > r->offsets[q]) { ASSERT_LT(r->indices[e - 1], r->indices[e]) << "query " << q; }
      }
    }
    const bool same = std::equal(a.indices.begin() + a.offsets[q],
                                 a.indices.begin() + a.offsets[q + 1],
                                 b.indices.begin() + b.offsets[q]);
    if (cu <= k) {
      EXPECT_TRUE(same) << "query " << q << ": a row of at most max_k pairs differs";
    } else {
      truncated++;
      differing += same ? 0 : 1;
    }
  }
}

}  // namespace

/**
 * An explicit eta = 0 is the default search (eta defaults to 0), in every mode, on this build:
 * bit for bit where the search is deterministic (modes 0, 1 and 3); with a capped `any` (modes 2
 * and 4) on every output the contract fixes, since which pairs a truncated row holds is not
 * deterministic (range_search.hpp "Result cap"); the truncated rows that differ between the two
 * searches are counted and printed. The identity with the search before eta is checked across
 * builds, by a driver that never sets eta, run on the unpatched and the patched library. A
 * negative or non-finite eta is refused.
 */
TEST(IvfRabitqBitplaneRangeEta, ExplicitZeroIsTheDefault)
{
  raft::resources res;
  for (const auto m : kMetrics) {
    SCOPED_TRACE(static_cast<int>(m));
    const eta_set s(res, m, 60);
    for (int mode = 0; mode < 5; mode++) {
      SCOPED_TRACE("mode " + std::to_string(mode));
      range_search_params sp;
      sp.exact = mode == 1 || mode == 4;
      if (mode >= 2) { sp.max_k = 10; }
      if (mode == 3) { sp.select = cuvs::neighbors::range_select::best; }
      if (mode == 4) { sp.exact_totals = true; }
      auto zero    = sp;
      zero.eta     = 0.0f;
      const auto a = search(res, zero, *s.index, s.qv(), s.rv());
      const auto b = search(res, sp, *s.index, s.qv(), s.rv());
      if (mode == 2 || mode == 4) {
        auto uncapped         = sp;
        uncapped.max_k        = 0;
        uncapped.exact_totals = false;
        int64_t truncated = 0, differing = 0;
        const auto u = search(res, uncapped, *s.index, s.qv(), s.rv());
        expect_capped_any(a, b, u, sp.max_k, truncated, differing);
        std::printf(
          "ETA_ANY_TRUNCATED metric %d mode %d: %lld of %lld truncated rows differ "
          "between the two searches\n",
          static_cast<int>(m),
          mode,
          static_cast<long long>(differing),
          static_cast<long long>(truncated));
      } else {
        rt::expect_identical(a, b);
      }
    }
    for (const float bad : {-1e-3f,
                            std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity()}) {
      range_search_params sp;
      sp.eta = bad;
      EXPECT_ANY_THROW(search(res, sp, *s.index, s.qv(), s.rv())) << bad;
    }
  }
}

/**
 * Against brute force, for every metric and several bands: every returned pair has s >= t - eta and
 * every pair left out has s < t + eta; with `exact` every returned pair has s >= t. Without
 * `exact`, the pairs that reach the exact level do not grow with eta. (failure_probability 1e-12:
 * no bound may fail.)
 */
TEST(IvfRabitqBitplaneRangeEta, BandContract)
{
  raft::resources res;
  for (const auto m : kMetrics) {
    SCOPED_TRACE(static_cast<int>(m));
    const eta_set s(res, m, 60);
    for (const bool exact : {false, true}) {
      int64_t prev = std::numeric_limits<int64_t>::max();
      for (const double f : {0.0, 0.002, 0.01, 0.05, 0.2}) {
        range_search_params sp;
        sp.failure_probability = 1e-12;
        sp.exact               = exact;
        sp.eta                 = band(s, f);
        SCOPED_TRACE("exact " + std::to_string(exact) + ", eta " + std::to_string(sp.eta));
        const auto got = search(res, sp, *s.index, s.qv(), s.rv());
        EXPECT_GT(s.check(got, sp.eta, exact ? 0.0 : sp.eta), 0);
        // without exact, the pairs left after the code levels shrink as eta grows: a pair left
        // undecided at a level under eta2 >= eta1 is left undecided under eta1 too (lower <
        // up(t - eta2) <= up(t - eta1), upper >= down(t + eta2) >= down(t + eta1)), so the pairs
        // reaching each level, and the rows, do not grow
        if (!exact) {
          const auto tr = detail::bitplane::trace_range_search(res, sp, *s.index, s.qv(), s.rv());
          EXPECT_LE(tr.level_counts.back(), prev);
          prev = tr.level_counts.back();
        }
      }
    }
  }
}

/**
 * With rows on a file: at eta = 0 the exact level reads rows; with a band wider than any finite
 * bound of a level (eta = 1e37 >= |t| + every finite interval end, so every pair with finite bounds
 * meets both thresholds at level 0 and is decided by its estimate), no pair reaches the exact level
 * and no row is read. Between them, the smallest band of a doubling sweep that reads no row is
 * found, and every wider one reads none either: the pairs left undecided shrink as eta grows (see
 * BandContract), so from the first eta that reads no row every larger one reads none, which the
 * sweep samples.
 */
TEST(IvfRabitqBitplaneRangeEta, WideBandReadsNoRows)
{
  raft::resources res;
  for (const auto m : {DistanceType::InnerProduct, DistanceType::L2Expanded}) {
    SCOPED_TRACE(static_cast<int>(m));
    eta_set s(res, m, 60);
    test::temp_file file("ivf_rabitq_bitplane_eta_rows");
    test::write_bin_file(file.path, s.data.data(), s.n, s.dim, sizeof(float), 8);
    s.index->update_rows(res, row_file{file.path, 8});
    range_search_params sp;
    sp.failure_probability = 1e-12;
    const auto t0 = detail::bitplane::trace_range_search(res, sp, *s.index, s.qv(), s.rv());
    ASSERT_GT(t0.file_rows, 0) << "the set must need rows at eta = 0";
    sp.eta        = 1e37f;
    const auto tw = detail::bitplane::trace_range_search(res, sp, *s.index, s.qv(), s.rv());
    EXPECT_EQ(tw.file_rows, 0);
    for (const auto c : tw.level_counts) {
      EXPECT_EQ(c, 0);
    }
    s.check(search(res, sp, *s.index, s.qv(), s.rv()), sp.eta, sp.eta);
    // the doubling sweep
    float first = -1.f;
    for (float e = band(s, 1e-4); e < 1e6f; e *= 2) {
      sp.eta        = e;
      const auto tr = detail::bitplane::trace_range_search(res, sp, *s.index, s.qv(), s.rv());
      if (first < 0 && tr.file_rows == 0) { first = e; }
      if (first >= 0) { EXPECT_EQ(tr.file_rows, 0) << "eta " << e << " after " << first; }
    }
    EXPECT_GT(first, 0.f);
    std::printf("ETA_ROWS_FREE metric %d: rows read at eta 0: %lld; first eta reading none: %g\n",
                static_cast<int>(m),
                static_cast<long long>(t0.file_rows),
                first);
  }
}

/**
 * range_select::best under a cap, with a band: the exact comparison keeps every returned pair in
 * range (s >= t), at most max_k per query, and a query with at least max_k pairs above t + eta
 * returns max_k pairs, none worse than its max_k-th best of those (the capped selection counts a
 * pair accepted within the band as undecided, so the exact rule cannot drop the pairs it ranks).
 */
TEST(IvfRabitqBitplaneRangeEta, CappedBestStaysExact)
{
  raft::resources res;
  for (const auto m : {DistanceType::InnerProduct, DistanceType::L2Expanded}) {
    SCOPED_TRACE(static_cast<int>(m));
    const eta_set s(res, m, 200);
    for (const int64_t k : {int64_t{1}, int64_t{10}}) {
      for (const double f : {0.01, 0.1}) {
        range_search_params sp;
        sp.failure_probability = 1e-12;
        sp.select              = cuvs::neighbors::range_select::best;
        sp.max_k               = k;
        sp.eta                 = band(s, f);
        const auto got         = search(res, sp, *s.index, s.qv(), s.rv());
        s.check(got, sp.eta, 0.0, false);
        for (int64_t q = 0; q < s.nq; q++) {
          const int64_t len = got.offsets[q + 1] - got.offsets[q];
          EXPECT_LE(len, k) << q;
          std::vector<double> sure;
          for (int64_t x = 0; x < s.n; x++) {
            const double d = s.dist[q * s.n + x];
            if (rt::within(m, d, widened(m, s.radii[q], -sp.eta - s.bound[q * s.n + x]))) {
              sure.push_back(d);
            }
          }
          if (int64_t(sure.size()) < k) { continue; }
          EXPECT_EQ(len, k) << q;
          if (rt::similarity(m)) {
            std::nth_element(sure.begin(), sure.begin() + (k - 1), sure.end(), std::greater<>());
          } else {
            std::nth_element(sure.begin(), sure.begin() + (k - 1), sure.end());
          }
          const double kth = sure[k - 1];
          for (int64_t i = got.offsets[q]; i < got.offsets[q + 1]; i++) {
            const double d = s.dist[q * s.n + got.indices[i]];
            EXPECT_TRUE(rt::within(m, d, widened(m, kth, s.bound[q * s.n + got.indices[i]] + 1e-6)))
              << "query " << q << ": a returned pair worse than the " << k << "-th sure one";
          }
        }
      }
    }
  }
}

}  // namespace cuvs::neighbors::ivf_rabitq
