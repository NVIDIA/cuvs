/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// Seeded random cases for the randomized property tests of range search (every index): shapes,
// tie-heavy data, radii placed exactly at pair distances, and host checks of CSR answers against
// the brute-force fp64 distances of range_test_utils.cuh.

#include "range_test_utils.cuh"

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/range_search.hpp>

#include <raft/core/device_csr_matrix.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <ostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace cuvs::neighbors::range_property {

using cuvs::distance::DistanceType;
namespace rt = cuvs::neighbors::range_test;

/** How the rows of a case are drawn. */
enum class data_kind : int {
  gaussian   = 0,  ///< i.i.d. N(0, 1) coordinates
  clustered  = 1,  ///< Gaussian clusters around Gaussian centers
  duplicated = 2,  ///< a few distinct Gaussian rows, each stored several times (distance ties)
  quantized  = 3,  ///< small integers in [-3, 3]: exact fp32 arithmetic, many ties
};

/** One random case: the shape, the metric and the kind of data. */
struct range_case {
  uint64_t seed;
  int64_t n_rows;
  int64_t dim;
  int64_t n_queries;
  uint32_t n_lists;
  DistanceType metric;
  data_kind kind;
  bool one_radius;  ///< one radius for the batch (else one per query)

  /**
   * The search arithmetic is exact for these data: small integers, whose fp32 sums of products
   * are exact, under L2Expanded and InnerProduct. The references then have no tie band.
   */
  [[nodiscard]] auto exact_arithmetic() const -> bool
  {
    return kind == data_kind::quantized &&
           (metric == DistanceType::L2Expanded || metric == DistanceType::InnerProduct);
  }
};

inline auto operator<<(std::ostream& os, const range_case& c) -> std::ostream&
{
  static const char* kinds[] = {"gaussian", "clustered", "duplicated", "quantized"};
  return os << "{seed=" << c.seed << ", n=" << c.n_rows << ", dim=" << c.dim
            << ", nq=" << c.n_queries << ", n_lists=" << c.n_lists << ", metric=" << int(c.metric)
            << ", data=" << kinds[int(c.kind)] << ", one_radius=" << c.one_radius << "}";
}

/** A uniform pick from a list. */
template <typename T>
auto pick(std::mt19937_64& rng, const std::vector<T>& v) -> T
{
  return v[std::uniform_int_distribution<size_t>(0, v.size() - 1)(rng)];
}

/** A log-uniform integer in [lo, hi]. */
inline auto log_uniform(std::mt19937_64& rng, int64_t lo, int64_t hi) -> int64_t
{
  if (hi <= lo) { return lo; }
  std::uniform_real_distribution<double> u(std::log(double(lo)), std::log(double(hi) + 1));
  return std::clamp<int64_t>(int64_t(std::exp(u(rng))), lo, hi);
}

/**
 * Case `seed`: odd and even dimensions (1 to 320, with 64, 192 and 320 among them; at least 2 for
 * the cosine metric), 1 to 64 lists, up to 3000 rows (1500 above 128 dimensions), 1 to 33 queries,
 * one of `metrics`.
 */
inline auto make_case(uint64_t seed, const std::vector<DistanceType>& metrics) -> range_case
{
  std::mt19937_64 rng(seed * 0x9E3779B97F4A7C15ull + 7);
  static const std::vector<int64_t> dims   = {1,  2,  3,  5,  7,   8,   13,  16,  17,  31,  33,  63,
                                              64, 64, 65, 96, 127, 128, 129, 192, 192, 255, 320, 320};
  static const std::vector<uint32_t> lists = {1, 2, 3, 4, 7, 8, 16, 31, 32, 64};
  range_case c{};
  c.seed   = seed;
  c.dim    = pick(rng, dims);
  c.metric = pick(rng, metrics);
  if (c.metric == DistanceType::CosineExpanded && c.dim == 1) {
    c.dim = 2;  // IVF-Flat builds need more than one dimension for the cosine metric
  }
  c.kind       = static_cast<data_kind>(rng() % 4);
  c.n_lists    = pick(rng, lists);
  c.n_rows     = log_uniform(rng, std::max<int64_t>(8, 2 * c.n_lists), c.dim > 128 ? 1500 : 3000);
  c.n_queries  = log_uniform(rng, 1, 33);
  c.one_radius = rng() % 5 == 0;
  return c;
}

/** `n` rows of the case's kind, [n, dim] row-major. */
inline auto make_rows(const range_case& c, int64_t n, uint64_t seed) -> std::vector<float>
{
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> g(0.f, 1.f);
  const int64_t dim = c.dim;
  std::vector<float> out(n * dim);
  switch (c.kind) {
    case data_kind::gaussian:
      for (auto& v : out) {
        v = g(rng);
      }
      break;
    case data_kind::clustered: {
      const int64_t k = 1 + int64_t(rng() % 12);
      std::vector<float> centers(k * dim);
      for (auto& v : centers) {
        v = 2.f * g(rng);
      }
      for (int64_t r = 0; r < n; r++) {
        const int64_t j = int64_t(rng() % k);
        for (int64_t d = 0; d < dim; d++) {
          out[r * dim + d] = centers[j * dim + d] + 0.3f * g(rng);
        }
      }
      break;
    }
    case data_kind::duplicated: {
      const int64_t distinct = std::max<int64_t>(1, n / int64_t(2 + rng() % 4));
      std::vector<float> base(distinct * dim);
      for (auto& v : base) {
        v = g(rng);
      }
      for (int64_t r = 0; r < n; r++) {
        const int64_t j = r < distinct ? r : int64_t(rng() % distinct);
        std::copy(base.begin() + j * dim, base.begin() + (j + 1) * dim, out.begin() + r * dim);
      }
      break;
    }
    case data_kind::quantized: {
      std::uniform_int_distribution<int> u(-3, 3);
      for (auto& v : out) {
        v = float(u(rng));
      }
      break;
    }
  }
  return out;
}

/**
 * Queries: a third copies of rows (distance 0, ties with their duplicates), a third rows moved a
 * little (by one unit in one coordinate for quantized data, which stays on the integer grid), a
 * third fresh rows of the same kind.
 */
inline auto make_queries(const range_case& c, const std::vector<float>& rows) -> std::vector<float>
{
  std::mt19937_64 rng(c.seed + 101);
  std::normal_distribution<float> g(0.f, 1.f);
  const int64_t dim = c.dim;
  auto out          = make_rows(c, c.n_queries, c.seed + 102);
  for (int64_t q = 0; q < c.n_queries; q++) {
    const int64_t src = int64_t(rng() % c.n_rows);
    const int kind    = int(rng() % 3);
    if (kind == 2) { continue; }
    std::copy(rows.begin() + src * dim, rows.begin() + (src + 1) * dim, out.begin() + q * dim);
    if (kind == 1) {
      if (c.kind == data_kind::quantized) {
        out[q * dim + int64_t(rng() % dim)] += rng() % 2 == 0 ? 1.f : -1.f;
      } else {
        for (int64_t d = 0; d < dim; d++) {
          out[q * dim + d] += 0.05f * g(rng);
        }
      }
    }
  }
  return out;
}

/**
 * Radii from the fp64 distances [n_queries, n]: mostly the fp32 value of the distance of one pair
 * (the k-th best, k log-uniform in [1, n]), so that pairs lie exactly at the radius; also radius 0
 * (exact matches only) and the special radii (nothing: NaN or past the best pair; everything: an
 * infinite radius on the inclusive side). One radius for the batch if the case says so.
 */
inline auto make_radii(const range_case& c, const std::vector<double>& dist) -> std::vector<float>
{
  std::mt19937_64 rng(c.seed + 201);
  const int64_t n = c.n_rows;
  const bool sim  = rt::similarity(c.metric);
  const float inf = std::numeric_limits<float>::infinity();
  std::vector<float> radii(c.n_queries);
  std::vector<double> row;
  for (int64_t q = 0; q < c.n_queries; q++) {
    row.clear();
    for (int64_t x = 0; x < n; x++) {
      const double d = dist[q * n + x];
      if (!std::isnan(d)) { row.push_back(d); }
    }
    const int u = int(rng() % 100);
    if (row.empty() || u < 4) {
      radii[q] = std::numeric_limits<float>::quiet_NaN();
    } else if (u < 9) {
      radii[q] = sim ? -inf : inf;  // every row
    } else if (u < 13) {
      // past the best pair: nothing (a negative radius for the L2 metrics)
      radii[q] = sim ? inf : (c.metric == DistanceType::CosineExpanded ? -0.5f : -1.f);
    } else if (u < 20 && !sim) {
      radii[q] = 0.f;  // exact matches
    } else {
      const int64_t k = log_uniform(rng, 1, int64_t(row.size())) - 1;
      if (sim) {
        std::nth_element(row.begin(), row.begin() + k, row.end(), std::greater<double>());
      } else {
        std::nth_element(row.begin(), row.begin() + k, row.end());
      }
      radii[q] = static_cast<float>(row[k]);
    }
  }
  if (c.one_radius) { radii.resize(1); }
  return radii;
}

/** What `check_answer` found. */
struct answer_check {
  int64_t false_pairs = 0;  ///< returned pairs out of range by more than their tie band
  int64_t missed      = 0;  ///< pairs in range by more than their tie band, not returned
  int64_t bad_dist    = 0;  ///< returned distances further from fp64 than their error bound
  int64_t unsorted    = 0;  ///< rows not sorted by strictly increasing index
  int64_t pairs       = 0;  ///< pairs returned
};

inline auto operator<<(std::ostream& os, const answer_check& a) -> std::ostream&
{
  return os << "{false=" << a.false_pairs << ", missed=" << a.missed << ", bad_dist=" << a.bad_dist
            << ", unsorted=" << a.unsorted << ", pairs=" << a.pairs << "}";
}

/**
 * Checks an uncapped answer against the fp64 distances [n_queries, n]: rows sorted by increasing
 * index; a pair within `band[q * n + x]` of the radius may be returned or not (an empty `band`:
 * none); every other pair is returned iff it is in range. With `dist_bound` (non-empty), the
 * returned distances are within that bound (plus the fp32 rounding of the stored value) of the
 * fp64 distances. `check_present` false skips the missed-pair count (subsets).
 */
inline auto check_answer(const rt::host_csr& got,
                         const std::vector<double>& dist,
                         int64_t n,
                         DistanceType metric,
                         const std::vector<float>& radii,
                         const std::vector<double>& band,
                         const std::vector<double>& dist_bound,
                         bool check_present = true) -> answer_check
{
  answer_check a;
  std::vector<char> in_row(n);
  for (int64_t q = 0; q < got.n_rows(); q++) {
    const double r = radii[radii.size() == 1 ? 0 : q];
    std::fill(in_row.begin(), in_row.end(), 0);
    for (int64_t i = got.offsets[q]; i < got.offsets[q + 1]; i++) {
      const int64_t x = got.indices[i];
      a.pairs++;
      if (i > got.offsets[q] && got.indices[i - 1] >= x) { a.unsorted++; }
      if (x < 0 || x >= n) {
        a.false_pairs++;
        continue;
      }
      in_row[x]      = 1;
      const double d = dist[q * n + x];
      const double t = band.empty() ? 0.0 : band[q * n + x];
      if (!rt::within(metric, d, r) && !(std::abs(d - r) <= t)) { a.false_pairs++; }
      if (!dist_bound.empty() && !got.distances.empty()) {
        const double e = dist_bound[q * n + x] + 0x1p-23 * std::abs(d) + 1e-30;
        if (!(std::abs(double(got.distances[i]) - d) <= e)) { a.bad_dist++; }
      }
    }
    if (!check_present || std::isnan(r)) { continue; }
    for (int64_t x = 0; x < n; x++) {
      const double d = dist[q * n + x];
      const double t = band.empty() ? 0.0 : band[q * n + x];
      if (in_row[x] == 0 && rt::within(metric, d, r) && !(std::abs(d - r) <= t)) { a.missed++; }
    }
  }
  return a;
}

/** Whether row `qa` of `a` and row `qb` of `b` are identical (indices and distance bits). */
inline auto same_row(const rt::host_csr& a, int64_t qa, const rt::host_csr& b, int64_t qb) -> bool
{
  const int64_t la = a.offsets[qa + 1] - a.offsets[qa];
  if (la != b.offsets[qb + 1] - b.offsets[qb]) { return false; }
  for (int64_t i = 0; i < la; i++) {
    const int64_t ia = a.offsets[qa] + i, ib = b.offsets[qb] + i;
    if (a.indices[ia] != b.indices[ib]) { return false; }
    if (!a.distances.empty() &&
        std::memcmp(&a.distances[ia], &b.distances[ib], sizeof(float)) != 0) {
      return false;
    }
  }
  return true;
}

/** Row lengths of a CSR answer. */
inline auto row_lengths(const rt::host_csr& h) -> std::vector<int64_t>
{
  std::vector<int64_t> out(h.n_rows());
  for (int64_t q = 0; q < h.n_rows(); q++) {
    out[q] = h.offsets[q + 1] - h.offsets[q];
  }
  return out;
}

/** The rows `order[0], order[1], ...` of `h`, as a CSR answer from offset 0. */
inline auto gather_rows(const rt::host_csr& h, const std::vector<int64_t>& order) -> rt::host_csr
{
  rt::host_csr out;
  out.offsets.push_back(0);
  for (int64_t q : order) {
    for (int64_t i = h.offsets[q]; i < h.offsets[q + 1]; i++) {
      out.indices.push_back(h.indices[i]);
      if (!h.distances.empty()) { out.distances.push_back(h.distances[i]); }
    }
    out.offsets.push_back(int64_t(out.indices.size()));
  }
  return out;
}

/**
 * Checks the rows of a `range_select::any` search under the cap `k` against the uncapped answer
 * `full` (row q against row `order[q]` of `full`, if `order` is given): min(count, k) pairs, sorted
 * by index, each a pair of the uncapped row with the same distance bits; the row of a query with
 * at most `k` pairs is its uncapped row. Returns the number of failing rows.
 */
inline auto check_capped_rows(const rt::host_csr& got,
                              const rt::host_csr& full,
                              int64_t k,
                              const std::vector<int64_t>& order = {}) -> int64_t
{
  int64_t bad = 0;
  for (int64_t q = 0; q < got.n_rows(); q++) {
    const int64_t f     = order.empty() ? q : order[q];
    const int64_t total = full.offsets[f + 1] - full.offsets[f];
    const int64_t len   = got.offsets[q + 1] - got.offsets[q];
    bool ok             = len == std::min(total, k);
    if (ok && total <= k) {
      ok = same_row(got, q, full, f);
    } else if (ok) {
      int64_t j = full.offsets[f];
      for (int64_t i = got.offsets[q]; ok && i < got.offsets[q + 1]; i++) {
        if (i > got.offsets[q] && got.indices[i - 1] >= got.indices[i]) { ok = false; }
        while (j < full.offsets[f + 1] && full.indices[j] < got.indices[i]) {
          j++;
        }
        ok = ok && j < full.offsets[f + 1] && full.indices[j] == got.indices[i] &&
             (got.distances.empty() ||
              std::memcmp(&got.distances[i], &full.distances[j], sizeof(float)) == 0);
      }
    }
    if (!ok) {
      if (bad < 3) {
        ADD_FAILURE() << "capped row " << q << " (uncapped row " << f << ", " << total
                      << " pairs, k = " << k << ", got " << len << ")";
      }
      bad++;
    }
  }
  return bad;
}

/**
 * Looser radii: every pair in range at `radii` is in range at these (a quarter of the radius and
 * 0.1 further out; infinite and NaN radii stay as they are).
 */
inline auto looser_radii(const std::vector<float>& radii, DistanceType metric) -> std::vector<float>
{
  std::vector<float> out(radii);
  for (auto& r : out) {
    if (std::isfinite(r)) {
      r = rt::similarity(metric) ? r - 0.25f * std::abs(r) - 0.1f : r + 0.25f * std::abs(r) + 0.1f;
    }
  }
  return out;
}

/**
 * Whether every pair of row q of `a` is in row q of `b` (rows sorted by index; with `same_dist`,
 * with the same distance bits). Returns the number of rows for which it fails.
 */
inline auto check_subset(const rt::host_csr& a, const rt::host_csr& b, bool same_dist) -> int64_t
{
  int64_t bad = 0;
  for (int64_t q = 0; q < a.n_rows(); q++) {
    int64_t j = b.offsets[q];
    bool ok   = true;
    for (int64_t i = a.offsets[q]; ok && i < a.offsets[q + 1]; i++) {
      while (j < b.offsets[q + 1] && b.indices[j] < a.indices[i]) {
        j++;
      }
      ok = j < b.offsets[q + 1] && b.indices[j] == a.indices[i] &&
           (!same_dist || std::memcmp(&a.distances[i], &b.distances[j], sizeof(float)) == 0);
    }
    if (!ok) {
      if (bad < 3) { ADD_FAILURE() << "row " << q << " is not a subset"; }
      bad++;
    }
  }
  return bad;
}

/** Device-to-host copy of `m` elements (synchronizes). */
template <typename T>
auto to_host(raft::resources const& res, const T* d, int64_t m) -> std::vector<T>
{
  std::vector<T> h(m);
  if (m > 0) {
    raft::update_host(h.data(), d, m, raft::resource::get_cuda_stream(res));
    raft::resource::sync_stream(res);
  }
  return h;
}

/** A random permutation of [0, n). */
inline auto permutation(int64_t n, uint64_t seed) -> std::vector<int64_t>
{
  std::vector<int64_t> p(n);
  std::iota(p.begin(), p.end(), 0);
  std::mt19937_64 rng(seed);
  std::shuffle(p.begin(), p.end(), rng);
  return p;
}

/** Rows `order` of a row-major [*, dim] host matrix. */
template <typename T>
auto gather(const std::vector<T>& m, int64_t dim, const std::vector<int64_t>& order)
  -> std::vector<T>
{
  std::vector<T> out(order.size() * dim);
  for (size_t i = 0; i < order.size(); i++) {
    std::copy(m.begin() + order[i] * dim, m.begin() + (order[i] + 1) * dim, out.begin() + i * dim);
  }
  return out;
}

/** The radii of the queries `order` (a single radius stays as is). */
inline auto gather_radii(const std::vector<float>& radii, const std::vector<int64_t>& order)
  -> std::vector<float>
{
  if (radii.size() == 1) { return radii; }
  return gather(radii, 1, order);
}

/** max over q of v[q] (0 if empty). */
inline auto max_of(const std::vector<int64_t>& v) -> int64_t
{
  return v.empty() ? 0 : *std::max_element(v.begin(), v.end());
}

/**
 * Caps to try for a case with row lengths `counts`: 1, one between 2 and the largest row, and one
 * above every row (the uncapped answer). Distinct, ascending.
 */
inline auto caps_for(const std::vector<int64_t>& counts, uint64_t seed) -> std::vector<int64_t>
{
  std::mt19937_64 rng(seed);
  const int64_t largest   = max_of(counts);
  std::vector<int64_t> ks = {1, log_uniform(rng, 2, std::max<int64_t>(2, largest)), largest + 1};
  std::sort(ks.begin(), ks.end());
  ks.erase(std::unique(ks.begin(), ks.end()), ks.end());
  return ks;
}

/** Device copies of a batch of queries [n_queries, dim] and of its radii ([n_queries] or [1]). */
struct device_batch {
  device_batch(raft::resources const& res,
               const std::vector<float>& q,
               int64_t d,
               const std::vector<float>& r)
    : n_queries(int64_t(q.size()) / d),
      dim(d),
      queries(raft::make_device_matrix<float, int64_t>(res, n_queries, d)),
      radii(raft::make_device_vector<float, int64_t>(res, int64_t(r.size())))
  {
    auto stream = raft::resource::get_cuda_stream(res);
    raft::update_device(queries.data_handle(), q.data(), q.size(), stream);
    raft::update_device(radii.data_handle(), r.data(), r.size(), stream);
    raft::resource::sync_stream(res);
  }
  /** Queries [q0, q0 + m). */
  [[nodiscard]] auto queries_view(int64_t q0, int64_t m) const
  {
    return raft::make_device_matrix_view<const float, int64_t>(
      queries.data_handle() + q0 * dim, m, dim);
  }
  /** Their radii (a single radius stays one). */
  [[nodiscard]] auto radii_view(int64_t q0, int64_t m) const
  {
    return radii.extent(0) == 1
             ? raft::make_device_vector_view<const float, int64_t>(radii.data_handle(), 1)
             : raft::make_device_vector_view<const float, int64_t>(radii.data_handle() + q0, m);
  }

  int64_t n_queries;
  int64_t dim;
  raft::device_matrix<float, int64_t> queries;
  raft::device_vector<float, int64_t> radii;
};

/** What a search returned. */
struct search_out {
  rt::host_csr rows;
  std::vector<int64_t> totals;  ///< `total_neighbors` (when asked for)
  /** Owning form: `query_status` (when asked for); caller-owned form: the `status` argument. */
  std::vector<range_status> status;
  int64_t n_neighbors = 0;  ///< caller-owned form: `n_neighbors` on exit
};

/**
 * Owning range search of queries [q0, q0 + m) of `b` with any index (found by argument-dependent
 * lookup); with `outputs`, `total_neighbors` and `query_status` are filled too.
 */
template <typename Index, typename Params>
auto search_owning(raft::resources const& res,
                   Params p,
                   const Index& index,
                   const device_batch& b,
                   int64_t q0,
                   int64_t m,
                   bool outputs = false,
                   std::optional<raft::device_vector_view<const float, int64_t>> margins =
                     std::nullopt) -> search_out
{
  search_out out;
  auto totals = raft::make_device_vector<int64_t, int64_t>(res, outputs ? m : 0);
  auto status = raft::make_device_vector<range_status, int64_t>(res, outputs ? m : 0);
  if (outputs) {
    p.total_neighbors = totals.view();
    p.query_status    = status.view();
  }
  auto csr =
    raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, m, int64_t(index.size()));
  range_search(res, p, index, b.queries_view(q0, m), b.radii_view(q0, m), margins, csr);
  out.rows = rt::to_host_csr(res, csr);
  if (outputs) {
    out.totals = to_host(res, totals.data_handle(), m);
    out.status = to_host(res, status.data_handle(), m);
  }
  return out;
}

/** The whole batch, owning form. */
template <typename Index, typename Params>
auto search_owning(raft::resources const& res,
                   const Params& p,
                   const Index& index,
                   const device_batch& b,
                   bool outputs = false) -> search_out
{
  return search_owning(res, p, index, b, 0, b.n_queries, outputs);
}

/**
 * Caller-owned range search of the whole batch, appended at slot `n_in` of a buffer of `capacity`
 * slots (filled with all-ones bytes first), with statuses (and `total_neighbors` with `totals`).
 * Only the rows the statuses report written (`complete` or `truncated`) hold pairs.
 */
template <typename Index, typename Params>
auto search_caller(raft::resources const& res,
                   Params p,
                   const Index& index,
                   const device_batch& b,
                   int64_t n_in,
                   int64_t capacity,
                   bool totals = false) -> search_out
{
  const int64_t m = b.n_queries;
  search_out out;
  auto offs   = raft::make_device_vector<int64_t, int64_t>(res, m + 1);
  auto inds   = raft::make_device_vector<int64_t, int64_t>(res, std::max<int64_t>(capacity, 1));
  auto dsts   = raft::make_device_vector<float, int64_t>(res, std::max<int64_t>(capacity, 1));
  auto nn     = raft::make_device_scalar<int64_t>(res, n_in);
  auto status = raft::make_device_vector<range_status, int64_t>(res, m);
  auto t      = raft::make_device_vector<int64_t, int64_t>(res, totals ? m : 0);
  if (totals) { p.total_neighbors = t.view(); }
  // all ones: a slot a written row holds without the search writing it shows as index -1 (NaN)
  auto stream = raft::resource::get_cuda_stream(res);
  RAFT_CUDA_TRY(
    cudaMemsetAsync(inds.data_handle(), 0xff, inds.size() * sizeof(int64_t), stream.get()));
  RAFT_CUDA_TRY(
    cudaMemsetAsync(dsts.data_handle(), 0xff, dsts.size() * sizeof(float), stream.get()));
  range_search(
    res,
    p,
    index,
    b.queries_view(0, m),
    b.radii_view(0, m),
    std::nullopt,
    offs.view(),
    raft::make_device_vector_view<int64_t, int64_t>(inds.data_handle(), capacity),
    std::make_optional(raft::make_device_vector_view<float, int64_t>(dsts.data_handle(), capacity)),
    nn.view(),
    std::make_optional(status.view()));
  out.status         = to_host(res, status.data_handle(), m);
  out.n_neighbors    = to_host(res, nn.data_handle(), 1)[0];
  out.rows.offsets   = to_host(res, offs.data_handle(), m + 1);
  const int64_t end  = std::min(capacity, out.rows.offsets.back());
  out.rows.indices   = to_host(res, inds.data_handle(), std::max<int64_t>(end, 0));
  out.rows.distances = to_host(res, dsts.data_handle(), std::max<int64_t>(end, 0));
  if (totals) { out.totals = to_host(res, t.data_handle(), m); }
  return out;
}

/** Whether row `q` of a caller-owned search was written. */
inline auto written(const search_out& s, int64_t q) -> bool
{
  return s.status[q] == range_status::complete || s.status[q] == range_status::truncated;
}

/** The expected `query_status` of an exact count: `truncated` iff it is above the cap. */
inline auto capped_status(int64_t count, int64_t k) -> range_status
{
  return k > 0 && count > k ? range_status::truncated : range_status::complete;
}

/**
 * Row offsets of a caller-owned search appended at `n_in`: rows of min(count, k) pairs (k = 0: no
 * cap). Returns the number of mismatching offsets.
 */
inline auto check_offsets(const std::vector<int64_t>& offsets,
                          const std::vector<int64_t>& counts,
                          int64_t n_in,
                          int64_t k) -> int64_t
{
  int64_t bad = offsets.size() == counts.size() + 1 && offsets[0] == n_in ? 0 : 1;
  for (size_t q = 0; bad == 0 && q < counts.size(); q++) {
    const int64_t len = k > 0 ? std::min(counts[q], k) : counts[q];
    bad += offsets[q + 1] - offsets[q] != len;
  }
  return bad;
}

/** The inputs of check_one_query_invariance: host queries [n, dim] and radii [n]. */
struct invariance_inputs {
  const std::vector<float>* queries = nullptr;
  int64_t dim                       = 0;
  const std::vector<float>* radii   = nullptr;
  /** One probe margin for every query (nullopt: none, the index's own rule). */
  std::optional<float> margin;
  /** The rows are those of a capped `any` search: a truncated row holds an unspecified subset. */
  bool capped_any = false;
  /** The counts are exact (no lower bounds): compared in every case. */
  bool exact_counts = true;
  /** With capped_any: the uncapped rows of every query (same mode), for size and membership. */
  const rt::host_csr* full = nullptr;
  /**
   * The owning form only (a workspace whose staging a batch's pairs overflow: the caller-owned
   * form's statuses then depend on the batch; the owning form searches the overflowing queries
   * again, so its rows do not).
   */
  bool owning_only = false;
};

/** Whether a caller-owned row's count may vary between runs (an `incomplete` lower bound). */
inline auto count_varies(range_status s) -> bool { return s == range_status::incomplete; }

/** One search of a gathered batch, both forms: rows, statuses and counts. */
struct invariance_run {
  rt::host_csr owning;  ///< owning form
  std::vector<int64_t> owning_totals;
  std::vector<range_status> owning_status;
  rt::host_csr caller;  ///< caller-owned form (ample capacity), written rows only
  std::vector<int64_t> caller_totals;
  std::vector<range_status> caller_status;
};

template <typename Index, typename Params, typename Filter>
auto invariance_search(raft::resources const& res,
                       Params p,
                       const Index& index,
                       const invariance_inputs& in,
                       const std::vector<int64_t>& order,
                       const Filter& filter) -> invariance_run
{
  const auto m = static_cast<int64_t>(order.size());
  std::vector<float> r(m);
  for (int64_t i = 0; i < m; i++) {
    r[i] = (*in.radii)[order[i]];
  }
  const device_batch b(res, gather(*in.queries, in.dim, order), in.dim, r);
  auto margin = raft::make_device_vector<float, int64_t>(res, 1);
  std::optional<raft::device_vector_view<const float, int64_t>> mv;
  if (in.margin.has_value()) {
    const float h = *in.margin;
    raft::update_device(margin.data_handle(), &h, 1, raft::resource::get_cuda_stream(res));
    mv = raft::make_const_mdspan(margin.view());
  }
  invariance_run out;
  {  // owning
    auto totals       = raft::make_device_vector<int64_t, int64_t>(res, m);
    auto status       = raft::make_device_vector<range_status, int64_t>(res, m);
    auto q            = p;
    q.total_neighbors = totals.view();
    q.query_status    = status.view();
    auto csr =
      raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, m, int64_t(index.size()));
    range_search(res, q, index, b.queries_view(0, m), b.radii_view(0, m), mv, csr, filter);
    out.owning        = rt::to_host_csr(res, csr);
    out.owning_totals = to_host(res, totals.data_handle(), m);
    out.owning_status = to_host(res, status.data_handle(), m);
  }
  if (!in.owning_only) {  // caller-owned, ample capacity, appended at slot 3
    const int64_t n_in = 3;
    int64_t capacity   = n_in;
    for (int64_t i = 0; i < m; i++) {
      capacity += out.owning.offsets[i + 1] - out.owning.offsets[i];
    }
    capacity += 64;
    auto offs   = raft::make_device_vector<int64_t, int64_t>(res, m + 1);
    auto inds   = raft::make_device_vector<int64_t, int64_t>(res, capacity);
    auto dsts   = raft::make_device_vector<float, int64_t>(res, capacity);
    auto nn     = raft::make_device_scalar<int64_t>(res, n_in);
    auto status = raft::make_device_vector<range_status, int64_t>(res, m);
    auto t      = raft::make_device_vector<int64_t, int64_t>(res, m);
    auto stream = raft::resource::get_cuda_stream(res);
    RAFT_CUDA_TRY(
      cudaMemsetAsync(inds.data_handle(), 0xff, inds.size() * sizeof(int64_t), stream.get()));
    RAFT_CUDA_TRY(
      cudaMemsetAsync(dsts.data_handle(), 0xff, dsts.size() * sizeof(float), stream.get()));
    auto q            = p;
    q.total_neighbors = t.view();
    range_search(res,
                 q,
                 index,
                 b.queries_view(0, m),
                 b.radii_view(0, m),
                 mv,
                 offs.view(),
                 inds.view(),
                 std::make_optional(dsts.view()),
                 nn.view(),
                 std::make_optional(status.view()),
                 filter);
    out.caller_status = to_host(res, status.data_handle(), m);
    out.caller_totals = to_host(res, t.data_handle(), m);
    auto ho           = to_host(res, offs.data_handle(), m + 1);
    const auto nn_out = to_host(res, nn.data_handle(), 1)[0];
    EXPECT_EQ(nn_out, ho.back());
    const auto hi = to_host(res, inds.data_handle(), std::min(capacity, ho.back()));
    const auto hd = to_host(res, dsts.data_handle(), std::min(capacity, ho.back()));
    // the written rows, rebased at 0
    out.caller.offsets.assign(1, 0);
    for (int64_t i = 0; i < m; i++) {
      const bool w = out.caller_status[i] == range_status::complete ||
                     out.caller_status[i] == range_status::truncated;
      if (w) {
        for (int64_t j = ho[i]; j < ho[i + 1]; j++) {
          out.caller.indices.push_back(hi[j]);
          out.caller.distances.push_back(hd[j]);
        }
      }
      out.caller.offsets.push_back(int64_t(out.caller.indices.size()));
    }
  }
  return out;
}

/**
 * Whether row qa of `a` and row qb of `b` agree as rows of the same query: the same bytes, or,
 * with `capped_any` and a row of `k` pairs of a query with more (`truncated`), rows of k pairs that
 * are both in the query's uncapped row `full` (row qf), with the same distance bits there.
 */
inline auto rows_agree(const rt::host_csr& a,
                       int64_t qa,
                       const rt::host_csr& b,
                       int64_t qb,
                       const invariance_inputs& in,
                       int64_t k,
                       int64_t qf) -> bool
{
  if (same_row(a, qa, b, qb)) { return true; }
  if (!in.capped_any || in.full == nullptr) { return false; }
  const int64_t full_len = in.full->offsets[qf + 1] - in.full->offsets[qf];
  if (full_len <= k) { return false; }  // the row is the whole answer: it must match
  auto subset = [&](const rt::host_csr& h, int64_t q) {
    if (h.offsets[q + 1] - h.offsets[q] != k) { return false; }
    for (int64_t j = h.offsets[q]; j < h.offsets[q + 1]; j++) {
      bool found = false;
      for (int64_t f = in.full->offsets[qf]; f < in.full->offsets[qf + 1] && !found; f++) {
        found = in.full->indices[f] == h.indices[j] &&
                std::memcmp(&in.full->distances[f], &h.distances[j], sizeof(float)) == 0;
      }
      if (!found) { return false; }
    }
    return true;
  };
  return subset(a, qa) && subset(b, qb);
}

/**
 * Batch invariance of a query searched alone (the one-query paths of the finalization, the plan
 * scan and the rotation): every query of `check` searched alone gives the row it gets inside
 * batches of `sizes` queries (first, in the middle and last; the other queries drawn from the
 * inputs), the same bytes, status and count, in the owning form and the caller-owned form (ample
 * capacity, appended). A truncated row of a capped `any` search holds an unspecified subset: its
 * size and membership are compared instead (rows_agree), and its count only when exact. Returns
 * the number of failures (the first few are reported) and of the pairs of the rows compared (so a
 * caller can check that the radii give rows at all).
 */
template <typename Index, typename Params, typename Filter>
auto check_one_query_invariance(raft::resources const& res,
                                const Params& p,
                                const Index& index,
                                const invariance_inputs& in,
                                const std::vector<int64_t>& check,
                                const std::vector<int64_t>& sizes,
                                const Filter& filter,
                                uint64_t seed) -> std::pair<int64_t, int64_t>
{
  const auto n = static_cast<int64_t>(in.radii->size());
  std::mt19937_64 rng(seed);
  int64_t bad = 0, pairs = 0;
  auto fail = [&](const std::string& what, int64_t q, int64_t m, int64_t pos) {
    if (bad++ < 5) {
      ADD_FAILURE() << what << ": query " << q << " alone vs at " << pos << " of a batch of " << m;
    }
  };
  const int64_t k = p.max_k;
  for (int64_t q : check) {
    const auto alone = invariance_search(res, p, index, in, {q}, filter);
    pairs += alone.owning.offsets[1] - alone.owning.offsets[0];
    for (int64_t m : sizes) {
      for (int64_t pos : {int64_t{0}, m / 2, m - 1}) {
        std::vector<int64_t> order(m);
        for (auto& o : order) {
          o = int64_t(rng() % uint64_t(n));
        }
        order[pos]       = q;
        const auto batch = invariance_search(res, p, index, in, order, filter);
        const int64_t full_len =
          in.full != nullptr ? in.full->offsets[q + 1] - in.full->offsets[q] : -1;
        // with lower-bound counts (capped `any`), a count is fixed only for a query of at most k
        // pairs, and a status only for a query of other than k pairs
        const bool counts_fixed = in.exact_counts || !in.capped_any || full_len <= k;
        const bool status_fixed = in.exact_counts || !in.capped_any || full_len != k;
        if (!rows_agree(alone.owning, 0, batch.owning, pos, in, k, q)) {
          fail("owning row", q, m, pos);
        }
        if (!in.owning_only && !rows_agree(alone.caller, 0, batch.caller, pos, in, k, q)) {
          fail("caller row", q, m, pos);
        }
        if (status_fixed) {
          if (alone.owning_status[0] != batch.owning_status[pos]) {
            fail("owning status", q, m, pos);
          }
          if (!in.owning_only && alone.caller_status[0] != batch.caller_status[pos]) {
            fail("caller status", q, m, pos);
          }
        }
        if (counts_fixed) {
          if (alone.owning_totals[0] != batch.owning_totals[pos]) {
            fail("owning count", q, m, pos);
          }
          if (!in.owning_only && !count_varies(alone.caller_status[0]) &&
              alone.caller_totals[0] != batch.caller_totals[pos]) {
            fail("caller count", q, m, pos);
          }
        } else {
          std::vector<int64_t> ts = {alone.owning_totals[0], batch.owning_totals[pos]};
          if (!in.owning_only) {
            ts.push_back(alone.caller_totals[0]);
            ts.push_back(batch.caller_totals[pos]);
          }
          for (int64_t t : ts) {
            if (t < k || t > full_len) {
              fail("lower-bound count out of [max_k, count]", q, m, pos);
            }
          }
        }
      }
    }
  }
  return {bad, pairs};
}

}  // namespace cuvs::neighbors::range_property
