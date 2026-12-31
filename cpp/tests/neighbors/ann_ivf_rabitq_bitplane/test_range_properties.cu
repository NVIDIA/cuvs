/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Randomized property tests of the bit-plane IVF-RaBitQ range search: 200 seeded cases of random
// shape (odd and even dimensions up to 320, 1 to 64 lists, up to 3000 rows and 33 queries), metric
// (L2, inner product, cosine), data (Gaussian, clustered, duplicated rows, small integers) and
// index (level schedules of 1 to 8 bits, fp16 level-0 factors, Lloyd's k-means, the fht_kac
// rotation), with radii placed exactly at pair distances, checked against brute force.
//
// The searches probe with the certified rule (no margins: every list that can hold a pair) at a
// failure probability of 1e-12, so with the Haar rotation (whose bounds are guarantees) no code
// level decides a pair wrongly in any of these cases, and stronger properties hold than the
// contract's:
// - exact mode returns the brute-force answer, with fp64 decisions at the radius (the tie band is
//   the fp64 rounding of a pair's distance; none for integer data under L2 and inner product) and
//   distances within the fp32 error bound;
// - code-decided mode returns the same pairs (its distances of code-accepted pairs are estimates);
// - a second index of the same rows (other lists, levels, k-means and placements) returns the same
//   exact-mode answer, bit for bit, and the same pairs in code-decided mode.
// With fht_kac (Haar-model bounds, not guarantees) exact mode must still return no pair out of
// range; its recall is not checked. Both modes, with either rotation:
// - the caller-owned and count-only forms;
// - owning-form re-runs (a capacity hint of one pair, tiny candidate buffers), every level-0 scan
//   kernel, group size and internal batch size give the same bytes;
// - the result cap with `range_select::any`: rows of min(count, max_k) pairs of the uncapped row;
//   with `exact_totals`, exact counts and `truncated` iff count > max_k in both forms; without,
//   counts between max_k and the count, and the same statuses except at count == max_k;
// - invariance of the rows, counts and statuses under a permutation of the queries and under
//   batching (every query alone too: the one-query paths, both forms and modes, certified and
//   margin probing, filtered); truncated `any` rows hold an unspecified, nondeterministic subset,
//   so only their size and membership are compared;
// - monotonicity in the radius: the rows at looser radii hold every pair of the rows.
// A case is reproduced with --gtest_filter=Seeds/IvfRabitqRangeProperty.Invariants/<seed>.

#include "../range_property_utils.cuh"
#include "bitplane_test_data.cuh"

#include <cuvs/core/bitset.hpp>
#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cuvs::neighbors::ivf_rabitq {

namespace {

namespace rp = cuvs::neighbors::range_property;
namespace rt = cuvs::neighbors::range_test;
using cuvs::distance::DistanceType;

constexpr int64_t kCases = 200;

/** Whether the device runs the tensor-core scan (sm_80 and newer). */
auto has_mma() -> bool
{
  int dev = 0, major = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&dev));
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  return major >= 8;
}

/** Random build parameters: a level schedule of 1 to 8 bits, factors, k-means and rotation. */
auto random_index_params(const rp::range_case& c, uint64_t seed, bool haar) -> bitplane_index_params
{
  std::mt19937_64 rng(seed);
  bitplane_index_params ip;
  ip.metric  = c.metric;
  ip.n_lists = c.n_lists;
  ip.level_bits.push_back(rp::pick<uint32_t>(rng, {1, 2, 4}));
  uint32_t bits = ip.level_bits[0];
  for (uint32_t extra = uint32_t(rng() % 4); extra > 0 && bits < 8; extra--) {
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

auto describe(const bitplane_index_params& ip) -> std::string
{
  std::ostringstream os;
  os << "{n_lists=" << ip.n_lists << ", levels={";
  for (size_t k = 0; k < ip.level_bits.size(); k++) {
    os << (k ? "," : "") << ip.level_bits[k];
  }
  os << "}, f16=" << (ip.level0_factors == factor_dtype::float16)
     << ", lloyd=" << (ip.kmeans_type == cuvs::cluster::kmeans::kmeans_type::KMeans)
     << ", haar=" << (ip.rotation == rotation_kind::haar) << ", device_levels=" << ip.device_levels
     << ", host_id_map=" << (ip.id_map == memory_placement::host) << "}";
  return os.str();
}

/** Offsets and indices equal (the pairs; distances may differ). */
auto same_pairs(const rt::host_csr& a, const rt::host_csr& b) -> bool
{
  return a.offsets == b.offsets && a.indices == b.indices;
}

/**
 * The statuses and counts of a capped search against the exact counts: with exact totals,
 * exact counts and `truncated` iff count > k; without, a count below k is exact and complete,
 * one above k is truncated with a count in [k, count], and one equal to k is either (with its
 * count). Returns the number of failing queries.
 */
auto check_capped_counts(const std::vector<range_status>& status,
                         const std::vector<int64_t>& totals,
                         const std::vector<int64_t>& counts,
                         int64_t k,
                         bool exact_totals,
                         const std::vector<int64_t>& order = {}) -> int64_t
{
  int64_t bad = 0;
  for (size_t i = 0; i < status.size(); i++) {
    const int64_t want = counts[order.empty() ? i : order[i]];
    bool ok;
    if (exact_totals || want < k) {
      ok = status[i] == rp::capped_status(want, k) && (totals.empty() || totals[i] == want);
    } else if (want > k) {
      ok = status[i] == range_status::truncated &&
           (totals.empty() || (totals[i] >= k && totals[i] <= want));
    } else {
      ok = (status[i] == range_status::complete || status[i] == range_status::truncated) &&
           (totals.empty() || totals[i] == want);
    }
    if (!ok) {
      if (bad < 3) {
        ADD_FAILURE() << "query " << i << ": count " << want << ", k " << k << ", exact_totals "
                      << exact_totals << ": status " << int(status[i]) << ", total "
                      << (totals.empty() ? -1 : totals[i]);
      }
      bad++;
    }
  }
  return bad;
}

class IvfRabitqRangeProperty : public ::testing::TestWithParam<int64_t> {};

/** One seeded case: the properties listed at the top of this file, against brute force. */
TEST_P(IvfRabitqRangeProperty, Invariants)
{
  const auto c = rp::make_case(uint64_t(GetParam()),
                               {DistanceType::L2Expanded,
                                DistanceType::L2Expanded,
                                DistanceType::InnerProduct,
                                DistanceType::CosineExpanded});
  std::mt19937_64 rng(c.seed + 50);
  const bool haar = rng() % 7 != 0;
  const auto ip   = random_index_params(c, c.seed + 51, haar);
  SCOPED_TRACE(::testing::Message() << "case " << c << " index " << describe(ip));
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
  // the exact level decides in fp64 at the radius: the tie band is the fp64 rounding of the
  // distance (the fp32 bound scaled by 2^-29, times 4); none for exact integer arithmetic
  std::vector<double> band;
  if (!c.exact_arithmetic()) {
    band = bounds;
    for (auto& v : band) {
      v *= 0x1p-27;
    }
  }

  range_search_params ex;
  ex.failure_probability = 1e-12;
  ex.exact               = true;
  auto co                = ex;
  co.exact               = false;

  // 1. exact mode against brute force; code-decided mode returns the same pairs
  const auto fe = rp::search_owning(res, ex, index, b).rows;
  const auto fc = rp::search_owning(res, co, index, b).rows;
  {
    SCOPED_TRACE("exact mode against brute force");
    const auto a = rp::check_answer(fe, dist, n, c.metric, radii, band, bounds);
    EXPECT_EQ(a.false_pairs, 0) << a;
    EXPECT_EQ(a.bad_dist, 0) << a;
    EXPECT_EQ(a.unsorted, 0) << a;
    if (haar) { EXPECT_EQ(a.missed, 0) << a; }
  }
  {
    SCOPED_TRACE("code-decided mode against brute force and exact mode");
    const auto a = rp::check_answer(fc, dist, n, c.metric, radii, band, {});
    EXPECT_EQ(a.unsorted, 0) << a;
    if (haar) {
      EXPECT_EQ(a.false_pairs, 0) << a;
      EXPECT_EQ(a.missed, 0) << a;
      EXPECT_TRUE(same_pairs(fc, fe));
    }
  }
  const auto counts   = rp::row_lengths(fe);
  const auto counts_c = rp::row_lengths(fc);
  const int64_t total = fe.offsets.back();

  // 2. the caller-owned form appended at a random slot, and a count-only call
  {
    SCOPED_TRACE("caller-owned and count-only forms");
    const int64_t n_in = int64_t(c.seed % 7);
    for (int64_t capacity : {n_in + total, n_in}) {
      const auto r = rp::search_caller(res, ex, index, b, n_in, capacity, true);
      EXPECT_EQ(rp::check_offsets(r.rows.offsets, counts, n_in, 0), 0) << "capacity " << capacity;
      EXPECT_EQ(r.n_neighbors, n_in + total);
      EXPECT_EQ(r.totals, counts);
      for (int64_t q = 0; q < nq; q++) {
        if (capacity > n_in) {
          ASSERT_EQ(r.status[q], range_status::complete) << q;
          ASSERT_TRUE(rp::same_row(r.rows, q, fe, q)) << q;
        } else {
          EXPECT_EQ(r.status[q], counts[q] == 0 ? range_status::complete : range_status::overflow)
            << q;
        }
      }
    }
  }

  // 3. owning re-runs, scan kernels, group sizes and internal batches: the same bytes
  {
    SCOPED_TRACE("re-runs, kernels and batches");
    for (bool exact : {true, false}) {
      SCOPED_TRACE(::testing::Message() << "exact " << exact);
      auto p          = exact ? ex : co;
      const auto& ref = exact ? fe : fc;
      p.capacity_hint = 1;
      p.band_capacity = 1 + int64_t(rng() % 64);
      rt::expect_identical(rp::search_owning(res, p, index, b).rows, ref);
      p              = exact ? ex : co;
      p.max_batch    = 1 + int64_t(rng() % nq);
      const bool mma = has_mma() && rng() % 2 == 0;
      p.kernel       = mma ? scan_kernel::mma : scan_kernel::dp4a;
      p.scan_group_size =
        mma ? rp::pick<uint32_t>(rng, {16, 32, 64}) : rp::pick<uint32_t>(rng, {1, 2, 4, 8});
      SCOPED_TRACE(::testing::Message() << "max_batch " << p.max_batch << " mma " << mma
                                        << " group " << p.scan_group_size);
      rt::expect_identical(rp::search_owning(res, p, index, b).rows, ref);
    }
  }

  // 4. the result cap (range_select::any), both modes, with and without exact totals
  const auto caps = rp::caps_for(counts, c.seed + 2);
  for (bool exact : {true, false}) {
    const auto& full = exact ? fe : fc;
    const auto& cnt  = exact ? counts : counts_c;
    for (int64_t k : caps) {
      for (bool exact_totals : {true, false}) {
        SCOPED_TRACE(::testing::Message()
                     << "exact " << exact << " max_k " << k << " exact_totals " << exact_totals);
        auto p         = exact ? ex : co;
        p.max_k        = k;
        p.exact_totals = exact_totals;
        const auto own = rp::search_owning(res, p, index, b, true);
        EXPECT_EQ(rp::check_capped_rows(own.rows, full, k), 0);
        EXPECT_EQ(check_capped_counts(own.status, own.totals, cnt, k, exact_totals), 0);
        if (k > rp::max_of(cnt)) { rt::expect_identical(own.rows, full); }
        if (!exact_totals) { continue; }
        const auto r = rp::search_caller(res, p, index, b, 0, nq * k, true);
        EXPECT_EQ(rp::check_offsets(r.rows.offsets, cnt, 0, k), 0);
        EXPECT_EQ(check_capped_counts(r.status, r.totals, cnt, k, true), 0);
        EXPECT_EQ(rp::check_capped_rows(r.rows, full, k), 0);
      }
    }
  }

  // 5. a permutation of the queries permutes the rows (uncapped, both modes) and the counts and
  // statuses (capped, with and without exact totals: both are per-query decisions)
  {
    SCOPED_TRACE("query permutation");
    const auto perm = rp::permutation(nq, c.seed + 3);
    const rp::device_batch bp(
      res, rp::gather(queries, c.dim, perm), c.dim, rp::gather_radii(radii, perm));
    rt::expect_identical(rp::search_owning(res, ex, index, bp).rows, rp::gather_rows(fe, perm));
    rt::expect_identical(rp::search_owning(res, co, index, bp).rows, rp::gather_rows(fc, perm));
    const int64_t k = caps[caps.size() / 2];
    for (bool exact_totals : {true, false}) {
      SCOPED_TRACE(::testing::Message() << "max_k " << k << " exact_totals " << exact_totals);
      auto p         = co;
      p.max_k        = k;
      p.exact_totals = exact_totals;
      const auto one = rp::search_owning(res, p, index, b, true);
      const auto own = rp::search_owning(res, p, index, bp, true);
      EXPECT_EQ(rp::check_capped_rows(own.rows, fc, k, perm), 0);
      EXPECT_EQ(check_capped_counts(own.status, own.totals, counts_c, k, exact_totals, perm), 0);
      for (int64_t i = 0; i < nq; i++) {
        EXPECT_EQ(own.totals[i], one.totals[perm[i]]) << i;
        EXPECT_EQ(own.status[i], one.status[perm[i]]) << i;
      }
    }
  }

  // 6. batch invariance: a query alone and a sub-batch
  {
    SCOPED_TRACE("batch invariance");
    const int64_t q0 = int64_t(rng() % nq);
    const int64_t m  = 1 + int64_t(rng() % (nq - q0));
    const int64_t k  = caps.front();
    auto p           = co;
    p.max_k          = k;
    const auto one   = rp::search_owning(res, p, index, b, true);
    const std::vector<std::pair<int64_t, int64_t>> spans = {{q0, 1}, {q0, m}};
    for (auto [first, len] : spans) {
      SCOPED_TRACE(::testing::Message() << "queries [" << first << ", " << first + len << ")");
      std::vector<int64_t> sub(len);
      std::iota(sub.begin(), sub.end(), first);
      rt::expect_identical(rp::search_owning(res, ex, index, b, first, len).rows,
                           rp::gather_rows(fe, sub));
      rt::expect_identical(rp::search_owning(res, co, index, b, first, len).rows,
                           rp::gather_rows(fc, sub));
      const auto own = rp::search_owning(res, p, index, b, first, len, true);
      EXPECT_EQ(rp::check_capped_rows(own.rows, fc, k, sub), 0);
      for (int64_t i = 0; i < len; i++) {
        EXPECT_EQ(own.totals[i], one.totals[first + i]) << i;
        EXPECT_EQ(own.status[i], one.status[first + i]) << i;
      }
    }
    // every query alone (the one-query paths of the rotation, the plan scan and the finalization):
    // the bytes of its row in the batch, both modes, owning and caller-owned forms (statuses,
    // counts, n_neighbors), certified and margin probing, and filtered (the rows whose index is
    // not a multiple of 3)
    std::vector<uint32_t> words(raft::div_rounding_up_safe<int64_t>(n, 32), 0);
    for (int64_t i = 0; i < n; i++) {
      if (i % 3 != 0) { words[i / 32] |= 1u << (i % 32); }
    }
    cuvs::core::bitset<uint32_t, int64_t> bs(res, n);
    raft::update_device(bs.data(), words.data(), words.size(), stream);
    const cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> filter(bs.view());
    auto filtered = [&](const range_search_params& sp, int64_t q0, int64_t m) {
      auto csr = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, m, n);
      range_search(
        res, sp, index, b.queries_view(q0, m), b.radii_view(q0, m), std::nullopt, csr, filter);
      return rt::to_host_csr(res, csr);
    };
    const auto ff = filtered(co, 0, nq);
    auto margin   = raft::make_device_vector<float, int64_t>(res, 1);
    {
      const float h = 0.5f;
      raft::update_device(margin.data_handle(), &h, 1, stream);
    }
    const auto mv = std::make_optional(raft::make_const_mdspan(margin.view()));
    const auto fm = rp::search_owning(res, co, index, b, 0, nq, false, mv).rows;
    for (int64_t q = 0; q < nq; q++) {
      SCOPED_TRACE(::testing::Message() << "query " << q << " alone");
      const std::vector<int64_t> one_q = {q};
      rt::expect_identical(rp::search_owning(res, ex, index, b, q, 1).rows,
                           rp::gather_rows(fe, one_q));
      rt::expect_identical(rp::search_owning(res, co, index, b, q, 1).rows,
                           rp::gather_rows(fc, one_q));
      rt::expect_identical(rp::search_owning(res, co, index, b, q, 1, false, mv).rows,
                           rp::gather_rows(fm, one_q));
      rt::expect_identical(filtered(co, q, 1), rp::gather_rows(ff, one_q));
      const rp::device_batch bq(
        res, rp::gather(queries, c.dim, one_q), c.dim, rp::gather_radii(radii, one_q));
      const int64_t n_in = int64_t(c.seed % 5);
      const auto r       = rp::search_caller(res, ex, index, bq, n_in, n_in + counts[q], true);
      EXPECT_EQ(r.status[0], range_status::complete);
      EXPECT_EQ(r.totals[0], counts[q]);
      EXPECT_EQ(r.n_neighbors, n_in + counts[q]);
      EXPECT_TRUE(rp::same_row(r.rows, 0, rp::gather_rows(fe, one_q), 0));
      // and code-decided
      const auto rc = rp::search_caller(res, co, index, bq, n_in, n_in + counts_c[q], true);
      EXPECT_EQ(rc.status[0], range_status::complete);
      EXPECT_EQ(rc.totals[0], counts_c[q]);
      EXPECT_TRUE(rp::same_row(rc.rows, 0, rp::gather_rows(fc, one_q), 0));
    }
  }

  // 7. threshold monotonicity (certified probing, and every level's decision is monotone in the
  // radius, also where a bound fails): the rows at looser radii hold every pair of the rows, in
  // both modes (distances may differ: a pair can be decided at another level, or in fp64 only at
  // one of the radii)
  {
    SCOPED_TRACE("threshold monotonicity");
    const rp::device_batch bl(res, queries, c.dim, rp::looser_radii(radii, c.metric));
    EXPECT_EQ(rp::check_subset(fe, rp::search_owning(res, ex, index, bl).rows, false), 0);
    EXPECT_EQ(rp::check_subset(fc, rp::search_owning(res, co, index, bl).rows, false), 0);
  }

  // 8. another index of the same rows (Haar; every other case): the same exact-mode answer, bit
  // for bit (the exact level computes distances from the rows alone), and the same pairs in
  // code-decided mode
  if (haar && c.seed % 2 == 0) {
    auto ip2 = random_index_params(c, c.seed + 52, true);
    ip2.n_lists =
      std::min<uint32_t>(uint32_t(n), rp::pick<uint32_t>(rng, {1, 2, 5, 8, 16, 32, 64}));
    if (rng() % 3 == 0) {
      ip2.device_levels = 1;
      ip2.id_map        = memory_placement::host;
    }
    SCOPED_TRACE(::testing::Message() << "second index " << describe(ip2));
    const auto index2 = build(res, ip2, raft::make_const_mdspan(d_rows.view()));
    rt::expect_identical(rp::search_owning(res, ex, index2, b).rows, fe);
    EXPECT_TRUE(same_pairs(rp::search_owning(res, co, index2, b).rows, fe));
  }
}

INSTANTIATE_TEST_SUITE_P(Seeds, IvfRabitqRangeProperty, ::testing::Range<int64_t>(0, kCases));

}  // namespace

}  // namespace cuvs::neighbors::ivf_rabitq
