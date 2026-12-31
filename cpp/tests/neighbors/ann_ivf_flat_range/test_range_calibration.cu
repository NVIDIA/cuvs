/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Probe-margin calibration for IVF range search: the margin table, the calibration core, its
// serialization, and the calibration of IVF-Flat indexes.

#include "../../../src/neighbors/detail/range/calibration.cuh"
#include "../../../src/neighbors/detail/range/probe_plan.cuh"
#include "../../../src/neighbors/detail/range/range_common.cuh"
#include "ivf_flat_range_test.cuh"

#include <cuvs/neighbors/range_search.hpp>

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace cuvs::neighbors::detail::range {

using cuvs::distance::DistanceType;

namespace {

template <typename T>
auto to_device(raft::resources const& res, const std::vector<T>& h) -> rmm::device_uvector<T>
{
  auto stream = raft::resource::get_cuda_stream(res);
  rmm::device_uvector<T> d(h.size(), stream);
  raft::update_device(d.data(), h.data(), h.size(), stream);
  return d;
}

template <typename T>
auto to_host(raft::resources const& res, const T* d, size_t n) -> std::vector<T>
{
  std::vector<T> h(n);
  raft::update_host(h.data(), d, n, raft::resource::get_cuda_stream(res));
  raft::resource::sync_stream(res);
  return h;
}

auto random_floats(size_t n, uint64_t seed, float lo = -1.f, float hi = 1.f) -> std::vector<float>
{
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<float> u(lo, hi);
  std::vector<float> v(n);
  for (auto& x : v) {
    x = u(rng);
  }
  return v;
}

}  // namespace

/**
 * The margin table: exact at the calibration radii, the larger of two margins between their radii,
 * infinite outside them and for NaN; uniform calibrations; compute_probe_margins matches it.
 */
TEST(RangeDetail, MarginTable)
{
  range_calibration cal;
  cal.metric  = DistanceType::InnerProduct;
  cal.radii   = {0.5f, 0.9f, 0.7f};
  cal.margins = {0.3f, 0.1f, 0.2f};
  auto t      = make_margin_table(cal);
  ASSERT_EQ(t.n_points, 3);
  const float inf = std::numeric_limits<float>::infinity();
  EXPECT_EQ(t.margin(0.9f), 0.1f);
  EXPECT_EQ(t.margin(0.7f), 0.2f);
  EXPECT_EQ(t.margin(0.5f), 0.3f);
  EXPECT_EQ(t.margin(0.8f), 0.2f);  // between 0.9 and 0.7: the larger margin
  EXPECT_EQ(t.margin(0.6f), 0.3f);
  EXPECT_EQ(t.margin(0.95f), inf);  // outside the calibrated range
  EXPECT_EQ(t.margin(0.4f), inf);
  EXPECT_EQ(t.margin(std::nanf("")), inf);

  range_calibration l2;
  l2.metric  = DistanceType::L2Expanded;
  l2.radii   = {4.f, 1.f};
  l2.margins = {0.5f, 0.25f};
  auto t2    = make_margin_table(l2);
  EXPECT_EQ(t2.margin(1.f), 0.25f);
  EXPECT_EQ(t2.margin(2.f), 0.5f);
  EXPECT_EQ(t2.margin(5.f), inf);
  range_calibration empty;
  EXPECT_EQ(make_margin_table(empty).margin(1.f), inf);

  auto u  = make_uniform_range_calibration(DistanceType::CosineExpanded, 0.125f);
  auto tu = make_margin_table(u);
  EXPECT_EQ(tu.margin(0.3f), 0.125f);
  EXPECT_EQ(tu.margin(-2.f), 0.125f);
  EXPECT_EQ(u.n_lists, 0u);
  auto ui = make_uniform_range_calibration(DistanceType::InnerProduct, 0.25f);
  EXPECT_EQ(make_margin_table(ui).margin(12.f), 0.25f);
  EXPECT_THROW(make_uniform_range_calibration(DistanceType::BitwiseHamming, 0.f),
               raft::logic_error);

  // on the device: compute_probe_margins
  raft::resources res;
  std::vector<float> radii = {0.9f, 0.8f, 0.6f, 0.95f, std::nanf("")};
  auto dr                  = to_device(res, radii);
  rmm::device_uvector<float> dm(radii.size(), raft::resource::get_cuda_stream(res));
  cuvs::neighbors::compute_probe_margins(
    res,
    cal,
    raft::make_device_vector_view<const float, int64_t>(dr.data(), radii.size()),
    raft::make_device_vector_view<float, int64_t>(dm.data(), radii.size()));
  auto hm = to_host(res, dm.data(), radii.size());
  EXPECT_EQ(hm, (std::vector<float>{0.1f, 0.2f, 0.3f, inf, inf}));

  // a large batch (more queries than one CTA or one grid row): every margin is the table's
  const int64_t nb = 5000;
  std::vector<float> many(nb);
  std::mt19937_64 rng(3);
  for (auto& r : many) {
    r = std::uniform_real_distribution<float>(0.5f, 1.f)(rng);
  }
  auto dmany = to_device(res, many);
  rmm::device_uvector<float> dmm(nb, raft::resource::get_cuda_stream(res));
  cuvs::neighbors::compute_probe_margins(
    res,
    cal,
    raft::make_device_vector_view<const float, int64_t>(dmany.data(), nb),
    raft::make_device_vector_view<float, int64_t>(dmm.data(), nb));
  auto hmm         = to_host(res, dmm.data(), nb);
  const auto table = make_margin_table(cal);
  for (int64_t i = 0; i < nb; i++) {
    ASSERT_EQ(hmm[i], table.margin(many[i])) << i;
  }
}

/**
 * A calibration, gap or cap rule, survives serialization; bytes that are not a calibration, and
 * spreads that do not match the rule or the lists or are negative, are rejected.
 */
TEST(RangeDetail, CalibrationSerialization)
{
  raft::resources res;
  range_calibration cal;
  cal.metric            = DistanceType::CosineExpanded;
  cal.n_lists           = 1024;
  cal.dim               = 96;
  cal.centroid_checksum = 0x0123456789abcdefull;
  cal.radii             = {0.2f, 0.3f};
  cal.margins           = {0.05f, std::numeric_limits<float>::infinity()};
  cal.coverage          = 0.995;
  cal.alpha             = 0.008;
  cal.n_queries         = {100, 120};
  std::stringstream ss;
  serialize_range_calibration(res, ss, cal);
  range_calibration back;
  deserialize_range_calibration(res, ss, &back);
  EXPECT_EQ(back.metric, cal.metric);
  EXPECT_EQ(back.n_lists, cal.n_lists);
  EXPECT_EQ(back.dim, cal.dim);
  EXPECT_EQ(back.centroid_checksum, cal.centroid_checksum);
  EXPECT_EQ(back.radii, cal.radii);
  EXPECT_EQ(back.margins, cal.margins);
  EXPECT_EQ(back.coverage, cal.coverage);
  EXPECT_EQ(back.alpha, cal.alpha);
  EXPECT_EQ(back.n_queries, cal.n_queries);
  EXPECT_EQ(back.rule, range_probe_rule::gap);
  EXPECT_TRUE(back.list_spreads.empty());
  std::stringstream bad("not a calibration at all");
  EXPECT_THROW(deserialize_range_calibration(res, bad, &back), raft::logic_error);

  // a cap-rule calibration keeps its rule and spreads
  auto capc         = cal;
  capc.n_lists      = 5;
  capc.rule         = range_probe_rule::cap;
  capc.list_spreads = {0.1f, 0.2f, 0.f, 1.5f, 0.3f};
  std::stringstream cs;
  serialize_range_calibration(res, cs, capc);
  range_calibration cback;
  deserialize_range_calibration(res, cs, &cback);
  EXPECT_EQ(cback.rule, range_probe_rule::cap);
  EXPECT_EQ(cback.list_spreads, capc.list_spreads);
  EXPECT_EQ(cback.margins, capc.margins);
  // spreads that do not match the lists, or a gap rule with spreads, are rejected
  auto badc = capc;
  badc.list_spreads.pop_back();
  std::stringstream bs;
  EXPECT_THROW(serialize_range_calibration(res, bs, badc), raft::logic_error);
  badc              = cal;
  badc.list_spreads = {0.1f};
  EXPECT_THROW(serialize_range_calibration(res, bs, badc), raft::logic_error);
  badc                 = capc;
  badc.list_spreads[1] = -1.f;
  EXPECT_THROW(serialize_range_calibration(res, bs, badc), raft::logic_error);
}

class RangeCalibration : public ::testing::TestWithParam<DistanceType> {};

/**
 * The calibration core against a host reference of the per-query margins and their conformal
 * quantile, over more queries than one internal batch; without list spreads, the gap rule only.
 */
TEST_P(RangeCalibration, MatchesHostReference)
{
  const DistanceType metric = GetParam();
  raft::resources res;
  auto stream           = raft::resource::get_cuda_stream(res);
  const int64_t n_q     = 1500;  // more than one internal batch
  const int64_t n_lists = 64;
  const int64_t dim     = 8;
  auto hq               = random_floats(n_q * dim, 21);
  auto hc               = random_floats(n_lists * dim, 22);
  if (metric == DistanceType::CosineExpanded) {
    for (int64_t q = 0; q < n_q; q++) {
      double s = 0;
      for (int64_t i = 0; i < dim; i++) {
        s += double(hq[q * dim + i]) * hq[q * dim + i];
      }
      for (int64_t i = 0; i < dim; i++) {
        hq[q * dim + i] = float(hq[q * dim + i] / std::sqrt(s));
      }
    }
  }
  const bool sim = is_similarity(metric);
  // ground truth: random neighbors with random lists and distances spanning the radii
  std::mt19937_64 rng(23);
  std::vector<int64_t> offsets(n_q + 1, 0);
  std::vector<int32_t> lists;
  std::vector<float> dists;
  for (int64_t q = 0; q < n_q; q++) {
    const int n = std::uniform_int_distribution<int>(0, 30)(rng);
    for (int i = 0; i < n; i++) {
      lists.push_back(std::uniform_int_distribution<int32_t>(0, n_lists - 1)(rng));
      dists.push_back(std::uniform_real_distribution<float>(0.f, 1.f)(rng));
    }
    offsets[q + 1] = lists.size();
  }
  range_calibration_params params;
  params.radii = sim ? std::vector<float>{0.2f, 0.5f, 0.8f} : std::vector<float>{0.8f, 0.5f, 0.2f};
  params.coverage = 0.9;
  params.alpha    = 0.05;
  auto dq         = to_device(res, hq);
  auto dc         = to_device(res, hc);
  auto doff       = to_device(res, offsets);
  auto dl         = to_device(res, lists);
  auto dd         = to_device(res, dists);
  rmm::device_uvector<float> dn(n_lists, stream);
  compute_row_norms(res,
                    raft::make_device_matrix_view<const float, int64_t>(dc.data(), n_lists, dim),
                    raft::make_device_vector_view<float, int64_t>(dn.data(), n_lists));
  auto cal = calibrate_margins(
    res,
    params,
    metric,
    raft::make_device_matrix_view<const float, int64_t>(dq.data(), n_q, dim),
    raft::make_device_matrix_view<const float, int64_t>(dc.data(), n_lists, dim),
    raft::make_device_vector_view<const float, int64_t>(dn.data(), n_lists),
    raft::make_device_vector_view<const int64_t, int64_t>(doff.data(), n_q + 1),
    raft::make_device_vector_view<const int32_t, int64_t>(dl.data(), lists.size()),
    raft::make_device_vector_view<const float, int64_t>(dd.data(), dists.size()));
  ASSERT_EQ(cal.radii.size(), 3u);
  EXPECT_EQ(cal.metric, metric);
  // called as the bit-plane index calls it (no list spreads): always the gap rule, and the cap
  // rule cannot be forced
  EXPECT_EQ(cal.rule, range_probe_rule::gap);
  EXPECT_TRUE(cal.list_spreads.empty());
  {
    auto forced = params;
    forced.rule = range_probe_rule::cap;
    EXPECT_THROW(calibrate_margins(
                   res,
                   forced,
                   metric,
                   raft::make_device_matrix_view<const float, int64_t>(dq.data(), n_q, dim),
                   raft::make_device_matrix_view<const float, int64_t>(dc.data(), n_lists, dim),
                   raft::make_device_vector_view<const float, int64_t>(dn.data(), n_lists),
                   raft::make_device_vector_view<const int64_t, int64_t>(doff.data(), n_q + 1),
                   raft::make_device_vector_view<const int32_t, int64_t>(dl.data(), lists.size()),
                   raft::make_device_vector_view<const float, int64_t>(dd.data(), dists.size())),
                 raft::logic_error);
  }
  for (size_t i = 1; i < cal.radii.size(); i++) {
    EXPECT_TRUE(sim ? cal.radii[i - 1] > cal.radii[i] : cal.radii[i - 1] < cal.radii[i]);
  }
  auto hn = to_host(res, dn.data(), n_lists);
  for (size_t p = 0; p < cal.radii.size(); p++) {
    const float t = cal.radii[p];
    std::vector<double> dqs;
    for (int64_t q = 0; q < n_q; q++) {
      double qn2 = 0;
      std::vector<double> g;
      for (int64_t i = 0; i < dim; i++) {
        qn2 += double(hq[q * dim + i]) * hq[q * dim + i];
      }
      for (int64_t e = offsets[q]; e < offsets[q + 1]; e++) {
        const bool in = sim ? dists[e] >= t : dists[e] <= t;
        if (!in) { continue; }
        double cs = 0;
        for (int64_t i = 0; i < dim; i++) {
          cs += double(hq[q * dim + i]) * hc[lists[e] * dim + i];
        }
        g.push_back(probe_gap(metric, float(cs), hn[lists[e]], float(qn2), t));
      }
      if (g.empty()) { continue; }
      std::sort(g.begin(), g.end());
      const auto need = int64_t(std::ceil(params.coverage * g.size() - 1e-9));
      dqs.push_back(g[std::max<int64_t>(need, 1) - 1]);
    }
    std::sort(dqs.begin(), dqs.end());
    const auto n = int64_t(dqs.size());
    const auto k = int64_t(std::ceil((n + 1) * (1 - params.alpha) - 1e-12));
    EXPECT_EQ(cal.n_queries[p], n);
    ASSERT_LE(k, n);
    EXPECT_NEAR(cal.margins[p], dqs[k - 1], 1e-4) << "point " << p;
    // the conformal property on the tuning queries themselves
    const auto covered =
      std::count_if(dqs.begin(), dqs.end(), [&](double d) { return d <= cal.margins[p]; });
    EXPECT_GE(covered, k - 2);
  }
}

INSTANTIATE_TEST_CASE_P(RangeDetail,
                        RangeCalibration,
                        ::testing::Values(DistanceType::InnerProduct,
                                          DistanceType::CosineExpanded,
                                          DistanceType::L2Expanded,
                                          DistanceType::L2SqrtExpanded));

/**
 * Too few tuning queries for the quantile give an infinite margin; the calibration records the
 * index's shape and a centroid checksum that changes with the centroids; empty radii are rejected.
 */
TEST(RangeDetail, CalibrationEdgeCases)
{
  raft::resources res;
  auto stream = raft::resource::get_cuda_stream(res);
  // 5 tuning queries with matches and alpha = 0.008: k = ceil(6 * 0.992) = 6 > 5, so +inf
  const int64_t n_q = 5, n_lists = 4, dim = 4;
  auto hq                      = random_floats(n_q * dim, 1);
  auto hc                      = random_floats(n_lists * dim, 2);
  std::vector<int64_t> offsets = {0, 1, 2, 3, 4, 5};
  std::vector<int32_t> lists   = {0, 1, 2, 3, 0};
  std::vector<float> dists     = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
  auto dq                      = to_device(res, hq);
  auto dc                      = to_device(res, hc);
  auto doff                    = to_device(res, offsets);
  auto dl                      = to_device(res, lists);
  auto dd                      = to_device(res, dists);
  rmm::device_uvector<float> dn(n_lists, stream);
  compute_row_norms(res,
                    raft::make_device_matrix_view<const float, int64_t>(dc.data(), n_lists, dim),
                    raft::make_device_vector_view<float, int64_t>(dn.data(), n_lists));
  range_calibration_params p;
  p.radii  = {0.5f};
  auto cal = calibrate_margins(
    res,
    p,
    DistanceType::InnerProduct,
    raft::make_device_matrix_view<const float, int64_t>(dq.data(), n_q, dim),
    raft::make_device_matrix_view<const float, int64_t>(dc.data(), n_lists, dim),
    raft::make_device_vector_view<const float, int64_t>(dn.data(), n_lists),
    raft::make_device_vector_view<const int64_t, int64_t>(doff.data(), n_q + 1),
    raft::make_device_vector_view<const int32_t, int64_t>(dl.data(), lists.size()),
    raft::make_device_vector_view<const float, int64_t>(dd.data(), dists.size()));
  EXPECT_EQ(cal.n_queries[0], 5);
  EXPECT_EQ(cal.margins[0], std::numeric_limits<float>::infinity());
  EXPECT_EQ(cal.n_lists, uint32_t(n_lists));
  EXPECT_EQ(cal.dim, uint32_t(dim));
  EXPECT_NE(cal.centroid_checksum, 0u);
  // the checksum depends on the centroids
  hc[3] += 1e-3f;
  auto dc2 = to_device(res, hc);
  EXPECT_NE(centers_checksum(
              res, raft::make_device_matrix_view<const float, int64_t>(dc2.data(), n_lists, dim)),
            cal.centroid_checksum);
  // invalid parameters
  p.radii = {};
  EXPECT_THROW(calibrate_margins(
                 res,
                 p,
                 DistanceType::InnerProduct,
                 raft::make_device_matrix_view<const float, int64_t>(dq.data(), n_q, dim),
                 raft::make_device_matrix_view<const float, int64_t>(dc.data(), n_lists, dim),
                 raft::make_device_vector_view<const float, int64_t>(dn.data(), n_lists),
                 raft::make_device_vector_view<const int64_t, int64_t>(doff.data(), n_q + 1),
                 raft::make_device_vector_view<const int32_t, int64_t>(dl.data(), lists.size()),
                 raft::make_device_vector_view<const float, int64_t>(dd.data(), dists.size())),
               raft::logic_error);
}

/** Malformed ground-truth offsets and NaN calibration radii are rejected before use. */
TEST(RangeDetail, CalibrationRejectsMalformedGroundTruth)
{
  raft::resources res;
  auto stream           = raft::resource::get_cuda_stream(res);
  const int64_t n_q     = 4;
  const int64_t n_lists = 8, dim = 4;
  std::vector<float> hq(n_q * dim, 0.5f), hc(n_lists * dim, 0.25f);
  rmm::device_uvector<float> dq(hq.size(), stream), dc(hc.size(), stream), dn(n_lists, stream);
  raft::update_device(dq.data(), hq.data(), hq.size(), stream);
  raft::update_device(dc.data(), hc.data(), hc.size(), stream);
  compute_row_norms(res,
                    raft::make_device_matrix_view<const float, int64_t>(dc.data(), n_lists, dim),
                    raft::make_device_vector_view<float, int64_t>(dn.data(), n_lists));
  std::vector<int32_t> lists(6, 0);
  std::vector<float> dists(6, 0.1f);
  rmm::device_uvector<int32_t> dl(lists.size(), stream);
  rmm::device_uvector<float> dd(dists.size(), stream);
  raft::update_device(dl.data(), lists.data(), lists.size(), stream);
  raft::update_device(dd.data(), dists.data(), dists.size(), stream);
  cuvs::neighbors::range_calibration_params p;
  p.radii = {0.5f};
  for (std::vector<int64_t> offsets : {std::vector<int64_t>{0, 2, 1, 4, 6},      // decreasing
                                       std::vector<int64_t>{0, 2, 3, 4, 7},      // past the entries
                                       std::vector<int64_t>{-1, 2, 3, 4, 6}}) {  // negative
    rmm::device_uvector<int64_t> doff(offsets.size(), stream);
    raft::update_device(doff.data(), offsets.data(), offsets.size(), stream);
    EXPECT_THROW(calibrate_margins(
                   res,
                   p,
                   DistanceType::L2Expanded,
                   raft::make_device_matrix_view<const float, int64_t>(dq.data(), n_q, dim),
                   raft::make_device_matrix_view<const float, int64_t>(dc.data(), n_lists, dim),
                   raft::make_device_vector_view<const float, int64_t>(dn.data(), n_lists),
                   raft::make_device_vector_view<const int64_t, int64_t>(doff.data(), n_q + 1),
                   raft::make_device_vector_view<const int32_t, int64_t>(dl.data(), lists.size()),
                   raft::make_device_vector_view<const float, int64_t>(dd.data(), dists.size())),
                 raft::logic_error);
  }
  // NaN radii are rejected before anything sorts them
  p.radii = {0.5f, std::nanf(""), 0.2f};
  EXPECT_THROW(check_calibration_params(p), raft::logic_error);
}

/**
 * Validation, the margin table and serialization reject the same invalid calibrations; reading
 * rejects a corrupted magic or version and truncated bytes.
 */
TEST(RangeDetail, CalibrationValidation)
{
  raft::resources res;
  range_calibration cal;
  cal.metric    = DistanceType::L2Expanded;
  cal.radii     = {1.f, 2.f};
  cal.margins   = {0.5f, 0.75f};
  cal.n_queries = {10, 12};
  cal.coverage  = 0.99;
  cal.alpha     = 0.01;
  EXPECT_NO_THROW(validate_range_calibration(cal));
  auto bad = [&](auto edit) {
    auto c = cal;
    edit(c);
    EXPECT_THROW(validate_range_calibration(c), raft::logic_error);
    EXPECT_THROW(make_margin_table(c), raft::logic_error);  // validated before sorting
    std::stringstream ss;
    EXPECT_THROW(serialize_range_calibration(res, ss, c), raft::logic_error);  // never written
  };
  bad([](range_calibration& c) { c.radii[1] = std::nanf(""); });
  bad([](range_calibration& c) { c.margins[0] = std::nanf(""); });
  bad([](range_calibration& c) { c.margins.pop_back(); });
  bad([](range_calibration& c) { c.n_queries = {1}; });
  bad([](range_calibration& c) { c.metric = DistanceType::L1; });
  bad([](range_calibration& c) {
    c.radii.assign(kMaxCalibrationPoints + 1, 1.f);
    c.margins.assign(kMaxCalibrationPoints + 1, 1.f);
    c.n_queries.clear();
  });
  // a calibration made by hand (no tuning-query counts) is valid
  auto hand = cal;
  hand.n_queries.clear();
  EXPECT_NO_THROW(validate_range_calibration(hand));
  // reading checks the version, truncation and content
  std::stringstream ss;
  serialize_range_calibration(res, ss, cal);
  std::string bytes = ss.str();
  {
    auto wrong = bytes;
    wrong[0] ^= 0x7f;  // the magic
    std::stringstream in(wrong);
    range_calibration back;
    EXPECT_THROW(deserialize_range_calibration(res, in, &back), raft::logic_error);
    auto version = bytes;
    version[12] ^= 0x7f;  // inside the serialized version scalar
    std::stringstream in2(version);
    EXPECT_ANY_THROW(deserialize_range_calibration(res, in2, &back));
  }
  {
    std::stringstream in(bytes.substr(0, bytes.size() - 6));
    range_calibration back;
    EXPECT_ANY_THROW(deserialize_range_calibration(res, in, &back));
  }
  {
    std::stringstream in(bytes);
    range_calibration back;
    deserialize_range_calibration(res, in, &back);
    EXPECT_EQ(back.radii, cal.radii);
  }
}

}  // namespace cuvs::neighbors::detail::range

namespace cuvs::neighbors::ivf_flat {

template <typename T>
class RangeIvfFlatCalibrationTest : public RangeIvfFlatTest<T> {
 public:
  void test_calibration()
  {
    // calibration radii spanning the test radii (quantiles of the per-query radii, or the batch
    // radius and +-5%), so that the test radii get calibrated, finite margins
    std::vector<float> v;
    for (float x : this->radii_) {
      if (!std::isnan(x)) { v.push_back(x); }
    }
    std::sort(v.begin(), v.end());
    const float r    = v[v.size() / 2];
    const float span = std::max(0.05f * std::abs(r), 1e-3f);
    cuvs::neighbors::range_calibration_params cp;
    if (v.size() >= 5) {
      for (double f : {0.0, 0.25, 0.5, 0.75, 1.0}) {
        cp.radii.push_back(v[size_t(f * (v.size() - 1))]);
      }
      cp.radii.erase(std::unique(cp.radii.begin(), cp.radii.end()), cp.radii.end());
    } else {
      cp.radii = {r - span, r, r + span};
    }
    cp.coverage = 0.99;
    cp.alpha    = 0.05;
    auto cal =
      calibrate_range(this->res_, cp, *this->index_, raft::make_const_mdspan(this->tune_->view()));
    ASSERT_EQ(cal.margins.size(), cp.radii.size());
    EXPECT_EQ(cal.metric, this->p_.metric);
    // the same calibration from caller ground truth (an exact search of every list)
    {
      const int64_t nt  = this->tune_->extent(0);
      const float loose = rt::similarity(this->p_.metric)
                            ? *std::min_element(cp.radii.begin(), cp.radii.end())
                            : *std::max_element(cp.radii.begin(), cp.radii.end());
      auto rd           = raft::make_device_vector<float, int64_t>(this->res_, 1);
      raft::update_device(rd.data_handle(), &loose, 1, this->stream());
      auto gt = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(
        this->res_, nt, this->p_.n_rows);
      range_search(this->res_,
                   range_search_params{},
                   *this->index_,
                   raft::make_const_mdspan(this->tune_->view()),
                   raft::make_const_mdspan(rd.view()),
                   std::nullopt,
                   gt);
      auto st   = gt.structure_view();
      auto nnz  = st.get_nnz();
      auto cal2 = calibrate_range(
        this->res_,
        cp,
        *this->index_,
        raft::make_const_mdspan(this->tune_->view()),
        raft::make_device_vector_view<const int64_t, int64_t>(st.get_indptr().data(), nt + 1),
        raft::make_device_vector_view<const int64_t, int64_t>(
          nnz ? st.get_indices().data() : nullptr, nnz),
        raft::make_device_vector_view<const float, int64_t>(
          nnz ? gt.get_elements().data() : nullptr, nnz));
      EXPECT_EQ(cal2.margins, cal.margins);
      EXPECT_EQ(cal2.n_queries, cal.n_queries);
      EXPECT_EQ(cal2.rule, cal.rule);
      EXPECT_EQ(cal2.list_spreads, cal.list_spreads);
    }
    // a cap-rule calibration is searched with its list spreads
    if (cal.rule == cuvs::neighbors::range_probe_rule::cap) {
      ASSERT_EQ(cal.list_spreads.size(), size_t(this->index_->n_lists()));
    } else {
      EXPECT_TRUE(cal.list_spreads.empty());
    }
    auto spreads = raft::make_device_vector<float, int64_t>(this->res_, cal.list_spreads.size());
    raft::update_device(
      spreads.data_handle(), cal.list_spreads.data(), cal.list_spreads.size(), this->stream());
    range_search_params sp;
    if (!cal.list_spreads.empty()) {
      sp.probe_list_spreads = raft::make_const_mdspan(spreads.view());
    }
    EXPECT_TRUE(is_calibration_of(this->res_, cal, *this->index_));
    auto other = cal;
    other.centroid_checksum ^= 1;
    EXPECT_FALSE(is_calibration_of(this->res_, other, *this->index_));
    auto margins = raft::make_device_vector<float, int64_t>(this->res_, this->radii_.size());
    // the overload that also writes the list spreads (the cap rule needs them)
    cuvs::neighbors::compute_probe_margins(
      this->res_, cal, this->radii_view(), margins.view(), spreads.view());
    if (cal.rule == cuvs::neighbors::range_probe_rule::cap) {
      EXPECT_THROW(
        cuvs::neighbors::compute_probe_margins(this->res_, cal, this->radii_view(), margins.view()),
        raft::logic_error);
    }
    auto got = this->owning(sp,
                            raft::make_const_mdspan(this->queries_->view()),
                            this->radii_view(),
                            cuvs::neighbors::filtering::none_sample_filter{},
                            raft::make_const_mdspan(margins.view()));
    auto qy  = rt::check_answer(got, this->ref_, {}, 0.0);
    EXPECT_EQ(qy.false_pairs, 0);  // a subset of the lists: never a pair outside the radius
    EXPECT_GE(qy.mean_recall, 0.8) << this->p_;
    // an infinite margin is the search of every list
    const float inf = std::numeric_limits<float>::infinity();
    auto all        = raft::make_device_vector<float, int64_t>(this->res_, 1);
    raft::update_device(all.data_handle(), &inf, 1, this->stream());
    rt::expect_identical(this->owning(range_search_params{},
                                      raft::make_const_mdspan(this->queries_->view()),
                                      this->radii_view(),
                                      cuvs::neighbors::filtering::none_sample_filter{},
                                      raft::make_const_mdspan(all.view())),
                         this->exact_);
    rt::expect_identical(this->owning(sp,
                                      raft::make_const_mdspan(this->queries_->view()),
                                      this->radii_view(),
                                      cuvs::neighbors::filtering::none_sample_filter{},
                                      raft::make_const_mdspan(all.view())),
                         this->exact_);
  }
};

/**
 * calibrate_range of an IVF-Flat index per element type: the same calibration from caller ground
 * truth, is_calibration_of, margins with no false pair and a recall of at least 0.8, and an
 * infinite margin that is the search of every list.
 */
#define CUVS_IVF_FLAT_CALIBRATION_TESTS(T, NAME) \
  using NAME = RangeIvfFlatCalibrationTest<T>;   \
  TEST_P(NAME, Calibrate)                        \
  {                                              \
    this->test_exact();                          \
    this->test_calibration();                    \
  }                                              \
  INSTANTIATE_TEST_CASE_P(Small, NAME, ::testing::ValuesIn(small_inputs()));

CUVS_IVF_FLAT_CALIBRATION_TESTS(float, RangeIvfFlatCalibrationFloat)
CUVS_IVF_FLAT_CALIBRATION_TESTS(half, RangeIvfFlatCalibrationHalf)
CUVS_IVF_FLAT_CALIBRATION_TESTS(int8_t, RangeIvfFlatCalibrationInt8)
CUVS_IVF_FLAT_CALIBRATION_TESTS(uint8_t, RangeIvfFlatCalibrationUint8)

/** An index with adaptive centers, whose centroids move, cannot be calibrated. */
TEST(RangeIvfFlatCalibration, RejectsAdaptiveCenters)
{
  raft::resources res;
  auto stream = raft::resource::get_cuda_stream(res);
  auto data_h = make_values<float>(2000, 16, true, 3);
  auto data   = raft::make_device_matrix<float, int64_t>(res, 2000, 16);
  raft::update_device(data.data_handle(), data_h.data(), data_h.size(), stream);
  index_params ip;
  ip.n_lists          = 8;
  ip.metric           = DistanceType::InnerProduct;
  ip.adaptive_centers = true;
  auto idx            = build(res, ip, raft::make_const_mdspan(data.view()));
  cuvs::neighbors::range_calibration_params cp;
  cp.radii = {0.5f};
  EXPECT_THROW(calibrate_range(res, cp, idx, raft::make_const_mdspan(data.view())),
               raft::logic_error);
}

namespace {

/** Clustered data: 64 random centers in [0, 1)^dim, Gaussian noise of sd `noise`. */
auto clustered(
  int64_t n, int64_t dim, double noise, bool normalize, uint64_t seed, std::mt19937_64& crng)
  -> std::vector<float>
{
  std::vector<float> centers(64 * dim);
  std::mt19937_64 c0(7);  // the same centers for every call
  for (auto& x : centers) {
    x = std::uniform_real_distribution<float>(0.f, 1.f)(c0);
  }
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> g(0.f, float(noise));
  std::vector<float> out(n * dim);
  for (int64_t r = 0; r < n; r++) {
    const int64_t c = std::uniform_int_distribution<int64_t>(0, 63)(crng);
    double s        = 0;
    for (int64_t d = 0; d < dim; d++) {
      out[r * dim + d] = centers[c * dim + d] + g(rng);
      s += double(out[r * dim + d]) * out[r * dim + d];
    }
    if (normalize) {
      for (int64_t d = 0; d < dim; d++) {
        out[r * dim + d] = float(out[r * dim + d] / std::sqrt(s));
      }
    }
  }
  return out;
}

}  // namespace

/**
 * The calibration guarantee on held-out queries: finite margins that skip lists, and at least
 * about 1 - alpha of the queries keep `coverage` of their matches.
 */
TEST(RangeIvfFlatCalibration, HeldOutGuarantee)
{
  namespace rd = cuvs::neighbors::detail::range;
  for (auto metric : {DistanceType::L2Expanded, DistanceType::InnerProduct}) {
    raft::resources res;
    auto stream     = raft::resource::get_cuda_stream(res);
    const int64_t n = 20000, dim = 32, n_tune = 600, n_test = 300;
    const bool ip = metric == DistanceType::InnerProduct;
    std::mt19937_64 crng(1);
    auto data = clustered(n, dim, 0.05, ip, 2, crng);
    auto tune = clustered(n_tune, dim, 0.05, ip, 3, crng);
    auto test = clustered(n_test, dim, 0.05, ip, 4, crng);
    auto dd   = raft::make_device_matrix<float, int64_t>(res, n, dim);
    auto dt   = raft::make_device_matrix<float, int64_t>(res, n_tune, dim);
    auto dq   = raft::make_device_matrix<float, int64_t>(res, n_test, dim);
    raft::update_device(dd.data_handle(), data.data(), data.size(), stream);
    raft::update_device(dt.data_handle(), tune.data(), tune.size(), stream);
    raft::update_device(dq.data_handle(), test.data(), test.size(), stream);
    index_params ip_;
    ip_.n_lists = 128;
    ip_.metric  = metric;
    auto idx    = build(res, ip_, raft::make_const_mdspan(dd.view()));
    std::vector<double> bounds;
    auto tdist =
      rt::brute_force_distances(res, dd.data_handle(), n, dt.data_handle(), n_tune, dim, metric);
    auto dist = rt::brute_force_distances(
      res, dd.data_handle(), n, dq.data_handle(), n_test, dim, metric, &bounds);
    auto tr    = rt::kth_radii(tdist, n, n_tune, metric, 30);
    auto radii = rt::kth_radii(dist, n, n_test, metric, 30);
    std::sort(tr.begin(), tr.end());
    cuvs::neighbors::range_calibration_params cp;
    for (double f : {0.05, 0.25, 0.5, 0.75, 0.95}) {
      cp.radii.push_back(tr[size_t(f * (tr.size() - 1))]);
    }
    cp.coverage = 0.99;
    cp.alpha    = 0.05;
    // the automatic choice is one of the two forced calibrations, bit for bit
    auto chosen = calibrate_range(res, cp, idx, raft::make_const_mdspan(dt.view()));
    for (auto rule :
         {cuvs::neighbors::range_probe_rule::gap, cuvs::neighbors::range_probe_rule::cap}) {
      cp.rule  = rule;
      auto cal = calibrate_range(res, cp, idx, raft::make_const_mdspan(dt.view()));
      ASSERT_EQ(cal.rule, rule);
      if (chosen.rule == rule) {
        EXPECT_EQ(chosen.margins, cal.margins);
        EXPECT_EQ(chosen.list_spreads, cal.list_spreads);
      }
      for (float m : cal.margins) {
        ASSERT_TRUE(std::isfinite(m)) << "every calibration point has a finite margin";
      }
      auto spreads        = raft::make_device_vector<float, int64_t>(res, cal.list_spreads.size());
      const float* sp_ptr = cal.list_spreads.empty() ? nullptr : spreads.data_handle();
      range_search_params sp;
      if (sp_ptr != nullptr) { sp.probe_list_spreads = raft::make_const_mdspan(spreads.view()); }
      auto rdev = raft::make_device_vector<float, int64_t>(res, n_test);
      auto mdev = raft::make_device_vector<float, int64_t>(res, n_test);
      raft::update_device(rdev.data_handle(), radii.data(), n_test, stream);
      cuvs::neighbors::compute_probe_margins(
        res, cal, raft::make_const_mdspan(rdev.view()), mdev.view(), spreads.view());
      // some lists are skipped
      const int64_t nl = idx.n_lists();
      rmm::device_uvector<float> cn(nl, stream);
      auto centers =
        raft::make_device_matrix_view<const float, int64_t>(idx.centers().data_handle(), nl, dim);
      rd::compute_row_norms(
        res, centers, raft::make_device_vector_view<float, int64_t>(cn.data(), nl));
      rd::probe_plan plan(res,
                          n_test,
                          nl,
                          idx.size(),
                          rd::probe_plan_params{},
                          raft::resource::get_workspace_resource_ref(res));
      rd::make_probe_plan(
        res,
        metric,
        raft::make_const_mdspan(dq.view()),
        centers,
        raft::make_device_vector_view<const float, int64_t>(cn.data(), nl),
        raft::make_device_vector_view<const uint32_t, int64_t>(idx.list_sizes().data_handle(), nl),
        raft::make_const_mdspan(rdev.view()),
        std::make_optional(raft::make_const_mdspan(mdev.view())),
        plan,
        sp_ptr);
      std::vector<int64_t> stats(rd::kNumPlanStats);
      raft::update_host(stats.data(), plan.stats.data(), stats.size(), stream);
      raft::resource::sync_stream(res);
      EXPECT_LT(stats[rd::kProbedPairs], int64_t(n_test) * nl / 2) << "margins skip most lists";
      // coverage of the held-out queries
      auto out = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, n_test, n);
      range_search(res,
                   sp,
                   idx,
                   raft::make_const_mdspan(dq.view()),
                   raft::make_const_mdspan(rdev.view()),
                   std::make_optional(raft::make_const_mdspan(mdev.view())),
                   out);
      auto got = rt::to_host_csr(res, out);
      auto ref = rt::make_reference(dist, n, n_test, metric, radii, 0.0, nullptr, &bounds);
      auto qy  = rt::check_answer(got, ref, {}, 0.0);
      EXPECT_EQ(qy.false_pairs, 0);
      // share of queries with recall >= 0.99, against 1 - alpha with 3 sd of a 300-query sample
      const double slack = 3 * std::sqrt(cp.alpha * (1 - cp.alpha) / n_test) + 1.0 / n_test;
      EXPECT_GE(qy.share_ge_99, 1 - cp.alpha - slack)
        << "metric " << int(metric) << " rule " << int(rule);
    }
  }
}

namespace {

/** Frees pinned host memory. */
struct pinned_free {
  void operator()(void* p) const { RAFT_CUDA_TRY_NO_THROW(cudaFreeHost(p)); }
};

/** A copy of `h` in pinned host memory. */
template <typename T>
auto to_pinned(const std::vector<T>& h) -> std::unique_ptr<T[], pinned_free>
{
  T* p = nullptr;
  RAFT_CUDA_TRY(cudaMallocHost(&p, std::max<size_t>(h.size(), 1) * sizeof(T)));
  std::copy(h.begin(), h.end(), p);
  return std::unique_ptr<T[], pinned_free>(p);
}

/** The bits of floats, to compare them exactly. */
auto float_bits(const std::vector<float>& v) -> std::vector<uint32_t>
{
  std::vector<uint32_t> u(v.size());
  if (!v.empty()) { std::memcpy(u.data(), v.data(), v.size() * sizeof(float)); }
  return u;
}

/** Expects two calibrations to be the same, bit for bit. */
void expect_same_calibration(const cuvs::neighbors::range_calibration& a,
                             const cuvs::neighbors::range_calibration& b,
                             const std::string& what)
{
  EXPECT_EQ(a.metric, b.metric) << what;
  EXPECT_EQ(a.rule, b.rule) << what;
  EXPECT_EQ(a.n_lists, b.n_lists) << what;
  EXPECT_EQ(a.dim, b.dim) << what;
  EXPECT_EQ(a.centroid_checksum, b.centroid_checksum) << what;
  EXPECT_EQ(float_bits(a.radii), float_bits(b.radii)) << what;
  EXPECT_EQ(float_bits(a.margins), float_bits(b.margins)) << what;
  EXPECT_EQ(a.n_queries, b.n_queries) << what;
  EXPECT_EQ(float_bits(a.list_spreads), float_bits(b.list_spreads)) << what;
  EXPECT_EQ(a.coverage, b.coverage) << what;
  EXPECT_EQ(a.alpha, b.alpha) << what;
}

/**
 * A capped device for a calibration: a limiting adaptor of `limit` bytes over CUDA (with a pool
 * over it when `pool`) as the current device resource, and the workspace of `res` on top of it. The
 * previous current device resource is restored after `res` is gone.
 */
struct capped_device {
  capped_device(size_t limit, bool pool)
    : cap(rmm::mr::cuda_memory_resource{}, limit),
      pool_mr(cuda::mr::any_device_resource{cap}, 0, limit / 256 * 256),
      guard{pool ? rmm::mr::set_current_device_resource(pool_mr)
                 : rmm::mr::set_current_device_resource(cap)}
  {
    raft::resource::set_workspace_to_global_resource(res, limit);
  }

  rmm::mr::limiting_resource_adaptor cap;
  rmm::mr::pool_memory_resource pool_mr;
  struct restore {
    cuda::mr::any_device_resource prev;
    ~restore() { rmm::mr::set_current_device_resource(prev); }
  } guard;
  raft::resources res;

  capped_device(const capped_device&)            = delete;
  capped_device& operator=(const capped_device&) = delete;
};

}  // namespace

/**
 * In small workspaces the calibration walks the ground truth in several chunks and splits the
 * queries with the most pairs across chunks; the calibration is the same, bit for bit, as in the
 * default workspace, also with the ground truth in pinned host memory. The small workspace is a
 * limit on the workspace alone, or a limiting adaptor (with or without a pool over it) as the
 * current device resource with the workspace on top: nothing the calibration allocates grows with
 * the pairs.
 */
TEST(RangeIvfFlatCalibration, BoundedWorkspace)
{
  namespace rd = cuvs::neighbors::detail::range;
  for (auto metric : {DistanceType::L2Expanded, DistanceType::InnerProduct}) {
    raft::resources res;
    auto stream     = raft::resource::get_cuda_stream(res);
    const int64_t n = 20000, dim = 8, n_tune = 1100, n_central = 4;
    const bool ip = metric == DistanceType::InnerProduct;
    std::mt19937_64 crng(5);
    auto data = clustered(n, dim, 0.05, ip, 6, crng);
    auto tune = clustered(n_tune, dim, 0.05, ip, 7, crng);
    // a few tuning queries near the mean of the data: within the loosest radius of most rows
    std::vector<double> mean(dim, 0.0);
    for (int64_t r = 0; r < n; r++) {
      for (int64_t d = 0; d < dim; d++) {
        mean[d] += data[r * dim + d] / double(n);
      }
    }
    double mn = 0;
    for (auto m : mean) {
      mn += m * m;
    }
    mn = std::sqrt(mn);
    for (int64_t c = 0; c < n_central; c++) {
      for (int64_t d = 0; d < dim; d++) {
        tune[(10 * c) * dim + d] = float(ip ? mean[d] / mn : mean[d]) + 1e-3f * float(c);
      }
    }
    // the radii: the 1%, 10% and 60% closest rows of the first central query
    std::vector<float> to_mean(n);
    for (int64_t r = 0; r < n; r++) {
      double v = 0;
      for (int64_t d = 0; d < dim; d++) {
        const double x = data[r * dim + d], y = tune[d];
        v += ip ? x * y : (x - y) * (x - y);
      }
      to_mean[r] = float(v);
    }
    std::sort(to_mean.begin(), to_mean.end());
    if (ip) { std::reverse(to_mean.begin(), to_mean.end()); }
    cuvs::neighbors::range_calibration_params cp;
    cp.radii    = {to_mean[n / 100], to_mean[n / 10], to_mean[3 * n / 5]};
    cp.coverage = 0.9;
    cp.alpha    = 0.1;
    auto dd     = raft::make_device_matrix<float, int64_t>(res, n, dim);
    auto dt     = raft::make_device_matrix<float, int64_t>(res, n_tune, dim);
    raft::update_device(dd.data_handle(), data.data(), data.size(), stream);
    raft::update_device(dt.data_handle(), tune.data(), tune.size(), stream);
    index_params ip_;
    ip_.n_lists   = 32;
    ip_.metric    = metric;
    auto idx      = build(res, ip_, raft::make_const_mdspan(dd.view()));
    const auto qv = raft::make_const_mdspan(dt.view());
    // the ground truth at the loosest radius: an exact search of every list
    auto gt = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, n_tune, n);
    range_search(res, range_search_params{}, idx, qv, cp.radii[2], std::nullopt, gt);
    auto st           = gt.structure_view();
    const int64_t nnz = st.get_nnz();
    std::vector<int64_t> off(n_tune + 1), ind(nnz);
    std::vector<float> dst(nnz);
    raft::update_host(off.data(), st.get_indptr().data(), n_tune + 1, stream);
    raft::update_host(ind.data(), st.get_indices().data(), nnz, stream);
    raft::update_host(dst.data(), gt.get_elements().data(), nnz, stream);
    raft::resource::sync_stream(res);
    int64_t largest = 0;
    for (int64_t q = 0; q < n_tune; q++) {
      largest = std::max(largest, off[q + 1] - off[q]);
    }
    auto device_gt = [&](const int64_t* o, const int64_t* i, const float* d) {
      return std::make_tuple(raft::make_device_vector_view<const int64_t, int64_t>(o, n_tune + 1),
                             raft::make_device_vector_view<const int64_t, int64_t>(i, nnz),
                             raft::make_device_vector_view<const float, int64_t>(d, nnz));
    };
    auto calibrate =
      [&](raft::resources const& r, const int64_t* o, const int64_t* i, const float* d) {
        auto [vo, vi, vd] = device_gt(o, i, d);
        return calibrate_range(r, cp, idx, qv, vo, vi, vd);
      };
    auto ref =
      calibrate(res, st.get_indptr().data(), st.get_indices().data(), gt.get_elements().data());
    ASSERT_EQ(ref.margins.size(), 3u);
    for (float m : ref.margins) {
      ASSERT_TRUE(std::isfinite(m));
    }
    expect_same_calibration(ref, calibrate_range(res, cp, idx, qv), "all-lists ground truth");
    auto p_off = to_pinned(off);
    auto p_ind = to_pinned(ind);
    auto p_dst = to_pinned(dst);
    for (size_t limit : {size_t{320} << 10, size_t{2} << 20}) {
      // a chunk holds at most limit / (2 kCalibrationMinBytesPerPair) pairs: several chunks, and
      // in the smaller workspace the largest queries span several (the lists of all the pairs
      // alone would not fit)
      const auto chunk = int64_t(limit / (2 * rd::kCalibrationMinBytesPerPair));
      ASSERT_GT(nnz, 2 * chunk);
      if (limit < (size_t{1} << 20)) {
        ASSERT_GT(nnz * int64_t(sizeof(int32_t)), int64_t(limit));
        ASSERT_GT(largest, chunk);
      }
      const std::string what =
        "metric " + std::to_string(int(metric)) + " workspace " + std::to_string(limit);
      auto check = [&](raft::resources const& r, const std::string& how) {
        expect_same_calibration(
          ref,
          calibrate(r, st.get_indptr().data(), st.get_indices().data(), gt.get_elements().data()),
          what + how + ", device ground truth");
        expect_same_calibration(ref,
                                calibrate(r, p_off.get(), p_ind.get(), p_dst.get()),
                                what + how + ", pinned ground truth");
      };
      {
        raft::resources small;
        raft::resource::set_workspace_to_global_resource(small, limit);
        check(small, "");
      }
      for (bool pool : {false, true}) {
        capped_device cd(limit, pool);
        check(cd.res, pool ? ", pool over a capped device" : ", capped device");
      }
    }
  }
}

/** Calibration rejects an index whose ground-truth indices are held by several lists. */
TEST(RangeIvfFlatCalibration, RejectsIndicesInSeveralLists)
{
  raft::resources res;
  auto stream     = raft::resource::get_cuda_stream(res);
  const int64_t n = 1000, dim = 8;
  auto a = make_values<float>(n, dim, false, 51);
  std::vector<float> both(2 * n * dim);
  for (int64_t i = 0; i < n * dim; i++) {
    both[i]           = a[i];
    both[n * dim + i] = a[i] + 100.f;  // the copies are far away: other lists
  }
  auto db = raft::make_device_matrix<float, int64_t>(res, 2 * n, dim);
  raft::update_device(db.data_handle(), both.data(), both.size(), stream);
  index_params ip;
  ip.n_lists           = 16;
  ip.metric            = DistanceType::L2Expanded;
  ip.add_data_on_build = false;
  auto idx             = build(res, ip, raft::make_const_mdspan(db.view()));
  std::vector<int64_t> ids(2 * n);
  for (int64_t i = 0; i < 2 * n; i++) {
    ids[i] = i % n;  // every index twice
  }
  auto di = raft::make_device_vector<int64_t, int64_t>(res, 2 * n);
  raft::update_device(di.data_handle(), ids.data(), ids.size(), stream);
  extend(res,
         raft::make_const_mdspan(db.view()),
         std::make_optional(raft::make_const_mdspan(di.view())),
         &idx);
  cuvs::neighbors::range_calibration_params cp;
  cp.radii     = {1e9f};  // every pair: both copies of every index are matches
  auto queries = raft::make_device_matrix_view<const float, int64_t>(db.data_handle(), 10, dim);
  EXPECT_THROW(calibrate_range(res, cp, idx, queries), raft::logic_error);
}

}  // namespace cuvs::neighbors::ivf_flat
