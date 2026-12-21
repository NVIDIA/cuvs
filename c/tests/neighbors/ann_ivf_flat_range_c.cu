/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "neighbors/range_test_utils.cuh"

#include <cuvs/core/c_api.h>
#include <cuvs/neighbors/ivf_flat.h>
#include <cuvs/neighbors/range_search.h>

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/random/rng.cuh>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unistd.h>
#include <vector>

extern "C" cuvsError_t run_ivf_flat_range(int64_t n_rows,
                                          int64_t n_queries,
                                          int64_t dim,
                                          float* dataset,
                                          float* queries,
                                          cuvsDistanceType metric,
                                          uint32_t n_lists,
                                          float radius,
                                          int64_t max_pairs,
                                          int64_t* count_offsets,
                                          uint8_t* count_status,
                                          int64_t* count_total,
                                          int64_t* offsets,
                                          int64_t* indices,
                                          float* distances,
                                          uint8_t* status,
                                          int64_t* total,
                                          int64_t* owning_offsets,
                                          int64_t* owning_indices,
                                          float* owning_distances,
                                          int64_t* owning_nnz);

namespace {

namespace rt = cuvs::neighbors::range_test;
using cuvs::distance::DistanceType;

/** A non-owning DLPack tensor over existing memory (rank 1 or 2). */
struct tensor {
  DLManagedTensor t{};
  int64_t shape[2]{};

  tensor(void* data, std::initializer_list<int64_t> dims, DLDataType dtype, DLDeviceType dev = kDLCUDA)
  {
    t.dl_tensor.data               = data;
    t.dl_tensor.device.device_type = dev;
    t.dl_tensor.ndim               = static_cast<int32_t>(dims.size());
    t.dl_tensor.dtype              = dtype;
    int i                          = 0;
    for (auto d : dims) {
      shape[i++] = d;
    }
    t.dl_tensor.shape = shape;
  }
  tensor(const tensor&)            = delete;
  tensor& operator=(const tensor&) = delete;
  DLManagedTensor* get() { return &t; }
};

constexpr DLDataType kF32{kDLFloat, 32, 1};
constexpr DLDataType kI64{kDLInt, 64, 1};
constexpr DLDataType kI8{kDLInt, 8, 1};
constexpr DLDataType kU8{kDLUInt, 8, 1};
constexpr DLDataType kU32{kDLUInt, 32, 1};

auto last_error() -> std::string { return cuvsGetLastErrorText(); }

/** Random float data, in [lo, hi). */
auto random_data(raft::resources const& res, int64_t n, uint64_t seed, float lo, float hi)
  -> rmm::device_uvector<float>
{
  rmm::device_uvector<float> d(n, raft::resource::get_cuda_stream(res));
  raft::random::RngState rng(seed);
  raft::random::uniform(res, rng, d.data(), n, lo, hi);
  return d;
}

auto median(std::vector<float> v) -> float
{
  std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
  return v[v.size() / 2];
}

/** Tie band of the fp32 search against the fp64 reference. */
auto tie_band(const std::vector<double>& dist, int64_t dim) -> double
{
  double scale = 1;
  for (double d : dist) {
    scale = std::max(scale, std::abs(d));
  }
  return 1e-5 * double(dim) * scale;
}

/** Host CSR of an owning result. */
auto result_to_host(cuvsResources_t res, cuvsRangeResult_t result) -> rt::host_csr
{
  int64_t nq = 0, nnz = 0;
  EXPECT_EQ(cuvsRangeResultGetNQueries(result, &nq), CUVS_SUCCESS);
  EXPECT_EQ(cuvsRangeResultGetNnz(result, &nnz), CUVS_SUCCESS);
  rt::host_csr h;
  h.offsets.resize(nq + 1);
  h.indices.resize(nnz);
  h.distances.resize(nnz);
  auto copy = [&](auto getter, void* dst) {
    DLManagedTensor v{};
    ASSERT_EQ(getter(result, &v), CUVS_SUCCESS) << last_error();
    DLManagedTensor hv = v;
    hv.dl_tensor.data               = dst;
    hv.dl_tensor.device.device_type = kDLCPU;
    hv.deleter                      = nullptr;
    EXPECT_EQ(cuvsMatrixCopy(res, &v, &hv), CUVS_SUCCESS) << last_error();
    v.deleter(&v);
  };
  copy(cuvsRangeResultGetRowOffsets, h.offsets.data());
  copy(cuvsRangeResultGetIndices, h.indices.data());
  copy(cuvsRangeResultGetDistances, h.distances.data());
  EXPECT_EQ(cuvsStreamSync(res), CUVS_SUCCESS);
  return h;
}

/** An IVF-Flat index built through the C API. */
struct c_index {
  cuvsIvfFlatIndex_t index = nullptr;

  c_index(cuvsResources_t res, float* data, int64_t n, int64_t dim, cuvsDistanceType m, uint32_t n_lists)
  {
    cuvsIvfFlatIndexParams_t p;
    EXPECT_EQ(cuvsIvfFlatIndexParamsCreate(&p), CUVS_SUCCESS);
    p->metric  = m;
    p->n_lists = n_lists;
    EXPECT_EQ(cuvsIvfFlatIndexCreate(&index), CUVS_SUCCESS);
    tensor d(data, {n, dim}, kF32);
    EXPECT_EQ(cuvsIvfFlatBuild(res, p, d.get(), index), CUVS_SUCCESS) << last_error();
    EXPECT_EQ(cuvsIvfFlatIndexParamsDestroy(p), CUVS_SUCCESS);
  }
  ~c_index() { cuvsIvfFlatIndexDestroy(index); }
};

/** Owning range search through the C API. */
auto owning_search(cuvsResources_t res,
                   cuvsIvfFlatIndex_t index,
                   float* queries,
                   int64_t nq,
                   int64_t dim,
                   float radius,
                   float* margins = nullptr,
                   cuvsFilter filter = {0, NO_FILTER},
                   float* spreads    = nullptr,
                   int64_t n_lists   = 0) -> rt::host_csr
{
  cuvsIvfFlatRangeSearchParams_t p;
  EXPECT_EQ(cuvsIvfFlatRangeSearchParamsCreate(&p), CUVS_SUCCESS);
  cuvsRangeResult_t result;
  EXPECT_EQ(cuvsRangeResultCreate(&result), CUVS_SUCCESS);
  tensor q(queries, {nq, dim}, kF32);
  tensor r(&radius, {1}, kF32, kDLCPU);
  tensor m(margins, {nq}, kF32);
  tensor s(spreads, {n_lists}, kF32);
  EXPECT_EQ(cuvsIvfFlatRangeSearchAlloc(res,
                                        p,
                                        index,
                                        q.get(),
                                        r.get(),
                                        margins == nullptr ? nullptr : m.get(),
                                        spreads == nullptr ? nullptr : s.get(),
                                        result,
                                        nullptr,
                                        nullptr,
                                        filter),
            CUVS_SUCCESS)
    << last_error();
  auto h = result_to_host(res, result);
  EXPECT_EQ(cuvsRangeResultDestroy(result), CUVS_SUCCESS);
  EXPECT_EQ(cuvsIvfFlatRangeSearchParamsDestroy(p), CUVS_SUCCESS);
  return h;
}

/** Share of the pairs of `ref` found in `got` (both sorted within rows). */
auto pair_recall(const rt::host_csr& got, const rt::host_csr& ref) -> double
{
  int64_t found = 0, total = 0;
  for (int64_t q = 0; q < ref.n_rows(); q++) {
    std::vector<int64_t> a(got.indices.begin() + got.offsets[q],
                           got.indices.begin() + got.offsets[q + 1]);
    for (int64_t i = ref.offsets[q]; i < ref.offsets[q + 1]; i++) {
      total++;
      found += std::binary_search(a.begin(), a.end(), ref.indices[i]);
    }
  }
  return total == 0 ? 1.0 : double(found) / double(total);
}

struct RangeCInputs {
  cuvsDistanceType metric;
  int64_t n_rows, n_queries, dim;
  uint32_t n_lists;
  int64_t k;
};

class IvfFlatRangeC : public ::testing::TestWithParam<RangeCInputs> {};

/** Count-only, exactly sized caller-owned and owning C searches give the same exact answer. */
TEST_P(IvfFlatRangeC, CountFillAndOwning)
{
  const auto p = GetParam();
  raft::resources res;
  const auto metric = static_cast<DistanceType>(p.metric);
  const bool ip     = metric == DistanceType::InnerProduct;
  auto data         = random_data(res, p.n_rows * p.dim, 1234, ip ? -1.f : 0.1f, ip ? 1.f : 2.f);
  auto queries      = random_data(res, p.n_queries * p.dim, 99, ip ? -1.f : 0.1f, ip ? 1.f : 2.f);
  auto dist         = rt::brute_force_distances<float>(
    res, data.data(), p.n_rows, queries.data(), p.n_queries, p.dim, metric);
  const float radius = median(rt::kth_radii(dist, p.n_rows, p.n_queries, metric, p.k));
  raft::resource::sync_stream(res);

  const int64_t nq = p.n_queries, max_pairs = p.n_rows * p.n_queries;
  std::vector<int64_t> count_offsets(nq + 1), offsets(nq + 1), owning_offsets(nq + 1);
  std::vector<uint8_t> count_status(nq), status(nq);
  std::vector<int64_t> indices(max_pairs), owning_indices(max_pairs);
  std::vector<float> distances(max_pairs), owning_distances(max_pairs);
  int64_t count_total = -1, total = -1, owning_nnz = -1;
  ASSERT_EQ(run_ivf_flat_range(p.n_rows,
                               nq,
                               p.dim,
                               data.data(),
                               queries.data(),
                               p.metric,
                               p.n_lists,
                               radius,
                               max_pairs,
                               count_offsets.data(),
                               count_status.data(),
                               &count_total,
                               offsets.data(),
                               indices.data(),
                               distances.data(),
                               status.data(),
                               &total,
                               owning_offsets.data(),
                               owning_indices.data(),
                               owning_distances.data(),
                               &owning_nnz),
            CUVS_SUCCESS)
    << last_error();

  // 1. the count-only pass gives the exact offsets; every non-empty row overflowed
  EXPECT_EQ(count_total, total);
  EXPECT_EQ(count_offsets, offsets);
  EXPECT_EQ(count_offsets[0], 0);
  for (int64_t q = 0; q < nq; q++) {
    const bool empty = count_offsets[q + 1] == count_offsets[q];
    EXPECT_EQ(count_status[q], empty ? CUVS_RANGE_COMPLETE : CUVS_RANGE_OVERFLOW) << "query " << q;
  }

  // 2. with exactly that space every row is written, and the answer is exact
  ASSERT_GT(total, 0);
  for (int64_t q = 0; q < nq; q++) {
    EXPECT_EQ(status[q], CUVS_RANGE_COMPLETE) << "query " << q;
  }
  rt::host_csr got{offsets,
                   std::vector<int64_t>(indices.begin(), indices.begin() + total),
                   std::vector<float>(distances.begin(), distances.begin() + total)};
  const double tol = tie_band(dist, p.dim);
  auto ref         = rt::make_reference(dist, p.n_rows, nq, metric, {radius}, tol);
  auto quality     = rt::check_answer(got, ref, {}, tol);
  EXPECT_EQ(quality.missed_pairs, 0);
  EXPECT_EQ(quality.false_pairs, 0);

  // 3. the owning form returns the same CSR, bit for bit
  rt::host_csr own{owning_offsets,
                   std::vector<int64_t>(owning_indices.begin(), owning_indices.begin() + owning_nnz),
                   std::vector<float>(owning_distances.begin(),
                                      owning_distances.begin() + owning_nnz)};
  rt::expect_identical(got, own);
}

// every supported metric
INSTANTIATE_TEST_SUITE_P(IvfFlatRangeC,
                         IvfFlatRangeC,
                         ::testing::Values(RangeCInputs{L2Expanded, 4000, 40, 24, 32, 30},
                                           RangeCInputs{InnerProduct, 4000, 40, 24, 32, 30},
                                           RangeCInputs{L2SqrtExpanded, 3000, 17, 13, 16, 5},
                                           RangeCInputs{CosineExpanded, 3000, 17, 64, 16, 50}));

/** C gap-rule calibration: equal margins with or without ground truth, and after serialization. */
TEST(IvfFlatRangeCCalibration, CalibrateSerializeAndSearch)
{
  raft::resources rr;
  const int64_t n = 8000, dim = 16, n_tune = 300, n_test = 100;
  auto data  = random_data(rr, n * dim, 7, 0.f, 1.f);
  auto tune  = random_data(rr, n_tune * dim, 8, 0.f, 1.f);
  auto test  = random_data(rr, n_test * dim, 9, 0.f, 1.f);
  auto dist  = rt::brute_force_distances<float>(
    rr, data.data(), n, tune.data(), n_tune, dim, DistanceType::L2Expanded);
  const float r_small = median(rt::kth_radii(dist, n, n_tune, DistanceType::L2Expanded, 10));
  const float r_large = median(rt::kth_radii(dist, n, n_tune, DistanceType::L2Expanded, 40));
  raft::resource::sync_stream(rr);

  cuvsResources_t res;
  ASSERT_EQ(cuvsResourcesCreate(&res), CUVS_SUCCESS);
  {
    c_index idx(res, data.data(), n, dim, L2Expanded, 64);
    tensor tq(tune.data(), {n_tune, dim}, kF32);

    // without ground truth (an exact range search of every list)
    float radii[2] = {r_large, r_small};
    cuvsRangeCalibrationParams_t cp;
    ASSERT_EQ(cuvsRangeCalibrationParamsCreate(&cp), CUVS_SUCCESS);
    EXPECT_DOUBLE_EQ(cp->coverage, 0.995);
    EXPECT_DOUBLE_EQ(cp->alpha, 0.008);
    EXPECT_DOUBLE_EQ(cp->list_spread_quantile, 0.99);
    EXPECT_EQ(cp->rule, CUVS_RANGE_PROBE_RULE_AUTO);
    cp->radii   = radii;
    cp->n_radii = 2;
    cp->rule    = CUVS_RANGE_PROBE_RULE_GAP;  // the gap rule (see CapRule for the cap rule)
    cuvsRangeCalibration_t cal;
    ASSERT_EQ(cuvsRangeCalibrationCreate(&cal), CUVS_SUCCESS);
    ASSERT_EQ(cuvsIvfFlatCalibrateRange(res, cp, idx.index, tq.get(), nullptr, nullptr, nullptr, cal),
              CUVS_SUCCESS)
      << last_error();
    uint32_t n_points = 0;
    ASSERT_EQ(cuvsRangeCalibrationGetNPoints(cal, &n_points), CUVS_SUCCESS);
    ASSERT_EQ(n_points, 2u);
    std::vector<float> cr(2), cm(2);
    std::vector<int64_t> cn(2);
    ASSERT_EQ(cuvsRangeCalibrationGetPoints(cal, cr.data(), cm.data(), cn.data()), CUVS_SUCCESS);
    EXPECT_EQ(cr[0], r_small);  // the most selective radius first
    EXPECT_EQ(cr[1], r_large);
    EXPECT_GT(cn[0], 0);
    EXPECT_GT(cn[1], 0);
    cuvsDistanceType m;
    double coverage = 0, alpha = 0;
    cuvsRangeProbeRule rule = CUVS_RANGE_PROBE_RULE_AUTO;
    ASSERT_EQ(cuvsRangeCalibrationGetInfo(cal, &m, &coverage, &alpha, &rule), CUVS_SUCCESS);
    EXPECT_EQ(m, L2Expanded);
    EXPECT_DOUBLE_EQ(coverage, 0.995);
    EXPECT_DOUBLE_EQ(alpha, 0.008);
    EXPECT_EQ(rule, CUVS_RANGE_PROBE_RULE_GAP);
    uint32_t n_spreads = 99;
    ASSERT_EQ(cuvsRangeCalibrationGetListSpreads(cal, &n_spreads, nullptr), CUVS_SUCCESS);
    EXPECT_EQ(n_spreads, 0u);  // the gap rule has no list spreads
    bool is_cal = false;
    ASSERT_EQ(cuvsIvfFlatIsCalibrationOf(res, cal, idx.index, &is_cal), CUVS_SUCCESS);
    EXPECT_TRUE(is_cal);

    // with ground truth: the exact owning answer at the loosest radius gives the same margins
    {
      cuvsIvfFlatRangeSearchParams_t sp;
      ASSERT_EQ(cuvsIvfFlatRangeSearchParamsCreate(&sp), CUVS_SUCCESS);
      cuvsRangeResult_t gt;
      ASSERT_EQ(cuvsRangeResultCreate(&gt), CUVS_SUCCESS);
      float r = r_large;
      tensor rt_(&r, {1}, kF32, kDLCPU);
      ASSERT_EQ(cuvsIvfFlatRangeSearchAlloc(res,
                                            sp,
                                            idx.index,
                                            tq.get(),
                                            rt_.get(),
                                            nullptr,
                                            nullptr,
                                            gt,
                                            nullptr,
                                            nullptr,
                                            cuvsFilter{0, NO_FILTER}),
                CUVS_SUCCESS)
        << last_error();
      DLManagedTensor go{}, gi{}, gd{};
      ASSERT_EQ(cuvsRangeResultGetRowOffsets(gt, &go), CUVS_SUCCESS);
      ASSERT_EQ(cuvsRangeResultGetIndices(gt, &gi), CUVS_SUCCESS);
      ASSERT_EQ(cuvsRangeResultGetDistances(gt, &gd), CUVS_SUCCESS);
      cuvsRangeCalibration_t cal_gt;
      ASSERT_EQ(cuvsRangeCalibrationCreate(&cal_gt), CUVS_SUCCESS);
      ASSERT_EQ(cuvsIvfFlatCalibrateRange(res, cp, idx.index, tq.get(), &go, &gi, &gd, cal_gt),
                CUVS_SUCCESS)
        << last_error();
      std::vector<float> gm(2);
      ASSERT_EQ(cuvsRangeCalibrationGetPoints(cal_gt, nullptr, gm.data(), nullptr), CUVS_SUCCESS);
      EXPECT_EQ(gm, cm);
      // ground truth must be complete: all three or none
      EXPECT_EQ(cuvsIvfFlatCalibrateRange(res, cp, idx.index, tq.get(), &go, nullptr, nullptr, cal_gt),
                CUVS_ERROR);
      go.deleter(&go);
      gi.deleter(&gi);
      gd.deleter(&gd);
      EXPECT_EQ(cuvsRangeCalibrationDestroy(cal_gt), CUVS_SUCCESS);
      EXPECT_EQ(cuvsRangeResultDestroy(gt), CUVS_SUCCESS);
      EXPECT_EQ(cuvsIvfFlatRangeSearchParamsDestroy(sp), CUVS_SUCCESS);
    }

    // serialization round trip
    const std::string file =
      ::testing::TempDir() + "/range_calibration_c_" + std::to_string(getpid()) + ".bin";
    ASSERT_EQ(cuvsRangeCalibrationSerialize(res, file.c_str(), cal), CUVS_SUCCESS) << last_error();
    cuvsRangeCalibration_t loaded;
    ASSERT_EQ(cuvsRangeCalibrationCreate(&loaded), CUVS_SUCCESS);
    ASSERT_EQ(cuvsRangeCalibrationDeserialize(res, file.c_str(), loaded), CUVS_SUCCESS)
      << last_error();
    std::remove(file.c_str());
    std::vector<float> lr(2), lm(2);
    ASSERT_EQ(cuvsRangeCalibrationGetPoints(loaded, lr.data(), lm.data(), nullptr), CUVS_SUCCESS);
    EXPECT_EQ(lr, cr);
    EXPECT_EQ(lm, cm);
    is_cal = false;
    ASSERT_EQ(cuvsIvfFlatIsCalibrationOf(res, loaded, idx.index, &is_cal), CUVS_SUCCESS);
    EXPECT_TRUE(is_cal);

    // margins on the device, then a calibrated search of held-out queries
    rmm::device_uvector<float> d_radii(n_test, raft::resource::get_cuda_stream(rr));
    rmm::device_uvector<float> d_margins(n_test, raft::resource::get_cuda_stream(rr));
    std::vector<float> h_radii(n_test, r_large);
    raft::update_device(d_radii.data(), h_radii.data(), n_test, raft::resource::get_cuda_stream(rr));
    raft::resource::sync_stream(rr);
    tensor tr(d_radii.data(), {n_test}, kF32), tm(d_margins.data(), {n_test}, kF32);
    ASSERT_EQ(cuvsComputeProbeMargins(res, loaded, tr.get(), tm.get(), nullptr), CUVS_SUCCESS)
      << last_error();
    tensor no_spreads(nullptr, {0}, kF32);  // a gap-rule calibration writes no spreads
    ASSERT_EQ(cuvsComputeProbeMargins(res, loaded, tr.get(), tm.get(), no_spreads.get()),
              CUVS_SUCCESS)
      << last_error();
    std::vector<float> h_margins(n_test);
    ASSERT_EQ(cuvsStreamSync(res), CUVS_SUCCESS);
    raft::update_host(h_margins.data(), d_margins.data(), n_test, raft::resource::get_cuda_stream(rr));
    raft::resource::sync_stream(rr);
    for (float x : h_margins) {
      EXPECT_EQ(x, cm[1]);
    }
    auto exact      = owning_search(res, idx.index, test.data(), n_test, dim, r_large);
    auto calibrated = owning_search(res, idx.index, test.data(), n_test, dim, r_large, d_margins.data());
    EXPECT_GE(pair_recall(calibrated, exact), 0.98);
    EXPECT_LE(calibrated.indices.size(), exact.indices.size());

    // a uniform calibration applies to any index of its metric
    cuvsRangeCalibration_t uniform;
    ASSERT_EQ(cuvsRangeCalibrationCreate(&uniform), CUVS_SUCCESS);
    ASSERT_EQ(cuvsRangeCalibrationSetUniform(uniform, L2Expanded, INFINITY), CUVS_SUCCESS);
    is_cal = false;
    ASSERT_EQ(cuvsIvfFlatIsCalibrationOf(res, uniform, idx.index, &is_cal), CUVS_SUCCESS);
    EXPECT_TRUE(is_cal);
    ASSERT_EQ(cuvsRangeCalibrationSetUniform(uniform, InnerProduct, 0.5f), CUVS_SUCCESS);
    ASSERT_EQ(cuvsIvfFlatIsCalibrationOf(res, uniform, idx.index, &is_cal), CUVS_SUCCESS);
    EXPECT_FALSE(is_cal);  // another metric

    // a calibration of another index does not apply
    {
      c_index other(res, data.data(), n, dim, L2Expanded, 32);
      ASSERT_EQ(cuvsIvfFlatIsCalibrationOf(res, cal, other.index, &is_cal), CUVS_SUCCESS);
      EXPECT_FALSE(is_cal);
    }

    // no radii is an error
    cp->n_radii = 0;
    EXPECT_EQ(cuvsIvfFlatCalibrateRange(res, cp, idx.index, tq.get(), nullptr, nullptr, nullptr, cal),
              CUVS_ERROR);

    EXPECT_EQ(cuvsRangeCalibrationDestroy(uniform), CUVS_SUCCESS);
    EXPECT_EQ(cuvsRangeCalibrationDestroy(loaded), CUVS_SUCCESS);
    EXPECT_EQ(cuvsRangeCalibrationDestroy(cal), CUVS_SUCCESS);
    EXPECT_EQ(cuvsRangeCalibrationParamsDestroy(cp), CUVS_SUCCESS);
  }
  EXPECT_EQ(cuvsResourcesDestroy(res), CUVS_SUCCESS);
}

/** A small portable generator (splitmix64), so that the data does not depend on the C++ library. */
struct splitmix64 {
  uint64_t s;
  auto next() -> uint64_t
  {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z          = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  auto uniform() -> double { return double(next() >> 11) * 0x1p-53; }
  auto normal() -> double  // Box-Muller
  {
    const double u1 = 1.0 - uniform();
    const double u2 = uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
  }
};

/**
 * Gaussian clusters of two very different spreads, [n, dim] row-major on the host: the even
 * clusters (half the rows) are tight (`tight`) and shifted by `offset` in every dimension, the odd
 * ones wide (`wide`). The gap margin that covers the wide lists probes the tight lists from far
 * away, the cap rule (margins in units of each list's spread) does not.
 */
auto mixed_spread_clusters(
  int64_t n, int64_t dim, int n_clusters, uint64_t seed, float tight, float wide, double offset)
  -> std::vector<float>
{
  splitmix64 g{seed};
  std::vector<float> centers(n_clusters * dim);
  for (auto& c : centers) {
    c = static_cast<float>(g.uniform());
  }
  std::vector<float> out(n * dim);
  for (int64_t i = 0; i < n; i++) {
    const double u     = g.uniform();
    const uint64_t k   = g.next() % uint64_t(n_clusters / 2);
    const int64_t c    = int64_t(2 * k + (u < 0.5 ? 0 : 1));
    const double sigma = c % 2 == 0 ? tight : wide;
    const double shift = c % 2 == 0 ? offset : 0.0;
    for (int64_t d = 0; d < dim; d++) {
      out[i * dim + d] =
        static_cast<float>(double(centers[c * dim + d]) + shift + sigma * g.normal());
    }
  }
  return out;
}

/** The cap rule through the C API: chosen where it probes fewer rows, searched with its spreads. */
TEST(IvfFlatRangeCCalibration, CapRule)
{
  raft::resources rr;
  auto stream       = raft::resource::get_cuda_stream(rr);
  const int64_t n   = 20000, dim = 16, n_tune = 400, n_test = 100;
  const int n_lists = 64;
  auto all = mixed_spread_clusters(n + n_tune + n_test, dim, n_lists, 21, 0.01f, 0.25f, 4.0);
  rmm::device_uvector<float> data(n * dim, stream), tune(n_tune * dim, stream),
    test(n_test * dim, stream);
  raft::update_device(data.data(), all.data(), n * dim, stream);
  raft::update_device(tune.data(), all.data() + n * dim, n_tune * dim, stream);
  raft::update_device(test.data(), all.data() + (n + n_tune) * dim, n_test * dim, stream);
  auto dist = rt::brute_force_distances<float>(
    rr, data.data(), n, tune.data(), n_tune, dim, DistanceType::L2Expanded);
  // radii of the wide clusters' scale (the upper quartile of the k-th neighbor distances)
  auto upper_quartile = [](std::vector<float> v) {
    std::nth_element(v.begin(), v.begin() + 3 * v.size() / 4, v.end());
    return v[3 * v.size() / 4];
  };
  const float r_small =
    upper_quartile(rt::kth_radii(dist, n, n_tune, DistanceType::L2Expanded, 10));
  const float r_large =
    upper_quartile(rt::kth_radii(dist, n, n_tune, DistanceType::L2Expanded, 40));

  cuvsResources_t res;
  ASSERT_EQ(cuvsResourcesCreate(&res), CUVS_SUCCESS);
  {
    c_index idx(res, data.data(), n, dim, L2Expanded, n_lists);
    tensor tq(tune.data(), {n_tune, dim}, kF32);
    float radii[2] = {r_small, r_large};
    cuvsRangeCalibrationParams_t cp;
    ASSERT_EQ(cuvsRangeCalibrationParamsCreate(&cp), CUVS_SUCCESS);
    cp->radii   = radii;
    cp->n_radii = 2;

    // the automatic choice is the cap rule on this data, the same as the forced cap rule
    cuvsRangeCalibration_t cal, forced;
    ASSERT_EQ(cuvsRangeCalibrationCreate(&cal), CUVS_SUCCESS);
    ASSERT_EQ(cuvsRangeCalibrationCreate(&forced), CUVS_SUCCESS);
    ASSERT_EQ(cuvsIvfFlatCalibrateRange(res, cp, idx.index, tq.get(), nullptr, nullptr, nullptr, cal),
              CUVS_SUCCESS)
      << last_error();
    cuvsRangeProbeRule rule = CUVS_RANGE_PROBE_RULE_AUTO;
    ASSERT_EQ(cuvsRangeCalibrationGetInfo(cal, nullptr, nullptr, nullptr, &rule), CUVS_SUCCESS);
    ASSERT_EQ(rule, CUVS_RANGE_PROBE_RULE_CAP);
    uint32_t n_spreads = 0;
    ASSERT_EQ(cuvsRangeCalibrationGetListSpreads(cal, &n_spreads, nullptr), CUVS_SUCCESS);
    ASSERT_EQ(n_spreads, uint32_t(n_lists));
    std::vector<float> spreads(n_spreads);
    ASSERT_EQ(cuvsRangeCalibrationGetListSpreads(cal, &n_spreads, spreads.data()), CUVS_SUCCESS);
    for (float x : spreads) {
      EXPECT_TRUE(std::isfinite(x) && x >= 0) << x;
    }
    EXPECT_LT(*std::min_element(spreads.begin(), spreads.end()),
              0.5f * *std::max_element(spreads.begin(), spreads.end()));
    std::vector<float> cm(2), fm(2);
    ASSERT_EQ(cuvsRangeCalibrationGetPoints(cal, nullptr, cm.data(), nullptr), CUVS_SUCCESS);
    cp->rule = CUVS_RANGE_PROBE_RULE_CAP;
    ASSERT_EQ(
      cuvsIvfFlatCalibrateRange(res, cp, idx.index, tq.get(), nullptr, nullptr, nullptr, forced),
      CUVS_SUCCESS)
      << last_error();
    ASSERT_EQ(cuvsRangeCalibrationGetPoints(forced, nullptr, fm.data(), nullptr), CUVS_SUCCESS);
    EXPECT_EQ(fm, cm);
    cp->rule = CUVS_RANGE_PROBE_RULE_GAP;
    ASSERT_EQ(
      cuvsIvfFlatCalibrateRange(res, cp, idx.index, tq.get(), nullptr, nullptr, nullptr, forced),
      CUVS_SUCCESS)
      << last_error();
    ASSERT_EQ(cuvsRangeCalibrationGetInfo(forced, nullptr, nullptr, nullptr, &rule), CUVS_SUCCESS);
    EXPECT_EQ(rule, CUVS_RANGE_PROBE_RULE_GAP);
    cp->rule = static_cast<cuvsRangeProbeRule>(7);
    EXPECT_EQ(
      cuvsIvfFlatCalibrateRange(res, cp, idx.index, tq.get(), nullptr, nullptr, nullptr, forced),
      CUVS_ERROR);

    // the rule and the spreads survive serialization
    const std::string file =
      ::testing::TempDir() + "/range_calibration_cap_c_" + std::to_string(getpid()) + ".bin";
    ASSERT_EQ(cuvsRangeCalibrationSerialize(res, file.c_str(), cal), CUVS_SUCCESS) << last_error();
    cuvsRangeCalibration_t loaded;
    ASSERT_EQ(cuvsRangeCalibrationCreate(&loaded), CUVS_SUCCESS);
    ASSERT_EQ(cuvsRangeCalibrationDeserialize(res, file.c_str(), loaded), CUVS_SUCCESS)
      << last_error();
    std::remove(file.c_str());
    ASSERT_EQ(cuvsRangeCalibrationGetInfo(loaded, nullptr, nullptr, nullptr, &rule), CUVS_SUCCESS);
    EXPECT_EQ(rule, CUVS_RANGE_PROBE_RULE_CAP);
    std::vector<float> loaded_spreads(n_lists);
    ASSERT_EQ(cuvsRangeCalibrationGetListSpreads(loaded, &n_spreads, loaded_spreads.data()),
              CUVS_SUCCESS);
    EXPECT_EQ(loaded_spreads, spreads);

    // margins: a cap-rule calibration needs a spreads output of one element per list
    rmm::device_uvector<float> d_radii(n_test, stream), d_margins(n_test, stream);
    rmm::device_uvector<float> d_spreads(n_lists, stream);
    std::vector<float> h_radii(n_test, r_large);
    raft::update_device(d_radii.data(), h_radii.data(), n_test, stream);
    raft::resource::sync_stream(rr);
    tensor tr(d_radii.data(), {n_test}, kF32), tm(d_margins.data(), {n_test}, kF32);
    tensor ts(d_spreads.data(), {int64_t(n_lists)}, kF32);
    tensor ts_short(d_spreads.data(), {int64_t(n_lists) - 1}, kF32);
    EXPECT_EQ(cuvsComputeProbeMargins(res, loaded, tr.get(), tm.get(), nullptr), CUVS_ERROR);
    EXPECT_EQ(cuvsComputeProbeMargins(res, loaded, tr.get(), tm.get(), ts_short.get()),
              CUVS_ERROR);
    ASSERT_EQ(cuvsComputeProbeMargins(res, loaded, tr.get(), tm.get(), ts.get()), CUVS_SUCCESS)
      << last_error();
    ASSERT_EQ(cuvsStreamSync(res), CUVS_SUCCESS);
    std::vector<float> h_margins(n_test), h_spreads(n_lists);
    raft::update_host(h_margins.data(), d_margins.data(), n_test, stream);
    raft::update_host(h_spreads.data(), d_spreads.data(), n_lists, stream);
    raft::resource::sync_stream(rr);
    EXPECT_EQ(h_spreads, spreads);
    for (float x : h_margins) {
      EXPECT_EQ(x, cm[1]);
    }

    // held-out queries: the cap-rule search finds at least 98% of the exact pairs, and the owning
    // and caller-owned forms agree
    auto exact  = owning_search(res, idx.index, test.data(), n_test, dim, r_large);
    auto capped = owning_search(res,
                                idx.index,
                                test.data(),
                                n_test,
                                dim,
                                r_large,
                                d_margins.data(),
                                cuvsFilter{0, NO_FILTER},
                                d_spreads.data(),
                                n_lists);
    EXPECT_GE(pair_recall(capped, exact), 0.98);
    EXPECT_LE(capped.indices.size(), exact.indices.size());
    EXPECT_GT(exact.indices.size(), 0u);
    {
      cuvsIvfFlatRangeSearchParams_t sp;
      ASSERT_EQ(cuvsIvfFlatRangeSearchParamsCreate(&sp), CUVS_SUCCESS);
      const int64_t cap_slots = std::max<int64_t>(1, int64_t(capped.indices.size()));
      rmm::device_uvector<int64_t> d_offsets(n_test + 1, stream), d_indices(cap_slots, stream);
      // the slots of unwritten rows (and absent distances) are copied back too: initialize them
      RAFT_CUDA_TRY(
        cudaMemsetAsync(d_indices.data(), 0xff, d_indices.size() * sizeof(int64_t), stream.get()));
      rmm::device_uvector<int64_t> d_nn(1, stream);
      RAFT_CUDA_TRY(cudaMemsetAsync(d_nn.data(), 0, sizeof(int64_t), stream.get()));
      raft::resource::sync_stream(rr);
      float radius = r_large;
      tensor q(test.data(), {n_test, dim}, kF32), r(&radius, {1}, kF32, kDLCPU);
      tensor offs(d_offsets.data(), {n_test + 1}, kI64), inds(d_indices.data(), {cap_slots}, kI64);
      tensor nn(d_nn.data(), {1}, kI64);
      ASSERT_EQ(cuvsIvfFlatRangeSearch(res,
                                       sp,
                                       idx.index,
                                       q.get(),
                                       r.get(),
                                       tm.get(),
                                       ts.get(),
                                       offs.get(),
                                       inds.get(),
                                       nullptr,
                                       nn.get(),
                                       nullptr,
                                       nullptr,
                                       cuvsFilter{0, NO_FILTER}),
                CUVS_SUCCESS)
        << last_error();
      ASSERT_EQ(cuvsStreamSync(res), CUVS_SUCCESS);
      auto got = rt::to_host_csr(rr, d_offsets.data(), n_test, d_indices.data(), nullptr);
      EXPECT_EQ(got.offsets, capped.offsets);
      EXPECT_EQ(got.indices, capped.indices);
      // spreads that do not match the index's lists are rejected
      EXPECT_EQ(cuvsIvfFlatRangeSearch(res,
                                       sp,
                                       idx.index,
                                       q.get(),
                                       r.get(),
                                       tm.get(),
                                       ts_short.get(),
                                       offs.get(),
                                       inds.get(),
                                       nullptr,
                                       nn.get(),
                                       nullptr,
                                       nullptr,
                                       cuvsFilter{0, NO_FILTER}),
                CUVS_ERROR);
      EXPECT_EQ(cuvsIvfFlatRangeSearchParamsDestroy(sp), CUVS_SUCCESS);
    }

    EXPECT_EQ(cuvsRangeCalibrationDestroy(loaded), CUVS_SUCCESS);
    EXPECT_EQ(cuvsRangeCalibrationDestroy(forced), CUVS_SUCCESS);
    EXPECT_EQ(cuvsRangeCalibrationDestroy(cal), CUVS_SUCCESS);
    EXPECT_EQ(cuvsRangeCalibrationParamsDestroy(cp), CUVS_SUCCESS);
  }
  EXPECT_EQ(cuvsResourcesDestroy(res), CUVS_SUCCESS);
}

/** A bitset filter with per-query device radii gives the filtered answer; bad arguments fail. */
TEST(IvfFlatRangeCArguments, FilterRadiiAndErrors)
{
  raft::resources rr;
  auto stream       = raft::resource::get_cuda_stream(rr);
  const int64_t n   = 3000, dim = 12, nq = 25;
  auto data         = random_data(rr, n * dim, 3, 0.f, 1.f);
  auto queries      = random_data(rr, nq * dim, 4, 0.f, 1.f);
  auto dist         = rt::brute_force_distances<float>(
    rr, data.data(), n, queries.data(), nq, dim, DistanceType::L2Expanded);
  const auto radii  = rt::kth_radii(dist, n, nq, DistanceType::L2Expanded, 20);
  const int64_t cap = n * nq;
  rmm::device_uvector<float> d_radii(nq, stream);
  rmm::device_uvector<int64_t> d_offsets(nq + 1, stream), d_indices(cap, stream), d_nn(2, stream);
  // the slots of unwritten rows are copied back too: initialize them
  RAFT_CUDA_TRY(
    cudaMemsetAsync(d_indices.data(), 0xff, d_indices.size() * sizeof(int64_t), stream.get()));
  rmm::device_uvector<uint32_t> d_bits((n + 31) / 32, stream);
  std::vector<uint32_t> bits((n + 31) / 32, 0);
  std::vector<bool> keep(n);
  for (int64_t i = 0; i < n; i++) {
    keep[i] = i % 3 != 0;
    if (keep[i]) { bits[i / 32] |= 1u << (i % 32); }
  }
  raft::update_device(d_radii.data(), radii.data(), nq, stream);
  raft::update_device(d_bits.data(), bits.data(), bits.size(), stream);
  RAFT_CUDA_TRY(cudaMemsetAsync(d_nn.data(), 0, 2 * sizeof(int64_t), stream.get()));
  raft::resource::sync_stream(rr);

  cuvsResources_t res;
  ASSERT_EQ(cuvsResourcesCreate(&res), CUVS_SUCCESS);
  {
    c_index idx(res, data.data(), n, dim, L2Expanded, 16);
    cuvsIvfFlatRangeSearchParams_t sp;
    ASSERT_EQ(cuvsIvfFlatRangeSearchParamsCreate(&sp), CUVS_SUCCESS);
    EXPECT_EQ(sp->capacity_hint, 0);
    tensor q(queries.data(), {nq, dim}, kF32), r(d_radii.data(), {nq}, kF32);
    tensor offs(d_offsets.data(), {nq + 1}, kI64), inds(d_indices.data(), {cap}, kI64);
    tensor nn(d_nn.data(), {1}, kI64), bitset(d_bits.data(), {int64_t(bits.size())}, kU32);
    cuvsFilter filter{reinterpret_cast<uintptr_t>(bitset.get()), BITSET};

    // per-query device radii, a bitset filter, no distances and no status
    ASSERT_EQ(cuvsIvfFlatRangeSearch(res,
                                     sp,
                                     idx.index,
                                     q.get(),
                                     r.get(),
                                     nullptr,
                                     nullptr,
                                     offs.get(),
                                     inds.get(),
                                     nullptr,
                                     nn.get(),
                                     nullptr,
                                     nullptr,
                                     filter),
              CUVS_SUCCESS)
      << last_error();
    ASSERT_EQ(cuvsStreamSync(res), CUVS_SUCCESS);
    auto got  = rt::to_host_csr(rr, d_offsets.data(), nq, d_indices.data(), nullptr);
    auto ref  = rt::make_reference(dist, n, nq, DistanceType::L2Expanded, radii, tie_band(dist, dim), &keep);
    int64_t missed = 0, wrong = 0;
    for (int64_t qi = 0; qi < nq; qi++) {
      std::vector<int64_t> row(got.indices.begin() + got.offsets[qi],
                               got.indices.begin() + got.offsets[qi + 1]);
      for (auto& [x, d] : ref.sure[qi]) {
        missed += !std::binary_search(row.begin(), row.end(), x);
      }
      for (auto x : row) {
        wrong += !keep[x];
      }
    }
    EXPECT_EQ(missed, 0);
    EXPECT_EQ(wrong, 0);

    // argument errors are reported, not thrown
    tensor nn2(d_nn.data(), {2}, kI64);
    EXPECT_EQ(cuvsIvfFlatRangeSearch(res,
                                     sp,
                                     idx.index,
                                     q.get(),
                                     r.get(),
                                     nullptr,
                                     nullptr,
                                     offs.get(),
                                     inds.get(),
                                     nullptr,
                                     nn2.get(),
                                     nullptr,
                                     nullptr,
                                     cuvsFilter{0, NO_FILTER}),
              CUVS_ERROR);
    std::vector<float> host_radii(nq, 1.f);
    tensor hr(host_radii.data(), {nq}, kF32, kDLCPU);
    EXPECT_EQ(cuvsIvfFlatRangeSearch(res,
                                     sp,
                                     idx.index,
                                     q.get(),
                                     hr.get(),
                                     nullptr,
                                     nullptr,
                                     offs.get(),
                                     inds.get(),
                                     nullptr,
                                     nn.get(),
                                     nullptr,
                                     nullptr,
                                     cuvsFilter{0, NO_FILTER}),
              CUVS_ERROR);  // host radii: a single radius only
    tensor q8(queries.data(), {nq, dim}, kI8);
    EXPECT_EQ(cuvsIvfFlatRangeSearch(res,
                                     sp,
                                     idx.index,
                                     q8.get(),
                                     r.get(),
                                     nullptr,
                                     nullptr,
                                     offs.get(),
                                     inds.get(),
                                     nullptr,
                                     nn.get(),
                                     nullptr,
                                     nullptr,
                                     cuvsFilter{0, NO_FILTER}),
              CUVS_ERROR);  // query dtype differs from the index
    // a BITSET filter without a tensor, or with fewer words than the index's rows need
    auto filtered_search = [&](cuvsFilter f) {
      return cuvsIvfFlatRangeSearch(res,
                                    sp,
                                    idx.index,
                                    q.get(),
                                    r.get(),
                                    nullptr,
                                    nullptr,
                                    offs.get(),
                                    inds.get(),
                                    nullptr,
                                    nn.get(),
                                    nullptr,
                                    nullptr,
                                    f);
    };
    EXPECT_EQ(filtered_search(cuvsFilter{0, BITSET}), CUVS_ERROR);
    tensor short_bitset(d_bits.data(), {int64_t(bits.size()) - 1}, kU32);
    EXPECT_EQ(filtered_search(cuvsFilter{reinterpret_cast<uintptr_t>(short_bitset.get()), BITSET}),
              CUVS_ERROR);
    cuvsRangeResult_t empty;
    ASSERT_EQ(cuvsRangeResultCreate(&empty), CUVS_SUCCESS);
    int64_t value = -1;
    EXPECT_EQ(cuvsRangeResultGetNnz(empty, &value), CUVS_SUCCESS);
    EXPECT_EQ(value, 0);
    DLManagedTensor view{};
    EXPECT_EQ(cuvsRangeResultGetIndices(empty, &view), CUVS_ERROR);  // not filled yet
    EXPECT_EQ(cuvsRangeResultDestroy(empty), CUVS_SUCCESS);
    EXPECT_EQ(cuvsIvfFlatRangeSearchParamsDestroy(sp), CUVS_SUCCESS);
  }
  EXPECT_EQ(cuvsResourcesDestroy(res), CUVS_SUCCESS);
}

/**
 * A capped answer `got` (max_k = k) against the uncapped answer `full` of the same search: a query
 * with at most k pairs gets its full row, one with more gets k of its pairs (sorted, with their
 * distances); the statuses say which, and the totals are the uncapped counts. Returns the number
 * of truncated queries.
 */
auto expect_capped(const rt::host_csr& got,
                   const rt::host_csr& full,
                   int64_t k,
                   const std::vector<uint8_t>* status,
                   const std::vector<int64_t>* totals) -> int64_t
{
  EXPECT_EQ(got.n_rows(), full.n_rows());
  int64_t truncated = 0;
  for (int64_t q = 0; q < full.n_rows() && q < got.n_rows(); q++) {
    const int64_t len  = got.offsets[q + 1] - got.offsets[q];
    const int64_t want = full.offsets[q + 1] - full.offsets[q];
    const auto f0      = full.indices.begin() + full.offsets[q];
    const auto f1      = full.indices.begin() + full.offsets[q + 1];
    EXPECT_EQ(len, std::min(want, k)) << "query " << q;
    for (int64_t i = got.offsets[q]; i < got.offsets[q + 1]; i++) {
      if (i > got.offsets[q]) { EXPECT_LT(got.indices[i - 1], got.indices[i]) << "query " << q; }
      const auto it = std::lower_bound(f0, f1, got.indices[i]);
      if (it == f1 || *it != got.indices[i]) {
        ADD_FAILURE() << "query " << q << ": " << got.indices[i] << " is not in the uncapped row";
        continue;
      }
      EXPECT_FLOAT_EQ(got.distances[i], full.distances[full.offsets[q] + (it - f0)]);
    }
    truncated += want > k;
    if (status != nullptr) {
      const auto st = (*status)[q];
      EXPECT_EQ(st, want > k ? CUVS_RANGE_TRUNCATED : CUVS_RANGE_COMPLETE) << "query " << q;
    }
    if (totals != nullptr) { EXPECT_EQ((*totals)[q], want) << "query " << q; }
  }
  return truncated;
}

/** Result cap in both C forms: min(count, k) pairs per row, the statuses and exact totals. */
TEST(IvfFlatRangeCMaxK, CappedRowsStatusesAndTotals)
{
  raft::resources rr;
  auto stream     = raft::resource::get_cuda_stream(rr);
  const int64_t n = 3000, dim = 12, nq = 26;
  auto data    = random_data(rr, n * dim, 5, 0.f, 1.f);
  auto queries = random_data(rr, nq * dim, 6, 0.f, 1.f);
  auto dist    = rt::brute_force_distances<float>(
    rr, data.data(), n, queries.data(), nq, dim, DistanceType::L2Expanded);
  // 10 pairs for the even queries, 60 for the odd ones (radii between the k-th and k+1-th)
  const auto r10 = rt::kth_radii(dist, n, nq, DistanceType::L2Expanded, 10);
  const auto r11 = rt::kth_radii(dist, n, nq, DistanceType::L2Expanded, 11);
  const auto r60 = rt::kth_radii(dist, n, nq, DistanceType::L2Expanded, 60);
  const auto r61 = rt::kth_radii(dist, n, nq, DistanceType::L2Expanded, 61);
  std::vector<float> radii(nq);
  for (int64_t qi = 0; qi < nq; qi++) {
    radii[qi] = qi % 2 == 0 ? 0.5f * (r10[qi] + r11[qi]) : 0.5f * (r60[qi] + r61[qi]);
  }
  rmm::device_uvector<float> d_radii(nq, stream);
  rmm::device_uvector<int64_t> d_totals(nq, stream);
  raft::update_device(d_radii.data(), radii.data(), nq, stream);
  raft::resource::sync_stream(rr);

  cuvsResources_t res;
  ASSERT_EQ(cuvsResourcesCreate(&res), CUVS_SUCCESS);
  {
    c_index idx(res, data.data(), n, dim, L2Expanded, 16);
    cuvsIvfFlatRangeSearchParams_t sp;
    ASSERT_EQ(cuvsIvfFlatRangeSearchParamsCreate(&sp), CUVS_SUCCESS);
    EXPECT_EQ(sp->max_k, 0);
    tensor q(queries.data(), {nq, dim}, kF32), r(d_radii.data(), {nq}, kF32);
    tensor totals(d_totals.data(), {nq}, kI64);
    auto host_totals = [&] {
      std::vector<int64_t> t(nq);
      raft::update_host(t.data(), d_totals.data(), nq, stream);
      raft::resource::sync_stream(rr);
      return t;
    };
    auto reset_totals = [&] {
      RAFT_CUDA_TRY(cudaMemsetAsync(d_totals.data(), 0xff, nq * sizeof(int64_t), stream.get()));
    };
    // the owning form, with its final statuses in `st` (when given)
    rmm::device_uvector<uint8_t> d_own_status(nq, stream);
    tensor own_status(d_own_status.data(), {nq}, kU8);
    auto owning = [&](int64_t max_k, std::vector<uint8_t>* st = nullptr) {
      sp->max_k = max_k;
      reset_totals();
      RAFT_CUDA_TRY(cudaMemsetAsync(d_own_status.data(), 0xff, nq, stream.get()));
      cuvsRangeResult_t result;
      EXPECT_EQ(cuvsRangeResultCreate(&result), CUVS_SUCCESS);
      EXPECT_EQ(cuvsIvfFlatRangeSearchAlloc(res,
                                            sp,
                                            idx.index,
                                            q.get(),
                                            r.get(),
                                            nullptr,
                                            nullptr,
                                            result,
                                            st == nullptr ? nullptr : own_status.get(),
                                            totals.get(),
                                            cuvsFilter{0, NO_FILTER}),
                CUVS_SUCCESS)
        << last_error();
      auto h = result_to_host(res, result);
      EXPECT_EQ(cuvsRangeResultDestroy(result), CUVS_SUCCESS);
      if (st != nullptr) {
        st->resize(nq);
        raft::update_host(st->data(), d_own_status.data(), nq, stream);
        raft::resource::sync_stream(rr);
      }
      return h;
    };
    // caller-owned with `capacity` slots (under a cap, n_queries * max_k always suffice)
    auto caller_owned = [&](int64_t max_k, int64_t capacity, std::vector<uint8_t>* st) {
      sp->max_k = max_k;
      reset_totals();
      rmm::device_uvector<int64_t> d_offsets(nq + 1, stream), d_indices(capacity, stream);
      rmm::device_uvector<int64_t> d_nn(1, stream);
      rmm::device_uvector<float> d_dist(capacity, stream);
      // the slots of unwritten rows (and absent distances) are copied back too: initialize them
      RAFT_CUDA_TRY(
        cudaMemsetAsync(d_indices.data(), 0xff, d_indices.size() * sizeof(int64_t), stream.get()));
      RAFT_CUDA_TRY(cudaMemsetAsync(d_dist.data(), 0, d_dist.size() * sizeof(float), stream.get()));
      rmm::device_uvector<uint8_t> d_status(nq, stream);
      RAFT_CUDA_TRY(cudaMemsetAsync(d_nn.data(), 0, sizeof(int64_t), stream.get()));
      tensor offs(d_offsets.data(), {nq + 1}, kI64), inds(d_indices.data(), {capacity}, kI64);
      tensor dists(d_dist.data(), {capacity}, kF32), nn(d_nn.data(), {1}, kI64);
      tensor status(d_status.data(), {nq}, kU8);
      EXPECT_EQ(cuvsIvfFlatRangeSearch(res,
                                       sp,
                                       idx.index,
                                       q.get(),
                                       r.get(),
                                       nullptr,
                                       nullptr,
                                       offs.get(),
                                       inds.get(),
                                       dists.get(),
                                       nn.get(),
                                       status.get(),
                                       totals.get(),
                                       cuvsFilter{0, NO_FILTER}),
                CUVS_SUCCESS)
        << last_error();
      auto h          = rt::to_host_csr(rr, d_offsets.data(), nq, d_indices.data(), d_dist.data());
      int64_t nn_host = -1;
      st->resize(nq);
      raft::update_host(st->data(), d_status.data(), nq, stream);
      raft::update_host(&nn_host, d_nn.data(), 1, stream);
      raft::resource::sync_stream(rr);
      EXPECT_EQ(nn_host, h.offsets.back());
      return h;
    };

    // the uncapped answer and its totals
    const auto full = owning(0);
    auto t          = host_totals();
    int64_t most    = 0;
    for (int64_t qi = 0; qi < nq; qi++) {
      EXPECT_EQ(t[qi], full.offsets[qi + 1] - full.offsets[qi]) << "query " << qi;
      most = std::max(most, t[qi]);
    }
    ASSERT_GT(most, 30);

    // k = 10: the even queries' rows of exactly 10 pairs are complete, in both forms
    int64_t exactly_10 = 0;
    for (int64_t qi = 0; qi < nq; qi++) {
      exactly_10 += full.offsets[qi + 1] - full.offsets[qi] == 10;
    }
    EXPECT_GT(exactly_10, nq / 4);
    for (int64_t k : {int64_t{30}, int64_t{10}, int64_t{1}}) {
      std::vector<uint8_t> st;
      auto got             = caller_owned(k, nq * k, &st);
      t                    = host_totals();
      const auto truncated = expect_capped(got, full, k, &st, &t);
      EXPECT_GT(truncated, 0) << "k " << k;
      if (k > 1) { EXPECT_LT(truncated, nq) << "k " << k; }
      std::vector<uint8_t> own_st;
      auto own = owning(k, &own_st);
      t        = host_totals();
      expect_capped(own, full, k, &own_st, &t);
    }
    // a cap no query reaches: the uncapped answer, complete
    {
      std::vector<uint8_t> st;
      auto got = caller_owned(most + 1, full.offsets.back(), &st);
      rt::expect_identical(got, full);
      for (int64_t qi = 0; qi < nq; qi++) {
        EXPECT_EQ(st[qi], CUVS_RANGE_COMPLETE) << "query " << qi;
      }
      std::vector<uint8_t> own_st;
      rt::expect_identical(owning(n, &own_st), full);
      t = host_totals();
      for (int64_t qi = 0; qi < nq; qi++) {
        EXPECT_EQ(t[qi], full.offsets[qi + 1] - full.offsets[qi]) << "query " << qi;
        EXPECT_EQ(own_st[qi], CUVS_RANGE_COMPLETE) << "query " << qi;
      }
    }

    // argument errors: a negative cap; totals of the wrong length, type or place
    sp->max_k = -1;
    cuvsRangeResult_t result;
    ASSERT_EQ(cuvsRangeResultCreate(&result), CUVS_SUCCESS);
    auto alloc = [&](DLManagedTensor* tot, DLManagedTensor* st = nullptr) {
      return cuvsIvfFlatRangeSearchAlloc(res,
                                         sp,
                                         idx.index,
                                         q.get(),
                                         r.get(),
                                         nullptr,
                                         nullptr,
                                         result,
                                         st,
                                         tot,
                                         cuvsFilter{0, NO_FILTER});
    };
    EXPECT_EQ(alloc(nullptr), CUVS_ERROR);
    sp->max_k = 10;
    tensor short_totals(d_totals.data(), {nq - 1}, kI64);
    EXPECT_EQ(alloc(short_totals.get()), CUVS_ERROR);
    tensor f32_totals(d_totals.data(), {nq}, kF32);
    EXPECT_EQ(alloc(f32_totals.get()), CUVS_ERROR);
    std::vector<int64_t> host_t(nq);
    tensor cpu_totals(host_t.data(), {nq}, kI64, kDLCPU);
    EXPECT_EQ(alloc(cpu_totals.get()), CUVS_ERROR);
    // statuses of the wrong length or type
    tensor short_status(d_own_status.data(), {nq - 1}, kU8);
    EXPECT_EQ(alloc(nullptr, short_status.get()), CUVS_ERROR);
    tensor i64_status(d_totals.data(), {nq}, kI64);
    EXPECT_EQ(alloc(nullptr, i64_status.get()), CUVS_ERROR);
    EXPECT_EQ(alloc(totals.get(), own_status.get()), CUVS_SUCCESS) << last_error();
    EXPECT_EQ(cuvsRangeResultDestroy(result), CUVS_SUCCESS);
    EXPECT_EQ(cuvsIvfFlatRangeSearchParamsDestroy(sp), CUVS_SUCCESS);
  }
  EXPECT_EQ(cuvsResourcesDestroy(res), CUVS_SUCCESS);
}

/** Pairs of every row of `h` ordered from the best (smaller distance, then smaller index). */
auto best_first(const rt::host_csr& h, bool similarity) -> rt::host_csr
{
  rt::host_csr out = h;
  for (int64_t q = 0; q < h.n_rows(); q++) {
    std::vector<std::pair<float, int64_t>> row;
    for (int64_t i = h.offsets[q]; i < h.offsets[q + 1]; i++) {
      row.emplace_back(h.distances[i], h.indices[i]);
    }
    std::sort(row.begin(), row.end(), [&](const auto& a, const auto& b) {
      if (a.first != b.first) { return similarity ? a.first > b.first : a.first < b.first; }
      return a.second < b.second;
    });
    for (int64_t i = 0; i < int64_t(row.size()); i++) {
      out.distances[h.offsets[q] + i] = row[i].first;
      out.indices[h.offsets[q] + i]   = row[i].second;
    }
  }
  return out;
}

/** The first min(k, count) pairs of every row of `h` (k = 0: all of them). */
auto prefix(const rt::host_csr& h, int64_t k) -> rt::host_csr
{
  rt::host_csr out;
  out.offsets.push_back(0);
  for (int64_t q = 0; q < h.n_rows(); q++) {
    const int64_t len = h.offsets[q + 1] - h.offsets[q];
    const int64_t m   = k == 0 ? len : std::min(len, k);
    out.indices.insert(
      out.indices.end(), h.indices.begin() + h.offsets[q], h.indices.begin() + h.offsets[q] + m);
    out.distances.insert(out.distances.end(),
                         h.distances.begin() + h.offsets[q],
                         h.distances.begin() + h.offsets[q] + m);
    out.offsets.push_back(out.offsets.back() + m);
  }
  return out;
}

/**
 * select = CUVS_RANGE_SELECT_BEST: rows are the best min(k, count) pairs of the uncapped answer
 * (every probed list: the brute-force answer within the radius), sorted from the best, ties
 * (duplicated rows) broken by the smaller index, in both forms; k = 1, a cut inside a tie, k above
 * every count and no cap. L2 and inner product.
 */
TEST(IvfFlatRangeCSelect, BestRowsAreTheTopK)
{
  raft::resources rr;
  auto stream      = raft::resource::get_cuda_stream(rr);
  const int64_t n0 = 3000, n_dup = 600, dim = 12, nq = 26;
  const int64_t n = n0 + n_dup;
  auto data       = random_data(rr, n * dim, 9, 0.f, 1.f);
  auto queries    = random_data(rr, nq * dim, 10, 0.f, 1.f);
  // rows n0.. copy rows 0..n_dup: ties of equal distances
  raft::copy(data.data() + n0 * dim, data.data(), n_dup * dim, stream);
  for (auto metric : {L2Expanded, InnerProduct}) {
    const auto m   = metric == L2Expanded ? DistanceType::L2Expanded : DistanceType::InnerProduct;
    const bool sim = metric == InnerProduct;
    auto dist = rt::brute_force_distances<float>(rr, data.data(), n, queries.data(), nq, dim, m);
    const auto r60 = rt::kth_radii(dist, n, nq, m, 60);
    const auto r61 = rt::kth_radii(dist, n, nq, m, 61);
    std::vector<float> radii(nq);
    for (int64_t qi = 0; qi < nq; qi++) {
      radii[qi] = 0.5f * (r60[qi] + r61[qi]);
    }
    rmm::device_uvector<float> d_radii(nq, stream);
    rmm::device_uvector<int64_t> d_totals(nq, stream);
    raft::update_device(d_radii.data(), radii.data(), nq, stream);
    raft::resource::sync_stream(rr);

    cuvsResources_t res;
    ASSERT_EQ(cuvsResourcesCreate(&res), CUVS_SUCCESS);
    {
      SCOPED_TRACE(testing::Message() << "metric " << int(metric));
      c_index idx(res, data.data(), n, dim, metric, 16);
      cuvsIvfFlatRangeSearchParams_t sp;
      ASSERT_EQ(cuvsIvfFlatRangeSearchParamsCreate(&sp), CUVS_SUCCESS);
      EXPECT_EQ(sp->select, CUVS_RANGE_SELECT_ANY);
      tensor q(queries.data(), {nq, dim}, kF32), r(d_radii.data(), {nq}, kF32);
      tensor totals(d_totals.data(), {nq}, kI64);
      rmm::device_uvector<uint8_t> d_status(nq, stream);
      tensor status(d_status.data(), {nq}, kU8);
      auto owning = [&](cuvsRangeSelect select, int64_t max_k, std::vector<uint8_t>* st) {
        sp->select = select;
        sp->max_k  = max_k;
        cuvsRangeResult_t result;
        EXPECT_EQ(cuvsRangeResultCreate(&result), CUVS_SUCCESS);
        EXPECT_EQ(cuvsIvfFlatRangeSearchAlloc(res,
                                              sp,
                                              idx.index,
                                              q.get(),
                                              r.get(),
                                              nullptr,
                                              nullptr,
                                              result,
                                              status.get(),
                                              totals.get(),
                                              cuvsFilter{0, NO_FILTER}),
                  CUVS_SUCCESS)
          << last_error();
        auto h = result_to_host(res, result);
        EXPECT_EQ(cuvsRangeResultDestroy(result), CUVS_SUCCESS);
        st->resize(nq);
        raft::update_host(st->data(), d_status.data(), nq, stream);
        raft::resource::sync_stream(rr);
        return h;
      };
      auto caller_owned =
        [&](int64_t max_k, int64_t capacity, bool with_distances, cuvsError_t* err) {
          sp->select = CUVS_RANGE_SELECT_BEST;
          sp->max_k  = max_k;
          rmm::device_uvector<int64_t> d_offsets(nq + 1, stream), d_indices(capacity, stream);
          rmm::device_uvector<int64_t> d_nn(1, stream);
          rmm::device_uvector<float> d_dist(capacity, stream);
          // the slots of unwritten rows (and absent distances) are copied back too: initialize them
          RAFT_CUDA_TRY(cudaMemsetAsync(
            d_indices.data(), 0xff, d_indices.size() * sizeof(int64_t), stream.get()));
          RAFT_CUDA_TRY(
            cudaMemsetAsync(d_dist.data(), 0, d_dist.size() * sizeof(float), stream.get()));
          RAFT_CUDA_TRY(cudaMemsetAsync(d_nn.data(), 0, sizeof(int64_t), stream.get()));
          tensor offs(d_offsets.data(), {nq + 1}, kI64), inds(d_indices.data(), {capacity}, kI64);
          tensor dists(d_dist.data(), {capacity}, kF32), nn(d_nn.data(), {1}, kI64);
          *err = cuvsIvfFlatRangeSearch(res,
                                        sp,
                                        idx.index,
                                        q.get(),
                                        r.get(),
                                        nullptr,
                                        nullptr,
                                        offs.get(),
                                        inds.get(),
                                        with_distances ? dists.get() : nullptr,
                                        nn.get(),
                                        nullptr,
                                        nullptr,
                                        cuvsFilter{0, NO_FILTER});
          if (*err != CUVS_SUCCESS) { return rt::host_csr{}; }
          return rt::to_host_csr(rr, d_offsets.data(), nq, d_indices.data(), d_dist.data());
        };

      std::vector<uint8_t> st;
      const auto full = owning(CUVS_RANGE_SELECT_ANY, 0, &st);
      const auto best = best_first(full, sim);
      int64_t most    = 0;
      for (int64_t qi = 0; qi < nq; qi++) {
        most = std::max(most, full.offsets[qi + 1] - full.offsets[qi]);
      }
      ASSERT_GT(most, 30);
      // a cut inside a tie: the first query whose sorted row has equal distances at i, i + 1
      int64_t k_tie = 0;
      for (int64_t qi = 0; qi < nq && k_tie == 0; qi++) {
        for (int64_t i = best.offsets[qi];
             i + 1 < best.offsets[qi + 1] && i - best.offsets[qi] < 50;
             i++) {
          if (best.distances[i] == best.distances[i + 1]) {
            k_tie = i - best.offsets[qi] + 1;
            break;
          }
        }
      }
      ASSERT_GT(k_tie, 0) << "no tie among the duplicated rows";
      for (int64_t k : {int64_t{1}, int64_t{30}, k_tie, most + 1, int64_t{0}}) {
        SCOPED_TRACE(testing::Message() << "k " << k);
        auto got = owning(CUVS_RANGE_SELECT_BEST, k, &st);
        rt::expect_identical(got, prefix(best, k));
        std::vector<int64_t> t(nq);
        raft::update_host(t.data(), d_totals.data(), nq, stream);
        raft::resource::sync_stream(rr);
        for (int64_t qi = 0; qi < nq; qi++) {
          const int64_t want = full.offsets[qi + 1] - full.offsets[qi];
          EXPECT_EQ(t[qi], want) << "query " << qi;
          EXPECT_EQ(st[qi], k > 0 && want > k ? CUVS_RANGE_TRUNCATED : CUVS_RANGE_COMPLETE)
            << "query " << qi;
        }
        if (k > 0) {
          cuvsError_t err;
          auto co = caller_owned(k, nq * k, true, &err);
          ASSERT_EQ(err, CUVS_SUCCESS) << last_error();
          rt::expect_identical(co, prefix(best, k));
        }
      }
      // without the distances output, the same rows; an unknown select is rejected
      cuvsError_t err;
      auto no_dist = caller_owned(10, nq * 10, false, &err);
      ASSERT_EQ(err, CUVS_SUCCESS) << last_error();
      const auto want = prefix(best, 10);
      EXPECT_EQ(no_dist.offsets, want.offsets);
      EXPECT_EQ(no_dist.indices, want.indices);
      sp->select = static_cast<cuvsRangeSelect>(7);
      sp->max_k  = 0;
      cuvsRangeResult_t result;
      ASSERT_EQ(cuvsRangeResultCreate(&result), CUVS_SUCCESS);
      EXPECT_EQ(cuvsIvfFlatRangeSearchAlloc(res,
                                            sp,
                                            idx.index,
                                            q.get(),
                                            r.get(),
                                            nullptr,
                                            nullptr,
                                            result,
                                            nullptr,
                                            nullptr,
                                            cuvsFilter{0, NO_FILTER}),
                CUVS_ERROR);
      EXPECT_EQ(cuvsRangeResultDestroy(result), CUVS_SUCCESS);
      EXPECT_EQ(cuvsIvfFlatRangeSearchParamsDestroy(sp), CUVS_SUCCESS);
    }
    EXPECT_EQ(cuvsResourcesDestroy(res), CUVS_SUCCESS);
  }
}

}  // namespace
