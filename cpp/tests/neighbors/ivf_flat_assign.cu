/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../test_utils.cuh"

#include "../../src/neighbors/ivf_flat/detail/ivf_flat_assign.hpp"
#include "../../src/neighbors/ivf_flat/detail/ivf_flat_assign_dataset.cuh"
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/ivf_flat.hpp>

#include <cuda_fp16.h>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/linalg/map.cuh>
#include <raft/random/rng.cuh>
#include <raft/util/cudart_utils.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <thread>
#include <type_traits>
#include <vector>

namespace cuvs::neighbors::ivf_flat::detail {

using cuvs::distance::DistanceType;
using flat_index = cuvs::neighbors::ivf_flat::index<float, int64_t>;

// The index the assignment searches: a regular ivf_flat index over the centroids (source ids are
// the row numbers), with all the centroids used to form the lists.
inline auto build_flat(raft::resources const& res,
                       raft::device_matrix_view<const float, int64_t, raft::row_major> cents,
                       DistanceType metric,
                       uint32_t n_lists) -> flat_index
{
  cuvs::neighbors::ivf_flat::index_params ip;
  ip.metric                   = metric;
  ip.n_lists                  = n_lists != 0 ? n_lists
                                             : static_cast<uint32_t>(std::max<int64_t>(
                                1, std::llround(std::sqrt(double(cents.extent(0))))));
  ip.kmeans_n_iters           = 10;
  ip.kmeans_trainset_fraction = 1.0;
  ip.add_data_on_build        = true;
  return cuvs::neighbors::ivf_flat::build(res, ip, cents);
}

struct inputs {
  int64_t n_centroids;
  int64_t n_queries;
  int64_t dim;
  uint32_t n_lists;  // 0: default
  DistanceType metric;
};

inline auto operator<<(std::ostream& os, const inputs& p) -> std::ostream&
{
  return os << "{K=" << p.n_centroids << " nq=" << p.n_queries << " dim=" << p.dim
            << " n_lists=" << p.n_lists << " metric=" << static_cast<int>(p.metric) << "}";
}

// The assignment multiplies in TF32 (10-bit mantissa), so two centroids whose scores differ by less
// than the TF32 rounding error of the dot product may be swapped. Scores are compared with this
// tolerance instead of requiring identical labels.
constexpr double kTf32Tol = 1.0 / 512;

template <typename T>
struct quantize_op {
  __device__ auto operator()(float x) const -> T
  {
    const float v = x * 32.0f + (std::is_signed_v<T> ? 0.0f : 128.0f);
    return static_cast<T>(fminf(fmaxf(v, static_cast<float>(std::numeric_limits<T>::min())),
                                static_cast<float>(std::numeric_limits<T>::max())));
  }
};

class IvfAssignTest : public ::testing::TestWithParam<inputs> {
 protected:
  void SetUp() override
  {
    const inputs p = GetParam();
    stream_        = raft::resource::get_cuda_stream(res_).get();
    auto cents     = raft::make_device_matrix<float, int64_t>(res_, p.n_centroids, p.dim);
    auto queries   = raft::make_device_matrix<float, int64_t>(res_, p.n_queries, p.dim);
    raft::random::RngState rng(1234ULL);
    raft::random::normal(res_, rng, cents.data_handle(), p.n_centroids * p.dim, 0.f, 1.f);
    raft::random::normal(res_, rng, queries.data_handle(), p.n_queries * p.dim, 0.f, 1.f);
    h_cents_.resize(p.n_centroids * p.dim);
    h_queries_.resize(p.n_queries * p.dim);
    raft::update_host(h_cents_.data(), cents.data_handle(), h_cents_.size(), stream_);
    raft::update_host(h_queries_.data(), queries.data_handle(), h_queries_.size(), stream_);
    raft::resource::sync_stream(res_);

    // The rows of the centroid matrix are used as is (not normalized) for every metric: the index
    // normalizes what it needs.
    for (int64_t c = 0; c < p.n_centroids; c++) {
      double ny      = 0;
      const float* y = h_cents_.data() + c * p.dim;
      for (int64_t i = 0; i < p.dim; i++)
        ny += double(y[i]) * y[i];
      cmax_ = std::max(cmax_, std::sqrt(ny));
    }
    d_cents_   = std::move(cents);
    d_queries_ = std::move(queries);
    idx_       = std::make_unique<flat_index>(
      build_flat(res_, raft::make_const_mdspan(d_cents_->view()), p.metric, p.n_lists));
  }

  auto run(uint32_t n_probes, assign_algo algo) -> std::vector<uint32_t>
  {
    const inputs p = GetParam();
    auto labels    = raft::make_device_vector<uint32_t, int64_t>(res_, p.n_queries);
    assign_params sp;
    sp.n_probes = n_probes;
    sp.algo     = algo;
    assign(res_, sp, *idx_, raft::make_const_mdspan(d_queries_->view()), labels.view());
    std::vector<uint32_t> out(p.n_queries);
    raft::update_host(out.data(), labels.data_handle(), out.size(), stream_);
    raft::resource::sync_stream(res_);
    return out;
  }

  // Score of centroid c for query q in the metric's "larger is nearer" form, in double precision.
  auto score(int64_t q, int64_t c) const -> double
  {
    const inputs p = GetParam();
    const float* x = h_queries_.data() + q * p.dim;
    const float* y = h_cents_.data() + c * p.dim;
    double dot = 0, ny = 0;
    for (int64_t i = 0; i < p.dim; i++) {
      dot += double(x[i]) * y[i];
      ny += double(y[i]) * y[i];
    }
    switch (p.metric) {
      case DistanceType::CosineExpanded: return dot / std::sqrt(ny);
      case DistanceType::InnerProduct: return dot;
      default: return dot - 0.5 * ny;  // L2: argmin |x-y|^2 = argmax x.y - |y|^2/2
    }
  }

  // Tolerance for comparing two scores of query q.
  auto tol(int64_t q) const -> double
  {
    const inputs p = GetParam();
    double nx      = 0;
    const float* x = h_queries_.data() + q * p.dim;
    for (int64_t i = 0; i < p.dim; i++)
      nx += double(x[i]) * x[i];
    nx = std::sqrt(nx);
    // |error of the TF32 dot product| <= 2^-9 |x||y|; the cosine score divides |y| out
    return kTf32Tol * nx * (p.metric == DistanceType::CosineExpanded ? 1.0 : cmax_) + 1e-6;
  }

  // The best score over all centroids.
  auto best_score(int64_t q) const -> double
  {
    double best = -INFINITY;
    for (int64_t c = 0; c < GetParam().n_centroids; c++)
      best = std::max(best, score(q, c));
    return best;
  }

  auto fused_supported() const -> bool
  {
    // The library's own check: compute capability, shared memory and a usable sm_80+ kernel image.
    return fused_available(static_cast<int>(GetParam().dim));
  }

  template <typename T, typename QuantizeOp>
  void check_assign_dataset_mapped(QuantizeOp quantize)
  {
    const inputs p  = GetParam();
    auto q_small    = raft::make_device_matrix<T, int64_t>(res_, p.n_queries, p.dim);
    auto q_round    = raft::make_device_matrix<float, int64_t>(res_, p.n_queries, p.dim);
    const int64_t n = p.n_queries * p.dim;
    raft::linalg::map(
      res_,
      raft::make_device_vector_view<const float, int64_t>(d_queries_->data_handle(), n),
      raft::make_device_vector_view<T, int64_t>(q_small.data_handle(), n),
      quantize);
    raft::linalg::map(res_,
                      raft::make_device_vector_view<const T, int64_t>(q_small.data_handle(), n),
                      raft::make_device_vector_view<float, int64_t>(q_round.data_handle(), n),
                      raft::cast_op<float>());
    assign_params sp;
    auto expected = raft::make_device_vector<uint32_t, int64_t>(res_, p.n_queries);
    assign(res_, sp, *idx_, raft::make_const_mdspan(q_round.view()), expected.view());
    auto labels = raft::make_device_vector<uint32_t, int64_t>(res_, p.n_queries);
    assign_dataset(res_,
                   *idx_,
                   sp,
                   q_small.data_handle(),
                   p.n_queries,
                   p.dim,
                   labels.data_handle(),
                   raft::cast_op<float>());
    std::vector<uint32_t> a(p.n_queries), b(p.n_queries);
    raft::update_host(a.data(), expected.data_handle(), a.size(), stream_);
    raft::update_host(b.data(), labels.data_handle(), b.size(), stream_);
    raft::resource::sync_stream(res_);
    EXPECT_EQ(a, b);
  }

  raft::device_resources res_;
  cudaStream_t stream_ = nullptr;
  std::vector<float> h_cents_, h_queries_;
  double cmax_ = 0;  // largest centroid norm
  std::optional<raft::device_matrix<float, int64_t>> d_cents_, d_queries_;
  std::unique_ptr<flat_index> idx_;
};

// Probing every list is exhaustive: every label must be a (TF32-tolerance) best centroid.
TEST_P(IvfAssignTest, ExhaustiveIsNearest)
{
  const inputs p                 = GetParam();
  std::vector<assign_algo> algos = {assign_algo::AUTO, assign_algo::GEMM_LOOP};
  if (fused_supported()) algos.push_back(assign_algo::FUSED);
  for (auto algo : algos) {
    auto labels = run(idx_->n_lists(), algo);
    for (int64_t q = 0; q < p.n_queries; q++) {
      ASSERT_LT(labels[q], p.n_centroids) << "query " << q;
      EXPECT_GE(score(q, labels[q]), best_score(q) - tol(q))
        << "algo " << static_cast<int>(algo) << " query " << q;
    }
  }
}

// The fused kernel and the GEMM loop compute the same TF32 scores.
TEST_P(IvfAssignTest, FusedMatchesLoop)
{
  if (!fused_supported()) GTEST_SKIP() << "fused kernel not supported on this device";
  const inputs p = GetParam();
  for (uint32_t probes : {1u, 3u, 0u, idx_->n_lists()}) {
    auto a = run(probes, assign_algo::FUSED);
    auto b = run(probes, assign_algo::GEMM_LOOP);
    for (int64_t q = 0; q < p.n_queries; q++) {
      // Both labels must be valid before they index the host centroids in score().
      ASSERT_LT(a[q], static_cast<uint32_t>(p.n_centroids)) << "fused, query " << q;
      ASSERT_LT(b[q], static_cast<uint32_t>(p.n_centroids)) << "loop, query " << q;
      if (a[q] != b[q]) {
        // only a near-tie may differ
        EXPECT_NEAR(score(q, a[q]), score(q, b[q]), tol(q))
          << "n_probes " << probes << " query " << q;
      }
    }
  }
}

// The probed lists are nested, so more probes never give a worse centroid.
TEST_P(IvfAssignTest, MoreProbesNeverWorse)
{
  const inputs p = GetParam();
  auto one       = run(1, assign_algo::AUTO);
  auto few       = run(std::min<uint32_t>(3, idx_->n_lists()), assign_algo::AUTO);
  auto all       = run(idx_->n_lists(), assign_algo::AUTO);
  for (int64_t q = 0; q < p.n_queries; q++) {
    // Valid labels before they index the host centroids in score().
    ASSERT_LT(one[q], static_cast<uint32_t>(p.n_centroids)) << "one, query " << q;
    ASSERT_LT(few[q], static_cast<uint32_t>(p.n_centroids)) << "few, query " << q;
    ASSERT_LT(all[q], static_cast<uint32_t>(p.n_centroids)) << "all, query " << q;
    const double t = tol(q);
    EXPECT_GE(score(q, few[q]), score(q, one[q]) - t) << "query " << q;
    EXPECT_GE(score(q, all[q]), score(q, few[q]) - t) << "query " << q;
  }
}

// n_probes = 0 selects 16, at most n_lists.
TEST_P(IvfAssignTest, DefaultProbes)
{
  const uint32_t m        = idx_->n_lists();
  const uint32_t expected = std::min<uint32_t>(m, 16);
  EXPECT_EQ(run(0, assign_algo::GEMM_LOOP), run(expected, assign_algo::GEMM_LOOP));
}

// More probes than lists is clamped, i.e. exhaustive.
TEST_P(IvfAssignTest, ProbesAboveListsAreClamped)
{
  EXPECT_EQ(run(idx_->n_lists() + 100, assign_algo::GEMM_LOOP),
            run(idx_->n_lists(), assign_algo::GEMM_LOOP));
}

// Requiring the fused kernel on an input it cannot handle is an error, not a silent fallback.
TEST_P(IvfAssignTest, FusedRequiredFailsWhenUnsupported)
{
  if (fused_supported()) GTEST_SKIP() << "fused kernel is supported here";
  EXPECT_THROW(run(0, assign_algo::FUSED), raft::exception);
  EXPECT_NO_THROW(run(0, assign_algo::AUTO));  // the fallback still works
}

// Both the fused kernel (cp.async) and the gather of the GEMM loop load query rows 16 bytes at a
// time, so queries that are not 16-byte aligned are rejected for every algorithm.
TEST_P(IvfAssignTest, MisalignedQueriesAreRejected)
{
  const inputs p = GetParam();
  auto buffer    = raft::make_device_vector<float, int64_t>(res_, p.n_queries * p.dim + 4);
  raft::copy(buffer.data_handle() + 1, d_queries_->data_handle(), p.n_queries * p.dim, stream_);
  auto queries = raft::make_device_matrix_view<const float, int64_t, raft::row_major>(
    buffer.data_handle() + 1, p.n_queries, p.dim);
  auto labels = raft::make_device_vector<uint32_t, int64_t>(res_, p.n_queries);
  for (auto algo : {assign_algo::AUTO, assign_algo::FUSED, assign_algo::GEMM_LOOP}) {
    assign_params sp;
    sp.algo = algo;
    EXPECT_THROW(assign(res_, sp, *idx_, queries, labels.view()), raft::exception);
  }
}

// assign_dataset on float data runs the same assignment as `assign`.
TEST_P(IvfAssignTest, AssignDatasetMatchesAssign)
{
  const inputs p = GetParam();
  assign_params sp;
  sp.n_probes   = 0;
  auto expected = run(0, assign_algo::AUTO);
  auto labels   = raft::make_device_vector<uint32_t, int64_t>(res_, p.n_queries);
  assign_dataset(res_,
                 *idx_,
                 sp,
                 d_queries_->data_handle(),
                 p.n_queries,
                 p.dim,
                 labels.data_handle(),
                 raft::identity_op());
  std::vector<uint32_t> out(p.n_queries);
  raft::update_host(out.data(), labels.data_handle(), out.size(), stream_);
  raft::resource::sync_stream(res_);
  EXPECT_EQ(out, expected);
}

// Non-float data is mapped to float before the assignment: the labels equal those of `assign` on
// the half-rounded queries.
TEST_P(IvfAssignTest, AssignDatasetHalfData)
{
  check_assign_dataset_mapped<half>(raft::cast_op<half>());
}

// The same for 8-bit integer data (the unsigned values are centered on 128).
TEST_P(IvfAssignTest, AssignDatasetInt8Data)
{
  check_assign_dataset_mapped<int8_t>(quantize_op<int8_t>());
}

TEST_P(IvfAssignTest, AssignDatasetUint8Data)
{
  check_assign_dataset_mapped<uint8_t>(quantize_op<uint8_t>());
}

// A float view that starts mid-allocation is not 16-byte aligned. It goes through staging and gives
// the labels of the aligned queries.
TEST_P(IvfAssignTest, AssignDatasetUnalignedFloatData)
{
  const inputs p  = GetParam();
  const int64_t n = p.n_queries * p.dim;
  auto shifted    = raft::make_device_vector<float, int64_t>(res_, n + 1);
  raft::copy(shifted.data_handle() + 1, d_queries_->data_handle(), n, stream_);
  assign_params sp;
  auto expected = raft::make_device_vector<uint32_t, int64_t>(res_, p.n_queries);
  assign(res_, sp, *idx_, raft::make_const_mdspan(d_queries_->view()), expected.view());
  auto labels = raft::make_device_vector<uint32_t, int64_t>(res_, p.n_queries);
  assign_dataset(res_,
                 *idx_,
                 sp,
                 shifted.data_handle() + 1,
                 p.n_queries,
                 p.dim,
                 labels.data_handle(),
                 raft::identity_op());
  std::vector<uint32_t> a(p.n_queries), b(p.n_queries);
  raft::update_host(a.data(), expected.data_handle(), a.size(), stream_);
  raft::update_host(b.data(), labels.data_handle(), b.size(), stream_);
  raft::resource::sync_stream(res_);
  EXPECT_EQ(a, b);
}

// A dataset whose dim differs from the index's is rejected.
TEST_P(IvfAssignTest, AssignDatasetDimMismatchThrows)
{
  const inputs p = GetParam();
  auto q         = raft::make_device_matrix<float, int64_t>(res_, 4, p.dim + 4);
  auto labels    = raft::make_device_vector<uint32_t, int64_t>(res_, 4);
  assign_params sp;
  EXPECT_THROW(assign_dataset(res_,
                              *idx_,
                              sp,
                              q.data_handle(),
                              int64_t{4},
                              int64_t{p.dim + 4},
                              labels.data_handle(),
                              raft::identity_op()),
               raft::exception);
}

const std::vector<inputs> kInputs = {
  // dim % 32 == 0: the k-loop has no tail
  {2000, 300, 64, 0, DistanceType::CosineExpanded},
  {2000, 300, 64, 0, DistanceType::L2Expanded},
  {2000, 300, 64, 0, DistanceType::InnerProduct},
  {4096, 500, 128, 64, DistanceType::CosineExpanded},
  {1000, 257, 96, 7, DistanceType::L2Expanded},      // n_lists not a divisor, odd batch
  {3000, 200, 32, 3, DistanceType::CosineExpanded},  // few, large lists
  {500, 3, 64, 0, DistanceType::L2Expanded},         // tiny batch
  {500, 1, 64, 0, DistanceType::CosineExpanded},     // batch of one
  {64, 100, 64, 64, DistanceType::L2Expanded},       // one centroid per list
  {300, 100, 64, 1, DistanceType::CosineExpanded},   // a single list
  // dim % 32 != 0: the last k-step of the fused kernel is zero-filled
  {2000, 300, 100, 0, DistanceType::CosineExpanded},
  {1500, 200, 36, 0, DistanceType::L2Expanded},
  {900, 150, 68, 0, DistanceType::L2Expanded},
  {900, 150, 124, 5, DistanceType::CosineExpanded},
  {600, 100, 20, 0, DistanceType::InnerProduct},  // dim < 32: a single partial k-step
  {600, 100, 4, 0, DistanceType::L2Expanded},
};

INSTANTIATE_TEST_CASE_P(IvfAssign, IvfAssignTest, ::testing::ValuesIn(kInputs));

// Duplicate centroids can leave lists of the ivf_flat index empty. Empty lists must be ignored, or
// a query whose only probe is an empty list would get no candidate (and label 0).
TEST(IvfAssignEmptyLists, DuplicateCentroidsDropEmptyLists)
{
  raft::device_resources res;
  auto stream           = raft::resource::get_cuda_stream(res).get();
  constexpr int64_t K   = 64;
  constexpr int64_t dim = 8;
  constexpr int64_t n_q = 16;
  std::vector<float> h_cents(K * dim, 0.f), h_queries(n_q * dim, 0.f);
  for (int64_t c = 0; c < K; c++)  // rows 0..31 are copies of A = e0, rows 32..63 of B = e1
    h_cents[c * dim + (c < K / 2 ? 0 : 1)] = 1.f;
  for (int64_t q = 0; q < n_q; q++)  // even queries are nearest to A, odd ones to B
    h_queries[q * dim + (q % 2 == 0 ? 0 : 1)] = 1.f;
  auto cents   = raft::make_device_matrix<float, int64_t>(res, K, dim);
  auto queries = raft::make_device_matrix<float, int64_t>(res, n_q, dim);
  raft::update_device(cents.data_handle(), h_cents.data(), h_cents.size(), stream);
  raft::update_device(queries.data_handle(), h_queries.data(), h_queries.size(), stream);

  for (auto metric :
       {DistanceType::L2Expanded, DistanceType::InnerProduct, DistanceType::CosineExpanded}) {
    auto idx = build_flat(res, raft::make_const_mdspan(cents.view()), metric, 8);

    auto labels = raft::make_device_vector<uint32_t, int64_t>(res, n_q);
    assign_params sp;
    sp.n_probes = 1;
    assign(res, sp, idx, raft::make_const_mdspan(queries.view()), labels.view());
    std::vector<uint32_t> out(n_q);
    raft::update_host(out.data(), labels.data_handle(), n_q, stream);
    raft::resource::sync_stream(res);
    for (int64_t q = 0; q < n_q; q++) {
      ASSERT_LT(out[q], static_cast<uint32_t>(K));
      // the label must be a copy of the query's own direction
      EXPECT_EQ(h_cents[out[q] * dim + (q % 2 == 0 ? 0 : 1)], 1.f)
        << "query " << q << " metric " << int(metric);
    }
  }
}

// Cosine normalizes the centroids; squaring a huge (or tiny) value must not overflow (or underflow)
// to a zero norm, which would store the centroid as a zero vector.
TEST(IvfAssignCosine, ExtremeCentroidNorms)
{
  raft::device_resources res;
  auto stream = raft::resource::get_cuda_stream(res).get();
  // Rows: a unit centroid along e1, a huge one along e0, a tiny one along e2 and a subnormal one
  // along e3 (1e-39 is finite but its reciprocal overflows).
  const std::vector<float> h_cents = {
    0.f, 1.f, 0.f, 0.f, 1e20f, 0.f, 0.f, 0.f, 0.f, 0.f, 1e-30f, 0.f, 0.f, 0.f, 0.f, 1e-39f};
  struct probe {
    std::vector<float> q;
    uint32_t expect;
  };
  // The query points mostly along e0, so the huge centroid is the nearest by cosine; likewise for
  // the other two.
  const std::vector<probe> probes = {{{1.f, 0.5f, 0.f, 0.f}, 1u},
                                     {{0.1f, 1.f, 0.f, 0.f}, 0u},
                                     {{0.f, 0.f, 1.f, 0.f}, 2u},
                                     {{0.f, 0.f, 0.f, 1.f}, 3u}};
  auto cents                      = raft::make_device_matrix<float, int64_t>(res, 4, 4);
  raft::update_device(cents.data_handle(), h_cents.data(), h_cents.size(), stream);
  auto idx =
    build_flat(res, raft::make_const_mdspan(cents.view()), DistanceType::CosineExpanded, 1);
  for (const auto& pr : probes) {
    auto queries = raft::make_device_matrix<float, int64_t>(res, 1, 4);
    raft::update_device(queries.data_handle(), pr.q.data(), 4, stream);
    auto labels = raft::make_device_vector<uint32_t, int64_t>(res, 1);
    assign_params sp;
    sp.n_probes = 1;
    assign(res, sp, idx, raft::make_const_mdspan(queries.view()), labels.view());
    uint32_t out = 99;
    raft::update_host(&out, labels.data_handle(), 1, stream);
    raft::resource::sync_stream(res);
    EXPECT_EQ(out, pr.expect);
  }
}

// The L2 score is x.c - |c|^2/2. The dot product uses the TF32-rounded centroid, so the norm must
// come from the same rounded centroid: a query that equals a centroid must pick it, not a nearby
// centroid whose rounding error happens to raise its score.
TEST(IvfAssignL2, ExactMatchBeatsNearbyCentroid)
{
  raft::device_resources res;
  auto stream                      = raft::resource::get_cuda_stream(res).get();
  const std::vector<float> h_cents = {1.f, 0.f, 0.f, 0.f, 1.0005f, 0.02f, 0.f, 0.f};
  const std::vector<float> h_query = {1.f, 0.f, 0.f, 0.f};
  auto cents                       = raft::make_device_matrix<float, int64_t>(res, 2, 4);
  auto queries                     = raft::make_device_matrix<float, int64_t>(res, 1, 4);
  raft::update_device(cents.data_handle(), h_cents.data(), h_cents.size(), stream);
  raft::update_device(queries.data_handle(), h_query.data(), h_query.size(), stream);
  auto idx = build_flat(res, raft::make_const_mdspan(cents.view()), DistanceType::L2Expanded, 1);
  for (auto algo : {assign_algo::GEMM_LOOP, assign_algo::AUTO}) {
    auto labels = raft::make_device_vector<uint32_t, int64_t>(res, 1);
    assign_params sp;
    sp.n_probes = 1;
    sp.algo     = algo;
    assign(res, sp, idx, raft::make_const_mdspan(queries.view()), labels.view());
    uint32_t out = 99;
    raft::update_host(&out, labels.data_handle(), 1, stream);
    raft::resource::sync_stream(res);
    EXPECT_EQ(out, 0u) << "algo " << static_cast<int>(algo);
  }
}

// The largest list count whose scores (4 bytes per list) plus the kernel's static shared memory fit
// the device's per-block opt-in limit. The margin covers the static part.
static int64_t max_lists_for_smem_optin()
{
  int dev = 0, smem_optin = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&dev));
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  return (static_cast<int64_t>(smem_optin) - 4096) / static_cast<int64_t>(sizeof(float));
}

// More lists than fit in the default 48 KiB of dynamic shared memory for the list scores (12288
// lists): the assignment must still run (it opts in to more shared memory).
TEST(IvfAssign, ManyListsBeyondDefaultSharedMemory)
{
  const int64_t n_lists_used = std::min<int64_t>(16384, max_lists_for_smem_optin());
  if (n_lists_used <= 12288) GTEST_SKIP() << "the device's shared-memory opt-in is too small";
  raft::device_resources res;
  auto stream       = raft::resource::get_cuda_stream(res).get();
  const int64_t K   = 20000;
  const int64_t dim = 16;
  const int64_t B   = 64;
  auto cents        = raft::make_device_matrix<float, int64_t>(res, K, dim);
  auto queries      = raft::make_device_matrix<float, int64_t>(res, B, dim);
  raft::random::RngState rng(11ULL);
  raft::random::normal(res, rng, cents.data_handle(), K * dim, 0.f, 1.f);
  raft::random::normal(res, rng, queries.data_handle(), B * dim, 0.f, 1.f);
  auto idx    = build_flat(res,
                        raft::make_const_mdspan(cents.view()),
                        DistanceType::L2Expanded,
                        static_cast<uint32_t>(n_lists_used));  // up to 64 KiB of scores per query
  auto labels = raft::make_device_vector<uint32_t, int64_t>(res, B);
  assign_params sp;
  sp.n_probes = 4;
  assign(res, sp, idx, raft::make_const_mdspan(queries.view()), labels.view());
  std::vector<uint32_t> out(B);
  raft::update_host(out.data(), labels.data_handle(), B, stream);
  raft::resource::sync_stream(res);
  for (auto l : out) {
    ASSERT_LT(l, static_cast<uint32_t>(K));
  }

  // More lists than any current GPU can score per query: rejected by the assignment with an error
  // (not a launch failure).
  const int64_t K2 = 70000;
  auto cents2      = raft::make_device_matrix<float, int64_t>(res, K2, dim);
  raft::random::normal(res, rng, cents2.data_handle(), K2 * dim, 0.f, 1.f);
  auto idx2 = build_flat(res,
                         raft::make_const_mdspan(cents2.view()),
                         DistanceType::L2Expanded,
                         static_cast<uint32_t>(K2));
  EXPECT_THROW(assign(res, sp, idx2, raft::make_const_mdspan(queries.view()), labels.view()),
               raft::exception);
}

// Static shared memory counts against the same limit as the dynamic part: 12288 lists need exactly
// 48 KiB of dynamic memory, so the launch is over the default limit and must opt in.
TEST(IvfAssign, ListsAtDefaultSharedMemoryBoundary)
{
  raft::device_resources res;
  auto stream       = raft::resource::get_cuda_stream(res).get();
  const int64_t K   = 14000;
  const int64_t dim = 16;
  const int64_t B   = 64;
  auto cents        = raft::make_device_matrix<float, int64_t>(res, K, dim);
  auto queries      = raft::make_device_matrix<float, int64_t>(res, B, dim);
  raft::random::RngState rng(12ULL);
  raft::random::normal(res, rng, cents.data_handle(), K * dim, 0.f, 1.f);
  raft::random::normal(res, rng, queries.data_handle(), B * dim, 0.f, 1.f);
  for (uint32_t n_lists : {12287u, 12288u, 12289u}) {
    auto idx =
      build_flat(res, raft::make_const_mdspan(cents.view()), DistanceType::L2Expanded, n_lists);
    auto labels = raft::make_device_vector<uint32_t, int64_t>(res, B);
    assign_params sp;
    sp.n_probes = 4;
    assign(res, sp, idx, raft::make_const_mdspan(queries.view()), labels.view());
    std::vector<uint32_t> out(B);
    raft::update_host(out.data(), labels.data_handle(), B, stream);
    raft::resource::sync_stream(res);
    for (auto l : out) {
      ASSERT_LT(l, static_cast<uint32_t>(K)) << "n_lists=" << n_lists;
    }
  }
}

// The shared-memory attribute is per kernel, so concurrent assigns with different list counts must
// not lower each other's limit between setting it and launching.
TEST(IvfAssign, ConcurrentAssignsWithDifferentListCounts)
{
  // Two distinct list counts, both above 12288 so that both threads need the opt-in, and both
  // within what the device allows.
  const int64_t max_lists = max_lists_for_smem_optin();
  const auto lists_b      = static_cast<uint32_t>(std::min<int64_t>(16384, max_lists));
  const auto lists_a      = static_cast<uint32_t>(std::min<int64_t>(28000, max_lists));
  if (lists_b <= 12288 || lists_a <= lists_b) {
    GTEST_SKIP() << "the device's shared-memory opt-in is too small for two distinct list counts";
  }
  const int64_t K   = 30000;
  const int64_t dim = 16;
  const int64_t B   = 32;
  auto run          = [&](uint32_t n_lists, uint64_t seed, std::atomic<bool>& ok) {
    try {
      raft::device_resources res;
      auto cents   = raft::make_device_matrix<float, int64_t>(res, K, dim);
      auto queries = raft::make_device_matrix<float, int64_t>(res, B, dim);
      raft::random::RngState rng(seed);
      raft::random::normal(res, rng, cents.data_handle(), K * dim, 0.f, 1.f);
      raft::random::normal(res, rng, queries.data_handle(), B * dim, 0.f, 1.f);
      auto idx =
        build_flat(res, raft::make_const_mdspan(cents.view()), DistanceType::L2Expanded, n_lists);
      auto labels = raft::make_device_vector<uint32_t, int64_t>(res, B);
      assign_params sp;
      sp.n_probes = 4;
      for (int it = 0; it < 200; it++) {
        assign(res, sp, idx, raft::make_const_mdspan(queries.view()), labels.view());
      }
      raft::resource::sync_stream(res);
    } catch (const std::exception&) {
      ok = false;
    }
  };
  std::atomic<bool> ok_a{true}, ok_b{true};
  std::thread a(run, lists_a, 21ULL, std::ref(ok_a));
  std::thread b(run, lists_b, 22ULL, std::ref(ok_b));
  a.join();
  b.join();
  EXPECT_TRUE(ok_a.load());
  EXPECT_TRUE(ok_b.load());
}

}  // namespace cuvs::neighbors::ivf_flat::detail
