/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// IVF-Flat range search: half data with fp32 queries, radius boundaries and special radii,
// unsupported metrics, CUDA-graph capture of the caller-owned form, and edge cases: exact integer
// decisions at large magnitudes, zero-norm vectors under cosine, bitset filters (original_nbits,
// negative and out-of-range indices), duplicate indices, empty lists and zero-norm centers, the
// planner's batching, probe margins of both rules against the reference restricted to the probed
// lists, integer indexes' row units, the result cap and `range_select::best`, and the owning
// form's re-runs in small workspaces.

#include "../../../src/neighbors/detail/range/pair_sink.cuh"
#include "../../../src/neighbors/detail/range/probe_plan.cuh"
#include "../../../src/neighbors/detail/range/range_common.cuh"
#include "ivf_flat_range_test.cuh"

#include <raft/core/resource/cuda_stream.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>

#include <cuda/memory_resource>

#include <cmath>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <type_traits>
#include <typeinfo>

namespace cuvs::neighbors::ivf_flat {

/** A half index answers fp32 queries as the same half queries, within the fp32 tie band. */
TEST(RangeIvfFlatSpecial, HalfDataFloatQueries)
{
  raft::resources res;
  auto stream     = raft::resource::get_cuda_stream(res);
  const int64_t n = 3000, dim = 96, nq = 30;
  auto data_h    = make_values<half>(n, dim, true, 5);
  auto queries_h = make_queries<half>(data_h, n, dim, nq, true, 6);
  std::vector<float> fq(queries_h.size());
  for (size_t i = 0; i < fq.size(); i++) {
    fq[i] = __half2float(queries_h[i]);
  }
  auto data = raft::make_device_matrix<half, int64_t>(res, n, dim);
  auto qh   = raft::make_device_matrix<half, int64_t>(res, nq, dim);
  auto qf   = raft::make_device_matrix<float, int64_t>(res, nq, dim);
  raft::update_device(data.data_handle(), data_h.data(), data_h.size(), stream);
  raft::update_device(qh.data_handle(), queries_h.data(), queries_h.size(), stream);
  raft::update_device(qf.data_handle(), fq.data(), fq.size(), stream);
  index_params ip;
  ip.n_lists = 16;
  ip.metric  = DistanceType::InnerProduct;
  auto idx   = build(res, ip, raft::make_const_mdspan(data.view()));
  auto a     = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, nq, n);
  auto b     = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, nq, n);
  range_search(
    res, range_search_params{}, idx, raft::make_const_mdspan(qh.view()), 0.4f, std::nullopt, a);
  range_search(
    res, range_search_params{}, idx, raft::make_const_mdspan(qf.view()), 0.4f, std::nullopt, b);
  // half queries are converted to fp32 exactly: the same answer
  auto ha = rt::to_host_csr(res, a);
  rt::expect_identical(ha, rt::to_host_csr(res, b));
  // and fp32 accumulation: within the fp32 tie band of an fp64 reference
  std::vector<double> bounds;
  auto dist = rt::brute_force_distances(
    res, data.data_handle(), n, qh.data_handle(), nq, dim, ip.metric, &bounds);
  auto ref = rt::make_reference(dist, n, nq, ip.metric, {0.4f}, 0.0, nullptr, &bounds);
  auto qy  = rt::check_answer(ha, ref, {}, 0.0);
  EXPECT_EQ(qy.missed_pairs, 0);
  EXPECT_EQ(qy.false_pairs, 0);
  EXPECT_LE(qy.maybe_pairs, std::max<int64_t>(nq, qy.sure_pairs / 100));
}

namespace {

/** Ids returned for one query with one radius, on a tiny index of 2-d float rows. */
auto ids_within(DistanceType metric,
                const std::vector<float>& rows,
                std::vector<float> query,
                float radius) -> std::vector<int64_t>
{
  raft::resources res;
  auto stream     = raft::resource::get_cuda_stream(res);
  const int64_t n = rows.size() / 2;
  auto data       = raft::make_device_matrix<float, int64_t>(res, n, 2);
  auto q          = raft::make_device_matrix<float, int64_t>(res, 1, 2);
  raft::update_device(data.data_handle(), rows.data(), rows.size(), stream);
  raft::update_device(q.data_handle(), query.data(), 2, stream);
  index_params ip;
  ip.n_lists = 1;
  ip.metric  = metric;
  auto idx   = build(res, ip, raft::make_const_mdspan(data.view()));
  auto out   = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, 1, n);
  range_search(
    res, range_search_params{}, idx, raft::make_const_mdspan(q.view()), radius, std::nullopt, out);
  return rt::to_host_csr(res, out).indices;
}

}  // namespace

/** Each metric's radius is inclusive at its fp32 value; NaN, infinite, negative radii. */
TEST(RangeIvfFlatSpecial, RadiusBoundaries)
{
  const float inf = std::numeric_limits<float>::infinity();
  // inner product, at the fp32 radius: "in range" is decided against the float value of the radius
  const double t_nominal = 0.6245;
  const float t          = static_cast<float>(t_nominal);  // 0.62449998...
  ASSERT_LT(double(t), t_nominal);
  {
    // radius 1: (1, 0) scores exactly the radius, (3, 0) above it. Radius t: (t, 0) at it,
    // (nextbelow(t), 0) just below; (t, 1e-8) scores t + 1e-8 with the query (1, 1), between
    // fp32(t) and the nominal t: in range at the float radius (its fp32 sum is fp32(t))
    std::vector<float> rows = {1.f, 0.f, std::nextafter(t, 0.f), 0.f, 3.f, 0.f, 0.f, 1.f};
    EXPECT_EQ(ids_within(DistanceType::InnerProduct, rows, {1.f, 0.f}, 1.f),
              (std::vector<int64_t>{0, 2}));
    std::vector<float> rows2 = {t, 0.f, std::nextafter(t, 0.f), 0.f, 3.f, 0.f, t, 1e-8f};
    ASSERT_GT(double(t) + 1e-8, double(t));
    ASSERT_LT(double(t) + double(1e-8f), t_nominal);
    EXPECT_EQ(ids_within(DistanceType::InnerProduct, rows2, {1.f, 0.f}, t),
              (std::vector<int64_t>{0, 2, 3}));
    EXPECT_EQ(ids_within(DistanceType::InnerProduct, rows2, {1.f, 1.f}, t),
              (std::vector<int64_t>{0, 2, 3}));  // row 3 scores fp32(t + 1e-8) = fp32(t)
    EXPECT_EQ(ids_within(DistanceType::InnerProduct, rows2, {1.f, 0.f}, -inf).size(), 4u);
    EXPECT_TRUE(ids_within(DistanceType::InnerProduct, rows2, {1.f, 0.f}, std::nanf("")).empty());
  }
  {
    // squared L2: (0, 0) to (3, 0) is 9 exactly
    std::vector<float> rows = {0.f, 0.f, 10.f, 10.f};
    EXPECT_EQ(ids_within(DistanceType::L2Expanded, rows, {3.f, 0.f}, 9.f),
              (std::vector<int64_t>{0}));
    EXPECT_TRUE(
      ids_within(DistanceType::L2Expanded, rows, {3.f, 0.f}, std::nextafter(9.f, 0.f)).empty());
    EXPECT_TRUE(ids_within(DistanceType::L2Expanded, rows, {3.f, 0.f}, -1.f).empty());
    EXPECT_EQ(ids_within(DistanceType::L2Expanded, rows, {3.f, 0.f}, inf).size(), 2u);
    // L2Sqrt: the same pair is at distance 3 exactly
    EXPECT_EQ(ids_within(DistanceType::L2SqrtExpanded, rows, {3.f, 0.f}, 3.f),
              (std::vector<int64_t>{0}));
    EXPECT_TRUE(
      ids_within(DistanceType::L2SqrtExpanded, rows, {3.f, 0.f}, std::nextafter(3.f, 0.f)).empty());
    EXPECT_TRUE(ids_within(DistanceType::L2SqrtExpanded, rows, {3.f, 0.f}, -0.5f).empty());
  }
  {
    // cosine: (2, 0) and (1, 0) are at distance 0; (0, 1) at distance 1
    std::vector<float> rows = {2.f, 0.f, 0.f, 1.f};
    EXPECT_EQ(ids_within(DistanceType::CosineExpanded, rows, {1.f, 0.f}, 0.f),
              (std::vector<int64_t>{0}));
    EXPECT_EQ(ids_within(DistanceType::CosineExpanded, rows, {1.f, 0.f}, 1.f).size(), 2u);
    EXPECT_TRUE(ids_within(DistanceType::CosineExpanded, rows, {1.f, 0.f}, -1e-6f).empty());
    // a zero query has no cosine: it is never in range, whatever the radius
    EXPECT_TRUE(ids_within(DistanceType::CosineExpanded, rows, {0.f, 0.f}, 1.f).empty());
    EXPECT_TRUE(ids_within(DistanceType::CosineExpanded, rows, {0.f, 0.f}, inf).empty());
  }
}

/** The metric check accepts the four range-search metrics and rejects the others. */
TEST(RangeIvfFlatSpecial, UnsupportedMetrics)
{
  namespace rd = cuvs::neighbors::detail::range;
  for (auto m : {DistanceType::L2Unexpanded,
                 DistanceType::L2SqrtUnexpanded,
                 DistanceType::BitwiseHamming,
                 DistanceType::CustomUDF,
                 DistanceType::JensenShannon}) {
    EXPECT_THROW(rd::check_range_metric(m), raft::logic_error);
  }
  for (auto m : {DistanceType::L2Expanded,
                 DistanceType::L2SqrtExpanded,
                 DistanceType::InnerProduct,
                 DistanceType::CosineExpanded}) {
    EXPECT_NO_THROW(rd::check_range_metric(m));
  }
}

/**
 * The caller-owned search, with its probe margins computed from a calibration in the same call,
 * captured in a CUDA graph and replayed, at a small batch and at a batch of more than 1,024 queries
 * (where nothing may synchronize with the host either).
 */
TEST(RangeIvfFlatSpecial, CudaGraphCapture)
{
  for (int64_t nq : {int64_t(40), int64_t(1500)}) {
    // declared first: buffers freed (stream-ordered) at the end of the test still use the stream
    rmm::cuda_stream owner;
    raft::resources res;
    // a stream-ordered workspace: temporaries become graph memory nodes
    raft::resource::set_workspace_resource(
      res, cuda::mr::any_device_resource{rmm::mr::cuda_async_memory_resource{}});
    raft::resource::set_cuda_stream(res, cuda::stream_ref{owner.value()});
    auto stream     = raft::resource::get_cuda_stream(res);
    const int64_t n = 4000, dim = 64, cap = n * nq;  // every pair fits: no overflow
    auto data_h = make_values<float>(n, dim, true, 1);
    auto q1     = make_queries<float>(data_h, n, dim, nq, true, 2);
    auto q2     = make_queries<float>(data_h, n, dim, nq, true, 3);
    auto data   = raft::make_device_matrix<float, int64_t>(res, n, dim);
    auto q      = raft::make_device_matrix<float, int64_t>(res, nq, dim);
    raft::update_device(data.data_handle(), data_h.data(), data_h.size(), stream);
    raft::update_device(q.data_handle(), q1.data(), q1.size(), stream);
    index_params ip;
    ip.n_lists = 32;
    ip.metric  = DistanceType::InnerProduct;
    auto idx   = build(res, ip, raft::make_const_mdspan(data.view()));
    const auto cal =
      cuvs::neighbors::make_uniform_range_calibration(DistanceType::InnerProduct, 0.2f);
    std::vector<float> radii_h(nq, 0.3f);
    auto radii   = raft::make_device_vector<float, int64_t>(res, nq);
    auto margins = raft::make_device_vector<float, int64_t>(res, nq);
    raft::update_device(radii.data_handle(), radii_h.data(), nq, stream);
    auto offs = raft::make_device_vector<int64_t, int64_t>(res, nq + 1);
    auto inds = raft::make_device_vector<int64_t, int64_t>(res, cap);
    auto dsts = raft::make_device_vector<float, int64_t>(res, cap);
    auto nn   = raft::make_device_scalar<int64_t>(res, 0);
    auto st   = raft::make_device_vector<range_status, int64_t>(res, nq);
    auto call = [&]() {
      RAFT_CUDA_TRY(cudaMemsetAsync(nn.data_handle(), 0, sizeof(int64_t), stream.get()));
      cuvs::neighbors::compute_probe_margins(
        res, cal, raft::make_const_mdspan(radii.view()), margins.view());
      range_search(res,
                   range_search_params{},
                   idx,
                   raft::make_const_mdspan(q.view()),
                   raft::make_const_mdspan(radii.view()),
                   std::make_optional(raft::make_const_mdspan(margins.view())),
                   offs.view(),
                   inds.view(),
                   std::make_optional(dsts.view()),
                   nn.view(),
                   std::make_optional(st.view()));
    };
    auto snapshot = [&]() {
      return rt::to_host_csr(res, offs.data_handle(), nq, inds.data_handle(), dsts.data_handle());
    };
    call();  // warm-up
    auto direct1 = snapshot();
    raft::update_device(q.data_handle(), q2.data(), q2.size(), stream);
    call();
    auto direct2 = snapshot();
    raft::update_device(q.data_handle(), q1.data(), q1.size(), stream);
    raft::resource::sync_stream(res);
    ASSERT_GT(direct1.indices.size(), 0u);

    cudaGraph_t graph;
    cudaGraphExec_t exec;
    RAFT_CUDA_TRY(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal));
    call();
    RAFT_CUDA_TRY(cudaStreamEndCapture(stream.get(), &graph));
    RAFT_CUDA_TRY(cudaGraphInstantiate(&exec, graph, 0));
    RAFT_CUDA_TRY(cudaGraphLaunch(exec, stream.get()));
    rt::expect_identical(snapshot(), direct1);
    // new queries in the same buffer: the replay answers them
    raft::update_device(q.data_handle(), q2.data(), q2.size(), stream);
    RAFT_CUDA_TRY(cudaGraphLaunch(exec, stream.get()));
    rt::expect_identical(snapshot(), direct2);
    RAFT_CUDA_TRY(cudaGraphExecDestroy(exec));
    RAFT_CUDA_TRY(cudaGraphDestroy(graph));
    raft::resource::sync_stream(res);
  }
}

namespace {

/** Owning range search of host queries, with an optional filter and margins; host CSR. */
template <typename T>
auto search_host(raft::resources const& res,
                 const index<T, int64_t>& idx,
                 const std::vector<T>& queries,
                 int64_t dim,
                 float radius,
                 const cuvs::neighbors::filtering::base_filter& filter =
                   cuvs::neighbors::filtering::none_sample_filter{},
                 const std::vector<float>* margins = nullptr) -> rt::host_csr
{
  auto stream      = raft::resource::get_cuda_stream(res);
  const int64_t nq = queries.size() / dim;
  auto q           = raft::make_device_matrix<T, int64_t>(res, nq, dim);
  raft::update_device(q.data_handle(), queries.data(), queries.size(), stream);
  auto m = raft::make_device_vector<float, int64_t>(res, margins != nullptr ? margins->size() : 0);
  if (margins != nullptr) {
    raft::update_device(m.data_handle(), margins->data(), margins->size(), stream);
  }
  auto out = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, nq, idx.size());
  range_search(
    res,
    range_search_params{},
    idx,
    raft::make_const_mdspan(q.view()),
    radius,
    margins != nullptr ? std::make_optional(raft::make_const_mdspan(m.view())) : std::nullopt,
    out,
    filter);
  return rt::to_host_csr(res, out);
}

template <typename T>
auto build_host(raft::resources const& res,
                const std::vector<T>& data,
                int64_t dim,
                DistanceType metric,
                uint32_t n_lists) -> index<T, int64_t>
{
  auto d = raft::make_device_matrix<T, int64_t>(res, int64_t(data.size()) / dim, dim);
  raft::update_device(
    d.data_handle(), data.data(), data.size(), raft::resource::get_cuda_stream(res));
  index_params ip;
  ip.n_lists                  = n_lists;
  ip.metric                   = metric;
  ip.kmeans_trainset_fraction = 1.0;
  return build(res, ip, raft::make_const_mdspan(d.view()));
}

auto row_ids(const rt::host_csr& h, int64_t q) -> std::vector<int64_t>
{
  return {h.indices.begin() + h.offsets[q], h.indices.begin() + h.offsets[q + 1]};
}

}  // namespace

/**
 * Integer data: decisions on the exact accumulator, also beyond 2^24 where fp32 cannot hold it
 * (uint8 inner products and L2 at D = 768, through the dp4a and the scalar paths).
 */
TEST(RangeIvfFlatSpecial, IntegerExactAtLargeMagnitudes)
{
  raft::resources res;
  for (int64_t dim : {768, 767}) {  // veclen 16 (dp4a) and veclen 1
    const int64_t n = 256;
    // rows: 255 everywhere but the last element, k = 0..255; the accumulators are consecutive
    std::vector<uint8_t> data(n * dim, 255);
    for (int64_t k = 0; k < n; k++) {
      data[k * dim + dim - 1] = static_cast<uint8_t>(k);
    }
    // inner product with (255, ..., 255, 1): 255^2 (dim - 1) + k, about 5e7
    {
      std::vector<uint8_t> q(dim, 255);
      q[dim - 1]         = 1;
      const int64_t base = int64_t(255) * 255 * (dim - 1);
      const float r      = float(base + 128);  // rounded: a multiple of 4
      auto idx           = build_host(res, data, dim, DistanceType::InnerProduct, 2);
      auto got           = search_host(res, idx, q, dim, r);
      std::vector<int64_t> expected;
      for (int64_t k = 0; k < n; k++) {
        if (double(base + k) >= double(r)) { expected.push_back(k); }
      }
      EXPECT_EQ(row_ids(got, 0), expected) << "dim " << dim;
      ASSERT_LT(expected.size(), size_t(128)) << "the radius must split the rows";
    }
    // L2 from the origin: 255^2 (dim - 1) + k^2
    {
      std::vector<uint8_t> q(dim, 0);
      const int64_t base = int64_t(255) * 255 * (dim - 1);
      for (auto metric : {DistanceType::L2Expanded, DistanceType::L2SqrtExpanded}) {
        const float r2 = float(base + 100 * 100 + 2);
        const float r  = metric == DistanceType::L2Expanded ? r2 : std::sqrt(r2);
        auto idx       = build_host(res, data, dim, metric, 2);
        auto got       = search_host(res, idx, q, dim, r);
        std::vector<int64_t> expected;
        for (int64_t k = 0; k < n; k++) {
          const double acc = double(base + k * k);
          if (metric == DistanceType::L2Expanded ? acc <= double(r) : acc <= double(r) * r) {
            expected.push_back(k);
          }
        }
        EXPECT_EQ(row_ids(got, 0), expected) << "dim " << dim << " metric " << int(metric);
      }
    }
  }
  // int8 L2: differences of 255 (127 against -128)
  {
    const int64_t n = 128, dim = 768;
    std::vector<int8_t> data(n * dim, 127);
    for (int64_t k = 0; k < n; k++) {
      data[k * dim + dim - 1] = static_cast<int8_t>(127 - k);
    }
    std::vector<int8_t> q(dim, -128);
    const int64_t base = int64_t(255) * 255 * (dim - 1);
    const float r      = float(base + 200 * 200 + 1);
    auto idx           = build_host(res, data, dim, DistanceType::L2Expanded, 2);
    auto got           = search_host(res, idx, q, dim, r);
    std::vector<int64_t> expected;
    for (int64_t k = 0; k < n; k++) {
      const int64_t d = 255 - k;
      if (double(base + d * d) <= double(r)) { expected.push_back(k); }
    }
    EXPECT_EQ(row_ids(got, 0), expected);
  }
}

/** Under CosineExpanded a zero-norm query or row is never in range, even at an infinite radius. */
TEST(RangeIvfFlatSpecial, CosineZeroNorms)
{
  raft::resources res;
  const int64_t n = 600, dim = 32, nq = 4;
  auto run = [&](auto tag) {
    using T   = decltype(tag);
    auto data = make_values<T>(n, dim, false, 7);
    for (int64_t r = 0; r < 5; r++) {
      std::fill(data.begin() + r * dim, data.begin() + (r + 1) * dim, T(0));
    }
    auto queries = make_values<T>(nq, dim, false, 8);
    std::fill(queries.begin(), queries.begin() + dim, T(0));
    auto idx = build_host(res, data, dim, DistanceType::CosineExpanded, 8);
    for (float r : {std::numeric_limits<float>::infinity(), 2.f}) {
      auto got = search_host(res, idx, queries, dim, r);
      EXPECT_EQ(got.offsets[1] - got.offsets[0], 0) << "a zero-norm query matches nothing";
      for (int64_t q = 1; q < nq; q++) {
        auto ids = row_ids(got, q);
        std::vector<int64_t> nonzero;
        for (int64_t x = 0; x < n; x++) {
          bool zero = true;
          for (int64_t d = 0; d < dim; d++) {
            zero = zero && float(data[x * dim + d]) == 0.f;
          }
          if (!zero) { nonzero.push_back(x); }
        }
        EXPECT_EQ(ids, nonzero) << "query " << q << " radius " << r;
        for (int64_t i = got.offsets[q]; i < got.offsets[q + 1]; i++) {
          ASSERT_FALSE(std::isnan(got.distances[i]));
        }
      }
    }
  };
  run(float{});
  run(int8_t{});
}

/**
 * Bitset filters: the search filter's bit test (original_nbits honoured), negative indices and
 * indices past the bitset filtered out.
 */
TEST(RangeIvfFlatSpecial, BitsetFilterEdgeCases)
{
  raft::resources res;
  auto stream     = raft::resource::get_cuda_stream(res);
  const int64_t n = 2000, dim = 8, nq = 6;
  auto data    = make_values<float>(n, dim, false, 3);
  auto queries = make_values<float>(nq, dim, false, 4);
  // an index of user ids: rows 0..n/2 get -2, -3, ... (-1 is the IVF lists' invalid record, which
  // extend skips); the others n + n / 2, ...
  index_params ip;
  ip.n_lists           = 8;
  ip.metric            = DistanceType::L2Expanded;
  ip.add_data_on_build = false;
  auto dd              = raft::make_device_matrix<float, int64_t>(res, n, dim);
  raft::update_device(dd.data_handle(), data.data(), data.size(), stream);
  auto idx = build(res, ip, raft::make_const_mdspan(dd.view()));
  std::vector<int64_t> ids(n);
  for (int64_t i = 0; i < n; i++) {
    ids[i] = i < n / 2 ? -2 - i : n + i;
  }
  auto di = raft::make_device_vector<int64_t, int64_t>(res, n);
  raft::update_device(di.data_handle(), ids.data(), n, stream);
  extend(res,
         raft::make_const_mdspan(dd.view()),
         std::make_optional(raft::make_const_mdspan(di.view())),
         &idx);
  const float r   = std::numeric_limits<float>::infinity();
  auto unfiltered = search_host(res, idx, queries, dim, r);
  {
    auto got                 = row_ids(unfiltered, 0);
    std::vector<int64_t> all = ids, missing;
    std::sort(all.begin(), all.end());
    std::set_difference(
      all.begin(), all.end(), got.begin(), got.end(), std::back_inserter(missing));
    ASSERT_EQ(unfiltered.offsets[1], n)
      << "first missing index " << (missing.empty() ? 0 : missing[0]) << " of " << missing.size();
  }
  // bits for ids [0, 2n): every bit set, so only the range of the bitset decides
  const int64_t nbits = 2 * n;
  for (int64_t original_nbits : {0, 8, 32}) {
    cuvs::core::bitset<uint32_t, int64_t> bs(res, nbits, true);
    auto view = bs.view();
    view.set_original_nbits(original_nbits);
    cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> filter(view);
    auto got = search_host(res, idx, queries, dim, r, filter);
    for (int64_t q = 0; q < nq; q++) {
      for (auto id : row_ids(got, q)) {
        ASSERT_GE(id, 0) << "negative indices are filtered out";
      }
      EXPECT_EQ(got.offsets[q + 1] - got.offsets[q], n - n / 2) << original_nbits;
    }
  }
  // a bitset shorter than the indices: those past it are filtered out
  {
    cuvs::core::bitset<uint32_t, int64_t> bs(res, n + n / 2 + 10, true);
    cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> filter(bs.view());
    auto got = search_host(res, idx, queries, dim, r, filter);
    for (auto id : row_ids(got, 0)) {
      ASSERT_GE(id, 0);
      ASSERT_LT(id, n + n / 2 + 10);
    }
    EXPECT_EQ(got.offsets[1], 10);  // ids n + n / 2 .. n + n / 2 + 9
  }
  // keep bits of an 8-bit bitset reinterpreted as 32-bit words: the same keep set
  {
    std::vector<uint8_t> bytes((nbits + 7) / 8, 0);
    for (int64_t id = 0; id < nbits; id++) {
      if (id % 3 == 1) { bytes[id / 8] |= uint8_t(1u << (id % 8)); }
    }
    cuvs::core::bitset<uint32_t, int64_t> bs(res, nbits, false);
    raft::update_device(reinterpret_cast<uint8_t*>(bs.data()), bytes.data(), bytes.size(), stream);
    auto view = bs.view();
    view.set_original_nbits(8);
    cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> filter(view);
    auto got = search_host(res, idx, queries, dim, r, filter);
    for (int64_t q = 0; q < nq; q++) {
      int64_t expected = 0;
      for (int64_t i = n / 2; i < n; i++) {
        expected += (ids[i] % 3 == 1) ? 1 : 0;
      }
      EXPECT_EQ(got.offsets[q + 1] - got.offsets[q], expected);
      for (auto id : row_ids(got, q)) {
        ASSERT_EQ(id % 3, 1);
      }
    }
  }
}

/**
 * Duplicate indices (extend twice with the same indices): each copy is returned, copies ordered by
 * distance, with the same bits on every run and batch split.
 */
TEST(RangeIvfFlatSpecial, DuplicateIndices)
{
  raft::resources res;
  auto stream     = raft::resource::get_cuda_stream(res);
  const int64_t n = 1500, dim = 16, nq = 30;
  auto a       = make_values<float>(n, dim, false, 11);
  auto b       = make_values<float>(n, dim, false, 12);
  auto queries = make_values<float>(nq, dim, false, 13);
  index_params ip;
  ip.n_lists           = 16;
  ip.metric            = DistanceType::L2Expanded;
  ip.add_data_on_build = false;
  auto da              = raft::make_device_matrix<float, int64_t>(res, n, dim);
  auto db              = raft::make_device_matrix<float, int64_t>(res, n, dim);
  raft::update_device(da.data_handle(), a.data(), a.size(), stream);
  raft::update_device(db.data_handle(), b.data(), b.size(), stream);
  auto idx = build(res, ip, raft::make_const_mdspan(da.view()));
  auto di  = raft::make_device_vector<int64_t, int64_t>(res, n);
  std::vector<int64_t> ids(n);
  std::iota(ids.begin(), ids.end(), int64_t{0});
  raft::update_device(di.data_handle(), ids.data(), n, stream);
  extend(res,
         raft::make_const_mdspan(da.view()),
         std::make_optional(raft::make_const_mdspan(di.view())),
         &idx);
  extend(res,
         raft::make_const_mdspan(db.view()),
         std::make_optional(raft::make_const_mdspan(di.view())),
         &idx);
  auto qd = raft::make_device_matrix<float, int64_t>(res, nq, dim);
  raft::update_device(qd.data_handle(), queries.data(), queries.size(), stream);
  std::vector<double> bounds;
  auto da_dist = rt::brute_force_distances(
    res, da.data_handle(), n, qd.data_handle(), nq, dim, ip.metric, &bounds);
  auto db_dist =
    rt::brute_force_distances(res, db.data_handle(), n, qd.data_handle(), nq, dim, ip.metric);
  const float r = 2.f;
  auto got      = search_host(res, idx, queries, dim, r);
  for (int64_t q = 0; q < nq; q++) {
    // the expected (index, distance) pairs: each index once per copy within the radius
    std::vector<std::pair<int64_t, double>> expected;
    for (int64_t x = 0; x < n; x++) {
      for (double d : {da_dist[q * n + x], db_dist[q * n + x]}) {
        if (d <= r) { expected.emplace_back(x, d); }
      }
    }
    std::sort(expected.begin(), expected.end());
    const int64_t b0 = got.offsets[q], len = got.offsets[q + 1] - b0;
    // pairs within the tie band may go either way: compare the pairs outside it
    int64_t matched = 0;
    for (int64_t i = 0; i < len; i++) {
      if (i > 0) {
        ASSERT_LE(got.indices[b0 + i - 1], got.indices[b0 + i]) << "sorted by index";
        if (got.indices[b0 + i - 1] == got.indices[b0 + i]) {
          ASSERT_LE(got.distances[b0 + i - 1], got.distances[b0 + i]) << "copies by distance";
        }
      }
      matched += std::binary_search(expected.begin(),
                                    expected.end(),
                                    std::make_pair(got.indices[b0 + i], -1e300),
                                    [](auto& x, auto& y) { return x.first < y.first; });
    }
    EXPECT_EQ(matched, len);
    EXPECT_NEAR(double(len), double(expected.size()), 2.0) << "query " << q;
  }
  // the same bits again, and with batch splits
  rt::expect_identical(search_host(res, idx, queries, dim, r), got);
  rt::host_csr cat;
  cat.offsets = {0};
  for (int64_t q0 = 0; q0 < nq; q0 += 7) {
    const int64_t m = std::min<int64_t>(7, nq - q0);
    std::vector<float> part(queries.begin() + q0 * dim, queries.begin() + (q0 + m) * dim);
    auto h = search_host(res, idx, part, dim, r);
    for (int64_t j = 0; j < m; j++) {
      cat.offsets.push_back(cat.offsets.back() + h.offsets[j + 1] - h.offsets[j]);
    }
    cat.indices.insert(cat.indices.end(), h.indices.begin(), h.indices.end());
    cat.distances.insert(cat.distances.end(), h.distances.begin(), h.distances.end());
  }
  rt::expect_identical(cat, got);
}

/**
 * Empty lists and a zero-norm center: every margin gives a subset of the every-list answer (which
 * under cosine excludes the zero rows), with no NaN distance.
 */
TEST(RangeIvfFlatSpecial, EmptyListsAndZeroNormCenters)
{
  raft::resources res;
  auto stream     = raft::resource::get_cuda_stream(res);
  const int64_t n = 2000, dim = 16, nq = 20;
  for (auto metric :
       {DistanceType::InnerProduct, DistanceType::CosineExpanded, DistanceType::L2Expanded}) {
    auto data = make_values<float>(n, dim, false, 21);
    for (int64_t r = 0; r < n / 4; r++) {  // a quarter of zero rows: a zero-norm center
      std::fill(data.begin() + r * dim, data.begin() + (r + 1) * dim, 0.f);
    }
    auto queries = make_values<float>(nq, dim, false, 22);
    // 64 lists filled with only 30 rows (10 of them zero): most lists are empty
    index_params ip;
    ip.n_lists                  = 64;
    ip.metric                   = metric;
    ip.add_data_on_build        = false;
    ip.kmeans_trainset_fraction = 1.0;
    auto dd                     = raft::make_device_matrix<float, int64_t>(res, n, dim);
    raft::update_device(dd.data_handle(), data.data(), data.size(), stream);
    auto idx        = build(res, ip, raft::make_const_mdspan(dd.view()));
    const int64_t m = 30;
    auto sub        = raft::make_device_matrix_view<const float, int64_t>(
      dd.data_handle() + (n / 4 - 10) * dim, m, dim);
    auto si = raft::make_device_vector<int64_t, int64_t>(res, m);
    std::vector<int64_t> sids(m);
    std::iota(sids.begin(), sids.end(), n / 4 - 10);
    raft::update_device(si.data_handle(), sids.data(), m, stream);
    extend(res, sub, std::make_optional(raft::make_const_mdspan(si.view())), &idx);
    const float r = metric == DistanceType::InnerProduct ? -1e30f : 1e30f;  // every nonzero pair
    auto all      = search_host(res, idx, queries, dim, r);
    for (int64_t q = 0; q < nq; q++) {
      const int64_t expected = metric == DistanceType::CosineExpanded ? m - 10 : m;
      EXPECT_EQ(all.offsets[q + 1] - all.offsets[q], expected) << int(metric);
    }
    for (float margin : {0.f, 0.5f, -1.f}) {
      std::vector<float> margins(nq, margin);
      auto got = search_host(
        res, idx, queries, dim, r, cuvs::neighbors::filtering::none_sample_filter{}, &margins);
      for (int64_t q = 0; q < nq; q++) {
        auto a = row_ids(got, q), b = row_ids(all, q);
        EXPECT_TRUE(std::includes(b.begin(), b.end(), a.begin(), a.end()));
      }
      for (float d : got.distances) {
        ASSERT_FALSE(std::isnan(d));
      }
    }
  }
}

/**
 * Many queries (several planner batches for this many lists): the same answer as calls of one
 * batch each.
 */
TEST(RangeIvfFlatSpecial, PlannerBatches)
{
  raft::resources res;
  raft::resource::set_workspace_to_pool_resource(res, int64_t(2) << 30);
  const int64_t n = 20000, dim = 4, nq = 6000;  // 8192 lists: batches of 2520 queries
  auto data     = make_values<float>(n, dim, false, 31);
  auto queries  = make_values<float>(nq, dim, false, 32);
  auto idx      = build_host(res, data, dim, DistanceType::L2Expanded, 8192);
  const float r = 0.3f;
  auto whole    = search_host(res, idx, queries, dim, r);
  rt::host_csr cat;
  cat.offsets = {0};
  for (int64_t q0 = 0; q0 < nq; q0 += 2000) {
    std::vector<float> part(queries.begin() + q0 * dim, queries.begin() + (q0 + 2000) * dim);
    auto h = search_host(res, idx, part, dim, r);
    for (int64_t j = 0; j < 2000; j++) {
      cat.offsets.push_back(cat.offsets.back() + h.offsets[j + 1] - h.offsets[j]);
    }
    cat.indices.insert(cat.indices.end(), h.indices.begin(), h.indices.end());
    cat.distances.insert(cat.distances.end(), h.distances.begin(), h.distances.end());
  }
  ASSERT_GT(whole.indices.size(), size_t(nq));
  rt::expect_identical(cat, whole);
}

/**
 * The cap rule: with per-list spreads, the search returns exactly the in-range pairs of the lists
 * the planner probes (the cap-rule gap), for a large batch (tiled planner) and a small one (the
 * fused small-batch planner).
 */
TEST(RangeIvfFlatSpecial, CapRuleSearchMatchesProbedLists)
{
  namespace rd = cuvs::neighbors::detail::range;
  for (auto metric : {DistanceType::InnerProduct, DistanceType::L2Expanded}) {
    for (int64_t nq : {int64_t(40), int64_t(9)}) {
      raft::resources res;
      auto stream     = raft::resource::get_cuda_stream(res);
      const int64_t n = 4000, dim = 32;
      const bool ip = metric == DistanceType::InnerProduct;
      auto data     = make_values<float>(n, dim, ip, 51);
      auto queries  = make_queries<float>(data, n, dim, nq, ip, 52);
      auto idx      = build_host(res, data, dim, metric, 32);
      auto dd       = raft::make_device_matrix<float, int64_t>(res, n, dim);
      auto qd       = raft::make_device_matrix<float, int64_t>(res, nq, dim);
      raft::update_device(dd.data_handle(), data.data(), data.size(), stream);
      raft::update_device(qd.data_handle(), queries.data(), queries.size(), stream);
      std::vector<double> bounds;
      auto dist = rt::brute_force_distances(
        res, dd.data_handle(), n, qd.data_handle(), nq, dim, metric, &bounds);
      auto radii       = rt::kth_radii(dist, n, nq, metric, 30);
      const int64_t nl = idx.n_lists();
      std::mt19937_64 rng(7);
      std::vector<float> margins(nq), spreads(nl);
      for (auto& m : margins) {
        m = std::uniform_real_distribution<float>(0.f, 2.f)(rng);
      }
      for (auto& v : spreads) {
        v = std::uniform_real_distribution<float>(ip ? 0.05f : 0.5f, ip ? 0.8f : 4.f)(rng);
      }
      auto rd_ = raft::make_device_vector<float, int64_t>(res, nq);
      auto md  = raft::make_device_vector<float, int64_t>(res, nq);
      auto sd  = raft::make_device_vector<float, int64_t>(res, nl);
      raft::update_device(rd_.data_handle(), radii.data(), nq, stream);
      raft::update_device(md.data_handle(), margins.data(), nq, stream);
      raft::update_device(sd.data_handle(), spreads.data(), nl, stream);
      rmm::device_uvector<float> cn(nl, stream);
      auto centers =
        raft::make_device_matrix_view<const float, int64_t>(idx.centers().data_handle(), nl, dim);
      rd::compute_row_norms(
        res, centers, raft::make_device_vector_view<float, int64_t>(cn.data(), nl));
      rd::probe_plan plan(res,
                          nq,
                          nl,
                          idx.size(),
                          rd::probe_plan_params{},
                          raft::resource::get_workspace_resource_ref(res));
      rd::make_probe_plan(
        res,
        metric,
        raft::make_const_mdspan(qd.view()),
        centers,
        raft::make_device_vector_view<const float, int64_t>(cn.data(), nl),
        raft::make_device_vector_view<const uint32_t, int64_t>(idx.list_sizes().data_handle(), nl),
        raft::make_const_mdspan(rd_.view()),
        std::make_optional(raft::make_const_mdspan(md.view())),
        plan,
        sd.data_handle());
      const int64_t words = (nl + 31) / 32;
      std::vector<uint32_t> mask(nq * words);
      raft::update_host(mask.data(), plan.probe_mask.data(), mask.size(), stream);
      std::vector<uint32_t> sizes(nl);
      raft::update_host(sizes.data(), idx.list_sizes().data_handle(), nl, stream);
      std::vector<int64_t*> ptrs(nl);
      raft::update_host(
        ptrs.data(), const_cast<int64_t**>(idx.inds_ptrs().data_handle()), nl, stream);
      raft::resource::sync_stream(res);
      std::vector<int32_t> list_of(n, -1);
      for (int64_t l = 0; l < nl; l++) {
        std::vector<int64_t> li(sizes[l]);
        raft::update_host(li.data(), ptrs[l], sizes[l], stream);
        raft::resource::sync_stream(res);
        for (auto x : li) {
          list_of[x] = int32_t(l);
        }
      }
      auto restricted = dist;
      int64_t skipped = 0, kept = 0;
      for (int64_t q = 0; q < nq; q++) {
        for (int64_t x = 0; x < n; x++) {
          const int32_t l = list_of[x];
          if (((mask[q * words + l / 32] >> (l % 32)) & 1u) == 0) {
            restricted[q * n + x] = std::nan("");
            skipped++;
          } else {
            kept++;
          }
        }
      }
      ASSERT_GT(skipped, 0) << "the margins must skip some lists";
      ASSERT_GT(kept, 0) << "the margins must probe some lists";
      auto ref = rt::make_reference(restricted, n, nq, metric, radii, 0.0, nullptr, &bounds);
      range_search_params sp;
      sp.probe_list_spreads = raft::make_const_mdspan(sd.view());
      auto out = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, nq, n);
      range_search(res,
                   sp,
                   idx,
                   raft::make_const_mdspan(qd.view()),
                   raft::make_const_mdspan(rd_.view()),
                   std::make_optional(raft::make_const_mdspan(md.view())),
                   out);
      auto qy = rt::check_answer(rt::to_host_csr(res, out), ref, {}, 0.0);
      EXPECT_EQ(qy.missed_pairs, 0) << int(metric) << " nq " << nq;
      EXPECT_EQ(qy.false_pairs, 0) << int(metric) << " nq " << nq;
      // spreads of the wrong size are rejected
      range_search_params bad;
      bad.probe_list_spreads =
        raft::make_device_vector_view<const float, int64_t>(sd.data_handle(), nl - 1);
      EXPECT_THROW(range_search(res,
                                bad,
                                idx,
                                raft::make_const_mdspan(qd.view()),
                                raft::make_const_mdspan(rd_.view()),
                                std::make_optional(raft::make_const_mdspan(md.view())),
                                out),
                   raft::logic_error);
    }
  }
}

/**
 * Integer indexes plan in the units of their rows: an int8 (uint8) index and a float index of the
 * same integer data, with the same centers (stored scaled down by 128 (256) in the integer index,
 * as its k-means stores them) and so the same lists, probe the same lists at every margin (L2
 * gaps), give the same answers, and calibrate the same margins and spreads, under both rules.
 */
template <typename T>
void integer_index_plans_in_row_units(DistanceType metric, float divisor)
{
  SCOPED_TRACE(::testing::Message() << "metric " << int(metric) << " " << typeid(T).name());
  raft::resources res;
  auto stream     = raft::resource::get_cuda_stream(res);
  const int64_t n = 4000, dim = 32, nq = 30;
  {
    auto data8 = make_values<T>(n, dim, false, 61);
    auto q8    = make_queries<T>(data8, n, dim, 4 * nq, false, 62);
    std::vector<float> dataf(data8.begin(), data8.end()), qf(q8.begin(), q8.end());
    auto idxf = build_host(res, dataf, dim, metric, 20);
    auto d8   = raft::make_device_matrix<T, int64_t>(res, n, dim);
    auto ids  = raft::make_device_vector<int64_t, int64_t>(res, n);
    raft::update_device(d8.data_handle(), data8.data(), data8.size(), stream);
    std::vector<int64_t> hid(n);
    std::iota(hid.begin(), hid.end(), 0);
    raft::update_device(ids.data_handle(), hid.data(), n, stream);
    index_params ip;
    ip.n_lists           = 20;
    ip.metric            = metric;
    ip.add_data_on_build = false;
    auto idx8            = build(res, ip, raft::make_const_mdspan(d8.view()));
    std::vector<float> centers(20 * dim);
    raft::update_host(centers.data(), idxf.centers().data_handle(), centers.size(), stream);
    raft::resource::sync_stream(res);
    for (auto& c : centers) {
      c /= divisor;  // exact
    }
    raft::update_device(idx8.centers().data_handle(), centers.data(), centers.size(), stream);
    extend(res,
           raft::make_const_mdspan(d8.view()),
           std::make_optional(raft::make_const_mdspan(ids.view())),
           &idx8);
    std::vector<uint32_t> sf(20), s8(20);
    raft::update_host(sf.data(), idxf.list_sizes().data_handle(), 20, stream);
    raft::update_host(s8.data(), idx8.list_sizes().data_handle(), 20, stream);
    raft::resource::sync_stream(res);
    ASSERT_EQ(sf, s8);  // the same lists
    std::vector<T> q8s(q8.begin(), q8.begin() + nq * dim);
    std::vector<float> qfs(qf.begin(), qf.begin() + nq * dim);
    auto dq = raft::make_device_matrix<float, int64_t>(res, nq, dim);
    raft::update_device(dq.data_handle(), qfs.data(), qfs.size(), stream);
    // a radius of about 30 neighbors of the median query
    float r;
    {
      auto dd = raft::make_device_matrix<float, int64_t>(res, n, dim);
      raft::update_device(dd.data_handle(), dataf.data(), dataf.size(), stream);
      auto bf = rt::brute_force_distances<float>(
        res, dd.data_handle(), n, dq.data_handle(), nq, dim, metric);
      auto radii = rt::kth_radii(bf, n, nq, metric, 30);
      std::nth_element(radii.begin(), radii.begin() + nq / 2, radii.end());
      // squared distances of integer rows are integers: a radius half-way between two of them has
      // no pair at its float rounding, where the integer and the float decisions could differ
      const bool sq = metric == DistanceType::L2SqrtExpanded;
      const double v =
        std::round(sq ? double(radii[nq / 2]) * radii[nq / 2] : double(radii[nq / 2])) + 0.5;
      r = sq ? static_cast<float>(std::sqrt(v)) : static_cast<float>(v);
    }
    size_t probed = 0;
    for (float m : {-2.f, 0.f, 3.f, 10.f}) {
      std::vector<float> margins(nq, m);
      auto a = search_host(
        res, idxf, qfs, dim, r, cuvs::neighbors::filtering::none_sample_filter{}, &margins);
      auto b = search_host(
        res, idx8, q8s, dim, r, cuvs::neighbors::filtering::none_sample_filter{}, &margins);
      rt::expect_identical(a, b);
      probed += a.indices.size();
    }
    EXPECT_GT(probed, size_t(0));
    // calibration: the same margins (and spreads) for both rules
    auto tf = raft::make_device_matrix<float, int64_t>(res, 4 * nq, dim);
    auto t8 = raft::make_device_matrix<T, int64_t>(res, 4 * nq, dim);
    raft::update_device(tf.data_handle(), qf.data(), qf.size(), stream);
    raft::update_device(t8.data_handle(), q8.data(), q8.size(), stream);
    for (auto rule :
         {cuvs::neighbors::range_probe_rule::gap, cuvs::neighbors::range_probe_rule::cap}) {
      cuvs::neighbors::range_calibration_params cp;
      cp.radii = {r, 2 * r};
      cp.alpha = 0.2;
      cp.rule  = rule;
      auto cf  = calibrate_range(res, cp, idxf, raft::make_const_mdspan(tf.view()));
      auto c8  = calibrate_range(res, cp, idx8, raft::make_const_mdspan(t8.view()));
      EXPECT_EQ(cf.margins, c8.margins) << int(rule);
      EXPECT_EQ(cf.list_spreads, c8.list_spreads) << int(rule);
    }
  }
}

/** int8 and uint8 indexes probe, answer and calibrate as a float index of their data (L2). */
TEST(RangeIvfFlatSpecial, IntegerIndexesPlanInRowUnits)
{
  for (auto metric : {DistanceType::L2Expanded, DistanceType::L2SqrtExpanded}) {
    integer_index_plans_in_row_units<int8_t>(metric, 128.f);
    integer_index_plans_in_row_units<uint8_t>(metric, 256.f);
  }
}

/**
 * Probe margins: the answer is exactly the reference restricted to the lists the plan probes, and
 * a bitset filter with an overflowing caller-owned output writes only correct, filtered rows.
 */
TEST(RangeIvfFlatSpecial, MarginsAgainstProbedListsAndFilteredOverflow)
{
  namespace rd = cuvs::neighbors::detail::range;
  raft::resources res;
  // a fixed workspace: the staging budget (and so which overflowing rows are written) must not
  // depend on the device memory that earlier tests leave free
  raft::resource::set_workspace_to_pool_resource(res, int64_t(256) << 20);
  auto stream     = raft::resource::get_cuda_stream(res);
  const int64_t n = 4000, dim = 32, nq = 40;
  auto data    = make_values<float>(n, dim, false, 41);
  auto queries = make_queries<float>(data, n, dim, nq, false, 42);
  auto idx     = build_host(res, data, dim, DistanceType::L2Expanded, 32);
  auto dd      = raft::make_device_matrix<float, int64_t>(res, n, dim);
  auto qd      = raft::make_device_matrix<float, int64_t>(res, nq, dim);
  raft::update_device(dd.data_handle(), data.data(), data.size(), stream);
  raft::update_device(qd.data_handle(), queries.data(), queries.size(), stream);
  std::vector<double> bounds;
  auto dist = rt::brute_force_distances(
    res, dd.data_handle(), n, qd.data_handle(), nq, dim, DistanceType::L2Expanded, &bounds);
  auto radii = rt::kth_radii(dist, n, nq, DistanceType::L2Expanded, 30);
  std::vector<float> margins(nq);
  std::mt19937_64 rng(5);
  for (auto& m : margins) {
    m = std::uniform_real_distribution<float>(-0.5f, 1.5f)(rng);
  }
  auto rd_ = raft::make_device_vector<float, int64_t>(res, nq);
  auto md  = raft::make_device_vector<float, int64_t>(res, nq);
  raft::update_device(rd_.data_handle(), radii.data(), nq, stream);
  raft::update_device(md.data_handle(), margins.data(), nq, stream);
  // the probed lists, from the plan itself
  const int64_t nl = idx.n_lists();
  rmm::device_uvector<float> cn(nl, stream);
  auto centers =
    raft::make_device_matrix_view<const float, int64_t>(idx.centers().data_handle(), nl, dim);
  rd::compute_row_norms(res, centers, raft::make_device_vector_view<float, int64_t>(cn.data(), nl));
  rd::probe_plan_params pp;
  rd::probe_plan plan(res, nq, nl, idx.size(), pp, raft::resource::get_workspace_resource_ref(res));
  rd::make_probe_plan(
    res,
    DistanceType::L2Expanded,
    raft::make_const_mdspan(qd.view()),
    centers,
    raft::make_device_vector_view<const float, int64_t>(cn.data(), nl),
    raft::make_device_vector_view<const uint32_t, int64_t>(idx.list_sizes().data_handle(), nl),
    raft::make_const_mdspan(rd_.view()),
    std::make_optional(raft::make_const_mdspan(md.view())),
    plan);
  const int64_t words = (nl + 31) / 32;
  std::vector<uint32_t> mask(nq * words);
  raft::update_host(mask.data(), plan.probe_mask.data(), mask.size(), stream);
  std::vector<uint32_t> sizes(nl);
  raft::update_host(sizes.data(), idx.list_sizes().data_handle(), nl, stream);
  std::vector<int64_t*> ptrs(nl);
  raft::update_host(ptrs.data(), const_cast<int64_t**>(idx.inds_ptrs().data_handle()), nl, stream);
  raft::resource::sync_stream(res);
  std::vector<int32_t> list_of(n, -1);
  for (int64_t l = 0; l < nl; l++) {
    std::vector<int64_t> li(sizes[l]);
    raft::update_host(li.data(), ptrs[l], sizes[l], stream);
    raft::resource::sync_stream(res);
    for (auto x : li) {
      list_of[x] = int32_t(l);
    }
  }
  auto restricted = dist;
  int64_t skipped = 0;
  for (int64_t q = 0; q < nq; q++) {
    for (int64_t x = 0; x < n; x++) {
      const int32_t l = list_of[x];
      if (((mask[q * words + l / 32] >> (l % 32)) & 1u) == 0) {
        restricted[q * n + x] = std::nan("");
        skipped++;
      }
    }
  }
  ASSERT_GT(skipped, 0) << "the margins must skip some lists";
  // the caller-owned search with margins against the restricted reference
  auto ref =
    rt::make_reference(restricted, n, nq, DistanceType::L2Expanded, radii, 0.0, nullptr, &bounds);
  const int64_t cap = ref.total_sure() + ref.total_maybe() + 16;
  auto offs         = raft::make_device_vector<int64_t, int64_t>(res, nq + 1);
  auto inds         = raft::make_device_vector<int64_t, int64_t>(res, cap);
  auto dsts         = raft::make_device_vector<float, int64_t>(res, cap);
  auto nn           = raft::make_device_scalar<int64_t>(res, 0);
  range_search(res,
               range_search_params{},
               idx,
               raft::make_const_mdspan(qd.view()),
               raft::make_const_mdspan(rd_.view()),
               std::make_optional(raft::make_const_mdspan(md.view())),
               offs.view(),
               inds.view(),
               std::make_optional(dsts.view()),
               nn.view());
  auto got = rt::to_host_csr(res, offs.data_handle(), nq, inds.data_handle(), dsts.data_handle());
  auto qy  = rt::check_answer(got, ref, {}, 0.0);
  EXPECT_EQ(qy.missed_pairs, 0);
  EXPECT_EQ(qy.false_pairs, 0);

  // a filter with an overflowing output: written rows are the filtered answer, offsets exact
  std::vector<bool> keep(n);
  std::vector<uint32_t> words_h((n + 31) / 32, 0);
  for (int64_t i = 0; i < n; i++) {
    keep[i] = i % 4 != 0;
    if (keep[i]) { words_h[i / 32] |= 1u << (i % 32); }
  }
  cuvs::core::bitset<uint32_t, int64_t> bs(res, n);
  raft::update_device(bs.data(), words_h.data(), words_h.size(), stream);
  cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> filter(bs.view());
  auto out_f = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, nq, n);
  range_search(res,
               range_search_params{},
               idx,
               raft::make_const_mdspan(qd.view()),
               raft::make_const_mdspan(rd_.view()),
               std::nullopt,
               out_f,
               filter);
  auto full           = rt::to_host_csr(res, out_f);
  const int64_t total = full.offsets.back();
  const int64_t small = total / 2;
  auto st             = raft::make_device_vector<range_status, int64_t>(res, nq);
  RAFT_CUDA_TRY(cudaMemsetAsync(nn.data_handle(), 0, sizeof(int64_t), stream.get()));
  range_search(res,
               range_search_params{},
               idx,
               raft::make_const_mdspan(qd.view()),
               raft::make_const_mdspan(rd_.view()),
               std::nullopt,
               offs.view(),
               raft::make_device_vector_view<int64_t, int64_t>(inds.data_handle(), small),
               std::nullopt,
               nn.view(),
               std::make_optional(st.view()),
               filter);
  std::vector<int64_t> o(nq + 1), ind(std::max<int64_t>(small, 1));
  std::vector<range_status> status(nq);
  raft::update_host(o.data(), offs.data_handle(), nq + 1, stream);
  raft::update_host(status.data(), st.data_handle(), nq, stream);
  raft::resource::sync_stream(res);
  // the rows within the capacity: written, or filled with -1 when the sink did not keep the row
  // whole (the slots of a row past the capacity are never written)
  for (int64_t q = 0; q < nq; q++) {
    if (o[q + 1] <= small && o[q + 1] > o[q]) {
      raft::update_host(ind.data() + o[q], inds.data_handle() + o[q], o[q + 1] - o[q], stream);
    }
  }
  raft::resource::sync_stream(res);
  EXPECT_EQ(o, full.offsets);
  int64_t written = 0;
  for (int64_t q = 0; q < nq; q++) {
    if (status[q] == range_status::complete && o[q + 1] > o[q]) {
      written++;
      for (int64_t i = o[q]; i < o[q + 1]; i++) {
        ASSERT_EQ(ind[i], full.indices[i]);
        ASSERT_TRUE(keep[ind[i]]);
      }
    } else if (o[q + 1] > o[q]) {
      EXPECT_EQ(status[q], range_status::overflow);
      if (o[q + 1] <= small) {
        for (int64_t i = o[q]; i < o[q + 1]; i++) {
          ASSERT_EQ(ind[i], -1);
        }
      }
    }
  }
  EXPECT_GT(written, 0);
}

/**
 * The per-query cap (max_k): every row holds min(count, max_k) in-range pairs of the uncapped
 * answer, sorted by index with the same distances; total_neighbors holds the exact counts (both
 * forms, with batch splits and re-runs in the owning one); the status is truncated past the cap;
 * a count-only call counts the capped rows; a cap above every answer gives the uncapped result.
 */
TEST(RangeIvfFlatSpecial, MaxK)
{
  raft::resources res;
  auto stream     = raft::resource::get_cuda_stream(res);
  const int64_t n = 6000, dim = 16, nq = 300;
  auto data    = make_values<float>(n, dim, false, 21);
  auto queries = make_values<float>(nq, dim, false, 22);
  auto dd      = raft::make_device_matrix<float, int64_t>(res, n, dim);
  auto dq      = raft::make_device_matrix<float, int64_t>(res, nq, dim);
  raft::update_device(dd.data_handle(), data.data(), data.size(), stream);
  raft::update_device(dq.data_handle(), queries.data(), queries.size(), stream);
  index_params ip;
  ip.n_lists    = 32;
  ip.metric     = DistanceType::L2Expanded;
  auto idx      = build(res, ip, raft::make_const_mdspan(dd.view()));
  const auto qv = raft::make_const_mdspan(dq.view());
  // a radius at which the answers range from a few pairs to several hundred
  std::vector<float> d2(n);
  for (int64_t r = 0; r < n; r++) {
    double v = 0;
    for (int64_t d = 0; d < dim; d++) {
      const double x = double(data[r * dim + d]) - queries[d];
      v += x * x;
    }
    d2[r] = float(v);
  }
  std::sort(d2.begin(), d2.end());
  const float radius = d2[n / 20];
  auto owning        = [&](const range_search_params& p) {
    auto out = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, nq, n);
    range_search(res, p, idx, qv, radius, std::nullopt, out);
    return rt::to_host_csr(res, out);
  };
  const auto full = owning(range_search_params{});
  int64_t largest = 0;
  for (int64_t q = 0; q < nq; q++) {
    largest = std::max(largest, full.offsets[q + 1] - full.offsets[q]);
  }
  ASSERT_GT(largest, 64);
  auto totals  = raft::make_device_vector<int64_t, int64_t>(res, nq);
  auto to_host = [&](const auto* d, int64_t m) {
    std::vector<std::remove_cv_t<std::remove_pointer_t<decltype(d)>>> h(m);
    raft::update_host(h.data(), d, m, stream);
    raft::resource::sync_stream(res);
    return h;
  };
  // a capped row: a subset of the uncapped one, of min(count, k) pairs, with the same distances
  auto check_rows = [&](const rt::host_csr& got, int64_t k) {
    for (int64_t q = 0; q < nq; q++) {
      const int64_t total = full.offsets[q + 1] - full.offsets[q];
      ASSERT_EQ(got.offsets[q + 1] - got.offsets[q], std::min(total, k)) << q;
      std::map<int64_t, float> want;
      for (int64_t i = full.offsets[q]; i < full.offsets[q + 1]; i++) {
        want[full.indices[i]] = full.distances[i];
      }
      for (int64_t i = got.offsets[q]; i < got.offsets[q + 1]; i++) {
        ASSERT_EQ(want.count(got.indices[i]), 1u) << q;
        EXPECT_EQ(got.distances[i], want[got.indices[i]]) << q;
        if (i > got.offsets[q]) { ASSERT_LT(got.indices[i - 1], got.indices[i]) << q; }
      }
    }
  };
  auto check_totals = [&]() {
    auto ht = to_host(totals.data_handle(), nq);
    for (int64_t q = 0; q < nq; q++) {
      ASSERT_EQ(ht[q], full.offsets[q + 1] - full.offsets[q]) << q;
    }
  };
  for (int64_t k : {int64_t{1}, int64_t{17}, int64_t{64}}) {
    SCOPED_TRACE(::testing::Message() << "max_k " << k);
    range_search_params p;
    p.max_k           = k;
    p.total_neighbors = totals.view();
    // owning form, and with a tiny capacity hint (ignored: the cap bounds the rows); its
    // statuses: truncated past the cap
    auto qs        = raft::make_device_vector<range_status, int64_t>(res, nq);
    p.query_status = qs.view();
    check_rows(owning(p), k);
    check_totals();
    {
      auto hs = to_host(qs.data_handle(), nq);
      for (int64_t q = 0; q < nq; q++) {
        const int64_t total = full.offsets[q + 1] - full.offsets[q];
        EXPECT_EQ(hs[q], total > k ? range_status::truncated : range_status::complete) << q;
      }
    }
    p.query_status  = {};
    p.capacity_hint = 1;
    check_rows(owning(p), k);
    check_totals();
    // caller-owned form with status: n_queries * k slots, then a count-only call
    const int64_t cap = nq * k;
    for (int64_t capacity : {cap, int64_t{0}}) {
      auto offs   = raft::make_device_vector<int64_t, int64_t>(res, nq + 1);
      auto inds   = raft::make_device_vector<int64_t, int64_t>(res, std::max<int64_t>(capacity, 1));
      auto dsts   = raft::make_device_vector<float, int64_t>(res, std::max<int64_t>(capacity, 1));
      auto nn     = raft::make_device_scalar<int64_t>(res, 0);
      auto status = raft::make_device_vector<range_status, int64_t>(res, nq);
      range_search(res,
                   p,
                   idx,
                   qv,
                   radius,
                   std::nullopt,
                   offs.view(),
                   raft::make_device_vector_view<int64_t, int64_t>(inds.data_handle(), capacity),
                   std::make_optional(
                     raft::make_device_vector_view<float, int64_t>(dsts.data_handle(), capacity)),
                   nn.view(),
                   std::make_optional(status.view()));
      check_totals();
      auto ho = to_host(offs.data_handle(), nq + 1);
      auto hs = to_host(status.data_handle(), nq);
      for (int64_t q = 0; q < nq; q++) {
        const int64_t total = full.offsets[q + 1] - full.offsets[q];
        ASSERT_EQ(ho[q + 1] - ho[q], std::min(total, k)) << q;
        if (capacity == 0) {
          EXPECT_EQ(hs[q], total == 0 ? range_status::complete : range_status::overflow) << q;
        } else {
          EXPECT_EQ(hs[q], total > k ? range_status::truncated : range_status::complete) << q;
        }
      }
      if (capacity > 0) {
        check_rows(
          rt::to_host_csr(res, offs.data_handle(), nq, inds.data_handle(), dsts.data_handle()), k);
      }
    }
  }
  // batch invariance: the second half of the queries searched alone gets the same counts
  {
    const int64_t h = nq / 2;
    range_search_params p;
    p.max_k           = 17;
    auto th           = raft::make_device_vector<int64_t, int64_t>(res, nq - h);
    p.total_neighbors = th.view();
    auto out = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, nq - h, n);
    range_search(
      res,
      p,
      idx,
      raft::make_device_matrix_view<const float, int64_t>(dq.data_handle() + h * dim, nq - h, dim),
      radius,
      std::nullopt,
      out);
    auto ht = to_host(th.data_handle(), nq - h);
    for (int64_t q = h; q < nq; q++) {
      EXPECT_EQ(ht[q - h], full.offsets[q + 1] - full.offsets[q]) << q;
    }
  }
  // a cap above every answer: the uncapped result, bit for bit
  range_search_params p;
  p.max_k = largest;
  rt::expect_identical(owning(p), full);
}

/**
 * The best pairs (range_select::best) against the brute-force top-k of the answer filtered at the
 * radius, and against the uncapped search ranked on the host, bit for bit: k = 1, 11, more than
 * any answer but one, and no cap; ties (every row twice in the data, so that pairs tie on their
 * distance bits and the cuts at odd k fall among them); a query whose answer is the whole dataset;
 * both forms (and a count-only call); exact counts and statuses; batch invariance; determinism; a
 * workspace too small to stage one call's pairs (the owning form searches queries again); L2 and
 * inner product.
 */
TEST(RangeIvfFlatSpecial, SelectBest)
{
  raft::resources res;
  auto stream     = raft::resource::get_cuda_stream(res);
  const int64_t n = 6000, dim = 16, nq = 200;
  for (auto metric : {DistanceType::L2Expanded, DistanceType::InnerProduct}) {
    SCOPED_TRACE(::testing::Message() << "metric " << int(metric));
    const bool sim = metric == DistanceType::InnerProduct;
    auto half      = make_values<float>(n / 2, dim, sim, 31);
    std::vector<float> data(half);
    data.insert(data.end(), half.begin(), half.end());  // row n / 2 + r is row r
    auto queries = make_queries<float>(data, n, dim, nq, sim, 32);
    std::copy(data.begin() + 7 * dim, data.begin() + 8 * dim, queries.begin());  // query 0: row 7
    auto dd = raft::make_device_matrix<float, int64_t>(res, n, dim);
    auto dq = raft::make_device_matrix<float, int64_t>(res, nq, dim);
    raft::update_device(dd.data_handle(), data.data(), data.size(), stream);
    raft::update_device(dq.data_handle(), queries.data(), queries.size(), stream);
    index_params ip;
    ip.n_lists                  = 32;
    ip.metric                   = metric;
    ip.kmeans_trainset_fraction = 1.0;
    auto idx                    = build(res, ip, raft::make_const_mdspan(dd.view()));
    std::vector<double> bounds;
    const auto dist = rt::brute_force_distances<float>(
      res, dd.data_handle(), n, dq.data_handle(), nq, dim, metric, &bounds);
    auto radii = rt::kth_radii(dist, n, nq, metric, 300);
    radii[1]   = sim ? -std::numeric_limits<float>::infinity()  // every row
                     : std::numeric_limits<float>::infinity();
    auto dr    = raft::make_device_vector<float, int64_t>(res, nq);
    raft::update_device(dr.data_handle(), radii.data(), nq, stream);
    auto owning = [&](raft::resources const& r, const range_search_params& p, int64_t q0) {
      const int64_t m = nq - q0;
      auto out        = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(r, m, n);
      range_search(
        r,
        p,
        idx,
        raft::make_device_matrix_view<const float, int64_t>(dq.data_handle() + q0 * dim, m, dim),
        raft::make_device_vector_view<const float, int64_t>(dr.data_handle() + q0, m),
        std::nullopt,
        out);
      return rt::to_host_csr(r, out);
    };
    const auto full = owning(res, range_search_params{}, 0);
    std::vector<int64_t> counts(nq);
    for (int64_t q = 0; q < nq; q++) {
      counts[q] = full.offsets[q + 1] - full.offsets[q];
    }
    ASSERT_EQ(counts[1], n);
    // query 0 is row 7: its best pairs are rows 7 and n / 2 + 7, tied
    {
      const auto ranked = rt::best_rows(full, 2, metric);
      ASSERT_EQ(ranked.offsets[1], 2);
      EXPECT_EQ(ranked.indices[0], 7);
      EXPECT_EQ(ranked.indices[1], n / 2 + 7);
      EXPECT_EQ(rt::best_rank(ranked.distances[0], metric),
                rt::best_rank(ranked.distances[1], metric));
    }
    auto totals = raft::make_device_vector<int64_t, int64_t>(res, nq);
    for (int64_t k : {int64_t{1}, int64_t{11}, int64_t{1000}, int64_t{0}}) {
      SCOPED_TRACE(::testing::Message() << "max_k " << k);
      range_search_params p;
      p.select          = cuvs::neighbors::range_select::best;
      p.max_k           = k;
      p.total_neighbors = totals.view();
      const auto want   = rt::best_rows(full, k, metric);
      const auto got    = owning(res, p, 0);
      rt::expect_identical(got, want);
      EXPECT_EQ(rt::check_best(got, counts, k, dist, bounds, n, metric, radii), 0);
      std::vector<int64_t> ht(nq);
      raft::update_host(ht.data(), totals.data_handle(), nq, stream);
      raft::resource::sync_stream(res);
      EXPECT_EQ(ht, counts);
      // ties at the cut: for odd k, a row cut between the two copies of a row
      if (k == 1 || k == 11) {
        int64_t split  = 0;
        const auto two = rt::best_rows(full, k + 1, metric);
        for (int64_t q = 0; q < nq; q++) {
          if (counts[q] > k && rt::best_rank(two.distances[two.offsets[q] + k - 1], metric) ==
                                 rt::best_rank(two.distances[two.offsets[q] + k], metric)) {
            split++;
          }
        }
        EXPECT_GT(split, nq / 4);
      }
      // determinism, and batch invariance: the second half of the queries alone
      rt::expect_identical(owning(res, p, 0), got);
      {
        const int64_t h    = nq / 2;
        auto p2            = p;
        p2.total_neighbors = {};
        auto part          = owning(res, p2, h);
        rt::host_csr tail;
        tail.offsets.push_back(0);
        for (int64_t q = h; q < nq; q++) {
          tail.indices.insert(tail.indices.end(),
                              got.indices.begin() + got.offsets[q],
                              got.indices.begin() + got.offsets[q + 1]);
          tail.distances.insert(tail.distances.end(),
                                got.distances.begin() + got.offsets[q],
                                got.distances.begin() + got.offsets[q + 1]);
          tail.offsets.push_back(int64_t(tail.indices.size()));
        }
        rt::expect_identical(part, tail);
      }
      // a workspace that cannot stage the pairs of one call: queries are searched again
      {
        raft::resources small;
        raft::resource::set_workspace_to_pool_resource(small, size_t{3} << 20);
        auto p2            = p;
        p2.total_neighbors = {};
        ASSERT_LT(int64_t(cuvs::neighbors::detail::range::best_staging_capacity(
                    small, std::numeric_limits<int64_t>::max())),
                  full.offsets[nq]);
        rt::expect_identical(owning(small, p2, 0), got);
      }
      if (k == 0) { continue; }
      // the caller-owned form: n_queries * max_k slots, then a count-only call
      for (int64_t capacity : {nq * k, int64_t{0}}) {
        auto offs = raft::make_device_vector<int64_t, int64_t>(res, nq + 1);
        auto inds = raft::make_device_vector<int64_t, int64_t>(res, std::max<int64_t>(capacity, 1));
        auto dsts = raft::make_device_vector<float, int64_t>(res, std::max<int64_t>(capacity, 1));
        auto nn   = raft::make_device_scalar<int64_t>(res, 0);
        auto status = raft::make_device_vector<range_status, int64_t>(res, nq);
        range_search(res,
                     p,
                     idx,
                     raft::make_const_mdspan(dq.view()),
                     raft::make_const_mdspan(dr.view()),
                     std::nullopt,
                     offs.view(),
                     raft::make_device_vector_view<int64_t, int64_t>(inds.data_handle(), capacity),
                     std::make_optional(
                       raft::make_device_vector_view<float, int64_t>(dsts.data_handle(), capacity)),
                     nn.view(),
                     std::make_optional(status.view()));
        std::vector<range_status> hs(nq);
        std::vector<int64_t> ho(nq + 1);
        raft::update_host(hs.data(), status.data_handle(), nq, stream);
        raft::update_host(ho.data(), offs.data_handle(), nq + 1, stream);
        raft::resource::sync_stream(res);
        EXPECT_EQ(ho, want.offsets);
        for (int64_t q = 0; q < nq; q++) {
          const auto expected =
            capacity == 0   ? (counts[q] == 0 ? range_status::complete : range_status::overflow)
            : counts[q] > k ? range_status::truncated
                            : range_status::complete;
          EXPECT_EQ(hs[q], expected) << q;
        }
        if (capacity > 0) {
          rt::expect_identical(
            rt::to_host_csr(res, offs.data_handle(), nq, inds.data_handle(), dsts.data_handle()),
            want);
        }
      }
    }
  }
}

/**
 * range_select::best under a cap with a query whose answer is more pairs than one call can stage
 * (the whole dataset): the owning form searches it again with the bound of the pairs its first
 * call kept, which stages only the pairs that can be among its best, and returns the uncapped
 * answer ranked, with exact counts. Without a cap such a row is still an error.
 */
TEST(RangeIvfFlatSpecial, SelectBestHeavyQueryInSmallWorkspace)
{
  raft::resources res;
  auto stream     = raft::resource::get_cuda_stream(res);
  const int64_t n = 20000, dim = 8, nq = 20;
  auto data    = make_values<float>(n, dim, false, 41);
  auto queries = make_queries<float>(data, n, dim, nq, false, 42);
  auto dd      = raft::make_device_matrix<float, int64_t>(res, n, dim);
  auto dq      = raft::make_device_matrix<float, int64_t>(res, nq, dim);
  raft::update_device(dd.data_handle(), data.data(), data.size(), stream);
  raft::update_device(dq.data_handle(), queries.data(), queries.size(), stream);
  index_params ip;
  ip.n_lists                  = 16;
  ip.metric                   = DistanceType::L2Expanded;
  ip.kmeans_trainset_fraction = 1.0;
  auto idx                    = build(res, ip, raft::make_const_mdspan(dd.view()));
  const auto dist             = rt::brute_force_distances<float>(
    res, dd.data_handle(), n, dq.data_handle(), nq, dim, DistanceType::L2Expanded);
  auto radii = rt::kth_radii(dist, n, nq, DistanceType::L2Expanded, 30);
  radii[0]   = std::numeric_limits<float>::infinity();
  auto dr    = raft::make_device_vector<float, int64_t>(res, nq);
  raft::update_device(dr.data_handle(), radii.data(), nq, stream);
  auto owning = [&](raft::resources const& r, const range_search_params& p) {
    auto out = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(r, nq, n);
    range_search(r,
                 p,
                 idx,
                 raft::make_const_mdspan(dq.view()),
                 raft::make_const_mdspan(dr.view()),
                 std::nullopt,
                 out);
    return rt::to_host_csr(r, out);
  };
  const auto full = owning(res, range_search_params{});
  ASSERT_EQ(full.offsets[1], n);
  raft::resources small;
  raft::resource::set_workspace_to_pool_resource(small, size_t{1} << 20);
  ASSERT_LT(int64_t(cuvs::neighbors::detail::range::best_staging_capacity(
              small, std::numeric_limits<int64_t>::max())),
            n);
  auto totals = raft::make_device_vector<int64_t, int64_t>(res, nq);
  for (int64_t k : {int64_t{1}, int64_t{10}}) {
    SCOPED_TRACE(::testing::Message() << "max_k " << k);
    range_search_params p;
    p.select          = cuvs::neighbors::range_select::best;
    p.max_k           = k;
    p.total_neighbors = totals.view();
    rt::expect_identical(owning(small, p), rt::best_rows(full, k, DistanceType::L2Expanded));
    std::vector<int64_t> ht(nq);
    raft::update_host(ht.data(), totals.data_handle(), nq, stream);
    raft::resource::sync_stream(res);
    for (int64_t q = 0; q < nq; q++) {
      EXPECT_EQ(ht[q], full.offsets[q + 1] - full.offsets[q]) << q;
    }
  }
  range_search_params p;
  p.select = cuvs::neighbors::range_select::best;
  EXPECT_THROW(owning(small, p), raft::logic_error);
}

/**
 * The owning form's memory when it searches queries again: the current device resource holds
 * only the result (8 bytes per row offset and 12 per pair), and the workspace peak is at most that
 * of a search whose first call holds every row (the answer's pairs as the capacity hint), plus
 * what a later call gathers for the queries it searches again (their indices, queries and radii)
 * and their bounds. The rows are the same, bit for bit.
 */
TEST(RangeIvfFlatSpecial, OwningReRunMemory)
{
  raft::resources res;
  auto stream     = raft::resource::get_cuda_stream(res);
  const int64_t n = 20000, dim = 32, nq = 200;
  auto data_h    = make_values<float>(n, dim, false, 21);
  auto queries_h = make_queries<float>(data_h, n, dim, nq, false, 22);
  auto data      = raft::make_device_matrix<float, int64_t>(res, n, dim);
  auto q         = raft::make_device_matrix<float, int64_t>(res, nq, dim);
  raft::update_device(data.data_handle(), data_h.data(), data_h.size(), stream);
  raft::update_device(q.data_handle(), queries_h.data(), queries_h.size(), stream);
  index_params ip;
  ip.n_lists      = 64;
  ip.metric       = DistanceType::L2Expanded;
  const auto idx  = build(res, ip, raft::make_const_mdspan(data.view()));
  const auto dist = rt::brute_force_distances<float>(
    res, data.data_handle(), n, q.data_handle(), nq, dim, DistanceType::L2Expanded);
  const auto radii = rt::kth_radii(dist, n, nq, DistanceType::L2Expanded, 300);
  auto dr          = raft::make_device_vector<float, int64_t>(res, nq);
  raft::update_device(dr.data_handle(), radii.data(), nq, stream);
  raft::resource::sync_stream(res);
  const auto qv = raft::make_const_mdspan(q.view());
  const auto rv = raft::make_const_mdspan(dr.view());
  for (bool best : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "best " << best);
    range_search_params p;
    if (best) { p.select = cuvs::neighbors::range_select::best; }
    rt::host_csr rows;
    auto search = [&](int64_t hint) {
      p.capacity_hint = hint;
      return rt::peak_memory(
        [&](raft::resources const& r) {
          auto out = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(r, nq, n);
          range_search(r, p, idx, qv, rv, std::nullopt, out);
          rows = rt::to_host_csr(r, out);
        },
        size_t{256} << 20);
    };
    search(0);
    const auto full   = rows;
    const int64_t nnz = full.offsets[nq];
    ASSERT_GT(nnz, 100 * nq);  // a first call of 100 slots: nearly every query is searched again
    const auto [device_one, workspace_one] = search(nnz);
    rt::expect_identical(rows, full);
    const auto [device_again, workspace_again] = search(100);
    rt::expect_identical(rows, full);
    const int64_t result = 8 * (nq + 1) + 12 * nnz;
    EXPECT_LE(device_one, result);
    EXPECT_LE(device_again, result);
    EXPECT_LE(workspace_again, workspace_one + nq * (8 + 4 * dim + 4 + 8));
  }
}

/**
 * The finalization's radix sort (calls of at least kRadixMinQueries queries staging at least
 * kRadixMinPairs pairs, with room for its second buffer) in a workspace whose staging holds only
 * part of the answer: the owning form searches the queries that do not fit again, in calls that fit
 * (each finalized by the radix sort or the buckets, by its staging), and returns the answer of a
 * call with room to spare, bit for bit (rows sorted by index, distances).
 */
TEST(RangeIvfFlatSpecial, RadixFinalizeInSmallWorkspace)
{
  namespace rd = cuvs::neighbors::detail::range;
  raft::resources res;
  auto stream     = raft::resource::get_cuda_stream(res);
  const int64_t n = 200000, dim = 8, nq = std::max<int64_t>(64, 2 * rd::kRadixMinQueries);
  auto data    = make_values<float>(n, dim, false, 51);
  auto queries = make_queries<float>(data, n, dim, nq, false, 52);
  auto dd      = raft::make_device_matrix<float, int64_t>(res, n, dim);
  auto dq      = raft::make_device_matrix<float, int64_t>(res, nq, dim);
  raft::update_device(dd.data_handle(), data.data(), data.size(), stream);
  raft::update_device(dq.data_handle(), queries.data(), queries.size(), stream);
  index_params ip;
  ip.n_lists                  = 32;
  ip.metric                   = DistanceType::L2Expanded;
  ip.kmeans_trainset_fraction = 1.0;
  auto idx                    = build(res, ip, raft::make_const_mdspan(dd.view()));
  const auto dist             = rt::brute_force_distances<float>(
    res, dd.data_handle(), n, dq.data_handle(), nq, dim, DistanceType::L2Expanded);
  const auto radii = rt::kth_radii(dist, n, nq, DistanceType::L2Expanded, 12000);
  auto dr          = raft::make_device_vector<float, int64_t>(res, nq);
  raft::update_device(dr.data_handle(), radii.data(), nq, stream);
  auto owning = [&](raft::resources const& r) {
    auto out = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(r, nq, n);
    range_search(r,
                 range_search_params{},
                 idx,
                 raft::make_const_mdspan(dq.view()),
                 raft::make_const_mdspan(dr.view()),
                 std::nullopt,
                 out);
    return rt::to_host_csr(r, out);
  };
  const auto full     = owning(res);
  const int64_t pairs = full.offsets[nq];
  raft::resources small;
  raft::resource::set_workspace_to_pool_resource(small, size_t{24} << 20);
  const auto budget =
    static_cast<int64_t>(rd::staging_capacity(small, std::numeric_limits<int64_t>::max()));
  ASSERT_GE(budget, rd::kRadixMinPairs);
  ASSERT_LT(budget, pairs);
  rt::expect_identical(owning(small), full);
}

}  // namespace cuvs::neighbors::ivf_flat
