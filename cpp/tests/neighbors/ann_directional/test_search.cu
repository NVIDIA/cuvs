/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../cagra_padded_build_helpers.cuh"

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/directional.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/memory_type.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <type_traits>
#include <vector>

namespace cuvs::neighbors::experimental::directional {

using cuvs::distance::DistanceType;

struct DirectionalSearchInputs {
  int64_t n_rows;
  int64_t dim;
  int64_t graph_degree;
  uint32_t k_ranks;
  DistanceType metric;
  bool from_cagra;
  uint32_t k;
  uint32_t beam_width;
  uint32_t rerank;
  float adaptive_gamma;
  double min_recall;
  raft::memory_type memory = raft::memory_type::device;
};

inline auto operator<<(std::ostream& os, const DirectionalSearchInputs& p) -> std::ostream&
{
  os << "{n_rows=" << p.n_rows << ", dim=" << p.dim << ", graph_degree=" << p.graph_degree
     << ", k_ranks=" << p.k_ranks << ", metric=" << static_cast<int>(p.metric)
     << ", from_cagra=" << p.from_cagra << ", k=" << p.k << ", beam_width=" << p.beam_width
     << ", rerank=" << p.rerank << ", adaptive_gamma=" << p.adaptive_gamma
     << ", min_recall=" << p.min_recall
     << ", memory=" << (p.memory == raft::memory_type::pinned ? "pinned" : "device") << "}";
  return os;
}

namespace {

template <typename T>
auto to_f(T x) -> float
{
  if constexpr (std::is_same_v<T, half>) {
    return __half2float(x);
  } else {
    return static_cast<float>(x);
  }
}

template <typename T>
auto from_f(float x) -> T
{
  if constexpr (std::is_same_v<T, half>) {
    return __float2half(x);
  } else {
    return static_cast<T>(x);
  }
}

/** "Smaller is closer" distance on the host. */
auto host_dist(const float* a, const float* b, int64_t dim, bool ip) -> double
{
  double s = 0;
  for (int64_t j = 0; j < dim; ++j) {
    if (ip) {
      s -= double(a[j]) * b[j];
    } else {
      const double d = double(a[j]) - b[j];
      s += d * d;
    }
  }
  return s;
}

/** The k closest rows of x to each query, by "smaller is closer" distance. */
auto host_knn(const std::vector<float>& x,
              int64_t n,
              const std::vector<float>& q,
              int64_t nq,
              int64_t dim,
              int64_t k,
              bool ip,
              bool exclude_self) -> std::vector<uint32_t>
{
  std::vector<uint32_t> out(nq * k);
  std::vector<std::pair<double, uint32_t>> cand(n);
  for (int64_t i = 0; i < nq; ++i) {
    for (int64_t j = 0; j < n; ++j) {
      const double d = (exclude_self && i == j) ? std::numeric_limits<double>::infinity()
                                                : host_dist(&q[i * dim], &x[j * dim], dim, ip);
      cand[j]        = {d, static_cast<uint32_t>(j)};
    }
    std::partial_sort(cand.begin(), cand.begin() + k, cand.end());
    for (int64_t e = 0; e < k; ++e) {
      out[i * k + e] = cand[e].second;
    }
  }
  return out;
}

}  // namespace

template <typename T>
class DirectionalSearchTest : public ::testing::TestWithParam<DirectionalSearchInputs> {
 public:
  DirectionalSearchTest()
    : ps_(GetParam()),
      stream_(raft::resource::get_cuda_stream(res_).get()),
      data_(0, stream_),
      queries_(0, stream_)
  {
  }

 protected:
  static constexpr int64_t kQueries = 200;
  static constexpr int64_t kLatent  = 8;

  /**
   * Points near an 8-dimensional subspace, so that graph search is well posed. Normalized for
   * inner product, which then ranks like L2.
   */
  auto make_points(std::mt19937& rng, const std::vector<float>& basis, int64_t n)
    -> std::vector<float>
  {
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> out(n * ps_.dim);
    std::vector<float> z(kLatent);
    for (int64_t i = 0; i < n; ++i) {
      for (auto& v : z) {
        v = normal(rng);
      }
      double norm = 0;
      for (int64_t j = 0; j < ps_.dim; ++j) {
        float v = 0.1f * normal(rng);
        for (int64_t l = 0; l < kLatent; ++l) {
          v += basis[l * ps_.dim + j] * z[l];
        }
        out[i * ps_.dim + j] = v;
        norm += double(v) * v;
      }
      if (ps_.metric == DistanceType::InnerProduct) {
        const float inv = static_cast<float>(1.0 / std::sqrt(norm));
        for (int64_t j = 0; j < ps_.dim; ++j) {
          out[i * ps_.dim + j] *= inv;
        }
      }
    }
    // Round to T, so that the host sees the values the device sees.
    for (auto& v : out) {
      v = to_f(from_f<T>(v));
    }
    return out;
  }

  void SetUp() override
  {
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> basis(kLatent * ps_.dim);
    for (auto& v : basis) {
      v = normal(rng);
    }
    data_f_    = make_points(rng, basis, ps_.n_rows);
    queries_f_ = make_points(rng, basis, kQueries);
    upload(data_f_, data_);
    upload(queries_f_, queries_);
    raft::resource::sync_stream(res_);
  }

  void upload(const std::vector<float>& src, rmm::device_uvector<T>& dst)
  {
    std::vector<T> h(src.size());
    std::transform(src.begin(), src.end(), h.begin(), [](float v) { return from_f<T>(v); });
    dst.resize(h.size(), stream_);
    raft::update_device(dst.data(), h.data(), h.size(), stream_);
    raft::resource::sync_stream(res_);
  }

  auto build_index() -> index<T, uint32_t>
  {
    index_params params;
    params.metric      = ps_.metric;
    params.k_ranks     = ps_.k_ranks;
    params.memory_type = ps_.memory;
    auto dataset =
      raft::make_device_matrix_view<const T, int64_t>(data_.data(), ps_.n_rows, ps_.dim);
    if (ps_.from_cagra) {
      cuvs::neighbors::cagra::index_params cp;
      cp.metric                    = ps_.metric;
      cp.graph_degree              = ps_.graph_degree;
      cp.intermediate_graph_degree = 2 * ps_.graph_degree;
      cuvs::neighbors::test::padded_device_matrix_for_cagra<T> padded(res_, dataset);
      auto cagra_index = cuvs::neighbors::cagra::build(res_, cp, padded.view);
      cagra_index =
        cuvs::neighbors::cagra::update_dataset(res_, std::move(cagra_index), padded.view);
      return build(res_, params, cagra_index);
    }
    // Exact kNN graph by L2 (for IP the data is normalized, so the graphs agree).
    const auto graph_h =
      host_knn(data_f_, ps_.n_rows, data_f_, ps_.n_rows, ps_.dim, ps_.graph_degree, false, true);
    rmm::device_uvector<uint32_t> graph(graph_h.size(), stream_);
    raft::update_device(graph.data(), graph_h.data(), graph_h.size(), stream_);
    return build(res_,
                 params,
                 raft::make_device_matrix_view<const uint32_t, int64_t>(
                   graph.data(), ps_.n_rows, ps_.graph_degree),
                 dataset);
  }

  struct results {
    std::vector<uint32_t> ids;
    std::vector<float> dists;
  };

  auto run_search(const index<T, uint32_t>& idx, const search_params& sp, uint32_t k) -> results
  {
    rmm::device_uvector<uint32_t> ids(kQueries * k, stream_);
    rmm::device_uvector<float> dists(kQueries * k, stream_);
    search(res_,
           sp,
           idx,
           raft::make_device_matrix_view<const T, int64_t>(queries_.data(), kQueries, ps_.dim),
           raft::make_device_matrix_view<uint32_t, int64_t>(ids.data(), kQueries, k),
           raft::make_device_matrix_view<float, int64_t>(dists.data(), kQueries, k));
    results r{std::vector<uint32_t>(ids.size()), std::vector<float>(dists.size())};
    raft::update_host(r.ids.data(), ids.data(), ids.size(), stream_);
    raft::update_host(r.dists.data(), dists.data(), dists.size(), stream_);
    raft::resource::sync_stream(res_);
    return r;
  }

  auto default_params() const -> search_params
  {
    search_params sp;
    sp.beam_width     = ps_.beam_width;
    sp.rerank         = ps_.rerank;
    sp.adaptive_gamma = ps_.adaptive_gamma;
    return sp;
  }

  void test_search()
  {
    const bool ip    = ps_.metric == DistanceType::InnerProduct;
    const int64_t k  = ps_.k;
    const auto idx   = build_index();
    const auto res   = run_search(idx, default_params(), ps_.k);
    const auto truth = host_knn(data_f_, ps_.n_rows, queries_f_, kQueries, ps_.dim, k, ip, false);
    // cuBLAS may run the matmul rotation in TF32; half data is rotated and rounded again.
    const double tol = std::is_same_v<T, half> ? 2e-2 : 5e-3;

    int64_t hits = 0;
    for (int64_t q = 0; q < kQueries; ++q) {
      std::set<uint32_t> seen;
      for (int64_t e = 0; e < k; ++e) {
        const uint32_t id = res.ids[q * k + e];
        ASSERT_LT(static_cast<int64_t>(id), ps_.n_rows) << "query " << q << " rank " << e;
        ASSERT_TRUE(seen.insert(id).second) << "duplicate " << id << " in query " << q;

        // Returned distances are exact, in the original space.
        const double exact =
          host_dist(&queries_f_[q * ps_.dim], &data_f_[id * ps_.dim], ps_.dim, ip);
        const double got = ip ? -double(res.dists[q * k + e]) : double(res.dists[q * k + e]);
        ASSERT_NEAR(got, exact, tol * (std::abs(exact) + 1.0)) << "query " << q << " id " << id;
        if (e > 0) {
          const float prev = res.dists[q * k + e - 1];
          const float cur  = res.dists[q * k + e];
          if (ip) {
            ASSERT_GE(prev, cur) << "query " << q;
          } else {
            ASSERT_LE(prev, cur) << "query " << q;
          }
        }
      }
      for (int64_t e = 0; e < k; ++e) {
        hits += seen.count(truth[q * k + e]);
      }
    }
    const double recall = double(hits) / double(kQueries * k);
    std::cout << "Recall = " << recall << std::endl;
    EXPECT_GE(recall, ps_.min_recall);
  }

  /** Searches that must give identical results, and the effect of max_iterations. */
  void test_consistency()
  {
    const auto idx = build_index();
    const auto sp  = default_params();
    const auto ref = run_search(idx, sp, ps_.k);

    // The kernel is deterministic.
    EXPECT_EQ(run_search(idx, sp, ps_.k).ids, ref.ids);

    // The same index in the other memory gives the same results.
    {
      std::stringstream ss;
      serialize(res_, ss, idx);
      const auto other = ps_.memory == raft::memory_type::pinned ? raft::memory_type::device
                                                                 : raft::memory_type::pinned;
      index<T, uint32_t> moved(res_);
      deserialize(res_, ss, &moved, other);
      ASSERT_EQ(moved.memory_type(), other);
      const auto got = run_search(moved, sp, ps_.k);
      EXPECT_EQ(got.ids, ref.ids);
      EXPECT_EQ(got.dists, ref.dists);
    }

    // A huge gamma never stops the search early.
    auto sp_gamma           = sp;
    sp_gamma.adaptive_gamma = 1e6f;
    EXPECT_EQ(run_search(idx, sp_gamma, ps_.k).ids, ref.ids);

    // One iteration expands only the entry point.
    auto sp_one           = sp;
    sp_one.rerank         = 0;
    sp_one.max_iterations = 1;
    const auto one        = run_search(idx, sp_one, ps_.k);
    for (int64_t q = 0; q < kQueries; ++q) {
      EXPECT_EQ(one.ids[q * ps_.k], idx.medoid()) << "query " << q;
      for (uint32_t e = 1; e < ps_.k; ++e) {
        EXPECT_EQ(one.ids[q * ps_.k + e], std::numeric_limits<uint32_t>::max());
      }
    }
  }

  void test_invalid()
  {
    const auto idx = build_index();
    rmm::device_uvector<uint32_t> ids(kQueries * 16, stream_);
    rmm::device_uvector<float> dists(kQueries * 16, stream_);
    auto qv = raft::make_device_matrix_view<const T, int64_t>(queries_.data(), kQueries, ps_.dim);
    auto iv = raft::make_device_matrix_view<uint32_t, int64_t>(ids.data(), kQueries, 16);
    auto dv = raft::make_device_matrix_view<float, int64_t>(dists.data(), kQueries, 16);

    search_params sp;
    sp.beam_width = 8;  // < k
    EXPECT_THROW(search(res_, sp, idx, qv, iv, dv), raft::logic_error);
    sp.beam_width = 1000;
    sp.rerank     = 100;  // beam_width + rerank > 1024
    EXPECT_THROW(search(res_, sp, idx, qv, iv, dv), raft::logic_error);
    sp.beam_width = 64;
    sp.rerank     = 0;
    auto bad_q =
      raft::make_device_matrix_view<const T, int64_t>(queries_.data(), kQueries / 2, ps_.dim * 2);
    EXPECT_THROW(search(res_, sp, idx, bad_q, iv, dv), raft::logic_error);
  }

  raft::resources res_;
  DirectionalSearchInputs ps_;
  cudaStream_t stream_;
  std::vector<float> data_f_;
  std::vector<float> queries_f_;
  rmm::device_uvector<T> data_;
  rmm::device_uvector<T> queries_;
};

inline auto search_inputs() -> std::vector<DirectionalSearchInputs>
{
  constexpr auto L2 = DistanceType::L2Expanded;
  constexpr auto IP = DistanceType::InnerProduct;
  // n_rows, dim, degree, k_ranks, metric, from_cagra, k, beam, rerank, gamma, min_recall
  return {
    {3000, 64, 32, 8, L2, false, 10, 64, 0, -1.0f, 0.8},
    {3000, 64, 32, 8, L2, false, 10, 128, 0, -1.0f, 0.9},
    {3000, 64, 64, 16, L2, false, 10, 128, 32, -1.0f, 0.9},
    {3000, 100, 32, 4, L2, false, 10, 128, 16, -1.0f, 0.85},
    {3000, 300, 64, 32, L2, false, 10, 128, 0, -1.0f, 0.85},
    // k_ranks 0 picks 32 for 300 dimensions: same as the case above.
    {3000, 300, 64, 0, L2, false, 10, 128, 0, -1.0f, 0.85},
    // rq_dim > padded_dim
    {3000, 24, 32, 8, L2, false, 10, 64, 0, -1.0f, 0.85},
    {3000, 64, 32, 8, IP, false, 10, 128, 16, -1.0f, 0.85},
    {3000, 64, 32, 8, L2, false, 10, 256, 0, 1.0f, 0.85},
    {3000, 64, 32, 8, L2, false, 100, 256, 64, -1.0f, 0.85},
    {3000, 64, 64, 8, L2, true, 10, 128, 16, -1.0f, 0.85},
    {3000, 64, 32, 8, IP, true, 10, 128, 16, -1.0f, 0.8},
    // Index in pinned host memory.
    {3000, 64, 64, 16, L2, false, 10, 128, 32, -1.0f, 0.9, raft::memory_type::pinned},
    {3000, 300, 32, 32, IP, true, 10, 128, 16, -1.0f, 0.8, raft::memory_type::pinned},
  };
}

inline auto consistency_inputs() -> std::vector<DirectionalSearchInputs>
{
  constexpr auto L2     = DistanceType::L2Expanded;
  constexpr auto IP     = DistanceType::InnerProduct;
  constexpr auto pinned = raft::memory_type::pinned;
  return {
    {2000, 64, 32, 8, L2, false, 10, 64, 16, -1.0f, 0.0},
    {2000, 64, 64, 16, IP, false, 10, 64, 0, -1.0f, 0.0},
    {2000, 64, 32, 8, L2, false, 10, 64, 16, -1.0f, 0.0, pinned},
  };
}

using DirectionalSearchTestF      = DirectionalSearchTest<float>;
using DirectionalSearchTestH      = DirectionalSearchTest<half>;
using DirectionalConsistencyTestF = DirectionalSearchTest<float>;
using DirectionalConsistencyTestH = DirectionalSearchTest<half>;

TEST_P(DirectionalSearchTestF, Search) { this->test_search(); }
TEST_P(DirectionalSearchTestH, Search) { this->test_search(); }
TEST_P(DirectionalConsistencyTestF, Consistency) { this->test_consistency(); }
TEST_P(DirectionalConsistencyTestH, Consistency) { this->test_consistency(); }
TEST_P(DirectionalConsistencyTestF, InvalidParams) { this->test_invalid(); }

INSTANTIATE_TEST_CASE_P(Directional, DirectionalSearchTestF, ::testing::ValuesIn(search_inputs()));
INSTANTIATE_TEST_CASE_P(Directional, DirectionalSearchTestH, ::testing::ValuesIn(search_inputs()));
INSTANTIATE_TEST_CASE_P(Directional,
                        DirectionalConsistencyTestF,
                        ::testing::ValuesIn(consistency_inputs()));
INSTANTIATE_TEST_CASE_P(Directional,
                        DirectionalConsistencyTestH,
                        ::testing::ValuesIn(consistency_inputs()));

}  // namespace cuvs::neighbors::experimental::directional
