/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../cagra_padded_build_helpers.cuh"

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/directional.hpp>
#include <cuvs/preprocessing/quantize/rabitq.hpp>

#include <raft/core/device_mdarray.hpp>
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
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <type_traits>
#include <vector>

namespace cuvs::neighbors::experimental::directional {

namespace rabitq = cuvs::preprocessing::quantize::rabitq;
using cuvs::distance::DistanceType;

struct DirectionalInputs {
  int64_t n_rows;
  int64_t dim;
  int64_t graph_degree;
  uint32_t k_ranks;
  DistanceType metric;
  rabitq::rotator_kind rotator;
  bool from_cagra;
  raft::memory_type memory = raft::memory_type::device;
};

inline auto operator<<(std::ostream& os, const DirectionalInputs& p) -> std::ostream&
{
  os << "{n_rows=" << p.n_rows << ", dim=" << p.dim << ", graph_degree=" << p.graph_degree
     << ", k_ranks=" << p.k_ranks << ", metric=" << static_cast<int>(p.metric)
     << ", rotator=" << (p.rotator == rabitq::rotator_kind::fht_kac ? "fht_kac" : "matmul")
     << ", from_cagra=" << p.from_cagra
     << ", memory=" << (p.memory == raft::memory_type::pinned ? "pinned" : "device") << "}";
  return os;
}

namespace {

/** Whether every array of the index lives where the index says it does. */
template <typename T>
auto arrays_in(const index<T, uint32_t>& idx, raft::memory_type mt) -> bool
{
  const cudaMemoryType want =
    mt == raft::memory_type::pinned ? cudaMemoryTypeHost : cudaMemoryTypeDevice;
  for (const void* p : {static_cast<const void*>(idx.rotated_dataset().data_handle()),
                        static_cast<const void*>(idx.graph().data_handle()),
                        static_cast<const void*>(idx.edge_codes().data_handle()),
                        static_cast<const void*>(idx.edge_rescale().data_handle()),
                        static_cast<const void*>(idx.edge_mag_sq().data_handle())}) {
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, p) != cudaSuccess || attr.type != want) { return false; }
  }
  return true;
}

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

auto bf16_to_f(uint16_t bits) -> float
{
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

template <typename T>
auto copy_to_host(raft::resources const& res, const T* src, size_t n) -> std::vector<T>
{
  std::vector<T> out(n);
  raft::update_host(out.data(), src, n, raft::resource::get_cuda_stream(res).get());
  raft::resource::sync_stream(res);
  return out;
}

/** Exact kNN graph (by L2) of x, excluding each node itself. */
auto host_knn_graph(const std::vector<float>& x, int64_t n, int64_t dim, int64_t degree)
  -> std::vector<uint32_t>
{
  std::vector<uint32_t> graph(n * degree);
  std::vector<std::pair<float, uint32_t>> cand(n);
  for (int64_t i = 0; i < n; ++i) {
    for (int64_t j = 0; j < n; ++j) {
      float d = 0.0f;
      for (int64_t k = 0; k < dim; ++k) {
        const float t = x[i * dim + k] - x[j * dim + k];
        d += t * t;
      }
      cand[j] = {j == i ? std::numeric_limits<float>::infinity() : d, static_cast<uint32_t>(j)};
    }
    std::partial_sort(cand.begin(), cand.begin() + degree, cand.end());
    for (int64_t e = 0; e < degree; ++e) {
      graph[i * degree + e] = cand[e].second;
    }
  }
  return graph;
}

}  // namespace

template <typename T>
class DirectionalBuildTest : public ::testing::TestWithParam<DirectionalInputs> {
 public:
  DirectionalBuildTest()
    : ps_(GetParam()), stream_(raft::resource::get_cuda_stream(res_).get()), data_(0, stream_)
  {
  }

 protected:
  void SetUp() override
  {
    std::mt19937 rng(42);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    data_f_.resize(ps_.n_rows * ps_.dim);
    for (auto& v : data_f_) {
      v = normal(rng);
    }
    // Round to T once, so that the host reference sees exactly what the device sees.
    data_h_.resize(data_f_.size());
    for (size_t i = 0; i < data_f_.size(); ++i) {
      data_h_[i] = from_f<T>(data_f_[i]);
      data_f_[i] = to_f(data_h_[i]);
    }
    data_.resize(data_h_.size(), stream_);
    raft::update_device(data_.data(), data_h_.data(), data_h_.size(), stream_);

    queries_f_.resize(kQueries * ps_.dim);
    for (auto& v : queries_f_) {
      v = normal(rng);
    }
    raft::resource::sync_stream(res_);
  }

  auto dataset_view() const
  {
    return raft::make_device_matrix_view<const T, int64_t>(data_.data(), ps_.n_rows, ps_.dim);
  }

  auto make_params() const -> index_params
  {
    index_params params;
    params.metric         = ps_.metric;
    params.k_ranks        = ps_.k_ranks;
    params.rotator        = ps_.rotator;
    params.max_batch_size = 300;  // several batches, the last one partial
    params.memory_type    = ps_.memory;
    return params;
  }

  /** Builds the index and returns the graph it was built from. */
  auto build_index(index<T, uint32_t>& out) -> std::vector<uint32_t>
  {
    auto params = make_params();
    if (ps_.from_cagra) {
      cuvs::neighbors::cagra::index_params cp;
      cp.metric                    = ps_.metric;
      cp.graph_degree              = ps_.graph_degree;
      cp.intermediate_graph_degree = 2 * ps_.graph_degree;
      cuvs::neighbors::test::padded_device_matrix_for_cagra<T> padded(res_, dataset_view());
      auto cagra_index = cuvs::neighbors::cagra::build(res_, cp, padded.view);
      cagra_index =
        cuvs::neighbors::cagra::update_dataset(res_, std::move(cagra_index), padded.view);
      out = build(res_, params, cagra_index);
      return copy_to_host(res_, cagra_index.graph().data_handle(), ps_.n_rows * ps_.graph_degree);
    }
    auto graph_h = host_knn_graph(data_f_, ps_.n_rows, ps_.dim, ps_.graph_degree);
    rmm::device_uvector<uint32_t> graph(graph_h.size(), stream_);
    raft::update_device(graph.data(), graph_h.data(), graph_h.size(), stream_);
    out = build(res_,
                params,
                raft::make_device_matrix_view<const uint32_t, int64_t>(
                  graph.data(), ps_.n_rows, ps_.graph_degree),
                dataset_view());
    return graph_h;
  }

  /** Rotates the queries with the index's rotator, on the device. */
  auto rotate_queries(const index<T, uint32_t>& idx) -> std::vector<float>
  {
    const int64_t pd = idx.padded_dim();
    std::vector<float> padded(kQueries * pd, 0.0f);
    for (int64_t q = 0; q < kQueries; ++q) {
      std::copy_n(&queries_f_[q * ps_.dim], ps_.dim, &padded[q * pd]);
    }
    rmm::device_uvector<float> in(padded.size(), stream_);
    rmm::device_uvector<float> out(padded.size(), stream_);
    raft::update_device(in.data(), padded.data(), padded.size(), stream_);
    rabitq::rotate(res_,
                   idx.rotator(),
                   raft::make_device_matrix_view<const float, int64_t>(in.data(), kQueries, pd),
                   raft::make_device_matrix_view<float, int64_t>(out.data(), kQueries, pd));
    return copy_to_host(res_, out.data(), out.size());
  }

  void test_build()
  {
    index<T, uint32_t> idx(res_);
    const auto graph_in = build_index(idx);

    const int64_t n   = ps_.n_rows;
    const int64_t deg = ps_.graph_degree;
    const int64_t pd  = (ps_.dim + 31) / 32 * 32;
    // k_ranks 0 picks 16 for up to 128 dimensions and 32 above.
    const uint32_t k_ranks = ps_.k_ranks != 0 ? ps_.k_ranks : (ps_.dim <= 128 ? 16 : 32);
    const int64_t rq_dim   = 8 * k_ranks;
    const int64_t words    = rq_dim / 32;
    const int64_t coded    = std::min(rq_dim, pd);
    // cuBLAS may run the matmul rotation in TF32.
    const float tol = std::is_same_v<T, half> ? 2e-2f : 5e-3f;

    ASSERT_EQ(static_cast<int64_t>(idx.size()), n);
    ASSERT_EQ(static_cast<int64_t>(idx.dim()), ps_.dim);
    ASSERT_EQ(static_cast<int64_t>(idx.padded_dim()), pd);
    ASSERT_EQ(static_cast<int64_t>(idx.graph_degree()), deg);
    ASSERT_EQ(idx.k_ranks(), k_ranks);
    ASSERT_EQ(static_cast<int64_t>(idx.rq_dim()), rq_dim);
    ASSERT_EQ(static_cast<int64_t>(idx.code_words()), words);
    ASSERT_EQ(idx.metric(), ps_.metric);
    ASSERT_LT(static_cast<int64_t>(idx.medoid()), n);
    ASSERT_EQ(idx.memory_type(), ps_.memory);
    ASSERT_TRUE(arrays_in(idx, ps_.memory));

    const auto graph   = copy_to_host(res_, idx.graph().data_handle(), n * deg);
    const auto rot_t   = copy_to_host(res_, idx.rotated_dataset().data_handle(), n * pd);
    const auto codes   = copy_to_host(res_, idx.edge_codes().data_handle(), n * words * deg);
    const auto rescale = copy_to_host(res_, idx.edge_rescale().data_handle(), n * deg);
    const auto mag_sq  = copy_to_host(res_, idx.edge_mag_sq().data_handle(), n * deg);
    std::vector<float> rot(rot_t.size());
    std::transform(rot_t.begin(), rot_t.end(), rot.begin(), [](T x) { return to_f(x); });

    // The graph is copied verbatim.
    ASSERT_EQ(graph, graph_in);

    // The rotation is orthogonal: norms and edge lengths are preserved.
    for (int64_t i = 0; i < n; ++i) {
      double a = 0, b = 0;
      for (int64_t k = 0; k < ps_.dim; ++k) {
        a += double(data_f_[i * ps_.dim + k]) * data_f_[i * ps_.dim + k];
      }
      for (int64_t k = 0; k < pd; ++k) {
        b += double(rot[i * pd + k]) * rot[i * pd + k];
      }
      ASSERT_NEAR(b / a, 1.0, tol) << "row " << i;
    }

    int64_t sign_mismatches = 0;
    for (int64_t u = 0; u < n; ++u) {
      for (int64_t e = 0; e < deg; ++e) {
        const int64_t v = graph[u * deg + e];
        ASSERT_LT(v, n);

        // ||v - u||^2 in the original space, against the stored bfloat16.
        double exact = 0;
        for (int64_t k = 0; k < ps_.dim; ++k) {
          const double t = double(data_f_[v * ps_.dim + k]) - data_f_[u * ps_.dim + k];
          exact += t * t;
        }
        const float stored = bf16_to_f(mag_sq[u * deg + e]);
        ASSERT_NEAR(stored, exact, (tol + 8e-3) * exact + 1e-6) << "edge " << u << "->" << v;

        // Signs and rescale from the stored rotated vectors.
        double l1 = 0, l2 = 0;
        for (int64_t d = 0; d < rq_dim; ++d) {
          const uint32_t word = codes[u * words * deg + (d / 32) * deg + e];
          const bool bit      = (word >> (d % 32)) & 1u;
          if (d >= pd) {
            ASSERT_FALSE(bit) << "bit past padded_dim, edge " << u << "->" << v << " dim " << d;
            continue;
          }
          const float r = rot[v * pd + d] - rot[u * pd + d];
          if (bit != (r >= 0.0f)) { ++sign_mismatches; }
          l1 += std::abs(r);
          l2 += double(r) * r;
        }
        if (l2 > 0) {
          const double expected = 2.0 * std::sqrt(l2) / l1;  // 1 / <x, unit(r)>
          ASSERT_NEAR(to_f(rescale[u * deg + e]), expected, 5e-3 * expected)
            << "edge " << u << "->" << v;
        } else {
          ASSERT_EQ(to_f(rescale[u * deg + e]), 0.0f);
        }
      }
    }
    // The device computes the same differences from the same stored values.
    EXPECT_EQ(sign_mismatches, 0);

    // Queries rotate by the same orthogonal transform.
    const auto rq = rotate_queries(idx);
    for (int64_t q = 0; q < kQueries; ++q) {
      double a = 0, b = 0;
      for (int64_t k = 0; k < ps_.dim; ++k) {
        a += double(queries_f_[q * ps_.dim + k]) * queries_f_[q * ps_.dim + k];
      }
      for (int64_t k = 0; k < pd; ++k) {
        b += double(rq[q * pd + k]) * rq[q * pd + k];
      }
      ASSERT_NEAR(b / a, 1.0, 5e-3) << "query " << q;
    }

    // The directional estimate of cos(v - u, w), where w = q - u for L2 and w = q for IP:
    //   cos ~ rescale * <x, w[:coded]> / ||w[:coded]||, x[d] = +-1/2 by the sign bit.
    // It is (nearly) unbiased, with an error of order 1/sqrt(coded).
    double err_sum = 0, abs_err_sum = 0;
    int64_t n_est    = 0;
    const int64_t du = std::max<int64_t>(1, n / 500);
    std::vector<float> w(pd);
    for (int64_t q = 0; q < kQueries; ++q) {
      for (int64_t u = 0; u < n; u += du) {
        for (int64_t k = 0; k < pd; ++k) {
          w[k] = rq[q * pd + k] - (ps_.metric == DistanceType::L2Expanded ? rot[u * pd + k] : 0.0f);
        }
        double w_d = 0, w_full = 0;
        for (int64_t k = 0; k < pd; ++k) {
          w_full += double(w[k]) * w[k];
          if (k < coded) { w_d += double(w[k]) * w[k]; }
        }
        for (int64_t e = 0; e < deg; ++e) {
          const int64_t v = graph[u * deg + e];
          double dot = 0, true_dot = 0, len = 0;
          for (int64_t k = 0; k < pd; ++k) {
            const double r = double(rot[v * pd + k]) - rot[u * pd + k];
            true_dot += r * w[k];
            len += r * r;
          }
          if (len == 0 || w_d == 0) { continue; }
          for (int64_t d = 0; d < coded; ++d) {
            const uint32_t word = codes[u * words * deg + (d / 32) * deg + e];
            dot += (((word >> (d % 32)) & 1u) ? 0.5 : -0.5) * w[d];
          }
          const double est  = to_f(rescale[u * deg + e]) * dot / std::sqrt(w_d);
          const double cos_ = true_dot / std::sqrt(len * w_full);
          err_sum += est - cos_;
          abs_err_sum += std::abs(est - cos_);
          ++n_est;
        }
      }
    }
    ASSERT_GT(n_est, 0);
    const double mean_err     = err_sum / n_est;
    const double mean_abs_err = abs_err_sum / n_est;
    EXPECT_LT(std::abs(mean_err), 0.02) << "n_est=" << n_est;
    EXPECT_LT(mean_abs_err, 1.5 / std::sqrt(double(coded))) << "n_est=" << n_est;
  }

  void test_serialize()
  {
    index<T, uint32_t> idx(res_);
    build_index(idx);

    std::stringstream ss;
    serialize(res_, ss, idx);
    const std::string bytes = ss.str();

    // The file does not depend on where the index lived, and loads into either memory.
    for (auto mt : {raft::memory_type::device, raft::memory_type::pinned}) {
      SCOPED_TRACE(mt == raft::memory_type::pinned ? "loaded into pinned" : "loaded into device");
      std::istringstream is(bytes);
      index<T, uint32_t> loaded(res_);
      deserialize(res_, is, &loaded, mt);
      ASSERT_EQ(loaded.memory_type(), mt);
      ASSERT_TRUE(arrays_in(loaded, mt));
      expect_same(loaded, idx);

      std::stringstream again;
      serialize(res_, again, loaded);
      EXPECT_TRUE(again.str() == bytes);
    }
  }

  void expect_same(const index<T, uint32_t>& loaded, const index<T, uint32_t>& idx)
  {
    ASSERT_EQ(loaded.metric(), idx.metric());
    ASSERT_EQ(loaded.size(), idx.size());
    ASSERT_EQ(loaded.dim(), idx.dim());
    ASSERT_EQ(loaded.padded_dim(), idx.padded_dim());
    ASSERT_EQ(loaded.graph_degree(), idx.graph_degree());
    ASSERT_EQ(loaded.k_ranks(), idx.k_ranks());
    ASSERT_EQ(loaded.medoid(), idx.medoid());
    ASSERT_EQ(loaded.rotator().kind, idx.rotator().kind);

    auto same_bytes = [&](const auto* a, const auto* b, size_t n) {
      using E = std::remove_cv_t<std::remove_pointer_t<decltype(a)>>;
      auto ha = copy_to_host(res_, a, n);
      auto hb = copy_to_host(res_, b, n);
      return std::memcmp(ha.data(), hb.data(), n * sizeof(E)) == 0;
    };
    const size_t n = idx.size();
    EXPECT_TRUE(same_bytes(loaded.rotated_dataset().data_handle(),
                           idx.rotated_dataset().data_handle(),
                           n * idx.padded_dim()));
    EXPECT_TRUE(
      same_bytes(loaded.graph().data_handle(), idx.graph().data_handle(), n * idx.graph_degree()));
    EXPECT_TRUE(same_bytes(loaded.edge_codes().data_handle(),
                           idx.edge_codes().data_handle(),
                           n * idx.code_words() * idx.graph_degree()));
    EXPECT_TRUE(same_bytes(loaded.edge_rescale().data_handle(),
                           idx.edge_rescale().data_handle(),
                           n * idx.graph_degree()));
    EXPECT_TRUE(same_bytes(
      loaded.edge_mag_sq().data_handle(), idx.edge_mag_sq().data_handle(), n * idx.graph_degree()));

    // The loaded rotator rotates queries identically.
    EXPECT_EQ(rotate_queries(loaded), rotate_queries(idx));
  }

  static constexpr int64_t kQueries = 20;

  raft::resources res_;
  DirectionalInputs ps_;
  cudaStream_t stream_;
  std::vector<float> data_f_;
  std::vector<T> data_h_;
  std::vector<float> queries_f_;
  rmm::device_uvector<T> data_;
};

inline auto build_inputs() -> std::vector<DirectionalInputs>
{
  using rk = rabitq::rotator_kind;
  return {
    {2000, 100, 32, 8, DistanceType::L2Expanded, rk::fht_kac, false},
    {2000, 100, 64, 16, DistanceType::L2Expanded, rk::fht_kac, false},
    {2000, 300, 64, 32, DistanceType::L2Expanded, rk::fht_kac, false},
    {2000, 100, 32, 4, DistanceType::InnerProduct, rk::fht_kac, false},
    // 8 * k_ranks > padded_dim: the codes cover the whole rotated vector.
    {2000, 24, 32, 8, DistanceType::L2Expanded, rk::fht_kac, false},
    {2000, 100, 32, 8, DistanceType::L2Expanded, rk::matmul, false},
    // k_ranks 0: picked from the dimension (16 here, 32 for the 300-d case).
    {2000, 128, 32, 0, DistanceType::L2Expanded, rk::fht_kac, false},
    {2000, 300, 32, 0, DistanceType::InnerProduct, rk::fht_kac, true},
    {2000, 100, 64, 8, DistanceType::L2Expanded, rk::fht_kac, true},
    {2000, 100, 32, 8, DistanceType::InnerProduct, rk::fht_kac, true},
    // Index in pinned host memory.
    {2000, 100, 64, 16, DistanceType::L2Expanded, rk::fht_kac, false, raft::memory_type::pinned},
    {2000, 300, 32, 32, DistanceType::InnerProduct, rk::fht_kac, true, raft::memory_type::pinned},
  };
}

inline auto serialize_inputs() -> std::vector<DirectionalInputs>
{
  using rk = rabitq::rotator_kind;
  return {
    {1000, 100, 32, 8, DistanceType::L2Expanded, rk::fht_kac, false},
    {1000, 100, 64, 16, DistanceType::InnerProduct, rk::matmul, false},
    {1000, 100, 32, 8, DistanceType::L2Expanded, rk::fht_kac, false, raft::memory_type::pinned},
  };
}

using DirectionalBuildTestF     = DirectionalBuildTest<float>;
using DirectionalBuildTestH     = DirectionalBuildTest<half>;
using DirectionalSerializeTestF = DirectionalBuildTest<float>;
using DirectionalSerializeTestH = DirectionalBuildTest<half>;

TEST_P(DirectionalBuildTestF, Build) { this->test_build(); }
TEST_P(DirectionalBuildTestH, Build) { this->test_build(); }
TEST_P(DirectionalSerializeTestF, Serialize) { this->test_serialize(); }
TEST_P(DirectionalSerializeTestH, Serialize) { this->test_serialize(); }

INSTANTIATE_TEST_CASE_P(Directional, DirectionalBuildTestF, ::testing::ValuesIn(build_inputs()));
INSTANTIATE_TEST_CASE_P(Directional, DirectionalBuildTestH, ::testing::ValuesIn(build_inputs()));
INSTANTIATE_TEST_CASE_P(Directional,
                        DirectionalSerializeTestF,
                        ::testing::ValuesIn(serialize_inputs()));
INSTANTIATE_TEST_CASE_P(Directional,
                        DirectionalSerializeTestH,
                        ::testing::ValuesIn(serialize_inputs()));

TEST(Directional, RejectsInvalidInputs)
{
  raft::resources res;
  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
  const int64_t n = 100, dim = 16;
  rmm::device_uvector<float> data(n * dim, stream);
  rmm::device_uvector<uint32_t> graph(n * 64, stream);
  RAFT_CUDA_TRY(cudaMemsetAsync(data.data(), 0, data.size() * sizeof(float), stream));
  RAFT_CUDA_TRY(cudaMemsetAsync(graph.data(), 0, graph.size() * sizeof(uint32_t), stream));
  auto dataset  = raft::make_device_matrix_view<const float, int64_t>(data.data(), n, dim);
  auto graph_of = [&](int64_t degree) {
    return raft::make_device_matrix_view<const uint32_t, int64_t>(graph.data(), n, degree);
  };

  index_params params;
  EXPECT_THROW(build(res, params, graph_of(16), dataset), raft::logic_error);
  params.k_ranks = 5;
  EXPECT_THROW(build(res, params, graph_of(32), dataset), raft::logic_error);
  params.k_ranks = 8;
  params.metric  = DistanceType::CosineExpanded;
  EXPECT_THROW(build(res, params, graph_of(32), dataset), raft::logic_error);
  params.metric = DistanceType::L2Expanded;
  for (auto mt : {raft::memory_type::host, raft::memory_type::managed}) {
    params.memory_type = mt;
    EXPECT_THROW(build(res, params, graph_of(32), dataset), raft::logic_error);
    std::stringstream empty;
    index<float, uint32_t> loaded(res);
    EXPECT_THROW(deserialize(res, empty, &loaded, mt), raft::logic_error);
  }
  params.memory_type = raft::memory_type::device;
  EXPECT_THROW(
    build(res,
          params,
          raft::make_device_matrix_view<const uint32_t, int64_t>(graph.data(), n - 1, 32),
          dataset),
    raft::logic_error);
}

}  // namespace cuvs::neighbors::experimental::directional
