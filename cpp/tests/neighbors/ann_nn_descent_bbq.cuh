/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../src/preprocessing/quantize/detail/bbq_cpu_quantize.hpp"
#include "ann_nn_descent.cuh"

#include <cuvs/core/dataset/bbq.hpp>

#include "../cuvs_test_helpers.hpp"
#include <raft/core/device_mdarray.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>

#include <gtest/gtest.h>

#include <cuda/stream>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include <raft/core/logger.hpp>

namespace cuvs::neighbors::nn_descent {

using cuvs::preprocessing::quantize::bbq::get_bit_width;
using cuvs::preprocessing::quantize::bbq::detail::quantize_to_device;
using cuvs::preprocessing::quantize::bbq::detail::validate_layout_pair;

struct AnnNNDescentBbqInputs : AnnNNDescentInputs {
  cuvs::preprocessing::quantize::bbq::bbq_code_layout layout;
  std::optional<cuvs::preprocessing::quantize::bbq::bbq_code_layout> second_dataset_layout;
};

inline ::std::ostream& operator<<(::std::ostream& os, const AnnNNDescentBbqInputs& p)
{
  os << "dataset shape=" << p.n_rows << "x" << p.dim << ", graph_degree=" << p.graph_degree
     << ", metric="
     << cuvs::neighbors::print_metric{static_cast<cuvs::distance::DistanceType>((int)p.metric)}
     << (p.host_dataset ? ", host" : ", device") << ", layout=" << static_cast<int>(p.layout)
     << ", second_dataset_layout="
     << (p.second_dataset_layout.has_value() ? static_cast<int>(p.second_dataset_layout.value())
                                             : -1)
     << std::endl;
  return os;
}

class AnnNNDescentBbqTest : public ::testing::TestWithParam<AnnNNDescentBbqInputs> {
 public:
  AnnNNDescentBbqTest()
    : stream_(raft::resource::get_cuda_stream(handle_)),
      ps(::testing::TestWithParam<AnnNNDescentBbqInputs>::GetParam())
  {
  }

  static void TearDownTestSuite()
  {
    quantized_cache().clear();
    naive_cache().clear();
    cached_dataset().reset();
  }

 protected:
  struct DatasetKey {
    int n_rows;
    int dim;
    bool operator==(const DatasetKey&) const = default;
  };

  struct CachedDataset {
    DatasetKey key;
    raft::resources res;
    raft::device_matrix<float, int64_t> database;
    std::vector<float> host_data;

    CachedDataset(DatasetKey k,
                  raft::resources r,
                  raft::device_matrix<float, int64_t>&& db,
                  std::vector<float>&& h)
      : key(k), res(std::move(r)), database(std::move(db)), host_data(std::move(h))
    {
    }
  };

  struct CachedNaive {
    int k;
    std::vector<uint32_t> indices;
    std::vector<float> distances;
  };

  using QuantKey =
    std::tuple<cuvs::distance::DistanceType, cuvs::preprocessing::quantize::bbq::bbq_code_layout>;

  void ensureDataset()
  {
    const DatasetKey key{ps.n_rows, ps.dim};
    if (cached_dataset() && cached_dataset()->key == key) { return; }
    quantized_cache().clear();
    naive_cache().clear();
    cached_dataset().reset();

    raft::resources cache_res;
    auto cache_stream = raft::resource::get_cuda_stream(cache_res);
    auto db           = raft::make_device_matrix<float, int64_t>(cache_res, ps.n_rows, ps.dim);
    raft::random::RngState r(1234ULL);
    cuvs::test_helpers::normal(
      cache_res, r, db.data_handle(), static_cast<size_t>(ps.n_rows) * ps.dim, 0.1f, 2.0f);
    std::vector<float> host_data(static_cast<size_t>(ps.n_rows) * ps.dim);
    raft::update_host(host_data.data(), db.data_handle(), host_data.size(), cache_stream);
    raft::resource::sync_stream(cache_res);
    cached_dataset() = std::make_unique<CachedDataset>(
      key, std::move(cache_res), std::move(db), std::move(host_data));
  }

  const CachedNaive& getOrComputeNaive(cuvs::distance::DistanceType metric, int k)
  {
    auto it = naive_cache().find(metric);
    if (it != naive_cache().end() && it->second.k == k) { return it->second; }

    if (metric == cuvs::distance::DistanceType::L2SqrtExpanded) {
      auto l2_it = naive_cache().find(cuvs::distance::DistanceType::L2Expanded);
      if (l2_it != naive_cache().end() && l2_it->second.k == k) {
        CachedNaive entry;
        entry.k       = k;
        entry.indices = l2_it->second.indices;
        entry.distances.resize(l2_it->second.distances.size());
        for (size_t i = 0; i < entry.distances.size(); ++i) {
          const float d      = l2_it->second.distances[i];
          entry.distances[i] = d > 0.0f ? std::sqrt(d) : 0.0f;
        }
        return naive_cache().insert_or_assign(metric, std::move(entry)).first->second;
      }
    }

    const size_t queries_size = static_cast<size_t>(ps.n_rows) * k;
    CachedNaive entry;
    entry.k = k;
    entry.indices.resize(queries_size);
    entry.distances.resize(queries_size);

    rmm::device_uvector<float> distances_naive_dev(queries_size, stream_);
    rmm::device_uvector<uint32_t> indices_naive_dev(queries_size, stream_);
    cuvs::test_helpers::naive_knn<float, float, uint32_t>(handle_,
                                                          distances_naive_dev.data(),
                                                          indices_naive_dev.data(),
                                                          cached_dataset()->database.data_handle(),
                                                          cached_dataset()->database.data_handle(),
                                                          ps.n_rows,
                                                          ps.n_rows,
                                                          ps.dim,
                                                          k,
                                                          metric);
    raft::update_host(entry.indices.data(), indices_naive_dev.data(), queries_size, stream_);
    raft::update_host(entry.distances.data(), distances_naive_dev.data(), queries_size, stream_);
    raft::resource::sync_stream(handle_);
    return naive_cache().insert_or_assign(metric, std::move(entry)).first->second;
  }

  const cuvs::neighbors::device_bbq_dataset<float, int64_t>& getOrQuantize(
    cuvs::distance::DistanceType metric, cuvs::preprocessing::quantize::bbq::bbq_code_layout layout)
  {
    const QuantKey key{metric, layout};
    auto it = quantized_cache().find(key);
    if (it != quantized_cache().end()) { return *it->second; }

    auto ds = std::make_unique<cuvs::neighbors::device_bbq_dataset<float, int64_t>>(
      quantize_to_device(cached_dataset()->res,
                         cached_dataset()->host_data.data(),
                         ps.n_rows,
                         ps.dim,
                         metric,
                         layout));
    raft::resource::sync_stream(cached_dataset()->res);
    return *quantized_cache().emplace(key, std::move(ds)).first->second;
  }
  void testNNDescent()
  {
    // nn-descent rejects packed_4b below sm_75.
    if (ps.layout == cuvs::preprocessing::quantize::bbq::bbq_code_layout::packed_4b &&
        cuvs::neighbors::device_compute_capability() < 75) {
      GTEST_SKIP() << "packed_4b requires int4 tensor cores (compute capability 7.5 or newer)";
    }
    if (ps.second_dataset_layout.has_value()) {
      // The document must be strictly coarser than the query; the pair's layouts are stated in
      // the spec, so validity of the layout combination is the spec's business, not inferred here.
      const uint32_t query_bits  = get_bit_width(ps.layout);
      const uint32_t second_bits = get_bit_width(ps.second_dataset_layout.value());
      if (query_bits > 4 || query_bits == second_bits || query_bits == 1) {
        GTEST_SKIP() << "Second dataset is N/A: bits=" << query_bits
                     << ", layout=" << static_cast<int>(ps.layout)
                     << " and second bits=" << second_bits;
      }
    }
    ensureDataset();

    size_t queries_size = static_cast<size_t>(ps.n_rows) * ps.graph_degree;
    std::vector<uint32_t> indices_NNDescent(queries_size);
    std::vector<float> distances_NNDescent(queries_size);
    const auto& naive = getOrComputeNaive(ps.metric, ps.graph_degree);

    {
      // The second layout, when set, is the coarser document side; `layout` is then the query.
      const auto document_layout = ps.second_dataset_layout.value_or(ps.layout);
      validate_layout_pair(ps.layout, document_layout);
      const auto& document = getOrQuantize(ps.metric, document_layout);
      std::optional<cuvs::neighbors::device_bbq_dataset_view<float, int64_t>> query_view;
      if (ps.second_dataset_layout.has_value()) {
        query_view = getOrQuantize(ps.metric, ps.layout).view();
      }
      nn_descent::index_params index_params;
      index_params.metric                    = ps.metric;
      index_params.graph_degree              = ps.graph_degree;
      index_params.intermediate_graph_degree = 2 * ps.graph_degree;
      index_params.max_iterations            = 100;
      index_params.return_distances          = true;

      auto index = nn_descent::build(handle_, index_params, document.view(), query_view);

      raft::copy(indices_NNDescent.data(), index.graph().data_handle(), queries_size, stream_);
      ASSERT_TRUE(index.distances().has_value());
      raft::copy(
        distances_NNDescent.data(), index.distances().value().data_handle(), queries_size, stream_);
      raft::resource::sync_stream(handle_);
    }

    EXPECT_TRUE(eval_neighbours(naive.indices,
                                indices_NNDescent,
                                naive.distances,
                                distances_NNDescent,
                                ps.n_rows,
                                ps.graph_degree,
                                0.001,
                                ps.min_recall));
  }

  void SetUp() override {}

  void TearDown() override { raft::resource::sync_stream(handle_); }

 private:
  raft::resources handle_;
  cuda::stream_ref stream_;
  AnnNNDescentBbqInputs ps;
  static std::unique_ptr<CachedDataset>& cached_dataset()
  {
    static std::unique_ptr<CachedDataset> cache;
    return cache;
  }
  static std::map<cuvs::distance::DistanceType, CachedNaive>& naive_cache()
  {
    static std::map<cuvs::distance::DistanceType, CachedNaive> cache;
    return cache;
  }
  static std::map<QuantKey, std::unique_ptr<cuvs::neighbors::device_bbq_dataset<float, int64_t>>>&
  quantized_cache()
  {
    static std::map<QuantKey, std::unique_ptr<cuvs::neighbors::device_bbq_dataset<float, int64_t>>>
      cache;
    return cache;
  }
};

// Estimated recall based on bruteforce (InnerProduct): 1: 0.23, 2: 0.52, 4: 0.85, 7: 0.98, 8: 0.99.
const std::vector<AnnNNDescentBbqInputs> bbq_inputs = [] {
  using cuvs::preprocessing::quantize::bbq::bbq_code_layout;
  const std::vector<std::tuple<double, bbq_code_layout, std::optional<bbq_code_layout>>>
    code_specifications{
      // min_recall, query layout, document layout (both widths follow from the layouts)
      {0.15, bbq_code_layout::packed_1b, std::optional<bbq_code_layout>{}},
      {0.50, bbq_code_layout::transposed_2b, std::optional<bbq_code_layout>{}},
      {0.27,
       bbq_code_layout::transposed_2b,
       std::optional<bbq_code_layout>{bbq_code_layout::packed_1b}},
      {0.80, bbq_code_layout::packed_4b, std::optional<bbq_code_layout>{}},
      // Asymmetric packed_4b queries take the int4 wmma path (SelfJoin = false). packed_1b is the
      // only document layout that promotes to it -- transposed_2b never reaches this kernel. At
      // dim=256 this is also the only coverage of the phase-2 staging skip (n_tiles == 1) outside
      // a self-join.
      {0.35,
       bbq_code_layout::packed_4b,
       std::optional<bbq_code_layout>{bbq_code_layout::packed_1b}},
      // Asymmetric transposed_4b queries (1 + 4t, 2t + 4t) take the SIMT path.
      {0.35,
       bbq_code_layout::transposed_4b,
       std::optional<bbq_code_layout>{bbq_code_layout::packed_1b}},
      {0.65,
       bbq_code_layout::transposed_4b,
       std::optional<bbq_code_layout>{bbq_code_layout::transposed_2b}},
      {0.80, bbq_code_layout::packed_7b, std::optional<bbq_code_layout>{}},
      {0.80, bbq_code_layout::packed_8b, std::optional<bbq_code_layout>{}}};
  std::vector<AnnNNDescentBbqInputs> out;
  for (const auto& [min_recall, layout, second_layout] : code_specifications) {
    const auto batch = raft::util::itertools::product<AnnNNDescentBbqInputs>(
      {2000},
      {256},  // dim
      {64},   // graph_degree
      {cuvs::distance::DistanceType::L2Expanded,
       cuvs::distance::DistanceType::L2SqrtExpanded,
       cuvs::distance::DistanceType::InnerProduct,
       cuvs::distance::DistanceType::CosineExpanded},
      {false},  // host_dataset
      {min_recall},
      {layout},
      {second_layout});
    out.insert(out.end(), batch.begin(), batch.end());
  }
  return out;
}();

}  // namespace cuvs::neighbors::nn_descent
