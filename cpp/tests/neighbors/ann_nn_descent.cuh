/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../../src/neighbors/detail/knn_brute_force.cuh"
#include "../../src/neighbors/detail/nn_descent_gnnd.hpp"
#include "../../src/neighbors/detail/reachability.cuh"
#include "ann_utils.cuh"
#include "naive_knn.cuh"

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/nn_descent.hpp>

#include <cuda/stream>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/itertools.hpp>
#include <rmm/device_uvector.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <map>
#include <memory>
#include <utility>
#include <vector>

namespace cuvs::neighbors::nn_descent {

struct AnnNNDescentInputs {
  int n_rows;
  int dim;
  int graph_degree;
  cuvs::distance::DistanceType metric;
  bool host_dataset;
  double min_recall;
};

struct AnnNNDescentBatchInputs {
  std::pair<double, size_t> recall_cluster;
  int n_rows;
  int dim;
  int graph_degree;
  cuvs::distance::DistanceType metric;
  bool host_dataset;
};

inline ::std::ostream& operator<<(::std::ostream& os, const AnnNNDescentInputs& p)
{
  os << "dataset shape=" << p.n_rows << "x" << p.dim << ", graph_degree=" << p.graph_degree
     << ", metric=" << static_cast<int>(p.metric) << (p.host_dataset ? ", host" : ", device");
  return os;
}

inline ::std::ostream& operator<<(::std::ostream& os, const AnnNNDescentBatchInputs& p)
{
  os << "dataset shape=" << p.n_rows << "x" << p.dim << ", graph_degree=" << p.graph_degree
     << ", metric=" << static_cast<int>(p.metric) << (p.host_dataset ? ", host" : ", device")
     << ", clusters=" << p.recall_cluster.second;
  return os;
}

template <typename DistanceT, typename DataT, typename IdxT>
class AnnNNDescentTest : public ::testing::TestWithParam<AnnNNDescentInputs> {
 public:
  AnnNNDescentTest()
    : stream_(raft::resource::get_cuda_stream(handle_)),
      ps(::testing::TestWithParam<AnnNNDescentInputs>::GetParam())
  {
  }

  static void TearDownTestSuite()
  {
    cached_dataset().reset();
    naive_cache().clear();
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
    rmm::device_uvector<DataT> database;
    std::vector<DataT> database_host;

    CachedDataset(DatasetKey k, raft::resources r, rmm::device_uvector<DataT>&& db)
      : key(k), res(std::move(r)), database(std::move(db))
    {
    }
  };

  struct CachedNaive {
    int k;
    std::vector<IdxT> indices;
    std::vector<DistanceT> distances;
  };

  void ensureDataset()
  {
    const DatasetKey key{ps.n_rows, ps.dim};
    if (cached_dataset() && cached_dataset()->key == key) { return; }
    naive_cache().clear();
    cached_dataset().reset();

    raft::resources cache_res;
    auto cache_stream = raft::resource::get_cuda_stream(cache_res);
    rmm::device_uvector<DataT> db(static_cast<size_t>(ps.n_rows) * ps.dim, cache_stream);
    raft::random::RngState r(1234ULL);
    if constexpr (std::is_same<DataT, float>{}) {
      raft::random::normal(
        cache_res, r, db.data(), static_cast<size_t>(ps.n_rows) * ps.dim, DataT(0.1), DataT(2.0));
    } else if constexpr (std::is_same<DataT, int8_t>{}) {
      raft::random::uniformInt(
        cache_res, r, db.data(), static_cast<size_t>(ps.n_rows) * ps.dim, DataT(-5), DataT(5));
    } else {
      raft::random::uniformInt(
        cache_res, r, db.data(), static_cast<size_t>(ps.n_rows) * ps.dim, DataT(0), DataT(5));
    }
    raft::resource::sync_stream(cache_res);
    cached_dataset() = std::make_unique<CachedDataset>(key, std::move(cache_res), std::move(db));
  }

  const std::vector<DataT>& getHostDatabase()
  {
    if (cached_dataset()->database_host.empty()) {
      const size_t n = cached_dataset()->database.size();
      cached_dataset()->database_host.resize(n);
      raft::copy(
        cached_dataset()->database_host.data(), cached_dataset()->database.data(), n, stream_);
      raft::resource::sync_stream(handle_);
    }
    return cached_dataset()->database_host;
  }

  const CachedNaive& getOrComputeNaive(cuvs::distance::DistanceType metric, int min_k)
  {
    const int k_compute = std::max(64, min_k);
    auto it             = naive_cache().find(metric);
    if (it != naive_cache().end() && it->second.k >= min_k) { return it->second; }

    // L2SqrtExpanded is strictly monotonic in L2Expanded; derive directly from cached L2Expanded
    // when available to avoid a redundant all-pairs brute-force GPU pass.
    if (metric == cuvs::distance::DistanceType::L2SqrtExpanded) {
      auto l2_it = naive_cache().find(cuvs::distance::DistanceType::L2Expanded);
      if (l2_it != naive_cache().end() && l2_it->second.k >= min_k) {
        CachedNaive entry;
        entry.k       = l2_it->second.k;
        entry.indices = l2_it->second.indices;
        entry.distances.resize(l2_it->second.distances.size());
        for (size_t i = 0; i < entry.distances.size(); ++i) {
          const auto d       = l2_it->second.distances[i];
          entry.distances[i] = d > DistanceT(0) ? std::sqrt(d) : DistanceT(0);
        }
        return naive_cache().insert_or_assign(metric, std::move(entry)).first->second;
      }
    }

    const size_t total = static_cast<size_t>(ps.n_rows) * k_compute;
    CachedNaive entry;
    entry.k = k_compute;
    entry.indices.resize(total);
    entry.distances.resize(total);

    rmm::device_uvector<DistanceT> distances_naive_dev(total, stream_);
    rmm::device_uvector<IdxT> indices_naive_dev(total, stream_);
    naive_knn<DistanceT, DataT, IdxT>(handle_,
                                      distances_naive_dev.data(),
                                      indices_naive_dev.data(),
                                      cached_dataset()->database.data(),
                                      cached_dataset()->database.data(),
                                      ps.n_rows,
                                      ps.n_rows,
                                      ps.dim,
                                      k_compute,
                                      metric);
    raft::update_host(entry.indices.data(), indices_naive_dev.data(), total, stream_);
    raft::update_host(entry.distances.data(), distances_naive_dev.data(), total, stream_);
    raft::resource::sync_stream(handle_);
    return naive_cache().insert_or_assign(metric, std::move(entry)).first->second;
  }

  void testNNDescent()
  {
    if (ps.metric == cuvs::distance::DistanceType::BitwiseHamming &&
        !(std::is_same_v<DataT, uint8_t> || std::is_same_v<DataT, int8_t>)) {
      GTEST_SKIP();
    }
    if (ps.metric == cuvs::distance::DistanceType::BitwiseJaccard &&
        !std::is_same_v<DataT, uint8_t>) {
      GTEST_SKIP();
    }
    ensureDataset();

    size_t queries_size = static_cast<size_t>(ps.n_rows) * ps.graph_degree;
    std::vector<IdxT> indices_NNDescent(queries_size);
    std::vector<DistanceT> distances_NNDescent(queries_size);
    std::vector<IdxT> indices_naive(queries_size);
    std::vector<DistanceT> distances_naive(queries_size);

    {
      const auto& cached = getOrComputeNaive(ps.metric, ps.graph_degree);
      if (cached.k == ps.graph_degree) {
        indices_naive   = cached.indices;
        distances_naive = cached.distances;
      } else {
        for (int row = 0; row < ps.n_rows; ++row) {
          const size_t src = static_cast<size_t>(row) * cached.k;
          const size_t dst = static_cast<size_t>(row) * ps.graph_degree;
          std::copy_n(cached.indices.data() + src, ps.graph_degree, indices_naive.data() + dst);
          std::copy_n(cached.distances.data() + src, ps.graph_degree, distances_naive.data() + dst);
        }
      }
    }
    {
      {
        nn_descent::index_params index_params;
        index_params.metric                    = ps.metric;
        index_params.graph_degree              = ps.graph_degree;
        index_params.intermediate_graph_degree = 2 * ps.graph_degree;
        index_params.max_iterations            = 100;
        index_params.termination_threshold     = 0.002f;
        index_params.return_distances          = true;

        auto database_view = raft::make_device_matrix_view<const DataT, int64_t>(
          (const DataT*)cached_dataset()->database.data(), ps.n_rows, ps.dim);

        {
          if (ps.host_dataset) {
            const auto& database_host = getHostDatabase();
            auto database_host_view   = raft::make_host_matrix_view<const DataT, int64_t>(
              database_host.data(), ps.n_rows, ps.dim);
            auto index = nn_descent::build(handle_, index_params, database_host_view);
            raft::copy(
              indices_NNDescent.data(), index.graph().data_handle(), queries_size, stream_);
            if (index.distances().has_value()) {
              raft::copy(distances_NNDescent.data(),
                         index.distances().value().data_handle(),
                         queries_size,
                         stream_);
            }

          } else {
            auto index = nn_descent::build(handle_, index_params, database_view);
            raft::copy(
              indices_NNDescent.data(), index.graph().data_handle(), queries_size, stream_);
            if (index.distances().has_value()) {
              raft::copy(distances_NNDescent.data(),
                         index.distances().value().data_handle(),
                         queries_size,
                         stream_);
            }
          };
        }
        raft::resource::sync_stream(handle_);
      }

      double min_recall = ps.min_recall;
      EXPECT_TRUE(eval_neighbours(indices_naive,
                                  indices_NNDescent,
                                  distances_naive,
                                  distances_NNDescent,
                                  ps.n_rows,
                                  ps.graph_degree,
                                  0.001,
                                  min_recall));
    }
  }

  void SetUp() override {}

  void TearDown() override { raft::resource::sync_stream(handle_); }

 private:
  raft::resources handle_;
  cuda::stream_ref stream_;
  AnnNNDescentInputs ps;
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
};

// getting mutual reachability using nn descent should be done through all_neighbors
// API. this is just a simple check that the feature works well before integrating into
// all_neighbors API.
template <typename DistanceT, typename DataT, typename IdxT>
class AnnNNDescentDistEpiTest : public ::testing::TestWithParam<AnnNNDescentInputs> {
 public:
  AnnNNDescentDistEpiTest()
    : stream_(raft::resource::get_cuda_stream(handle_)),
      ps(::testing::TestWithParam<AnnNNDescentInputs>::GetParam())
  {
  }

  static void TearDownTestSuite() { cached_dataset().reset(); }

 protected:
  struct DatasetKey {
    int n_rows;
    int dim;
    bool operator==(const DatasetKey&) const = default;
  };

  struct CachedDataset {
    DatasetKey key;
    raft::resources res;
    rmm::device_uvector<DataT> database;
    std::vector<DataT> database_host;

    CachedDataset(DatasetKey k,
                  raft::resources r,
                  rmm::device_uvector<DataT>&& db,
                  std::vector<DataT>&& db_h)
      : key(k), res(std::move(r)), database(std::move(db)), database_host(std::move(db_h))
    {
    }
  };

  void testNNDescent()
  {
    const auto& database      = cached_dataset()->database;
    const auto& database_host = cached_dataset()->database_host;
    size_t queries_size       = static_cast<size_t>(ps.n_rows) * ps.graph_degree;
    std::vector<IdxT> indices_NNDescent(queries_size);
    std::vector<DistanceT> distances_NNDescent(queries_size);
    std::vector<IdxT> indices_naive(queries_size);
    std::vector<DistanceT> distances_naive(queries_size);

    {
      rmm::device_uvector<DistanceT> distances_naive_dev(queries_size, stream_);
      rmm::device_uvector<IdxT> indices_naive_dev(queries_size, stream_);
      naive_knn<DistanceT, DataT, IdxT>(handle_,
                                        distances_naive_dev.data(),
                                        indices_naive_dev.data(),
                                        database.data(),
                                        database.data(),
                                        ps.n_rows,
                                        ps.n_rows,
                                        ps.dim,
                                        ps.graph_degree,
                                        ps.metric);
      rmm::device_uvector<DistanceT> core_dists_dev(ps.n_rows, stream_);

      cuvs::neighbors::detail::reachability::core_distances<IdxT, DistanceT>(
        handle_,
        distances_naive_dev.data(),
        ps.graph_degree,
        ps.graph_degree,
        ps.n_rows,
        core_dists_dev.data());
      auto epilogue =
        cuvs::neighbors::detail::reachability::ReachabilityPostProcess<IdxT, DistanceT>{
          core_dists_dev.data(), 1.0, static_cast<size_t>(ps.n_rows)};

      cuvs::neighbors::detail::tiled_brute_force_knn<
        DataT,
        IdxT,
        DistanceT,
        cuvs::neighbors::detail::reachability::ReachabilityPostProcess<IdxT, DistanceT>>(
        handle_,
        database.data(),
        database.data(),
        ps.n_rows,
        ps.n_rows,
        ps.dim,
        ps.graph_degree,
        distances_naive_dev.data(),
        indices_naive_dev.data(),
        ps.metric,
        2.0,
        0,
        0,
        nullptr,
        nullptr,
        nullptr,
        epilogue);
      raft::update_host(indices_naive.data(), indices_naive_dev.data(), queries_size, stream_);
      raft::update_host(distances_naive.data(), distances_naive_dev.data(), queries_size, stream_);
      raft::resource::sync_stream(handle_);
    }
    {
      nn_descent::index_params index_params;
      index_params.metric                    = ps.metric;
      index_params.graph_degree              = ps.graph_degree;
      index_params.intermediate_graph_degree = 2 * ps.graph_degree;
      index_params.max_iterations            = 100;
      index_params.return_distances          = true;

      auto database_host_view =
        raft::make_host_matrix_view<const DataT, int64_t>(database_host.data(), ps.n_rows, ps.dim);
      auto index = nn_descent::build(handle_, index_params, database_host_view);

      rmm::device_uvector<DistanceT> core_dists_dev(ps.n_rows, stream_);
      cuvs::neighbors::detail::reachability::core_distances<IdxT, DistanceT>(
        handle_,
        index.distances().value().data_handle(),
        ps.graph_degree,
        ps.graph_degree,
        ps.n_rows,
        core_dists_dev.data());

      size_t extended_graph_degree, graph_degree;
      auto build_config = nn_descent::detail::get_build_config(
        handle_, index_params, ps.n_rows, ps.dim, ps.metric, extended_graph_degree, graph_degree);
      auto gnnd      = nn_descent::detail::GNND<const DataT, int>(handle_, build_config);
      auto int_graph = raft::make_host_matrix<int, IdxT, row_major>(
        ps.n_rows, static_cast<IdxT>(extended_graph_degree));

      auto dist_epilogue =
        cuvs::neighbors::detail::reachability::ReachabilityPostProcess<int, DataT>{
          core_dists_dev.data(), 1.0, static_cast<size_t>(ps.n_rows)};
      rmm::device_uvector<DistanceT> distances_nnd_dev(queries_size, stream_);
      gnnd.build(database_host.data(),
                 static_cast<int>(ps.n_rows),
                 int_graph.data_handle(),
                 true,
                 distances_nnd_dev.data(),
                 dist_epilogue);

      // copy indices and distances graph
      for (int i = 0; i < ps.n_rows; i++) {
        for (int j = 0; j < ps.graph_degree; j++) {
          indices_NNDescent[i * ps.graph_degree + j] = static_cast<IdxT>(int_graph(i, j));
        }
      }
      raft::copy(distances_NNDescent.data(), distances_nnd_dev.data(), queries_size, stream_);
      raft::resource::sync_stream(handle_);
    }

    double min_recall = ps.min_recall;
    EXPECT_TRUE(eval_neighbours(indices_naive,
                                indices_NNDescent,
                                distances_naive,
                                distances_NNDescent,
                                ps.n_rows,
                                ps.graph_degree,
                                0.001,
                                min_recall));
  }

  void SetUp() override
  {
    const DatasetKey key{ps.n_rows, ps.dim};
    if (cached_dataset() && cached_dataset()->key == key) { return; }
    cached_dataset().reset();

    raft::resources cache_res;
    auto cache_stream = raft::resource::get_cuda_stream(cache_res);
    const size_t n    = static_cast<size_t>(ps.n_rows) * ps.dim;
    rmm::device_uvector<DataT> db(n, cache_stream);
    raft::random::RngState r(1234ULL);
    raft::random::normal(cache_res, r, db.data(), n, DataT(0.1), DataT(2.0));
    std::vector<DataT> db_h(n);
    raft::copy(db_h.data(), db.data(), n, cache_stream);
    raft::resource::sync_stream(cache_res);
    cached_dataset() =
      std::make_unique<CachedDataset>(key, std::move(cache_res), std::move(db), std::move(db_h));
  }

  void TearDown() override { raft::resource::sync_stream(handle_); }

 private:
  raft::resources handle_;
  cuda::stream_ref stream_;
  AnnNNDescentInputs ps;
  static std::unique_ptr<CachedDataset>& cached_dataset()
  {
    static std::unique_ptr<CachedDataset> cache;
    return cache;
  }
};

template <typename DistanceT, typename DataT, typename IdxT>
class AnnNNDescentBatchTest : public ::testing::TestWithParam<AnnNNDescentBatchInputs> {
 public:
  AnnNNDescentBatchTest()
    : stream_(raft::resource::get_cuda_stream(handle_)),
      ps(::testing::TestWithParam<AnnNNDescentBatchInputs>::GetParam()),
      database(0, stream_)
  {
  }

  void testNNDescentBatch()
  {
    size_t queries_size = ps.n_rows * ps.graph_degree;
    std::vector<IdxT> indices_NNDescent(queries_size);
    std::vector<DistanceT> distances_NNDescent(queries_size);
    std::vector<IdxT> indices_naive(queries_size);
    std::vector<DistanceT> distances_naive(queries_size);

    {
      rmm::device_uvector<DistanceT> distances_naive_dev(queries_size, stream_);
      rmm::device_uvector<IdxT> indices_naive_dev(queries_size, stream_);
      naive_knn<DistanceT, DataT, IdxT>(handle_,
                                        distances_naive_dev.data(),
                                        indices_naive_dev.data(),
                                        database.data(),
                                        database.data(),
                                        ps.n_rows,
                                        ps.n_rows,
                                        ps.dim,
                                        ps.graph_degree,
                                        ps.metric);
      raft::update_host(indices_naive.data(), indices_naive_dev.data(), queries_size, stream_);
      raft::update_host(distances_naive.data(), distances_naive_dev.data(), queries_size, stream_);
      raft::resource::sync_stream(handle_);
    }

    {
      {
        nn_descent::index_params index_params;
        index_params.metric                    = ps.metric;
        index_params.graph_degree              = ps.graph_degree;
        index_params.intermediate_graph_degree = 2 * ps.graph_degree;
        index_params.max_iterations            = 100;
        index_params.return_distances          = true;

        auto database_view = raft::make_device_matrix_view<const DataT, int64_t>(
          (const DataT*)database.data(), ps.n_rows, ps.dim);

        {
          if (ps.host_dataset) {
            auto database_host = raft::make_host_matrix<DataT, int64_t>(ps.n_rows, ps.dim);
            raft::copy(database_host.data_handle(), database.data(), database.size(), stream_);
            auto database_host_view = raft::make_host_matrix_view<const DataT, int64_t>(
              (const DataT*)database_host.data_handle(), ps.n_rows, ps.dim);
            auto index = nn_descent::build(handle_, index_params, database_host_view);
            raft::copy(
              indices_NNDescent.data(), index.graph().data_handle(), queries_size, stream_);
            if (index.distances().has_value()) {
              raft::copy(distances_NNDescent.data(),
                         index.distances().value().data_handle(),
                         queries_size,
                         stream_);
            }

          } else {
            auto index = nn_descent::build(handle_, index_params, database_view);
            raft::copy(
              indices_NNDescent.data(), index.graph().data_handle(), queries_size, stream_);
            if (index.distances().has_value()) {
              raft::copy(distances_NNDescent.data(),
                         index.distances().value().data_handle(),
                         queries_size,
                         stream_);
            }
          };
        }
        raft::resource::sync_stream(handle_);
      }
      double min_recall = ps.recall_cluster.first;
      EXPECT_TRUE(eval_neighbours(indices_naive,
                                  indices_NNDescent,
                                  distances_naive,
                                  distances_NNDescent,
                                  ps.n_rows,
                                  ps.graph_degree,
                                  0.01,
                                  min_recall,
                                  true,
                                  static_cast<size_t>(ps.graph_degree)));
    }
  }

  void SetUp() override
  {
    database.resize(((size_t)ps.n_rows) * ps.dim, stream_);
    raft::random::RngState r(1234ULL);
    if constexpr (std::is_same<DataT, float>{}) {
      raft::random::normal(handle_, r, database.data(), ps.n_rows * ps.dim, DataT(0.1), DataT(2.0));
    } else {
      raft::random::uniformInt(
        handle_, r, database.data(), ps.n_rows * ps.dim, DataT(1), DataT(20));
    }
    raft::resource::sync_stream(handle_);
  }

  void TearDown() override
  {
    raft::resource::sync_stream(handle_);
    database.resize(0, stream_);
  }

 private:
  raft::resources handle_;
  cuda::stream_ref stream_;
  AnnNNDescentBatchInputs ps;
  rmm::device_uvector<DataT> database;
};

const std::vector<AnnNNDescentInputs> inputs =
  raft::util::itertools::product<AnnNNDescentInputs>({2000, 4000},                // n_rows
                                                     {4, 16, 31, 64, 256, 1024},  // dim
                                                     {32, 64},                    // graph_degree
                                                     {cuvs::distance::DistanceType::BitwiseHamming,
                                                      cuvs::distance::DistanceType::BitwiseJaccard,
                                                      cuvs::distance::DistanceType::L2Expanded,
                                                      cuvs::distance::DistanceType::L2SqrtExpanded,
                                                      cuvs::distance::DistanceType::InnerProduct,
                                                      cuvs::distance::DistanceType::CosineExpanded,
                                                      cuvs::distance::DistanceType::L1},
                                                     {false, true},
                                                     {0.90});

const std::vector<AnnNNDescentInputs> inputsDistEpilogue =
  raft::util::itertools::product<AnnNNDescentInputs>(
    {2000, 4000},  // n_rows
    {64, 1024},    // dim
    {32, 64},      // graph_degree
    {cuvs::distance::DistanceType::L2Expanded, cuvs::distance::DistanceType::L2SqrtExpanded},
    {true},  // data on host
    {0.90});

}  // namespace cuvs::neighbors::nn_descent
