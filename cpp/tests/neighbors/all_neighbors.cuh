/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../cuvs_test_helpers.hpp"
#include "../test_utils.cuh"
#include "ann_utils.cuh"
#include "reachability_test_helper.hpp"
#include <algorithm>
#include <cstddef>
#include <cuda/stream>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/all_neighbors.hpp>
#include <cuvs/neighbors/brute_force.hpp>
#include <cuvs/neighbors/ivf_pq.hpp>
#include <cuvs/neighbors/nn_descent.hpp>
#include <gtest/gtest.h>
#include <iostream>
#include <memory>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/device_resources_snmg.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/itertools.hpp>
#include <rapids_logger/logger.hpp>
#include <rmm/device_uvector.hpp>
#include <tuple>
#include <vector>

namespace cuvs::neighbors::all_neighbors {

enum knn_build_algo { BRUTE_FORCE, NN_DESCENT, IVF_PQ };

struct AllNeighborsInputs {
  std::tuple<knn_build_algo, cuvs::distance::DistanceType, double> build_algo_metric_recall;
  std::tuple<size_t, size_t> cluster_nearestcluster;
  int n_rows;
  int dim;
  int k;
  bool data_on_host;
  bool mutual_reach;
  bool output_on_host;
};

inline ::std::ostream& operator<<(::std::ostream& os, const AllNeighborsInputs& p)
{
  os << "dataset shape=" << p.n_rows << "x" << p.dim << ", k=" << p.k
     << ", metric=" << static_cast<int>(std::get<1>(p.build_algo_metric_recall))
     << ", clusters=" << std::get<0>(p.cluster_nearestcluster)
     << ", overlap_factor=" << std::get<1>(p.cluster_nearestcluster)
     << ", output_on_host=" << p.output_on_host;
  return os;
}

struct AllNeighborsDatasetKey {
  int n_rows;
  int dim;
  bool operator==(const AllNeighborsDatasetKey&) const = default;
};

struct AllNeighborsGtKey {
  int n_rows;
  int dim;
  int k;
  cuvs::distance::DistanceType metric;
  bool operator==(const AllNeighborsGtKey&) const = default;
};

template <typename DistanceT, typename IdxT>
struct CachedBaseGt {
  AllNeighborsGtKey key;
  std::vector<IdxT> indices;
  std::vector<DistanceT> distances;
};

template <typename IdxT>
struct CachedMrGt {
  AllNeighborsGtKey key;
  std::vector<IdxT> indices;
};

template <typename DistanceT, typename DataT, typename IdxT = int64_t>
const std::vector<IdxT>& get_cached_ground_truth(raft::resources& handle,
                                                 const rmm::device_uvector<DataT>& database,
                                                 const AllNeighborsInputs& ps,
                                                 size_t queries_size)
{
  static std::vector<CachedBaseGt<DistanceT, IdxT>> base_cache;
  static std::vector<CachedMrGt<IdxT>> mr_cache;

  const auto metric = std::get<1>(ps.build_algo_metric_recall);
  const AllNeighborsGtKey key{ps.n_rows, ps.dim, ps.k, metric};
  auto cuda_stream = raft::resource::get_cuda_stream(handle);

  auto base_it =
    std::find_if(base_cache.begin(), base_cache.end(), [&](const auto& e) { return e.key == key; });
  if (base_it == base_cache.end()) {
    rmm::device_uvector<DistanceT> distances_naive_dev(queries_size, cuda_stream);
    rmm::device_uvector<IdxT> indices_naive_dev(queries_size, cuda_stream);

    cuvs::test_helpers::naive_knn<DistanceT, DataT, IdxT>(handle,
                                                          distances_naive_dev.data(),
                                                          indices_naive_dev.data(),
                                                          database.data(),
                                                          database.data(),
                                                          ps.n_rows,
                                                          ps.n_rows,
                                                          ps.dim,
                                                          ps.k,
                                                          metric);

    CachedBaseGt<DistanceT, IdxT> entry{
      key, std::vector<IdxT>(queries_size), std::vector<DistanceT>(queries_size)};
    raft::update_host(entry.indices.data(), indices_naive_dev.data(), queries_size, cuda_stream);
    raft::update_host(
      entry.distances.data(), distances_naive_dev.data(), queries_size, cuda_stream);
    raft::resource::sync_stream(handle);
    base_cache.push_back(std::move(entry));
    base_it = std::prev(base_cache.end());
  }

  if (!ps.mutual_reach) { return base_it->indices; }

  auto mr_it =
    std::find_if(mr_cache.begin(), mr_cache.end(), [&](const auto& e) { return e.key == key; });
  if (mr_it != mr_cache.end()) { return mr_it->indices; }

  rmm::device_uvector<DistanceT> distances_mr_dev(queries_size, cuda_stream);
  rmm::device_uvector<IdxT> indices_mr_dev(queries_size, cuda_stream);
  raft::update_device(
    distances_mr_dev.data(), base_it->distances.data(), queries_size, cuda_stream);
  cuvs::test_helpers::mutual_reachability_knn<DistanceT, DataT, IdxT>(
    handle,
    database.data(),
    static_cast<std::size_t>(ps.n_rows),
    static_cast<std::size_t>(ps.dim),
    static_cast<uint32_t>(ps.k),
    metric,
    distances_mr_dev.data(),
    indices_mr_dev.data());

  CachedMrGt<IdxT> mr_entry{key, std::vector<IdxT>(queries_size)};
  raft::update_host(mr_entry.indices.data(), indices_mr_dev.data(), queries_size, cuda_stream);
  raft::resource::sync_stream(handle);
  mr_cache.push_back(std::move(mr_entry));
  return mr_cache.back().indices;
}

template <typename DistanceT, typename DataT, typename IdxT = int64_t>
void build_all_neighbors_graph(raft::resources& handle,
                               const rmm::device_uvector<DataT>& database,
                               raft::host_matrix_view<const DataT, IdxT> database_h_view,
                               std::vector<IdxT>& indices_allNN,
                               std::vector<DistanceT>& distances_allNN,
                               AllNeighborsInputs& ps,
                               size_t queries_size)
{
  all_neighbors_params params;
  params.n_clusters     = std::get<0>(ps.cluster_nearestcluster);
  params.overlap_factor = std::get<1>(ps.cluster_nearestcluster);
  params.metric         = std::get<1>(ps.build_algo_metric_recall);

  auto build_algo = std::get<0>(ps.build_algo_metric_recall);

  if (build_algo == BRUTE_FORCE) {
    auto brute_force_params                = graph_build_params::brute_force_params{};
    brute_force_params.build_params.metric = params.metric;
    params.graph_build_params              = brute_force_params;
  } else if (build_algo == NN_DESCENT) {
    auto nn_descent_params                      = graph_build_params::nn_descent_params{};
    nn_descent_params.max_iterations            = 100;
    nn_descent_params.graph_degree              = ps.k;
    nn_descent_params.intermediate_graph_degree = ps.k * 2;
    nn_descent_params.metric                    = params.metric;
    params.graph_build_params                   = nn_descent_params;
  } else if (build_algo == IVF_PQ) {
    auto ivfpq_build_params                = graph_build_params::ivf_pq_params{};
    ivfpq_build_params.build_params.metric = params.metric;
    ivfpq_build_params.refinement_rate     = 2.0;
    // heuristically good ivfpq n_lists
    ivfpq_build_params.build_params.n_lists = std::max(
      5u, static_cast<uint32_t>(ps.n_rows * params.overlap_factor / (5000 * params.n_clusters)));
    params.graph_build_params = ivfpq_build_params;
  }

  auto cuda_stream = raft::resource::get_cuda_stream(handle);

  if (ps.output_on_host) {
    // Host-output path: dataset and outputs all live in host memory (no managed memory).

    auto indices_allNN_view =
      raft::make_host_matrix_view<IdxT, IdxT>(indices_allNN.data(), ps.n_rows, ps.k);
    auto distances_allNN_view =
      raft::make_host_matrix_view<DistanceT, IdxT>(distances_allNN.data(), ps.n_rows, ps.k);

    auto core_distances = ps.mutual_reach
                            ? std::make_optional(raft::make_host_vector<DistanceT, IdxT>(ps.n_rows))
                            : std::nullopt;

    all_neighbors::build(handle,
                         params,
                         database_h_view,
                         indices_allNN_view,
                         std::make_optional(distances_allNN_view),
                         core_distances.has_value()
                           ? std::make_optional(core_distances.value().view())
                           : std::nullopt);
  } else {
    rmm::device_uvector<DistanceT> distances_allNN_dev(queries_size, cuda_stream);
    rmm::device_uvector<IdxT> indices_allNN_dev(queries_size, cuda_stream);
    auto core_distances =
      ps.mutual_reach ? std::make_optional(raft::make_device_vector<DistanceT>(handle, ps.n_rows))
                      : std::nullopt;

    if (ps.data_on_host) {
      all_neighbors::build(
        handle,
        params,
        database_h_view,
        raft::make_device_matrix_view<IdxT>(indices_allNN_dev.data(), ps.n_rows, ps.k),
        raft::make_device_matrix_view<DistanceT>(distances_allNN_dev.data(), ps.n_rows, ps.k),
        core_distances.has_value() ? std::make_optional(core_distances.value().view())
                                   : std::nullopt);

    } else {
      all_neighbors::build(
        handle,
        params,
        raft::make_device_matrix_view<const DataT, IdxT>(database.data(), ps.n_rows, ps.dim),
        raft::make_device_matrix_view<IdxT>(indices_allNN_dev.data(), ps.n_rows, ps.k),
        raft::make_device_matrix_view<DistanceT>(distances_allNN_dev.data(), ps.n_rows, ps.k),
        core_distances.has_value() ? std::make_optional(core_distances.value().view())
                                   : std::nullopt);
    }

    raft::copy(indices_allNN.data(), indices_allNN_dev.data(), queries_size, cuda_stream);
    raft::copy(distances_allNN.data(), distances_allNN_dev.data(), queries_size, cuda_stream);
    raft::resource::sync_stream(handle);
  }
}

template <typename DistanceT, typename DataT, typename IdxT = int64_t>
class AllNeighborsTest : public ::testing::TestWithParam<AllNeighborsInputs> {
 public:
  AllNeighborsTest()
    : stream_(raft::resource::get_cuda_stream(handle_)),
      ps(::testing::TestWithParam<AllNeighborsInputs>::GetParam())
  {
  }

  static void TearDownTestSuite() { device_dataset_cache().clear(); }

 protected:
  struct CachedHostDataset {
    AllNeighborsDatasetKey key;
    raft::host_matrix<DataT, IdxT> data;
  };

  struct CachedDeviceDataset {
    AllNeighborsDatasetKey key;
    raft::resources res;
    rmm::device_uvector<DataT> data;
  };

  // Host datasets survive across all INSTANTIATE_TEST_CASE_P suites (zero GPU memory).
  static std::vector<CachedHostDataset>& host_dataset_cache()
  {
    static std::vector<CachedHostDataset> cache;
    return cache;
  }

  // Device copies are cleared at the end of each suite in TearDownTestSuite.
  static std::vector<std::shared_ptr<const CachedDeviceDataset>>& device_dataset_cache()
  {
    static std::vector<std::shared_ptr<const CachedDeviceDataset>> cache;
    return cache;
  }

  void ensure_datasets()
  {
    const AllNeighborsDatasetKey key{ps.n_rows, ps.dim};
    auto dev_it  = std::find_if(device_dataset_cache().begin(),
                               device_dataset_cache().end(),
                               [&](const auto& e) { return e->key == key; });
    auto host_it = std::find_if(host_dataset_cache().begin(),
                                host_dataset_cache().end(),
                                [&](const auto& e) { return e.key == key; });

    if (dev_it != device_dataset_cache().end() && host_it != host_dataset_cache().end()) {
      device_dataset_ = *dev_it;
      host_dataset_   = raft::make_const_mdspan(host_it->data.view());
      return;
    }

    raft::resources res;
    auto s = raft::resource::get_cuda_stream(res);
    rmm::device_uvector<DataT> dev_data(static_cast<size_t>(ps.n_rows) * ps.dim, s);

    if (host_it != host_dataset_cache().end()) {
      raft::copy(dev_data.data(), host_it->data.data_handle(), dev_data.size(), s);
      raft::resource::sync_stream(res);
    } else {
      auto labels = raft::make_device_vector<IdxT, IdxT>(res, ps.n_rows);
      cuvs::test_helpers::make_blobs<DataT, IdxT>(res,
                                                  dev_data.data(),
                                                  labels.data_handle(),
                                                  static_cast<IdxT>(ps.n_rows),
                                                  static_cast<IdxT>(ps.dim),
                                                  IdxT{5},
                                                  DataT{1.0},
                                                  true,
                                                  DataT{-10.0},
                                                  DataT{10.0},
                                                  1234ULL);

      auto host_data = raft::make_host_matrix<DataT, IdxT>(ps.n_rows, ps.dim);
      raft::copy(host_data.data_handle(), dev_data.data(), dev_data.size(), s);
      raft::resource::sync_stream(res);
      host_dataset_cache().push_back(CachedHostDataset{key, std::move(host_data)});
      host_it = std::prev(host_dataset_cache().end());
    }

    auto dev_entry = std::shared_ptr<const CachedDeviceDataset>(
      new CachedDeviceDataset{key, res, std::move(dev_data)});
    device_dataset_cache().push_back(dev_entry);
    device_dataset_ = dev_entry;
    host_dataset_   = raft::make_const_mdspan(host_it->data.view());
  }

  void run()
  {
    size_t queries_size = static_cast<size_t>(ps.n_rows) * static_cast<size_t>(ps.k);

    std::vector<IdxT> indices_allNN(queries_size);
    std::vector<DistanceT> distances_allNN(queries_size);

    const auto& indices_bf = get_cached_ground_truth<DistanceT, DataT, IdxT>(
      handle_, device_dataset_->data, ps, queries_size);

    build_all_neighbors_graph(handle_,
                              device_dataset_->data,
                              host_dataset_,
                              indices_allNN,
                              distances_allNN,
                              ps,
                              queries_size);

    double min_recall = std::get<2>(ps.build_algo_metric_recall);

    EXPECT_TRUE(eval_recall(indices_bf, indices_allNN, ps.n_rows, ps.k, 0.01, min_recall, true));
  }

  void SetUp() override { ensure_datasets(); }

  void TearDown() override
  {
    raft::resource::sync_stream(handle_);
    device_dataset_.reset();
  }

 private:
  raft::device_resources_snmg handle_;
  cuda::stream_ref stream_;
  AllNeighborsInputs ps;
  std::shared_ptr<const CachedDeviceDataset> device_dataset_;
  raft::host_matrix_view<const DataT, IdxT> host_dataset_;
};

const std::vector<AllNeighborsInputs> inputsSingle =
  raft::util::itertools::product<AllNeighborsInputs>(
    {std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::L2Expanded, 0.9),
     std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::L2SqrtExpanded, 0.9),
     std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::InnerProduct, 0.9),
     std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::CosineExpanded, 0.9),
     std::make_tuple(IVF_PQ, cuvs::distance::DistanceType::L2Expanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::L2Expanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::L2SqrtExpanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::CosineExpanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::InnerProduct, 0.8)},
    {std::make_tuple(1lu, 2lu)},  // min_recall, n_clusters, overlap_factor
    {5000, 7151},                 // n_rows
    {64, 137},                    // dim
    {16, 23},                     // graph_degree
    {false},                      // data on host
    {false},                      // mutual_reach
    {false}                       // output on host
  );

const std::vector<AllNeighborsInputs> inputsSingleDataTransfer =
  raft::util::itertools::product<AllNeighborsInputs>(
    {std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::L2Expanded, 0.9),
     std::make_tuple(IVF_PQ, cuvs::distance::DistanceType::L2Expanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::InnerProduct, 0.8)},
    {std::make_tuple(1lu, 2lu)},  // min_recall, n_clusters, overlap_factor
    {5000},                       // n_rows
    {137},                        // dim
    {23},                         // graph_degree
    {true},                       // data on host
    {false},                      // mutual_reach
    {false, true}                 // output on host
  );

const std::vector<AllNeighborsInputs> inputsBatchLow =
  raft::util::itertools::product<AllNeighborsInputs>(
    {std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::L2Expanded, 0.9),
     std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::L2SqrtExpanded, 0.9),
     std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::CosineExpanded, 0.9),
     std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::InnerProduct, 0.9),
     std::make_tuple(IVF_PQ, cuvs::distance::DistanceType::L2Expanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::L2Expanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::L2SqrtExpanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::CosineExpanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::InnerProduct, 0.9)},
    {std::make_tuple(4lu, 2lu)},  // min_recall, n_clusters, overlap_factor
    {5000},                       // n_rows
    {64, 137},                    // dim
    {16, 23},                     // graph_degree
    {true},                       // data on host
    {false},                      // mutual_reach
    {true}                        // output on host
  );

const std::vector<AllNeighborsInputs> inputsBatchMed =
  raft::util::itertools::product<AllNeighborsInputs>(
    {std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::L2Expanded, 0.9),
     std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::L2SqrtExpanded, 0.9),
     std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::CosineExpanded, 0.9),
     std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::InnerProduct, 0.9),
     std::make_tuple(IVF_PQ, cuvs::distance::DistanceType::L2Expanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::L2Expanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::L2SqrtExpanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::CosineExpanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::InnerProduct, 0.9)},
    {std::make_tuple(7lu, 2lu)},  // min_recall, n_clusters, overlap_factor
    {7151},                       // n_rows
    {137},                        // dim
    {23},                         // graph_degree
    {true},                       // data on host
    {false},                      // mutual_reach
    {false}                       // output on host
  );

const std::vector<AllNeighborsInputs> inputsBatchHigh =
  raft::util::itertools::product<AllNeighborsInputs>(
    {std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::L2Expanded, 0.9),
     std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::L2SqrtExpanded, 0.9),
     std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::CosineExpanded, 0.9),
     std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::InnerProduct, 0.9),
     std::make_tuple(IVF_PQ, cuvs::distance::DistanceType::L2Expanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::L2Expanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::L2SqrtExpanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::CosineExpanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::InnerProduct, 0.9)},
    {std::make_tuple(10lu, 2lu)},  // min_recall, n_clusters, overlap_factor
    {5000},                        // n_rows
    {64},                          // dim
    {16},                          // graph_degree
    {true},                        // data on host
    {false},                       // mutual_reach
    {false}                        // output on host
  );

const std::vector<AllNeighborsInputs> mutualReachSingle =
  raft::util::itertools::product<AllNeighborsInputs>(
    {std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::L2Expanded, 0.9),
     std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::L2SqrtExpanded, 0.9),
     std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::CosineExpanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::L2Expanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::L2SqrtExpanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::CosineExpanded, 0.9)},
    {std::make_tuple(1lu, 2lu)},  // n_clusters, overlap_factor
    {5000, 7151},                 // n_rows
    {64, 137},                    // dim
    {16, 23},                     // graph_degree
    {false},                      // data on host
    {true},                       // mutual_reach
    {false}                       // output on host
  );
const std::vector<AllNeighborsInputs> mutualReachSingleDataTransfer =
  raft::util::itertools::product<AllNeighborsInputs>(
    {std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::L2Expanded, 0.9),
     std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::L2SqrtExpanded, 0.9),
     std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::CosineExpanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::L2Expanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::L2SqrtExpanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::CosineExpanded, 0.9)},
    {std::make_tuple(1lu, 2lu)},  // n_clusters, overlap_factor
    {5000},                       // n_rows
    {137},                        // dim
    {23},                         // graph_degree
    {true},                       // data on host
    {true},                       // mutual_reach
    {false, true}                 // output on host
  );

const std::vector<AllNeighborsInputs> mutualReachBatchLow =
  raft::util::itertools::product<AllNeighborsInputs>(
    {std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::L2Expanded, 0.9),
     std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::L2SqrtExpanded, 0.9),
     std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::CosineExpanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::L2Expanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::L2SqrtExpanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::CosineExpanded, 0.9)},
    {std::make_tuple(4lu, 2lu)},  // n_clusters, overlap_factor
    {5000},                       // n_rows
    {64, 137},                    // dim
    {16, 23},                     // graph_degree
    {true},                       // data on host
    {true},                       // mutual_reach
    {true}                        // output on host
  );
const std::vector<AllNeighborsInputs> mutualReachBatchMed =
  raft::util::itertools::product<AllNeighborsInputs>(
    {std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::L2Expanded, 0.9),
     std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::L2SqrtExpanded, 0.9),
     std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::CosineExpanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::L2Expanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::L2SqrtExpanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::CosineExpanded, 0.9)},
    {std::make_tuple(7lu, 2lu)},  // n_clusters, overlap_factor
    {5000},                       // n_rows
    {137},                        // dim
    {16},                         // graph_degree
    {true},                       // data on host
    {true},                       // mutual_reach
    {false}                       // output on host
  );
const std::vector<AllNeighborsInputs> mutualReachBatchHigh =
  raft::util::itertools::product<AllNeighborsInputs>(
    {std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::L2Expanded, 0.9),
     std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::L2SqrtExpanded, 0.9),
     std::make_tuple(BRUTE_FORCE, cuvs::distance::DistanceType::CosineExpanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::L2Expanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::L2SqrtExpanded, 0.9),
     std::make_tuple(NN_DESCENT, cuvs::distance::DistanceType::CosineExpanded, 0.9)},
    {std::make_tuple(10lu, 2lu)},  // n_clusters, overlap_factor
    {7151},                        // n_rows
    {64},                          // dim
    {23},                          // graph_degree
    {true},                        // data on host
    {true},                        // mutual_reach
    {false}                        // output on host
  );

}  // namespace cuvs::neighbors::all_neighbors
