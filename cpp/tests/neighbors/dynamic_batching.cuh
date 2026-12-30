/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "ann_utils.cuh"

#include <gtest/gtest.h>

#include <cuvs/neighbors/dynamic_batching.hpp>

#include "../cuvs_test_helpers.hpp"
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_resources.hpp>

#include <rmm/cuda_stream_pool.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <cstdint>
#include <future>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cuvs::neighbors::dynamic_batching {

struct dynamic_batching_spec {
  int64_t n_queries                   = 1000;
  int64_t n_rows                      = 100000;
  int64_t dim                         = 128;
  int64_t k                           = 10;
  int64_t max_batch_size              = 64;
  size_t n_queues                     = 3;
  bool conservative_dispatch          = false;
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded;
  int64_t max_concurrent_threads      = 128;
  /** The batched search must reach at least this fraction of the direct search's recall. */
  double min_recall_ratio = 0.975;
};

inline ::std::ostream& operator<<(::std::ostream& os, const dynamic_batching_spec& p)
{
  os << "{n_queries=" << p.n_queries;
  os << ", dataset shape=" << p.n_rows << "x" << p.dim;
  os << ", metric=" << print_metric{p.metric};
  os << ", k=" << p.k;
  os << ", max_batch_size=" << p.max_batch_size;
  os << ", n_queues=" << p.n_queues;
  os << ", conservative_dispatch=" << p.conservative_dispatch;
  os << '}';
  return os;
}

template <typename DataT, typename IdxT, typename UpstreamT>
using build_function = UpstreamT(const raft::resources&,
                                 const typename UpstreamT::index_params_type&,
                                 raft::device_matrix_view<const DataT, int64_t, raft::row_major>);

template <typename DataT, typename IdxT, typename UpstreamT>
using search_function = void(const raft::resources&,
                             const typename UpstreamT::search_params_type& params,
                             const UpstreamT& index,
                             raft::device_matrix_view<const DataT, int64_t, raft::row_major>,
                             raft::device_matrix_view<IdxT, int64_t, raft::row_major>,
                             raft::device_matrix_view<float, int64_t, raft::row_major>,
                             const cuvs::neighbors::filtering::base_filter&);

template <typename DataT,
          typename IdxT,
          typename UpstreamT,
          build_function<DataT, IdxT, UpstreamT> UpstreamBuildF,
          search_function<DataT, IdxT, UpstreamT> UpstreamSearchF>
struct dynamic_batching_test : public ::testing::TestWithParam<dynamic_batching_spec> {
  using distance_type = float;
  using data_type     = DataT;
  using index_type    = IdxT;
  using upstream_type = UpstreamT;

  dynamic_batching_spec ps = ::testing::TestWithParam<dynamic_batching_spec>::GetParam();
  raft::resources res;

  // input data
  std::optional<raft::device_matrix<data_type, int64_t>> queries            = std::nullopt;
  std::optional<raft::device_matrix<index_type, int64_t>> neighbors_upsm    = std::nullopt;
  std::optional<raft::device_matrix<index_type, int64_t>> neighbors_dynb    = std::nullopt;
  std::optional<raft::device_matrix<distance_type, int64_t>> distances_upsm = std::nullopt;
  std::optional<raft::device_matrix<distance_type, int64_t>> distances_dynb = std::nullopt;

  // build parameters
  cuvs::neighbors::index_params build_params_base{ps.metric};
  typename upstream_type::index_params_type build_params_upsm{build_params_base};
  dynamic_batching::index_params build_params_dynb{
    build_params_base, ps.k, ps.max_batch_size, ps.n_queues, ps.conservative_dispatch};

  // search parameters
  typename upstream_type::search_params_type search_params_upsm{};
  dynamic_batching::search_params search_params_dynb{};

  // indexes
  std::shared_ptr<upstream_type> index_upsm                                = nullptr;
  std::optional<dynamic_batching::index<data_type, index_type>> index_dynb = std::nullopt;

  /*
    The upstream index depends only on the dataset (generated from a fixed seed) and the upstream
    build parameters, which are the same for all parameterizations of a test. Build it once per
    test and share it between the parameterizations. The dataset it was built from is kept alive
    with it, because some index types only hold a view of the dataset. Ground truth and direct
    upstream recall depend only on `(n_queries, k)` for a given upstream index and search params,
    so cache them per `(n_queries, k)` along with the worker stream pool.
   */
  struct reference_result {
    std::vector<index_type> ground_truth_host;
    double recall_upsm = 0.0;
  };

  struct upstream_cache {
    std::string dataset_key;
    std::optional<raft::device_matrix<data_type, int64_t>> dataset = std::nullopt;
    raft::random::RngState queries_rng{666ULL};
    std::string key;
    std::shared_ptr<upstream_type> index = nullptr;
    std::map<std::pair<int64_t, int64_t>, reference_result> reference_results;
    std::unique_ptr<rmm::cuda_stream_pool> worker_streams = nullptr;
  };
  static upstream_cache& cache()
  {
    static upstream_cache c{};
    return c;
  }

  static void TearDownTestSuite() { cache() = upstream_cache{}; }

  void build_all()
  {
    index_dynb.reset();
    index_upsm.reset();
    auto key = std::string{::testing::UnitTest::GetInstance()->current_test_info()->name()};
    key      = key.substr(0, key.find('/')) + "/" + std::to_string(ps.n_rows) + "x" +
          std::to_string(ps.dim) + "/" + std::to_string(static_cast<int>(ps.metric));
    if (cache().key != key) {
      cache().index.reset();
      cache().reference_results.clear();
      cache().index = std::make_shared<upstream_type>(
        UpstreamBuildF(res, build_params_upsm, cache().dataset->view()));
      cache().key = key;
    }
    index_upsm = cache().index;
    index_dynb.emplace(res, build_params_dynb, *index_upsm, search_params_upsm);
  }

  void search_all()
  {
    // Search using upstream index - all queries at once (cached per (n_queries, k))
    const auto ref_key = std::make_pair(ps.n_queries, ps.k);
    if (cache().reference_results.find(ref_key) == cache().reference_results.end()) {
      neighbors_upsm.emplace(
        raft::make_device_matrix<index_type, int64_t>(res, ps.n_queries, ps.k));
      distances_upsm.emplace(
        raft::make_device_matrix<distance_type, int64_t>(res, ps.n_queries, ps.k));
      UpstreamSearchF(res,
                      search_params_upsm,
                      *index_upsm,
                      queries->view(),
                      neighbors_upsm->view(),
                      distances_upsm->view(),
                      filtering::none_sample_filter{});
    }
    // Always sync res so async dataset/query RNG fills in SetUp() finish before worker streams read
    // them.
    raft::resource::sync_stream(res);

    // Search with dynamic batching
    // Streaming scenario: reuse concurrent worker streams across parameterizations
    if (!cache().worker_streams ||
        cache().worker_streams->get_pool_size() < static_cast<size_t>(ps.max_concurrent_threads)) {
      cache().worker_streams = std::make_unique<rmm::cuda_stream_pool>(ps.max_concurrent_threads);
    }
    auto& worker_streams = *cache().worker_streams;
    std::vector<std::future<void>> futures(ps.max_concurrent_threads);
    std::vector<raft::resources> resource_pool(0);
    for (int64_t i = 0; i < ps.max_concurrent_threads; i++) {
      resource_pool.push_back(res);  // copies the resource
      raft::resource::set_cuda_stream(resource_pool[i], worker_streams.get_stream(i));
    }

    // Try multiple batch sizes in a round-robin to improve test coverage
    std::vector<int64_t> minibatch_sizes{1, 3, 7, 10};
    auto get_bs = [&minibatch_sizes](auto i) {
      return minibatch_sizes[i % minibatch_sizes.size()];
    };
    int64_t i = 0;
    for (int64_t offset = 0; offset < ps.n_queries; offset += get_bs(i++)) {
      auto bs = std::min<int64_t>(get_bs(i), ps.n_queries - offset);
      auto j  = i % ps.max_concurrent_threads;
      // wait for previous job in the same slot to finish (and rethrow its errors)
      if (i >= ps.max_concurrent_threads) { futures[j].get(); }
      // submit a new job
      futures[j] = std::async(
        std::launch::async,
        [&res       = resource_pool[j],
         &params    = search_params_dynb,
         index      = index_dynb.value(),
         query_view = raft::make_device_matrix_view<data_type, int64_t>(
           queries->data_handle() + offset * ps.dim, bs, ps.dim),
         neighbors_view = raft::make_device_matrix_view<index_type, int64_t>(
           neighbors_dynb->data_handle() + offset * ps.k, bs, ps.k),
         distances_view = raft::make_device_matrix_view<distance_type, int64_t>(
           distances_dynb->data_handle() + offset * ps.k, bs, ps.k)]() {
          dynamic_batching::search(res, params, index, query_view, neighbors_view, distances_view);
        });
    }

    // finalize all resources
    for (int64_t j = 0; j < ps.max_concurrent_threads && j < i; j++) {
      futures[j].get();
      raft::resource::sync_stream(resource_pool[j]);
    }
    raft::resource::sync_stream(res);
  }

  /*
    Check the recall of the dynamic batching generated neighbors against the recall of the upstream
    index. They both may be imperfect w.r.t. the ground truth, but batching shouldn't lower the
    recall by much.
   */
  void check_neighbors()
  {
    auto stream         = raft::resource::get_cuda_stream(res);
    size_t queries_size = ps.n_queries * ps.k;
    const auto ref_key  = std::make_pair(ps.n_queries, ps.k);
    auto ref_it         = cache().reference_results.find(ref_key);
    if (ref_it == cache().reference_results.end()) {
      auto ground_truth_dev =
        raft::make_device_matrix<index_type, int64_t>(res, ps.n_queries, ps.k);
      auto ground_truth_dist =
        raft::make_device_matrix<distance_type, int64_t>(res, ps.n_queries, ps.k);
      cuvs::test_helpers::naive_knn<distance_type, data_type, index_type>(
        res,
        ground_truth_dist.data_handle(),
        ground_truth_dev.data_handle(),
        queries->data_handle(),
        cache().dataset->data_handle(),
        ps.n_queries,
        ps.n_rows,
        ps.dim,
        ps.k,
        ps.metric);
      reference_result ref;
      ref.ground_truth_host.resize(queries_size);
      std::vector<index_type> neighbors_upsm_host(queries_size);
      raft::copy(
        ref.ground_truth_host.data(), ground_truth_dev.data_handle(), queries_size, stream);
      raft::copy(neighbors_upsm_host.data(), neighbors_upsm->data_handle(), queries_size, stream);
      raft::resource::sync_stream(res);
      ref.recall_upsm =
        std::get<0>(calc_recall(ref.ground_truth_host, neighbors_upsm_host, ps.n_queries, ps.k));
      ref_it = cache().reference_results.emplace(ref_key, std::move(ref)).first;
    }

    std::vector<index_type> neighbors_dynb_host(queries_size);
    raft::copy(neighbors_dynb_host.data(), neighbors_dynb->data_handle(), queries_size, stream);
    raft::resource::sync_stream(res);

    const double recall_upsm = ref_it->second.recall_upsm;
    const double recall_dynb = std::get<0>(
      calc_recall(ref_it->second.ground_truth_host, neighbors_dynb_host, ps.n_queries, ps.k));
    RAFT_LOG_INFO(
      "dynamic batching %s (n_queries=%ld, k=%ld, conservative_dispatch=%d): recall upstream=%f, "
      "batched=%f, ratio=%f (required >= %f)",
      ::testing::UnitTest::GetInstance()->current_test_info()->name(),
      static_cast<long>(ps.n_queries),
      static_cast<long>(ps.k),
      static_cast<int>(ps.conservative_dispatch),
      recall_upsm,
      recall_dynb,
      recall_dynb / recall_upsm,
      ps.min_recall_ratio);
    EXPECT_GE(recall_dynb, ps.min_recall_ratio * recall_upsm)
      << "batched recall " << recall_dynb << " vs upstream recall " << recall_upsm << " for " << ps;
    EXPECT_TRUE(check_unique_indices(neighbors_dynb_host, ps.n_queries, ps.k)) << ps;
  }

  void SetUp() override
  {
    queries.emplace(raft::make_device_matrix<data_type, int64_t>(res, ps.n_queries, ps.dim));
    neighbors_dynb.emplace(raft::make_device_matrix<index_type, int64_t>(res, ps.n_queries, ps.k));
    distances_dynb.emplace(
      raft::make_device_matrix<distance_type, int64_t>(res, ps.n_queries, ps.k));

    auto dataset_key = std::to_string(ps.n_rows) + "x" + std::to_string(ps.dim);
    if (cache().dataset_key != dataset_key) {
      cache().index.reset();
      cache().key.clear();
      cache().reference_results.clear();
      cache().dataset.emplace(raft::make_device_matrix<data_type, int64_t>(res, ps.n_rows, ps.dim));
      raft::random::RngState rng(666ULL);
      if constexpr (std::is_same_v<data_type, float> || std::is_same_v<data_type, half>) {
        cuvs::test_helpers::uniform(res,
                                    rng,
                                    cache().dataset->data_handle(),
                                    cache().dataset->size(),
                                    data_type(0.1),
                                    data_type(2.0));
      } else {
        cuvs::test_helpers::uniform_int(res,
                                        rng,
                                        cache().dataset->data_handle(),
                                        cache().dataset->size(),
                                        data_type(1),
                                        data_type(20));
      }
      cache().queries_rng = rng;
      cache().dataset_key = dataset_key;
    }

    auto rng = cache().queries_rng;
    if constexpr (std::is_same_v<data_type, float> || std::is_same_v<data_type, half>) {
      cuvs::test_helpers::uniform(
        res, rng, queries->data_handle(), queries->size(), data_type(0.1), data_type(2.0));
    } else {
      cuvs::test_helpers::uniform_int(
        res, rng, queries->data_handle(), queries->size(), data_type(1), data_type(20));
    }
    raft::resource::sync_stream(res);
  }

  void TearDown() override
  {
    index_dynb.reset();
    index_upsm.reset();
    queries.reset();
    neighbors_upsm.reset();
    neighbors_dynb.reset();
    distances_upsm.reset();
    distances_dynb.reset();
    raft::resource::sync_stream(res);
  }
};

inline std::vector<dynamic_batching_spec> generate_inputs()
{
  std::vector<dynamic_batching_spec> inputs{dynamic_batching_spec{}};

  // With fewer queries the recall is measured over fewer neighbors, so it varies more.
  for (auto [alt_n_queries, alt_min_recall_ratio] :
       std::vector<std::pair<int64_t, double>>{{10, 0.85}, {50, 0.92}, {100, 0.95}}) {
    dynamic_batching_spec input{};
    input.n_queries        = alt_n_queries;
    input.min_recall_ratio = alt_min_recall_ratio;
    inputs.push_back(input);
  }

  for (auto alt_k : {100, 200}) {
    dynamic_batching_spec input{};
    input.k = alt_k;
    inputs.push_back(input);
  }

  for (auto alt_max_batch_size : {4, 16, 128, 256, 512, 1024}) {
    dynamic_batching_spec input{};
    input.max_batch_size = alt_max_batch_size;
    inputs.push_back(input);
  }

  for (auto alt_n_queues : {1, 2, 16, 32}) {
    dynamic_batching_spec input{};
    input.n_queues = alt_n_queues;
    inputs.push_back(input);
  }

  for (auto alt_max_concurrent_threads : {1, 2, 16, 32}) {
    dynamic_batching_spec input{};
    input.max_concurrent_threads = alt_max_concurrent_threads;
    inputs.push_back(input);
  }

  {
    auto n = inputs.size();
    for (size_t i = 0; i < n; i++) {
      auto input                  = inputs[i];
      input.conservative_dispatch = !input.conservative_dispatch;
      inputs.push_back(input);
    }
  }

  return inputs;
}

const std::vector<dynamic_batching_spec> inputs = generate_inputs();

}  // namespace cuvs::neighbors::dynamic_batching
