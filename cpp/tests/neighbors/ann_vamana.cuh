/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../test_utils.cuh"
#include "ann_utils.cuh"
#include <cuda/stream>
#include <raft/core/resource/cuda_stream.hpp>

#include "cagra_padded_build_helpers.cuh"
#include "naive_knn.cuh"

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/vamana.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/logger.hpp>
#include <raft/linalg/add.cuh>
#include <raft/linalg/map.cuh>
#include <raft/random/rng.cuh>
#include <raft/util/itertools.hpp>

#include <rmm/device_buffer.hpp>

#include <gtest/gtest.h>

#include <thrust/sequence.h>

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cuvs::neighbors::vamana {

struct edge_op {
  template <typename Type, typename... UnusedArgs>
  constexpr RAFT_INLINE_FUNCTION auto operator()(const Type& in, UnusedArgs...) const
  {
    return in == raft::upper_bound<Type>() ? Type(0) : in;
  }
};

// Cast fp32 -> fp16 so the half tests can reuse the fp32 data-generation path.
struct cast_to_half_op {
  __device__ half operator()(float x) const { return __float2half(x); }
};

struct AnnVamanaInputs {
  int n_rows;
  int dim;
  int graph_degree;
  int visited_size;
  double max_fraction;
  cuvs::distance::DistanceType metric;
  bool host_dataset;
  int reverse_batchsize;
  double insert_iters;

  // cagra search params
  int n_queries;
  int k;
  cagra::search_algo algo;
  int max_queries;
  int itopk_size;
  int search_width;
  double min_recall;
};

template <typename DataT, typename IdxT>
inline void CheckGraph(vamana::index<DataT, IdxT>* index_,
                       AnnVamanaInputs inputs,
                       cudaStream_t stream)
{
  EXPECT_TRUE(index_->graph().size() == (inputs.n_rows * inputs.graph_degree));
  EXPECT_TRUE(index_->graph().extent(0) == inputs.n_rows);
  EXPECT_TRUE(index_->graph().extent(1) == inputs.graph_degree);

  // Copy graph to host
  auto h_graph = raft::make_host_matrix<IdxT, int64_t>(inputs.n_rows, inputs.graph_degree);
  raft::copy(h_graph.data_handle(), index_->graph().data_handle(), index_->graph().size(), stream);
  RAFT_CUDA_TRY(cudaStreamSynchronize(stream));

  size_t edge_count = 0;
  int max_degree    = 0;
  for (int i = 0; i < h_graph.extent(0); i++) {
    int temp_degree = 0;
    for (int j = 0; j < h_graph.extent(1); j++) {
      if (h_graph(i, j) < (uint32_t)(inputs.n_rows)) temp_degree++;
    }
    if (temp_degree > max_degree) max_degree = temp_degree;
    edge_count += (size_t)temp_degree;
  }

  // Tests for acceptable range of edges - low dim can also impact this
  // Minimum expected maximum degree across the whole graph
  EXPECT_TRUE(max_degree >= std::min(inputs.graph_degree, inputs.dim));

  float max_edges = (float)(inputs.n_rows * std::min(inputs.graph_degree, inputs.dim));

  RAFT_LOG_INFO("dim:%d, degree:%d, visited_size:%d, Total edges:%lu, Maximum edges:%lu",
                inputs.dim,
                inputs.graph_degree,
                inputs.visited_size,
                edge_count,
                (size_t)max_edges);

  // Graph won't always be full, but <75% is very unlikely
  EXPECT_TRUE(((float)edge_count / max_edges) > 0.75);
}

template <typename DistanceT, typename DataT, typename IdxT>
class AnnVamanaTest : public ::testing::TestWithParam<AnnVamanaInputs> {
 public:
  AnnVamanaTest()
    : handle_(*suite_handle_),
      stream_(raft::resource::get_cuda_stream(handle_)),
      ps(::testing::TestWithParam<AnnVamanaInputs>::GetParam())
  {
    const char* ci = std::getenv("CI");
    if (ci && std::string(ci) == "true") {
      const char* rapids_dataset_root_dir = std::getenv("RAPIDS_DATASET_ROOT_DIR");
      EXPECT_TRUE(rapids_dataset_root_dir);
      test_data_dir_ = std::string(rapids_dataset_root_dir);
    } else {
      test_data_dir_ = std::string(TEST_DATA_DIR);
    }
  }

  static void SetUpTestSuite() { suite_handle_ = std::make_unique<raft::resources>(); }

  static void TearDownTestSuite()
  {
    if (suite_handle_) { raft::resource::sync_stream(*suite_handle_); }
    dataset_cache_.clear();
    naive_cache_.clear();
    codebooks_cache_.reset();
    suite_handle_.reset();
  }

 protected:
  void testVamana()
  {
    vamana::index_params index_params;
    index_params.metric            = ps.metric;
    index_params.graph_degree      = ps.graph_degree;
    index_params.visited_size      = ps.visited_size;
    index_params.max_fraction      = ps.max_fraction;
    index_params.reverse_batchsize = ps.reverse_batchsize;
    index_params.vamana_iters      = ps.insert_iters;

    // use randomized codebooks to test serialization & quantization code path
    if (ps.dim == 384 && std::is_same_v<DataT, int8_t>) {
      if (!codebooks_cache_) {
        codebooks_cache_ = vamana::deserialize_codebooks(
          test_data_dir_ + "/neighbors/ann_vamana/randomized_codebooks/384_int8", ps.dim);
      }
      index_params.codebooks = codebooks_cache_;
    }
    if (ps.dim == 64 && std::is_same_v<DataT, float>) {
      if (!codebooks_cache_) {
        codebooks_cache_ = vamana::deserialize_codebooks(
          test_data_dir_ + "/neighbors/ann_vamana/randomized_codebooks/64_float", ps.dim);
      }
      index_params.codebooks = codebooks_cache_;
    }

    const auto& database       = dataset_->database;
    const auto& search_queries = dataset_->search_queries;
    auto database_view =
      raft::make_device_matrix_view<const DataT, int64_t>(database.data(), ps.n_rows, ps.dim);

    vamana::index<DataT, IdxT> index(handle_);
    if (ps.host_dataset) {
      auto database_host = raft::make_host_matrix<DataT, int64_t>(ps.n_rows, ps.dim);
      raft::copy(database_host.data_handle(), database.data(), database.size(), stream_);
      raft::resource::sync_stream(handle_);
      auto database_host_view = raft::make_host_matrix_view<const DataT, int64_t>(
        database_host.data_handle(), ps.n_rows, ps.dim);

      index = vamana::build(handle_, index_params, database_host_view);
    } else {
      index = vamana::build(handle_, index_params, database_view);
    };

    CheckGraph<DataT, IdxT>(&index, ps, stream_.get());

    tmp_index_file index_file;
    vamana::serialize(handle_, index_file.filename, index);
    std::error_code ec;
    std::filesystem::remove(index_file.filename + ".data", ec);
    if (index_params.codebooks) {
      const std::string sa_prefix = index_file.filename + "_sector_aligned";
      vamana::serialize(handle_, sa_prefix, index, true, true);
      EXPECT_TRUE(std::filesystem::file_size(sa_prefix + "_disk.index") > 0u);
      EXPECT_TRUE(std::filesystem::file_size(sa_prefix + ".data") > 0u);
      EXPECT_TRUE(std::filesystem::file_size(sa_prefix + "_pq_compressed.bin") > 0u);
      std::filesystem::remove(sa_prefix + "_disk.index", ec);
      std::filesystem::remove(sa_prefix + ".data", ec);
      std::filesystem::remove(sa_prefix + "_pq_compressed.bin", ec);
    }

    // Test recall by searching with CAGRA search
    if (ps.graph_degree < 256) {  // CAGRA search result buffer cannot support larger graph degree
      size_t queries_size = ps.n_queries * ps.k;
      std::vector<IdxT> indices_Cagra(queries_size);
      std::vector<DistanceT> distances_Cagra(queries_size);
      const auto& naive = get_naive_knn();

      // Replace invalid edges with an edge to node 0
      auto graph_valid = raft::make_device_matrix<IdxT, int64_t>(
        handle_, index.graph().extent(0), index.graph().extent(1));
      raft::linalg::map(handle_, graph_valid.view(), edge_op{}, index.graph());

      auto cagra_index = cagra::device_padded_index<DataT, IdxT>(
        handle_, ps.metric, dataset_->cagra_base.view, raft::make_const_mdspan(graph_valid.view()));

      cagra::search_params search_params;
      search_params.algo        = ps.algo;
      search_params.max_queries = ps.max_queries;
      search_params.team_size   = 0;

      rmm::device_uvector<DistanceT> distances_dev(queries_size, stream_);
      rmm::device_uvector<IdxT> indices_dev(queries_size, stream_);

      auto search_queries_view = raft::make_device_matrix_view<const DataT, int64_t>(
        search_queries.data(), ps.n_queries, ps.dim);
      auto indices_out_view =
        raft::make_device_matrix_view<IdxT, int64_t>(indices_dev.data(), ps.n_queries, ps.k);
      auto dists_out_view =
        raft::make_device_matrix_view<DistanceT, int64_t>(distances_dev.data(), ps.n_queries, ps.k);

      cagra::search(
        handle_, search_params, cagra_index, search_queries_view, indices_out_view, dists_out_view);
      raft::update_host(distances_Cagra.data(), distances_dev.data(), queries_size, stream_);
      raft::update_host(indices_Cagra.data(), indices_dev.data(), queries_size, stream_);

      raft::resource::sync_stream(handle_);

      double min_recall = ps.min_recall;
      EXPECT_TRUE(eval_neighbours(naive.indices,
                                  indices_Cagra,
                                  naive.distances,
                                  distances_Cagra,
                                  ps.n_queries,
                                  ps.k,
                                  0.003,
                                  min_recall));
    }
  }

  struct dataset_key {
    int n_rows;
    int dim;
    int n_queries;
    bool operator==(const dataset_key&) const = default;
  };

  struct cached_dataset {
    dataset_key key;
    rmm::device_uvector<DataT> database;
    rmm::device_uvector<DataT> search_queries;
    cuvs::neighbors::test::padded_device_matrix_for_cagra<DataT> cagra_base;

    cached_dataset(dataset_key k,
                   raft::resources const& res,
                   rmm::device_uvector<DataT>&& db,
                   rmm::device_uvector<DataT>&& q)
      : key(k),
        database(std::move(db)),
        search_queries(std::move(q)),
        cagra_base(
          res,
          raft::make_device_matrix_view<const DataT, int64_t>(database.data(), k.n_rows, k.dim))
    {
      raft::resource::sync_stream(res);
    }
  };

  struct naive_key {
    int n_rows;
    int dim;
    int n_queries;
    int k;
    cuvs::distance::DistanceType metric;
    bool operator==(const naive_key&) const = default;
  };

  struct cached_naive {
    naive_key key;
    std::vector<IdxT> indices;
    std::vector<DistanceT> distances;
  };

  inline static std::unique_ptr<raft::resources> suite_handle_;
  inline static std::vector<std::shared_ptr<const cached_dataset>> dataset_cache_;
  inline static std::vector<cached_naive> naive_cache_;
  inline static std::optional<vamana::codebook_params<float>> codebooks_cache_;

  std::shared_ptr<const cached_dataset> get_dataset()
  {
    const dataset_key key{ps.n_rows, ps.dim, ps.n_queries};
    auto it = std::find_if(dataset_cache_.begin(), dataset_cache_.end(), [&](const auto& entry) {
      return entry->key == key;
    });
    if (it != dataset_cache_.end()) { return *it; }

    auto& res = handle_;
    auto s    = raft::resource::get_cuda_stream(res);
    rmm::device_uvector<DataT> db(static_cast<size_t>(ps.n_rows) * ps.dim, s);
    rmm::device_uvector<DataT> q(static_cast<size_t>(ps.n_queries) * ps.dim, s);
    raft::random::RngState r(1234ULL);
    if constexpr (std::is_same<DataT, float>{}) {
      raft::random::normal(res, r, db.data(), ps.n_rows * ps.dim, DataT(0.1), DataT(2.0));
      raft::random::normal(res, r, q.data(), ps.n_queries * ps.dim, DataT(0.1), DataT(2.0));
    } else if constexpr (std::is_same_v<DataT, half>) {
      // raft::random::normal requires std::is_floating_point (excludes half), so generate
      // the data as fp32 using the same distribution as the float path and cast to fp16.
      rmm::device_uvector<float> database_f32(static_cast<size_t>(ps.n_rows) * ps.dim, s);
      rmm::device_uvector<float> queries_f32(static_cast<size_t>(ps.n_queries) * ps.dim, s);
      raft::random::normal(res, r, database_f32.data(), ps.n_rows * ps.dim, 0.1f, 2.0f);
      raft::random::normal(res, r, queries_f32.data(), ps.n_queries * ps.dim, 0.1f, 2.0f);
      raft::linalg::map(
        res,
        raft::make_device_vector_view<half, int64_t>(db.data(), (int64_t)ps.n_rows * ps.dim),
        cast_to_half_op{},
        raft::make_device_vector_view<const float, int64_t>(database_f32.data(),
                                                            (int64_t)ps.n_rows * ps.dim));
      raft::linalg::map(
        res,
        raft::make_device_vector_view<half, int64_t>(q.data(), (int64_t)ps.n_queries * ps.dim),
        cast_to_half_op{},
        raft::make_device_vector_view<const float, int64_t>(queries_f32.data(),
                                                            (int64_t)ps.n_queries * ps.dim));
    } else {
      raft::random::uniformInt(res, r, db.data(), ps.n_rows * ps.dim, DataT(1), DataT(20));
      raft::random::uniformInt(res, r, q.data(), ps.n_queries * ps.dim, DataT(1), DataT(20));
    }

    auto entry = std::make_shared<cached_dataset>(key, res, std::move(db), std::move(q));
    dataset_cache_.push_back(entry);
    return entry;
  }

  const cached_naive& get_naive_knn()
  {
    const naive_key key{ps.n_rows, ps.dim, ps.n_queries, ps.k, ps.metric};
    auto it = std::find_if(naive_cache_.begin(), naive_cache_.end(), [&](const auto& entry) {
      return entry.key == key;
    });
    if (it != naive_cache_.end()) { return *it; }

    size_t queries_size = static_cast<size_t>(ps.n_queries) * ps.k;
    cached_naive entry{key, std::vector<IdxT>(queries_size), std::vector<DistanceT>(queries_size)};
    rmm::device_uvector<DistanceT> distances_naive_dev(queries_size, stream_);
    rmm::device_uvector<IdxT> indices_naive_dev(queries_size, stream_);

    cuvs::neighbors::naive_knn<DistanceT, DataT, IdxT>(handle_,
                                                       distances_naive_dev.data(),
                                                       indices_naive_dev.data(),
                                                       dataset_->search_queries.data(),
                                                       dataset_->database.data(),
                                                       ps.n_queries,
                                                       ps.n_rows,
                                                       ps.dim,
                                                       ps.k,
                                                       ps.metric);
    raft::update_host(entry.distances.data(), distances_naive_dev.data(), queries_size, stream_);
    raft::update_host(entry.indices.data(), indices_naive_dev.data(), queries_size, stream_);
    raft::resource::sync_stream(handle_);

    naive_cache_.push_back(std::move(entry));
    return naive_cache_.back();
  }

  void SetUp() override { dataset_ = get_dataset(); }

  void TearDown() override
  {
    raft::resource::sync_stream(handle_);
    dataset_.reset();
  }

 private:
  raft::resources& handle_;
  cuda::stream_ref stream_;
  AnnVamanaInputs ps;
  std::shared_ptr<const cached_dataset> dataset_;
  std::string test_data_dir_;
};

inline std::vector<AnnVamanaInputs> generate_inputs()
{
  // The degree-32 sweep uses reverse_batchsize = 100 only, because reverse_batchsize doesn't
  // change the graph. After each batch of inserts, batched_insert_vamana splits the distinct
  // destination nodes of the reverse edges into chunks of min(reverse_batchsize, n_rows) nodes.
  // The chunks share no nodes, and the new edge list of a node depends only on its previous list,
  // its reverse candidates and the dataset. The rand() calls (insert order and medoid) don't
  // depend on it either. With n_rows = 1000, 100 gives several chunks per pass.
  std::vector<AnnVamanaInputs> inputs = raft::util::itertools::product<AnnVamanaInputs>(
    {1000},
    {1, 3, 5, 7, 8, 17, 64, 128, 137, 192, 256, 384, 512, 619, 1024},
    {32},       // graph degree
    {64, 256},  // visited_size
    {0.06, 0.1},
    {cuvs::distance::DistanceType::L2Expanded},
    {false},
    {100},  // reverse_batchsize
    {1.0, 1.5},
    {100},
    {10},
    {cagra::search_algo::AUTO},
    {100},
    {64},
    {1},
    {0.2});

  // One chunk per pass (reverse_batchsize >= n_rows, e.g. the default 1e6): each degree-32
  // configuration at one dim here, and every degree 64/128/256 case below.
  const auto n_degree_32 = inputs.size();
  for (std::size_t i = 0; i < n_degree_32; i++) {
    if (inputs[i].dim != 137) { continue; }
    auto single_chunk              = inputs[i];
    single_chunk.reverse_batchsize = 1000000;
    inputs.push_back(single_chunk);
  }

  std::vector<AnnVamanaInputs> inputs2 = raft::util::itertools::product<AnnVamanaInputs>(
    {1000},
    {1, 3, 5, 7, 8, 17, 64, 128, 137, 192, 256, 384, 512, 619, 1024},
    {64},        // graph degree
    {128, 512},  // visited_size
    {0.06},
    {cuvs::distance::DistanceType::L2Expanded},
    {false},
    {1000000},
    {1.0},
    {100},
    {10},
    {cagra::search_algo::AUTO},
    {100},
    {32},
    {1},
    {0.2});
  inputs.insert(inputs.end(), inputs2.begin(), inputs2.end());

  inputs2 = raft::util::itertools::product<AnnVamanaInputs>(
    {1000},
    {1, 3, 5, 7, 8, 17, 64, 128, 137, 192, 256, 384, 512, 619, 1024},
    {128},  // graph degree
    {256},  // visited_size
    {0.06},
    {cuvs::distance::DistanceType::L2Expanded},
    {false},
    {1000000},
    {1.0},
    {100},
    {10},
    {cagra::search_algo::AUTO},
    {100},
    {64},
    {1},
    {0.2});
  inputs.insert(inputs.end(), inputs2.begin(), inputs2.end());

  inputs2 = raft::util::itertools::product<AnnVamanaInputs>(
    {1000},
    {1, 3, 5, 7, 8, 17, 64, 128, 137, 192, 256, 384, 512, 619, 1024},
    {256},        // graph degree
    {512, 1024},  // visited_size
    {0.06},
    {cuvs::distance::DistanceType::L2Expanded},
    {false},
    {1000000},
    {1.0},
    {100},
    {10},
    {cagra::search_algo::AUTO},
    {100},
    {64},
    {1},
    {0.2});
  inputs.insert(inputs.end(), inputs2.begin(), inputs2.end());

  return inputs;
}

const std::vector<AnnVamanaInputs> inputs = generate_inputs();

}  // namespace cuvs::neighbors::vamana
