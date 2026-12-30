/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../test_utils.cuh"
#include "ann_utils.cuh"
#include "cagra_padded_build_helpers.cuh"

#include <cstdint>
#include <cuda/stream>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/hnsw.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/itertools.hpp>

#include "../cuvs_test_helpers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cuvs::neighbors::hnsw {

struct AnnHNSWInputs {
  int n_rows;
  int dim;
  int graph_degree;
  cuvs::distance::DistanceType metric;
  int k;
  int n_queries;
  int ef;
  double min_recall;
};

inline ::std::ostream& operator<<(::std::ostream& os, const AnnHNSWInputs& p)
{
  os << "dataset shape=" << p.n_rows << "x" << p.dim << ", graph_degree=" << p.graph_degree
     << ", metric="
     << cuvs::neighbors::print_metric{static_cast<cuvs::distance::DistanceType>((int)p.metric)}
     << ", ef=" << (p.ef);
  return os;
}

template <typename DistanceT, typename DataT, typename IdxT>
class AnnHNSWTest : public ::testing::TestWithParam<AnnHNSWInputs> {
 public:
  AnnHNSWTest()
    : stream_(raft::resource::get_cuda_stream(handle_)),
      ps(::testing::TestWithParam<AnnHNSWInputs>::GetParam())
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
    int n_queries;
    bool operator==(const DatasetKey&) const = default;
  };

  struct CachedDataset {
    DatasetKey key;
    raft::resources res;
    rmm::device_uvector<DataT> database;
    rmm::device_uvector<DataT> queries;
    std::vector<DataT> queries_h;
    cuvs::neighbors::test::padded_device_matrix_for_cagra<DataT> padded;

    CachedDataset(DatasetKey k,
                  raft::resources r,
                  rmm::device_uvector<DataT>&& db,
                  rmm::device_uvector<DataT>&& q,
                  std::vector<DataT>&& q_h)
      : key(k),
        res(r),
        database(std::move(db)),
        queries(std::move(q)),
        queries_h(std::move(q_h)),
        padded(
          res,
          raft::make_device_matrix_view<const DataT, int64_t>(database.data(), k.n_rows, k.dim))
    {
      raft::resource::sync_stream(res);
    }
  };

  struct NaiveKey {
    int n_rows;
    int dim;
    int n_queries;
    int k;
    cuvs::distance::DistanceType metric;
    bool operator==(const NaiveKey&) const = default;
  };

  struct CachedNaive {
    NaiveKey key;
    std::vector<IdxT> indices;
    std::vector<DistanceT> distances;
  };

  static std::shared_ptr<const CachedDataset>& cached_dataset()
  {
    static std::shared_ptr<const CachedDataset> cache;
    return cache;
  }

  static std::vector<CachedNaive>& naive_cache()
  {
    static std::vector<CachedNaive> cache;
    return cache;
  }

  std::shared_ptr<const CachedDataset> get_dataset()
  {
    const DatasetKey key{ps.n_rows, ps.dim, ps.n_queries};
    if (cached_dataset() && cached_dataset()->key == key) { return cached_dataset(); }

    naive_cache().clear();
    raft::resources res;
    auto s = raft::resource::get_cuda_stream(res);
    rmm::device_uvector<DataT> db(static_cast<size_t>(ps.n_rows) * ps.dim, s);
    rmm::device_uvector<DataT> q(static_cast<size_t>(ps.n_queries) * ps.dim, s);
    raft::random::RngState r(1234ULL);
    if constexpr (std::is_same_v<DataT, float> || std::is_same_v<DataT, half>) {
      cuvs::test_helpers::uniform(res, r, db.data(), ps.n_rows * ps.dim, DataT(0.1), DataT(2.0));
      cuvs::test_helpers::uniform(res, r, q.data(), ps.n_queries * ps.dim, DataT(0.1), DataT(2.0));
    } else {
      cuvs::test_helpers::uniform_int(res, r, db.data(), ps.n_rows * ps.dim, DataT(1), DataT(100));
      cuvs::test_helpers::uniform_int(
        res, r, q.data(), ps.n_queries * ps.dim, DataT(1), DataT(100));
    }
    std::vector<DataT> q_h(static_cast<size_t>(ps.n_queries) * ps.dim);
    raft::update_host(q_h.data(), q.data(), q_h.size(), s);
    raft::resource::sync_stream(res);

    cached_dataset() =
      std::make_shared<CachedDataset>(key, res, std::move(db), std::move(q), std::move(q_h));
    return cached_dataset();
  }

  const CachedNaive& get_naive_knn()
  {
    const NaiveKey key{ps.n_rows, ps.dim, ps.n_queries, ps.k, ps.metric};
    auto it = std::find_if(
      naive_cache().begin(), naive_cache().end(), [&](const auto& e) { return e.key == key; });
    if (it != naive_cache().end()) { return *it; }

    const size_t queries_size = static_cast<size_t>(ps.n_queries) * ps.k;
    CachedNaive entry{key, std::vector<IdxT>(queries_size), std::vector<DistanceT>(queries_size)};
    rmm::device_uvector<DistanceT> distances_naive_dev(queries_size, stream_);
    rmm::device_uvector<IdxT> indices_naive_dev(queries_size, stream_);
    cuvs::test_helpers::naive_knn<DistanceT, DataT, IdxT>(handle_,
                                                          distances_naive_dev.data(),
                                                          indices_naive_dev.data(),
                                                          dataset_->queries.data(),
                                                          dataset_->database.data(),
                                                          ps.n_queries,
                                                          ps.n_rows,
                                                          ps.dim,
                                                          ps.k,
                                                          ps.metric);
    raft::update_host(entry.indices.data(), indices_naive_dev.data(), queries_size, stream_);
    raft::update_host(entry.distances.data(), distances_naive_dev.data(), queries_size, stream_);
    raft::resource::sync_stream(handle_);

    naive_cache().push_back(std::move(entry));
    return naive_cache().back();
  }

  void testHNSW()
  {
    std::vector<IdxT> indices_HNSW(ps.n_queries * ps.k);
    std::vector<DistanceT> distances_HNSW(ps.n_queries * ps.k);
    const auto& naive = get_naive_knn();

    {
      cuvs::neighbors::cagra::index_params index_params;
      index_params.metric                    = ps.metric;
      index_params.graph_degree              = ps.graph_degree;
      index_params.intermediate_graph_degree = 2 * ps.graph_degree;

      auto index = cuvs::neighbors::cagra::build(handle_, index_params, dataset_->padded.view);
      index =
        cuvs::neighbors::cagra::update_dataset(handle_, std::move(index), dataset_->padded.view);
      raft::resource::sync_stream(handle_);

      cuvs::neighbors::hnsw::search_params search_params;
      search_params.ef = ps.ef;
      cuvs::neighbors::hnsw::index_params hnsw_params;
      auto hnsw_index        = cuvs::neighbors::hnsw::from_cagra(handle_, hnsw_params, index);
      auto queries_HNSW_view = raft::make_host_matrix_view<const DataT, int64_t>(
        dataset_->queries_h.data(), ps.n_queries, ps.dim);
      auto indices_HNSW_view =
        raft::make_host_matrix_view<uint64_t, int64_t>(indices_HNSW.data(), ps.n_queries, ps.k);
      auto distances_HNSW_view =
        raft::make_host_matrix_view<float, int64_t>(distances_HNSW.data(), ps.n_queries, ps.k);
      cuvs::neighbors::hnsw::search(handle_,
                                    search_params,
                                    *hnsw_index.get(),
                                    queries_HNSW_view,
                                    indices_HNSW_view,
                                    distances_HNSW_view);
    }

    double min_recall = ps.min_recall;
    EXPECT_TRUE(eval_neighbours(naive.indices,
                                indices_HNSW,
                                naive.distances,
                                distances_HNSW,
                                ps.n_queries,
                                ps.k,
                                0.006,
                                min_recall));
  }

  void SetUp() override { dataset_ = get_dataset(); }

  void TearDown() override
  {
    raft::resource::sync_stream(handle_);
    dataset_.reset();
  }

 private:
  raft::resources handle_;
  cuda::stream_ref stream_;
  AnnHNSWInputs ps;
  std::shared_ptr<const CachedDataset> dataset_;
};

const std::vector<AnnHNSWInputs> inputs = raft::util::itertools::product<AnnHNSWInputs>(
  {1000, 2000},                          // n_rows
  {5, 10, 25, 50, 100, 250, 500, 1000},  // dim
  {32, 64},                              // graph_degree
  {cuvs::distance::DistanceType::L2Expanded, cuvs::distance::DistanceType::InnerProduct},  // metric
  {50},                                                                                    // k
  {500},  // n_queries
  {250},  // ef
  {0.98}  // min_recall
);

typedef AnnHNSWTest<float, float, uint64_t> AnnHNSW_F;
TEST_P(AnnHNSW_F, AnnHNSW) { this->testHNSW(); }

INSTANTIATE_TEST_CASE_P(AnnHNSWTest, AnnHNSW_F, ::testing::ValuesIn(inputs));

typedef AnnHNSWTest<float, half, uint64_t> AnnHNSW_H;
TEST_P(AnnHNSW_H, AnnHNSW) { this->testHNSW(); }

INSTANTIATE_TEST_CASE_P(AnnHNSWTest, AnnHNSW_H, ::testing::ValuesIn(inputs));

typedef AnnHNSWTest<float, int8_t, uint64_t> AnnHNSW_I8;
TEST_P(AnnHNSW_I8, AnnHNSW) { this->testHNSW(); }

INSTANTIATE_TEST_CASE_P(AnnHNSWTest, AnnHNSW_I8, ::testing::ValuesIn(inputs));

typedef AnnHNSWTest<float, uint8_t, uint64_t> AnnHNSW_U8;
TEST_P(AnnHNSW_U8, AnnHNSW) { this->testHNSW(); }

INSTANTIATE_TEST_CASE_P(AnnHNSWTest, AnnHNSW_U8, ::testing::ValuesIn(inputs));

}  // namespace cuvs::neighbors::hnsw
