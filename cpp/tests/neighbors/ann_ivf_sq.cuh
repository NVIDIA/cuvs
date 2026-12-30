/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../cuvs_test_helpers.hpp"
#include "../test_utils.cuh"
#include "ann_utils.cuh"

#include <cuda/stream>
#include <cuvs/core/bitset.hpp>
#include <cuvs/neighbors/brute_force.hpp>
#include <cuvs/neighbors/ivf_sq.hpp>

#include <raft/core/copy.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/resource/cuda_stream_pool.hpp>
#include <raft/random/rng_state.hpp>
#include <rmm/cuda_stream_pool.hpp>

#include <algorithm>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

namespace cuvs::neighbors::ivf_sq {

struct test_ivf_sample_filter {
  static constexpr unsigned offset = 300;
};

template <typename IdxT>
struct AnnIvfSqInputs {
  IdxT num_queries;
  IdxT num_db_vecs;
  IdxT dim;
  IdxT k;
  IdxT nprobe;
  IdxT nlist;
  cuvs::distance::DistanceType metric;
  bool host_dataset = false;
};

template <typename IdxT>
::std::ostream& operator<<(::std::ostream& os, const AnnIvfSqInputs<IdxT>& p)
{
  os << "{ " << p.num_queries << ", " << p.num_db_vecs << ", " << p.dim << ", " << p.k << ", "
     << p.nprobe << ", " << p.nlist << ", "
     << cuvs::neighbors::print_metric{static_cast<cuvs::distance::DistanceType>((int)p.metric)}
     << ", " << (p.host_dataset ? "host" : "device") << '}';
  return os;
}

template <typename IdxT>
struct ivf_sq_index_key {
  IdxT num_db_vecs;
  IdxT dim;
  IdxT nlist;
  cuvs::distance::DistanceType metric;
  bool host_dataset;

  bool operator==(const ivf_sq_index_key&) const = default;
};

template <typename IdxT>
struct ivf_sq_naive_key {
  IdxT num_queries;
  IdxT num_db_vecs;
  IdxT dim;
  IdxT k;
  cuvs::distance::DistanceType metric;

  bool operator==(const ivf_sq_naive_key&) const = default;
};

template <typename DataT, typename IdxT>
auto ivf_sq_index_key_uses(const ivf_sq_index_key<IdxT>& key) -> size_t;
template <typename DataT, typename IdxT>
auto ivf_sq_naive_key_uses(const ivf_sq_naive_key<IdxT>& key) -> size_t;

template <typename T, typename DataT, typename IdxT>
class AnnIVFSQTest : public ::testing::TestWithParam<AnnIvfSqInputs<IdxT>> {
 public:
  AnnIVFSQTest()
    : stream_(raft::resource::get_cuda_stream(handle_)),
      ps(::testing::TestWithParam<AnnIvfSqInputs<IdxT>>::GetParam()),
      database(0, stream_),
      search_queries(0, stream_)
  {
  }

  void testAll()
  {
    auto naive         = get_naive_reference(/*filtered=*/false);
    auto indices       = get_indices();
    auto built_results = search_index(indices->built);

    {
      SCOPED_TRACE("Search");
      checkSearch(built_results, *naive);
    }
    {
      SCOPED_TRACE("Serialize");
      checkSerialize(indices->built, indices->loaded, built_results);
    }
    {
      SCOPED_TRACE("Filter");
      checkFilter(indices->built);
    }
    {
      SCOPED_TRACE("Extend");
      checkExtend(indices->extended, *naive);
    }
  }

 protected:
  struct SearchResults {
    std::vector<IdxT> indices;
    std::vector<T> distances;
  };

  using index_key = ivf_sq_index_key<IdxT>;
  using naive_key = ivf_sq_naive_key<IdxT>;

  /** The indices built for one `index_key`. None of them is modified after construction. */
  struct built_indices {
    index_key key;
    /** Keeps the resources the indices were allocated with alive while they are cached. */
    raft::resources res;
    /** `build` with `add_data_on_build = true`. */
    cuvs::neighbors::ivf_sq::index<uint8_t> built;
    /** `built` after a `serialize` / `deserialize` round trip. */
    cuvs::neighbors::ivf_sq::index<uint8_t> loaded;
    /** An empty index with the quantizer of `built`, filled with `extend`. */
    cuvs::neighbors::ivf_sq::index<uint8_t> extended;
    size_t device_bytes;
    size_t remaining_uses;
  };

  struct cached_naive_reference {
    naive_key key;
    bool filtered;
    SearchResults results;
    size_t remaining_uses;
  };

  /**
   * Reuse-aware LRU cache of indices shared by the cases of one test suite, so cases that
   * differ only in the search parameters do not rebuild them. Single-use keys are skipped and
   * entries are evicted after their final use. Bounded by kIndexCacheBytes and cleared in
   * TearDownTestSuite.
   */
  static constexpr size_t kIndexCacheBytes = size_t{128} << 20;
  static std::vector<std::shared_ptr<built_indices>>& index_cache()
  {
    static std::vector<std::shared_ptr<built_indices>> cache;
    return cache;
  }
  static std::vector<std::shared_ptr<cached_naive_reference>>& naive_cache()
  {
    static std::vector<std::shared_ptr<cached_naive_reference>> cache;
    return cache;
  }

  static void TearDownTestSuite()
  {
    index_cache().clear();
    naive_cache().clear();
  }

  void checkSearch(const SearchResults& results, const SearchResults& naive)
  {
    float eps = 0.1;
    ASSERT_TRUE(eval_neighbours(naive.indices,
                                results.indices,
                                naive.distances,
                                results.distances,
                                ps.num_queries,
                                ps.k,
                                eps,
                                min_recall_threshold()));
  }

  void checkSerialize(const cuvs::neighbors::ivf_sq::index<uint8_t>& idx,
                      const cuvs::neighbors::ivf_sq::index<uint8_t>& index_loaded,
                      const SearchResults& results_orig)
  {
    ASSERT_EQ(idx.size(), index_loaded.size());
    ASSERT_EQ(idx.dim(), index_loaded.dim());
    ASSERT_EQ(idx.n_lists(), index_loaded.n_lists());

    auto results_loaded = search_index(index_loaded);

    float eps = 0.001;
    ASSERT_TRUE(eval_neighbours(results_orig.indices,
                                results_loaded.indices,
                                results_orig.distances,
                                results_loaded.distances,
                                ps.num_queries,
                                ps.k,
                                eps,
                                1.0));
  }

  void checkExtend(const cuvs::neighbors::ivf_sq::index<uint8_t>& idx_extended,
                   const SearchResults& naive)
  {
    auto results = search_index(idx_extended);

    float eps = 0.1;
    ASSERT_TRUE(eval_neighbours(naive.indices,
                                results.indices,
                                naive.distances,
                                results.distances,
                                ps.num_queries,
                                ps.k,
                                eps,
                                min_recall_threshold()));
  }

  void checkFilter(const cuvs::neighbors::ivf_sq::index<uint8_t>& idx)
  {
    if (ps.num_db_vecs <= static_cast<IdxT>(test_ivf_sample_filter::offset)) {
      GTEST_SKIP() << "Skipping filter test: num_db_vecs <= filter offset";
    }

    size_t queries_size = ps.num_queries * ps.k;
    std::vector<IdxT> indices_ivfsq(queries_size);
    std::vector<T> distances_ivfsq(queries_size);

    auto naive                  = get_naive_reference(/*filtered=*/true);
    const auto& indices_naive   = naive->indices;
    const auto& distances_naive = naive->distances;

    {
      double min_recall =
        std::min(1.0, static_cast<double>(ps.nprobe) / static_cast<double>(ps.nlist));

      rmm::device_uvector<T> distances_ivfsq_dev(queries_size, stream_);
      rmm::device_uvector<IdxT> indices_ivfsq_dev(queries_size, stream_);

      {
        cuvs::neighbors::ivf_sq::search_params search_params;
        search_params.n_probes = ps.nprobe;

        auto removed_indices =
          raft::make_device_vector<IdxT, int64_t>(handle_, test_ivf_sample_filter::offset);
        cuvs::test_helpers::fill_sequence<IdxT>(
          removed_indices.data_handle(), removed_indices.extent(0), IdxT{0}, stream_.get());

        cuvs::core::bitset<std::uint32_t, IdxT> removed_indices_bitset(
          handle_, removed_indices.view(), ps.num_db_vecs);
        auto bitset_filter_obj =
          cuvs::neighbors::filtering::bitset_filter(removed_indices_bitset.view());

        auto search_queries_view = raft::make_device_matrix_view<const DataT, IdxT>(
          search_queries.data(), ps.num_queries, ps.dim);
        auto indices_out_view =
          raft::make_device_matrix_view<IdxT, IdxT>(indices_ivfsq_dev.data(), ps.num_queries, ps.k);
        auto dists_out_view =
          raft::make_device_matrix_view<T, IdxT>(distances_ivfsq_dev.data(), ps.num_queries, ps.k);

        cuvs::neighbors::ivf_sq::search(handle_,
                                        search_params,
                                        idx,
                                        search_queries_view,
                                        indices_out_view,
                                        dists_out_view,
                                        bitset_filter_obj);

        raft::update_host(
          distances_ivfsq.data(), distances_ivfsq_dev.data(), queries_size, stream_);
        raft::update_host(indices_ivfsq.data(), indices_ivfsq_dev.data(), queries_size, stream_);
        raft::resource::sync_stream(handle_);
      }
      float eps = 0.1;
      ASSERT_TRUE(eval_neighbours(indices_naive,
                                  indices_ivfsq,
                                  distances_naive,
                                  distances_ivfsq,
                                  ps.num_queries,
                                  ps.k,
                                  eps,
                                  min_recall));
    }
  }

  void SetUp() override
  {
    database.resize(ps.num_db_vecs * ps.dim, stream_);
    search_queries.resize(ps.num_queries * ps.dim, stream_);

    raft::random::RngState r(1234ULL);
    if constexpr (std::is_same_v<DataT, float> || std::is_same_v<DataT, half>) {
      cuvs::test_helpers::uniform(
        handle_, r, database.data(), ps.num_db_vecs * ps.dim, DataT(0.1), DataT(2.0));
      cuvs::test_helpers::uniform(
        handle_, r, search_queries.data(), ps.num_queries * ps.dim, DataT(0.1), DataT(2.0));
    }
    raft::resource::sync_stream(handle_);
  }

  void TearDown() override
  {
    raft::resource::sync_stream(handle_);
    database.resize(0, stream_);
    search_queries.resize(0, stream_);
  }

  double min_recall_threshold()
  {
    return std::min(1.0, static_cast<double>(ps.nprobe) / static_cast<double>(ps.nlist));
  }

  std::shared_ptr<const SearchResults> get_naive_reference(bool filtered)
  {
    const naive_key key{ps.num_queries, ps.num_db_vecs, ps.dim, ps.k, ps.metric};
    const size_t uses = ivf_sq_naive_key_uses<DataT, IdxT>(key);
    if (uses > 1) {
      auto it =
        std::find_if(naive_cache().begin(), naive_cache().end(), [&key, filtered](const auto& e) {
          return e->key == key && e->filtered == filtered;
        });
      if (it != naive_cache().end()) {
        auto holder = *it;
        if (holder->remaining_uses > 0 && --holder->remaining_uses == 0) {
          naive_cache().erase(it);
        }
        return std::shared_ptr<const SearchResults>(holder, &holder->results);
      }
    }

    const size_t queries_size = static_cast<size_t>(ps.num_queries) * static_cast<size_t>(ps.k);
    auto holder               = std::make_shared<cached_naive_reference>(cached_naive_reference{
      key,
      filtered,
      SearchResults{std::vector<IdxT>(queries_size), std::vector<T>(queries_size)},
      uses > 1 ? uses - 1 : 0});

    rmm::device_uvector<T> distances_dev(queries_size, stream_);
    rmm::device_uvector<IdxT> indices_dev(queries_size, stream_);
    const DataT* db_ptr =
      filtered ? database.data() + test_ivf_sample_filter::offset * ps.dim : database.data();
    const IdxT db_rows =
      filtered ? ps.num_db_vecs - test_ivf_sample_filter::offset : ps.num_db_vecs;

    const bool bf_metric = ps.metric == cuvs::distance::DistanceType::L2Expanded ||
                           ps.metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
                           ps.metric == cuvs::distance::DistanceType::InnerProduct ||
                           ps.metric == cuvs::distance::DistanceType::CosineExpanded;
    if constexpr ((std::is_same_v<DataT, float> || std::is_same_v<DataT, half>) &&
                  std::is_same_v<T, float> && std::is_same_v<IdxT, int64_t>) {
      if (bf_metric) {
        cuvs::neighbors::brute_force::index_params bf_ip;
        bf_ip.metric    = ps.metric;
        auto bf_db_view = raft::make_device_matrix_view<const DataT, int64_t, raft::row_major>(
          db_ptr, static_cast<int64_t>(db_rows), static_cast<int64_t>(ps.dim));
        auto bf_index = cuvs::neighbors::brute_force::build(handle_, bf_ip, bf_db_view);
        cuvs::neighbors::brute_force::search_params bf_sp;
        auto bf_q_view = raft::make_device_matrix_view<const DataT, int64_t, raft::row_major>(
          search_queries.data(),
          static_cast<int64_t>(ps.num_queries),
          static_cast<int64_t>(ps.dim));
        auto bf_idx_view = raft::make_device_matrix_view<int64_t, int64_t, raft::row_major>(
          indices_dev.data(), static_cast<int64_t>(ps.num_queries), static_cast<int64_t>(ps.k));
        auto bf_dist_view = raft::make_device_matrix_view<float, int64_t, raft::row_major>(
          distances_dev.data(), static_cast<int64_t>(ps.num_queries), static_cast<int64_t>(ps.k));
        cuvs::neighbors::brute_force::search(
          handle_, bf_sp, bf_index, bf_q_view, bf_idx_view, bf_dist_view);
      } else {
        cuvs::test_helpers::naive_knn<T, DataT, IdxT>(handle_,
                                                      distances_dev.data(),
                                                      indices_dev.data(),
                                                      search_queries.data(),
                                                      db_ptr,
                                                      ps.num_queries,
                                                      db_rows,
                                                      ps.dim,
                                                      ps.k,
                                                      ps.metric);
      }
    } else {
      cuvs::test_helpers::naive_knn<T, DataT, IdxT>(handle_,
                                                    distances_dev.data(),
                                                    indices_dev.data(),
                                                    search_queries.data(),
                                                    db_ptr,
                                                    ps.num_queries,
                                                    db_rows,
                                                    ps.dim,
                                                    ps.k,
                                                    ps.metric);
    }

    raft::update_host(
      holder->results.distances.data(), distances_dev.data(), queries_size, stream_);
    raft::update_host(holder->results.indices.data(), indices_dev.data(), queries_size, stream_);
    raft::resource::sync_stream(handle_);
    if (filtered) {
      for (auto& idx : holder->results.indices) {
        idx += IdxT(test_ivf_sample_filter::offset);
      }
    }

    if (uses > 1) { naive_cache().push_back(holder); }
    return std::shared_ptr<const SearchResults>(holder, &holder->results);
  }

  cuvs::neighbors::ivf_sq::index_params make_index_params(bool add_data_on_build)
  {
    cuvs::neighbors::ivf_sq::index_params index_params;
    index_params.n_lists                      = ps.nlist;
    index_params.metric                       = ps.metric;
    index_params.add_data_on_build            = add_data_on_build;
    index_params.max_train_points_per_cluster = 256;
    return index_params;
  }

  static size_t device_bytes(const cuvs::neighbors::ivf_sq::index<uint8_t>& idx)
  {
    size_t bytes = idx.centers().size() * sizeof(float);
    for (const auto& list : idx.lists()) {
      if (list) { bytes += list->data_byte_size() + list->indices_capacity() * sizeof(int64_t); }
    }
    return bytes;
  }

  /** Returns the indices for the current case, from the cache if possible. */
  std::shared_ptr<const built_indices> get_indices()
  {
    const index_key key{ps.num_db_vecs, ps.dim, ps.nlist, ps.metric, ps.host_dataset};
    const size_t uses = ivf_sq_index_key_uses<DataT, IdxT>(key);
    if (uses > 1) {
      auto it = std::find_if(index_cache().begin(), index_cache().end(), [&key](const auto& entry) {
        return entry->key == key;
      });
      if (it != index_cache().end()) {
        auto entry = *it;
        if (entry->remaining_uses > 0 && --entry->remaining_uses == 0) {
          index_cache().erase(it);
        } else {
          index_cache().erase(it);
          index_cache().push_back(entry);
        }
        return entry;
      }
    }

    auto entry = build_indices(key, uses > 1 ? uses - 1 : 0);
    if (uses > 1 && entry->device_bytes <= kIndexCacheBytes) {
      size_t cached_bytes = entry->device_bytes;
      for (const auto& e : index_cache()) {
        cached_bytes += e->device_bytes;
      }
      while (cached_bytes > kIndexCacheBytes && !index_cache().empty()) {
        cached_bytes -= index_cache().front()->device_bytes;
        index_cache().erase(index_cache().begin());
      }
      index_cache().push_back(entry);
    }
    return entry;
  }

  std::shared_ptr<built_indices> build_indices(const index_key& key, size_t remaining_uses)
  {
    std::vector<DataT> host_database;
    if (ps.host_dataset) {
      host_database.resize(static_cast<size_t>(ps.num_db_vecs) * static_cast<size_t>(ps.dim));
      raft::copy(host_database.data(), database.data(), host_database.size(), stream_);
      raft::resource::sync_stream(handle_);
    }

    auto built = build_index(true, host_database);

    cuvs::neighbors::ivf_sq::index<uint8_t> loaded(handle_);
    {
      tmp_index_file index_file;
      cuvs::neighbors::ivf_sq::serialize(handle_, index_file.filename, built);
      cuvs::neighbors::ivf_sq::deserialize(handle_, index_file.filename, &loaded);
    }

    // `build` with `add_data_on_build = false` would repeat the training of `built` on the same
    // data. Instead, copy its trained quantizer into an empty index, created with the same
    // constructor `build` uses, and fill that with `extend` (which computes the center norms).
    cuvs::neighbors::ivf_sq::index<uint8_t> extended(handle_, make_index_params(false), ps.dim);
    raft::copy(extended.centers().data_handle(),
               built.centers().data_handle(),
               built.centers().size(),
               stream_);
    raft::copy(extended.sq_vmin().data_handle(),
               built.sq_vmin().data_handle(),
               built.sq_vmin().size(),
               stream_);
    raft::copy(extended.sq_delta().data_handle(),
               built.sq_delta().data_handle(),
               built.sq_delta().size(),
               stream_);
    extend_index(&extended, host_database);
    raft::resource::sync_stream(handle_);

    auto bytes = device_bytes(built) + device_bytes(loaded) + device_bytes(extended);
    return std::shared_ptr<built_indices>(new built_indices{key,
                                                            handle_,
                                                            std::move(built),
                                                            std::move(loaded),
                                                            std::move(extended),
                                                            bytes,
                                                            remaining_uses});
  }

  cuvs::neighbors::ivf_sq::index<uint8_t> build_index(bool add_data_on_build,
                                                      const std::vector<DataT>& host_database)
  {
    auto index_params = make_index_params(add_data_on_build);

    if (!ps.host_dataset) {
      auto database_view = raft::make_device_matrix_view<const DataT, IdxT>(
        (const DataT*)database.data(), ps.num_db_vecs, ps.dim);
      return cuvs::neighbors::ivf_sq::build(handle_, index_params, database_view);
    } else {
      auto host_view = raft::make_host_matrix_view<const DataT, IdxT>(
        host_database.data(), ps.num_db_vecs, ps.dim);
      return cuvs::neighbors::ivf_sq::build(handle_, index_params, host_view);
    }
  }

  void extend_index(cuvs::neighbors::ivf_sq::index<uint8_t>* idx,
                    const std::vector<DataT>& host_database)
  {
    if (!ps.host_dataset) {
      auto database_view = raft::make_device_matrix_view<const DataT, IdxT>(
        (const DataT*)database.data(), ps.num_db_vecs, ps.dim);
      auto vector_indices = raft::make_device_vector<IdxT, IdxT>(handle_, ps.num_db_vecs);
      cuvs::test_helpers::fill_sequence<IdxT>(
        vector_indices.data_handle(), vector_indices.extent(0), IdxT{0}, stream_.get());

      auto indices_view = raft::make_device_vector_view<const IdxT, IdxT>(
        vector_indices.data_handle(), ps.num_db_vecs);
      cuvs::neighbors::ivf_sq::extend(
        handle_,
        database_view,
        std::make_optional<raft::device_vector_view<const IdxT, IdxT>>(indices_view),
        idx);
    } else {
      auto vector_indices = raft::make_host_vector<IdxT>(handle_, ps.num_db_vecs);
      std::iota(
        vector_indices.data_handle(), vector_indices.data_handle() + ps.num_db_vecs, IdxT(0));

      auto indices_view =
        raft::make_host_vector_view<const IdxT, IdxT>(vector_indices.data_handle(), ps.num_db_vecs);
      auto host_database_view = raft::make_host_matrix_view<const DataT, IdxT>(
        host_database.data(), ps.num_db_vecs, ps.dim);
      cuvs::neighbors::ivf_sq::extend(
        handle_,
        host_database_view,
        std::make_optional<raft::host_vector_view<const IdxT, IdxT>>(indices_view),
        idx);
    }
  }

  SearchResults search_index(const cuvs::neighbors::ivf_sq::index<uint8_t>& idx)
  {
    size_t queries_size = ps.num_queries * ps.k;
    SearchResults results;
    results.indices.resize(queries_size);
    results.distances.resize(queries_size);

    cuvs::neighbors::ivf_sq::search_params search_params;
    search_params.n_probes = ps.nprobe;

    rmm::device_uvector<T> distances_dev(queries_size, stream_);
    rmm::device_uvector<IdxT> indices_dev(queries_size, stream_);

    auto search_queries_view = raft::make_device_matrix_view<const DataT, IdxT>(
      search_queries.data(), ps.num_queries, ps.dim);
    auto indices_out_view =
      raft::make_device_matrix_view<IdxT, IdxT>(indices_dev.data(), ps.num_queries, ps.k);
    auto dists_out_view =
      raft::make_device_matrix_view<T, IdxT>(distances_dev.data(), ps.num_queries, ps.k);

    cuvs::neighbors::ivf_sq::search(
      handle_, search_params, idx, search_queries_view, indices_out_view, dists_out_view);

    raft::update_host(results.distances.data(), distances_dev.data(), queries_size, stream_);
    raft::update_host(results.indices.data(), indices_dev.data(), queries_size, stream_);
    raft::resource::sync_stream(handle_);
    return results;
  }

  raft::resources handle_;
  cuda::stream_ref stream_;
  AnnIvfSqInputs<IdxT> ps;
  rmm::device_uvector<DataT> database;
  rmm::device_uvector<DataT> search_queries;
};

const std::vector<AnnIvfSqInputs<int64_t>> inputs = {
  // num_queries, num_db_vecs, dim, k, nprobe, nlist, metric

  // ===== Dimension edge cases (all four metrics) =====
  // dim=1 (CosineExpanded excluded: requires dim > 1)
  {1000, 10000, 1, 10, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 1, 10, 40, 1024, cuvs::distance::DistanceType::InnerProduct},
  {1000, 10000, 1, 10, 40, 1024, cuvs::distance::DistanceType::L2SqrtExpanded},
  // dim=2,3,4,5 (unaligned)
  {1000, 10000, 2, 16, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 2, 16, 40, 1024, cuvs::distance::DistanceType::CosineExpanded},
  {1000, 10000, 3, 16, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 3, 16, 40, 1024, cuvs::distance::DistanceType::CosineExpanded},
  {1000, 10000, 4, 16, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 4, 16, 40, 1024, cuvs::distance::DistanceType::InnerProduct},
  {1000, 10000, 5, 16, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 5, 16, 40, 1024, cuvs::distance::DistanceType::CosineExpanded},
  // dim=7,8 (around veclen=16 boundary, not a multiple of veclen)
  {1000, 10000, 7, 16, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 7, 16, 40, 1024, cuvs::distance::DistanceType::CosineExpanded},
  {1000, 10000, 8, 16, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 8, 16, 40, 1024, cuvs::distance::DistanceType::InnerProduct},
  {1000, 10000, 8, 16, 40, 1024, cuvs::distance::DistanceType::CosineExpanded},
  // dim=15,16,17 (around veclen=16 boundary)
  {1000, 10000, 15, 10, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 15, 10, 40, 1024, cuvs::distance::DistanceType::CosineExpanded},
  {1000, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::InnerProduct},
  {1000, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::CosineExpanded},
  {1000, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::L2SqrtExpanded},
  {1000, 10000, 17, 10, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 17, 10, 40, 1024, cuvs::distance::DistanceType::CosineExpanded},
  // dim=31,32,33 (around 2*veclen boundary)
  {1000, 10000, 31, 10, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 31, 10, 40, 1024, cuvs::distance::DistanceType::CosineExpanded},
  {1000, 10000, 32, 10, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 32, 10, 40, 1024, cuvs::distance::DistanceType::InnerProduct},
  {1000, 10000, 32, 10, 40, 1024, cuvs::distance::DistanceType::CosineExpanded},
  {1000, 10000, 33, 10, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 33, 10, 40, 1024, cuvs::distance::DistanceType::InnerProduct},
  // medium dims
  {1000, 10000, 64, 10, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 64, 10, 40, 1024, cuvs::distance::DistanceType::CosineExpanded},
  {1000, 10000, 128, 10, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 128, 10, 40, 1024, cuvs::distance::DistanceType::InnerProduct},
  {1000, 10000, 128, 10, 40, 1024, cuvs::distance::DistanceType::CosineExpanded},
  {1000, 10000, 128, 10, 40, 1024, cuvs::distance::DistanceType::L2SqrtExpanded},
  {1000, 10000, 256, 10, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 256, 10, 40, 1024, cuvs::distance::DistanceType::InnerProduct},
  // large dims (may exceed shared memory limits)
  {1000, 10000, 2048, 16, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 2048, 16, 40, 1024, cuvs::distance::DistanceType::CosineExpanded},
  {1000, 10000, 2049, 16, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 2049, 16, 40, 1024, cuvs::distance::DistanceType::CosineExpanded},
  {1000, 10000, 2050, 16, 40, 1024, cuvs::distance::DistanceType::InnerProduct},
  {1000, 10000, 2050, 16, 40, 1024, cuvs::distance::DistanceType::CosineExpanded},
  {1000, 10000, 4096, 20, 50, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 4096, 20, 50, 1024, cuvs::distance::DistanceType::InnerProduct},
  {1000, 10000, 4096, 20, 50, 1024, cuvs::distance::DistanceType::CosineExpanded},

  // ===== k edge cases =====
  {1000, 10000, 16, 1, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 16, 1, 40, 1024, cuvs::distance::DistanceType::InnerProduct},
  {1000, 10000, 16, 1, 40, 1024, cuvs::distance::DistanceType::CosineExpanded},
  {1000, 10000, 16, 2, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 16, 5, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  // k=10 is covered by the dim=16 L2Expanded case above
  {1000, 10000, 16, 20, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 16, 20, 40, 1024, cuvs::distance::DistanceType::CosineExpanded},
  {1000, 10000, 16, 50, 100, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 16, 100, 200, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 16, 100, 200, 1024, cuvs::distance::DistanceType::InnerProduct},

  // ===== Large k (beyond fused top-k kMaxSqScanCapacity=256, exercises materialized fallback)
  // =====
  // k=257: smallest k that forces the materialized path (Capacity clamped to 0)
  {100, 10000, 32, 257, 100, 64, cuvs::distance::DistanceType::L2Expanded},
  {100, 10000, 32, 257, 100, 64, cuvs::distance::DistanceType::InnerProduct},
  {100, 10000, 32, 257, 100, 64, cuvs::distance::DistanceType::CosineExpanded},
  // k=300: comfortably above the fused top-k threshold
  {100, 10000, 32, 300, 64, 64, cuvs::distance::DistanceType::L2Expanded},
  {100, 10000, 32, 300, 64, 64, cuvs::distance::DistanceType::InnerProduct},

  // ===== nprobe / nlist edge cases =====
  // nprobe == nlist (exhaustive probe)
  {1000, 10000, 16, 10, 64, 64, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 16, 10, 64, 64, cuvs::distance::DistanceType::InnerProduct},
  {1000, 10000, 16, 10, 64, 64, cuvs::distance::DistanceType::CosineExpanded},
  // nprobe == 1 (minimal probe)
  {1000, 10000, 16, 10, 1, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 16, 10, 1, 1024, cuvs::distance::DistanceType::CosineExpanded},
  // nprobe > nlist (clamped to nlist)
  {1000, 10000, 16, 10, 2048, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 16, 10, 2048, 1024, cuvs::distance::DistanceType::CosineExpanded},
  // various nprobe
  {1000, 10000, 16, 10, 50, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 16, 10, 70, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 16, 10, 50, 1024, cuvs::distance::DistanceType::InnerProduct},
  {1000, 10000, 16, 10, 70, 1024, cuvs::distance::DistanceType::InnerProduct},
  {1000, 10000, 16, 10, 50, 1024, cuvs::distance::DistanceType::CosineExpanded},
  {1000, 10000, 16, 10, 70, 1024, cuvs::distance::DistanceType::CosineExpanded},
  {1000, 10000, 16, 10, 50, 1024, cuvs::distance::DistanceType::L2SqrtExpanded},
  {1000, 10000, 16, 10, 70, 1024, cuvs::distance::DistanceType::L2SqrtExpanded},
  // very small nlist
  {100, 10000, 16, 10, 8, 8, cuvs::distance::DistanceType::L2Expanded},
  {100, 10000, 16, 10, 8, 8, cuvs::distance::DistanceType::CosineExpanded},
  // smaller nlist
  {100, 10000, 16, 10, 20, 512, cuvs::distance::DistanceType::L2Expanded},
  {100, 10000, 16, 10, 20, 512, cuvs::distance::DistanceType::InnerProduct},
  {100, 10000, 16, 10, 20, 512, cuvs::distance::DistanceType::CosineExpanded},
  {100, 10000, 16, 10, 20, 512, cuvs::distance::DistanceType::L2SqrtExpanded},

  // ===== Dataset size edge cases =====
  // single query
  {1, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::CosineExpanded},
  // very few queries
  {2, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {5, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::CosineExpanded},
  // very few db vectors (nlist reduced to fit)
  {100, 500, 16, 10, 40, 256, cuvs::distance::DistanceType::L2Expanded},
  {100, 500, 16, 10, 40, 256, cuvs::distance::DistanceType::CosineExpanded},
  // larger datasets
  {20, 100000, 16, 10, 20, 1024, cuvs::distance::DistanceType::L2Expanded},
  {20, 100000, 16, 10, 20, 1024, cuvs::distance::DistanceType::CosineExpanded},
  {1000, 100000, 16, 10, 20, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 100000, 16, 10, 20, 1024, cuvs::distance::DistanceType::CosineExpanded},
  {10000, 131072, 8, 10, 20, 1024, cuvs::distance::DistanceType::L2Expanded},
  {10000, 131072, 8, 10, 20, 1024, cuvs::distance::DistanceType::CosineExpanded},
  {10000, 131072, 8, 10, 50, 1024, cuvs::distance::DistanceType::InnerProduct},
  {10000, 131072, 8, 10, 50, 1024, cuvs::distance::DistanceType::L2SqrtExpanded},

  // ===== Large query batches (gridDim.x > 65535) =====
  {100000, 1024, 32, 10, 64, 64, cuvs::distance::DistanceType::L2Expanded},
  {100000, 1024, 32, 10, 64, 64, cuvs::distance::DistanceType::InnerProduct},
  {100000, 1024, 32, 10, 64, 64, cuvs::distance::DistanceType::CosineExpanded},
  {100000, 1024, 32, 10, 64, 64, cuvs::distance::DistanceType::L2SqrtExpanded},
  {100000, 8712, 3, 10, 51, 66, cuvs::distance::DistanceType::L2Expanded},
  {100000, 8712, 3, 10, 51, 66, cuvs::distance::DistanceType::CosineExpanded},
  // just above the old 65535 limit
  {65536, 1024, 16, 10, 32, 64, cuvs::distance::DistanceType::L2Expanded},
  {65536, 1024, 16, 10, 32, 64, cuvs::distance::DistanceType::CosineExpanded},

  // ===== Recall-stability: same data, different query counts =====
  {20000, 8712, 3, 10, 51, 66, cuvs::distance::DistanceType::L2Expanded},
  {50000, 8712, 3, 10, 51, 66, cuvs::distance::DistanceType::L2Expanded},

  // ===== Host dataset: build + extend from host_matrix_view =====
  {1000, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::L2Expanded, true},
  {1000, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::InnerProduct, true},
  {1000, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::CosineExpanded, true},
  {1000, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::L2SqrtExpanded, true},
  {1000, 10000, 3, 10, 40, 1024, cuvs::distance::DistanceType::L2Expanded, true},
  {1000, 10000, 128, 10, 40, 1024, cuvs::distance::DistanceType::L2Expanded, true},
  {1000, 10000, 128, 10, 40, 1024, cuvs::distance::DistanceType::CosineExpanded, true},
  {100, 10000, 64, 10, 20, 512, cuvs::distance::DistanceType::InnerProduct, true},
};

const std::vector<AnnIvfSqInputs<int64_t>> inputs_half = {
  // num_queries, num_db_vecs, dim, k, nprobe, nlist, metric, host_dataset

  // All four metrics at a standard dimension
  {1000, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::InnerProduct},
  {1000, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::CosineExpanded},
  {1000, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::L2SqrtExpanded},

  // Unaligned and small dimensions
  {1000, 10000, 3, 10, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 7, 16, 40, 1024, cuvs::distance::DistanceType::CosineExpanded},

  // Medium / larger dimensions
  {1000, 10000, 64, 10, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 128, 10, 40, 1024, cuvs::distance::DistanceType::InnerProduct},
  {1000, 10000, 128, 10, 40, 1024, cuvs::distance::DistanceType::CosineExpanded},
  {1000, 10000, 256, 10, 40, 1024, cuvs::distance::DistanceType::L2Expanded},

  // k edge cases
  {1000, 10000, 16, 1, 40, 1024, cuvs::distance::DistanceType::L2Expanded},
  {1000, 10000, 16, 50, 100, 1024, cuvs::distance::DistanceType::L2Expanded},

  // nprobe / nlist edge cases
  {1000, 10000, 16, 10, 64, 64, cuvs::distance::DistanceType::L2Expanded},
  {100, 10000, 16, 10, 20, 512, cuvs::distance::DistanceType::CosineExpanded},

  // Host dataset
  {1000, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::L2Expanded, true},
  {1000, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::CosineExpanded, true},
  {1000, 10000, 128, 10, 40, 1024, cuvs::distance::DistanceType::InnerProduct, true},
};

template <typename DataT, typename IdxT>
auto ivf_sq_index_key_uses(const ivf_sq_index_key<IdxT>& key) -> size_t
{
  if constexpr (std::is_same_v<IdxT, int64_t>) {
    const auto& table = std::is_same_v<DataT, half> ? inputs_half : inputs;
    size_t count      = 0;
    for (const auto& p : table) {
      if (ivf_sq_index_key<IdxT>{p.num_db_vecs, p.dim, p.nlist, p.metric, p.host_dataset} == key) {
        ++count;
      }
    }
    return count;
  } else {
    return 2;
  }
}

template <typename DataT, typename IdxT>
auto ivf_sq_naive_key_uses(const ivf_sq_naive_key<IdxT>& key) -> size_t
{
  if constexpr (std::is_same_v<IdxT, int64_t>) {
    const auto& table = std::is_same_v<DataT, half> ? inputs_half : inputs;
    size_t count      = 0;
    for (const auto& p : table) {
      if (ivf_sq_naive_key<IdxT>{p.num_queries, p.num_db_vecs, p.dim, p.k, p.metric} == key) {
        ++count;
      }
    }
    return count;
  } else {
    return 2;
  }
}

}  // namespace cuvs::neighbors::ivf_sq
