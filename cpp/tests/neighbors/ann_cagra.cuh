/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../test_utils.cuh"
#include "ann_utils.cuh"
#include "vpq_utils.cuh"
#include <cuda/stream>
#include <raft/core/resource/cuda_stream.hpp>

#include "cagra_padded_build_helpers.cuh"
#include "naive_knn.cuh"

#include <cuvs/core/bloom_filter.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/composite/index.hpp>
#include <cuvs/preprocessing/quantize/pq.hpp>
#include <raft/core/bitset.cuh>
#include <raft/core/device_csr_matrix.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/linalg/add.cuh>
#include <raft/linalg/map.cuh>
#include <raft/linalg/matrix_vector_op.cuh>
#include <raft/linalg/norm.cuh>
#include <raft/linalg/normalize.cuh>
#include <raft/linalg/reduce.cuh>
#include <raft/matrix/copy.cuh>
#include <raft/random/rng.cuh>
#include <raft/util/itertools.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <gtest/gtest.h>

#include <thrust/equal.h>
#include <thrust/sequence.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace cuvs::neighbors::cagra {
namespace {

/**
 * If \p ace_host_dataset is set, builds from that host mdspan via `cagra::build` (ACE is selected
 * by `graph_build_params`). Otherwise builds from \p padded via `cagra::build`. When \p
 * ACE is selected by `graph_build_params`.
 */
template <typename DataT>
void cagra_build_into_index(
  raft::resources const& res,
  cagra::index_params const& params,
  std::optional<raft::host_matrix_view<const DataT, int64_t>> ace_host_dataset,
  cuvs::neighbors::device_padded_dataset_view<DataT, int64_t> const& padded,
  cagra::device_padded_index<DataT>& index)
{
  if (ace_host_dataset.has_value()) {
    auto host_view = cuvs::neighbors::make_host_standard_dataset_view(*ace_host_dataset);
    auto host_idx  = cagra::build(res, params, host_view);
    // In-memory ACE returns graph-only; attach device padded storage for search.
    index = cagra::update_dataset(res, std::move(host_idx), padded);
    return;
  }
  index = cagra::build(res, params, padded);
  index = cagra::update_dataset(res, std::move(index), padded);
}

struct test_cagra_sample_filter {
  static constexpr unsigned offset = 300;
  inline _RAFT_HOST_DEVICE auto operator()(
    // query index
    const uint32_t query_ix,
    // the index of the current sample inside the current inverted list
    const uint32_t sample_ix) const
  {
    return sample_ix >= offset;
  }
};

/** Xorshift rondem number generator.
 *
 * See https://en.wikipedia.org/wiki/Xorshift#xorshift for reference.
 */
_RAFT_HOST_DEVICE inline uint64_t xorshift64(uint64_t u)
{
  u ^= u >> 12;
  u ^= u << 25;
  u ^= u >> 27;
  return u * 0x2545F4914F6CDD1DULL;
}

// For sort_knn_graph test
template <typename IdxT>
void RandomSuffle(raft::host_matrix_view<IdxT, int64_t> index)
{
  for (IdxT i = 0; i < index.extent(0); i++) {
    uint64_t rand       = i;
    IdxT* const row_ptr = index.data_handle() + i * index.extent(1);
    for (unsigned j = 0; j < index.extent(1); j++) {
      // Swap two indices at random
      rand          = xorshift64(rand);
      const auto i0 = rand % index.extent(1);
      rand          = xorshift64(rand);
      const auto i1 = rand % index.extent(1);

      const auto tmp = row_ptr[i0];
      row_ptr[i0]    = row_ptr[i1];
      row_ptr[i1]    = tmp;
    }
  }
}

template <typename DistanceT, typename DatatT, typename IdxT>
testing::AssertionResult CheckOrder(raft::host_matrix_view<IdxT, int64_t> index_test,
                                    raft::host_matrix_view<DatatT, int64_t> dataset)
{
  for (IdxT i = 0; i < index_test.extent(0); i++) {
    const DatatT* const base_vec = dataset.data_handle() + i * dataset.extent(1);
    const IdxT* const index_row  = index_test.data_handle() + i * index_test.extent(1);
    DistanceT prev_distance      = 0;
    for (unsigned j = 0; j < index_test.extent(1) - 1; j++) {
      const DatatT* const target_vec = dataset.data_handle() + index_row[j] * dataset.extent(1);
      DistanceT distance             = 0;
      for (unsigned l = 0; l < dataset.extent(1); l++) {
        const auto diff =
          static_cast<DistanceT>(target_vec[l]) - static_cast<DistanceT>(base_vec[l]);
        distance += diff * diff;
      }
      if (prev_distance > distance) {
        return testing::AssertionFailure()
               << "Wrong index order (row = " << i << ", neighbor_id = " << j
               << "). (distance[neighbor_id-1] = " << prev_distance
               << "should be larger than distance[neighbor_id] = " << distance << ")";
      }
      prev_distance = distance;
    }
  }
  return testing::AssertionSuccess();
}

template <typename T>
struct fpi_mapper {};

template <>
struct fpi_mapper<double> {
  using type                         = int64_t;
  static constexpr int kBitshiftBase = 53;
};

template <>
struct fpi_mapper<float> {
  using type                         = int32_t;
  static constexpr int kBitshiftBase = 24;
};

template <>
struct fpi_mapper<half> {
  using type                         = int16_t;
  static constexpr int kBitshiftBase = 11;
};

// Generate dataset to ensure no rounding error occurs in the norm computation of any two vectors.
// When testing the CAGRA index sorting function, rounding errors can affect the norm and alter the
// order of the index. To ensure the accuracy of the test, we utilize the dataset. The generation
// method is based on the error-free transformation (EFT) method.
template <typename T>
RAFT_KERNEL GenerateRoundingErrorFreeDataset_kernel(T* const ptr,
                                                    const uint32_t size,
                                                    const typename fpi_mapper<T>::type resolution)
{
  const auto tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid >= size) { return; }

  const float u32 = *reinterpret_cast<const typename fpi_mapper<T>::type*>(ptr + tid);
  ptr[tid]        = u32 / resolution;
}

template <typename T>
inline bool is_rounding_error_free_supported(uint32_t dim, bool diff_flag = true)
{
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
    const auto bitshift = (fpi_mapper<T>::kBitshiftBase - std::log2(dim) - (diff_flag ? 1 : 0)) / 2;
    return bitshift > 1;
  } else {
    return true;
  }
}

template <typename T>
void GenerateRoundingErrorFreeDataset(
  const raft::resources& handle,
  T* const ptr,
  const uint32_t n_row,
  const uint32_t dim,
  raft::random::RngState& rng,
  const bool diff_flag  // true if compute the norm between two vectors
)
{
  using mapper_type         = fpi_mapper<T>;
  using int_type            = typename mapper_type::type;
  auto cuda_stream          = raft::resource::get_cuda_stream(handle);
  const uint32_t size       = n_row * dim;
  const uint32_t block_size = 256;
  const uint32_t grid_size  = (size + block_size - 1) / block_size;

  const auto bitshift = (mapper_type::kBitshiftBase - std::log2(dim) - (diff_flag ? 1 : 0)) / 2;
  // Skip the test when `dim` is too big for type `T` to allow rounding error-free test.
  if (bitshift <= 1) { GTEST_SKIP(); }
  const int_type resolution = int_type{1} << static_cast<unsigned>(std::floor(bitshift));
  raft::random::uniformInt<int_type>(
    handle, rng, reinterpret_cast<int_type*>(ptr), size, -resolution, resolution - 1);

  GenerateRoundingErrorFreeDataset_kernel<T>
    <<<grid_size, block_size, 0, cuda_stream.get()>>>(ptr, size, resolution);
}

template <class DataT>
void InitDataset(const raft::resources& handle,
                 DataT* const datatset_ptr,
                 std::uint32_t size,
                 std::uint32_t dim,
                 distance::DistanceType metric,
                 raft::random::RngState& r)
{
  if constexpr (std::is_same_v<DataT, float> || std::is_same_v<DataT, half>) {
    GenerateRoundingErrorFreeDataset(handle, datatset_ptr, size, dim, r, true);

    if (metric == cuvs::distance::DistanceType::InnerProduct) {
      auto dataset_view = raft::make_device_matrix_view(datatset_ptr, size, dim);
      raft::linalg::row_normalize<raft::linalg::L2Norm>(
        handle, raft::make_const_mdspan(dataset_view), dataset_view);
    }
  } else if constexpr (std::is_same_v<DataT, std::uint8_t> || std::is_same_v<DataT, std::int8_t>) {
    if constexpr (std::is_same_v<DataT, std::int8_t>) {
      raft::random::uniformInt(handle, r, datatset_ptr, size * dim, DataT(-10), DataT(10));
    } else {
      raft::random::uniformInt(handle, r, datatset_ptr, size * dim, DataT(1), DataT(20));
    }

    if (metric == cuvs::distance::DistanceType::InnerProduct) {
      // TODO (enp1s0): Change this once row_normalize supports (u)int8 matrices.
      // https://github.com/NVIDIA/raft/issues/2291

      using ComputeT    = float;
      auto dataset_view = raft::make_device_matrix_view(datatset_ptr, size, dim);
      auto dev_row_norm = raft::make_device_vector<ComputeT>(handle, size);
      const auto normalized_norm =
        (std::is_same_v<DataT, std::uint8_t> ? 40 : 20) * std::sqrt(static_cast<ComputeT>(dim));

      raft::linalg::reduce<true, true>(dev_row_norm.data_handle(),
                                       datatset_ptr,
                                       dim,
                                       size,
                                       0.f,
                                       raft::resource::get_cuda_stream(handle).get(),
                                       false,
                                       raft::sq_op(),
                                       raft::add_op(),
                                       raft::sqrt_op());
      raft::linalg::matrix_vector_op<raft::Apply::ALONG_COLUMNS>(
        handle,
        raft::make_const_mdspan(dataset_view),
        raft::make_const_mdspan(dev_row_norm.view()),
        dataset_view,
        [normalized_norm] __device__(DataT elm, ComputeT norm) {
          const ComputeT v           = elm / norm * normalized_norm;
          const ComputeT max_v_range = std::numeric_limits<DataT>::max();
          const ComputeT min_v_range = std::numeric_limits<DataT>::min();
          return static_cast<DataT>(std::min(max_v_range, std::max(min_v_range, v)));
        });
    }
  }
}

enum class graph_build_algo {
  /* Use IVF-PQ to build all-neighbors knn graph */
  IVF_PQ,
  /* Experimental, use NN-Descent to build all-neighbors knn graph */
  NN_DESCENT,
  /* Experimental, iteratively execute CAGRA's search() and optimize() */
  ITERATIVE_CAGRA_SEARCH,
  /* Use exact brute-force kNN graph construction */
  BRUTE_FORCE,
  /* Experimental, build the graph with GPiPNN. Needs sm_80 or newer; CAGRA falls back to
     NN-descent where it cannot run, so cases using this still pass on older devices. */
  GPIPNN,
  /* Choose default automatically */
  AUTO
};

}  // namespace

struct AnnCagraInputs {
  int n_queries;
  int n_rows;
  int dim;
  int k;
  int graph_degree;
  graph_build_algo build_algo;
  search_algo algo;
  int max_queries;
  int team_size;
  int itopk_size;
  int search_width;
  cuvs::distance::DistanceType metric;
  bool host_dataset;
  bool include_serialized_dataset;
  bool use_source_indices;
  // std::optional<double>
  double min_recall;  // = std::nullopt;
  std::optional<float> ivf_pq_search_refine_ratio = std::nullopt;

  cuvs::neighbors::MergeStrategy merge_strategy =
    cuvs::neighbors::MergeStrategy::MERGE_STRATEGY_PHYSICAL;
  cuvs::neighbors::cagra::internal_dtype smem_dtype = cuvs::neighbors::cagra::internal_dtype::F16;
  /** When set, physical merge uses this overload instead of the default-params merge. */
  std::optional<cagra::merge_params> physical_merge_params = std::nullopt;
};

inline ::std::ostream& operator<<(::std::ostream& os, const AnnCagraInputs& p)
{
  const auto metric_str = [](const cuvs::distance::DistanceType dist) -> std::string {
    switch (dist) {
      case cuvs::distance::DistanceType::InnerProduct: return "InnerProduct";
      case cuvs::distance::DistanceType::L2Expanded: return "L2";
      case cuvs::distance::DistanceType::BitwiseHamming: return "BitwiseHamming";
      case cuvs::distance::DistanceType::CosineExpanded: return "Cosine";
      case cuvs::distance::DistanceType::BitwiseJaccard: return "BitwiseJaccard";
      case cuvs::distance::DistanceType::L1: return "L1";
      default: break;
    }
    return "Unknown";
  };

  std::map<search_algo, std::string> algo_name = {
    {search_algo::SINGLE_CTA, "single-cta"},      //
    {search_algo::MULTI_CTA, "multi_cta"},        //
    {search_algo::MULTI_KERNEL, "multi_kernel"},  //
    {search_algo::AUTO, "auto"}                   //
  };
  std::vector<std::string> build_algo = {
    "IVF_PQ", "NN_DESCENT", "ITERATIVE_CAGRA_SEARCH", "BRUTE_FORCE", "GPIPNN", "AUTO"};
  std::vector<std::string> merge_strategy = {"PHYSICAL", "LOGICAL"};
  os << "{n_queries=" << p.n_queries << ", dataset shape=" << p.n_rows << "x" << p.dim
     << ", degree=" << p.graph_degree << ", k=" << p.k << ", " << algo_name[p.algo]
     << ", max_queries=" << p.max_queries << ", itopk_size=" << p.itopk_size
     << ", search_width=" << p.search_width << ", metric=" << metric_str(p.metric) << ", "
     << (p.host_dataset ? "host" : "device") << ", build_algo=" << build_algo.at((int)p.build_algo)
     << ", merge_logic=" << merge_strategy.at((int)p.merge_strategy);
  if ((int)p.build_algo == 0 && p.ivf_pq_search_refine_ratio) {
    os << "(refine_rate=" << *p.ivf_pq_search_refine_ratio << ')';
  }
  os << '}';
  return os;
}

/**
 * Per-test-suite cache of the indices a fixture builds over its dataset.
 *
 * Many parameterized cases differ only in parameters that do not affect the build (search algo,
 * max_queries, team_size, k, n_queries, output index type, merge strategy, ...), and each of them
 * used to rebuild an identical index. The fixtures look their build up here instead. An entry is
 * reused only if its key matches *and* the case's freshly generated dataset is bitwise identical to
 * the copy the entry was built from, so an incomplete key cannot make a case search an index that
 * was built over different data. The entry owns that copy; the cached value (padded storage and
 * indices) may hold views into it.
 *
 * Cached values are shared between cases and must not be modified: the fixtures only search,
 * serialize and merge them, and none of these modify their inputs. The fixtures clear the cache in
 * TearDownTestSuite, so the GPU memory it holds is bounded by the distinct builds of one suite.
 */
template <typename KeyT, typename DataT, typename ValueT>
class test_index_cache {
 public:
  /** Returns the value cached for (`key`, `dataset`), or `build(owned copy of dataset)`. */
  template <typename BuildFn>
  auto get_or_build(raft::resources const& res,
                    KeyT const& key,
                    DataT const* dataset,
                    std::size_t size,
                    BuildFn&& build,
                    bool immutable_source = false) -> ValueT&
  {
    for (auto& e : entries_) {
      if (e->key == key && e->dataset.size() == size &&
          ((immutable_source && e->immutable_src_ptr == dataset) ||
           bitwise_equal(res, e->dataset.data(), dataset, size))) {
        if (immutable_source) { e->immutable_src_ptr = dataset; }
        return *e->value;
      }
    }
    cuda::stream_ref stream = raft::resource::get_cuda_stream(res);
    auto e                  = std::make_unique<entry>(entry{key,
                                           immutable_source ? dataset : nullptr,
                                           rmm::device_uvector<DataT>(size, stream),
                                           nullptr});
    raft::copy(e->dataset.data(), dataset, size, stream);
    e->value = std::make_unique<ValueT>(build(static_cast<DataT const*>(e->dataset.data())));
    raft::resource::sync_stream(res);
    entries_.push_back(std::move(e));
    return *entries_.back()->value;
  }

  void clear() { entries_.clear(); }

 private:
  struct entry {
    KeyT key;
    DataT const* immutable_src_ptr;
    rmm::device_uvector<DataT> dataset;
    std::unique_ptr<ValueT> value;
  };

  static auto bitwise_equal(raft::resources const& res,
                            DataT const* a,
                            DataT const* b,
                            std::size_t size) -> bool
  {
    auto const* a_bytes = reinterpret_cast<std::uint8_t const*>(a);
    auto const* b_bytes = reinterpret_cast<std::uint8_t const*>(b);
    return thrust::equal(
      raft::resource::get_thrust_policy(res), a_bytes, a_bytes + size * sizeof(DataT), b_bytes);
  }

  std::vector<std::unique_ptr<entry>> entries_;
};

/**
 * Per-test-suite cache of deterministically generated (database, search_queries) pairs and
 * exact brute-force naive_knn ground truths. Cleared in TearDownTestSuite().
 */
template <typename DistanceT, typename DataT, typename IdxT>
class test_dataset_and_naive_cache {
 public:
  using dataset_key = std::tuple<int, int, int, bool>;  // n_rows, dim, n_queries, is_inner_product
  using naive_key =
    std::tuple<int, int, int, int, cuvs::distance::DistanceType, int64_t, bool>;  // n_rows, dim,
                                                                                  // n_queries, k,
                                                                                  // metric,
                                                                                  // filter_offset,
                                                                                  // shift_indices

  struct dataset_entry {
    raft::resources res;
    rmm::device_uvector<DataT> database;
    rmm::device_uvector<DataT> search_queries;

    dataset_entry(raft::resources&& r,
                  rmm::device_uvector<DataT>&& db,
                  rmm::device_uvector<DataT>&& q)
      : res(std::move(r)), database(std::move(db)), search_queries(std::move(q))
    {
    }
  };

  struct naive_entry {
    std::vector<IdxT> indices;
    std::vector<DistanceT> distances;
  };

  auto get_or_init_dataset(int n_rows, int dim, int n_queries, cuvs::distance::DistanceType metric)
    -> dataset_entry const&
  {
    const dataset_key key{
      n_rows, dim, n_queries, metric == cuvs::distance::DistanceType::InnerProduct};
    auto it = datasets_.find(key);
    if (it != datasets_.end()) { return *it->second; }

    raft::resources cache_res;
    auto cache_stream = raft::resource::get_cuda_stream(cache_res);
    rmm::device_uvector<DataT> db(static_cast<size_t>(n_rows) * dim, cache_stream);
    rmm::device_uvector<DataT> q(static_cast<size_t>(n_queries) * dim, cache_stream);
    raft::random::RngState r(1234ULL);
    InitDataset(cache_res, db.data(), n_rows, dim, metric, r);
    InitDataset(cache_res, q.data(), n_queries, dim, metric, r);
    raft::resource::sync_stream(cache_res);

    auto entry = std::make_unique<dataset_entry>(std::move(cache_res), std::move(db), std::move(q));
    return *datasets_.emplace(key, std::move(entry)).first->second;
  }

  template <typename SearchIdxT>
  void get_or_compute_naive(raft::resources const& handle,
                            DataT const* database_ptr,
                            DataT const* queries_ptr,
                            int n_rows,
                            int dim,
                            int n_queries,
                            int k,
                            cuvs::distance::DistanceType metric,
                            std::vector<SearchIdxT>& indices_out,
                            std::vector<DistanceT>& distances_out,
                            int64_t filter_offset = 0,
                            bool shift_indices    = false)
  {
    const naive_key key{n_rows, dim, n_queries, k, metric, filter_offset, shift_indices};
    auto it = naive_.find(key);
    if (it == naive_.end()) {
      const size_t queries_size = static_cast<size_t>(n_queries) * k;
      naive_entry entry;
      entry.indices.resize(queries_size);
      entry.distances.resize(queries_size);

      auto stream = raft::resource::get_cuda_stream(handle);
      rmm::device_uvector<DistanceT> distances_naive_dev(queries_size, stream);
      rmm::device_uvector<IdxT> indices_naive_dev(queries_size, stream);
      auto const* db_ptr = database_ptr + static_cast<size_t>(filter_offset) * dim;
      cuvs::neighbors::naive_knn<DistanceT, DataT, IdxT>(handle,
                                                         distances_naive_dev.data(),
                                                         indices_naive_dev.data(),
                                                         queries_ptr,
                                                         db_ptr,
                                                         n_queries,
                                                         static_cast<int>(n_rows - filter_offset),
                                                         dim,
                                                         k,
                                                         metric);
      if (shift_indices && filter_offset > 0) {
        raft::linalg::addScalar(indices_naive_dev.data(),
                                indices_naive_dev.data(),
                                static_cast<IdxT>(filter_offset),
                                queries_size,
                                stream.get());
      }
      raft::update_host(entry.distances.data(), distances_naive_dev.data(), queries_size, stream);
      raft::update_host(entry.indices.data(), indices_naive_dev.data(), queries_size, stream);
      raft::resource::sync_stream(handle);
      it = naive_.emplace(key, std::move(entry)).first;
    }

    distances_out = it->second.distances;
    if constexpr (std::is_same_v<SearchIdxT, IdxT>) {
      indices_out = it->second.indices;
    } else {
      indices_out.resize(it->second.indices.size());
      for (size_t i = 0; i < it->second.indices.size(); ++i) {
        indices_out[i] = static_cast<SearchIdxT>(it->second.indices[i]);
      }
    }
  }

  void clear()
  {
    naive_.clear();
    datasets_.clear();
  }

 private:
  std::map<dataset_key, std::unique_ptr<dataset_entry>> datasets_;
  std::map<naive_key, naive_entry> naive_;
};

/**
 * Key of an index the AnnCagraInputs fixtures build: the fields their index_params and build steps
 * are derived from. The dataset itself is compared by test_index_cache.
 */
using cagra_build_key = std::tuple<int,                           // n_rows
                                   int,                           // dim
                                   cuvs::distance::DistanceType,  // metric
                                   int,                           // graph_degree
                                   graph_build_algo,              // build_algo
                                   std::optional<float>,          // ivf_pq_search_refine_ratio
                                   bool,                          // host_dataset
                                   bool>;                         // use_source_indices

using cagra_physical_merge_key = std::tuple<cagra_build_key,
                                            bool,               // has physical_merge_params
                                            cagra::merge_algo,  // algo
                                            uint32_t,           // levels
                                            uint32_t,           // root_fanout
                                            uint32_t,           // lower_fanout
                                            double,             // leader_fraction
                                            uint32_t,           // max_leaders
                                            uint32_t,           // leaf_size
                                            uint32_t>;          // leaf_degree

inline auto make_cagra_build_key(AnnCagraInputs const& ps) -> cagra_build_key
{
  return {ps.n_rows,
          ps.dim,
          ps.metric,
          ps.graph_degree,
          ps.build_algo,
          ps.ivf_pq_search_refine_ratio,
          ps.host_dataset,
          ps.use_source_indices};
}

inline auto make_cagra_physical_merge_key(AnnCagraInputs const& ps) -> cagra_physical_merge_key
{
  const auto mp = ps.physical_merge_params.value_or(cagra::merge_params{});
  return {make_cagra_build_key(ps),
          ps.physical_merge_params.has_value(),
          mp.algo,
          mp.levels,
          mp.root_fanout,
          mp.lower_fanout,
          mp.leader_fraction,
          mp.max_leaders,
          mp.leaf_size,
          mp.leaf_degree};
}

/** Cached physically merged CAGRA index and its owning concatenated dataset. */
template <typename DataT, typename IdxT>
struct cagra_merged_index {
  std::unique_ptr<cuvs::neighbors::device_padded_dataset<DataT, int64_t>> dataset;
  cagra::device_padded_index<DataT, IdxT> index;
};

/** The two half-indices merged by AnnCagraIndexMergeTest and AnnCagraIndexFilteredMergeTest. */
template <typename DataT, typename IdxT>
struct cagra_merge_halves {
  cuvs::neighbors::test::padded_device_matrix_for_cagra<DataT> padded0;
  cuvs::neighbors::test::padded_device_matrix_for_cagra<DataT> padded1;
  cagra::device_padded_index<DataT, IdxT> index0;
  cagra::device_padded_index<DataT, IdxT> index1;
};

/** Builds one index over the first 55% of the rows of `data` and one over the rest. */
template <typename DataT, typename IdxT>
auto build_cagra_merge_halves(raft::resources const& res,
                              cagra::index_params const& index_params,
                              AnnCagraInputs const& ps,
                              DataT const* data) -> cagra_merge_halves<DataT, IdxT>
{
  const double split_ratio         = 0.55;
  const std::size_t database0_size = ps.n_rows * split_ratio;
  const std::size_t database1_size = ps.n_rows - database0_size;

  auto database0_view =
    raft::make_device_matrix_view<const DataT, int64_t>(data, database0_size, ps.dim);
  auto database1_view = raft::make_device_matrix_view<const DataT, int64_t>(
    data + database0_view.size(), database1_size, ps.dim);

  cagra_merge_halves<DataT, IdxT> halves{
    {res, database0_view},
    {res, database1_view},
    cagra::device_padded_index<DataT, IdxT>(res, index_params.metric),
    cagra::device_padded_index<DataT, IdxT>(res, index_params.metric)};
  std::optional<raft::host_matrix<DataT, int64_t>> database_host{std::nullopt};
  std::optional<raft::host_matrix_view<const DataT, int64_t>> ace_host0, ace_host1;
  if (ps.host_dataset) {
    database_host.emplace(raft::make_host_matrix<DataT, int64_t>(res, ps.n_rows, ps.dim));
    raft::copy(database_host->data_handle(),
               data,
               database_host->size(),
               raft::resource::get_cuda_stream(res));
    raft::resource::sync_stream(res);
    if (std::holds_alternative<cagra::graph_build_params::ace_params>(
          index_params.graph_build_params)) {
      ace_host0.emplace(raft::make_host_matrix_view<const DataT, int64_t>(
        database_host->data_handle(), database0_size, ps.dim));
      ace_host1.emplace(raft::make_host_matrix_view<const DataT, int64_t>(
        database_host->data_handle() + database0_size * ps.dim, database1_size, ps.dim));
    }
  }
  cagra_build_into_index(res, index_params, ace_host0, halves.padded0.view, halves.index0);
  cagra_build_into_index(res, index_params, ace_host1, halves.padded1.view, halves.index1);
  return halves;
}

template <typename DistanceT, typename DataT, typename IdxT>
class AnnCagraTest : public ::testing::TestWithParam<AnnCagraInputs> {
 public:
  AnnCagraTest()
    : stream_(raft::resource::get_cuda_stream(handle_)),
      ps(::testing::TestWithParam<AnnCagraInputs>::GetParam())
  {
  }

 protected:
  /**
   * Builds the index for `ps`, runs the serialize / deserialize round trip once, and then searches
   * the loaded index and checks the results once per output index type: `SearchIdxT` and each of
   * `MoreSearchIdxT`.
   */
  template <typename SearchIdxT = IdxT, typename... MoreSearchIdxT>
  void testCagra()
  {
    if constexpr (!std::is_same_v<DataT, float> && !std::is_same_v<DataT, half>) {
      if (ps.build_algo == graph_build_algo::BRUTE_FORCE) {
        GTEST_SKIP() << "Brute-force kNN graph construction supports only float and half";
      }
    }
    // Packed bitwise metrics require uint8_t search and a non-IVF-PQ builder.
    if ((ps.metric == cuvs::distance::DistanceType::BitwiseHamming ||
         ps.metric == cuvs::distance::DistanceType::BitwiseJaccard) &&
        ((!std::is_same_v<DataT, uint8_t>) || (ps.build_algo == graph_build_algo::IVF_PQ)))
      GTEST_SKIP();
    // If the dataset dimension is small and the dataset size is large, there can be a lot of
    // dataset vectors that have the same distance to the query, especially in the binary Hamming
    // distance, making it impossible to make a top-k ground truth.
    if (ps.metric == cuvs::distance::DistanceType::BitwiseHamming &&
        (ps.k * ps.dim * 8 / 5 /*(=magic number)*/ < ps.n_rows))
      GTEST_SKIP();
    if (ps.metric == cuvs::distance::DistanceType::L1 &&
        ps.build_algo != graph_build_algo::ITERATIVE_CAGRA_SEARCH)
      GTEST_SKIP();
    if (ps.metric == cuvs::distance::DistanceType::CosineExpanded) {
      if (ps.build_algo == graph_build_algo::ITERATIVE_CAGRA_SEARCH || ps.dim == 1) {
        GTEST_SKIP();
      }
    }
    // GPiPNN needs strictly more rows than the output degree, an even dimension, and contiguous
    // rows, and supports only L2 and cosine. These fixtures build from a CAGRA-padded view, so a
    // `dim` that is not already row-aligned for `DataT` reaches it with a padded stride.
    if (ps.build_algo == graph_build_algo::GPIPNN &&
        (ps.n_rows <= ps.graph_degree || ps.dim % 2 != 0 ||
         cuvs::neighbors::cagra_required_row_width<DataT>(static_cast<uint32_t>(ps.dim)) !=
           static_cast<uint32_t>(ps.dim) ||
         (ps.metric != cuvs::distance::DistanceType::L2Expanded &&
          ps.metric != cuvs::distance::DistanceType::CosineExpanded)))
      GTEST_SKIP();
    // Dataset size must be larger than 33 for NN Descent
    if (ps.build_algo == graph_build_algo::NN_DESCENT &&
        ((ps.n_rows < 33) || raft::round_up_safe(ps.n_rows, 32) <= ps.graph_degree * 3))
      GTEST_SKIP();

    cagra::index_params index_params;
    index_params.metric = ps.metric;  // Note: currently ony the cagra::index_params metric is
                                      // not used for knn_graph building.
    index_params.graph_degree              = ps.graph_degree;
    index_params.intermediate_graph_degree = ps.graph_degree * 2;
    switch (ps.build_algo) {
      case graph_build_algo::IVF_PQ:
        index_params.graph_build_params = graph_build_params::ivf_pq_params(
          raft::matrix_extent<int64_t>(ps.n_rows, ps.dim), index_params.metric);
        if (ps.ivf_pq_search_refine_ratio) {
          std::get<cuvs::neighbors::cagra::graph_build_params::ivf_pq_params>(
            index_params.graph_build_params)
            .refinement_rate = *ps.ivf_pq_search_refine_ratio;
        }
        break;
      case graph_build_algo::NN_DESCENT: {
        index_params.graph_build_params = graph_build_params::nn_descent_params(
          index_params.intermediate_graph_degree, index_params.metric);
        break;
      }
      case graph_build_algo::ITERATIVE_CAGRA_SEARCH: {
        index_params.graph_build_params = graph_build_params::iterative_search_params();
        break;
      }
      case graph_build_algo::BRUTE_FORCE:
        index_params.graph_build_params = graph_build_params::brute_force_params{};
        break;
      case graph_build_algo::GPIPNN: {
        index_params.graph_build_params = graph_build_params::gpipnn_params();
        break;
      }
      case graph_build_algo::AUTO:
        // do nothing
        break;
    };

    cagra::search_params search_params;
    search_params.algo        = ps.algo;
    search_params.max_queries = ps.max_queries;
    search_params.team_size   = ps.team_size;
    search_params.smem_dtype  = ps.smem_dtype;

    auto build_index = [&](DataT const* data) {
      auto database_view =
        raft::make_device_matrix_view<const DataT, int64_t>(data, ps.n_rows, ps.dim);
      cached_index c{{handle_, database_view},
                     cagra::device_padded_index<DataT, IdxT>(handle_, index_params.metric)};
      std::optional<raft::host_matrix<DataT, int64_t>> database_host{std::nullopt};
      std::optional<raft::host_matrix_view<const DataT, int64_t>> ace_host_dataset;
      if (ps.host_dataset) {
        database_host.emplace(raft::make_host_matrix<DataT, int64_t>(ps.n_rows, ps.dim));
        raft::copy(database_host->data_handle(), data, database_host->size(), stream_);
        raft::resource::sync_stream(handle_);
        if (std::holds_alternative<cagra::graph_build_params::ace_params>(
              index_params.graph_build_params)) {
          ace_host_dataset.emplace(raft::make_host_matrix_view<const DataT, int64_t>(
            database_host->data_handle(), ps.n_rows, ps.dim));
        }
      }
      cagra_build_into_index(handle_, index_params, ace_host_dataset, c.padded.view, c.index);

      if (ps.use_source_indices) {
        auto source_indices =
          raft::make_device_vector<IdxT, int64_t>(handle_, static_cast<int64_t>(c.index.size()));
        raft::linalg::map_offset(handle_, source_indices.view(), raft::cast_op<IdxT>{});
        c.index.update_source_indices(handle_, raft::make_const_mdspan(source_indices.view()));
      }
      return c;
    };
    // Built once per distinct build and shared with the cases that only differ in search
    // parameters (see build_cache()); serialize and search below do not modify it.
    auto const& built = build_cache().get_or_build(handle_,
                                                   make_cagra_build_key(ps),
                                                   dataset_->database.data(),
                                                   dataset_->database.size(),
                                                   build_index,
                                                   true);

    tmp_index_file index_file;
    cagra::serialize(handle_, index_file.filename, built.index, ps.include_serialized_dataset);

    cagra::device_padded_index<DataT, IdxT> index(handle_);
    std::unique_ptr<cuvs::neighbors::device_padded_dataset<DataT, int64_t>> loaded_dataset;
    cagra::deserialize(handle_, index_file.filename, &index, &loaded_dataset);

    if (!ps.include_serialized_dataset) {
      index = cagra::update_dataset(handle_, std::move(index), built.padded.view);
    }
    reference_recall = 1;

    searchAndCheck<SearchIdxT>(search_params, index);
    (searchAndCheck<MoreSearchIdxT>(search_params, index), ...);
  }

  /** Searches `index` into `SearchIdxT` outputs and checks the results against naive_knn. */
  template <typename SearchIdxT>
  void searchAndCheck(cagra::search_params const& search_params,
                      cagra::device_padded_index<DataT, IdxT> const& index)
  {
    size_t queries_size = ps.n_queries * ps.k;
    std::vector<SearchIdxT> indices_Cagra(queries_size);
    std::vector<SearchIdxT> indices_naive;
    std::vector<DistanceT> distances_Cagra(queries_size);
    std::vector<DistanceT> distances_naive;

    dataset_cache().template get_or_compute_naive<SearchIdxT>(handle_,
                                                              dataset_->database.data(),
                                                              dataset_->search_queries.data(),
                                                              ps.n_rows,
                                                              ps.dim,
                                                              ps.n_queries,
                                                              ps.k,
                                                              ps.metric,
                                                              indices_naive,
                                                              distances_naive);

    {
      rmm::device_uvector<DistanceT> distances_dev(queries_size, stream_);
      rmm::device_uvector<SearchIdxT> indices_dev(queries_size, stream_);

      {
        auto search_queries_view = raft::make_device_matrix_view<const DataT, int64_t>(
          dataset_->search_queries.data(), ps.n_queries, ps.dim);
        auto indices_out_view = raft::make_device_matrix_view<SearchIdxT, int64_t>(
          indices_dev.data(), ps.n_queries, ps.k);
        auto dists_out_view = raft::make_device_matrix_view<DistanceT, int64_t>(
          distances_dev.data(), ps.n_queries, ps.k);

        cagra::search(
          handle_, search_params, index, search_queries_view, indices_out_view, dists_out_view);
        raft::update_host(distances_Cagra.data(), distances_dev.data(), queries_size, stream_);
        raft::update_host(indices_Cagra.data(), indices_dev.data(), queries_size, stream_);

        raft::resource::sync_stream(handle_);
      }

      // for (int i = 0; i < min(ps.n_queries, 10); i++) {
      //   //  std::cout << "query " << i << std::end;
      //   print_vector("T", indices_naive.data() + i * ps.k, ps.k, std::cout);
      //   print_vector("C", indices_Cagra.data() + i * ps.k, ps.k, std::cout);
      //   print_vector("T", distances_naive.data() + i * ps.k, ps.k, std::cout);
      //   print_vector("C", distances_Cagra.data() + i * ps.k, ps.k, std::cout);
      // }

      // Heuristic recall threshold update
      double min_recall = ps.min_recall;
      if (ps.graph_degree < 50) { min_recall *= 0.94; }
      if (ps.graph_degree < 40) { min_recall *= 0.94; }
      min_recall = min_recall * reference_recall;
      EXPECT_TRUE(eval_neighbours(indices_naive,
                                  indices_Cagra,
                                  distances_naive,
                                  distances_Cagra,
                                  ps.n_queries,
                                  ps.k,
                                  0.003,
                                  min_recall));
      // Don't evaluate distances for CAGRA-Q for now as the error can be somewhat large
      EXPECT_TRUE(eval_distances(handle_,
                                 dataset_->database.data(),
                                 dataset_->search_queries.data(),
                                 indices_dev.data(),
                                 distances_dev.data(),
                                 ps.n_rows,
                                 ps.dim,
                                 ps.n_queries,
                                 ps.k,
                                 ps.metric,
                                 1.0e-4));
    }
  }

  void SetUp() override
  {
    if (!is_rounding_error_free_supported<DataT>(ps.dim)) { GTEST_SKIP(); }
    dataset_ = &dataset_cache().get_or_init_dataset(ps.n_rows, ps.dim, ps.n_queries, ps.metric);
  }

  void TearDown() override { raft::resource::sync_stream(handle_); }

 public:
  static void TearDownTestSuite()
  {
    build_cache().clear();
    dataset_cache().clear();
  }

 private:
  /** An index built by testCagra (source indices already applied) and the storage it views. */
  struct cached_index {
    cuvs::neighbors::test::padded_device_matrix_for_cagra<DataT> padded;
    cagra::device_padded_index<DataT, IdxT> index;
  };
  using build_cache_t   = test_index_cache<cagra_build_key, DataT, cached_index>;
  using dataset_cache_t = test_dataset_and_naive_cache<DistanceT, DataT, IdxT>;
  static auto build_cache() -> build_cache_t&
  {
    static build_cache_t cache;
    return cache;
  }
  static auto dataset_cache() -> dataset_cache_t&
  {
    static dataset_cache_t cache;
    return cache;
  }

  raft::resources handle_;
  cuda::stream_ref stream_;
  AnnCagraInputs ps;
  typename dataset_cache_t::dataset_entry const* dataset_{nullptr};
  double reference_recall;
};

template <typename DistanceT, typename DataT, typename IdxT>
class AnnCagraAddNodesTest : public ::testing::TestWithParam<AnnCagraInputs> {
 public:
  AnnCagraAddNodesTest()
    : stream_(raft::resource::get_cuda_stream(handle_)),
      ps(::testing::TestWithParam<AnnCagraInputs>::GetParam())
  {
  }

 protected:
  void testCagra()
  {
    if constexpr (!std::is_same_v<DataT, float> && !std::is_same_v<DataT, half>) {
      if (ps.build_algo == graph_build_algo::BRUTE_FORCE) {
        GTEST_SKIP() << "Brute-force kNN graph construction supports only float and half";
      }
    }
    if (ps.metric == cuvs::distance::DistanceType::L1 &&
        ps.build_algo != graph_build_algo::ITERATIVE_CAGRA_SEARCH)
      GTEST_SKIP();
    if (ps.metric == cuvs::distance::DistanceType::CosineExpanded) {
      if (ps.build_algo == graph_build_algo::ITERATIVE_CAGRA_SEARCH || ps.dim == 1) {
        GTEST_SKIP();
      }
    }
    // GPiPNN needs strictly more rows than the output degree, an even dimension, and contiguous
    // rows, and supports only L2 and cosine. These fixtures build from a CAGRA-padded view, so a
    // `dim` that is not already row-aligned for `DataT` reaches it with a padded stride.
    if (ps.build_algo == graph_build_algo::GPIPNN &&
        (ps.n_rows <= ps.graph_degree || ps.dim % 2 != 0 ||
         cuvs::neighbors::cagra_required_row_width<DataT>(static_cast<uint32_t>(ps.dim)) !=
           static_cast<uint32_t>(ps.dim) ||
         (ps.metric != cuvs::distance::DistanceType::L2Expanded &&
          ps.metric != cuvs::distance::DistanceType::CosineExpanded)))
      GTEST_SKIP();
    // IVF_PQ graph build does not support BitwiseHamming
    if (ps.metric == cuvs::distance::DistanceType::BitwiseHamming &&
        ((!std::is_same_v<DataT, uint8_t>) || (ps.build_algo == graph_build_algo::IVF_PQ)))
      GTEST_SKIP();
    // If the dataset dimension is small and the dataset size is large, there can be a lot of
    // dataset vectors that have the same distance to the query, especially in the binary Hamming
    // distance, making it impossible to make a top-k ground truth.
    if (ps.metric == cuvs::distance::DistanceType::BitwiseHamming &&
        (ps.k * ps.dim * 8 / 5 /*(=magic number)*/ < ps.n_rows))
      GTEST_SKIP();
    // Dataset size must be larger than both 33 and the intermediate graph degree
    if (ps.build_algo == graph_build_algo::NN_DESCENT &&
        ((ps.n_rows < 33) || raft::round_up_safe(ps.n_rows, 32) <= ps.graph_degree * 3))
      GTEST_SKIP();

    size_t queries_size = ps.n_queries * ps.k;
    std::vector<IdxT> indices_Cagra(queries_size);
    std::vector<IdxT> indices_naive;
    std::vector<DistanceT> distances_Cagra(queries_size);
    std::vector<DistanceT> distances_naive;

    dataset_cache().template get_or_compute_naive<IdxT>(handle_,
                                                        dataset_->database.data(),
                                                        dataset_->search_queries.data(),
                                                        ps.n_rows,
                                                        ps.dim,
                                                        ps.n_queries,
                                                        ps.k,
                                                        ps.metric,
                                                        indices_naive,
                                                        distances_naive);

    {
      rmm::device_uvector<DistanceT> distances_dev(queries_size, stream_);
      rmm::device_uvector<IdxT> indices_dev(queries_size, stream_);

      {
        cagra::index_params index_params;
        index_params.metric = ps.metric;  // Note: currently ony the cagra::index_params metric is
                                          // not used for knn_graph building.
        index_params.graph_degree              = ps.graph_degree;
        index_params.intermediate_graph_degree = ps.graph_degree * 2;

        switch (ps.build_algo) {
          case graph_build_algo::IVF_PQ:
            index_params.graph_build_params = graph_build_params::ivf_pq_params(
              raft::matrix_extent<int64_t>(ps.n_rows, ps.dim), index_params.metric);
            if (ps.ivf_pq_search_refine_ratio) {
              std::get<cuvs::neighbors::cagra::graph_build_params::ivf_pq_params>(
                index_params.graph_build_params)
                .refinement_rate = *ps.ivf_pq_search_refine_ratio;
            }
            break;
          case graph_build_algo::NN_DESCENT: {
            index_params.graph_build_params = graph_build_params::nn_descent_params(
              index_params.intermediate_graph_degree, index_params.metric);
            break;
          }
          case graph_build_algo::ITERATIVE_CAGRA_SEARCH: {
            index_params.graph_build_params = graph_build_params::iterative_search_params();
            break;
          }
          case graph_build_algo::BRUTE_FORCE:
            index_params.graph_build_params = graph_build_params::brute_force_params{};
            break;
          case graph_build_algo::GPIPNN: {
            index_params.graph_build_params = graph_build_params::gpipnn_params();
            break;
          }
          case graph_build_algo::AUTO:
            // do nothing
            break;
        };

        cagra::search_params search_params;
        search_params.algo        = ps.algo;
        search_params.max_queries = ps.max_queries;
        search_params.team_size   = ps.team_size;
        search_params.itopk_size  = ps.itopk_size;

        const double initial_dataset_ratio      = 0.90;
        const std::size_t initial_database_size = ps.n_rows * initial_dataset_ratio;

        auto build_initial = [&](DataT const* data) {
          auto initial_database_view = raft::make_device_matrix_view<const DataT, int64_t>(
            data, initial_database_size, ps.dim);
          cached_index c{{handle_, initial_database_view},
                         cagra::device_padded_index<DataT, IdxT>(handle_, index_params.metric)};
          std::optional<raft::host_matrix<DataT, int64_t>> database_host{std::nullopt};
          std::optional<raft::host_matrix_view<const DataT, int64_t>> ace_host_dataset;
          if (ps.host_dataset) {
            database_host.emplace(raft::make_host_matrix<DataT, int64_t>(ps.n_rows, ps.dim));
            raft::copy(database_host->data_handle(), data, initial_database_view.size(), stream_);
            raft::resource::sync_stream(handle_);
            if (std::holds_alternative<cagra::graph_build_params::ace_params>(
                  index_params.graph_build_params)) {
              ace_host_dataset.emplace(raft::make_host_matrix_view<const DataT, int64_t>(
                database_host->data_handle(), initial_database_size, ps.dim));
            }
          }
          cagra_build_into_index(handle_, index_params, ace_host_dataset, c.padded.view, c.index);
          return c;
        };

        auto init_key = make_cagra_build_key(ps);
        // host_dataset only changes the build path when ACE is selected.
        if (!std::holds_alternative<cagra::graph_build_params::ace_params>(
              index_params.graph_build_params)) {
          std::get<6>(init_key) = false;
        }
        auto const& built_initial = initial_build_cache().get_or_build(handle_,
                                                                       init_key,
                                                                       dataset_->database.data(),
                                                                       dataset_->database.size(),
                                                                       build_initial,
                                                                       true);
        // Clone the cached device graph because cagra::extend mutates index in place.
        auto graph_copy = raft::make_device_matrix<IdxT, int64_t>(
          handle_, built_initial.index.graph().extent(0), built_initial.index.graph().extent(1));
        raft::copy(graph_copy.data_handle(),
                   built_initial.index.graph().data_handle(),
                   built_initial.index.graph().size(),
                   stream_);
        cagra::device_padded_index<DataT, IdxT> index(handle_, index_params.metric);
        index.update_graph(handle_, std::move(graph_copy));
        index = cagra::update_dataset(handle_, std::move(index), built_initial.padded.view);

        cagra::extend_params extend_params;
        auto all_database_device_view = raft::make_device_matrix_view<const DataT, int64_t>(
          static_cast<const DataT*>(dataset_->database.data()), ps.n_rows, ps.dim);
        // Caller owns concatenation: extended_padded already holds old || new.
        cuvs::neighbors::test::padded_device_matrix_for_cagra<DataT> extended_padded(
          handle_, all_database_device_view);
        cagra::extend(handle_,
                      extend_params,
                      extended_padded.view,
                      static_cast<int64_t>(initial_database_size),
                      index);

        auto search_queries_view = raft::make_device_matrix_view<const DataT, int64_t>(
          dataset_->search_queries.data(), ps.n_queries, ps.dim);
        auto indices_out_view =
          raft::make_device_matrix_view<IdxT, int64_t>(indices_dev.data(), ps.n_queries, ps.k);
        auto dists_out_view = raft::make_device_matrix_view<DistanceT, int64_t>(
          distances_dev.data(), ps.n_queries, ps.k);

        cagra::search(
          handle_, search_params, index, search_queries_view, indices_out_view, dists_out_view);
        raft::update_host(distances_Cagra.data(), distances_dev.data(), queries_size, stream_);
        raft::update_host(indices_Cagra.data(), indices_dev.data(), queries_size, stream_);
        raft::resource::sync_stream(handle_);
      }

      // Heuristic recall threshold update
      double min_recall = ps.min_recall;
      if (ps.graph_degree < 50) { min_recall *= 0.94; }
      if (ps.graph_degree < 40) { min_recall *= 0.94; }
      // AUTO may select MULTI_CTA, whose automatic iteration limit is shallower.
      if (ps.algo == search_algo::MULTI_CTA || ps.algo == search_algo::AUTO) {
        min_recall *= 0.985;
      }
      EXPECT_TRUE(eval_neighbours(indices_naive,
                                  indices_Cagra,
                                  distances_naive,
                                  distances_Cagra,
                                  ps.n_queries,
                                  ps.k,
                                  0.006,
                                  min_recall));
      EXPECT_TRUE(eval_distances(handle_,
                                 dataset_->database.data(),
                                 dataset_->search_queries.data(),
                                 indices_dev.data(),
                                 distances_dev.data(),
                                 ps.n_rows,
                                 ps.dim,
                                 ps.n_queries,
                                 ps.k,
                                 ps.metric,
                                 1.0e-4));
    }
  }

  void SetUp() override
  {
    if (!is_rounding_error_free_supported<DataT>(ps.dim)) { GTEST_SKIP(); }
    dataset_ = &dataset_cache().get_or_init_dataset(ps.n_rows, ps.dim, ps.n_queries, ps.metric);
  }

  void TearDown() override { raft::resource::sync_stream(handle_); }

 public:
  static void TearDownTestSuite()
  {
    initial_build_cache().clear();
    dataset_cache().clear();
  }

 private:
  struct cached_index {
    cuvs::neighbors::test::padded_device_matrix_for_cagra<DataT> padded;
    cagra::device_padded_index<DataT, IdxT> index;
  };
  using build_cache_t   = test_index_cache<cagra_build_key, DataT, cached_index>;
  using dataset_cache_t = test_dataset_and_naive_cache<DistanceT, DataT, IdxT>;
  static auto initial_build_cache() -> build_cache_t&
  {
    static build_cache_t cache;
    return cache;
  }
  static auto dataset_cache() -> dataset_cache_t&
  {
    static dataset_cache_t cache;
    return cache;
  }

  raft::resources handle_;
  cuda::stream_ref stream_;
  AnnCagraInputs ps;
  typename dataset_cache_t::dataset_entry const* dataset_{nullptr};
};

template <typename DistanceT, typename DataT, typename IdxT>
class AnnCagraFilterTest : public ::testing::TestWithParam<AnnCagraInputs> {
 public:
  AnnCagraFilterTest()
    : stream_(raft::resource::get_cuda_stream(handle_)),
      ps(::testing::TestWithParam<AnnCagraInputs>::GetParam())
  {
  }

 protected:
  void testCagra()
  {
    if constexpr (!std::is_same_v<DataT, float> && !std::is_same_v<DataT, half>) {
      if (ps.build_algo == graph_build_algo::BRUTE_FORCE) {
        GTEST_SKIP() << "Brute-force kNN graph construction supports only float and half";
      }
    }
    if (ps.metric == cuvs::distance::DistanceType::L1 &&
        ps.build_algo != graph_build_algo::ITERATIVE_CAGRA_SEARCH)
      GTEST_SKIP();
    if (ps.metric == cuvs::distance::DistanceType::CosineExpanded) {
      if (ps.build_algo == graph_build_algo::ITERATIVE_CAGRA_SEARCH || ps.dim == 1) {
        GTEST_SKIP();
      }
    }
    // GPiPNN needs strictly more rows than the output degree, an even dimension, and contiguous
    // rows, and supports only L2 and cosine. These fixtures build from a CAGRA-padded view, so a
    // `dim` that is not already row-aligned for `DataT` reaches it with a padded stride.
    if (ps.build_algo == graph_build_algo::GPIPNN &&
        (ps.n_rows <= ps.graph_degree || ps.dim % 2 != 0 ||
         cuvs::neighbors::cagra_required_row_width<DataT>(static_cast<uint32_t>(ps.dim)) !=
           static_cast<uint32_t>(ps.dim) ||
         (ps.metric != cuvs::distance::DistanceType::L2Expanded &&
          ps.metric != cuvs::distance::DistanceType::CosineExpanded)))
      GTEST_SKIP();
    // IVF_PQ graph build does not support BitwiseHamming
    if (ps.metric == cuvs::distance::DistanceType::BitwiseHamming &&
        ((!std::is_same_v<DataT, uint8_t>) || (ps.build_algo == graph_build_algo::IVF_PQ)))
      GTEST_SKIP();
    // If the dataset dimension is small and the dataset size is large, there can be a lot of
    // dataset vectors that have the same distance to the query, especially in the binary Hamming
    // distance, making it impossible to make a top-k ground truth.
    if (ps.metric == cuvs::distance::DistanceType::BitwiseHamming &&
        (ps.k * ps.dim * 8 / 5 /*(=magic number)*/ < ps.n_rows))
      GTEST_SKIP();
    // Dataset size must be larger than both 33 and the intermediate graph degree
    if (ps.build_algo == graph_build_algo::NN_DESCENT &&
        ((ps.n_rows < 33) || raft::round_up_safe(ps.n_rows, 32) <= ps.graph_degree * 3))
      GTEST_SKIP();

    size_t queries_size = ps.n_queries * ps.k;
    std::vector<IdxT> indices_Cagra(queries_size);
    std::vector<IdxT> indices_naive;
    std::vector<DistanceT> distances_Cagra(queries_size);
    std::vector<DistanceT> distances_naive;

    dataset_cache().template get_or_compute_naive<IdxT>(handle_,
                                                        dataset_->database.data(),
                                                        dataset_->search_queries.data(),
                                                        ps.n_rows,
                                                        ps.dim,
                                                        ps.n_queries,
                                                        ps.k,
                                                        ps.metric,
                                                        indices_naive,
                                                        distances_naive,
                                                        test_cagra_sample_filter::offset,
                                                        true);

    {
      rmm::device_uvector<DistanceT> distances_dev(queries_size, stream_);
      rmm::device_uvector<IdxT> indices_dev(queries_size, stream_);

      {
        cagra::index_params index_params;
        index_params.metric = ps.metric;  // Note: currently ony the cagra::index_params metric is
                                          // not used for knn_graph building.
        index_params.graph_degree              = ps.graph_degree;
        index_params.intermediate_graph_degree = ps.graph_degree * 2;

        switch (ps.build_algo) {
          case graph_build_algo::IVF_PQ:
            index_params.graph_build_params = graph_build_params::ivf_pq_params(
              raft::matrix_extent<int64_t>(ps.n_rows, ps.dim), index_params.metric);
            if (ps.ivf_pq_search_refine_ratio) {
              std::get<cuvs::neighbors::cagra::graph_build_params::ivf_pq_params>(
                index_params.graph_build_params)
                .refinement_rate = *ps.ivf_pq_search_refine_ratio;
            }
            break;
          case graph_build_algo::NN_DESCENT: {
            index_params.graph_build_params =
              graph_build_params::nn_descent_params(index_params.intermediate_graph_degree);
            break;
          }
          case graph_build_algo::ITERATIVE_CAGRA_SEARCH: {
            index_params.graph_build_params = graph_build_params::iterative_search_params();
            break;
          }
          case graph_build_algo::BRUTE_FORCE:
            index_params.graph_build_params = graph_build_params::brute_force_params{};
            break;
          case graph_build_algo::GPIPNN: {
            index_params.graph_build_params = graph_build_params::gpipnn_params();
            break;
          }
          case graph_build_algo::AUTO:
            // do nothing
            break;
        };

        cagra::search_params search_params;
        search_params.algo        = ps.algo;
        search_params.max_queries = ps.max_queries;
        search_params.team_size   = ps.team_size;
        search_params.itopk_size  = ps.itopk_size;

        auto build_index = [&](DataT const* data) {
          auto database_view =
            raft::make_device_matrix_view<const DataT, int64_t>(data, ps.n_rows, ps.dim);
          cached_index c{{handle_, database_view},
                         cagra::device_padded_index<DataT, IdxT>(handle_)};
          std::optional<raft::host_matrix<DataT, int64_t>> database_host{std::nullopt};
          std::optional<raft::host_matrix_view<const DataT, int64_t>> ace_host_dataset;
          if (ps.host_dataset) {
            database_host.emplace(raft::make_host_matrix<DataT, int64_t>(ps.n_rows, ps.dim));
            raft::copy(database_host->data_handle(), data, database_host->size(), stream_);
            raft::resource::sync_stream(handle_);
            if (std::holds_alternative<cagra::graph_build_params::ace_params>(
                  index_params.graph_build_params)) {
              ace_host_dataset.emplace(raft::make_host_matrix_view<const DataT, int64_t>(
                database_host->data_handle(), ps.n_rows, ps.dim));
            }
          }
          cagra_build_into_index(handle_, index_params, ace_host_dataset, c.padded.view, c.index);

          if (ps.use_source_indices) {
            auto source_indices = raft::make_device_vector<IdxT, int64_t>(
              handle_, static_cast<int64_t>(c.index.size()));
            raft::linalg::map_offset(handle_, source_indices.view(), raft::cast_op<IdxT>{});
            c.index.update_source_indices(std::move(source_indices));
          }
          return c;
        };
        // Built once per distinct build and shared with the cases that only differ in search
        // parameters (see build_cache()); the searches below do not modify it.
        auto const& index = build_cache()
                              .get_or_build(handle_,
                                            make_cagra_build_key(ps),
                                            dataset_->database.data(),
                                            dataset_->database.size(),
                                            build_index,
                                            true)
                              .index;

        auto search_queries_view = raft::make_device_matrix_view<const DataT, int64_t>(
          dataset_->search_queries.data(), ps.n_queries, ps.dim);
        auto indices_out_view =
          raft::make_device_matrix_view<IdxT, int64_t>(indices_dev.data(), ps.n_queries, ps.k);
        auto dists_out_view = raft::make_device_matrix_view<DistanceT, int64_t>(
          distances_dev.data(), ps.n_queries, ps.k);
        auto removed_indices =
          raft::make_device_vector<int64_t, int64_t>(handle_, test_cagra_sample_filter::offset);
        thrust::sequence(
          raft::resource::get_thrust_policy(handle_),
          thrust::device_pointer_cast(removed_indices.data_handle()),
          thrust::device_pointer_cast(removed_indices.data_handle() + removed_indices.extent(0)));
        raft::resource::sync_stream(handle_);
        cuvs::core::bitset<std::uint32_t, int64_t> removed_indices_bitset(
          handle_, removed_indices.view(), ps.n_rows);
        auto bitset_filter_obj =
          cuvs::neighbors::filtering::bitset_filter(removed_indices_bitset.view());
        cagra::search(handle_,
                      search_params,
                      index,
                      search_queries_view,
                      indices_out_view,
                      dists_out_view,
                      bitset_filter_obj);
        raft::update_host(distances_Cagra.data(), distances_dev.data(), queries_size, stream_);
        raft::update_host(indices_Cagra.data(), indices_dev.data(), queries_size, stream_);
        raft::resource::sync_stream(handle_);

        std::vector<std::uint32_t> valid_ids_host;
        valid_ids_host.reserve(ps.n_rows - test_cagra_sample_filter::offset);
        for (std::uint32_t i = test_cagra_sample_filter::offset;
             i < static_cast<uint32_t>(ps.n_rows);
             ++i) {
          valid_ids_host.push_back(i);
        }

        rmm::device_uvector<std::uint32_t> valid_ids_device(valid_ids_host.size(), stream_);
        raft::copy(valid_ids_device.data(), valid_ids_host.data(), valid_ids_host.size(), stream_);

        auto valid_ids_view = raft::make_device_vector_view<const std::uint32_t, int64_t>(
          valid_ids_device.data(), static_cast<int64_t>(valid_ids_device.size()));
        auto candidate_fprs = std::vector<float>{0.01f};
        if (ps.n_rows == 1000 && ps.dim == 8 && ps.k == 16 &&
            ps.metric == cuvs::distance::DistanceType::L2Expanded &&
            ps.algo == search_algo::SINGLE_CTA) {
          // Keep this sweep narrow to avoid exploding test time while still validating the knob.
          candidate_fprs = {0.25f, 0.05f, 0.01f};
        }

        auto bloom_valid_fraction =
          static_cast<float>(valid_ids_host.size()) / static_cast<float>(ps.n_rows);
        for (auto target_false_positive_rate : candidate_fprs) {
          cuvs::core::bloom_filter global_bloom_filter(handle_,
                                                       static_cast<std::size_t>(ps.n_rows),
                                                       bloom_valid_fraction,
                                                       target_false_positive_rate);
          global_bloom_filter.add_async(handle_, valid_ids_view);
          raft::resource::sync_stream(handle_);

          if (candidate_fprs.size() > 1) {
            constexpr std::size_t fpr_probe_count = 100'000;
            rmm::device_uvector<std::uint32_t> fpr_probe_ids(fpr_probe_count, stream_);
            rmm::device_uvector<std::uint8_t> fpr_probe_hits(fpr_probe_count, stream_);
            thrust::sequence(raft::resource::get_thrust_policy(handle_),
                             fpr_probe_ids.begin(),
                             fpr_probe_ids.end(),
                             static_cast<std::uint32_t>(ps.n_rows));
            auto fpr_probe_ids_view = raft::make_device_vector_view<const std::uint32_t, int64_t>(
              fpr_probe_ids.data(), static_cast<int64_t>(fpr_probe_count));
            auto fpr_probe_hits_view = raft::make_device_vector_view<std::uint8_t, int64_t>(
              fpr_probe_hits.data(), static_cast<int64_t>(fpr_probe_count));
            global_bloom_filter.contains_async(handle_, fpr_probe_ids_view, fpr_probe_hits_view);

            std::vector<std::uint8_t> fpr_probe_hits_host(fpr_probe_count);
            raft::update_host(
              fpr_probe_hits_host.data(), fpr_probe_hits.data(), fpr_probe_count, stream_);
            raft::resource::sync_stream(handle_);

            auto false_positives = static_cast<std::size_t>(std::count_if(
              fpr_probe_hits_host.begin(), fpr_probe_hits_host.end(), [](std::uint8_t hit) {
                return hit != 0;
              }));
            auto observed_fpr =
              static_cast<double>(false_positives) / static_cast<double>(fpr_probe_count);
            auto target_fpr = static_cast<double>(target_false_positive_rate);
            auto standard_deviation =
              std::sqrt(target_fpr * (1.0 - target_fpr) / static_cast<double>(fpr_probe_count));
            auto fpr_upper_bound =
              target_fpr + 5.0 * standard_deviation + 1.0 / static_cast<double>(fpr_probe_count);
            RAFT_LOG_INFO("Bloom filter observed FPR = %f (%zu/%zu), target FPR = %f",
                          observed_fpr,
                          false_positives,
                          fpr_probe_count,
                          target_fpr);
            EXPECT_LE(observed_fpr, fpr_upper_bound);
          }

          auto bloom_filter_obj = cuvs::neighbors::filtering::bloom_filter(global_bloom_filter);

          cagra::search(handle_,
                        search_params,
                        index,
                        search_queries_view,
                        indices_out_view,
                        dists_out_view,
                        bloom_filter_obj);

          std::vector<IdxT> bloom_indices_host(queries_size);
          std::vector<DistanceT> bloom_distances_host(queries_size);
          raft::update_host(bloom_indices_host.data(), indices_dev.data(), queries_size, stream_);
          raft::update_host(
            bloom_distances_host.data(), distances_dev.data(), queries_size, stream_);
          raft::resource::sync_stream(handle_);

          std::vector<std::uint32_t> bloom_indices_as_keys_host(queries_size);
          bool bloom_out_of_domain = false;
          for (size_t i = 0; i < queries_size; ++i) {
            const auto id    = bloom_indices_host[i];
            bool negative_id = false;
            if constexpr (std::is_signed_v<IdxT>) { negative_id = id < IdxT{0}; }
            if (negative_id ||
                static_cast<std::uint64_t>(id) >= static_cast<std::uint64_t>(ps.n_rows)) {
              bloom_out_of_domain           = true;
              bloom_indices_as_keys_host[i] = 0;
            } else {
              bloom_indices_as_keys_host[i] = static_cast<std::uint32_t>(id);
            }
          }
          EXPECT_FALSE(bloom_out_of_domain);

          rmm::device_uvector<std::uint32_t> bloom_indices_as_keys_device(queries_size, stream_);
          rmm::device_uvector<std::uint8_t> bloom_accepts_device(queries_size, stream_);
          std::vector<std::uint8_t> bloom_accepts_host(queries_size);
          raft::copy(bloom_indices_as_keys_device.data(),
                     bloom_indices_as_keys_host.data(),
                     queries_size,
                     stream_);
          auto bloom_indices_as_keys_view =
            raft::make_device_vector_view<const std::uint32_t, int64_t>(
              bloom_indices_as_keys_device.data(), static_cast<int64_t>(queries_size));
          auto bloom_accepts_view = raft::make_device_vector_view<std::uint8_t, int64_t>(
            bloom_accepts_device.data(), static_cast<int64_t>(queries_size));
          global_bloom_filter.contains(handle_, bloom_indices_as_keys_view, bloom_accepts_view);
          raft::update_host(
            bloom_accepts_host.data(), bloom_accepts_device.data(), queries_size, stream_);
          raft::resource::sync_stream(handle_);
          EXPECT_TRUE(std::all_of(bloom_accepts_host.begin(),
                                  bloom_accepts_host.end(),
                                  [](std::uint8_t accepted) { return accepted != 0; }));

          auto bloom_recall_result = calc_recall(indices_naive,
                                                 bloom_indices_host,
                                                 distances_naive,
                                                 bloom_distances_host,
                                                 ps.n_queries,
                                                 ps.k,
                                                 0.003);
          auto bloom_recall        = std::get<0>(bloom_recall_result);
          auto bloom_match_count   = std::get<2>(bloom_recall_result);
          auto bloom_total_count   = std::get<3>(bloom_recall_result);
          RAFT_LOG_INFO("Bloom filter recall = %f (%zu/%zu), target_false_positive_rate = %f",
                        bloom_recall,
                        bloom_match_count,
                        bloom_total_count,
                        target_false_positive_rate);
          auto required_baseline_matches = static_cast<std::size_t>(
            std::ceil(ps.min_recall * static_cast<double>(bloom_total_count)));
          auto fpr_slack_matches = static_cast<std::size_t>(
            std::ceil(static_cast<double>(target_false_positive_rate) * bloom_total_count));
          auto recall_slack_matches = std::max<std::size_t>(
            1, static_cast<std::size_t>(std::ceil(0.01 * static_cast<double>(bloom_total_count))));
          auto permitted_misses       = fpr_slack_matches + recall_slack_matches;
          auto required_bloom_matches = required_baseline_matches > permitted_misses
                                          ? required_baseline_matches - permitted_misses
                                          : 0;
          auto bloom_min_recall =
            static_cast<double>(required_bloom_matches) / static_cast<double>(bloom_total_count);
          EXPECT_GE(bloom_recall, bloom_min_recall);
        }
      }

      // Test search results for nodes marked as filtered
      bool unacceptable_node = false;
      for (int q = 0; q < ps.n_queries; q++) {
        for (int i = 0; i < ps.k; i++) {
          const auto n      = indices_Cagra[q * ps.k + i];
          unacceptable_node = unacceptable_node | !test_cagra_sample_filter()(q, n);
        }
      }
      EXPECT_FALSE(unacceptable_node);

      // Heuristic recall threshold update
      double min_recall = ps.min_recall;
      if (ps.graph_degree < 50) { min_recall *= 0.94; }
      if (ps.graph_degree < 40) { min_recall *= 0.94; }
      // TODO(mfoerster): re-enable uniqueness test
      EXPECT_TRUE(eval_neighbours(indices_naive,
                                  indices_Cagra,
                                  distances_naive,
                                  distances_Cagra,
                                  ps.n_queries,
                                  ps.k,
                                  0.003,
                                  min_recall,
                                  false));
      // Don't evaluate distances for CAGRA-Q for now as the error can be somewhat large
      EXPECT_TRUE(eval_distances(handle_,
                                 dataset_->database.data(),
                                 dataset_->search_queries.data(),
                                 indices_dev.data(),
                                 distances_dev.data(),
                                 ps.n_rows,
                                 ps.dim,
                                 ps.n_queries,
                                 ps.k,
                                 ps.metric,
                                 1.0e-4));
    }
  }

  void SetUp() override
  {
    if (!is_rounding_error_free_supported<DataT>(ps.dim)) { GTEST_SKIP(); }
    dataset_ = &dataset_cache().get_or_init_dataset(ps.n_rows, ps.dim, ps.n_queries, ps.metric);
  }

  void TearDown() override { raft::resource::sync_stream(handle_); }

 public:
  static void TearDownTestSuite()
  {
    build_cache().clear();
    dataset_cache().clear();
  }

 private:
  /** An index built by testCagra (source indices already applied) and the storage it views. */
  struct cached_index {
    cuvs::neighbors::test::padded_device_matrix_for_cagra<DataT> padded;
    cagra::device_padded_index<DataT, IdxT> index;
  };
  using build_cache_t   = test_index_cache<cagra_build_key, DataT, cached_index>;
  using dataset_cache_t = test_dataset_and_naive_cache<DistanceT, DataT, IdxT>;
  static auto build_cache() -> build_cache_t&
  {
    static build_cache_t cache;
    return cache;
  }
  static auto dataset_cache() -> dataset_cache_t&
  {
    static dataset_cache_t cache;
    return cache;
  }

  raft::resources handle_;
  cuda::stream_ref stream_;
  AnnCagraInputs ps;
  typename dataset_cache_t::dataset_entry const* dataset_{nullptr};
};

template <typename DistanceT, typename DataT, typename IdxT>
class AnnCagraIndexFilteredMergeTest : public ::testing::TestWithParam<AnnCagraInputs> {
 public:
  AnnCagraIndexFilteredMergeTest()
    : stream_(raft::resource::get_cuda_stream(handle_)),
      ps(::testing::TestWithParam<AnnCagraInputs>::GetParam())
  {
  }

 protected:
  template <typename SearchIdxT = IdxT>
  void testCagra()
  {
    if constexpr (!std::is_same_v<DataT, float> && !std::is_same_v<DataT, half>) {
      if (ps.build_algo == graph_build_algo::BRUTE_FORCE) {
        GTEST_SKIP() << "Brute-force kNN graph construction supports only float and half";
      }
    }
    if (ps.metric == cuvs::distance::DistanceType::L1 &&
        ps.build_algo != graph_build_algo::ITERATIVE_CAGRA_SEARCH)
      GTEST_SKIP();
    if (ps.metric == cuvs::distance::DistanceType::CosineExpanded) {
      if (ps.build_algo == graph_build_algo::ITERATIVE_CAGRA_SEARCH || ps.dim == 1) {
        GTEST_SKIP();
      }
    }
    // GPiPNN needs strictly more rows than the output degree, an even dimension, and contiguous
    // rows, and supports only L2 and cosine. These fixtures build from a CAGRA-padded view, so a
    // `dim` that is not already row-aligned for `DataT` reaches it with a padded stride.
    if (ps.build_algo == graph_build_algo::GPIPNN &&
        (ps.n_rows <= ps.graph_degree || ps.dim % 2 != 0 ||
         cuvs::neighbors::cagra_required_row_width<DataT>(static_cast<uint32_t>(ps.dim)) !=
           static_cast<uint32_t>(ps.dim) ||
         (ps.metric != cuvs::distance::DistanceType::L2Expanded &&
          ps.metric != cuvs::distance::DistanceType::CosineExpanded)))
      GTEST_SKIP();
    // Packed bitwise metrics require uint8_t search and a non-IVF-PQ builder.
    if ((ps.metric == cuvs::distance::DistanceType::BitwiseHamming ||
         ps.metric == cuvs::distance::DistanceType::BitwiseJaccard) &&
        ((!std::is_same_v<DataT, uint8_t>) || (ps.build_algo == graph_build_algo::IVF_PQ)))
      GTEST_SKIP();
    // If the dataset dimension is small and the dataset size is large, there can be a lot of
    // dataset vectors that have the same distance to the query, especially in the binary Hamming
    // distance, making it impossible to make a top-k ground truth.
    if (ps.metric == cuvs::distance::DistanceType::BitwiseHamming &&
        (ps.k * ps.dim * 8 / 5 /*(=magic number)*/ < ps.n_rows))
      GTEST_SKIP();

    // Avoid splitting datasets with a size of 0
    if (ps.n_rows <= 3) GTEST_SKIP();

    // IVF_PQ requires the `n_rows >= n_lists`.
    if (ps.n_rows < 8 && ps.build_algo == graph_build_algo::IVF_PQ) GTEST_SKIP();

    // can only use physical merge for filtered merge
    if (ps.merge_strategy != cuvs::neighbors::MergeStrategy::MERGE_STRATEGY_PHYSICAL) {
      GTEST_SKIP();
    }

    // Can't filter out more rows than are in the dataset
    if (static_cast<uint32_t>(ps.n_rows) <= test_cagra_sample_filter::offset) { GTEST_SKIP(); }

    size_t queries_size = ps.n_queries * ps.k;
    std::vector<SearchIdxT> indices_Cagra(queries_size);
    std::vector<SearchIdxT> indices_naive;
    std::vector<DistanceT> distances_Cagra(queries_size);
    std::vector<DistanceT> distances_naive;

    dataset_cache().template get_or_compute_naive<SearchIdxT>(handle_,
                                                              dataset_->database.data(),
                                                              dataset_->search_queries.data(),
                                                              ps.n_rows,
                                                              ps.dim,
                                                              ps.n_queries,
                                                              ps.k,
                                                              ps.metric,
                                                              indices_naive,
                                                              distances_naive,
                                                              test_cagra_sample_filter::offset,
                                                              false);

    {
      rmm::device_uvector<DistanceT> distances_dev(queries_size, stream_);
      rmm::device_uvector<SearchIdxT> indices_dev(queries_size, stream_);

      {
        cagra::index_params index_params;
        index_params.metric = ps.metric;  // Note: currently ony the cagra::index_params metric is
                                          // not used for knn_graph building.
        index_params.graph_degree              = ps.graph_degree;
        index_params.intermediate_graph_degree = ps.graph_degree * 2;

        switch (ps.build_algo) {
          case graph_build_algo::IVF_PQ:
            index_params.graph_build_params = graph_build_params::ivf_pq_params(
              raft::matrix_extent<int64_t>(ps.n_rows, ps.dim), index_params.metric);
            if (ps.ivf_pq_search_refine_ratio) {
              std::get<cuvs::neighbors::cagra::graph_build_params::ivf_pq_params>(
                index_params.graph_build_params)
                .refinement_rate = *ps.ivf_pq_search_refine_ratio;
            }
            break;
          case graph_build_algo::NN_DESCENT: {
            index_params.graph_build_params =
              graph_build_params::nn_descent_params(index_params.intermediate_graph_degree);
            break;
          }
          case graph_build_algo::ITERATIVE_CAGRA_SEARCH: {
            index_params.graph_build_params = graph_build_params::iterative_search_params();
            break;
          }
          case graph_build_algo::BRUTE_FORCE:
            index_params.graph_build_params = graph_build_params::brute_force_params{};
            break;
          case graph_build_algo::GPIPNN: {
            index_params.graph_build_params = graph_build_params::gpipnn_params();
            break;
          }
          case graph_build_algo::AUTO:
            // do nothing
            break;
        };

        // The halves and filtered merged index are built once per distinct build and shared across
        // cases that only differ in search parameters (cagra::search does not modify merge_idx).
        auto build_halves = [&](DataT const* data) {
          return build_cagra_merge_halves<DataT, IdxT>(handle_, index_params, ps, data);
        };
        auto& halves = halves_cache().get_or_build(handle_,
                                                   make_cagra_build_key(ps),
                                                   dataset_->database.data(),
                                                   dataset_->database.size(),
                                                   build_halves,
                                                   true);

        auto build_merged = [&](DataT const*) {
          auto removed_indices =
            raft::make_device_vector<int64_t, int64_t>(handle_, test_cagra_sample_filter::offset);
          thrust::sequence(
            raft::resource::get_thrust_policy(handle_),
            thrust::device_pointer_cast(removed_indices.data_handle()),
            thrust::device_pointer_cast(removed_indices.data_handle() + removed_indices.extent(0)));
          cuvs::core::bitset<std::uint32_t, int64_t> removed_indices_bitset(
            handle_, removed_indices.view(), ps.n_rows);
          auto bitset_filter_obj =
            cuvs::neighbors::filtering::bitset_filter(removed_indices_bitset.view());

          std::vector<cuvs::neighbors::cagra::device_padded_index<DataT, IdxT>*> indices;
          indices.push_back(&halves.index0);
          indices.push_back(&halves.index1);

          std::vector<cuvs::neighbors::device_padded_dataset_view<DataT, int64_t>> dataset_views;
          for (auto* idx : indices) {
            dataset_views.push_back(idx->dataset());
          }

          // Exercise the real concatenate_datasets() helper with a filter -- it gathers directly
          // from index0's/index1's own device dataset storage (not from `database`).
          auto merged_dataset =
            cuvs::neighbors::concatenate_datasets<DataT>(handle_, dataset_views, bitset_filter_obj);
          auto merged_view = std::as_const(*merged_dataset).view();
          auto merge_idx =
            cuvs::neighbors::cagra::merge(handle_, index_params, indices, merged_view);
          return cagra_merged_index<DataT, IdxT>{std::move(merged_dataset), std::move(merge_idx)};
        };
        auto const& merged = merged_cache().get_or_build(handle_,
                                                         make_cagra_build_key(ps),
                                                         dataset_->database.data(),
                                                         dataset_->database.size(),
                                                         build_merged,
                                                         true);

        auto search_queries_view = raft::make_device_matrix_view<const DataT, int64_t>(
          dataset_->search_queries.data(), ps.n_queries, ps.dim);
        auto indices_out_view = raft::make_device_matrix_view<SearchIdxT, int64_t>(
          indices_dev.data(), ps.n_queries, ps.k);
        auto dists_out_view = raft::make_device_matrix_view<DistanceT, int64_t>(
          distances_dev.data(), ps.n_queries, ps.k);

        cagra::search_params search_params;
        search_params.algo        = ps.algo;
        search_params.max_queries = ps.max_queries;
        search_params.team_size   = ps.team_size;
        search_params.itopk_size  = ps.itopk_size;

        cuvs::neighbors::cagra::search(handle_,
                                       search_params,
                                       merged.index,
                                       search_queries_view,
                                       indices_out_view,
                                       dists_out_view);

        raft::update_host(distances_Cagra.data(), distances_dev.data(), queries_size, stream_);
        raft::update_host(indices_Cagra.data(), indices_dev.data(), queries_size, stream_);
        raft::resource::sync_stream(handle_);
      }

      // Heuristic recall threshold update
      double min_recall = ps.min_recall;
      if (ps.graph_degree < 50) { min_recall *= 0.94; }
      if (ps.graph_degree < 40) { min_recall *= 0.94; }
      EXPECT_TRUE(eval_neighbours(indices_naive,
                                  indices_Cagra,
                                  distances_naive,
                                  distances_Cagra,
                                  ps.n_queries,
                                  ps.k,
                                  0.006,
                                  min_recall));

      /* TODO: eval_distances doesn't work, potentially because of id translation mismatch
        EXPECT_TRUE(eval_distances(handle_,
                                   database.data(),
                                   search_queries.data(),
                                   indices_dev.data(),
                                   distances_dev.data(),
                                   ps.n_rows,
                                   ps.dim,
                                   ps.n_queries,
                                   ps.k,
                                   ps.metric,
                                   1.0e-4));
      }
      */
    }
  }

  void SetUp() override
  {
    if (!is_rounding_error_free_supported<DataT>(ps.dim)) { GTEST_SKIP(); }
    dataset_ = &dataset_cache().get_or_init_dataset(ps.n_rows, ps.dim, ps.n_queries, ps.metric);
  }

  void TearDown() override { raft::resource::sync_stream(handle_); }

 public:
  static void TearDownTestSuite()
  {
    merged_cache().clear();
    halves_cache().clear();
    dataset_cache().clear();
  }

 private:
  using halves_cache_t  = test_index_cache<cagra_build_key, DataT, cagra_merge_halves<DataT, IdxT>>;
  using merged_cache_t  = test_index_cache<cagra_build_key, DataT, cagra_merged_index<DataT, IdxT>>;
  using dataset_cache_t = test_dataset_and_naive_cache<DistanceT, DataT, IdxT>;
  static auto halves_cache() -> halves_cache_t&
  {
    static halves_cache_t cache;
    return cache;
  }
  static auto merged_cache() -> merged_cache_t&
  {
    static merged_cache_t cache;
    return cache;
  }
  static auto dataset_cache() -> dataset_cache_t&
  {
    static dataset_cache_t cache;
    return cache;
  }

  raft::resources handle_;
  cuda::stream_ref stream_;
  AnnCagraInputs ps;
  typename dataset_cache_t::dataset_entry const* dataset_{nullptr};
};

template <typename DistanceT, typename DataT, typename IdxT>
class AnnCagraIndexMergeTest : public ::testing::TestWithParam<AnnCagraInputs> {
 public:
  AnnCagraIndexMergeTest()
    : stream_(raft::resource::get_cuda_stream(handle_)),
      ps(::testing::TestWithParam<AnnCagraInputs>::GetParam())
  {
  }

 protected:
  /**
   * Builds the two half-indices for `ps`, merges them with `ps.merge_strategy`, and then searches
   * the merged index and checks the results once per output index type: `SearchIdxT` and each of
   * `MoreSearchIdxT`.
   */
  template <typename SearchIdxT = IdxT, typename... MoreSearchIdxT>
  void testCagra()
  {
    if constexpr (!std::is_same_v<DataT, float> && !std::is_same_v<DataT, half>) {
      if (ps.build_algo == graph_build_algo::BRUTE_FORCE) {
        GTEST_SKIP() << "Brute-force kNN graph construction supports only float and half";
      }
    }
    if (ps.metric == cuvs::distance::DistanceType::L1 &&
        ps.build_algo != graph_build_algo::ITERATIVE_CAGRA_SEARCH)
      GTEST_SKIP();
    if (ps.metric == cuvs::distance::DistanceType::CosineExpanded) {
      if (ps.build_algo == graph_build_algo::ITERATIVE_CAGRA_SEARCH || ps.dim == 1) {
        GTEST_SKIP();
      }
    }
    // GPiPNN needs strictly more rows than the output degree, an even dimension, and contiguous
    // rows, and supports only L2 and cosine. These fixtures build from a CAGRA-padded view, so a
    // `dim` that is not already row-aligned for `DataT` reaches it with a padded stride.
    if (ps.build_algo == graph_build_algo::GPIPNN &&
        (ps.n_rows <= ps.graph_degree || ps.dim % 2 != 0 ||
         cuvs::neighbors::cagra_required_row_width<DataT>(static_cast<uint32_t>(ps.dim)) !=
           static_cast<uint32_t>(ps.dim) ||
         (ps.metric != cuvs::distance::DistanceType::L2Expanded &&
          ps.metric != cuvs::distance::DistanceType::CosineExpanded)))
      GTEST_SKIP();
    // Packed bitwise metrics require uint8_t search and a non-IVF-PQ builder.
    if ((ps.metric == cuvs::distance::DistanceType::BitwiseHamming ||
         ps.metric == cuvs::distance::DistanceType::BitwiseJaccard) &&
        ((!std::is_same_v<DataT, uint8_t>) || (ps.build_algo == graph_build_algo::IVF_PQ)))
      GTEST_SKIP();
    // If the dataset dimension is small and the dataset size is large, there can be a lot of
    // dataset vectors that have the same distance to the query, especially in the binary Hamming
    // distance, making it impossible to make a top-k ground truth.
    if (ps.metric == cuvs::distance::DistanceType::BitwiseHamming &&
        (ps.k * ps.dim * 8 / 5 /*(=magic number)*/ < ps.n_rows))
      GTEST_SKIP();

    const double splite_ratio        = 0.55;
    const std::size_t database0_size = ps.n_rows * splite_ratio;
    const std::size_t database1_size = ps.n_rows - database0_size;
    // Dataset size must be larger than both 33 and the intermediate graph degree
    if (ps.build_algo == graph_build_algo::NN_DESCENT &&
        ((database0_size < 33) ||
         raft::round_up_safe(database0_size, 32lu) <= ps.graph_degree * 3lu))
      GTEST_SKIP();
    if (ps.build_algo == graph_build_algo::NN_DESCENT &&
        ((database1_size < 33) ||
         raft::round_up_safe(database1_size, 32lu) <= ps.graph_degree * 3lu))
      GTEST_SKIP();
    // Each half is built independently, so GPiPNN's row requirement applies to the smaller one.
    if (ps.build_algo == graph_build_algo::GPIPNN &&
        std::min(database0_size, database1_size) <= static_cast<std::size_t>(ps.graph_degree))
      GTEST_SKIP();

    // Avoid splitting datasets with a size of 0
    if (ps.n_rows <= 3) GTEST_SKIP();

    // IVF_PQ requires the `n_rows >= n_lists`.
    if (ps.n_rows < 8 && ps.build_algo == graph_build_algo::IVF_PQ) GTEST_SKIP();

    cagra::index_params index_params;
    index_params.metric = ps.metric;  // Note: currently ony the cagra::index_params metric is
                                      // not used for knn_graph building.
    index_params.graph_degree              = ps.graph_degree;
    index_params.intermediate_graph_degree = ps.graph_degree * 2;

    switch (ps.build_algo) {
      case graph_build_algo::IVF_PQ:
        index_params.graph_build_params = graph_build_params::ivf_pq_params(
          raft::matrix_extent<int64_t>(ps.n_rows, ps.dim), index_params.metric);
        if (ps.ivf_pq_search_refine_ratio) {
          std::get<cuvs::neighbors::cagra::graph_build_params::ivf_pq_params>(
            index_params.graph_build_params)
            .refinement_rate = *ps.ivf_pq_search_refine_ratio;
        }
        break;
      case graph_build_algo::NN_DESCENT: {
        index_params.graph_build_params =
          graph_build_params::nn_descent_params(index_params.intermediate_graph_degree);
        break;
      }
      case graph_build_algo::ITERATIVE_CAGRA_SEARCH: {
        index_params.graph_build_params = graph_build_params::iterative_search_params();
        break;
      }
      case graph_build_algo::BRUTE_FORCE:
        index_params.graph_build_params = graph_build_params::brute_force_params{};
        break;
      case graph_build_algo::GPIPNN: {
        index_params.graph_build_params = graph_build_params::gpipnn_params();
        break;
      }
      case graph_build_algo::AUTO:
        // do nothing
        break;
    };

    cagra::search_params search_params;
    search_params.algo        = ps.algo;
    search_params.max_queries = ps.max_queries;
    search_params.team_size   = ps.team_size;
    search_params.itopk_size  = ps.itopk_size;

    // The halves are built once per distinct build and shared with the cases that only differ in
    // search parameters or merge strategy (see halves_cache()). cagra::merge and composite_index
    // take non-const pointers but do not modify their inputs.
    auto build_halves = [&](DataT const* data) {
      return build_cagra_merge_halves<DataT, IdxT>(handle_, index_params, ps, data);
    };
    auto& halves = halves_cache().get_or_build(handle_,
                                               make_cagra_build_key(ps),
                                               dataset_->database.data(),
                                               dataset_->database.size(),
                                               build_halves,
                                               true);
    std::vector<cagra::device_padded_index<DataT, IdxT>*> indices_to_merge{&halves.index0,
                                                                           &halves.index1};

    if (ps.merge_strategy == cuvs::neighbors::MergeStrategy::MERGE_STRATEGY_PHYSICAL) {
      auto build_merged = [&](DataT const*) {
        // The merged index holds only a view, so merged_dataset must outlive it.
        // Exercise the real concatenate_datasets() helper -- it gathers directly from index0's
        // and index1's own device dataset storage, in indices_to_merge order.
        std::vector<cuvs::neighbors::device_padded_dataset_view<DataT, int64_t>> ds_views;
        for (auto* idx : indices_to_merge) {
          ds_views.push_back(idx->dataset());
        }
        auto merged_dataset = cuvs::neighbors::concatenate_datasets<DataT>(handle_, ds_views);
        auto merged_view    = std::as_const(*merged_dataset).view();
        auto merged_idx =
          ps.physical_merge_params.has_value()
            ? cagra::merge(
                handle_, index_params, indices_to_merge, merged_view, *ps.physical_merge_params)
            : cagra::merge(handle_, index_params, indices_to_merge, merged_view);
        return cagra_merged_index<DataT, IdxT>{std::move(merged_dataset), std::move(merged_idx)};
      };
      auto const& merged = merged_cache().get_or_build(handle_,
                                                       make_cagra_physical_merge_key(ps),
                                                       dataset_->database.data(),
                                                       dataset_->database.size(),
                                                       build_merged,
                                                       true);
      auto search        = [&](auto queries, auto neighbors, auto distances) {
        cagra::search(handle_, search_params, merged.index, queries, neighbors, distances);
      };
      searchAndCheck<SearchIdxT>(search);
      (searchAndCheck<MoreSearchIdxT>(search), ...);
    } else {
      auto search = [&](auto queries, auto neighbors, auto distances) {
        using out_index_type = typename decltype(neighbors)::value_type;
        cuvs::neighbors::composite::composite_index<DataT, IdxT, out_index_type> composite(
          indices_to_merge);
        composite.search(handle_, search_params, queries, neighbors, distances);
      };
      searchAndCheck<SearchIdxT>(search);
      (searchAndCheck<MoreSearchIdxT>(search), ...);
    }
  }

  /**
   * Runs `search(queries, neighbors, distances)` into `SearchIdxT` outputs and checks the results
   * against naive_knn over the whole (unsplit) database.
   */
  template <typename SearchIdxT, typename SearchFn>
  void searchAndCheck(SearchFn&& search)
  {
    size_t queries_size = ps.n_queries * ps.k;
    std::vector<SearchIdxT> indices_Cagra(queries_size);
    std::vector<SearchIdxT> indices_naive;
    std::vector<DistanceT> distances_Cagra(queries_size);
    std::vector<DistanceT> distances_naive;

    dataset_cache().template get_or_compute_naive<SearchIdxT>(handle_,
                                                              dataset_->database.data(),
                                                              dataset_->search_queries.data(),
                                                              ps.n_rows,
                                                              ps.dim,
                                                              ps.n_queries,
                                                              ps.k,
                                                              ps.metric,
                                                              indices_naive,
                                                              distances_naive);

    {
      rmm::device_uvector<DistanceT> distances_dev(queries_size, stream_);
      rmm::device_uvector<SearchIdxT> indices_dev(queries_size, stream_);

      {
        auto search_queries_view = raft::make_device_matrix_view<const DataT, int64_t>(
          dataset_->search_queries.data(), ps.n_queries, ps.dim);
        auto indices_out_view = raft::make_device_matrix_view<SearchIdxT, int64_t>(
          indices_dev.data(), ps.n_queries, ps.k);
        auto dists_out_view = raft::make_device_matrix_view<DistanceT, int64_t>(
          distances_dev.data(), ps.n_queries, ps.k);

        search(search_queries_view, indices_out_view, dists_out_view);

        raft::update_host(distances_Cagra.data(), distances_dev.data(), queries_size, stream_);
        raft::update_host(indices_Cagra.data(), indices_dev.data(), queries_size, stream_);
        raft::resource::sync_stream(handle_);
      }

      // Heuristic recall threshold update
      double min_recall = ps.min_recall;
      if (ps.graph_degree < 50) { min_recall *= 0.94; }
      if (ps.graph_degree < 40) { min_recall *= 0.94; }
      EXPECT_TRUE(eval_neighbours(indices_naive,
                                  indices_Cagra,
                                  distances_naive,
                                  distances_Cagra,
                                  ps.n_queries,
                                  ps.k,
                                  0.006,
                                  min_recall));
      EXPECT_TRUE(eval_distances(handle_,
                                 dataset_->database.data(),
                                 dataset_->search_queries.data(),
                                 indices_dev.data(),
                                 distances_dev.data(),
                                 ps.n_rows,
                                 ps.dim,
                                 ps.n_queries,
                                 ps.k,
                                 ps.metric,
                                 1.0e-4));
    }
  }

  void SetUp() override
  {
    if (!is_rounding_error_free_supported<DataT>(ps.dim)) { GTEST_SKIP(); }
    dataset_ = &dataset_cache().get_or_init_dataset(ps.n_rows, ps.dim, ps.n_queries, ps.metric);
  }

  void TearDown() override { raft::resource::sync_stream(handle_); }

 public:
  static void TearDownTestSuite()
  {
    merged_cache().clear();
    halves_cache().clear();
    dataset_cache().clear();
  }

 private:
  using halves_cache_t = test_index_cache<cagra_build_key, DataT, cagra_merge_halves<DataT, IdxT>>;
  using merged_cache_t =
    test_index_cache<cagra_physical_merge_key, DataT, cagra_merged_index<DataT, IdxT>>;
  using dataset_cache_t = test_dataset_and_naive_cache<DistanceT, DataT, IdxT>;
  static auto halves_cache() -> halves_cache_t&
  {
    static halves_cache_t cache;
    return cache;
  }
  static auto merged_cache() -> merged_cache_t&
  {
    static merged_cache_t cache;
    return cache;
  }
  static auto dataset_cache() -> dataset_cache_t&
  {
    static dataset_cache_t cache;
    return cache;
  }

  raft::resources handle_;
  cuda::stream_ref stream_;
  AnnCagraInputs ps;
  typename dataset_cache_t::dataset_entry const* dataset_{nullptr};
};

inline std::vector<AnnCagraInputs> generate_inputs()
{
  // TODO(tfeher): test MULTI_CTA kernel with search_width > 1 to allow multiple CTA per queries
  // The graph build time dominates the test time, so the graph build algo and the search algo are
  // swept separately instead of as a full tensor product.
  // L1 is only supported with ITERATIVE_CAGRA_SEARCH, BitwiseHamming is always skipped for 1000
  // rows with dim <= 16 and k = 16, and Cosine is skipped for dim == 1, so these are not included
  // where they would only be skipped.

  // Change graph dim, degree and graph build algo with a single search algo
  std::vector<AnnCagraInputs> inputs = raft::util::itertools::product<AnnCagraInputs>(
    {100},
    {1000},
    {1, 16},
    {16},                                                      // k
    {47, 64},                                                  // degree
    {graph_build_algo::IVF_PQ, graph_build_algo::NN_DESCENT},  // build algo.
    {search_algo::SINGLE_CTA},
    {0, 10},  // query size
    {0},
    {256},
    {1},
    {cuvs::distance::DistanceType::L2Expanded, cuvs::distance::DistanceType::InnerProduct},
    {false},
    {true},
    {true},
    {0.995},
    {std::optional<float>{std::nullopt}},
    {cuvs::neighbors::MergeStrategy::MERGE_STRATEGY_PHYSICAL});

  // Cosine is skipped for dim == 1
  auto inputs2 = raft::util::itertools::product<AnnCagraInputs>(
    {100},
    {1000},
    {16},
    {16},      // k
    {47, 64},  // degree
    {graph_build_algo::IVF_PQ, graph_build_algo::NN_DESCENT, graph_build_algo::BRUTE_FORCE},
    {search_algo::SINGLE_CTA},
    {0, 10},  // query size
    {0},
    {256},
    {1},
    {cuvs::distance::DistanceType::CosineExpanded},
    {false},
    {true},
    {true},
    {0.995},
    {std::optional<float>{std::nullopt}},
    {cuvs::neighbors::MergeStrategy::MERGE_STRATEGY_PHYSICAL});
  inputs.insert(inputs.end(), inputs2.begin(), inputs2.end());

  // Change search algo and max_query parameter with a single (cheap) graph build algo
  inputs2 = raft::util::itertools::product<AnnCagraInputs>(
    {100},
    {1000},
    {1, 16},
    {16},  // k
    {64},  // degree
    {graph_build_algo::IVF_PQ},
    {search_algo::MULTI_CTA, search_algo::MULTI_KERNEL},
    {0, 10},  // query size
    {0},
    {256},
    {1},
    {cuvs::distance::DistanceType::L2Expanded, cuvs::distance::DistanceType::InnerProduct},
    {false},
    {true},
    {true},
    {0.995},
    {std::optional<float>{std::nullopt}},
    {cuvs::neighbors::MergeStrategy::MERGE_STRATEGY_PHYSICAL});
  inputs.insert(inputs.end(), inputs2.begin(), inputs2.end());

  // Cosine is skipped for dim == 1
  inputs2 = raft::util::itertools::product<AnnCagraInputs>(
    {100},
    {1000},
    {16},
    {16},  // k
    {64},  // degree
    {graph_build_algo::IVF_PQ},
    {search_algo::MULTI_CTA, search_algo::MULTI_KERNEL},
    {0, 10},  // query size
    {0},
    {256},
    {1},
    {cuvs::distance::DistanceType::CosineExpanded},
    {false},
    {true},
    {true},
    {0.995},
    {std::optional<float>{std::nullopt}},
    {cuvs::neighbors::MergeStrategy::MERGE_STRATEGY_PHYSICAL});
  inputs.insert(inputs.end(), inputs2.begin(), inputs2.end());

  inputs2 = raft::util::itertools::product<AnnCagraInputs>(
    {100},
    {1000},
    {1, 16},
    {16},                            // k
    {32},                            // degree
    {graph_build_algo::NN_DESCENT},  // build algo.
    {search_algo::MULTI_CTA},
    {10},  // query size
    {0},
    {256},
    {1},
    {cuvs::distance::DistanceType::L2Expanded,
     cuvs::distance::DistanceType::InnerProduct,
     cuvs::distance::DistanceType::BitwiseHamming,
     cuvs::distance::DistanceType::BitwiseJaccard,
     cuvs::distance::DistanceType::CosineExpanded,
     cuvs::distance::DistanceType::L1},
    {false},
    {true},
    {false},
    {0.995},
    {std::optional<float>{std::nullopt}},
    {cuvs::neighbors::MergeStrategy::MERGE_STRATEGY_LOGICAL});
  inputs.insert(inputs.end(), inputs2.begin(), inputs2.end());

  // Additional distances tested with a single search algo.
  inputs2 = raft::util::itertools::product<AnnCagraInputs>(
    {1, 100},
    {1000},
    {8},
    {1, 16},  // k
    {32},     // degree
    {graph_build_algo::NN_DESCENT},
    {search_algo::SINGLE_CTA},
    {0},  // query size
    {0},
    {256},
    {1},
    {cuvs::distance::DistanceType::InnerProduct,
     cuvs::distance::DistanceType::BitwiseHamming,
     cuvs::distance::DistanceType::BitwiseJaccard,
     cuvs::distance::DistanceType::CosineExpanded,
     cuvs::distance::DistanceType::L1},
    {false},
    {true},
    {false},
    {0.995},
    {std::optional<float>{std::nullopt}},
    {cuvs::neighbors::MergeStrategy::MERGE_STRATEGY_PHYSICAL});
  inputs.insert(inputs.end(), inputs2.begin(), inputs2.end());

  // Corner cases for small datasets. IVF-PQ is excluded because its 8-bit codebook for these
  // dimensions requires at least 256 training rows.
  inputs2 = raft::util::itertools::product<AnnCagraInputs>(
    {2},
    {3, 6, 31, 32, 64, 101},
    {1, 10},
    {2},   // k
    {32},  // degree
    {graph_build_algo::NN_DESCENT},
    {search_algo::SINGLE_CTA, search_algo::MULTI_CTA, search_algo::MULTI_KERNEL},
    {0},  // query size
    {0},
    {256},
    {1},
    {cuvs::distance::DistanceType::L2Expanded},
    {false},
    {true},
    {true},
    {0.995},
    {std::optional<float>{std::nullopt}},
    {cuvs::neighbors::MergeStrategy::MERGE_STRATEGY_PHYSICAL,
     cuvs::neighbors::MergeStrategy::MERGE_STRATEGY_LOGICAL});
  inputs.insert(inputs.end(), inputs2.begin(), inputs2.end());

  // Varying dim and build algo.
  inputs2 = raft::util::itertools::product<AnnCagraInputs>(
    {100},
    {600},
    {3, 7, 17, 137, 192, 256, 1024},  // dim
    {16},                             // k
    {32},                             // degree
    {graph_build_algo::IVF_PQ,
     graph_build_algo::NN_DESCENT,
     graph_build_algo::ITERATIVE_CAGRA_SEARCH},
    {search_algo::AUTO},
    {10},
    {0},
    {64},
    {1},
    {cuvs::distance::DistanceType::L2Expanded,
     cuvs::distance::DistanceType::InnerProduct,
     cuvs::distance::DistanceType::BitwiseHamming,
     cuvs::distance::DistanceType::BitwiseJaccard,
     cuvs::distance::DistanceType::L1},
    {false},
    {true},
    {false},
    {0.995},
    {std::optional<float>{std::nullopt}},
    {cuvs::neighbors::MergeStrategy::MERGE_STRATEGY_PHYSICAL,
     cuvs::neighbors::MergeStrategy::MERGE_STRATEGY_LOGICAL});
  inputs.insert(inputs.end(), inputs2.begin(), inputs2.end());

  // Varying team_size, graph_build_algo
  inputs2 = raft::util::itertools::product<AnnCagraInputs>(
    {100},
    {500},
    {64},
    {16},
    {32},  // degree
    {graph_build_algo::IVF_PQ,
     graph_build_algo::NN_DESCENT,
     graph_build_algo::ITERATIVE_CAGRA_SEARCH},
    {search_algo::AUTO},
    {10},
    {0},  // team_size
    {64},
    {1},
    {cuvs::distance::DistanceType::L2Expanded,
     cuvs::distance::DistanceType::InnerProduct,
     cuvs::distance::DistanceType::BitwiseHamming,
     cuvs::distance::DistanceType::BitwiseJaccard,
     cuvs::distance::DistanceType::CosineExpanded,
     cuvs::distance::DistanceType::L1},
    {false},
    {false},
    {false},
    {0.995},
    {std::optional<float>{std::nullopt}},
    {cuvs::neighbors::MergeStrategy::MERGE_STRATEGY_PHYSICAL,
     cuvs::neighbors::MergeStrategy::MERGE_STRATEGY_LOGICAL});
  inputs.insert(inputs.end(), inputs2.begin(), inputs2.end());

  // Vary team size only.
  inputs2 = raft::util::itertools::product<AnnCagraInputs>(
    {100},
    {500},
    {64},
    {16},
    {32},  // degree
    {graph_build_algo::NN_DESCENT},
    {search_algo::AUTO},
    {10},
    {8, 16, 32},  // team_size
    {64},
    {1},
    {cuvs::distance::DistanceType::L2Expanded,
     cuvs::distance::DistanceType::InnerProduct,
     cuvs::distance::DistanceType::BitwiseHamming,
     cuvs::distance::DistanceType::BitwiseJaccard,
     cuvs::distance::DistanceType::CosineExpanded,
     cuvs::distance::DistanceType::L1},
    {false},
    {false},
    {false},
    {0.995},
    {std::optional<float>{std::nullopt}},
    {cuvs::neighbors::MergeStrategy::MERGE_STRATEGY_PHYSICAL});
  inputs.insert(inputs.end(), inputs2.begin(), inputs2.end());

  // Varying n_rows, host_dataset
  inputs2 = raft::util::itertools::product<AnnCagraInputs>(
    {100},
    {100},
    {32},
    {10},
    {32},  // degree
    {graph_build_algo::AUTO},
    {search_algo::AUTO},
    {10},
    {0},  // team_size
    {64},
    {1},
    {cuvs::distance::DistanceType::L2Expanded, cuvs::distance::DistanceType::InnerProduct},
    {true},
    {false},
    {true},
    {0.985},
    {std::optional<float>{std::nullopt}},
    {cuvs::neighbors::MergeStrategy::MERGE_STRATEGY_PHYSICAL,
     cuvs::neighbors::MergeStrategy::MERGE_STRATEGY_LOGICAL});
  inputs.insert(inputs.end(), inputs2.begin(), inputs2.end());

  // Refinement options
  // Varying host_dataset, ivf_pq_search_refine_ratio
  inputs2 = raft::util::itertools::product<AnnCagraInputs>(
    {100},
    {600},  // The 55/45 merge split must leave at least 256 rows for each 8-bit PQ codebook.
    {32},
    {16},
    {32},  // degree
    {graph_build_algo::IVF_PQ},
    {search_algo::AUTO},
    {10},
    {0},  // team_size
    {64},
    {1},
    {cuvs::distance::DistanceType::L2Expanded, cuvs::distance::DistanceType::InnerProduct},
    {false, true},
    {false},
    {true},
    {0.99},
    {1.0f, 2.0f, 3.0f},
    {cuvs::neighbors::MergeStrategy::MERGE_STRATEGY_PHYSICAL});
  inputs.insert(inputs.end(), inputs2.begin(), inputs2.end());

  // GPiPNN graph build, restricted to what it accepts: the metrics it supports,
  // `n_rows > graph_degree`, and a device-resident dataset with contiguous rows and an even `dim`.
  // These fixtures build from a CAGRA-padded view, so only a `dim` that already meets the 16-byte
  // row alignment arrives contiguous -- and this sweep runs for every `DataT` the fixture is
  // instantiated with, down to one-byte types, hence multiples of 16. Shapes outside the
  // requirements are covered by the rejection tests in ann_cagra/test_float_uint32_t.cu.
  inputs2 = raft::util::itertools::product<AnnCagraInputs>(
    {100},
    {1000},
    {16, 64},  // dim, row-aligned for every DataT as GPiPNN requires
    {16},      // k
    {32},      // degree
    {graph_build_algo::GPIPNN},
    {search_algo::SINGLE_CTA, search_algo::MULTI_CTA},
    {0},   // query size
    {0},   // team_size
    {64},  // itopk
    {1},
    {cuvs::distance::DistanceType::L2Expanded, cuvs::distance::DistanceType::CosineExpanded},
    {false},  // host_dataset: these fixtures only build from a host view for ACE, so for GPiPNN
              // this axis only duplicates cases. Host rejection is covered by HostDatasetRejected.
    {true},   // include_serialized_dataset
    {false},  // use_source_indices
    {0.995},  // min_recall
    {std::optional<float>{std::nullopt}},
    {cuvs::neighbors::MergeStrategy::MERGE_STRATEGY_PHYSICAL});
  inputs.insert(inputs.end(), inputs2.begin(), inputs2.end());

  return inputs;
}

inline std::vector<AnnCagraInputs> generate_addnode_inputs()
{
  // changing dim
  std::vector<AnnCagraInputs> inputs =
    raft::util::itertools::product<AnnCagraInputs>({100},
                                                   {1000},
                                                   {1, 8, 17, 64, 128, 137, 512, 1024},  // dim
                                                   {16},                                 // k
                                                   {32, 47, 64},                         // degree
                                                   {graph_build_algo::ITERATIVE_CAGRA_SEARCH},
                                                   {search_algo::AUTO},
                                                   {10},
                                                   {0},
                                                   {64},
                                                   {1},
                                                   {cuvs::distance::DistanceType::L2Expanded,
                                                    cuvs::distance::DistanceType::InnerProduct,
                                                    cuvs::distance::DistanceType::BitwiseHamming,
                                                    cuvs::distance::DistanceType::L1},
                                                   {false},
                                                   {true},
                                                   {true},
                                                   {0.995});

  // testing host and device datasets
  auto inputs2 = raft::util::itertools::product<AnnCagraInputs>(
    {100},
    {10000},
    {32},
    {10},
    {32},  // degree
    {graph_build_algo::AUTO},
    {search_algo::AUTO},
    {10},
    {0},  // team_size
    {64},
    {1},
    {cuvs::distance::DistanceType::L2Expanded,
     cuvs::distance::DistanceType::InnerProduct,
     cuvs::distance::DistanceType::CosineExpanded},
    {false, true},
    {false},
    {false},
    {0.985},
    {std::optional<float>{std::nullopt}},
    {cuvs::neighbors::MergeStrategy::MERGE_STRATEGY_PHYSICAL});
  inputs.insert(inputs.end(), inputs2.begin(), inputs2.end());

  return inputs;
}

inline std::vector<AnnCagraInputs> generate_filtering_inputs()
{
  // Charge graph dim, search algo
  std::vector<AnnCagraInputs> inputs = raft::util::itertools::product<AnnCagraInputs>(
    {100},
    {1000},
    {1, 8, 17, 102},
    {16},          // k
    {32, 47, 64},  // degree
    {graph_build_algo::NN_DESCENT},
    {search_algo::SINGLE_CTA, search_algo::MULTI_CTA, search_algo::MULTI_KERNEL},
    {0},  // query size
    {0},
    {256},
    {1},
    {cuvs::distance::DistanceType::L2Expanded},
    {false},
    {true},
    {false},
    {0.995});

  // Fixed dim, and changing neighbors and query size (output matrix size)
  auto inputs2 = raft::util::itertools::product<AnnCagraInputs>(
    {1, 100},
    {1000},
    {8},
    {1, 16},  // k
    {32},     // degree
    {graph_build_algo::NN_DESCENT},
    {search_algo::SINGLE_CTA, search_algo::MULTI_CTA, search_algo::MULTI_KERNEL},
    {0},  // query size
    {0},
    {256},
    {1},
    {cuvs::distance::DistanceType::L2Expanded, cuvs::distance::DistanceType::InnerProduct},
    {false},
    {true},
    {false},
    {0.995});
  inputs.insert(inputs.end(), inputs2.begin(), inputs2.end());

  return inputs;
}
const std::vector<AnnCagraInputs> inputs           = generate_inputs();
const std::vector<AnnCagraInputs> inputs_addnode   = generate_addnode_inputs();
const std::vector<AnnCagraInputs> inputs_filtering = generate_filtering_inputs();

/**
 * Returns `in` without the entries whose `key(entry)` equals that of an earlier entry. The first
 * occurrence is kept, and the order is preserved.
 */
template <typename KeyFn>
auto unique_inputs(std::vector<AnnCagraInputs> const& in, KeyFn key) -> std::vector<AnnCagraInputs>
{
  std::vector<AnnCagraInputs> out;
  for (auto const& p : in) {
    if (std::none_of(
          out.begin(), out.end(), [&](AnnCagraInputs const& q) { return key(q) == key(p); })) {
      out.push_back(p);
    }
  }
  return out;
}

/**
 * Inputs of AnnCagraTest: `inputs` without the cases AnnCagraTest cannot tell apart. The fixture
 * does not read merge_strategy, physical_merge_params, search_width or itopk_size (it leaves
 * search_params.itopk_size at its default), and host_dataset only adds an unused device-to-host
 * copy because no input selects ACE.
 */
inline auto generate_cagra_test_inputs() -> std::vector<AnnCagraInputs>
{
  return unique_inputs(inputs, [](AnnCagraInputs const& p) {
    return std::make_tuple(p.n_queries,
                           p.n_rows,
                           p.dim,
                           p.k,
                           p.graph_degree,
                           p.build_algo,
                           p.algo,
                           p.max_queries,
                           p.team_size,
                           p.metric,
                           p.include_serialized_dataset,
                           p.use_source_indices,
                           p.min_recall,
                           p.ivf_pq_search_refine_ratio,
                           p.smem_dtype);
  });
}

/**
 * Inputs of AnnCagraIndexMergeTest: `inputs` without the cases the fixture cannot tell apart. It
 * does not read include_serialized_dataset, use_source_indices, search_width or smem_dtype, and
 * host_dataset only adds an unused device-to-host copy. PHYSICAL / LOGICAL pairs stay separate.
 */
inline auto generate_index_merge_inputs() -> std::vector<AnnCagraInputs>
{
  return unique_inputs(inputs, [](AnnCagraInputs const& p) {
    auto const& mp = p.physical_merge_params;
    return std::make_tuple(p.n_queries,
                           p.n_rows,
                           p.dim,
                           p.k,
                           p.graph_degree,
                           p.build_algo,
                           p.algo,
                           p.max_queries,
                           p.team_size,
                           p.itopk_size,
                           p.metric,
                           p.min_recall,
                           p.ivf_pq_search_refine_ratio,
                           p.merge_strategy,
                           mp.has_value() ? std::optional{std::make_tuple(mp->algo,
                                                                          mp->levels,
                                                                          mp->root_fanout,
                                                                          mp->lower_fanout,
                                                                          mp->leader_fraction,
                                                                          mp->max_leaders,
                                                                          mp->leaf_size,
                                                                          mp->leaf_degree)}
                                          : std::nullopt);
  });
}

const std::vector<AnnCagraInputs> inputs_cagra_test  = generate_cagra_test_inputs();
const std::vector<AnnCagraInputs> inputs_index_merge = generate_index_merge_inputs();

// ===================================================================================
// Multi-partition CAGRA search (cagra::search over a std::vector<const index*>).
// Kept as a separate test class + input type (mirroring how extend/filter/merge are
// modeled), since the multi-partition path has its own axes (partition count, how rows
// are distributed across partitions) and does not exercise serialization / extend /
// merge / compression knobs.
// ===================================================================================

enum class partition_split {
  // Rows distributed as evenly as possible across partitions.
  EVEN,
  // Partition 0 gets ~half the rows; the remainder is split evenly among the rest.
  SKEWED
};

struct AnnCagraMpInputs {
  int n_queries;
  int n_rows;
  int dim;
  int k;
  int num_partitions;
  partition_split split;
  graph_build_algo build_algo;
  search_algo algo;
  int itopk_size;
  cuvs::distance::DistanceType metric;
  double min_recall;
  // 0 lets the search pick max_queries (min(n_queries, maxGridSize[1])). A smaller value forces
  // the per-launch query chunk loop, exercising multi-chunk output slicing and the filter offset.
  int max_queries = 0;
};

inline ::std::ostream& operator<<(::std::ostream& os, const AnnCagraMpInputs& p)
{
  const auto metric_str = [](const cuvs::distance::DistanceType dist) -> std::string {
    switch (dist) {
      case cuvs::distance::DistanceType::InnerProduct: return "InnerProduct";
      case cuvs::distance::DistanceType::L2Expanded: return "L2";
      case cuvs::distance::DistanceType::CosineExpanded: return "Cosine";
      case cuvs::distance::DistanceType::BitwiseJaccard: return "BitwiseJaccard";
      default: return "Unknown";
    }
  };
  std::map<search_algo, std::string> algo_name = {{search_algo::SINGLE_CTA, "single-cta"},
                                                  {search_algo::MULTI_CTA, "multi_cta"},
                                                  {search_algo::MULTI_KERNEL, "multi_kernel"},
                                                  {search_algo::AUTO, "auto"}};
  os << "{n_queries=" << p.n_queries << ", dataset shape=" << p.n_rows << "x" << p.dim
     << ", k=" << p.k << ", num_partitions=" << p.num_partitions
     << ", split=" << (p.split == partition_split::EVEN ? "even" : "skewed") << ", "
     << algo_name[p.algo] << ", itopk_size=" << p.itopk_size << ", metric=" << metric_str(p.metric)
     << ", max_queries=" << p.max_queries << '}';
  return os;
}

// Split n_rows into num_partitions contiguous slices. Because the slices are contiguous and
// in order, the global (concatenated) row index of local ordinal `o` in partition `i` is
// simply partition_offset[i] + o. The tests rely on this to map per-partition results back to
// a single ground-truth space.
inline std::vector<int64_t> make_partition_sizes(int64_t n_rows,
                                                 int num_partitions,
                                                 partition_split split)
{
  std::vector<int64_t> sizes(num_partitions, 0);
  if (split == partition_split::SKEWED && num_partitions >= 2) {
    const int64_t big = n_rows / 2;
    sizes[0]          = big;
    const int64_t rem = n_rows - big;
    const int others  = num_partitions - 1;
    for (int i = 1; i < num_partitions; i++) {
      sizes[i] = rem / others + ((i - 1) < (rem % others) ? 1 : 0);
    }
  } else {
    const int64_t base = n_rows / num_partitions;
    const int64_t rem  = n_rows % num_partitions;
    for (int i = 0; i < num_partitions; i++) {
      sizes[i] = base + (i < rem ? 1 : 0);
    }
  }
  return sizes;
}

template <typename DistanceT, typename DataT, typename IdxT>
class AnnCagraMultiPartitionTest : public ::testing::TestWithParam<AnnCagraMpInputs> {
 public:
  AnnCagraMultiPartitionTest()
    : stream_(raft::resource::get_cuda_stream(handle_)),
      ps(::testing::TestWithParam<AnnCagraMpInputs>::GetParam())
  {
  }

 protected:
  // Build one CAGRA index per contiguous slice of `database`, and return pointers to them in
  // `out`. Skips (returns false) when a partition would be too small to build a graph of the
  // requested degree. Search and FilteredSearch, and the cases that only differ in search
  // parameters, share the same partition indices through partition_cache(); the multi-partition
  // search only reads them.
  bool buildPartitions(cagra::index_params const& index_params,
                       std::vector<int64_t> const& sizes,
                       std::vector<int64_t> const& offsets,
                       std::vector<const cagra::index<DataT, IdxT>*>& out)
  {
    for (int i = 0; i < ps.num_partitions; i++) {
      if (sizes[i] <= static_cast<int64_t>(index_params.graph_degree)) { return false; }
    }
    auto build_partitions = [&](DataT const* data) {
      cached_partitions parts;
      // An index only holds a view, so any padded copy must outlive it; parts.padded owns those
      // allocations for the lifetime of the cache entry.
      parts.padded.reserve(ps.num_partitions);
      parts.indices.reserve(ps.num_partitions);
      for (int i = 0; i < ps.num_partitions; i++) {
        auto slice_view = raft::make_device_matrix_view<const DataT, int64_t>(
          data + offsets[i] * ps.dim, sizes[i], ps.dim);
        parts.padded.emplace_back(handle_, slice_view);
        auto const& padded = parts.padded.back().view;
        parts.indices.push_back(cagra::build(handle_, index_params, padded));
        auto& part = parts.indices.back();
        part       = cagra::update_dataset(handle_, std::move(part), padded);
      }
      return parts;
    };
    auto const key =
      partition_key{ps.n_rows, ps.dim, ps.num_partitions, ps.split, ps.metric, ps.build_algo};
    auto const& parts = partition_cache().get_or_build(
      handle_, key, dataset_->database.data(), dataset_->database.size(), build_partitions, true);
    for (auto const& part : parts.indices) {
      out.push_back(&part);
    }
    return true;
  }

  cagra::index_params makeIndexParams()
  {
    cagra::index_params index_params;
    index_params.metric = ps.metric;
    // Use the same graph degrees as the existing single-index CAGRA tests so recall is comparable
    // and the pass thresholds can follow the established convention.
    index_params.graph_degree              = 64;
    index_params.intermediate_graph_degree = 128;
    switch (ps.build_algo) {
      case graph_build_algo::BRUTE_FORCE:
        index_params.graph_build_params = graph_build_params::brute_force_params{};
        break;
      case graph_build_algo::NN_DESCENT:
        index_params.graph_build_params = graph_build_params::nn_descent_params(
          index_params.intermediate_graph_degree, index_params.metric);
        break;
      case graph_build_algo::GPIPNN:
        index_params.graph_build_params = graph_build_params::gpipnn_params();
        break;
      case graph_build_algo::IVF_PQ:
      case graph_build_algo::ITERATIVE_CAGRA_SEARCH:
      case graph_build_algo::AUTO:
        // leave defaults (AUTO) for the build path
        break;
    }
    return index_params;
  }

  cagra::search_params makeSearchParams()
  {
    cagra::search_params search_params;
    search_params.algo        = ps.algo;
    search_params.itopk_size  = ps.itopk_size;
    search_params.max_queries = ps.max_queries;
    return search_params;
  }

  // Combinations CAGRA does not support for CosineExpanded (mirrors AnnCagraTest's skips). Guard
  // defensively so the sweep can later gain build algos / dims without generating invalid cases.
  // (Compression is intentionally absent here: multi-partition search only accepts strided,
  // non-compressed datasets.)
  bool cosineUnsupported() const
  {
    return ps.metric == cuvs::distance::DistanceType::CosineExpanded &&
           (ps.dim == 1 || ps.build_algo == graph_build_algo::ITERATIVE_CAGRA_SEARCH);
  }

  // Core correctness: searching N partitions must match a brute-force search over the union of
  // all partition rows, once per-partition (partition_id, ordinal) results are decoded back to
  // global indices. This simultaneously validates the cross-partition merge AND the
  // partition_id/ordinal decoding.
  void testSearch()
  {
    if (cosineUnsupported()) { GTEST_SKIP(); }
    if (ps.algo == search_algo::SINGLE_CTA && ps.k > ps.itopk_size) { GTEST_SKIP(); }

    const auto sizes = make_partition_sizes(ps.n_rows, ps.num_partitions, ps.split);
    std::vector<int64_t> offsets(ps.num_partitions, 0);
    std::exclusive_scan(sizes.begin(), sizes.end(), offsets.begin(), int64_t{0});

    auto index_params = makeIndexParams();
    std::vector<const cagra::index<DataT, IdxT>*> index_ptrs;
    if (!buildPartitions(index_params, sizes, offsets, index_ptrs)) { GTEST_SKIP(); }

    const size_t out_size = static_cast<size_t>(ps.n_queries) * ps.k;
    rmm::device_uvector<uint32_t> partition_ids_dev(out_size, stream_);
    rmm::device_uvector<IdxT> neighbors_dev(out_size, stream_);
    rmm::device_uvector<DistanceT> distances_dev(out_size, stream_);

    auto search_params = makeSearchParams();
    auto queries_view  = raft::make_device_matrix_view<const DataT, int64_t>(
      dataset_->search_queries.data(), ps.n_queries, ps.dim);
    auto part_ids_view = raft::make_device_matrix_view<uint32_t, int64_t>(
      partition_ids_dev.data(), ps.n_queries, ps.k);
    auto neighbors_view =
      raft::make_device_matrix_view<IdxT, int64_t>(neighbors_dev.data(), ps.n_queries, ps.k);
    auto dists_view =
      raft::make_device_matrix_view<DistanceT, int64_t>(distances_dev.data(), ps.n_queries, ps.k);

    cagra::search(
      handle_, search_params, index_ptrs, queries_view, part_ids_view, neighbors_view, dists_view);

    std::vector<uint32_t> partition_ids(out_size);
    std::vector<IdxT> neighbors(out_size);
    std::vector<DistanceT> distances_mp(out_size);
    raft::update_host(partition_ids.data(), partition_ids_dev.data(), out_size, stream_);
    raft::update_host(neighbors.data(), neighbors_dev.data(), out_size, stream_);
    raft::update_host(distances_mp.data(), distances_dev.data(), out_size, stream_);
    raft::resource::sync_stream(handle_);

    // Decode (partition_id, ordinal) -> global index in the concatenated database.
    std::vector<IdxT> indices_mp(out_size);
    for (size_t i = 0; i < out_size; i++) {
      ASSERT_LT(partition_ids[i], static_cast<uint32_t>(ps.num_partitions));
      ASSERT_LT(static_cast<int64_t>(neighbors[i]), sizes[partition_ids[i]]);
      indices_mp[i] = static_cast<IdxT>(offsets[partition_ids[i]]) + neighbors[i];
    }

    // Brute-force ground truth over the full (concatenated) database.
    std::vector<IdxT> indices_naive;
    std::vector<DistanceT> distances_naive;
    dataset_cache().template get_or_compute_naive<IdxT>(handle_,
                                                        dataset_->database.data(),
                                                        dataset_->search_queries.data(),
                                                        ps.n_rows,
                                                        ps.dim,
                                                        ps.n_queries,
                                                        ps.k,
                                                        ps.metric,
                                                        indices_naive,
                                                        distances_naive);

    EXPECT_TRUE(eval_neighbours(indices_naive,
                                indices_mp,
                                distances_naive,
                                distances_mp,
                                ps.n_queries,
                                ps.k,
                                0.003,
                                ps.min_recall));
  }

  // Filtered multi-partition search via a plain bitset_filter over the combined bitset. cuVS
  // recomputes each partition's bit offset (word-aligned) from the index sizes, so the bitset is
  // packed with word-aligned per-partition slices; clearing the bits for the first `filter_offset`
  // global rows mirrors the single-partition AnnCagraFilterTest.
  void testFilteredSearch()
  {
    if (cosineUnsupported()) { GTEST_SKIP(); }
    if (ps.algo == search_algo::SINGLE_CTA && ps.k > ps.itopk_size) { GTEST_SKIP(); }
    const int64_t filter_offset = ps.n_rows / 4;
    if (filter_offset <= 0 || ps.n_rows - filter_offset <= ps.k) { GTEST_SKIP(); }

    const auto sizes = make_partition_sizes(ps.n_rows, ps.num_partitions, ps.split);
    std::vector<int64_t> offsets(ps.num_partitions, 0);
    std::exclusive_scan(sizes.begin(), sizes.end(), offsets.begin(), int64_t{0});

    auto index_params = makeIndexParams();
    std::vector<const cagra::index<DataT, IdxT>*> index_ptrs;
    if (!buildPartitions(index_params, sizes, offsets, index_ptrs)) { GTEST_SKIP(); }

    // Each partition supplies its OWN bitset over its own rows (one bit per row). Clear the local
    // rows that map to removed global rows [0, filter_offset); unlisted bits stay set (kept). The
    // bitset objects are kept alive in part_bitsets; partition_bitsets holds views into them.
    std::vector<cuvs::core::bitset<uint32_t, int64_t>> part_bitsets;
    part_bitsets.reserve(ps.num_partitions);
    std::vector<cuvs::core::bitset_view<uint32_t, int64_t>> partition_bitsets;
    partition_bitsets.reserve(ps.num_partitions);
    std::vector<std::vector<int64_t>> removed_locals;
    removed_locals.reserve(ps.num_partitions);
    for (int p = 0; p < ps.num_partitions; p++) {
      std::vector<int64_t> removed_local;
      for (int64_t g = offsets[p]; g < offsets[p] + sizes[p] && g < filter_offset; g++) {
        removed_local.push_back(g - offsets[p]);
      }
      if (removed_local.empty()) {
        // No rows removed in this partition: pass an empty view (no filter, accept all).
        partition_bitsets.emplace_back(static_cast<uint32_t*>(nullptr), static_cast<int64_t>(0));
        continue;
      }
      removed_locals.push_back(std::move(removed_local));
      auto const& local = removed_locals.back();
      auto removed_p =
        raft::make_device_vector<int64_t, int64_t>(handle_, static_cast<int64_t>(local.size()));
      raft::update_device(removed_p.data_handle(), local.data(), local.size(), stream_);
      part_bitsets.emplace_back(handle_, removed_p.view(), sizes[p]);
      partition_bitsets.push_back(part_bitsets.back().view());
    }

    const size_t out_size = static_cast<size_t>(ps.n_queries) * ps.k;
    rmm::device_uvector<uint32_t> partition_ids_dev(out_size, stream_);
    rmm::device_uvector<IdxT> neighbors_dev(out_size, stream_);
    rmm::device_uvector<DistanceT> distances_dev(out_size, stream_);

    auto search_params = makeSearchParams();
    auto queries_view  = raft::make_device_matrix_view<const DataT, int64_t>(
      dataset_->search_queries.data(), ps.n_queries, ps.dim);
    auto part_ids_view = raft::make_device_matrix_view<uint32_t, int64_t>(
      partition_ids_dev.data(), ps.n_queries, ps.k);
    auto neighbors_view =
      raft::make_device_matrix_view<IdxT, int64_t>(neighbors_dev.data(), ps.n_queries, ps.k);
    auto dists_view =
      raft::make_device_matrix_view<DistanceT, int64_t>(distances_dev.data(), ps.n_queries, ps.k);

    cagra::search(handle_,
                  search_params,
                  index_ptrs,
                  queries_view,
                  part_ids_view,
                  neighbors_view,
                  dists_view,
                  partition_bitsets);

    std::vector<uint32_t> partition_ids(out_size);
    std::vector<IdxT> neighbors(out_size);
    std::vector<DistanceT> distances_mp(out_size);
    raft::update_host(partition_ids.data(), partition_ids_dev.data(), out_size, stream_);
    raft::update_host(neighbors.data(), neighbors_dev.data(), out_size, stream_);
    raft::update_host(distances_mp.data(), distances_dev.data(), out_size, stream_);
    raft::resource::sync_stream(handle_);

    std::vector<IdxT> indices_mp(out_size);
    bool any_filtered = false;
    for (size_t i = 0; i < out_size; i++) {
      const IdxT global = static_cast<IdxT>(offsets[partition_ids[i]]) + neighbors[i];
      indices_mp[i]     = global;
      // No filtered-out (global < filter_offset) row may appear in the results.
      any_filtered = any_filtered || (static_cast<int64_t>(global) < filter_offset);
    }
    EXPECT_FALSE(any_filtered);

    // Ground truth: brute force over the surviving rows [filter_offset, n_rows), then shift the
    // naive indices back into the global space.
    std::vector<IdxT> indices_naive;
    std::vector<DistanceT> distances_naive;
    dataset_cache().template get_or_compute_naive<IdxT>(handle_,
                                                        dataset_->database.data(),
                                                        dataset_->search_queries.data(),
                                                        ps.n_rows,
                                                        ps.dim,
                                                        ps.n_queries,
                                                        ps.k,
                                                        ps.metric,
                                                        indices_naive,
                                                        distances_naive,
                                                        filter_offset,
                                                        true);

    EXPECT_TRUE(eval_neighbours(indices_naive,
                                indices_mp,
                                distances_naive,
                                distances_mp,
                                ps.n_queries,
                                ps.k,
                                0.003,
                                ps.min_recall,
                                false));
  }

  void SetUp() override
  {
    if (ps.metric == cuvs::distance::DistanceType::BitwiseJaccard &&
        !std::is_same_v<DataT, uint8_t>) {
      GTEST_SKIP();
    }
    if (!is_rounding_error_free_supported<DataT>(ps.dim)) { GTEST_SKIP(); }
    dataset_ = &dataset_cache().get_or_init_dataset(ps.n_rows, ps.dim, ps.n_queries, ps.metric);
  }

  void TearDown() override { raft::resource::sync_stream(handle_); }

 public:
  static void TearDownTestSuite()
  {
    partition_cache().clear();
    dataset_cache().clear();
  }

 private:
  /** The indices of one partition set and the padded storage they view. */
  struct cached_partitions {
    std::vector<cuvs::neighbors::test::padded_device_matrix_for_cagra<DataT>> padded;
    std::vector<cagra::index<DataT, IdxT>> indices;
  };
  /** Everything (besides the dataset) the partition indices depend on. */
  using partition_key     = std::tuple<int,                           // n_rows
                                       int,                           // dim
                                       int,                           // num_partitions
                                       partition_split,               // split
                                       cuvs::distance::DistanceType,  // metric
                                       graph_build_algo>;             // build_algo
  using partition_cache_t = test_index_cache<partition_key, DataT, cached_partitions>;
  using dataset_cache_t   = test_dataset_and_naive_cache<DistanceT, DataT, IdxT>;
  static auto partition_cache() -> partition_cache_t&
  {
    static partition_cache_t cache;
    return cache;
  }
  static auto dataset_cache() -> dataset_cache_t&
  {
    static dataset_cache_t cache;
    return cache;
  }

  raft::resources handle_;
  cuda::stream_ref stream_;
  AnnCagraMpInputs ps;
  typename dataset_cache_t::dataset_entry const* dataset_{nullptr};
};

inline std::vector<AnnCagraMpInputs> generate_mp_inputs()
{
  std::vector<AnnCagraMpInputs> inputs;

  // Core sweep: partition count x split x algo x metric, on a mid-size dataset.
  // SINGLE_CTA covers topk <= 512; MULTI_CTA covers topk > 512. AUTO only routes to one of those
  // two, so it is not swept here; the k-spanning block exercises AUTO->MULTI_CTA and the
  // dimensionality block exercises AUTO->SINGLE_CTA.
  // Only the endpoints of the partition-count range are swept here: 1 (degenerate, no
  // cross-partition merge) and 8 (max merge stress). The intermediate 2/4 are omitted to cut
  // runtime; 4 is still exercised by the k-spanning and dimensionality blocks below, so the
  // suite covers {1, 4, 8}.
  for (int num_partitions : {1, 8}) {
    for (auto split : {partition_split::EVEN, partition_split::SKEWED}) {
      if (num_partitions == 1 && split == partition_split::SKEWED) { continue; }
      for (auto algo : {search_algo::SINGLE_CTA, search_algo::MULTI_CTA}) {
        for (auto metric : {cuvs::distance::DistanceType::L2Expanded,
                            cuvs::distance::DistanceType::InnerProduct,
                            cuvs::distance::DistanceType::CosineExpanded,
                            cuvs::distance::DistanceType::BitwiseJaccard}) {
          // With a single 10000-row partition, itopk_size=64 leaves the recall of the
          // fp16/int8/uint8 datasets at ~0.98, with a tail below 0.97 since the NN-descent
          // graph differs from build to build. 128 puts every case near 1.0 (minimum ~0.994
          // over thousands of builds), so the single-index 0.985 convention applies.
          const auto itopk_size =
            metric == cuvs::distance::DistanceType::BitwiseJaccard ? 256 : 128;
          inputs.push_back(AnnCagraMpInputs{/*n_queries*/ 100,
                                            /*n_rows*/ 10000,
                                            /*dim*/ 64,
                                            /*k*/ 10,
                                            num_partitions,
                                            split,
                                            graph_build_algo::NN_DESCENT,
                                            algo,
                                            /*itopk_size*/ itopk_size,
                                            metric,
                                            /*min_recall*/ 0.985});
        }
      }
    }
  }

  // k spanning partitions: k larger than the per-partition itopk capacity forces results to be
  // drawn across partitions (and exercises MULTI_CTA's topk > 512 path).
  for (auto algo : {search_algo::MULTI_CTA, search_algo::AUTO}) {
    inputs.push_back(AnnCagraMpInputs{/*n_queries*/ 100,
                                      /*n_rows*/ 10000,
                                      /*dim*/ 128,
                                      /*k*/ 1000,
                                      /*num_partitions*/ 4,
                                      partition_split::EVEN,
                                      graph_build_algo::NN_DESCENT,
                                      algo,
                                      /*itopk_size*/ 1024,
                                      cuvs::distance::DistanceType::L2Expanded,
                                      /*min_recall*/ 0.985});
  }

  // Dimensionality sweep on a 4-partition layout. Range endpoints only (8 and 1024); the
  // intermediate 17/256 are omitted to cut runtime.
  for (int dim : {8, 1024}) {
    inputs.push_back(AnnCagraMpInputs{/*n_queries*/ 100,
                                      /*n_rows*/ 8000,
                                      dim,
                                      /*k*/ 10,
                                      /*num_partitions*/ 4,
                                      partition_split::EVEN,
                                      graph_build_algo::NN_DESCENT,
                                      search_algo::AUTO,
                                      /*itopk_size*/ 64,
                                      cuvs::distance::DistanceType::L2Expanded,
                                      /*min_recall*/ 0.985});
  }

  // Force the per-launch query chunk loop: max_queries < n_queries splits the query set across
  // multiple launches, exercising per-chunk output slicing, the per-chunk filter offset, and the
  // partial final chunk (n_queries=100, max_queries=32 -> chunks 32, 32, 32, 4). Covered for both
  // algos, and (via the shared inputs) by testSearch and testFilteredSearch.
  for (auto algo : {search_algo::SINGLE_CTA, search_algo::MULTI_CTA}) {
    inputs.push_back(AnnCagraMpInputs{/*n_queries*/ 100,
                                      /*n_rows*/ 10000,
                                      /*dim*/ 64,
                                      /*k*/ 10,
                                      /*num_partitions*/ 4,
                                      partition_split::EVEN,
                                      graph_build_algo::NN_DESCENT,
                                      algo,
                                      /*itopk_size*/ 64,
                                      cuvs::distance::DistanceType::L2Expanded,
                                      /*min_recall*/ 0.97,
                                      /*max_queries*/ 32});
  }

  return inputs;
}

const std::vector<AnnCagraMpInputs> inputs_mp = generate_mp_inputs();

}  // namespace cuvs::neighbors::cagra
