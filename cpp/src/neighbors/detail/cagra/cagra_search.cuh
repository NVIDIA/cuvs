/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "factory.cuh"
#include "sample_filter_utils.cuh"
#include "search_multi_cta.cuh"
#include "search_plan.cuh"
#include "search_single_cta.cuh"

#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include "../../../core/detail/shared_primitives.hpp"
#include <cuvs/core/bitset.hpp>
#include <cuvs/distance/distance.hpp>

#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/selection/select_k.hpp>

#include "../ann_mapping.cuh"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <vector>

// All includes are done before opening namespace to avoid nested namespace issues
namespace cuvs::neighbors::cagra::detail {

CUVS_EXPORT void scale_float_vector(raft::resources const& res,
                                    float* data,
                                    int64_t n,
                                    float scale);

CUVS_EXPORT void cosine_postprocess_distances(raft::resources const& res,
                                              float* distances,
                                              const float* query_norms,
                                              int64_t n_queries,
                                              int64_t k);

CUVS_EXPORT void postprocess_distances_float(raft::resources const& res,
                                             float* out,
                                             const float* in,
                                             cuvs::distance::DistanceType metric,
                                             uint32_t n_queries,
                                             uint32_t topk,
                                             float scaling_factor,
                                             bool account_for_max_close);

CUVS_EXPORT void transpose_partition_distances(raft::resources const& res,
                                               const float* src,
                                               float* dst,
                                               int64_t chunk_queries,
                                               int64_t num_partitions,
                                               int64_t per_partition_topk,
                                               int64_t partition_stride);

CUVS_EXPORT void decode_partition_results(raft::resources const& res,
                                          const uint32_t* intermediate_neighbors,
                                          const uint32_t* positions,
                                          uint32_t* partition_ids,
                                          uint32_t* neighbors,
                                          int64_t chunk_queries,
                                          int64_t partition_stride,
                                          uint32_t per_partition_topk,
                                          int64_t topk);

CUVS_EXPORT void decode_partition_results(raft::resources const& res,
                                          const uint32_t* intermediate_neighbors,
                                          const uint32_t* positions,
                                          uint32_t* partition_ids,
                                          int64_t* neighbors,
                                          int64_t chunk_queries,
                                          int64_t partition_stride,
                                          uint32_t per_partition_topk,
                                          int64_t topk);

template <typename T>
void compute_scaled_row_l2_norms(
  raft::resources const& res, const T* data, float* norms, int64_t n_rows, int64_t n_cols)
{
  constexpr float kScale = cuvs::spatial::knn::detail::utils::config<T>::kDivisor /
                           cuvs::spatial::knn::detail::utils::config<float>::kDivisor;
  if constexpr (cuvs::core::detail::is_precompiled_row_l2_norm_v<T, float>) {
    cuvs::core::detail::row_l2_norm(res, data, norms, n_rows, n_cols, true);
    if constexpr (kScale != 1.0f) { scale_float_vector(res, norms, n_rows, 1.0f / kScale); }
  } else {
    RAFT_FAIL("Unsupported data type for compute_scaled_row_l2_norms in host-only TU");
  }
}

template <typename DataT, typename IndexT, typename DistanceT, typename SourceIdxT = IndexT>
void search_main_core(
  raft::resources const& res,
  search_params params,
  const dataset_descriptor_host<DataT, IndexT, DistanceT>& dataset_desc,
  raft::device_matrix_view<const IndexT, int64_t, raft::row_major> graph,
  std::optional<raft::device_vector_view<const SourceIdxT, int64_t>> source_indices,
  raft::device_matrix_view<const DataT, int64_t, raft::row_major> queries,
  output_indices_ptr_t neighbors_ptr,
  raft::device_matrix_view<DistanceT, int64_t, raft::row_major> distances,
  uint32_t query_logical_dim,
  cagra_filter_ref sample_filter = cagra_filter_ref{})
{
  static_assert(std::is_same_v<IndexT, uint32_t>,
                "Only uint32_t is supported as the graph element type (internal index type)");
  RAFT_LOG_DEBUG("# dataset size = %lu, dim = %lu\n",
                 static_cast<size_t>(graph.extent(0)),
                 static_cast<size_t>(query_logical_dim));
  RAFT_LOG_DEBUG("# query size = %lu, dim = %lu, row_width = %lu\n",
                 static_cast<size_t>(queries.extent(0)),
                 static_cast<size_t>(query_logical_dim),
                 static_cast<size_t>(queries.extent(1)));
  const uint32_t topk = static_cast<uint32_t>(distances.extent(1));

  cudaDeviceProp deviceProp = raft::resource::get_device_properties(res);
  if (params.max_queries == 0) {
    params.max_queries = std::min<size_t>(queries.extent(0), deviceProp.maxGridSize[1]);
  }

  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "cagra::search(max_queries = %u, k = %u, dim = %u)",
    params.max_queries,
    topk,
    query_logical_dim);

  std::unique_ptr<search_plan_impl<DataT, IndexT, DistanceT, SourceIdxT>> plan =
    factory<DataT, IndexT, DistanceT, SourceIdxT>::create(
      res,
      params,
      dataset_desc,
      query_logical_dim,
      graph.extent(0),
      graph.extent(1),
      topk,
      neighbors_ptr.is_i64(),
      sample_filter.kind != cagra_filter_kind::NONE);

  plan->check(topk);

  RAFT_LOG_DEBUG("Cagra search");
  const uint32_t max_queries     = plan->max_queries;
  const uint32_t query_row_width = static_cast<uint32_t>(queries.extent(1));
  const bool pack_queries        = query_row_width != query_logical_dim;
  const DataT* queries_ptr =
    cuvs::neighbors::detail::expect_device_accessible_data_handle<const DataT>(
      queries, "CAGRA search: queries must be device-accessible.");
  lightweight_uvector<DataT> packed_queries(res);
  if (pack_queries) {
    packed_queries.resize(
      std::min<size_t>(max_queries, queries.extent(0)) * static_cast<size_t>(query_logical_dim),
      raft::resource::get_cuda_stream(res));
  }

  for (unsigned qid = 0; qid < queries.extent(0); qid += max_queries) {
    const uint32_t n_queries = std::min<std::size_t>(max_queries, queries.extent(0) - qid);
    auto _topk_indices_ptr   = neighbors_ptr.offset(static_cast<size_t>(topk) * qid);
    auto _topk_distances_ptr = distances.data_handle() + (static_cast<size_t>(topk) * qid);
    const DataT* _query_ptr  = queries_ptr + (static_cast<size_t>(query_row_width) * qid);
    if (pack_queries) {
      raft::copy_matrix(packed_queries.data(),
                        query_logical_dim,
                        _query_ptr,
                        query_row_width,
                        query_logical_dim,
                        n_queries,
                        raft::resource::get_cuda_stream(res));
      // The persistent kernel takes jobs from the host without waiting on the `res` stream.
      if (plan->persistent) { raft::resource::sync_stream(res); }
      _query_ptr = packed_queries.data();
    }
    const auto* _seed_ptr =
      plan->num_seeds > 0
        ? reinterpret_cast<const IndexT*>(plan->dev_seed.data()) + (plan->num_seeds * qid)
        : nullptr;
    uint32_t* _num_executed_iterations = nullptr;

    (*plan)(res,
            graph,
            source_indices,
            _topk_indices_ptr,
            _topk_distances_ptr,
            _query_ptr,
            n_queries,
            _seed_ptr,
            _num_executed_iterations,
            topk,
            sample_filter.with_offset(qid));
  }
}

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [build](#build) documentation for a usage example.
 *
 * @tparam T data element type
 * @tparam IdxT type of the indices in the CAGRA graph
 * @tparam OutputIdxT type of the returned indices
 *
 * @param[in] handle
 * @param[in] params configure the search
 * @param[in] idx ivf-pq constructed index
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index->dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 */
template <typename T,
          typename IdxT,
          typename DistanceT,
          cuvs::neighbors::ann_dataset_view DatasetViewT>
dataset_descriptor_host<T, uint32_t, DistanceT> make_search_dataset_descriptor(
  raft::resources const& res, search_params& params, const index<T, IdxT, DatasetViewT>& index)
{
  using graph_idx_type = uint32_t;

  auto init_strided_like = [&](auto const& row_dataset) {
    if (params.smem_dtype != cuvs::neighbors::cagra::internal_dtype::F16) {
      RAFT_LOG_WARN("In this search mode, smem_dtype supports only F16. Set it to F16.");
      params.smem_dtype = cuvs::neighbors::cagra::internal_dtype::F16;
    }
    RAFT_EXPECTS(index.metric() != cuvs::distance::DistanceType::CosineExpanded ||
                   index.dataset_norms().has_value(),
                 "Dataset norms must be provided for CosineExpanded metric");
    const float* dataset_norms_ptr = nullptr;
    if (index.metric() == cuvs::distance::DistanceType::CosineExpanded) {
      dataset_norms_ptr = index.dataset_norms().value().data_handle();
    }
    return dataset_descriptor_init_with_cache<T, graph_idx_type, DistanceT>(
      res, params, row_dataset, index.metric(), dataset_norms_ptr);
  };

  if constexpr (cuvs::neighbors::is_empty_dataset_view_v<DatasetViewT>) {
    RAFT_FAIL(
      "Attempted to search without a dataset. Please call "
      "cagra::update_dataset(res, std::move(index), dataset) first.");
  } else if constexpr (cuvs::neighbors::is_device_vpq_f16_dataset_view_v<DatasetViewT>) {
    auto const& vv = index.dataset();
    if (params.smem_dtype == cuvs::neighbors::cagra::internal_dtype::E5M2 &&
        raft::getComputeCapability().first < 9) {
      RAFT_LOG_WARN(
        "CAGRA VPQ E5M2 smem_dtype requires native FP8 support on SM90+. Falling back to F16.");
      params.smem_dtype = cuvs::neighbors::cagra::internal_dtype::F16;
    }
    return dataset_descriptor_init_with_cache<T, graph_idx_type, DistanceT>(
      res, params, vv, index.metric(), nullptr);
  } else if constexpr (cuvs::neighbors::is_device_standard_dataset_view_v<DatasetViewT>) {
    auto const raw    = index.dataset().data_const_view();
    auto const stride = raw.stride(0);
    RAFT_EXPECTS(
      cuvs::neighbors::cagra_required_row_width<T>(stride) == stride,
      "CAGRA search requires each dataset row to have the CAGRA-aligned stride. Create a padded "
      "dataset with make_device_padded_dataset() and attach it with cagra::update_dataset().");
    using padded_view_t    = cuvs::neighbors::device_padded_dataset_view<T, int64_t>;
    using padded_mdspan_t  = typename padded_view_t::const_data_view_type;
    using padded_mapping_t = typename padded_mdspan_t::mapping_type;
    return init_strided_like(
      padded_view_t{padded_mdspan_t{raw.data_handle(), padded_mapping_t{raw.extents(), stride}}});
  } else if constexpr (cuvs::neighbors::is_device_padded_dataset_view_v<DatasetViewT>) {
    return init_strided_like(index.dataset());
  } else if constexpr (cuvs::neighbors::is_host_dataset_view_v<DatasetViewT>) {
    static_assert(sizeof(DatasetViewT) == 0,
                  "search requires a device-resident dataset. "
                  "Call cagra::update_dataset(res, std::move(index), padded_view) "
                  "to convert/attach into a search-ready device padded index before searching.");
  } else {
    static_assert(sizeof(DatasetViewT) == 0, "search: unsupported dataset view type");
  }
}

template <typename T, typename IdxT = uint32_t, typename DistanceT = float>
void search_main_with_desc(
  raft::resources const& res,
  search_params params,
  const dataset_descriptor_host<T, uint32_t, DistanceT>& desc,
  raft::device_matrix_view<const uint32_t, int64_t, raft::row_major> graph,
  std::optional<raft::device_vector_view<const IdxT, int64_t>> source_indices,
  uint32_t query_logical_dim,
  cuvs::distance::DistanceType metric,
  raft::device_matrix_view<const T, int64_t, raft::row_major> queries,
  output_indices_ptr_t neighbors_ptr,
  raft::device_matrix_view<DistanceT, int64_t, raft::row_major> distances,
  cagra_filter_ref sample_filter = cagra_filter_ref{})
{
  search_main_core<T, uint32_t, DistanceT, IdxT>(res,
                                                 params,
                                                 desc,
                                                 graph,
                                                 source_indices,
                                                 queries,
                                                 neighbors_ptr,
                                                 distances,
                                                 query_logical_dim,
                                                 sample_filter);

  static_assert(std::is_same_v<DistanceT, float>,
                "only float distances are supported at the moment");
  float* dist_out          = distances.data_handle();
  const DistanceT* dist_in = distances.data_handle();
  constexpr float kScale   = cuvs::spatial::knn::detail::utils::config<T>::kDivisor /
                           cuvs::spatial::knn::detail::utils::config<DistanceT>::kDivisor;

  if (metric == cuvs::distance::DistanceType::CosineExpanded) {
    auto query_norms = raft::make_device_vector<DistanceT, int64_t>(res, queries.extent(0));
    compute_scaled_row_l2_norms(
      res, queries.data_handle(), query_norms.data_handle(), queries.extent(0), queries.extent(1));
    cosine_postprocess_distances(res,
                                 distances.data_handle(),
                                 query_norms.data_handle(),
                                 distances.extent(0),
                                 distances.extent(1));
  } else {
    postprocess_distances_float(
      res, dist_out, dist_in, metric, distances.extent(0), distances.extent(1), kScale, true);
  }
}

template <typename T,
          typename OutputIdxT,
          typename CagraSampleFilterT,
          typename IdxT      = uint32_t,
          typename DistanceT = float,
          cuvs::neighbors::ann_dataset_view DatasetViewT>
void search_main(raft::resources const& res,
                 search_params params,
                 const index<T, IdxT, DatasetViewT>& index,
                 raft::device_matrix_view<const T, int64_t, raft::row_major> queries,
                 raft::device_matrix_view<OutputIdxT, int64_t, raft::row_major> neighbors,
                 raft::device_matrix_view<DistanceT, int64_t, raft::row_major> distances,
                 CagraSampleFilterT sample_filter = CagraSampleFilterT())
{
  RAFT_EXPECTS(!index.dataset_fd().has_value(),
               "Cannot search a CAGRA index that is stored on disk. "
               "Use cuvs::neighbors::hnsw::from_cagra() to convert the index and "
               "cuvs::neighbors::hnsw::deserialize() to load it into memory before searching.");

  RAFT_EXPECTS(
    index.metric() != cuvs::distance::DistanceType::BitwiseJaccard || (std::is_same_v<T, uint8_t>),
    "BitwiseJaccard distance requires uint8_t data and queries.");

  const uint32_t query_logical_dim = index.dim();
  const uint32_t query_row_width   = static_cast<uint32_t>(queries.extent(1));
  const uint32_t required_stride = cuvs::neighbors::cagra_required_row_width<T>(query_logical_dim);
  RAFT_EXPECTS(query_row_width == query_logical_dim || query_row_width == required_stride,
               "CAGRA search queries must have %u logical dimensions or CAGRA-padded row width %u "
               "(got %u).",
               query_logical_dim,
               required_stride,
               query_row_width);

  auto desc = make_search_dataset_descriptor<T, IdxT, DistanceT>(res, params, index);
  search_main_with_desc<T, IdxT, DistanceT>(res,
                                            params,
                                            desc,
                                            index.graph(),
                                            index.source_indices(),
                                            query_logical_dim,
                                            index.metric(),
                                            queries,
                                            output_indices_ptr_t::from(neighbors.data_handle()),
                                            distances,
                                            cagra_filter_ref::from(sample_filter));
}
/** @} */  // end group cagra

/**
 * @brief Search all partitions concurrently and return the global top-k per query.
 *
 * For each query row in @p queries, the kernel searches all partitions in parallel
 * (blockIdx.z = partition_id, blockIdx.y = query_id) into an internal intermediate buffer.
 * Per-partition distance post-processing is applied, then a batched select_k merges across
 * partitions and a small decode pass writes the final outputs.
 *
 * @param indices         CAGRA index objects, one per partition (padded device datasets only)
 * @param queries         queries matrix [n_queries, dim]; searched against every partition
 * @param partition_ids   output: which partition each neighbor came from, shape [n_queries, k]
 * @param neighbors       output: ordinal in partition[i]'s dataset, shape [n_queries, k]
 * @param distances       output: post-processed distance, shape [n_queries, k]
 */
template <typename T, typename IdxT = uint32_t, typename DistanceT = float>
void search_multi_partition(
  raft::resources const& res,
  search_params params,
  const std::vector<const index<T, IdxT>*>& indices,
  raft::device_matrix_view<const T, int64_t, raft::row_major> queries,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> partition_ids,
  output_indices_ptr_t neighbors_ptr,
  raft::device_matrix_view<DistanceT, int64_t, raft::row_major> distances,
  const std::vector<cuvs::core::bitset_view<std::uint32_t, int64_t>>& partition_bitsets,
  const cuvs::core::bitset_view<std::uint32_t, int64_t>* rep_bitset)
{
  static_assert(std::is_same_v<IdxT, uint32_t>, "Only uint32_t graph index type is supported");
  static_assert(std::is_same_v<DistanceT, float>, "Only float distances are supported");

  // The index type in this signature pins the dataset view to the default, so every partition is
  // statically known to hold a padded (non-compressed) device dataset.
  using partition_dataset_view_t = std::remove_cvref_t<decltype(indices[0]->dataset())>;
  static_assert(cuvs::neighbors::is_device_padded_dataset_view_v<partition_dataset_view_t>,
                "Multi-partition search requires padded device datasets");

  const uint32_t num_partitions = static_cast<uint32_t>(indices.size());

  const uint32_t n_queries = static_cast<uint32_t>(queries.extent(0));
  const int64_t dim        = queries.extent(1);
  const uint32_t topk      = static_cast<uint32_t>(distances.extent(1));

  // All partitions must share one metric and one graph degree. The shared plan descriptor (and its
  // shared-memory / layout sizing) and the cross-partition select_k direction are all derived from
  // indices[0], so a differing metric would be merged in the wrong order and a differing graph
  // degree would be sized incorrectly. Dataset sizes may still differ (e.g. skewed splits).
  const cuvs::distance::DistanceType metric = indices[0]->metric();
  const int64_t graph_degree                = indices[0]->graph().extent(1);
  RAFT_EXPECTS(
    metric != cuvs::distance::DistanceType::BitwiseJaccard || (std::is_same_v<T, uint8_t>),
    "BitwiseJaccard distance requires uint8_t data and queries.");

  int64_t max_dataset_size = 0;
  for (uint32_t i = 0; i < num_partitions; i++) {
    RAFT_EXPECTS(!indices[i]->dataset_fd().has_value(),
                 "Disk-based datasets are not supported for multi-partition search");
    RAFT_EXPECTS(indices[i]->metric() == metric,
                 "All partitions must use the same distance metric for multi-partition search");
    RAFT_EXPECTS(indices[i]->graph().extent(1) == graph_degree,
                 "All partitions must use the same graph degree for multi-partition search");
    max_dataset_size = std::max(max_dataset_size, indices[i]->dataset().n_rows());
  }

  // Query norms are needed only for CosineExpanded (uniform across partitions, checked above).
  const bool needs_query_norms = metric == cuvs::distance::DistanceType::CosineExpanded;

  if (params.max_queries == 0) {
    cudaDeviceProp deviceProp = raft::resource::get_device_properties(res);
    params.max_queries =
      std::min<size_t>(static_cast<size_t>(n_queries), deviceProp.maxGridSize[1]);
  }

  // Persistent kernels are not used in multi-partition search regardless of which algo runs.
  params.persistent = false;

  // MULTI_KERNEL is a reference implementation and is substantially slower than SINGLE_CTA /
  // MULTI_CTA in practice; multi-partition deliberately does not route to it.
  if (params.algo == search_algo::MULTI_KERNEL) {
    RAFT_FAIL("MULTI_KERNEL is not supported for multi-partition search");
  }

  // AUTO resolution. Mirrors single-partition's heuristic in search_plan_impl_base, with the
  // occupancy gate scaled by num_partitions (multi-partition grids already have a partition
  // axis, so each query produces num_partitions CTAs on SINGLE_CTA). SINGLE_CTA's
  // itopk_size <= 512 hard cap is enforced in its plan constructor (search_single_cta.cuh);
  // above that, AUTO must route to MULTI_CTA. Below the cap, SINGLE_CTA wins only if there
  // are enough (query, partition) CTAs to fill the GPU; otherwise MULTI_CTA's
  // ceildiv(itopk_size, 32) CTAs per query recover occupancy.
  if (params.algo == search_algo::AUTO) {
    const size_t num_sm = raft::getMultiProcessorCount();
    if (params.itopk_size <= 512 &&
        static_cast<size_t>(params.max_queries) * num_partitions >= num_sm * 2lu) {
      params.algo = search_algo::SINGLE_CTA;
    } else {
      params.algo = search_algo::MULTI_CTA;
    }
  }

  // Build a single plan_desc for the (uniform) graph_degree. The smem layout in the descriptor is
  // type-dependent only, so any partition's descriptor (we pick indices[0]) is representative for
  // the plan's smem/sizing calculations.
  using graph_idx_type = uint32_t;

  RAFT_EXPECTS(metric != cuvs::distance::DistanceType::CosineExpanded ||
                 indices[0]->dataset_norms().has_value(),
               "Dataset norms must be provided for CosineExpanded metric");
  const float* dataset_norms_ptr0 = nullptr;
  if (metric == cuvs::distance::DistanceType::CosineExpanded) {
    dataset_norms_ptr0 = indices[0]->dataset_norms().value().data_handle();
  }
  auto plan_desc = dataset_descriptor_init_with_cache<T, graph_idx_type, DistanceT>(
    res, params, indices[0]->dataset(), metric, dataset_norms_ptr0);

  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();

  // Cap the per-launch query count. num_queries maps to grid.y in the multi-partition kernels,
  // which is bounded by maxGridSize[1]; chunking also bounds the intermediate workspaces, which
  // scale with (queries * num_partitions * per_partition_topk). Mirrors the single-partition path.
  const uint32_t max_queries = params.max_queries;

  // Each partition supplies its own filter bitset via partition_bitsets[i] (an empty view means no
  // filter for that partition); the descriptor fill below points each partition at its own buffer.
  RAFT_EXPECTS(partition_bitsets.empty() || partition_bitsets.size() == num_partitions,
               "partition_bitsets must be empty (unfiltered) or have one entry per partition");

  constexpr float kScale = cuvs::spatial::knn::detail::utils::config<T>::kDivisor /
                           cuvs::spatial::knn::detail::utils::config<DistanceT>::kDivisor;

  // Number of candidates each partition contributes to the cross-partition merge below.
  // SINGLE_CTA's kernel produces exactly `topk` per partition; MULTI_CTA's kernel emits
  // `num_cta_per_query * itopk_size` per partition (no per-partition merge — rely on the
  // cross-partition select_k below to pick the final global top-k). Set once the plan is built.
  uint32_t per_partition_topk = 0;

  // Scratch buffers share one workspace-resource allocation, sized to one max_queries-sized
  // chunk once per_partition_topk is known. The intermediate buffers are laid out
  // [num_partitions, chunk_queries, per_partition_topk]; transposed_distances and positions_buf
  // hold one chunk's merge scratch.
  lightweight_uvector<std::byte> workspace(res);
  graph_idx_type* intermediate_neighbors = nullptr;
  DistanceT* intermediate_distances      = nullptr;
  DistanceT* transposed_distances        = nullptr;
  uint32_t* positions_buf                = nullptr;
  DistanceT* query_norms                 = nullptr;

  auto allocate_workspace = [&](size_t chunk_capacity) {
    constexpr size_t workspace_alignment = 256;
    size_t workspace_bytes               = 0;
    auto reserve                         = [&](size_t count, size_t element_size) {
      workspace_bytes =
        (workspace_bytes + workspace_alignment - 1) / workspace_alignment * workspace_alignment;
      const size_t offset = workspace_bytes;
      workspace_bytes += count * element_size;
      return offset;
    };

    const size_t intermediate_neighbors_offset = reserve(chunk_capacity, sizeof(graph_idx_type));
    const size_t intermediate_distances_offset = reserve(chunk_capacity, sizeof(DistanceT));
    const size_t transposed_distances_offset   = reserve(chunk_capacity, sizeof(DistanceT));
    const size_t positions_buf_offset =
      reserve(static_cast<size_t>(max_queries) * topk, sizeof(uint32_t));
    const size_t query_norms_offset = reserve(max_queries, sizeof(DistanceT));

    workspace.resize(workspace_bytes, stream);
    intermediate_neighbors =
      reinterpret_cast<graph_idx_type*>(workspace.data() + intermediate_neighbors_offset);
    intermediate_distances =
      reinterpret_cast<DistanceT*>(workspace.data() + intermediate_distances_offset);
    transposed_distances =
      reinterpret_cast<DistanceT*>(workspace.data() + transposed_distances_offset);
    positions_buf = reinterpret_cast<uint32_t*>(workspace.data() + positions_buf_offset);
    query_norms   = reinterpret_cast<DistanceT*>(workspace.data() + query_norms_offset);
  };

  // Merge stage shared by both algos, run once per query chunk [qid, qid + chunk_queries):
  // post-process each partition's per-chunk distance slice, transpose into
  // [chunk_queries, num_partitions * per_partition_topk], run a batched select_k for the global
  // top-k per query, and decode positions into partition_ids / neighbors. Writes the chunk's slice
  // of the caller outputs; the intermediate/scratch buffers are chunk-local (start at offset 0).
  auto merge_chunk = [&](uint32_t qid, uint32_t chunk_queries) {
    const size_t chunk_partition_stride = static_cast<size_t>(chunk_queries) * per_partition_topk;

    // Query norms, needed only by CosineExpanded. Each chunk covers a disjoint set of queries, so
    // its norms are computed over just this chunk's rows (each query's norm computed once overall).
    if (needs_query_norms) {
      compute_scaled_row_l2_norms(res,
                                  queries.data_handle() + static_cast<size_t>(qid) * dim,
                                  query_norms,
                                  chunk_queries,
                                  dim);
    }

    // Per-partition distance post-processing (scale + metric transform). Each partition's slice in
    // intermediate_distances has shape [chunk_queries, per_partition_topk], contiguous row-major.
    for (uint32_t i = 0; i < num_partitions; i++) {
      DistanceT* slice_ptr =
        intermediate_distances + static_cast<size_t>(i) * chunk_partition_stride;
      if (indices[i]->metric() == cuvs::distance::DistanceType::CosineExpanded) {
        cosine_postprocess_distances(
          res, slice_ptr, query_norms, chunk_queries, per_partition_topk);
      } else {
        postprocess_distances_float(res,
                                    slice_ptr,
                                    slice_ptr,
                                    indices[i]->metric(),
                                    chunk_queries,
                                    per_partition_topk,
                                    kScale,
                                    true);
      }
    }

    // Transpose intermediate_distances from [num_partitions, chunk_queries, per_partition_topk] to
    // [chunk_queries, num_partitions * per_partition_topk] so batched select_k can pick the global
    // top-k per query. (raft::matrix::select_k requires row-major contiguous input.)
    transpose_partition_distances(res,
                                  intermediate_distances,
                                  transposed_distances,
                                  static_cast<int64_t>(chunk_queries),
                                  static_cast<int64_t>(num_partitions),
                                  static_cast<int64_t>(per_partition_topk),
                                  static_cast<int64_t>(chunk_partition_stride));

    // Batched select_k: for each query row, find the global top-k across all partition slots.
    // Writes the chunk's `distances` rows directly; positions in
    // [0, num_partitions * per_partition_topk) go to positions_buf for decoding below.
    auto positions_view = raft::make_device_matrix_view<uint32_t, int64_t, raft::row_major>(
      positions_buf, chunk_queries, topk);
    auto distances_slice = raft::make_device_matrix_view<DistanceT, int64_t, raft::row_major>(
      distances.data_handle() + static_cast<size_t>(qid) * topk, chunk_queries, topk);

    // Post-processing above restores each metric's natural ordering: distance metrics (L2, and the
    // Cosine transform applied here) are smaller-is-closer, while InnerProduct is larger-is-closer.
    const bool select_min = cuvs::distance::is_min_close(metric);

    cuvs::selection::select_k(
      res,
      raft::make_device_matrix_view<const DistanceT, int64_t, raft::row_major>(
        transposed_distances,
        static_cast<int64_t>(chunk_queries),
        static_cast<int64_t>(num_partitions) * per_partition_topk),
      std::nullopt,
      distances_slice,
      positions_view,
      select_min);

    // Decode positions into partition_ids and neighbors (chunk slices):
    //   partition_ids[q, j] = pos / per_partition_topk
    //   neighbors[q, j]     = intermediate_neighbors[(pos / per_partition_topk) * partition_stride
    //                           + q * per_partition_topk + (pos % per_partition_topk)]
    // The output buffers have stride `topk`; the intermediate buffer has per-partition stride
    // `per_partition_topk`. The two differ when the kernel emits more than `topk` candidates per
    // partition (e.g. MULTI_CTA mp).
    if (neighbors_ptr.is_i64()) {
      decode_partition_results(res,
                               intermediate_neighbors,
                               positions_buf,
                               partition_ids.data_handle() + static_cast<size_t>(qid) * topk,
                               neighbors_ptr.i64 + static_cast<size_t>(qid) * topk,
                               static_cast<int64_t>(chunk_queries),
                               static_cast<int64_t>(chunk_partition_stride),
                               per_partition_topk,
                               static_cast<int64_t>(topk));
    } else {
      decode_partition_results(res,
                               intermediate_neighbors,
                               positions_buf,
                               partition_ids.data_handle() + static_cast<size_t>(qid) * topk,
                               neighbors_ptr.u32 + static_cast<size_t>(qid) * topk,
                               static_cast<int64_t>(chunk_queries),
                               static_cast<int64_t>(chunk_partition_stride),
                               per_partition_topk,
                               static_cast<int64_t>(topk));
    }
  };

  if (params.algo == search_algo::SINGLE_CTA) {
    single_cta_search::search<T, graph_idx_type, DistanceT, graph_idx_type> plan(
      res, params, plan_desc, dim, max_dataset_size, graph_degree, topk, rep_bitset != nullptr);

    RAFT_EXPECTS(topk <= plan.itopk_size,
                 "topk = %u must be smaller than itopk_size = %lu",
                 topk,
                 plan.itopk_size);

    per_partition_topk = topk;
    const size_t chunk_capacity =
      static_cast<size_t>(num_partitions) * max_queries * per_partition_topk;
    allocate_workspace(chunk_capacity);

    // Build per-partition descriptors on the host (partition-dependent and query-independent, so
    // built once and reused across chunks). Queries and result buffers are passed to the kernel
    // as separate per-chunk parameters.
    using part_desc_t    = single_cta_search::multi_partition_desc_t<T, graph_idx_type, DistanceT>;
    auto host_part_descs = raft::make_host_vector<part_desc_t>(res, num_partitions);

    // Collect per-partition dataset descriptors (may trigger lazy device init on `stream`).
    std::vector<dataset_descriptor_host<T, graph_idx_type, DistanceT>> part_dataset_descs;
    part_dataset_descs.reserve(num_partitions);

    for (uint32_t i = 0; i < num_partitions; i++) {
      const float* norms_ptr = nullptr;
      if (indices[i]->metric() == cuvs::distance::DistanceType::CosineExpanded) {
        RAFT_EXPECTS(indices[i]->dataset_norms().has_value(),
                     "Dataset norms required for CosineExpanded metric (partition %u)",
                     i);
        norms_ptr = indices[i]->dataset_norms().value().data_handle();
      }
      part_dataset_descs.push_back(dataset_descriptor_init_with_cache<T, graph_idx_type, DistanceT>(
        res, params, indices[i]->dataset(), indices[i]->metric(), norms_ptr));

      host_part_descs(i).dataset_desc = part_dataset_descs.back().dev_ptr(stream);
      host_part_descs(i).graph        = indices[i]->graph().data_handle();
      host_part_descs(i).graph_degree = static_cast<uint32_t>(indices[i]->graph().extent(1));
      // This partition's own filter bitset (its own device buffer); an empty view = no filter here.
      const int64_t part_n_rows = indices[i]->dataset().n_rows();
      if (i < partition_bitsets.size() && partition_bitsets[i].data() != nullptr &&
          partition_bitsets[i].size() > 0) {
        RAFT_EXPECTS(static_cast<int64_t>(partition_bitsets[i].size()) >= part_n_rows,
                     "Partition %u filter bitset (%ld bits) is too small for its %ld rows",
                     i,
                     static_cast<int64_t>(partition_bitsets[i].size()),
                     part_n_rows);
        RAFT_EXPECTS(partition_bitsets[i].get_original_nbits() == 0 ||
                       partition_bitsets[i].get_original_nbits() == 32,
                     "Multi-partition bitset filter must use standard 32-bit packing");
        host_part_descs(i).bitset_ptr     = const_cast<std::uint32_t*>(partition_bitsets[i].data());
        host_part_descs(i).bitset_len     = part_n_rows;
        host_part_descs(i).original_nbits = 0;
      } else {
        host_part_descs(i).bitset_ptr     = nullptr;
        host_part_descs(i).bitset_len     = 0;
        host_part_descs(i).original_nbits = 0;
      }
    }

    lightweight_uvector<part_desc_t> dev_part_descs_buf(res);
    dev_part_descs_buf.resize(num_partitions, stream);
    RAFT_CUDA_TRY(cudaMemcpyAsync(dev_part_descs_buf.data(),
                                  host_part_descs.data_handle(),
                                  num_partitions * sizeof(part_desc_t),
                                  cudaMemcpyHostToDevice,
                                  stream));

    for (uint32_t qid = 0; qid < n_queries; qid += max_queries) {
      const uint32_t chunk_queries = std::min<uint32_t>(max_queries, n_queries - qid);
      if (rep_bitset == nullptr) {
        plan.run_multi_partition(res,
                                 dev_part_descs_buf.data(),
                                 num_partitions,
                                 queries.data_handle() + static_cast<size_t>(qid) * dim,
                                 chunk_queries,
                                 intermediate_neighbors,
                                 intermediate_distances,
                                 per_partition_topk,
                                 cuvs::neighbors::filtering::none_sample_filter{});
      } else {
        using bitset_filter_t = cuvs::neighbors::filtering::bitset_filter<std::uint32_t, int64_t>;
        plan.run_multi_partition(res,
                                 dev_part_descs_buf.data(),
                                 num_partitions,
                                 queries.data_handle() + static_cast<size_t>(qid) * dim,
                                 chunk_queries,
                                 intermediate_neighbors,
                                 intermediate_distances,
                                 per_partition_topk,
                                 set_offset(bitset_filter_t{*rep_bitset}, qid));
      }
      merge_chunk(qid, chunk_queries);
    }
  } else /* MULTI_CTA */ {
    multi_cta_search::search<T, graph_idx_type, DistanceT, graph_idx_type> plan(
      res,
      params,
      plan_desc,
      dim,
      max_dataset_size,
      graph_degree,
      topk,
      false,
      rep_bitset != nullptr);

    // MULTI_CTA splits the global itopk pool across num_cta_per_query CTAs of 32 candidates
    // each. The kernel emits all num_cta_per_query * itopk_size candidates per (query,
    // partition) and lets the cross-partition select_k pick the final global top-k.
    per_partition_topk =
      static_cast<uint32_t>(plan.num_cta_per_query) * static_cast<uint32_t>(plan.itopk_size);
    const size_t chunk_capacity =
      static_cast<size_t>(num_partitions) * max_queries * per_partition_topk;
    allocate_workspace(chunk_capacity);

    using part_desc_t    = multi_cta_search::multi_partition_desc_t<T, graph_idx_type, DistanceT>;
    auto host_part_descs = raft::make_host_vector<part_desc_t>(res, num_partitions);

    std::vector<dataset_descriptor_host<T, graph_idx_type, DistanceT>> part_dataset_descs;
    part_dataset_descs.reserve(num_partitions);

    for (uint32_t i = 0; i < num_partitions; i++) {
      const float* norms_ptr = nullptr;
      if (indices[i]->metric() == cuvs::distance::DistanceType::CosineExpanded) {
        RAFT_EXPECTS(indices[i]->dataset_norms().has_value(),
                     "Dataset norms required for CosineExpanded metric (partition %u)",
                     i);
        norms_ptr = indices[i]->dataset_norms().value().data_handle();
      }
      part_dataset_descs.push_back(dataset_descriptor_init_with_cache<T, graph_idx_type, DistanceT>(
        res, params, indices[i]->dataset(), indices[i]->metric(), norms_ptr));

      host_part_descs(i).dataset_desc = part_dataset_descs.back().dev_ptr(stream);
      host_part_descs(i).graph        = indices[i]->graph().data_handle();
      host_part_descs(i).graph_degree = static_cast<uint32_t>(indices[i]->graph().extent(1));
      // This partition's own filter bitset (its own device buffer); an empty view = no filter here.
      const int64_t part_n_rows = indices[i]->dataset().n_rows();
      if (i < partition_bitsets.size() && partition_bitsets[i].data() != nullptr &&
          partition_bitsets[i].size() > 0) {
        RAFT_EXPECTS(static_cast<int64_t>(partition_bitsets[i].size()) >= part_n_rows,
                     "Partition %u filter bitset (%ld bits) is too small for its %ld rows",
                     i,
                     static_cast<int64_t>(partition_bitsets[i].size()),
                     part_n_rows);
        RAFT_EXPECTS(partition_bitsets[i].get_original_nbits() == 0 ||
                       partition_bitsets[i].get_original_nbits() == 32,
                     "Multi-partition bitset filter must use standard 32-bit packing");
        host_part_descs(i).bitset_ptr     = const_cast<std::uint32_t*>(partition_bitsets[i].data());
        host_part_descs(i).bitset_len     = part_n_rows;
        host_part_descs(i).original_nbits = 0;
      } else {
        host_part_descs(i).bitset_ptr     = nullptr;
        host_part_descs(i).bitset_len     = 0;
        host_part_descs(i).original_nbits = 0;
      }
    }

    lightweight_uvector<part_desc_t> dev_part_descs_buf(res);
    dev_part_descs_buf.resize(num_partitions, stream);
    RAFT_CUDA_TRY(cudaMemcpyAsync(dev_part_descs_buf.data(),
                                  host_part_descs.data_handle(),
                                  num_partitions * sizeof(part_desc_t),
                                  cudaMemcpyHostToDevice,
                                  stream));

    for (uint32_t qid = 0; qid < n_queries; qid += max_queries) {
      const uint32_t chunk_queries = std::min<uint32_t>(max_queries, n_queries - qid);
      if (rep_bitset == nullptr) {
        plan.run_multi_partition(res,
                                 dev_part_descs_buf.data(),
                                 num_partitions,
                                 static_cast<uint32_t>(graph_degree),
                                 queries.data_handle() + static_cast<size_t>(qid) * dim,
                                 chunk_queries,
                                 intermediate_neighbors,
                                 intermediate_distances,
                                 cuvs::neighbors::filtering::none_sample_filter{});
      } else {
        using bitset_filter_t = cuvs::neighbors::filtering::bitset_filter<std::uint32_t, int64_t>;
        plan.run_multi_partition(res,
                                 dev_part_descs_buf.data(),
                                 num_partitions,
                                 static_cast<uint32_t>(graph_degree),
                                 queries.data_handle() + static_cast<size_t>(qid) * dim,
                                 chunk_queries,
                                 intermediate_neighbors,
                                 intermediate_distances,
                                 set_offset(bitset_filter_t{*rep_bitset}, qid));
      }
      merge_chunk(qid, chunk_queries);
    }
  }
}

}  // namespace cuvs::neighbors::cagra::detail

namespace cuvs::neighbors::cagra {

template <typename T, typename IdxT, cuvs::neighbors::ann_dataset_view DatasetViewT>
void index<T, IdxT, DatasetViewT>::compute_dataset_norms_(raft::resources const& res)
{
  // raft::linalg::reduce wants row-major with leading dim = row pitch in elements.
  // Skip norm precomputation for VPQ/empty/non-dense views; CosineExpanded with VPQ is handled
  // (or rejected) on the search path.
  namespace nb    = cuvs::neighbors;
  bool skip_norms = false;
  std::optional<raft::device_matrix_view<const T, int64_t, raft::row_major>> rm_dataset;

  if constexpr (nb::is_padded_dataset_view_v<DatasetViewT> ||
                nb::is_standard_dataset_view_v<DatasetViewT>) {
    rm_dataset = nb::dense_row_major_view(dataset_);
  } else if constexpr (nb::is_vpq_dataset_view_v<DatasetViewT> ||
                       nb::is_bbq_dataset_view_v<DatasetViewT>) {
    skip_norms = true;
  }

  if (skip_norms) { return; }
  if (!rm_dataset.has_value()) { return; }

  // Allocate norms vector if not already allocated
  if (!dataset_norms_.has_value() || dataset_norms_->extent(0) != rm_dataset->extent(0)) {
    dataset_norms_.reset();
    dataset_norms_ = raft::make_device_vector<float, int64_t>(res, rm_dataset->extent(0));
  }

  detail::compute_scaled_row_l2_norms(res,
                                      rm_dataset->data_handle(),
                                      dataset_norms_->data_handle(),
                                      rm_dataset->extent(0),
                                      rm_dataset->extent(1));
}

/**
 * @brief Search ANN using the constructed index with the given sample filter.
 *
 * Usage example:
 * @code{.cpp}
 *   using namespace cuvs::neighbors;
 *   // use default index parameters
 *   cagra::index_params index_params;
 *   // create and fill the index from a [N, D] dataset
 *   auto index = cagra::build(res, index_params, dataset);
 *   // use default search parameters
 *   cagra::search_params search_params;
 *   // create a bitset to filter the search
 *   auto removed_indices = raft::make_device_vector<IdxT>(res, n_removed_indices);
 *   raft::core::bitset<std::uint32_t, IdxT> removed_indices_bitset(
 *     res, removed_indices.view(), dataset.extent(0));
 *   // search K nearest neighbours according to a bitset
 *   auto neighbors = raft::make_device_matrix<uint32_t>(res, n_queries, k);
 *   auto distances = raft::make_device_matrix<float>(res, n_queries, k);
 *   cagra::search_with_filtering(res, search_params, index, queries, neighbors, distances,
 *     filtering::bitset_filter(removed_indices_bitset.view()));
 * @endcode
 *
 * @tparam T data element type
 * @tparam IdxT type of the indices in the CAGRA graph
 * @tparam CagraSampleFilterT Device filter function, with the signature
 *         `(uint32_t query ix, uint32_t sample_ix) -> bool`
 * @tparam OutputIdxT type of the returned indices
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] idx cagra index
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index->dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter a device filter function that greenlights samples for a given query
 */
template <typename T,
          typename IdxT,
          typename CagraSampleFilterT,
          typename OutputIdxT,
          cuvs::neighbors::ann_dataset_view DatasetViewT>
void search_with_filtering(raft::resources const& res,
                           const search_params& params,
                           const index<T, IdxT, DatasetViewT>& idx,
                           raft::device_matrix_view<const T, int64_t, raft::row_major> queries,
                           raft::device_matrix_view<OutputIdxT, int64_t, raft::row_major> neighbors,
                           raft::device_matrix_view<float, int64_t, raft::row_major> distances,
                           CagraSampleFilterT sample_filter = CagraSampleFilterT())
{
  RAFT_EXPECTS(
    queries.extent(0) == neighbors.extent(0) && queries.extent(0) == distances.extent(0),
    "Number of rows in output neighbors and distances matrices must equal the number of queries.");

  RAFT_EXPECTS(neighbors.extent(1) == distances.extent(1),
               "Number of columns in output neighbors and distances matrices must equal k");
  RAFT_EXPECTS(queries.extent(1) == idx.dim(),
               "Number of query dimensions should equal number of dimensions in the index.");

  return cagra::detail::search_main<T, OutputIdxT, CagraSampleFilterT, IdxT, float, DatasetViewT>(
    res, params, idx, queries, neighbors, distances, sample_filter);
}

/**
 * Fraction of rows removed by per-partition bitsets (one bitset per partition; an empty view means
 * the partition is unfiltered), clamped to [0, 0.999] so the plan's itopk scaling stays finite.
 */
inline float bitset_filtering_rate(
  raft::resources const& res,
  const std::vector<int64_t>& partition_rows,
  const std::vector<cuvs::core::bitset_view<std::uint32_t, int64_t>>& partition_bitsets)
{
  int64_t total_rows = 0;
  int64_t kept_rows  = 0;
  for (size_t i = 0; i < partition_rows.size(); i++) {
    total_rows += partition_rows[i];
    const bool filtered = i < partition_bitsets.size() && partition_bitsets[i].data() != nullptr &&
                          partition_bitsets[i].size() > 0;
    kept_rows +=
      filtered ? cuvs::core::detail::bitset_count(res, partition_bitsets[i]) : partition_rows[i];
  }
  const float rate = static_cast<float>(total_rows - kept_rows) / static_cast<float>(total_rows);
  return std::min(std::max(rate, 0.0f), 0.999f);
}

template <typename T, typename IdxT>
void search_dispatch_filter(
  raft::resources const& res,
  search_params params,
  const detail::dataset_descriptor_host<T, uint32_t, float>& desc,
  raft::device_matrix_view<const uint32_t, int64_t, raft::row_major> graph,
  std::optional<raft::device_vector_view<const IdxT, int64_t>> source_indices,
  uint32_t dim,
  int64_t dataset_n_rows,
  cuvs::distance::DistanceType metric,
  raft::device_matrix_view<const T, int64_t, raft::row_major> queries,
  detail::output_indices_ptr_t neighbors_ptr,
  raft::device_matrix_view<float, int64_t, raft::row_major> distances,
  const cuvs::neighbors::filtering::base_filter& sample_filter_ref)
{
  try {
    using none_filter_type = cuvs::neighbors::filtering::none_sample_filter;
    auto& sample_filter    = dynamic_cast<const none_filter_type&>(sample_filter_ref);
    if (params.filtering_rate < 0.0) { params.filtering_rate = 0.0; }
    return detail::search_main_with_desc<T, IdxT, float>(
      res,
      params,
      desc,
      graph,
      source_indices,
      dim,
      metric,
      queries,
      neighbors_ptr,
      distances,
      detail::cagra_filter_ref::from(sample_filter));
  } catch (const std::bad_cast&) {
  }

  try {
    using bitset_filter_t = cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t>;
    auto& sample_filter   = dynamic_cast<const bitset_filter_t&>(sample_filter_ref);
    if (params.filtering_rate < 0.0) {
      params.filtering_rate =
        bitset_filtering_rate(res, {dataset_n_rows}, {sample_filter.bitset_view_});
    }
    return detail::search_main_with_desc<T, IdxT, float>(
      res,
      params,
      desc,
      graph,
      source_indices,
      dim,
      metric,
      queries,
      neighbors_ptr,
      distances,
      detail::cagra_filter_ref::from(sample_filter));
  } catch (const std::bad_cast&) {
  }

  try {
    using bloom_filter_t = cuvs::neighbors::filtering::bloom_filter;
    auto& sample_filter  = dynamic_cast<const bloom_filter_t&>(sample_filter_ref);
    if (params.filtering_rate < 0.0f) {
      auto const* bloom_filter_obj =
        static_cast<const cuvs::core::bloom_filter*>(sample_filter.filter_data);
      RAFT_EXPECTS(bloom_filter_obj != nullptr,
                   "bloom_filter must carry a valid cuvs::core::bloom_filter handle.");
      params.filtering_rate = bloom_filter_obj->estimate_filtering_rate();
    }
    return detail::search_main_with_desc<T, IdxT, float>(
      res,
      params,
      desc,
      graph,
      source_indices,
      dim,
      metric,
      queries,
      neighbors_ptr,
      distances,
      detail::cagra_filter_ref::from(sample_filter));
  } catch (const std::bad_cast&) {
  }

  try {
    using roaring_filter_t = cuvs::neighbors::filtering::roaring_bitmap_filter;
    auto& sample_filter    = dynamic_cast<const roaring_filter_t&>(sample_filter_ref);
    RAFT_EXPECTS(sample_filter.valid(), "roaring_bitmap_filter must be initialized before search.");
    RAFT_EXPECTS(sample_filter.num_queries() == static_cast<std::size_t>(queries.extent(0)),
                 "Roaring filter query rows must equal the number of search queries.");
    RAFT_EXPECTS(sample_filter.dataset_rows() == static_cast<std::size_t>(dataset_n_rows),
                 "Roaring filter dataset_rows must equal the number of rows in the index.");
    if (params.filtering_rate < 0.0f) { params.filtering_rate = sample_filter.filtering_rate(); }
    return detail::search_main_with_desc<T, IdxT, float>(
      res,
      params,
      desc,
      graph,
      source_indices,
      dim,
      metric,
      queries,
      neighbors_ptr,
      distances,
      detail::cagra_filter_ref::from(sample_filter));
  } catch (const std::bad_cast&) {
  }

  try {
    using udf_filter_t  = cuvs::neighbors::filtering::udf_filter;
    auto& sample_filter = dynamic_cast<const udf_filter_t&>(sample_filter_ref);
    if (params.filtering_rate < 0.0) {
      constexpr float min_filtering_rate = 0.0f;
      constexpr float max_filtering_rate = 0.999f;
      params.filtering_rate =
        sample_filter.filtering_rate < 0.0f
          ? 0.0f
          : std::min(std::max(sample_filter.filtering_rate, min_filtering_rate),
                     max_filtering_rate);
    }
    return detail::search_main_with_desc<T, IdxT, float>(
      res,
      params,
      desc,
      graph,
      source_indices,
      dim,
      metric,
      queries,
      neighbors_ptr,
      distances,
      detail::cagra_filter_ref::from(sample_filter));
  } catch (const std::bad_cast&) {
    RAFT_FAIL("Unsupported sample filter type");
  }
}

template <typename T,
          typename IdxT,
          cuvs::neighbors::ann_dataset_view DatasetViewT,
          typename OutputIdxT>
void search(raft::resources const& res,
            const search_params& params,
            const index<T, IdxT, DatasetViewT>& idx,
            raft::device_matrix_view<const T, int64_t, raft::row_major> queries,
            raft::device_matrix_view<OutputIdxT, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter_ref)
{
  RAFT_EXPECTS(
    queries.extent(0) == neighbors.extent(0) && queries.extent(0) == distances.extent(0),
    "Number of rows in output neighbors and distances matrices must equal the number of queries.");
  RAFT_EXPECTS(neighbors.extent(1) == distances.extent(1),
               "Number of columns in output neighbors and distances matrices must equal k");
  RAFT_EXPECTS(queries.extent(1) == idx.dim(),
               "Number of query dimensions should equal number of dimensions in the index.");
  RAFT_EXPECTS(!idx.dataset_fd().has_value(),
               "Cannot search a CAGRA index that is stored on disk. "
               "Use cuvs::neighbors::hnsw::from_cagra() to convert the index and "
               "cuvs::neighbors::hnsw::deserialize() to load it into memory before searching.");
  RAFT_EXPECTS(
    idx.metric() != cuvs::distance::DistanceType::BitwiseJaccard || (std::is_same_v<T, uint8_t>),
    "BitwiseJaccard distance requires uint8_t data and queries.");

  if constexpr (cuvs::neighbors::is_empty_dataset_view_v<DatasetViewT>) {
    (void)params;
    (void)sample_filter_ref;
    RAFT_FAIL(
      "Attempted to search without a dataset. Please call "
      "cagra::update_dataset(res, std::move(index), dataset) first.");
  } else {
    search_params params_copy = params;
    auto desc = detail::make_search_dataset_descriptor<T, IdxT, float>(res, params_copy, idx);
    search_dispatch_filter<T, IdxT>(res,
                                    params_copy,
                                    desc,
                                    idx.graph(),
                                    idx.source_indices(),
                                    idx.dim(),
                                    static_cast<int64_t>(idx.dataset().n_rows()),
                                    idx.metric(),
                                    queries,
                                    detail::output_indices_ptr_t::from(neighbors.data_handle()),
                                    distances,
                                    sample_filter_ref);
  }
}

template <typename T, typename IdxT = uint32_t, typename OutputIdxT = uint32_t>
void search(
  raft::resources const& res,
  search_params const& params,
  const std::vector<const index<T, IdxT>*>& indices,
  raft::device_matrix_view<const T, int64_t, raft::row_major> queries,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> partition_ids,
  raft::device_matrix_view<OutputIdxT, int64_t, raft::row_major> neighbors,
  raft::device_matrix_view<float, int64_t, raft::row_major> distances,
  const std::vector<cuvs::core::bitset_view<std::uint32_t, int64_t>>& partition_bitsets = {})
{
  RAFT_EXPECTS(!indices.empty(), "At least one index partition must be provided.");

  RAFT_EXPECTS(queries.extent(0) == partition_ids.extent(0) &&
                 queries.extent(0) == neighbors.extent(0) &&
                 queries.extent(0) == distances.extent(0),
               "Number of rows in output partition_ids, neighbors and distances matrices must "
               "equal the number of queries.");

  RAFT_EXPECTS(
    neighbors.extent(1) == distances.extent(1) && neighbors.extent(1) == partition_ids.extent(1),
    "Number of columns in output partition_ids, neighbors and distances matrices must "
    "equal k");

  for (const auto* idx : indices) {
    RAFT_EXPECTS(idx != nullptr, "Index partitions must not be null.");
    RAFT_EXPECTS(queries.extent(1) == idx->dim(),
                 "Number of query dimensions should equal number of dimensions in the index.");
  }

  // Select the kernel by filter type: with no per-partition bitset use the (faster) none path;
  // otherwise use the bitset path (a partition with no filter has an empty view = accept-all). The
  // representative filter only selects the kernel — the per-partition bitset data is carried in the
  // partition descriptors, not in this filter.
  const cuvs::core::bitset_view<std::uint32_t, int64_t>* rep = nullptr;
  for (const auto& v : partition_bitsets) {
    if (v.data() != nullptr && v.size() > 0) {
      rep = &v;
      break;
    }
  }

  search_params params_copy = params;
  if (params_copy.filtering_rate < 0.0f) {
    std::vector<int64_t> partition_rows;
    for (const auto* idx : indices) {
      partition_rows.push_back(static_cast<int64_t>(idx->size()));
    }
    params_copy.filtering_rate = bitset_filtering_rate(res, partition_rows, partition_bitsets);
  }

  cagra::detail::search_multi_partition<T, IdxT, float>(
    res,
    params_copy,
    indices,
    queries,
    partition_ids,
    detail::output_indices_ptr_t::from(neighbors.data_handle()),
    distances,
    partition_bitsets,
    rep);
}

}  // namespace cuvs::neighbors::cagra
