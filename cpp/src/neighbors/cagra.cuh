/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "detail/ann_utils.cuh"
#include "detail/cagra/add_nodes.cuh"
#include "detail/cagra/cagra_build.cuh"
#include "detail/cagra/cagra_merge.cuh"
#include "detail/cagra/cagra_search.cuh"
#include "detail/cagra/graph_core.cuh"

#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_device_accessor.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/mdspan.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/norm.cuh>
#include <raft/linalg/reduce.cuh>

#include <cuvs/core/bitset.hpp>
#include <cuvs/core/roaring_allowlist.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/common.hpp>

#include <algorithm>
#include <optional>
#include <type_traits>

namespace cuvs::neighbors::cagra {

/**
 * @defgroup cagra CUDA ANN Graph-based nearest neighbor search
 * @{
 */

/**
 * @brief Build a kNN graph using IVF-PQ.
 *
 * The kNN graph is the first building block for CAGRA index.
 *
 * The output is a dense matrix that stores the neighbor indices for each point in the dataset.
 * Each point has the same number of neighbors.
 *
 * See [cagra::build](#cagra::build) for an alternative method.
 *
 * The following distance metrics are supported:
 * - L2Expanded
 * - InnerProduct
 *
 * Usage example:
 * @code{.cpp}
 *   using namespace cuvs::neighbors;
 *   // use default index parameters based on shape of the dataset
 *   ivf_pq::index_params build_params = ivf_pq::index_params::from_dataset(dataset);
 *   ivf_pq::search_params search_params;
 *   auto knn_graph      = raft::make_host_matrix<IdxT, IdxT>(dataset.extent(0), 128);
 *   // create knn graph
 *   cagra::build_knn_graph(res, dataset, knn_graph.view(), 2, build_params, search_params);
 *   auto optimized_gaph = raft::make_host_matrix<IdxT, IdxT>(dataset.extent(0), 64);
 *   cagra::optimize(res, dataset, knn_graph.view(), optimized_graph.view());
 *   // Construct an index from dataset and optimized knn_graph
 *   auto index = cagra::index<T, IdxT, cuvs::neighbors::device_padded_dataset_view<T, int64_t>>(
 *     res, build_params.metric(), dataset, optimized_graph.view());
 * @endcode
 *
 * @tparam DataT data element type
 * @tparam IdxT type of the dataset vector indices
 *
 * @param[in] res raft resources
 * @param[in] dataset a matrix view (host or device) to a row-major matrix [n_rows, dim]
 * @param[out] knn_graph a host matrix view to store the output knn graph [n_rows, graph_degree]
 * @param[in] ivf_pq_params ivf-pq parameters for graph build
 */
template <typename DataT, typename IdxT, typename accessor>
void build_knn_graph(
  raft::resources const& res,
  raft::mdspan<const DataT, raft::matrix_extent<int64_t>, raft::row_major, accessor> dataset,
  raft::host_matrix_view<IdxT, int64_t, raft::row_major> knn_graph,
  cagra::graph_build_params::ivf_pq_params ivf_pq_params)
{
  using internal_IdxT = typename std::make_unsigned<IdxT>::type;

  auto knn_graph_internal = raft::make_host_matrix_view<internal_IdxT, int64_t>(
    reinterpret_cast<internal_IdxT*>(knn_graph.data_handle()),
    knn_graph.extent(0),
    knn_graph.extent(1));
  auto dataset_internal =
    raft::mdspan<const DataT, raft::matrix_extent<int64_t>, raft::row_major, accessor>(
      dataset.data_handle(), dataset.extent(0), dataset.extent(1));

  cagra::detail::build_knn_graph(res, dataset_internal, knn_graph_internal, ivf_pq_params);
}

/**
 * @brief Build a kNN graph using NN-descent.
 *
 * The kNN graph is the first building block for CAGRA index.
 *
 * The output is a dense matrix that stores the neighbor indices for each point in the dataset.
 * Each point has the same number of neighbors.
 *
 * See [cagra::build](#cagra::build) for an alternative method.
 *
 * The following distance metrics are supported:
 * - L2Expanded
 * - BitwiseJaccard
 *
 * Usage example:
 * @code{.cpp}
 *   using namespace cuvs::neighbors;
 *   using namespace cuvs::neighbors::experimental;
 *   // use default index parameters
 *   nn_descent::index_params build_params;
 *   build_params.graph_degree = 128;
 *   auto knn_graph      = raft::make_host_matrix<IdxT, IdxT>(dataset.extent(0), 128);
 *   // create knn graph
 *   cagra::build_knn_graph(res, dataset, knn_graph.view(), build_params);
 *   auto optimized_gaph      = raft::make_host_matrix<IdxT, int64_t>(dataset.extent(0), 64);
 *   cagra::optimize(res, dataset, nn_descent_index.graph.view(), optimized_graph.view());
 *   // Construct an index from dataset and optimized knn_graph
 *   auto index = cagra::device_padded_index<T, IdxT>(res, build_params.metric(), dataset,
 *                                           optimized_graph.view());
 * @endcode
 *
 * @tparam DataT data element type
 * @tparam IdxT type of the dataset vector indices
 * @tparam accessor host or device accessor_type for the dataset
 * @param[in] res raft::resources is an object managing resources
 * @param[in] dataset input raft::host/device_matrix_view that can be located in
 *                in host or device memory
 * @param[out] knn_graph a host matrix view to store the output knn graph [n_rows, graph_degree]
 * @param[in] build_params an instance of experimental::nn_descent::index_params that are parameters
 *                     to run the nn-descent algorithm
 */
template <typename DataT,
          typename IdxT     = uint32_t,
          typename accessor = raft::host_device_accessor<cuda::std::default_accessor<DataT>,
                                                         raft::memory_type::device>>
void build_knn_graph(
  raft::resources const& res,
  raft::mdspan<const DataT, raft::matrix_extent<int64_t>, raft::row_major, accessor> dataset,
  raft::host_matrix_view<IdxT, int64_t, raft::row_major> knn_graph,
  cuvs::neighbors::nn_descent::index_params build_params)
{
  detail::build_knn_graph<DataT, IdxT>(res, dataset, knn_graph, build_params);
}

/**
 * @brief Sort a KNN graph index.
 * Preprocessing step for `cagra::optimize`: If a KNN graph is not built using
 * `cagra::build_knn_graph`, then it is necessary to call this function before calling
 * `cagra::optimize`. If the graph is built by `cagra::build_knn_graph`, it is already sorted and
 * you do not need to call this function.
 *
 * Usage example:
 * @code{.cpp}
 *   using namespace cuvs::neighbors;
 *   cagra::index_params build_params;
 *   auto knn_graph = raft::make_host_matrix<IdxT, IdxT>(dataset.extent(0), 128);
 *   // build KNN graph not using `cagra::build_knn_graph`
 *   // build(knn_graph, dataset, ...);
 *   // sort graph index
 *   sort_knn_graph(res, build_params.metric, dataset.view(), knn_graph.view());
 *   // optimize graph
 *   cagra::optimize(res, dataset, knn_graph.view(), optimized_graph.view());
 *   // Construct an index from dataset and optimized knn_graph
 *   auto index = cagra::index<T, IdxT, cuvs::neighbors::device_padded_dataset_view<T, int64_t>>(
 *     res, build_params.metric(), dataset, optimized_graph.view());
 * @endcode
 *
 * @tparam DataT type of the data in the source dataset
 * @tparam IdxT type of the dataset vector indices
 *
 * @param[in] res raft resources
 * @param[in] metric metric
 * @param[in] dataset a matrix view (host or device) to a row-major matrix [n_rows, dim]
 * @param[in,out] knn_graph a matrix view (host or device) of the input knn graph [n_rows,
 * knn_graph_degree]
 */
template <typename DataT,
          typename IdxT       = uint32_t,
          typename d_accessor = raft::host_device_accessor<cuda::std::default_accessor<DataT>,
                                                           raft::memory_type::device>,
          typename g_accessor =
            raft::host_device_accessor<cuda::std::default_accessor<IdxT>, raft::memory_type::host>>
void sort_knn_graph(
  raft::resources const& res,
  cuvs::distance::DistanceType metric,
  raft::mdspan<const DataT, raft::matrix_extent<int64_t>, raft::row_major, d_accessor> dataset,
  raft::mdspan<IdxT, raft::matrix_extent<int64_t>, raft::row_major, g_accessor> knn_graph)
{
  using internal_IdxT = typename std::make_unsigned<IdxT>::type;

  using g_accessor_internal =
    raft::host_device_accessor<cuda::std::default_accessor<internal_IdxT>, g_accessor::mem_type>;
  auto knn_graph_internal =
    raft::mdspan<internal_IdxT, raft::matrix_extent<int64_t>, raft::row_major, g_accessor_internal>(
      reinterpret_cast<internal_IdxT*>(knn_graph.data_handle()),
      knn_graph.extent(0),
      knn_graph.extent(1));

  auto dataset_internal =
    raft::mdspan<const DataT, raft::matrix_extent<int64_t>, raft::row_major, d_accessor>(
      dataset.data_handle(), dataset.extent(0), dataset.extent(1));

  cagra::detail::graph::sort_knn_graph(res, metric, dataset_internal, knn_graph_internal);
}

/**
 * @brief Prune a KNN graph.
 *
 * Decrease the number of neighbors for each node.
 *
 * See [cagra::build_knn_graph](#cagra::build_knn_graph) for usage example
 *
 * @tparam IdxT type of the indices in the source dataset
 *
 * @param[in] res raft resources
 * @param[in] knn_graph a matrix view (host or device) of the input knn graph [n_rows,
 * knn_graph_degree]
 * @param[out] new_graph a matrix view (host or device) of the optimized knn graph [n_rows,
 * graph_degree]
 */
template <typename IdxT = uint32_t,
          typename g_accessor =
            raft::host_device_accessor<cuda::std::default_accessor<IdxT>, raft::memory_type::host>,
          typename n_accessor =
            raft::host_device_accessor<cuda::std::default_accessor<IdxT>, raft::memory_type::host>>
void optimize(
  raft::resources const& res,
  raft::mdspan<IdxT, raft::matrix_extent<int64_t>, raft::row_major, g_accessor> knn_graph,
  raft::mdspan<IdxT, raft::matrix_extent<int64_t>, raft::row_major, n_accessor> new_graph,
  const bool guarantee_connectivity           = false,
  const double variable_graph_degree_fraction = 1.0)
{
  detail::optimize(
    res, knn_graph, new_graph, guarantee_connectivity, variable_graph_degree_fraction);
}

/**
 * @brief Build the index from a `dataset_view` (device padded/standard, device VPQ, or host
 * padded/standard).
 *
 * When `index_params.attach_dataset_on_build = true` (the default), a dense `dataset` view is
 * stored in the returned index as a non-owning view — no copy is made. The caller must keep the
 * underlying storage alive for the lifetime of the index.
 *
 * Host-backed indexes cannot be searched; call the type-changing `update_dataset` with a
 * device-padded dataset to get a search-ready device index.
 */
template <typename DatasetViewT>
  requires(!cuvs::neighbors::is_empty_dataset_view_v<DatasetViewT> &&
           (cuvs::neighbors::is_device_dataset_view_v<DatasetViewT> ||
            cuvs::neighbors::is_host_dataset_view_v<DatasetViewT>))
auto build(raft::resources const& res, const index_params& params, DatasetViewT const& dataset)
  -> cuvs::neighbors::cagra::cagra_index_t<DatasetViewT>
{
  using index_type = cuvs::neighbors::cagra::cagra_index_t<DatasetViewT>;
  using T          = typename index_type::value_type;
  using IdxT       = uint32_t;

  // Dense paths build the graph and optionally attach the input dataset view. Host indexes remain
  // non-searchable until the type-changing update_dataset(...) supplies a device-padded dataset.
  if constexpr (cuvs::neighbors::is_device_bbq_dataset_view_v<DatasetViewT>) {
    return cuvs::neighbors::cagra::detail::build_from_bbq_dataset<T, IdxT, DatasetViewT>(
      res, params, dataset);
  } else if constexpr (cuvs::neighbors::is_device_vpq_dataset_view_v<DatasetViewT>) {
    auto effective_params = params;
    if (std::holds_alternative<std::monostate>(effective_params.graph_build_params)) {
      effective_params.graph_build_params = graph_build_params::iterative_search_params{};
    }

    RAFT_EXPECTS(std::holds_alternative<graph_build_params::iterative_search_params>(
                   effective_params.graph_build_params),
                 "cagra::build: a VPQ dataset requires iterative_search_params graph construction");
    RAFT_EXPECTS(effective_params.metric == cuvs::distance::DistanceType::L2Expanded,
                 "cagra::build: a VPQ dataset supports only L2Expanded distance");
    RAFT_EXPECTS(dataset.n_rows() > 0, "cagra::build: VPQ dataset must not be empty");
    RAFT_EXPECTS(dataset.manifest_view().pq_bits() == 8,
                 "cagra::build: VPQ dataset requires pq_bits == 8, got %u",
                 dataset.manifest_view().pq_bits());
    auto const pq_len = dataset.manifest_view().pq_len();
    RAFT_EXPECTS(pq_len == 2 || pq_len == 4 || pq_len == 8,
                 "cagra::build: VPQ dataset requires pq_len in {2, 4, 8}, got %u",
                 pq_len);

    detail::check_graph_degree<T, IdxT>(effective_params.intermediate_graph_degree,
                                        effective_params.graph_degree,
                                        static_cast<size_t>(dataset.n_rows()));
    auto cagra_graph = detail::iterative_build_graph<T, IdxT>(res, effective_params, dataset);

    index_type idx(res, effective_params.metric);
    idx.update_graph(res, std::move(cagra_graph));
    if (effective_params.attach_dataset_on_build) {
      idx = cuvs::neighbors::cagra::update_dataset(res, std::move(idx), dataset);
    }
    return idx;
  } else if constexpr (cuvs::neighbors::is_dense_row_major_device_dataset_view_v<DatasetViewT>) {
    auto idx = cuvs::neighbors::cagra::detail::build_from_device_matrix<T, IdxT, DatasetViewT>(
      res, params, dataset);
    if (params.attach_dataset_on_build) {
      idx = cuvs::neighbors::cagra::update_dataset(res, std::move(idx), dataset);
    }
    return idx;
  } else {
    if (std::holds_alternative<graph_build_params::ace_params>(params.graph_build_params)) {
      return cuvs::neighbors::cagra::detail::build_ace<T, IdxT, DatasetViewT>(res, params, dataset);
    }
    return cuvs::neighbors::cagra::detail::build_from_host_matrix<T, IdxT, DatasetViewT>(
      res, params, dataset);
  }
}

/**
 * @brief Build the index from a BBQ dataset: the graph is built from the symmetric distances
 * between the codes of @p dataset or, when @p dataset_query is given, from the asymmetric
 * distances between the codes of @p dataset and the wider codes of @p dataset_query.
 *
 * When `index_params.attach_dataset_on_build = true` (the default), the returned index refers to
 * @p dataset.
 */
template <typename DatasetViewT>
  requires cuvs::neighbors::is_device_bbq_dataset_view_v<DatasetViewT>
auto build(raft::resources const& res,
           const index_params& params,
           DatasetViewT const& dataset,
           std::optional<DatasetViewT> dataset_query)
  -> cuvs::neighbors::cagra::cagra_index_t<DatasetViewT>
{
  using index_type = cuvs::neighbors::cagra::cagra_index_t<DatasetViewT>;
  return cuvs::neighbors::cagra::detail::
    build_from_bbq_dataset<typename index_type::value_type, uint32_t, DatasetViewT>(
      res, params, dataset, dataset_query);
}

template <class T, class IdxT, cuvs::neighbors::ann_dataset_view DatasetViewT>
void extend(raft::resources const& handle,
            const cagra::extend_params& params,
            cuvs::neighbors::device_padded_dataset_view<T, int64_t> extended_dataset,
            int64_t new_start_row,
            cuvs::neighbors::cagra::index<T, IdxT, DatasetViewT>& index)
{
  static_assert(cuvs::neighbors::is_padded_dataset_view_v<DatasetViewT>,
                "cagra::extend requires a padded index dataset type");
  extend_core<T, IdxT, DatasetViewT>(handle, index, params, extended_dataset, new_start_row);
}

template <class T, class IdxT, cuvs::neighbors::ann_dataset_view DatasetViewT>
cuvs::neighbors::cagra::index<T, IdxT, DatasetViewT> merge(
  raft::resources const& handle,
  const cagra::index_params& params,
  std::vector<cuvs::neighbors::cagra::index<T, IdxT, DatasetViewT>*>& indices,
  DatasetViewT merged_dataset,
  const cagra::merge_params& merge_params)
{
  return cagra::detail::merge<T, IdxT, DatasetViewT>(
    handle, params, indices, merged_dataset, merge_params);
}

template <typename T,
          typename IdxT,
          ann_dataset_view SrcDatasetViewT,
          ann_dataset_view DstDatasetViewT>
auto update_dataset(raft::resources const& res,
                    index<T, IdxT, SrcDatasetViewT>&& cagra_index,
                    DstDatasetViewT dataset) -> index<T, IdxT, DstDatasetViewT>
{
  auto const graph_rows = static_cast<int64_t>(cagra_index.graph_size());
  if (dataset.n_rows() != graph_rows) {
    RAFT_LOG_WARN("The new dataset row count (%ld) does not match the graph row count (%ld)",
                  static_cast<long>(dataset.n_rows()),
                  static_cast<long>(graph_rows));
  }
  if (dataset.dim() != cagra_index.dim()) {
    RAFT_LOG_WARN("The new dataset dimension (%u) does not match the index dimension (%u)",
                  static_cast<unsigned>(dataset.dim()),
                  static_cast<unsigned>(cagra_index.dim()));
  }

  index<T, IdxT, DstDatasetViewT> new_index(res, std::move(cagra_index), dataset);
  return new_index;
}

/** @} */  // end group cagra

}  // namespace cuvs::neighbors::cagra

namespace cuvs::neighbors {

/** @brief Concatenate `datasets` (in order) into a freshly allocated owning device dataset,
 * optionally retaining only the rows selected by `row_filter`. `OutputDatasetT` controls the
 * layout of the result; it defaults to `device_padded_dataset` (CAGRA-padded). Pass
 * `device_standard_dataset` to produce a standard (contiguous) output. The input view type and
 * the output dataset type must share the same row stride. Convenience helper for the CAGRA
 * `merge()` workflow. */
template <typename T, typename OutputDatasetT, cuvs::neighbors::ann_dataset_view DatasetViewT>
auto concatenate_datasets(raft::resources const& handle,
                          std::vector<DatasetViewT> const& datasets,
                          cuvs::neighbors::filtering::base_filter const& row_filter)
  -> std::unique_ptr<OutputDatasetT>
{
  return cagra::detail::concatenate_datasets<T, OutputDatasetT>(handle, datasets, row_filter);
}

}  // namespace cuvs::neighbors
