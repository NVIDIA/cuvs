/*
 * SPDX-FileCopyrightText: Copyright (c) 2018-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "detail/cross_component_nn.cuh"
#include <cuvs/distance/distance.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resources.hpp>
#include <raft/sparse/coo.hpp>

namespace cuvs::sparse::neighbors {

template <typename value_idx, typename value_t>
using FixConnectivitiesRedOp = detail::FixConnectivitiesRedOp<value_idx, value_t>;

template <typename value_idx, typename value_t>
using MutualReachabilityFixConnectivitiesRedOp =
  detail::MutualReachabilityFixConnectivitiesRedOp<value_idx, value_t>;

/**
 * Gets the number of unique components from array of
 * colors or labels. This does not assume the components are
 * drawn from a monotonically increasing set.
 * @tparam value_idx
 * @param[in] colors array of components
 * @param[in] n_rows size of components array
 * @param[in] stream cuda stream for which to order cuda operations
 * @return total number of components
 */
template <typename value_idx>
value_idx get_n_components(value_idx* colors, size_t n_rows, cudaStream_t stream)
{
  return detail::get_n_components(colors, n_rows, stream);
}

/**
 * Connects the components of an otherwise unconnected knn graph
 * by computing a 1-nn to neighboring components of each data point
 * (e.g. component(nn) != component(self)) and reducing the results to
 * include the set of smallest destination components for each source
 * component. The result will not necessarily contain
 * n_components^2 - n_components number of elements because many components
 * will likely not be contained in the neighborhoods of 1-nns.
 * @tparam value_idx
 * @tparam value_t
 * @param[in] handle raft handle
 * @param[out] out output edge list containing nearest cross-component
 *             edges.
 * @param[in] X original (row-major) dense matrix for which knn graph should be constructed.
 * @param[in] orig_colors array containing component number for each row of X
 * @param[in] n_rows number of rows in X
 * @param[in] n_cols number of cols in X
 * @param[in] reduction_op reduction operation for computing nearest neighbors. The reduction
 * operation must have `gather` and `scatter` functions defined
 * @param[in] row_batch_size the batch size for computing nearest neighbors. This parameter controls
 * the number of samples for which the nearest neighbors are computed at once. Therefore, it affects
 * the memory consumption mainly by reducing the size of the adjacency matrix for masked nearest
 * neighbors computation
 * @param[in] col_batch_size the input data is sorted and 'unsorted' based on color. An additional
 * scratch space buffer of shape (n_rows, col_batch_size) is created for this. Usually, this
 * parameter affects the memory consumption more drastically than the row_batch_size with a marginal
 * increase in compute time as the col_batch_size is reduced
 * @param[in] metric distance metric
 */
template <typename value_idx, typename value_t, typename red_op>
void cross_component_nn(
  raft::resources const& handle,
  raft::sparse::COO<value_t, value_idx>& out,
  const value_t* X,
  const value_idx* orig_colors,
  value_idx n_rows,
  value_idx n_cols,
  red_op reduction_op,
  value_idx row_batch_size            = 0,
  value_idx col_batch_size            = 0,
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2SqrtExpanded)
{
  detail::cross_component_nn(handle,
                             out,
                             X,
                             orig_colors,
                             n_rows,
                             n_cols,
                             reduction_op,
                             row_batch_size,
                             col_batch_size,
                             metric);
}

/**
 * Connects the components of an otherwise unconnected knn graph, like the overload above, when
 * X is in host memory. X never has to fit in device memory: it is copied to the device in tiles.
 *
 * With samples_per_component = 0, the edges are the same as with X on device, up to ties, at a
 * cost of O(n_rows^2) distances. Otherwise the 1-nn of only up to samples_per_component rows of
 * each component is computed, then refined for n_refine_rounds rounds by using the neighbors
 * found as queries. That costs O(n_components * samples_per_component * n_rows) distances:
 * linear in n_rows, but also linear in the number of components, so a graph with thousands of
 * components costs many times more than one with tens. The edges join each component to
 * neighboring components through close, not necessarily closest, points.
 * @tparam value_idx
 * @tparam value_t
 * @param[in] handle raft handle
 * @param[out] out output edge list containing nearest cross-component
 *             edges.
 * @param[in] X original (row-major) dense matrix on host for which knn graph was constructed.
 * @param[in] orig_colors array containing component number for each row of X, on device
 * @param[in] reduction_op reduction operation for computing nearest neighbors
 * @param[in] samples_per_component number of rows of each component whose 1-nn is computed,
 * chosen with a fixed seed. 0 means all rows.
 * @param[in] n_refine_rounds number of rounds in which the nearest neighbors found become queries
 * @param[in] row_batch_size number of rows whose nearest neighbors are computed at once. X is
 * copied to the device ceil(n_queries / row_batch_size) times. 0 means all rows.
 * @param[in] candidate_batch_size number of rows of X they are compared against at once. Together
 * with row_batch_size, it sets the size of the distance tile on the device. 0 means all rows.
 * @param[in] metric distance metric
 */
template <typename value_idx, typename value_t, typename red_op>
void cross_component_nn(
  raft::resources const& handle,
  raft::sparse::COO<value_t, value_idx>& out,
  raft::host_matrix_view<const value_t, value_idx> X,
  const value_idx* orig_colors,
  red_op reduction_op,
  value_idx samples_per_component     = 0,
  int n_refine_rounds                 = 0,
  value_idx row_batch_size            = 0,
  value_idx candidate_batch_size      = 0,
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2SqrtExpanded)
{
  detail::cross_component_nn(handle,
                             out,
                             X,
                             orig_colors,
                             reduction_op,
                             samples_per_component,
                             n_refine_rounds,
                             row_batch_size,
                             candidate_batch_size,
                             metric);
}

};  // end namespace cuvs::sparse::neighbors
