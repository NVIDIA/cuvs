/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/cuda_fp16.hpp>
#include <cuvs/core/export.hpp>
#include <cuvs/distance/distance.hpp>
#include <raft/core/device_coo_matrix.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>

#include <cstdint>
#include <limits>

namespace CUVS_EXPORT cuvs {
namespace neighbors {
namespace epsilon_neighborhood {

/**
 * @defgroup epsilon_neighborhood_cpp_l2 Epsilon Neighborhood L2 Operations
 * @{
 */

/**
 * @brief Computes epsilon neighborhood for the given distance metric and ball size.
 * The epsilon neighbors is represented by a dense boolean adjacency matrix of size m * n and
 * an array of degrees for each vertex, which can be used as a compressed sparse row (CSR)
 * indptr array.
 *
 * Currently, only L2Unexpanded (L2-squared) distance metric is supported. Other metrics will
 * throw an exception.
 *
 * @code{.cpp}
 *  #include <cuvs/neighbors/epsilon_neighborhood.hpp>
 *  #include <raft/core/resources.hpp>
 *  #include <raft/core/device_mdarray.hpp>
 *  using namespace cuvs::neighbors;
 *  raft::resources handle;
 *  ...
 *  auto x = raft::make_device_matrix<float, int64_t>(handle, m, k);
 *  auto y = raft::make_device_matrix<float, int64_t>(handle, n, k);
 *  auto adj = raft::make_device_matrix<bool, int64_t>(handle, m, n);
 *  auto vd = raft::make_device_vector<int, int64_t>(handle, m + 1);
 *  epsilon_neighborhood::compute(handle, x.view(), y.view(), adj.view(), vd.view(),
 *                                eps, cuvs::distance::DistanceType::L2Unexpanded);
 * @endcode
 *
 * @tparam value_t   IO and math type
 * @tparam idx_t    Index type
 * @tparam matrix_idx_t matrix indexing type
 *
 * @param[in]  handle raft handle to manage library resources
 * @param[in]  x      first matrix [row-major] [on device] [dim = m x k]
 * @param[in]  y      second matrix [row-major] [on device] [dim = n x k]
 * @param[out] adj    adjacency matrix [row-major] [on device] [dim = m x n]
 * @param[out] vd     vertex degree array [on device] [len = m + 1]
 *                    `vd + m` stores the total number of edges in the adjacency
 *                    matrix. Pass a nullptr if you don't need this info.
 * @param[in]  eps    defines epsilon neighborhood radius (should be passed as
 *                    squared when using L2Unexpanded metric)
 * @param[in]  metric distance metric to use. Currently only L2Unexpanded is supported.
 */
template <typename value_t, typename idx_t, typename matrix_idx_t>
void compute(raft::resources const& handle,
             raft::device_matrix_view<const value_t, matrix_idx_t, raft::row_major> x,
             raft::device_matrix_view<const value_t, matrix_idx_t, raft::row_major> y,
             raft::device_matrix_view<bool, matrix_idx_t, raft::row_major> adj,
             raft::device_vector_view<idx_t, matrix_idx_t> vd,
             value_t eps,
             cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Unexpanded);

/**
 * @brief Computes the epsilon neighborhood of int8 vectors as a sparse adjacency matrix.
 *
 * The coordinate (COO) matrix `adj` holds one element (i, j) for every row j of `y` whose squared
 * L2 distance to row i of `x` is at most `eps`, ordered by i and then by j. The matrix is resized
 * to the number of neighbors found, so its memory grows with the neighborhoods instead of with
 * m * n; `max_neighbors` bounds it. Distances between int8 vectors are computed exactly.
 *
 * This overload requires a cuVS build with cuTile support and a GPU it has kernels for; it throws
 * otherwise.
 *
 * @code{.cpp}
 *  #include <cuvs/neighbors/epsilon_neighborhood.hpp>
 *  #include <raft/core/device_coo_matrix.hpp>
 *  #include <raft/core/device_mdarray.hpp>
 *  #include <raft/core/resources.hpp>
 *  using namespace cuvs::neighbors;
 *  raft::resources handle;
 *  ...
 *  auto x = raft::make_device_matrix<int8_t, int64_t>(handle, m, k);
 *  auto y = raft::make_device_matrix<int8_t, int64_t>(handle, n, k);
 *  auto adj = raft::make_device_coo_matrix<bool, int64_t, int64_t, int64_t>(handle, m, n);
 *  epsilon_neighborhood::compute(handle, x.view(), y.view(), adj, eps);
 *  // Row cols[e] of y is a neighbor of row rows[e] of x.
 *  auto rows = adj.structure_view().get_rows();
 *  auto cols = adj.structure_view().get_cols();
 * @endcode
 *
 * @param[in]  handle raft handle to manage library resources
 * @param[in]  x      first matrix [row-major] [on device] [dim = m x k]
 * @param[in]  y      second matrix [row-major] [on device] [dim = n x k]
 * @param[out] adj    sparsity-owning COO adjacency matrix [on device] [dim = m x n]; every stored
 *                    element is true
 * @param[in]  eps    defines epsilon neighborhood radius, as a squared L2 distance
 * @param[in]  metric distance metric to use. Only squared L2 (L2Expanded or L2Unexpanded) is
 *                    supported.
 * @param[in]  max_neighbors most neighbors to return. When more are found, `adj` is left with no
 *                    elements and only their number is returned.
 * @return the number of neighbors found
 */
int64_t compute(raft::resources const& handle,
                raft::device_matrix_view<const int8_t, int64_t, raft::row_major> x,
                raft::device_matrix_view<const int8_t, int64_t, raft::row_major> y,
                raft::device_coo_matrix<bool, int64_t, int64_t, int64_t>& adj,
                float eps,
                cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded,
                int64_t max_neighbors               = std::numeric_limits<int64_t>::max());

/**
 * @brief Computes the epsilon neighborhood of half-precision vectors as a sparse adjacency matrix.
 *
 * As the int8 overload, except that distances are computed in single precision as
 * `|x|^2 + |y|^2 - 2 <x, y>`. Their rounding error grows with the squared norms of the two rows,
 * so a pair whose distance differs from `eps` by less than that error may fall on either side of
 * it; this includes close pairs of rows with large norms.
 *
 * @param[in]  handle raft handle to manage library resources
 * @param[in]  x      first matrix [row-major] [on device] [dim = m x k]
 * @param[in]  y      second matrix [row-major] [on device] [dim = n x k]
 * @param[out] adj    sparsity-owning COO adjacency matrix [on device] [dim = m x n]; every stored
 *                    element is true
 * @param[in]  eps    defines epsilon neighborhood radius, as a squared L2 distance
 * @param[in]  metric distance metric to use. Only squared L2 (L2Expanded or L2Unexpanded) is
 *                    supported.
 * @param[in]  max_neighbors most neighbors to return. When more are found, `adj` is left with no
 *                    elements and only their number is returned.
 * @return the number of neighbors found
 */
int64_t compute(raft::resources const& handle,
                raft::device_matrix_view<const half, int64_t, raft::row_major> x,
                raft::device_matrix_view<const half, int64_t, raft::row_major> y,
                raft::device_coo_matrix<bool, int64_t, int64_t, int64_t>& adj,
                float eps,
                cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded,
                int64_t max_neighbors               = std::numeric_limits<int64_t>::max());

/**
 * @brief Computes the epsilon neighborhood of int8 vectors with one radius per row of `x`.
 *
 * As the single-radius int8 overload, except that row i of `x` keeps the rows of `y` whose squared
 * L2 distance to it is at most `eps[i]`. A row whose radius is negative or NaN has no neighbors.
 *
 * @param[in]  handle raft handle to manage library resources
 * @param[in]  x      first matrix [row-major] [on device] [dim = m x k]
 * @param[in]  y      second matrix [row-major] [on device] [dim = n x k]
 * @param[out] adj    sparsity-owning COO adjacency matrix [on device] [dim = m x n]; every stored
 *                    element is true
 * @param[in]  eps    epsilon neighborhood radius of each row of `x`, as a squared L2 distance
 *                    [on device] [len = m]
 * @param[in]  metric distance metric to use. Only squared L2 (L2Expanded or L2Unexpanded) is
 *                    supported.
 * @param[in]  max_neighbors most neighbors to return. When more are found, `adj` is left with no
 *                    elements and only their number is returned.
 * @return the number of neighbors found
 */
int64_t compute(raft::resources const& handle,
                raft::device_matrix_view<const int8_t, int64_t, raft::row_major> x,
                raft::device_matrix_view<const int8_t, int64_t, raft::row_major> y,
                raft::device_coo_matrix<bool, int64_t, int64_t, int64_t>& adj,
                raft::device_vector_view<const float, int64_t> eps,
                cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded,
                int64_t max_neighbors               = std::numeric_limits<int64_t>::max());

/**
 * @brief Computes the epsilon neighborhood of half-precision vectors with one radius per row of
 * `x`.
 *
 * As the single-radius half-precision overload, except that row i of `x` keeps the rows of `y`
 * whose squared L2 distance to it is at most `eps[i]`. A row whose radius is NaN has no neighbors.
 *
 * @param[in]  handle raft handle to manage library resources
 * @param[in]  x      first matrix [row-major] [on device] [dim = m x k]
 * @param[in]  y      second matrix [row-major] [on device] [dim = n x k]
 * @param[out] adj    sparsity-owning COO adjacency matrix [on device] [dim = m x n]; every stored
 *                    element is true
 * @param[in]  eps    epsilon neighborhood radius of each row of `x`, as a squared L2 distance
 *                    [on device] [len = m]
 * @param[in]  metric distance metric to use. Only squared L2 (L2Expanded or L2Unexpanded) is
 *                    supported.
 * @param[in]  max_neighbors most neighbors to return. When more are found, `adj` is left with no
 *                    elements and only their number is returned.
 * @return the number of neighbors found
 */
int64_t compute(raft::resources const& handle,
                raft::device_matrix_view<const half, int64_t, raft::row_major> x,
                raft::device_matrix_view<const half, int64_t, raft::row_major> y,
                raft::device_coo_matrix<bool, int64_t, int64_t, int64_t>& adj,
                raft::device_vector_view<const float, int64_t> eps,
                cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded,
                int64_t max_neighbors               = std::numeric_limits<int64_t>::max());

/** @} */  // end group epsilon_neighborhood_cpp_l2

}  // namespace epsilon_neighborhood
}  // namespace neighbors
}  // namespace CUVS_EXPORT cuvs
