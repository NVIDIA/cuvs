/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../sparse/neighbors/cross_component_nn.cuh"
#include "raft/core/device_mdspan.hpp"
#include "raft/core/operators.hpp"
#include <cuvs/distance/distance.hpp>
#include <raft/core/memory_type.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/sparse/op/sort.cuh>
#include <raft/sparse/solver/mst.cuh>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda/std/tuple>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>

namespace cuvs::cluster::agglomerative::detail {

/**
 * Order MST edges by weight and then by a canonical representation of their endpoints.
 *
 * RAFT's MST contract does not prescribe the order of the returned COO edges. The host
 * dendrogram builder, however, is order-sensitive for edges with equal weights. Keep weight as
 * the primary key and provide a deterministic order inside each equal-weight bucket.
 */
struct mst_edge_less {
  template <typename Tuple1, typename Tuple2>
  __host__ __device__ bool operator()(Tuple1 const& lhs, Tuple2 const& rhs) const
  {
    auto const lhs_weight = cuda::std::get<2>(lhs);
    auto const rhs_weight = cuda::std::get<2>(rhs);
    if (lhs_weight < rhs_weight) return true;
    if (lhs_weight > rhs_weight) return false;

    auto const lhs_src = cuda::std::get<0>(lhs);
    auto const lhs_dst = cuda::std::get<1>(lhs);
    auto const rhs_src = cuda::std::get<0>(rhs);
    auto const rhs_dst = cuda::std::get<1>(rhs);

    auto const lhs_lo = lhs_src < lhs_dst ? lhs_src : lhs_dst;
    auto const lhs_hi = lhs_src < lhs_dst ? lhs_dst : lhs_src;
    auto const rhs_lo = rhs_src < rhs_dst ? rhs_src : rhs_dst;
    auto const rhs_hi = rhs_src < rhs_dst ? rhs_dst : rhs_src;

    if (lhs_lo < rhs_lo) return true;
    if (lhs_lo > rhs_lo) return false;
    if (lhs_hi < rhs_hi) return true;
    if (lhs_hi > rhs_hi) return false;
    if (lhs_src < rhs_src) return true;
    if (lhs_src > rhs_src) return false;
    return lhs_dst < rhs_dst;
  }
};

template <typename value_idx, typename value_t>
void sort_mst_edges(
  raft::resources const& handle, value_idx* src, value_idx* dst, value_t* weights, size_t n_edges)
{
  auto first = thrust::make_zip_iterator(cuda::std::make_tuple(src, dst, weights));
  thrust::sort(raft::resource::get_thrust_policy(handle), first, first + n_edges, mst_edge_less{});
}

template <typename value_idx, typename value_t>
void merge_msts(raft::sparse::solver::Graph_COO<value_idx, value_idx, value_t>& coo1,
                raft::sparse::solver::Graph_COO<value_idx, value_idx, value_t>& coo2,
                cudaStream_t stream)
{
  /** Add edges to existing mst **/
  int final_nnz = coo2.n_edges + coo1.n_edges;

  coo1.src.resize(final_nnz, stream);
  coo1.dst.resize(final_nnz, stream);
  coo1.weights.resize(final_nnz, stream);

  /**
   * Construct final edge list
   */
  raft::copy_async(coo1.src.data() + coo1.n_edges, coo2.src.data(), coo2.n_edges, stream);
  raft::copy_async(coo1.dst.data() + coo1.n_edges, coo2.dst.data(), coo2.n_edges, stream);
  raft::copy_async(coo1.weights.data() + coo1.n_edges, coo2.weights.data(), coo2.n_edges, stream);

  coo1.n_edges = final_nnz;
}

/**
 * Add the minimum spanning forest of the given cross-component edges to an existing forest.
 * @tparam value_idx index type
 * @tparam value_t floating-point value type
 * @param[in] handle raft handle
 * @param[in] connected_edges symmetric edge list of nearest cross-component edges
 * @param[inout] msf edge list containing the mst result
 * @param[in] m number of rows in X
 * @param[inout] color the color labels array returned from the mst invocation
 */
template <typename value_idx, typename value_t>
void merge_connecting_edges(raft::resources const& handle,
                            raft::sparse::COO<value_t, value_idx>& connected_edges,
                            raft::sparse::solver::Graph_COO<value_idx, value_idx, value_t>& msf,
                            size_t m,
                            value_idx* color)
{
  auto stream = raft::resource::get_cuda_stream(handle);

  rmm::device_uvector<value_idx> indptr2(m + 1, stream);
  raft::sparse::convert::sorted_coo_to_csr(
    connected_edges.rows(), connected_edges.nnz, indptr2.data(), m + 1, stream.get());

  // On the second call, we hand the MST the original colors
  // and the new set of edges and let it restart the optimization process
  auto new_mst =
    raft::sparse::solver::mst<value_idx, value_idx, value_t, double>(handle,
                                                                     indptr2.data(),
                                                                     connected_edges.cols(),
                                                                     connected_edges.vals(),
                                                                     m,
                                                                     connected_edges.nnz,
                                                                     color,
                                                                     stream.get(),
                                                                     false,
                                                                     false);

  merge_msts<value_idx, value_t>(msf, new_mst, stream.get());
}

/**
 * Connect an unconnected knn graph (one in which mst returns an msf). The
 * device buffers underlying the Graph_COO object are modified in-place.
 * @tparam value_idx index type
 * @tparam value_t floating-point value type
 * @param[in] handle raft handle
 * @param[in] X original dense data on device memory from which knn graph was constructed
 * @param[inout] msf edge list containing the mst result
 * @param[in] m number of rows in X
 * @param[in] n number of columns in X
 * @param[inout] color the color labels array returned from the mst invocation
 * @return updated MST edge list
 */
template <typename value_idx, typename value_t, typename red_op>
void connect_knn_graph(
  raft::resources const& handle,
  raft::device_matrix_view<const value_t, value_idx> X,
  raft::sparse::solver::Graph_COO<value_idx, value_idx, value_t>& msf,
  size_t m,
  size_t n,
  value_idx* color,
  red_op reduction_op,
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2SqrtExpanded)
{
  auto stream = raft::resource::get_cuda_stream(handle);

  raft::sparse::COO<value_t, value_idx> connected_edges(stream.get());

  // default row and column batch sizes are chosen for computing cross component nearest neighbors.
  // Reference: PR #1445
  static constexpr size_t default_row_batch_size = 4096;
  static constexpr size_t default_col_batch_size = 16;

  cuvs::sparse::neighbors::cross_component_nn<value_idx, value_t>(handle,
                                                                  connected_edges,
                                                                  X.data_handle(),
                                                                  color,
                                                                  m,
                                                                  n,
                                                                  reduction_op,
                                                                  min(m, default_row_batch_size),
                                                                  min(n, default_col_batch_size));

  merge_connecting_edges(handle, connected_edges, msf, m, color);
}

/**
 * Connect an unconnected knn graph (one in which mst returns an msf). The
 * device buffers underlying the Graph_COO object are modified in-place.
 *
 * Each component is joined to its nearest components through close points: the
 * nearest neighbors in other components of a sample of its points, refined by using
 * the neighbors found as queries (see the host overload of cross_component_nn).
 * X does not have to fit in device memory, it is copied to the device in tiles.
 * @tparam value_idx index type
 * @tparam value_t floating-point value type
 * @param[in] handle raft handle
 * @param[in] X original dense data on host memory from which knn graph was constructed
 * @param[inout] msf edge list containing the mst result
 * @param[in] m number of rows in X
 * @param[in] n number of columns in X
 * @param[inout] color the color labels array returned from the mst invocation
 * @return updated MST edge list
 */
template <typename value_idx, typename value_t, typename red_op = raft::identity_op>
void connect_knn_graph(
  raft::resources const& handle,
  raft::host_matrix_view<const value_t, value_idx> X,
  raft::sparse::solver::Graph_COO<value_idx, value_idx, value_t>& msf,
  size_t m,
  size_t n,
  value_idx* color,
  red_op reduction_op                 = red_op{},
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2SqrtExpanded)
{
  using namespace cuvs::sparse::neighbors;
  static_assert(
    std::is_same_v<red_op, raft::identity_op> ||
      std::is_same_v<red_op, MutualReachabilityFixConnectivitiesRedOp<value_idx, value_t>> ||
      std::is_same_v<red_op, FixConnectivitiesRedOp<value_idx, value_t>>,
    "reduction_op must be identity_op, MutualReachabilityFixConnectivitiesRedOp, or "
    "FixConnectivitiesRedOp");

  auto stream = raft::resource::get_cuda_stream(handle);

  raft::sparse::COO<value_t, value_idx> connected_edges(stream.get());

  // X is copied to the device once per row batch, so a large row batch means fewer copies.
  // Together with the candidate batch, it sets the size of the distance tile on the device
  // (8192 x 8192 floats = 256 MiB).
  static constexpr value_idx row_batch_size       = 8192;
  static constexpr value_idx candidate_batch_size = 8192;
  // Computing the 1-nn of every row costs O(m^2) distances, too slow for data that does not fit
  // on the device. Sampled rows of each component, refined by a few rounds of the neighbors they
  // find, cost O(n_components * samples * m) and gave the same labels as all rows on HDBSCAN
  // benchmarks, including components whose closest points are rarely sampled. The cost grows
  // with the number of components: at m = 2M x 32, it added 0.7 s to the fit with 20 components
  // and 52 s with 2000. The all-pairs join with X on device took 175 s, whatever the number.
  static constexpr value_idx samples_per_component = 256;
  static constexpr int n_refine_rounds             = 3;

  cuvs::sparse::neighbors::cross_component_nn<value_idx, value_t>(handle,
                                                                  connected_edges,
                                                                  X,
                                                                  color,
                                                                  reduction_op,
                                                                  samples_per_component,
                                                                  n_refine_rounds,
                                                                  row_batch_size,
                                                                  candidate_batch_size,
                                                                  metric);

  merge_connecting_edges(handle, connected_edges, msf, m, color);
}

/**
 * Constructs an MST and sorts the resulting edges in ascending
 * order by their weight.
 *
 * Hierarchical clustering heavily relies upon the ordering
 * and vertices returned in the MST. If the result of the
 * MST was actually a minimum-spanning forest, the CSR
 * being passed into the MST is not connected. In such a
 * case, this graph will be connected by performing a
 * KNN across the components.
 * @tparam value_idx
 * @tparam value_t
 * @param[in] handle raft handle
 * @param[in] X dataset residing on host or device memory
 * @param[in] indptr CSR indptr of connectivities graph
 * @param[in] indices CSR indices array of connectivities graph
 * @param[in] pw_dists CSR weights array of connectivities graph
 * @param[in] m number of rows in X / src vertices in connectivities graph
 * @param[in] n number of columns in X
 * @param[out] mst_src output src edges
 * @param[out] mst_dst output dst edges
 * @param[out] mst_weight output weights (distances)
 * @param[in] max_iter maximum iterations to run knn graph connection. This
 *  argument is really just a safeguard against the potential for infinite loops.
 */
template <typename value_idx, typename value_t, typename red_op>
void build_sorted_mst(
  raft::resources const& handle,
  const value_t* X,
  const value_idx* indptr,
  const value_idx* indices,
  const value_t* pw_dists,
  size_t m,
  size_t n,
  value_idx* mst_src,
  value_idx* mst_dst,
  value_t* mst_weight,
  value_idx* color,
  size_t nnz,
  red_op reduction_op,
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2SqrtExpanded,
  int max_iter                        = 10)
{
  auto stream = raft::resource::get_cuda_stream(handle);

  // We want to have MST initialize colors on first call.
  auto mst_coo = raft::sparse::solver::mst<value_idx, value_idx, value_t, double>(
    handle, indptr, indices, pw_dists, (value_idx)m, nnz, color, stream.get(), false, true);

  int iters        = 1;
  int n_components = cuvs::sparse::neighbors::get_n_components(color, m, stream.get());

  // Pinned memory is reachable by the GPU, but keeps taking the host path.
  auto const x_type   = raft::get_pointer_memory_info(X).type;
  bool data_on_device = x_type == raft::memory_type::device || x_type == raft::memory_type::managed;

  while (n_components > 1 && iters < max_iter) {
    if (data_on_device) {
      connect_knn_graph<value_idx, value_t>(
        handle,
        raft::make_device_matrix_view<const value_t, value_idx>(X, m, n),
        mst_coo,
        m,
        n,
        color,
        reduction_op);
    } else {
      connect_knn_graph<value_idx, value_t>(
        handle,
        raft::make_host_matrix_view<const value_t, value_idx>(X, m, n),
        mst_coo,
        m,
        n,
        color,
        reduction_op,
        metric);
    }

    iters++;

    n_components = cuvs::sparse::neighbors::get_n_components(color, m, stream.get());
  }

  /**
   * The `max_iter` argument was introduced only to prevent the potential for an infinite loop.
   * Ideally the log2(n) guarantees of the MST should be enough to connect KNN graphs with a
   * massive number of data samples in very few iterations. If it does not, there are 3 likely
   * reasons why (in order of their likelihood):
   * 1. There is a bug in this code somewhere
   * 2. Either the given KNN graph wasn't generated from X or the same metric is not being used
   *    to generate the 1-nn (currently only L2SqrtExpanded is supported).
   * 3. max_iter was not large enough to connect the graph (less likely).
   *
   * Note that a KNN graph generated from 50 random isotropic balls (with significant overlap)
   * was able to be connected in a single iteration.
   */
  RAFT_EXPECTS(n_components == 1,
               "KNN graph could not be connected in %d iterations. "
               "Please verify that the input knn graph is generated from X "
               "(and the same distance metric used),"
               " or increase 'max_iter'",
               max_iter);

  sort_mst_edges(
    handle, mst_coo.src.data(), mst_coo.dst.data(), mst_coo.weights.data(), mst_coo.n_edges);

  raft::copy_async(mst_src, mst_coo.src.data(), mst_coo.n_edges, stream.get());
  raft::copy_async(mst_dst, mst_coo.dst.data(), mst_coo.n_edges, stream.get());
  raft::copy_async(mst_weight, mst_coo.weights.data(), mst_coo.n_edges, stream.get());
}

};  // namespace  cuvs::cluster::agglomerative::detail
