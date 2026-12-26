/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../neighbors/detail/knn_graph.cuh"
#include "mst.cuh"

#include <cuvs/cluster/agglomerative.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/all_neighbors.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/mdspan.hpp>
#include <raft/core/mdspan_types.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/linalg/map.cuh>
#include <raft/sparse/convert/csr.cuh>
#include <raft/sparse/coo.hpp>
#include <raft/sparse/linalg/symmetrize.cuh>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cstddef>
#include <limits>
#include <optional>
#include <type_traits>

namespace cuvs::cluster::agglomerative::detail {

template <typename value_idx>
RAFT_KERNEL fill_pairwise_indices_kernel(value_idx* indices, size_t m, size_t nnz)
{
  value_idx tid = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (tid >= static_cast<value_idx>(nnz)) return;
  indices[tid] = tid % static_cast<value_idx>(m);
}

template <typename value_idx, typename value_t>
RAFT_KERNEL set_pairwise_indptr_and_diag_kernel(value_idx* indptr, value_t* data, value_idx m)
{
  value_idx i = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (i <= m) { indptr[i] = i * m; }
  if (i < m) { data[static_cast<size_t>(i) * m + i] = std::numeric_limits<value_t>::max(); }
}

template <typename value_idx, typename value_t>
struct self_loop_max_op {
  __device__ value_t operator()(const value_idx row, const value_idx col, const value_t val) const
  {
    return row == col ? std::numeric_limits<value_t>::max() : val;
  }
};

template <typename value_t, typename value_idx, typename nnz_t>
void build_mr_linkage_from_knn(
  raft::resources const& handle,
  const value_t* X_ptr,
  size_t m,
  size_t n,
  bool data_on_device,
  value_idx min_samples,
  cuvs::distance::DistanceType metric,
  raft::device_matrix<value_idx, value_idx> inds,
  raft::device_matrix<value_t, value_idx> dists,
  raft::device_vector_view<value_t, value_idx> core_dists,
  raft::device_coo_matrix_view<value_t, value_idx, value_idx, nnz_t> out_mst,
  raft::device_matrix_view<value_idx, value_idx> out_dendrogram,
  raft::device_vector_view<value_t, value_idx> out_distances,
  raft::device_vector_view<value_idx, value_idx> out_sizes)
{
  auto stream = raft::resource::get_cuda_stream(handle);

  {  // scope to drop mr_coo and mr_indptr early
    raft::sparse::COO<value_t, value_idx, nnz_t> mr_coo(stream.get(), min_samples * m * 2);

    {  // scope to drop inds, dists, coo_rows early
      auto inds_local  = std::move(inds);
      auto dists_local = std::move(dists);
      auto coo_rows    = raft::make_device_vector<value_idx, value_idx>(handle, min_samples * m);
      raft::linalg::map_offset(handle, coo_rows.view(), raft::div_const_op<value_idx>(min_samples));

      raft::sparse::linalg::symmetrize(handle,
                                       coo_rows.data_handle(),
                                       inds_local.data_handle(),
                                       dists_local.data_handle(),
                                       static_cast<value_idx>(m),
                                       static_cast<value_idx>(m),
                                       static_cast<nnz_t>(min_samples * m),
                                       mr_coo);
    }

    auto mr_indptr = raft::make_device_vector<value_idx, value_idx>(handle, m + 1);
    raft::sparse::convert::sorted_coo_to_csr(
      mr_coo.rows(), mr_coo.nnz, mr_indptr.data_handle(), m + 1, stream.get());

    auto rows_view =
      raft::make_device_vector_view<const value_idx, nnz_t>(mr_coo.rows(), mr_coo.nnz);
    auto cols_view =
      raft::make_device_vector_view<const value_idx, nnz_t>(mr_coo.cols(), mr_coo.nnz);
    auto vals_in_view =
      raft::make_device_vector_view<const value_t, nnz_t>(mr_coo.vals(), mr_coo.nnz);
    auto vals_out_view = raft::make_device_vector_view<value_t, nnz_t>(mr_coo.vals(), mr_coo.nnz);

    raft::linalg::map(handle,
                      vals_out_view,
                      self_loop_max_op<value_idx, value_t>{},
                      rows_view,
                      cols_view,
                      vals_in_view);

    rmm::device_uvector<value_idx> color(m, stream);
    using MrRedOp =
      cuvs::sparse::neighbors::MutualReachabilityFixConnectivitiesRedOp<value_idx, value_t>;
    MrRedOp reduction_op(core_dists.data_handle(), m);

    if (data_on_device) {
      detail::build_sorted_mst<value_idx, value_t, MrRedOp, true, false>(
        handle,
        X_ptr,
        mr_indptr.data_handle(),
        mr_coo.cols(),
        mr_coo.vals(),
        m,
        n,
        out_mst.structure_view().get_rows().data(),
        out_mst.structure_view().get_cols().data(),
        out_mst.get_elements().data(),
        color.data(),
        mr_coo.nnz,
        reduction_op,
        metric,
        10);
    } else {
      detail::build_sorted_mst<value_idx, value_t, MrRedOp, false, true>(
        handle,
        X_ptr,
        mr_indptr.data_handle(),
        mr_coo.cols(),
        mr_coo.vals(),
        m,
        n,
        out_mst.structure_view().get_rows().data(),
        out_mst.structure_view().get_cols().data(),
        out_mst.get_elements().data(),
        color.data(),
        mr_coo.nnz,
        reduction_op,
        metric,
        10);
    }
  }  // scope to drop mr_coo and mr_indptr early

  size_t n_edges = m - 1;
  auto mst_sv    = out_mst.structure_view();
  cuvs::cluster::agglomerative::helpers::build_dendrogram(
    handle,
    raft::make_device_vector_view<const value_idx, value_idx>(mst_sv.get_rows().data(), n_edges),
    raft::make_device_vector_view<const value_idx, value_idx>(mst_sv.get_cols().data(), n_edges),
    raft::make_device_vector_view<const value_t, value_idx>(out_mst.get_elements().data(), n_edges),
    out_dendrogram,
    out_distances,
    out_sizes);
}

template <typename value_t   = float,
          typename value_idx = int,
          typename nnz_t     = size_t,
          typename Accessor  = raft::device_accessor<cuda::std::default_accessor<value_t>>>
void build_mr_linkage(
  raft::resources const& handle,
  raft::mdspan<const value_t, raft::matrix_extent<value_idx>, raft::row_major, Accessor> X,
  value_idx min_samples,
  float alpha,
  cuvs::distance::DistanceType metric,
  raft::device_vector_view<value_t, value_idx> core_dists,
  raft::device_coo_matrix_view<value_t, value_idx, value_idx, nnz_t> out_mst,
  raft::device_matrix_view<value_idx, value_idx> out_dendrogram,
  raft::device_vector_view<value_t, value_idx> out_distances,
  raft::device_vector_view<value_idx, value_idx> out_sizes,
  cuvs::neighbors::all_neighbors::all_neighbors_params all_neighbors_p)
{
  size_t m = X.extent(0);
  size_t n = X.extent(1);

  auto inds  = raft::make_device_matrix<value_idx, value_idx>(handle, m, min_samples);
  auto dists = raft::make_device_matrix<value_t, value_idx>(handle, m, min_samples);

  if (all_neighbors_p.metric != metric) {
    RAFT_LOG_WARN("Setting all neighbors metric to given metric for build_mr_linkage");
    all_neighbors_p.metric = metric;
  }
  cuvs::neighbors::all_neighbors::build(
    handle, all_neighbors_p, X, inds.view(), dists.view(), core_dists, alpha);

  constexpr bool data_on_device = std::is_same_v<
    Accessor,
    typename raft::device_matrix_view<const value_t, value_idx, raft::row_major>::accessor_type>;

  build_mr_linkage_from_knn<value_t, value_idx, nnz_t>(handle,
                                                       X.data_handle(),
                                                       m,
                                                       n,
                                                       data_on_device,
                                                       min_samples,
                                                       metric,
                                                       std::move(inds),
                                                       std::move(dists),
                                                       core_dists,
                                                       out_mst,
                                                       out_dendrogram,
                                                       out_distances,
                                                       out_sizes);
}

template <typename value_t, typename value_idx, typename nnz_t, Linkage dist_type>
void build_dist_mst(raft::resources const& handle,
                    raft::device_matrix_view<const value_t, value_idx, raft::row_major> X,
                    int c,
                    cuvs::distance::DistanceType metric,
                    raft::device_coo_matrix_view<value_t, value_idx, value_idx, nnz_t> out_mst)
{
  size_t m    = X.extent(0);
  size_t n    = X.extent(1);
  auto stream = raft::resource::get_cuda_stream(handle);

  rmm::device_uvector<value_idx> color(m, stream);
  using DistRedOp = cuvs::sparse::neighbors::FixConnectivitiesRedOp<value_idx, value_t>;
  DistRedOp op(static_cast<value_idx>(m));

  if constexpr (dist_type == Linkage::KNN_GRAPH) {
    raft::sparse::COO<value_t, value_idx> knn_graph_coo(stream.get());
    cuvs::neighbors::detail::knn_graph<value_idx, value_t, size_t>(
      handle, X, metric, knn_graph_coo, c);

    auto rows_view = raft::make_device_vector_view<const value_idx, value_idx>(knn_graph_coo.rows(),
                                                                               knn_graph_coo.nnz);
    auto cols_view = raft::make_device_vector_view<const value_idx, value_idx>(knn_graph_coo.cols(),
                                                                               knn_graph_coo.nnz);
    auto vals_in_view = raft::make_device_vector_view<const value_t, value_idx>(
      knn_graph_coo.vals(), knn_graph_coo.nnz);
    auto vals_out_view =
      raft::make_device_vector_view<value_t, value_idx>(knn_graph_coo.vals(), knn_graph_coo.nnz);

    raft::linalg::map(handle,
                      vals_out_view,
                      self_loop_max_op<value_idx, value_t>{},
                      rows_view,
                      cols_view,
                      vals_in_view);

    rmm::device_uvector<value_idx> indptr(m + 1, stream);
    raft::sparse::convert::sorted_coo_to_csr(
      knn_graph_coo.rows(), knn_graph_coo.nnz, indptr.data(), m + 1, stream.get());

    detail::build_sorted_mst<value_idx, value_t, DistRedOp, true, false>(
      handle,
      X.data_handle(),
      indptr.data(),
      knn_graph_coo.cols(),
      knn_graph_coo.vals(),
      m,
      n,
      out_mst.structure_view().get_rows().data(),
      out_mst.structure_view().get_cols().data(),
      out_mst.get_elements().data(),
      color.data(),
      knn_graph_coo.nnz,
      op,
      metric);
  } else {
    size_t nnz = m * m;
    rmm::device_uvector<value_idx> indptr(m + 1, stream);
    rmm::device_uvector<value_idx> indices(nnz, stream);
    rmm::device_uvector<value_t> pw_dists(nnz, stream);

    value_idx blocks = raft::ceildiv(static_cast<value_idx>(nnz), static_cast<value_idx>(256));
    fill_pairwise_indices_kernel<value_idx>
      <<<blocks, 256, 0, stream.get()>>>(indices.data(), m, nnz);
    RAFT_CUDA_TRY(cudaPeekAtLastError());

    auto pw_view = raft::make_device_matrix_view<value_t, value_idx>(pw_dists.data(), m, m);
    cuvs::distance::pairwise_distance(handle, X, X, pw_view, metric);

    value_idx diag_blocks =
      raft::ceildiv(static_cast<value_idx>(m + 1), static_cast<value_idx>(256));
    set_pairwise_indptr_and_diag_kernel<value_idx, value_t><<<diag_blocks, 256, 0, stream.get()>>>(
      indptr.data(), pw_dists.data(), static_cast<value_idx>(m));
    RAFT_CUDA_TRY(cudaPeekAtLastError());

    detail::build_sorted_mst<value_idx, value_t, DistRedOp, true, false>(
      handle,
      X.data_handle(),
      indptr.data(),
      indices.data(),
      pw_dists.data(),
      m,
      n,
      out_mst.structure_view().get_rows().data(),
      out_mst.structure_view().get_cols().data(),
      out_mst.get_elements().data(),
      color.data(),
      nnz,
      op,
      metric);
  }
}

};  // namespace cuvs::cluster::agglomerative::detail
