/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../neighbors/detail/knn_graph.cuh"
#include "detail/agglomerative.cuh"
#include "detail/single_linkage_i64_helpers.hpp"

#include <cuvs/cluster/agglomerative.hpp>
#include <cuvs/distance/distance.hpp>

#include <raft/core/copy.cuh>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/map.cuh>
#include <raft/sparse/convert/csr.cuh>
#include <raft/sparse/coo.hpp>
#include <raft/sparse/solver/mst.cuh>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace cuvs::cluster::agglomerative {

namespace {

RAFT_KERNEL fill_pairwise_indices_int_kernel(int* indices, size_t m, size_t nnz)
{
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= nnz) return;
  indices[tid] = static_cast<int>(tid % m);
}

RAFT_KERNEL set_pairwise_indptr_and_diag_int_kernel(int* indptr, float* data, int m)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i <= m) { indptr[i] = i * m; }
  if (i < m) { data[static_cast<size_t>(i) * m + i] = std::numeric_limits<float>::max(); }
}

template <typename DstT, typename SrcT>
RAFT_KERNEL cast_array_kernel(DstT* dst, const SrcT* src, size_t n)
{
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n) { dst[tid] = static_cast<DstT>(src[tid]); }
}

template <typename DstT, typename SrcT>
void launch_cast(DstT* dst, const SrcT* src, size_t n, cudaStream_t stream)
{
  if (n == 0) { return; }
  constexpr size_t tpb = 256;
  size_t blocks        = raft::ceildiv(n, tpb);
  cast_array_kernel<DstT, SrcT><<<blocks, tpb, 0, stream>>>(dst, src, n);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void merge_msts_int(raft::sparse::solver::Graph_COO<int, int, float>& coo1,
                    raft::sparse::solver::Graph_COO<int, int, float>& coo2,
                    cudaStream_t stream)
{
  int final_nnz = coo2.n_edges + coo1.n_edges;
  coo1.src.resize(final_nnz, stream);
  coo1.dst.resize(final_nnz, stream);
  coo1.weights.resize(final_nnz, stream);

  raft::copy_async(coo1.src.data() + coo1.n_edges, coo2.src.data(), coo2.n_edges, stream);
  raft::copy_async(coo1.dst.data() + coo1.n_edges, coo2.dst.data(), coo2.n_edges, stream);
  raft::copy_async(coo1.weights.data() + coo1.n_edges, coo2.weights.data(), coo2.n_edges, stream);

  coo1.n_edges = final_nnz;
}

void build_sorted_mst_int(raft::resources const& handle,
                          const float* X,
                          const int* indptr,
                          const int* indices,
                          const float* pw_dists,
                          size_t m,
                          size_t n,
                          int* mst_src,
                          int* mst_dst,
                          float* mst_weight,
                          size_t nnz,
                          int max_iter = 10)
{
  auto stream = raft::resource::get_cuda_stream(handle);

  rmm::device_uvector<int> color(m, stream);
  auto mst_coo = raft::sparse::solver::mst<int, int, float, double>(handle,
                                                                    indptr,
                                                                    indices,
                                                                    pw_dists,
                                                                    static_cast<int>(m),
                                                                    nnz,
                                                                    color.data(),
                                                                    stream.get(),
                                                                    false,
                                                                    true);

  rmm::device_uvector<int64_t> color64(m, stream);
  launch_cast(color64.data(), color.data(), m, stream.get());

  int iters        = 1;
  int n_components = detail::get_n_components_i64(color64.data(), m, stream.get());

  static constexpr size_t default_row_batch_size = 4096;
  static constexpr size_t default_col_batch_size = 16;

  while (n_components > 1 && iters < max_iter) {
    raft::sparse::COO<float, int64_t> connected_edges64(stream.get());
    detail::cross_component_nn_device_i64(
      handle,
      connected_edges64,
      X,
      color64.data(),
      static_cast<int64_t>(m),
      static_cast<int64_t>(n),
      static_cast<int64_t>(std::min(m, default_row_batch_size)),
      static_cast<int64_t>(std::min(n, default_col_batch_size)));

    rmm::device_uvector<int> conn_rows(connected_edges64.nnz, stream);
    rmm::device_uvector<int> conn_cols(connected_edges64.nnz, stream);
    launch_cast(conn_rows.data(), connected_edges64.rows(), connected_edges64.nnz, stream.get());
    launch_cast(conn_cols.data(), connected_edges64.cols(), connected_edges64.nnz, stream.get());

    rmm::device_uvector<int> indptr2(m + 1, stream);
    raft::sparse::convert::sorted_coo_to_csr(
      conn_rows.data(), connected_edges64.nnz, indptr2.data(), m + 1, stream.get());

    auto new_mst = raft::sparse::solver::mst<int, int, float, double>(handle,
                                                                      indptr2.data(),
                                                                      conn_cols.data(),
                                                                      connected_edges64.vals(),
                                                                      static_cast<int>(m),
                                                                      connected_edges64.nnz,
                                                                      color.data(),
                                                                      stream.get(),
                                                                      false,
                                                                      false);

    merge_msts_int(mst_coo, new_mst, stream.get());

    iters++;
    launch_cast(color64.data(), color.data(), m, stream.get());
    n_components = detail::get_n_components_i64(color64.data(), m, stream.get());
  }

  RAFT_EXPECTS(n_components == 1,
               "KNN graph could not be connected in %d iterations. "
               "Please verify that the input knn graph is generated from X "
               "(and the same distance metric used),"
               " or increase 'max_iter'",
               max_iter);

  const size_t n_edges = static_cast<size_t>(mst_coo.n_edges);
  rmm::device_uvector<int64_t> src64(n_edges, stream);
  rmm::device_uvector<int64_t> dst64(n_edges, stream);
  launch_cast(src64.data(), mst_coo.src.data(), n_edges, stream.get());
  launch_cast(dst64.data(), mst_coo.dst.data(), n_edges, stream.get());

  detail::sort_mst_edges_i64(handle, src64.data(), dst64.data(), mst_coo.weights.data(), n_edges);

  launch_cast(mst_src, src64.data(), n_edges, stream.get());
  launch_cast(mst_dst, dst64.data(), n_edges, stream.get());
  raft::copy_async(mst_weight, mst_coo.weights.data(), n_edges, stream.get());
}

}  // namespace

void single_linkage(raft::resources const& handle,
                    raft::device_matrix_view<const float, int, raft::row_major> X,
                    raft::device_matrix_view<int, int, raft::row_major> dendrogram,
                    raft::device_vector_view<int, int> labels,
                    cuvs::distance::DistanceType metric,
                    size_t n_clusters,
                    cuvs::cluster::agglomerative::Linkage linkage,
                    std::optional<int> c,
                    std::optional<raft::device_vector_view<float, int>> distances)
{
  size_t m    = X.extent(0);
  size_t n    = X.extent(1);
  auto stream = raft::resource::get_cuda_stream(handle);
  ASSERT(n_clusters <= m, "n_clusters must be less than or equal to the number of data points");

  int n_edges      = static_cast<int>(m - 1);
  auto mst_rows    = raft::make_device_vector<int, int>(handle, n_edges);
  auto mst_cols    = raft::make_device_vector<int, int>(handle, n_edges);
  auto mst_weights = raft::make_device_vector<float, int>(handle, n_edges);
  auto sizes       = raft::make_device_vector<int, int>(handle, n_edges);

  raft::device_vector_view<float, int> distances_view;
  auto distances_temp =
    raft::make_device_vector<float, int>(handle, distances.has_value() ? 0 : n_edges);
  if (distances.has_value()) {
    distances_view = distances.value();
  } else {
    distances_view = distances_temp.view();
  }

  int const_c = c.has_value() ? c.value() : DEFAULT_CONST_C;
  if (linkage == Linkage::KNN_GRAPH) {
    raft::sparse::COO<float, int> knn_graph_coo(stream.get());
    cuvs::neighbors::detail::knn_graph<int, float, size_t>(
      handle, X, metric, knn_graph_coo, const_c);

    auto rows_view =
      raft::make_device_vector_view<const int, int>(knn_graph_coo.rows(), knn_graph_coo.nnz);
    auto cols_view =
      raft::make_device_vector_view<const int, int>(knn_graph_coo.cols(), knn_graph_coo.nnz);
    auto vals_in_view =
      raft::make_device_vector_view<const float, int>(knn_graph_coo.vals(), knn_graph_coo.nnz);
    auto vals_out_view =
      raft::make_device_vector_view<float, int>(knn_graph_coo.vals(), knn_graph_coo.nnz);

    raft::linalg::map(
      handle,
      vals_out_view,
      [] __device__(const int row, const int col, const float val) {
        return row == col ? std::numeric_limits<float>::max() : val;
      },
      rows_view,
      cols_view,
      vals_in_view);

    rmm::device_uvector<int> indptr(m + 1, stream);
    raft::sparse::convert::sorted_coo_to_csr(
      knn_graph_coo.rows(), knn_graph_coo.nnz, indptr.data(), m + 1, stream.get());

    build_sorted_mst_int(handle,
                         X.data_handle(),
                         indptr.data(),
                         knn_graph_coo.cols(),
                         knn_graph_coo.vals(),
                         m,
                         n,
                         mst_rows.data_handle(),
                         mst_cols.data_handle(),
                         mst_weights.data_handle(),
                         knn_graph_coo.nnz);
  } else {
    size_t nnz = m * m;
    rmm::device_uvector<int> indptr(m + 1, stream);
    rmm::device_uvector<int> indices(nnz, stream);
    rmm::device_uvector<float> pw_dists(nnz, stream);

    size_t blocks = raft::ceildiv<size_t>(nnz, 256);
    fill_pairwise_indices_int_kernel<<<blocks, 256, 0, stream.get()>>>(indices.data(), m, nnz);
    RAFT_CUDA_TRY(cudaPeekAtLastError());

    auto pw_view = raft::make_device_matrix_view<float, int>(pw_dists.data(), m, m);
    cuvs::distance::pairwise_distance(handle, X, X, pw_view, metric);

    int diag_blocks = raft::ceildiv(static_cast<int>(m + 1), 256);
    set_pairwise_indptr_and_diag_int_kernel<<<diag_blocks, 256, 0, stream.get()>>>(
      indptr.data(), pw_dists.data(), static_cast<int>(m));
    RAFT_CUDA_TRY(cudaPeekAtLastError());

    build_sorted_mst_int(handle,
                         X.data_handle(),
                         indptr.data(),
                         indices.data(),
                         pw_dists.data(),
                         m,
                         n,
                         mst_rows.data_handle(),
                         mst_cols.data_handle(),
                         mst_weights.data_handle(),
                         nnz);
  }

  detail::build_dendrogram_host<int, float>(handle,
                                            mst_rows.data_handle(),
                                            mst_cols.data_handle(),
                                            mst_weights.data_handle(),
                                            static_cast<size_t>(n_edges),
                                            dendrogram.data_handle(),
                                            distances_view.data_handle(),
                                            sizes.data_handle());

  detail::extract_flattened_clusters(
    handle, labels.data_handle(), dendrogram.data_handle(), n_clusters, m);
}

}  // namespace cuvs::cluster::agglomerative
