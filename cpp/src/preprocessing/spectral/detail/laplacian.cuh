/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/neighbors/all_neighbors.hpp>
#include <cuvs/preprocessing/spectral_embedding.hpp>

#include <raft/core/device_coo_matrix.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/map.cuh>
#include <raft/sparse/linalg/laplacian.cuh>
#include <raft/sparse/op/sort.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cstdint>

namespace cuvs::preprocessing::spectral_embedding::detail {

template <typename DataT, typename OutSparseMatrixType, typename InSparseMatrixViewType>
OutSparseMatrixType create_laplacian(raft::resources const& handle,
                                     params spectral_embedding_config,
                                     InSparseMatrixViewType sparse_matrix_view,
                                     raft::device_vector_view<DataT, int> diagonal)
{
  auto laplacian =
    spectral_embedding_config.norm_laplacian
      ? raft::sparse::linalg::laplacian_normalized(handle, sparse_matrix_view, diagonal)
      : raft::sparse::linalg::compute_graph_laplacian(handle, sparse_matrix_view);

  auto laplacian_elements_view = raft::make_device_vector_view<DataT>(
    laplacian.get_elements().data(), laplacian.structure_view().get_nnz());

  raft::linalg::map(
    handle,
    laplacian_elements_view,
    [] __device__(DataT x) { return -x; },
    raft::make_const_mdspan(laplacian_elements_view));

  return laplacian;
}

template <int TPB_X = 128>
RAFT_KERNEL symmetrize_knn_count_kernel(const int64_t* __restrict__ indices,
                                        int n_samples,
                                        int k_search,
                                        int* __restrict__ row_counts,
                                        unsigned long long* __restrict__ total_nnz)
{
  int row                     = blockIdx.x * TPB_X + threadIdx.x;
  unsigned long long my_count = 0;

  if (row < n_samples) {
    const int64_t row_base = static_cast<int64_t>(row) * k_search;
    for (int j = 0; j < k_search; ++j) {
      int col                = static_cast<int>(indices[row_base + j]);
      const int64_t col_base = static_cast<int64_t>(col) * k_search;
      bool found             = false;
      for (int t = 0; t < k_search; ++t) {
        if (static_cast<int>(indices[col_base + t]) == row) {
          found = true;
          break;
        }
      }
      my_count += found ? 1ULL : 2ULL;
    }
    row_counts[row] = static_cast<int>(my_count);
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    my_count += __shfl_down_sync(0xffffffffu, my_count, offset);
  }
  if ((threadIdx.x & 31) == 0 && my_count > 0) { atomicAdd(total_nnz, my_count); }
}

template <int TPB_X = 128>
RAFT_KERNEL symmetrize_knn_write_kernel(const int64_t* __restrict__ indices,
                                        int n_samples,
                                        int k_search,
                                        const int* __restrict__ row_counts,
                                        unsigned long long* __restrict__ write_offset,
                                        int* __restrict__ out_rows,
                                        int* __restrict__ out_cols,
                                        float* __restrict__ out_vals)
{
  int row = blockIdx.x * TPB_X + threadIdx.x;
  if (row >= n_samples) { return; }

  int count = row_counts[row];
  if (count == 0) { return; }

  unsigned long long pos = atomicAdd(write_offset, static_cast<unsigned long long>(count));
  const int64_t row_base = static_cast<int64_t>(row) * k_search;
  for (int j = 0; j < k_search; ++j) {
    int col                = static_cast<int>(indices[row_base + j]);
    const int64_t col_base = static_cast<int64_t>(col) * k_search;
    bool found             = false;
    for (int t = 0; t < k_search; ++t) {
      if (static_cast<int>(indices[col_base + t]) == row) {
        found = true;
        break;
      }
    }
    if (!found) {
      out_rows[pos] = col;
      out_cols[pos] = row;
      out_vals[pos] = 0.5f;
      ++pos;
      out_rows[pos] = row;
      out_cols[pos] = col;
      out_vals[pos] = 0.5f;
      ++pos;
    } else {
      out_rows[pos] = row;
      out_cols[pos] = col;
      out_vals[pos] = 1.0f;
      ++pos;
    }
  }
}

template <typename NNZType>
void create_connectivity_graph(
  raft::resources const& handle,
  cuvs::preprocessing::spectral_embedding::params spectral_embedding_config,
  raft::device_matrix_view<float, int, raft::row_major> dataset,
  raft::device_coo_matrix<float, int, int, NNZType>& connectivity_graph)
{
  const int n_samples = dataset.extent(0);
  const int k_search  = spectral_embedding_config.n_neighbors;

  auto stream = raft::resource::get_cuda_stream(handle);

  auto d_indices   = raft::make_device_matrix<int64_t, int64_t>(handle, n_samples, k_search);
  auto d_distances = raft::make_device_matrix<float, int64_t>(handle, n_samples, k_search);

  cuvs::neighbors::all_neighbors::all_neighbors_params all_neighbors_params{
    .graph_build_params =
      cuvs::neighbors::graph_build_params::brute_force_params{
        .build_params = {{.metric = cuvs::distance::DistanceType::L2SqrtExpanded}}},
    .metric = cuvs::distance::DistanceType::L2SqrtExpanded};
  cuvs::neighbors::all_neighbors::build(handle,
                                        all_neighbors_params,
                                        raft::make_const_mdspan(dataset),
                                        d_indices.view(),
                                        d_distances.view());

  if (n_samples == 0 || k_search == 0) {
    connectivity_graph.initialize_sparsity(static_cast<NNZType>(0));
    return;
  }

  // Symmetrize the unweighted k-NN graph (weights 1.0f, average 0.5f*(a+b)) directly into
  // exact-sized COO buffers so coo_sort runs on out_nnz without zero-padding or coo_remove_scalar.
  constexpr int tpb = 128;
  const int blocks  = raft::ceildiv(n_samples, tpb);

  rmm::device_uvector<int> row_counts(n_samples, stream);
  rmm::device_scalar<unsigned long long> d_total_nnz(stream);
  d_total_nnz.set_value_to_zero_async(stream);

  symmetrize_knn_count_kernel<tpb><<<blocks, tpb, 0, stream.get()>>>(
    d_indices.data_handle(), n_samples, k_search, row_counts.data(), d_total_nnz.data());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  unsigned long long h_total_nnz = d_total_nnz.value(stream);
  connectivity_graph.initialize_sparsity(static_cast<NNZType>(h_total_nnz));

  if (h_total_nnz == 0) { return; }

  d_total_nnz.set_value_to_zero_async(stream);
  auto out_sv   = connectivity_graph.structure_view();
  auto out_rows = out_sv.get_rows().data();
  auto out_cols = out_sv.get_cols().data();
  auto out_vals = connectivity_graph.get_elements().data();

  symmetrize_knn_write_kernel<tpb><<<blocks, tpb, 0, stream.get()>>>(d_indices.data_handle(),
                                                                     n_samples,
                                                                     k_search,
                                                                     row_counts.data(),
                                                                     d_total_nnz.data(),
                                                                     out_rows,
                                                                     out_cols,
                                                                     out_vals);
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  raft::sparse::op::coo_sort<float, int, NNZType>(n_samples,
                                                  n_samples,
                                                  static_cast<NNZType>(h_total_nnz),
                                                  out_rows,
                                                  out_cols,
                                                  out_vals,
                                                  stream.get());
}

}  // namespace cuvs::preprocessing::spectral_embedding::detail
