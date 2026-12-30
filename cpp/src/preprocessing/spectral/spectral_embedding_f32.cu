/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "./detail/spectral_embedding_kernels.hpp"

#include <raft/core/device_coo_matrix.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/map.cuh>
#include <raft/matrix/init.cuh>
#include <raft/sparse/coo.hpp>
#include <raft/sparse/linalg/symmetrize.cuh>
#include <raft/sparse/op/filter.cuh>
#include <raft/sparse/op/sort.cuh>

#include <cstdint>

namespace cuvs::preprocessing::spectral_embedding::detail {

template <typename NNZType>
void symmetrize_knn_to_coo(raft::resources const& handle,
                           raft::device_matrix_view<const int64_t, int64_t> d_indices,
                           raft::device_matrix_view<float, int64_t> d_distances,
                           int n_samples,
                           int k_search,
                           raft::device_coo_matrix<float, int, int, NNZType>& connectivity_graph)
{
  const NNZType nnz = static_cast<NNZType>(n_samples) * k_search;
  auto stream       = raft::resource::get_cuda_stream(handle);

  auto knn_rows = raft::make_device_vector<int, NNZType>(handle, nnz);
  auto knn_cols = raft::make_device_vector<int, NNZType>(handle, nnz);

  raft::linalg::map(
    handle, knn_cols.view(), [] __device__(int64_t x) { return static_cast<int>(x); }, d_indices);

  raft::linalg::map_offset(handle, knn_rows.view(), [k_search] __device__(NNZType idx) -> int {
    return static_cast<int>(idx / k_search);
  });

  raft::matrix::fill(
    handle, raft::make_device_vector_view<float, NNZType>(d_distances.data_handle(), nnz), 1.0f);

  auto coo_matrix_view = raft::make_device_coo_matrix_view<const float, int, int, NNZType>(
    d_distances.data_handle(),
    raft::make_device_coordinate_structure_view<int, int, NNZType>(
      knn_rows.data_handle(), knn_cols.data_handle(), n_samples, n_samples, nnz));

  auto sym_coo1_matrix =
    raft::make_device_coo_matrix<float, int, int, NNZType>(handle, n_samples, n_samples);
  raft::sparse::linalg::coo_symmetrize<128, float, int, NNZType>(
    handle, coo_matrix_view, sym_coo1_matrix, [] __device__(int row, int col, float a, float b) {
      return 0.5f * (a + b);
    });

  raft::sparse::op::coo_sort<float, int, NNZType>(
    n_samples,
    n_samples,
    sym_coo1_matrix.structure_view().get_nnz(),
    sym_coo1_matrix.structure_view().get_rows().data(),
    sym_coo1_matrix.structure_view().get_cols().data(),
    sym_coo1_matrix.get_elements().data(),
    stream.get());

  raft::sparse::op::coo_remove_scalar<128, float, int, NNZType>(
    handle,
    raft::make_device_coo_matrix_view<const float, int, int, NNZType>(
      sym_coo1_matrix.get_elements().data(), sym_coo1_matrix.structure_view()),
    raft::make_host_scalar<float>(0.0f).view(),
    connectivity_graph);
}

template void symmetrize_knn_to_coo<int>(raft::resources const&,
                                         raft::device_matrix_view<const int64_t, int64_t>,
                                         raft::device_matrix_view<float, int64_t>,
                                         int,
                                         int,
                                         raft::device_coo_matrix<float, int, int, int>&);
template void symmetrize_knn_to_coo<int64_t>(raft::resources const&,
                                             raft::device_matrix_view<const int64_t, int64_t>,
                                             raft::device_matrix_view<float, int64_t>,
                                             int,
                                             int,
                                             raft::device_coo_matrix<float, int, int, int64_t>&);

}  // namespace cuvs::preprocessing::spectral_embedding::detail

#include "./detail/spectral_embedding_lanczos.cuh"
#include "./detail/spectral_embedding_laplacian.cuh"

namespace cuvs::preprocessing::spectral_embedding::detail {

template void transform_coo_raft<float, int>(raft::resources const&,
                                             params,
                                             raft::device_coo_matrix_view<float, int, int, int>,
                                             raft::device_matrix_view<float, int, raft::col_major>);
template void transform_coo_raft<float, int64_t>(
  raft::resources const&,
  params,
  raft::device_coo_matrix_view<float, int, int, int64_t>,
  raft::device_matrix_view<float, int, raft::col_major>);

template void compute_eigenpairs_coo<float, int>(
  raft::resources const&,
  params,
  const int,
  raft::device_coo_matrix_view<float, int, int, int>,
  raft::device_vector_view<float, int>,
  raft::device_matrix_view<float, int, raft::col_major>);
template void compute_eigenpairs_coo<float, int64_t>(
  raft::resources const&,
  params,
  const int,
  raft::device_coo_matrix_view<float, int, int, int64_t>,
  raft::device_vector_view<float, int>,
  raft::device_matrix_view<float, int, raft::col_major>);

}  // namespace cuvs::preprocessing::spectral_embedding::detail
