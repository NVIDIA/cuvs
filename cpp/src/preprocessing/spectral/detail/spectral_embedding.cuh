/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "./eigenpairs.cuh"
#include "./laplacian.cuh"

namespace cuvs::preprocessing::spectral_embedding::detail {

template <typename DataT, typename NNZType>
void transform(raft::resources const& handle,
               params spectral_embedding_config,
               raft::device_coo_matrix_view<DataT, int, int, NNZType> connectivity_graph,
               raft::device_matrix_view<DataT, int, raft::col_major> embedding)
{
  const int n_samples = connectivity_graph.structure_view().get_n_rows();
  auto diagonal       = raft::make_device_vector<DataT, int>(handle, n_samples);

  auto laplacian = create_laplacian<DataT, raft::device_coo_matrix<DataT, int, int, NNZType>>(
    handle, spectral_embedding_config, connectivity_graph, diagonal.view());
  compute_eigenpairs(
    handle, spectral_embedding_config, n_samples, laplacian.view(), diagonal.view(), embedding);
}

inline void transform(raft::resources const& handle,
                      params spectral_embedding_config,
                      raft::device_matrix_view<float, int, raft::row_major> dataset,
                      raft::device_matrix_view<float, int, raft::col_major> embedding)
{
  const int n_samples = dataset.extent(0);

  auto sym_coo_matrix =
    raft::make_device_coo_matrix<float, int, int, int64_t>(handle, n_samples, n_samples);
  auto diagonal = raft::make_device_vector<float, int>(handle, n_samples);

  create_connectivity_graph<int64_t>(handle, spectral_embedding_config, dataset, sym_coo_matrix);
  auto laplacian = create_laplacian<float, raft::device_coo_matrix<float, int, int, int64_t>>(
    handle, spectral_embedding_config, sym_coo_matrix.view(), diagonal.view());
  compute_eigenpairs<float>(
    handle, spectral_embedding_config, n_samples, laplacian.view(), diagonal.view(), embedding);
}

}  // namespace cuvs::preprocessing::spectral_embedding::detail
