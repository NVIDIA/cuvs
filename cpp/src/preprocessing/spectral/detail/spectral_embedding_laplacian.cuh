/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "./spectral_embedding_kernels.hpp"

#include <raft/core/device_coo_matrix.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/map.cuh>
#include <raft/sparse/linalg/laplacian.cuh>

namespace cuvs::preprocessing::spectral_embedding::detail {

template <typename DataT, typename NNZType>
void compute_eigenpairs_coo(raft::resources const& handle,
                            params spectral_embedding_config,
                            const int n_samples,
                            raft::device_coo_matrix_view<DataT, int, int, NNZType> laplacian_view,
                            raft::device_vector_view<DataT, int> diagonal,
                            raft::device_matrix_view<DataT, int, raft::col_major> embedding);

template <typename DataT, typename NNZType>
void transform_coo_raft(raft::resources const& handle,
                        params spectral_embedding_config,
                        raft::device_coo_matrix_view<DataT, int, int, NNZType> connectivity_graph,
                        raft::device_matrix_view<DataT, int, raft::col_major> embedding)
{
  const int n_samples = connectivity_graph.structure_view().get_n_rows();
  auto diagonal       = raft::make_device_vector<DataT, int>(handle, n_samples);

  auto laplacian =
    spectral_embedding_config.norm_laplacian
      ? raft::sparse::linalg::laplacian_normalized(handle, connectivity_graph, diagonal.view())
      : raft::sparse::linalg::compute_graph_laplacian(handle, connectivity_graph);

  auto laplacian_elements_view = raft::make_device_vector_view<DataT>(
    laplacian.get_elements().data(), laplacian.structure_view().get_nnz());

  raft::linalg::map(
    handle,
    laplacian_elements_view,
    [] __device__(DataT x) { return -x; },
    raft::make_const_mdspan(laplacian_elements_view));

  compute_eigenpairs_coo<DataT, NNZType>(
    handle, spectral_embedding_config, n_samples, laplacian.view(), diagonal.view(), embedding);
}

}  // namespace cuvs::preprocessing::spectral_embedding::detail
