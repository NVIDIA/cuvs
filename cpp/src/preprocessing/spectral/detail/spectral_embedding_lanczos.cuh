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
#include <raft/linalg/matrix_vector_op.cuh>
#include <raft/matrix/gather.cuh>
#include <raft/sparse/solver/lanczos.cuh>
#include <raft/sparse/solver/lanczos_types.hpp>

#include <algorithm>
#include <optional>

namespace cuvs::preprocessing::spectral_embedding::detail {

template <typename DataT, typename NNZType>
void compute_eigenpairs_coo(raft::resources const& handle,
                            params spectral_embedding_config,
                            const int n_samples,
                            raft::device_coo_matrix_view<DataT, int, int, NNZType> laplacian_view,
                            raft::device_vector_view<DataT, int> diagonal,
                            raft::device_matrix_view<DataT, int, raft::col_major> embedding)
{
  auto config           = raft::sparse::solver::lanczos_solver_config<DataT>();
  config.n_components   = spectral_embedding_config.n_components;
  config.max_iterations = 10 * n_samples;
  RAFT_EXPECTS(n_samples - config.n_components > 0,
               "Please set `ncv` to a value in (0, n_samples)");
  config.ncv = std::min(n_samples - config.n_components, std::max(2 * config.n_components + 1, 20));
  config.tolerance = spectral_embedding_config.tolerance;
  config.which     = raft::sparse::solver::LANCZOS_WHICH::LA;
  config.seed      = spectral_embedding_config.seed;

  auto eigenvalues =
    raft::make_device_vector<DataT, int, raft::col_major>(handle, config.n_components);
  auto eigenvectors =
    raft::make_device_matrix<DataT, int, raft::col_major>(handle, n_samples, config.n_components);

  raft::sparse::solver::lanczos_compute_eigenpairs<int, DataT>(
    handle, config, laplacian_view, std::nullopt, eigenvalues.view(), eigenvectors.view());

  if (spectral_embedding_config.norm_laplacian) {
    raft::linalg::matrix_vector_op<raft::Apply::ALONG_COLUMNS>(
      handle,
      raft::make_const_mdspan(eigenvectors.view()),
      raft::make_const_mdspan(diagonal),
      eigenvectors.view(),
      [] __device__(DataT elem, DataT diag) { return elem / diag; });
  }

  config.n_components =
    spectral_embedding_config.drop_first ? config.n_components - 1 : config.n_components;
  auto col_indices = raft::make_device_vector<int>(handle, config.n_components);

  raft::linalg::map_offset(handle,
                           col_indices.view(),
                           [n = config.n_components] __device__(int idx) { return n - 1 - idx; });

  auto eigenvectors_row_view = raft::make_device_matrix_view<DataT, int, raft::row_major>(
    eigenvectors.data_handle(), eigenvectors.extent(1), eigenvectors.extent(0));

  auto embedding_row_view = raft::make_device_matrix_view<DataT, int, raft::row_major>(
    embedding.data_handle(), embedding.extent(1), embedding.extent(0));

  raft::matrix::gather<DataT, int, int>(handle,
                                        raft::make_const_mdspan(eigenvectors_row_view),
                                        raft::make_const_mdspan(col_indices.view()),
                                        embedding_row_view);
}

}  // namespace cuvs::preprocessing::spectral_embedding::detail
