/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/preprocessing/spectral_embedding.hpp>

#include <raft/core/device_coo_matrix.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/map.cuh>
#include <raft/linalg/matrix_vector_op.cuh>
#include <raft/matrix/gather.cuh>
#include <raft/sparse/solver/lanczos.cuh>
#include <raft/sparse/solver/lanczos_types.hpp>

#include <algorithm>
#include <cstdint>
#include <optional>

namespace cuvs::preprocessing::spectral_embedding::detail {

template <typename DataT>
raft::device_coo_matrix<DataT, int, int, int64_t> create_laplacian_compiled(
  raft::resources const& handle,
  params spectral_embedding_config,
  raft::device_coo_matrix_view<DataT, int, int, int64_t> connectivity_graph,
  raft::device_vector_view<DataT, int> diagonal);

template <typename DataT, typename InSparseMatrixViewType>
void compute_eigenpairs(raft::resources const& handle,
                        params spectral_embedding_config,
                        const int n_samples,
                        InSparseMatrixViewType laplacian_view,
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

  // Match lanczos_solve_ritz's uint32_t matrix/vector index type to reuse its gather_kernel
  // instantiations instead of compiling a duplicate int-indexed set.
  const auto n_comp_u32 = static_cast<uint32_t>(config.n_components);
  auto col_indices      = raft::make_device_vector<int, uint32_t>(handle, n_comp_u32);

  raft::linalg::map_offset(
    handle, col_indices.view(), [n = config.n_components] __device__(uint32_t idx) -> int {
      return n - 1 - static_cast<int>(idx);
    });

  // Create row-major views of the column-major matrices (view re-interpretation, no data movement)
  auto eigenvectors_row_view = raft::make_device_matrix_view<DataT, uint32_t, raft::row_major>(
    eigenvectors.data_handle(),
    static_cast<uint32_t>(eigenvectors.extent(1)),
    static_cast<uint32_t>(eigenvectors.extent(0)));

  auto embedding_row_view = raft::make_device_matrix_view<DataT, uint32_t, raft::row_major>(
    embedding.data_handle(),
    static_cast<uint32_t>(embedding.extent(1)),
    static_cast<uint32_t>(embedding.extent(0)));

  raft::matrix::gather(handle,
                       raft::make_const_mdspan(eigenvectors_row_view),
                       raft::make_const_mdspan(col_indices.view()),
                       embedding_row_view);
}

template <typename DataT>
void transform_compiled(raft::resources const& handle,
                        params config,
                        raft::device_coo_matrix_view<DataT, int, int, int64_t> connectivity_graph,
                        raft::device_matrix_view<DataT, int, raft::col_major> embedding)
{
  const int n_samples = connectivity_graph.structure_view().get_n_rows();
  auto diagonal       = raft::make_device_vector<DataT, int>(handle, n_samples);

  auto laplacian =
    create_laplacian_compiled<DataT>(handle, config, connectivity_graph, diagonal.view());
  compute_eigenpairs<DataT>(
    handle, config, n_samples, laplacian.view(), diagonal.view(), embedding);
}

template <typename DataT>
void transform_compiled(raft::resources const& handle,
                        params config,
                        raft::device_coo_matrix_view<DataT, int, int, int> connectivity_graph,
                        raft::device_matrix_view<DataT, int, raft::col_major> embedding)
{
  auto sv   = connectivity_graph.structure_view();
  auto sv64 = raft::make_device_coordinate_structure_view<int, int, int64_t>(
    sv.get_rows().data(),
    sv.get_cols().data(),
    sv.get_n_rows(),
    sv.get_n_cols(),
    static_cast<int64_t>(sv.get_nnz()));
  auto graph64 = raft::make_device_coo_matrix_view<DataT, int, int, int64_t>(
    connectivity_graph.get_elements().data(), sv64);
  transform_compiled<DataT>(handle, config, graph64, embedding);
}

}  // namespace cuvs::preprocessing::spectral_embedding::detail
