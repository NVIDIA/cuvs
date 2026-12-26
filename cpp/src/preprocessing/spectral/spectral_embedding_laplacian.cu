/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "./detail/laplacian.cuh"

#include <cuvs/preprocessing/spectral_embedding.hpp>

#include <raft/core/copy.cuh>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>

#include <cstdint>
#include <limits>

namespace cuvs::preprocessing::spectral_embedding {

namespace detail {

template <typename DataT>
raft::device_coo_matrix<DataT, int, int, int64_t> create_laplacian_compiled(
  raft::resources const& handle,
  params spectral_embedding_config,
  raft::device_coo_matrix_view<DataT, int, int, int64_t> connectivity_graph,
  raft::device_vector_view<DataT, int> diagonal)
{
  return create_laplacian<DataT, raft::device_coo_matrix<DataT, int, int, int64_t>>(
    handle, spectral_embedding_config, connectivity_graph, diagonal);
}

template raft::device_coo_matrix<float, int, int, int64_t> create_laplacian_compiled<float>(
  raft::resources const& handle,
  params spectral_embedding_config,
  raft::device_coo_matrix_view<float, int, int, int64_t> connectivity_graph,
  raft::device_vector_view<float, int> diagonal);

template raft::device_coo_matrix<double, int, int, int64_t> create_laplacian_compiled<double>(
  raft::resources const& handle,
  params spectral_embedding_config,
  raft::device_coo_matrix_view<double, int, int, int64_t> connectivity_graph,
  raft::device_vector_view<double, int> diagonal);

}  // namespace detail

void transform(raft::resources const& handle,
               params config,
               raft::device_matrix_view<float, int, raft::row_major> dataset,
               raft::device_matrix_view<float, int, raft::col_major> embedding)
{
  const int n_samples = dataset.extent(0);
  auto sym_coo_matrix =
    raft::make_device_coo_matrix<float, int, int, int64_t>(handle, n_samples, n_samples);
  detail::create_connectivity_graph<int64_t>(handle, config, dataset, sym_coo_matrix);
  transform(handle, config, sym_coo_matrix.view(), embedding);
}

namespace helpers {

void create_connectivity_graph(raft::resources const& handle,
                               params spectral_embedding_config,
                               raft::device_matrix_view<float, int, raft::row_major> dataset,
                               raft::device_coo_matrix<float, int, int, int>& connectivity_graph)
{
  const int n_samples = dataset.extent(0);
  auto graph64 =
    raft::make_device_coo_matrix<float, int, int, int64_t>(handle, n_samples, n_samples);
  detail::create_connectivity_graph<int64_t>(handle, spectral_embedding_config, dataset, graph64);

  const auto nnz64 = graph64.structure_view().get_nnz();
  RAFT_EXPECTS(nnz64 <= static_cast<int64_t>(std::numeric_limits<int>::max()),
               "Connectivity graph nnz exceeds int range");
  connectivity_graph.initialize_sparsity(static_cast<int>(nnz64));
  auto stream = raft::resource::get_cuda_stream(handle);
  raft::copy(connectivity_graph.structure_view().get_rows().data(),
             graph64.structure_view().get_rows().data(),
             static_cast<size_t>(nnz64),
             stream);
  raft::copy(connectivity_graph.structure_view().get_cols().data(),
             graph64.structure_view().get_cols().data(),
             static_cast<size_t>(nnz64),
             stream);
  raft::copy(connectivity_graph.get_elements().data(),
             graph64.get_elements().data(),
             static_cast<size_t>(nnz64),
             stream);
}

}  // namespace helpers

}  // namespace cuvs::preprocessing::spectral_embedding
