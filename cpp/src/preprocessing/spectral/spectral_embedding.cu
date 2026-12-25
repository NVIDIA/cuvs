/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "./detail/spectral_embedding.cuh"

#include <cuvs/preprocessing/spectral_embedding.hpp>

#include <raft/core/copy.cuh>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>

#include <cstdint>
#include <limits>

namespace cuvs::preprocessing::spectral_embedding {

#define CUVS_INST_SPECTRAL_EMBEDDING(DataT)                                                 \
  void transform(raft::resources const& handle,                                             \
                 params config,                                                             \
                 raft::device_coo_matrix_view<DataT, int, int, int64_t> connectivity_graph, \
                 raft::device_matrix_view<DataT, int, raft::col_major> embedding)           \
  {                                                                                         \
    detail::transform<DataT, int64_t>(handle, config, connectivity_graph, embedding);       \
  }                                                                                         \
  void transform(raft::resources const& handle,                                             \
                 params config,                                                             \
                 raft::device_coo_matrix_view<DataT, int, int, int> connectivity_graph,     \
                 raft::device_matrix_view<DataT, int, raft::col_major> embedding)           \
  {                                                                                         \
    auto sv   = connectivity_graph.structure_view();                                        \
    auto sv64 = raft::make_device_coordinate_structure_view<int, int, int64_t>(             \
      sv.get_rows().data(),                                                                 \
      sv.get_cols().data(),                                                                 \
      sv.get_n_rows(),                                                                      \
      sv.get_n_cols(),                                                                      \
      static_cast<int64_t>(sv.get_nnz()));                                                  \
    auto graph64 = raft::make_device_coo_matrix_view<DataT, int, int, int64_t>(             \
      connectivity_graph.get_elements().data(), sv64);                                      \
    detail::transform<DataT, int64_t>(handle, config, graph64, embedding);                  \
  }

CUVS_INST_SPECTRAL_EMBEDDING(float);
CUVS_INST_SPECTRAL_EMBEDDING(double);

#undef CUVS_INST_SPECTRAL_EMBEDDING

// Non-template functions
void transform(raft::resources const& handle,
               params config,
               raft::device_matrix_view<float, int, raft::row_major> dataset,
               raft::device_matrix_view<float, int, raft::col_major> embedding)
{
  detail::transform(handle, config, dataset, embedding);
}

}  // namespace cuvs::preprocessing::spectral_embedding

namespace cuvs::preprocessing::spectral_embedding::helpers {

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

}  // namespace cuvs::preprocessing::spectral_embedding::helpers
