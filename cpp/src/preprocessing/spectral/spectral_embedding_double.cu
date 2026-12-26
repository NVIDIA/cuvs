/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "./detail/eigenpairs.cuh"

#include <cuvs/preprocessing/spectral_embedding.hpp>

#include <cstdint>

namespace cuvs::preprocessing::spectral_embedding {

void transform(raft::resources const& handle,
               params config,
               raft::device_coo_matrix_view<double, int, int, int64_t> connectivity_graph,
               raft::device_matrix_view<double, int, raft::col_major> embedding)
{
  detail::transform_compiled<double>(handle, config, connectivity_graph, embedding);
}

void transform(raft::resources const& handle,
               params config,
               raft::device_coo_matrix_view<double, int, int, int> connectivity_graph,
               raft::device_matrix_view<double, int, raft::col_major> embedding)
{
  detail::transform_compiled<double>(handle, config, connectivity_graph, embedding);
}

}  // namespace cuvs::preprocessing::spectral_embedding
