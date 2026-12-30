/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/preprocessing/spectral_embedding.hpp>
#include <raft/core/device_coo_matrix.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resources.hpp>

#include <cstdint>

namespace cuvs::preprocessing::spectral_embedding::detail {

template <typename NNZType>
void symmetrize_knn_to_coo(raft::resources const& handle,
                           raft::device_matrix_view<const int64_t, int64_t> d_indices,
                           raft::device_matrix_view<float, int64_t> d_distances,
                           int n_samples,
                           int k_search,
                           raft::device_coo_matrix<float, int, int, NNZType>& connectivity_graph);

template <typename DataT, typename NNZType>
void transform_coo_raft(raft::resources const& handle,
                        params spectral_embedding_config,
                        raft::device_coo_matrix_view<DataT, int, int, NNZType> connectivity_graph,
                        raft::device_matrix_view<DataT, int, raft::col_major> embedding);

}  // namespace cuvs::preprocessing::spectral_embedding::detail
