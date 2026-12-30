/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "./detail/spectral_embedding_lanczos.cuh"
#include "./detail/spectral_embedding_laplacian.cuh"

namespace cuvs::preprocessing::spectral_embedding::detail {

template void transform_coo_raft<double, int>(
  raft::resources const&,
  params,
  raft::device_coo_matrix_view<double, int, int, int>,
  raft::device_matrix_view<double, int, raft::col_major>);
template void transform_coo_raft<double, int64_t>(
  raft::resources const&,
  params,
  raft::device_coo_matrix_view<double, int, int, int64_t>,
  raft::device_matrix_view<double, int, raft::col_major>);

template void compute_eigenpairs_coo<double, int>(
  raft::resources const&,
  params,
  const int,
  raft::device_coo_matrix_view<double, int, int, int>,
  raft::device_vector_view<double, int>,
  raft::device_matrix_view<double, int, raft::col_major>);
template void compute_eigenpairs_coo<double, int64_t>(
  raft::resources const&,
  params,
  const int,
  raft::device_coo_matrix_view<double, int, int, int64_t>,
  raft::device_vector_view<double, int>,
  raft::device_matrix_view<double, int, raft::col_major>);

}  // namespace cuvs::preprocessing::spectral_embedding::detail
