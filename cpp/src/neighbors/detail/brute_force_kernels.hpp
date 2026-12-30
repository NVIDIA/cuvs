/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/export.hpp>

#include <raft/core/device_csr_matrix.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resources.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::neighbors::detail {

CUVS_EXPORT cudaError_t bf_l2_exp_tile_epilogue(float* dist,
                                                const float* row_norms,
                                                const float* col_norms,
                                                int64_t row_off,
                                                int64_t col_off,
                                                int64_t n_rows,
                                                int64_t n_cols,
                                                bool take_sqrt,
                                                cudaStream_t stream);

CUVS_EXPORT cudaError_t bf_cosine_tile_epilogue(float* dist,
                                                const float* row_norms,
                                                const float* col_norms,
                                                int64_t row_off,
                                                int64_t col_off,
                                                int64_t n_rows,
                                                int64_t n_cols,
                                                cudaStream_t stream);

CUVS_EXPORT cudaError_t bf_l2_scored_finalize(float* kept,
                                              const float* row_norms,
                                              int64_t row_off,
                                              int64_t n_rows,
                                              int64_t current_k,
                                              bool take_sqrt,
                                              cudaStream_t stream);

CUVS_EXPORT cudaError_t bf_apply_filter_mask(float* dist,
                                             const uint32_t* filter_bits,
                                             int64_t row_off,
                                             int64_t col_off,
                                             int64_t n_rows,
                                             int64_t n_cols,
                                             int64_t filter_stride,
                                             float masked_distance,
                                             cudaStream_t stream);

CUVS_EXPORT cudaError_t bf_scatter_tile_topk(const float* in_dist,
                                             const int64_t* in_idx,
                                             float* out_dist,
                                             int64_t* out_idx,
                                             int64_t n_rows,
                                             int64_t current_k,
                                             int64_t out_cols,
                                             int64_t out_col_off,
                                             int64_t col_idx_off,
                                             cudaStream_t stream);

CUVS_EXPORT cudaError_t bf_fill_missing_neighbors(const float* in_dist,
                                                  const int64_t* in_idx,
                                                  float* out_dist,
                                                  int64_t* out_idx,
                                                  int64_t n_rows,
                                                  int64_t n_valid,
                                                  int64_t k,
                                                  float missing_distance,
                                                  cudaStream_t stream);

CUVS_EXPORT cudaError_t bf_pow_abs_inplace(float* dist, int64_t n, float p, cudaStream_t stream);

CUVS_EXPORT cudaError_t
bf_gather_f32(const float* src, const int64_t* idx, float* dst, int64_t n, cudaStream_t stream);

CUVS_EXPORT cudaError_t
bf_gather_i64(const int64_t* src, const int64_t* idx, int64_t* dst, int64_t n, cudaStream_t stream);

// mode: 0 = L2Expanded, 1 = L2SqrtExpanded, 2 = CosineExpanded
CUVS_EXPORT cudaError_t bf_epilogue_on_csr(float* compressed_C,
                                           int64_t nnz,
                                           const int64_t* rows,
                                           const int64_t* cols,
                                           const float* q_norms,
                                           const float* r_norms,
                                           int mode,
                                           cudaStream_t stream);

CUVS_EXPORT cudaError_t bf_transpose_half(raft::resources const& handle,
                                          const half* in,
                                          half* out,
                                          int64_t n_rows,
                                          int64_t n_cols,
                                          cudaStream_t stream);

CUVS_EXPORT void bf_masked_matmul_f32(
  raft::resources const& res,
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  raft::device_matrix_view<const float, int64_t, raft::row_major> dataset,
  const uint32_t* mask_bits,
  bool is_bitmap,
  raft::device_csr_matrix_view<float, int64_t, int64_t, int64_t> csr);

CUVS_EXPORT void bf_masked_matmul_f16(
  raft::resources const& res,
  raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
  raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
  const uint32_t* mask_bits,
  bool is_bitmap,
  raft::device_csr_matrix_view<float, int64_t, int64_t, int64_t> csr);

CUVS_EXPORT cudaError_t bf_csr_to_coo_i64(
  const int64_t* indptr, int64_t n_rows, int64_t* rows, int64_t nnz, cudaStream_t stream);

}  // namespace cuvs::neighbors::detail
