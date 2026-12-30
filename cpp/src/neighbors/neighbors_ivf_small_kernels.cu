/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/core/export.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace cuvs::neighbors::detail {
namespace {

__global__ void l2_exp_tile_epilogue_kernel(float* dist,
                                            const float* row_norms,
                                            const float* col_norms,
                                            int64_t row_off,
                                            int64_t col_off,
                                            int64_t total,
                                            int64_t n_cols,
                                            bool take_sqrt)
{
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) { return; }
  const int64_t row = row_off + (idx / n_cols);
  const int64_t col = col_off + (idx % n_cols);
  float val         = row_norms[row] + col_norms[col] - 2.0f * dist[idx];
  val               = val < 0.0f ? 0.0f : val;
  dist[idx]         = take_sqrt ? sqrtf(val) : val;
}

__global__ void cosine_tile_epilogue_kernel(float* dist,
                                            const float* row_norms,
                                            const float* col_norms,
                                            int64_t row_off,
                                            int64_t col_off,
                                            int64_t total,
                                            int64_t n_cols)
{
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) { return; }
  const int64_t row = row_off + (idx / n_cols);
  const int64_t col = col_off + (idx % n_cols);
  dist[idx]         = 1.0f - dist[idx] / (row_norms[row] * col_norms[col]);
}

__global__ void l2_scored_finalize_kernel(float* kept,
                                          const float* row_norms,
                                          int64_t row_off,
                                          int64_t total,
                                          int64_t current_k,
                                          bool take_sqrt)
{
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) { return; }
  float val = row_norms[row_off + idx / current_k] + kept[idx];
  val       = val < 0.0f ? 0.0f : val;
  kept[idx] = take_sqrt ? sqrtf(val) : val;
}

__global__ void apply_filter_mask_kernel(float* dist,
                                         const uint32_t* filter_bits,
                                         int64_t row_off,
                                         int64_t col_off,
                                         int64_t total,
                                         int64_t n_cols,
                                         int64_t filter_stride,
                                         float masked_distance)
{
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) { return; }
  const int64_t row      = row_off + (idx / n_cols);
  const int64_t col      = col_off + (idx % n_cols);
  const int64_t g_idx    = row * filter_stride + col;
  const int64_t item_idx = g_idx >> 5;
  const uint32_t bit_idx = static_cast<uint32_t>(g_idx & 31);
  if ((filter_bits[item_idx] & (uint32_t{1} << bit_idx)) == 0u) { dist[idx] = masked_distance; }
}

__global__ void scatter_tile_topk_kernel(const float* in_dist,
                                         const int64_t* in_idx,
                                         float* out_dist,
                                         int64_t* out_idx,
                                         int64_t total,
                                         int64_t current_k,
                                         int64_t out_cols,
                                         int64_t out_col_off,
                                         int64_t col_idx_off)
{
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) { return; }
  const int64_t row     = i / current_k;
  const int64_t col     = i % current_k;
  const int64_t out_pos = row * out_cols + out_col_off + col;
  out_dist[out_pos]     = in_dist[i];
  out_idx[out_pos]      = in_idx[i] + col_idx_off;
}

__global__ void fill_missing_neighbors_kernel(const float* in_dist,
                                              const int64_t* in_idx,
                                              float* out_dist,
                                              int64_t* out_idx,
                                              int64_t total,
                                              int64_t n_valid,
                                              int64_t k,
                                              float missing_distance)
{
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) { return; }
  const int64_t row = idx / k;
  const int64_t col = idx % k;
  if (col < n_valid) {
    out_dist[idx] = in_dist[row * n_valid + col];
    out_idx[idx]  = in_idx[row * n_valid + col];
  } else {
    out_dist[idx] = missing_distance;
    out_idx[idx]  = int64_t{-1};
  }
}

__global__ void epilogue_on_csr_kernel(float* __restrict__ compressed_C,
                                       const int64_t* __restrict__ rows,
                                       const int64_t* __restrict__ cols,
                                       const float* __restrict__ q_norms,
                                       const float* __restrict__ r_norms,
                                       int64_t nnz,
                                       int mode)
{
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= nnz) { return; }
  const float dot    = compressed_C[tid];
  const float q_norm = q_norms[rows[tid]];
  const float r_norm = r_norms[cols[tid]];
  if (mode == 0) {
    compressed_C[tid] = -2.0f * dot + q_norm + r_norm;
  } else if (mode == 1) {
    compressed_C[tid] = sqrtf(-2.0f * dot + q_norm + r_norm);
  } else {
    compressed_C[tid] = 1.0f - dot / (q_norm * r_norm);
  }
}

inline unsigned int grid_1d(int64_t n, int64_t block = 256)
{
  return static_cast<unsigned int>((n + block - 1) / block);
}

}  // namespace

CUVS_EXPORT cudaError_t bf_l2_exp_tile_epilogue(float* dist,
                                                const float* row_norms,
                                                const float* col_norms,
                                                int64_t row_off,
                                                int64_t col_off,
                                                int64_t n_rows,
                                                int64_t n_cols,
                                                bool take_sqrt,
                                                cudaStream_t stream)
{
  const int64_t total = n_rows * n_cols;
  if (total <= 0) { return cudaSuccess; }
  l2_exp_tile_epilogue_kernel<<<grid_1d(total), 256, 0, stream>>>(
    dist, row_norms, col_norms, row_off, col_off, total, n_cols, take_sqrt);
  return cudaPeekAtLastError();
}

CUVS_EXPORT cudaError_t bf_cosine_tile_epilogue(float* dist,
                                                const float* row_norms,
                                                const float* col_norms,
                                                int64_t row_off,
                                                int64_t col_off,
                                                int64_t n_rows,
                                                int64_t n_cols,
                                                cudaStream_t stream)
{
  const int64_t total = n_rows * n_cols;
  if (total <= 0) { return cudaSuccess; }
  cosine_tile_epilogue_kernel<<<grid_1d(total), 256, 0, stream>>>(
    dist, row_norms, col_norms, row_off, col_off, total, n_cols);
  return cudaPeekAtLastError();
}

CUVS_EXPORT cudaError_t bf_l2_scored_finalize(float* kept,
                                              const float* row_norms,
                                              int64_t row_off,
                                              int64_t n_rows,
                                              int64_t current_k,
                                              bool take_sqrt,
                                              cudaStream_t stream)
{
  const int64_t total = n_rows * current_k;
  if (total <= 0) { return cudaSuccess; }
  l2_scored_finalize_kernel<<<grid_1d(total), 256, 0, stream>>>(
    kept, row_norms, row_off, total, current_k, take_sqrt);
  return cudaPeekAtLastError();
}

CUVS_EXPORT cudaError_t bf_apply_filter_mask(float* dist,
                                             const uint32_t* filter_bits,
                                             int64_t row_off,
                                             int64_t col_off,
                                             int64_t n_rows,
                                             int64_t n_cols,
                                             int64_t filter_stride,
                                             float masked_distance,
                                             cudaStream_t stream)
{
  const int64_t total = n_rows * n_cols;
  if (total <= 0) { return cudaSuccess; }
  apply_filter_mask_kernel<<<grid_1d(total), 256, 0, stream>>>(
    dist, filter_bits, row_off, col_off, total, n_cols, filter_stride, masked_distance);
  return cudaPeekAtLastError();
}

CUVS_EXPORT cudaError_t bf_scatter_tile_topk(const float* in_dist,
                                             const int64_t* in_idx,
                                             float* out_dist,
                                             int64_t* out_idx,
                                             int64_t n_rows,
                                             int64_t current_k,
                                             int64_t out_cols,
                                             int64_t out_col_off,
                                             int64_t col_idx_off,
                                             cudaStream_t stream)
{
  const int64_t total = n_rows * current_k;
  if (total <= 0) { return cudaSuccess; }
  scatter_tile_topk_kernel<<<grid_1d(total), 256, 0, stream>>>(
    in_dist, in_idx, out_dist, out_idx, total, current_k, out_cols, out_col_off, col_idx_off);
  return cudaPeekAtLastError();
}

CUVS_EXPORT cudaError_t bf_fill_missing_neighbors(const float* in_dist,
                                                  const int64_t* in_idx,
                                                  float* out_dist,
                                                  int64_t* out_idx,
                                                  int64_t n_rows,
                                                  int64_t n_valid,
                                                  int64_t k,
                                                  float missing_distance,
                                                  cudaStream_t stream)
{
  const int64_t total = n_rows * k;
  if (total <= 0) { return cudaSuccess; }
  fill_missing_neighbors_kernel<<<grid_1d(total), 256, 0, stream>>>(
    in_dist, in_idx, out_dist, out_idx, total, n_valid, k, missing_distance);
  return cudaPeekAtLastError();
}

CUVS_EXPORT cudaError_t bf_epilogue_on_csr(float* compressed_C,
                                           int64_t nnz,
                                           const int64_t* rows,
                                           const int64_t* cols,
                                           const float* q_norms,
                                           const float* r_norms,
                                           int mode,
                                           cudaStream_t stream)
{
  if (nnz <= 0 || mode < 0 || mode > 2) { return cudaSuccess; }
  epilogue_on_csr_kernel<<<grid_1d(nnz), 256, 0, stream>>>(
    compressed_C, rows, cols, q_norms, r_norms, nnz, mode);
  return cudaPeekAtLastError();
}

}  // namespace cuvs::neighbors::detail
