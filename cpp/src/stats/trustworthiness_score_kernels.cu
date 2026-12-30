/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trustworthiness_score_kernels.hpp"

#include <raft/matrix/col_wise_sort.cuh>
#include <raft/util/device_atomics.cuh>

#include <cstdint>
#include <cuda_runtime.h>

namespace cuvs::stats::detail {
namespace {

constexpr int kRankBlock = 512;

__global__ void build_lookup_table_kernel(int* __restrict__ lookup_table,
                                          const int* __restrict__ X_ind,
                                          int n,
                                          int work)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= work) { return; }

  const int sample_idx                 = i / n;
  const int nn_idx                     = i % n;
  const int idx                        = X_ind[i];
  lookup_table[(sample_idx * n) + idx] = nn_idx;
}

__global__ void compute_rank_i64_kernel(double* __restrict__ rank,
                                        const int* __restrict__ lookup_table,
                                        const int64_t* __restrict__ emb_ind,
                                        int n,
                                        int n_neighbors,
                                        int work)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= work) { return; }

  const int sample_idx     = i / n_neighbors;
  const int64_t emb_nn_ind = emb_ind[i];
  const int r              = lookup_table[(sample_idx * n) + emb_nn_ind];
  const int tmp            = r - n_neighbors + 1;
  if (tmp > 0) { raft::myAtomicAdd<double>(rank, tmp); }
}

}  // namespace

void sort_cols_per_row_f32(const float* in,
                           int* out,
                           int n_rows,
                           int n_columns,
                           bool& alloc_workspace,
                           void* workspace_ptr,
                           size_t& workspace_size,
                           cudaStream_t stream)
{
  raft::matrix::sort_cols_per_row<float, int>(
    in, out, n_rows, n_columns, alloc_workspace, workspace_ptr, workspace_size, stream);
}

void launch_build_lookup_table(
  int* lookup_table, const int* X_ind, int n, int work, cudaStream_t stream)
{
  if (work <= 0) { return; }
  const int blocks = (work + kRankBlock - 1) / kRankBlock;
  build_lookup_table_kernel<<<blocks, kRankBlock, 0, stream>>>(lookup_table, X_ind, n, work);
}

void launch_compute_rank_i64(double* rank,
                             const int* lookup_table,
                             const int64_t* emb_ind,
                             int n,
                             int n_neighbors,
                             int work,
                             cudaStream_t stream)
{
  if (work <= 0) { return; }
  const int blocks = (work + kRankBlock - 1) / kRankBlock;
  compute_rank_i64_kernel<<<blocks, kRankBlock, 0, stream>>>(
    rank, lookup_table, emb_ind, n, n_neighbors, work);
}

}  // namespace cuvs::stats::detail
