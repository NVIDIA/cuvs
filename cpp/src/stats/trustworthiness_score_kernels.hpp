/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace cuvs::stats::detail {

void sort_cols_per_row_f32(const float* in,
                           int* out,
                           int n_rows,
                           int n_columns,
                           bool& alloc_workspace,
                           void* workspace_ptr,
                           size_t& workspace_size,
                           cudaStream_t stream);

void launch_build_lookup_table(
  int* lookup_table, const int* X_ind, int n, int work, cudaStream_t stream);

void launch_compute_rank_i64(double* rank,
                             const int* lookup_table,
                             const int64_t* emb_ind,
                             int n,
                             int n_neighbors,
                             int work,
                             cudaStream_t stream);

}  // namespace cuvs::stats::detail
