/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace cuvs::stats::detail {

template <typename T>
cudaError_t launch_cluster_sums(
  const T* distances, const int* labels, T* sums, int rows, int clusters, cudaStream_t stream);

template <typename T>
cudaError_t launch_scores(T* scores,
                          const T* sums,
                          const int* labels,
                          const T* counts,
                          int rows,
                          int clusters,
                          T* sum,
                          cudaStream_t stream);

template <typename T>
cudaError_t launch_fill_b(
  T* b, const int* y, int rows, int labels, const int* counts, cudaStream_t stream);

template <typename T>
cudaError_t launch_chunk(T* a,
                         T* b,
                         int row,
                         int col,
                         const int* y,
                         int labels,
                         const int* counts,
                         const T* distances,
                         int rows,
                         int cols,
                         cudaStream_t stream);

}  // namespace cuvs::stats::detail
