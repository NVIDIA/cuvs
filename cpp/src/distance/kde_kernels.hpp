/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/distance/distance_type.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>

namespace cuvs::distance::detail {

template <typename T>
cudaError_t launch_kde_tiled(DistanceType metric,
                             const T* query,
                             const T* train,
                             const T* weights,
                             T* out_a,
                             T* out_b,
                             int n_query,
                             int n_train,
                             int d,
                             T bandwidth,
                             int kernel_code,
                             T metric_arg,
                             T log_norm,
                             int train_chunk,
                             int feat_tile,
                             int n_query_blocks,
                             int n_train_blocks,
                             int threads,
                             std::size_t smem_bytes,
                             cudaStream_t stream);

template <typename T>
cudaError_t launch_kde_reduce(const T* partial_max,
                              const T* partial_sum,
                              T* output,
                              int n_query,
                              int n_blocks,
                              T log_norm,
                              int n_query_blocks,
                              int threads,
                              cudaStream_t stream);

}  // namespace cuvs::distance::detail
