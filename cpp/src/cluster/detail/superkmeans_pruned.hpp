/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/resources.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::cluster::kmeans::detail::superkmeans {

inline constexpr int64_t kPrunedAlignment     = 16;
inline constexpr int64_t kPrunedFilterCopyDim = 256;
inline constexpr int64_t kPrunedMaxPairRows   = (1LL << 22) - 1;

bool pruned_is_available(int64_t dim);
int64_t pruned_filter_tile_m();

template <typename T>
std::size_t pruned_workspace_size(int64_t n_rows, int64_t row_batch_size);

template <typename T>
void pruned_squared_norms_half(
  const raft::resources& handle, const T* data, int64_t n_rows, int64_t dim, float* norms_out);

template <typename T>
void pruned_distance_to_assigned(const raft::resources& handle,
                                 const T* X,
                                 int64_t n_rows,
                                 const float* centroids,
                                 int64_t dim,
                                 const uint32_t* labels,
                                 float* dist_out);

template <typename T>
void pruned_assign_top_1_nn(const raft::resources& handle,
                            uint32_t* labels,
                            const T* X,
                            const T* kernel_centroids,
                            const half* filter_centroids,
                            const float* row_norms,
                            const float* centroid_norms,
                            int64_t n_rows,
                            int64_t n_clusters,
                            int64_t dim,
                            int64_t row_batch_size,
                            char* workspace,
                            std::size_t workspace_size);

// Lean pure-CUDA replacements for SuperKMeans's 4 RAFT map/reduce calls
void launch_update_nonempty_centroids(float* centroids,
                                      const float* new_centroids,
                                      const uint32_t* cluster_sizes,
                                      int64_t n_clusters,
                                      int64_t dim,
                                      cudaStream_t stream);

void launch_copy_centroid_prefix_to_half(const float* centroids,
                                         half* filter_centroids,
                                         int64_t n_clusters,
                                         int64_t dim,
                                         int64_t filter_dim,
                                         bool copy_prefix,
                                         cudaStream_t stream);

void launch_cast_half_to_float(const half* src, float* dst, int64_t n, cudaStream_t stream);

void launch_sum_f32_to_scalar(const float* in, int64_t n, float* out_scalar, cudaStream_t stream);

}  // namespace cuvs::cluster::kmeans::detail::superkmeans
