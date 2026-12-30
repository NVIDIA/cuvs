/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/export.hpp>
#include <raft/core/resources.hpp>
#include <raft/random/rng_state.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::cluster::kmeans::detail {

CUVS_EXPORT void launch_reduce_weighted_dist_f32(const char* dist_base,
                                                 std::ptrdiff_t dist_stride_bytes,
                                                 const float* weights,
                                                 bool square_distance,
                                                 int64_t n,
                                                 float* out_scalar,
                                                 cudaStream_t stream);

CUVS_EXPORT void launch_reduce_weighted_dist_f64(const char* dist_base,
                                                 std::ptrdiff_t dist_stride_bytes,
                                                 const double* weights,
                                                 bool square_distance,
                                                 int64_t n,
                                                 double* out_scalar,
                                                 cudaStream_t stream);

CUVS_EXPORT void launch_sqdiff_sum_f32(
  const float* a, const float* b, int64_t n, float* out_scalar, cudaStream_t stream);

CUVS_EXPORT void launch_sqdiff_sum_f64(
  const double* a, const double* b, int64_t n, double* out_scalar, cudaStream_t stream);

CUVS_EXPORT void launch_uniform_random_f32(raft::resources const& handle,
                                           raft::random::RngState& rng,
                                           float* out,
                                           int64_t n,
                                           float start,
                                           float end);

CUVS_EXPORT void launch_uniform_random_f64(raft::resources const& handle,
                                           raft::random::RngState& rng,
                                           double* out,
                                           int64_t n,
                                           double start,
                                           double end);

CUVS_EXPORT void launch_discrete_sample_f32(raft::resources const& handle,
                                            raft::random::RngState& rng,
                                            int64_t* out_indices,
                                            int64_t n_draws,
                                            const float* weights,
                                            int64_t n_weights);

CUVS_EXPORT void launch_discrete_sample_f64(raft::resources const& handle,
                                            raft::random::RngState& rng,
                                            int64_t* out_indices,
                                            int64_t n_draws,
                                            const double* weights,
                                            int64_t n_weights);

CUVS_EXPORT void launch_select_sampled_f32(const float* min_dist,
                                           const float* rnd,
                                           uint8_t* flag,
                                           float cluster_cost,
                                           double oversampling_factor,
                                           int64_t n_clusters,
                                           int64_t n,
                                           int64_t* out_keys,
                                           int64_t* num_selected_out,
                                           cudaStream_t stream);

CUVS_EXPORT void launch_select_sampled_f64(const double* min_dist,
                                           const double* rnd,
                                           uint8_t* flag,
                                           double cluster_cost,
                                           double oversampling_factor,
                                           int64_t n_clusters,
                                           int64_t n,
                                           int64_t* out_keys,
                                           int64_t* num_selected_out,
                                           cudaStream_t stream);

CUVS_EXPORT void launch_finalize_centroids_f32(const float* centroid_sums,
                                               const float* weight_per_cluster,
                                               const float* old_centroids,
                                               float* new_centroids,
                                               int64_t n_clusters,
                                               int64_t n_features,
                                               cudaStream_t stream);

CUVS_EXPORT void launch_finalize_centroids_f64(const double* centroid_sums,
                                               const double* weight_per_cluster,
                                               const double* old_centroids,
                                               double* new_centroids,
                                               int64_t n_clusters,
                                               int64_t n_features,
                                               cudaStream_t stream);

CUVS_EXPORT void launch_rowwise_min_f32(
  float* mat, const float* vec, int64_t n_rows, int64_t n_cols, cudaStream_t stream);
CUVS_EXPORT void launch_rowwise_min_f64(
  double* mat, const double* vec, int64_t n_rows, int64_t n_cols, cudaStream_t stream);

CUVS_EXPORT void launch_mul_arrays_f32(
  float* out, const float* a, const float* b, int64_t n, cudaStream_t stream);
CUVS_EXPORT void launch_mul_arrays_f64(
  double* out, const double* a, const double* b, int64_t n, cudaStream_t stream);

CUVS_EXPORT void launch_min_arrays_f32(
  float* out, const float* a, const float* b, int64_t n, cudaStream_t stream);
CUVS_EXPORT void launch_min_arrays_f64(
  double* out, const double* a, const double* b, int64_t n, cudaStream_t stream);

}  // namespace cuvs::cluster::kmeans::detail
