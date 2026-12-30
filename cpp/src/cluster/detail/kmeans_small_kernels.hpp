/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/export.hpp>
#include <raft/core/resources.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::cluster::kmeans::detail {

CUVS_EXPORT void fill_value_f32(float* dst, float val, size_t n, cudaStream_t stream);
CUVS_EXPORT void fill_value_f64(double* dst, double val, size_t n, cudaStream_t stream);

void fill_kvp_f32_i32(void* dst, int key, float val, size_t n, cudaStream_t stream);
void fill_kvp_f32_i64(void* dst, int64_t key, float val, size_t n, cudaStream_t stream);
void fill_kvp_f64_i32(void* dst, int key, double val, size_t n, cudaStream_t stream);
void fill_kvp_f64_i64(void* dst, int64_t key, double val, size_t n, cudaStream_t stream);

CUVS_EXPORT void add_arrays_f32(
  float* out, const float* a, const float* b, size_t n, cudaStream_t stream);
CUVS_EXPORT void add_arrays_f64(
  double* out, const double* a, const double* b, size_t n, cudaStream_t stream);
CUVS_EXPORT void add_arrays_u32(
  uint32_t* out, const uint32_t* a, const uint32_t* b, size_t n, cudaStream_t stream);
CUVS_EXPORT void add_arrays_u64(unsigned long long* out,
                                const unsigned long long* a,
                                const unsigned long long* b,
                                size_t n,
                                cudaStream_t stream);

void normalize_weights_f32(
  float* out, const float* in, int64_t n_samples, const float* d_wt_sum, size_t n, cudaStream_t s);
void normalize_weights_f64(double* out,
                           const double* in,
                           int64_t n_samples,
                           const double* d_wt_sum,
                           size_t n,
                           cudaStream_t s);

void compute_weight_scale_f32_i32(float* out,
                                  const int* d_global_n,
                                  const float* d_wt,
                                  cudaStream_t s);
void compute_weight_scale_f32_i64(float* out,
                                  const int64_t* d_global_n,
                                  const float* d_wt,
                                  cudaStream_t s);
void compute_weight_scale_f64_i32(double* out,
                                  const int* d_global_n,
                                  const double* d_wt,
                                  cudaStream_t s);
void compute_weight_scale_f64_i64(double* out,
                                  const int64_t* d_global_n,
                                  const double* d_wt,
                                  cudaStream_t s);

void scale_by_device_scalar_f32(
  float* out, const float* in, const float* d_scale, size_t n, cudaStream_t s);
void scale_by_device_scalar_f64(
  double* out, const double* in, const double* d_scale, size_t n, cudaStream_t s);

void check_convergence_f32(const float* clustering_cost,
                           float* prior_clustering_cost,
                           const float* sqrd_norm_error,
                           float tol,
                           int n_iter,
                           int* done_flag,
                           cudaStream_t s);
void check_convergence_f64(const double* clustering_cost,
                           double* prior_clustering_cost,
                           const double* sqrd_norm_error,
                           double tol,
                           int n_iter,
                           int* done_flag,
                           cudaStream_t s);

void copy_labels_from_kvp_f32_i32(int* labels, const void* kvp, size_t n, cudaStream_t s);
void copy_labels_from_kvp_f32_i64(int64_t* labels, const void* kvp, size_t n, cudaStream_t s);
void copy_labels_from_kvp_f64_i32(int* labels, const void* kvp, size_t n, cudaStream_t s);
void copy_labels_from_kvp_f64_i64(int64_t* labels, const void* kvp, size_t n, cudaStream_t s);
CUVS_EXPORT void copy_labels_from_kvp_f32_i64_to_u32(uint32_t* labels,
                                                     const void* kvp,
                                                     size_t n,
                                                     cudaStream_t s);
CUVS_EXPORT void copy_labels_from_i64_to_u32(uint32_t* labels,
                                             const int64_t* indices,
                                             size_t n,
                                             cudaStream_t s);

// minClusterDistanceCompute kernels
void launch_fp32_tf32_norms(const float* x,
                            float* fp32_norms,
                            float* tf32_norms,
                            int64_t rows,
                            int64_t cols,
                            bool take_sqrt,
                            bool compute_fp32,
                            cudaStream_t stream);

void rowwise_argmin_update_f32_i32(
  void* kvp_out, const float* dists, int ns, int nc, int c_offset, cudaStream_t stream);
void rowwise_argmin_update_f32_i64(
  void* kvp_out, const float* dists, int64_t ns, int64_t nc, int64_t c_offset, cudaStream_t stream);
void rowwise_argmin_update_f64_i32(
  void* kvp_out, const double* dists, int ns, int nc, int c_offset, cudaStream_t stream);
void rowwise_argmin_update_f64_i64(void* kvp_out,
                                   const double* dists,
                                   int64_t ns,
                                   int64_t nc,
                                   int64_t c_offset,
                                   cudaStream_t stream);

void rowwise_min_update_f32(
  float* min_out, const float* dists, int64_t ns, int64_t nc, cudaStream_t stream);
void rowwise_min_update_f64(
  double* min_out, const double* dists, int64_t ns, int64_t nc, cudaStream_t stream);

// auto_find_k dispersion (forwards to raft::stats::cluster_dispersion)
float cluster_dispersion_f32_i32(raft::resources const& handle,
                                 const float* centroids,
                                 const int* cluster_sizes,
                                 int n_clusters,
                                 int n_points,
                                 int dim);

// Balanced k-means helpers (CUVS_EXPORT for CLUSTER_TEST / neighbors headers)
CUVS_EXPORT void scale_rows_mul_f32_u32(
  float* centers, const uint32_t* sizes, int64_t n_clusters, int64_t dim, cudaStream_t stream);
CUVS_EXPORT void scale_rows_mul_f32_u64(float* centers,
                                        const unsigned long long* sizes,
                                        int64_t n_clusters,
                                        int64_t dim,
                                        cudaStream_t stream);

CUVS_EXPORT void scale_rows_div_checkzero_f32_u32(
  float* centers, const uint32_t* sizes, int64_t n_clusters, int64_t dim, cudaStream_t stream);
CUVS_EXPORT void scale_rows_div_checkzero_f32_u64(float* centers,
                                                  const unsigned long long* sizes,
                                                  int64_t n_clusters,
                                                  int64_t dim,
                                                  cudaStream_t stream);

CUVS_EXPORT void row_l2_normalize_f32(
  float* data, int64_t n_rows, int64_t n_cols, float eps, cudaStream_t stream);

CUVS_EXPORT void gather_1d_f32_i64(
  float* out, const float* in, const int64_t* idx, int64_t n, cudaStream_t stream);

}  // namespace cuvs::cluster::kmeans::detail
