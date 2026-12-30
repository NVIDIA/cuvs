/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/export.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::cluster::kmeans::detail {

CUVS_EXPORT size_t radix_sort_pairs_u32_i64_workspace_bytes(int64_t n,
                                                            int end_bit,
                                                            cudaStream_t stream);

CUVS_EXPORT void launch_radix_sort_pairs_u32_i64(void* workspace,
                                                 size_t workspace_bytes,
                                                 const uint32_t* keys_in,
                                                 uint32_t* keys_out,
                                                 const int64_t* vals_in,
                                                 int64_t* vals_out,
                                                 int64_t n,
                                                 int end_bit,
                                                 cudaStream_t stream);

// DataKind: 0=f32, 1=f64, 2=f16->f32, 3=i8->f32, 4=u8->f32, 5=packed_binary_u8->f32
CUVS_EXPORT void launch_reduce_rows_by_key_raft(int data_kind,
                                                const void* d_A,
                                                int64_t lda,
                                                const void* keys_base,
                                                std::ptrdiff_t key_stride_bytes,
                                                bool key_is_64bit,
                                                const void* d_weights,
                                                int64_t nrows,
                                                int64_t ncols,
                                                int64_t nkeys,
                                                void* d_sums,
                                                cudaStream_t stream,
                                                bool reset_sums,
                                                bool dry_run);

CUVS_EXPORT void launch_reduce_cols_by_key_f32(const float* weights,
                                               const void* keys_base,
                                               std::ptrdiff_t key_stride_bytes,
                                               bool key_is_64bit,
                                               int64_t n_samples,
                                               int64_t n_clusters,
                                               float* out,
                                               bool reset_sums,
                                               cudaStream_t stream);

CUVS_EXPORT void launch_reduce_cols_by_key_f64(const double* weights,
                                               const void* keys_base,
                                               std::ptrdiff_t key_stride_bytes,
                                               bool key_is_64bit,
                                               int64_t n_samples,
                                               int64_t n_clusters,
                                               double* out,
                                               bool reset_sums,
                                               cudaStream_t stream);

// Balanced k-means elementwise & adjust_centers kernels
CUVS_EXPORT void launch_rowwise_argmin_f32_u32(
  const float* mat, int64_t n_rows, int64_t n_cols, uint32_t* out_labels, cudaStream_t stream);

CUVS_EXPORT void launch_init_modulo_labels_u32(uint32_t* labels,
                                               int64_t n_rows,
                                               int64_t n_clusters,
                                               cudaStream_t stream);

CUVS_EXPORT void launch_fill_iota_i64(int64_t* out, int64_t n, cudaStream_t stream);

CUVS_EXPORT void launch_cast_f32_to_f16(const float* in, half* out, int64_t n, cudaStream_t stream);
CUVS_EXPORT void launch_cast_f16_to_f32(const half* in, float* out, int64_t n, cudaStream_t stream);
CUVS_EXPORT void launch_cast_i8_to_f32(const int8_t* in,
                                       float* out,
                                       int64_t n,
                                       cudaStream_t stream);
CUVS_EXPORT void launch_cast_u8_to_f32(const uint8_t* in,
                                       float* out,
                                       int64_t n,
                                       cudaStream_t stream);
CUVS_EXPORT void launch_bitwise_decode_u8_to_f32(const uint8_t* in,
                                                 float* out,
                                                 int64_t total_bits,
                                                 cudaStream_t stream);

// DataKind: 0=f32, 2=f16->f32, 3=i8->f32, 4=u8->f32, 5=packed_binary_u8->f32
CUVS_EXPORT void launch_adjust_centers_random_donor_f32(int data_kind,
                                                        float* centers,
                                                        int64_t n_clusters,
                                                        int64_t dim,
                                                        const void* dataset,
                                                        int64_t n_rows,
                                                        const uint32_t* labels,
                                                        const void* cluster_sizes,
                                                        bool sizes_u64,
                                                        float lower_threshold,
                                                        int64_t average,
                                                        float centroid_offset,
                                                        int64_t seed,
                                                        int64_t stride,
                                                        int64_t* update_count,
                                                        cudaStream_t stream);

CUVS_EXPORT void launch_adjust_centers_paired_f32(int data_kind,
                                                  float* centers,
                                                  int64_t n_pairs,
                                                  int64_t dim,
                                                  const void* dataset,
                                                  int64_t n_rows,
                                                  const uint32_t* labels,
                                                  const int64_t* receiver_clusters,
                                                  const int64_t* donor_clusters,
                                                  float centroid_offset,
                                                  int64_t seed,
                                                  int64_t* update_count,
                                                  cudaStream_t stream);

}  // namespace cuvs::cluster::kmeans::detail
