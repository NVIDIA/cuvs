/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::test_helpers {

template <typename T>
void fill_value(T* out, std::size_t len, T val, cudaStream_t stream);

template <typename T>
void fill_sequence(T* out, std::size_t len, T start, cudaStream_t stream);

template <typename IdxT>
void fill_div_sequence(IdxT* out, std::size_t len, IdxT divisor, cudaStream_t stream);

template <typename DstT, typename SrcT>
void cast_array(DstT* dst, const SrcT* src, std::size_t len, cudaStream_t stream);

template <typename T>
void scale_array(T* dst, const T* src, std::size_t len, T factor, cudaStream_t stream);

template <typename DstT, typename SrcT>
void scale_and_cast(DstT* dst, const SrcT* src, std::size_t len, SrcT factor, cudaStream_t stream);

template <typename T>
void sqrt_array(T* dst, const T* src, std::size_t len, cudaStream_t stream);

template <typename DataT, typename OutT>
void row_l2_norm_sq(
  OutT* out, const DataT* data, std::size_t n_rows, std::size_t dim, cudaStream_t stream);

template <typename T>
void transpose_2d(T* out, const T* in, std::size_t n_rows, std::size_t n_cols, cudaStream_t stream);

template <typename T>
void subtract_row_vector(T* out,
                         const T* in,
                         const T* row_vec,
                         std::size_t n_rows,
                         std::size_t n_cols,
                         cudaStream_t stream);

template <typename IdxT>
void replace_upper_bound_with_zero(IdxT* dst,
                                   const IdxT* src,
                                   std::size_t len,
                                   cudaStream_t stream);

template <typename DataT, typename IdxT>
void gather_rows(DataT* dst,
                 const DataT* src,
                 const IdxT* row_ids,
                 std::size_t n_rows,
                 std::size_t dim,
                 cudaStream_t stream);

template <typename T, typename IntT>
void scale_int_to_float_in_place(T* ptr, std::size_t len, IntT resolution, cudaStream_t stream);

template <typename T>
void row_normalize_l2(T* data, std::size_t n_rows, std::size_t dim, cudaStream_t stream);

template <typename T>
void row_normalize_int(
  T* data, std::size_t n_rows, std::size_t dim, float normalized_norm, cudaStream_t stream);

template <typename DataT, typename IdxT>
void compute_cluster_mean(float* out_centroid,
                          const DataT* database,
                          const IdxT* row_ids,
                          std::size_t list_size,
                          std::size_t dim,
                          cudaStream_t stream);

void scann_reconstruct_errors(float* out_errors,
                              const float* database,
                              const uint8_t* codes,
                              const float* codebook,
                              const float* centers,
                              const uint32_t* labels,
                              int64_t n_rows,
                              int64_t dim,
                              int64_t sub_dim,
                              int64_t n_subspaces,
                              cudaStream_t stream);

void delay_stream(unsigned long long cycles, cudaStream_t stream);

template <typename T>
void kmeans_batch_loader_consume(
  const T* input, T* output, std::size_t elements, int pass, cudaStream_t stream);

void cluster_cost_reference_distances(const float* x,
                                      const float* c,
                                      float* c_norms,
                                      int64_t M,
                                      int64_t N,
                                      int64_t K,
                                      float* fp32_distance,
                                      double* fp64_distance,
                                      cudaStream_t stream);

void adj_to_csr_i64(const bool* adj,
                    const int64_t* vd,
                    int64_t* row_indptr,
                    int64_t* col_indices,
                    int64_t n_rows,
                    int64_t n_cols,
                    cudaStream_t stream);

template <typename T>
void find_first_mismatch_approx(const T* expected,
                                const T* actual,
                                std::size_t size,
                                T eps,
                                unsigned long long* d_first_mismatch,
                                cudaStream_t stream);

void bytes_equal(const uint8_t* a,
                 const uint8_t* b,
                 std::size_t n_bytes,
                 unsigned int* d_mismatch,
                 cudaStream_t stream);

enum class BfExpandedMetric : int {
  InnerProduct   = 0,
  L2Expanded     = 1,
  L2SqrtExpanded = 2,
  CosineExpanded = 3,
};

template <typename T, typename DistT>
void bf_row_sq_norm(
  DistT* norms, const T* data, int64_t n_rows, int64_t dim, bool is_row_major, cudaStream_t stream);

template <typename T, typename DistT>
void bf_ref_expanded_distance(DistT* out,
                              const T* A,
                              const T* B,
                              const DistT* norms_A,
                              const DistT* norms_B,
                              int64_t total_queries,
                              int64_t query_offset,
                              int64_t batch_size,
                              int64_t n_db,
                              int64_t dim,
                              bool is_row_major_A,
                              bool is_row_major_B,
                              BfExpandedMetric metric,
                              cudaStream_t stream);

template <typename T, typename DistT, typename IdxT>
void ref_sddmm(const T* queries,
               const T* dataset,
               const DistT* q_norms,
               const DistT* d_norms,
               DistT* vals,
               const IdxT* cols,
               const IdxT* indptr,
               IdxT n_queries,
               IdxT nnz,
               IdxT dim,
               BfExpandedMetric metric,
               cudaStream_t stream);

template <typename DataT, typename IdxT>
void ivf_flat_compute_list_means(const DataT* database,
                                 const uint32_t* list_sizes,
                                 IdxT* const* list_indices,
                                 uint32_t n_lists,
                                 uint32_t dim,
                                 float* centroids,
                                 cudaStream_t stream);

template <typename DataT, typename IdxT>
void ivf_flat_gather_lists_batch(const DataT* database,
                                 const uint32_t* list_sizes,
                                 const uint32_t* list_offsets,
                                 IdxT* const* list_indices,
                                 uint32_t batch_begin,
                                 uint32_t n_batch_lists,
                                 uint32_t batch_row_start,
                                 uint32_t dim,
                                 DataT* flat_codes,
                                 cudaStream_t stream);

template <typename DataT>
void ivf_flat_check_unpacked_batch(const DataT* flat_codes,
                                   const DataT* unpacked_codes,
                                   const uint32_t* list_sizes,
                                   const uint32_t* list_offsets,
                                   uint32_t batch_begin,
                                   uint32_t n_batch_lists,
                                   uint32_t batch_row_start,
                                   uint32_t dim,
                                   uint32_t num_counts,
                                   uint32_t unpack_count_col,
                                   uint32_t* counts,
                                   cudaStream_t stream);

template <typename DataT>
void ivf_flat_check_packed_lists(DataT* const* idx_data_ptrs,
                                 DataT* const* extend_data_ptrs,
                                 const uint32_t* list_sizes,
                                 uint32_t n_lists,
                                 uint32_t dim,
                                 uint32_t veclen,
                                 uint32_t group_size,
                                 uint32_t num_counts,
                                 uint32_t masked_col,
                                 uint32_t pack_mismatch_col,
                                 uint32_t* counts,
                                 cudaStream_t stream);

}  // namespace cuvs::test_helpers
