/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace cuvs::cluster::agglomerative::detail {

struct alignas(16) SingleLinkageEdge {
  int64_t a;
  int64_t b;
  int64_t idx;
  float w;
};

static_assert(std::is_trivially_copyable_v<SingleLinkageEdge>);

struct SingleLinkageKvp {
  int64_t key;
  float value;
};

static_assert(std::is_trivially_copyable_v<SingleLinkageKvp>);

// Pure-CUDA kernels (defined in single_linkage_kernels.cu)
void fill_pairwise_indices_i32(int* indices, size_t m, size_t nnz, cudaStream_t stream);
void fill_pairwise_indices_i64(int64_t* indices, size_t m, size_t nnz, cudaStream_t stream);

void set_pairwise_indptr_and_diag_i32(int* indptr, float* data, int m, cudaStream_t stream);
void set_pairwise_indptr_and_diag_i64(int64_t* indptr, float* data, int64_t m, cudaStream_t stream);

void self_loop_max_i64(
  const int64_t* rows, const int64_t* cols, float* vals, size_t nnz, cudaStream_t stream);

void fill_coo_rows_div_k_i64(int64_t* rows, size_t nnz, size_t k, cudaStream_t stream);

void cast_i64_to_i32(int* dst, const int64_t* src, size_t n, cudaStream_t stream);
void cast_i32_to_i64(int64_t* dst, const int* src, size_t n, cudaStream_t stream);

void extract_diagonal_and_apply_mr_i64(float* out,
                                       const float* mat,
                                       size_t n,
                                       const float* core_dists,
                                       const int64_t* u_idx,
                                       const int64_t* v_idx,
                                       cudaStream_t stream);

void sorted_coo_to_csr_raft_i32(
  const int* rows, size_t nnz, int* indptr, size_t n_rows_plus_1, cudaStream_t stream);
void sorted_coo_to_csr_raft_i64(
  const int64_t* rows, size_t nnz, int64_t* indptr, size_t n_rows_plus_1, cudaStream_t stream);

void max_element_i32(const int* data, size_t n, int* out_max, cudaStream_t stream);
void write_levels_i32(const int* children, int* parents, int n_vertices, cudaStream_t stream);
void write_root_labels_i32(const int* label_roots,
                           int* labels,
                           size_t n_clusters,
                           cudaStream_t stream);
void inherit_labels_i32(const int* children,
                        const int* levels,
                        size_t n_leaves,
                        int* labels,
                        int cut_level,
                        int n_vertices,
                        cudaStream_t stream);

void gather_col_batch_f32_i64(float* tmp,
                              const float* X,
                              const int64_t* map,
                              size_t n_rows,
                              size_t n_cols,
                              size_t col_offset,
                              size_t cb,
                              cudaStream_t stream);
void scatter_col_batch_f32_i64(float* tmp,
                               const float* X,
                               const int64_t* map,
                               size_t n_rows,
                               size_t n_cols,
                               size_t col_offset,
                               size_t cb,
                               cudaStream_t stream);
void copy_col_batch_back_f32_i64(float* X,
                                 const float* tmp,
                                 size_t n_rows,
                                 size_t n_cols,
                                 size_t col_offset,
                                 size_t cb,
                                 cudaStream_t stream);

void iota_i64(int64_t* out, size_t n, cudaStream_t stream);
void gather_f32_i64(float* out, const float* in, const int64_t* map, size_t n, cudaStream_t stream);
void scatter_f32_i64(
  float* out, const float* in, const int64_t* map, size_t n, cudaStream_t stream);
void scatter_i64_i64(
  int64_t* out, const int64_t* in, const int64_t* map, size_t n, cudaStream_t stream);
void scatter_kvp_i64(SingleLinkageKvp* out,
                     const SingleLinkageKvp* in,
                     const int64_t* map,
                     size_t n,
                     cudaStream_t stream);
void remap_kvp_keys_i64(SingleLinkageKvp* kvp,
                        const int64_t* sort_plan,
                        size_t n,
                        cudaStream_t stream);
void lookup_color_i64(int64_t* nn_colors,
                      const SingleLinkageKvp* kvp,
                      const int64_t* colors,
                      size_t n,
                      cudaStream_t stream);

void build_component_mask_i64(bool* adj,
                              const int64_t* colors,
                              int64_t n_components,
                              size_t batch_offset,
                              size_t total,
                              cudaStream_t stream);

void count_unique_sorted_i64(const int64_t* sorted,
                             size_t n,
                             int64_t* d_transitions,
                             cudaStream_t stream);
void sorted_diff_mask_i64(const int64_t* sorted, int64_t* diff, size_t n, cudaStream_t stream);

void pack_sym_edges_i64(const int64_t* rows,
                        const int64_t* cols,
                        const float* vals,
                        size_t nnz,
                        SingleLinkageEdge* edges,
                        cudaStream_t stream);
void pack_mst_edges_i64(const int64_t* src,
                        const int64_t* dst,
                        const float* weights,
                        size_t n_edges,
                        SingleLinkageEdge* edges,
                        cudaStream_t stream);
void unpack_mst_edges_i64(const SingleLinkageEdge* edges,
                          int64_t* src,
                          int64_t* dst,
                          float* weights,
                          size_t n_edges,
                          cudaStream_t stream);
void pack_color_edges_i64(const int64_t* colors,
                          const int64_t* nn_colors,
                          const SingleLinkageKvp* kvp,
                          size_t n_rows,
                          SingleLinkageEdge* edges,
                          cudaStream_t stream);
void edge_dup_mask_i64(const SingleLinkageEdge* edges,
                       int64_t* diff,
                       size_t n,
                       cudaStream_t stream);
void extract_unique_edges_i64(const SingleLinkageEdge* edges,
                              const int64_t* group_idx,
                              int64_t* out_rows,
                              int64_t* out_cols,
                              float* out_vals,
                              size_t n,
                              cudaStream_t stream);
void extract_min_color_edges_i64(const SingleLinkageEdge* edges,
                                 const SingleLinkageKvp* orig_kvp,
                                 const int64_t* group_idx,
                                 int64_t* out_rows,
                                 int64_t* out_cols,
                                 float* out_vals,
                                 size_t n,
                                 cudaStream_t stream);

// Lean CUB ops (defined in single_linkage_cub_ops.cu)
cudaError_t cub_exclusive_sum_i64(void* temp_storage,
                                  size_t& temp_bytes,
                                  const int64_t* d_in,
                                  int64_t* d_out,
                                  size_t n,
                                  cudaStream_t s);
cudaError_t cub_radix_sort_pairs_i64(void* temp_storage,
                                     size_t& temp_bytes,
                                     const int64_t* d_keys_in,
                                     int64_t* d_keys_out,
                                     const int64_t* d_vals_in,
                                     int64_t* d_vals_out,
                                     size_t n,
                                     cudaStream_t s);
// mode: 0 = symmetrize (a asc, b asc, w desc)
//       1 = mst edge order (w asc, min(a,b) asc, max(a,b) asc, a asc, b asc)
//       2 = color sort (a asc, b asc, w asc)
cudaError_t cub_merge_sort_edges_i64(void* temp_storage,
                                     size_t& temp_bytes,
                                     SingleLinkageEdge* d_edges,
                                     size_t n,
                                     int mode,
                                     cudaStream_t s);

}  // namespace cuvs::cluster::agglomerative::detail
