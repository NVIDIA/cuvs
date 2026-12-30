/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::neighbors::ivf_flat::detail {

cudaError_t launch_pack_interleaved_bytes(const void* codes,
                                          void* list_data,
                                          uint32_t n_rows,
                                          uint32_t dim,
                                          uint32_t veclen,
                                          uint32_t offset,
                                          const uint32_t* indices,
                                          int elem_bytes,
                                          cudaStream_t stream);

cudaError_t launch_unpack_interleaved_bytes(const void* list_data,
                                            void* codes,
                                            uint32_t n_rows,
                                            uint32_t dim,
                                            uint32_t veclen,
                                            uint32_t offset,
                                            const uint32_t* indices,
                                            int elem_bytes,
                                            cudaStream_t stream);

cudaError_t launch_build_index_bytes_i64(const uint32_t* labels,
                                         const void* source_vecs,
                                         const int64_t* source_ixs,
                                         void* const* list_data_ptrs,
                                         int64_t* const* list_index_ptrs,
                                         uint32_t* list_sizes_ptr,
                                         int64_t n_rows,
                                         uint32_t dim,
                                         uint32_t veclen,
                                         int64_t batch_offset,
                                         bool gather_src,
                                         int elem_bytes,
                                         cudaStream_t stream);

cudaError_t launch_build_index_f32_u32(const uint32_t* labels,
                                       const float* source_vecs,
                                       const uint32_t* source_ixs,
                                       float* const* list_data_ptrs,
                                       int64_t* const* list_index_ptrs,
                                       uint32_t* list_sizes_ptr,
                                       int64_t n_rows,
                                       uint32_t dim,
                                       uint32_t veclen,
                                       int64_t batch_offset,
                                       cudaStream_t stream);

cudaError_t launch_add_u32_inplace(uint32_t* dst,
                                   const uint32_t* src,
                                   int64_t n,
                                   cudaStream_t stream);
cudaError_t launch_fill_refinement_labels(uint32_t* labels,
                                          int64_t n_queries,
                                          uint32_t n_candidates,
                                          cudaStream_t stream);
cudaError_t launch_fill_iota_u32(uint32_t* out, int64_t n, cudaStream_t stream);
cudaError_t launch_fill_u32(uint32_t* out, int64_t n, uint32_t val, cudaStream_t stream);
cudaError_t launch_convert_queries_to_float_half(float* dst,
                                                 const half* src,
                                                 size_t count,
                                                 cudaStream_t stream);
cudaError_t launch_convert_queries_to_float_i8(float* dst,
                                               const int8_t* src,
                                               size_t count,
                                               cudaStream_t stream);
cudaError_t launch_convert_queries_to_float_u8(float* dst,
                                               const uint8_t* src,
                                               size_t count,
                                               cudaStream_t stream);
cudaError_t launch_outer_add_float(
  const float* a, int64_t len_a, const float* b, int64_t len_b, float* c, cudaStream_t stream);
cudaError_t launch_normalize_cosine_coarse_distances(float* distance_buffer,
                                                     const float* query_norms,
                                                     const float* center_norms,
                                                     uint32_t n_queries,
                                                     uint32_t n_lists,
                                                     cudaStream_t stream);
cudaError_t launch_convert_cosine_sim_to_dist(float* distances, size_t count, cudaStream_t stream);
cudaError_t launch_postprocess_distances_float(
  float* out, const float* in, size_t len, bool take_sqrt, float scale, cudaStream_t stream);
cudaError_t launch_postprocess_neighbors_i64(int64_t* neighbors_out,
                                             const uint32_t* neighbors_in,
                                             const int64_t* const* db_indices,
                                             const uint32_t* clusters_to_probe,
                                             const uint32_t* chunk_indices,
                                             uint32_t n_queries,
                                             uint32_t n_probes,
                                             uint32_t topk,
                                             cudaStream_t stream);
cudaError_t launch_postprocess_neighbors_u32(uint32_t* neighbors_out,
                                             const uint32_t* neighbors_in,
                                             const int64_t* const* db_indices,
                                             const uint32_t* clusters_to_probe,
                                             const uint32_t* chunk_indices,
                                             uint32_t n_queries,
                                             uint32_t n_probes,
                                             uint32_t topk,
                                             cudaStream_t stream);

}  // namespace cuvs::neighbors::ivf_flat::detail
