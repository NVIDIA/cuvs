/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../util/kvikio_serialize.hpp"

#include <cuda/stream>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/ivf_flat.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>

#include <cuda_fp16.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <istream>
#include <memory>
#include <ostream>
#include <utility>
#include <variant>

namespace cuvs::neighbors::ivf_flat::detail {

inline constexpr uint32_t kMaxWarpsortCapacity = 256;

template <typename T>
void resize_ivf_flat_list(raft::resources const& res,
                          std::shared_ptr<list_data<T, int64_t>>& list_ptr,
                          const typename list_data<T, int64_t>::spec_type& spec,
                          uint32_t new_used_size,
                          uint32_t old_used_size);

template <typename T>
void serialize_ivf_flat_list(raft::resources const& handle,
                             std::ostream& os,
                             const std::shared_ptr<list_data<T, int64_t>>& list_ptr,
                             const typename list_data<T, int64_t>::spec_type& store_spec,
                             uint32_t size);

template <typename T>
void serialize_ivf_flat_list(raft::resources const& handle,
                             cuvs::util::kvikio_ofstream& os,
                             const std::shared_ptr<list_data<T, int64_t>>& list_ptr,
                             const typename list_data<T, int64_t>::spec_type& store_spec,
                             uint32_t size);

template <typename T>
void deserialize_ivf_flat_list(raft::resources const& handle,
                               std::istream& is,
                               std::shared_ptr<list_data<T, int64_t>>& list_ptr,
                               const typename list_data<T, int64_t>::spec_type& store_spec,
                               const typename list_data<T, int64_t>::spec_type& device_spec);

template <typename T>
void deserialize_ivf_flat_list(raft::resources const& handle,
                               cuvs::util::kvikio_file_reader& reader,
                               std::shared_ptr<list_data<T, int64_t>>& list_ptr,
                               const typename list_data<T, int64_t>::spec_type& store_spec,
                               const typename list_data<T, int64_t>::spec_type& device_spec);

template <typename T>
void calc_adaptive_centers_and_sizes(raft::resources const& handle,
                                     raft::device_matrix_view<const T, int64_t> batch_data,
                                     raft::device_vector_view<const uint32_t, int64_t> batch_labels,
                                     raft::device_matrix_view<float, int64_t> centroids,
                                     raft::device_vector_view<uint32_t, int64_t> list_sizes);

void add_u32_inplace(raft::resources const& handle, uint32_t* dst, const uint32_t* src, int64_t n);

template <typename T, typename IdxT, typename SourceIdxT, bool gather_src>
void launch_build_index(raft::resources const& handle,
                        const uint32_t* labels,
                        const T* source_vecs,
                        const SourceIdxT* source_ixs,
                        T** list_data_ptrs,
                        IdxT** list_index_ptrs,
                        uint32_t* list_sizes_ptr,
                        IdxT n_rows,
                        uint32_t dim,
                        uint32_t veclen,
                        IdxT batch_offset = 0);

void fill_refinement_labels(raft::resources const& handle,
                            uint32_t* labels,
                            int64_t n_queries,
                            uint32_t n_candidates);

void fill_iota_u32(raft::resources const& handle, uint32_t* out, int64_t n);

void fill_u32(raft::resources const& handle, uint32_t* out, int64_t n, uint32_t val);

template <typename T>
void convert_queries_to_float(raft::resources const& handle,
                              float* dst,
                              const T* src,
                              size_t count);

void outer_add_float(
  const float* a, int64_t len_a, const float* b, int64_t len_b, float* c, cuda::stream_ref stream);

void gemm_coarse_distances(raft::resources const& handle,
                           uint32_t n_lists,
                           uint32_t n_queries,
                           uint32_t dim,
                           float alpha,
                           const float* centers,
                           const float* queries,
                           float beta,
                           float* distance_buffer,
                           cuda::stream_ref stream);

void normalize_cosine_coarse_distances(raft::resources const& handle,
                                       float* distance_buffer,
                                       const float* query_norms,
                                       const float* center_norms,
                                       uint32_t n_queries,
                                       uint32_t n_lists);

void calc_chunk_indices_ivf(uint32_t n_probes,
                            uint32_t n_queries,
                            const uint32_t* list_sizes,
                            const uint32_t* coarse_indices,
                            uint32_t* chunk_index,
                            uint32_t* num_samples,
                            cuda::stream_ref stream);

void convert_cosine_sim_to_dist(raft::resources const& handle, float* distances, size_t count);

void postprocess_distances_float(raft::resources const& handle,
                                 float* out,
                                 const float* in,
                                 cuvs::distance::DistanceType metric,
                                 uint32_t n_queries,
                                 uint32_t topk,
                                 float scaling_factor,
                                 bool account_for_max_close);

void postprocess_neighbors_i64(int64_t* neighbors_out,
                               const uint32_t* neighbors_in,
                               const int64_t* const* db_indices,
                               const uint32_t* clusters_to_probe,
                               const uint32_t* chunk_indices,
                               uint32_t n_queries,
                               uint32_t n_probes,
                               uint32_t topk,
                               cuda::stream_ref stream);

void postprocess_neighbors_u32(uint32_t* neighbors_out,
                               const uint32_t* neighbors_in,
                               const int64_t* const* db_indices,
                               const uint32_t* clusters_to_probe,
                               const uint32_t* chunk_indices,
                               uint32_t n_queries,
                               uint32_t n_probes,
                               uint32_t topk,
                               cuda::stream_ref stream);

}  // namespace cuvs::neighbors::ivf_flat::detail
