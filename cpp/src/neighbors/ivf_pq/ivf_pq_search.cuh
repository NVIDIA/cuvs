/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../detail/ann_utils.cuh"

#include <cuda/memory_resource>
#include <cuda/stream>
#include <cuvs/core/export.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/ivf_pq.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resources.hpp>

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace cuvs::neighbors::ivf_pq::detail {

using namespace cuvs::spatial::knn::detail;  // NOLINT

struct query_converter {
  void (*to_float)(raft::resources const&,
                   float*,
                   const void*,
                   uint32_t,
                   uint32_t,
                   uint32_t,
                   cuvs::distance::DistanceType);
  void (*to_half)(raft::resources const&,
                  half*,
                  const void*,
                  uint32_t,
                  uint32_t,
                  uint32_t,
                  cuvs::distance::DistanceType);
  void (*to_int8)(raft::resources const&,
                  int8_t*,
                  const void*,
                  uint32_t,
                  uint32_t,
                  uint32_t,
                  cuvs::distance::DistanceType);
  size_t elem_size;
  float scaling_factor;
};

template <typename T>
CUVS_EXPORT void convert_queries_to_float(raft::resources const& handle,
                                          float* float_queries,
                                          const void* queries_ptr,
                                          uint32_t n_queries,
                                          uint32_t dim,
                                          uint32_t dim_ext,
                                          cuvs::distance::DistanceType metric);

template <typename T>
CUVS_EXPORT void convert_queries_to_int8(raft::resources const& handle,
                                         int8_t* float_queries,
                                         const void* queries_ptr,
                                         uint32_t n_queries,
                                         uint32_t dim,
                                         uint32_t dim_ext,
                                         cuvs::distance::DistanceType metric);

template <typename T>
CUVS_EXPORT void convert_queries_to_half(raft::resources const& handle,
                                         half* float_queries,
                                         const void* queries_ptr,
                                         uint32_t n_queries,
                                         uint32_t dim,
                                         uint32_t dim_ext,
                                         cuvs::distance::DistanceType metric);

CUVS_EXPORT void launch_fill_iota_u32(cuda::stream_ref stream, uint32_t* out, size_t n);

CUVS_EXPORT void launch_fill_float(cuda::stream_ref stream, float* out, size_t n, float val);

CUVS_EXPORT void sort_query_probe_pairs_u32(cuda::stream_ref stream,
                                            cuda::mr::device_resource_ref mr,
                                            const uint32_t* keys_in,
                                            uint32_t* keys_out,
                                            const uint32_t* vals_in,
                                            uint32_t* vals_out,
                                            size_t n);

CUVS_EXPORT void launch_postprocess_neighbors_i64(int64_t* neighbors_out,
                                                  const uint32_t* neighbors_in,
                                                  const int64_t* const* db_indices,
                                                  const uint32_t* clusters_to_probe,
                                                  const uint32_t* chunk_indices,
                                                  uint32_t n_queries,
                                                  uint32_t n_probes,
                                                  uint32_t topk,
                                                  cuda::stream_ref stream);

template <typename ScoreInT>
CUVS_EXPORT void launch_postprocess_distances(cuda::stream_ref stream,
                                              float* out,
                                              const ScoreInT* in,
                                              distance::DistanceType metric,
                                              uint32_t n_queries,
                                              uint32_t topk,
                                              float scaling_factor,
                                              bool account_for_max_close);

template <typename ScoreT>
CUVS_EXPORT auto get_dummy_kth() -> float;

template <typename IdxT>
void search_common(raft::resources const& handle,
                   const search_params& params,
                   const index<IdxT>& idx,
                   const void* queries,
                   uint32_t n_queries,
                   uint32_t k,
                   IdxT* neighbors,
                   float* distances,
                   const cuvs::neighbors::filtering::base_filter& sample_filter_ref,
                   const query_converter& converter);

extern template void search_common<int64_t>(
  raft::resources const& handle,
  const search_params& params,
  const index<int64_t>& idx,
  const void* queries,
  uint32_t n_queries,
  uint32_t k,
  int64_t* neighbors,
  float* distances,
  const cuvs::neighbors::filtering::base_filter& sample_filter_ref,
  const query_converter& converter);

template <typename T, typename IdxT>
void search(raft::resources const& handle,
            const search_params& params,
            const index<IdxT>& idx,
            raft::device_matrix_view<const T, IdxT, raft::row_major> queries,
            raft::device_matrix_view<IdxT, IdxT, raft::row_major> neighbors,
            raft::device_matrix_view<float, IdxT, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter_ref)
{
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, half> || std::is_same_v<T, uint8_t> ||
                  std::is_same_v<T, int8_t>,
                "Unsupported element type.");
  RAFT_EXPECTS(
    queries.extent(0) == neighbors.extent(0) && queries.extent(0) == distances.extent(0),
    "Number of rows in output neighbors and distances matrices must equal the number of queries.");

  RAFT_EXPECTS(neighbors.extent(1) == distances.extent(1),
               "Number of columns in output neighbors and distances matrices must equal k");

  RAFT_EXPECTS(queries.extent(1) == idx.dim(),
               "Number of query dimensions should equal number of dimensions in the index.");

  const query_converter converter{
    convert_queries_to_float<T>,
    convert_queries_to_half<T>,
    convert_queries_to_int8<T>,
    sizeof(T),
    utils::config<T>::kDivisor / utils::config<float>::kDivisor,
  };
  search_common<IdxT>(handle,
                      params,
                      idx,
                      queries.data_handle(),
                      queries.extent(0),
                      neighbors.extent(1),
                      neighbors.data_handle(),
                      distances.data_handle(),
                      sample_filter_ref,
                      converter);
}

}  // namespace cuvs::neighbors::ivf_pq::detail
