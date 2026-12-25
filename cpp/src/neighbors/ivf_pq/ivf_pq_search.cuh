/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../detail/ann_utils.cuh"

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/ivf_pq.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/map.cuh>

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
void convert_queries_to_float(raft::resources const& handle,
                              float* float_queries,
                              const void* queries_ptr,
                              uint32_t n_queries,
                              uint32_t dim,
                              uint32_t dim_ext,
                              cuvs::distance::DistanceType metric)
{
  float norm_factor;
  switch (metric) {
    case cuvs::distance::DistanceType::L2SqrtExpanded:
    case cuvs::distance::DistanceType::L2Expanded: norm_factor = 1.0 / -2.0; break;
    case cuvs::distance::DistanceType::CosineExpanded:
    case cuvs::distance::DistanceType::InnerProduct: norm_factor = 0.0; break;
    default: RAFT_FAIL("Unsupported distance type %d.", int(metric));
  }
  const auto* queries = static_cast<const T*>(queries_ptr);
  auto float_queries_view =
    raft::make_device_vector_view<float, uint32_t>(float_queries, dim_ext * n_queries);
  raft::linalg::map_offset(
    handle, float_queries_view, [queries, dim, dim_ext, norm_factor] __device__(uint32_t ix) {
      uint32_t col = ix % dim_ext;
      uint32_t row = ix / dim_ext;
      if (col < dim) { return utils::mapping<float>{}(queries[col + dim * row]); }
      return col == dim ? norm_factor : 0.0f;
    });
}

template <typename T>
void convert_queries_to_int8(raft::resources const& handle,
                             int8_t* float_queries,
                             const void* queries_ptr,
                             uint32_t n_queries,
                             uint32_t dim,
                             uint32_t dim_ext,
                             cuvs::distance::DistanceType metric)
{
  int8_t norm_factor;
  switch (metric) {
    case cuvs::distance::DistanceType::L2SqrtExpanded:
    case cuvs::distance::DistanceType::L2Expanded: norm_factor = -128; break;
    case cuvs::distance::DistanceType::CosineExpanded:
    case cuvs::distance::DistanceType::InnerProduct: norm_factor = 0; break;
    default: RAFT_FAIL("Unsupported distance type %d.", int(metric));
  }
  const auto* queries = static_cast<const T*>(queries_ptr);
  auto float_queries_view =
    raft::make_device_vector_view<int8_t, uint32_t>(float_queries, dim_ext * n_queries);
  raft::linalg::map_offset(
    handle, float_queries_view, [queries, dim, dim_ext, norm_factor] __device__(uint32_t ix) {
      uint32_t col = ix % dim_ext;
      uint32_t row = ix / dim_ext;
      if (col < dim) { return utils::mapping<int8_t>{}(queries[col + dim * row]); }
      auto m = dim_ext - dim;
      // see 'NOTE: maximizing the range and the precision of int8_t GEMM' in ivf_pq_index.cu
      if (m == 1 || col > dim) { return norm_factor; }  // times `y` (higher bits)
      return static_cast<int8_t>(1 - m);                // times `z` (lower bits)
    });
}

template <typename T>
void convert_queries_to_half(raft::resources const& handle,
                             half* float_queries,
                             const void* queries_ptr,
                             uint32_t n_queries,
                             uint32_t dim,
                             uint32_t dim_ext,
                             cuvs::distance::DistanceType metric)
{
  half norm_factor;
  switch (metric) {
    case cuvs::distance::DistanceType::L2SqrtExpanded:
    case cuvs::distance::DistanceType::L2Expanded: norm_factor = 1.0 / -2.0; break;
    case cuvs::distance::DistanceType::CosineExpanded:
    case cuvs::distance::DistanceType::InnerProduct: norm_factor = 0; break;
    default: RAFT_FAIL("Unsupported distance type %d.", int(metric));
  }
  const auto* queries = static_cast<const T*>(queries_ptr);
  auto float_queries_view =
    raft::make_device_vector_view<half, uint32_t>(float_queries, dim_ext * n_queries);
  raft::linalg::map_offset(
    handle, float_queries_view, [queries, dim, dim_ext, norm_factor] __device__(uint32_t ix) {
      uint32_t col = ix % dim_ext;
      uint32_t row = ix / dim_ext;
      if (col < dim) { return utils::mapping<half>{}(queries[col + dim * row]); }
      return col == dim ? norm_factor : half(0);
    });
}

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
