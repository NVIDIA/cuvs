/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "compute_distance_standard.hpp"
#include "dataset_descriptor_device.cuh"

#include <cuda/stream>
#include <cuvs/distance/distance.hpp>
#include <raft/util/integer_utils.hpp>

#include <bit>

#include <type_traits>

namespace cuvs::neighbors::cagra::detail {

template <cuvs::distance::DistanceType Metric,
          uint32_t TeamSize,
          uint32_t DatasetBlockDim,
          typename DataT,
          typename IndexT,
          typename DistanceT>
dataset_descriptor_host<DataT, IndexT, DistanceT>
standard_descriptor_spec<Metric, TeamSize, DatasetBlockDim, DataT, IndexT, DistanceT>::init_(
  const cagra::search_params& params,
  const DataT* ptr,
  IndexT size,
  uint32_t dim,
  uint32_t ld,
  const DistanceT* dataset_norms)
{
  using query_t = std::conditional_t<Metric == cuvs::distance::DistanceType::BitwiseHamming ||
                                       Metric == cuvs::distance::DistanceType::BitwiseJaccard,
                                     DataT,
                                     float>;
  using desc_type =
    standard_dataset_descriptor_t<TeamSize, DatasetBlockDim, DataT, IndexT, DistanceT, query_t>;

  static_assert(std::is_trivially_copyable_v<desc_type>);

  RAFT_EXPECTS(Metric != cuvs::distance::DistanceType::CosineExpanded || dataset_norms != nullptr,
               "Dataset norms must be provided for CosineExpanded metric");

  return host_type{desc_type{ptr, size, dim, ld, dataset_norms},
                   Metric,
                   DatasetBlockDim,
                   false,  // is_vpq
                   0,      // pq_bits
                   0};     // pq_len
}

}  // namespace cuvs::neighbors::cagra::detail
