/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "compute_distance_vpq.hpp"
#include "dataset_descriptor_device.cuh"
#include "packed_type.hpp"

#include <cuda/stream>
#include <cuvs/distance/distance.hpp>
#include <raft/util/integer_utils.hpp>

#include <bit>

#include <type_traits>

namespace cuvs::neighbors::cagra::detail {

template <cuvs::distance::DistanceType Metric,
          uint32_t TeamSize,
          uint32_t DatasetBlockDim,
          uint32_t PqBits,
          uint32_t PqLen,
          typename CodebookT,
          typename DataT,
          typename IndexT,
          typename DistanceT,
          cuvs::neighbors::cagra::internal_dtype SmemDType>
dataset_descriptor_host<DataT, IndexT, DistanceT>
vpq_descriptor_spec<Metric,
                    TeamSize,
                    DatasetBlockDim,
                    PqBits,
                    PqLen,
                    CodebookT,
                    DataT,
                    IndexT,
                    DistanceT,
                    SmemDType>::init_(const cagra::search_params& params,
                                      const std::uint8_t* encoded_dataset_ptr,
                                      uint32_t encoded_dataset_dim,
                                      const CodebookT* vq_code_book_ptr,
                                      const CodebookT* pq_code_book_ptr,
                                      IndexT size,
                                      uint32_t dim)
{
  using desc_type = cagra_q_dataset_descriptor_t<TeamSize,
                                                 DatasetBlockDim,
                                                 PqBits,
                                                 PqLen,
                                                 CodebookT,
                                                 DataT,
                                                 IndexT,
                                                 DistanceT,
                                                 half,
                                                 SmemDType>;

  static_assert(std::is_trivially_copyable_v<desc_type>);

  return host_type{
    desc_type{
      encoded_dataset_ptr, encoded_dataset_dim, vq_code_book_ptr, pq_code_book_ptr, size, dim},
    Metric,
    DatasetBlockDim,
    true,        // is_vpq
    PqBits,      // pq_bits
    PqLen,       // pq_len
    SmemDType};  // smem_dtype
}

}  // namespace cuvs::neighbors::cagra::detail
