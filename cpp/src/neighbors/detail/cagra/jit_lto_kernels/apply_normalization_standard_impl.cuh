/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "extern_device_functions.cuh"

namespace cuvs::neighbors::cagra::detail {

template <typename IndexT, typename DistanceT>
__device__ DistanceT apply_normalization_standard_noop_impl(DistanceT distance,
                                                            const DistanceT* dataset_norms,
                                                            IndexT dataset_index)
{
  (void)dataset_norms;
  (void)dataset_index;
  return distance;
}

template <typename IndexT, typename DistanceT>
__device__ DistanceT apply_normalization_standard_cosine_impl(DistanceT distance,
                                                              const DistanceT* dataset_norms,
                                                              IndexT dataset_index)
{
  auto norm = dataset_norms[dataset_index];
  if (norm > 0) { distance = distance / norm; }
  return distance;
}

}  // namespace cuvs::neighbors::cagra::detail
