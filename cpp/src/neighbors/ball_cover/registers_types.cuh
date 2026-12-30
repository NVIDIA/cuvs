/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/distance/distance_type.hpp>

#include <cmath>
#include <cuda_runtime_api.h>

#include <cstdint>  // uint32_t

namespace cuvs::neighbors::ball_cover::detail {

template <typename value_t, typename value_int>
struct DistFunc {
  __device__ __host__ __forceinline__ value_t operator()(const value_t* a,
                                                         const value_t* b,
                                                         const value_int n_dims) const
  {
    return -1;
  }
};

template <typename value_t, typename value_int>
struct HaversineFunc : public DistFunc<value_t, value_int> {
  __device__ __host__ __forceinline__ value_t operator()(const value_t* a,
                                                         const value_t* b,
                                                         const value_int n_dims) const
  {
    const value_t sin_0 = ::sin(value_t(0.5) * (a[0] - b[0]));
    const value_t sin_1 = ::sin(value_t(0.5) * (a[1] - b[1]));
    const value_t rdist = sin_0 * sin_0 + ::cos(a[0]) * ::cos(b[0]) * sin_1 * sin_1;
    return value_t(2) * ::asin(::sqrt(rdist));
  }
};

template <typename value_t, typename value_int>
struct EuclideanFunc : public DistFunc<value_t, value_int> {
  __device__ __host__ __forceinline__ value_t operator()(const value_t* a,
                                                         const value_t* b,
                                                         const value_int n_dims) const
  {
    value_t sum_sq = 0;
    for (value_int i = 0; i < n_dims; ++i) {
      value_t diff = a[i] - b[i];
      sum_sq += diff * diff;
    }

    return ::sqrt(sum_sq);
  }
};

template <typename value_t, typename value_int>
struct EuclideanSqFunc : public DistFunc<value_t, value_int> {
  __device__ __host__ __forceinline__ value_t operator()(const value_t* a,
                                                         const value_t* b,
                                                         const value_int n_dims) const
  {
    value_t sum_sq = 0;
    for (value_int i = 0; i < n_dims; ++i) {
      value_t diff = a[i] - b[i];
      sum_sq += diff * diff;
    }
    return sum_sq;
  }
};

// Direct distance function for use in kernels that need metric information
template <typename value_t, typename value_int>
__device__ __host__ __forceinline__ value_t compute_distance_by_metric(
  const value_t* a, const value_t* b, const value_int n_dims, cuvs::distance::DistanceType metric)
{
  if (metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
      metric == cuvs::distance::DistanceType::L2SqrtUnexpanded) {
    return EuclideanFunc<value_t, value_int>{}(a, b, n_dims);
  } else if (metric == cuvs::distance::DistanceType::Haversine) {
    return HaversineFunc<value_t, value_int>{}(a, b, n_dims);
  }

  return -1;
}

};  // namespace cuvs::neighbors::ball_cover::detail
