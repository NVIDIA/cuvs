/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "sparse_distance.cuh"
#include "sparse_distance_kernels.hpp"

namespace cuvs::distance::detail::sparse_kernels {

template <typename T>
void launch_distance(T* out,
                     cuvs::distance::detail::sparse::distances_config_t<int, T> config,
                     cuvs::distance::DistanceType metric,
                     float metric_arg)
{
  cuvs::distance::pairwiseDistance<int, T>(out, config, metric, metric_arg);
}

template void launch_distance<float>(float*,
                                     cuvs::distance::detail::sparse::distances_config_t<int, float>,
                                     cuvs::distance::DistanceType,
                                     float);

template void launch_distance<double>(
  double*,
  cuvs::distance::detail::sparse::distances_config_t<int, double>,
  cuvs::distance::DistanceType,
  float);

}  // namespace cuvs::distance::detail::sparse_kernels
