/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "kde_kernels.cuh"

namespace cuvs::distance::detail {

template cudaError_t launch_kde_tiled<float>(DistanceType,
                                             const float*,
                                             const float*,
                                             const float*,
                                             float*,
                                             float*,
                                             int,
                                             int,
                                             int,
                                             float,
                                             int,
                                             float,
                                             float,
                                             int,
                                             int,
                                             int,
                                             int,
                                             int,
                                             std::size_t,
                                             cudaStream_t);

template cudaError_t launch_kde_reduce<float>(
  const float*, const float*, float*, int, int, float, int, int, cudaStream_t);

}  // namespace cuvs::distance::detail
