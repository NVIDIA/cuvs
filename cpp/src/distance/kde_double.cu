/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "kde_kernels.cuh"

namespace cuvs::distance::detail {

template cudaError_t launch_kde_tiled<double>(DistanceType,
                                              const double*,
                                              const double*,
                                              const double*,
                                              double*,
                                              double*,
                                              int,
                                              int,
                                              int,
                                              double,
                                              int,
                                              double,
                                              double,
                                              int,
                                              int,
                                              int,
                                              int,
                                              int,
                                              std::size_t,
                                              cudaStream_t);

template cudaError_t launch_kde_reduce<double>(
  const double*, const double*, double*, int, int, double, int, int, cudaStream_t);

}  // namespace cuvs::distance::detail
