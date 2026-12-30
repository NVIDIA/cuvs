/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "detail/sparse/common.hpp"

#include <cuvs/distance/distance_type.hpp>

namespace cuvs::distance::detail::sparse_kernels {

template <typename T>
void launch_distance(T* out,
                     cuvs::distance::detail::sparse::distances_config_t<int, T> config,
                     cuvs::distance::DistanceType metric,
                     float metric_arg);

}  // namespace cuvs::distance::detail::sparse_kernels
