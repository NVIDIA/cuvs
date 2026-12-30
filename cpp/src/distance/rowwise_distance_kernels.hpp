/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/distance/distance_type.hpp>

#include <cuda_runtime_api.h>

#include <cstdint>

namespace cuvs::distance::detail {

struct rowwise_device_mask {
  const std::uint32_t* words = nullptr;
  std::int64_t offset        = 0;
};

struct rowwise_device_input {
  const float* values;
  std::int64_t rows;
  rowwise_device_mask row_mask;
  rowwise_device_mask element_mask;
};

cudaError_t launch_rowwise_distance(rowwise_device_input x,
                                    rowwise_device_input y,
                                    std::int64_t rows,
                                    std::int64_t width,
                                    float* scores,
                                    std::uint32_t* out_validity,
                                    DistanceType metric,
                                    bool nullable,
                                    cudaStream_t stream);

}  // namespace cuvs::distance::detail
