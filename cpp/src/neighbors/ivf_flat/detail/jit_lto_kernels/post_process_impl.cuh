/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cmath>

namespace cuvs::neighbors::ivf_flat::detail {

template <typename T>
__device__ T post_process_identity_impl(T val)
{
  return val;
}

template <typename T>
__device__ T post_process_sqrt_impl(T val)
{
  return sqrt(val);
}

template <typename T>
__device__ T post_process_compose_impl(T val)
{
  return T(1.0f) + (T(-1.0f) * val);
}

}  // namespace cuvs::neighbors::ivf_flat::detail
