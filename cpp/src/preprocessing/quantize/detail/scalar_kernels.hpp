/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::preprocessing::quantize::scalar::detail {

template <typename T>
size_t quantile_sort_workspace_bytes(int64_t n, cudaStream_t stream);

template <typename T>
void launch_quantile_sort(
  void* workspace, size_t workspace_bytes, T* data, int64_t n, cudaStream_t stream);

template <typename T, typename QuantI>
void launch_scalar_quantize(
  const T* in, QuantI* out, int64_t n, T min_val, T max_val, cudaStream_t stream);

template <typename T, typename QuantI>
void launch_scalar_dequantize(
  const QuantI* in, T* out, int64_t n, T min_val, T max_val, cudaStream_t stream);

}  // namespace cuvs::preprocessing::quantize::scalar::detail
