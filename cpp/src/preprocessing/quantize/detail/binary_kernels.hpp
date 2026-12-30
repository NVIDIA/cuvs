/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::preprocessing::quantize::binary::detail {

template <typename T>
void launch_binary_quantization(const T* in_ptr,
                                uint32_t ldi,
                                const T* threshold_ptr,
                                size_t dataset_size,
                                uint32_t dataset_dim,
                                uint8_t* out_ptr,
                                uint32_t ldo,
                                cudaStream_t stream);

void launch_cast_half_to_float(float* dst, const half* src, size_t n, cudaStream_t stream);
void launch_cast_float_to_half(half* dst, const float* src, size_t n, cudaStream_t stream);

void launch_col_mean_f16_in_f32(half* result_ptr,
                                float* accum_buf,
                                const half* src_ptr,
                                uint32_t ld,
                                uint32_t dataset_dim,
                                size_t dataset_size,
                                cudaStream_t stream);

template <typename T>
void launch_column_medians(const T* sampled,
                           T* transposed_scratch,
                           T* out_medians,
                           size_t num_samples,
                           uint32_t dim_chunk,
                           cudaStream_t stream);

}  // namespace cuvs::preprocessing::quantize::binary::detail
