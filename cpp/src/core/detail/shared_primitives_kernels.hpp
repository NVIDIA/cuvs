/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace cuvs::core::detail {

void launch_row_l2_norm(cudaStream_t stream,
                        const float* input,
                        float* out,
                        int64_t n_rows,
                        int64_t n_cols,
                        bool take_sqrt);

void launch_row_l2_norm(cudaStream_t stream,
                        const double* input,
                        double* out,
                        int64_t n_rows,
                        int64_t n_cols,
                        bool take_sqrt);

void launch_row_l2_norm(cudaStream_t stream,
                        const half* input,
                        float* out,
                        int64_t n_rows,
                        int64_t n_cols,
                        bool take_sqrt);

void launch_row_l2_norm(cudaStream_t stream,
                        const int8_t* input,
                        float* out,
                        int64_t n_rows,
                        int64_t n_cols,
                        bool take_sqrt);

void launch_row_l2_norm(cudaStream_t stream,
                        const uint8_t* input,
                        float* out,
                        int64_t n_rows,
                        int64_t n_cols,
                        bool take_sqrt);

void launch_row_sum(
  cudaStream_t stream, const float* input, float* out, int64_t n_rows, int64_t n_cols);

void launch_row_sum(
  cudaStream_t stream, const double* input, double* out, int64_t n_rows, int64_t n_cols);

void launch_column_mean(
  cudaStream_t stream, const float* input, float* out, int64_t n_rows, int64_t n_cols);

void launch_column_mean(
  cudaStream_t stream, const double* input, double* out, int64_t n_rows, int64_t n_cols);

void launch_histogram_auto_u32(cudaStream_t stream,
                               int32_t* bins,
                               int64_t n_bins,
                               const uint32_t* data,
                               int64_t n_rows,
                               int64_t n_cols);

void launch_gather_rows_device_bytes(cudaStream_t stream,
                                     const void* input,
                                     int64_t ld,
                                     int64_t n_cols,
                                     int elem_bytes,
                                     const int64_t* indices,
                                     int64_t n_samples,
                                     void* output);

void launch_cast_i64_to_i32(cudaStream_t stream, const int64_t* in, int* out, int64_t n);

}  // namespace cuvs::core::detail
