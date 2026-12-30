/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace cuvs::distance::detail {

// out_kind: 0=Scalar(double), 1=KvpI32, 2=KvpI64
// mode: 0=l2, 1=l2_sqrt, 2=cosine
bool top_1_nn_double_is_sm80_plus();

cudaError_t launch_top_1_nn_double_init(void* output,
                                        int64_t m,
                                        uint8_t out_kind,
                                        cudaStream_t stream);

void launch_top_1_nn_double_cutlass(const double* x,
                                    const double* y,
                                    const double* xn,
                                    const double* yn,
                                    int64_t m,
                                    int64_t n,
                                    int64_t k,
                                    void* output,
                                    uint8_t out_kind,
                                    int* workspace,
                                    uint8_t mode,
                                    cudaStream_t stream);

cudaError_t launch_top_1_nn_double_simt(void* output,
                                        const double* x,
                                        const double* y,
                                        const double* xn,
                                        const double* yn,
                                        int64_t m,
                                        int64_t n,
                                        int64_t k,
                                        int* workspace,
                                        uint8_t out_kind,
                                        uint8_t mode,
                                        int veclen,
                                        bool is_skinny,
                                        cudaStream_t stream);

cudaError_t launch_top_1_nn_double_reduce_min(void* output,
                                              const double* z,
                                              const double* x_norm,
                                              const double* y_norm,
                                              int64_t m,
                                              int64_t n,
                                              uint8_t out_kind,
                                              bool is_cosine,
                                              bool is_sqrt,
                                              bool init_out_buffer,
                                              cudaStream_t stream);

cudaError_t launch_top_1_nn_double_merge_tile(void* current,
                                              const void* candidate,
                                              int64_t rows,
                                              int64_t candidate_offset,
                                              uint8_t out_kind,
                                              cudaStream_t stream);

}  // namespace cuvs::distance::detail
