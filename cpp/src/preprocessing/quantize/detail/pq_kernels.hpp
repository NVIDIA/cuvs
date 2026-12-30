/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace cuvs::preprocessing::quantize::pq::detail {

template <typename DataT>
cudaError_t launch_col_mean_to_float(
  const DataT* input, int64_t n_rows, int64_t dim, float* out, cudaStream_t stream);

template <typename DataT>
cudaError_t launch_map_to_float(const DataT* in, int64_t n, float* out, cudaStream_t stream);

cudaError_t launch_float_to_half(const float* in, int64_t n, half* out, cudaStream_t stream);

cudaError_t launch_subtract_vq_centers(float* trainset,
                                       const uint32_t* vq_labels,
                                       const float* vq_centers,
                                       int64_t n_rows,
                                       int64_t dim,
                                       cudaStream_t stream);

template <typename DataT>
cudaError_t launch_process_and_fill_codes(uint8_t* out_codes,
                                          int64_t n_rows,
                                          int64_t codes_rowlen,
                                          const DataT* dataset,
                                          int64_t dim,
                                          const float* pq_centers,
                                          uint32_t pq_book_size,
                                          uint32_t pq_len,
                                          const float* vq_centers,
                                          const uint32_t* vq_labels,
                                          uint32_t rows_in_smem,
                                          uint32_t pq_bits,
                                          bool inline_vq_labels,
                                          cudaStream_t stream);

cudaError_t launch_process_and_fill_codes_subspaces(uint8_t* out_codes,
                                                    int64_t n_rows,
                                                    int64_t codes_rowlen,
                                                    const float* dataset,
                                                    int64_t dim,
                                                    const float* pq_centers,
                                                    uint32_t pq_len,
                                                    const float* vq_centers,
                                                    const uint32_t* vq_labels,
                                                    uint32_t pq_bits,
                                                    uint32_t shared_memory_bytes,
                                                    cudaStream_t stream);

cudaError_t launch_reconstruct_vectors(const uint8_t* codes,
                                       int64_t n_rows,
                                       int64_t codes_rowlen,
                                       float* out_vectors,
                                       int64_t dim,
                                       const float* pq_centers,
                                       uint32_t pq_len,
                                       const float* vq_centers,
                                       const uint32_t* vq_labels,
                                       uint32_t pq_bits,
                                       bool use_subspaces,
                                       cudaStream_t stream);

}  // namespace cuvs::preprocessing::quantize::pq::detail
