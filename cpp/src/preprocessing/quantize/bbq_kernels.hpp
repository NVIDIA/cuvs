/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace cuvs::preprocessing::quantize::bbq::detail {

/** The per-row arrays one encoding of the rows is written to, as raw pointers. */
struct quantizer_output {
  uint8_t* codes;
  uint32_t code_row_length;
  float* lower_intervals;
  float* upper_intervals;
  float* additional_corrections;
  int32_t* quantized_component_sums;
  float* row_norm;
};
constexpr int kQuantizeBlockSize        = 128;
constexpr int64_t kQuantizeRowsPerBlock = kQuantizeBlockSize / 32;
void launch_dequant_factors(float* deltas,
                            float* sum_delta,
                            const float* lower,
                            const float* upper,
                            const int32_t* sums,
                            int64_t rows,
                            float scale,
                            cudaStream_t stream);

template <uint32_t bits, bool packed>
void launch_quantize_kernel(const float* dataset,
                            int64_t rows,
                            uint32_t dim,
                            const float* centroid,
                            bool stage_centroid,
                            bool euclidean,
                            float lambda,
                            int iters,
                            quantizer_output out,
                            cudaStream_t stream);

}  // namespace cuvs::preprocessing::quantize::bbq::detail
