/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

#include <cuvs/distance/distance_type.hpp>

namespace cuvs::neighbors::detail::bbq {

enum class bbq_code_layout {
  packed_1b,
  transposed_2b,
  transposed_4b,
  packed_4b,
  packed_7b,
  packed_8b,
};

/**
 * Bit width of a layout.
 */
constexpr auto get_bit_width(bbq_code_layout layout) noexcept -> uint32_t
{
  switch (layout) {
    case bbq_code_layout::packed_1b: return 1;
    case bbq_code_layout::transposed_2b: return 2;
    case bbq_code_layout::transposed_4b:
    case bbq_code_layout::packed_4b: return 4;
    case bbq_code_layout::packed_7b: return 7;
    case bbq_code_layout::packed_8b: return 8;
  }
  return 0;
}

/**
 * Bit planes a row is sliced into: the transposed layouts hold one plane per code bit, the packed
 * ones are a single dense plane. This is all the tiling and the cross-plane inner products need
 * to know about a layout.
 */
constexpr int get_code_planes(const bbq_code_layout layout)
{
  switch (layout) {
    case bbq_code_layout::transposed_2b: return 2;
    case bbq_code_layout::transposed_4b: return 4;
    default: return 1;
  }
}

struct encoding {
  const uint8_t* codes;
  uint32_t row_bytes;
  const float* lower_intervals;
  const float* dequant_delta;
  const float* dequant_sum_delta;
  const float* additional_corrections;
  const float* row_norm;
};

}  // namespace cuvs::neighbors::detail::bbq
