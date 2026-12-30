/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>

#include "../../../detail/jit_lto_kernels/device_primitives.cuh"
#include "ivf_pq_device_types.cuh"

namespace cuvs::neighbors::ivf_pq::detail {

template <uint32_t PqBits>
__device__ uint32_t get_line_width_impl(uint32_t pq_dim)
{
  constexpr uint32_t kChunkSize = (kIndexGroupVecLen * 8u) / PqBits;
  return cuvs::neighbors::detail::jit_device::div_rounding_up_unsafe(pq_dim, kChunkSize) *
         kIndexGroupVecLen;
}

}  // namespace cuvs::neighbors::ivf_pq::detail
