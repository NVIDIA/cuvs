/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/export.hpp>

#include <cstdint>

// Pure-device subset of <cuvs/neighbors/ivf_pq.hpp> for standalone JIT-LTO fragments.
// Must stay ABI/value-identical to cuvs::neighbors::ivf_pq::{codebook_gen, kIndexGroupSize,
// kIndexGroupVecLen}.
namespace CUVS_EXPORT cuvs {
namespace neighbors {
namespace ivf_pq {

enum class codebook_gen {  // NOLINT
  PER_SUBSPACE = 0,        // NOLINT
  PER_CLUSTER  = 1,        // NOLINT
};

constexpr static uint32_t kIndexGroupSize   = 32;
constexpr static uint32_t kIndexGroupVecLen = 16;

}  // namespace ivf_pq
}  // namespace neighbors
}  // namespace CUVS_EXPORT cuvs
