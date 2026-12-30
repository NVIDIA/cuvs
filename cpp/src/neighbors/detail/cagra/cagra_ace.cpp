/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cagra_ace.cuh"

#include <cuvs/core/cuda_fp16.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/common.hpp>

#include <cstdint>

namespace cuvs::neighbors::cagra::detail {

#define CUVS_INST_BUILD_ACE(T)                                                                   \
  template auto build_ace<T, uint32_t, cuvs::neighbors::host_standard_dataset_view<T, int64_t>>( \
    raft::resources const&,                                                                      \
    const index_params&,                                                                         \
    cuvs::neighbors::host_standard_dataset_view<T, int64_t> const&) -> cuvs::neighbors::cagra::  \
    index<T, uint32_t, cuvs::neighbors::host_standard_dataset_view<T, int64_t>>;                 \
  template auto build_ace<T, uint32_t, cuvs::neighbors::host_padded_dataset_view<T, int64_t>>(   \
    raft::resources const&,                                                                      \
    const index_params&,                                                                         \
    cuvs::neighbors::host_padded_dataset_view<T, int64_t> const&) -> cuvs::neighbors::cagra::    \
    index<T, uint32_t, cuvs::neighbors::host_padded_dataset_view<T, int64_t>>;

CUVS_INST_BUILD_ACE(float);
CUVS_INST_BUILD_ACE(half);
CUVS_INST_BUILD_ACE(int8_t);
CUVS_INST_BUILD_ACE(uint8_t);

#undef CUVS_INST_BUILD_ACE

}  // namespace cuvs::neighbors::cagra::detail
