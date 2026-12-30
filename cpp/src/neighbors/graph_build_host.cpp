/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuda_fp16.h>
#pragma GCC visibility pop

#include <neighbors/vamana.cuh>

#include <cuvs/neighbors/vamana.hpp>

#include <cstdint>

namespace cuvs::neighbors::vamana {

#define CUVS_INST_VAMANA_BUILD(T, IdxT)                                           \
  auto build(raft::resources const& handle,                                       \
             const cuvs::neighbors::vamana::index_params& params,                 \
             raft::device_matrix_view<const T, int64_t, raft::row_major> dataset) \
    -> cuvs::neighbors::vamana::index<T, IdxT>                                    \
  {                                                                               \
    return cuvs::neighbors::vamana::build<T, IdxT>(handle, params, dataset);      \
  }                                                                               \
  auto build(raft::resources const& handle,                                       \
             const cuvs::neighbors::vamana::index_params& params,                 \
             raft::host_matrix_view<const T, int64_t, raft::row_major> dataset)   \
    -> cuvs::neighbors::vamana::index<T, IdxT>                                    \
  {                                                                               \
    return cuvs::neighbors::vamana::build<T, IdxT>(handle, params, dataset);      \
  }

CUVS_INST_VAMANA_BUILD(float, uint32_t);
CUVS_INST_VAMANA_BUILD(half, uint32_t);
CUVS_INST_VAMANA_BUILD(int8_t, uint32_t);
CUVS_INST_VAMANA_BUILD(uint8_t, uint32_t);

#undef CUVS_INST_VAMANA_BUILD

}  // namespace cuvs::neighbors::vamana
