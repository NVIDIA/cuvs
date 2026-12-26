/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../distance_ops/l2_exp.cuh"
#include "cutlass_base.cuh"
#include "helper_structs.cuh"
#include <raft/core/kvp.hpp>

#include <cstdint>

namespace cuvs::distance::detail {

using kvp_i32_t = raft::KeyValuePair<int, float>;
using kvp_i64_t = raft::KeyValuePair<int64_t, float>;

#define CUVS_INST_CUTLASS_FUSED_DISTANCE_NN(DataT, OutT, IdxT, VecLen)             \
  template void cutlassFusedDistanceNN<DataT,                                      \
                                       DataT,                                      \
                                       OutT,                                       \
                                       IdxT,                                       \
                                       VecLen,                                     \
                                       kvp_cg_min_reduce_op<DataT, IdxT, OutT>,    \
                                       ops::l2_or_cosine_cutlass_op<DataT, DataT>, \
                                       MinAndDistanceReduceOpImpl<IdxT, DataT>,    \
                                       KVPMinReduceImpl<IdxT, DataT>>(             \
    const DataT*,                                                                  \
    const DataT*,                                                                  \
    const DataT*,                                                                  \
    const DataT*,                                                                  \
    IdxT,                                                                          \
    IdxT,                                                                          \
    IdxT,                                                                          \
    IdxT,                                                                          \
    IdxT,                                                                          \
    IdxT,                                                                          \
    OutT*,                                                                         \
    int*,                                                                          \
    kvp_cg_min_reduce_op<DataT, IdxT, OutT>,                                       \
    ops::l2_or_cosine_cutlass_op<DataT, DataT>,                                    \
    MinAndDistanceReduceOpImpl<IdxT, DataT>,                                       \
    KVPMinReduceImpl<IdxT, DataT>,                                                 \
    cudaStream_t)

CUVS_INST_CUTLASS_FUSED_DISTANCE_NN(float, kvp_i32_t, int, 1);
CUVS_INST_CUTLASS_FUSED_DISTANCE_NN(float, kvp_i32_t, int, 2);
CUVS_INST_CUTLASS_FUSED_DISTANCE_NN(float, kvp_i32_t, int, 4);
CUVS_INST_CUTLASS_FUSED_DISTANCE_NN(float, kvp_i64_t, int64_t, 1);
CUVS_INST_CUTLASS_FUSED_DISTANCE_NN(float, kvp_i64_t, int64_t, 2);
CUVS_INST_CUTLASS_FUSED_DISTANCE_NN(float, kvp_i64_t, int64_t, 4);
CUVS_INST_CUTLASS_FUSED_DISTANCE_NN(float, float, int64_t, 1);
CUVS_INST_CUTLASS_FUSED_DISTANCE_NN(float, float, int64_t, 2);
CUVS_INST_CUTLASS_FUSED_DISTANCE_NN(float, float, int64_t, 4);

#undef CUVS_INST_CUTLASS_FUSED_DISTANCE_NN

}  // namespace cuvs::distance::detail
