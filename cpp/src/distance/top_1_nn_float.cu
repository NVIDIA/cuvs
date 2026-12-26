/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#define CUVS_FUSED_DISTANCE_NN_USE_EXTERN_CUTLASS
#include "fused_distance_nn.cuh"

namespace cuvs::distance {

#define CUVS_INSTANTIATE_TOP_1_NN_WORKSPACE_SIZE(DataT, IdxT)            \
  template CUVS_EXPORT std::size_t top_1_nn_workspace_size<DataT, IdxT>( \
    IdxT, IdxT, IdxT, const detail::Top1nnTuning&, detail::Top1nnBackend, bool)

#define CUVS_INSTANTIATE_PROBE_TOP_1_NN(DataT, IdxT)                         \
  template CUVS_EXPORT detail::Top1nnPlan<IdxT> probe_top_1_nn<DataT, IdxT>( \
    raft::resources const&,                                                  \
    const DataT*,                                                            \
    const DataT*,                                                            \
    IdxT,                                                                    \
    IdxT,                                                                    \
    IdxT,                                                                    \
    const detail::Top1nnTuning&,                                             \
    DistanceType,                                                            \
    detail::Top1nnBackend,                                                   \
    bool,                                                                    \
    bool)

#define CUVS_INSTANTIATE_TOP_1_NN(DataT, IdxT, NormT, OutputKind)                            \
  template CUVS_EXPORT void                                                                  \
  top_1_nn<DataT, IdxT, typename detail::Top1nnOutputTypes<DataT, IdxT>::OutputKind, NormT>( \
    raft::resources const&,                                                                  \
    typename detail::Top1nnOutputTypes<DataT, IdxT>::OutputKind,                             \
    const DataT*,                                                                            \
    const DataT*,                                                                            \
    const NormT*,                                                                            \
    const NormT*,                                                                            \
    IdxT,                                                                                    \
    IdxT,                                                                                    \
    IdxT,                                                                                    \
    const detail::Top1nnTuning&,                                                             \
    void*,                                                                                   \
    std::size_t,                                                                             \
    bool,                                                                                    \
    bool,                                                                                    \
    bool,                                                                                    \
    DistanceType,                                                                            \
    float,                                                                                   \
    const detail::Top1nnPlan<IdxT>&)

CUVS_INSTANTIATE_TOP_1_NN_WORKSPACE_SIZE(float, int);
CUVS_INSTANTIATE_TOP_1_NN_WORKSPACE_SIZE(float, int64_t);

CUVS_INSTANTIATE_PROBE_TOP_1_NN(float, int);
CUVS_INSTANTIATE_PROBE_TOP_1_NN(float, int64_t);

CUVS_INSTANTIATE_TOP_1_NN(float, int, float, kvp);
CUVS_INSTANTIATE_TOP_1_NN(float, int, float, scalar);
CUVS_INSTANTIATE_TOP_1_NN(float, int, float, separate);
CUVS_INSTANTIATE_TOP_1_NN(float, int64_t, float, kvp);
CUVS_INSTANTIATE_TOP_1_NN(float, int64_t, float, scalar);
CUVS_INSTANTIATE_TOP_1_NN(float, int64_t, float, separate);

#undef CUVS_INSTANTIATE_TOP_1_NN_WORKSPACE_SIZE
#undef CUVS_INSTANTIATE_PROBE_TOP_1_NN
#undef CUVS_INSTANTIATE_TOP_1_NN

}  // namespace cuvs::distance
