/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "single_linkage_ops.hpp"

#include <raft/core/resources.hpp>

#include <cuda_runtime_api.h>
#include <rmm/device_uvector.hpp>

#include <cstddef>
#include <cstdint>

namespace cuvs::cluster::agglomerative::detail {

template <typename IdxT>
struct MstEdges {
  rmm::device_uvector<IdxT> src;
  rmm::device_uvector<IdxT> dst;
  rmm::device_uvector<float> weights;
  size_t n_edges;

  explicit MstEdges(cudaStream_t stream)
    : src(0, stream), dst(0, stream), weights(0, stream), n_edges(0)
  {
  }
};

// Defined in single_linkage_mst.cu
MstEdges<int> mst_solve_i32(raft::resources const& handle,
                            const int* indptr,
                            const int* indices,
                            const float* weights,
                            int m,
                            size_t nnz,
                            int* color,
                            cudaStream_t stream,
                            bool symmetrize_output,
                            bool initialize_colors);

MstEdges<int64_t> mst_solve_i64(raft::resources const& handle,
                                const int64_t* indptr,
                                const int64_t* indices,
                                const float* weights,
                                int64_t m,
                                size_t nnz,
                                int64_t* color,
                                cudaStream_t stream,
                                bool symmetrize_output,
                                bool initialize_colors);

// Defined in single_linkage_connect.cu
void masked_l2_nn_connectivities_i64(raft::resources const& handle,
                                     const float* X_batch,
                                     const float* X_full,
                                     const float* x_norm_batch,
                                     const float* x_norm_full,
                                     const bool* adj,
                                     const int64_t* group_idxs,
                                     SingleLinkageKvp* kvp_out,
                                     int64_t rows_per_batch,
                                     int64_t n_rows,
                                     int64_t n_cols,
                                     int64_t n_components,
                                     float* core_dists);

}  // namespace cuvs::cluster::agglomerative::detail
