/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "detail/single_linkage_mst.hpp"
#include "detail/single_linkage_ops.hpp"

#include <raft/core/resources.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::cluster::agglomerative::detail {

void launch_masked_l2_nn_connectivities_i64(raft::resources const& handle,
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

MstEdges<int> launch_raft_mst_i32(raft::resources const& handle,
                                  const int* indptr,
                                  const int* indices,
                                  const float* weights,
                                  int m,
                                  size_t nnz,
                                  int* color,
                                  cudaStream_t stream,
                                  bool symmetrize_output,
                                  bool initialize_colors);

MstEdges<int64_t> launch_raft_mst_i64(raft::resources const& handle,
                                      const int64_t* indptr,
                                      const int64_t* indices,
                                      const float* weights,
                                      int64_t m,
                                      size_t nnz,
                                      int64_t* color,
                                      cudaStream_t stream,
                                      bool symmetrize_output,
                                      bool initialize_colors);

}  // namespace cuvs::cluster::agglomerative::detail
