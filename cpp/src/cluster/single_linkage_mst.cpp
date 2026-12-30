/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "detail/single_linkage_mst.hpp"
#include "single_linkage_connect_kernels.hpp"

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::cluster::agglomerative::detail {

MstEdges<int> mst_solve_i32(raft::resources const& handle,
                            const int* indptr,
                            const int* indices,
                            const float* weights,
                            int m,
                            size_t nnz,
                            int* color,
                            cudaStream_t stream,
                            bool symmetrize_output,
                            bool initialize_colors)
{
  return launch_raft_mst_i32(
    handle, indptr, indices, weights, m, nnz, color, stream, symmetrize_output, initialize_colors);
}

MstEdges<int64_t> mst_solve_i64(raft::resources const& handle,
                                const int64_t* indptr,
                                const int64_t* indices,
                                const float* weights,
                                int64_t m,
                                size_t nnz,
                                int64_t* color,
                                cudaStream_t stream,
                                bool symmetrize_output,
                                bool initialize_colors)
{
  return launch_raft_mst_i64(
    handle, indptr, indices, weights, m, nnz, color, stream, symmetrize_output, initialize_colors);
}

}  // namespace cuvs::cluster::agglomerative::detail
