/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/export.hpp>
#include <raft/core/resources.hpp>
#include <raft/sparse/coo.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::cluster::agglomerative::detail {

// Precompiled int64_t O(m) helpers defined in single_linkage_float_i64.cu so
// single_linkage_float.cu reuses their 6-arch CUB/masked_l2_nn kernels instead
// of compiling duplicate int instantiations while keeping O(nnz) MST on int.
CUVS_HIDDEN int get_n_components_i64(int64_t* colors, size_t n_rows, cudaStream_t stream);

CUVS_HIDDEN void cross_component_nn_device_i64(raft::resources const& handle,
                                               raft::sparse::COO<float, int64_t>& out,
                                               const float* X,
                                               const int64_t* orig_colors,
                                               int64_t n_rows,
                                               int64_t n_cols,
                                               int64_t row_batch_size,
                                               int64_t col_batch_size);

CUVS_HIDDEN void sort_mst_edges_i64(
  raft::resources const& handle, int64_t* src, int64_t* dst, float* weights, size_t n_edges);

}  // namespace cuvs::cluster::agglomerative::detail
