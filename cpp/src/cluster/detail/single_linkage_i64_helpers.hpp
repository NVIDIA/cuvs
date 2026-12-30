/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/export.hpp>
#include <cuvs/distance/distance.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resources.hpp>
#include <raft/sparse/coo.hpp>

#include <cuda_runtime_api.h>
#include <rmm/device_uvector.hpp>

#include <cstddef>
#include <cstdint>

namespace cuvs::cluster::agglomerative::detail {

// Precompiled int64_t / float helpers shared across single_linkage_float.cu,
// single_linkage_float_i64.cu, and single_linkage_connect.cu so heavy CUB/Thrust
// sort/scan/symmetrize/masked_l2_nn/gather/scatter kernels are compiled once.
CUVS_EXPORT int get_n_components_i64(int64_t* colors, size_t n_rows, cudaStream_t stream);

CUVS_EXPORT void cross_component_nn_device_i64(raft::resources const& handle,
                                               raft::sparse::COO<float, int64_t>& out,
                                               const float* X,
                                               const int64_t* orig_colors,
                                               int64_t n_rows,
                                               int64_t n_cols,
                                               int64_t row_batch_size,
                                               int64_t col_batch_size);

CUVS_EXPORT void cross_component_nn_device_i64_op(
  raft::resources const& handle,
  raft::sparse::COO<float, int64_t>& connected_edges,
  const float* X,
  int64_t* color,
  size_t m,
  size_t n,
  const float* core_dists,
  bool use_fix_connectivities);

CUVS_EXPORT void build_host_connecting_edges_i64(raft::resources const& handle,
                                                 raft::host_matrix_view<const float, int64_t> X,
                                                 size_t m,
                                                 size_t n,
                                                 int64_t* color,
                                                 const float* core_dists,
                                                 cuvs::distance::DistanceType metric,
                                                 rmm::device_uvector<int64_t>& sym_rows,
                                                 rmm::device_uvector<int64_t>& sym_cols,
                                                 rmm::device_uvector<float>& sym_vals);

CUVS_EXPORT void sort_mst_edges_i64(
  raft::resources const& handle, int64_t* src, int64_t* dst, float* weights, size_t n_edges);

CUVS_EXPORT void build_knn_graph_symmetrized_i64(raft::resources const& handle,
                                                 const float* X,
                                                 int64_t m,
                                                 int64_t n,
                                                 cuvs::distance::DistanceType metric,
                                                 raft::sparse::COO<float, int64_t>& out,
                                                 int c);

}  // namespace cuvs::cluster::agglomerative::detail
