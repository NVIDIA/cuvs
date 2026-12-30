/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "single_linkage_connect_kernels.hpp"

#include "../distance/masked_nn.cuh"
#include "../sparse/neighbors/detail/cross_component_nn.cuh"

#include <raft/core/device_mdspan.hpp>
#include <raft/core/kvp.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/sparse/solver/mst.cuh>

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace cuvs::cluster::agglomerative::detail {

using RaftKvp64 = raft::KeyValuePair<int64_t, float>;
static_assert(sizeof(SingleLinkageKvp) == sizeof(RaftKvp64));
static_assert(alignof(SingleLinkageKvp) == alignof(RaftKvp64));
static_assert(offsetof(SingleLinkageKvp, key) == offsetof(RaftKvp64, key));
static_assert(offsetof(SingleLinkageKvp, value) == offsetof(RaftKvp64, value));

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
                                            float* core_dists)
{
  using KvpT = raft::KeyValuePair<int64_t, float>;
  auto out =
    raft::make_device_vector_view<KvpT, int64_t>(reinterpret_cast<KvpT*>(kvp_out), rows_per_batch);
  auto x_v  = raft::make_device_matrix_view<const float, int64_t>(X_batch, rows_per_batch, n_cols);
  auto y_v  = raft::make_device_matrix_view<const float, int64_t>(X_full, n_rows, n_cols);
  auto xn_v = raft::make_device_vector_view<const float, int64_t>(x_norm_batch, rows_per_batch);
  auto yn_v = raft::make_device_vector_view<const float, int64_t>(x_norm_full, n_rows);
  auto adj_v =
    raft::make_device_matrix_view<const bool, int64_t>(adj, rows_per_batch, n_components);
  auto grp_v = raft::make_device_vector_view<const int64_t, int64_t>(group_idxs, n_components);

  if (core_dists != nullptr) {
    using RedOp =
      cuvs::sparse::neighbors::detail::MutualReachabilityFixConnectivitiesRedOp<int64_t, float>;
    using ParamT = cuvs::distance::masked_l2_nn_params<RedOp, RedOp>;
    RedOp op{core_dists, n_rows};
    ParamT params{op, op, true, true};
    cuvs::distance::masked_l2_nn<float, KvpT, int64_t, RedOp, RedOp>(
      handle, params, x_v, y_v, xn_v, yn_v, adj_v, grp_v, out);
  } else {
    using RedOp  = cuvs::sparse::neighbors::detail::FixConnectivitiesRedOp<int64_t, float>;
    using ParamT = cuvs::distance::masked_l2_nn_params<RedOp, RedOp>;
    RedOp op{n_rows};
    ParamT params{op, op, true, true};
    cuvs::distance::masked_l2_nn<float, KvpT, int64_t, RedOp, RedOp>(
      handle, params, x_v, y_v, xn_v, yn_v, adj_v, grp_v, out);
  }
}

MstEdges<int> launch_raft_mst_i32(raft::resources const& handle,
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
  auto coo = raft::sparse::solver::mst<int, int, float, double>(handle,
                                                                indptr,
                                                                indices,
                                                                weights,
                                                                m,
                                                                static_cast<int>(nnz),
                                                                color,
                                                                stream,
                                                                symmetrize_output,
                                                                initialize_colors);
  MstEdges<int> out(stream);
  out.src     = std::move(coo.src);
  out.dst     = std::move(coo.dst);
  out.weights = std::move(coo.weights);
  out.n_edges = static_cast<size_t>(coo.n_edges);
  return out;
}

MstEdges<int64_t> launch_raft_mst_i64(raft::resources const& handle,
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
  auto coo = raft::sparse::solver::mst<int64_t, int64_t, float, double>(handle,
                                                                        indptr,
                                                                        indices,
                                                                        weights,
                                                                        m,
                                                                        static_cast<int64_t>(nnz),
                                                                        color,
                                                                        stream,
                                                                        symmetrize_output,
                                                                        initialize_colors);
  MstEdges<int64_t> out(stream);
  out.src     = std::move(coo.src);
  out.dst     = std::move(coo.dst);
  out.weights = std::move(coo.weights);
  out.n_edges = static_cast<size_t>(coo.n_edges);
  return out;
}

}  // namespace cuvs::cluster::agglomerative::detail
