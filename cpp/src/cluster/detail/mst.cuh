/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "single_linkage_i64_helpers.hpp"

#include <cuvs/distance/distance.hpp>
#include <raft/core/copy.cuh>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/memory_type.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/sparse/convert/csr.cuh>
#include <raft/sparse/coo.hpp>
#include <raft/sparse/solver/mst.cuh>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#if !defined(CUVS_SINGLE_LINKAGE_USE_I64_HELPERS)
#include "../../sparse/neighbors/cross_component_nn.cuh"
#include <raft/core/device_mdarray.hpp>
#include <raft/label/classlabels.cuh>
#include <raft/linalg/map.cuh>
#include <raft/matrix/detail/gather.cuh>
#include <raft/matrix/diagonal.cuh>

#include <cub/device/device_merge_sort.cuh>
#include <cuda/std/tuple>
#include <rmm/device_buffer.hpp>
#include <thrust/iterator/zip_iterator.h>

#include <algorithm>
#include <random>
#include <tuple>
#include <unordered_map>
#include <vector>
#else
namespace cuvs::sparse::neighbors {
template <typename value_idx, typename value_t>
struct FixConnectivitiesRedOp {
  value_idx m;
  FixConnectivitiesRedOp(value_idx m_) : m(m_) {}
};
template <typename value_idx, typename value_t>
struct MutualReachabilityFixConnectivitiesRedOp {
  const value_t* core_dists;
  value_idx m;
  MutualReachabilityFixConnectivitiesRedOp(const value_t* core_dists_, value_idx m_)
    : core_dists(core_dists_), m(m_)
  {
  }
};
}  // namespace cuvs::sparse::neighbors
#endif

namespace cuvs::cluster::agglomerative::detail {

template <typename value_idx, typename value_t>
void merge_msts(raft::sparse::solver::Graph_COO<value_idx, value_idx, value_t>& coo1,
                raft::sparse::solver::Graph_COO<value_idx, value_idx, value_t>& coo2,
                cudaStream_t stream)
{
  int final_nnz = coo2.n_edges + coo1.n_edges;
  coo1.src.resize(final_nnz, stream);
  coo1.dst.resize(final_nnz, stream);
  coo1.weights.resize(final_nnz, stream);
  raft::copy_async(coo1.src.data() + coo1.n_edges, coo2.src.data(), coo2.n_edges, stream);
  raft::copy_async(coo1.dst.data() + coo1.n_edges, coo2.dst.data(), coo2.n_edges, stream);
  raft::copy_async(coo1.weights.data() + coo1.n_edges, coo2.weights.data(), coo2.n_edges, stream);
  coo1.n_edges = final_nnz;
}

struct mst_edge_cmp {
  template <typename TupleT>
  __host__ __device__ bool operator()(TupleT const& lhs, TupleT const& rhs) const
  {
    auto const lw = cuda::std::get<2>(lhs);
    auto const rw = cuda::std::get<2>(rhs);
    if (lw < rw) return true;
    if (lw > rw) return false;
    auto const ls = cuda::std::get<0>(lhs), ld = cuda::std::get<1>(lhs);
    auto const rs = cuda::std::get<0>(rhs), rd = cuda::std::get<1>(rhs);
    auto const llo = ls < ld ? ls : ld, lhi = ls < ld ? ld : ls;
    auto const rlo = rs < rd ? rs : rd, rhi = rs < rd ? rd : rs;
    if (llo != rlo) return llo < rlo;
    if (lhi != rhi) return lhi < rhi;
    if (ls != rs) return ls < rs;
    return ld < rd;
  }
};

template <typename value_idx, typename value_t>
void sort_mst_edges(
  raft::resources const& handle, value_idx* src, value_idx* dst, value_t* weights, size_t n_edges)
{
  if constexpr (std::is_same_v<value_idx, int64_t> && std::is_same_v<value_t, float>) {
    sort_mst_edges_i64(handle, src, dst, weights, n_edges);
  } else {
#if !defined(CUVS_SINGLE_LINKAGE_USE_I64_HELPERS)
    if (n_edges <= 1) { return; }
    auto stream = raft::resource::get_cuda_stream(handle);
    auto first  = thrust::make_zip_iterator(cuda::std::make_tuple(src, dst, weights));
    mst_edge_cmp cmp{};
    auto const n_items        = static_cast<value_idx>(n_edges);
    size_t temp_storage_bytes = 0;
    RAFT_CUDA_TRY(cub::DeviceMergeSort::SortKeys(
      nullptr, temp_storage_bytes, first, n_items, cmp, stream.get()));
    rmm::device_buffer temp_storage(temp_storage_bytes, stream);
    RAFT_CUDA_TRY(cub::DeviceMergeSort::SortKeys(
      temp_storage.data(), temp_storage_bytes, first, n_items, cmp, stream.get()));
#else
    RAFT_FAIL(
      "sort_mst_edges requires int64_t/float when CUVS_SINGLE_LINKAGE_USE_I64_HELPERS is set");
#endif
  }
}

template <typename value_idx, typename value_t, typename red_op>
void connect_knn_graph(
  raft::resources const& handle,
  raft::device_matrix_view<const value_t, value_idx> X,
  raft::sparse::solver::Graph_COO<value_idx, value_idx, value_t>& msf,
  size_t m,
  size_t n,
  value_idx* color,
  red_op reduction_op,
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2SqrtExpanded)
{
  auto stream = raft::resource::get_cuda_stream(handle);
  raft::sparse::COO<value_t, value_idx> connected_edges(stream.get());

  if constexpr (std::is_same_v<value_idx, int64_t> && std::is_same_v<value_t, float>) {
    using mr_op_t =
      cuvs::sparse::neighbors::MutualReachabilityFixConnectivitiesRedOp<int64_t, float>;
    using fix_op_t          = cuvs::sparse::neighbors::FixConnectivitiesRedOp<int64_t, float>;
    const float* core_dists = nullptr;
    if constexpr (std::is_same_v<red_op, mr_op_t>) { core_dists = reduction_op.core_dists; }
    cross_component_nn_device_i64_op(handle,
                                     connected_edges,
                                     X.data_handle(),
                                     color,
                                     m,
                                     n,
                                     core_dists,
                                     std::is_same_v<red_op, fix_op_t>);
    (void)metric;
  } else {
#if !defined(CUVS_SINGLE_LINKAGE_USE_I64_HELPERS)
    static constexpr size_t default_row_batch_size = 4096;
    static constexpr size_t default_col_batch_size = 16;
    cuvs::sparse::neighbors::cross_component_nn<value_idx, value_t>(
      handle,
      connected_edges,
      X.data_handle(),
      color,
      m,
      n,
      reduction_op,
      std::min(m, default_row_batch_size),
      std::min(n, default_col_batch_size));
#else
    RAFT_FAIL(
      "connect_knn_graph requires int64_t/float when CUVS_SINGLE_LINKAGE_USE_I64_HELPERS is set");
#endif
  }

  rmm::device_uvector<value_idx> indptr2(m + 1, stream);
  raft::sparse::convert::sorted_coo_to_csr(
    connected_edges.rows(), connected_edges.nnz, indptr2.data(), m + 1, stream.get());

  auto new_mst =
    raft::sparse::solver::mst<value_idx, value_idx, value_t, double>(handle,
                                                                     indptr2.data(),
                                                                     connected_edges.cols(),
                                                                     connected_edges.vals(),
                                                                     m,
                                                                     connected_edges.nnz,
                                                                     color,
                                                                     stream.get(),
                                                                     false,
                                                                     false);
  merge_msts<value_idx, value_t>(msf, new_mst, stream.get());
}

template <typename value_idx, typename value_t, typename red_op = raft::identity_op>
void connect_knn_graph(
  raft::resources const& handle,
  raft::host_matrix_view<const value_t, value_idx> X,
  raft::sparse::solver::Graph_COO<value_idx, value_idx, value_t>& msf,
  size_t m,
  size_t n,
  value_idx* color,
  red_op reduction_op                 = red_op{},
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2SqrtExpanded)
{
  auto stream = raft::resource::get_cuda_stream(handle);

  if constexpr (std::is_same_v<value_idx, int64_t> && std::is_same_v<value_t, float>) {
    using mr_op_t =
      cuvs::sparse::neighbors::MutualReachabilityFixConnectivitiesRedOp<int64_t, float>;
    const float* core_dists = nullptr;
    if constexpr (std::is_same_v<red_op, mr_op_t>) { core_dists = reduction_op.core_dists; }
    rmm::device_uvector<int64_t> sym_rows(0, stream);
    rmm::device_uvector<int64_t> sym_cols(0, stream);
    rmm::device_uvector<float> sym_vals(0, stream);
    build_host_connecting_edges_i64(
      handle, X, m, n, color, core_dists, metric, sym_rows, sym_cols, sym_vals);
    rmm::device_uvector<int64_t> indptr2(m + 1, stream);
    raft::sparse::convert::sorted_coo_to_csr(
      sym_rows.data(), sym_rows.size(), indptr2.data(), m + 1, stream.get());
    auto new_mst = raft::sparse::solver::mst<int64_t, int64_t, float, double>(handle,
                                                                              indptr2.data(),
                                                                              sym_cols.data(),
                                                                              sym_vals.data(),
                                                                              m,
                                                                              sym_rows.size(),
                                                                              color,
                                                                              stream.get(),
                                                                              false,
                                                                              false);
    merge_msts<int64_t, float>(msf, new_mst, stream.get());
  } else {
    RAFT_FAIL("host connect_knn_graph is only supported for int64_t/float");
  }
}

template <typename value_idx,
          typename value_t,
          typename red_op,
          bool EnableDevice = true,
          bool EnableHost   = true>
void build_sorted_mst(
  raft::resources const& handle,
  const value_t* X,
  const value_idx* indptr,
  const value_idx* indices,
  const value_t* pw_dists,
  size_t m,
  size_t n,
  value_idx* mst_src,
  value_idx* mst_dst,
  value_t* mst_weight,
  value_idx* color,
  size_t nnz,
  red_op reduction_op,
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2SqrtExpanded,
  int max_iter                        = 10)
{
  auto stream = raft::resource::get_cuda_stream(handle);

  auto mst_coo = raft::sparse::solver::mst<value_idx, value_idx, value_t, double>(
    handle, indptr, indices, pw_dists, (value_idx)m, nnz, color, stream.get(), false, true);

  int iters        = 1;
  int n_components = 0;
  if constexpr (std::is_same_v<value_idx, int64_t>) {
    n_components = get_n_components_i64(color, m, stream.get());
  } else {
#if !defined(CUVS_SINGLE_LINKAGE_USE_I64_HELPERS)
    n_components = cuvs::sparse::neighbors::get_n_components(color, m, stream.get());
#else
    RAFT_FAIL("build_sorted_mst requires int64_t when CUVS_SINGLE_LINKAGE_USE_I64_HELPERS is set");
#endif
  }

  bool data_on_device = EnableDevice;
  if constexpr (EnableDevice && EnableHost) {
    auto const x_type = raft::get_pointer_memory_info(X).type;
    data_on_device    = x_type == raft::memory_type::device || x_type == raft::memory_type::managed;
  }

  while (n_components > 1 && iters < max_iter) {
    if constexpr (EnableDevice && EnableHost) {
      if (data_on_device) {
        connect_knn_graph<value_idx, value_t>(
          handle,
          raft::make_device_matrix_view<const value_t, value_idx>(X, m, n),
          mst_coo,
          m,
          n,
          color,
          reduction_op);
      } else {
        connect_knn_graph<value_idx, value_t>(
          handle,
          raft::make_host_matrix_view<const value_t, value_idx>(X, m, n),
          mst_coo,
          m,
          n,
          color,
          reduction_op,
          metric);
      }
    } else if constexpr (EnableDevice) {
      connect_knn_graph<value_idx, value_t>(
        handle,
        raft::make_device_matrix_view<const value_t, value_idx>(X, m, n),
        mst_coo,
        m,
        n,
        color,
        reduction_op);
    } else if constexpr (EnableHost) {
      connect_knn_graph<value_idx, value_t>(
        handle,
        raft::make_host_matrix_view<const value_t, value_idx>(X, m, n),
        mst_coo,
        m,
        n,
        color,
        reduction_op,
        metric);
    }

    iters++;
    if constexpr (std::is_same_v<value_idx, int64_t>) {
      n_components = get_n_components_i64(color, m, stream.get());
    } else {
#if !defined(CUVS_SINGLE_LINKAGE_USE_I64_HELPERS)
      n_components = cuvs::sparse::neighbors::get_n_components(color, m, stream.get());
#endif
    }
  }

  ASSERT(n_components == 1,
         "KNN graph could not be connected in %d iterations. Please verify that the input data "
         "does not contain any NaN values or increase the value of c.",
         max_iter);

  sort_mst_edges<value_idx, value_t>(
    handle, mst_coo.src.data(), mst_coo.dst.data(), mst_coo.weights.data(), mst_coo.n_edges);

  raft::copy_async(mst_src, mst_coo.src.data(), mst_coo.n_edges, stream);
  raft::copy_async(mst_dst, mst_coo.dst.data(), mst_coo.n_edges, stream);
  raft::copy_async(mst_weight, mst_coo.weights.data(), mst_coo.n_edges, stream);
}

}  // namespace cuvs::cluster::agglomerative::detail
