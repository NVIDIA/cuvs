/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../core/nvtx.hpp"
#include "ivf_pq_search.cuh"

#include <cuda/memory_resource>
#include <cuvs/distance/distance.hpp>
#include <cuvs/selection/select_k.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/gemm.cuh>
#include <raft/matrix/detail/select_k-inl.cuh>
#include <raft/matrix/detail/select_radix.cuh>
#include <raft/matrix/detail/select_warpsort.cuh>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <optional>

namespace cuvs::neighbors::ivf_pq::detail {

template <template <int, bool, typename, typename> class WarpSortClass,
          typename T,
          typename IdxT,
          typename RowLayout,
          int Capacity = raft::matrix::detail::select::warpsort::kMaxCapacity>
void launch_warpsort_ascending(int k,
                               size_t batch_size,
                               size_t len,
                               int num_blocks,
                               int block_dim,
                               size_t smem_size,
                               const T* in_key,
                               const IdxT* in_idx,
                               const IdxT* in_indptr,
                               T* out_key,
                               IdxT* out_idx,
                               cuda::stream_ref stream)
{
  const int capacity = raft::bound_by_power_of_two(k);
  if constexpr (Capacity > 1) {
    if (capacity < Capacity) {
      return launch_warpsort_ascending<WarpSortClass, T, IdxT, RowLayout, Capacity / 2>(k,
                                                                                        batch_size,
                                                                                        len,
                                                                                        num_blocks,
                                                                                        block_dim,
                                                                                        smem_size,
                                                                                        in_key,
                                                                                        in_idx,
                                                                                        in_indptr,
                                                                                        out_key,
                                                                                        out_idx,
                                                                                        stream);
    }
  }
  ASSERT(capacity <= Capacity, "Requested k is too big (%d)", k);

  constexpr size_t kMaxGridDimY = 32768;
  size_t g_offset               = 0;
  for (size_t offset = 0; offset < batch_size; offset += kMaxGridDimY) {
    size_t batch_chunk = std::min<size_t>(kMaxGridDimY, batch_size - offset);
    dim3 gs(num_blocks, batch_chunk, 1);
    raft::launch_kernel({stream, smem_size},
                        gs,
                        block_dim,
                        raft::matrix::detail::select::warpsort::
                          block_kernel<WarpSortClass, Capacity, true, T, IdxT, RowLayout>,
                        in_key,
                        in_idx,
                        in_indptr,
                        g_offset,
                        IdxT(len),
                        k,
                        out_key,
                        out_idx);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    out_key += batch_chunk * num_blocks * k;
    out_idx += batch_chunk * num_blocks * k;
    g_offset += batch_chunk;
  }
}

template <template <int, bool, typename, typename> class WarpSortClass, typename T, typename IdxT>
void select_k_warpsort_ascending(raft::resources const& res,
                                 const T* in,
                                 size_t batch_size,
                                 size_t len,
                                 int k,
                                 T* out,
                                 IdxT* out_idx)
{
  namespace warpsort = raft::matrix::detail::select::warpsort;
  using row_layout   = raft::matrix::detail::select::dense_layout<IdxT>;

  int num_of_block = 0;
  int num_of_warp  = 0;
  warpsort::calc_launch_parameter<WarpSortClass, T, IdxT>(
    res, batch_size, len, k, &num_of_block, &num_of_warp);

  auto stream = raft::resource::get_cuda_stream(res);
  auto mr     = raft::resource::get_workspace_resource_ref(res);
  rmm::device_uvector<T> tmp_val(num_of_block * k * batch_size, stream, mr);
  rmm::device_uvector<IdxT> tmp_idx(num_of_block * k * batch_size, stream, mr);

  if (raft::resource::get_dry_run_flag(res)) { return; }

  int capacity   = raft::bound_by_power_of_two(k);
  int warp_width = std::min(capacity, raft::WarpSize);

  T* result_val    = (num_of_block == 1) ? out : tmp_val.data();
  IdxT* result_idx = (num_of_block == 1) ? out_idx : tmp_idx.data();
  int block_dim    = num_of_warp * warp_width;
  int smem_size    = warpsort::calc_smem_size_for_block_wide<T, IdxT>(num_of_warp, k);
  smem_size = std::max<int>(smem_size, WarpSortClass<1, true, T, IdxT>::mem_required(block_dim));

  launch_warpsort_ascending<WarpSortClass, T, IdxT, row_layout>(k,
                                                                batch_size,
                                                                len,
                                                                num_of_block,
                                                                block_dim,
                                                                smem_size,
                                                                in,
                                                                nullptr,
                                                                nullptr,
                                                                result_val,
                                                                result_idx,
                                                                stream);

  if (num_of_block > 1) {
    launch_warpsort_ascending<WarpSortClass, T, IdxT, row_layout>(k,
                                                                  batch_size,
                                                                  k * num_of_block,
                                                                  1,
                                                                  block_dim,
                                                                  smem_size,
                                                                  tmp_val.data(),
                                                                  tmp_idx.data(),
                                                                  nullptr,
                                                                  out,
                                                                  out_idx,
                                                                  stream);
  }
}

// Compile-time Ascending=true, unsorted, kAuto select_k for int32_t coarse distances so only
// the needed warpsort<true> and radix<11> kernels are instantiated.
void select_k_min_int32_u32(raft::resources const& handle,
                            const int32_t* in_val,
                            size_t batch_size,
                            size_t len,
                            int k,
                            int32_t* out_val,
                            uint32_t* out_idx)
{
  using raft::matrix::SelectAlgo;
  namespace warpsort = raft::matrix::detail::select::warpsort;
  using row_layout   = raft::matrix::detail::select::dense_layout<uint32_t>;

  auto algo = raft::matrix::detail::choose_select_k_algorithm(batch_size, len, k);
  switch (algo) {
    case SelectAlgo::kRadix11bits:
    case SelectAlgo::kRadix11bitsExtraPass: {
      bool fused_last_filter = (algo == SelectAlgo::kRadix11bits);
      raft::matrix::detail::select::radix::select_k<int32_t, uint32_t, 11, 512, row_layout>(
        handle,
        in_val,
        nullptr,
        batch_size,
        len,
        k,
        out_val,
        out_idx,
        true,
        fused_last_filter,
        nullptr);
      return;
    }
    case SelectAlgo::kWarpDistributedShm:
      return select_k_warpsort_ascending<warpsort::warp_sort_distributed_ext, int32_t, uint32_t>(
        handle, in_val, batch_size, len, k, out_val, out_idx);
    case SelectAlgo::kWarpImmediate:
      return select_k_warpsort_ascending<warpsort::warp_sort_immediate, int32_t, uint32_t>(
        handle, in_val, batch_size, len, k, out_val, out_idx);
    default: RAFT_FAIL("Unexpected select_k algorithm (%d)", int(algo));
  }
}

/**
 * Select the clusters to probe and, as a side-effect, translate the queries type `T -> float`
 *
 * Assuming the number of clusters is not that big (a few thousands), we do a plain GEMM
 * followed by select_k to select the clusters to probe. There's no need to return the similarity
 * scores here.
 */
void select_clusters(raft::resources const& handle,
                     uint32_t* clusters_to_probe,  // [n_queries, n_probes]
                     float* float_queries,         // [n_queries, dim_ext]
                     uint32_t n_queries,
                     uint32_t n_probes,
                     uint32_t n_lists,
                     uint32_t dim,
                     uint32_t dim_ext,
                     cuvs::distance::DistanceType metric,
                     const void* queries,           // [n_queries, dim]
                     const float* cluster_centers,  // [n_lists, dim_ext]
                     cuda::mr::device_resource_ref mr,
                     const query_converter& converter)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "ivf_pq::search::select_clusters(n_probes = %u, n_queries = %u, n_lists = %u, dim = %u)",
    n_probes,
    n_queries,
    n_lists,
    dim);
  auto stream = raft::resource::get_cuda_stream(handle);
  /* NOTE[qc_distances]

  We compute query-center distances to choose the clusters to probe.
  We accomplish that with just one GEMM operation thanks to some preprocessing:

    L2 distance:
      cluster_centers[i, dim()] contains the squared norm of the center vector i;
      we extend the dimension K of the GEMM to compute it together with all the dot products:

      `qc_distances[i, j] = |cluster_centers[j]|^2 - 2 * (queries[i], cluster_centers[j])`

      This is a monotonous mapping of the proper L2 distance.

    IP distance:
      `qc_distances[i, j] = - (queries[i], cluster_centers[j])`

      This is a negative inner-product distance. We minimize it to find the similar clusters.

      NB: qc_distances is NOT used further in ivfpq_search.

    Cosine distance:
      `qc_distances[i, j] = - (queries[i], cluster_centers[j])`

      This is a negative inner-product distance. The queries and cluster centers are row normalized.
      We minimize it to find the similar clusters.

      NB: qc_distances is NOT used further in ivfpq_search.
 */
  converter.to_float(handle, float_queries, queries, n_queries, dim, dim_ext, metric);

  float alpha;
  float beta;
  switch (metric) {
    case cuvs::distance::DistanceType::L2SqrtExpanded:
    case cuvs::distance::DistanceType::L2Expanded: {
      alpha = -2.0;
      beta  = 0.0;
    } break;
    case cuvs::distance::DistanceType::CosineExpanded:
    case cuvs::distance::DistanceType::InnerProduct: {
      alpha = -1.0;
      beta  = 0.0;
    } break;
    default: RAFT_FAIL("Unsupported distance type %d.", int(metric));
  }
  rmm::device_uvector<float> qc_distances(size_t(n_queries) * size_t(n_lists), stream, mr);
  raft::linalg::gemm(handle,
                     true,
                     false,
                     n_lists,
                     n_queries,
                     dim_ext,
                     &alpha,
                     cluster_centers,
                     dim_ext,
                     float_queries,
                     dim_ext,
                     &beta,
                     qc_distances.data(),
                     n_lists,
                     stream.get());

  // Select neighbor clusters for each query.
  rmm::device_uvector<float> cluster_dists(size_t(n_queries) * size_t(n_probes), stream, mr);
  cuvs::selection::select_k(
    handle,
    raft::make_device_matrix_view<const float, int64_t>(qc_distances.data(), n_queries, n_lists),
    std::nullopt,
    raft::make_device_matrix_view<float, int64_t>(cluster_dists.data(), n_queries, n_probes),
    raft::make_device_matrix_view<uint32_t, int64_t>(clusters_to_probe, n_queries, n_probes),
    true);
}

void select_clusters(raft::resources const& handle,
                     uint32_t* clusters_to_probe,  // [n_queries, n_probes]
                     int8_t* float_queries,        // [n_queries, dim_ext]
                     uint32_t n_queries,
                     uint32_t n_probes,
                     uint32_t n_lists,
                     uint32_t dim,
                     uint32_t dim_ext,
                     cuvs::distance::DistanceType metric,
                     const void* queries,            // [n_queries, dim]
                     const int8_t* cluster_centers,  // [n_lists, dim_ext]
                     cuda::mr::device_resource_ref mr,
                     const query_converter& converter)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "ivf_pq::search::select_clusters(n_probes = %u, n_queries = %u, n_lists = %u, dim = %u)",
    n_probes,
    n_queries,
    n_lists,
    dim);
  auto stream = raft::resource::get_cuda_stream(handle);
  converter.to_int8(handle, float_queries, queries, n_queries, dim, dim_ext, metric);

  using dist_type = int32_t;
  dist_type alpha;
  dist_type beta;
  switch (metric) {
    case cuvs::distance::DistanceType::L2SqrtExpanded:
    case cuvs::distance::DistanceType::L2Expanded: {
      alpha = -2;
      beta  = 0;
    } break;
    case cuvs::distance::DistanceType::CosineExpanded:
    case cuvs::distance::DistanceType::InnerProduct: {
      alpha = -1;
      beta  = 0;
    } break;
    default: RAFT_FAIL("Unsupported distance type %d.", int(metric));
  }
  rmm::device_uvector<dist_type> qc_distances(size_t(n_queries) * size_t(n_lists), stream, mr);
  raft::linalg::gemm(handle,
                     true,
                     false,
                     n_lists,
                     n_queries,
                     dim_ext,
                     &alpha,
                     cluster_centers,
                     dim_ext,
                     float_queries,
                     dim_ext,
                     &beta,
                     qc_distances.data(),
                     n_lists,
                     stream.get());

  // Select neighbor clusters for each query.
  rmm::device_uvector<dist_type> cluster_dists(size_t(n_queries) * size_t(n_probes), stream, mr);
  select_k_min_int32_u32(handle,
                         qc_distances.data(),
                         n_queries,
                         n_lists,
                         n_probes,
                         cluster_dists.data(),
                         clusters_to_probe);
}

void select_clusters(raft::resources const& handle,
                     uint32_t* clusters_to_probe,  // [n_queries, n_probes]
                     half* float_queries,          // [n_queries, dim_ext]
                     uint32_t n_queries,
                     uint32_t n_probes,
                     uint32_t n_lists,
                     uint32_t dim,
                     uint32_t dim_ext,
                     cuvs::distance::DistanceType metric,
                     const void* queries,          // [n_queries, dim]
                     const half* cluster_centers,  // [n_lists, dim_ext]
                     cuda::mr::device_resource_ref mr,
                     const query_converter& converter)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "ivf_pq::search::select_clusters(n_probes = %u, n_queries = %u, n_lists = %u, dim = %u)",
    n_probes,
    n_queries,
    n_lists,
    dim);
  auto stream = raft::resource::get_cuda_stream(handle);
  converter.to_half(handle, float_queries, queries, n_queries, dim, dim_ext, metric);

  using dist_type = half;
  dist_type alpha;
  dist_type beta;
  switch (metric) {
    case cuvs::distance::DistanceType::L2SqrtExpanded:
    case cuvs::distance::DistanceType::L2Expanded: {
      alpha = -2.0;
      beta  = 0.0;
    } break;
    case cuvs::distance::DistanceType::CosineExpanded:
    case cuvs::distance::DistanceType::InnerProduct: {
      alpha = -1.0;
      beta  = 0.0;
    } break;
    default: RAFT_FAIL("Unsupported distance type %d.", int(metric));
  }
  rmm::device_uvector<dist_type> qc_distances(size_t(n_queries) * size_t(n_lists), stream, mr);
  raft::linalg::gemm(handle,
                     true,
                     false,
                     n_lists,
                     n_queries,
                     dim_ext,
                     &alpha,
                     cluster_centers,
                     dim_ext,
                     float_queries,
                     dim_ext,
                     &beta,
                     qc_distances.data(),
                     n_lists,
                     stream.get());

  // Select neighbor clusters for each query.
  rmm::device_uvector<dist_type> cluster_dists(size_t(n_queries) * size_t(n_probes), stream, mr);
  cuvs::selection::select_k(
    handle,
    raft::make_device_matrix_view<const dist_type, int64_t>(
      qc_distances.data(), n_queries, n_lists),
    std::nullopt,
    raft::make_device_matrix_view<dist_type, int64_t>(cluster_dists.data(), n_queries, n_probes),
    raft::make_device_matrix_view<uint32_t, int64_t>(clusters_to_probe, n_queries, n_probes),
    true);
}

}  // namespace cuvs::neighbors::ivf_pq::detail
