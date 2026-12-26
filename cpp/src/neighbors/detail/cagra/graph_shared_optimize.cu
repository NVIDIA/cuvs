/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../ivf_common.cuh"
#include "graph_core.cuh"
#include "graph_shared.cuh"
#include "search_multi_kernel_helpers.cuh"

#include <raft/core/device_mdspan.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/linalg/map.cuh>
#include <raft/linalg/matrix_vector_op.cuh>
#include <raft/util/cuda_utils.cuh>

namespace cuvs::neighbors::cagra::detail::graph {

void optimize_device_graph(
  raft::resources const& res,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> output_graph,
  bool guarantee_connectivity)
{
  optimize(res, knn_graph, output_graph, guarantee_connectivity);
}

void optimize_graph(raft::resources const& res,
                    raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
                    raft::host_matrix_view<uint32_t, int64_t, raft::row_major> output_graph,
                    bool guarantee_connectivity,
                    bool use_gpu_for_mst_optimization,
                    double variable_graph_degree_fraction)
{
  optimize(res,
           knn_graph,
           output_graph,
           guarantee_connectivity,
           use_gpu_for_mst_optimization,
           variable_graph_degree_fraction);
}

void optimize_graph(raft::resources const& res,
                    raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
                    raft::device_matrix_view<uint32_t, int64_t, raft::row_major> output_graph,
                    bool guarantee_connectivity,
                    bool use_gpu_for_mst_optimization,
                    double variable_graph_degree_fraction)
{
  optimize(res,
           knn_graph,
           output_graph,
           guarantee_connectivity,
           use_gpu_for_mst_optimization,
           variable_graph_degree_fraction);
}

void optimize_graph(raft::resources const& res,
                    raft::device_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
                    raft::host_matrix_view<uint32_t, int64_t, raft::row_major> output_graph,
                    bool guarantee_connectivity,
                    bool use_gpu_for_mst_optimization,
                    double variable_graph_degree_fraction)
{
  optimize(res,
           knn_graph,
           output_graph,
           guarantee_connectivity,
           use_gpu_for_mst_optimization,
           variable_graph_degree_fraction);
}

void optimize_graph(raft::resources const& res,
                    raft::device_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
                    raft::device_matrix_view<uint32_t, int64_t, raft::row_major> output_graph,
                    bool guarantee_connectivity,
                    bool use_gpu_for_mst_optimization,
                    double variable_graph_degree_fraction)
{
  optimize(res,
           knn_graph,
           output_graph,
           guarantee_connectivity,
           use_gpu_for_mst_optimization,
           variable_graph_degree_fraction);
}

}  // namespace cuvs::neighbors::cagra::detail::graph

namespace cuvs::neighbors::cagra::detail {
namespace {

__global__ void scale_float_vector_kernel(float* data, int64_t n, float scale)
{
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    data[i] *= scale;
  }
}

template <typename OutputIdxT>
void decode_partition_results_impl(raft::resources const& res,
                                   const uint32_t* intermediate_neighbors,
                                   const uint32_t* positions,
                                   uint32_t* partition_ids,
                                   OutputIdxT* neighbors,
                                   int64_t chunk_queries,
                                   int64_t partition_stride,
                                   uint32_t per_partition_topk,
                                   int64_t topk)
{
  auto positions_view = raft::make_device_matrix_view<const uint32_t, int64_t, raft::row_major>(
    positions, chunk_queries, topk);
  auto partition_ids_view = raft::make_device_matrix_view<uint32_t, int64_t, raft::row_major>(
    partition_ids, chunk_queries, topk);
  raft::linalg::map(
    res, partition_ids_view, raft::div_const_op<uint32_t>{per_partition_topk}, positions_view);

  auto neighbors_view = raft::make_device_matrix_view<OutputIdxT, int64_t, raft::row_major>(
    neighbors, chunk_queries, topk);
  const int64_t per_partition_topk_i64 = per_partition_topk;
  raft::linalg::map_offset(
    res,
    neighbors_view,
    [intermediate_neighbors,
     positions,
     partition_stride,
     per_partition_topk_i64,
     per_partition_topk,
     topk] __device__(int64_t idx) {
      const int64_t q     = idx / topk;
      const int64_t j_out = idx % topk;
      const uint32_t pos  = positions[q * topk + j_out];
      const int64_t p     = pos / per_partition_topk;
      const int64_t j_in  = pos % per_partition_topk;
      return static_cast<OutputIdxT>(
        intermediate_neighbors[p * partition_stride + q * per_partition_topk_i64 + j_in]);
    });
}

}  // namespace

CUVS_EXPORT void scale_float_vector(raft::resources const& res, float* data, int64_t n, float scale)
{
  if (n <= 0) { return; }
  constexpr int kThreads = 256;
  const int blocks =
    static_cast<int>(std::min<int64_t>(raft::ceildiv<int64_t>(n, kThreads), 65535));
  scale_float_vector_kernel<<<blocks, kThreads, 0, raft::resource::get_cuda_stream(res).get()>>>(
    data, n, scale);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

CUVS_EXPORT void cosine_postprocess_distances(raft::resources const& res,
                                              float* distances,
                                              const float* query_norms,
                                              int64_t n_queries,
                                              int64_t k)
{
  auto dist_view =
    raft::make_device_matrix_view<float, int64_t, raft::row_major>(distances, n_queries, k);
  auto norms_view = raft::make_device_vector_view<const float, int64_t>(query_norms, n_queries);
  raft::linalg::matrix_vector_op<raft::Apply::ALONG_COLUMNS>(
    res,
    raft::make_const_mdspan(dist_view),
    norms_view,
    dist_view,
    raft::compose_op(raft::add_const_op<float>{1.0f}, raft::div_checkzero_op{}));
}

CUVS_EXPORT void transpose_partition_distances(raft::resources const& res,
                                               const float* src,
                                               float* dst,
                                               int64_t chunk_queries,
                                               int64_t num_partitions,
                                               int64_t per_partition_topk,
                                               int64_t partition_stride)
{
  const int64_t row_stride = num_partitions * per_partition_topk;
  auto transposed_view =
    raft::make_device_matrix_view<float, int64_t, raft::row_major>(dst, chunk_queries, row_stride);
  raft::linalg::map_offset(
    res,
    transposed_view,
    [src, row_stride, partition_stride, per_partition_topk] __device__(int64_t idx) {
      const int64_t q   = idx / row_stride;
      const int64_t rem = idx % row_stride;
      const int64_t p   = rem / per_partition_topk;
      const int64_t j   = rem % per_partition_topk;
      return src[p * partition_stride + q * per_partition_topk + j];
    });
}

CUVS_EXPORT void decode_partition_results(raft::resources const& res,
                                          const uint32_t* intermediate_neighbors,
                                          const uint32_t* positions,
                                          uint32_t* partition_ids,
                                          uint32_t* neighbors,
                                          int64_t chunk_queries,
                                          int64_t partition_stride,
                                          uint32_t per_partition_topk,
                                          int64_t topk)
{
  decode_partition_results_impl(res,
                                intermediate_neighbors,
                                positions,
                                partition_ids,
                                neighbors,
                                chunk_queries,
                                partition_stride,
                                per_partition_topk,
                                topk);
}

CUVS_EXPORT void decode_partition_results(raft::resources const& res,
                                          const uint32_t* intermediate_neighbors,
                                          const uint32_t* positions,
                                          uint32_t* partition_ids,
                                          int64_t* neighbors,
                                          int64_t chunk_queries,
                                          int64_t partition_stride,
                                          uint32_t per_partition_topk,
                                          int64_t topk)
{
  decode_partition_results_impl(res,
                                intermediate_neighbors,
                                positions,
                                partition_ids,
                                neighbors,
                                chunk_queries,
                                partition_stride,
                                per_partition_topk,
                                topk);
}

CUVS_EXPORT void postprocess_distances_float(raft::resources const& res,
                                             float* out,
                                             const float* in,
                                             cuvs::distance::DistanceType metric,
                                             uint32_t n_queries,
                                             uint32_t topk,
                                             float scaling_factor,
                                             bool account_for_max_close)
{
  cuvs::neighbors::ivf::detail::postprocess_distances(
    res, out, in, metric, n_queries, topk, scaling_factor, account_for_max_close);
}

namespace {

template <typename OutputIdxT>
__global__ void gather_source_indices_kernel(OutputIdxT* dst,
                                             const uint32_t* source_indices,
                                             const uint32_t* src_indices,
                                             std::size_t ld_src,
                                             uint32_t num_queries,
                                             uint32_t topk)
{
  const std::size_t total = static_cast<std::size_t>(num_queries) * topk;
  for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const std::size_t q = idx / topk;
    const std::size_t j = idx % topk;
    dst[idx]            = static_cast<OutputIdxT>(source_indices[src_indices[q * ld_src + j]]);
  }
}

template <typename OutputIdxT>
void gather_source_indices_impl(raft::resources const& res,
                                OutputIdxT* dst,
                                const uint32_t* source_indices,
                                const uint32_t* src_indices,
                                std::size_t ld_src,
                                uint32_t num_queries,
                                uint32_t topk)
{
  const std::size_t total = static_cast<std::size_t>(num_queries) * topk;
  if (total == 0) { return; }
  constexpr uint32_t kThreads = 256;
  const uint32_t blocks       = static_cast<uint32_t>(
    std::min<std::size_t>(raft::ceildiv<std::size_t>(total, kThreads), 65535));
  gather_source_indices_kernel<OutputIdxT>
    <<<blocks, kThreads, 0, raft::resource::get_cuda_stream(res).get()>>>(
      dst, source_indices, src_indices, ld_src, num_queries, topk);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

}  // namespace

CUVS_EXPORT void gather_source_indices(raft::resources const& res,
                                       uint32_t* dst,
                                       const uint32_t* source_indices,
                                       const uint32_t* src_indices,
                                       std::size_t ld_src,
                                       uint32_t num_queries,
                                       uint32_t topk)
{
  gather_source_indices_impl(res, dst, source_indices, src_indices, ld_src, num_queries, topk);
}

CUVS_EXPORT void gather_source_indices(raft::resources const& res,
                                       int64_t* dst,
                                       const uint32_t* source_indices,
                                       const uint32_t* src_indices,
                                       std::size_t ld_src,
                                       uint32_t num_queries,
                                       uint32_t topk)
{
  gather_source_indices_impl(res, dst, source_indices, src_indices, ld_src, num_queries, topk);
}

template CUVS_EXPORT void set_value_batch<uint32_t>(uint32_t* const,
                                                    const std::size_t,
                                                    const uint32_t,
                                                    const std::size_t,
                                                    const std::size_t,
                                                    cudaStream_t);

namespace multi_kernel_search {
template CUVS_EXPORT void set_value<uint32_t>(uint32_t* const, const uint32_t, cudaStream_t);
template CUVS_EXPORT void set_value<uint32_t>(uint32_t* const,
                                              const uint32_t,
                                              const std::size_t,
                                              cudaStream_t);
template CUVS_EXPORT void pickup_next_parents<uint32_t>(uint32_t* const,
                                                        const std::size_t,
                                                        const std::size_t,
                                                        const std::size_t,
                                                        uint32_t* const,
                                                        const std::size_t,
                                                        const std::size_t,
                                                        uint32_t* const,
                                                        const std::size_t,
                                                        const std::size_t,
                                                        std::uint32_t* const,
                                                        cudaStream_t);
template CUVS_EXPORT void remove_parent_bit<uint32_t>(
  const std::uint32_t, const std::uint32_t, uint32_t* const, const std::uint32_t, cudaStream_t);
template CUVS_EXPORT void batched_memcpy<uint32_t, uint32_t>(uint32_t* const,
                                                             const uint64_t,
                                                             const uint32_t* const,
                                                             const uint64_t,
                                                             const uint64_t,
                                                             const uint64_t,
                                                             cudaStream_t);
template CUVS_EXPORT void batched_memcpy<int64_t, uint32_t>(int64_t* const,
                                                            const uint64_t,
                                                            const uint32_t* const,
                                                            const uint64_t,
                                                            const uint64_t,
                                                            const uint64_t,
                                                            cudaStream_t);
template CUVS_EXPORT void batched_memcpy<float, float>(float* const,
                                                       const uint64_t,
                                                       const float* const,
                                                       const uint64_t,
                                                       const uint64_t,
                                                       const uint64_t,
                                                       cudaStream_t);
}  // namespace multi_kernel_search

}  // namespace cuvs::neighbors::cagra::detail
