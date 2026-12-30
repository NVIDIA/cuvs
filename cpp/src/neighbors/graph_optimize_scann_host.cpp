/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../core/nvtx.hpp"
#include "../core/omp_wrapper.hpp"
#include "detail/ann_utils.cuh"
#include "detail/cagra/cagra_helpers.hpp"
#include "detail/cagra/graph_shared.cuh"
#include "detail/cagra/graph_shared_optimize_kernels.hpp"
#include <cuda/cmath>
#include <cuvs/core/export.hpp>
#include <cuvs/distance/distance_type.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <optional>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>
#include <random>
#include <sys/time.h>

namespace cuvs::neighbors::cagra::detail {
namespace {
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
  launch_decode(intermediate_neighbors,
                positions,
                partition_ids,
                neighbors,
                chunk_queries * topk,
                partition_stride,
                per_partition_topk,
                topk,
                raft::resource::get_cuda_stream(res).get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}
}  // namespace

CUVS_EXPORT void scale_float_vector(raft::resources const& res, float* data, int64_t n, float scale)
{
  if (n <= 0) { return; }
  launch_transform(
    data, data, n, scale, false, nullptr, 0, raft::resource::get_cuda_stream(res).get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

CUVS_EXPORT void cosine_postprocess_distances(raft::resources const& res,
                                              float* distances,
                                              const float* query_norms,
                                              int64_t n_queries,
                                              int64_t k)
{
  launch_transform(distances,
                   distances,
                   n_queries * k,
                   1.f,
                   false,
                   query_norms,
                   k,
                   raft::resource::get_cuda_stream(res).get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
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
  launch_transpose(src,
                   dst,
                   chunk_queries * row_stride,
                   row_stride,
                   per_partition_topk,
                   partition_stride,
                   raft::resource::get_cuda_stream(res).get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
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
  using cuvs::distance::DistanceType;
  bool take_sqrt = false;
  switch (metric) {
    case DistanceType::L2Unexpanded:
    case DistanceType::L2Expanded: scaling_factor *= scaling_factor; break;
    case DistanceType::L2SqrtUnexpanded:
    case DistanceType::L2SqrtExpanded: take_sqrt = true; break;
    case DistanceType::InnerProduct:
    case DistanceType::CosineExpanded:
      scaling_factor = (account_for_max_close ? -1.0 : 1.0) * scaling_factor * scaling_factor;
      break;
    case DistanceType::BitwiseJaccard:
    case DistanceType::BitwiseHamming: return;
    case DistanceType::L1: break;
    default: RAFT_FAIL("Unexpected metric.");
  }
  if (!take_sqrt && scaling_factor == 1.f && out == in) { return; }
  launch_transform(in,
                   out,
                   static_cast<int64_t>(n_queries) * topk,
                   scaling_factor,
                   take_sqrt,
                   nullptr,
                   0,
                   raft::resource::get_cuda_stream(res).get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}
namespace {

template <typename OutputIdxT>
void gather_source_indices_impl(raft::resources const& res,
                                OutputIdxT* dst,
                                const uint32_t* source_indices,
                                const uint32_t* src_indices,
                                std::size_t ld_src,
                                uint32_t num_queries,
                                uint32_t topk)
{
  launch_gather(dst,
                source_indices,
                src_indices,
                ld_src,
                num_queries,
                topk,
                raft::resource::get_cuda_stream(res).get());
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

}  // namespace cuvs::neighbors::cagra::detail

namespace cuvs::neighbors::cagra::detail::graph {

// unnamed namespace to avoid multiple definition error
namespace {
inline double cur_time(void)
{
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return ((double)tv.tv_sec + (double)tv.tv_usec * 1e-6);
}

template <typename View>
auto buffer(View view)
{
  if constexpr (View::rank() == 2) {
    return optimization::matrix{view.data_handle(),
                                static_cast<int64_t>(view.extent(0)),
                                static_cast<int64_t>(view.extent(1)),
                                static_cast<int64_t>(view.stride(0))};
  } else {
    return optimization::vector{view.data_handle(), static_cast<int64_t>(view.extent(0))};
  }
}
template <class IdxT, class LabelT>
LabelT get_root_label(IdxT i, const LabelT* label)
{
  LabelT l = label[i];
  while (l != label[l]) {
    l = label[l];
  }
  return l;
}
template <typename IdxT, typename AccessorOutputGraph>
void log_incoming_edges_histogram(
  raft::resources const& res,
  raft::mdspan<IdxT, raft::matrix_extent<int64_t>, raft::row_major, AccessorOutputGraph>
    output_graph)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> block_scope(
    "cagra::graph::optimize/check_edges");
  const uint64_t graph_size          = output_graph.extent(0);
  const uint64_t output_graph_degree = output_graph.extent(1);

  // copy to host if required
  IdxT* output_graph_ptr = nullptr;
  int64_t buffer_size    = AccessorOutputGraph::is_host_accessible ? graph_size : 0;
  auto host_copy_output_graph =
    raft::make_host_matrix<IdxT, int64_t>(buffer_size, output_graph_degree);
  if constexpr (AccessorOutputGraph::is_host_accessible) {
    output_graph_ptr = output_graph.data_handle();
  } else {
    raft::copy(res, host_copy_output_graph.view(), output_graph);
    output_graph_ptr = host_copy_output_graph.data_handle();
  }

  auto in_edge_count     = raft::make_host_vector<uint32_t, int64_t>(graph_size);
  auto in_edge_count_ptr = in_edge_count.data_handle();
#pragma omp parallel for
  for (uint64_t i = 0; i < graph_size; i++) {
    in_edge_count_ptr[i] = 0;
  }
#pragma omp parallel for
  for (uint64_t i = 0; i < graph_size; i++) {
    for (uint64_t k = 0; k < output_graph_degree; k++) {
      const uint64_t j = output_graph_ptr[k + (output_graph_degree * i)];
      if (j >= graph_size) continue;
#pragma omp atomic
      in_edge_count_ptr[j] += 1;
    }
  }
  auto hist     = raft::make_host_vector<uint32_t, int64_t>(output_graph_degree);
  auto hist_ptr = hist.data_handle();
  for (uint64_t k = 0; k < output_graph_degree; k++) {
    hist_ptr[k] = 0;
  }
#pragma omp parallel for
  for (uint64_t i = 0; i < graph_size; i++) {
    uint32_t count = in_edge_count_ptr[i];
    if (count >= output_graph_degree) continue;
#pragma omp atomic
    hist_ptr[count] += 1;
  }
  RAFT_LOG_DEBUG("# Histogram for number of incoming edges\n");
  uint32_t sum_hist = 0;
  for (uint64_t k = 0; k < output_graph_degree; k++) {
    sum_hist += hist_ptr[k];
    RAFT_LOG_DEBUG("# %3lu, %8u, %lf, (%8u, %lf)\n",
                   k,
                   hist_ptr[k],
                   (double)hist_ptr[k] / graph_size,
                   sum_hist,
                   (double)sum_hist / graph_size);
  }
}

template <typename IdxT, typename AccessorOutputGraph>
void check_duplicates_and_out_of_range(
  raft::resources const& res,
  raft::mdspan<IdxT, raft::matrix_extent<int64_t>, raft::row_major, AccessorOutputGraph>
    output_graph)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> block_scope(
    "cagra::graph::optimize/check_duplicates");

  const uint64_t graph_size          = output_graph.extent(0);
  const uint64_t output_graph_degree = output_graph.extent(1);

  // copy to host if required
  IdxT* output_graph_ptr = nullptr;
  int64_t buffer_size    = AccessorOutputGraph::is_host_accessible ? graph_size : 0;
  auto host_copy_output_graph =
    raft::make_host_matrix<IdxT, int64_t>(buffer_size, output_graph_degree);
  if constexpr (AccessorOutputGraph::is_host_accessible) {
    output_graph_ptr = output_graph.data_handle();
  } else {
    raft::copy(res, host_copy_output_graph.view(), output_graph);
    output_graph_ptr = host_copy_output_graph.data_handle();
  }

  uint64_t num_dup = 0;
  uint64_t num_oor = 0;
#pragma omp parallel for reduction(+ : num_dup) reduction(+ : num_oor)
  for (uint64_t i = 0; i < graph_size; i++) {
    auto my_out_graph = output_graph_ptr + (output_graph_degree * i);
    for (uint32_t j = 0; j < output_graph_degree; j++) {
      const auto neighbor_a = my_out_graph[j];

      // The variable-degree path pads unused slots with kInvalidNeighbor. Without this guard the
      // sentinel would (correctly) trigger the `>= graph_size` out-of-range check below.
      if (neighbor_a == kInvalidNeighbor<IdxT>) { continue; }

      if (neighbor_a >= graph_size) {
        num_oor++;
        continue;
      }

      for (uint32_t k = j + 1; k < output_graph_degree; k++) {
        const auto neighbor_b = my_out_graph[k];
        if (neighbor_a == neighbor_b) {
          num_dup++;
          break;
        }
      }
    }
  }
  RAFT_EXPECTS(
    num_dup == 0, "%lu duplicated node(s) are found in the generated CAGRA graph", num_dup);
  RAFT_EXPECTS(
    num_oor == 0, "%lu out-of-range index node(s) are found in the generated CAGRA graph", num_oor);
}

// Logs the weakly connected components of a graph given its union-find forest. `sizes` is
// scratch memory of the same length.
template <typename IdxT>
void log_connected_components(raft::resources const& res,
                              raft::device_vector_view<IdxT, int64_t> parent,
                              raft::device_vector_view<uint32_t, int64_t> sizes)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> block_scope(
    "cagra::graph::optimize/connected_components");

  const uint64_t graph_size  = parent.extent(0);
  const uint32_t num_threads = 256;
  const uint32_t num_blocks  = cuda::ceil_div<uint64_t>(graph_size, num_threads);
  auto d_stats               = raft::make_device_vector<uint32_t, int64_t>(res, 2);
  auto stream                = raft::resource::get_cuda_stream(res).get();
  RAFT_CUDA_TRY(cudaMemsetAsync(sizes.data_handle(), 0, sizes.size() * sizeof(uint32_t), stream));
  RAFT_CUDA_TRY(
    cudaMemsetAsync(d_stats.data_handle(), 0, d_stats.size() * sizeof(uint32_t), stream));
  optimization::components(
    num_blocks, num_threads, stream, buffer(parent), buffer(sizes), d_stats.data_handle());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  uint32_t stats[2];
  raft::copy(res, raft::make_host_vector_view<uint32_t, int64_t>(stats, 2), d_stats.view());
  raft::resource::sync_stream(res);
  const uint64_t num_components = stats[0];
  const uint64_t largest        = stats[1];
  if (num_components > 1) {
    RAFT_LOG_WARN(
      "CAGRA graph has %lu weakly connected components, the largest has %lu of %lu nodes (%.2f%%)",
      num_components,
      largest,
      graph_size,
      100.0 * largest / graph_size);
  } else {
    RAFT_LOG_DEBUG("CAGRA graph is weakly connected (%lu nodes)", graph_size);
  }
}

template <typename IdxT, typename AccessorOutputGraph, bool VariableDegree>
void merge_graph_gpu(
  raft::resources const& res,
  raft::mdspan<IdxT, raft::matrix_extent<int64_t>, raft::row_major, AccessorOutputGraph>
    output_graph,
  raft::device_matrix_view<IdxT, int64_t> d_rev_graph,
  raft::device_vector_view<uint32_t, int64_t> d_rev_graph_count,
  raft::host_matrix_view<IdxT, int64_t> mst_graph,
  raft::host_vector_view<uint32_t, int64_t> mst_graph_num_edges,
  bool guarantee_connectivity,
  raft::device_vector_view<uint32_t, int64_t> d_natural_degree,
  raft::device_vector_view<IdxT, int64_t> d_uf_parent)  // out: union-find forest of output_graph
{
  const uint64_t graph_size          = output_graph.extent(0);
  const uint64_t output_graph_degree = output_graph.extent(1);

  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> block_scope(
    "cagra::graph::optimize/combine");

  [[maybe_unused]] const double merge_graph_start = cur_time();

  auto d_check_num_protected_edges = raft::make_device_scalar<uint32_t>(res, 1u);

  uint32_t batch_size =
    static_cast<uint32_t>(std::min<uint64_t>(graph_size, helpers::kOptimizeBatchSize));
  const uint32_t num_batch = raft::div_rounding_up_safe<uint64_t>(graph_size, batch_size);

  namespace bli                       = cuvs::spatial::knn::detail::utils;
  auto [copy_stream, enable_prefetch] = bli::get_prefetch_stream(res);
  auto workspace_mr                   = raft::resource::get_workspace_resource_ref(res);

  bli::batch_load_iterator<
    raft::mdspan<IdxT, raft::matrix_extent<int64_t>, raft::row_major, AccessorOutputGraph>>
    d_output_graph(res,
                   output_graph,
                   batch_size,
                   copy_stream,
                   workspace_mr,
                   enable_prefetch,
                   /*initialize=*/true,
                   /*host_writeback=*/true);

  bli::batch_load_iterator<raft::host_matrix_view<IdxT, int64_t>> d_mst_graph(
    res, mst_graph, batch_size, copy_stream, workspace_mr, enable_prefetch);

  bli::batch_load_iterator<raft::host_matrix_view<uint32_t, int64_t>> d_mst_graph_num_edges(
    res,
    raft::make_host_matrix_view<uint32_t, int64_t>(
      mst_graph_num_edges.data_handle(), mst_graph_num_edges.extent(0), 1l),
    batch_size,
    copy_stream,
    workspace_mr,
    enable_prefetch);

  d_output_graph.prefetch_next_batch();
  d_mst_graph.prefetch_next_batch();
  d_mst_graph_num_edges.prefetch_next_batch();

  optimization::init_parents(buffer(d_uf_parent), raft::resource::get_cuda_stream(res).get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  const uint32_t num_warps = 4;
  const dim3 threads_merge(32 * num_warps, 1, 1);
  const dim3 blocks_merge(cuda::ceil_div(batch_size, num_warps), 1, 1);
  const size_t merge_smem_size = num_warps * output_graph_degree * sizeof(IdxT);
  const uint32_t threads_union = 256;
  for (uint32_t i_batch = 0; i_batch < num_batch; i_batch++) {
    auto mst_graph_view           = (*d_mst_graph).view();
    auto mst_graph_num_edges_view = (*d_mst_graph_num_edges).view();
    auto output_view              = (*d_output_graph).view();
    optimization::merge(blocks_merge,
                        threads_merge,
                        merge_smem_size,
                        raft::resource::get_cuda_stream(res).get(),
                        VariableDegree,
                        buffer(output_view),
                        buffer(d_rev_graph),
                        buffer(d_rev_graph_count),
                        buffer(mst_graph_view),
                        buffer(mst_graph_num_edges_view),
                        batch_size,
                        i_batch,
                        guarantee_connectivity,
                        d_check_num_protected_edges.data_handle(),
                        buffer(d_natural_degree));
    RAFT_CUDA_TRY(cudaPeekAtLastError());

    // Must be enqueued before prefetch_next_batch(), which syncs the stream before the batch
    // buffer is reused.
    const uint32_t blocks_union = cuda::ceil_div<uint64_t>(output_view.size(), threads_union);
    optimization::unite(blocks_union,
                        threads_union,
                        raft::resource::get_cuda_stream(res).get(),
                        buffer(output_view),
                        static_cast<uint64_t>(batch_size) * i_batch,
                        buffer(d_uf_parent));
    RAFT_CUDA_TRY(cudaPeekAtLastError());

    d_output_graph.prefetch_next_batch();
    d_mst_graph.prefetch_next_batch();
    d_mst_graph_num_edges.prefetch_next_batch();
    ++d_output_graph;
    ++d_mst_graph;
    ++d_mst_graph_num_edges;
  }

  uint32_t check_num_protected_edges = 1u;
  raft::copy(res,
             raft::make_host_scalar_view(&check_num_protected_edges),
             d_check_num_protected_edges.view());
  raft::resource::sync_stream(res);
  [[maybe_unused]] const auto merge_graph_end = cur_time();
  RAFT_EXPECTS(check_num_protected_edges,
               "Failed to merge the MST, pruned, and reverse edge graphs. "
               "Some nodes have too "
               "many MST optimization edges.");

  RAFT_LOG_DEBUG("# Time for merging graphs: %.1lf ms",
                 (merge_graph_end - merge_graph_start) * 1000.0);
}

template <typename IdxT, typename AccessorOutputGraph>
void make_reverse_graph_gpu(
  raft::resources const& res,
  raft::mdspan<IdxT, raft::matrix_extent<int64_t>, raft::row_major, AccessorOutputGraph>
    output_graph,
  raft::device_matrix_view<IdxT, int64_t> d_rev_graph,
  raft::device_vector_view<uint32_t, int64_t> d_rev_graph_count)
{
  const uint64_t graph_size          = output_graph.extent(0);
  const uint64_t output_graph_degree = output_graph.extent(1);

  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> block_scope(
    "cagra::graph::optimize/reverse");

  //
  // Make reverse graph
  //
  RAFT_CUDA_TRY(cudaMemsetAsync(d_rev_graph.data_handle(),
                                0xff,
                                d_rev_graph.size() * sizeof(IdxT),
                                raft::resource::get_cuda_stream(res).get()));
  RAFT_CUDA_TRY(cudaMemsetAsync(d_rev_graph_count.data_handle(),
                                0,
                                d_rev_graph_count.size() * sizeof(uint32_t),
                                raft::resource::get_cuda_stream(res).get()));

  // Reverse edges are added one column at a time: all of column k before any of column k + 1.
  // When a node has more than `output_graph_degree` incoming edges, this order decides which of
  // them are kept, so every path below launches one kernel per column, in order, on one stream.
  const auto stream      = raft::resource::get_cuda_stream(res);
  auto add_reverse_edges = [&](auto graph_view, uint64_t n_cols) {
    const dim3 threads(256, 1, 1);
    const dim3 blocks(1024, 1, 1);
    for (uint64_t k = 0; k < n_cols; k++) {
      optimization::reverse_edges(blocks,
                                  threads,
                                  stream.get(),
                                  buffer(graph_view),
                                  buffer(d_rev_graph),
                                  buffer(d_rev_graph_count),
                                  k);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
  };

  if constexpr (AccessorOutputGraph::is_device_accessible) {
    // output graph is fully device accessible, so we need no copy to device
    add_reverse_edges(output_graph, output_graph_degree);
  } else {
    // The output graph is in host memory. Copy it to the device in as few transfers as possible
    // and add the columns as in the device path, instead of doing a host gather, an H2D copy, a
    // kernel and a stream sync for every column.
    const auto h_graph = raft::make_host_matrix_view<const IdxT, int64_t>(
      output_graph.data_handle(), graph_size, output_graph_degree);

    // Preferred: copy the whole (contiguous) graph at once. It needs as much memory as d_rev_graph,
    // from the same resource; prune_graph_gpu stages a whole host kNN graph, which is at least as
    // wide, in this resource too.
    std::optional<raft::device_matrix<IdxT, int64_t>> d_graph;
    try {
      d_graph.emplace(raft::make_device_mdarray<IdxT>(
        res,
        raft::resource::get_large_workspace_resource_ref(res),
        raft::make_extents<int64_t>(graph_size, output_graph_degree)));
    } catch (const std::bad_alloc& e) {
      RAFT_LOG_DEBUG(
        "# Making reverse graph: the graph does not fit in device memory (%s), copying it in "
        "one column at a time",
        e.what());
    }

    if (d_graph.has_value()) {
      raft::copy(res, d_graph->view(), h_graph);
      add_reverse_edges(d_graph->view(), output_graph_degree);
    } else {
      // Fallback: stage one column at a time, as in the original host path.
      auto d_dest_nodes = raft::make_device_vector<IdxT, int64_t>(res, graph_size);
      auto dest_nodes   = raft::make_host_vector<IdxT, int64_t>(res, graph_size);
      for (uint64_t k = 0; k < output_graph_degree; k++) {
#pragma omp parallel for
        for (uint64_t i = 0; i < graph_size; i++) {
          dest_nodes(i) = output_graph(i, k);
        }
        raft::copy(res, d_dest_nodes.view(), raft::make_const_mdspan(dest_nodes.view()));
        add_reverse_edges(d_dest_nodes.view(), 1);
        raft::resource::sync_stream(res);
        RAFT_LOG_DEBUG("# Making reverse graph on GPUs: %lu / %lu    \r", k, output_graph_degree);
      }
    }
  }
}

template <typename IdxT = uint32_t>
void mst_opt_update_graph(IdxT* mst_graph_ptr,
                          IdxT* candidate_edges_ptr,
                          IdxT* outgoing_num_edges_ptr,
                          IdxT* incoming_num_edges_ptr,
                          IdxT* outgoing_max_edges_ptr,
                          IdxT* incoming_max_edges_ptr,
                          IdxT* label_ptr,
                          IdxT graph_size,
                          uint32_t mst_graph_degree,
                          uint64_t k,
                          int& num_direct,
                          int& num_alternate,
                          int& num_failure)
{
#pragma omp parallel for reduction(+ : num_direct, num_alternate, num_failure)
  for (uint64_t ii = 0; ii < graph_size; ii++) {
    uint64_t i = ii;
    if (k % 2 == 0) { i = graph_size - (ii + 1); }
    int ret = 0;  // 0: No edge, 1: Direct edge, 2: Alternate edge, 3: Failure

    if (outgoing_num_edges_ptr[i] >= outgoing_max_edges_ptr[i]) continue;
    uint64_t j = candidate_edges_ptr[i];
    if (j >= graph_size) continue;
    if (label_ptr[i] == label_ptr[j]) continue;

    // Try to add a direct edge to destination node with different label.
    if (incoming_num_edges_ptr[j] < incoming_max_edges_ptr[j]) {
      ret = 1;
      // Check to avoid duplication
      for (uint64_t kj = 0; kj < mst_graph_degree; kj++) {
        uint64_t l = mst_graph_ptr[(mst_graph_degree * j) + kj];
        if (l >= graph_size) continue;
        if (label_ptr[i] == label_ptr[l]) {
          ret = 0;
          break;
        }
      }
      if (ret == 0) continue;

      // Use atomic to avoid conflicts, since 'incoming_num_edges_ptr[j]'
      // can be updated by other threads.
      ret = 0;
      uint32_t kj;
#pragma omp atomic capture
      kj = incoming_num_edges_ptr[j]++;
      if (kj < incoming_max_edges_ptr[j]) {
        auto ki                                              = outgoing_num_edges_ptr[i]++;
        mst_graph_ptr[(mst_graph_degree * (i)) + ki]         = j;  // OUT
        mst_graph_ptr[(mst_graph_degree * (j + 1)) - 1 - kj] = i;  // IN
        ret                                                  = 1;
      }
    }
    if (ret == 1) {
      num_direct += 1;
      continue;
    }

    // Try to add an edge to an alternate node instead
    ret = 3;
    for (uint64_t kj = 0; kj < mst_graph_degree; kj++) {
      uint64_t l = mst_graph_ptr[(mst_graph_degree * (j + 1)) - 1 - kj];
      if (l >= graph_size) continue;
      if (label_ptr[i] == label_ptr[l]) {
        ret = 0;
        break;
      }
      if (incoming_num_edges_ptr[l] >= incoming_max_edges_ptr[l]) continue;

      // Check to avoid duplication
      for (uint64_t kl = 0; kl < mst_graph_degree; kl++) {
        uint64_t m = mst_graph_ptr[(mst_graph_degree * l) + kl];
        if (m >= graph_size) continue;
        if (label_ptr[i] == label_ptr[m]) {
          ret = 0;
          break;
        }
      }
      if (ret == 0) { break; }

      // Use atomic to avoid conflicts, since 'incoming_num_edges_ptr[l]'
      // can be updated by other threads.
      uint32_t kl;
#pragma omp atomic capture
      kl = incoming_num_edges_ptr[l]++;
      if (kl < incoming_max_edges_ptr[l]) {
        auto ki                                              = outgoing_num_edges_ptr[i]++;
        mst_graph_ptr[(mst_graph_degree * (i)) + ki]         = l;  // OUT
        mst_graph_ptr[(mst_graph_degree * (l + 1)) - 1 - kl] = i;  // IN
        ret                                                  = 2;
        break;
      }
    }
    if (ret == 2) {
      num_alternate += 1;
    } else if (ret == 3) {
      num_failure += 1;
    }
  }
}

//
// Create approximate MSTs with kNN graphs as input to guarantee connectivity of search graphs
//
// * Since there is an upper limit to the degree of a graph for search, what is created is a
//   degree-constraied MST.
// * The number of edges is not a minimum because strict MST is not required. Therefore, it is
//   an approximate MST.
// * If the input kNN graph is disconnected, random connection is added to the largest cluster.
//
template <typename IdxT, typename AccessorKnnGraph>
void mst_optimization(
  raft::resources const& res,
  raft::mdspan<IdxT, raft::matrix_extent<int64_t>, raft::row_major, AccessorKnnGraph> input_graph,
  raft::host_matrix_view<IdxT, int64_t, raft::row_major> output_graph,
  raft::host_vector_view<uint32_t, int64_t> mst_graph_num_edges,
  bool use_gpu = true)
{
  if (use_gpu) {
    RAFT_LOG_DEBUG("# MST optimization on GPU");
  } else {
    RAFT_LOG_DEBUG("# MST optimization on CPU");
  }
  [[maybe_unused]] const double time_mst_opt_start = cur_time();

  const IdxT graph_size              = input_graph.extent(0);
  const uint32_t input_graph_degree  = input_graph.extent(1);
  const uint32_t output_graph_degree = output_graph.extent(1);

  // Allocate temporal arrays
  const uint32_t mst_graph_degree = output_graph_degree;
  auto mst_graph              = raft::make_host_matrix<IdxT, int64_t>(graph_size, mst_graph_degree);
  auto outgoing_max_edges     = raft::make_host_vector<IdxT, int64_t>(graph_size);
  auto incoming_max_edges     = raft::make_host_vector<IdxT, int64_t>(graph_size);
  auto outgoing_num_edges     = raft::make_host_vector<IdxT, int64_t>(graph_size);
  auto incoming_num_edges     = raft::make_host_vector<IdxT, int64_t>(graph_size);
  auto label                  = raft::make_host_vector<IdxT, int64_t>(graph_size);
  auto cluster_size           = raft::make_host_vector<IdxT, int64_t>(graph_size);
  auto candidate_edges        = raft::make_host_vector<IdxT, int64_t>(graph_size);
  auto mst_graph_ptr          = mst_graph.data_handle();
  auto outgoing_max_edges_ptr = outgoing_max_edges.data_handle();
  auto incoming_max_edges_ptr = incoming_max_edges.data_handle();
  auto outgoing_num_edges_ptr = outgoing_num_edges.data_handle();
  auto incoming_num_edges_ptr = incoming_num_edges.data_handle();
  auto label_ptr              = label.data_handle();
  auto cluster_size_ptr       = cluster_size.data_handle();
  auto candidate_edges_ptr    = candidate_edges.data_handle();

  // Initialize arrays
#pragma omp parallel for
  for (uint64_t i = 0; i < graph_size; i++) {
    for (uint64_t k = 0; k < mst_graph_degree; k++) {
      // mst_graph_ptr[(mst_graph_degree * i) + k] = graph_size;
      mst_graph(i, k) = graph_size;
    }
    outgoing_max_edges_ptr[i] = 2;
    incoming_max_edges_ptr[i] = mst_graph_degree - outgoing_max_edges_ptr[i];
    outgoing_num_edges_ptr[i] = 0;
    incoming_num_edges_ptr[i] = 0;
    label_ptr[i]              = i;
    cluster_size_ptr[i]       = 1;
  }

  // Allocate arrays on GPU
  uint32_t d_graph_size = graph_size;
  if (!use_gpu) {
    // (*) If GPU is not used, arrays of size 0 are created.
    d_graph_size = 0;
  }
  auto d_mst_graph_num_edges = raft::make_device_vector<IdxT, int64_t>(res, d_graph_size);
  auto d_mst_graph = raft::make_device_matrix<IdxT, int64_t>(res, d_graph_size, mst_graph_degree);
  auto d_outgoing_max_edges     = raft::make_device_vector<IdxT, int64_t>(res, d_graph_size);
  auto d_incoming_max_edges     = raft::make_device_vector<IdxT, int64_t>(res, d_graph_size);
  auto d_outgoing_num_edges     = raft::make_device_vector<IdxT, int64_t>(res, d_graph_size);
  auto d_incoming_num_edges     = raft::make_device_vector<IdxT, int64_t>(res, d_graph_size);
  auto d_label                  = raft::make_device_vector<IdxT, int64_t>(res, d_graph_size);
  auto d_cluster_size           = raft::make_device_vector<IdxT, int64_t>(res, d_graph_size);
  auto d_candidate_edges        = raft::make_device_vector<IdxT, int64_t>(res, d_graph_size);
  auto d_mst_graph_ptr          = d_mst_graph.data_handle();
  auto d_outgoing_max_edges_ptr = d_outgoing_max_edges.data_handle();
  auto d_incoming_max_edges_ptr = d_incoming_max_edges.data_handle();
  auto d_outgoing_num_edges_ptr = d_outgoing_num_edges.data_handle();
  auto d_incoming_num_edges_ptr = d_incoming_num_edges.data_handle();
  auto d_label_ptr              = d_label.data_handle();
  auto d_cluster_size_ptr       = d_cluster_size.data_handle();
  auto d_candidate_edges_ptr    = d_candidate_edges.data_handle();

  constexpr int stats_size = 4;
  auto stats               = raft::make_host_vector<uint64_t, int64_t>(stats_size);
  auto d_stats             = raft::make_device_vector<uint64_t, int64_t>(res, stats_size);
  auto stats_ptr           = stats.data_handle();
  auto d_stats_ptr         = d_stats.data_handle();

  if (use_gpu) {
    raft::copy(res, d_mst_graph.view(), raft::make_const_mdspan(mst_graph.view()));
    raft::copy(
      res, d_outgoing_num_edges.view(), raft::make_const_mdspan(outgoing_num_edges.view()));
    raft::copy(
      res, d_incoming_num_edges.view(), raft::make_const_mdspan(incoming_num_edges.view()));
    raft::copy(
      res, d_outgoing_max_edges.view(), raft::make_const_mdspan(outgoing_max_edges.view()));
    raft::copy(
      res, d_incoming_max_edges.view(), raft::make_const_mdspan(incoming_max_edges.view()));
    raft::copy(res, d_label.view(), raft::make_const_mdspan(label.view()));
    raft::copy(res, d_cluster_size.view(), raft::make_const_mdspan(cluster_size.view()));
  }

  IdxT num_clusters     = 0;
  IdxT num_clusters_pre = graph_size;
  IdxT cluster_size_min = graph_size;
  IdxT cluster_size_max = 0;
  for (uint64_t k = 0; k <= input_graph_degree; k++) {
    int num_direct    = 0;
    int num_alternate = 0;
    int num_failure   = 0;

    // 1. Prepare candidate edges
    if (k == input_graph_degree) {
      // If the number of clusters does not converge to 1, then edges are
      // made from all nodes not belonging to the main cluster to any node
      // in the main cluster.
      raft::copy(res, cluster_size.view(), raft::make_const_mdspan(d_cluster_size.view()));
      raft::copy(res, label.view(), raft::make_const_mdspan(d_label.view()));
      raft::resource::sync_stream(res);
      uint32_t main_cluster_label = graph_size;
#pragma omp parallel for reduction(min : main_cluster_label)
      for (uint64_t i = 0; i < graph_size; i++) {
        if ((cluster_size_ptr[i] == cluster_size_max) && (main_cluster_label > i)) {
          main_cluster_label = i;
        }
      }
#pragma omp parallel for
      for (uint64_t i = 0; i < graph_size; i++) {
        candidate_edges_ptr[i] = graph_size;
        if (label_ptr[i] == main_cluster_label) continue;
        uint64_t j = i;
        while (label_ptr[j] != main_cluster_label) {
          constexpr uint32_t ofst = 97;
          j                       = (j + ofst) % graph_size;
        }
        candidate_edges_ptr[i] = j;
      }
    } else {
      // Copy rank-k edges from the input knn graph to 'candidate_edges'
      if constexpr (AccessorKnnGraph::is_host_accessible) {
#pragma omp parallel for
        for (uint64_t i = 0; i < graph_size; i++) {
          candidate_edges_ptr[i] = input_graph(i, k);
        }
      } else {
        // handle device knn graph
        RAFT_CUDA_TRY(cudaMemcpy2DAsync(candidate_edges_ptr,
                                        sizeof(IdxT),
                                        &input_graph(0, k),
                                        input_graph_degree * sizeof(IdxT),
                                        1 * sizeof(IdxT),  // width
                                        graph_size,
                                        cudaMemcpyDeviceToHost,
                                        raft::resource::get_cuda_stream(res).get()));
        raft::resource::sync_stream(res);

        // FIXME: use submdspan and raft::copy once supported
        /*auto column_view = cuda::std::submdspan(input_graph,
                                                  cuda::std::tuple{uint64_t(0),
        uint64_t(graph_size)}, cuda::std::tuple{uint64_t(k), uint64_t(k+1)}); raft::copy(res,
        candidate_edges.view(), raft::make_const_mdspan(column_view));*/
      }
    }

    // 2. Update MST graph
    //  * Try to add candidate edges to MST graph
    if (use_gpu) {
      raft::copy(res, d_candidate_edges.view(), raft::make_const_mdspan(candidate_edges.view()));
      stats_ptr[0] = 0;
      stats_ptr[1] = num_direct;
      stats_ptr[2] = num_alternate;
      stats_ptr[3] = num_failure;
      raft::copy(res, d_stats.view(), raft::make_const_mdspan(stats.view()));

      constexpr uint64_t n_threads = 256;
      const dim3 threads(n_threads, 1, 1);
      const dim3 blocks(cuda::ceil_div<uint64_t>(graph_size, n_threads), 1, 1);
      optimization::launch_mst_opt_update_graph(blocks,
                                                threads,
                                                raft::resource::get_cuda_stream(res).get(),
                                                d_mst_graph_ptr,
                                                d_candidate_edges_ptr,
                                                d_outgoing_num_edges_ptr,
                                                d_incoming_num_edges_ptr,
                                                d_outgoing_max_edges_ptr,
                                                d_incoming_max_edges_ptr,
                                                d_label_ptr,
                                                graph_size,
                                                mst_graph_degree,
                                                d_stats_ptr);
      RAFT_CUDA_TRY(cudaPeekAtLastError());

      raft::copy(res, stats.view(), raft::make_const_mdspan(d_stats.view()));
      raft::resource::sync_stream(res);
      num_direct    = stats_ptr[1];
      num_alternate = stats_ptr[2];
      num_failure   = stats_ptr[3];
    } else {
      mst_opt_update_graph(mst_graph_ptr,
                           candidate_edges_ptr,
                           outgoing_num_edges_ptr,
                           incoming_num_edges_ptr,
                           outgoing_max_edges_ptr,
                           incoming_max_edges_ptr,
                           label_ptr,
                           graph_size,
                           mst_graph_degree,
                           k,
                           num_direct,
                           num_alternate,
                           num_failure);
    }

    // 3. Labeling
    uint32_t flag_update = 1;
    while (flag_update) {
      flag_update = 0;
      if (use_gpu) {
        stats_ptr[0] = flag_update;
        raft::copy(res,
                   raft::make_device_vector_view(d_stats_ptr, int64_t(1)),
                   raft::make_host_vector_view(stats_ptr, int64_t(1)));

        constexpr uint64_t n_threads = 256;
        const dim3 threads(n_threads, 1, 1);
        const dim3 blocks((graph_size + n_threads - 1) / n_threads, 1, 1);
        optimization::launch_mst_opt_labeling(blocks,
                                              threads,
                                              raft::resource::get_cuda_stream(res).get(),
                                              d_label_ptr,
                                              d_mst_graph_ptr,
                                              graph_size,
                                              mst_graph_degree,
                                              d_stats_ptr);
        RAFT_CUDA_TRY(cudaPeekAtLastError());

        raft::copy(res,
                   raft::make_host_vector_view(stats_ptr, int64_t(1)),
                   raft::make_device_vector_view(d_stats_ptr, int64_t(1)));
        raft::resource::sync_stream(res);
        flag_update = stats_ptr[0];
      } else {
#pragma omp parallel for reduction(+ : flag_update)
        for (uint64_t i = 0; i < graph_size; i++) {
          for (uint64_t ki = 0; ki < mst_graph_degree; ki++) {
            uint64_t j = mst_graph_ptr[(mst_graph_degree * i) + ki];
            if (j >= graph_size) continue;
            if (label_ptr[i] > label_ptr[j]) {
              flag_update += 1;
              label_ptr[i] = label_ptr[j];
            }
          }
        }
      }
    }

    // 4. Calculate the number of clusters and the size of each cluster
    num_clusters = 0;
    if (use_gpu) {
      stats_ptr[0] = num_clusters;
      raft::copy(res,
                 raft::make_device_vector_view(d_stats_ptr, int64_t(1)),
                 raft::make_host_vector_view(stats_ptr, int64_t(1)));

      constexpr uint64_t n_threads = 256;
      const dim3 threads(n_threads, 1, 1);
      const dim3 blocks(cuda::ceil_div<uint64_t>(graph_size, n_threads), 1, 1);
      optimization::launch_mst_opt_cluster_size(blocks,
                                                threads,
                                                raft::resource::get_cuda_stream(res).get(),
                                                d_cluster_size_ptr,
                                                d_label_ptr,
                                                graph_size,
                                                d_stats_ptr);
      RAFT_CUDA_TRY(cudaPeekAtLastError());

      raft::copy(res,
                 raft::make_host_vector_view(stats_ptr, int64_t(1)),
                 raft::make_device_vector_view(d_stats_ptr, int64_t(1)));
      raft::resource::sync_stream(res);
      num_clusters = stats_ptr[0];
    } else {
#pragma omp parallel for reduction(+ : num_clusters)
      for (uint64_t i = 0; i < graph_size; i++) {
        uint64_t ri = get_root_label(i, label_ptr);
        if (ri == i) {
          num_clusters += 1;
        } else {
#pragma omp atomic update
          cluster_size_ptr[ri] += cluster_size_ptr[i];
          cluster_size_ptr[i] = 0;
        }
      }
    }

    // 5. Postprocessings
    //  * Adjust incoming_num_edges
    //  * Calculate the min/max size of clusters.
    //  * Calculate the total number of outgoing/incoming edges
    //  * Increase the limit of outgoing edges as needed
    cluster_size_min              = graph_size;
    cluster_size_max              = 0;
    uint64_t total_outgoing_edges = 0;
    uint64_t total_incoming_edges = 0;
    if (use_gpu) {
      stats_ptr[0] = cluster_size_min;
      stats_ptr[1] = cluster_size_max;
      stats_ptr[2] = total_outgoing_edges;
      stats_ptr[3] = total_incoming_edges;
      raft::copy(res, d_stats.view(), raft::make_const_mdspan(stats.view()));

      constexpr uint64_t n_threads = 256;
      const dim3 threads(n_threads, 1, 1);
      const dim3 blocks((graph_size + n_threads - 1) / n_threads, 1, 1);
      optimization::launch_mst_opt_postprocessing(blocks,
                                                  threads,
                                                  raft::resource::get_cuda_stream(res).get(),
                                                  d_outgoing_num_edges_ptr,
                                                  d_incoming_num_edges_ptr,
                                                  d_outgoing_max_edges_ptr,
                                                  d_incoming_max_edges_ptr,
                                                  d_cluster_size_ptr,
                                                  graph_size,
                                                  mst_graph_degree,
                                                  d_stats_ptr);
      RAFT_CUDA_TRY(cudaPeekAtLastError());

      raft::copy(res, stats.view(), raft::make_const_mdspan(d_stats.view()));
      raft::resource::sync_stream(res);
      cluster_size_min     = stats_ptr[0];
      cluster_size_max     = stats_ptr[1];
      total_outgoing_edges = stats_ptr[2];
      total_incoming_edges = stats_ptr[3];
    } else {
#pragma omp parallel for
      for (uint64_t i = 0; i < graph_size; i++) {
        if (incoming_num_edges_ptr[i] > incoming_max_edges_ptr[i]) {
          incoming_num_edges_ptr[i] = incoming_max_edges_ptr[i];
        }
      }

#pragma omp parallel for reduction(max : cluster_size_max) reduction(min : cluster_size_min)
      for (uint64_t i = 0; i < graph_size; i++) {
        if (cluster_size_ptr[i] == 0) continue;
        cluster_size_min = std::min(cluster_size_min, cluster_size_ptr[i]);
        cluster_size_max = std::max(cluster_size_max, cluster_size_ptr[i]);
      }

#pragma omp parallel for reduction(+ : total_outgoing_edges, total_incoming_edges)
      for (uint64_t i = 0; i < graph_size; i++) {
        total_outgoing_edges += outgoing_num_edges_ptr[i];
        total_incoming_edges += incoming_num_edges_ptr[i];
      }

      bool check_num_mst_edges = true;
#pragma omp parallel for
      for (uint64_t i = 0; i < graph_size; i++) {
        if (outgoing_num_edges_ptr[i] < outgoing_max_edges_ptr[i]) continue;
        if (outgoing_num_edges_ptr[i] + incoming_num_edges_ptr[i] == mst_graph_degree) continue;
        if (outgoing_num_edges_ptr[i] + incoming_num_edges_ptr[i] > mst_graph_degree) {
          check_num_mst_edges = false;
        }
        outgoing_max_edges_ptr[i] += 1;
        incoming_max_edges_ptr[i] = mst_graph_degree - outgoing_max_edges_ptr[i];
      }
      RAFT_EXPECTS(check_num_mst_edges, "Some nodes have too many MST graph edges.");
    }

    // 6. Show stats
    if (num_clusters != num_clusters_pre) {
      std::string msg = "# k: " + std::to_string(k);
      msg += ", num_clusters: " + std::to_string(num_clusters);
      msg += ", cluster_size: " + std::to_string(cluster_size_min) + " to " +
             std::to_string(cluster_size_max);
      msg += ", total_num_edges: " + std::to_string(total_outgoing_edges) + ", " +
             std::to_string(total_incoming_edges);
      if (num_alternate + num_failure > 0) {
        msg += ", alternate: " + std::to_string(num_alternate);
        if (num_failure > 0) { msg += ", failure: " + std::to_string(num_failure); }
      }
      RAFT_LOG_DEBUG("%s", msg.c_str());
    }
    RAFT_EXPECTS(num_clusters > 0, "No clusters could not be created in MST optimization.");
    RAFT_EXPECTS(total_outgoing_edges == total_incoming_edges,
                 "The numbers of incoming and outcoming edges are mismatch.");
    if (num_clusters == 1) { break; }
    num_clusters_pre = num_clusters;
  }

  // The edges that make up the MST are stored as edges in the output graph.
  if (use_gpu) {
    raft::copy(res, mst_graph.view(), raft::make_const_mdspan(d_mst_graph.view()));
    raft::resource::sync_stream(res);
  }
#pragma omp parallel for
  for (uint64_t i = 0; i < graph_size; i++) {
    uint64_t k = 0;
    for (uint64_t kj = 0; kj < mst_graph_degree; kj++) {
      uint64_t j = mst_graph(i, kj);
      if (j >= graph_size) continue;

      // Check to avoid duplication
      auto flag_match = false;
      for (uint64_t ki = 0; ki < k; ki++) {
        if (j == output_graph(i, ki)) {
          flag_match = true;
          break;
        }
      }
      if (flag_match) continue;

      output_graph(i, k) = j;
      k += 1;
    }
    mst_graph_num_edges(i) = k;
  }

  [[maybe_unused]] const double time_mst_opt_end = cur_time();
  RAFT_LOG_DEBUG("# MST optimization time: %.1lf sec", time_mst_opt_end - time_mst_opt_start);
}

//
// Prune unimportant edges based on 2-hop detour counts.
//
// The edge to be retained is determined without explicitly considering distance or angle.
// Suppose the edge is the k-th edge of some node-A to node-B (A->B). Among the edges
// originating at node-A, there are k-1 edges shorter than the edge A->B. Each of these
// k-1 edges are connected to a different k-1 nodes. Among these k-1 nodes, count the
// number of nodes with edges to node-B, which is the number of 2-hop detours for the
// edge A->B. Once the number of 2-hop detours has been counted for all edges, the
// specified number of edges are picked up for each node, starting with the edge with
// the lowest number of 2-hop detours.
//
template <typename IdxT,
          typename AccessorKnnGraph,
          typename AccessorOutputGraph,
          bool VariableDegree>
void prune_graph_gpu(
  raft::resources const& res,
  raft::mdspan<IdxT, raft::matrix_extent<int64_t>, raft::row_major, AccessorKnnGraph> knn_graph,
  raft::mdspan<IdxT, raft::matrix_extent<int64_t>, raft::row_major, AccessorOutputGraph>
    output_graph,
  raft::device_vector_view<uint32_t, int64_t> d_natural_degree,
  uint32_t target_pruned_degree)
{
  const uint64_t graph_size                           = output_graph.extent(0);
  const uint64_t knn_graph_degree                     = knn_graph.extent(1);
  [[maybe_unused]] const uint64_t output_graph_degree = output_graph.extent(1);

  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> block_scope(
    "cagra::graph::optimize/prune");

  uint32_t batch_size =
    static_cast<uint32_t>(std::min<uint64_t>(graph_size, helpers::kOptimizeBatchSize));
  const uint32_t num_batch = raft::div_rounding_up_safe<uint64_t>(graph_size, batch_size);

  RAFT_LOG_DEBUG("# Pruning kNN Graph on GPUs\r");

  [[maybe_unused]] const double prune_start = cur_time();

  [[maybe_unused]] uint64_t num_keep = 0;
  [[maybe_unused]] uint64_t num_full = 0;
  auto dev_stats                     = raft::make_device_vector<uint64_t>(res, 2);
  auto host_stats                    = raft::make_host_vector<uint64_t>(2);
  RAFT_CUDA_TRY(cudaMemsetAsync(dev_stats.data_handle(),
                                0,
                                dev_stats.size() * sizeof(uint64_t),
                                raft::resource::get_cuda_stream(res).get()));

  namespace bli                       = cuvs::spatial::knn::detail::utils;
  auto [copy_stream, enable_prefetch] = bli::get_prefetch_stream(res);
  auto workspace_mr                   = raft::resource::get_workspace_resource_ref(res);
  auto large_workspace_mr             = raft::resource::get_large_workspace_resource_ref(res);

  // Single-batch read-only iterator for the input graph (graph_size rows fit in one batch).
  bli::batch_load_iterator<
    raft::mdspan<IdxT, raft::matrix_extent<int64_t>, raft::row_major, AccessorKnnGraph>>
    d_input_graph(res, knn_graph, graph_size, copy_stream, large_workspace_mr);
  auto input_view = (*d_input_graph).view();

  bli::batch_load_iterator<
    raft::mdspan<IdxT, raft::matrix_extent<int64_t>, raft::row_major, AccessorOutputGraph>>
    d_output_graph(res,
                   output_graph,
                   batch_size,
                   copy_stream,
                   workspace_mr,
                   enable_prefetch,
                   /*initialize=*/false,
                   /*host_writeback=*/true);
  d_output_graph.prefetch_next_batch();

  auto d_invalid_neighbor_list = raft::make_device_scalar<uint32_t>(res, 0u);

  const uint32_t num_warps = 4;
  const dim3 threads_prune(32 * num_warps, 1, 1);
  const dim3 blocks_prune(cuda::ceil_div(batch_size, num_warps), 1, 1);
  const size_t prune_smem_size = num_warps * knn_graph_degree * (sizeof(IdxT) + sizeof(uint32_t));

  for (uint32_t i_batch = 0; i_batch < num_batch; i_batch++) {
    auto output_view = (*d_output_graph).view();
    optimization::prune(blocks_prune,
                        threads_prune,
                        prune_smem_size,
                        raft::resource::get_cuda_stream(res).get(),
                        VariableDegree,
                        buffer(input_view),
                        buffer(output_view),
                        batch_size,
                        i_batch,
                        d_invalid_neighbor_list.data_handle(),
                        dev_stats.data_handle(),
                        buffer(d_natural_degree),
                        target_pruned_degree);
    RAFT_CUDA_TRY(cudaPeekAtLastError());

    d_output_graph.prefetch_next_batch();
    ++d_output_graph;
    RAFT_LOG_DEBUG(
      "# Pruning kNN Graph on GPUs (%.1lf %%)\r",
      (double)std::min<IdxT>((i_batch + 1) * batch_size, graph_size) / graph_size * 100);
  }
  raft::resource::sync_stream(res);
  RAFT_LOG_DEBUG("\n");

  uint32_t invalid_neighbor_list = 0;
  raft::copy(
    res, raft::make_host_scalar_view(&invalid_neighbor_list), d_invalid_neighbor_list.view());
  raft::copy(res, host_stats.view(), raft::make_const_mdspan(dev_stats.view()));
  raft::resource::sync_stream(res);

  RAFT_EXPECTS(
    invalid_neighbor_list == 0,
    "Could not generate an intermediate CAGRA graph because the initial kNN graph contains too "
    "many invalid or duplicated neighbor nodes. This error can occur, for example, if too many "
    "overflows occur during the norm computation between the dataset vectors.");

  num_keep = host_stats.data_handle()[0];
  num_full = host_stats.data_handle()[1];

  [[maybe_unused]] const double prune_end = cur_time();
  RAFT_LOG_DEBUG(
    "# Time for pruning on GPU: %.1lf sec, "
    "avg_no_detour_edges_per_node: %.2lf/%u, "
    "nodes_with_no_detour_at_all_edges: %.1lf%%",
    prune_end - prune_start,
    (double)num_keep / graph_size,
    output_graph_degree,
    (double)num_full / graph_size * 100);
}

}  // namespace

template <typename IdxT = uint32_t,
          typename AccessorKnnGraph =
            raft::host_device_accessor<cuda::std::default_accessor<IdxT>, raft::memory_type::host>,
          typename AccessorOutputGraph =
            raft::host_device_accessor<cuda::std::default_accessor<IdxT>, raft::memory_type::host>>
void optimize(
  raft::resources const& res_const,
  raft::mdspan<IdxT, raft::matrix_extent<int64_t>, raft::row_major, AccessorKnnGraph> knn_graph,
  raft::mdspan<IdxT, raft::matrix_extent<int64_t>, raft::row_major, AccessorOutputGraph> new_graph,
  const bool guarantee_connectivity           = true,
  const bool use_gpu_for_mst_optimization     = true,
  const double variable_graph_degree_fraction = 1.0)
{
  // TODO(achirkin): come up with a reasonable API to initialize a non-empty stream pool.
  // raft::resource::set_cuda_stream_pool below modifies the resource, so it cannot be const.
  // The optimize() is a heavy function, so copying the resource and creating a private stream pool
  // is not a big overhead.
  raft::resources res{res_const};

  // large temporary memory for large arrays, e.g. everything >= O(graph_size)
  auto large_tmp_mr = raft::resource::get_large_workspace_resource_ref(res);
  // temporary memory for small arrays, e.g. everything <= O(batchsize * graph_degree)
  auto default_ws_mr = raft::resource::get_workspace_resource_ref(res);

  // create a stream pool if not already present
  if (!res.has_resource_factory(raft::resource::resource_type::CUDA_STREAM_POOL) ||
      raft::resource::get_stream_pool_size(res) < 1) {
    raft::resource::set_cuda_stream_pool(res, std::make_shared<rmm::cuda_stream_pool>(1));
  }

  RAFT_EXPECTS(knn_graph.extent(0) == new_graph.extent(0),
               "Each input array is expected to have the same number of rows");
  RAFT_EXPECTS(new_graph.extent(1) <= knn_graph.extent(1),
               "output graph cannot have more columns than input graph");
  RAFT_EXPECTS(variable_graph_degree_fraction >= 0.0 && variable_graph_degree_fraction <= 1.0,
               "variable_graph_degree_fraction must be in [0, 1], but is %f",
               variable_graph_degree_fraction);
  // const uint64_t input_graph_degree  = knn_graph.extent(1);
  const uint64_t knn_graph_degree     = knn_graph.extent(1);
  const uint64_t output_graph_degree  = new_graph.extent(1);
  const uint64_t graph_size           = new_graph.extent(0);
  const uint64_t target_pruned_degree = std::max<uint64_t>(
    1, static_cast<uint64_t>(std::ceil(output_graph_degree * variable_graph_degree_fraction)));
  const bool variable_graph_degree = (target_pruned_degree < output_graph_degree);

  if (variable_graph_degree) {
    RAFT_LOG_DEBUG("# Pruning kNN graph (size=%lu, degree=%lu, target_pruned_degree=%lu)",
                   graph_size,
                   knn_graph_degree,
                   target_pruned_degree);
  } else {
    RAFT_LOG_DEBUG("# Pruning kNN graph (size=%lu, degree=%lu)", graph_size, knn_graph_degree);
  }

  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "cagra::graph::optimize(%zu, %zu, %u)", graph_size, knn_graph_degree, output_graph_degree);

  // Per-node "natural" degree produced by the prune step. Only allocated when the variable-degree
  // path is enabled. The prune kernel records here the count of edges with detour level <=
  // detour level at position (target_pruned_degree - 1). The merge kernel then both reads and
  // updates this array (after rev-graph back-fill the value becomes the final effective degree).
  auto d_natural_degree = raft::make_device_mdarray<uint32_t>(
    res,
    default_ws_mr,
    raft::make_extents<int64_t>(variable_graph_degree ? static_cast<int64_t>(graph_size) : 0));

  // MST optimization
  // currently, only using GPU path for MST optimization
  int64_t mst_graph_size = guarantee_connectivity ? graph_size : 0;
  auto mst_graph =
    raft::make_host_matrix<IdxT, int64_t, raft::row_major>(mst_graph_size, output_graph_degree);
  auto mst_graph_num_edges = raft::make_host_vector<uint32_t, int64_t>(mst_graph_size);

  if (guarantee_connectivity) {
    raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> block_scope(
      "cagra::graph::optimize/check_connectivity");
    RAFT_LOG_INFO("MST optimization is used to guarantee graph connectivity.");
    mst_optimization<IdxT>(
      res, knn_graph, mst_graph.view(), mst_graph_num_edges.view(), use_gpu_for_mst_optimization);

    for (uint64_t i = 0; i < graph_size; i++) {
      if (i < 8 || i >= graph_size - 8) {
        RAFT_LOG_DEBUG("# mst_graph_num_edges[%lu]: %u\n", i, mst_graph_num_edges(i));
      }
    }
  }

  // prune graph -- will always use GPU path
  {
    if (variable_graph_degree) {
      prune_graph_gpu<IdxT, AccessorKnnGraph, AccessorOutputGraph, true>(
        res, knn_graph, new_graph, d_natural_degree.view(), target_pruned_degree);
    } else {
      prune_graph_gpu<IdxT, AccessorKnnGraph, AccessorOutputGraph, false>(
        res, knn_graph, new_graph, d_natural_degree.view(), target_pruned_degree);
    }
  }

  // reverse graph creation will always use the GPU / large workspace resource
  auto d_rev_graph = raft::make_device_mdarray<IdxT>(
    res, large_tmp_mr, raft::make_extents<int64_t>(graph_size, output_graph_degree));

  // This should use the default workspace resource for random access / atomics
  auto d_rev_graph_count = raft::make_device_mdarray<uint32_t>(
    res, default_ws_mr, raft::make_extents<int64_t>(graph_size));

  [[maybe_unused]] const double time_make_start = cur_time();

  make_reverse_graph_gpu<IdxT>(res, new_graph, d_rev_graph.view(), d_rev_graph_count.view());

  raft::resource::sync_stream(res);

  [[maybe_unused]] const double time_make_end = cur_time();
  RAFT_LOG_DEBUG("\n# Making reverse graph time: %.1lf ms",
                 (time_make_end - time_make_start) * 1000.0);

  // Union-find forest of the merged graph for the connectivity check (random access / atomics)
  auto d_uf_parent =
    raft::make_device_mdarray<IdxT>(res, default_ws_mr, raft::make_extents<int64_t>(graph_size));

  // merge graph -- will always use GPU path
  {
    if (variable_graph_degree) {
      merge_graph_gpu<IdxT, AccessorOutputGraph, true>(res,
                                                       new_graph,
                                                       d_rev_graph.view(),
                                                       d_rev_graph_count.view(),
                                                       mst_graph.view(),
                                                       mst_graph_num_edges.view(),
                                                       guarantee_connectivity,
                                                       d_natural_degree.view(),
                                                       d_uf_parent.view());
    } else {
      merge_graph_gpu<IdxT, AccessorOutputGraph, false>(res,
                                                        new_graph,
                                                        d_rev_graph.view(),
                                                        d_rev_graph_count.view(),
                                                        mst_graph.view(),
                                                        mst_graph_num_edges.view(),
                                                        guarantee_connectivity,
                                                        d_natural_degree.view(),
                                                        d_uf_parent.view());
    }
  }

  // d_rev_graph_count is no longer needed after the merge and serves as scratch here.
  log_connected_components<IdxT>(res, d_uf_parent.view(), d_rev_graph_count.view());

  raft::resource::sync_stream(res);

  // Debug: compute and log average graph degree if relevant
  if (raft::default_logger().should_log(rapids_logger::level_enum::debug) &&
      variable_graph_degree) {
    auto d_avg_natural = raft::make_device_scalar<double>(res, 0);
    double avg_natural = 0;
    optimization::average_degree(buffer(d_natural_degree.view()),
                                 d_avg_natural.data_handle(),
                                 raft::resource::get_cuda_stream(res).get());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    raft::copy(res, raft::make_host_scalar_view(&avg_natural), d_avg_natural.view());
    raft::resource::sync_stream(res);
    RAFT_LOG_DEBUG(
      "# Variable graph degree: avg natural degree = %.2f / %lu", avg_natural, output_graph_degree);
  }

  // These host-side checks are expensive (O(N*D^2)) and only used as debug
  // diagnostics, so only run them when debug logging is active at runtime.
  if (raft::default_logger().should_log(rapids_logger::level_enum::debug)) {
    log_incoming_edges_histogram<IdxT, AccessorOutputGraph>(res, new_graph);

    check_duplicates_and_out_of_range<IdxT, AccessorOutputGraph>(res, new_graph);
  }
}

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
