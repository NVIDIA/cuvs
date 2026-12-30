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

#include "../core/detail/histogram_helpers.hpp"
#include "../core/detail/shared_primitives.hpp"
#include "../core/omp_wrapper.hpp"
#include "detail/ann_utils.cuh"
#include "scann/scann_build_kernels.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cuda/memory_resource>
#include <cuda_bf16.h>
#include <cuvs/cluster/kmeans.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/scann.hpp>
#include <cuvs/preprocessing/quantize/pq.hpp>
#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/host_device_accessor.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/pinned_mdarray.hpp>
#include <raft/core/resource/cublas_handle.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/cusolver_dn_handle.hpp>
#include <raft/linalg/detail/cublas_wrappers.hpp>
#include <raft/linalg/detail/cusolver_wrappers.hpp>
#include <raft/linalg/linalg_types.hpp>
#include <raft/random/rng_state.hpp>
#include <raft/util/cudart_utils.hpp>

namespace cuvs::neighbors::experimental::scann::detail {

template <typename T, typename IdxT>
struct gather_functor {
  auto operator()(raft::resources const& res,
                  raft::device_matrix_view<const T, int64_t> dataset,
                  raft::device_vector_view<const IdxT, int64_t> cluster_ids,
                  raft::device_matrix_view<T, int64_t> cluster_vecs,
                  cudaStream_t stream)
  {
    cuvs::core::detail::gather_rows_device(
      res, raft::make_const_mdspan(dataset), raft::make_const_mdspan(cluster_ids), cluster_vecs);
  }

  auto operator()(raft::resources const& res,
                  raft::host_matrix_view<const T, int64_t> dataset,
                  raft::device_vector_view<const IdxT, int64_t> cluster_ids,
                  raft::device_matrix_view<T, int64_t> cluster_vecs,
                  cudaStream_t stream)
  {
    auto h_cluster_ids = raft::make_host_vector<IdxT, int64_t>(cluster_ids.extent(0));

    raft::copy(res, h_cluster_ids.view(), raft::make_const_mdspan(cluster_ids));

    auto pinned_cluster =
      raft::make_host_matrix<T, int64_t>(cluster_vecs.extent(0), cluster_vecs.extent(1));

    raft::resource::sync_stream(res, stream);

    int n_threads = std::min<int>(cuvs::core::omp::get_max_threads(), 32);

#pragma omp parallel for num_threads(n_threads)
    for (int i = 0; i < h_cluster_ids.extent(0); i++) {
      // std::
      memcpy(pinned_cluster.data_handle() + i * pinned_cluster.extent(1),
             dataset.data_handle() + h_cluster_ids(i) * dataset.extent(1),
             sizeof(T) * dataset.extent(1));
    }

    raft::copy(
      res,
      raft::make_device_vector_view(cluster_vecs.data_handle(), pinned_cluster.size()),
      raft::make_host_vector_view<const T>(pinned_cluster.data_handle(), pinned_cluster.size()));
    raft::resource::sync_stream(res, stream);
  }
};
// Compute cluster sizes/offsets
template <typename LabelT, typename IdxT>
void compute_cluster_offsets(raft::resources const& dev_resources,
                             raft::device_vector_view<const LabelT, IdxT> clusters,
                             raft::device_vector_view<LabelT, int64_t> cluster_sizes,
                             raft::host_vector_view<LabelT, int64_t> host_offsets,
                             int64_t& max_cluster_size)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(dev_resources).get();
  cuda::mr::device_resource_ref device_memory =
    raft::resource::get_workspace_resource_ref(dev_resources);

  cuvs::core::detail::histogram_even(stream,
                                     device_memory,
                                     clusters.data_handle(),
                                     cluster_sizes.data_handle(),
                                     static_cast<int>(cluster_sizes.extent(0)),
                                     static_cast<int64_t>(clusters.extent(0)));

  auto const count = cluster_sizes.extent(0);
  raft::update_host(host_offsets.data_handle(), cluster_sizes.data_handle(), count, stream);
  raft::resource::sync_stream(dev_resources);

  // The cluster loader already needs host offsets. Compute both summaries in that pass.
  max_cluster_size = 0;
  LabelT offset    = 0;
  for (int64_t i = 0; i < count; ++i) {
    auto size        = host_offsets(i);
    max_cluster_size = std::max<int64_t>(max_cluster_size, size);
    host_offsets(i)  = offset;
    offset += size;
  }
  raft::update_device(cluster_sizes.data_handle(), host_offsets.data_handle(), count, stream);
}

// Sum elements of device vector into device scalar
template <typename T>
void sum_reduce_vector(raft::resources const& dev_resources,
                       raft::device_vector_view<T, int64_t> v,
                       raft::device_scalar_view<T> s)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(dev_resources).get();
  cuda::mr::device_resource_ref device_memory =
    raft::resource::get_workspace_resource_ref(dev_resources);

  RAFT_EXPECTS(v.extent(0) <= std::numeric_limits<int>::max(),
               "sum_reduce_vector length (%ld) exceeds INT_MAX",
               static_cast<long>(v.extent(0)));
  const int num_items       = static_cast<int>(v.extent(0));
  size_t temp_storage_bytes = 0;

  RAFT_CUDA_TRY(
    reduce_sum(nullptr, temp_storage_bytes, v.data_handle(), s.data_handle(), num_items, stream));

  rmm::device_uvector<char> temp_storage(temp_storage_bytes, stream, device_memory);

  RAFT_CUDA_TRY(reduce_sum(
    temp_storage.data(), temp_storage_bytes, v.data_handle(), s.data_handle(), num_items, stream));

  // raft::resource::sync_stream(dev_resources, stream);

  // cudaFree(d_temp_storage);
}

// Solve Ax = b for a symmetric, pos-def matrix A via cholesky factorization
template <typename T>
void cholesky_solver(raft::resources const& dev_resources,
                     raft::device_matrix_view<T, int64_t, raft::col_major> A,
                     raft::device_vector_view<T, int64_t> b,
                     raft::device_vector_view<T, int64_t> x)
{
  cudaStream_t stream          = raft::resource::get_cuda_stream(dev_resources).get();
  cusolverDnHandle_t cusolverH = raft::resource::get_cusolver_dn_handle(dev_resources);
  cuda::mr::device_resource_ref device_memory =
    raft::resource::get_workspace_resource_ref(dev_resources);

  // RAFT_CUSOLVER_TRY(cusolverDnSetStream(cusolverH, stream));

  int n                 = A.extent(0);
  int lda               = n;
  int lwork             = 0;
  cublasFillMode_t uplo = CUBLAS_FILL_MODE_LOWER;

  // compute bufferszie for potrf
  RAFT_CUSOLVER_TRY(raft::linalg::detail::cusolverDnpotrf_bufferSize(
    cusolverH, uplo, n, A.data_handle(), lda, &lwork));
  // compute cholesky factorization w/ potrf
  auto devInfo = raft::make_device_scalar(dev_resources, 0);
  rmm::device_uvector<T> d_work(lwork, stream, device_memory);

  RAFT_CUSOLVER_TRY(raft::linalg::detail::cusolverDnpotrf(
    cusolverH, uplo, n, A.data_handle(), lda, d_work.data(), lwork, devInfo.data_handle(), stream));

  // solve Ax = b
  int ldb  = b.extent(0);
  int nrhs = 1;

  RAFT_CUSOLVER_TRY(raft::linalg::detail::cusolverDnpotrs(cusolverH,
                                                          uplo,
                                                          n,
                                                          nrhs,
                                                          A.data_handle(),
                                                          lda,
                                                          b.data_handle(),
                                                          ldb,
                                                          devInfo.data_handle(),
                                                          stream));
}

// Apply Anisotropic Vector Quantization to a single cluster
// via Theorem 4.2 in https://arxiv.org/abs/1908.10396 with
//   h_i_parallel = eta * || x_i || ^ (eta - 1)
//   h_i_orthogonal = ||x _i || ^ (eta -1)
// as taken from the open source ScaNN implementation
template <typename T>
void compute_avq_centroid(raft::resources const& dev_resources,
                          raft::device_matrix_view<T, int64_t> x,
                          raft::device_vector_view<T, int64_t> avq_centroid,
                          raft::device_scalar_view<T> rescale_num,
                          raft::device_scalar_view<T> rescale_denom,
                          float eta)
{
  // Compute and scale norms
  auto norms = raft::make_device_vector<float, int64_t>(dev_resources, x.extent(0));

  cuvs::core::detail::row_l2_norm(
    dev_resources, x.data_handle(), norms.data_handle(), x.extent(0), x.extent(1), false);

  auto stream    = raft::resource::get_cuda_stream(dev_resources).get();
  auto weights   = raft::make_device_vector<float, int64_t>(dev_resources, x.extent(0));
  auto factors   = raft::make_device_vector<float, int64_t>(dev_resources, x.extent(0));
  auto dots      = raft::make_device_vector<float, int64_t>(dev_resources, x.extent(1));
  auto x_trans_x = raft::make_device_matrix<float, int64_t, raft::col_major>(
    dev_resources, x.extent(1), x.extent(1));
  launch_avq(stream,
             x.data_handle(),
             norms.data_handle(),
             weights.data_handle(),
             factors.data_handle(),
             avq_centroid.data_handle(),
             dots.data_handle(),
             x_trans_x.data_handle(),
             x.extent(0),
             x.extent(1),
             eta);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  auto sum_norms_eta_1 = raft::make_device_scalar<float>(dev_resources, 0.f);
  sum_reduce_vector(dev_resources, weights.view(), sum_norms_eta_1.view());
  auto eta_m_1       = raft::make_device_scalar<float>(dev_resources, eta - 1);
  auto cublas_handle = raft::resource::get_cublas_handle(dev_resources);

  raft::linalg::detail::cublas_device_pointer_mode<true> pm(cublas_handle);

  RAFT_CUBLAS_TRY(
    cublasSetStream(cublas_handle, raft::resource::get_cuda_stream(dev_resources).get()));

  RAFT_CUBLAS_TRY(cublasSgemm(cublas_handle,
                              cublasOperation_t::CUBLAS_OP_N,
                              cublasOperation_t::CUBLAS_OP_T,
                              x.extent(1),
                              x.extent(1),
                              x.extent(0),
                              eta_m_1.data_handle(),
                              x.data_handle(),
                              x.extent(1),
                              x.data_handle(),
                              x.extent(1),
                              sum_norms_eta_1.data_handle(),
                              x_trans_x.view().data_handle(),
                              x.extent(1)));

  cholesky_solver(dev_resources, x_trans_x.view(), avq_centroid, avq_centroid);

  auto scale = raft::make_device_scalar<float>(dev_resources, eta);
  int dim    = static_cast<int>(x.extent(1));
  RAFT_CUBLAS_TRY(
    cublasSscal(cublas_handle, dim, scale.data_handle(), avq_centroid.data_handle(), 1));
  RAFT_CUBLAS_TRY(cublasSdot(cublas_handle,
                             dim,
                             dots.data_handle(),
                             1,
                             avq_centroid.data_handle(),
                             1,
                             rescale_num.data_handle()));
  RAFT_CUBLAS_TRY(cublasSdot(cublas_handle,
                             dim,
                             avq_centroid.data_handle(),
                             1,
                             avq_centroid.data_handle(),
                             1,
                             rescale_denom.data_handle()));
}

template <typename T>
void rescale_avq_centroids(raft::resources const& dev_resources,
                           raft::device_matrix_view<T, int64_t> centroids,
                           raft::device_vector_view<T, int64_t> rescale_num_v,
                           raft::device_vector_view<T, int64_t> rescale_denom_v,
                           raft::device_vector_view<uint32_t, int64_t> cluster_sizes,
                           uint32_t dataset_size)
{
  auto rescale_num   = raft::make_device_scalar<float>(dev_resources, 0);
  auto rescale_denom = raft::make_device_scalar<float>(dev_resources, 0);

  sum_reduce_vector(dev_resources, rescale_num_v, rescale_num.view());

  auto stream = raft::resource::get_cuda_stream(dev_resources).get();
  launch_weight_clusters(stream,
                         rescale_denom_v.data_handle(),
                         cluster_sizes.data_handle(),
                         dataset_size,
                         cluster_sizes.extent(0));
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  sum_reduce_vector(dev_resources, rescale_denom_v, rescale_denom.view());

  auto rescale_num_ptr   = rescale_num.data_handle();
  auto rescale_denom_ptr = rescale_denom.data_handle();

  launch_rescale(
    stream, centroids.data_handle(), rescale_num_ptr, rescale_denom_ptr, centroids.size());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/**
 * A class for loading clusters into a compact matrix (sparse gather)
 * for use in AVQ.
 *
 * There are two possible scenarios:
 * 1. Dataset is stored in device memory: No host buffers are allocated,
 *    and the gather is performed on device
 * 2. Dataset is stored in host memory: Two pinned buffers are allocated
 *    in host for fast DtoH copies of cluster ids, and fast HtoD copy of the
 *    cluster matrix, while amortizing the cost of allocating pinned memory.
 *    The gather is performed on cpu, overlapping with GPU compute. Copies are
 * 	 allocated on the provided stream, allowing for overlapping with
 *		 other work on other streams.
 */
template <typename T, typename LabelT>
class cluster_loader {
 private:
  raft::pinned_matrix<T, int64_t> cluster_buf_;
  raft::pinned_vector<LabelT, int64_t> cluster_ids_buf_;
  raft::device_matrix<T, int64_t> d_cluster_buf_;
  raft::device_matrix<T, int64_t> d_cluster_copy_buf_;
  const T* dataset_ptr_;
  raft::host_vector_view<const LabelT, int64_t> h_cluster_offsets_;
  raft::device_vector_view<const LabelT, int64_t> cluster_ids_;
  cuda::stream_ref stream_;
  int64_t dim_;
  int64_t n_rows_;
  bool needs_copy_;

  int64_t cur_idx_  = -1;
  int64_t copy_idx_ = -1;

  size_t cluster_size(LabelT idx)
  {
    if (idx + 1 < h_cluster_offsets_.extent(0)) {
      return h_cluster_offsets_(idx + 1) - h_cluster_offsets_(idx);
    }
    return n_rows_ - h_cluster_offsets_(idx);
  }

  cluster_loader(raft::resources const& res,
                 const T* dataset_ptr,
                 int64_t dim,
                 int64_t n_rows,
                 int64_t max_cluster_size,
                 int64_t h_buf_size,
                 raft::host_vector_view<LabelT, int64_t> h_cluster_offsets,
                 raft::device_vector_view<LabelT, int64_t> cluster_ids,
                 bool needs_copy,
                 cuda::stream_ref stream)
    : dim_(dim),
      n_rows_(n_rows),
      dataset_ptr_(dataset_ptr),
      cluster_buf_(raft::make_pinned_matrix<T, int64_t>(res, h_buf_size, dim)),
      cluster_ids_buf_(raft::make_pinned_vector<LabelT, int64_t>(res, h_buf_size)),
      d_cluster_buf_(raft::make_device_matrix<T, int64_t>(res, max_cluster_size, dim)),
      d_cluster_copy_buf_(raft::make_device_matrix<T, int64_t>(res, max_cluster_size, dim)),
      h_cluster_offsets_(h_cluster_offsets),
      cluster_ids_(cluster_ids),
      needs_copy_(needs_copy),
      stream_(stream)
  {
  }

 public:
  cluster_loader(raft::resources const& res,
                 raft::device_matrix_view<const T, int64_t> dataset_view,
                 raft::host_vector_view<LabelT, int64_t> h_cluster_offsets,
                 raft::device_vector_view<LabelT, int64_t> cluster_ids,
                 int64_t max_cluster_size,
                 cuda::stream_ref stream)
    : cluster_loader(res,
                     dataset_view.data_handle(),
                     dataset_view.extent(1),
                     dataset_view.extent(0),
                     max_cluster_size,
                     0,
                     h_cluster_offsets,
                     cluster_ids,
                     false,
                     stream)

  {
  }

  cluster_loader(raft::resources const& res,
                 raft::host_matrix_view<const T, int64_t> dataset_view,
                 raft::host_vector_view<LabelT, int64_t> h_cluster_offsets,
                 raft::device_vector_view<LabelT, int64_t> cluster_ids,
                 int64_t max_cluster_size,
                 cuda::stream_ref stream)
    : cluster_loader(res,
                     dataset_view.data_handle(),
                     dataset_view.extent(1),
                     dataset_view.extent(0),
                     max_cluster_size,
                     max_cluster_size,
                     h_cluster_offsets,
                     cluster_ids,
                     true,
                     stream)

  {
  }

  /**
   * @brief load and return a view of the provided cluster
   *
   * @param res: the raft resources;
   * @param cluster_idx: the index of the cluster to be loaded
   * @return device_matrix_view of the cluster vectors
   */
  raft::device_matrix_view<T, int64_t> load_cluster(raft::resources const& res, LabelT cluster_idx)
  {
    size_t size = cluster_size(cluster_idx);

    // Check if cluster is already loaded
    if (cur_idx_ != cluster_idx) {
      // If not, load the cluster
      if (copy_idx_ != cluster_idx) { prefetch_cluster(res, cluster_idx); }

      // swap buffers
      std::swap(d_cluster_buf_, d_cluster_copy_buf_);
      std::swap(cur_idx_, copy_idx_);
    }

    return raft::make_device_matrix_view<T, int64_t>(d_cluster_buf_.data_handle(), size, dim_);
  }

  /** @brief Perform gather operation on stream_
   *
   * @param res: the raft resources
   * @param cluster_idx: the index of the cluster
   */
  void prefetch_cluster(raft::resources const& res, LabelT cluster_idx)
  {
    if (cluster_idx >= h_cluster_offsets_.extent(0)) { return; }

    size_t size = cluster_size(cluster_idx);

    auto cluster_ids = raft::make_device_vector_view<const LabelT, int64_t>(
      cluster_ids_.data_handle() + h_cluster_offsets_(cluster_idx), size);

    auto cluster_vectors =
      raft::make_device_matrix_view<float, int64_t>(d_cluster_copy_buf_.data_handle(), size, dim_);

    if (needs_copy_) {
      // For prefetching to overlap with other gpu work
      // we need to schedule copies on the provided copy stream stream_
      auto copy_res = raft::resources(res);
      raft::resource::set_cuda_stream(copy_res, stream_);

      // htod
      auto h_cluster_ids =
        raft::make_pinned_vector_view<LabelT, int64_t>(cluster_ids_buf_.data_handle(), size);

      raft::copy(copy_res, h_cluster_ids, cluster_ids);
      raft::resource::sync_stream(res, stream_);

      auto pinned_cluster = raft::make_pinned_matrix_view<T, int64_t>(
        cluster_buf_.data_handle(), cluster_vectors.extent(0), cluster_vectors.extent(1));

      int n_threads = std::min<int>(cuvs::core::omp::get_max_threads(), 32);
#pragma omp parallel for num_threads(n_threads)
      for (int i = 0; i < h_cluster_ids.extent(0); i++) {
        memcpy(pinned_cluster.data_handle() + i * pinned_cluster.extent(1),
               dataset_ptr_ + h_cluster_ids(i) * dim_,
               sizeof(T) * dim_);
      }

      raft::copy(copy_res, cluster_vectors, raft::make_const_mdspan(pinned_cluster));
      raft::resource::sync_stream(res, stream_);
    } else {
      // dtod
      auto dataset_view =
        raft::make_device_matrix_view<const T, int64_t>(dataset_ptr_, n_rows_, dim_);

      launch_gather(raft::resource::get_cuda_stream(res).get(),
                    dataset_view.data_handle(),
                    cluster_ids.data_handle(),
                    cluster_vectors.data_handle(),
                    size,
                    dim_);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }

    copy_idx_ = cluster_idx;
  }
};

/**
 * @brief Perform AVQ adjustment on cluster centers
 *
 * Apply Anisotropic Vector Quantization to recompute cluster centers
 * via Theorem 4.2 in https://arxiv.org/abs/1908.10396 with
 *  h_i_parallel = eta * || x_i || ^ (eta - 1)
 * h_i_orthogonal = ||x _i || ^ (eta -1)
 * as taken from the open source ScaNN implementation
 *
 * @tparam T
 * @tparam IdxT
 * @tparam LabelT
 * @tparam Accessor
 * @param res raft resources
 * @param dataset the dataset (host or device), size [n_rows, dim]
 * @param centroids_view cluster centers, size [n_clusters, dim]
 * @param labels_view nearest cluster idx for each dataset vector, size [n_rows]
 * @param eta the weight for the parallel component of the residual in the avq update
 */
template <typename T,
          typename IdxT   = int64_t,
          typename LabelT = uint32_t,
          typename Accessor =
            raft::host_device_accessor<cuda::std::default_accessor<T>, raft::memory_type::host>>
void apply_avq(raft::resources const& res,
               raft::mdspan<const T, raft::matrix_extent<IdxT>, raft::row_major, Accessor> dataset,
               raft::device_matrix_view<T, IdxT> centroids_view,
               raft::device_vector_view<const LabelT, IdxT> labels_view,
               float eta,
               cuda::stream_ref copy_stream)
{
  // Compute clusters

  auto cluster_offsets = raft::make_device_vector<uint32_t, int64_t>(res, centroids_view.extent(0));
  auto clusters        = raft::make_device_vector<uint32_t, int64_t>(res, dataset.extent(0));
  int64_t max_cluster_size = 0;

  auto h_cluster_offsets = raft::make_host_vector<uint32_t, int64_t>(cluster_offsets.extent(0));
  compute_cluster_offsets(
    res, labels_view, cluster_offsets.view(), h_cluster_offsets.view(), max_cluster_size);

  launch_clusters(raft::resource::get_cuda_stream(res).get(),
                  labels_view.data_handle(),
                  clusters.data_handle(),
                  cluster_offsets.data_handle(),
                  dataset.extent(0),
                  labels_view.extent(0));
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  auto rescale_num   = raft::make_device_vector<float, int64_t>(res, centroids_view.extent(0));
  auto rescale_denom = raft::make_device_vector<float, int64_t>(res, centroids_view.extent(0));

  cluster_loader<T, LabelT> loader(
    res, dataset, h_cluster_offsets.view(), clusters.view(), max_cluster_size, copy_stream);
  raft::resource::sync_stream(res);

  RAFT_LOG_DEBUG("Compute AVQ centroids\n");

  for (int i = 0; i < h_cluster_offsets.extent(0); i++) {
    auto cluster_vectors = loader.load_cluster(res, i);

    auto avq_centroid = raft::make_device_vector_view<float, int64_t>(
      centroids_view.data_handle() + i * dataset.extent(1), dataset.extent(1));
    auto rescale_num_view   = raft::make_device_scalar_view<float>(rescale_num.data_handle() + i);
    auto rescale_denom_view = raft::make_device_scalar_view<float>(rescale_denom.data_handle() + i);

    compute_avq_centroid(
      res, cluster_vectors, avq_centroid, rescale_num_view, rescale_denom_view, eta);

    loader.prefetch_cluster(res, i + 1);

    // make sure work is done before swapping buffers in cluster_loader
    raft::resource::sync_stream(res);
  }

  rescale_avq_centroids(res,
                        centroids_view,
                        rescale_num.view(),
                        rescale_denom.view(),
                        cluster_offsets.view(),
                        dataset.extent(0));
  raft::resource::sync_stream(res);
}
/** Fix the internal indexing type to avoid integer underflows/overflows */
using ix_t = int64_t;

/**
 * @brief Subtract cluster center coordinates from each dataset vector.
 *
 * residual[i, k] = dataset[i ,k] - centers[l, k],
 * where l = labels[i], the cluster label corresponding to vector i.
 *
 * @tparam T
 * @tparam LabelT
 * @param res raft resources
 * @param dataset dataset vectors, size [n_rows, dim]
 * @param centers cluster center coordinates, size [n_clusters, dim]
 * @param labels cluster labels, size [n_rows]
 * @return device matrix with the residuals, size [n_rows, dim]
 */
template <typename T, typename LabelT>
auto compute_residuals(raft::resources const& res,
                       raft::device_matrix_view<const T, int64_t> dataset,
                       raft::device_matrix_view<const T, int64_t> centers,
                       raft::device_vector_view<const LabelT, int64_t> labels)
  -> raft::device_matrix<T, int64_t, raft::row_major>
{
  auto dim       = dataset.extent(1);
  auto residuals = raft::make_device_matrix<T, int64_t>(res, labels.extent(0), dim);

  // compute residuals for AVQ assignments
  launch_residuals(raft::resource::get_cuda_stream(res).get(),
                   residuals.data_handle(),
                   dataset.data_handle(),
                   centers.data_handle(),
                   labels.data_handle(),
                   residuals.size(),
                   dim);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  return residuals;
}

/**
 * @brief Unpack VPQ codes into 1-byte per code
 *
 * VPQ gives codes in a "packed" form. In the case of 4 bit PQ, each byte stores
 * codes for 2 subspaces in a packed form.
 *
 * This function unpacks the  subspace codes into one byte each. This is for
 * interoperability with open source ScaNN, which doesn't pack codes
 *
 * @tparam IdxT
 * @param res raft resources
 * @param unpacked_codes_view matrix of unpacked codes, size  [n_rows, dim / pq_dim]
 * @param codes_view packed codes from vpq, size [n_rows, ceil((dim / pq_dim * pq_bits) / 8)]
 * @param pq_bits number of bits used for PQ
 * @param num_subspaces the number of pq_subspaces (dim / pq_dim)
 */
template <typename IdxT>
void unpack_codes(raft::resources const& res,
                  raft::device_matrix_view<uint8_t, IdxT> unpacked_codes_view,
                  raft::device_matrix_view<const uint8_t, IdxT> codes_view,
                  int pq_bits,
                  int num_subspaces)
{
  if (pq_bits == 4) {
    launch_unpack(raft::resource::get_cuda_stream(res).get(),
                  unpacked_codes_view.data_handle(),
                  codes_view.data_handle(),
                  unpacked_codes_view.size(),
                  num_subspaces,
                  codes_view.extent(1));
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
}

/**
 * @brief Quantized a float dataset as bfloat16, with noise shaping (AVQ)
 *
 * During quantization we replace each input vector coordinate `f` of type float32 with a bfloat16
 * coordinate `b`. One way to do this would be to simply assign the nearest bfloat16 value to
 * each coordinate. This would be the best way to quantize if we want to minimize the L2
 * distance between the quantized and the original vector.
 *
 * In the AVQ method, we use a different cost function. To minimize that, we consider nearest
 * representable bfloat16 values (`b1`, `b2`) around `f`, and select the one that minimizes the AVQ
 * cost function. In two dimensions we need to consider the four neighboring quantized vectors:
 * b1       b2
 *        f
 * b3      b4
 *
 * In N dimension we will select one the vertices of an N dimensional hypercube as the quantized
 * vector. To find the minimum without enumerating all the combinations, a coordinate descent
 * method is used.
 * @tparam IdxT
 * @param res raft resources
 * @param dataset the dataset (device only) size [n_rows, dim]
 * @param bf16_dataset the quantized dataset (device only) size [n_rows, dim]
 * @param noise_shaping_threshold the threshold for AVQ
 */
template <typename IdxT>
void quantize_bfloat16_noise_shaped(raft::resources const& res,
                                    raft::device_matrix_view<const float, IdxT> dataset,
                                    raft::device_matrix_view<int16_t, IdxT> bf16_dataset,
                                    float noise_shaping_threshold)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();

  IdxT n_rows = dataset.extent(0);
  auto norms  = raft::make_device_vector<float, IdxT>(res, n_rows);

  // populate square norms
  cuvs::core::detail::row_l2_norm(res,
                                  dataset.data_handle(),
                                  norms.data_handle(),
                                  static_cast<int64_t>(n_rows),
                                  static_cast<int64_t>(dataset.extent(1)),
                                  false);

  launch_quantize(stream,
                  bf16_dataset.data_handle(),
                  dataset.data_handle(),
                  norms.data_handle(),
                  n_rows,
                  dataset.extent(1),
                  noise_shaping_threshold);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/**
 * @brief Quantized a float dataset as bfloat16, with optional noise shaping (AVQ)
 *
 * @tparam IdxT
 * @param res raft resources
 * @param dataset the dataset (device only) size [n_rows, dim]
 * @param bf16_dataset the quantized dataset (device only) size [n_rows, dim]
 * @param noise_shaping_threshold the threshold for AVQ (nan when not using AVQ)
 */
template <typename IdxT>
void quantize_bfloat16(raft::resources const& res,
                       raft::device_matrix_view<const float, IdxT> dataset,
                       raft::device_matrix_view<int16_t, IdxT> bf16_dataset,
                       float noise_shaping_threshold)
{
  if (!std::isnan(noise_shaping_threshold)) {
    quantize_bfloat16_noise_shaped(res, dataset, bf16_dataset, noise_shaping_threshold);
  } else {
    launch_quantize(raft::resource::get_cuda_stream(res).get(),
                    bf16_dataset.data_handle(),
                    dataset.data_handle(),
                    nullptr,
                    dataset.extent(0),
                    dataset.extent(1),
                    noise_shaping_threshold);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
}

/**
 * @brief sample dataset vectors/labels and compute their residuals for PQ training
 *
 * @tparam T
 * @tparms LabelT
 * @tparam Accessor
 * @param res raft resources
 * @param random_state state for random generator
 * @param dataset the dataset (host or device), size [n_rows, dim]
 * @param centroids the centers from kmeans training, size [n_clusters, dim]
 * @param labels the idx of the nearest center for each dataset vector, size [n_rows]
 * @param n_samples number of samples
 * @return the sampled residuals for PQ training, size [n_samples, dim]
 */
template <typename T,
          typename LabelT,
          typename Accessor =
            raft::host_device_accessor<cuda::std::default_accessor<T>, raft::memory_type::host>>
auto sample_training_residuals(
  raft::resources const& res,
  random::RngState random_state,
  raft::mdspan<const T, raft::matrix_extent<int64_t>, raft::row_major, Accessor> dataset,
  raft::device_matrix_view<const T, int64_t> centroids,
  raft::device_vector_view<const LabelT, int64_t> labels,
  int64_t n_samples) -> raft::device_matrix<T, int64_t, raft::row_major>
{
  int64_t n_dim = dataset.extent(1);

  raft::device_vector<int64_t, int64_t> train_indices =
    cuvs::core::detail::excess_subsample_i64(res, random_state, dataset.extent(0), n_samples);

  auto trainset = raft::make_device_matrix<T, int64_t>(res, n_samples, n_dim);

  gather_functor<T, int64_t>{}(res,
                               dataset,
                               raft::make_const_mdspan(train_indices.view()),
                               trainset.view(),
                               raft::resource::get_cuda_stream(res).get());

  // Considering labels as a single column matrix for use in gather
  auto labels_view =
    raft::make_device_matrix_view<const LabelT, int64_t>(labels.data_handle(), labels.extent(0), 1);
  auto trainset_labels = raft::make_device_matrix<LabelT, int64_t>(res, n_samples, 1);

  cuvs::core::detail::gather_rows_device(
    res, labels_view, raft::make_const_mdspan(train_indices.view()), trainset_labels.view());

  return compute_residuals<T, LabelT>(
    res,
    raft::make_const_mdspan(trainset.view()),
    centroids,
    raft::make_device_vector_view<const LabelT, int64_t>(trainset_labels.data_handle(), n_samples));
}
/**
 * @brief Compute SOAR labels for each dataset vector
 *
 * Compute a second, spilled cluster for each dataset vector by minimizing
 * the loss function in Theorem 3.1 of https://arxiv.org/abs/2404.00774
 *
 * @tparam T
 * @tparam LavelT
 * @param res raft resources
 * @param dataset the dataset, size [n_rows, dim]
 * @param residuals the residual vectors r, size [n_rows, dim]
 * @param centers the cluster centers, size [n_clusters, dim]
 * @param labels the cluster assignments, size [n_rows]
 * @param soar_labels the computed soar labels
 * @param lambda the weight for the projection of a residual r' onto r in the SOAR loss
 */
template <typename T, typename LabelT>
void compute_soar_labels(raft::resources const& dev_resources,
                         raft::device_matrix_view<const T, int64_t> dataset,
                         raft::device_matrix_view<const T, int64_t> residuals,
                         raft::device_matrix_view<T, int64_t> centers,
                         raft::device_vector_view<const LabelT, int64_t> labels,
                         raft::device_vector_view<LabelT, int64_t> soar_labels,
                         float lambda)
{
  auto dim = dataset.extent(1);

  // compute SOAR metric for each center
  auto soar_scores =
    raft::make_device_matrix<float, int64_t>(dev_resources, dataset.extent(0), centers.extent(0));
  auto n_centers = centers.extent(0);

  auto residuals_norm = raft::make_device_matrix<float, int64_t>(
    dev_resources, residuals.extent(0), residuals.extent(1));

  auto stream = raft::resource::get_cuda_stream(dev_resources).get();
  launch_normalize(
    stream, residuals.data_handle(), residuals_norm.data_handle(), residuals.extent(0), dim);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  int64_t n_rows = dataset.extent(0);

  auto cublas_handle = raft::resource::get_cublas_handle(dev_resources);

  auto alpha = raft::make_host_scalar<float>(1.0);
  auto beta  = raft::make_host_scalar<float>(0.0);

  auto dataset_dot_residual = raft::make_device_vector<float, int64_t>(dev_resources, n_rows);

  RAFT_CUBLAS_TRY(cublasSgemvStridedBatched(cublas_handle,
                                            CUBLAS_OP_N,
                                            1,
                                            dim,
                                            alpha.data_handle(),
                                            dataset.data_handle(),
                                            1,
                                            dim,
                                            residuals_norm.data_handle(),
                                            1,
                                            dim,
                                            beta.data_handle(),
                                            dataset_dot_residual.data_handle(),
                                            1,
                                            1,
                                            n_rows));

  auto centers_norm = raft::make_device_vector<float, int64_t>(dev_resources, centers.extent(0));

  cuvs::core::detail::row_l2_norm(dev_resources,
                                  centers.data_handle(),
                                  centers_norm.data_handle(),
                                  centers.extent(0),
                                  centers.extent(1),
                                  false);

  auto gemm = [&](const float* input, float a, float b) {
    RAFT_CUBLAS_TRY(cublasSgemm(cublas_handle,
                                CUBLAS_OP_T,
                                CUBLAS_OP_N,
                                n_centers,
                                n_rows,
                                dim,
                                &a,
                                centers.data_handle(),
                                dim,
                                input,
                                dim,
                                &b,
                                soar_scores.data_handle(),
                                n_centers));
  };
  gemm(residuals_norm.data_handle(), 1.f, 0.f);
  launch_soar(stream,
              soar_scores.data_handle(),
              dataset_dot_residual.data_handle(),
              soar_scores.size(),
              n_centers,
              lambda);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  gemm(dataset.data_handle(), -2.f, 1.f);
  launch_labels(stream,
                soar_scores.data_handle(),
                centers_norm.data_handle(),
                soar_labels.data_handle(),
                n_rows,
                n_centers);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}
using namespace cuvs::spatial::knn::detail;  // NOLINT

inline void convert_pq_codebook(
  raft::resources const& res,
  raft::device_matrix_view<const float, uint32_t, raft::row_major> full_codebook_view,
  raft::device_matrix_view<float, uint32_t, raft::row_major> dst_codebook,
  uint32_t num_subspaces,
  uint32_t dim_per_subspace,
  uint32_t num_clusters)
{
  launch_codebook(raft::resource::get_cuda_stream(res).get(),
                  dst_codebook.data_handle(),
                  full_codebook_view.data_handle(),
                  dst_codebook.size(),
                  num_subspaces,
                  dim_per_subspace,
                  num_clusters);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/* @defgroup scann_build_detail scann build
 * @{
 */

/**
 * Helper for training kmeans centers in a balaned or unbalaned manner
 *
 * @tparam T
 * @tparam IxT
 * @tparms Accessor
 * @param res raft resources
 * @param dataset the dataset (host or device), size [n_rows, dim]
 * @param centers cluster centers, size [n_clusters, dim]
 * @param n_iters max kmeans training iterations
 * @param n_rows_train number of dataset rows for training
 * @param random_state random generator state
 * @param kmeans_type whether to use balanced or unbalanced training
 */
template <typename T,
          typename IdxT = int64_t,
          typename Accessor =
            raft::host_device_accessor<cuda::std::default_accessor<T>, raft::memory_type::host>>
void train_kmeans(
  raft::resources const& res,
  raft::mdspan<const T, raft::matrix_extent<IdxT>, raft::row_major, Accessor> dataset,
  raft::device_matrix_view<float, IdxT> centers,
  uint32_t n_iters,
  uint32_t n_rows_train,
  raft::random::RngState random_state,
  cuvs::cluster::kmeans::kmeans_type type)
{
  IdxT dim = dataset.extent(1);

  auto trainset = raft::make_device_matrix<T, int64_t>(res, 0, 0);

  cuda::mr::device_resource_ref trainset_mr = raft::resource::get_workspace_resource_ref(res);

  size_t free_mem = raft::resource::get_workspace_free_bytes(res);

  if (n_rows_train * dim * sizeof(T) > free_mem) {
    trainset_mr = raft::resource::get_large_workspace_resource_ref(res);
  }
  // sample/project
  try {
    trainset = raft::make_device_mdarray<T, int64_t>(
      res, trainset_mr, raft::make_extents<int64_t>(n_rows_train, dim));
  } catch (raft::logic_error& e) {
    RAFT_LOG_ERROR(
      "Insufficient device memory for kmeans training set allocation. Please "
      "reduce kmeans_n_rows_train.");
    throw;
  }

  cuvs::core::detail::sample_rows(res, random_state, dataset, trainset.view());

  if (type == cuvs::cluster::kmeans::kmeans_type::KMeansBalanced) {
    cuvs::cluster::kmeans::balanced_params kmeans_params;
    kmeans_params.n_iters = n_iters;

    cuvs::cluster::kmeans::fit(
      res, kmeans_params, raft::make_const_mdspan(trainset.view()), centers);
  } else {
    cuvs::cluster::kmeans::params kmeans_params;
    kmeans_params.max_iter   = n_iters;
    kmeans_params.n_clusters = centers.extent(0);
    kmeans_params.init       = cuvs::cluster::kmeans::params::InitMethod::Random;
    kmeans_params.tol        = 1e-5;

    auto inertia = raft::make_host_scalar<float>(res, 0.0);
    auto n_iter  = raft::make_host_scalar<int64_t>(res, 0);

    cuvs::cluster::kmeans::fit(res,
                               kmeans_params,
                               raft::make_const_mdspan(trainset.view()),
                               std::nullopt,
                               centers,
                               inertia.view(),
                               n_iter.view());
  }
  raft::resource::sync_stream(res);
}

/**
 * Helper for kmeans prediction
 *
 * @tparam T
 * @tparam IxT
 * @tparms Accessor
 * @param res raft resources
 * @param dataset the dataset (host or device), size [n_rows, dim]
 * @param centers cluster centers, size [n_clusters, dim]
 * @param labels cluster labels for dataset rows, size [n_rows]
 * @param batch_size number of rows per batch
 * @param enable_prefetch toggle prefetching for HtoD when dataset in host memory
 * @param copy_stream cuda stream for prefetching
 */
template <typename T,
          typename IdxT = int64_t,
          typename Accessor =
            raft::host_device_accessor<cuda::std::default_accessor<T>, raft::memory_type::host>>
void predict_kmeans(
  raft::resources const& res,
  raft::mdspan<const T, raft::matrix_extent<IdxT>, raft::row_major, Accessor> dataset,
  raft::device_matrix_view<const float, IdxT> centers,
  raft::device_vector_view<uint32_t, IdxT> labels,
  size_t batch_size,
  bool enable_prefetch,
  cuda::stream_ref copy_stream)
{
  cuvs::cluster::kmeans::balanced_params kmeans_params;

  auto device_memory = raft::resource::get_workspace_resource_ref(res);

  auto dataset_vec_batches = utils::make_batch_load_iterator<T>(res,
                                                                dataset.data_handle(),
                                                                dataset.extent(0),
                                                                dataset.extent(1),
                                                                batch_size,
                                                                copy_stream,
                                                                device_memory,
                                                                enable_prefetch);

  dataset_vec_batches.reset();
  dataset_vec_batches.prefetch_next_batch();

  RAFT_LOG_DEBUG("Batched kmeans prediction.\n");
  for (const auto& batch : dataset_vec_batches) {
    auto batch_view = raft::make_device_matrix_view<const T, int64_t>(
      batch.data(), batch.size(), dataset.extent(1));

    auto batch_labels_view = raft::make_device_vector_view<uint32_t, int64_t>(
      labels.data_handle() + batch.offset(), batch.size());

    cuvs::cluster::kmeans::predict(res, kmeans_params, batch_view, centers, batch_labels_view);

    dataset_vec_batches.prefetch_next_batch();

    // Make sure work on device is finished before swapping buffers
    raft::resource::sync_stream(res);
  }
}

template <typename T,
          typename IdxT = int64_t,
          typename Accessor =
            raft::host_device_accessor<cuda::std::default_accessor<T>, raft::memory_type::host>>
index<T, IdxT> build(
  raft::resources const& res,
  const index_params& params,
  raft::mdspan<const T, raft::matrix_extent<IdxT>, raft::row_major, Accessor> dataset)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
  IdxT dim            = dataset.extent(1);

  RAFT_LOG_DEBUG("Creating empty index");

  index<T, IdxT> idx(res, params, dataset.extent(0), dataset.extent(1));
  raft::device_matrix_view<float, int64_t> centers_view   = idx.centers();
  raft::device_vector_view<uint32_t, int64_t> labels_view = idx.labels();
  raft::random::RngState random_state{137};

  // setup params for kmeans prediction + quantization
  auto device_memory = raft::resource::get_workspace_resource_ref(res);

  constexpr size_t kReasonableMaxBatchSize = 65536;
  size_t max_batch_size = std::min<size_t>(dataset.extent(0), kReasonableMaxBatchSize);
  auto copy_stream      = raft::resource::get_cuda_stream(res);
  bool enable_prefetch  = false;

  if (res.has_resource_factory(raft::resource::resource_type::CUDA_STREAM_POOL)) {
    if (raft::resource::get_stream_pool_size(res) >= 1) {
      enable_prefetch = true;

      copy_stream = raft::resource::get_stream_from_stream_pool(res);
    }
  }

  train_kmeans(res,
               dataset,
               centers_view,
               params.kmeans_n_iters,
               params.kmeans_n_rows_train,
               random_state,
               cuvs::cluster::kmeans::kmeans_type::KMeansBalanced);

  predict_kmeans(res,
                 dataset,
                 raft::make_const_mdspan(centers_view),
                 labels_view,
                 max_batch_size,
                 enable_prefetch,
                 copy_stream);

  // AVQ update of KMeans centroids
  apply_avq(res,
            dataset,
            centers_view,
            raft::make_const_mdspan(labels_view),
            params.partitioning_eta,
            copy_stream);

  if (params.n_coarse_clusters > 0) {
    raft::device_matrix_view<float, int64_t> coarse_centers   = idx.coarse_centers();
    raft::device_vector_view<uint32_t, int64_t> coarse_labels = idx.coarse_labels();

    // Coarse clusters are trained in an unbalanced manner, which gives better recall
    train_kmeans(res,
                 raft::make_const_mdspan(centers_view),
                 coarse_centers,
                 params.kmeans_n_iters,
                 centers_view.extent(0),
                 random_state,
                 cuvs::cluster::kmeans::kmeans_type::KMeans);

    size_t top_level_batch_size = std::min<size_t>(centers_view.extent(0), kReasonableMaxBatchSize);

    predict_kmeans(res,
                   raft::make_const_mdspan(centers_view),
                   raft::make_const_mdspan(coarse_centers),
                   coarse_labels,
                   top_level_batch_size,
                   enable_prefetch,
                   copy_stream);

    // AVQ coarse centers are not rescaled
    apply_avq(res,
              raft::make_const_mdspan(centers_view),
              coarse_centers,
              raft::make_const_mdspan(coarse_labels),
              params.partitioning_eta,
              copy_stream);

    auto residuals = compute_residuals<T, uint32_t>(res,
                                                    raft::make_const_mdspan(centers_view),
                                                    raft::make_const_mdspan(coarse_centers),
                                                    coarse_labels);

    compute_soar_labels<T, uint32_t>(res,
                                     raft::make_const_mdspan(centers_view),
                                     raft::make_const_mdspan(residuals.view()),
                                     coarse_centers,
                                     coarse_labels,
                                     idx.coarse_soar_labels(),
                                     params.soar_lambda);
  }

  raft::device_vector_view<uint32_t, int64_t> soar_labels_view = idx.soar_labels();

  // Train PQ codebooks
  RAFT_LOG_DEBUG("Train PQ Codebooks\n");

  // Limit PQ training rows to 100k. IVF-PQ/VPQ limit to 65k as recall
  // doesn't increase significantly. ScaNN configs in common benchmarks use 100k,
  // so staying consistent with that.
  constexpr int64_t kMaxPQTrainRows = 100000;
  int64_t pq_n_rows_train           = std::min(params.pq_n_rows_train, kMaxPQTrainRows);

  auto trainset_residuals = sample_training_residuals(res,
                                                      random_state,
                                                      dataset,
                                                      raft::make_const_mdspan(centers_view),
                                                      raft::make_const_mdspan(labels_view),
                                                      pq_n_rows_train);

  int num_subspaces    = dataset.extent(1) / params.pq_dim;
  int dim_per_subspace = params.pq_dim;
  int num_clusters     = 1 << params.pq_bits;

  cuvs::preprocessing::quantize::pq::params pq_build_params(
    params.pq_bits,
    num_subspaces,
    true,
    false,
    0,
    params.pq_train_iters,
    cuvs::cluster::kmeans::kmeans_type::KMeansBalanced,
    pq_n_rows_train / num_clusters,
    1024);

  auto pq_quantizer = cuvs::preprocessing::quantize::pq::build(
    res, pq_build_params, raft::make_const_mdspan(trainset_residuals.view()));

  auto dataset_vec_batches = utils::make_batch_load_iterator<T>(res,
                                                                dataset.data_handle(),
                                                                dataset.extent(0),
                                                                dataset.extent(1),
                                                                max_batch_size,
                                                                copy_stream,
                                                                device_memory,
                                                                enable_prefetch);

  dataset_vec_batches.reset();
  dataset_vec_batches.prefetch_next_batch();

  // Quantize residuals for both normal and SOAR assignments
  RAFT_LOG_DEBUG("Quantize residuals");
  for (const auto& batch : dataset_vec_batches) {
    auto batch_view = raft::make_device_matrix_view<const T, int64_t>(
      batch.data(), batch.size(), dataset.extent(1));

    auto batch_labels_view = raft::make_device_vector_view<const uint32_t, int64_t>(
      labels_view.data_handle() + batch.offset(), batch.size());

    auto batch_soar_labels_view = raft::make_device_vector_view<uint32_t, int64_t>(
      soar_labels_view.data_handle() + batch.offset(), batch.size());

    // Compute residuals for use in SOAR + quantization
    auto avq_residuals = compute_residuals<T, uint32_t>(
      res, batch_view, raft::make_const_mdspan(centers_view), batch_labels_view);

    // Compute SOAR labels.
    // We compute SOAR labels in this loop to eliminate one HtoD copy of the full dataset.
    compute_soar_labels<T, uint32_t>(res,
                                     batch_view,
                                     raft::make_const_mdspan(avq_residuals.view()),
                                     centers_view,
                                     batch_labels_view,
                                     batch_soar_labels_view,
                                     params.soar_lambda);

    // Compute and quantize residuals using the public PQ API
    int64_t codes_dim = cuvs::preprocessing::quantize::pq::get_quantized_dim(pq_build_params);
    auto avq_quant    = raft::make_device_matrix<uint8_t, IdxT>(res, batch.size(), codes_dim);
    cuvs::preprocessing::quantize::pq::transform(
      res, pq_quantizer, raft::make_const_mdspan(avq_residuals.view()), avq_quant.view());

    // Compute and quantize SOAR residuals
    auto soar_residuals =
      compute_residuals<T, uint32_t>(res,
                                     batch_view,
                                     raft::make_const_mdspan(centers_view),
                                     raft::make_const_mdspan(batch_soar_labels_view));

    auto soar_quant = raft::make_device_matrix<uint8_t, IdxT>(res, batch.size(), codes_dim);
    cuvs::preprocessing::quantize::pq::transform(
      res, pq_quantizer, raft::make_const_mdspan(soar_residuals.view()), soar_quant.view());

    // Prefetch next batch
    dataset_vec_batches.prefetch_next_batch();
    // unpack codes
    if (pq_quantizer.params_quantizer.pq_bits == 8) {
      // Copy unpacked codes to host
      // TODO (rmaschal): these copies are blocking and not overlapped
      raft::copy(idx.quantized_residuals().data_handle() + batch.offset() * num_subspaces,
                 avq_quant.data_handle(),
                 avq_quant.size(),
                 stream);

      raft::copy(idx.quantized_soar_residuals().data_handle() + batch.offset() * num_subspaces,
                 soar_quant.data_handle(),
                 soar_quant.size(),
                 stream);
    } else {
      auto quantized_residuals =
        raft::make_device_matrix<uint8_t, IdxT>(res, batch.size(), num_subspaces);
      auto quantized_soar_residuals =
        raft::make_device_matrix<uint8_t, IdxT>(res, batch.size(), num_subspaces);

      unpack_codes(res,
                   quantized_residuals.view(),
                   raft::make_const_mdspan(avq_quant.view()),
                   params.pq_bits,
                   num_subspaces);
      unpack_codes(res,
                   quantized_soar_residuals.view(),
                   raft::make_const_mdspan(soar_quant.view()),
                   params.pq_bits,
                   num_subspaces);
      raft::copy(res,
                 raft::make_host_vector_view(
                   idx.quantized_residuals().data_handle() + batch.offset() * num_subspaces,
                   quantized_residuals.size()),
                 raft::make_device_vector_view<const uint8_t>(quantized_residuals.data_handle(),
                                                              quantized_residuals.size()));

      raft::copy(res,
                 raft::make_host_vector_view(
                   idx.quantized_soar_residuals().data_handle() + batch.offset() * num_subspaces,
                   quantized_soar_residuals.size()),
                 raft::make_device_vector_view<const uint8_t>(
                   quantized_soar_residuals.data_handle(), quantized_soar_residuals.size()));
    }

    // quantize dataset to bfloat16, if enabled. Similar to SOAR, quantization
    // is performed in this loop to improve locality
    // TODO (rmaschal): Might be more efficient to do on CPU, to avoid DtoH copy
    if (params.reordering_bf16) {
      auto bf16_dataset =
        raft::make_device_matrix<int16_t, int64_t>(res, batch_view.extent(0), dim);
      quantize_bfloat16(
        res, batch_view, bf16_dataset.view(), params.reordering_noise_shaping_threshold);
      raft::copy(res,
                 raft::make_host_vector_view(
                   idx.bf16_dataset().data_handle() + batch.offset() * dim, bf16_dataset.size()),
                 raft::make_device_vector_view<const int16_t>(bf16_dataset.data_handle(),
                                                              bf16_dataset.size()));
    }

    // Make sure work on device is finished before swapping buffers
    raft::resource::sync_stream(res);
  }

  // Codebooks from VPQ have the shape [subspace idx, subspace dim, code]
  // This converts the codebook into matrix format for easy interoperability
  // with open-source ScaNN search
  auto full_codebook_view = pq_quantizer.vpq_codebooks.manifest_view().pq_code_book;

  convert_pq_codebook(
    res, full_codebook_view, idx.pq_codebook(), num_subspaces, dim_per_subspace, num_clusters);

  raft::resource::sync_stream(res);

  return idx;
}

/**
 * @}
 */

}  // namespace cuvs::neighbors::experimental::scann::detail
namespace cuvs::neighbors::experimental::scann {

#define CUVS_INST_SCANN_BUILD(T, IdxT)                                         \
  auto build(raft::resources const& handle,                                    \
             const cuvs::neighbors::experimental::scann::index_params& params, \
             raft::device_matrix_view<const T, IdxT, raft::row_major> dataset) \
    -> cuvs::neighbors::experimental::scann::index<T, IdxT>                    \
  {                                                                            \
    return detail::build<T, IdxT>(handle, params, dataset);                    \
  }                                                                            \
                                                                               \
  auto build(raft::resources const& handle,                                    \
             const cuvs::neighbors::experimental::scann::index_params& params, \
             raft::host_matrix_view<const T, IdxT, raft::row_major> dataset)   \
    -> cuvs::neighbors::experimental::scann::index<T, IdxT>                    \
  {                                                                            \
    return detail::build<T, IdxT>(handle, params, dataset);                    \
  }

CUVS_INST_SCANN_BUILD(float, int64_t);

#undef CUVS_INST_SCANN_BUILD

}  // namespace cuvs::neighbors::experimental::scann
