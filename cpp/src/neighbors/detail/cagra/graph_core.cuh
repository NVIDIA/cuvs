/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../../../core/nvtx.hpp"
#include "../../../core/omp_wrapper.hpp"
#include <cuvs/neighbors/cagra_params.hpp>

#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/matrix/init.cuh>
#include <raft/util/cuda_rt_essentials.hpp>

#include <algorithm>
#include <cstdint>
#include <new>
#include <optional>

namespace cuvs::neighbors::cagra::detail::graph {

namespace {

inline int omp_threads_for_rows(uint64_t n_rows)
{
#if defined(_OPENMP)
  const int max_t = std::max(1, omp_get_max_threads());
#else
  const int max_t = 1;
#endif
  if (n_rows < 1024) { return 1; }
  if (n_rows < 2048) { return std::min(4, max_t); }
  if (n_rows < 8192) { return std::min(8, max_t); }
  if (n_rows < 16384) { return std::min(16, max_t); }
  return max_t;
}

// `output_graph` may be either the full 2D graph ([graph_size, degree], indexed with column `k`)
// or a single pre-extracted column passed as a 1D vector ([graph_size], indexed by row only). The
// rank is inspected at compile time; `k` is always the logical column index and is used for the
// natural-degree mask regardless of the view rank.
template <typename IdxT, typename OutputView>
__global__ void kern_make_rev_graph_k(
  OutputView output_graph,                            // [graph_size, degree] or [graph_size]
  raft::device_matrix_view<IdxT, int64_t> rev_graph,  // [graph_size, degree]
  raft::device_vector_view<uint32_t, int64_t> rev_graph_count,  // [graph_size]
  uint64_t k)
{
  const uint64_t tid  = threadIdx.x + (blockDim.x * blockIdx.x);
  const uint64_t tnum = blockDim.x * gridDim.x;

  const uint64_t graph_size       = rev_graph.extent(0);
  const uint32_t rev_graph_degree = rev_graph.extent(1);

  for (uint64_t src_id = tid; src_id < graph_size; src_id += tnum) {
    IdxT dest_id;
    if constexpr (OutputView::rank() == 2) {
      dest_id = output_graph(src_id, k);
    } else {
      dest_id = output_graph(src_id);
    }
    if (dest_id >= graph_size) continue;

    const uint32_t pos = atomicAdd(&rev_graph_count(dest_id), 1);
    if (pos < rev_graph_degree) { rev_graph(dest_id, pos) = static_cast<IdxT>(src_id); }
  }
}

}  // namespace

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

  raft::matrix::fill(res, d_rev_graph, kInvalidNeighbor<IdxT>);
  raft::matrix::fill(res, d_rev_graph_count, uint32_t(0));

  // Reverse edges are added one column at a time: all of column k before any of column k + 1.
  // When a node has more than `output_graph_degree` incoming edges, this order decides which of
  // them are kept, so every path below launches one kernel per column, in order, on one stream.
  const auto stream      = raft::resource::get_cuda_stream(res);
  auto add_reverse_edges = [&](auto graph_view, uint64_t n_cols) {
    const dim3 threads(256, 1, 1);
    const dim3 blocks(1024, 1, 1);
    for (uint64_t k = 0; k < n_cols; k++) {
      kern_make_rev_graph_k<<<blocks, threads, 0, stream.get()>>>(
        graph_view, d_rev_graph, d_rev_graph_count, k);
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
      const int nt      = omp_threads_for_rows(graph_size);
      for (uint64_t k = 0; k < output_graph_degree; k++) {
#pragma omp parallel for if (nt > 1) num_threads(nt)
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

}  // namespace cuvs::neighbors::cagra::detail::graph
