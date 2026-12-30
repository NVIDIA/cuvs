/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "agglomerative_host.hpp"

#include <raft/core/copy.cuh>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <cub/device/device_reduce.cuh>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <vector>

namespace cuvs::cluster::agglomerative::detail {

template <typename value_idx>
RAFT_KERNEL write_levels_kernel(const value_idx* children, value_idx* parents, value_idx n_vertices)
{
  value_idx tid = blockDim.x * blockIdx.x + threadIdx.x;
  if (tid < n_vertices) {
    value_idx level = tid / 2;
    value_idx child = children[tid];
    parents[child]  = level;
  }
}

template <typename value_idx>
RAFT_KERNEL inherit_labels(const value_idx* children,
                           const value_idx* levels,
                           std::size_t n_leaves,
                           value_idx* labels,
                           int cut_level,
                           value_idx n_vertices)
{
  value_idx tid = blockDim.x * blockIdx.x + threadIdx.x;
  if (tid < n_vertices) {
    value_idx node      = children[tid];
    value_idx cur_level = tid / 2;
    if (cur_level > cut_level) return;

    value_idx cur_parent = node;
    value_idx label      = labels[cur_parent];

    while (label == -1) {
      cur_parent = cur_level + n_leaves;
      cur_level  = levels[cur_parent];
      label      = labels[cur_parent];
    }

    labels[node] = label;
  }
}

template <typename value_idx>
RAFT_KERNEL write_root_labels_kernel(const value_idx* label_roots,
                                     value_idx* labels,
                                     size_t n_clusters)
{
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < n_clusters) { labels[label_roots[tid]] = static_cast<value_idx>(tid); }
}

template <typename value_idx, int tpb = 256>
void extract_flattened_clusters(raft::resources const& handle,
                                value_idx* labels,
                                const value_idx* children,
                                size_t n_clusters,
                                size_t n_leaves)
{
  auto stream = raft::resource::get_cuda_stream(handle);

  if (n_clusters == 1) {
    RAFT_CUDA_TRY(cudaMemsetAsync(labels, 0, n_leaves * sizeof(value_idx), stream.get()));
    return;
  }

  auto n_edges = (n_leaves - 1) * 2;
  rmm::device_scalar<value_idx> d_max(stream);
  size_t ws_bytes = 0;
  RAFT_CUDA_TRY(cub::DeviceReduce::Max(
    nullptr, ws_bytes, children, d_max.data(), static_cast<int64_t>(n_edges), stream.get()));
  rmm::device_uvector<char> max_ws(ws_bytes, stream);
  RAFT_CUDA_TRY(cub::DeviceReduce::Max(
    max_ws.data(), ws_bytes, children, d_max.data(), static_cast<int64_t>(n_edges), stream.get()));

  value_idx n_vertices = d_max.value(stream) + 1;

  RAFT_EXPECTS(n_leaves > 0, "n_leaves must be positive");
  RAFT_EXPECTS(static_cast<std::size_t>(n_vertices) == static_cast<std::size_t>((n_leaves - 1) * 2),
               "Multiple components found in MST or MST is invalid. "
               "Cannot find single-linkage solution.");

  rmm::device_uvector<value_idx> levels(n_vertices, stream);
  value_idx n_blocks = raft::ceildiv(n_vertices, static_cast<value_idx>(tpb));
  write_levels_kernel<<<n_blocks, tpb, 0, stream.get()>>>(children, levels.data(), n_vertices);

  value_idx child_size         = (n_clusters - 1) * 2;
  value_idx children_cpy_start = n_edges - child_size;
  std::vector<value_idx> h_label_roots(child_size);
  raft::copy(h_label_roots.data(), children + children_cpy_start, child_size, stream);
  raft::resource::sync_stream(handle, stream);

  std::sort(h_label_roots.begin(), h_label_roots.end(), std::greater<value_idx>{});

  rmm::device_uvector<value_idx> d_label_roots(n_clusters, stream);
  raft::copy(
    d_label_roots.data(), h_label_roots.data() + (child_size - n_clusters), n_clusters, stream);

  rmm::device_uvector<value_idx> tmp_labels(n_vertices, stream);
  RAFT_CUDA_TRY(
    cudaMemsetAsync(tmp_labels.data(), 0xff, n_vertices * sizeof(value_idx), stream.get()));

  write_root_labels_kernel<value_idx>
    <<<raft::div_rounding_up_safe<size_t>(n_clusters, tpb), tpb, 0, stream.get()>>>(
      d_label_roots.data(), tmp_labels.data(), n_clusters);
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  value_idx cut_level = (n_edges / 2) - (n_clusters - 1);
  inherit_labels<<<n_blocks, tpb, 0, stream.get()>>>(
    children, levels.data(), n_leaves, tmp_labels.data(), cut_level, n_vertices);
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  raft::copy_async(labels, tmp_labels.data(), n_leaves, stream);
}

}  // namespace cuvs::cluster::agglomerative::detail
