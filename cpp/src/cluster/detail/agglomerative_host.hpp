/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/copy.cuh>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>

#include <cstddef>
#include <cstring>
#include <vector>

namespace cuvs::cluster::agglomerative::detail {

template <typename value_idx, typename value_t>
class UnionFind {
 public:
  value_idx next_label;
  std::vector<value_idx> parent;
  std::vector<value_idx> size;

  value_idx n_indices;

  explicit UnionFind(value_idx N_)
    : next_label(N_), parent(2 * N_ - 1, -1), size(2 * N_ - 1, 1), n_indices(2 * N_ - 1)
  {
    std::memset(size.data() + N_, 0, (size.size() - N_) * sizeof(value_idx));
  }

  value_idx find(value_idx n)
  {
    value_idx p = n;
    while (parent[n] != -1) {
      n = parent[n];
    }
    while (parent[p] != n) {
      p                                   = parent[p == -1 ? n_indices - 1 : p];
      parent[p == -1 ? n_indices - 1 : p] = n;
    }
    return n;
  }

  void perform_union(value_idx m, value_idx n)
  {
    size[next_label] = size[m] + size[n];
    parent[m]        = next_label;
    parent[n]        = next_label;
    next_label += 1;
  }
};

template <typename value_idx, typename value_t>
void build_dendrogram_host(raft::resources const& handle,
                           const value_idx* rows,
                           const value_idx* cols,
                           const value_t* data,
                           size_t nnz,
                           value_idx* children,
                           value_t* out_delta,
                           value_idx* out_size)
{
  auto stream       = raft::resource::get_cuda_stream(handle);
  value_idx n_edges = nnz;

  std::vector<value_idx> mst_src_h(n_edges);
  std::vector<value_idx> mst_dst_h(n_edges);
  std::vector<value_t> mst_weights_h(n_edges);

  raft::copy(handle,
             raft::make_host_vector_view(mst_src_h.data(), n_edges),
             raft::make_device_vector_view(rows, n_edges));
  raft::copy(handle,
             raft::make_host_vector_view(mst_dst_h.data(), n_edges),
             raft::make_device_vector_view(cols, n_edges));
  raft::copy(handle,
             raft::make_host_vector_view(mst_weights_h.data(), n_edges),
             raft::make_device_vector_view(data, n_edges));

  raft::resource::sync_stream(handle, stream);

  std::vector<value_idx> children_h(n_edges * 2);
  std::vector<value_idx> out_size_h(n_edges);
  std::vector<value_t> out_delta_h(n_edges);

  UnionFind<value_idx, value_t> U(nnz + 1);

  for (std::size_t i = 0; i < nnz; i++) {
    value_idx a   = mst_src_h[i];
    value_idx b   = mst_dst_h[i];
    value_t delta = mst_weights_h[i];

    value_idx aa = U.find(a);
    value_idx bb = U.find(b);

    value_idx children_idx       = i * 2;
    children_h[children_idx]     = aa;
    children_h[children_idx + 1] = bb;
    out_delta_h[i]               = delta;
    out_size_h[i]                = U.size[aa] + U.size[bb];

    U.perform_union(aa, bb);
  }

  raft::copy(handle,
             raft::make_device_vector_view(children, n_edges * 2),
             raft::make_host_vector_view(children_h.data(), n_edges * 2));
  raft::copy(handle,
             raft::make_device_vector_view(out_size, n_edges),
             raft::make_host_vector_view(out_size_h.data(), n_edges));
  raft::copy(handle,
             raft::make_device_vector_view(out_delta, n_edges),
             raft::make_host_vector_view(out_delta_h.data(), n_edges));
}

}  // namespace cuvs::cluster::agglomerative::detail
