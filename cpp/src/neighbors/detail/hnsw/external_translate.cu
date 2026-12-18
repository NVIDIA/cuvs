/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "external_translate.hpp"

#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/linalg/map.cuh>
#include <raft/util/cudart_utils.hpp>

namespace cuvs::neighbors::hnsw::detail::external {
namespace {

struct translate_graph_id {
  const uint32_t* local_to_global;
  size_t mapping_size;
  uint32_t* error;

  __device__ uint32_t operator()(uint32_t local) const
  {
    if (local == UINT32_MAX) { return local; }
    auto global = local < mapping_size ? local_to_global[local] : UINT32_MAX;
    if (global == UINT32_MAX) { atomicExch(error, 1u); }
    return global;
  }
};

}  // namespace

void translate_graph_ids(raft::resources const& res,
                         uint32_t* graph,
                         size_t graph_size,
                         const uint32_t* local_to_global,
                         size_t mapping_size,
                         uint32_t* error)
{
  RAFT_CUDA_TRY(cudaMemsetAsync(error, 0, sizeof(*error), raft::resource::get_cuda_stream(res)));
  auto graph_view = raft::make_device_vector_view<uint32_t, size_t>(graph, graph_size);
  raft::linalg::map(res,
                    graph_view,
                    translate_graph_id{local_to_global, mapping_size, error},
                    raft::make_const_mdspan(graph_view));
}

}  // namespace cuvs::neighbors::hnsw::detail::external
