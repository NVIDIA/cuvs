/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "graph_shared_sort.cuh"

namespace cuvs::neighbors::cagra::detail::graph {

template <typename DataT>
void launch_sort_knn_graph_n32(cudaStream_t stream,
                               cuvs::distance::DistanceType metric,
                               DataT const* dataset,
                               uint32_t dataset_size,
                               uint32_t dataset_dim,
                               uint32_t dataset_stride,
                               uint32_t* knn_graph,
                               uint32_t graph_degree)
{
  launch_sort_knn_graph_n32_impl(
    stream, metric, dataset, dataset_size, dataset_dim, dataset_stride, knn_graph, graph_degree);
}

template void launch_sort_knn_graph_n32<int8_t>(cudaStream_t,
                                                cuvs::distance::DistanceType,
                                                int8_t const*,
                                                uint32_t,
                                                uint32_t,
                                                uint32_t,
                                                uint32_t*,
                                                uint32_t);
template void launch_sort_knn_graph_n32<uint8_t>(cudaStream_t,
                                                 cuvs::distance::DistanceType,
                                                 uint8_t const*,
                                                 uint32_t,
                                                 uint32_t,
                                                 uint32_t,
                                                 uint32_t*,
                                                 uint32_t);

}  // namespace cuvs::neighbors::cagra::detail::graph
