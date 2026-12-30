/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "graph_shared_sort.cuh"

namespace cuvs::neighbors::cagra::detail::graph {

template void launch_sort_knn_graph_impl(cudaStream_t,
                                         cuvs::distance::DistanceType,
                                         int8_t const*,
                                         uint32_t,
                                         uint32_t,
                                         uint32_t,
                                         uint32_t*,
                                         uint32_t);
template void launch_sort_knn_graph_impl(cudaStream_t,
                                         cuvs::distance::DistanceType,
                                         uint8_t const*,
                                         uint32_t,
                                         uint32_t,
                                         uint32_t,
                                         uint32_t*,
                                         uint32_t);

}  // namespace cuvs::neighbors::cagra::detail::graph
