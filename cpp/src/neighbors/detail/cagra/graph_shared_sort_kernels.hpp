/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

#include <cuda_fp16.h>
#include <cuvs/distance/distance_type.hpp>

namespace cuvs::neighbors::cagra::detail::graph {

template <typename DataT>
void launch_sort_knn_graph_impl(cudaStream_t stream,
                                cuvs::distance::DistanceType metric,
                                DataT const* dataset,
                                uint32_t dataset_size,
                                uint32_t dataset_dim,
                                uint32_t dataset_stride,
                                uint32_t* knn_graph,
                                uint32_t graph_degree);

}  // namespace cuvs::neighbors::cagra::detail::graph
