/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuvs/core/export.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/common.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resources.hpp>

#include <cuda_fp16.h>

#include <cstdint>

namespace cuvs::neighbors::cagra::detail::graph {

// kern_sort capacity is WarpSize * numElementsPerThread; largest specialization uses 32.
inline constexpr uint64_t kMaxSortDegree = 32 * 32;

#define CUVS_DECL_CAGRA_GRAPH_SORT(DataT)                              \
  CUVS_EXPORT void launch_sort_knn_graph(raft::resources const& res,   \
                                         cuvs::distance::DistanceType, \
                                         DataT const* dataset,         \
                                         uint32_t dataset_size,        \
                                         uint32_t dataset_dim,         \
                                         uint32_t dataset_stride,      \
                                         uint32_t* knn_graph,          \
                                         uint32_t graph_degree)

CUVS_DECL_CAGRA_GRAPH_SORT(float);
CUVS_DECL_CAGRA_GRAPH_SORT(half);
CUVS_DECL_CAGRA_GRAPH_SORT(int8_t);
CUVS_DECL_CAGRA_GRAPH_SORT(uint8_t);

#undef CUVS_DECL_CAGRA_GRAPH_SORT

#define CUVS_DECL_CAGRA_GRAPH_SORT_BBQ(DataT)                          \
  CUVS_EXPORT void sort_knn_graph_bbq(                                 \
    raft::resources const& res,                                        \
    cuvs::distance::DistanceType metric,                               \
    cuvs::neighbors::device_bbq_dataset_view<DataT, int64_t> document, \
    cuvs::neighbors::device_bbq_dataset_view<DataT, int64_t> query,    \
    raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph)

CUVS_DECL_CAGRA_GRAPH_SORT_BBQ(float);
CUVS_DECL_CAGRA_GRAPH_SORT_BBQ(half);
CUVS_DECL_CAGRA_GRAPH_SORT_BBQ(int8_t);
CUVS_DECL_CAGRA_GRAPH_SORT_BBQ(uint8_t);

#undef CUVS_DECL_CAGRA_GRAPH_SORT_BBQ

/** Connects the weakly connected components of an optimized CAGRA graph in place.
 *  `dataset` rows are `dataset_stride` elements apart, in device memory if `dataset_on_device`.
 *  A device graph is bridged in place; a host graph has its sampled rows staged through the
 *  device. */
#define CUVS_DECL_CAGRA_GRAPH_BRIDGE(DataT)                            \
  CUVS_EXPORT void bridge_components(                                  \
    raft::resources const& res,                                        \
    cuvs::distance::DistanceType metric,                               \
    DataT const* dataset,                                              \
    bool dataset_on_device,                                            \
    int64_t dataset_stride,                                            \
    raft::host_matrix_view<uint32_t, int64_t, raft::row_major> graph); \
  CUVS_EXPORT void bridge_components(                                  \
    raft::resources const& res,                                        \
    cuvs::distance::DistanceType metric,                               \
    DataT const* dataset,                                              \
    bool dataset_on_device,                                            \
    int64_t dataset_stride,                                            \
    raft::device_matrix_view<uint32_t, int64_t, raft::row_major> graph)

CUVS_DECL_CAGRA_GRAPH_BRIDGE(float);
CUVS_DECL_CAGRA_GRAPH_BRIDGE(half);
CUVS_DECL_CAGRA_GRAPH_BRIDGE(int8_t);
CUVS_DECL_CAGRA_GRAPH_BRIDGE(uint8_t);

#undef CUVS_DECL_CAGRA_GRAPH_BRIDGE

/** Run the existing CAGRA optimizer through one compiled instantiation instead of rematerializing
 *  its reverse-graph, prune, merge, and MST kernels in every Fastener dtype TU. */
CUVS_EXPORT void optimize_device_graph(
  raft::resources const& res,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> output_graph,
  bool guarantee_connectivity);

}  // namespace cuvs::neighbors::cagra::detail::graph
