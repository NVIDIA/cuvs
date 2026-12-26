/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "graph_core.cuh"
#include "graph_shared.cuh"

namespace cuvs::neighbors::cagra::detail::graph {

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
