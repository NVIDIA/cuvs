/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuvs/core/export.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/common.hpp>

#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>

#include <cuda_fp16.h>
#include <sys/time.h>

#include <cstdint>
#include <type_traits>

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

/** Run the existing CAGRA optimizer through one compiled instantiation instead of rematerializing
 *  its reverse-graph, prune, merge, and MST kernels in every CAGRA build/merge/optimize TU. */
CUVS_EXPORT void optimize_device_graph(
  raft::resources const& res,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> output_graph,
  bool guarantee_connectivity);

CUVS_EXPORT void optimize_graph(
  raft::resources const& res,
  raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
  raft::host_matrix_view<uint32_t, int64_t, raft::row_major> output_graph,
  bool guarantee_connectivity,
  bool use_gpu_for_mst_optimization,
  double variable_graph_degree_fraction);

CUVS_EXPORT void optimize_graph(
  raft::resources const& res,
  raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> output_graph,
  bool guarantee_connectivity,
  bool use_gpu_for_mst_optimization,
  double variable_graph_degree_fraction);

CUVS_EXPORT void optimize_graph(
  raft::resources const& res,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
  raft::host_matrix_view<uint32_t, int64_t, raft::row_major> output_graph,
  bool guarantee_connectivity,
  bool use_gpu_for_mst_optimization,
  double variable_graph_degree_fraction);

CUVS_EXPORT void optimize_graph(
  raft::resources const& res,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> output_graph,
  bool guarantee_connectivity,
  bool use_gpu_for_mst_optimization,
  double variable_graph_degree_fraction);

template <typename DataT,
          typename IdxT       = uint32_t,
          typename d_accessor = raft::host_device_accessor<cuda::std::default_accessor<DataT>,
                                                           raft::memory_type::device>,
          typename g_accessor =
            raft::host_device_accessor<cuda::std::default_accessor<IdxT>, raft::memory_type::host>>
void sort_knn_graph(
  raft::resources const& res,
  const cuvs::distance::DistanceType metric,
  raft::mdspan<const DataT, raft::matrix_extent<int64_t>, raft::row_major, d_accessor> dataset,
  raft::mdspan<IdxT, raft::matrix_extent<int64_t>, raft::row_major, g_accessor> knn_graph)
{
  static_assert(std::is_same_v<IdxT, uint32_t>, "CAGRA graph indices must be uint32_t");
  RAFT_EXPECTS(dataset.extent(0) == knn_graph.extent(0),
               "dataset size is expected to have the same number of graph index size");
  RAFT_EXPECTS(
    metric == cuvs::distance::DistanceType::InnerProduct ||
      metric == cuvs::distance::DistanceType::CosineExpanded ||
      metric == cuvs::distance::DistanceType::L2Expanded ||
      metric == cuvs::distance::DistanceType::BitwiseHamming ||
      metric == cuvs::distance::DistanceType::BitwiseJaccard ||
      metric == cuvs::distance::DistanceType::L1,
    "Unsupported metric. Only InnerProduct, CosineExpanded, L2Expanded, BitwiseHamming, L1 and "
    "BitwiseJaccard are supported");
  RAFT_EXPECTS(
    metric != cuvs::distance::DistanceType::BitwiseJaccard || (std::is_same_v<DataT, uint8_t>),
    "BitwiseJaccard distance is only supported for uint8_t data types. "
    "Current data type is not supported.");
  const uint64_t dataset_size = dataset.extent(0);
  const uint64_t dataset_dim  = dataset.extent(1);

  const IdxT graph_size             = dataset_size;
  const uint64_t input_graph_degree = knn_graph.extent(1);

  auto large_tmp_mr = raft::resource::get_large_workspace_resource_ref(res);

  auto d_input_graph = raft::make_device_mdarray<IdxT>(
    res, large_tmp_mr, raft::make_extents<int64_t>(graph_size, input_graph_degree));

  struct timeval tv_start;
  gettimeofday(&tv_start, nullptr);
  [[maybe_unused]] const double time_sort_start =
    static_cast<double>(tv_start.tv_sec) + static_cast<double>(tv_start.tv_usec) * 1e-6;
  RAFT_LOG_DEBUG("# Sorting kNN Graph on GPUs ");

  auto d_dataset = raft::make_device_mdarray<DataT>(
    res, large_tmp_mr, raft::make_extents<int64_t>(dataset_size, dataset_dim));
  raft::copy(res, d_dataset.view(), dataset);

  raft::copy(res, d_input_graph.view(), knn_graph);

  RAFT_LOG_DEBUG(".");
  launch_sort_knn_graph(res,
                        metric,
                        d_dataset.data_handle(),
                        static_cast<uint32_t>(dataset_size),
                        static_cast<uint32_t>(dataset_dim),
                        static_cast<uint32_t>(dataset_dim),
                        d_input_graph.data_handle(),
                        static_cast<uint32_t>(input_graph_degree));
  raft::resource::sync_stream(res);
  RAFT_LOG_DEBUG(".");
  raft::copy(res, knn_graph, raft::make_const_mdspan(d_input_graph.view()));
  RAFT_LOG_DEBUG("\n");

  struct timeval tv_end;
  gettimeofday(&tv_end, nullptr);
  [[maybe_unused]] const double time_sort_end =
    static_cast<double>(tv_end.tv_sec) + static_cast<double>(tv_end.tv_usec) * 1e-6;
  RAFT_LOG_DEBUG("# Sorting kNN graph time: %.1lf sec\n", time_sort_end - time_sort_start);
}

}  // namespace cuvs::neighbors::cagra::detail::graph
