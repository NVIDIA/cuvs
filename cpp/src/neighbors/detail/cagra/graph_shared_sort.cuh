/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "graph_shared_sort_kernels.hpp"
#include <limits>
#include <raft/util/bitonic_sort.cuh>
#include <type_traits>

namespace cuvs::neighbors::cagra::detail::graph {

template <typename DataT>
void launch_sort_knn_graph_n32(cudaStream_t stream,
                               cuvs::distance::DistanceType metric,
                               DataT const* dataset,
                               uint32_t dataset_size,
                               uint32_t dataset_dim,
                               uint32_t dataset_stride,
                               uint32_t* knn_graph,
                               uint32_t graph_degree);

namespace {
template <class T>
__device__ __forceinline__ float to_float(T value)
{
  if constexpr (std::is_same_v<T, uint8_t>) { return static_cast<float>(value) / 256.0f; }
  if constexpr (std::is_same_v<T, int8_t>) { return static_cast<float>(value) / 128.0f; }
  return static_cast<float>(value);
}

template <class DATA_T, int numElementsPerThread>
__global__ void kern_sort(const DATA_T* const dataset,  // [dataset_chunk_size, dataset_stride]
                          const uint32_t dataset_dim,
                          const uint32_t dataset_stride,
                          uint32_t* const knn_graph,  // [graph_chunk_size, graph_degree]
                          const uint32_t graph_size,
                          const uint32_t graph_degree,
                          const cuvs::distance::DistanceType metric)
{
  const uint32_t srcNode = (blockDim.x * blockIdx.x + threadIdx.x) / 32;
  if (srcNode >= graph_size) { return; }

  const uint32_t lane_id = threadIdx.x % 32;

  float my_keys[numElementsPerThread];
  uint32_t my_vals[numElementsPerThread];

  // Compute distance from a src node to its neighbors
  for (int k = 0; k < graph_degree; k++) {
    const uint32_t dstNode = knn_graph[k + static_cast<uint64_t>(graph_degree) * srcNode];
    float dist             = 0;
    float norm2_dst        = 0;
    float set_union        = 0;
    if (metric == cuvs::distance::DistanceType::InnerProduct ||
        metric == cuvs::distance::DistanceType::CosineExpanded) {
      for (int d = lane_id; d < dataset_dim; d += 32) {
        auto elem_b = to_float(dataset[d + static_cast<uint64_t>(dataset_stride) * dstNode]);
        dist -= to_float(dataset[d + static_cast<uint64_t>(dataset_stride) * srcNode]) * elem_b;

        if (metric == cuvs::distance::DistanceType::CosineExpanded) {
          norm2_dst += elem_b * elem_b;
        }
      }
    } else if (metric == cuvs::distance::DistanceType::L2Expanded) {
      for (int d = lane_id; d < dataset_dim; d += 32) {
        float diff = to_float(dataset[d + static_cast<uint64_t>(dataset_stride) * srcNode]) -
                     to_float(dataset[d + static_cast<uint64_t>(dataset_stride) * dstNode]);
        dist += diff * diff;
      }
    } else if (metric == cuvs::distance::DistanceType::L1) {
      for (int d = lane_id; d < dataset_dim; d += 32) {
        float diff = to_float(dataset[d + static_cast<uint64_t>(dataset_stride) * srcNode]) -
                     to_float(dataset[d + static_cast<uint64_t>(dataset_stride) * dstNode]);
        dist += fabsf(diff);
      }
    } else if (metric == cuvs::distance::DistanceType::BitwiseHamming) {
      if constexpr (std::is_integral_v<DATA_T>) {
        for (int d = lane_id; d < dataset_dim; d += 32) {
          dist += __popc(
            static_cast<uint32_t>(dataset[d + static_cast<uint64_t>(dataset_stride) * srcNode] ^
                                  dataset[d + static_cast<uint64_t>(dataset_stride) * dstNode]) &
            0xffu);
        }
      }
    } else if (metric == cuvs::distance::DistanceType::BitwiseJaccard) {
      if constexpr (std::is_integral_v<DATA_T>) {
        for (int d = lane_id; d < dataset_dim; d += 32) {
          auto a = static_cast<uint8_t>(dataset[d + static_cast<uint64_t>(dataset_dim) * srcNode]);
          auto b = static_cast<uint8_t>(dataset[d + static_cast<uint64_t>(dataset_dim) * dstNode]);
          dist += __popc(a ^ b);
          set_union += __popc(a | b);
        }
      }
    }
    dist += __shfl_xor_sync(0xffffffff, dist, 1);
    dist += __shfl_xor_sync(0xffffffff, dist, 2);
    dist += __shfl_xor_sync(0xffffffff, dist, 4);
    dist += __shfl_xor_sync(0xffffffff, dist, 8);
    dist += __shfl_xor_sync(0xffffffff, dist, 16);

    if (metric == cuvs::distance::DistanceType::CosineExpanded) {
      norm2_dst += __shfl_xor_sync(0xffffffff, norm2_dst, 1);
      norm2_dst += __shfl_xor_sync(0xffffffff, norm2_dst, 2);
      norm2_dst += __shfl_xor_sync(0xffffffff, norm2_dst, 4);
      norm2_dst += __shfl_xor_sync(0xffffffff, norm2_dst, 8);
      norm2_dst += __shfl_xor_sync(0xffffffff, norm2_dst, 16);
      if (lane_id == (k % 32)) { dist /= sqrt(norm2_dst); }
    }

    if (metric == cuvs::distance::DistanceType::BitwiseJaccard) {
      for (int offset = 1; offset < 32; offset *= 2) {
        set_union += __shfl_xor_sync(0xffffffff, set_union, offset);
      }
      dist = set_union > 0.0f ? dist / set_union : 0.0f;
    }

    if (lane_id == (k % 32)) {
      my_keys[k / 32] = dist;
      my_vals[k / 32] = dstNode;
    }
  }
  for (int k = graph_degree; k < 32 * numElementsPerThread; k++) {
    if (lane_id == k % 32) {
      my_keys[k / 32] = std::numeric_limits<float>::max();
      my_vals[k / 32] = std::numeric_limits<uint32_t>::max();
    }
  }

  raft::util::bitonic<numElementsPerThread>(true).sort(my_keys, my_vals);

  for (int i = 0; i < numElementsPerThread; i++) {
    const int k = i * 32 + lane_id;
    if (k < graph_degree) {
      knn_graph[k + (static_cast<uint64_t>(graph_degree) * srcNode)] = my_vals[i];
    }
  }
}

constexpr int kMaxSortElementsPerThread = 32;

template <typename DataT>
using sort_kernel_type = void (*)(
  DataT const*, uint32_t, uint32_t, uint32_t*, uint32_t, uint32_t, cuvs::distance::DistanceType);

template <typename DataT>
auto select_sort_kernel_small(uint32_t degree) -> sort_kernel_type<DataT>
{
  if (degree <= 32 * 1) { return kern_sort<DataT, 1>; }
  if (degree <= 32 * 2) { return kern_sort<DataT, 2>; }
  if (degree <= 32 * 4) { return kern_sort<DataT, 4>; }
  if (degree <= 32 * 8) { return kern_sort<DataT, 8>; }
  return kern_sort<DataT, 16>;
}

}  // namespace

template <typename DataT>
void launch_sort_knn_graph_n32_impl(cudaStream_t stream,
                                    cuvs::distance::DistanceType metric,
                                    DataT const* dataset,
                                    uint32_t dataset_size,
                                    uint32_t dataset_dim,
                                    uint32_t dataset_stride,
                                    uint32_t* knn_graph,
                                    uint32_t graph_degree)
{
  constexpr uint32_t block_size = 256;
  auto const warps              = block_size / 32;
  auto const blocks             = (dataset_size + warps - 1) / warps;
  kern_sort<DataT, kMaxSortElementsPerThread><<<blocks, block_size, 0, stream>>>(
    dataset, dataset_dim, dataset_stride, knn_graph, dataset_size, graph_degree, metric);
}

template <typename DataT>
void launch_sort_knn_graph_impl(cudaStream_t stream,
                                cuvs::distance::DistanceType metric,
                                DataT const* dataset,
                                uint32_t dataset_size,
                                uint32_t dataset_dim,
                                uint32_t dataset_stride,
                                uint32_t* knn_graph,
                                uint32_t graph_degree)
{
  if (graph_degree > 32 * 16) {
    launch_sort_knn_graph_n32<DataT>(
      stream, metric, dataset, dataset_size, dataset_dim, dataset_stride, knn_graph, graph_degree);
    return;
  }

  auto kernel = select_sort_kernel_small<DataT>(graph_degree);

  constexpr uint32_t block_size = 256;
  auto const warps              = block_size / 32;
  auto const blocks             = (dataset_size + warps - 1) / warps;
  kernel<<<blocks, block_size, 0, stream>>>(
    dataset, dataset_dim, dataset_stride, knn_graph, dataset_size, graph_degree, metric);
}

}  // namespace cuvs::neighbors::cagra::detail::graph
