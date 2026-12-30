/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../nn_descent_bbq_device.cuh"
#include "graph_shared_bbq_kernels.hpp"
#include <limits>
#include <raft/util/bitonic_sort.cuh>

namespace cuvs::neighbors::cagra::detail::graph {

namespace {
using bbq_encoding_view_t               = bbq_raw::encoding;
using bbq_code_layout_t                 = bbq_raw::bbq_code_layout;
constexpr int kMaxSortElementsPerThread = 32;
// Runtime-layout inner product for 4-byte-aligned BBQ planes (validated on host before launch).
// Keeps the runtime plane loops rolled and omits unreachable byte tails, unlike
// bbq_detail::code_inner_product_planes which unrolls compile-time plane counts for nn_descent.
__device__ __forceinline__ uint32_t
bbq_code_inner_product_aligned(const uint8_t* row_document,
                               const bbq_code_layout_t document_layout,
                               const uint8_t* row_query,
                               const bbq_code_layout_t query_layout,
                               const size_t document_row_bytes)
{
  namespace bbq        = cuvs::neighbors::detail::bbq;
  namespace bbq_detail = cuvs::neighbors::detail::bbq;
  switch (query_layout) {
    case bbq_code_layout_t::packed_4b:
      if (document_layout == bbq_code_layout_t::packed_1b) {
        return bbq_detail::code_inner_product_1b_x_packed_4b(
          row_document, row_query, document_row_bytes);
      } else {
        uint32_t total = 0;
#pragma unroll 4
        for (size_t i = 0; i < document_row_bytes; i += sizeof(uint32_t)) {
          total =
            bbq_detail::dp4a_packed_4b_word(*reinterpret_cast<const uint32_t*>(row_document + i),
                                            *reinterpret_cast<const uint32_t*>(row_query + i),
                                            total);
        }
        return total;
      }
    case bbq_code_layout_t::packed_7b:
    case bbq_code_layout_t::packed_8b: {
      const uint8_t code_mask =
        static_cast<uint8_t>((uint32_t{1} << bbq::get_bit_width(query_layout)) - 1);
      const uint32_t word_mask = uint32_t{code_mask} * 0x01010101u;
      uint32_t result          = 0;
#pragma unroll 4
      for (size_t i = 0; i < document_row_bytes; i += sizeof(uint32_t)) {
        const auto a = *reinterpret_cast<const uint32_t*>(row_document + i) & word_mask;
        const auto b = *reinterpret_cast<const uint32_t*>(row_query + i) & word_mask;
        result       = __dp4a(a, b, result);
      }
      return result;
    }
    default: {
      const int document_planes = bbq_detail::get_code_planes(document_layout);
      const int query_planes    = bbq_detail::get_code_planes(query_layout);
      const size_t plane_bytes  = document_row_bytes / document_planes;
      uint32_t result           = 0;
#pragma unroll 1
      for (int i = 0; i < document_planes; ++i) {
#pragma unroll 1
        for (int j = 0; j < query_planes; ++j) {
          const uint8_t* a = row_document + i * plane_bytes;
          const uint8_t* b = row_query + j * plane_bytes;
          uint32_t partial = 0;
#pragma unroll 4
          for (size_t k = 0; k < plane_bytes; k += sizeof(uint32_t)) {
            partial += __popc(*reinterpret_cast<const uint32_t*>(a + k) &
                              *reinterpret_cast<const uint32_t*>(b + k));
          }
          result += partial << (i + j);
        }
      }
      return result;
    }
  }
}

/**
 * Distance between two dataset rows in quantized space
 */
__device__ __forceinline__ float bbq_row_distance(const bbq_encoding_view_t& encoding_document,
                                                  bbq_code_layout_t document_layout,
                                                  const bbq_encoding_view_t& encoding_query,
                                                  bbq_code_layout_t query_layout,
                                                  uint32_t dim,
                                                  const float* centroid_norm_sq,
                                                  cuvs::distance::DistanceType metric,
                                                  int64_t row_document,
                                                  int64_t row_query)
{
  namespace bbq_detail = cuvs::neighbors::detail::bbq;
  const uint32_t raw   = bbq_code_inner_product_aligned(
    encoding_document.codes + row_document * encoding_document.row_bytes,
    document_layout,
    encoding_query.codes + row_query * encoding_query.row_bytes,
    query_layout,
    encoding_document.row_bytes);
  return bbq_detail::bbq_calculate_metric(
    raw,
    bbq_detail::get_dequant_factors(encoding_document, row_document),
    bbq_detail::get_dequant_factors(encoding_query, row_query),
    encoding_document,
    encoding_query,
    dim,
    centroid_norm_sq,
    metric,
    bbq_detail::identity{},
    row_document,
    row_query);
}

// Type-erased over DataT: BBQ sorting only reads encoded bytes, layout enums, dim, and float
// centroid_norm_sq, never the original DataT centroid vector.
template <int numElementsPerThread>
__global__ void kern_sort_bbq(const bbq_encoding_view_t encoding_document,
                              const bbq_code_layout_t document_layout,
                              const bbq_encoding_view_t encoding_query,
                              const bbq_code_layout_t query_layout,
                              const uint32_t dim,
                              const float* centroid_norm_sq,
                              uint32_t* const knn_graph,  // [graph_size, graph_degree]
                              const uint32_t graph_size,
                              const uint32_t graph_degree,
                              const cuvs::distance::DistanceType metric)
{
  const uint32_t src_node = (blockDim.x * blockIdx.x + threadIdx.x) / 32;
  if (src_node >= graph_size) { return; }

  const uint32_t lane_id = threadIdx.x % 32;

  float my_keys[numElementsPerThread];
  uint32_t my_vals[numElementsPerThread];

  for (int i = 0; i < numElementsPerThread; i++) {
    const uint32_t k = i * 32 + lane_id;
    if constexpr (numElementsPerThread == 2) {
      // Explicit constant indexing prevents nvcc from spilling the 2-element arrays when the loop
      // stays rolled.
      float key    = std::numeric_limits<float>::max();
      uint32_t val = std::numeric_limits<uint32_t>::max();
      if (k < graph_degree) {
        val = knn_graph[k + static_cast<uint64_t>(graph_degree) * src_node];
        key = bbq_row_distance(encoding_document,
                               document_layout,
                               encoding_query,
                               query_layout,
                               dim,
                               centroid_norm_sq,
                               metric,
                               src_node,
                               val);
      }
      if (i == 0) {
        my_keys[0] = key;
        my_vals[0] = val;
      } else {
        my_keys[1] = key;
        my_vals[1] = val;
      }
    } else {
      if (k >= graph_degree) {
        my_keys[i] = std::numeric_limits<float>::max();
        my_vals[i] = std::numeric_limits<uint32_t>::max();
        continue;
      }
      const uint32_t dst_node = knn_graph[k + static_cast<uint64_t>(graph_degree) * src_node];
      my_keys[i]              = bbq_row_distance(encoding_document,
                                    document_layout,
                                    encoding_query,
                                    query_layout,
                                    dim,
                                    centroid_norm_sq,
                                    metric,
                                    src_node,
                                    dst_node);
      my_vals[i]              = dst_node;
    }
  }

  raft::util::bitonic<numElementsPerThread>(true).sort(my_keys, my_vals);

  for (int i = 0; i < numElementsPerThread; i++) {
    const uint32_t k = i * 32 + lane_id;
    if (k < graph_degree) {
      knn_graph[k + (static_cast<uint64_t>(graph_degree) * src_node)] = my_vals[i];
    }
  }
}

using sort_bbq_kernel_type = void (*)(bbq_encoding_view_t,
                                      bbq_code_layout_t,
                                      bbq_encoding_view_t,
                                      bbq_code_layout_t,
                                      uint32_t,
                                      const float*,
                                      uint32_t*,
                                      uint32_t,
                                      uint32_t,
                                      cuvs::distance::DistanceType);

auto select_sort_bbq_kernel(uint32_t degree) -> sort_bbq_kernel_type
{
  if (degree <= 32 * 1) { return kern_sort_bbq<1>; }
  if (degree <= 32 * 2) { return kern_sort_bbq<2>; }
  if (degree <= 32 * 4) { return kern_sort_bbq<4>; }
  if (degree <= 32 * 8) { return kern_sort_bbq<8>; }
  if (degree <= 32 * 16) { return kern_sort_bbq<16>; }
  return kern_sort_bbq<kMaxSortElementsPerThread>;
}
}  // namespace
void launch_sort_bbq(cudaStream_t stream,
                     bbq_raw::encoding encoding_document,
                     bbq_raw::bbq_code_layout document_layout,
                     bbq_raw::encoding encoding_query,
                     bbq_raw::bbq_code_layout query_layout,
                     uint32_t dim,
                     const float* centroid_norm_sq,
                     uint32_t* graph,
                     uint32_t graph_size,
                     uint32_t graph_degree,
                     cuvs::distance::DistanceType metric)
{
  auto kernel                   = select_sort_bbq_kernel(graph_degree);
  constexpr uint32_t block_size = 256;
  auto const warps              = block_size / 32;
  auto const blocks             = (graph_size + warps - 1) / warps;
  kernel<<<blocks, block_size, 0, stream>>>(encoding_document,
                                            document_layout,
                                            encoding_query,
                                            query_layout,
                                            dim,
                                            centroid_norm_sq,
                                            graph,
                                            graph_size,
                                            graph_degree,
                                            metric);
}

}  // namespace cuvs::neighbors::cagra::detail::graph
