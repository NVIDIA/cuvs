/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "graph_shared.cuh"
#include "utils.hpp"

#include "../../../preprocessing/quantize/detail/bbq_distance.cuh"

#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/error.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/util/bitonic_sort.cuh>
#include <raft/util/cuda_rt_essentials.hpp>

#include <sys/time.h>

#include <utility>

namespace cuvs::neighbors::cagra::detail::graph {
namespace {

inline double cur_time(void)
{
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return ((double)tv.tv_sec + (double)tv.tv_usec * 1e-6);
}

constexpr int kMaxSortElementsPerThread = 32;

using bbq_encoding_view_t = cuvs::preprocessing::quantize::bbq::detail::bbq_encoding_view_t;
using bbq_code_layout_t   = cuvs::preprocessing::quantize::bbq::bbq_code_layout;

/**
 * Distance between two dataset rows in quantized space
 */
__device__ __forceinline__ float bbq_row_distance(
  const bbq_encoding_view_t& encoding_document,
  bbq_code_layout_t document_layout,
  const bbq_encoding_view_t& encoding_query,
  bbq_code_layout_t query_layout,
  uint32_t dim,
  raft::device_scalar_view<const float, int64_t> centroid_norm_sq,
  cuvs::distance::DistanceType metric,
  int64_t row_document,
  int64_t row_query)
{
  namespace bbq_detail = cuvs::preprocessing::quantize::bbq::detail;
  const uint32_t raw =
    bbq_detail::code_inner_product(&encoding_document.codes(row_document, 0),
                                   document_layout,
                                   &encoding_query.codes(row_query, 0),
                                   query_layout,
                                   bbq_detail::get_encoded_row_length(encoding_document));
  return bbq_detail::bbq_calculate_metric(
    raw,
    bbq_detail::get_dequant_factors(encoding_document, row_document),
    bbq_detail::get_dequant_factors(encoding_query, row_query),
    encoding_document,
    encoding_query,
    dim,
    centroid_norm_sq,
    metric,
    raft::identity_op{},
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
                              const raft::device_scalar_view<const float, int64_t> centroid_norm_sq,
                              uint32_t* const knn_graph,  // [graph_size, graph_degree]
                              const uint32_t graph_size,
                              const uint32_t graph_degree,
                              const cuvs::distance::DistanceType metric)
{
  const uint32_t src_node = (blockDim.x * blockIdx.x + threadIdx.x) / raft::WarpSize;
  if (src_node >= graph_size) { return; }

  const uint32_t lane_id = threadIdx.x % raft::WarpSize;

  float my_keys[numElementsPerThread];
  uint32_t my_vals[numElementsPerThread];

  for (int i = 0; i < numElementsPerThread; i++) {
    const uint32_t k = i * raft::WarpSize + lane_id;
    if (k >= graph_degree) {
      my_keys[i] = utils::get_max_value<float>();
      my_vals[i] = utils::get_max_value<uint32_t>();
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

  raft::util::bitonic<numElementsPerThread>(true).sort(my_keys, my_vals);

  for (int i = 0; i < numElementsPerThread; i++) {
    const uint32_t k = i * raft::WarpSize + lane_id;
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
                                      raft::device_scalar_view<const float, int64_t>,
                                      uint32_t*,
                                      uint32_t,
                                      uint32_t,
                                      cuvs::distance::DistanceType);

auto select_sort_bbq_kernel(uint32_t degree) -> sort_bbq_kernel_type
{
  if (degree <= raft::WarpSize * 1) { return kern_sort_bbq<1>; }
  if (degree <= raft::WarpSize * 2) { return kern_sort_bbq<2>; }
  if (degree <= raft::WarpSize * 4) { return kern_sort_bbq<4>; }
  if (degree <= raft::WarpSize * 8) { return kern_sort_bbq<8>; }
  if (degree <= raft::WarpSize * 16) { return kern_sort_bbq<16>; }
  if (degree <= kMaxSortDegree) { return kern_sort_bbq<kMaxSortElementsPerThread>; }
  RAFT_FAIL(
    "The degree of input knn graph is too large (%u). It must be equal to or smaller than %lu.",
    degree,
    kMaxSortDegree);
}

void sort_knn_graph_bbq_erased(raft::resources const& res,
                               cuvs::distance::DistanceType metric,
                               bbq_encoding_view_t encoding_document,
                               bbq_code_layout_t document_layout,
                               bbq_encoding_view_t encoding_query,
                               bbq_code_layout_t query_layout,
                               uint32_t dim,
                               raft::device_scalar_view<const float, int64_t> centroid_norm_sq,
                               int64_t document_n_rows,
                               int64_t query_n_rows,
                               raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph)
{
  namespace bbq_detail = cuvs::preprocessing::quantize::bbq::detail;

  RAFT_EXPECTS(document_layout == query_layout ||
                 bbq_detail::is_asymmetric_layout_pair(document_layout, query_layout),
               "Unsupported BBQ (document, query) layout pair (%d, %d). Supported asymmetric "
               "pairs: (packed_1b, packed_4b), (packed_1b, transposed_2b), "
               "(packed_1b, transposed_4b), (transposed_2b, transposed_4b).",
               static_cast<int>(document_layout),
               static_cast<int>(query_layout));
  RAFT_EXPECTS(document_n_rows == knn_graph.extent(0) && query_n_rows == knn_graph.extent(0),
               "dataset size is expected to have the same number of graph index size");
  RAFT_EXPECTS(metric == cuvs::distance::DistanceType::L2Expanded ||
                 metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
                 metric == cuvs::distance::DistanceType::InnerProduct ||
                 metric == cuvs::distance::DistanceType::CosineExpanded,
               "Unsupported metric. Only L2Expanded, L2SqrtExpanded, InnerProduct and "
               "CosineExpanded are supported for a BBQ-quantized dataset");

  auto const graph_size   = static_cast<uint32_t>(knn_graph.extent(0));
  auto const graph_degree = static_cast<uint32_t>(knn_graph.extent(1));
  auto kernel             = select_sort_bbq_kernel(graph_degree);
  // The code inner products read both rows as uint32_t words, and a bit-sliced layout starts
  // every plane at a multiple of the plane stride, so each plane must be 4-byte aligned.
  for (const auto& [encoding, layout] :
       {std::pair{encoding_document, document_layout}, std::pair{encoding_query, query_layout}}) {
    const auto row_length = bbq_detail::get_encoded_row_length(encoding);
    const auto planes     = static_cast<uint32_t>(bbq_detail::get_code_planes(layout));
    RAFT_EXPECTS(row_length % (4u * planes) == 0,
                 "Sorting a BBQ-quantized kNN graph requires the encoded row length to be a "
                 "multiple of 4*n_planes for 32-bit aligned plane loads, got %u with n_planes = %u",
                 row_length,
                 planes);
  }
  // A packed_1b document is promoted to 4-bit width one 32-dimension word at a time, which only
  // covers the packed_4b query row exactly when the dimensionality is a multiple of 32.
  RAFT_EXPECTS(query_layout != bbq_code_layout_t::packed_4b || document_layout == query_layout ||
                 dim % 32 == 0,
               "Sorting a BBQ-quantized kNN graph with packed_1b codes against packed_4b ones "
               "requires the dataset dim to be a multiple of 32, got %u",
               dim);

  const double time_sort_start = cur_time();
  RAFT_LOG_DEBUG("# Sorting kNN Graph on GPUs\n");

  auto large_tmp_mr  = raft::resource::get_large_workspace_resource_ref(res);
  auto d_input_graph = raft::make_device_mdarray<uint32_t>(
    res, large_tmp_mr, raft::make_extents<int64_t>(graph_size, graph_degree));
  raft::copy(res, d_input_graph.view(), knn_graph);

  constexpr uint32_t block_size = 256;
  auto const warps              = block_size / raft::WarpSize;
  auto const blocks             = (graph_size + warps - 1) / warps;
  kernel<<<blocks, block_size, 0, raft::resource::get_cuda_stream(res).get()>>>(
    encoding_document,
    document_layout,
    encoding_query,
    query_layout,
    dim,
    centroid_norm_sq,
    d_input_graph.data_handle(),
    graph_size,
    graph_degree,
    metric);
  RAFT_CUDA_TRY(cudaGetLastError());
  raft::resource::sync_stream(res);
  raft::copy(res, knn_graph, raft::make_const_mdspan(d_input_graph.view()));

  const double time_sort_end = cur_time();
  RAFT_LOG_DEBUG("# Sorting kNN graph time: %.1lf sec\n", time_sort_end - time_sort_start);
}

template <typename DataT>
void sort_knn_graph_bbq_impl(raft::resources const& res,
                             cuvs::distance::DistanceType metric,
                             cuvs::neighbors::device_bbq_dataset_view<DataT, int64_t> document,
                             cuvs::neighbors::device_bbq_dataset_view<DataT, int64_t> query,
                             raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph)
{
  namespace bbq_detail          = cuvs::preprocessing::quantize::bbq::detail;
  const auto quantizer_document = document.manifest_view();
  const auto quantizer_query    = query.manifest_view();
  bbq_detail::check_same_quantizer<DataT>(res, quantizer_document, quantizer_query);
  sort_knn_graph_bbq_erased(res,
                            metric,
                            document.data_view(),
                            quantizer_document.layout,
                            query.data_view(),
                            quantizer_query.layout,
                            quantizer_document.dim(),
                            quantizer_document.centroid_norm_sq,
                            document.n_rows(),
                            query.n_rows(),
                            knn_graph);
}

}  // namespace

#define CUVS_DEFINE_CAGRA_GRAPH_SORT_BBQ(DataT)                                                 \
  void sort_knn_graph_bbq(raft::resources const& res,                                           \
                          cuvs::distance::DistanceType metric,                                  \
                          cuvs::neighbors::device_bbq_dataset_view<DataT, int64_t> document,    \
                          cuvs::neighbors::device_bbq_dataset_view<DataT, int64_t> query,       \
                          raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph) \
  {                                                                                             \
    sort_knn_graph_bbq_impl<DataT>(res, metric, document, query, knn_graph);                    \
  }

CUVS_DEFINE_CAGRA_GRAPH_SORT_BBQ(float)
CUVS_DEFINE_CAGRA_GRAPH_SORT_BBQ(half)
CUVS_DEFINE_CAGRA_GRAPH_SORT_BBQ(int8_t)
CUVS_DEFINE_CAGRA_GRAPH_SORT_BBQ(uint8_t)

#undef CUVS_DEFINE_CAGRA_GRAPH_SORT_BBQ

}  // namespace cuvs::neighbors::cagra::detail::graph
