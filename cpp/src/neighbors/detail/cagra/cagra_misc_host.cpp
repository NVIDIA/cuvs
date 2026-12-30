/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma GCC visibility push(default)
#include <cuda_fp16.h>
#pragma GCC visibility pop

#include "../nn_descent_bbq_host.hpp"
#include "cagra_helpers.hpp"
#include "cagra_merge_scaffold.cuh"
#include "cagra_merge_scaffold_shared_kernels.hpp"
#include "graph_shared.cuh"
#include "graph_shared_bbq_kernels.hpp"
#include "graph_shared_sort_kernels.hpp"
#include <algorithm>
#include <cstdint>
#include <cuda/std/array>
#include <cuvs/core/cuda_fp16.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/ivf_pq.hpp>
#include <cuvs/neighbors/nn_descent.hpp>
#include <cuvs/selection/select_k.hpp>
#include <limits>
#include <optional>
#include <raft/core/copy.cuh>
#include <raft/core/copy.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/error.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/linalg/gemm.cuh>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>
#include <sys/time.h>
#include <utility>

namespace cuvs::neighbors::cagra {

graph_build_params_t index_params::graph_build_heuristic(raft::matrix_extent<int64_t> dataset,
                                                         size_t intermediate_graph_degree,
                                                         cuvs::distance::DistanceType metric,
                                                         size_t build_quality)
{
  if (dataset.extent(0) < int64_t(1e6)) {
    // Use NN descent for smaller datasets
    auto nn_descent_params =
      graph_build_params::nn_descent_params(intermediate_graph_degree, metric);
    nn_descent_params.max_iterations = 5 + build_quality;
    return nn_descent_params;
  } else {
    // Otherwise, use IVF-PQ
    auto ivf_pq_params = cuvs::neighbors::graph_build_params::ivf_pq_params(dataset, metric);
    ivf_pq_params.search_params.n_probes =
      std::round(2 + std::sqrt(ivf_pq_params.build_params.n_lists) / 20 + build_quality);
    return ivf_pq_params;
  }
}

cagra::index_params index_params::from_dataset(raft::matrix_extent<int64_t> dataset,
                                               size_t graph_degree,
                                               cuvs::distance::DistanceType metric,
                                               size_t build_quality)
{
  cagra::index_params params;
  params.metric                    = metric;
  params.graph_degree              = graph_degree;
  params.intermediate_graph_degree = graph_degree * 3 / 2;
  params.graph_build_params =
    graph_build_heuristic(dataset, params.intermediate_graph_degree, metric, build_quality);
  return params;
}

cagra::index_params index_params::from_hnsw_params(raft::matrix_extent<int64_t> dataset,
                                                   int M,
                                                   int ef_construction,
                                                   hnsw_heuristic_type heuristic,
                                                   cuvs::distance::DistanceType metric)
{
  cagra::index_params params;
  switch (heuristic) {
    case hnsw_heuristic_type::SAME_GRAPH_FOOTPRINT:
      params.graph_degree                   = M * 2;
      params.intermediate_graph_degree      = M * 3;
      params.variable_graph_degree_fraction = 0.35;
      break;
    case hnsw_heuristic_type::SIMILAR_SEARCH_PERFORMANCE:
    default:
      params.graph_degree                   = M;
      params.intermediate_graph_degree      = M + M * ef_construction / 256;
      params.variable_graph_degree_fraction = 1.0;
      break;
  }
  params.graph_build_params =
    graph_build_heuristic(dataset, params.intermediate_graph_degree, metric, ef_construction / 16);
  return params;
}

}  // namespace cuvs::neighbors::cagra

namespace cuvs::neighbors::cagra::helpers {

void optimize(raft::resources const& handle,
              raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
              raft::host_matrix_view<uint32_t, int64_t, raft::row_major> new_graph,
              bool guarantee_connectivity)
{
  cagra::detail::graph::optimize_graph(
    handle, knn_graph, new_graph, guarantee_connectivity, true, 1.0);
}

void optimize(raft::resources const& handle,
              raft::device_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
              raft::device_matrix_view<uint32_t, int64_t, raft::row_major> new_graph,
              bool guarantee_connectivity)
{
  cagra::detail::graph::optimize_graph(
    handle, knn_graph, new_graph, guarantee_connectivity, true, 1.0);
}

}  // namespace cuvs::neighbors::cagra::helpers

namespace cuvs::neighbors::cagra::helpers {
namespace {
// Size in bytes of a single element of the given CUDA data type.
size_t cuda_data_type_size(cudaDataType_t dtype)
{
  switch (dtype) {
    case CUDA_R_32F: return 4;
    case CUDA_R_16F: return 2;
    case CUDA_R_8I:
    case CUDA_R_8U: return 1;
    default:
      RAFT_FAIL("cagra_build_mem_usage: unsupported dataset element type %d",
                static_cast<int>(dtype));
  }
}
}  // namespace

// Calculate CAGRA optimize workspace memory requirements.
// This is the working memory on top of the input/output memory usage.
std::tuple<size_t, size_t, size_t, size_t> optimize_workspace_size(size_t n_rows,
                                                                   size_t graph_degree,
                                                                   size_t intermediate_degree,
                                                                   size_t index_size,
                                                                   bool mst_optimize)
{
  RAFT_EXPECTS(graph_degree > 0, "graph_degree must be greater than 0");
  RAFT_EXPECTS(intermediate_degree >= graph_degree,
               "intermediate_degree must be greater than or equal to graph_degree");

  // MST optimization memory (host only)
  size_t mst_host       = 0;
  size_t mst_host_fixed = 0;
  if (mst_optimize) {
    mst_host = n_rows * index_size;                  // mst_graph_num_edges
    mst_host += n_rows * graph_degree * index_size;  // mst_graph allocated in optimize
    mst_host += n_rows * graph_degree * index_size;  // mst_graph allocated in mst_optimize
    mst_host +=
      n_rows * index_size * 7;  // Five vectors _edges suffix, and label, cluster_size vectors.
    mst_host_fixed += (graph_degree - 1) * (graph_degree - 1) * index_size;  // iB_candidates
    mst_host += mst_host_fixed;
  }

  // batchsize for both prune and combine stages
  size_t batch_size = std::min(kOptimizeBatchSize, n_rows);

  // Prune stage memory
  // We neglect 8 bytes (both on host and device) for stats
  size_t prune_dev_fixed = batch_size * intermediate_degree;      // detour count (uint8_t)
  prune_dev_fixed += batch_size * sizeof(uint32_t);               // d_num_detour_edges
  prune_dev_fixed += 2 * batch_size * graph_degree * index_size;  // d_output_graph(2*batch)

  size_t prune_dev = n_rows * intermediate_degree * index_size;  // d_input_graph
  prune_dev += prune_dev_fixed;

  // d_natural_degree (only allocated when variable_graph_degree_fraction < 1.0). It is held for
  // the whole duration of optimize(), so it stays live across the prune, reverse-graph and
  // combine stages alike.
  size_t natural_degree_dev = n_rows * sizeof(uint32_t);

  // Reverse graph stage memory
  size_t rev_dev = n_rows * graph_degree * index_size;  // d_rev_graph
  rev_dev += n_rows * sizeof(uint32_t);                 // d_rev_graph_count
  rev_dev += n_rows * index_size;                       // d_dest_nodes

  // Memory for merging graphs (host only optional)
  size_t combine_host_fixed = graph_degree * sizeof(uint32_t);  // histogram
  size_t combine_host       = n_rows * sizeof(uint32_t);        // n_edge_count
  combine_host += combine_host_fixed;

  // additional memory for combine stage on device (3 batches)
  size_t combine_dev_fixed = 2 * batch_size * graph_degree * index_size;  // d_output_graph(2*batch)
  if (mst_optimize) {
    combine_dev_fixed += 2 * batch_size * graph_degree * index_size;  // d_mst_graph(2*batch)
    combine_dev_fixed += 2 * batch_size * sizeof(uint32_t);  // d_mst_graph_num_edges(2*batch)
  }
  size_t combine_dev = combine_dev_fixed;
  combine_dev += n_rows * index_size;  // d_uf_parent (connectivity check)

  size_t debug_host_size = 0;
  if (raft::default_logger().should_log(rapids_logger::level_enum::debug)) {
    // cagra::detail::graph::optimize() allocates extra memory to calculate
    // graph metrics when debug logging is enabled
    debug_host_size = n_rows * graph_degree * sizeof(uint32_t)  // host_copy_output_graph
                      + n_rows * sizeof(uint32_t)               // in_edge_count
                      + graph_degree * sizeof(uint32_t);        // hist
  }

  size_t total_host       = mst_host + combine_host + debug_host_size;
  size_t total_host_fixed = mst_host_fixed + combine_host_fixed;
  size_t total_dev        = natural_degree_dev + std::max(prune_dev, rev_dev + combine_dev);
  size_t total_dev_fixed  = std::max(prune_dev_fixed, combine_dev_fixed);

  return std::make_tuple(total_host, total_dev, total_host_fixed, total_dev_fixed);
}

// All sizes are in bytes
inline std::pair<size_t, size_t> ivf_pq_build_mem_usage(
  raft::resources const& res,
  raft::matrix_extent<int64_t> dataset,
  cudaDataType_t dtype,
  cuvs::neighbors::graph_build_params::ivf_pq_params params,
  size_t graph_degree,
  size_t intermediate_graph_degree,
  bool guarantee_connectivity)
{
  size_t dtype_size   = cuda_data_type_size(dtype);
  bool input_is_float = (dtype == CUDA_R_32F);

  size_t n_rows = dataset.extent(0);
  size_t dim    = dataset.extent(1);

  size_t dataset_gpu_mem =
    cuvs::neighbors::ivf_pq::helpers::compressed_dataset_size(res, dataset, params.build_params);
  size_t graph_host_mem = n_rows * (graph_degree + intermediate_graph_degree) * sizeof(uint32_t);

  auto [host_workspace_size,
        gpu_workspace_size,
        host_workspace_size_fixed,
        gpu_workspace_size_fixed] =
    cuvs::neighbors::cagra::helpers::optimize_workspace_size(
      n_rows, graph_degree, intermediate_graph_degree, sizeof(uint32_t), guarantee_connectivity);

  size_t kmeans_trainset_ratio = std::max<size_t>(
    1,
    n_rows / std::max<size_t>(params.build_params.kmeans_trainset_fraction * n_rows,
                              params.build_params.n_lists));
  size_t kmeans_n_rows  = n_rows / kmeans_trainset_ratio;
  size_t kmeans_gpu_mem = kmeans_n_rows * dim * sizeof(float);
  if (dtype != CUDA_R_32F) {
    // kmeans trainset tmp allocation
    kmeans_gpu_mem += kmeans_n_rows * dim * dtype_size;
  }

  // For non-float input, ivf_pq::build first samples into a temporary trainset of type T
  if (!input_is_float) { kmeans_gpu_mem += kmeans_n_rows * dim * dtype_size; }

  // Trainset sampling (raft::matrix::sample_rows, raft::matrix::detail::gather)
  size_t kmeans_indices_host          = kmeans_n_rows * sizeof(int64_t);
  constexpr size_t kGatherBufferElems = 32768ul * 1024ul;  // matches raft gather buffer_size
  size_t pinned_rows =
    std::min<size_t>(kmeans_n_rows, kGatherBufferElems / std::max<size_t>(dim, 1));
  size_t kmeans_pinned_host = 2 * pinned_rows * dim * dtype_size;  // two staging double-buffers
  size_t kmeans_host_mem    = kmeans_indices_host + kmeans_pinned_host;

  // Add graph to index on GPU
  size_t create_index_gpu_mem = n_rows * graph_degree * sizeof(uint32_t);

  // Note: We omit attached dataset size since we have a fallback path when its allocation fails

  // Search phase (build_knn_graph):
  constexpr size_t kWorkspaceRatio = 5;
  size_t top_k                     = intermediate_graph_degree + 1;
  size_t gpu_top_k   = static_cast<size_t>(intermediate_graph_degree * params.refinement_rate);
  gpu_top_k          = std::min<size_t>(std::max<size_t>(gpu_top_k, top_k), n_rows);
  size_t max_queries = params.search_params.max_internal_batch_size;
  size_t search_io_dev =
    max_queries * (dtype_size * dim                                 // query batch
                   + (sizeof(float) + sizeof(int64_t)) * gpu_top_k  // distances + neighbors
                   + (sizeof(float) + sizeof(int64_t)) * top_k);    // refined distances + neighbors
  size_t search_phase_dev = dataset_gpu_mem + kWorkspaceRatio * search_io_dev;

  // Host-side I/O buffers for the search phase (mirrors build_knn_graph<IVF-PQ>).
  size_t search_io_host = max_queries * (dtype_size * dim               // queries_host
                                         + sizeof(int64_t) * gpu_top_k  // neighbors_host
                                         + (sizeof(float) + sizeof(int64_t)) * top_k);  // refined_*

  // Phases run sequentially (train/extend -> search -> optimize)
  size_t total_dev =
    std::max({kmeans_gpu_mem, search_phase_dev, gpu_workspace_size, create_index_gpu_mem});

  // The graph (and its optimize workspace) stays resident across phases
  size_t total_host =
    graph_host_mem + host_workspace_size + std::max(kmeans_host_mem, search_io_host);

  return std::make_pair(total_host, total_dev);
}

// All sizes are in bytes
inline std::pair<size_t, size_t> nn_descent_build_mem_usage(raft::resources const& res,
                                                            raft::matrix_extent<int64_t> dataset,
                                                            size_t graph_degree,
                                                            size_t intermediate_graph_degree,
                                                            bool guarantee_connectivity)
{
  auto [nnd_host, nnd_dev] = cuvs::neighbors::nn_descent::build_mem_usage(
    res, dataset, intermediate_graph_degree, sizeof(uint32_t));

  auto [host_workspace_size, gpu_workspace_size, host_ws_fixed, gpu_ws_fixed] =
    cuvs::neighbors::cagra::helpers::optimize_workspace_size(dataset.extent(0),
                                                             graph_degree,
                                                             intermediate_graph_degree,
                                                             sizeof(uint32_t),
                                                             guarantee_connectivity);

  size_t graph_host_mem =
    dataset.extent(0) * (graph_degree + intermediate_graph_degree) * sizeof(uint32_t);

  size_t total_host = nnd_host + graph_host_mem + host_workspace_size;
  size_t total_dev  = std::max(nnd_dev, gpu_workspace_size);
  return std::make_pair(total_host, total_dev);
}

std::pair<size_t, size_t> cagra_build_mem_usage(raft::resources const& res,
                                                raft::matrix_extent<int64_t> dataset,
                                                cudaDataType_t dtype,
                                                cuvs::neighbors::cagra::index_params cparams)
{
  using namespace cuvs::neighbors;

  size_t total_host = 0;
  size_t total_dev  = 0;

  if (std::holds_alternative<graph_build_params::ivf_pq_params>(cparams.graph_build_params)) {
    RAFT_LOG_INFO("Considering CAGRA in memory build with IVF-PQ");
    graph_build_params::ivf_pq_params pq_params =
      std::get<graph_build_params::ivf_pq_params>(cparams.graph_build_params);
    std::tie(total_host, total_dev) = ivf_pq_build_mem_usage(res,
                                                             dataset,
                                                             dtype,
                                                             pq_params,
                                                             cparams.graph_degree,
                                                             cparams.intermediate_graph_degree,
                                                             cparams.guarantee_connectivity);
  } else if (std::holds_alternative<graph_build_params::nn_descent_params>(
               cparams.graph_build_params)) {
    RAFT_LOG_INFO("Considering CAGRA in memory build with NN-descent");
    std::tie(total_host, total_dev) = nn_descent_build_mem_usage(res,
                                                                 dataset,
                                                                 cparams.graph_degree,
                                                                 cparams.intermediate_graph_degree,
                                                                 cparams.guarantee_connectivity);
  } else {
    // iterative build
    // TODO(tfeher): proper estimate
    total_host = dataset.extent(0) * dataset.extent(1) * cuda_data_type_size(dtype) +
                 dataset.extent(0) * (cparams.graph_degree + cparams.intermediate_graph_degree) *
                   sizeof(uint32_t);
    total_dev = total_host;
  }

  size_t extra_gpu_workspace_size = raft::resource::get_workspace_total_bytes(res);
  return std::make_pair(total_host + static_cast<size_t>(1e9),
                        total_dev + extra_gpu_workspace_size);
}

}  // namespace cuvs::neighbors::cagra::helpers

namespace cuvs::neighbors::cagra::detail::graph {

#define CUVS_DEFINE_CAGRA_GRAPH_SORT(DataT)                                                        \
  void launch_sort_knn_graph(raft::resources const& res,                                           \
                             cuvs::distance::DistanceType metric,                                  \
                             DataT const* dataset,                                                 \
                             uint32_t dataset_size,                                                \
                             uint32_t dataset_dim,                                                 \
                             uint32_t dataset_stride,                                              \
                             uint32_t* knn_graph,                                                  \
                             uint32_t graph_degree)                                                \
  {                                                                                                \
    RAFT_EXPECTS(                                                                                  \
      graph_degree <= kMaxSortDegree,                                                              \
      "The degree of input knn graph is too large (%u). It must be equal to or smaller than %lu.", \
      graph_degree,                                                                                \
      kMaxSortDegree);                                                                             \
    launch_sort_knn_graph_impl(raft::resource::get_cuda_stream(res).get(),                         \
                               metric,                                                             \
                               dataset,                                                            \
                               dataset_size,                                                       \
                               dataset_dim,                                                        \
                               dataset_stride,                                                     \
                               knn_graph,                                                          \
                               graph_degree);                                                      \
    RAFT_CUDA_TRY(cudaGetLastError());                                                             \
  }

CUVS_DEFINE_CAGRA_GRAPH_SORT(float)
CUVS_DEFINE_CAGRA_GRAPH_SORT(half)
CUVS_DEFINE_CAGRA_GRAPH_SORT(int8_t)
CUVS_DEFINE_CAGRA_GRAPH_SORT(uint8_t)

#undef CUVS_DEFINE_CAGRA_GRAPH_SORT

}  // namespace cuvs::neighbors::cagra::detail::graph

namespace cuvs::neighbors::cagra::detail::graph {
namespace {

inline double cur_time(void)
{
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return ((double)tv.tv_sec + (double)tv.tv_usec * 1e-6);
}

using bbq_encoding_view_t = cuvs::preprocessing::quantize::bbq::detail::bbq_encoding_view_t;
using bbq_code_layout_t   = cuvs::preprocessing::quantize::bbq::bbq_code_layout;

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
  RAFT_EXPECTS(
    graph_degree <= kMaxSortDegree,
    "The degree of input knn graph is too large (%u). It must be equal to or smaller than %lu.",
    graph_degree,
    kMaxSortDegree);
  // The code inner products read both rows as uint32_t words, and a bit-sliced layout starts
  // every plane at a multiple of the plane stride, so each plane must be 4-byte aligned.
  for (const auto& [encoding, layout] :
       {std::pair{encoding_document, document_layout}, std::pair{encoding_query, query_layout}}) {
    const uint32_t row_length = encoding.codes.extent(1);
    const auto planes = static_cast<uint32_t>(bbq_raw::get_code_planes(bbq_raw::to_layout(layout)));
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

  [[maybe_unused]] const double time_sort_start = cur_time();
  RAFT_LOG_DEBUG("# Sorting kNN Graph on GPUs\n");

  auto large_tmp_mr  = raft::resource::get_large_workspace_resource_ref(res);
  auto d_input_graph = raft::make_device_mdarray<uint32_t>(
    res, large_tmp_mr, raft::make_extents<int64_t>(graph_size, graph_degree));
  raft::copy(res, d_input_graph.view(), knn_graph);

  launch_sort_bbq(raft::resource::get_cuda_stream(res).get(),
                  bbq_raw::to_encoding(encoding_document),
                  bbq_raw::to_layout(document_layout),
                  bbq_raw::to_encoding(encoding_query),
                  bbq_raw::to_layout(query_layout),
                  dim,
                  centroid_norm_sq.data_handle(),
                  d_input_graph.data_handle(),
                  graph_size,
                  graph_degree,
                  metric);
  RAFT_CUDA_TRY(cudaGetLastError());
  raft::resource::sync_stream(res);
  raft::copy(res, knn_graph, raft::make_const_mdspan(d_input_graph.view()));

  [[maybe_unused]] const double time_sort_end = cur_time();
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

namespace cuvs::neighbors::cagra::detail::merge_scaffold {
namespace {

// All dataset types are gathered to float; TF32 only reduces precision for native float inputs.
inline constexpr cublasComputeType_t GEMM_COMPUTE_TYPE = CUBLAS_COMPUTE_32F_FAST_TF32;

}  // namespace

void select_nearest_leaders(raft::resources const& res,
                            float const* distances,
                            int64_t rows,
                            int leaders,
                            int fanout,
                            float* selected_distances,
                            int* selected_leaders)
{
  cuvs::selection::select_k(
    res,
    raft::make_device_matrix_view<const float, int64_t>(distances, rows, leaders),
    std::nullopt,
    raft::make_device_matrix_view<float, int64_t>(selected_distances, rows, fanout),
    raft::make_device_matrix_view<int, int64_t>(selected_leaders, rows, fanout),
    true,
    true);
}

void batched_row_dot_products(raft::resources const& res,
                              float* a,
                              int a_rows,
                              long long a_stride,
                              float* b,
                              int b_rows,
                              long long b_stride,
                              float* out,
                              long long out_stride,
                              int row_width,
                              int batch_count)
{
  using index_type = int64_t;
  auto a_extents   = raft::extent_3d<index_type>{batch_count, a_rows, row_width};
  auto b_extents   = raft::extent_3d<index_type>{batch_count, row_width, b_rows};
  auto out_extents = raft::extent_3d<index_type>{batch_count, a_rows, b_rows};

  // A is row-major. B's row-major [b_rows, row_width] storage is a column-major
  // [row_width, b_rows] matrix, and the output preserves its existing column-major layout.
  auto a_layout =
    raft::make_strided_layout(a_extents, cuda::std::array<index_type, 3>{a_stride, row_width, 1});
  auto b_layout =
    raft::make_strided_layout(b_extents, cuda::std::array<index_type, 3>{b_stride, 1, row_width});
  auto out_layout =
    raft::make_strided_layout(out_extents, cuda::std::array<index_type, 3>{out_stride, 1, a_rows});

  auto a_view = raft::device_mdspan<float, decltype(a_extents), raft::layout_stride>{a, a_layout};
  auto b_view = raft::device_mdspan<float, decltype(b_extents), raft::layout_stride>{b, b_layout};
  auto out_view =
    raft::device_mdspan<float, decltype(out_extents), raft::layout_stride>{out, out_layout};

  std::optional<raft::host_scalar_view<float>> alpha;
  std::optional<raft::host_scalar_view<float>> beta;
  raft::linalg::gemm_batched(res, a_view, b_view, out_view, alpha, beta, GEMM_COMPUTE_TYPE);
}

void launch_initialize_root_memberships(raft::resources const& res,
                                        partition_membership* memberships,
                                        int64_t rows)
{
  launch_initialize_root_memberships(raft::resource::get_cuda_stream(res).get(), memberships, rows);
  RAFT_CUDA_TRY(cudaGetLastError());
}

void launch_carry_completed_parents(raft::resources const& res,
                                    partition_membership const* input,
                                    carry_span const* spans,
                                    int span_count,
                                    partition_membership* output,
                                    uint32_t* output_keys)
{
  launch_carry_completed_parents(
    raft::resource::get_cuda_stream(res).get(), input, spans, span_count, output, output_keys);
  RAFT_CUDA_TRY(cudaGetLastError());
}

void launch_materialize_tile_distances(raft::resources const& res,
                                       float* dots,
                                       int batch_size,
                                       int tile_rows,
                                       int padded_leaders,
                                       float const* norms,
                                       uint32_t const* leader_ids,
                                       partition_membership const* input_memberships,
                                       assignment_tile const* tiles)
{
  launch_materialize_tile_distances(raft::resource::get_cuda_stream(res).get(),
                                    dots,
                                    batch_size,
                                    tile_rows,
                                    padded_leaders,
                                    norms,
                                    leader_ids,
                                    input_memberships,
                                    tiles);
  RAFT_CUDA_TRY(cudaGetLastError());
}

void launch_emit_tile_assignments(raft::resources const& res,
                                  int const* selected_leaders,
                                  int batch_size,
                                  int tile_rows,
                                  int fanout,
                                  int occurrence_stride,
                                  partition_membership const* input_memberships,
                                  assignment_tile const* tiles,
                                  uint32_t* output_keys,
                                  partition_membership* output_memberships)
{
  launch_emit_tile_assignments(raft::resource::get_cuda_stream(res).get(),
                               selected_leaders,
                               batch_size,
                               tile_rows,
                               fanout,
                               occurrence_stride,
                               input_memberships,
                               tiles,
                               output_keys,
                               output_memberships);
  RAFT_CUDA_TRY(cudaGetLastError());
}

void launch_initialize_self_scaffold(raft::resources const& res,
                                     uint32_t* graph,
                                     int64_t rows,
                                     int64_t graph_degree,
                                     int64_t scaffold_offset,
                                     int64_t scaffold_degree)
{
  launch_initialize_self_scaffold(raft::resource::get_cuda_stream(res).get(),
                                  graph,
                                  rows,
                                  graph_degree,
                                  scaffold_offset,
                                  scaffold_degree);
  RAFT_CUDA_TRY(cudaGetLastError());
}

void launch_leaf_gram_knn(raft::resources const& res,
                          float const* gram,
                          partition_membership const* memberships,
                          uint32_t const* origins,
                          uint32_t const* leaf_starts,
                          uint32_t const* leaf_counts,
                          uint32_t const* leaf_strides,
                          int64_t leaf_offset,
                          int64_t leaf_count,
                          int leaf_size,
                          int leaf_degree,
                          int64_t graph_degree,
                          int64_t scaffold_offset,
                          uint32_t* graph)
{
  launch_leaf_gram_knn(raft::resource::get_cuda_stream(res).get(),
                       gram,
                       memberships,
                       origins,
                       leaf_starts,
                       leaf_counts,
                       leaf_strides,
                       leaf_offset,
                       leaf_count,
                       leaf_size,
                       leaf_degree,
                       graph_degree,
                       scaffold_offset,
                       graph);
  RAFT_CUDA_TRY(cudaGetLastError());
}

void launch_initialize_origins(
  raft::resources const& res, uint32_t* origins, int64_t start, int64_t rows, uint32_t origin)
{
  launch_initialize_origins(
    raft::resource::get_cuda_stream(res).get(), origins, start, rows, origin);
  RAFT_CUDA_TRY(cudaGetLastError());
}

void launch_copy_partition_graph(raft::resources const& res,
                                 uint32_t const* source,
                                 int64_t source_rows,
                                 int64_t source_degree,
                                 uint32_t* destination,
                                 int64_t destination_degree,
                                 int64_t base_degree,
                                 uint32_t offset)
{
  launch_copy_partition_graph(raft::resource::get_cuda_stream(res).get(),
                              source,
                              source_rows,
                              source_degree,
                              destination,
                              destination_degree,
                              base_degree,
                              offset);
  RAFT_CUDA_TRY(cudaGetLastError());
}

void launch_deduplicate_graph_prefix(raft::resources const& res,
                                     uint32_t const* input,
                                     int64_t rows,
                                     int64_t input_degree,
                                     uint32_t* output,
                                     int64_t output_degree)
{
  launch_deduplicate_graph_prefix(
    raft::resource::get_cuda_stream(res).get(), input, rows, input_degree, output, output_degree);
  RAFT_CUDA_TRY(cudaGetLastError());
}

template <typename T>
void launch_manyway_gather_tile_points(raft::resources const& res,
                                       T const* dataset,
                                       int64_t dim,
                                       int64_t row_stride,
                                       partition_membership const* memberships,
                                       assignment_tile const* tiles,
                                       int batch_size,
                                       int tile_rows,
                                       float* output)
{
  launch_manyway_gather_tile_points(raft::resource::get_cuda_stream(res).get(),
                                    dataset,
                                    dim,
                                    row_stride,
                                    memberships,
                                    tiles,
                                    batch_size,
                                    tile_rows,
                                    output);
  RAFT_CUDA_TRY(cudaGetLastError());
}

template <typename T>
void launch_manyway_gather_tile_leaders(raft::resources const& res,
                                        T const* dataset,
                                        int64_t dim,
                                        int64_t row_stride,
                                        partition_membership const* memberships,
                                        assignment_tile const* tiles,
                                        int batch_size,
                                        int padded_leaders,
                                        float* output,
                                        uint32_t* leader_ids)
{
  launch_manyway_gather_tile_leaders(raft::resource::get_cuda_stream(res).get(),
                                     dataset,
                                     dim,
                                     row_stride,
                                     memberships,
                                     tiles,
                                     batch_size,
                                     padded_leaders,
                                     output,
                                     leader_ids);
  RAFT_CUDA_TRY(cudaGetLastError());
}

template <typename T>
void launch_manyway_gather_leaf_vectors(raft::resources const& res,
                                        T const* dataset,
                                        int64_t input_dim,
                                        int64_t row_stride,
                                        int64_t output_dim,
                                        int leaf_size,
                                        partition_membership const* memberships,
                                        uint32_t const* leaf_starts,
                                        uint32_t const* leaf_counts,
                                        uint32_t const* leaf_strides,
                                        int64_t leaf_offset,
                                        int64_t leaf_count,
                                        float* leaf_vectors)
{
  launch_manyway_gather_leaf_vectors(raft::resource::get_cuda_stream(res).get(),
                                     dataset,
                                     input_dim,
                                     row_stride,
                                     output_dim,
                                     leaf_size,
                                     memberships,
                                     leaf_starts,
                                     leaf_counts,
                                     leaf_strides,
                                     leaf_offset,
                                     leaf_count,
                                     leaf_vectors);
  RAFT_CUDA_TRY(cudaGetLastError());
}

template <typename T>
void launch_manyway_l2_norms(raft::resources const& res,
                             T const* dataset,
                             int64_t rows,
                             int64_t dim,
                             int64_t row_stride,
                             float* norms)
{
  launch_manyway_l2_norms(
    raft::resource::get_cuda_stream(res).get(), dataset, rows, dim, row_stride, norms);
  RAFT_CUDA_TRY(cudaGetLastError());
}

auto sort_memberships_and_collect_ranges(raft::resources const& res,
                                         uint32_t* keys,
                                         partition_membership* memberships,
                                         int64_t count,
                                         uint32_t key_count)
  -> raft::host_vector<partition_range, int64_t>
{
  auto stream   = raft::resource::get_cuda_stream(res);
  auto large_mr = raft::resource::get_large_workspace_resource_ref(res);
  size_t bytes  = 0;
  {
    rmm::device_uvector<uint32_t> keys_tmp(count, stream, large_mr);
    rmm::device_uvector<partition_membership> memberships_tmp(count, stream, large_mr);
    auto sort = [&](void* storage) {
      RAFT_CUDA_TRY(sort_memberships(storage,
                                     bytes,
                                     keys,
                                     keys_tmp.data(),
                                     memberships,
                                     memberships_tmp.data(),
                                     count,
                                     stream.get()));
    };
    sort(nullptr);
    rmm::device_buffer workspace(bytes, stream, large_mr);
    sort(workspace.data());
  }

  auto output_capacity    = std::min<int64_t>(count, key_count);
  auto device_unique_keys = raft::make_device_mdarray<uint32_t, int64_t>(
    res, large_mr, raft::make_extents<int64_t>(output_capacity));
  auto device_counts = raft::make_device_mdarray<uint32_t, int64_t>(
    res, large_mr, raft::make_extents<int64_t>(output_capacity));
  rmm::device_scalar<int64_t> groups_found(stream, large_mr);
  auto count_runs = [&](void* storage) {
    RAFT_CUDA_TRY(count_memberships(storage,
                                    bytes,
                                    keys,
                                    count,
                                    device_unique_keys.data_handle(),
                                    device_counts.data_handle(),
                                    groups_found.data(),
                                    stream.get()));
  };
  count_runs(nullptr);
  rmm::device_buffer workspace(bytes, stream, large_mr);
  count_runs(workspace.data());
  auto group_count = groups_found.value(stream);

  auto unique_keys = raft::make_host_vector<uint32_t, int64_t>(res, group_count);
  auto counts      = raft::make_host_vector<uint32_t, int64_t>(res, group_count);
  raft::copy(unique_keys.data_handle(), device_unique_keys.data_handle(), group_count, stream);
  raft::copy(counts.data_handle(), device_counts.data_handle(), group_count, stream);
  raft::resource::sync_stream(res);

  auto groups    = raft::make_host_vector<partition_range, int64_t>(res, group_count);
  int64_t cursor = 0;
  for (int64_t index = 0; index < group_count; ++index) {
    RAFT_EXPECTS(unique_keys(index) < key_count, "Many-way group key is out of range");
    groups(index) = {unique_keys(index), cursor, cursor + counts(index)};
    cursor += counts(index);
  }
  RAFT_EXPECTS(cursor == count, "Many-way partition membership histogram lost entries");
  return groups;
}

#define CUVS_INST_MANYWAY_DATA(T)                                                              \
  template CUVS_EXPORT void launch_manyway_gather_tile_points<T>(raft::resources const&,       \
                                                                 T const*,                     \
                                                                 int64_t,                      \
                                                                 int64_t,                      \
                                                                 partition_membership const*,  \
                                                                 assignment_tile const*,       \
                                                                 int,                          \
                                                                 int,                          \
                                                                 float*);                      \
  template CUVS_EXPORT void launch_manyway_gather_tile_leaders<T>(raft::resources const&,      \
                                                                  T const*,                    \
                                                                  int64_t,                     \
                                                                  int64_t,                     \
                                                                  partition_membership const*, \
                                                                  assignment_tile const*,      \
                                                                  int,                         \
                                                                  int,                         \
                                                                  float*,                      \
                                                                  uint32_t*);                  \
  template CUVS_EXPORT void launch_manyway_gather_leaf_vectors<T>(raft::resources const&,      \
                                                                  T const*,                    \
                                                                  int64_t,                     \
                                                                  int64_t,                     \
                                                                  int64_t,                     \
                                                                  int,                         \
                                                                  partition_membership const*, \
                                                                  uint32_t const*,             \
                                                                  uint32_t const*,             \
                                                                  uint32_t const*,             \
                                                                  int64_t,                     \
                                                                  int64_t,                     \
                                                                  float*);                     \
  template CUVS_EXPORT void launch_manyway_l2_norms<T>(                                        \
    raft::resources const&, T const*, int64_t, int64_t, int64_t, float*);

CUVS_INST_MANYWAY_DATA(float);
CUVS_INST_MANYWAY_DATA(half);
CUVS_INST_MANYWAY_DATA(int8_t);
CUVS_INST_MANYWAY_DATA(uint8_t);

#undef CUVS_INST_MANYWAY_DATA

}  // namespace cuvs::neighbors::cagra::detail::merge_scaffold

#include <cuvs/core/cuda_fp16.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <neighbors/detail/cagra/add_nodes.cuh>

namespace cuvs::neighbors::cagra {

#define CUVS_INST_CAGRA_EXTEND(T, IdxT)                                                            \
  extern template void                                                                             \
  index<T, IdxT, cuvs::neighbors::device_padded_dataset_view<T, int64_t>>::compute_dataset_norms_( \
    raft::resources const&);                                                                       \
                                                                                                   \
  void extend(raft::resources const& handle,                                                       \
              const cuvs::neighbors::cagra::extend_params& params,                                 \
              cuvs::neighbors::device_padded_dataset_view<T, int64_t> extended_dataset,            \
              int64_t new_start_row,                                                               \
              cuvs::neighbors::cagra::                                                             \
                index<T, IdxT, cuvs::neighbors::device_padded_dataset_view<T, int64_t>>& index)    \
  {                                                                                                \
    extend_core<T, IdxT, cuvs::neighbors::device_padded_dataset_view<T, int64_t>>(                 \
      handle, index, params, extended_dataset, new_start_row);                                     \
  }

CUVS_INST_CAGRA_EXTEND(float, uint32_t);
CUVS_INST_CAGRA_EXTEND(half, uint32_t);
CUVS_INST_CAGRA_EXTEND(int8_t, uint32_t);
CUVS_INST_CAGRA_EXTEND(uint8_t, uint32_t);

#undef CUVS_INST_CAGRA_EXTEND

}  // namespace cuvs::neighbors::cagra

#include <cuvs/core/cuda_fp16.hpp>
#include <cuvs/neighbors/nn_descent.hpp>
#include <neighbors/detail/nn_descent_gnnd.hpp>
#include <neighbors/nn_descent.cuh>

namespace cuvs::neighbors::nn_descent {

#define CUVS_INST_NN_DESCENT(DataT, IdxT)                                                     \
  auto build(raft::resources const& handle,                                                   \
             const cuvs::neighbors::nn_descent::index_params& params,                         \
             raft::device_matrix_view<const DataT, int64_t, raft::row_major> dataset,         \
             std::optional<raft::host_matrix_view<uint32_t, int64_t, raft::row_major>> graph) \
    -> cuvs::neighbors::nn_descent::index<IdxT>                                               \
  {                                                                                           \
    if (!graph.has_value()) {                                                                 \
      return cuvs::neighbors::nn_descent::build<DataT, IdxT>(handle, params, dataset);        \
    } else {                                                                                  \
      std::optional<raft::device_matrix_view<float, int64_t, raft::row_major>> distances =    \
        std::nullopt;                                                                         \
      cuvs::neighbors::nn_descent::index<IdxT> idx{                                           \
        handle, graph.value(), distances, params.metric};                                     \
      cuvs::neighbors::nn_descent::build<DataT, IdxT>(handle, params, dataset, idx);          \
      return idx;                                                                             \
    }                                                                                         \
  }                                                                                           \
                                                                                              \
  auto build(raft::resources const& handle,                                                   \
             const cuvs::neighbors::nn_descent::index_params& params,                         \
             raft::host_matrix_view<const DataT, int64_t, raft::row_major> dataset,           \
             std::optional<raft::host_matrix_view<uint32_t, int64_t, raft::row_major>> graph) \
    -> cuvs::neighbors::nn_descent::index<IdxT>                                               \
  {                                                                                           \
    if (!graph.has_value()) {                                                                 \
      return cuvs::neighbors::nn_descent::build<DataT, IdxT>(handle, params, dataset);        \
    } else {                                                                                  \
      std::optional<raft::device_matrix_view<float, int64_t, raft::row_major>> distances =    \
        std::nullopt;                                                                         \
      cuvs::neighbors::nn_descent::index<IdxT> idx{                                           \
        handle, graph.value(), distances, params.metric};                                     \
      cuvs::neighbors::nn_descent::build<DataT, IdxT>(handle, params, dataset, idx);          \
      return idx;                                                                             \
    }                                                                                         \
  }                                                                                           \
                                                                                              \
  auto build(                                                                                 \
    raft::resources const& handle,                                                            \
    const cuvs::neighbors::nn_descent::index_params& params,                                  \
    cuvs::neighbors::device_bbq_dataset_view<DataT, int64_t> dataset,                         \
    std::optional<cuvs::neighbors::device_bbq_dataset_view<DataT, int64_t>> dataset_query,    \
    std::optional<raft::host_matrix_view<uint32_t, int64_t, raft::row_major>> graph)          \
    -> cuvs::neighbors::nn_descent::index<IdxT>                                               \
  {                                                                                           \
    if (!graph.has_value()) {                                                                 \
      return cuvs::neighbors::nn_descent::build<DataT, IdxT>(                                 \
        handle, params, dataset, dataset_query);                                              \
    } else {                                                                                  \
      std::optional<raft::device_matrix_view<float, int64_t, raft::row_major>> distances =    \
        std::nullopt;                                                                         \
      cuvs::neighbors::nn_descent::index<IdxT> idx{                                           \
        handle, graph.value(), distances, params.metric};                                     \
      cuvs::neighbors::nn_descent::build<DataT, IdxT>(                                        \
        handle, params, dataset, dataset_query, idx);                                         \
      return idx;                                                                             \
    }                                                                                         \
  }

CUVS_INST_NN_DESCENT(float, uint32_t);
CUVS_INST_NN_DESCENT(half, uint32_t);
CUVS_INST_NN_DESCENT(int8_t, uint32_t);
CUVS_INST_NN_DESCENT(uint8_t, uint32_t);

#undef CUVS_INST_NN_DESCENT

}  // namespace cuvs::neighbors::nn_descent

#include <neighbors/detail/cagra/compute_distance_inst.inl>
