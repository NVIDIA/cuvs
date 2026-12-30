/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../detail/ann_utils.cuh"
#include "greedy_search.cuh"
#include "macros.cuh"
#include "priority_queue.cuh"
#include "vamana_structs.cuh"
#include <cuvs/neighbors/vamana.hpp>

#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/host_device_accessor.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/linalg/gemm.cuh>
#include <raft/util/integer_utils.hpp>

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include <cuvs/distance/distance.hpp>
#include <cuvs/preprocessing/quantize/pq.hpp>

#include <chrono>
#include <cstdio>
#include <vector>

namespace cuvs::neighbors::vamana::detail {

/* @defgroup vamana_build_detail vamana build
 * @{
 */

static const int blockD        = 32;
static const int blockD_greedy = 128;  // 4 warps per block, each warp processes one query
static const int maxBlocks     = 10000;

// generate random permutation of inserts - TODO do this on GPU / faster
template <typename IdxT>
void create_insert_permutation(std::vector<IdxT>& insert_order, uint32_t N)
{
  insert_order.resize(N);
  for (uint32_t i = 0; i < N; i++) {
    insert_order[i] = (IdxT)i;
  }
  for (uint32_t i = 0; i < N; i++) {
    uint32_t temp;
    uint32_t rand_idx      = rand() % N;
    temp                   = insert_order[i];
    insert_order[i]        = insert_order[rand_idx];
    insert_order[rand_idx] = temp;
  }
}

template <typename IdxT>
__global__ void print_mtx(raft::device_vector_view<IdxT, int64_t> vec)
{
  printf("extents:%ld\n", vec.extent(0));
  for (int i = 0; i < vec.extent(0); i++) {
    printf("%d, ", vec(i));
  }
  printf("\n");
}

template <typename IdxT, typename accT>
__global__ void print_queryIds(void* query_list_ptr)
{
  QueryCandidates<IdxT, accT>* query_list =
    static_cast<QueryCandidates<IdxT, accT>*>(query_list_ptr);

  for (int i = 0; i < 50; i++) {
    printf("queryId:%d\n", query_list[i].queryId);
  }
}

#define KERNEL_TIMING (RAFT_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_DEBUG)

template <typename IdxT>
struct ReverseEdgesResult {
  int total_edges;
  IdxT unique_dests;
  raft::device_vector<int, int> unique_indices;
};

template <typename IdxT>
CUVS_EXPORT void init_graph_upper_bound(raft::resources const& res,
                                        raft::device_matrix_view<IdxT, int64_t> d_graph);

template <typename accT, typename IdxT>
CUVS_EXPORT int get_sort_smem_size(int degree, int visited_size);

template <typename IdxT, typename accT>
CUVS_EXPORT void launch_init_query_candidate_list(QueryCandidates<IdxT, accT>* query_list,
                                                  IdxT* visited_ids,
                                                  accT* visited_dists,
                                                  int num_queries,
                                                  int max_size,
                                                  int extra_queries_in_list,
                                                  cudaStream_t stream);

template <typename IdxT, typename accT>
CUVS_EXPORT void launch_set_query_ids(
  void* query_list_ptr, IdxT* d_query_ids, int num_blocks, int step_size, cudaStream_t stream);

template <typename accT, typename IdxT>
CUVS_EXPORT void launch_sort_pairs(void* query_list_ptr,
                                   int num_blocks,
                                   int sort_smem_size,
                                   int num_queries,
                                   int topk,
                                   cudaStream_t stream);

template <typename accT, typename IdxT>
CUVS_EXPORT void launch_write_graph_edges(raft::device_matrix_view<IdxT, int64_t> d_graph,
                                          void* query_list_ptr,
                                          int num_blocks,
                                          int degree,
                                          int num_queries,
                                          cudaStream_t stream);

template <typename accT, typename IdxT>
CUVS_EXPORT std::pair<size_t, size_t> get_reverse_edge_temp_storage_bytes(
  DistPair<IdxT, accT>* edge_dist_pair,
  IdxT* edge_dest,
  IdxT* edge_src,
  int* edge_counts,
  int* edge_offsets,
  int64_t max_total_edges,
  int max_batchsize,
  cudaStream_t stream);

template <typename accT, typename IdxT>
CUVS_EXPORT ReverseEdgesResult<IdxT> prepare_reverse_edges(raft::resources const& res,
                                                           QueryCandidates<IdxT, accT>* query_list,
                                                           int step_size,
                                                           int degree,
                                                           int num_blocks,
                                                           int* edge_counts,
                                                           int* edge_offsets,
                                                           uint8_t* scan_temp_storage,
                                                           size_t scan_temp_bytes,
                                                           IdxT* edge_src,
                                                           DistPair<IdxT, accT>* edge_dist_pair,
                                                           IdxT* edge_dest,
                                                           IdxT* edge_dest_vec,
                                                           uint8_t* temp_sort_storage,
                                                           size_t temp_storage_bytes);

template <typename accT, typename IdxT>
CUVS_EXPORT void launch_populate_reverse_list(QueryCandidates<IdxT, accT>* reverse_list,
                                              IdxT* edge_src,
                                              IdxT* edge_dest,
                                              int* unique_indices,
                                              int unique_dests,
                                              int total_edges,
                                              int N,
                                              int rev_start,
                                              int reverse_batch,
                                              int num_blocks,
                                              cudaStream_t stream);

CUVS_EXPORT void transpose_pq_encoding_table(
  raft::resources const& res,
  raft::device_vector_view<float, uint32_t> pq_encoding_table_device_vec_view,
  raft::device_matrix_view<float, uint32_t> pq_codebook_view,
  int pq_dim,
  int pq_codebook_size,
  int dim_per_subspace);

template <typename T, typename accT, typename IdxT>
cudaError_t launch_greedy_search_raw(int grid_dim,
                                     int block_dim,
                                     size_t smem_bytes,
                                     IdxT* graph_ptr,
                                     int degree,
                                     const T* dataset_ptr,
                                     int dim,
                                     void* query_list_ptr,
                                     int num_queries,
                                     int medoid_id,
                                     int topk,
                                     bool is_l2_sqrt,
                                     int max_queue_size,
                                     Node<accT>* topk_pq_mem,
                                     cudaStream_t stream);

template <typename T, typename accT, typename IdxT>
cudaError_t launch_greedy_search_block_raw(int grid_dim,
                                           int block_dim,
                                           size_t smem_bytes,
                                           IdxT* graph_ptr,
                                           int degree,
                                           const T* dataset_ptr,
                                           int n_rows,
                                           int dim,
                                           void* query_list_ptr,
                                           int num_queries,
                                           int medoid_id,
                                           int topk,
                                           bool is_l2_sqrt,
                                           int max_queue_size,
                                           Node<accT>* topk_pq_mem,
                                           cudaStream_t stream);

template <typename T, typename accT, typename IdxT>
cudaError_t launch_robust_prune_raw(int grid_dim,
                                    int block_dim,
                                    size_t smem_bytes,
                                    IdxT* graph_ptr,
                                    int degree,
                                    const T* dataset_ptr,
                                    int n,
                                    int dim,
                                    void* query_list_ptr,
                                    int num_queries,
                                    int visited_size,
                                    bool is_l2_sqrt,
                                    float alpha,
                                    typename greedy_search_query_coord<T>::type* s_coords_mem,
                                    cudaStream_t stream);

template <typename T, typename accT, typename IdxT>
cudaError_t launch_recompute_reverse_dists_raw(int grid_dim,
                                               int block_dim,
                                               QueryCandidates<IdxT, accT>* reverse_list,
                                               const T* dataset_ptr,
                                               int dim,
                                               int unique_dests,
                                               bool is_l2_sqrt,
                                               cudaStream_t stream);

template <typename T>
cudaError_t launch_cast_to_float_raw(const T* in, float* out, size_t n, cudaStream_t stream);

/********************************************************************************************
 * Main Vamana building function - insert vectors into empty graph in batches
 * Pre - dataset contains the vector data, host matrix allocated to store the graph
 * Post - graph matrix contains the graph edges of the final Vamana graph
 *******************************************************************************************/
template <typename T, typename accT, typename IdxT = uint32_t>
void batched_insert_vamana(raft::resources const& res,
                           const index_params& params,
                           raft::device_matrix_view<const T, int64_t, raft::row_major> dataset,
                           raft::host_matrix_view<IdxT, int64_t> graph,
                           IdxT* medoid_id,
                           cuvs::distance::DistanceType metric)
{
  auto stream     = raft::resource::get_cuda_stream(res);
  cudaStream_t cs = stream.get();
  int N           = dataset.extent(0);
  int dim         = dataset.extent(1);
  int degree      = graph.extent(1);

  // Algorithm params
  int max_batchsize = (int)(params.max_fraction * (float)N);

  if (max_batchsize > (int)dataset.extent(0)) {
    RAFT_LOG_WARN(
      "Max fraction is the fraction of the total dataset, so it cannot be larger 1.0, reducing it "
      "to 1.0");
    max_batchsize = (int)dataset.extent(0);
  }
  float insert_iters = (float)(params.vamana_iters);
  double base        = (double)(params.batch_base);
  float alpha        = (float)(params.alpha);
  int visited_size   = params.visited_size;
  int queue_size     = params.queue_size;

  // Each reverse-edge batch has one entry per distinct destination node, so it never holds more
  // than N entries. Clamp the batch size to N so that the reverse-edge buffers
  // (max_reverse_batch x visited_size) are not sized for rows that are never used.
  const int max_reverse_batch = static_cast<int>(std::min<int64_t>(params.reverse_batchsize, N));

  if ((visited_size & (visited_size - 1)) != 0) {
    RAFT_LOG_WARN("visited_size must be a power of 2, rounding up.");
    int power = params.graph_degree;
    while (power < visited_size)
      power <<= 1;
    visited_size = power;
  }

#if KERNEL_TIMING
  auto start_t = std::chrono::system_clock::now();
#endif

  // Initialize graph with invalid neighbor indices (raft::upper_bound<IdxT>()).
  auto d_graph = raft::make_device_matrix<IdxT, int64_t>(res, graph.extent(0), graph.extent(1));
  init_graph_upper_bound<IdxT>(res, d_graph.view());

  // Temp storage about each batch of inserts being performed
  auto query_ids      = raft::make_device_vector<IdxT>(res, max_batchsize);
  auto query_list_ptr = raft::make_device_mdarray<QueryCandidates<IdxT, accT>>(
    res,
    raft::resource::get_large_workspace_resource_ref(res),
    raft::make_extents<int64_t>(max_batchsize + 1));
  QueryCandidates<IdxT, accT>* query_list =
    static_cast<QueryCandidates<IdxT, accT>*>(query_list_ptr.data_handle());

  // Results of each batch of inserts during build - Memory is used by query_list structure
  auto visited_ids =
    raft::make_device_mdarray<IdxT>(res,
                                    raft::resource::get_large_workspace_resource_ref(res),
                                    raft::make_extents<int64_t>(max_batchsize, visited_size));
  auto visited_dists =
    raft::make_device_mdarray<accT>(res,
                                    raft::resource::get_large_workspace_resource_ref(res),
                                    raft::make_extents<int64_t>(max_batchsize, visited_size));

  // Assign memory to query_list structures and initialize
  launch_init_query_candidate_list<IdxT, accT>(query_list,
                                               visited_ids.data_handle(),
                                               visited_dists.data_handle(),
                                               (int)max_batchsize,
                                               visited_size,
                                               1,
                                               stream.get());
  auto topk_pq_mem =
    raft::make_device_mdarray<Node<accT>>(res,
                                          raft::resource::get_large_workspace_resource_ref(res),
                                          raft::make_extents<int64_t>(max_batchsize, visited_size));

  int align_padding = ((dim + 15) / 16) * 16 - dim;

  using QueryCoordT = typename greedy_search_query_coord<T>::type;
  auto s_coords_mem = raft::make_device_mdarray<QueryCoordT>(
    res,
    raft::resource::get_large_workspace_resource_ref(res),
    raft::make_extents<int64_t>(std::min(maxBlocks, std::max(max_batchsize, max_reverse_batch)),
                                dim + align_padding));

  // Create random permutation for order of node inserts into graph
  std::vector<IdxT> insert_order;
  create_insert_permutation<IdxT>(insert_order, (uint32_t)N);

  // Calculate the shared memory sizes of each kernel
  int sort_smem_size = get_sort_smem_size<accT, IdxT>(degree, visited_size);

  // GreedySearch: per-warp shared memory (4 warps): coords, neighbor_array, candidate_queue
  const int search_coords_size = (dim + align_padding) * greedy_search_query_smem_elem_size<T>(dim);
  const int coords_size        = (dim + align_padding) * static_cast<int>(sizeof(QueryCoordT));
  const int neighbor_size      = (degree * static_cast<int>(sizeof(IdxT)) + 15) & ~15;
  const int neighbor_dists_size    = (degree * static_cast<int>(sizeof(accT)) + 15) & ~15;
  const int queue_size_bytes       = queue_size * static_cast<int>(sizeof(DistPair<IdxT, accT>));
  const int search_smem_total_size = static_cast<int>(
    4 *
    ((search_coords_size + degree * static_cast<int>(sizeof(IdxT)) + queue_size_bytes + 15) & ~15));

  // Cooperative 1-query-per-block GreedySearch: size heap >= visited_size so seen-set filtering
  // never starves visited_size > queue_size searches, while staying within 48 KiB default smem.
  int eff_queue_size = queue_size;
  if (eff_queue_size < visited_size) {
    int p = 1;
    while (p - 1 < visited_size) {
      p <<= 1;
    }
    eff_queue_size = p - 1;
  }
  const int block_seen_bytes =
    (greedy_block_seen_words(N) * static_cast<int>(sizeof(uint32_t)) + 15) & ~15;
  auto calc_block_smem = [&](int q_sz) {
    const int q_bytes = (q_sz * static_cast<int>(sizeof(DistPair<IdxT, accT>)) + 15) & ~15;
    return search_coords_size + neighbor_size + neighbor_dists_size + q_bytes + block_seen_bytes;
  };
  while (eff_queue_size > queue_size && calc_block_smem(eff_queue_size) > kGreedyBlockMaxSmem) {
    eff_queue_size = (eff_queue_size + 1) / 2 - 1;
  }
  const int block_search_smem_size = calc_block_smem(eff_queue_size);
  const int blockD_greedy_block    = (degree >= 128) ? 256 : 128;
  const bool warp_search_fits_smem = (search_smem_total_size <= kGreedyBlockMaxSmem);

  // Total dynamic shared memory size needed by both RobustPrune calls
  const int cand_coords_smem_size = (dim >= kRobustPruneCandCacheMinDim) ? coords_size : 0;
  int prune_smem_total_size       = (degree + visited_size) * sizeof(float) +  // Occlusion list
                              (degree + visited_size) * sizeof(DistPair<IdxT, accT>) +
                              visited_size * sizeof(DistPair<IdxT, accT>) +  // merge query cache
                              cand_coords_smem_size +
                              degree * static_cast<int>(sizeof(accT)) +  // graph edge dist cache
                              degree * static_cast<int>(sizeof(IdxT));   // graph edge id cache

  const int blockD_prune = robust_prune_block_dim<T>(dim, degree);

  RAFT_LOG_DEBUG(
    "Dynamic shared memory usage (bytes): GreedySearch(warp/block): %d/%d, Segment Sort: %d, "
    "Robust Prune: %d, RobustPrune blockDim: %d",
    search_smem_total_size,
    block_search_smem_size,
    sort_smem_size,
    prune_smem_total_size,
    blockD_prune);

#if KERNEL_TIMING
  auto end_t                                    = std::chrono::system_clock::now();
  std::chrono::duration<double> elapsed_seconds = end_t - start_t;
  double alloc_time                             = elapsed_seconds.count();

  double search_time       = 0.0;
  double segment_sort_time = 0.0;
  double prune1_time       = 0.0;
  double write1_time       = 0.0;
  double rev_time          = 0.0;
  double batch_prune       = 0.0;
#endif

  const int64_t max_total_edges = static_cast<int64_t>(max_batchsize) * degree;
  auto large_ws                 = raft::resource::get_large_workspace_resource_ref(res);

  auto edge_dist_pair = raft::make_device_mdarray<DistPair<IdxT, accT>>(
    res, large_ws, raft::make_extents<int64_t>(max_total_edges));
  auto edge_dest =
    raft::make_device_mdarray<IdxT>(res, large_ws, raft::make_extents<int64_t>(max_total_edges));
  auto edge_src =
    raft::make_device_mdarray<IdxT>(res, large_ws, raft::make_extents<int64_t>(max_total_edges));

  auto edge_counts =
    raft::make_device_mdarray<int>(res, large_ws, raft::make_extents<int64_t>(max_batchsize + 1));
  auto edge_offsets =
    raft::make_device_mdarray<int>(res, large_ws, raft::make_extents<int64_t>(max_batchsize + 1));

  auto [temp_storage_bytes, scan_temp_bytes] =
    get_reverse_edge_temp_storage_bytes<accT, IdxT>(edge_dist_pair.data_handle(),
                                                    edge_dest.data_handle(),
                                                    edge_src.data_handle(),
                                                    edge_counts.data_handle(),
                                                    edge_offsets.data_handle(),
                                                    max_total_edges,
                                                    max_batchsize,
                                                    cs);
  auto temp_sort_storage = raft::make_device_mdarray<uint8_t>(
    res, large_ws, raft::make_extents<int64_t>(std::max(temp_storage_bytes, size_t{1})));
  auto scan_temp_storage = raft::make_device_mdarray<uint8_t>(
    res, large_ws, raft::make_extents<int64_t>(std::max(scan_temp_bytes, size_t{1})));

  auto edge_dest_vec =
    raft::make_device_mdarray<IdxT>(res, large_ws, raft::make_extents<int64_t>(max_total_edges));

  auto reverse_list_ptr = raft::make_device_mdarray<QueryCandidates<IdxT, accT>>(
    res, large_ws, raft::make_extents<int64_t>(max_reverse_batch));
  auto rev_ids = raft::make_device_mdarray<IdxT>(
    res, large_ws, raft::make_extents<int64_t>(max_reverse_batch, visited_size));
  auto rev_dists = raft::make_device_mdarray<accT>(
    res, large_ws, raft::make_extents<int64_t>(max_reverse_batch, visited_size));
  QueryCandidates<IdxT, accT>* reverse_list =
    static_cast<QueryCandidates<IdxT, accT>*>(reverse_list_ptr.data_handle());

  // Initialize reverse_list pointers once; populate_reverse_list_struct overwrites ids/dists.
  launch_init_query_candidate_list<IdxT, accT>(reverse_list,
                                               rev_ids.data_handle(),
                                               rev_dists.data_handle(),
                                               max_reverse_batch,
                                               visited_size,
                                               0,
                                               cs);

  // Random medoid has minor impact on recall
  // TODO: use heuristic for better medoid selection, issue:
  // https://github.com/NVIDIA/cuvs/issues/355
  *medoid_id = rand() % N;

  // size of current batch of inserts, increases logarithmically until max_batchsize
  int step_size = 1;
  // Loop through batches and call the insert and prune kernels - can insert > N times based on
  // iters parameter
  for (int start = 0; start < (int)(insert_iters * (float)N);) {
#if KERNEL_TIMING
    start_t = std::chrono::system_clock::now();
#endif

    if (start + step_size > (int)(insert_iters * (float)N)) {
      step_size = (int)(insert_iters * (float)N) - start;
    }
    if (start + step_size > N) { step_size = N - start; }
    RAFT_LOG_DEBUG("Starting batch of inserts indices_start:%d, batch_size:%d", start, step_size);

    int num_blocks        = std::min(maxBlocks, step_size);
    int num_blocks_greedy = std::min(maxBlocks, (step_size + 3) / 4);

    // Copy ids to be inserted for this batch
    raft::copy(query_ids.data_handle(), &insert_order.data()[start], step_size, stream);
    launch_set_query_ids<IdxT, accT>(
      query_list_ptr.data_handle(), query_ids.data_handle(), num_blocks, step_size, stream.get());

    // Use the 1-query-per-block cooperative kernel whenever an exact SMEM bitset fits
    // (eliminates duplicate re-expansion and unlocks sized heaps when visited_size > queue_size),
    // for small batches (better SM occupancy), or if 4-warp shared memory would exceed 48 KiB.
    // For large-N production batches, keep the lean 4-queries-per-block warp kernel.
    const bool is_l2_sqrt = (metric == cuvs::distance::DistanceType::L2SqrtExpanded);
    const bool use_block_greedy =
      (N <= kGreedyBlockBitsetMaxN) || (step_size <= 256) || !warp_search_fits_smem;
    if (use_block_greedy) {
      RAFT_CUDA_TRY(
        (launch_greedy_search_block_raw<T, accT, IdxT>(num_blocks,
                                                       blockD_greedy_block,
                                                       block_search_smem_size,
                                                       d_graph.data_handle(),
                                                       static_cast<int>(d_graph.extent(1)),
                                                       dataset.data_handle(),
                                                       static_cast<int>(dataset.extent(0)),
                                                       static_cast<int>(dataset.extent(1)),
                                                       query_list_ptr.data_handle(),
                                                       step_size,
                                                       *medoid_id,
                                                       visited_size,
                                                       is_l2_sqrt,
                                                       eff_queue_size,
                                                       topk_pq_mem.data_handle(),
                                                       stream.get())));
    } else {
      RAFT_CUDA_TRY((launch_greedy_search_raw<T, accT, IdxT>(num_blocks_greedy,
                                                             blockD_greedy,
                                                             search_smem_total_size,
                                                             d_graph.data_handle(),
                                                             static_cast<int>(d_graph.extent(1)),
                                                             dataset.data_handle(),
                                                             static_cast<int>(dataset.extent(1)),
                                                             query_list_ptr.data_handle(),
                                                             step_size,
                                                             *medoid_id,
                                                             visited_size,
                                                             is_l2_sqrt,
                                                             queue_size,
                                                             topk_pq_mem.data_handle(),
                                                             stream.get())));
    }
    RAFT_CUDA_TRY(cudaPeekAtLastError());

#if KERNEL_TIMING
    RAFT_CUDA_TRY(cudaDeviceSynchronize());
    end_t           = std::chrono::system_clock::now();
    elapsed_seconds = end_t - start_t;
    search_time += elapsed_seconds.count();
    start_t = std::chrono::system_clock::now();
#endif

    // Segmented sort on query list
    launch_sort_pairs<accT, IdxT>(
      query_list_ptr.data_handle(), num_blocks, sort_smem_size, step_size, visited_size, cs);

#if KERNEL_TIMING
    RAFT_CUDA_TRY(cudaDeviceSynchronize());
    end_t           = std::chrono::system_clock::now();
    elapsed_seconds = end_t - start_t;
    segment_sort_time += elapsed_seconds.count();
    start_t = std::chrono::system_clock::now();
#endif

    // Run on candidates of vectors being inserted
    RAFT_CUDA_TRY((launch_robust_prune_raw<T, accT, IdxT>(num_blocks,
                                                          blockD_prune,
                                                          prune_smem_total_size,
                                                          d_graph.data_handle(),
                                                          static_cast<int>(d_graph.extent(1)),
                                                          dataset.data_handle(),
                                                          static_cast<int>(dataset.extent(0)),
                                                          static_cast<int>(dataset.extent(1)),
                                                          query_list_ptr.data_handle(),
                                                          step_size,
                                                          visited_size,
                                                          is_l2_sqrt,
                                                          alpha,
                                                          s_coords_mem.data_handle(),
                                                          stream.get())));
    RAFT_CUDA_TRY(cudaPeekAtLastError());

    // Segmented sort on query list
    launch_sort_pairs<accT, IdxT>(
      query_list_ptr.data_handle(), num_blocks, sort_smem_size, step_size, degree, cs);

#if KERNEL_TIMING
    RAFT_CUDA_TRY(cudaDeviceSynchronize());
    end_t           = std::chrono::system_clock::now();
    elapsed_seconds = end_t - start_t;
    prune1_time += elapsed_seconds.count();
    start_t = std::chrono::system_clock::now();
#endif

    // Write results from first prune to graph edge list
    launch_write_graph_edges<accT, IdxT>(
      d_graph.view(), query_list_ptr.data_handle(), num_blocks, degree, step_size, cs);

#if KERNEL_TIMING
    RAFT_CUDA_TRY(cudaDeviceSynchronize());
    end_t           = std::chrono::system_clock::now();
    elapsed_seconds = end_t - start_t;
    write1_time += elapsed_seconds.count();
    start_t = std::chrono::system_clock::now();
#endif

    auto [total_edges, unique_dests, unique_indices] =
      prepare_reverse_edges<accT, IdxT>(res,
                                        query_list,
                                        step_size,
                                        degree,
                                        num_blocks,
                                        edge_counts.data_handle(),
                                        edge_offsets.data_handle(),
                                        scan_temp_storage.data_handle(),
                                        scan_temp_bytes,
                                        edge_src.data_handle(),
                                        edge_dist_pair.data_handle(),
                                        edge_dest.data_handle(),
                                        edge_dest_vec.data_handle(),
                                        temp_sort_storage.data_handle(),
                                        temp_storage_bytes);

#if KERNEL_TIMING
    RAFT_CUDA_TRY(cudaDeviceSynchronize());
    end_t           = std::chrono::system_clock::now();
    elapsed_seconds = end_t - start_t;
    rev_time += elapsed_seconds.count();
    start_t = std::chrono::system_clock::now();
#endif

    // Batch execution of reverse edge creation/application
    int reverse_batch          = max_reverse_batch;
    const int unique_dests_i32 = static_cast<int>(unique_dests);
    for (int rev_start = 0; rev_start < unique_dests_i32; rev_start += reverse_batch) {
      if (rev_start + reverse_batch > unique_dests_i32) {
        reverse_batch = unique_dests_i32 - rev_start;
      }

      // May need more blocks for reverse list
      num_blocks = std::min(maxBlocks, reverse_batch);

      // Populate reverse list ids and candidate lists from edge_src and edge_dest
      launch_populate_reverse_list<accT, IdxT>(reverse_list,
                                               edge_src.data_handle(),
                                               edge_dest.data_handle(),
                                               unique_indices.data_handle(),
                                               unique_dests,
                                               total_edges,
                                               dataset.extent(0),
                                               rev_start,
                                               reverse_batch,
                                               num_blocks,
                                               cs);

      // Recompute distances (avoided keeping it during sorting)
      RAFT_CUDA_TRY(
        (launch_recompute_reverse_dists_raw<T, accT, IdxT>(num_blocks,
                                                           blockD,
                                                           reverse_list,
                                                           dataset.data_handle(),
                                                           static_cast<int>(dataset.extent(1)),
                                                           reverse_batch,
                                                           is_l2_sqrt,
                                                           stream.get())));
      RAFT_CUDA_TRY(cudaPeekAtLastError());

      // Call 2nd RobustPrune on reverse query_list
      RAFT_CUDA_TRY((launch_robust_prune_raw<T, accT, IdxT>(num_blocks,
                                                            blockD_prune,
                                                            prune_smem_total_size,
                                                            d_graph.data_handle(),
                                                            static_cast<int>(d_graph.extent(1)),
                                                            dataset.data_handle(),
                                                            static_cast<int>(dataset.extent(0)),
                                                            static_cast<int>(dataset.extent(1)),
                                                            reverse_list_ptr.data_handle(),
                                                            reverse_batch,
                                                            visited_size,
                                                            is_l2_sqrt,
                                                            alpha,
                                                            s_coords_mem.data_handle(),
                                                            stream.get())));
      RAFT_CUDA_TRY(cudaPeekAtLastError());

      // Segmented sort on reverse_list
      launch_sort_pairs<accT, IdxT>(
        reverse_list_ptr.data_handle(), num_blocks, sort_smem_size, reverse_batch, degree, cs);

      // Write new edge lists to graph
      launch_write_graph_edges<accT, IdxT>(
        d_graph.view(), reverse_list_ptr.data_handle(), num_blocks, degree, reverse_batch, cs);
    }

#if KERNEL_TIMING
    RAFT_CUDA_TRY(cudaDeviceSynchronize());
    end_t           = std::chrono::system_clock::now();
    elapsed_seconds = end_t - start_t;
    batch_prune += elapsed_seconds.count();
#endif

    start += step_size;
    if (start >= N) {
      start = 0;
      insert_iters -= 1.0;
      step_size = max_batchsize;
    }
    step_size *= base;
    step_size = std::min(step_size, max_batchsize);

  }  // Batch of inserts

#if KERNEL_TIMING
  printf("intro:%lf\ngreedy:%lf\nseg_sort:%lf\nprune1:%lf\nwrite1:%lf\nrev:%lf\nbatch_prune:%lf\n",
         alloc_time,
         search_time,
         segment_sort_time,
         prune1_time,
         write1_time,
         rev_time,
         batch_prune);
#endif

  raft::copy(graph.data_handle(), d_graph.data_handle(), d_graph.size(), stream);

  RAFT_CHECK_CUDA(stream.get());
}

template <typename T>
auto encode_vamana_codebooks(raft::resources const& res,
                             const codebook_params<float>& codebook_params,
                             const T* dataset_ptr,
                             int64_t n_rows_i64,
                             int dim) -> raft::device_matrix<uint8_t, int64_t, raft::row_major>
{
  // Full codebook should be a raft::matrix of dimension [2^PQ_BITS * PQ_DIM, VEC_DIM / PQ_DIM]
  // Every row is (VEC_DIM/PQ_DIM) floats representing a group of cluster centroids.
  // Every consecutive [PQ_DIM] rows is a set.

  int pq_codebook_size = codebook_params.pq_codebook_size;
  int pq_dim           = codebook_params.pq_dim;

  auto pq_params          = cuvs::preprocessing::quantize::pq::params{};
  pq_params.pq_bits       = static_cast<uint32_t>(std::log2(pq_codebook_size));
  pq_params.pq_dim        = pq_dim;
  pq_params.use_subspaces = true;
  pq_params.use_vq        = false;

  // transform pq_encoding_table (dimensions: pq_codebook_size x dim_per_subspace * pq_dim ) to
  // pq_codebook (dimensions: pq_codebook_size * pq_dim, dim_per_subspace)
  auto pq_encoding_table_device_vec = raft::make_device_vector<float, uint32_t>(
    res,
    codebook_params.pq_encoding_table.size());  // logically a 2D matrix with dimensions
                                                // pq_codebook_size x dim_per_subspace * pq_dim
  raft::copy(pq_encoding_table_device_vec.data_handle(),
             codebook_params.pq_encoding_table.data(),
             codebook_params.pq_encoding_table.size(),
             raft::resource::get_cuda_stream(res));
  int dim_per_subspace = dim / pq_dim;
  auto pq_codebook =
    raft::make_device_matrix<float, uint32_t>(res, pq_codebook_size * pq_dim, dim_per_subspace);
  transpose_pq_encoding_table(res,
                              pq_encoding_table_device_vec.view(),
                              pq_codebook.view(),
                              pq_dim,
                              pq_codebook_size,
                              dim_per_subspace);

  // prepare rotation matrix
  auto rotation_matrix_device = raft::make_device_matrix<float, int64_t>(res, dim, dim);
  raft::copy(rotation_matrix_device.data_handle(),
             codebook_params.rotation_matrix.data(),
             codebook_params.rotation_matrix.size(),
             raft::resource::get_cuda_stream(res));

  // process in batches
  const uint32_t n_rows = static_cast<uint32_t>(n_rows_i64);

  auto quantizer = cuvs::preprocessing::quantize::pq::quantizer<float>(
    pq_params,
    cuvs::neighbors::device_vpq_dataset<float, int64_t>{
      raft::make_device_matrix<uint8_t, int64_t, raft::row_major>(res, 0, 0),
      {raft::make_device_matrix<float, uint32_t, raft::row_major>(res, 0, 0),
       std::move(pq_codebook)}});
  const int64_t codes_rowlen = cuvs::preprocessing::quantize::pq::get_quantized_dim(pq_params);
  auto quantized_vectors =
    raft::make_device_matrix<uint8_t, int64_t, raft::row_major>(res, n_rows, codes_rowlen);
  // TODO: with scaling workspace we could choose the batch size dynamically
  constexpr uint32_t kReasonableMaxBatchSize = 65536;
  const uint32_t max_batch_size              = std::min(n_rows, kReasonableMaxBatchSize);
  auto _vamana_batches = cuvs::spatial::knn::detail::utils::make_batch_load_iterator<T>(
    res,
    dataset_ptr,
    static_cast<int64_t>(n_rows),
    static_cast<int64_t>(dim),
    static_cast<size_t>(max_batch_size),
    raft::resource::get_cuda_stream(res),
    raft::resource::get_workspace_resource_ref(res));
  for (const auto& batch : _vamana_batches) {
    // perform rotation
    auto dataset_rotated = raft::make_device_matrix<float, int64_t>(res, batch.size(), dim);
    if constexpr (std::is_same_v<T, float>) {
      auto dataset_view = raft::make_device_matrix_view(const_cast<T*>(batch.data()),
                                                        static_cast<int64_t>(batch.size()),
                                                        static_cast<int64_t>(dim));
      raft::linalg::gemm(res, dataset_view, rotation_matrix_device.view(), dataset_rotated.view());
    } else {
      // convert dataset to float
      auto dataset_float = raft::make_device_matrix<float, int64_t>(res, batch.size(), dim);
      auto dataset_view  = raft::make_device_matrix_view(
        batch.data(), static_cast<int64_t>(batch.size()), static_cast<int64_t>(dim));
      RAFT_CUDA_TRY(launch_cast_to_float_raw<T>(dataset_view.data_handle(),
                                                dataset_float.data_handle(),
                                                dataset_float.size(),
                                                raft::resource::get_cuda_stream(res).get()));
      raft::linalg::gemm(
        res, dataset_float.view(), rotation_matrix_device.view(), dataset_rotated.view());
    }

    cuvs::preprocessing::quantize::pq::transform(
      res,
      quantizer,
      raft::make_const_mdspan(dataset_rotated.view()),
      raft::make_device_matrix_view<uint8_t, int64_t>(
        quantized_vectors.data_handle() + batch.offset() * quantized_vectors.extent(1),
        batch.size(),
        quantized_vectors.extent(1)));
  }
  return quantized_vectors;
}

template <typename T,
          typename IdxT = uint64_t,
          typename Accessor =
            raft::host_device_accessor<cuda::std::default_accessor<T>, raft::memory_type::host>>
index<T, IdxT> build(
  raft::resources const& res,
  const index_params& params,
  raft::mdspan<const T, raft::matrix_extent<int64_t>, raft::row_major, Accessor> dataset)
{
  uint32_t graph_degree = params.graph_degree;

  RAFT_EXPECTS(params.metric == cuvs::distance::DistanceType::L2Expanded ||
                 params.metric == cuvs::distance::DistanceType::L2SqrtExpanded,
               "Only L2Expanded and L2SqrtExpanded metrics are supported");

  const int* deg_size = std::find(std::begin(DEGREE_SIZES), std::end(DEGREE_SIZES), graph_degree);
  RAFT_EXPECTS(deg_size != std::end(DEGREE_SIZES), "Provided graph_degree not currently supported");

  RAFT_EXPECTS(params.visited_size > graph_degree, "visited_size must be > graph_degree");

  RAFT_EXPECTS(params.vamana_iters >= 1.0,
               "vamana_iters must be at least 1.0 to insert the entire input dataset");

  int dim = dataset.extent(1);

  RAFT_LOG_DEBUG("Creating empty graph structure");
  auto vamana_graph = raft::make_host_matrix<IdxT, int64_t>(dataset.extent(0), graph_degree);

  RAFT_LOG_DEBUG("Running Vamana batched insert algorithm");

  IdxT medoid_id;
  auto dataset_dev_view = raft::make_device_matrix_view<const T, int64_t, raft::row_major>(
    dataset.data_handle(), dataset.extent(0), dataset.extent(1));
  batched_insert_vamana<T, float, IdxT>(
    res, params, dataset_dev_view, vamana_graph.view(), &medoid_id, params.metric);

  std::optional<raft::device_matrix<uint8_t, int64_t, raft::row_major>> quantized_vectors;
  if (params.codebooks) {
    quantized_vectors = encode_vamana_codebooks<T>(
      res, params.codebooks.value(), dataset.data_handle(), dataset.extent(0), dim);
  }

  try {
    auto idx = index<T, IdxT>(
      res, params.metric, dataset, raft::make_const_mdspan(vamana_graph.view()), medoid_id);
    if (quantized_vectors)
      idx.update_quantized_dataset(res, raft::make_const_mdspan(quantized_vectors.value().view()));
    return idx;
  } catch (std::bad_alloc& e) {
    RAFT_LOG_DEBUG("Insufficient GPU memory to construct VAMANA index with dataset on GPU");
    // We just add the graph. User is expected to update dataset separately (e.g allocating in
    // managed memory).
  } catch (raft::logic_error& e) {
    // The memory error can also manifest as logic_error.
    RAFT_LOG_DEBUG("Insufficient GPU memory to construct VAMANA index with dataset on GPU");
  }
  index<T, IdxT> idx(res, params.metric);
  RAFT_LOG_WARN("Constructor not called, returning empty index");
  return idx;
}

/**
 * @}
 */

}  // namespace cuvs::neighbors::vamana::detail
