/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "all_neighbors_launch.hpp"

#include <raft/core/device_mdspan.hpp>
#include <raft/core/kvp.hpp>
#include <raft/core/operators.hpp>
#include <raft/matrix/shift.cuh>

#include <cuda/stream>
#include <rmm/exec_policy.hpp>

#include <cub/block/block_merge_sort.cuh>
#include <thrust/fill.h>

#include <limits>
#include <optional>

namespace cuvs::neighbors::all_neighbors::detail {

namespace {

__global__ void core_kernel(const float* distances, size_t k, size_t rows, float* out)
{
  const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row < rows) { out[row] = distances[row * k + k - 1]; }
}

__global__ void reachability_kernel(float* dots,
                                    const float* norms,
                                    const float* core,
                                    size_t i,
                                    size_t j,
                                    size_t rows,
                                    size_t cols,
                                    float alpha,
                                    bool cosine,
                                    bool take_sqrt)
{
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) { return; }
  const size_t row = i + idx / cols;
  const size_t col = j + idx % cols;
  float dist;
  if (cosine) {
    dist = 1.0f - dots[idx] / (norms[row] * norms[col]);
  } else {
    dist = norms[row] + norms[col] - 2.0f * dots[idx];
    dist = dist < 0 ? 0 : dist;
    if (take_sqrt) { dist = sqrtf(dist); }
  }
  dots[idx] = max(core[col], max(core[row], alpha * dist));
}

template <typename IdxT, int BLOCK_SIZE, int ITEMS_PER_THREAD>
__global__ void merge_subgraphs_kernel(IdxT* cluster_data_indices,
                                       size_t graph_degree,
                                       size_t num_cluster_in_batch,
                                       float* global_distances,
                                       float* batch_distances,
                                       IdxT* global_indices,
                                       IdxT* batch_indices,
                                       bool select_min,
                                       bool sweep_all)
{
  using BlockMergeSortType =
    cub::BlockMergeSort<raft::KeyValuePair<float, IdxT>, BLOCK_SIZE, ITEMS_PER_THREAD>;
  __shared__ typename BlockMergeSortType::TempStorage tmpSmem;

  extern __shared__ char sharedMem[];
  float* blockKeys  = reinterpret_cast<float*>(sharedMem);
  IdxT* blockValues = reinterpret_cast<IdxT*>(&sharedMem[graph_degree * 2 * sizeof(float)]);
  int16_t* uniqueMask =
    reinterpret_cast<int16_t*>(&sharedMem[graph_degree * 2 * (sizeof(float) + sizeof(IdxT))]);

  size_t batch_row = blockIdx.x;
  if (batch_row < num_cluster_in_batch) {
    size_t global_row = cluster_data_indices[batch_row];

    raft::KeyValuePair<float, IdxT> threadKeyValuePair[ITEMS_PER_THREAD];

    size_t halfway   = BLOCK_SIZE / 2;
    size_t do_global = threadIdx.x < halfway;

    float* distances;
    IdxT* indices;

    if (do_global) {
      distances = global_distances;
      indices   = global_indices;
    } else {
      distances = batch_distances;
      indices   = batch_indices;
    }

    size_t idxBase = (threadIdx.x * do_global + (threadIdx.x - halfway) * (1lu - do_global)) *
                     static_cast<size_t>(ITEMS_PER_THREAD);
    size_t arrIdxBase = (global_row * do_global + batch_row * (1lu - do_global)) * graph_degree;
    for (int i = 0; i < ITEMS_PER_THREAD; i++) {
      size_t colId = idxBase + i;
      if (colId < graph_degree) {
        threadKeyValuePair[i].key   = distances[arrIdxBase + colId];
        threadKeyValuePair[i].value = indices[arrIdxBase + colId];
      } else {
        if (select_min) {
          threadKeyValuePair[i].key   = std::numeric_limits<float>::max();
          threadKeyValuePair[i].value = std::numeric_limits<IdxT>::max();
        } else {
          threadKeyValuePair[i].key   = std::numeric_limits<float>::lowest();
          threadKeyValuePair[i].value = std::numeric_limits<IdxT>::lowest();
        }
      }
    }

    __syncthreads();

    if (select_min) {
      BlockMergeSortType(tmpSmem).Sort(threadKeyValuePair, raft::less_op{});
    } else {
      BlockMergeSortType(tmpSmem).Sort(threadKeyValuePair, raft::greater_op{});
    }

    __syncthreads();

    size_t limit = 2 * graph_degree;
    idxBase      = threadIdx.x * ITEMS_PER_THREAD;
    for (int i = 0; i < ITEMS_PER_THREAD; i++) {
      size_t colId = idxBase + i;
      if (colId < limit) {
        blockKeys[colId]   = threadKeyValuePair[i].key;
        blockValues[colId] = threadKeyValuePair[i].value;
      }
    }

    __syncthreads();

    if (threadIdx.x == 0) { uniqueMask[0] = 1; }
    for (int i = 0; i < ITEMS_PER_THREAD; i++) {
      size_t colId = idxBase + i;
      if (colId > 0 && colId < limit) {
        int is_unique = 1;

        if (sweep_all) {
          for (int j = 0; j < limit; ++j) {
            if (j < colId && blockValues[j] == blockValues[colId]) {
              is_unique = 0;
              break;
            }
          }
        } else {
          IdxT curr_val = blockValues[colId];
#pragma unroll
          for (int offset = -4; offset < 0; offset++) {
            int neighbor_idx = static_cast<int>(colId) + offset;
            if (neighbor_idx >= 0) {
              if (blockValues[neighbor_idx] == curr_val) {
                is_unique = 0;
                break;
              }
            }
          }
        }
        uniqueMask[colId] = static_cast<int16_t>(is_unique);
      }
    }

    __syncthreads();

    if (threadIdx.x == 0) {
      for (int i = 1; i < limit; i++) {
        uniqueMask[i] += uniqueMask[i - 1];
      }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
      global_distances[global_row * graph_degree] = blockKeys[0];
      global_indices[global_row * graph_degree]   = blockValues[0];
    }

    for (int i = 0; i < ITEMS_PER_THREAD; i++) {
      size_t colId = idxBase + i;
      if (colId > 0 && colId < limit) {
        bool is_unique       = uniqueMask[colId] != uniqueMask[colId - 1];
        int16_t global_colId = uniqueMask[colId] - 1;
        if (is_unique && static_cast<size_t>(global_colId) < graph_degree) {
          global_distances[global_row * graph_degree + global_colId] = blockKeys[colId];
          global_indices[global_row * graph_degree + global_colId]   = blockValues[colId];
        }
      }
    }
  }
}

}  // namespace

void launch_merge_subgraphs(cudaStream_t stream,
                            size_t k,
                            size_t num_data_in_cluster,
                            int64_t* inverted_indices_d,
                            float* global_distances,
                            float* batch_distances_d,
                            int64_t* global_neighbors,
                            int64_t* batch_neighbors_d,
                            bool select_min,
                            bool sweep_all)
{
  size_t num_elems     = k * 2;
  size_t sharedMemSize = num_elems * (sizeof(float) + sizeof(int64_t) + sizeof(int16_t));
  if (num_elems <= 128) {
    merge_subgraphs_kernel<int64_t, 32, 4>
      <<<num_data_in_cluster, 32, sharedMemSize, stream>>>(inverted_indices_d,
                                                           k,
                                                           num_data_in_cluster,
                                                           global_distances,
                                                           batch_distances_d,
                                                           global_neighbors,
                                                           batch_neighbors_d,
                                                           select_min,
                                                           sweep_all);
  } else if (num_elems <= 512) {
    merge_subgraphs_kernel<int64_t, 128, 4>
      <<<num_data_in_cluster, 128, sharedMemSize, stream>>>(inverted_indices_d,
                                                            k,
                                                            num_data_in_cluster,
                                                            global_distances,
                                                            batch_distances_d,
                                                            global_neighbors,
                                                            batch_neighbors_d,
                                                            select_min,
                                                            sweep_all);
  } else if (num_elems <= 2048) {
    merge_subgraphs_kernel<int64_t, 256, 8>
      <<<num_data_in_cluster, 256, sharedMemSize, stream>>>(inverted_indices_d,
                                                            k,
                                                            num_data_in_cluster,
                                                            global_distances,
                                                            batch_distances_d,
                                                            global_neighbors,
                                                            batch_neighbors_d,
                                                            select_min,
                                                            sweep_all);
  }
}

void shift_indices(raft::resources const& res, int64_t* indices, int64_t rows, int64_t cols)
{
  raft::matrix::shift(
    res, raft::make_device_matrix_view<int64_t, int64_t, raft::row_major>(indices, rows, cols), 1);
}

void shift_distances(raft::resources const& res,
                     float* distances,
                     int64_t rows,
                     int64_t cols,
                     const float* col0,
                     float fill_val)
{
  auto dist_view =
    raft::make_device_matrix_view<float, int64_t, raft::row_major>(distances, rows, cols);
  if (col0 != nullptr) {
    raft::matrix::shift(
      res,
      dist_view,
      raft::make_device_matrix_view<const float, int64_t, raft::row_major>(col0, rows, int64_t{1}));
  } else {
    raft::matrix::shift(res, dist_view, 1, std::make_optional<float>(fill_val));
  }
}

template <typename T>
void fill(T* dst, size_t n, T val, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::fill_n(rmm::exec_policy_nosync(cuda::stream_ref{stream}), dst, n, val);
}

template void fill(int64_t*, size_t, int64_t, cudaStream_t);
template void fill(float*, size_t, float, cudaStream_t);

void core_distances(const float* distances, size_t k, size_t rows, float* out, cudaStream_t stream)
{
  if (rows > 0) { core_kernel<<<(rows + 255) / 256, 256, 0, stream>>>(distances, k, rows, out); }
}

void apply_reachability(float* dots,
                        const float* norms,
                        const float* core,
                        size_t i,
                        size_t j,
                        size_t rows,
                        size_t cols,
                        float alpha,
                        bool cosine,
                        bool take_sqrt,
                        cudaStream_t stream)
{
  reachability_kernel<<<(rows * cols + 255) / 256, 256, 0, stream>>>(
    dots, norms, core, i, j, rows, cols, alpha, cosine, take_sqrt);
}

}  // namespace cuvs::neighbors::all_neighbors::detail
