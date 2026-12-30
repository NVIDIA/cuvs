/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "silhouette_score_kernels.hpp"

#include <raft/linalg/reduce_cols_by_key.cuh>

#include <cub/block/block_reduce.cuh>
#include <cub/warp/warp_reduce.cuh>
#include <cuda/functional>

#include <algorithm>
#include <climits>
#include <limits>

namespace cuvs::stats::detail {

namespace {
/**
 * This kernel initializes matrix b (n_rows * n_labels)
 * For each label that the corresponding row is not a part of is initialized as 0
 * If the corresponding row is the only sample in its label, again 0
 * Only if the there are > 1 samples in the label, row is initialized to max
 */
template <typename value_t, typename value_idx, typename label_idx>
__global__ void fill_b_kernel(value_t* b,
                              const label_idx* y,
                              value_idx n_rows,
                              label_idx n_labels,
                              const value_idx* cluster_counts)
{
  value_idx idx = threadIdx.x + blockIdx.x * blockDim.x;
  label_idx idy = threadIdx.y + blockIdx.y * blockDim.y;

  if (idx >= n_rows || idy >= n_labels) { return; }

  auto row_cluster       = y[idx];
  auto col_cluster_count = cluster_counts[idy];

  if (row_cluster == idy || col_cluster_count == 0) {
    if (cluster_counts[row_cluster] == 1) {
      b[static_cast<size_t>(idx) * n_labels + idy] = 0;
    } else {
      b[static_cast<size_t>(idx) * n_labels + idy] = std::numeric_limits<value_t>::max();
    }
  } else {
    b[static_cast<size_t>(idx) * n_labels + idy] = 0;
  }
}

/**
 * This kernel does an elementwise sweep of chunked pairwise distance matrix
 * By knowing the offsets of the chunked pairwise distance matrix in the
 * global pairwise distance matrix, we are able to calculate
 * intermediate values of a and b for the rows and columns present in the
 * current chunked pairwise distance matrix.
 */
template <typename value_t, typename value_idx, typename label_idx>
__global__ void compute_chunked_a_b_kernel(value_t* a,
                                           value_t* b,
                                           value_idx row_offset,
                                           value_idx col_offset,
                                           const label_idx* y,
                                           label_idx n_labels,
                                           const value_idx* cluster_counts,
                                           const value_t* distances,
                                           value_idx dist_rows,
                                           value_idx dist_cols)
{
  value_idx row_id = threadIdx.x + blockIdx.x * blockDim.x;
  value_idx col_id = threadIdx.y + blockIdx.y * blockDim.y;

  value_idx pw_row_id = row_id + row_offset;
  value_idx pw_col_id = col_id + col_offset;

  if (row_id >= dist_rows || col_id >= dist_cols || pw_row_id == pw_col_id) { return; }

  auto row_cluster = y[pw_row_id];
  if (cluster_counts[row_cluster] == 1) { return; }

  auto col_cluster        = y[pw_col_id];
  auto col_cluster_counts = cluster_counts[col_cluster];

  if (col_cluster == row_cluster) {
    atomicAdd(
      &a[pw_row_id],
      distances[static_cast<size_t>(row_id) * dist_cols + col_id] / (col_cluster_counts - 1));
  } else {
    atomicAdd(&b[static_cast<size_t>(pw_row_id) * n_labels + col_cluster],
              distances[static_cast<size_t>(row_id) * dist_cols + col_id] / col_cluster_counts);
  }
}

template <typename DataT>
struct SilOp {
  __device__ DataT operator()(DataT a, DataT b) const
  {
    if (a == b)
      return 0;
    else if (a == -1)
      return 0;
    else if (a > b)
      return (b - a) / a;
    else
      return (b - a) / b;
  }
};

constexpr int kScoreBlockThreads = 256;
constexpr int kWarpsPerBlock     = kScoreBlockThreads / 32;

template <typename T>
__global__ void score_rows(
  T* scores, const T* sums, const int* labels, const T* counts, int rows, int clusters)
{
  using WarpReduce = cub::WarpReduce<T>;
  __shared__ typename WarpReduce::TempStorage warp_storage[kWarpsPerBlock];

  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int row  = blockIdx.x * kWarpsPerBlock + warp;
  if (row >= rows) { return; }

  const auto* values = sums + static_cast<size_t>(row) * clusters;
  const auto own     = labels[row];
  T nearest          = std::numeric_limits<T>::max();
  for (int c = lane; c < clusters; c += 32) {
    T value = values[c];
    if (counts != nullptr) {
      if (c == own) { value = std::numeric_limits<T>::max(); }
      value = counts[c] == 0 ? static_cast<T>(ULLONG_MAX) : value / counts[c];
    }
    nearest = min(nearest, value);
  }
  nearest = WarpReduce(warp_storage[warp]).Reduce(nearest, cuda::minimum<>{});
  if (lane == 0) {
    const T a   = counts == nullptr ? scores[row]
                                    : (counts[own] <= 1 ? T{-1} : values[own] / (counts[own] - 1));
    scores[row] = SilOp<T>{}(a, nearest);
  }
}

template <typename T>
__global__ void sum_scores(const T* scores, int rows, T* sum)
{
  using BlockReduce = cub::BlockReduce<T, kScoreBlockThreads>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  T value = 0;
  for (size_t i = threadIdx.x; i < static_cast<size_t>(rows); i += blockDim.x) {
    value += scores[i];
  }
  const T total = BlockReduce(temp_storage).Sum(value);
  if (threadIdx.x == 0) { *sum = total; }
}

}  // namespace

template <typename T>
cudaError_t launch_cluster_sums(
  const T* distances, const int* labels, T* sums, int rows, int clusters, cudaStream_t stream)
{
  raft::linalg::reduce_cols_by_key(distances, labels, sums, rows, rows, clusters, stream, false);
  return cudaPeekAtLastError();
}

template <typename T>
cudaError_t launch_scores(T* scores,
                          const T* sums,
                          const int* labels,
                          const T* counts,
                          int rows,
                          int clusters,
                          T* sum,
                          cudaStream_t stream)
{
  score_rows<<<(rows + kWarpsPerBlock - 1) / kWarpsPerBlock, kScoreBlockThreads, 0, stream>>>(
    scores, sums, labels, counts, rows, clusters);
  auto status = cudaPeekAtLastError();
  if (status != cudaSuccess) { return status; }
  sum_scores<<<1, kScoreBlockThreads, 0, stream>>>(scores, rows, sum);
  return cudaPeekAtLastError();
}

template <typename T>
cudaError_t launch_fill_b(
  T* b, const int* y, int rows, int labels, const int* counts, cudaStream_t stream)
{
  dim3 block(std::min(rows, 32), std::min(labels, 32));
  dim3 grid((rows + block.x - 1) / block.x, (labels + block.y - 1) / block.y);
  fill_b_kernel<<<grid, block, 0, stream>>>(b, y, rows, labels, counts);
  return cudaPeekAtLastError();
}

template <typename T>
cudaError_t launch_chunk(T* a,
                         T* b,
                         int row,
                         int col,
                         const int* y,
                         int labels,
                         const int* counts,
                         const T* distances,
                         int rows,
                         int cols,
                         cudaStream_t stream)
{
  dim3 block(std::min(rows, 32), std::min(cols, 32));
  dim3 grid((rows + block.x - 1) / block.x, (cols + block.y - 1) / block.y);
  compute_chunked_a_b_kernel<<<grid, block, 0, stream>>>(
    a, b, row, col, y, labels, counts, distances, rows, cols);
  return cudaPeekAtLastError();
}

template cudaError_t launch_cluster_sums(const float* distances,
                                         const int* labels,
                                         float* sums,
                                         int rows,
                                         int clusters,
                                         cudaStream_t stream);

template cudaError_t launch_scores(float* scores,
                                   const float* sums,
                                   const int* labels,
                                   const float* counts,
                                   int rows,
                                   int clusters,
                                   float* sum,
                                   cudaStream_t stream);

template cudaError_t launch_fill_b(
  float* b, const int* y, int rows, int labels, const int* counts, cudaStream_t stream);

template cudaError_t launch_chunk(float* a,
                                  float* b,
                                  int row,
                                  int col,
                                  const int* y,
                                  int labels,
                                  const int* counts,
                                  const float* distances,
                                  int rows,
                                  int cols,
                                  cudaStream_t stream);

template cudaError_t launch_cluster_sums(const double* distances,
                                         const int* labels,
                                         double* sums,
                                         int rows,
                                         int clusters,
                                         cudaStream_t stream);

template cudaError_t launch_scores(double* scores,
                                   const double* sums,
                                   const int* labels,
                                   const double* counts,
                                   int rows,
                                   int clusters,
                                   double* sum,
                                   cudaStream_t stream);

template cudaError_t launch_fill_b(
  double* b, const int* y, int rows, int labels, const int* counts, cudaStream_t stream);

template cudaError_t launch_chunk(double* a,
                                  double* b,
                                  int row,
                                  int col,
                                  const int* y,
                                  int labels,
                                  const int* counts,
                                  const double* distances,
                                  int rows,
                                  int cols,
                                  cudaStream_t stream);

}  // namespace cuvs::stats::detail
