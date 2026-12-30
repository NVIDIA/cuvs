/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../core/detail/shared_thrust_ops.hpp"
#include "ball_cover/ball_cover_kernels.hpp"
#include "ball_cover/registers_eps_kernels.hpp"
#include "ball_cover/registers_types.cuh"

#include <cuvs/core/export.hpp>

#ifndef __CUDA_ARCH__
#include <raft/util/cuda_rt_essentials.hpp>
#endif

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace cuvs::neighbors::detail {
namespace {

__global__ void csr_row_slice_indptr_shift_kernel(
  const int* indptr, int* indptr_out, int start_row, int n_elems, int start_offset)
{
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n_elems) { indptr_out[i] = indptr[start_row + i] - start_offset; }
}

}  // namespace

cudaError_t launch_csr_row_slice_indptr_shift(const int* indptr,
                                              int* indptr_out,
                                              int start_row,
                                              int n_elems,
                                              int start_offset,
                                              cudaStream_t stream)
{
  if (n_elems <= 0) { return cudaSuccess; }
  constexpr int kBlock = 256;
  const int grid       = (n_elems + kBlock - 1) / kBlock;
  csr_row_slice_indptr_shift_kernel<<<grid, kBlock, 0, stream>>>(
    indptr, indptr_out, start_row, n_elems, start_offset);
  return cudaPeekAtLastError();
}

}  // namespace cuvs::neighbors::detail

namespace cuvs::neighbors::experimental::scann::detail {
namespace {

__global__ void interleave_scann_labels_kernel(const uint32_t* labels,
                                               const uint32_t* soar_labels,
                                               int* combined_labels,
                                               int64_t n_labels)
{
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_labels) { return; }
  const int label = static_cast<int>(labels[idx]);
  int soar_label  = static_cast<int>(soar_labels[idx]);
  if (label == soar_label) { soar_label = -1; }
  combined_labels[2 * idx]     = label;
  combined_labels[2 * idx + 1] = soar_label;
}

}  // namespace

CUVS_EXPORT cudaError_t launch_interleave_scann_labels(const uint32_t* labels,
                                                       const uint32_t* soar_labels,
                                                       int* combined_labels,
                                                       int64_t n_labels,
                                                       cudaStream_t stream)
{
  if (n_labels <= 0) { return cudaSuccess; }
  constexpr int64_t kBlock = 256;
  const unsigned int grid  = static_cast<unsigned int>((n_labels + kBlock - 1) / kBlock);
  interleave_scann_labels_kernel<<<grid, static_cast<unsigned int>(kBlock), 0, stream>>>(
    labels, soar_labels, combined_labels, n_labels);
  return cudaPeekAtLastError();
}

}  // namespace cuvs::neighbors::experimental::scann::detail

namespace cuvs::neighbors::ball_cover::detail {

namespace {

__device__ __forceinline__ auto float_to_ordered_u32(float x) -> uint32_t
{
  uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ auto ordered_u32_to_float(uint32_t key) -> float
{
  uint32_t bits = (key & 0x80000000u) ? (key & 0x7fffffffu) : ~key;
  return __uint_as_float(bits);
}

template <typename value_idx>
__global__ void pack_landmark_keys_kernel(const value_idx* R_knn_inds,
                                          const float* R_knn_dists,
                                          int64_t m,
                                          int64_t k,
                                          uint64_t* keys,
                                          value_idx* cols)
{
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < m) {
    const uint64_t landmark = static_cast<uint64_t>(static_cast<uint32_t>(R_knn_inds[i * k]));
    const uint64_t dist_key = static_cast<uint64_t>(float_to_ordered_u32(R_knn_dists[i * k]));
    keys[i]                 = (landmark << 32) | dist_key;
    cols[i]                 = static_cast<value_idx>(i);
  }
}

__global__ void unpack_landmark_dists_kernel(const uint64_t* sorted_keys,
                                             int64_t m,
                                             float* R_1nn_dists)
{
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < m) { R_1nn_dists[i] = ordered_u32_to_float(static_cast<uint32_t>(sorted_keys[i])); }
}

template <typename value_idx, typename value_t>
__global__ void compute_landmark_radii_kernel(const value_idx* R_indptr,
                                              const value_t* R_1nn_dists,
                                              int64_t n_landmarks,
                                              value_t* R_radius)
{
  const int64_t l = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (l < n_landmarks) {
    value_idx last_row_idx = R_indptr[l + 1] - 1;
    R_radius[l]            = R_1nn_dists[last_row_idx];
  }
}

}  // namespace

void pack_landmark_keys(const int64_t* inds,
                        const float* dists,
                        int64_t m,
                        int64_t k,
                        uint64_t* keys,
                        int64_t* cols,
                        cudaStream_t stream)
{
  if (m <= 0) { return; }
  pack_landmark_keys_kernel<<<(m + 255) / 256, 256, 0, stream>>>(inds, dists, m, k, keys, cols);
}

void unpack_landmarks(const uint64_t* keys,
                      int64_t m,
                      float* dists,
                      int64_t landmarks,
                      int64_t* indptr,
                      cudaStream_t stream)
{
  if (m > 0) { unpack_landmark_dists_kernel<<<(m + 255) / 256, 256, 0, stream>>>(keys, m, dists); }
  cuvs::core::detail::shared_ops::landmark_lower_bound_i64(keys, m, landmarks, indptr, stream);
}

void landmark_radii(
  const int64_t* indptr, const float* dists, int64_t landmarks, float* radii, cudaStream_t stream)
{
  compute_landmark_radii_kernel<<<(landmarks + 255) / 256, 256, 0, stream>>>(
    indptr, dists, landmarks, radii);
}

}  // namespace cuvs::neighbors::ball_cover::detail

namespace cuvs::neighbors::ball_cover::detail {

namespace {
template <typename T>
__device__ T warp_sum(T v)
{
  auto warp = cooperative_groups::tiled_partition<32>(cooperative_groups::this_thread_block());
  return cooperative_groups::reduce(warp, v, cooperative_groups::plus<T>());
}
constexpr int MAX_COL_Q = 3;

template <typename value_t>
__device__ value_t squared(const value_t& a)
{
  return a * a;
}

template <typename value_idx = std::int64_t,
          typename value_t,
          int tpb = 128,
          typename distance_func>
__global__ void block_rbc_kernel_eps_dense(const value_t* X_reordered,
                                           const value_t* X,
                                           const int64_t n_queries,
                                           const int64_t n_cols,
                                           const value_t* R,
                                           const int64_t m,
                                           const value_t eps,
                                           const int64_t n_landmarks,
                                           const value_idx* R_indptr,
                                           const value_idx* R_1nn_cols,
                                           const value_t* R_1nn_dists,
                                           const value_t* R_radius,
                                           distance_func dfunc,
                                           bool* adj,
                                           value_idx* vd)
{
  constexpr int num_warps = tpb / 32;

  // process 1 query per warp
  const uint32_t lid = (threadIdx.x % 32);

  // this should help the compiler to prevent branches
  const int query_id = __shfl_sync(0xffffffffu, blockIdx.x * num_warps + (threadIdx.x / 32), 0);

  // this is an early out for a full warp
  if (query_id >= n_queries) return;

  value_idx column_count = 0;

  const value_t* x_ptr = X + (n_cols * query_id);
  adj += query_id * m;

  // we omit the sqrt() in the inner distance compute
  const value_t eps2 = eps * eps;

#pragma nounroll
  for (uint32_t cur_k0 = 0; cur_k0 < n_landmarks; cur_k0 += 32) {
    // Pre-compute landmark_dist & triangularization checks for 32 iterations
    const uint32_t lane_k        = cur_k0 + lid;
    const value_t lane_R_dist_sq = lane_k < n_landmarks ? dfunc(x_ptr, R + lane_k * n_cols, n_cols)
                                                        : std::numeric_limits<value_idx>::max();
    const int lane_check         = lane_k < n_landmarks
                                     ? static_cast<int>(lane_R_dist_sq <= squared(eps + R_radius[lane_k]))
                                     : 0;

    int lane_mask = __ballot_sync(0xffffffffu, lane_check);
    if (lane_mask == 0) continue;

    // reverse to use __clz instead of __ffs
    lane_mask = __brev(lane_mask);
    do {
      // look for next k_offset
      const uint32_t k_offset = __clz(lane_mask);

      const uint32_t cur_k = cur_k0 + k_offset;

      // The whole warp should iterate through the elements in the current R
      const value_idx R_start_offset = R_indptr[cur_k];

      // update lane_mask for next iteration - erase bits up to k_offset
      lane_mask &= (0x7fffffff >> k_offset);

      const uint32_t R_size = R_indptr[cur_k + 1] - R_start_offset;

      // we have precomputed the query<->landmark distance
      const value_t cur_R_dist = sqrtf(__shfl_sync(0xffffffffu, lane_R_dist_sq, k_offset));

      const uint32_t limit = (R_size / 32) * 32;
      uint32_t i           = limit + lid;

      // R_1nn_dists are sorted ascendingly for each landmark
      // Iterating backwards, after pruning the first point w.r.t. triangle
      // inequality all subsequent points can be pruned as well
      const value_t* y_ptr = X_reordered + (n_cols * (R_start_offset + i));
      {
        const value_t min_warp_dist =
          limit < R_size ? R_1nn_dists[R_start_offset + limit] : cur_R_dist;
        const value_t dist =
          (i < R_size) ? dfunc(x_ptr, y_ptr, n_cols) : std::numeric_limits<value_idx>::max();
        const bool in_range = (dist <= eps2);
        if (in_range) {
          auto index = R_1nn_cols[R_start_offset + i];
          column_count++;
          adj[index] = true;
        }
        // abort in case subsequent points cannot possibly be in reach
        i *= (cur_R_dist - min_warp_dist <= eps);
      }

      uint32_t i0 = __shfl_sync(0xffffffffu, i, 0);

      while (i0 >= 32) {
        y_ptr -= 32 * n_cols;
        i0 -= 32;
        const value_t min_warp_dist = R_1nn_dists[R_start_offset + i0];
        const value_t dist          = dfunc(x_ptr, y_ptr, n_cols);
        const bool in_range         = (dist <= eps2);
        if (in_range) {
          auto index = R_1nn_cols[R_start_offset + i0 + lid];
          column_count++;
          adj[index] = true;
        }
        // abort in case subsequent points cannot possibly be in reach
        i0 *= (cur_R_dist - min_warp_dist <= eps);
      }
    } while (lane_mask);
  }

  if (vd != nullptr) {
    value_idx row_sum = warp_sum(column_count);
    if (lid == 0) vd[query_id] = row_sum;
  }
}

template <typename value_idx = std::int64_t,
          typename value_t,
          int tpb = 128,
          typename distance_func>
__global__ void block_rbc_kernel_eps_csr_pass(const value_t* X_reordered,
                                              const value_t* X,
                                              const int64_t n_queries,
                                              const int64_t n_cols,
                                              const value_t* R,
                                              const int64_t m,
                                              const value_t eps,
                                              const int64_t n_landmarks,
                                              const value_idx* R_indptr,
                                              const value_idx* R_1nn_cols,
                                              const value_t* R_1nn_dists,
                                              const value_t* R_radius,
                                              distance_func dfunc,
                                              value_idx* adj_ia,
                                              value_idx* adj_ja,
                                              bool write_pass)
{
  constexpr int num_warps = tpb / 32;

  // process 1 query per warp
  const uint32_t lid      = (threadIdx.x % 32);
  const uint32_t lid_mask = (1 << lid) - 1;

  // this should help the compiler to prevent branches
  const int query_id = __shfl_sync(0xffffffffu, blockIdx.x * num_warps + (threadIdx.x / 32), 0);

  // this is an early out for a full warp
  if (query_id >= n_queries) return;

  uint32_t column_index_offset = 0;

  if (write_pass) {
    value_idx offset = adj_ia[query_id];
    // we have no neighbors to fill for this query
    if (offset == adj_ia[query_id + 1]) return;
    adj_ja += offset;
  }

  const value_t* x_ptr = X + (n_cols * query_id);

  // we omit the sqrt() in the inner distance compute
  const value_t eps2 = eps * eps;

#pragma nounroll
  for (uint32_t cur_k0 = 0; cur_k0 < n_landmarks; cur_k0 += 32) {
    // Pre-compute landmark_dist & triangularization checks for 32 iterations
    const uint32_t lane_k        = cur_k0 + lid;
    const value_t lane_R_dist_sq = lane_k < n_landmarks ? dfunc(x_ptr, R + lane_k * n_cols, n_cols)
                                                        : std::numeric_limits<value_idx>::max();
    const int lane_check         = lane_k < n_landmarks
                                     ? static_cast<int>(lane_R_dist_sq <= squared(eps + R_radius[lane_k]))
                                     : 0;

    int lane_mask = __ballot_sync(0xffffffffu, lane_check);
    if (lane_mask == 0) continue;

    // reverse to use __clz instead of __ffs
    lane_mask = __brev(lane_mask);
    do {
      // look for next k_offset
      const uint32_t k_offset = __clz(lane_mask);

      const uint32_t cur_k = cur_k0 + k_offset;

      // The whole warp should iterate through the elements in the current R
      const value_idx R_start_offset = R_indptr[cur_k];

      // update lane_mask for next iteration - erase bits up to k_offset
      lane_mask &= (0x7fffffff >> k_offset);

      const uint32_t R_size = R_indptr[cur_k + 1] - R_start_offset;

      // we have precomputed the query<->landmark distance
      const value_t cur_R_dist = sqrtf(__shfl_sync(0xffffffffu, lane_R_dist_sq, k_offset));

      const uint32_t limit = (R_size / 32) * 32;
      uint32_t i           = limit + lid;

      // R_1nn_dists are sorted ascendingly for each landmark
      // Iterating backwards, after pruning the first point w.r.t. triangle
      // inequality all subsequent points can be pruned as well
      const value_t* y_ptr = X_reordered + (n_cols * (R_start_offset + i));
      {
        const value_t min_warp_dist =
          limit < R_size ? R_1nn_dists[R_start_offset + limit] : cur_R_dist;
        const value_t dist =
          (i < R_size) ? dfunc(x_ptr, y_ptr, n_cols) : std::numeric_limits<value_idx>::max();
        const bool in_range = (dist <= eps2);
        if (write_pass) {
          const int mask = __ballot_sync(0xffffffffu, in_range);
          if (in_range) {
            const uint32_t index   = R_1nn_cols[R_start_offset + i];
            const uint32_t row_pos = __popc(mask & lid_mask);
            adj_ja[row_pos]        = index;
          }
          adj_ja += __popc(mask);
        } else {
          column_index_offset += (in_range);
        }
        // abort in case subsequent points cannot possibly be in reach
        i *= (cur_R_dist - min_warp_dist <= eps);
      }

      uint32_t i0 = __shfl_sync(0xffffffffu, i, 0);

      while (i0 >= 32) {
        y_ptr -= 32 * n_cols;
        i0 -= 32;
        const value_t min_warp_dist = R_1nn_dists[R_start_offset + i0];
        const value_t dist          = dfunc(x_ptr, y_ptr, n_cols);
        const bool in_range         = (dist <= eps2);
        if (write_pass) {
          const int mask = __ballot_sync(0xffffffffu, in_range);
          if (in_range) {
            const uint32_t index   = R_1nn_cols[R_start_offset + i0 + lid];
            const uint32_t row_pos = __popc(mask & lid_mask);
            adj_ja[row_pos]        = index;
          }
          adj_ja += __popc(mask);
        } else {
          column_index_offset += (in_range);
        }
        // abort in case subsequent points cannot possibly be in reach
        i0 *= (cur_R_dist - min_warp_dist <= eps);
      }
    } while (lane_mask);
  }

  if (!write_pass) {
    value_idx row_sum = warp_sum(column_index_offset);
    if (lid == 0) adj_ia[query_id] = row_sum;
  }
}

template <typename value_idx = std::int64_t,
          typename value_t,
          int tpb = 128,
          typename distance_func>
__global__ void __launch_bounds__(tpb)
  block_rbc_kernel_eps_csr_pass_xd(const value_t* __restrict__ X_reordered,
                                   const value_t* __restrict__ X,
                                   const int64_t n_queries,
                                   const int64_t n_cols,
                                   const value_t* __restrict__ R,
                                   const int64_t m,
                                   const value_t eps,
                                   const int64_t n_landmarks,
                                   const value_idx* __restrict__ R_indptr,
                                   const value_idx* __restrict__ R_1nn_cols,
                                   const value_t* __restrict__ R_1nn_dists,
                                   const value_t* __restrict__ R_radius,
                                   distance_func dfunc,
                                   value_idx* __restrict__ adj_ia,
                                   value_idx* __restrict__ adj_ja,
                                   bool write_pass,
                                   int dim)
{
  constexpr int num_warps = tpb / 32;

  // process 1 query per warp
  const uint32_t lid      = (threadIdx.x % 32);
  const uint32_t lid_mask = (1 << lid) - 1;

  // this should help the compiler to prevent branches
  const int query_id = __shfl_sync(0xffffffffu, blockIdx.x * num_warps + (threadIdx.x / 32), 0);

  // this is an early out for a full warp
  if (query_id >= n_queries) return;

  uint32_t column_index_offset = 0;

  if (write_pass) {
    value_idx offset = adj_ia[query_id];
    // we have no neighbors to fill for this query
    if (offset == adj_ia[query_id + 1]) return;
    adj_ja += offset;
  }

  const value_t* x_ptr = X + (dim * query_id);
  value_t local_x_ptr[MAX_COL_Q];
#pragma unroll
  for (uint32_t i = 0; i < dim; ++i) {
    local_x_ptr[i] = x_ptr[i];
  }

  // we omit the sqrt() in the inner distance compute
  const value_t eps2 = eps * eps;

#pragma nounroll
  for (uint32_t cur_k0 = 0; cur_k0 < n_landmarks; cur_k0 += 32) {
    // Pre-compute landmark_dist & triangularization checks for 32 iterations
    const uint32_t lane_k        = cur_k0 + lid;
    const value_t lane_R_dist_sq = lane_k < n_landmarks ? dfunc(local_x_ptr, R + lane_k * dim, dim)
                                                        : std::numeric_limits<value_idx>::max();
    const int lane_check         = lane_k < n_landmarks
                                     ? static_cast<int>(lane_R_dist_sq <= squared(eps + R_radius[lane_k]))
                                     : 0;

    int lane_mask = __ballot_sync(0xffffffffu, lane_check);
    if (lane_mask == 0) continue;

    // reverse to use __clz instead of __ffs
    lane_mask = __brev(lane_mask);
    do {
      // look for next k_offset
      const uint32_t k_offset = __clz(lane_mask);

      const uint32_t cur_k = cur_k0 + k_offset;

      // The whole warp should iterate through the elements in the current R
      const value_idx R_start_offset = R_indptr[cur_k];

      // update lane_mask for next iteration - erase bits up to k_offset
      lane_mask &= (0x7fffffff >> k_offset);

      const uint32_t R_size = R_indptr[cur_k + 1] - R_start_offset;

      // we have precomputed the query<->landmark distance
      const value_t cur_R_dist = sqrtf(__shfl_sync(0xffffffffu, lane_R_dist_sq, k_offset));

      const uint32_t limit = (R_size / 32) * 32;
      uint32_t i           = limit + lid;

      // R_1nn_dists are sorted ascendingly for each landmark
      // Iterating backwards, after pruning the first point w.r.t. triangle
      // inequality all subsequent points can be pruned as well
      const value_t* y_ptr = X_reordered + (dim * (R_start_offset + i));
      {
        const value_t min_warp_dist =
          limit < R_size ? R_1nn_dists[R_start_offset + limit] : cur_R_dist;
        const value_t dist =
          (i < R_size) ? dfunc(local_x_ptr, y_ptr, dim) : std::numeric_limits<value_idx>::max();
        const bool in_range = (dist <= eps2);
        if (write_pass) {
          const int mask = __ballot_sync(0xffffffffu, in_range);
          if (in_range) {
            const uint32_t index   = R_1nn_cols[R_start_offset + i];
            const uint32_t row_pos = __popc(mask & lid_mask);
            adj_ja[row_pos]        = index;
          }
          adj_ja += __popc(mask);
        } else {
          column_index_offset += (in_range);
        }
        // abort in case subsequent points cannot possibly be in reach
        i *= (cur_R_dist - min_warp_dist <= eps);
      }

      uint32_t i0 = __shfl_sync(0xffffffffu, i, 0);

      while (i0 >= 32) {
        y_ptr -= 32 * dim;
        i0 -= 32;
        const value_t min_warp_dist = R_1nn_dists[R_start_offset + i0];
        const value_t dist          = dfunc(local_x_ptr, y_ptr, dim);
        const bool in_range         = (dist <= eps2);
        if (write_pass) {
          const int mask = __ballot_sync(0xffffffffu, in_range);
          if (in_range) {
            const uint32_t index   = R_1nn_cols[R_start_offset + i0 + lid];
            const uint32_t row_pos = __popc(mask & lid_mask);
            adj_ja[row_pos]        = index;
          }
          adj_ja += __popc(mask);
        } else {
          column_index_offset += (in_range);
        }
        // abort in case subsequent points cannot possibly be in reach
        i0 *= (cur_R_dist - min_warp_dist <= eps);
      }
    } while (lane_mask);
  }

  if (!write_pass) {
    value_idx row_sum = warp_sum(column_index_offset);
    if (lid == 0) adj_ia[query_id] = row_sum;
  }
}

template <typename value_idx = std::int64_t,
          typename value_t,
          int tpb = 128,
          typename distance_func>
__global__ void block_rbc_kernel_eps_max_k(const value_t* X_reordered,
                                           const value_t* X,
                                           const int64_t n_queries,
                                           const int64_t n_cols,
                                           const value_t* R,
                                           const int64_t m,
                                           const value_t eps,
                                           const int64_t n_landmarks,
                                           const value_idx* R_indptr,
                                           const value_idx* R_1nn_cols,
                                           const value_t* R_1nn_dists,
                                           const value_t* R_radius,
                                           distance_func dfunc,
                                           value_idx* vd,
                                           int64_t max_k,
                                           value_idx* tmp)
{
  constexpr int num_warps = tpb / 32;

  // process 1 query per warp
  const uint32_t lid      = (threadIdx.x % 32);
  const uint32_t lid_mask = (1 << lid) - 1;

  // this should help the compiler to prevent branches
  const int query_id = __shfl_sync(0xffffffffu, blockIdx.x * num_warps + (threadIdx.x / 32), 0);

  // this is an early out for a full warp
  if (query_id >= n_queries) return;

  value_idx column_count = 0;

  const value_t* x_ptr = X + (n_cols * query_id);
  tmp += query_id * max_k;

  // we omit the sqrt() in the inner distance compute
  const value_t eps2 = eps * eps;

#pragma nounroll
  for (uint32_t cur_k0 = 0; cur_k0 < n_landmarks; cur_k0 += 32) {
    // Pre-compute landmark_dist & triangularization checks for 32 iterations
    const uint32_t lane_k        = cur_k0 + lid;
    const value_t lane_R_dist_sq = lane_k < n_landmarks ? dfunc(x_ptr, R + lane_k * n_cols, n_cols)
                                                        : std::numeric_limits<value_idx>::max();
    const int lane_check         = lane_k < n_landmarks
                                     ? static_cast<int>(lane_R_dist_sq <= squared(eps + R_radius[lane_k]))
                                     : 0;

    int lane_mask = __ballot_sync(0xffffffffu, lane_check);
    if (lane_mask == 0) continue;

    // reverse to use __clz instead of __ffs
    lane_mask = __brev(lane_mask);
    do {
      // look for next k_offset
      const uint32_t k_offset = __clz(lane_mask);

      const uint32_t cur_k = cur_k0 + k_offset;

      // The whole warp should iterate through the elements in the current R
      const value_idx R_start_offset = R_indptr[cur_k];

      // update lane_mask for next iteration - erase bits up to k_offset
      lane_mask &= (0x7fffffff >> k_offset);

      const uint32_t R_size = R_indptr[cur_k + 1] - R_start_offset;

      // we have precomputed the query<->landmark distance
      const value_t cur_R_dist = sqrtf(__shfl_sync(0xffffffffu, lane_R_dist_sq, k_offset));

      const uint32_t limit = (R_size / 32) * 32;
      uint32_t i           = limit + lid;

      // R_1nn_dists are sorted ascendingly for each landmark
      // Iterating backwards, after pruning the first point w.r.t. triangle
      // inequality all subsequent points can be pruned as well
      const value_t* y_ptr = X_reordered + (n_cols * (R_start_offset + i));
      {
        const value_t min_warp_dist =
          limit < R_size ? R_1nn_dists[R_start_offset + limit] : cur_R_dist;
        const value_t dist =
          (i < R_size) ? dfunc(x_ptr, y_ptr, n_cols) : std::numeric_limits<value_idx>::max();
        const bool in_range = (dist <= eps2);
        const int mask      = __ballot_sync(0xffffffffu, in_range);
        if (in_range) {
          auto row_pos = column_count + __popc(mask & lid_mask);
          // we still continue to look for more hits to return valid vd
          if (row_pos < max_k) {
            auto index   = R_1nn_cols[R_start_offset + i];
            tmp[row_pos] = index;
          }
        }
        column_count += __popc(mask);
        // abort in case subsequent points cannot possibly be in reach
        i *= (cur_R_dist - min_warp_dist <= eps);
      }

      uint32_t i0 = __shfl_sync(0xffffffffu, i, 0);

      while (i0 >= 32) {
        y_ptr -= 32 * n_cols;
        i0 -= 32;
        const value_t min_warp_dist = R_1nn_dists[R_start_offset + i0];
        const value_t dist          = dfunc(x_ptr, y_ptr, n_cols);
        const bool in_range         = (dist <= eps2);
        const int mask              = __ballot_sync(0xffffffffu, in_range);
        if (in_range) {
          auto row_pos = column_count + __popc(mask & lid_mask);
          // we still continue to look for more hits to return valid vd
          if (row_pos < max_k) {
            auto index   = R_1nn_cols[R_start_offset + i0 + lid];
            tmp[row_pos] = index;
          }
        }
        column_count += __popc(mask);
        // abort in case subsequent points cannot possibly be in reach
        i0 *= (cur_R_dist - min_warp_dist <= eps);
      }
    } while (lane_mask);
  }

  if (lid == 0) vd[query_id] = column_count;
}

template <typename value_idx = std::int64_t, int tpb = 128>
__global__ void block_rbc_kernel_eps_max_k_copy(const int64_t max_k,
                                                const value_idx* adj_ia,
                                                const value_idx* tmp,
                                                value_idx* adj_ja)
{
  int64_t offset = blockIdx.x * max_k;

  int64_t row_idx       = blockIdx.x;
  int64_t col_start_idx = adj_ia[row_idx];
  int64_t num_cols      = adj_ia[row_idx + 1] - col_start_idx;

  int64_t limit = (num_cols / 32) * 32;
  int64_t i     = threadIdx.x;
  for (; i < limit; i += tpb) {
    adj_ja[col_start_idx + i] = tmp[offset + i];
  }
  if (i < num_cols) { adj_ja[col_start_idx + i] = tmp[offset + i]; }
}

}  // namespace
void launch_dense(eps_inputs x, bool* adj, int64_t* vd, cudaStream_t stream)
{
  block_rbc_kernel_eps_dense<int64_t, float, 64>
    <<<x.rows, 64, 0, stream>>>(x.reordered,
                                x.query,
                                x.rows,
                                x.cols,
                                x.landmarks,
                                x.m,
                                x.eps,
                                x.n_landmarks,
                                x.indptr,
                                x.indices,
                                x.distances,
                                x.radii,
                                EuclideanSqFunc<float, int64_t>{},
                                adj,
                                vd);
}

void launch_csr(eps_inputs x, int64_t* offsets, int64_t* indices, cudaStream_t stream)
{
  if (x.cols == 2 || x.cols == 3) {
    block_rbc_kernel_eps_csr_pass_xd<int64_t, float, 64>
      <<<(x.rows + 1) / 2, 64, 0, stream>>>(x.reordered,
                                            x.query,
                                            x.rows,
                                            x.cols,
                                            x.landmarks,
                                            x.m,
                                            x.eps,
                                            x.n_landmarks,
                                            x.indptr,
                                            x.indices,
                                            x.distances,
                                            x.radii,
                                            EuclideanSqFunc<float, int64_t>{},
                                            offsets,
                                            indices,
                                            indices != nullptr,
                                            x.cols);
  } else {
    block_rbc_kernel_eps_csr_pass<int64_t, float, 64>
      <<<(x.rows + 1) / 2, 64, 0, stream>>>(x.reordered,
                                            x.query,
                                            x.rows,
                                            x.cols,
                                            x.landmarks,
                                            x.m,
                                            x.eps,
                                            x.n_landmarks,
                                            x.indptr,
                                            x.indices,
                                            x.distances,
                                            x.radii,
                                            EuclideanSqFunc<float, int64_t>{},
                                            offsets,
                                            indices,
                                            indices != nullptr);
  }
}

void launch_max_k(eps_inputs x, int64_t* vd, int64_t max_k, int64_t* temp, cudaStream_t stream)
{
  block_rbc_kernel_eps_max_k<int64_t, float, 64>
    <<<(x.rows + 1) / 2, 64, 0, stream>>>(x.reordered,
                                          x.query,
                                          x.rows,
                                          x.cols,
                                          x.landmarks,
                                          x.m,
                                          x.eps,
                                          x.n_landmarks,
                                          x.indptr,
                                          x.indices,
                                          x.distances,
                                          x.radii,
                                          EuclideanSqFunc<float, int64_t>{},
                                          vd,
                                          max_k,
                                          temp);
}

void launch_max_k_copy(int64_t rows,
                       int64_t max_k,
                       int64_t* offsets,
                       int64_t* temp,
                       int64_t* indices,
                       cudaStream_t stream)
{
  block_rbc_kernel_eps_max_k_copy<int64_t, 32>
    <<<rows, 32, 0, stream>>>(max_k, offsets, temp, indices);
}

}  // namespace cuvs::neighbors::ball_cover::detail

namespace cuvs::neighbors::cagra::detail {

namespace {

template <typename IdxT>
inline constexpr IdxT kInvalidNeighborSentinel = IdxT(-1);

template <typename T, typename MathT>
__global__ void kern_reconstruct_vpq_queries(const uint8_t* encoded_data,
                                             uint32_t encoded_row_len,
                                             const MathT* vq_codebook,
                                             const MathT* pq_codebook,
                                             uint32_t dim,
                                             uint32_t pq_len,
                                             uint64_t offset,
                                             uint32_t batch_size,
                                             uint32_t output_ld,
                                             T* output)
{
  const uint64_t batch_idx = blockIdx.x;
  if (batch_idx >= batch_size) return;
  const uint64_t vec_idx       = offset + batch_idx;
  const uint8_t* vec_data      = encoded_data + vec_idx * encoded_row_len;
  const uint32_t vq_code       = *reinterpret_cast<const uint32_t*>(vec_data);
  const uint8_t* pq_codes      = vec_data + sizeof(uint32_t);
  const MathT* vq_centroid_ptr = vq_codebook + static_cast<uint64_t>(vq_code) * dim;

  for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    uint32_t j = d / pq_len;
    uint32_t k = d % pq_len;
    float val  = static_cast<float>(vq_centroid_ptr[d]) +
                static_cast<float>(pq_codebook[static_cast<uint32_t>(pq_codes[j]) * pq_len + k]);
    output[batch_idx * output_ld + d] = static_cast<T>(val);
  }
}

template <typename GraphIdxT, typename IdxT>
__global__ void ace_adjust_sub_graph_ids_disk_kernel(const GraphIdxT* sub_search_graph,
                                                     IdxT* adjusted_search_graph,
                                                     size_t graph_edges,
                                                     size_t core_sub_dataset_size,
                                                     IdxT core_partition_offset,
                                                     const IdxT* augmented_reordered_ids)
{
  const size_t edge_id = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (edge_id >= graph_edges) { return; }

  const GraphIdxT neighbor = sub_search_graph[edge_id];
  if (neighbor == kInvalidNeighborSentinel<GraphIdxT>) {
    adjusted_search_graph[edge_id] = kInvalidNeighborSentinel<IdxT>;
  } else if (static_cast<size_t>(neighbor) < core_sub_dataset_size) {
    adjusted_search_graph[edge_id] = static_cast<IdxT>(neighbor) + core_partition_offset;
  } else {
    adjusted_search_graph[edge_id] =
      augmented_reordered_ids[static_cast<size_t>(neighbor) - core_sub_dataset_size];
  }
}

template <typename ValueT>
__device__ void write_unaligned_value(uint8_t* output, ValueT value)
{
  auto const* bytes = reinterpret_cast<uint8_t const*>(&value);
#pragma unroll
  for (size_t i = 0; i < sizeof(ValueT); ++i) {
    output[i] = bytes[i];
  }
}

template <typename T, typename IdxT, typename GraphT>
__global__ void pack_hnswlib_rows(uint8_t* output,
                                  size_t row_size,
                                  GraphT const* graph,
                                  T const* dataset,
                                  size_t first_row,
                                  size_t rows,
                                  uint32_t graph_degree,
                                  uint32_t dim,
                                  int64_t dataset_stride)
{
  auto const warps_per_block = blockDim.x / warpSize;
  auto const warp            = threadIdx.x / warpSize;
  auto const lane            = threadIdx.x % warpSize;
  auto const batch_row       = blockIdx.x * warps_per_block + warp;
  if (batch_row >= rows) { return; }

  auto const row   = first_row + batch_row;
  auto* row_output = output + batch_row * row_size;

  auto const graph_offset = sizeof(int);
  uint32_t first_invalid  = graph_degree;
  for (size_t col = lane; col < graph_degree; col += warpSize) {
    auto const neighbor = graph[row * static_cast<size_t>(graph_degree) + col];
    if (neighbor == kInvalidNeighborSentinel<GraphT>) {
      first_invalid = min(first_invalid, static_cast<uint32_t>(col));
    }
    write_unaligned_value(row_output + graph_offset + col * sizeof(IdxT),
                          static_cast<IdxT>(neighbor));
  }
  auto warp_tile = cooperative_groups::tiled_partition<32>(cooperative_groups::this_thread_block());
  first_invalid =
    cooperative_groups::reduce(warp_tile, first_invalid, cooperative_groups::less<uint32_t>());

  if (lane == 0) {
    write_unaligned_value(row_output, static_cast<int>(first_invalid));
    auto const label_offset = sizeof(int) + graph_degree * sizeof(IdxT) + dim * sizeof(T);
    write_unaligned_value(row_output + label_offset, row);
  }

  auto const dataset_offset = graph_offset + graph_degree * sizeof(IdxT);
  for (size_t col = lane; col < dim; col += warpSize) {
    write_unaligned_value(row_output + dataset_offset + col * sizeof(T),
                          dataset[row * static_cast<size_t>(dataset_stride) + col]);
  }
}

}  // namespace

template <typename T, typename MathT>
CUVS_EXPORT cudaError_t launch_reconstruct_vpq_queries_kernel(cudaStream_t stream,
                                                              const uint8_t* encoded_data,
                                                              uint32_t encoded_row_len,
                                                              const MathT* vq_codebook,
                                                              const MathT* pq_codebook,
                                                              uint32_t dim,
                                                              uint32_t pq_len,
                                                              uint64_t offset,
                                                              uint32_t batch_size,
                                                              uint32_t output_ld,
                                                              T* output)
{
  if (batch_size == 0 || dim == 0) { return cudaSuccess; }
  const uint32_t threads = std::min(dim, 256u);
  kern_reconstruct_vpq_queries<T, MathT><<<batch_size, threads, 0, stream>>>(encoded_data,
                                                                             encoded_row_len,
                                                                             vq_codebook,
                                                                             pq_codebook,
                                                                             dim,
                                                                             pq_len,
                                                                             offset,
                                                                             batch_size,
                                                                             output_ld,
                                                                             output);
  return cudaPeekAtLastError();
}

#define CUVS_INST_RECONSTRUCT_VPQ(T)                                                              \
  template CUVS_EXPORT cudaError_t launch_reconstruct_vpq_queries_kernel<T, half>(cudaStream_t,   \
                                                                                  const uint8_t*, \
                                                                                  uint32_t,       \
                                                                                  const half*,    \
                                                                                  const half*,    \
                                                                                  uint32_t,       \
                                                                                  uint32_t,       \
                                                                                  uint64_t,       \
                                                                                  uint32_t,       \
                                                                                  uint32_t,       \
                                                                                  T*);

CUVS_INST_RECONSTRUCT_VPQ(float);
CUVS_INST_RECONSTRUCT_VPQ(half);
CUVS_INST_RECONSTRUCT_VPQ(int8_t);
CUVS_INST_RECONSTRUCT_VPQ(uint8_t);

#undef CUVS_INST_RECONSTRUCT_VPQ

CUVS_EXPORT cudaError_t
launch_ace_adjust_sub_graph_ids_disk(cudaStream_t stream,
                                     const uint32_t* sub_search_graph,
                                     uint32_t* adjusted_search_graph,
                                     size_t graph_edges,
                                     size_t core_sub_dataset_size,
                                     uint32_t core_partition_offset,
                                     const uint32_t* augmented_reordered_ids)
{
  if (graph_edges == 0) { return cudaSuccess; }
  constexpr uint32_t block_size = 256;
  const uint32_t grid_size = static_cast<uint32_t>((graph_edges + block_size - 1) / block_size);
  ace_adjust_sub_graph_ids_disk_kernel<uint32_t, uint32_t>
    <<<grid_size, block_size, 0, stream>>>(sub_search_graph,
                                           adjusted_search_graph,
                                           graph_edges,
                                           core_sub_dataset_size,
                                           core_partition_offset,
                                           augmented_reordered_ids);
  return cudaPeekAtLastError();
}

template <typename T, typename IdxT, typename GraphT>
CUVS_EXPORT cudaError_t launch_pack_hnswlib_rows(cudaStream_t stream,
                                                 uint8_t* output,
                                                 size_t row_size,
                                                 GraphT const* graph,
                                                 T const* dataset,
                                                 size_t first_row,
                                                 size_t rows,
                                                 uint32_t graph_degree,
                                                 uint32_t dim,
                                                 int64_t dataset_stride)
{
  if (rows == 0) { return cudaSuccess; }
  constexpr int block_size      = 256;
  constexpr int warps_per_block = block_size / 32;
  const size_t blocks           = (rows + warps_per_block - 1) / warps_per_block;
  pack_hnswlib_rows<T, IdxT, GraphT><<<static_cast<unsigned int>(blocks), block_size, 0, stream>>>(
    output, row_size, graph, dataset, first_row, rows, graph_degree, dim, dataset_stride);
  return cudaPeekAtLastError();
}

#define CUVS_INST_PACK_HNSWLIB_ROWS(T)                                              \
  template CUVS_EXPORT cudaError_t launch_pack_hnswlib_rows<T, uint32_t, uint32_t>( \
    cudaStream_t,                                                                   \
    uint8_t*,                                                                       \
    size_t,                                                                         \
    uint32_t const*,                                                                \
    T const*,                                                                       \
    size_t,                                                                         \
    size_t,                                                                         \
    uint32_t,                                                                       \
    uint32_t,                                                                       \
    int64_t);

CUVS_INST_PACK_HNSWLIB_ROWS(float);
CUVS_INST_PACK_HNSWLIB_ROWS(half);
CUVS_INST_PACK_HNSWLIB_ROWS(int8_t);
CUVS_INST_PACK_HNSWLIB_ROWS(uint8_t);

#undef CUVS_INST_PACK_HNSWLIB_ROWS

}  // namespace cuvs::neighbors::cagra::detail

namespace cuvs::neighbors::nn_descent::detail {

namespace {

constexpr int kWarpSize = 32;

__global__ void add_rev_edges_int_kernel(const int* graph,
                                         int* rev_graph,
                                         int num_samples,
                                         int2* list_sizes)
{
  const size_t list_id = blockIdx.x;
  const int2 list_size = list_sizes[list_id];

  for (int idx = threadIdx.x; idx < list_size.x; idx += blockDim.x) {
    const int rev_list_id = graph[list_id * num_samples + idx];
    if (rev_list_id == std::numeric_limits<int>::max()) { continue; }
    const int idx_in_rev_list = atomicAdd(&list_sizes[rev_list_id].y, 1);
    if (idx_in_rev_list >= num_samples) {
      atomicExch(&list_sizes[rev_list_id].y, num_samples);
    } else {
      rev_graph[static_cast<size_t>(rev_list_id) * num_samples + idx_in_rev_list] =
        static_cast<int>(list_id);
    }
  }
}

inline void check_nnd_cuda(cudaError_t err)
{
#ifndef __CUDA_ARCH__
  RAFT_CUDA_TRY(err);
#else
  (void)err;
#endif
}

}  // namespace

CUVS_EXPORT void launch_add_rev_edges_int(cudaStream_t stream,
                                          size_t nrow,
                                          const int* graph,
                                          int* rev_graph,
                                          int num_samples,
                                          int2* list_sizes)
{
  if (nrow == 0) { return; }
  add_rev_edges_int_kernel<<<nrow, kWarpSize, 0, stream>>>(
    graph, rev_graph, num_samples, list_sizes);
  check_nnd_cuda(cudaPeekAtLastError());
}

}  // namespace cuvs::neighbors::nn_descent::detail
