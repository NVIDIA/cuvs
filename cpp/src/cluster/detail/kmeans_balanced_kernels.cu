/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "kmeans_balanced_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::cluster::kmeans::detail {
namespace {

template <int DataKind>
struct DataLoader {
  using SumsT = float;
  static __device__ __forceinline__ float load(const void* base, int64_t idx)
  {
    if constexpr (DataKind == 0) {
      return static_cast<const float*>(base)[idx];
    } else if constexpr (DataKind == 2) {
      return __half2float(static_cast<const half*>(base)[idx]);
    } else if constexpr (DataKind == 3) {
      return static_cast<float>(static_cast<const int8_t*>(base)[idx]) * (1.0f / 128.0f);
    } else if constexpr (DataKind == 4) {
      return static_cast<float>(static_cast<const uint8_t*>(base)[idx]) * (1.0f / 256.0f);
    } else {
      const uint8_t byte = static_cast<const uint8_t*>(base)[idx >> 3];
      return ((byte >> (idx & 7)) & 1u) ? 1.0f : -1.0f;
    }
  }
};

template <int DataKind>
__launch_bounds__(128) __global__
  void adjust_centers_random_donor_f32_kernel(float* __restrict__ centers,
                                              int64_t n_clusters,
                                              int64_t dim,
                                              const void* __restrict__ dataset,
                                              int64_t n_rows,
                                              const uint32_t* __restrict__ labels,
                                              const void* __restrict__ cluster_sizes,
                                              bool sizes_u64,
                                              float lower_threshold,
                                              int64_t average,
                                              float centroid_offset,
                                              int64_t seed,
                                              int64_t stride,
                                              int64_t* __restrict__ update_count)
{
  auto load_size = [&](int64_t c) -> int64_t {
    if (sizes_u64) {
      return static_cast<int64_t>(static_cast<const unsigned long long*>(cluster_sizes)[c]);
    }
    return static_cast<int64_t>(static_cast<const uint32_t*>(cluster_sizes)[c]);
  };
  const int64_t receiver_cluster = threadIdx.y + 4LL * static_cast<int64_t>(blockIdx.x);
  if (receiver_cluster >= n_clusters) { return; }
  const int64_t receiver_size = load_size(receiver_cluster);
  if (static_cast<float>(receiver_size) >= lower_threshold) { return; }

  int64_t i = n_rows;
  int64_t j = threadIdx.x;
  if (j == 0) {
    int64_t attempt = 0;
    do {
      const int64_t counter   = attempt * stride + receiver_cluster;
      const int64_t candidate = (seed * (counter + 1)) % n_rows;
      const int64_t donor_sz  = load_size(static_cast<int64_t>(labels[candidate]));
      if (donor_sz >= average && static_cast<float>(donor_sz) >= lower_threshold) { i = candidate; }
      ++attempt;
    } while (i >= n_rows && attempt < n_rows);
  }
  i = __shfl_sync(0xffffffffu, i, 0);
  if (i >= n_rows) { return; }

  const int64_t donor_cluster = static_cast<int64_t>(labels[i]);
  if (j == 0) { atomicAdd(reinterpret_cast<unsigned long long*>(update_count), 1ULL); }

  for (; j < dim; j += 32) {
    const float donor_center = centers[j + dim * donor_cluster];
    const float donor_point  = DataLoader<DataKind>::load(dataset, j + dim * i);
    centers[j + dim * receiver_cluster] =
      donor_center + centroid_offset * (donor_point - donor_center);
  }
}

template <int DataKind>
__launch_bounds__(128) __global__
  void adjust_centers_paired_f32_kernel(float* __restrict__ centers,
                                        int64_t n_pairs,
                                        int64_t dim,
                                        const void* __restrict__ dataset,
                                        int64_t n_rows,
                                        const uint32_t* __restrict__ labels,
                                        const int64_t* __restrict__ receiver_clusters,
                                        const int64_t* __restrict__ donor_clusters,
                                        float centroid_offset,
                                        int64_t seed,
                                        int64_t* __restrict__ update_count)
{
  const int64_t pair_id = threadIdx.y + 4LL * static_cast<int64_t>(blockIdx.x);
  if (pair_id >= n_pairs) { return; }

  const int64_t receiver_cluster = receiver_clusters[pair_id];
  const int64_t donor_cluster    = donor_clusters[pair_id];
  int64_t i                      = n_rows;
  int64_t j                      = threadIdx.x;
  for (int64_t attempt = 0; attempt < n_rows; attempt += 32) {
    const int64_t candidate = (seed * (attempt + j + 1) + pair_id) % n_rows;
    const bool found        = static_cast<int64_t>(labels[candidate]) == donor_cluster;
    const unsigned mask     = __ballot_sync(0xffffffffu, found);
    if (mask != 0u) {
      const int source_lane = __ffs(mask) - 1;
      i                     = __shfl_sync(0xffffffffu, found ? candidate : n_rows, source_lane);
      if (j == source_lane) {
        atomicAdd(reinterpret_cast<unsigned long long*>(update_count), 1ULL);
      }
      break;
    }
  }
  if (i >= n_rows) { return; }

  for (; j < dim; j += 32) {
    const float donor_center = centers[j + dim * donor_cluster];
    const float donor_point  = DataLoader<DataKind>::load(dataset, j + dim * i);
    centers[j + dim * receiver_cluster] =
      donor_center + centroid_offset * (donor_point - donor_center);
  }
}

}  // namespace

void launch_adjust_centers_random_donor_f32(int data_kind,
                                            float* centers,
                                            int64_t n_clusters,
                                            int64_t dim,
                                            const void* dataset,
                                            int64_t n_rows,
                                            const uint32_t* labels,
                                            const void* cluster_sizes,
                                            bool sizes_u64,
                                            float lower_threshold,
                                            int64_t average,
                                            float centroid_offset,
                                            int64_t seed,
                                            int64_t stride,
                                            int64_t* update_count,
                                            cudaStream_t stream)
{
  if (n_clusters <= 0) { return; }
  const dim3 block(32, 4, 1);
  const dim3 grid(static_cast<uint32_t>((n_clusters + 3) / 4), 1, 1);
#define DISPATCH_RD(K)                                                                     \
  case K:                                                                                  \
    adjust_centers_random_donor_f32_kernel<K><<<grid, block, 0, stream>>>(centers,         \
                                                                          n_clusters,      \
                                                                          dim,             \
                                                                          dataset,         \
                                                                          n_rows,          \
                                                                          labels,          \
                                                                          cluster_sizes,   \
                                                                          sizes_u64,       \
                                                                          lower_threshold, \
                                                                          average,         \
                                                                          centroid_offset, \
                                                                          seed,            \
                                                                          stride,          \
                                                                          update_count);   \
    break;
  switch (data_kind) {
    DISPATCH_RD(0)
    DISPATCH_RD(2)
    DISPATCH_RD(3)
    DISPATCH_RD(4)
    DISPATCH_RD(5)
  }
#undef DISPATCH_RD
}

void launch_adjust_centers_paired_f32(int data_kind,
                                      float* centers,
                                      int64_t n_pairs,
                                      int64_t dim,
                                      const void* dataset,
                                      int64_t n_rows,
                                      const uint32_t* labels,
                                      const int64_t* receiver_clusters,
                                      const int64_t* donor_clusters,
                                      float centroid_offset,
                                      int64_t seed,
                                      int64_t* update_count,
                                      cudaStream_t stream)
{
  if (n_pairs <= 0) { return; }
  const dim3 block(32, 4, 1);
  const dim3 grid(static_cast<uint32_t>((n_pairs + 3) / 4), 1, 1);
#define DISPATCH_PR(K)                                                                 \
  case K:                                                                              \
    adjust_centers_paired_f32_kernel<K><<<grid, block, 0, stream>>>(centers,           \
                                                                    n_pairs,           \
                                                                    dim,               \
                                                                    dataset,           \
                                                                    n_rows,            \
                                                                    labels,            \
                                                                    receiver_clusters, \
                                                                    donor_clusters,    \
                                                                    centroid_offset,   \
                                                                    seed,              \
                                                                    update_count);     \
    break;
  switch (data_kind) {
    DISPATCH_PR(0)
    DISPATCH_PR(2)
    DISPATCH_PR(3)
    DISPATCH_PR(4)
    DISPATCH_PR(5)
  }
#undef DISPATCH_PR
}

}  // namespace cuvs::cluster::kmeans::detail
