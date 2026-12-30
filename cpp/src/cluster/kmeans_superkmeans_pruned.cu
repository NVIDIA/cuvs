/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "detail/superkmeans_pruned.hpp"

#include "../distance/pruned_top_1_nn.cuh"

#include <raft/util/cudart_utils.hpp>

#include <cub/device/device_reduce.cuh>
#include <cuda/iterator>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/for_each.h>
#include <thrust/tabulate.h>
#include <thrust/transform.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace cuvs::cluster::kmeans::detail::superkmeans {

namespace pruned_nn = cuvs::distance::detail::pruned_nn;

static_assert(kPrunedAlignment == pruned_nn::kAlignment);
static_assert(kPrunedFilterCopyDim == pruned_nn::kFilterCopyDim);
static_assert(kPrunedMaxPairRows == pruned_nn::kMaxPairRows);

bool pruned_is_available(int64_t dim) { return cuvs::distance::is_pruned_top_1_nn_available(dim); }

int64_t pruned_filter_tile_m()
{
#if CUVS_CUTILE_ENABLED
  if (const auto tile = pruned_nn::filter_tile(); tile) { return tile->tile_m; }
#endif
  return 0;
}

template <typename T>
std::size_t pruned_workspace_size(int64_t n_rows, int64_t row_batch_size)
{
  return cuvs::distance::pruned_top_1_nn_workspace_size<T, half>(n_rows, row_batch_size);
}

template <typename T>
void pruned_squared_norms_half(
  const raft::resources& handle, const T* data, int64_t n_rows, int64_t dim, float* norms_out)
{
  pruned_nn::squared_norms<half>(handle, data, n_rows, dim, pruned_nn::kPartialDim, norms_out);
}

template <typename T>
void pruned_distance_to_assigned(const raft::resources& handle,
                                 const T* X,
                                 int64_t n_rows,
                                 const float* centroids,
                                 int64_t dim,
                                 const uint32_t* labels,
                                 float* dist_out)
{
  pruned_nn::distance_to_assigned(handle, X, n_rows, centroids, dim, labels, dist_out);
}

template <typename T>
void pruned_assign_top_1_nn(const raft::resources& handle,
                            uint32_t* labels,
                            const T* X,
                            const T* kernel_centroids,
                            const half* filter_centroids,
                            const float* row_norms,
                            const float* centroid_norms,
                            int64_t n_rows,
                            int64_t n_clusters,
                            int64_t dim,
                            int64_t row_batch_size,
                            char* workspace,
                            std::size_t workspace_size)
{
  cuvs::distance::pruned_top_1_nn<T>(handle,
                                     {labels, nullptr},
                                     X,
                                     kernel_centroids,
                                     filter_centroids,
                                     row_norms,
                                     centroid_norms,
                                     n_rows,
                                     n_clusters,
                                     dim,
                                     row_batch_size,
                                     workspace,
                                     workspace_size);
}

void launch_update_nonempty_centroids(float* centroids,
                                      const float* new_centroids,
                                      const uint32_t* cluster_sizes,
                                      int64_t n_clusters,
                                      int64_t dim,
                                      cudaStream_t stream)
{
  const int64_t total = n_clusters * dim;
  if (total <= 0) { return; }
  thrust::for_each(rmm::exec_policy_nosync(stream),
                   cuda::counting_iterator<int64_t>(0),
                   cuda::counting_iterator<int64_t>(total),
                   [centroids, new_centroids, cluster_sizes, dim] __device__(int64_t i) {
                     if (cluster_sizes[i / dim] > 0u) { centroids[i] = new_centroids[i]; }
                   });
}

void launch_copy_centroid_prefix_to_half(const float* centroids,
                                         half* filter_centroids,
                                         int64_t n_clusters,
                                         int64_t dim,
                                         int64_t filter_dim,
                                         bool copy_prefix,
                                         cudaStream_t stream)
{
  const int64_t total = n_clusters * filter_dim;
  if (total <= 0) { return; }
  thrust::tabulate(rmm::exec_policy_nosync(stream),
                   filter_centroids,
                   filter_centroids + total,
                   [centroids, dim, filter_dim, copy_prefix] __device__(int64_t i) -> half {
                     const int64_t offset =
                       copy_prefix ? (i / filter_dim) * dim + (i % filter_dim) : i;
                     return __float2half(centroids[offset]);
                   });
}

void launch_cast_half_to_float(const half* src, float* dst, int64_t n, cudaStream_t stream)
{
  if (n <= 0) { return; }
  thrust::transform(
    rmm::exec_policy_nosync(stream), src, src + n, dst, [] __device__(half x) -> float {
      return __half2float(x);
    });
}

void launch_sum_f32_to_scalar(const float* in, int64_t n, float* out_scalar, cudaStream_t stream)
{
  if (n <= 0) {
    RAFT_CUDA_TRY(cudaMemsetAsync(out_scalar, 0, sizeof(float), stream));
    return;
  }
  size_t ws_bytes = 0;
  RAFT_CUDA_TRY(cub::DeviceReduce::Sum(nullptr, ws_bytes, in, out_scalar, n, stream));
  rmm::device_uvector<char> ws(ws_bytes, stream);
  RAFT_CUDA_TRY(cub::DeviceReduce::Sum(ws.data(), ws_bytes, in, out_scalar, n, stream));
}

template std::size_t pruned_workspace_size<float>(int64_t, int64_t);
template std::size_t pruned_workspace_size<half>(int64_t, int64_t);
template void pruned_squared_norms_half<float>(
  const raft::resources&, const float*, int64_t, int64_t, float*);
template void pruned_squared_norms_half<half>(
  const raft::resources&, const half*, int64_t, int64_t, float*);
template void pruned_distance_to_assigned<float>(
  const raft::resources&, const float*, int64_t, const float*, int64_t, const uint32_t*, float*);
template void pruned_distance_to_assigned<half>(
  const raft::resources&, const half*, int64_t, const float*, int64_t, const uint32_t*, float*);
template void pruned_assign_top_1_nn<float>(const raft::resources&,
                                            uint32_t*,
                                            const float*,
                                            const float*,
                                            const half*,
                                            const float*,
                                            const float*,
                                            int64_t,
                                            int64_t,
                                            int64_t,
                                            int64_t,
                                            char*,
                                            std::size_t);
template void pruned_assign_top_1_nn<half>(const raft::resources&,
                                           uint32_t*,
                                           const half*,
                                           const half*,
                                           const half*,
                                           const float*,
                                           const float*,
                                           int64_t,
                                           int64_t,
                                           int64_t,
                                           int64_t,
                                           char*,
                                           std::size_t);

}  // namespace cuvs::cluster::kmeans::detail::superkmeans
