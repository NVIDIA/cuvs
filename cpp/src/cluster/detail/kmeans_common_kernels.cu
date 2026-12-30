/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "kmeans_common_kernels.hpp"

#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/random/rng.cuh>
#include <raft/util/cudart_utils.hpp>

#include <cub/device/device_reduce.cuh>
#include <cub/device/device_select.cuh>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda_runtime.h>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/for_each.h>
#include <thrust/tabulate.h>
#include <thrust/transform.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::cluster::kmeans::detail {
namespace {

template <typename T>
struct weighted_dist_op {
  const char* dist_base;
  std::ptrdiff_t dist_stride;
  const T* weights;
  bool square_dist;

  __device__ __forceinline__ T operator()(int64_t i) const
  {
    T d = *reinterpret_cast<const T*>(dist_base + i * dist_stride);
    if (square_dist) { d *= d; }
    return (weights != nullptr) ? (d * weights[i]) : d;
  }
};

template <typename T>
struct sqdiff_op {
  const T* a;
  const T* b;

  __device__ __forceinline__ T operator()(int64_t i) const
  {
    const T diff = a[i] - b[i];
    return diff * diff;
  }
};

template <typename T>
struct sampling_select_op {
  const T* min_dist;
  const T* rnd;
  const uint8_t* flag;
  T cluster_cost;
  double oversampling_factor;
  int64_t n_clusters;

  __device__ __forceinline__ bool operator()(int64_t idx) const
  {
    const T prob_x =
      static_cast<T>((oversampling_factor * n_clusters * min_dist[idx]) / cluster_cost);
    return (!flag[idx]) && (prob_x > rnd[idx]);
  }
};

template <typename T>
void launch_reduce_weighted_dist_impl(const char* dist_base,
                                      std::ptrdiff_t dist_stride_bytes,
                                      const T* weights,
                                      bool square_distance,
                                      int64_t n,
                                      T* out_scalar,
                                      cudaStream_t stream)
{
  if (n <= 0) {
    RAFT_CUDA_TRY(cudaMemsetAsync(out_scalar, 0, sizeof(T), stream));
    return;
  }
  auto iter = cuda::transform_iterator(
    cuda::counting_iterator<int64_t>(0),
    weighted_dist_op<T>{dist_base, dist_stride_bytes, weights, square_distance});
  size_t ws_bytes = 0;
  RAFT_CUDA_TRY(cub::DeviceReduce::Sum(nullptr, ws_bytes, iter, out_scalar, n, stream));
  rmm::device_uvector<char> ws(ws_bytes, stream);
  RAFT_CUDA_TRY(cub::DeviceReduce::Sum(ws.data(), ws_bytes, iter, out_scalar, n, stream));
}

template <typename T>
void launch_sqdiff_sum_impl(const T* a, const T* b, int64_t n, T* out_scalar, cudaStream_t stream)
{
  if (n <= 0) {
    RAFT_CUDA_TRY(cudaMemsetAsync(out_scalar, 0, sizeof(T), stream));
    return;
  }
  auto iter = cuda::transform_iterator(cuda::counting_iterator<int64_t>(0), sqdiff_op<T>{a, b});
  size_t ws_bytes = 0;
  RAFT_CUDA_TRY(cub::DeviceReduce::Sum(nullptr, ws_bytes, iter, out_scalar, n, stream));
  rmm::device_uvector<char> ws(ws_bytes, stream);
  RAFT_CUDA_TRY(cub::DeviceReduce::Sum(ws.data(), ws_bytes, iter, out_scalar, n, stream));
}

template <typename T>
void launch_select_sampled_impl(const T* min_dist,
                                const T* rnd,
                                uint8_t* flag,
                                T cluster_cost,
                                double oversampling_factor,
                                int64_t n_clusters,
                                int64_t n,
                                int64_t* out_keys,
                                int64_t* num_selected_out,
                                cudaStream_t stream)
{
  if (n <= 0) {
    RAFT_CUDA_TRY(cudaMemsetAsync(num_selected_out, 0, sizeof(int64_t), stream));
    return;
  }
  auto idx_iter = cuda::counting_iterator<int64_t>(0);
  sampling_select_op<T> pred{min_dist, rnd, flag, cluster_cost, oversampling_factor, n_clusters};
  size_t ws_bytes = 0;
  RAFT_CUDA_TRY(cub::DeviceSelect::If(
    nullptr, ws_bytes, idx_iter, out_keys, num_selected_out, n, pred, stream));
  rmm::device_uvector<char> ws(ws_bytes, stream);
  RAFT_CUDA_TRY(cub::DeviceSelect::If(
    ws.data(), ws_bytes, idx_iter, out_keys, num_selected_out, n, pred, stream));
  thrust::for_each(rmm::exec_policy_nosync(stream),
                   cuda::counting_iterator<int64_t>(0),
                   cuda::counting_iterator<int64_t>(n),
                   [out_keys, num_selected_out, flag] __device__(int64_t i) {
                     if (i < *num_selected_out) { flag[out_keys[i]] = 1; }
                   });
}

template <typename T>
void launch_finalize_centroids_impl(const T* centroid_sums,
                                    const T* weight_per_cluster,
                                    const T* old_centroids,
                                    T* new_centroids,
                                    int64_t n_clusters,
                                    int64_t n_features,
                                    cudaStream_t stream)
{
  const int64_t total = n_clusters * n_features;
  if (total <= 0) { return; }
  thrust::tabulate(
    rmm::exec_policy_nosync(stream),
    new_centroids,
    new_centroids + total,
    [centroid_sums, weight_per_cluster, old_centroids, n_features] __device__(int64_t idx) -> T {
      const T w = weight_per_cluster[idx / n_features];
      return (w != T(0)) ? (centroid_sums[idx] / w) : old_centroids[idx];
    });
}

template <typename T>
void launch_rowwise_min_impl(
  T* mat, const T* vec, int64_t n_rows, int64_t n_cols, cudaStream_t stream)
{
  const int64_t total = n_rows * n_cols;
  if (total <= 0) { return; }
  thrust::for_each(rmm::exec_policy_nosync(stream),
                   cuda::counting_iterator<int64_t>(0),
                   cuda::counting_iterator<int64_t>(total),
                   [mat, vec, n_cols] __device__(int64_t idx) {
                     const T a = mat[idx];
                     const T b = vec[idx % n_cols];
                     mat[idx]  = (a < b) ? a : b;
                   });
}

}  // namespace

void launch_reduce_weighted_dist_f32(const char* dist_base,
                                     std::ptrdiff_t dist_stride_bytes,
                                     const float* weights,
                                     bool square_distance,
                                     int64_t n,
                                     float* out_scalar,
                                     cudaStream_t stream)
{
  launch_reduce_weighted_dist_impl<float>(
    dist_base, dist_stride_bytes, weights, square_distance, n, out_scalar, stream);
}

void launch_reduce_weighted_dist_f64(const char* dist_base,
                                     std::ptrdiff_t dist_stride_bytes,
                                     const double* weights,
                                     bool square_distance,
                                     int64_t n,
                                     double* out_scalar,
                                     cudaStream_t stream)
{
  launch_reduce_weighted_dist_impl<double>(
    dist_base, dist_stride_bytes, weights, square_distance, n, out_scalar, stream);
}

void launch_sqdiff_sum_f32(
  const float* a, const float* b, int64_t n, float* out_scalar, cudaStream_t stream)
{
  launch_sqdiff_sum_impl<float>(a, b, n, out_scalar, stream);
}

void launch_sqdiff_sum_f64(
  const double* a, const double* b, int64_t n, double* out_scalar, cudaStream_t stream)
{
  launch_sqdiff_sum_impl<double>(a, b, n, out_scalar, stream);
}

void launch_uniform_random_f32(raft::resources const& handle,
                               raft::random::RngState& rng,
                               float* out,
                               int64_t n,
                               float start,
                               float end)
{
  if (n <= 0) { return; }
  raft::random::uniform(handle, rng, out, static_cast<std::size_t>(n), start, end);
}

void launch_uniform_random_f64(raft::resources const& handle,
                               raft::random::RngState& rng,
                               double* out,
                               int64_t n,
                               double start,
                               double end)
{
  if (n <= 0) { return; }
  raft::random::uniform(handle, rng, out, static_cast<std::size_t>(n), start, end);
}

void launch_discrete_sample_f32(raft::resources const& handle,
                                raft::random::RngState& rng,
                                int64_t* out_indices,
                                int64_t n_draws,
                                const float* weights,
                                int64_t n_weights)
{
  if (n_draws <= 0 || n_weights <= 0) { return; }
  raft::random::discrete(handle,
                         rng,
                         raft::make_device_vector_view<int64_t, int64_t>(out_indices, n_draws),
                         raft::make_device_vector_view<const float, int64_t>(weights, n_weights));
}

void launch_discrete_sample_f64(raft::resources const& handle,
                                raft::random::RngState& rng,
                                int64_t* out_indices,
                                int64_t n_draws,
                                const double* weights,
                                int64_t n_weights)
{
  if (n_draws <= 0 || n_weights <= 0) { return; }
  raft::random::discrete(handle,
                         rng,
                         raft::make_device_vector_view<int64_t, int64_t>(out_indices, n_draws),
                         raft::make_device_vector_view<const double, int64_t>(weights, n_weights));
}

void launch_select_sampled_f32(const float* min_dist,
                               const float* rnd,
                               uint8_t* flag,
                               float cluster_cost,
                               double oversampling_factor,
                               int64_t n_clusters,
                               int64_t n,
                               int64_t* out_keys,
                               int64_t* num_selected_out,
                               cudaStream_t stream)
{
  launch_select_sampled_impl<float>(min_dist,
                                    rnd,
                                    flag,
                                    cluster_cost,
                                    oversampling_factor,
                                    n_clusters,
                                    n,
                                    out_keys,
                                    num_selected_out,
                                    stream);
}

void launch_select_sampled_f64(const double* min_dist,
                               const double* rnd,
                               uint8_t* flag,
                               double cluster_cost,
                               double oversampling_factor,
                               int64_t n_clusters,
                               int64_t n,
                               int64_t* out_keys,
                               int64_t* num_selected_out,
                               cudaStream_t stream)
{
  launch_select_sampled_impl<double>(min_dist,
                                     rnd,
                                     flag,
                                     cluster_cost,
                                     oversampling_factor,
                                     n_clusters,
                                     n,
                                     out_keys,
                                     num_selected_out,
                                     stream);
}

void launch_finalize_centroids_f32(const float* centroid_sums,
                                   const float* weight_per_cluster,
                                   const float* old_centroids,
                                   float* new_centroids,
                                   int64_t n_clusters,
                                   int64_t n_features,
                                   cudaStream_t stream)
{
  launch_finalize_centroids_impl<float>(centroid_sums,
                                        weight_per_cluster,
                                        old_centroids,
                                        new_centroids,
                                        n_clusters,
                                        n_features,
                                        stream);
}

void launch_finalize_centroids_f64(const double* centroid_sums,
                                   const double* weight_per_cluster,
                                   const double* old_centroids,
                                   double* new_centroids,
                                   int64_t n_clusters,
                                   int64_t n_features,
                                   cudaStream_t stream)
{
  launch_finalize_centroids_impl<double>(centroid_sums,
                                         weight_per_cluster,
                                         old_centroids,
                                         new_centroids,
                                         n_clusters,
                                         n_features,
                                         stream);
}

void launch_rowwise_min_f32(
  float* mat, const float* vec, int64_t n_rows, int64_t n_cols, cudaStream_t stream)
{
  launch_rowwise_min_impl<float>(mat, vec, n_rows, n_cols, stream);
}

void launch_rowwise_min_f64(
  double* mat, const double* vec, int64_t n_rows, int64_t n_cols, cudaStream_t stream)
{
  launch_rowwise_min_impl<double>(mat, vec, n_rows, n_cols, stream);
}

void launch_mul_arrays_f32(
  float* out, const float* a, const float* b, int64_t n, cudaStream_t stream)
{
  if (n <= 0) { return; }
  thrust::transform(
    rmm::exec_policy_nosync(stream), a, a + n, b, out, cuda::std::multiplies<float>{});
}

void launch_mul_arrays_f64(
  double* out, const double* a, const double* b, int64_t n, cudaStream_t stream)
{
  if (n <= 0) { return; }
  thrust::transform(
    rmm::exec_policy_nosync(stream), a, a + n, b, out, cuda::std::multiplies<double>{});
}

void launch_min_arrays_f32(
  float* out, const float* a, const float* b, int64_t n, cudaStream_t stream)
{
  if (n <= 0) { return; }
  thrust::transform(rmm::exec_policy_nosync(stream), a, a + n, b, out, cuda::minimum<float>{});
}

void launch_min_arrays_f64(
  double* out, const double* a, const double* b, int64_t n, cudaStream_t stream)
{
  if (n <= 0) { return; }
  thrust::transform(rmm::exec_policy_nosync(stream), a, a + n, b, out, cuda::minimum<double>{});
}

}  // namespace cuvs::cluster::kmeans::detail
