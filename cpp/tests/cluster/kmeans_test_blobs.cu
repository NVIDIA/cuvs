/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "kmeans_test_blobs.cuh"

#include <raft/random/make_blobs.cuh>
#include <raft/random/rng.cuh>

namespace cuvs {

template <typename T>
void make_cluster_blobs(raft::resources const& handle,
                        T* out,
                        int* labels,
                        int n_samples,
                        int n_features,
                        int n_clusters,
                        T cluster_std,
                        std::uint64_t seed)
{
  auto stream = raft::resource::get_cuda_stream(handle);
  raft::random::make_blobs<T, int>(out,
                                   labels,
                                   n_samples,
                                   n_features,
                                   n_clusters,
                                   stream.get(),
                                   /* row_major          */ true,
                                   /* centers            */ nullptr,
                                   /* cluster_std        */ nullptr,
                                   /* cluster_std_scalar */ cluster_std,
                                   /* shuffle            */ false,
                                   /* center_box_min     */ static_cast<T>(-10.0f),
                                   /* center_box_max     */ static_cast<T>(10.0f),
                                   seed);
}

template <typename T>
kmeans_blob_inputs<T> make_kmeans_blob_inputs(raft::resources const& handle,
                                              int n_samples,
                                              int n_features,
                                              int n_clusters,
                                              bool with_host_mirror,
                                              std::uint64_t seed)
{
  auto stream = raft::resource::get_cuda_stream(handle);

  auto d_X          = raft::make_device_matrix<T, int>(handle, n_samples, n_features);
  auto d_labels_ref = raft::make_device_vector<int, int>(handle, n_samples);

  make_cluster_blobs<T>(handle,
                        d_X.data_handle(),
                        d_labels_ref.data_handle(),
                        n_samples,
                        n_features,
                        n_clusters,
                        T(1.0),
                        seed);

  std::optional<raft::host_matrix<T, int64_t>> h_X;
  if (with_host_mirror) {
    h_X.emplace(raft::make_host_matrix<T, int64_t>(n_samples, n_features));
    raft::update_host(h_X->data_handle(),
                      d_X.data_handle(),
                      static_cast<std::size_t>(n_samples) * n_features,
                      stream);
    raft::resource::sync_stream(handle, stream);
  }

  return {std::move(d_X), std::move(d_labels_ref), std::move(h_X)};
}

template <typename T>
void fill_cluster_uniform(
  raft::resources const& handle, T* out, std::size_t len, T min_val, T max_val, std::uint64_t seed)
{
  raft::random::RngState rng(seed);
  raft::random::uniform(handle, rng, out, len, min_val, max_val);
}

template void make_cluster_blobs<float>(
  raft::resources const&, float*, int*, int, int, int, float, std::uint64_t);
template void make_cluster_blobs<double>(
  raft::resources const&, double*, int*, int, int, int, double, std::uint64_t);

template kmeans_blob_inputs<float> make_kmeans_blob_inputs<float>(
  raft::resources const&, int, int, int, bool, std::uint64_t);
template kmeans_blob_inputs<double> make_kmeans_blob_inputs<double>(
  raft::resources const&, int, int, int, bool, std::uint64_t);

template void fill_cluster_uniform<float>(
  raft::resources const&, float*, std::size_t, float, float, std::uint64_t);
template void fill_cluster_uniform<double>(
  raft::resources const&, double*, std::size_t, double, double, std::uint64_t);

}  // namespace cuvs
