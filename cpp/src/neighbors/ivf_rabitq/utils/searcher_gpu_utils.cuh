/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../gpu_index/ivf_gpu.cuh"

#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <rmm/device_scalar.hpp>

#include <cstdint>
#include <cuda_runtime.h>
#include <optional>

namespace cuvs::neighbors::ivf_rabitq::detail {

cudaError_t launch_probed_cluster_stats_raw(cudaStream_t stream,
                                            const ClusterQueryPair* d_cluster_query_pairs,
                                            size_t num_pairs,
                                            const GPUClusterMetaData* d_cluster_meta,
                                            uint32_t* d_max_probed_cluster_size,
                                            unsigned long long* d_probed_vectors_count,
                                            bool compute_vectors_count);
cudaError_t launch_reduce_max_ull_raw(cudaStream_t stream,
                                      const unsigned long long* d_in,
                                      size_t n,
                                      unsigned long long* d_out);

inline void get_max_probed_cluster_size_and_vectors_count(
  raft::resources const& handle,
  const ClusterQueryPair* d_cluster_query_pairs,
  const size_t num_pairs,
  const IVFGPU::GPUClusterMeta* d_cluster_meta,
  const size_t num_queries,
  uint32_t& max_probed_cluster_size,
  std::optional<size_t>& max_probed_vectors_count)
{
  auto stream                             = raft::resource::get_cuda_stream(handle);
  const bool get_max_probed_vectors_count = max_probed_vectors_count.has_value();

  auto d_max_probed_cluster_size = raft::make_device_scalar<uint32_t>(handle, 0);
  auto d_probed_vectors_count    = raft::make_device_vector<unsigned long long, int64_t>(
    handle, get_max_probed_vectors_count ? num_queries : 0);
  if (get_max_probed_vectors_count) {
    RAFT_CUDA_TRY(cudaMemsetAsync(d_probed_vectors_count.data_handle(),
                                  0,
                                  num_queries * sizeof(unsigned long long),
                                  stream.get()));
  }

  RAFT_CUDA_TRY(launch_probed_cluster_stats_raw(stream.get(),
                                                d_cluster_query_pairs,
                                                num_pairs,
                                                d_cluster_meta,
                                                d_max_probed_cluster_size.data_handle(),
                                                d_probed_vectors_count.data_handle(),
                                                get_max_probed_vectors_count));

  raft::copy(&max_probed_cluster_size, d_max_probed_cluster_size.data_handle(), 1, stream);
  if (get_max_probed_vectors_count) {
    unsigned long long zero = 0;
    rmm::device_scalar<unsigned long long> d_max_vecs(zero, stream);
    RAFT_CUDA_TRY(launch_reduce_max_ull_raw(
      stream.get(), d_probed_vectors_count.data_handle(), num_queries, d_max_vecs.data()));
    max_probed_vectors_count = static_cast<size_t>(d_max_vecs.value(stream));
  } else {
    raft::resource::sync_stream(handle);
  }
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail
