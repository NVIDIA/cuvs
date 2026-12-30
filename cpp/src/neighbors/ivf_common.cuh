/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "ivf_common_device.cuh"

#include <cuda/memory_resource>
#include <cuda/stream>
#include <cuvs/core/export.hpp>
#include <cuvs/distance/distance.hpp>
#include <raft/core/copy.cuh>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/host_mdspan.hpp>

#include <vector>

namespace cuvs::neighbors::ivf::detail {

// Forward declaration of helper function to avoid including cub/device/* in header
void sort_cluster_sizes_descending(uint32_t* input,
                                   uint32_t* output,
                                   uint32_t n_lists,
                                   cuda::stream_ref stream,
                                   cuda::mr::device_resource_ref tmp_res);

CUVS_EXPORT void fill_invalid_record_unsigned(cuda::stream_ref stream, uint32_t* dst, size_t n);
CUVS_EXPORT void fill_invalid_record_unsigned(cuda::stream_ref stream, uint64_t* dst, size_t n);

CUVS_EXPORT void fill_invalid_record_unsigned(cuda::stream_ref stream, uint32_t* dst, size_t n);
CUVS_EXPORT void fill_invalid_record_unsigned(cuda::stream_ref stream, uint64_t* dst, size_t n);

/**
 * Struct to configure and launch calc_chunk_indices_kernel.
 *
 * Both configure() and operator() are defined in ivf_common.cu to comply
 * with CUDA whole compilation rules - the kernel pointer must be obtained
 * and used within the same translation unit. See
 * https://developer.nvidia.com/blog/cuda-c-compiler-updates-impacting-elf-visibility-and-linkage/
 */
struct calc_chunk_indices {
 public:
  struct configured {
    dim3 block_dim;
    dim3 grid_dim;
    uint32_t n_probes;

    void operator()(const uint32_t* cluster_sizes,
                    const uint32_t* clusters_to_probe,
                    uint32_t* chunk_indices,
                    uint32_t* n_samples,
                    cuda::stream_ref stream);
  };

  static inline auto configure(uint32_t n_probes, uint32_t n_queries) -> configured
  {
    return try_block_dim<1024>(n_probes, n_queries);
  }

 private:
  template <int BlockDim>
  static auto try_block_dim(uint32_t n_probes, uint32_t n_queries) -> configured
  {
    if constexpr (BlockDim >= 32 * 2) {
      if (BlockDim >= n_probes * 2) { return try_block_dim<(BlockDim / 2)>(n_probes, n_queries); }
    }
    return {dim3(BlockDim, 1, 1), dim3(n_queries, 1, 1), n_probes};
  }
};

/** Update the state of the dependent index members. */
template <typename Index>
void recompute_internal_state(const raft::resources& res, Index& index)
{
  auto stream  = raft::resource::get_cuda_stream(res);
  auto tmp_res = raft::resource::get_workspace_resource_ref(res);
  rmm::device_uvector<uint32_t> sorted_sizes(index.n_lists(), stream, tmp_res);

  // Actualize the list pointers: gather them on the host and upload each array with a single copy.
  // The host buffers outlive the sync_stream below.
  auto data_ptrs = index.data_ptrs();
  auto inds_ptrs = index.inds_ptrs();
  std::vector<typename decltype(data_ptrs)::value_type> data_ptrs_host(index.n_lists());
  std::vector<typename decltype(inds_ptrs)::value_type> inds_ptrs_host(index.n_lists());
  for (uint32_t label = 0; label < index.n_lists(); label++) {
    auto& list            = index.lists()[label];
    data_ptrs_host[label] = list ? list->data_ptr() : nullptr;
    inds_ptrs_host[label] = list ? list->indices_ptr() : nullptr;
  }
  raft::copy(data_ptrs.data_handle(), data_ptrs_host.data(), data_ptrs_host.size(), stream);
  raft::copy(inds_ptrs.data_handle(), inds_ptrs_host.data(), inds_ptrs_host.size(), stream);

  // Sort the cluster sizes in the descending order.
  // Use helper function to avoid including cub/device/* in this header
  sort_cluster_sizes_descending(
    index.list_sizes().data_handle(), sorted_sizes.data(), index.n_lists(), stream, tmp_res);
  // copy the results to CPU
  auto sorted_sizes_host = raft::make_host_vector<uint32_t>(index.n_lists());
  raft::copy(res,
             sorted_sizes_host.view(),
             raft::make_device_vector_view(sorted_sizes.data(), index.n_lists()));
  raft::resource::sync_stream(res);

  // accumulate the sorted cluster sizes
  auto accum_sorted_sizes = index.accum_sorted_sizes();
  accum_sorted_sizes(0)   = 0;
  for (uint32_t label = 0; label < sorted_sizes_host.extent(0); label++) {
    accum_sorted_sizes(label + 1) = accum_sorted_sizes(label) + sorted_sizes_host(label);
  }
}

}  // namespace cuvs::neighbors::ivf::detail
