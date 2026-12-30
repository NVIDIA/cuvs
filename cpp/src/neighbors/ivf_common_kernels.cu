/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "ivf_common_kernels.hpp"

#include <cuda/stream>
#include <rmm/exec_policy.hpp>

#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <thrust/fill.h>

#include <algorithm>

namespace cuvs::neighbors::ivf::detail {

/**
 * For each query, we calculate a cumulative sum of the cluster sizes that we probe, and return that
 * in chunk_indices. Essentially this is a segmented inclusive scan of the cluster sizes. The total
 * number of samples per query (sum of the cluster sizes that we probe) is returned in n_samples.
 */
template <int BlockDim>
__launch_bounds__(BlockDim) __global__
  void calc_chunk_indices_kernel(uint32_t n_probes,
                                 const uint32_t* cluster_sizes,      // [n_clusters]
                                 const uint32_t* clusters_to_probe,  // [n_queries, n_probes]
                                 uint32_t* chunk_indices,            // [n_queries, n_probes]
                                 uint32_t* n_samples                 // [n_queries]
  )
{
  using BlockScan = cub::BlockScan<uint32_t, BlockDim>;
  __shared__ typename BlockScan::TempStorage shm;

  // locate the query data
  clusters_to_probe += n_probes * blockIdx.x;
  chunk_indices += n_probes * blockIdx.x;

  // block scan
  const uint32_t n_probes_aligned = (n_probes + BlockDim - 1) & ~(BlockDim - 1);
  uint32_t total                  = 0;
  for (uint32_t probe_ix = threadIdx.x; probe_ix < n_probes_aligned; probe_ix += BlockDim) {
    auto label = probe_ix < n_probes ? clusters_to_probe[probe_ix] : 0u;
    auto chunk = probe_ix < n_probes ? cluster_sizes[label] : 0u;
    if (threadIdx.x == 0) { chunk += total; }
    BlockScan(shm).InclusiveSum(chunk, chunk, total);
    __syncthreads();
    if (probe_ix < n_probes) { chunk_indices[probe_ix] = chunk; }
  }
  // save the total size
  if (threadIdx.x == 0) { n_samples[blockIdx.x] = total; }
}

cudaError_t launch_chunk_indices(dim3 grid_dim,
                                 dim3 block_dim,
                                 uint32_t n_probes,
                                 const uint32_t* cluster_sizes,
                                 const uint32_t* clusters_to_probe,
                                 uint32_t* chunk_indices,
                                 uint32_t* n_samples,
                                 cudaStream_t stream)
{
  void* kernel = nullptr;
  switch (block_dim.x) {
    case 32: kernel = reinterpret_cast<void*>(calc_chunk_indices_kernel<32>); break;
    case 64: kernel = reinterpret_cast<void*>(calc_chunk_indices_kernel<64>); break;
    case 128: kernel = reinterpret_cast<void*>(calc_chunk_indices_kernel<128>); break;
    case 256: kernel = reinterpret_cast<void*>(calc_chunk_indices_kernel<256>); break;
    case 512: kernel = reinterpret_cast<void*>(calc_chunk_indices_kernel<512>); break;
    case 1024: kernel = reinterpret_cast<void*>(calc_chunk_indices_kernel<1024>); break;
    default: return cudaErrorInvalidConfiguration;
  }
  void* args[] = {&n_probes, &cluster_sizes, &clusters_to_probe, &chunk_indices, &n_samples};
  return cudaLaunchKernel(kernel, grid_dim, block_dim, args, 0, stream);
}

cudaError_t sort_cluster_sizes(void* workspace,
                               size_t& bytes,
                               uint32_t* input,
                               uint32_t* output,
                               uint32_t n_lists,
                               cudaStream_t stream)
{
  if (n_lists == 0) {
    if (workspace == nullptr) { bytes = 0; }
    return cudaSuccess;
  }
  return cub::DeviceRadixSort::SortKeysDescending(
    workspace, bytes, input, output, static_cast<int>(n_lists), 0, 32, stream);
}

template <typename IdxT>
void launch_fill_invalid_record(cudaStream_t stream, IdxT* dst, size_t n, IdxT val)
{
  if (n == 0) { return; }
  thrust::fill_n(rmm::exec_policy_nosync(cuda::stream_ref{stream}), dst, n, val);
}

template void launch_fill_invalid_record(cudaStream_t, uint32_t*, size_t, uint32_t);
template void launch_fill_invalid_record(cudaStream_t, uint64_t*, size_t, uint64_t);

}  // namespace cuvs::neighbors::ivf::detail
