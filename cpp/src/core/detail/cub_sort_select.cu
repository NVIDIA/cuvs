/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "shared_primitives_subsample_kernels.hpp"

#include "../../cluster/detail/single_linkage_ops.hpp"
#include "../../neighbors/ball_cover/ball_cover_kernels.hpp"
#include "../../neighbors/detail/cagra/cagra_merge_scaffold_shared_kernels.hpp"
#include "../../neighbors/detail/vamana/macros.cuh"
#include "../../neighbors/detail/vamana/vamana_structs.cuh"
#include "../../neighbors/gpipnn_build_kernels.hpp"

#include <cub/block/block_merge_sort.cuh>
#include <cub/device/device_merge_sort.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <cuda/iterator>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace cuvs::core::detail {

size_t radix_sort_pairs_i64_workspace_bytes(int64_t n, int end_bit, cudaStream_t stream)
{
  size_t ws_bytes = 0;
  cub::DoubleBuffer<uint64_t> d_keys(nullptr, nullptr);
  cub::DoubleBuffer<int64_t> d_vals(nullptr, nullptr);
  cub::DeviceRadixSort::SortPairs(nullptr, ws_bytes, d_keys, d_vals, n, 0, end_bit, stream);
  return ws_bytes;
}

void launch_radix_sort_pairs_i64(void* workspace,
                                 size_t workspace_bytes,
                                 int64_t* keys_a,
                                 int64_t* keys_b,
                                 int64_t* vals_a,
                                 int64_t* vals_b,
                                 int64_t n,
                                 int end_bit,
                                 int64_t** out_keys,
                                 int64_t** out_vals,
                                 cudaStream_t stream)
{
  cub::DoubleBuffer<uint64_t> d_keys(reinterpret_cast<uint64_t*>(keys_a),
                                     reinterpret_cast<uint64_t*>(keys_b));
  cub::DoubleBuffer<int64_t> d_vals(vals_a, vals_b);
  cub::DeviceRadixSort::SortPairs(
    workspace, workspace_bytes, d_keys, d_vals, n, 0, end_bit, stream);
  *out_keys = reinterpret_cast<int64_t*>(d_keys.Current());
  *out_vals = d_vals.Current();
}

size_t radix_sort_keys_u32_workspace_bytes(int64_t n, cudaStream_t stream)
{
  size_t ws_bytes = 0;
  cub::DoubleBuffer<uint32_t> d_keys(nullptr, nullptr);
  cub::DeviceRadixSort::SortKeys(nullptr, ws_bytes, d_keys, n, 0, 32, stream);
  return ws_bytes;
}

void launch_radix_sort_keys_u32(void* workspace,
                                size_t workspace_bytes,
                                uint32_t* keys_a,
                                uint32_t* keys_b,
                                int64_t n,
                                uint32_t** out_sorted,
                                uint32_t** out_alt,
                                cudaStream_t stream)
{
  cub::DoubleBuffer<uint32_t> d_keys(keys_a, keys_b);
  cub::DeviceRadixSort::SortKeys(workspace, workspace_bytes, d_keys, n, 0, 32, stream);
  *out_sorted = d_keys.Current();
  *out_alt    = d_keys.Alternate();
}

}  // namespace cuvs::core::detail

namespace cuvs::neighbors::ball_cover::detail {

cudaError_t sort_landmark_keys(void* temp,
                               size_t& bytes,
                               uint64_t* keys,
                               uint64_t* keys_out,
                               int64_t* cols,
                               int64_t* cols_out,
                               int m,
                               int end_bit,
                               uint64_t*& sorted_keys,
                               cudaStream_t stream)
{
  cub::DoubleBuffer<uint64_t> d_keys(keys, keys_out);
  cub::DoubleBuffer<int64_t> d_vals(cols, cols_out);
  auto status = cub::DeviceRadixSort::SortPairs(
    temp, bytes, d_keys, d_vals, static_cast<int64_t>(m), 0, end_bit, stream);
  if (status != cudaSuccess || temp == nullptr) { return status; }
  sorted_keys = d_keys.Current();
  if (d_vals.Current() == cols_out) { return cudaSuccess; }
  return cudaMemcpyAsync(cols_out,
                         d_vals.Current(),
                         static_cast<size_t>(m) * sizeof(int64_t),
                         cudaMemcpyDeviceToDevice,
                         stream);
}

}  // namespace cuvs::neighbors::ball_cover::detail

namespace cuvs::cluster::agglomerative::detail {

namespace {

struct SingleLinkageEdgeCmp {
  int mode;

  __host__ __device__ bool operator()(SingleLinkageEdge const& lhs,
                                      SingleLinkageEdge const& rhs) const
  {
    if (mode == 1) {
      if (lhs.w < rhs.w) return true;
      if (lhs.w > rhs.w) return false;
      const int64_t lhs_lo = lhs.a < lhs.b ? lhs.a : lhs.b;
      const int64_t lhs_hi = lhs.a < lhs.b ? lhs.b : lhs.a;
      const int64_t rhs_lo = rhs.a < rhs.b ? rhs.a : rhs.b;
      const int64_t rhs_hi = rhs.a < rhs.b ? rhs.b : rhs.a;
      if (lhs_lo != rhs_lo) return lhs_lo < rhs_lo;
      if (lhs_hi != rhs_hi) return lhs_hi < rhs_hi;
      if (lhs.a != rhs.a) return lhs.a < rhs.a;
      return lhs.b < rhs.b;
    }
    if (lhs.a != rhs.a) return lhs.a < rhs.a;
    if (lhs.b != rhs.b) return lhs.b < rhs.b;
    if (mode == 0) { return lhs.w > rhs.w; }
    return lhs.w < rhs.w;
  }
};

}  // namespace

cudaError_t cub_radix_sort_pairs_i64(void* temp_storage,
                                     size_t& temp_bytes,
                                     const int64_t* d_keys_in,
                                     int64_t* d_keys_out,
                                     const int64_t* d_vals_in,
                                     int64_t* d_vals_out,
                                     size_t n,
                                     cudaStream_t s)
{
  return cub::DeviceRadixSort::SortPairs(temp_storage,
                                         temp_bytes,
                                         d_keys_in,
                                         d_keys_out,
                                         d_vals_in,
                                         d_vals_out,
                                         static_cast<int64_t>(n),
                                         0,
                                         64,
                                         s);
}

cudaError_t cub_merge_sort_edges_i64(void* temp_storage,
                                     size_t& temp_bytes,
                                     SingleLinkageEdge* d_edges,
                                     size_t n,
                                     int mode,
                                     cudaStream_t s)
{
  return cub::DeviceMergeSort::SortKeys(
    temp_storage, temp_bytes, d_edges, static_cast<int64_t>(n), SingleLinkageEdgeCmp{mode}, s);
}

}  // namespace cuvs::cluster::agglomerative::detail

namespace cuvs::neighbors::vamana::detail {

namespace {

template <typename accT, typename IdxT, int CANDS, int BLOCK_DIM>
__forceinline__ __device__ void sort_visited(
  QueryCandidates<IdxT, accT>* query,
  typename cub::BlockMergeSort<DistPair<IdxT, accT>, BLOCK_DIM, (CANDS / BLOCK_DIM)>::TempStorage*
    sort_mem)
{
  constexpr int ELTS = CANDS / BLOCK_DIM;
  using BlockSortT   = cub::BlockMergeSort<DistPair<IdxT, accT>, BLOCK_DIM, ELTS>;
  DistPair<IdxT, accT> tmp[ELTS];
  for (int i = 0; i < ELTS; i++) {
    tmp[i].idx  = query->ids[ELTS * threadIdx.x + i];
    tmp[i].dist = query->dists[ELTS * threadIdx.x + i];
  }

  __syncthreads();
  BlockSortT(*sort_mem).Sort(tmp, CmpDist<IdxT, accT>());
  __syncthreads();

  for (int i = 0; i < ELTS; i++) {
    query->ids[ELTS * threadIdx.x + i]   = tmp[i].idx;
    query->dists[ELTS * threadIdx.x + i] = tmp[i].dist;
  }
  __syncthreads();
}

template <typename accT, typename IdxT, int CANDS, int BLOCK_DIM>
__global__ void SortPairsKernel(void* query_list_ptr, int num_queries)
{
  using BlockSortT = cub::BlockMergeSort<DistPair<IdxT, accT>, BLOCK_DIM, CANDS / BLOCK_DIM>;
  extern __shared__ __align__(alignof(typename BlockSortT::TempStorage)) char smem[];
  auto& sort_mem = reinterpret_cast<typename BlockSortT::TempStorage&>(smem);

  auto* query_list = static_cast<QueryCandidates<IdxT, accT>*>(query_list_ptr);
  for (int i = blockIdx.x; i < num_queries; i += gridDim.x) {
    __syncthreads();
    sort_visited<accT, IdxT, CANDS, BLOCK_DIM>(&query_list[i], &sort_mem);
  }
}

}  // namespace

int get_sort_smem_size_raw(int degree, int visited_size)
{
  using accT         = float;
  using IdxT         = uint32_t;
  int sort_smem_size = 0;
  SELECT_SORT_SMEM_SIZE(degree, visited_size);
  return sort_smem_size;
}

cudaError_t launch_sort_pairs_raw(void* query_list_ptr,
                                  int num_blocks,
                                  int sort_smem_size,
                                  int num_queries,
                                  int topk,
                                  cudaStream_t stream)
{
  auto launch = [&](auto cands_tag) {
    constexpr int kCands    = decltype(cands_tag)::value;
    constexpr int kBlockDim = sort_pairs_block_dim(kCands);
    SortPairsKernel<float, uint32_t, kCands, kBlockDim>
      <<<num_blocks, kBlockDim, sort_smem_size, stream>>>(query_list_ptr, num_queries);
  };
  if (topk <= 64 && topk > 32) {
    launch(std::integral_constant<int, 64>{});
  } else if (topk <= 128 && topk > 64) {
    launch(std::integral_constant<int, 128>{});
  } else if (topk <= 256 && topk > 128) {
    launch(std::integral_constant<int, 256>{});
  } else if (topk <= 512 && topk > 256) {
    launch(std::integral_constant<int, 512>{});
  } else if (topk <= 1024 && topk > 512) {
    launch(std::integral_constant<int, 1024>{});
  }
  return cudaPeekAtLastError();
}

cudaError_t cub_exclusive_sum_i32_raw(void* temp_storage,
                                      size_t& temp_storage_bytes,
                                      const int* d_in,
                                      int* d_out,
                                      int num_items,
                                      cudaStream_t stream);

cudaError_t cub_reverse_edge_temp_storage_bytes_raw(DistPair<uint32_t, float>* edge_dist_pair,
                                                    uint32_t* edge_dest,
                                                    uint32_t* edge_src,
                                                    int* edge_counts,
                                                    int* edge_offsets,
                                                    int max_edges_i32,
                                                    int max_batchsize,
                                                    size_t& temp_storage_bytes,
                                                    size_t& scan_temp_bytes,
                                                    cudaStream_t stream)
{
  size_t temp_storage_bytes_dist = 0;
  size_t temp_storage_bytes_edge = 0;
  cudaError_t err                = cub::DeviceMergeSort::SortPairs(nullptr,
                                                    temp_storage_bytes_dist,
                                                    edge_dist_pair,
                                                    edge_src,
                                                    max_edges_i32,
                                                    CmpDist<uint32_t, float>(),
                                                    stream);
  if (err != cudaSuccess) { return err; }
  err = cub::DeviceMergeSort::SortPairs(nullptr,
                                        temp_storage_bytes_edge,
                                        edge_dest,
                                        edge_src,
                                        max_edges_i32,
                                        CmpEdge<uint32_t>(),
                                        stream);
  if (err != cudaSuccess) { return err; }
  temp_storage_bytes = std::max(temp_storage_bytes_dist, temp_storage_bytes_edge);

  scan_temp_bytes = 0;
  return cub_exclusive_sum_i32_raw(
    nullptr, scan_temp_bytes, edge_counts, edge_offsets, max_batchsize + 1, stream);
}

cudaError_t cub_merge_sort_dist_pairs_raw(void* temp_storage,
                                          size_t& temp_storage_bytes,
                                          DistPair<uint32_t, float>* d_keys,
                                          uint32_t* d_values,
                                          int num_items,
                                          cudaStream_t stream)
{
  return cub::DeviceMergeSort::SortPairs(temp_storage,
                                         temp_storage_bytes,
                                         d_keys,
                                         d_values,
                                         num_items,
                                         CmpDist<uint32_t, float>(),
                                         stream);
}

cudaError_t cub_merge_sort_edge_pairs_raw(void* temp_storage,
                                          size_t& temp_storage_bytes,
                                          uint32_t* d_keys,
                                          uint32_t* d_values,
                                          int num_items,
                                          cudaStream_t stream)
{
  return cub::DeviceMergeSort::SortPairs(
    temp_storage, temp_storage_bytes, d_keys, d_values, num_items, CmpEdge<uint32_t>(), stream);
}

cudaError_t cub_unique_by_key_dests_raw(void* temp_storage,
                                        size_t& temp_storage_bytes,
                                        const uint32_t* d_keys_in,
                                        uint32_t* d_keys_out,
                                        int* d_values_out,
                                        int* d_num_selected_out,
                                        int num_items,
                                        cudaStream_t stream)
{
  auto idx_iter = cuda::counting_iterator<int>{0};
  return cub::DeviceSelect::UniqueByKey(temp_storage,
                                        temp_storage_bytes,
                                        d_keys_in,
                                        idx_iter,
                                        d_keys_out,
                                        d_values_out,
                                        d_num_selected_out,
                                        num_items,
                                        stream);
}

}  // namespace cuvs::neighbors::vamana::detail

namespace cuvs::neighbors::cagra::detail::merge_scaffold {

// Mirror of cagra_merge_scaffold.cuh / cagra_merge_scaffold_shared_kernels.cu POD.
struct partition_membership {
  uint32_t id         = 0;
  uint16_t occurrence = 0;
  uint16_t padding    = 0;
};

static_assert(sizeof(partition_membership) == 8);

cudaError_t sort_memberships(void* workspace,
                             size_t& bytes,
                             uint32_t* keys,
                             uint32_t* keys_tmp,
                             partition_membership* memberships,
                             partition_membership* memberships_tmp,
                             int64_t count,
                             cudaStream_t stream)
{
  cub::DoubleBuffer<uint32_t> key_pair(keys, keys_tmp);
  cub::DoubleBuffer<partition_membership> value_pair(memberships, memberships_tmp);
  auto status =
    cub::DeviceRadixSort::SortPairs(workspace, bytes, key_pair, value_pair, count, 0, 32, stream);
  if (status != cudaSuccess || workspace == nullptr || key_pair.selector == 0) { return status; }
  status = cudaMemcpyAsync(
    keys, key_pair.Current(), count * sizeof(*keys), cudaMemcpyDeviceToDevice, stream);
  if (status != cudaSuccess) { return status; }
  return cudaMemcpyAsync(memberships,
                         value_pair.Current(),
                         count * sizeof(*memberships),
                         cudaMemcpyDeviceToDevice,
                         stream);
}

}  // namespace cuvs::neighbors::cagra::detail::merge_scaffold

namespace cuvs::neighbors::experimental::gpipnn::build_detail {

cudaError_t sort_pairs_large(void* temp,
                             size_t& bytes,
                             cub::DoubleBuffer<uint64_t>& keys,
                             cub::DoubleBuffer<uint32_t>& vals,
                             int64_t n,
                             int bits,
                             cudaStream_t stream)
{
  return cub::DeviceRadixSort::SortPairs(temp, bytes, keys, vals, n, 0, bits, stream);
}

}  // namespace cuvs::neighbors::experimental::gpipnn::build_detail
