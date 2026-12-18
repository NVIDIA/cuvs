/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// Batched version of the unfused top_1_nn (the GEMM + reduction path of unfused_distance_nn.cuh): the
// nearest center of every row of many INDEPENDENT problems (for example one per PQ subspace), stacked
// along a leading batch dimension. The fused (cuTile) version will live in top_1_nn_fused_batched.cuh.

#include "unfused_distance_nn.cuh"  // Reducer

#include <cub/block/block_reduce.cuh>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/kvp.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cublas_handle.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/detail/cublas_wrappers.hpp>
#include <raft/linalg/norm.cuh>

#include <cuda/memory_resource>
#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace cuvs::distance {

// Batched reduce_min_kernel (unfused_distance_nn.cuh, reduce_min_kernel): one block per (problem, row), the
// threads share the columns of that row of the table, and cub::BlockReduce picks the best. The score
// is ||c||^2 - 2 x.c: the norm of the point is the same for every center, so it is left out (and so
// is the clamp at zero). The output is the label.
template <int TPB>
__global__ void reduce_min_batched_kernel(uint32_t* labels,
                                          const float* dot_products,
                                          const float* center_norms,
                                          int64_t n_rows,
                                          int64_t n_clusters)
{
  const int64_t batch = blockIdx.y;  // which problem (subspace)
  const int64_t row   = blockIdx.x;  // which point of that problem
  const float* row_dot_products   = dot_products + (batch * n_rows + row) * n_clusters;
  const float* batch_center_norms = center_norms + batch * n_clusters;

  Reducer<float, int>::KVType thread_best;
  thread_best.value = FLT_MAX;  // nothing found yet
  thread_best.key   = INT_MAX;

  // Unrolled so the loads of the next centers are issued before the first score is computed
  // (the profile shows the warps waiting on the loads at the score line).
#pragma unroll 4
  for (int center = threadIdx.x; center < n_clusters; center += TPB) {
    // One fused multiply-add: ||c||^2 - 2 x.c (the profile showed a separate multiply and subtract).
    const float score = fmaf(-2.0f, row_dot_products[center], batch_center_norms[center]);
    if (score < thread_best.value) {
      thread_best.value = score;
      thread_best.key   = center;
    }
  }

  using block_reduce_t = cub::BlockReduce<Reducer<float, int>::KVType, TPB>;
  __shared__ typename block_reduce_t::TempStorage temp_storage;
  // every thread of the block calls Reduce; the result is only valid in thread 0
  const auto block_best = block_reduce_t(temp_storage).Reduce(thread_best, Reducer<float, int>{});

  if (threadIdx.x == 0) { labels[batch * n_rows + row] = static_cast<uint32_t>(block_best.key); }
}

// Batched top_1_nn_unfused (fused_distance_nn-inl.cuh, top_1_nn_unfused): the nearest center of every row of
// `n_batches` problems, in three steps: the norms of the centers, the dot products (one strided
// batched gemm) and the reduction kernel. Every array has a leading batch dimension:
//   centers [n_batches, n_clusters, dim], dataset [n_batches, n_rows, dim], labels [n_batches, n_rows]
// The table of dot products is the only buffer that grows into the gigabytes with n_batches
// (4 B * n_rows * n_clusters per problem), so it holds a GROUP of problems at a time and the
// function loops over the groups. The group size is the number of problems whose table fits in
// 80% of the free workspace (the library's calc_minibatch_size uses the same fraction).
inline void top_1_nn_unfused_batched(const raft::resources& handle,
                                     int64_t n_batches,
                                     const float* centers,
                                     int64_t n_clusters,
                                     int64_t dim,
                                     const float* dataset,
                                     int64_t n_rows,
                                     uint32_t* labels,
                                     std::optional<cuda::mr::device_resource_ref> mr = std::nullopt)
{
  auto stream  = raft::resource::get_cuda_stream(handle);
  auto mem_res = mr.value_or(raft::resource::get_workspace_resource_ref(handle));

  // The squared norms of the centers of all the problems, once. The centers are contiguous, so one
  // call over [n_batches * n_clusters, dim] covers all of them.
  rmm::device_uvector<float> center_norms(size_t(n_batches) * size_t(n_clusters), stream, mem_res);
  raft::linalg::norm<raft::linalg::L2Norm, raft::Apply::ALONG_ROWS>(
    handle,
    raft::make_device_matrix_view<const float, int64_t, raft::row_major>(
      centers, n_batches * n_clusters, dim),
    raft::make_device_vector_view<float, int64_t>(center_norms.data(), n_batches * n_clusters),
    raft::identity_op{});

  // The group size. At least one problem; at most 65535 (the y dimension of the grid).
  const size_t table_bytes_per_batch = size_t(n_rows) * size_t(n_clusters) * sizeof(float);
  const size_t budget_bytes            = raft::resource::get_workspace_free_bytes(handle) / 10 * 8;
  int64_t group_size                   = std::max<int64_t>(1, budget_bytes / table_bytes_per_batch);
  group_size                           = std::min<int64_t>({group_size, n_batches, 65535});

  // The table of dot products for one group, reused by every group.
  rmm::device_uvector<float> dot_products(size_t(group_size) * size_t(n_rows) * size_t(n_clusters),
                                          stream,
                                          mem_res);

  for (int64_t first = 0; first < n_batches; first += group_size) {
    const int64_t group = std::min(group_size, n_batches - first);

    // dot_products[b] = dataset[first + b] * centers[first + b]^T for the problems of this group.
    // cuBLAS is column-major and our matrices are row-major, so the roles of A and B are swapped
    // (as in pairwise_distance_gemm, unfused_distance_nn.cuh:220). alpha = 1 and beta = 0: the
    // output is overwritten. Plain float32; the library uses TF32 here by default.
    float alpha = 1.0;
    float beta  = 0.0;
    cublasStatus_t status = raft::linalg::detail::cublasgemmStridedBatched<float>(
      raft::resource::get_cublas_handle(handle),
      CUBLAS_OP_T,
      CUBLAS_OP_N,
      int(n_clusters),
      int(n_rows),
      int(dim),
      &alpha,
      centers + first * n_clusters * dim,
      int(dim),
      int64_t(n_clusters) * int64_t(dim),
      dataset + first * n_rows * dim,
      int(dim),
      int64_t(n_rows) * int64_t(dim),
      &beta,
      dot_products.data(),
      int(n_clusters),
      int64_t(n_rows) * int64_t(n_clusters),
      int(group),
      stream.get());
    RAFT_EXPECTS(status == CUBLAS_STATUS_SUCCESS, "strided batched gemm failed");

    // One block per (problem, row): grid.x = the rows, grid.y = the problems of the group.
    // The library's reduce_min uses TPB = 128 (unfused_distance_nn.cuh, reduce_min). Base point (192
    // problems, 256 centers, 65536 rows, pq_len 8), with the fma and the unroll: TPB 128 = 13.89 ms,
    // TPB 64 = 12.64 ms (best), TPB 32 = 14.84 ms (the 32 blocks per SM limit caps occupancy at 50%).
    constexpr int TPB = 64;
    dim3 grid(static_cast<unsigned int>(n_rows), static_cast<unsigned int>(group));
    reduce_min_batched_kernel<TPB><<<grid, TPB, 0, stream.get()>>>(labels + first * n_rows,
                                                                   dot_products.data(),
                                                                   center_norms.data() + first * n_clusters,
                                                                   n_rows,
                                                                   n_clusters);
    RAFT_CUDA_TRY(cudaGetLastError());
  }
}

}  // namespace cuvs::distance
