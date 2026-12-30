/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "./detail/knn_merge_parts.cuh"

#include <cuvs/core/export.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace cuvs::neighbors::detail {
namespace {

__device__ __forceinline__ float compute_haversine_f32(float x1, float y1, float x2, float y2)
{
  const float sin_0 = sinf(0.5f * (x1 - y1));
  const float sin_1 = sinf(0.5f * (x2 - y2));
  const float rdist = sin_0 * sin_0 + cosf(x1) * cosf(y1) * sin_1 * sin_1;
  return 2.0f * asinf(sqrtf(rdist));
}

template <typename value_idx, int warp_q = 1024, int thread_q = 8, int tpb = 128>
__global__ void haversine_knn_f32_local_kernel(value_idx* out_inds,
                                               float* out_dists,
                                               const void* index,
                                               const void* query,
                                               size_t n_index_rows,
                                               int k,
                                               bool is_half)
{
  constexpr int kNumWarps = tpb / 32;

  __shared__ float smemK[kNumWarps * warp_q];
  __shared__ value_idx smemV[kNumWarps * warp_q];

  using namespace cuvs::neighbors::detail::faiss_select;
  BlockSelect<float, value_idx, false, Comparator<float>, warp_q, thread_q, tpb> heap(
    FLT_MAX, LLONG_MAX, smemK, smemV, k);

  auto load_pair = [is_half] __device__(const void* base, size_t row) -> float2 {
    if (is_half) {
      const half* p = static_cast<const half*>(base) + (row * 2);
      return float2{__half2float(p[0]), __half2float(p[1])};
    }
    const float* p = static_cast<const float*>(base) + (row * 2);
    return float2{p[0], p[1]};
  };

  const float2 q = load_pair(query, blockIdx.x);

  const size_t limit_up = ((n_index_rows + tpb - 1) / tpb) * tpb;
  for (size_t base = 0; base < limit_up; base += tpb) {
    const size_t i = base + threadIdx.x;
    if (i < n_index_rows) {
      const float2 idx_pt = load_pair(index, i);
      const float dist    = compute_haversine_f32(q.x, idx_pt.x, q.y, idx_pt.y);
      heap.addThreadQ(dist, static_cast<value_idx>(i));
    }
    heap.checkThreadQ(base + tpb >= limit_up);
  }

  heap.finalBlockMerge();

  for (int i = threadIdx.x; i < k; i += tpb) {
    out_dists[blockIdx.x * k + i] = smemK[i];
    out_inds[blockIdx.x * k + i]  = smemV[i];
  }
}

}  // namespace

CUVS_EXPORT void haversine_knn_f32(int64_t* out_inds,
                                   float* out_dists,
                                   const void* index,
                                   const void* query,
                                   size_t n_index_rows,
                                   size_t n_query_rows,
                                   int k,
                                   bool is_half,
                                   cudaStream_t stream)
{
  haversine_knn_f32_local_kernel<int64_t, 1024>
    <<<n_query_rows, 128, 0, stream>>>(out_inds, out_dists, index, query, n_index_rows, k, is_half);
}

template void knn_merge_parts(const float* inK,
                              const int64_t* inV,
                              float* outK,
                              int64_t* outV,
                              size_t n_samples,
                              int n_parts,
                              int k,
                              cudaStream_t stream,
                              int64_t* translations);

}  // namespace cuvs::neighbors::detail
