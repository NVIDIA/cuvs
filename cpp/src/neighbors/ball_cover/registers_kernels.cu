/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../detail/faiss_select/key_value_block_select.cuh"
#include "registers_kernels.hpp"
#include <cuvs/distance/distance_type.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace cuvs::neighbors::ball_cover::detail {

namespace {

__device__ __forceinline__ void zero_bit_local(std::uint32_t* arr, std::uint32_t h)
{
  const std::uint32_t bit = h & 31u;
  const std::uint32_t idx = h >> 5;
  atomicAnd(arr + idx, ~(1u << bit));
}

__device__ __forceinline__ bool get_bit_local(const std::uint32_t* arr, std::uint32_t h)
{
  return ((arr[h >> 5] >> (h & 31u)) & 1u) != 0u;
}

__device__ __noinline__ float haversine_dist_noinline(float a0, float a1, float b0, float b1)
{
  const float sin_0 = ::sinf(0.5f * (a0 - b0));
  const float sin_1 = ::sinf(0.5f * (a1 - b1));
  const float rdist = sin_0 * sin_0 + ::cosf(a0) * ::cosf(b0) * sin_1 * sin_1;
  return 2.0f * ::asinf(::sqrtf(rdist));
}

__device__ __forceinline__ float compute_low_dim_dist(
  float x0, float x1, float x2, float y0, float y1, float y2, cuvs::distance::DistanceType metric)
{
  if (metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
      metric == cuvs::distance::DistanceType::L2SqrtUnexpanded) {
    const float d0 = x0 - y0;
    const float d1 = x1 - y1;
    const float d2 = x2 - y2;
    return ::sqrtf(d0 * d0 + d1 * d1 + d2 * d2);
  }
  if (metric == cuvs::distance::DistanceType::Haversine) {
    return haversine_dist_noinline(x0, x1, y0, y1);
  }
  return -1.0f;
}

template <typename value_idx, typename value_t, typename value_int = std::uint32_t, int tpb = 32>
__global__ void perform_post_filter_registers(const value_t* X,
                                              int64_t n_cols,
                                              const value_idx* R_knn_inds,
                                              const value_t* R_knn_dists,
                                              const value_t* R_radius,
                                              const value_t* landmarks,
                                              int n_landmarks,
                                              value_int bitset_size,
                                              int64_t k,
                                              cuvs::distance::DistanceType metric,
                                              std::uint32_t* output,
                                              float weight = 1.0)
{
  extern __shared__ std::uint32_t shared_mem[];

  for (value_int i = threadIdx.x; i < bitset_size; i += tpb) {
    shared_mem[i] = 0xffffffff;
  }

  __syncthreads();

  const value_t* x_ptr = X + n_cols * blockIdx.x;
  const value_t x0     = (n_cols > 0) ? x_ptr[0] : value_t(0);
  const value_t x1     = (n_cols > 1) ? x_ptr[1] : value_t(0);
  const value_t x2     = (n_cols > 2) ? x_ptr[2] : value_t(0);

  value_t closest_R_dist = R_knn_dists[blockIdx.x * k + (k - 1)];

  for (value_int j = threadIdx.x; j < k; j += tpb) {
    zero_bit_local(shared_mem, (std::uint32_t)R_knn_inds[blockIdx.x * k + j]);
  }

  __syncthreads();

  for (value_int l = threadIdx.x; l < n_landmarks; l += tpb) {
    const value_t* lm = landmarks + (n_cols * l);
    const value_t y0  = (n_cols > 0) ? lm[0] : value_t(0);
    const value_t y1  = (n_cols > 1) ? lm[1] : value_t(0);
    const value_t y2  = (n_cols > 2) ? lm[2] : value_t(0);
    value_t dist      = compute_low_dim_dist(x0, x1, x2, y0, y1, y2, metric);
    if (dist > weight * (closest_R_dist + R_radius[l]) || dist > 3 * closest_R_dist) {
      zero_bit_local(shared_mem, l);
    }
  }

  __syncthreads();

  for (value_int l = threadIdx.x; l < bitset_size; l += tpb) {
    output[blockIdx.x * bitset_size + l] = shared_mem[l];
  }
}

// Unified pass-1 (bitset == nullptr) and pass-2 (bitset != nullptr) register-resident RBC kernel.
// Sharing one 6-config KeyValueBlockSelect family halves multi-arch compile time and fatbin size
// while keeping all pass branches CTA-uniform outside the inner candidate loop.
template <typename value_idx, typename value_t, int warp_q = 32, int thread_q = 2, int tpb = 128>
__global__ void rbc_low_dim_kernel_registers(const value_t* X_reordered,
                                             const value_t* X,
                                             const int64_t n_cols,
                                             const value_idx* R_knn_inds,
                                             const value_t* R_knn_dists,
                                             const value_t* R_radius,
                                             std::uint32_t* bitset,
                                             std::uint32_t bitset_size,
                                             const value_t* R_closest_landmark_dists,
                                             const value_idx* R_indptr,
                                             const value_idx* R_1nn_inds,
                                             const value_t* R_1nn_dists,
                                             value_idx* knn_inds,
                                             value_t* knn_dists,
                                             int64_t n_landmarks,
                                             int64_t k,
                                             cuvs::distance::DistanceType metric,
                                             float weight)
{
  static constexpr int kNumWarps = tpb / 32;

  __shared__ value_t shared_memK[kNumWarps * warp_q];
  using namespace cuvs::neighbors::detail::faiss_select;
  __shared__ KeyValuePair<value_t, value_idx> shared_memV[kNumWarps * warp_q];

  const value_t* x_ptr = X + (n_cols * blockIdx.x);
  const value_t x0     = (n_cols > 0) ? x_ptr[0] : value_t(0);
  const value_t x1     = (n_cols > 1) ? x_ptr[1] : value_t(0);
  const value_t x2     = (n_cols > 2) ? x_ptr[2] : value_t(0);
  KeyValueBlockSelect<value_t, value_idx, false, Comparator<value_t>, warp_q, thread_q, tpb> heap(
    std::numeric_limits<value_t>::max(),
    std::numeric_limits<value_t>::max(),
    -1,
    shared_memK,
    shared_memV,
    k);

  const bool is_pass_two    = (bitset != nullptr);
  const int64_t stage_begin = is_pass_two ? -1 : 0;
  const int64_t stage_end   = is_pass_two ? n_landmarks : k;
  const value_t min_R_dist  = is_pass_two ? value_t(0) : R_knn_dists[blockIdx.x * k + (k - 1)];

  for (int64_t stage = stage_begin; stage <= stage_end; ++stage) {
    const bool is_init       = is_pass_two && (stage == -1);
    const bool is_flush      = (stage == stage_end);
    value_idx R_start_offset = 0;
    int64_t R_size           = 0;
    int64_t limit_up         = tpb;

    if (is_init) {
      R_size   = k;
      limit_up = ((k + tpb - 1) / tpb) * tpb;
    } else if (!is_flush) {
      value_idx cur_R_ind = 0;
      if (is_pass_two) {
        cur_R_ind = stage;
        if (!get_bit_local(bitset + (blockIdx.x * bitset_size),
                           static_cast<std::uint32_t>(cur_R_ind))) {
          continue;
        }
      } else {
        value_t cur_R_dist = R_knn_dists[blockIdx.x * k + stage];
        cur_R_ind          = R_knn_inds[blockIdx.x * k + stage];
        if (cur_R_dist > weight * (min_R_dist + R_radius[cur_R_ind])) { continue; }
        if (cur_R_dist > 3 * min_R_dist) { return; }
      }
      R_start_offset          = R_indptr[cur_R_ind];
      value_idx R_stop_offset = R_indptr[cur_R_ind + 1];
      R_size                  = R_stop_offset - R_start_offset;
      limit_up                = ((static_cast<int64_t>(R_size) + tpb - 1) / tpb) * tpb;
    }

    for (int64_t base = 0; base < limit_up; base += tpb) {
      int64_t i = base + threadIdx.x;
      if (is_init) {
        if (i < k) {
          value_idx ind = knn_inds[blockIdx.x * k + i];
          heap.addThreadQ(knn_dists[blockIdx.x * k + i], R_closest_landmark_dists[ind], ind);
        }
      } else if (!is_flush && i < R_size) {
        value_idx cur_candidate_ind = R_1nn_inds[R_start_offset + i];
        value_t cur_candidate_dist  = R_1nn_dists[R_start_offset + i];

        value_t z = heap.warpKTopRDist == 0.00 ? 0.0
                                               : (abs(heap.warpKTop - heap.warpKTopRDist) *
                                                    abs(heap.warpKTopRDist - cur_candidate_dist) -
                                                  heap.warpKTop * cur_candidate_dist) /
                                                   heap.warpKTopRDist;
        z         = isnan(z) || isinf(z) ? 0.0 : z;

        value_t dist = std::numeric_limits<value_t>::max();
        if (z <= heap.warpKTop) {
          const value_t* y_ptr = X_reordered + (n_cols * (R_start_offset + i));
          const value_t y0     = (n_cols > 0) ? y_ptr[0] : value_t(0);
          const value_t y1     = (n_cols > 1) ? y_ptr[1] : value_t(0);
          const value_t y2     = (n_cols > 2) ? y_ptr[2] : value_t(0);
          dist                 = compute_low_dim_dist(x0, x1, x2, y0, y1, y2, metric);
        }

        heap.addThreadQ(dist, cur_candidate_dist, cur_candidate_ind);
      }
      heap.checkThreadQ(is_flush);
    }
  }

  heap.finalBlockMerge();

  for (std::uint32_t i = threadIdx.x; i < k; i += tpb) {
    knn_dists[blockIdx.x * k + i] = shared_memK[i];
    knn_inds[blockIdx.x * k + i]  = shared_memV[i].value;
  }
}

}  // namespace
void launch_registers(const float* reordered,
                      const float* query,
                      int64_t n_query_rows,
                      int64_t n,
                      int64_t k,
                      const int64_t* R_knn_inds,
                      const float* R_knn_dists,
                      const float* radius,
                      uint32_t* bitset,
                      uint32_t bitset_size,
                      const float* closest,
                      const int64_t* indptr,
                      const int64_t* cols,
                      const float* landmark_dists,
                      int64_t* inds,
                      float* dists,
                      int64_t landmarks,
                      cuvs::distance::DistanceType metric,
                      float weight,
                      cudaStream_t stream)
{
  auto launch = [&](auto warp_q_tag, auto thread_q_tag, auto tpb_tag) {
    constexpr int warp_q   = decltype(warp_q_tag)::value;
    constexpr int thread_q = decltype(thread_q_tag)::value;
    constexpr int tpb      = decltype(tpb_tag)::value;
    rbc_low_dim_kernel_registers<int64_t, float, warp_q, thread_q, tpb>
      <<<n_query_rows, tpb, 0, stream>>>(reordered,
                                         query,
                                         n,
                                         R_knn_inds,
                                         R_knn_dists,
                                         radius,
                                         bitset,
                                         bitset_size,
                                         closest,
                                         indptr,
                                         cols,
                                         landmark_dists,
                                         inds,
                                         dists,
                                         landmarks,
                                         k,
                                         metric,
                                         weight);
  };

  if (k <= 32) {
    launch(std::integral_constant<int, 32>{},
           std::integral_constant<int, 2>{},
           std::integral_constant<int, 128>{});
  } else if (k <= 64) {
    launch(std::integral_constant<int, 64>{},
           std::integral_constant<int, 3>{},
           std::integral_constant<int, 128>{});
  } else if (k <= 128) {
    launch(std::integral_constant<int, 128>{},
           std::integral_constant<int, 3>{},
           std::integral_constant<int, 128>{});
  } else if (k <= 256) {
    launch(std::integral_constant<int, 256>{},
           std::integral_constant<int, 4>{},
           std::integral_constant<int, 128>{});
  } else if (k <= 512) {
    launch(std::integral_constant<int, 512>{},
           std::integral_constant<int, 8>{},
           std::integral_constant<int, 64>{});
  } else if (k <= 1024) {
    launch(std::integral_constant<int, 1024>{},
           std::integral_constant<int, 8>{},
           std::integral_constant<int, 64>{});
  }
}

void launch_post_filter(int64_t rows,
                        const float* query,
                        int64_t n,
                        const int64_t* knn_inds,
                        const float* knn_dists,
                        const float* radius,
                        const float* R,
                        int64_t landmarks,
                        uint32_t bitset_size,
                        int64_t k,
                        cuvs::distance::DistanceType metric,
                        uint32_t* bits,
                        float weight,
                        cudaStream_t stream)
{
  perform_post_filter_registers<int64_t, float, uint32_t, 128>
    <<<rows, 128, bitset_size * sizeof(uint32_t), stream>>>(
      query, n, knn_inds, knn_dists, radius, R, landmarks, bitset_size, k, metric, bits, weight);
}

}  // namespace cuvs::neighbors::ball_cover::detail
