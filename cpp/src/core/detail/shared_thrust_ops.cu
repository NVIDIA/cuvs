/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "shared_primitives_kernels.hpp"
#include "shared_thrust_ops.hpp"

#include "../../cluster/detail/kmeans_balanced_kernels.hpp"
#include "../../cluster/detail/single_linkage_ops.hpp"
#include "../../distance/top_1_nn_double_kernels.hpp"
#include "../../distance/top_1_nn_float_internal.hpp"
#include "../../neighbors/ball_cover/ball_cover_kernels.hpp"
#include "../../neighbors/ball_cover/registers_eps_kernels.hpp"
#include "../../neighbors/composite/index_kernels.hpp"
#include "../../neighbors/detail/ann_mapping.cuh"
#include "../../neighbors/detail/cagra/graph_shared_optimize_kernels.hpp"
#include "../../neighbors/ivf_flat/ivf_flat_helpers_kernels.hpp"
#include "../../preprocessing/quantize/detail/binary_kernels.hpp"
#include "../../preprocessing/quantize/detail/rabitq/reductions.cuh"
#include "../../preprocessing/quantize/detail/rabitq/tight_start_constants.cuh"
#include "../../preprocessing/quantize/detail/scalar_kernels.hpp"

#include <cuvs/core/export.hpp>

#include <raft/core/error.hpp>
#include <raft/core/kvp.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/reduction.cuh>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cub/device/device_merge_sort.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_segmented_sort.cuh>
#include <cub/warp/warp_reduce.cuh>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/stream>
#include <curand_philox4x32_x.h>
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/gather.h>
#include <thrust/scatter.h>
#include <thrust/sequence.h>
#include <thrust/tabulate.h>
#include <thrust/transform.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace cuvs::core::detail::shared_ops {
namespace {

namespace utils = cuvs::spatial::knn::detail::utils;

template <typename IdxT, typename DataT>
using KvpT = raft::KeyValuePair<IdxT, DataT>;

template <typename IntT>
struct int_to_scaled_float_op {
  float scale;
  __device__ __forceinline__ float operator()(IntT v) const
  {
    return static_cast<float>(v) * scale;
  }
};

template <typename ScoreInT>
struct postprocess_distances_op {
  bool take_sqrt;
  float scale;
  __device__ __forceinline__ float operator()(ScoreInT x) const
  {
    float v = static_cast<float>(x);
    if (take_sqrt) { v = sqrtf(v); }
    if (scale != 1.0f) { v *= scale; }
    return v;
  }
};

struct sorted_transition_op {
  const int64_t* sorted;
  __device__ __forceinline__ int64_t operator()(size_t i) const
  {
    return (i > 0 && sorted[i] != sorted[i - 1]) ? int64_t{1} : int64_t{0};
  }
};

struct is_non_finite_u32_op {
  __device__ __forceinline__ uint32_t operator()(float v) const
  {
    return (isnan(v) || isinf(v)) ? 1u : 0u;
  }
};

}  // namespace

void fill_f32(float* dst, size_t n, float val, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::fill_n(rmm::exec_policy_nosync(cuda::stream_ref{stream}), dst, n, val);
}

void fill_f64(double* dst, size_t n, double val, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::fill_n(rmm::exec_policy_nosync(cuda::stream_ref{stream}), dst, n, val);
}

void fill_i32(int* dst, size_t n, int val, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::fill_n(rmm::exec_policy_nosync(cuda::stream_ref{stream}), dst, n, val);
}

void fill_u32(uint32_t* dst, size_t n, uint32_t val, cudaStream_t stream)
{
  fill_i32(reinterpret_cast<int*>(dst), n, static_cast<int>(val), stream);
}

void fill_i64(int64_t* dst, size_t n, int64_t val, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::fill_n(rmm::exec_policy_nosync(cuda::stream_ref{stream}), dst, n, val);
}

void fill_kvp_f32_i32(void* dst, size_t n, int key, float val, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::fill_n(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                 static_cast<KvpT<int, float>*>(dst),
                 n,
                 KvpT<int, float>{key, val});
}

void fill_kvp_f32_i64(void* dst, size_t n, int64_t key, float val, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::fill_n(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                 static_cast<KvpT<int64_t, float>*>(dst),
                 n,
                 KvpT<int64_t, float>{key, val});
}

void fill_kvp_f64_i32(void* dst, size_t n, int key, double val, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::fill_n(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                 static_cast<KvpT<int, double>*>(dst),
                 n,
                 KvpT<int, double>{key, val});
}

void fill_kvp_f64_i64(void* dst, size_t n, int64_t key, double val, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::fill_n(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                 static_cast<KvpT<int64_t, double>*>(dst),
                 n,
                 KvpT<int64_t, double>{key, val});
}

void sequence_i64(int64_t* dst, size_t n, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::sequence(rmm::exec_policy_nosync(cuda::stream_ref{stream}), dst, dst + n, int64_t{0});
}

void sequence_u32(uint32_t* dst, size_t n, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::sequence(rmm::exec_policy_nosync(cuda::stream_ref{stream}), dst, dst + n, uint32_t{0});
}

void cast_i32_to_i64(int64_t* dst, const int* src, size_t n, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::copy(rmm::exec_policy_nosync(cuda::stream_ref{stream}), src, src + n, dst);
}

void cast_f16_to_f32(float* dst, const half* src, size_t n, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                    src,
                    src + n,
                    dst,
                    [] __device__(half x) -> float { return __half2float(x); });
}

void cast_f32_to_f16(half* dst, const float* src, size_t n, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                    src,
                    src + n,
                    dst,
                    [] __device__(float x) -> half { return __float2half(x); });
}

void cast_i8_to_f32(float* dst, const int8_t* src, size_t n, float scale, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                    src,
                    src + n,
                    dst,
                    int_to_scaled_float_op<int8_t>{scale});
}

void cast_u8_to_f32(float* dst, const uint8_t* src, size_t n, float scale, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                    src,
                    src + n,
                    dst,
                    int_to_scaled_float_op<uint8_t>{scale});
}

void add_arrays_f32(float* out, const float* a, const float* b, size_t n, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::transform(
    rmm::exec_policy_nosync(cuda::stream_ref{stream}), a, a + n, b, out, cuda::std::plus<float>{});
}

void add_arrays_f64(double* out, const double* a, const double* b, size_t n, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::transform(
    rmm::exec_policy_nosync(cuda::stream_ref{stream}), a, a + n, b, out, cuda::std::plus<double>{});
}

void add_arrays_u32(
  uint32_t* out, const uint32_t* a, const uint32_t* b, size_t n, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                    a,
                    a + n,
                    b,
                    out,
                    cuda::std::plus<uint32_t>{});
}

void add_arrays_u64(unsigned long long* out,
                    const unsigned long long* a,
                    const unsigned long long* b,
                    size_t n,
                    cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                    a,
                    a + n,
                    b,
                    out,
                    cuda::std::plus<unsigned long long>{});
}

void gather_f32_i64(float* out, const float* in, const int64_t* map, size_t n, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::gather(rmm::exec_policy_nosync(cuda::stream_ref{stream}), map, map + n, in, out);
}

void gather_i64_i64(
  int64_t* out, const int64_t* in, const int64_t* map, size_t n, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::gather(rmm::exec_policy_nosync(cuda::stream_ref{stream}), map, map + n, in, out);
}

void scatter_f32_i64(float* out, const float* in, const int64_t* map, size_t n, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::scatter(rmm::exec_policy_nosync(cuda::stream_ref{stream}), in, in + n, map, out);
}

void scatter_i64_i64(
  int64_t* out, const int64_t* in, const int64_t* map, size_t n, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::scatter(rmm::exec_policy_nosync(cuda::stream_ref{stream}), in, in + n, map, out);
}

void fill_modulo_u32(uint32_t* out, size_t n, size_t mod, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::tabulate(
    rmm::exec_policy_nosync(cuda::stream_ref{stream}),
    out,
    out + n,
    [mod] __device__(size_t tid) -> uint32_t { return static_cast<uint32_t>(tid % mod); });
}

void fill_modulo_i64(int64_t* out, size_t n, size_t mod, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::tabulate(
    rmm::exec_policy_nosync(cuda::stream_ref{stream}),
    out,
    out + n,
    [mod] __device__(size_t tid) -> int64_t { return static_cast<int64_t>(tid % mod); });
}

void fill_div_i64(int64_t* out, size_t n, size_t denom, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::tabulate(
    rmm::exec_policy_nosync(cuda::stream_ref{stream}),
    out,
    out + n,
    [denom] __device__(size_t tid) -> int64_t { return static_cast<int64_t>(tid / denom); });
}

void postprocess_distances_f32(
  float* out, const float* in, size_t n, bool take_sqrt, float scale, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                    in,
                    in + n,
                    out,
                    postprocess_distances_op<float>{take_sqrt, scale});
}

void postprocess_distances_f16_to_f32(
  float* out, const half* in, size_t n, bool take_sqrt, float scale, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                    in,
                    in + n,
                    out,
                    postprocess_distances_op<half>{take_sqrt, scale});
}

void reduce_max_i32(const int* data, size_t n, int* out_max, cudaStream_t stream)
{
  if (n == 0) { return; }
  size_t ws_bytes = 0;
  RAFT_CUDA_TRY(
    cub::DeviceReduce::Max(nullptr, ws_bytes, data, out_max, static_cast<int64_t>(n), stream));
  rmm::device_uvector<char> ws(ws_bytes, stream);
  RAFT_CUDA_TRY(
    cub::DeviceReduce::Max(ws.data(), ws_bytes, data, out_max, static_cast<int64_t>(n), stream));
}

void count_unique_sorted_i64(const int64_t* sorted,
                             size_t n,
                             int64_t* d_transitions,
                             cudaStream_t stream)
{
  if (n == 0) {
    RAFT_CUDA_TRY(cudaMemsetAsync(d_transitions, 0, sizeof(int64_t), stream));
    return;
  }
  auto iter =
    cuda::transform_iterator(cuda::counting_iterator<size_t>(0), sorted_transition_op{sorted});
  size_t ws_bytes = 0;
  RAFT_CUDA_TRY(cub::DeviceReduce::Sum(
    nullptr, ws_bytes, iter, d_transitions, static_cast<int64_t>(n), stream));
  rmm::device_uvector<char> ws(ws_bytes, stream);
  RAFT_CUDA_TRY(cub::DeviceReduce::Sum(
    ws.data(), ws_bytes, iter, d_transitions, static_cast<int64_t>(n), stream));
}

cudaError_t any_non_finite_f32(cudaStream_t stream,
                               const float* data,
                               int64_t count,
                               uint32_t* d_found)
{
  if (count <= 0) { return cudaSuccess; }
  auto it      = cuda::transform_iterator(data, is_non_finite_u32_op{});
  size_t bytes = 0;
  auto err     = cub::DeviceReduce::Reduce(
    nullptr, bytes, it, d_found, count, cuda::maximum<uint32_t>{}, 0u, stream);
  if (err != cudaSuccess) { return err; }
  rmm::device_buffer temp(bytes, cuda::stream_ref{stream});
  return cub::DeviceReduce::Reduce(
    temp.data(), bytes, it, d_found, count, cuda::maximum<uint32_t>{}, 0u, stream);
}

}  // namespace cuvs::core::detail::shared_ops

// ---------------------------------------------------------------------------
// Distance Thrust entry points
// ---------------------------------------------------------------------------

namespace cuvs::distance::detail {
namespace {

template <typename T>
cudaError_t top_1_nn_init_impl(void* output, int64_t m, uint8_t out_kind, cudaStream_t stream)
{
  if (m <= 0) { return cudaSuccess; }
  const size_t n    = static_cast<size_t>(m);
  constexpr T kMaxV = std::numeric_limits<T>::max();
  if constexpr (std::is_same_v<T, float>) {
    if (out_kind == 0) {
      cuvs::core::detail::shared_ops::fill_f32(static_cast<float*>(output), n, kMaxV, stream);
    } else if (out_kind == 1) {
      cuvs::core::detail::shared_ops::fill_kvp_f32_i32(output, n, 0, kMaxV, stream);
    } else {
      cuvs::core::detail::shared_ops::fill_kvp_f32_i64(output, n, 0, kMaxV, stream);
    }
  } else {
    if (out_kind == 0) {
      cuvs::core::detail::shared_ops::fill_f64(static_cast<double*>(output), n, kMaxV, stream);
    } else if (out_kind == 1) {
      cuvs::core::detail::shared_ops::fill_kvp_f64_i32(output, n, 0, kMaxV, stream);
    } else {
      cuvs::core::detail::shared_ops::fill_kvp_f64_i64(output, n, 0, kMaxV, stream);
    }
  }
  return cudaPeekAtLastError();
}

}  // namespace

void widen_i32_to_i64(int64_t* out, const int* in, int n, cudaStream_t stream)
{
  if (n <= 0) { return; }
  cuvs::core::detail::shared_ops::cast_i32_to_i64(out, in, static_cast<size_t>(n), stream);
}

cudaError_t launch_top_1_nn_double_init(void* output,
                                        int64_t m,
                                        uint8_t out_kind,
                                        cudaStream_t stream)
{
  return top_1_nn_init_impl<double>(output, m, out_kind, stream);
}

cudaError_t launch_top_1_nn_float_init(void* output,
                                       int64_t m,
                                       uint8_t out_kind,
                                       cudaStream_t stream)
{
  return top_1_nn_init_impl<float>(output, m, out_kind, stream);
}

}  // namespace cuvs::distance::detail

// ---------------------------------------------------------------------------
// Preprocessing Thrust/CUB entry points
// ---------------------------------------------------------------------------

namespace cuvs::preprocessing::quantize::binary::detail {
namespace {

struct segment_offset_op {
  int64_t stride;
  __host__ __device__ auto operator()(int64_t i) const noexcept -> int64_t { return i * stride; }
};

}  // namespace

void launch_cast_half_to_float(float* dst, const half* src, size_t n, cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::cast_f16_to_f32(dst, src, n, stream);
}

void launch_cast_float_to_half(half* dst, const float* src, size_t n, cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::cast_f32_to_f16(dst, src, n, stream);
}

template <typename T>
void launch_column_medians(const T* sampled,
                           T* transposed_scratch,
                           T* out_medians,
                           size_t num_samples,
                           uint32_t dim_chunk,
                           cudaStream_t stream)
{
  if (num_samples == 0 || dim_chunk == 0) { return; }
  const int64_t num_items = static_cast<int64_t>(dim_chunk) * static_cast<int64_t>(num_samples);
  const T* cols_major     = sampled;
  if (dim_chunk > 1) {
    thrust::tabulate(rmm::exec_policy_nosync(stream),
                     transposed_scratch,
                     transposed_scratch + num_items,
                     [sampled, num_samples, dim_chunk] __device__(int64_t idx) -> T {
                       const size_t col = static_cast<size_t>(idx) / num_samples;
                       const size_t row = static_cast<size_t>(idx) % num_samples;
                       return sampled[row * dim_chunk + col];
                     });
    cols_major = transposed_scratch;
  }

  rmm::device_uvector<T> sorted_cols(static_cast<size_t>(num_items), stream);
  auto segment_offsets = cuda::transform_iterator(
    cuda::counting_iterator<int64_t>(0), segment_offset_op{static_cast<int64_t>(num_samples)});
  size_t sort_ws_bytes = 0;
  RAFT_CUDA_TRY(cub::DeviceSegmentedSort::SortKeys(nullptr,
                                                   sort_ws_bytes,
                                                   cols_major,
                                                   sorted_cols.data(),
                                                   num_items,
                                                   static_cast<int64_t>(dim_chunk),
                                                   segment_offsets,
                                                   segment_offsets + 1,
                                                   stream));
  rmm::device_uvector<char> sort_ws(std::max<size_t>(sort_ws_bytes, 1), stream);
  RAFT_CUDA_TRY(cub::DeviceSegmentedSort::SortKeys(sort_ws.data(),
                                                   sort_ws_bytes,
                                                   cols_major,
                                                   sorted_cols.data(),
                                                   num_items,
                                                   static_cast<int64_t>(dim_chunk),
                                                   segment_offsets,
                                                   segment_offsets + 1,
                                                   stream));

  const size_t median_idx = (num_samples - 1) / 2;
  const T* sorted_ptr     = sorted_cols.data();
  thrust::tabulate(rmm::exec_policy_nosync(stream),
                   out_medians,
                   out_medians + dim_chunk,
                   [sorted_ptr, num_samples, median_idx] __device__(uint32_t col) -> T {
                     return sorted_ptr[static_cast<size_t>(col) * num_samples + median_idx];
                   });
}

template void launch_column_medians<double>(
  const double*, double*, double*, size_t, uint32_t, cudaStream_t);
template void launch_column_medians<float>(
  const float*, float*, float*, size_t, uint32_t, cudaStream_t);
template void launch_column_medians<half>(
  const half*, half*, half*, size_t, uint32_t, cudaStream_t);

}  // namespace cuvs::preprocessing::quantize::binary::detail

namespace cuvs::preprocessing::quantize::rabitq::detail {
namespace {

__device__ __forceinline__ float evaluate_rescale_sample_warp(
  const float* __restrict__ s_xp_norm, int D, int EX_BITS, float t, int lane_id)
{
  constexpr float kEps = 1e-5f;
  const int max_code   = (1 << EX_BITS) - 1;
  float numerator      = 0.0f;
  float sqr_denom      = (lane_id == 0) ? static_cast<float>(D) * 0.25f : 0.0f;

  for (int j = lane_id; j < D; j += 32) {
    const float val     = fabsf(s_xp_norm[j]);
    const int quantized = min(__float2int_rd(t * val + kEps), max_code);
    numerator += (quantized + 0.5f) * val;
    sqr_denom += quantized * quantized + quantized;
  }

  numerator = raft::warpReduce(numerator);
  sqr_denom = raft::warpReduce(sqr_denom);
  return numerator / sqrtf(sqr_denom);
}

__device__ float compute_best_rescale_parallel_raw(float* s_xp_norm,
                                                   int D,
                                                   int EX_BITS,
                                                   float* reuse_space,
                                                   int BlockSize,
                                                   int n_coarse_samples,
                                                   int n_fine_samples)
{
  const int tid     = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int nWarps  = BlockSize / 32;

  constexpr float kEps = 1e-5f;
  constexpr int kNEnum = 10;
  int coarse_samples   = n_coarse_samples > 1 ? n_coarse_samples : 1;
  int fine_samples     = n_fine_samples > 1 ? n_fine_samples : 1;
  int coarse_denom     = coarse_samples > 1 ? coarse_samples - 1 : 1;
  int fine_denom       = fine_samples > 1 ? fine_samples - 1 : 1;

  float local_max = 0.0f;
  for (int i = tid; i < D; i += BlockSize) {
    local_max = fmaxf(local_max, fabsf(s_xp_norm[i]));
  }

  float* s_reduce = reuse_space;
  s_reduce[tid]   = local_max;
  __syncthreads();
  for (int stride = BlockSize / 2; stride > 0; stride >>= 1) {
    if (tid < stride) { s_reduce[tid] = fmaxf(s_reduce[tid], s_reduce[tid + stride]); }
    __syncthreads();
  }
  __shared__ float max_o_shared;
  if (tid == 0) { max_o_shared = s_reduce[0]; }
  __syncthreads();
  const float max_o = max_o_shared;
  if (max_o < kEps) { return 1.0f; }

  const float t_end   = static_cast<float>((1 << EX_BITS) - 1 + kNEnum) / max_o;
  const float t_start = t_end * d_kTightStart_opt[EX_BITS];

  float* s_warp_ip = reuse_space + BlockSize;
  float* s_warp_t  = s_warp_ip + nWarps;

  __shared__ float s_best_t;

  float best_coarse_ip = 0.0f;
  float best_coarse_t  = t_start;
  for (int base = 0; base < coarse_samples; base += nWarps) {
    const int si = base + warp_id;
    const float tc =
      (si < coarse_samples) ? t_start + (t_end - t_start) * si / coarse_denom : t_start;
    const float ip = (si < coarse_samples)
                       ? evaluate_rescale_sample_warp(s_xp_norm, D, EX_BITS, tc, lane_id)
                       : 0.0f;
    if (lane_id == 0 && ip > best_coarse_ip) {
      best_coarse_ip = ip;
      best_coarse_t  = tc;
    }
  }

  if (lane_id == 0) {
    s_warp_ip[warp_id] = best_coarse_ip;
    s_warp_t[warp_id]  = best_coarse_t;
  }
  __syncthreads();

  if (warp_id == 0) {
    float ip = (lane_id < nWarps) ? s_warp_ip[lane_id] : -1.0f;
    float tc = (lane_id < nWarps) ? s_warp_t[lane_id] : 0.0f;
    for (int s = 16; s > 0; s >>= 1) {
      float oi = __shfl_down_sync(0xFFFFFFFFu, ip, s);
      float ot = __shfl_down_sync(0xFFFFFFFFu, tc, s);
      if (oi > ip) {
        ip = oi;
        tc = ot;
      }
    }
    if (lane_id == 0) { s_best_t = tc; }
  }
  __syncthreads();

  const float center_t   = s_best_t;
  const float range      = (t_end - t_start) / coarse_samples;
  const float fine_start = fmaxf(t_start, center_t - range);
  const float fine_end   = fminf(t_end, center_t + range);

  float best_fine_ip = 0.0f;
  float best_fine_t  = center_t;
  for (int base = 0; base < fine_samples; base += nWarps) {
    const int si = base + warp_id;
    const float tf =
      (si < fine_samples) ? fine_start + (fine_end - fine_start) * si / fine_denom : center_t;
    const float ip =
      (si < fine_samples) ? evaluate_rescale_sample_warp(s_xp_norm, D, EX_BITS, tf, lane_id) : 0.0f;
    if (lane_id == 0 && ip > best_fine_ip) {
      best_fine_ip = ip;
      best_fine_t  = tf;
    }
  }

  if (lane_id == 0) {
    s_warp_ip[warp_id] = best_fine_ip;
    s_warp_t[warp_id]  = best_fine_t;
  }
  __syncthreads();

  if (warp_id == 0) {
    float ip = (lane_id < nWarps) ? s_warp_ip[lane_id] : -1.0f;
    float tf = (lane_id < nWarps) ? s_warp_t[lane_id] : 0.0f;
    for (int s = 16; s > 0; s >>= 1) {
      float oi = __shfl_down_sync(0xFFFFFFFFu, ip, s);
      float ot = __shfl_down_sync(0xFFFFFFFFu, tf, s);
      if (oi > ip) {
        ip = oi;
        tf = ot;
      }
    }
    if (lane_id == 0) { s_best_t = tf; }
  }
  __syncthreads();

  return s_best_t;
}

__global__ void rabitq_rescale_sample_kernel(float* __restrict__ output_factors,
                                             int rows,
                                             int cols,
                                             int ex_bits,
                                             unsigned long long seed,
                                             int coarse_samples,
                                             int fine_samples)
{
  const int row_id = blockIdx.x;
  if (row_id >= rows) return;

  const int tid        = threadIdx.x;
  const int block_size = blockDim.x;

  extern __shared__ float shared_mem[];
  float* row_data    = shared_mem;
  float* reuse_space = &row_data[cols];

  const uint64_t thread_seq =
    static_cast<uint64_t>(row_id) * static_cast<uint64_t>(block_size) + tid;
  uint2 key;
  key.x                  = static_cast<uint32_t>(seed & 0xFFFFFFFFu);
  key.y                  = static_cast<uint32_t>(seed >> 32);
  constexpr float kScale = 2.3283064365386963e-10f;
  constexpr float kTwoPi = 6.2831853071795864769f;

  uint32_t ctr_idx = 0;
  float local_sum  = 0.0f;
  for (int i = tid; i < cols; i += 2 * block_size) {
    uint4 ctr;
    ctr.x           = static_cast<uint32_t>(thread_seq & 0xFFFFFFFFu);
    ctr.y           = static_cast<uint32_t>(thread_seq >> 32);
    ctr.z           = ctr_idx++;
    ctr.w           = 0u;
    const uint4 r   = curand_Philox4x32_10(ctr, key);
    const float u1  = (static_cast<float>(r.x) + 0.5f) * kScale;
    const float u2  = (static_cast<float>(r.y) + 0.5f) * kScale;
    const float rad = sqrtf(-2.0f * logf(u1));
    float s, c;
    sincosf(kTwoPi * u2, &s, &c);
    const float z0 = rad * c;
    const float z1 = rad * s;

    row_data[i] = z0;
    local_sum += z0 * z0;
    if (i + block_size < cols) {
      row_data[i + block_size] = z1;
      local_sum += z1 * z1;
    }
  }

  float total_sum = 0.0f;
  if (block_size == 128) {
    total_sum = blockred::blockAllReduceSum<128>(local_sum);
  } else if (block_size == 256) {
    total_sum = blockred::blockAllReduceSum<256>(local_sum);
  } else {
    total_sum = blockred::blockAllReduceSum<512>(local_sum);
  }
  const float inv_norm = rsqrtf(total_sum);

  for (int i = tid; i < cols; i += block_size) {
    row_data[i] = fabsf(row_data[i] * inv_norm);
  }
  __syncthreads();

  const float rescale_factor = compute_best_rescale_parallel_raw(
    row_data, cols, ex_bits, reuse_space, block_size, coarse_samples, fine_samples);

  if (tid == 0) { output_factors[row_id] = rescale_factor; }
}

}  // namespace

cudaError_t launch_pipeline_rescale_sample_raw(cudaStream_t stream,
                                               int block_size,
                                               size_t shared_mem_size,
                                               float* d_factors,
                                               int rows,
                                               int dim,
                                               int ex_bits,
                                               uint64_t seed,
                                               int coarse_samples,
                                               int fine_samples)
{
  if (shared_mem_size > 48000) {
    cudaError_t err = cudaFuncSetAttribute(
      rabitq_rescale_sample_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_mem_size);
    if (err != cudaSuccess) { return err; }
  }
  rabitq_rescale_sample_kernel<<<rows, block_size, shared_mem_size, stream>>>(
    d_factors, rows, dim, ex_bits, seed, coarse_samples, fine_samples);
  return cudaPeekAtLastError();
}

cudaError_t launch_pipeline_pad_rows_raw(
  cudaStream_t stream, const float* d_src, float* d_dst, size_t N, size_t dim, size_t D)
{
  const size_t total = N * D;
  if (total == 0) { return cudaSuccess; }
  thrust::tabulate(rmm::exec_policy_nosync(stream),
                   d_dst,
                   d_dst + total,
                   [d_src, dim, D] __device__(size_t idx) -> float {
                     const size_t row = idx / D;
                     const size_t col = idx % D;
                     return (col < dim) ? d_src[row * dim + col] : 0.0f;
                   });
  return cudaPeekAtLastError();
}

cudaError_t launch_pipeline_subtract_row_raw(
  cudaStream_t stream, float* d_residuals, const float* d_centroid, size_t N, size_t D)
{
  const size_t total = N * D;
  if (total == 0) { return cudaSuccess; }
  thrust::for_each(rmm::exec_policy_nosync(stream),
                   cuda::counting_iterator<size_t>(0),
                   cuda::counting_iterator<size_t>(total),
                   [d_residuals, d_centroid, D] __device__(size_t idx) {
                     d_residuals[idx] -= d_centroid[idx % D];
                   });
  return cudaPeekAtLastError();
}

}  // namespace cuvs::preprocessing::quantize::rabitq::detail

namespace cuvs::preprocessing::quantize::scalar::detail {
namespace {

template <class T>
struct fp_lt_op {
  __host__ __device__ bool operator()(const T& a, const T& b) const
  {
    if constexpr (std::is_same_v<T, half>) {
      return __half2float(a) < __half2float(b);
    } else {
      return a < b;
    }
  }
};

template <typename T, typename QuantI>
inline void compute_scale_offset(T min_val, T max_val, double& scalar, double& offset)
{
  double d_min, d_max;
  if constexpr (std::is_same_v<T, half>) {
    d_min = static_cast<double>(__half2float(min_val));
    d_max = static_cast<double>(__half2float(max_val));
  } else {
    d_min = static_cast<double>(min_val);
    d_max = static_cast<double>(max_val);
  }
  const double q_min = static_cast<double>(std::numeric_limits<QuantI>::min());
  const double q_max = static_cast<double>(std::numeric_limits<QuantI>::max());
  scalar             = (d_max > d_min) ? ((q_max - q_min) / (d_max - d_min)) : 1.0;
  offset             = q_min - d_min * scalar;
}

}  // namespace

template <typename T>
size_t quantile_sort_workspace_bytes(int64_t n, cudaStream_t stream)
{
  size_t sort_ws_bytes = 0;
  RAFT_CUDA_TRY(cub::DeviceMergeSort::SortKeys(
    nullptr, sort_ws_bytes, static_cast<T*>(nullptr), n, fp_lt_op<T>{}, stream));
  return sort_ws_bytes;
}

template <typename T>
void launch_quantile_sort(
  void* workspace, size_t workspace_bytes, T* data, int64_t n, cudaStream_t stream)
{
  if (n <= 0) { return; }
  RAFT_CUDA_TRY(
    cub::DeviceMergeSort::SortKeys(workspace, workspace_bytes, data, n, fp_lt_op<T>{}, stream));
}

template <typename T, typename QuantI>
void launch_scalar_quantize(
  const T* in, QuantI* out, int64_t n, T min_val, T max_val, cudaStream_t stream)
{
  if (n <= 0) { return; }
  double scalar = 1.0, offset = 0.0;
  compute_scale_offset<T, QuantI>(min_val, max_val, scalar, offset);
  constexpr QuantI q_min = std::numeric_limits<QuantI>::min();
  constexpr QuantI q_max = std::numeric_limits<QuantI>::max();
  fp_lt_op<T> lt{};
  thrust::transform(rmm::exec_policy_nosync(stream),
                    in,
                    in + n,
                    out,
                    [min_val, max_val, scalar, offset, lt] __device__(T x) -> QuantI {
                      if (!lt(min_val, x)) { return q_min; }
                      if (!lt(x, max_val)) { return q_max; }
                      double xd;
                      if constexpr (std::is_same_v<T, half>) {
                        xd = static_cast<double>(__half2float(x));
                      } else {
                        xd = static_cast<double>(x);
                      }
                      return static_cast<QuantI>(lroundf(scalar * xd + offset));
                    });
}

template <typename T, typename QuantI>
void launch_scalar_dequantize(
  const QuantI* in, T* out, int64_t n, T min_val, T max_val, cudaStream_t stream)
{
  if (n <= 0) { return; }
  double scalar = 1.0, offset = 0.0;
  compute_scale_offset<T, QuantI>(min_val, max_val, scalar, offset);
  thrust::transform(
    rmm::exec_policy_nosync(stream), in, in + n, out, [scalar, offset] __device__(QuantI x) -> T {
      const double val = (static_cast<double>(x) - offset) / scalar;
      if constexpr (std::is_same_v<T, half>) {
        return __float2half(static_cast<float>(val));
      } else {
        return static_cast<T>(val);
      }
    });
}

#define INST_SCALAR_KERNELS(T)                                                                     \
  template size_t quantile_sort_workspace_bytes<T>(int64_t, cudaStream_t);                         \
  template void launch_quantile_sort<T>(void*, size_t, T*, int64_t, cudaStream_t);                 \
  template void launch_scalar_quantize<T, int8_t>(const T*, int8_t*, int64_t, T, T, cudaStream_t); \
  template void launch_scalar_dequantize<T, int8_t>(const int8_t*, T*, int64_t, T, T, cudaStream_t);

INST_SCALAR_KERNELS(double)
INST_SCALAR_KERNELS(float)
INST_SCALAR_KERNELS(half)

#undef INST_SCALAR_KERNELS

}  // namespace cuvs::preprocessing::quantize::scalar::detail

// ---------------------------------------------------------------------------
// Cluster Thrust/CUB entry points
// ---------------------------------------------------------------------------

namespace cuvs::cluster::agglomerative::detail {

void fill_pairwise_indices_i32(int* indices, size_t m, size_t nnz, cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::fill_modulo_u32(
    reinterpret_cast<uint32_t*>(indices), nnz, m, stream);
}

void fill_pairwise_indices_i64(int64_t* indices, size_t m, size_t nnz, cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::fill_modulo_i64(indices, nnz, m, stream);
}

void set_pairwise_indptr_and_diag_i32(int* indptr, float* data, int m, cudaStream_t stream)
{
  const size_t um = static_cast<size_t>(m);
  thrust::for_each(rmm::exec_policy_nosync(stream),
                   cuda::counting_iterator<size_t>(0),
                   cuda::counting_iterator<size_t>(um + 1),
                   [indptr, data, um] __device__(size_t i) {
                     indptr[i] = static_cast<int>(i * um);
                     if (i < um) { data[i * um + i] = std::numeric_limits<float>::max(); }
                   });
}

void set_pairwise_indptr_and_diag_i64(int64_t* indptr, float* data, int64_t m, cudaStream_t stream)
{
  const size_t um = static_cast<size_t>(m);
  thrust::for_each(rmm::exec_policy_nosync(stream),
                   cuda::counting_iterator<size_t>(0),
                   cuda::counting_iterator<size_t>(um + 1),
                   [indptr, data, um] __device__(size_t i) {
                     indptr[i] = static_cast<int64_t>(i * um);
                     if (i < um) { data[i * um + i] = std::numeric_limits<float>::max(); }
                   });
}

void self_loop_max_i64(
  const int64_t* rows, const int64_t* cols, float* vals, size_t nnz, cudaStream_t stream)
{
  if (nnz == 0) { return; }
  thrust::for_each(rmm::exec_policy_nosync(stream),
                   cuda::counting_iterator<size_t>(0),
                   cuda::counting_iterator<size_t>(nnz),
                   [rows, cols, vals] __device__(size_t tid) {
                     if (rows[tid] == cols[tid]) { vals[tid] = std::numeric_limits<float>::max(); }
                   });
}

void fill_coo_rows_div_k_i64(int64_t* rows, size_t nnz, size_t k, cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::fill_div_i64(rows, nnz, k, stream);
}

void cast_i64_to_i32(int* dst, const int64_t* src, size_t n, cudaStream_t stream)
{
  cuvs::core::detail::launch_cast_i64_to_i32(stream, src, dst, static_cast<int64_t>(n));
}

void cast_i32_to_i64(int64_t* dst, const int* src, size_t n, cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::cast_i32_to_i64(dst, src, n, stream);
}

void extract_diagonal_and_apply_mr_i64(float* out,
                                       const float* mat,
                                       size_t n,
                                       const float* core_dists,
                                       const int64_t* u_idx,
                                       const int64_t* v_idx,
                                       cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::tabulate(rmm::exec_policy_nosync(stream),
                   out,
                   out + n,
                   [mat, n, core_dists, u_idx, v_idx] __device__(size_t tid) -> float {
                     float d = mat[tid * n + tid];
                     if (core_dists != nullptr) {
                       d = fmaxf(d, fmaxf(core_dists[u_idx[tid]], core_dists[v_idx[tid]]));
                     }
                     return d;
                   });
}

void max_element_i32(const int* data, size_t n, int* out_max, cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::reduce_max_i32(data, n, out_max, stream);
}

void write_levels_i32(const int* children, int* parents, int n_vertices, cudaStream_t stream)
{
  if (n_vertices <= 0) { return; }
  thrust::for_each(rmm::exec_policy_nosync(stream),
                   cuda::counting_iterator<int>(0),
                   cuda::counting_iterator<int>(n_vertices),
                   [children, parents] __device__(int tid) { parents[children[tid]] = tid / 2; });
}

void write_root_labels_i32(const int* label_roots,
                           int* labels,
                           size_t n_clusters,
                           cudaStream_t stream)
{
  if (n_clusters == 0) { return; }
  thrust::for_each(rmm::exec_policy_nosync(stream),
                   cuda::counting_iterator<size_t>(0),
                   cuda::counting_iterator<size_t>(n_clusters),
                   [label_roots, labels] __device__(size_t tid) {
                     labels[label_roots[tid]] = static_cast<int>(tid);
                   });
}

void gather_col_batch_f32_i64(float* tmp,
                              const float* X,
                              const int64_t* map,
                              size_t n_rows,
                              size_t n_cols,
                              size_t col_offset,
                              size_t cb,
                              cudaStream_t stream)
{
  const size_t total = n_rows * cb;
  if (total == 0) { return; }
  thrust::tabulate(rmm::exec_policy_nosync(stream),
                   tmp,
                   tmp + total,
                   [X, map, n_cols, col_offset, cb] __device__(size_t tid) -> float {
                     const size_t r = tid / cb;
                     const size_t c = tid - r * cb;
                     return X[static_cast<size_t>(map[r]) * n_cols + (col_offset + c)];
                   });
}

void scatter_col_batch_f32_i64(float* tmp,
                               const float* X,
                               const int64_t* map,
                               size_t n_rows,
                               size_t n_cols,
                               size_t col_offset,
                               size_t cb,
                               cudaStream_t stream)
{
  const size_t total = n_rows * cb;
  if (total == 0) { return; }
  thrust::for_each(rmm::exec_policy_nosync(stream),
                   cuda::counting_iterator<size_t>(0),
                   cuda::counting_iterator<size_t>(total),
                   [tmp, X, map, n_cols, col_offset, cb] __device__(size_t tid) {
                     const size_t r                            = tid / cb;
                     const size_t c                            = tid - r * cb;
                     tmp[static_cast<size_t>(map[r]) * cb + c] = X[r * n_cols + (col_offset + c)];
                   });
}

void copy_col_batch_back_f32_i64(float* X,
                                 const float* tmp,
                                 size_t n_rows,
                                 size_t n_cols,
                                 size_t col_offset,
                                 size_t cb,
                                 cudaStream_t stream)
{
  const size_t total = n_rows * cb;
  if (total == 0) { return; }
  thrust::for_each(rmm::exec_policy_nosync(stream),
                   cuda::counting_iterator<size_t>(0),
                   cuda::counting_iterator<size_t>(total),
                   [X, tmp, n_cols, col_offset, cb] __device__(size_t tid) {
                     const size_t r                   = tid / cb;
                     const size_t c                   = tid - r * cb;
                     X[r * n_cols + (col_offset + c)] = tmp[tid];
                   });
}

void iota_i64(int64_t* out, size_t n, cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::sequence_i64(out, n, stream);
}

void gather_f32_i64(float* out, const float* in, const int64_t* map, size_t n, cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::gather_f32_i64(out, in, map, n, stream);
}

void scatter_f32_i64(float* out, const float* in, const int64_t* map, size_t n, cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::scatter_f32_i64(out, in, map, n, stream);
}

void scatter_i64_i64(
  int64_t* out, const int64_t* in, const int64_t* map, size_t n, cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::scatter_i64_i64(out, in, map, n, stream);
}

void scatter_kvp_i64(SingleLinkageKvp* out,
                     const SingleLinkageKvp* in,
                     const int64_t* map,
                     size_t n,
                     cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::scatter(rmm::exec_policy_nosync(stream), in, in + n, map, out);
}

void remap_kvp_keys_i64(SingleLinkageKvp* kvp,
                        const int64_t* sort_plan,
                        size_t n,
                        cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::for_each(
    rmm::exec_policy_nosync(stream), kvp, kvp + n, [sort_plan] __device__(SingleLinkageKvp & e) {
      e.key = sort_plan[e.key];
    });
}

void lookup_color_i64(int64_t* nn_colors,
                      const SingleLinkageKvp* kvp,
                      const int64_t* colors,
                      size_t n,
                      cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::transform(
    rmm::exec_policy_nosync(stream),
    kvp,
    kvp + n,
    nn_colors,
    [colors] __device__(const SingleLinkageKvp& e) -> int64_t { return colors[e.key]; });
}

void build_component_mask_i64(bool* adj,
                              const int64_t* colors,
                              int64_t n_components,
                              size_t batch_offset,
                              size_t total,
                              cudaStream_t stream)
{
  if (total == 0) { return; }
  const size_t nc = static_cast<size_t>(n_components);
  thrust::tabulate(rmm::exec_policy_nosync(stream),
                   adj,
                   adj + total,
                   [colors, nc, batch_offset] __device__(size_t tid) -> bool {
                     const size_t row = tid / nc;
                     const size_t col = tid - row * nc;
                     return colors[batch_offset + row] != static_cast<int64_t>(col);
                   });
}

void count_unique_sorted_i64(const int64_t* sorted,
                             size_t n,
                             int64_t* d_transitions,
                             cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::count_unique_sorted_i64(sorted, n, d_transitions, stream);
}

void sorted_diff_mask_i64(const int64_t* sorted, int64_t* diff, size_t n, cudaStream_t stream)
{
  thrust::tabulate(rmm::exec_policy_nosync(stream),
                   diff,
                   diff + n + 1,
                   [sorted, n] __device__(size_t tid) -> int64_t {
                     return (tid > 0 && tid < n && sorted[tid] != sorted[tid - 1]) ? int64_t{1}
                                                                                   : int64_t{0};
                   });
}

void pack_sym_edges_i64(const int64_t* rows,
                        const int64_t* cols,
                        const float* vals,
                        size_t nnz,
                        SingleLinkageEdge* edges,
                        cudaStream_t stream)
{
  if (nnz == 0) { return; }
  thrust::for_each(rmm::exec_policy_nosync(stream),
                   cuda::counting_iterator<size_t>(0),
                   cuda::counting_iterator<size_t>(nnz),
                   [rows, cols, vals, nnz, edges] __device__(size_t tid) {
                     const int64_t r  = rows[tid];
                     const int64_t c  = cols[tid];
                     const float w    = vals[tid];
                     edges[tid]       = {r, c, 0, w};
                     edges[tid + nnz] = {c, r, 0, w};
                   });
}

void pack_mst_edges_i64(const int64_t* src,
                        const int64_t* dst,
                        const float* weights,
                        size_t n_edges,
                        SingleLinkageEdge* edges,
                        cudaStream_t stream)
{
  if (n_edges == 0) { return; }
  thrust::tabulate(rmm::exec_policy_nosync(stream),
                   edges,
                   edges + n_edges,
                   [src, dst, weights] __device__(size_t tid) -> SingleLinkageEdge {
                     return {src[tid], dst[tid], 0, weights[tid]};
                   });
}

void unpack_mst_edges_i64(const SingleLinkageEdge* edges,
                          int64_t* src,
                          int64_t* dst,
                          float* weights,
                          size_t n_edges,
                          cudaStream_t stream)
{
  if (n_edges == 0) { return; }
  thrust::for_each(rmm::exec_policy_nosync(stream),
                   cuda::counting_iterator<size_t>(0),
                   cuda::counting_iterator<size_t>(n_edges),
                   [edges, src, dst, weights] __device__(size_t tid) {
                     const SingleLinkageEdge e = edges[tid];
                     src[tid]                  = e.a;
                     dst[tid]                  = e.b;
                     weights[tid]              = e.w;
                   });
}

void pack_color_edges_i64(const int64_t* colors,
                          const int64_t* nn_colors,
                          const SingleLinkageKvp* kvp,
                          size_t n_rows,
                          SingleLinkageEdge* edges,
                          cudaStream_t stream)
{
  if (n_rows == 0) { return; }
  thrust::tabulate(rmm::exec_policy_nosync(stream),
                   edges,
                   edges + n_rows,
                   [colors, nn_colors, kvp] __device__(size_t tid) -> SingleLinkageEdge {
                     return {
                       colors[tid], nn_colors[tid], static_cast<int64_t>(tid), kvp[tid].value};
                   });
}

void edge_dup_mask_i64(const SingleLinkageEdge* edges, int64_t* diff, size_t n, cudaStream_t stream)
{
  thrust::tabulate(rmm::exec_policy_nosync(stream),
                   diff,
                   diff + n + 1,
                   [edges, n] __device__(size_t tid) -> int64_t {
                     if (tid == 0 || tid >= n) { return int64_t{0}; }
                     return (edges[tid - 1].a == edges[tid].a && edges[tid - 1].b == edges[tid].b)
                              ? int64_t{0}
                              : int64_t{1};
                   });
}

void extract_unique_edges_i64(const SingleLinkageEdge* edges,
                              const int64_t* group_idx,
                              int64_t* out_rows,
                              int64_t* out_cols,
                              float* out_vals,
                              size_t n,
                              cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::for_each(rmm::exec_policy_nosync(stream),
                   cuda::counting_iterator<size_t>(0),
                   cuda::counting_iterator<size_t>(n),
                   [edges, group_idx, out_rows, out_cols, out_vals] __device__(size_t tid) {
                     const int64_t idx = group_idx[tid];
                     if (tid == 0 || group_idx[tid - 1] != idx) {
                       const SingleLinkageEdge e = edges[tid];
                       out_rows[idx]             = e.a;
                       out_cols[idx]             = e.b;
                       out_vals[idx]             = e.w;
                     }
                   });
}

void extract_min_color_edges_i64(const SingleLinkageEdge* edges,
                                 const SingleLinkageKvp* orig_kvp,
                                 const int64_t* group_idx,
                                 int64_t* out_rows,
                                 int64_t* out_cols,
                                 float* out_vals,
                                 size_t n,
                                 cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::for_each(
    rmm::exec_policy_nosync(stream),
    cuda::counting_iterator<size_t>(0),
    cuda::counting_iterator<size_t>(n),
    [edges, orig_kvp, group_idx, out_rows, out_cols, out_vals] __device__(size_t tid) {
      const int64_t idx = group_idx[tid];
      if (tid == 0 || group_idx[tid - 1] != idx) {
        const SingleLinkageEdge e = edges[tid];
        out_rows[idx]             = e.idx;
        out_cols[idx]             = orig_kvp[e.idx].key;
        out_vals[idx]             = e.w;
      }
    });
}

}  // namespace cuvs::cluster::agglomerative::detail

namespace cuvs::cluster::kmeans::detail {
namespace {

template <typename IdxT, typename DataT>
using KvpT = raft::KeyValuePair<IdxT, DataT>;

template <typename DataT>
void check_convergence_impl(const DataT* clustering_cost,
                            DataT* prior_clustering_cost,
                            const DataT* sqrd_norm_error,
                            DataT tol,
                            int n_iter,
                            int* done_flag,
                            cudaStream_t s)
{
  thrust::for_each_n(
    rmm::exec_policy_nosync(s),
    cuda::counting_iterator<int>(0),
    1,
    [clustering_cost, prior_clustering_cost, sqrd_norm_error, tol, n_iter, done_flag] __device__(
      int) {
      const DataT cur_cost = *clustering_cost;
      const DataT norm_err = *sqrd_norm_error;
      int done             = 0;
      if (cur_cost != DataT{0} && n_iter > 1) {
        const DataT delta = cur_cost / (*prior_clustering_cost);
        if (delta > DataT{1} - tol) { done = 1; }
      }
      if (norm_err < tol) { done = 1; }
      *prior_clustering_cost = cur_cost;
      *done_flag             = done;
    });
}

template <typename DataT, typename IndexT>
void compute_weight_scale_impl(DataT* out,
                               const IndexT* d_global_n,
                               const DataT* d_wt,
                               cudaStream_t s)
{
  thrust::for_each_n(
    rmm::exec_policy_nosync(s),
    cuda::counting_iterator<int>(0),
    1,
    [out, d_global_n, d_wt] __device__(int) { *out = static_cast<DataT>(*d_global_n) / (*d_wt); });
}

}  // namespace

CUVS_EXPORT void fill_value_f32(float* dst, float val, size_t n, cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::fill_f32(dst, n, val, stream);
}

CUVS_EXPORT void fill_value_f64(double* dst, double val, size_t n, cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::fill_f64(dst, n, val, stream);
}

void fill_kvp_f32_i32(void* dst, int key, float val, size_t n, cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::fill_kvp_f32_i32(dst, n, key, val, stream);
}

void fill_kvp_f32_i64(void* dst, int64_t key, float val, size_t n, cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::fill_kvp_f32_i64(dst, n, key, val, stream);
}

void fill_kvp_f64_i32(void* dst, int key, double val, size_t n, cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::fill_kvp_f64_i32(dst, n, key, val, stream);
}

void fill_kvp_f64_i64(void* dst, int64_t key, double val, size_t n, cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::fill_kvp_f64_i64(dst, n, key, val, stream);
}

CUVS_EXPORT void add_arrays_f32(
  float* out, const float* a, const float* b, size_t n, cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::add_arrays_f32(out, a, b, n, stream);
}

CUVS_EXPORT void add_arrays_f64(
  double* out, const double* a, const double* b, size_t n, cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::add_arrays_f64(out, a, b, n, stream);
}

CUVS_EXPORT void add_arrays_u32(
  uint32_t* out, const uint32_t* a, const uint32_t* b, size_t n, cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::add_arrays_u32(out, a, b, n, stream);
}

CUVS_EXPORT void add_arrays_u64(unsigned long long* out,
                                const unsigned long long* a,
                                const unsigned long long* b,
                                size_t n,
                                cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::add_arrays_u64(out, a, b, n, stream);
}

void normalize_weights_f32(
  float* out, const float* in, int64_t n_samples, const float* d_wt_sum, size_t n, cudaStream_t s)
{
  if (n == 0) { return; }
  const float scale_num = static_cast<float>(n_samples);
  thrust::transform(
    rmm::exec_policy_nosync(s), in, in + n, out, [scale_num, d_wt_sum] __device__(float x) {
      return x * scale_num / (*d_wt_sum);
    });
}

void normalize_weights_f64(double* out,
                           const double* in,
                           int64_t n_samples,
                           const double* d_wt_sum,
                           size_t n,
                           cudaStream_t s)
{
  if (n == 0) { return; }
  const double scale_num = static_cast<double>(n_samples);
  thrust::transform(
    rmm::exec_policy_nosync(s), in, in + n, out, [scale_num, d_wt_sum] __device__(double x) {
      return x * scale_num / (*d_wt_sum);
    });
}

void compute_weight_scale_f32_i32(float* out,
                                  const int* d_global_n,
                                  const float* d_wt,
                                  cudaStream_t s)
{
  compute_weight_scale_impl<float, int>(out, d_global_n, d_wt, s);
}

void compute_weight_scale_f32_i64(float* out,
                                  const int64_t* d_global_n,
                                  const float* d_wt,
                                  cudaStream_t s)
{
  compute_weight_scale_impl<float, int64_t>(out, d_global_n, d_wt, s);
}

void compute_weight_scale_f64_i32(double* out,
                                  const int* d_global_n,
                                  const double* d_wt,
                                  cudaStream_t s)
{
  compute_weight_scale_impl<double, int>(out, d_global_n, d_wt, s);
}

void compute_weight_scale_f64_i64(double* out,
                                  const int64_t* d_global_n,
                                  const double* d_wt,
                                  cudaStream_t s)
{
  compute_weight_scale_impl<double, int64_t>(out, d_global_n, d_wt, s);
}

void scale_by_device_scalar_f32(
  float* out, const float* in, const float* d_scale, size_t n, cudaStream_t s)
{
  if (n == 0) { return; }
  thrust::transform(rmm::exec_policy_nosync(s), in, in + n, out, [d_scale] __device__(float x) {
    return x * (*d_scale);
  });
}

void scale_by_device_scalar_f64(
  double* out, const double* in, const double* d_scale, size_t n, cudaStream_t s)
{
  if (n == 0) { return; }
  thrust::transform(rmm::exec_policy_nosync(s), in, in + n, out, [d_scale] __device__(double x) {
    return x * (*d_scale);
  });
}

void check_convergence_f32(const float* clustering_cost,
                           float* prior_clustering_cost,
                           const float* sqrd_norm_error,
                           float tol,
                           int n_iter,
                           int* done_flag,
                           cudaStream_t s)
{
  check_convergence_impl<float>(
    clustering_cost, prior_clustering_cost, sqrd_norm_error, tol, n_iter, done_flag, s);
}

void check_convergence_f64(const double* clustering_cost,
                           double* prior_clustering_cost,
                           const double* sqrd_norm_error,
                           double tol,
                           int n_iter,
                           int* done_flag,
                           cudaStream_t s)
{
  check_convergence_impl<double>(
    clustering_cost, prior_clustering_cost, sqrd_norm_error, tol, n_iter, done_flag, s);
}

void copy_labels_from_kvp_f32_i32(int* labels, const void* kvp, size_t n, cudaStream_t s)
{
  if (n == 0) { return; }
  const auto* p = static_cast<const KvpT<int, float>*>(kvp);
  thrust::transform(
    rmm::exec_policy_nosync(s), p, p + n, labels, [] __device__(const KvpT<int, float>& e) {
      return e.key;
    });
}

void copy_labels_from_kvp_f32_i64(int64_t* labels, const void* kvp, size_t n, cudaStream_t s)
{
  if (n == 0) { return; }
  const auto* p = static_cast<const KvpT<int64_t, float>*>(kvp);
  thrust::transform(
    rmm::exec_policy_nosync(s), p, p + n, labels, [] __device__(const KvpT<int64_t, float>& e) {
      return e.key;
    });
}

void copy_labels_from_kvp_f64_i32(int* labels, const void* kvp, size_t n, cudaStream_t s)
{
  if (n == 0) { return; }
  const auto* p = static_cast<const KvpT<int, double>*>(kvp);
  thrust::transform(
    rmm::exec_policy_nosync(s), p, p + n, labels, [] __device__(const KvpT<int, double>& e) {
      return e.key;
    });
}

void copy_labels_from_kvp_f64_i64(int64_t* labels, const void* kvp, size_t n, cudaStream_t s)
{
  if (n == 0) { return; }
  const auto* p = static_cast<const KvpT<int64_t, double>*>(kvp);
  thrust::transform(
    rmm::exec_policy_nosync(s), p, p + n, labels, [] __device__(const KvpT<int64_t, double>& e) {
      return e.key;
    });
}

CUVS_EXPORT void copy_labels_from_kvp_f32_i64_to_u32(uint32_t* labels,
                                                     const void* kvp,
                                                     size_t n,
                                                     cudaStream_t s)
{
  if (n == 0) { return; }
  const auto* p = static_cast<const KvpT<int64_t, float>*>(kvp);
  thrust::transform(
    rmm::exec_policy_nosync(s), p, p + n, labels, [] __device__(const KvpT<int64_t, float>& e) {
      return static_cast<uint32_t>(e.key);
    });
}

CUVS_EXPORT void copy_labels_from_i64_to_u32(uint32_t* labels,
                                             const int64_t* indices,
                                             size_t n,
                                             cudaStream_t s)
{
  cuvs::core::detail::launch_cast_i64_to_i32(
    s, indices, reinterpret_cast<int*>(labels), static_cast<int64_t>(n));
}

CUVS_EXPORT void gather_1d_f32_i64(
  float* out, const float* in, const int64_t* idx, int64_t n, cudaStream_t stream)
{
  if (n <= 0) { return; }
  cuvs::core::detail::shared_ops::gather_f32_i64(out, in, idx, static_cast<size_t>(n), stream);
}

size_t radix_sort_pairs_u32_i64_workspace_bytes(int64_t n, int end_bit, cudaStream_t stream)
{
  if (n <= 0) { return 0; }
  size_t ws_bytes = 0;
  RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(nullptr,
                                                ws_bytes,
                                                static_cast<const uint32_t*>(nullptr),
                                                static_cast<uint32_t*>(nullptr),
                                                static_cast<const int64_t*>(nullptr),
                                                static_cast<int64_t*>(nullptr),
                                                n,
                                                0,
                                                end_bit,
                                                stream));
  return ws_bytes;
}

void launch_radix_sort_pairs_u32_i64(void* workspace,
                                     size_t workspace_bytes,
                                     const uint32_t* keys_in,
                                     uint32_t* keys_out,
                                     const int64_t* vals_in,
                                     int64_t* vals_out,
                                     int64_t n,
                                     int end_bit,
                                     cudaStream_t stream)
{
  if (n <= 0) { return; }
  RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(
    workspace, workspace_bytes, keys_in, keys_out, vals_in, vals_out, n, 0, end_bit, stream));
}

void launch_init_modulo_labels_u32(uint32_t* labels,
                                   int64_t n_rows,
                                   int64_t n_clusters,
                                   cudaStream_t stream)
{
  if (n_rows <= 0) { return; }
  cuvs::core::detail::shared_ops::fill_modulo_u32(
    labels, static_cast<size_t>(n_rows), static_cast<size_t>(n_clusters), stream);
}

void launch_fill_iota_i64(int64_t* out, int64_t n, cudaStream_t stream)
{
  if (n <= 0) { return; }
  cuvs::core::detail::shared_ops::sequence_i64(out, static_cast<size_t>(n), stream);
}

void launch_cast_f32_to_f16(const float* in, half* out, int64_t n, cudaStream_t stream)
{
  if (n <= 0) { return; }
  cuvs::core::detail::shared_ops::cast_f32_to_f16(out, in, static_cast<size_t>(n), stream);
}

void launch_cast_f16_to_f32(const half* in, float* out, int64_t n, cudaStream_t stream)
{
  if (n <= 0) { return; }
  cuvs::core::detail::shared_ops::cast_f16_to_f32(out, in, static_cast<size_t>(n), stream);
}

void launch_cast_i8_to_f32(const int8_t* in, float* out, int64_t n, cudaStream_t stream)
{
  if (n <= 0) { return; }
  cuvs::core::detail::shared_ops::cast_i8_to_f32(
    out, in, static_cast<size_t>(n), 1.0f / 128.0f, stream);
}

void launch_cast_u8_to_f32(const uint8_t* in, float* out, int64_t n, cudaStream_t stream)
{
  if (n <= 0) { return; }
  cuvs::core::detail::shared_ops::cast_u8_to_f32(
    out, in, static_cast<size_t>(n), 1.0f / 256.0f, stream);
}

}  // namespace cuvs::cluster::kmeans::detail

// ---------------------------------------------------------------------------
// Neighbors small Thrust/CUB entry points
// ---------------------------------------------------------------------------

namespace cuvs::neighbors::detail {

cudaError_t launch_iota_fill_block(int* indices, int nrows, int ncols, cudaStream_t stream)
{
  if (nrows <= 0 || ncols <= 0) { return cudaSuccess; }
  const size_t total = static_cast<size_t>(nrows) * static_cast<size_t>(ncols);
  cuvs::core::detail::shared_ops::fill_modulo_u32(
    reinterpret_cast<uint32_t*>(indices), total, static_cast<size_t>(ncols), stream);
  return cudaPeekAtLastError();
}

}  // namespace cuvs::neighbors::detail

namespace cuvs::neighbors::composite::detail {
namespace {

template <typename T>
struct add_scalar_op {
  T offset;
  __device__ __forceinline__ T operator()(T v) const { return v + offset; }
};

template <typename T>
cudaError_t launch_add_scalar_inplace(T* data, T offset, size_t n, cudaStream_t stream)
{
  if (n == 0) { return cudaSuccess; }
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                    data,
                    data + n,
                    data,
                    add_scalar_op<T>{offset});
  return cudaPeekAtLastError();
}

}  // namespace

cudaError_t add_scalar_inplace(uint32_t* data, uint32_t offset, size_t n, cudaStream_t stream)
{
  return launch_add_scalar_inplace(data, offset, n, stream);
}

cudaError_t add_scalar_inplace(int64_t* data, int64_t offset, size_t n, cudaStream_t stream)
{
  return launch_add_scalar_inplace(data, offset, n, stream);
}

}  // namespace cuvs::neighbors::composite::detail

namespace cuvs::neighbors::tiered_index::detail {

CUVS_EXPORT cudaError_t launch_negate_floats(cudaStream_t stream, float* data, int64_t n)
{
  if (n <= 0) { return cudaSuccess; }
  cuvs::core::detail::shared_ops::postprocess_distances_f32(
    data, data, static_cast<size_t>(n), false, -1.0f, stream);
  return cudaPeekAtLastError();
}

}  // namespace cuvs::neighbors::tiered_index::detail

namespace cuvs::neighbors::ball_cover::detail {
namespace {

struct clamp_max_i64_op {
  int64_t max_val;
  __device__ __forceinline__ int64_t operator()(int64_t v) const
  {
    return v > max_val ? max_val : v;
  }
};

}  // namespace

template <typename T>
void launch_fill(T* dst, int64_t n, T val, cudaStream_t stream)
{
  if (n <= 0) { return; }
  if constexpr (std::is_same_v<T, int64_t>) {
    cuvs::core::detail::shared_ops::fill_i64(dst, static_cast<size_t>(n), val, stream);
  } else {
    cuvs::core::detail::shared_ops::fill_f32(dst, static_cast<size_t>(n), val, stream);
  }
}

template void launch_fill(int64_t*, int64_t, int64_t, cudaStream_t);
template void launch_fill(float*, int64_t, float, cudaStream_t);

void launch_clamp(int64_t* vd, int64_t rows, int64_t max_k, cudaStream_t stream)
{
  if (rows <= 0) { return; }
  thrust::transform(
    rmm::exec_policy_nosync(cuda::stream_ref{stream}), vd, vd + rows, vd, clamp_max_i64_op{max_k});
}

}  // namespace cuvs::neighbors::ball_cover::detail

namespace cuvs::core::detail::shared_ops {

void landmark_lower_bound_i64(
  const uint64_t* keys, int64_t m, int64_t landmarks, int64_t* indptr, cudaStream_t stream)
{
  auto exec = rmm::exec_policy_nosync(cuda::stream_ref{stream});
  if (landmarks > 0) {
    auto q_begin = cuda::transform_iterator(
      cuda::counting_iterator<int64_t>{0}, [] __host__ __device__(int64_t l) -> uint64_t {
        return static_cast<uint64_t>(static_cast<uint32_t>(l)) << 32;
      });
    thrust::lower_bound(exec, keys, keys + m, q_begin, q_begin + landmarks, indptr);
  }
  thrust::fill_n(exec, indptr + landmarks, 1, m);
}

}  // namespace cuvs::core::detail::shared_ops

namespace cuvs::neighbors::cagra::detail {
namespace {

template <typename OutputIdxT>
struct gather_source_indices_op {
  const uint32_t* source_indices;
  const uint32_t* src_indices;
  std::size_t ld_src;
  uint32_t topk;

  __device__ __forceinline__ OutputIdxT operator()(std::size_t idx) const
  {
    const std::size_t q = idx / topk;
    const std::size_t j = idx % topk;
    return static_cast<OutputIdxT>(source_indices[src_indices[q * ld_src + j]]);
  }
};

template <typename OutputIdxT>
struct decode_partition_op {
  const uint32_t* intermediate;
  const uint32_t* positions;
  uint32_t* partitions;
  OutputIdxT* neighbors;
  int64_t stride;
  uint32_t per_partition;
  int64_t topk;

  __device__ __forceinline__ void operator()(int64_t i) const
  {
    auto pos      = positions[i];
    auto p        = pos / per_partition;
    partitions[i] = p;
    neighbors[i]  = static_cast<OutputIdxT>(
      intermediate[p * stride + i / topk * per_partition + pos % per_partition]);
  }
};

struct transpose_partitions_op {
  const float* src;
  int64_t row_stride;
  int64_t per_partition_topk;
  int64_t partition_stride;

  __device__ __forceinline__ float operator()(int64_t idx) const
  {
    const int64_t q   = idx / row_stride;
    const int64_t rem = idx % row_stride;
    const int64_t p   = rem / per_partition_topk;
    const int64_t j   = rem % per_partition_topk;
    return src[p * partition_stride + q * per_partition_topk + j];
  }
};

struct transform_distances_op {
  const float* src;
  float scale;
  bool take_sqrt;
  const float* norms;
  int64_t k;

  __device__ __forceinline__ float operator()(int64_t i) const
  {
    float d = src[i];
    if (norms) {
      float norm = norms[i / k];
      return 1.f + (norm == 0.f ? 0.f : d / norm);
    }
    return scale * (take_sqrt ? sqrtf(d) : d);
  }
};

}  // namespace

void launch_transform(const float* src,
                      float* dst,
                      int64_t n,
                      float scale,
                      bool take_sqrt,
                      const float* norms,
                      int64_t k,
                      cudaStream_t stream)
{
  if (n > 0) {
    thrust::tabulate(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                     dst,
                     dst + n,
                     transform_distances_op{src, scale, take_sqrt, norms, k});
  }
}

void launch_transpose(const float* src,
                      float* dst,
                      int64_t n,
                      int64_t row_stride,
                      int64_t per_partition,
                      int64_t partition_stride,
                      cudaStream_t stream)
{
  if (n > 0) {
    thrust::tabulate(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                     dst,
                     dst + n,
                     transpose_partitions_op{src, row_stride, per_partition, partition_stride});
  }
}

void launch_decode(const uint32_t* intermediate,
                   const uint32_t* positions,
                   uint32_t* partitions,
                   uint32_t* neighbors,
                   int64_t n,
                   int64_t stride,
                   uint32_t per_partition,
                   int64_t topk,
                   cudaStream_t stream)
{
  if (n > 0) {
    thrust::for_each_n(
      rmm::exec_policy_nosync(cuda::stream_ref{stream}),
      cuda::counting_iterator<int64_t>{0},
      n,
      decode_partition_op<uint32_t>{
        intermediate, positions, partitions, neighbors, stride, per_partition, topk});
  }
}

void launch_gather(uint32_t* dst,
                   const uint32_t* source,
                   const uint32_t* src,
                   size_t ld_src,
                   uint32_t rows,
                   uint32_t topk,
                   cudaStream_t stream)
{
  size_t n = static_cast<size_t>(rows) * topk;
  if (n) {
    thrust::tabulate(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                     dst,
                     dst + n,
                     gather_source_indices_op<uint32_t>{source, src, ld_src, topk});
  }
}

void launch_decode(const uint32_t* intermediate,
                   const uint32_t* positions,
                   uint32_t* partitions,
                   int64_t* neighbors,
                   int64_t n,
                   int64_t stride,
                   uint32_t per_partition,
                   int64_t topk,
                   cudaStream_t stream)
{
  if (n > 0) {
    thrust::for_each_n(
      rmm::exec_policy_nosync(cuda::stream_ref{stream}),
      cuda::counting_iterator<int64_t>{0},
      n,
      decode_partition_op<int64_t>{
        intermediate, positions, partitions, neighbors, stride, per_partition, topk});
  }
}

void launch_gather(int64_t* dst,
                   const uint32_t* source,
                   const uint32_t* src,
                   size_t ld_src,
                   uint32_t rows,
                   uint32_t topk,
                   cudaStream_t stream)
{
  size_t n = static_cast<size_t>(rows) * topk;
  if (n) {
    thrust::tabulate(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                     dst,
                     dst + n,
                     gather_source_indices_op<int64_t>{source, src, ld_src, topk});
  }
}

CUVS_EXPORT cudaError_t launch_any_non_finite_float(cudaStream_t stream,
                                                    const float* data,
                                                    int64_t count,
                                                    uint32_t* d_found)
{
  return cuvs::core::detail::shared_ops::any_non_finite_f32(stream, data, count, d_found);
}

}  // namespace cuvs::neighbors::cagra::detail

namespace cuvs::neighbors::nn_descent::detail {
namespace {

constexpr int kNndWarpSize = 32;

template <typename Data_t>
__global__ void compute_l2_norms_helper_kernel(const Data_t* data, int dim, float* l2_norms)
{
  using WarpReduce = cub::WarpReduce<float>;
  __shared__ typename WarpReduce::TempStorage temp_storage;
  const size_t row     = blockIdx.x;
  const int lane_id    = threadIdx.x & (kNndWarpSize - 1);
  const Data_t* rowptr = data + row * static_cast<size_t>(dim);

  float part = 0.0f;
  for (int idx = lane_id; idx < dim; idx += kNndWarpSize) {
    float v = static_cast<float>(rowptr[idx]);
    part    = fmaf(v, v, part);
  }
  part = WarpReduce(temp_storage).Sum(part);
  if (lane_id == 0) { l2_norms[row] = part; }
}

}  // namespace

CUVS_EXPORT void check_nn_descent_wmma_arch()
{
  cudaFuncAttributes attr{};
  RAFT_CUDA_TRY(cudaFuncGetAttributes(
    &attr, reinterpret_cast<const void*>(compute_l2_norms_helper_kernel<float>)));
  if (attr.ptxVersion < 70) { THROW("NN_DESCENT cannot be run for __CUDA_ARCH__ < 700"); }
}

template <typename Data_t>
CUVS_EXPORT void launch_compute_l2_norms(
  cudaStream_t stream, size_t nrow, const Data_t* data, int dim, float* l2_norms)
{
  if (nrow == 0) { return; }
  compute_l2_norms_helper_kernel<Data_t><<<nrow, kNndWarpSize, 0, stream>>>(data, dim, l2_norms);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template CUVS_EXPORT void launch_compute_l2_norms<float>(
  cudaStream_t, size_t, const float*, int, float*);
template CUVS_EXPORT void launch_compute_l2_norms<half>(
  cudaStream_t, size_t, const half*, int, float*);
template CUVS_EXPORT void launch_compute_l2_norms<int8_t>(
  cudaStream_t, size_t, const int8_t*, int, float*);
template CUVS_EXPORT void launch_compute_l2_norms<uint8_t>(
  cudaStream_t, size_t, const uint8_t*, int, float*);

CUVS_EXPORT void launch_nn_descent_fill_int(cudaStream_t stream, int* dst, size_t n, int val)
{
  if (n == 0) { return; }
  cuvs::core::detail::shared_ops::fill_i32(dst, n, val, stream);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

CUVS_EXPORT void launch_nn_descent_fill_float(cudaStream_t stream, float* dst, size_t n, float val)
{
  if (n == 0) { return; }
  cuvs::core::detail::shared_ops::fill_f32(dst, n, val, stream);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

CUVS_EXPORT void launch_nn_descent_postprocess_dist(cudaStream_t stream,
                                                    float* dists,
                                                    size_t n,
                                                    bool do_sqrt)
{
  if (n == 0) { return; }
  cuvs::core::detail::shared_ops::postprocess_distances_f32(
    dists, dists, n, do_sqrt, do_sqrt ? 1.0f : -1.0f, stream);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

CUVS_EXPORT void launch_convert_copy_f32_to_f16(cudaStream_t stream,
                                                const float* src,
                                                half* dst,
                                                size_t n)
{
  if (n == 0) { return; }
  cuvs::core::detail::shared_ops::cast_f32_to_f16(dst, src, n, stream);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

}  // namespace cuvs::neighbors::nn_descent::detail

// ---------------------------------------------------------------------------
// Neighbors IVF / Brute-Force Thrust entry points
// ---------------------------------------------------------------------------

namespace cuvs::neighbors::ivf_flat::detail {
namespace {

struct outer_add_float_op {
  const float* a;
  const float* b;
  int64_t len_b;
  __device__ __forceinline__ float operator()(int64_t gid) const
  {
    const int64_t i = gid / len_b;
    const int64_t j = gid % len_b;
    return (a == nullptr ? 0.0f : a[i]) + (b == nullptr ? 0.0f : b[j]);
  }
};

struct normalize_cosine_coarse_op {
  float* distance_buffer;
  const float* query_norms;
  const float* center_norms;
  uint32_t n_lists;
  __device__ __forceinline__ float operator()(int64_t idx) const
  {
    const uint32_t query   = static_cast<uint32_t>(idx / n_lists);
    const uint32_t cluster = static_cast<uint32_t>(idx % n_lists);
    const float denom      = query_norms[query] * center_norms[cluster];
    return denom > 0.0f ? distance_buffer[idx] / denom : 0.0f;
  }
};

struct cosine_sim_to_dist_op {
  __device__ __forceinline__ float operator()(float d) const { return 1.0f + (-1.0f * d); }
};

}  // namespace

cudaError_t launch_add_u32_inplace(uint32_t* dst,
                                   const uint32_t* src,
                                   int64_t n,
                                   cudaStream_t stream)
{
  if (n <= 0) { return cudaSuccess; }
  cuvs::core::detail::shared_ops::add_arrays_u32(dst, dst, src, static_cast<size_t>(n), stream);
  return cudaPeekAtLastError();
}

cudaError_t launch_fill_iota_u32(uint32_t* out, int64_t n, cudaStream_t stream)
{
  if (n <= 0) { return cudaSuccess; }
  cuvs::core::detail::shared_ops::sequence_u32(out, static_cast<size_t>(n), stream);
  return cudaPeekAtLastError();
}

cudaError_t launch_fill_u32(uint32_t* out, int64_t n, uint32_t val, cudaStream_t stream)
{
  if (n <= 0) { return cudaSuccess; }
  cuvs::core::detail::shared_ops::fill_u32(out, static_cast<size_t>(n), val, stream);
  return cudaPeekAtLastError();
}

cudaError_t launch_convert_queries_to_float_half(float* dst,
                                                 const half* src,
                                                 size_t count,
                                                 cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::cast_f16_to_f32(dst, src, count, stream);
  return cudaPeekAtLastError();
}

cudaError_t launch_convert_queries_to_float_i8(float* dst,
                                               const int8_t* src,
                                               size_t count,
                                               cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::cast_i8_to_f32(dst, src, count, 1.0f / 128.0f, stream);
  return cudaPeekAtLastError();
}

cudaError_t launch_convert_queries_to_float_u8(float* dst,
                                               const uint8_t* src,
                                               size_t count,
                                               cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::cast_u8_to_f32(dst, src, count, 1.0f / 256.0f, stream);
  return cudaPeekAtLastError();
}

cudaError_t launch_outer_add_float(
  const float* a, int64_t len_a, const float* b, int64_t len_b, float* c, cudaStream_t stream)
{
  const int64_t total = len_a * len_b;
  if (total <= 0) { return cudaSuccess; }
  thrust::tabulate(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                   c,
                   c + total,
                   outer_add_float_op{a, b, len_b});
  return cudaPeekAtLastError();
}

cudaError_t launch_normalize_cosine_coarse_distances(float* distance_buffer,
                                                     const float* query_norms,
                                                     const float* center_norms,
                                                     uint32_t n_queries,
                                                     uint32_t n_lists,
                                                     cudaStream_t stream)
{
  const int64_t total = static_cast<int64_t>(n_queries) * static_cast<int64_t>(n_lists);
  if (total <= 0) { return cudaSuccess; }
  thrust::tabulate(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                   distance_buffer,
                   distance_buffer + total,
                   normalize_cosine_coarse_op{distance_buffer, query_norms, center_norms, n_lists});
  return cudaPeekAtLastError();
}

cudaError_t launch_convert_cosine_sim_to_dist(float* distances, size_t count, cudaStream_t stream)
{
  if (count == 0) { return cudaSuccess; }
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                    distances,
                    distances + count,
                    distances,
                    cosine_sim_to_dist_op{});
  return cudaPeekAtLastError();
}

cudaError_t launch_postprocess_distances_float(
  float* out, const float* in, size_t len, bool take_sqrt, float scale, cudaStream_t stream)
{
  cuvs::core::detail::shared_ops::postprocess_distances_f32(out, in, len, take_sqrt, scale, stream);
  return cudaPeekAtLastError();
}

}  // namespace cuvs::neighbors::ivf_flat::detail

namespace cuvs::neighbors::ivf_pq::detail {
namespace {

namespace utils = cuvs::spatial::knn::detail::utils;

template <typename T>
struct convert_from_float_op {
  __device__ __forceinline__ T operator()(float x) const { return utils::mapping<T>{}(x); }
};

struct subtract_centers_op {
  float* tmp;
  const float* centers;
  uint32_t dim;
  uint32_t centers_ld;
  bool has_const_label;
  uint32_t const_label;
  const uint32_t* labels_ptr;

  __device__ __forceinline__ float operator()(size_t i) const
  {
    const size_t row_ix  = i / dim;
    const size_t el_ix   = i % dim;
    const uint32_t label = has_const_label ? const_label : labels_ptr[row_ix];
    return tmp[i] - centers[static_cast<size_t>(label) * centers_ld + el_ix];
  }
};

template <typename T>
struct convert_and_subtract_centers_op {
  const T* in;
  const float* centers;
  uint32_t dim;
  uint32_t centers_ld;
  bool has_const_label;
  uint32_t const_label;
  const uint32_t* labels_ptr;

  __device__ __forceinline__ float operator()(size_t i) const
  {
    const size_t row_ix  = i / dim;
    const size_t el_ix   = i % dim;
    const uint32_t label = has_const_label ? const_label : labels_ptr[row_ix];
    return utils::mapping<float>{}(in[i]) -
           centers[static_cast<size_t>(label) * centers_ld + el_ix];
  }
};

struct gather_and_subtract_center_f32_op {
  const float* dataset;
  const int64_t* row_ids;
  const float* center;
  uint32_t dim;

  __device__ __forceinline__ float operator()(size_t i) const
  {
    const size_t r    = i / dim;
    const size_t c    = i % dim;
    const int64_t src = row_ids[r];
    return dataset[static_cast<size_t>(src) * dim + c] - center[c];
  }
};

struct transpose_pq_centers_op {
  const float* src;
  uint32_t d1;
  uint32_t d2;

  __device__ __forceinline__ float operator()(size_t i) const
  {
    size_t idx       = i;
    const uint32_t k = static_cast<uint32_t>(idx % d2);
    idx /= d2;
    const uint32_t j = static_cast<uint32_t>(idx % d1);
    const uint32_t p = static_cast<uint32_t>(idx / d1);
    return src[(static_cast<size_t>(p) * d2 + k) * d1 + j];
  }
};

struct copy_selected_f32_op {
  size_t n_cols;
  const float* src;
  const uint32_t* row_ids;
  size_t ld_src;
  float* dst;
  size_t ld_dst;

  __device__ __forceinline__ void operator()(size_t i) const
  {
    const size_t r      = i / n_cols;
    const size_t c      = i % n_cols;
    dst[r * ld_dst + c] = src[static_cast<size_t>(row_ids[r]) * ld_src + c];
  }
};

struct fill_identity_f32_op {
  uint32_t n_cols;
  __device__ __forceinline__ float operator()(size_t idx) const
  {
    const uint32_t r = static_cast<uint32_t>(idx / n_cols);
    const uint32_t c = static_cast<uint32_t>(idx % n_cols);
    return (r == c) ? 1.0f : 0.0f;
  }
};

template <typename T>
struct convert_queries_to_float_op {
  const T* queries;
  uint32_t dim;
  uint32_t dim_ext;
  float norm_factor;

  __device__ __forceinline__ float operator()(uint32_t ix) const
  {
    const uint32_t col = ix % dim_ext;
    const uint32_t row = ix / dim_ext;
    if (col < dim) { return utils::mapping<float>{}(queries[col + dim * row]); }
    return (col == dim) ? norm_factor : 0.0f;
  }
};

template <typename T>
struct convert_queries_to_int8_op {
  const T* queries;
  uint32_t dim;
  uint32_t dim_ext;
  int8_t norm_factor;

  __device__ __forceinline__ int8_t operator()(uint32_t ix) const
  {
    const uint32_t col = ix % dim_ext;
    const uint32_t row = ix / dim_ext;
    const uint32_t m   = dim_ext - dim;
    if (col < dim) { return utils::mapping<int8_t>{}(queries[col + dim * row]); }
    if (m == 1 || col > dim) { return norm_factor; }
    return static_cast<int8_t>(1 - m);
  }
};

template <typename T>
struct convert_queries_to_half_op {
  const T* queries;
  uint32_t dim;
  uint32_t dim_ext;
  half norm_factor;

  __device__ __forceinline__ half operator()(uint32_t ix) const
  {
    const uint32_t col = ix % dim_ext;
    const uint32_t row = ix / dim_ext;
    if (col < dim) { return utils::mapping<half>{}(queries[col + dim * row]); }
    return (col == dim) ? norm_factor : half(0);
  }
};

__device__ __forceinline__ int32_t int32_to_ordered_float_bits(int32_t x)
{
  constexpr uint32_t kNormalMin = 0x00800000u;
  constexpr uint32_t kMaxMag    = 0x7EFFFFFEu;
  if (x == 0) { return 0; }
  uint32_t sign = (x < 0) ? 0x80000000u : 0u;
  uint32_t mag  = (x < 0) ? static_cast<uint32_t>(-(x + 1)) : static_cast<uint32_t>(x - 1);
  if (mag > kMaxMag) { mag = kMaxMag; }
  return static_cast<int32_t>(sign | (kNormalMin + mag));
}

struct int32_to_ordered_float_op {
  __device__ __forceinline__ int32_t operator()(int32_t x) const
  {
    return int32_to_ordered_float_bits(x);
  }
};

}  // namespace

template <typename T>
cudaError_t launch_convert_to_float_raw(
  cudaStream_t stream, const T* in, float* out, size_t n, bool use_mapping)
{
  if (n == 0) { return cudaSuccess; }
  if constexpr (std::is_same_v<T, float>) {
    if (in == out) { return cudaSuccess; }
    return cudaMemcpyAsync(out, in, n * sizeof(float), cudaMemcpyDeviceToDevice, stream);
  } else if constexpr (std::is_same_v<T, half>) {
    (void)use_mapping;
    cuvs::core::detail::shared_ops::cast_f16_to_f32(out, in, n, stream);
    return cudaPeekAtLastError();
  } else if constexpr (std::is_same_v<T, int8_t>) {
    cuvs::core::detail::shared_ops::cast_i8_to_f32(
      out, in, n, use_mapping ? (1.0f / 128.0f) : 1.0f, stream);
    return cudaPeekAtLastError();
  } else {
    cuvs::core::detail::shared_ops::cast_u8_to_f32(
      out, in, n, use_mapping ? (1.0f / 256.0f) : 1.0f, stream);
    return cudaPeekAtLastError();
  }
}

template <typename T>
cudaError_t launch_convert_from_float_raw(cudaStream_t stream, const float* in, T* out, size_t n)
{
  if (n == 0) { return cudaSuccess; }
  if constexpr (std::is_same_v<T, half>) {
    cuvs::core::detail::shared_ops::cast_f32_to_f16(out, in, n, stream);
  } else {
    thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                      in,
                      in + n,
                      out,
                      convert_from_float_op<T>{});
  }
  return cudaPeekAtLastError();
}

cudaError_t launch_subtract_centers_raw(cudaStream_t stream,
                                        float* tmp,
                                        const float* centers,
                                        uint32_t dim,
                                        uint32_t centers_ld,
                                        size_t n_rows,
                                        bool has_const_label,
                                        uint32_t const_label,
                                        const uint32_t* labels_ptr)
{
  const size_t total = n_rows * static_cast<size_t>(dim);
  if (total == 0) { return cudaSuccess; }
  thrust::tabulate(
    rmm::exec_policy_nosync(cuda::stream_ref{stream}),
    tmp,
    tmp + total,
    subtract_centers_op{tmp, centers, dim, centers_ld, has_const_label, const_label, labels_ptr});
  return cudaPeekAtLastError();
}

template <typename T>
cudaError_t launch_convert_and_subtract_centers_raw(cudaStream_t stream,
                                                    const T* in,
                                                    float* out,
                                                    const float* centers,
                                                    uint32_t dim,
                                                    uint32_t centers_ld,
                                                    size_t n_rows,
                                                    bool has_const_label,
                                                    uint32_t const_label,
                                                    const uint32_t* labels_ptr)
{
  const size_t total = n_rows * static_cast<size_t>(dim);
  if (total == 0) { return cudaSuccess; }
  thrust::tabulate(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                   out,
                   out + total,
                   convert_and_subtract_centers_op<T>{
                     in, centers, dim, centers_ld, has_const_label, const_label, labels_ptr});
  return cudaPeekAtLastError();
}

cudaError_t launch_gather_and_subtract_center_f32_raw(cudaStream_t stream,
                                                      float* out,
                                                      const float* dataset,
                                                      const int64_t* row_ids,
                                                      const float* center,
                                                      int64_t n_rows,
                                                      uint32_t dim)
{
  const size_t total = static_cast<size_t>(n_rows) * static_cast<size_t>(dim);
  if (total == 0) { return cudaSuccess; }
  thrust::tabulate(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                   out,
                   out + total,
                   gather_and_subtract_center_f32_op{dataset, row_ids, center, dim});
  return cudaPeekAtLastError();
}

cudaError_t launch_transpose_pq_centers_raw(
  cudaStream_t stream, float* dst, const float* src, uint32_t d0, uint32_t d1, uint32_t d2)
{
  const size_t total = static_cast<size_t>(d0) * d1 * d2;
  if (total == 0) { return cudaSuccess; }
  thrust::tabulate(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                   dst,
                   dst + total,
                   transpose_pq_centers_op{src, d1, d2});
  return cudaPeekAtLastError();
}

cudaError_t launch_copy_selected_f32_raw(cudaStream_t stream,
                                         size_t n_rows,
                                         size_t n_cols,
                                         const float* src,
                                         const uint32_t* row_ids,
                                         size_t ld_src,
                                         float* dst,
                                         size_t ld_dst)
{
  const size_t total = n_rows * n_cols;
  if (total == 0) { return cudaSuccess; }
  thrust::for_each_n(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                     cuda::counting_iterator<size_t>{0},
                     total,
                     copy_selected_f32_op{n_cols, src, row_ids, ld_src, dst, ld_dst});
  return cudaPeekAtLastError();
}

cudaError_t launch_add_u32_inplace_raw(cudaStream_t stream,
                                       uint32_t* dst,
                                       const uint32_t* addend,
                                       uint32_t n)
{
  cuvs::core::detail::shared_ops::add_arrays_u32(dst, dst, addend, n, stream);
  return cudaPeekAtLastError();
}

cudaError_t launch_fill_sequence_i64_raw(cudaStream_t stream, int64_t* out, int64_t n)
{
  if (n <= 0) { return cudaSuccess; }
  cuvs::core::detail::shared_ops::sequence_i64(out, static_cast<size_t>(n), stream);
  return cudaPeekAtLastError();
}

cudaError_t launch_fill_identity_f32_raw(cudaStream_t stream,
                                         float* dst,
                                         uint32_t n_rows,
                                         uint32_t n_cols)
{
  const size_t total = static_cast<size_t>(n_rows) * n_cols;
  if (total == 0) { return cudaSuccess; }
  thrust::tabulate(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                   dst,
                   dst + total,
                   fill_identity_f32_op{n_cols});
  return cudaPeekAtLastError();
}

template <typename T>
cudaError_t launch_convert_queries_to_float_raw(cudaStream_t stream,
                                                float* out,
                                                const T* queries,
                                                uint32_t dim,
                                                uint32_t dim_ext,
                                                uint32_t total,
                                                float norm_factor)
{
  if (total == 0) { return cudaSuccess; }
  thrust::tabulate(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                   out,
                   out + total,
                   convert_queries_to_float_op<T>{queries, dim, dim_ext, norm_factor});
  return cudaPeekAtLastError();
}

template <typename T>
cudaError_t launch_convert_queries_to_int8_raw(cudaStream_t stream,
                                               int8_t* out,
                                               const T* queries,
                                               uint32_t dim,
                                               uint32_t dim_ext,
                                               uint32_t total,
                                               int8_t norm_factor)
{
  if (total == 0) { return cudaSuccess; }
  thrust::tabulate(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                   out,
                   out + total,
                   convert_queries_to_int8_op<T>{queries, dim, dim_ext, norm_factor});
  return cudaPeekAtLastError();
}

template <typename T>
cudaError_t launch_convert_queries_to_half_raw(cudaStream_t stream,
                                               half* out,
                                               const T* queries,
                                               uint32_t dim,
                                               uint32_t dim_ext,
                                               uint32_t total,
                                               half norm_factor)
{
  if (total == 0) { return cudaSuccess; }
  thrust::tabulate(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                   out,
                   out + total,
                   convert_queries_to_half_op<T>{queries, dim, dim_ext, norm_factor});
  return cudaPeekAtLastError();
}

cudaError_t launch_fill_iota_u32_raw(cudaStream_t stream, uint32_t* out, size_t n)
{
  cuvs::core::detail::shared_ops::sequence_u32(out, n, stream);
  return cudaPeekAtLastError();
}

cudaError_t launch_fill_float_raw(cudaStream_t stream, float* out, size_t n, float val)
{
  cuvs::core::detail::shared_ops::fill_f32(out, n, val, stream);
  return cudaPeekAtLastError();
}

template <typename ScoreInT>
cudaError_t launch_postprocess_distances_raw(
  cudaStream_t stream, float* out, const ScoreInT* in, size_t n, float scale, bool do_sqrt)
{
  if constexpr (std::is_same_v<ScoreInT, float>) {
    cuvs::core::detail::shared_ops::postprocess_distances_f32(out, in, n, do_sqrt, scale, stream);
  } else {
    cuvs::core::detail::shared_ops::postprocess_distances_f16_to_f32(
      out, in, n, do_sqrt, scale, stream);
  }
  return cudaPeekAtLastError();
}

cudaError_t launch_int32_to_ordered_float_inplace_raw(cudaStream_t stream, int32_t* data, size_t n)
{
  if (n == 0) { return cudaSuccess; }
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                    data,
                    data + n,
                    data,
                    int32_to_ordered_float_op{});
  return cudaPeekAtLastError();
}

template cudaError_t launch_convert_to_float_raw<float>(
  cudaStream_t, const float*, float*, size_t, bool);
template cudaError_t launch_convert_to_float_raw<half>(
  cudaStream_t, const half*, float*, size_t, bool);
template cudaError_t launch_convert_to_float_raw<int8_t>(
  cudaStream_t, const int8_t*, float*, size_t, bool);
template cudaError_t launch_convert_to_float_raw<uint8_t>(
  cudaStream_t, const uint8_t*, float*, size_t, bool);

template cudaError_t launch_convert_and_subtract_centers_raw<float>(cudaStream_t,
                                                                    const float*,
                                                                    float*,
                                                                    const float*,
                                                                    uint32_t,
                                                                    uint32_t,
                                                                    size_t,
                                                                    bool,
                                                                    uint32_t,
                                                                    const uint32_t*);
template cudaError_t launch_convert_and_subtract_centers_raw<half>(cudaStream_t,
                                                                   const half*,
                                                                   float*,
                                                                   const float*,
                                                                   uint32_t,
                                                                   uint32_t,
                                                                   size_t,
                                                                   bool,
                                                                   uint32_t,
                                                                   const uint32_t*);
template cudaError_t launch_convert_and_subtract_centers_raw<int8_t>(cudaStream_t,
                                                                     const int8_t*,
                                                                     float*,
                                                                     const float*,
                                                                     uint32_t,
                                                                     uint32_t,
                                                                     size_t,
                                                                     bool,
                                                                     uint32_t,
                                                                     const uint32_t*);
template cudaError_t launch_convert_and_subtract_centers_raw<uint8_t>(cudaStream_t,
                                                                      const uint8_t*,
                                                                      float*,
                                                                      const float*,
                                                                      uint32_t,
                                                                      uint32_t,
                                                                      size_t,
                                                                      bool,
                                                                      uint32_t,
                                                                      const uint32_t*);

template cudaError_t launch_convert_from_float_raw<half>(cudaStream_t, const float*, half*, size_t);
template cudaError_t launch_convert_from_float_raw<int8_t>(cudaStream_t,
                                                           const float*,
                                                           int8_t*,
                                                           size_t);
template cudaError_t launch_convert_from_float_raw<uint8_t>(cudaStream_t,
                                                            const float*,
                                                            uint8_t*,
                                                            size_t);

#define INST_CONV_Q(T)                                                      \
  template cudaError_t launch_convert_queries_to_float_raw<T>(              \
    cudaStream_t, float*, const T*, uint32_t, uint32_t, uint32_t, float);   \
  template cudaError_t launch_convert_queries_to_int8_raw<T>(               \
    cudaStream_t, int8_t*, const T*, uint32_t, uint32_t, uint32_t, int8_t); \
  template cudaError_t launch_convert_queries_to_half_raw<T>(               \
    cudaStream_t, half*, const T*, uint32_t, uint32_t, uint32_t, half);
INST_CONV_Q(float)
INST_CONV_Q(half)
INST_CONV_Q(int8_t)
INST_CONV_Q(uint8_t)
#undef INST_CONV_Q

template cudaError_t launch_postprocess_distances_raw<float>(
  cudaStream_t, float*, const float*, size_t, float, bool);
template cudaError_t launch_postprocess_distances_raw<half>(
  cudaStream_t, float*, const half*, size_t, float, bool);

}  // namespace cuvs::neighbors::ivf_pq::detail

namespace cuvs::neighbors::detail {
namespace {

struct pow_abs_op {
  float p;
  __device__ __forceinline__ float operator()(float v) const { return powf(fabsf(v), p); }
};

}  // namespace

CUVS_EXPORT cudaError_t bf_pow_abs_inplace(float* dist, int64_t n, float p, cudaStream_t stream)
{
  if (n <= 0) { return cudaSuccess; }
  thrust::transform(
    rmm::exec_policy_nosync(cuda::stream_ref{stream}), dist, dist + n, dist, pow_abs_op{p});
  return cudaPeekAtLastError();
}

CUVS_EXPORT cudaError_t
bf_gather_f32(const float* src, const int64_t* idx, float* dst, int64_t n, cudaStream_t stream)
{
  if (n <= 0) { return cudaSuccess; }
  cuvs::core::detail::shared_ops::gather_f32_i64(dst, src, idx, static_cast<size_t>(n), stream);
  return cudaPeekAtLastError();
}

CUVS_EXPORT cudaError_t
bf_gather_i64(const int64_t* src, const int64_t* idx, int64_t* dst, int64_t n, cudaStream_t stream)
{
  if (n <= 0) { return cudaSuccess; }
  cuvs::core::detail::shared_ops::gather_i64_i64(dst, src, idx, static_cast<size_t>(n), stream);
  return cudaPeekAtLastError();
}

}  // namespace cuvs::neighbors::detail
