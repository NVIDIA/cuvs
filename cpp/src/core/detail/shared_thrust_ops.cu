/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../distance/top_1_nn_double_kernels.hpp"
#include "../../distance/top_1_nn_float_internal.hpp"
#include "../../neighbors/ball_cover/ball_cover_kernels.hpp"
#include "../../neighbors/ball_cover/registers_eps_kernels.hpp"
#include "../../neighbors/detail/ann_mapping.cuh"
#include "../../neighbors/detail/cagra/graph_shared_optimize_kernels.hpp"
#include "shared_primitives_kernels.hpp"
#include "shared_thrust_ops.hpp"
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
