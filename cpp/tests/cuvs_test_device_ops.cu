/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cuvs_test_device_ops.hpp"

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/math.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/matrix_vector_op.cuh>
#include <raft/linalg/norm.cuh>
#include <raft/linalg/normalize.cuh>
#include <raft/linalg/reduce.cuh>
#include <raft/matrix/gather.cuh>
#include <raft/sparse/convert/csr.cuh>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/iterator>
#include <cuda/stream>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/replace.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/transform.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace cuvs::test_helpers {
namespace {

constexpr uint32_t kBlockSize = 256;

inline raft::resources make_stream_handle(cudaStream_t stream)
{
  raft::resources handle;
  raft::resource::set_cuda_stream(handle, cuda::stream_ref{stream});
  return handle;
}

template <typename DataT>
__device__ inline float map_to_float(DataT x)
{
  if constexpr (std::is_same_v<DataT, half>) {
    return __half2float(x);
  } else if constexpr (std::is_same_v<DataT, int8_t>) {
    return static_cast<float>(x) * (1.0f / 128.0f);
  } else if constexpr (std::is_same_v<DataT, uint8_t>) {
    return static_cast<float>(x) * (1.0f / 256.0f);
  } else {
    return static_cast<float>(x);
  }
}

template <typename T, typename DistT>
__device__ inline DistT bf_to_dist(T v)
{
  if constexpr (std::is_same_v<T, half>) {
    return static_cast<DistT>(__half2float(v));
  } else {
    return static_cast<DistT>(v);
  }
}

__launch_bounds__(kBlockSize) __global__
  void scann_reconstruct_errors_kernel(float* out_errors,
                                       const float* database,
                                       const uint8_t* codes,
                                       const float* codebook,
                                       const float* centers,
                                       const uint32_t* labels,
                                       int64_t n_rows,
                                       int64_t dim,
                                       int64_t sub_dim,
                                       int64_t n_subspaces)
{
  constexpr int kWarpSize      = 32;
  constexpr int kWarpsPerBlock = kBlockSize / kWarpSize;
  const int lane_id            = static_cast<int>(threadIdx.x % kWarpSize);
  const int64_t r              = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock +
                    static_cast<int64_t>(threadIdx.x / kWarpSize);
  if (r >= n_rows) { return; }
  const int64_t label = static_cast<int64_t>(labels[r]);
  double sq_err       = 0.0;
  double norm_sq      = 0.0;
  for (int64_t d = lane_id; d < dim; d += kWarpSize) {
    const int64_t code = static_cast<int64_t>(codes[r * n_subspaces + (d / sub_dim)]);
    const float x_hat  = centers[label * dim + d] + codebook[code * dim + d];
    const double x     = static_cast<double>(database[r * dim + d]);
    const double err   = x - static_cast<double>(x_hat);
    sq_err += err * err;
    norm_sq += x * x;
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sq_err += __shfl_xor_sync(0xffffffffu, sq_err, offset);
    norm_sq += __shfl_xor_sync(0xffffffffu, norm_sq, offset);
  }
  if (lane_id == 0) {
    const float norm = sqrtf(static_cast<float>(norm_sq));
    out_errors[r]    = sqrtf(static_cast<float>(sq_err)) / norm;
  }
}

__global__ void delay_stream_kernel(unsigned long long cycles)
{
  auto start = clock64();
  while (clock64() - start < cycles) {}
}

template <typename T>
__global__ void kmeans_batch_loader_consume_kernel(const T* input,
                                                   T* output,
                                                   std::size_t elements,
                                                   int pass)
{
  if (threadIdx.x == 0) {
    auto const begin = clock64();
    while (clock64() - begin < 100000) {}
  }
  __syncthreads();
  for (std::size_t i = threadIdx.x; i < elements; i += blockDim.x) {
    output[i] = input[i] + T(pass);
  }
}

__global__ void cluster_cost_reference_distances_kernel(const float* x,
                                                        const float* c,
                                                        const float* c_norms,
                                                        int64_t M,
                                                        int64_t N,
                                                        int64_t K,
                                                        float* fp32_distance,
                                                        double* fp64_distance)
{
  constexpr int kWarpSize      = 32;
  constexpr int kWarpsPerBlock = 8;
  constexpr int kTileN         = kWarpSize;
  constexpr int kTileK         = kWarpSize;

  const int warp_id = static_cast<int>(threadIdx.x / kWarpSize);
  const int lane    = static_cast<int>(threadIdx.x % kWarpSize);
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp_id;
  const float* xr   = row < M ? x + row * K : nullptr;

  __shared__ float s_c[kTileN][kTileK + 1];
  __shared__ float s_c_norm[kTileN];
  __shared__ float s_x[kWarpsPerBlock][kTileK + 1];

  float x_norm = 0.0f;
  if (row < M) {
    for (int64_t j = 0; j < K; ++j) {
      x_norm = fmaf(xr[j], xr[j], x_norm);
    }
  }
  float best_fp32  = std::numeric_limits<float>::max();
  double best_fp64 = std::numeric_limits<double>::max();

  for (int64_t c0 = 0; c0 < N; c0 += kTileN) {
    if (warp_id == 0) {
      const int64_t ci = c0 + lane;
      s_c_norm[lane]   = ci < N ? c_norms[ci] : 0.0f;
    }
    const int64_t ci = c0 + lane;
    float dot        = 0.0f;
    double direct    = 0.0;

    for (int64_t k0 = 0; k0 < K; k0 += kTileK) {
      const int tile_k = (K - k0 < kTileK) ? static_cast<int>(K - k0) : kTileK;
#pragma unroll
      for (int cn = warp_id; cn < kTileN; cn += kWarpsPerBlock) {
        const int64_t g_ci = c0 + cn;
        if (g_ci < N && lane < tile_k) { s_c[cn][lane] = c[g_ci * K + k0 + lane]; }
      }
      if (row < M && lane < tile_k) { s_x[warp_id][lane] = xr[k0 + lane]; }
      __syncthreads();

      if (row < M && ci < N) {
        for (int jj = 0; jj < tile_k; ++jj) {
          const float xv    = s_x[warp_id][jj];
          const float cv    = s_c[lane][jj];
          dot               = fmaf(xv, cv, dot);
          const double diff = static_cast<double>(xv) - static_cast<double>(cv);
          direct            = fma(diff, diff, direct);
        }
      }
      __syncthreads();
    }

    if (row < M && ci < N) {
      best_fp32 = fminf(best_fp32, fmaxf(x_norm + s_c_norm[lane] - 2.0f * dot, 0.0f));
      best_fp64 = fmin(best_fp64, direct);
    }
  }

  if (row >= M) { return; }
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    best_fp32 = fminf(best_fp32, __shfl_down_sync(0xffffffffu, best_fp32, offset));
    best_fp64 = fmin(best_fp64, __shfl_down_sync(0xffffffffu, best_fp64, offset));
  }
  if (lane == 0) {
    fp32_distance[row] = best_fp32;
    fp64_distance[row] = best_fp64;
  }
}

template <typename T, typename DistT>
__global__ void bf_ref_expanded_distance_kernel(DistT* out,
                                                const T* A,
                                                const T* B,
                                                const DistT* norms_A,
                                                const DistT* norms_B,
                                                int64_t total_queries,
                                                int64_t query_offset,
                                                int64_t batch_size,
                                                int64_t n_db,
                                                int64_t dim,
                                                bool is_row_major_A,
                                                bool is_row_major_B,
                                                BfExpandedMetric metric)
{
  const int64_t midx =
    static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (midx >= batch_size) { return; }
  const int64_t global_q = query_offset + midx;
  const DistT norm_A     = norms_A[global_q];
  const int64_t stride_y = static_cast<int64_t>(blockDim.y) * static_cast<int64_t>(gridDim.y);
  for (int64_t nidx =
         static_cast<int64_t>(blockIdx.y) * static_cast<int64_t>(blockDim.y) + threadIdx.y;
       nidx < n_db;
       nidx += stride_y) {
    DistT dot = DistT{0};
    for (int64_t l = 0; l < dim; ++l) {
      const int64_t a_idx = is_row_major_A ? global_q * dim + l : l * total_queries + global_q;
      const int64_t b_idx = is_row_major_B ? nidx * dim + l : l * n_db + nidx;
      dot += bf_to_dist<T, DistT>(A[a_idx]) * bf_to_dist<T, DistT>(B[b_idx]);
    }
    const DistT norm_B = norms_B[nidx];
    DistT val          = dot;
    if (metric == BfExpandedMetric::L2Expanded) {
      val = DistT(-2.0) * dot + norm_A + norm_B;
    } else if (metric == BfExpandedMetric::L2SqrtExpanded) {
      val = raft::sqrt(DistT(-2.0) * dot + norm_A + norm_B);
    } else if (metric == BfExpandedMetric::CosineExpanded) {
      val = DistT(1.0) - dot / raft::sqrt(norm_A * norm_B);
    }
    out[midx * n_db + nidx] = val;
  }
}

template <typename T, typename DistT, typename IdxT>
__global__ void ref_sddmm_kernel(const T* queries,
                                 const T* dataset,
                                 const DistT* q_norms,
                                 const DistT* d_norms,
                                 DistT* vals,
                                 const IdxT* cols,
                                 const IdxT* indptr,
                                 IdxT n_queries,
                                 IdxT nnz,
                                 IdxT dim,
                                 BfExpandedMetric metric)
{
  const std::size_t stride =
    static_cast<std::size_t>(blockDim.x) * static_cast<std::size_t>(gridDim.x);
  for (std::size_t j =
         static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
       j < static_cast<std::size_t>(nnz);
       j += stride) {
    IdxT lo = 0;
    IdxT hi = n_queries;
    while (lo + 1 < hi) {
      const IdxT mid = lo + (hi - lo) / 2;
      if (indptr[mid] <= static_cast<IdxT>(j)) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const IdxT i   = lo;
    const IdxT c   = cols[j];
    const T* q_row = queries + static_cast<std::size_t>(i) * static_cast<std::size_t>(dim);
    const T* d_row = dataset + static_cast<std::size_t>(c) * static_cast<std::size_t>(dim);
    DistT dot      = DistT{0};
    for (IdxT l = 0; l < dim; ++l) {
      dot += bf_to_dist<T, DistT>(q_row[l]) * bf_to_dist<T, DistT>(d_row[l]);
    }
    if (metric == BfExpandedMetric::L2Expanded) {
      vals[j] = DistT(-2.0) * dot + q_norms[i] + d_norms[c];
    } else if (metric == BfExpandedMetric::L2SqrtExpanded) {
      vals[j] = raft::sqrt(DistT(-2.0) * dot + q_norms[i] + d_norms[c]);
    } else if (metric == BfExpandedMetric::CosineExpanded) {
      vals[j] = DistT(1.0) - dot / raft::sqrt(q_norms[i] * d_norms[c]);
    } else {
      vals[j] = dot;
    }
  }
}

template <typename DataT, typename IdxT>
__global__ void ivf_flat_compute_list_means_kernel(const DataT* database,
                                                   const uint32_t* list_sizes,
                                                   IdxT* const* list_indices,
                                                   uint32_t n_lists,
                                                   uint32_t dim,
                                                   float* centroids)
{
  const uint32_t l = blockIdx.y;
  const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
  if (l >= n_lists || j >= dim) { return; }
  const uint32_t size = list_sizes[l];
  if (size == 0) { return; }
  const IdxT* inds = list_indices[l];
  double sum       = 0.0;
  for (uint32_t r = 0; r < size; ++r) {
    const auto row = static_cast<std::size_t>(inds[r]);
    sum += static_cast<double>(map_to_float(database[row * dim + j]));
  }
  centroids[static_cast<std::size_t>(l) * dim + j] =
    static_cast<float>(sum / static_cast<double>(size));
}

template <typename DataT, typename IdxT>
__global__ void ivf_flat_gather_lists_batch_kernel(const DataT* database,
                                                   const uint32_t* list_sizes,
                                                   const uint32_t* list_offsets,
                                                   IdxT* const* list_indices,
                                                   uint32_t batch_begin,
                                                   uint32_t n_batch_lists,
                                                   uint32_t batch_row_start,
                                                   uint32_t dim,
                                                   DataT* flat_codes)
{
  for (uint32_t bi = blockIdx.y; bi < n_batch_lists; bi += gridDim.y) {
    const uint32_t label = batch_begin + bi;
    const uint32_t size  = list_sizes[label];
    if (size == 0) { continue; }
    const uint32_t row_base = list_offsets[label] - batch_row_start;
    const IdxT* inds        = list_indices[label];
    for (uint32_t r = 0; r < size; ++r) {
      const std::size_t src_row = static_cast<std::size_t>(inds[r]);
      const std::size_t dst_row = static_cast<std::size_t>(row_base + r);
      for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < dim;
           j += gridDim.x * blockDim.x) {
        flat_codes[dst_row * dim + j] = database[src_row * dim + j];
      }
    }
  }
}

template <typename DataT>
__global__ void ivf_flat_check_unpacked_batch_kernel(const DataT* flat_codes,
                                                     const DataT* unpacked_codes,
                                                     const uint32_t* list_sizes,
                                                     const uint32_t* list_offsets,
                                                     uint32_t batch_begin,
                                                     uint32_t n_batch_lists,
                                                     uint32_t batch_row_start,
                                                     uint32_t dim,
                                                     uint32_t num_counts,
                                                     uint32_t unpack_count_col,
                                                     uint32_t* counts)
{
  const uint32_t stride = gridDim.x * blockDim.x;
  for (uint32_t bi = blockIdx.y; bi < n_batch_lists; bi += gridDim.y) {
    const uint32_t label = batch_begin + bi;
    const uint32_t size  = list_sizes[label];
    if (size == 0) { continue; }
    const std::size_t base_elem =
      static_cast<std::size_t>(list_offsets[label] - batch_row_start) * dim;
    const uint32_t n_elems  = size * dim;
    const uint32_t n_iters  = (n_elems + stride - 1) / stride;
    uint32_t local_mismatch = 0;
    for (uint32_t it = 0; it < n_iters; ++it) {
      const uint32_t i = (it * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
      const bool mismatch =
        (i < n_elems) && !(flat_codes[base_elem + i] == unpacked_codes[base_elem + i]);
      local_mismatch += static_cast<uint32_t>(__syncthreads_count(mismatch));
    }
    if (threadIdx.x == 0 && local_mismatch > 0) {
      atomicAdd(counts + static_cast<std::size_t>(label) * num_counts + unpack_count_col,
                local_mismatch);
    }
  }
}

template <typename DataT>
__global__ void ivf_flat_check_packed_lists_kernel(DataT* const* idx_data_ptrs,
                                                   DataT* const* extend_data_ptrs,
                                                   const uint32_t* list_sizes,
                                                   uint32_t n_lists,
                                                   uint32_t dim,
                                                   uint32_t veclen,
                                                   uint32_t group_size,
                                                   uint32_t num_counts,
                                                   uint32_t masked_col,
                                                   uint32_t pack_mismatch_col,
                                                   uint32_t* counts)
{
  const uint32_t stride     = gridDim.x * blockDim.x;
  const uint32_t group_mask = group_size - 1;
  for (uint32_t label = blockIdx.y; label < n_lists; label += gridDim.y) {
    const uint32_t size = list_sizes[label];
    if (size == 0) { continue; }
    const uint32_t padded_size      = (size + group_mask) & ~group_mask;
    const uint32_t max_group_offset = size & ~group_mask;
    const uint32_t n_elems          = padded_size * dim;
    const uint32_t n_iters          = (n_elems + stride - 1) / stride;
    const DataT* idx_data           = idx_data_ptrs[label];
    const DataT* extend_data        = extend_data_ptrs[label];
    uint32_t local_masked           = 0;
    uint32_t local_mismatch         = 0;
    for (uint32_t it = 0; it < n_iters; ++it) {
      const uint32_t i = (it * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
      bool m           = false;
      if (i < n_elems) {
        if (i < max_group_offset * dim) {
          m = true;
        } else {
          const uint32_t surplus    = i - max_group_offset * dim;
          const uint32_t ingroup_id = (surplus / veclen) & group_mask;
          m                         = ingroup_id < (size - max_group_offset);
        }
      }
      const bool mismatch = m && !(idx_data[i] == extend_data[i]);
      local_masked += static_cast<uint32_t>(__syncthreads_count(m));
      local_mismatch += static_cast<uint32_t>(__syncthreads_count(mismatch));
    }
    if (threadIdx.x == 0) {
      auto* list_counts = counts + static_cast<std::size_t>(label) * num_counts;
      if (local_masked > 0) { atomicAdd(list_counts + masked_col, local_masked); }
      if (local_mismatch > 0) { atomicAdd(list_counts + pack_mismatch_col, local_mismatch); }
    }
  }
}

}  // namespace

template <typename T>
void fill_value(T* out, std::size_t len, T val, cudaStream_t stream)
{
  if (len == 0) { return; }
  thrust::fill_n(rmm::exec_policy_nosync(cuda::stream_ref{stream}), out, len, val);
}

template <typename T>
void fill_sequence(T* out, std::size_t len, T start, cudaStream_t stream)
{
  if (len == 0) { return; }
  thrust::sequence(rmm::exec_policy_nosync(cuda::stream_ref{stream}), out, out + len, start);
}

template <typename IdxT>
void fill_div_sequence(IdxT* out, std::size_t len, IdxT divisor, cudaStream_t stream)
{
  if (len == 0) { return; }
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                    cuda::counting_iterator<std::size_t>{0},
                    cuda::counting_iterator<std::size_t>{len},
                    out,
                    [divisor] __device__(std::size_t i) { return static_cast<IdxT>(i) / divisor; });
}

template <typename DstT, typename SrcT>
void cast_array(DstT* dst, const SrcT* src, std::size_t len, cudaStream_t stream)
{
  if (len == 0) { return; }
  thrust::transform(
    rmm::exec_policy_nosync(cuda::stream_ref{stream}),
    src,
    src + len,
    dst,
    [] __device__(SrcT x) -> DstT {
      if constexpr (std::is_same_v<DstT, half> && std::is_same_v<SrcT, float>) {
        return __float2half(x);
      } else if constexpr (std::is_same_v<DstT, float> && std::is_same_v<SrcT, half>) {
        return __half2float(x);
      } else {
        return static_cast<DstT>(x);
      }
    });
}

template <typename T>
void scale_array(T* dst, const T* src, std::size_t len, T factor, cudaStream_t stream)
{
  if (len == 0) { return; }
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                    src,
                    src + len,
                    dst,
                    [factor] __device__(T x) { return x * factor; });
}

template <typename DstT, typename SrcT>
void scale_and_cast(DstT* dst, const SrcT* src, std::size_t len, SrcT factor, cudaStream_t stream)
{
  if (len == 0) { return; }
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                    src,
                    src + len,
                    dst,
                    [factor] __device__(SrcT x) { return static_cast<DstT>(x * factor); });
}

template <typename T>
void sqrt_array(T* dst, const T* src, std::size_t len, cudaStream_t stream)
{
  if (len == 0) { return; }
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                    src,
                    src + len,
                    dst,
                    [] __device__(T x) -> T {
                      if constexpr (std::is_same_v<T, float>) {
                        return sqrtf(x);
                      } else if constexpr (std::is_same_v<T, double>) {
                        return sqrt(x);
                      } else {
                        return static_cast<T>(sqrt(static_cast<double>(x)));
                      }
                    });
}

template <typename DataT, typename OutT>
void row_l2_norm_sq(
  OutT* out, const DataT* data, std::size_t n_rows, std::size_t dim, cudaStream_t stream)
{
  if (n_rows == 0) { return; }
  if (dim == 0) {
    RAFT_CUDA_TRY(cudaMemsetAsync(out, 0, n_rows * sizeof(OutT), stream));
    return;
  }
  raft::linalg::rowNorm<raft::linalg::L2Norm, true>(out, data, dim, n_rows, stream);
}

template <typename T>
void transpose_2d(T* out, const T* in, std::size_t n_rows, std::size_t n_cols, cudaStream_t stream)
{
  const std::size_t total = n_rows * n_cols;
  if (total == 0) { return; }
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                    cuda::counting_iterator<std::size_t>{0},
                    cuda::counting_iterator<std::size_t>{total},
                    out,
                    [in, n_rows, n_cols] __device__(std::size_t gid) {
                      return in[(gid % n_rows) * n_cols + (gid / n_rows)];
                    });
}

template <typename T>
void subtract_row_vector(T* out,
                         const T* in,
                         const T* row_vec,
                         std::size_t n_rows,
                         std::size_t n_cols,
                         cudaStream_t stream)
{
  if (n_rows == 0 || n_cols == 0) { return; }
  raft::linalg::matrixVectorOp<true, true>(
    out, in, row_vec, n_cols, n_rows, raft::sub_op{}, stream);
}

template <typename IdxT>
void replace_upper_bound_with_zero(IdxT* dst, const IdxT* src, std::size_t len, cudaStream_t stream)
{
  if (len == 0) { return; }
  thrust::replace_copy(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                       src,
                       src + len,
                       dst,
                       std::numeric_limits<IdxT>::max(),
                       IdxT{0});
}

template <typename DataT, typename IdxT>
void gather_rows(DataT* dst,
                 const DataT* src,
                 const IdxT* row_ids,
                 std::size_t n_rows,
                 std::size_t dim,
                 cudaStream_t stream)
{
  if (n_rows == 0 || dim == 0) { return; }
  raft::matrix::gather(src, dim, n_rows, row_ids, n_rows, dst, stream);
}

template <typename T, typename IntT>
void scale_int_to_float_in_place(T* ptr, std::size_t len, IntT resolution, cudaStream_t stream)
{
  if (len == 0) { return; }
  const auto* int_ptr = reinterpret_cast<const IntT*>(ptr);
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                    int_ptr,
                    int_ptr + len,
                    ptr,
                    [resolution] __device__(IntT raw) -> T {
                      const float scaled = static_cast<float>(raw) / static_cast<float>(resolution);
                      if constexpr (std::is_same_v<T, half>) {
                        return __float2half(scaled);
                      } else {
                        return static_cast<T>(scaled);
                      }
                    });
}

template <typename T>
void row_normalize_l2(T* data, std::size_t n_rows, std::size_t dim, cudaStream_t stream)
{
  if (n_rows == 0 || dim == 0) { return; }
  auto handle = make_stream_handle(stream);
  auto view   = raft::make_device_matrix_view<T, std::size_t>(data, n_rows, dim);
  raft::linalg::row_normalize<raft::linalg::L2Norm>(
    handle, raft::make_const_mdspan(view), view, T{0});
}

template <typename T>
void row_normalize_int(
  T* data, std::size_t n_rows, std::size_t dim, float normalized_norm, cudaStream_t stream)
{
  if (n_rows == 0 || dim == 0) { return; }
  auto handle = make_stream_handle(stream);
  auto view   = raft::make_device_matrix_view<T, std::size_t>(data, n_rows, dim);
  rmm::device_uvector<float> row_norm(n_rows, cuda::stream_ref{stream});
  raft::linalg::reduce<true, true>(row_norm.data(),
                                   data,
                                   dim,
                                   n_rows,
                                   0.0f,
                                   stream,
                                   false,
                                   raft::sq_op{},
                                   raft::add_op{},
                                   raft::sqrt_op{});
  raft::linalg::matrix_vector_op<raft::Apply::ALONG_COLUMNS>(
    handle,
    raft::make_const_mdspan(view),
    raft::make_device_vector_view<const float, std::size_t>(row_norm.data(), n_rows),
    view,
    [normalized_norm] __device__(T elm, float norm) -> T {
      const float v     = static_cast<float>(elm) / norm * normalized_norm;
      const float max_v = static_cast<float>(std::numeric_limits<T>::max());
      const float min_v = static_cast<float>(std::numeric_limits<T>::min());
      return static_cast<T>(raft::min(max_v, raft::max(min_v, v)));
    });
}

template <typename DataT, typename IdxT>
void compute_cluster_mean(float* out_centroid,
                          const DataT* database,
                          const IdxT* row_ids,
                          std::size_t list_size,
                          std::size_t dim,
                          cudaStream_t stream)
{
  if (list_size == 0 || dim == 0) { return; }
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                    cuda::counting_iterator<std::size_t>{0},
                    cuda::counting_iterator<std::size_t>{dim},
                    out_centroid,
                    [database, row_ids, list_size, dim] __device__(std::size_t col) {
                      float sum = 0.0f;
                      for (std::size_t i = 0; i < list_size; ++i) {
                        sum +=
                          map_to_float(database[static_cast<std::size_t>(row_ids[i]) * dim + col]);
                      }
                      return sum / static_cast<float>(list_size);
                    });
}

void scann_reconstruct_errors(float* out_errors,
                              const float* database,
                              const uint8_t* codes,
                              const float* codebook,
                              const float* centers,
                              const uint32_t* labels,
                              int64_t n_rows,
                              int64_t dim,
                              int64_t sub_dim,
                              int64_t n_subspaces,
                              cudaStream_t stream)
{
  if (n_rows <= 0) { return; }
  constexpr int64_t kWarpsPerBlock = kBlockSize / 32;
  const int64_t n_blocks           = (n_rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
  scann_reconstruct_errors_kernel<<<static_cast<unsigned int>(n_blocks), kBlockSize, 0, stream>>>(
    out_errors, database, codes, codebook, centers, labels, n_rows, dim, sub_dim, n_subspaces);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void delay_stream(unsigned long long cycles, cudaStream_t stream)
{
  delay_stream_kernel<<<1, 1, 0, stream>>>(cycles);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename T>
void kmeans_batch_loader_consume(
  const T* input, T* output, std::size_t elements, int pass, cudaStream_t stream)
{
  kmeans_batch_loader_consume_kernel<T><<<1, 128, 0, stream>>>(input, output, elements, pass);
  RAFT_CUDA_TRY(cudaGetLastError());
}

void cluster_cost_reference_distances(const float* x,
                                      const float* c,
                                      float* c_norms,
                                      int64_t M,
                                      int64_t N,
                                      int64_t K,
                                      float* fp32_distance,
                                      double* fp64_distance,
                                      cudaStream_t stream)
{
  if (M <= 0) { return; }
  if (N > 0) { raft::linalg::rowNorm<raft::linalg::L2Norm, true>(c_norms, c, K, N, stream); }
  constexpr int threads        = 256;
  constexpr int rows_per_block = threads / 32;
  int64_t blocks               = (M + rows_per_block - 1) / rows_per_block;
  cluster_cost_reference_distances_kernel<<<static_cast<unsigned int>(blocks),
                                            threads,
                                            0,
                                            stream>>>(
    x, c, c_norms, M, N, K, fp32_distance, fp64_distance);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void adj_to_csr_i64(const bool* adj,
                    const int64_t* vd,
                    int64_t* row_indptr,
                    int64_t* col_indices,
                    int64_t n_rows,
                    int64_t n_cols,
                    cudaStream_t stream)
{
  thrust::exclusive_scan(
    rmm::exec_policy_nosync(cuda::stream_ref{stream}), vd, vd + n_rows + 1, row_indptr);
  if (n_rows <= 0) { return; }
  auto handle = make_stream_handle(stream);
  rmm::device_uvector<int64_t> tmp(static_cast<std::size_t>(n_rows), cuda::stream_ref{stream});
  raft::sparse::convert::adj_to_csr(
    handle, adj, row_indptr, n_rows, n_cols, tmp.data(), col_indices);
}

template <typename T>
void find_first_mismatch_approx(const T* expected,
                                const T* actual,
                                std::size_t size,
                                T eps,
                                unsigned long long* d_first_mismatch,
                                cudaStream_t stream)
{
  if (size == 0) { return; }
  thrust::for_each(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                   cuda::counting_iterator<std::size_t>{0},
                   cuda::counting_iterator<std::size_t>{size},
                   [expected, actual, eps, d_first_mismatch] __device__(std::size_t idx) {
                     const T a     = expected[idx];
                     const T b     = actual[idx];
                     const T diff  = raft::abs(a - b);
                     const T m     = raft::max(raft::abs(a), raft::abs(b));
                     const T ratio = diff > eps ? diff / m : diff;
                     if (!(ratio <= eps)) {
                       atomicMin(d_first_mismatch, static_cast<unsigned long long>(idx));
                     }
                   });
}

void bytes_equal(const uint8_t* a,
                 const uint8_t* b,
                 std::size_t n_bytes,
                 unsigned int* d_mismatch,
                 cudaStream_t stream)
{
  if (n_bytes == 0) { return; }
  thrust::for_each(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                   cuda::counting_iterator<std::size_t>{0},
                   cuda::counting_iterator<std::size_t>{n_bytes},
                   [a, b, d_mismatch] __device__(std::size_t i) {
                     if (a[i] != b[i]) { *d_mismatch = 1u; }
                   });
}

template <typename T, typename DistT>
void bf_row_sq_norm(
  DistT* norms, const T* data, int64_t n_rows, int64_t dim, bool is_row_major, cudaStream_t stream)
{
  if (n_rows <= 0) { return; }
  if (dim <= 0) {
    RAFT_CUDA_TRY(
      cudaMemsetAsync(norms, 0, static_cast<std::size_t>(n_rows) * sizeof(DistT), stream));
    return;
  }
  if (is_row_major) {
    raft::linalg::rowNorm<raft::linalg::L2Norm, true>(norms, data, dim, n_rows, stream);
  } else {
    raft::linalg::rowNorm<raft::linalg::L2Norm, false>(norms, data, dim, n_rows, stream);
  }
}

template <typename T, typename DistT>
void bf_ref_expanded_distance(DistT* out,
                              const T* A,
                              const T* B,
                              const DistT* norms_A,
                              const DistT* norms_B,
                              int64_t total_queries,
                              int64_t query_offset,
                              int64_t batch_size,
                              int64_t n_db,
                              int64_t dim,
                              bool is_row_major_A,
                              bool is_row_major_B,
                              BfExpandedMetric metric,
                              cudaStream_t stream)
{
  if (batch_size <= 0 || n_db <= 0) { return; }
  const dim3 block_dim(16, 32, 1);
  const auto grid_x = static_cast<unsigned int>(
    (static_cast<std::size_t>(batch_size) + block_dim.x - 1) / block_dim.x);
  const auto grid_y = static_cast<unsigned int>(
    std::min<std::size_t>((static_cast<std::size_t>(n_db) + block_dim.y - 1) / block_dim.y, 32768));
  bf_ref_expanded_distance_kernel<T, DistT>
    <<<dim3(grid_x, grid_y, 1), block_dim, 0, stream>>>(out,
                                                        A,
                                                        B,
                                                        norms_A,
                                                        norms_B,
                                                        total_queries,
                                                        query_offset,
                                                        batch_size,
                                                        n_db,
                                                        dim,
                                                        is_row_major_A,
                                                        is_row_major_B,
                                                        metric);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename T, typename DistT, typename IdxT>
void ref_sddmm(const T* queries,
               const T* dataset,
               const DistT* q_norms,
               const DistT* d_norms,
               DistT* vals,
               const IdxT* cols,
               const IdxT* indptr,
               IdxT n_queries,
               IdxT nnz,
               IdxT dim,
               BfExpandedMetric metric,
               cudaStream_t stream)
{
  if (nnz <= 0 || n_queries <= 0) { return; }
  const unsigned int blocks = static_cast<unsigned int>(
    std::min<std::size_t>((static_cast<std::size_t>(nnz) + kBlockSize - 1) / kBlockSize, 65535));
  ref_sddmm_kernel<T, DistT, IdxT><<<blocks, kBlockSize, 0, stream>>>(
    queries, dataset, q_norms, d_norms, vals, cols, indptr, n_queries, nnz, dim, metric);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename DataT, typename IdxT>
void ivf_flat_compute_list_means(const DataT* database,
                                 const uint32_t* list_sizes,
                                 IdxT* const* list_indices,
                                 uint32_t n_lists,
                                 uint32_t dim,
                                 float* centroids,
                                 cudaStream_t stream)
{
  if (n_lists == 0 || dim == 0) { return; }
  dim3 grid((dim + kBlockSize - 1) / kBlockSize, n_lists);
  ivf_flat_compute_list_means_kernel<DataT, IdxT>
    <<<grid, kBlockSize, 0, stream>>>(database, list_sizes, list_indices, n_lists, dim, centroids);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename DataT, typename IdxT>
void ivf_flat_gather_lists_batch(const DataT* database,
                                 const uint32_t* list_sizes,
                                 const uint32_t* list_offsets,
                                 IdxT* const* list_indices,
                                 uint32_t batch_begin,
                                 uint32_t n_batch_lists,
                                 uint32_t batch_row_start,
                                 uint32_t dim,
                                 DataT* flat_codes,
                                 cudaStream_t stream)
{
  if (n_batch_lists == 0 || dim == 0) { return; }
  const uint32_t grid_x = std::min<uint32_t>(64u, (dim + kBlockSize - 1) / kBlockSize);
  dim3 grid(grid_x, std::min<uint32_t>(n_batch_lists, 65535u));
  ivf_flat_gather_lists_batch_kernel<DataT, IdxT><<<grid, kBlockSize, 0, stream>>>(database,
                                                                                   list_sizes,
                                                                                   list_offsets,
                                                                                   list_indices,
                                                                                   batch_begin,
                                                                                   n_batch_lists,
                                                                                   batch_row_start,
                                                                                   dim,
                                                                                   flat_codes);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename DataT>
void ivf_flat_check_unpacked_batch(const DataT* flat_codes,
                                   const DataT* unpacked_codes,
                                   const uint32_t* list_sizes,
                                   const uint32_t* list_offsets,
                                   uint32_t batch_begin,
                                   uint32_t n_batch_lists,
                                   uint32_t batch_row_start,
                                   uint32_t dim,
                                   uint32_t num_counts,
                                   uint32_t unpack_count_col,
                                   uint32_t* counts,
                                   cudaStream_t stream)
{
  if (n_batch_lists == 0 || dim == 0) { return; }
  dim3 grid(64u, std::min<uint32_t>(n_batch_lists, 65535u));
  ivf_flat_check_unpacked_batch_kernel<DataT><<<grid, kBlockSize, 0, stream>>>(flat_codes,
                                                                               unpacked_codes,
                                                                               list_sizes,
                                                                               list_offsets,
                                                                               batch_begin,
                                                                               n_batch_lists,
                                                                               batch_row_start,
                                                                               dim,
                                                                               num_counts,
                                                                               unpack_count_col,
                                                                               counts);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename DataT>
void ivf_flat_check_packed_lists(DataT* const* idx_data_ptrs,
                                 DataT* const* extend_data_ptrs,
                                 const uint32_t* list_sizes,
                                 uint32_t n_lists,
                                 uint32_t dim,
                                 uint32_t veclen,
                                 uint32_t group_size,
                                 uint32_t num_counts,
                                 uint32_t masked_col,
                                 uint32_t pack_mismatch_col,
                                 uint32_t* counts,
                                 cudaStream_t stream)
{
  if (n_lists == 0 || dim == 0) { return; }
  dim3 grid(64u, std::min<uint32_t>(n_lists, 65535u));
  ivf_flat_check_packed_lists_kernel<DataT><<<grid, kBlockSize, 0, stream>>>(idx_data_ptrs,
                                                                             extend_data_ptrs,
                                                                             list_sizes,
                                                                             n_lists,
                                                                             dim,
                                                                             veclen,
                                                                             group_size,
                                                                             num_counts,
                                                                             masked_col,
                                                                             pack_mismatch_col,
                                                                             counts);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template void fill_value<float>(float*, std::size_t, float, cudaStream_t);
template void fill_value<double>(double*, std::size_t, double, cudaStream_t);
template void fill_value<half>(half*, std::size_t, half, cudaStream_t);
template void fill_value<int32_t>(int32_t*, std::size_t, int32_t, cudaStream_t);
template void fill_value<uint32_t>(uint32_t*, std::size_t, uint32_t, cudaStream_t);
template void fill_value<int64_t>(int64_t*, std::size_t, int64_t, cudaStream_t);
template void fill_value<uint64_t>(uint64_t*, std::size_t, uint64_t, cudaStream_t);
template void fill_value<int8_t>(int8_t*, std::size_t, int8_t, cudaStream_t);
template void fill_value<uint8_t>(uint8_t*, std::size_t, uint8_t, cudaStream_t);
template void fill_value<bool>(bool*, std::size_t, bool, cudaStream_t);

template void fill_sequence<uint32_t>(uint32_t*, std::size_t, uint32_t, cudaStream_t);
template void fill_sequence<int64_t>(int64_t*, std::size_t, int64_t, cudaStream_t);

template void fill_div_sequence<int64_t>(int64_t*, std::size_t, int64_t, cudaStream_t);

template void cast_array<half, float>(half*, const float*, std::size_t, cudaStream_t);
template void cast_array<float, half>(float*, const half*, std::size_t, cudaStream_t);
template void cast_array<uint32_t, int>(uint32_t*, const int*, std::size_t, cudaStream_t);
template void cast_array<int, int>(int*, const int*, std::size_t, cudaStream_t);
template void cast_array<uint32_t, int64_t>(uint32_t*, const int64_t*, std::size_t, cudaStream_t);
template void cast_array<int, int64_t>(int*, const int64_t*, std::size_t, cudaStream_t);
template void cast_array<float, int8_t>(float*, const int8_t*, std::size_t, cudaStream_t);
template void cast_array<float, uint8_t>(float*, const uint8_t*, std::size_t, cudaStream_t);

template void scale_array<float>(float*, const float*, std::size_t, float, cudaStream_t);
template void scale_array<double>(double*, const double*, std::size_t, double, cudaStream_t);

template void scale_and_cast<int8_t, float>(
  int8_t*, const float*, std::size_t, float, cudaStream_t);

template void sqrt_array<float>(float*, const float*, std::size_t, cudaStream_t);
template void sqrt_array<double>(double*, const double*, std::size_t, cudaStream_t);
template void sqrt_array<int32_t>(int32_t*, const int32_t*, std::size_t, cudaStream_t);

template void row_l2_norm_sq<float, float>(
  float*, const float*, std::size_t, std::size_t, cudaStream_t);
template void row_l2_norm_sq<half, float>(
  float*, const half*, std::size_t, std::size_t, cudaStream_t);
template void row_l2_norm_sq<int8_t, int32_t>(
  int32_t*, const int8_t*, std::size_t, std::size_t, cudaStream_t);
template void row_l2_norm_sq<int8_t, float>(
  float*, const int8_t*, std::size_t, std::size_t, cudaStream_t);

template void transpose_2d<float>(float*, const float*, std::size_t, std::size_t, cudaStream_t);
template void transpose_2d<double>(double*, const double*, std::size_t, std::size_t, cudaStream_t);
template void transpose_2d<half>(half*, const half*, std::size_t, std::size_t, cudaStream_t);

template void subtract_row_vector<float>(
  float*, const float*, const float*, std::size_t, std::size_t, cudaStream_t);

template void replace_upper_bound_with_zero<uint32_t>(uint32_t*,
                                                      const uint32_t*,
                                                      std::size_t,
                                                      cudaStream_t);
template void replace_upper_bound_with_zero<int64_t>(int64_t*,
                                                     const int64_t*,
                                                     std::size_t,
                                                     cudaStream_t);

template void gather_rows<float, int64_t>(
  float*, const float*, const int64_t*, std::size_t, std::size_t, cudaStream_t);
template void gather_rows<half, int64_t>(
  half*, const half*, const int64_t*, std::size_t, std::size_t, cudaStream_t);
template void gather_rows<int8_t, int64_t>(
  int8_t*, const int8_t*, const int64_t*, std::size_t, std::size_t, cudaStream_t);
template void gather_rows<uint8_t, int64_t>(
  uint8_t*, const uint8_t*, const int64_t*, std::size_t, std::size_t, cudaStream_t);

template void scale_int_to_float_in_place<float, int32_t>(float*,
                                                          std::size_t,
                                                          int32_t,
                                                          cudaStream_t);
template void scale_int_to_float_in_place<half, int16_t>(half*, std::size_t, int16_t, cudaStream_t);

template void row_normalize_l2<float>(float*, std::size_t, std::size_t, cudaStream_t);
template void row_normalize_l2<half>(half*, std::size_t, std::size_t, cudaStream_t);

template void row_normalize_int<int8_t>(int8_t*, std::size_t, std::size_t, float, cudaStream_t);
template void row_normalize_int<uint8_t>(uint8_t*, std::size_t, std::size_t, float, cudaStream_t);

template void compute_cluster_mean<float, int64_t>(
  float*, const float*, const int64_t*, std::size_t, std::size_t, cudaStream_t);
template void compute_cluster_mean<half, int64_t>(
  float*, const half*, const int64_t*, std::size_t, std::size_t, cudaStream_t);
template void compute_cluster_mean<int8_t, int64_t>(
  float*, const int8_t*, const int64_t*, std::size_t, std::size_t, cudaStream_t);
template void compute_cluster_mean<uint8_t, int64_t>(
  float*, const uint8_t*, const int64_t*, std::size_t, std::size_t, cudaStream_t);

template void kmeans_batch_loader_consume<float>(
  const float*, float*, std::size_t, int, cudaStream_t);
template void kmeans_batch_loader_consume<double>(
  const double*, double*, std::size_t, int, cudaStream_t);

template void find_first_mismatch_approx<float>(
  const float*, const float*, std::size_t, float, unsigned long long*, cudaStream_t);
template void find_first_mismatch_approx<double>(
  const double*, const double*, std::size_t, double, unsigned long long*, cudaStream_t);

template void bf_row_sq_norm<float, float>(
  float*, const float*, int64_t, int64_t, bool, cudaStream_t);
template void bf_row_sq_norm<half, float>(
  float*, const half*, int64_t, int64_t, bool, cudaStream_t);

template void bf_ref_expanded_distance<float, float>(float*,
                                                     const float*,
                                                     const float*,
                                                     const float*,
                                                     const float*,
                                                     int64_t,
                                                     int64_t,
                                                     int64_t,
                                                     int64_t,
                                                     int64_t,
                                                     bool,
                                                     bool,
                                                     BfExpandedMetric,
                                                     cudaStream_t);
template void bf_ref_expanded_distance<half, float>(float*,
                                                    const half*,
                                                    const half*,
                                                    const float*,
                                                    const float*,
                                                    int64_t,
                                                    int64_t,
                                                    int64_t,
                                                    int64_t,
                                                    int64_t,
                                                    bool,
                                                    bool,
                                                    BfExpandedMetric,
                                                    cudaStream_t);

template void ref_sddmm<float, float, int64_t>(const float*,
                                               const float*,
                                               const float*,
                                               const float*,
                                               float*,
                                               const int64_t*,
                                               const int64_t*,
                                               int64_t,
                                               int64_t,
                                               int64_t,
                                               BfExpandedMetric,
                                               cudaStream_t);
template void ref_sddmm<half, float, int64_t>(const half*,
                                              const half*,
                                              const float*,
                                              const float*,
                                              float*,
                                              const int64_t*,
                                              const int64_t*,
                                              int64_t,
                                              int64_t,
                                              int64_t,
                                              BfExpandedMetric,
                                              cudaStream_t);

template void ivf_flat_compute_list_means<float, int64_t>(
  const float*, const uint32_t*, int64_t* const*, uint32_t, uint32_t, float*, cudaStream_t);
template void ivf_flat_compute_list_means<half, int64_t>(
  const half*, const uint32_t*, int64_t* const*, uint32_t, uint32_t, float*, cudaStream_t);
template void ivf_flat_compute_list_means<int8_t, int64_t>(
  const int8_t*, const uint32_t*, int64_t* const*, uint32_t, uint32_t, float*, cudaStream_t);
template void ivf_flat_compute_list_means<uint8_t, int64_t>(
  const uint8_t*, const uint32_t*, int64_t* const*, uint32_t, uint32_t, float*, cudaStream_t);

template void ivf_flat_gather_lists_batch<float, int64_t>(const float*,
                                                          const uint32_t*,
                                                          const uint32_t*,
                                                          int64_t* const*,
                                                          uint32_t,
                                                          uint32_t,
                                                          uint32_t,
                                                          uint32_t,
                                                          float*,
                                                          cudaStream_t);
template void ivf_flat_gather_lists_batch<half, int64_t>(const half*,
                                                         const uint32_t*,
                                                         const uint32_t*,
                                                         int64_t* const*,
                                                         uint32_t,
                                                         uint32_t,
                                                         uint32_t,
                                                         uint32_t,
                                                         half*,
                                                         cudaStream_t);
template void ivf_flat_gather_lists_batch<int8_t, int64_t>(const int8_t*,
                                                           const uint32_t*,
                                                           const uint32_t*,
                                                           int64_t* const*,
                                                           uint32_t,
                                                           uint32_t,
                                                           uint32_t,
                                                           uint32_t,
                                                           int8_t*,
                                                           cudaStream_t);
template void ivf_flat_gather_lists_batch<uint8_t, int64_t>(const uint8_t*,
                                                            const uint32_t*,
                                                            const uint32_t*,
                                                            int64_t* const*,
                                                            uint32_t,
                                                            uint32_t,
                                                            uint32_t,
                                                            uint32_t,
                                                            uint8_t*,
                                                            cudaStream_t);

template void ivf_flat_check_unpacked_batch<float>(const float*,
                                                   const float*,
                                                   const uint32_t*,
                                                   const uint32_t*,
                                                   uint32_t,
                                                   uint32_t,
                                                   uint32_t,
                                                   uint32_t,
                                                   uint32_t,
                                                   uint32_t,
                                                   uint32_t*,
                                                   cudaStream_t);
template void ivf_flat_check_unpacked_batch<half>(const half*,
                                                  const half*,
                                                  const uint32_t*,
                                                  const uint32_t*,
                                                  uint32_t,
                                                  uint32_t,
                                                  uint32_t,
                                                  uint32_t,
                                                  uint32_t,
                                                  uint32_t,
                                                  uint32_t*,
                                                  cudaStream_t);
template void ivf_flat_check_unpacked_batch<int8_t>(const int8_t*,
                                                    const int8_t*,
                                                    const uint32_t*,
                                                    const uint32_t*,
                                                    uint32_t,
                                                    uint32_t,
                                                    uint32_t,
                                                    uint32_t,
                                                    uint32_t,
                                                    uint32_t,
                                                    uint32_t*,
                                                    cudaStream_t);
template void ivf_flat_check_unpacked_batch<uint8_t>(const uint8_t*,
                                                     const uint8_t*,
                                                     const uint32_t*,
                                                     const uint32_t*,
                                                     uint32_t,
                                                     uint32_t,
                                                     uint32_t,
                                                     uint32_t,
                                                     uint32_t,
                                                     uint32_t,
                                                     uint32_t*,
                                                     cudaStream_t);

template void ivf_flat_check_packed_lists<float>(float* const*,
                                                 float* const*,
                                                 const uint32_t*,
                                                 uint32_t,
                                                 uint32_t,
                                                 uint32_t,
                                                 uint32_t,
                                                 uint32_t,
                                                 uint32_t,
                                                 uint32_t,
                                                 uint32_t*,
                                                 cudaStream_t);
template void ivf_flat_check_packed_lists<half>(half* const*,
                                                half* const*,
                                                const uint32_t*,
                                                uint32_t,
                                                uint32_t,
                                                uint32_t,
                                                uint32_t,
                                                uint32_t,
                                                uint32_t,
                                                uint32_t,
                                                uint32_t*,
                                                cudaStream_t);
template void ivf_flat_check_packed_lists<int8_t>(int8_t* const*,
                                                  int8_t* const*,
                                                  const uint32_t*,
                                                  uint32_t,
                                                  uint32_t,
                                                  uint32_t,
                                                  uint32_t,
                                                  uint32_t,
                                                  uint32_t,
                                                  uint32_t,
                                                  uint32_t*,
                                                  cudaStream_t);
template void ivf_flat_check_packed_lists<uint8_t>(uint8_t* const*,
                                                   uint8_t* const*,
                                                   const uint32_t*,
                                                   uint32_t,
                                                   uint32_t,
                                                   uint32_t,
                                                   uint32_t,
                                                   uint32_t,
                                                   uint32_t,
                                                   uint32_t,
                                                   uint32_t*,
                                                   cudaStream_t);

}  // namespace cuvs::test_helpers
