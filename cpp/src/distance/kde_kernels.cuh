/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "kde_kernels.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <type_traits>

namespace cuvs::distance::detail {

namespace {

template <typename T>
__device__ __forceinline__ T kde_lowest()
{
  if constexpr (std::is_same_v<T, float>) {
    return -FLT_MAX;
  } else {
    return -DBL_MAX;
  }
}

enum KdeHeavyMetric : int {
  kHeavyCanberra  = 0,
  kHeavyHellinger = 1,
  kHeavyJS        = 2,
  kHeavyKL        = 3,
};

template <typename T>
__device__ __noinline__ T kde_heavy_term(int heavy_id, T a, T b)
{
  switch (heavy_id) {
    case kHeavyCanberra: {
      const T diff = abs(a - b);
      const T add  = abs(a) + abs(b);
      return ((add != T(0)) * diff / (add + (add == T(0))));
    }
    case kHeavyHellinger: return sqrt(a) * sqrt(b);
    case kHeavyJS: {
      const T m     = T(0.5) * (a + b);
      const bool mz = (m == T(0));
      const T logM  = (!mz) * log(m + mz);
      const bool xz = (a == T(0));
      const bool yz = (b == T(0));
      return (-a * (logM - log(a + xz))) + (-b * (logM - log(b + yz)));
    }
    case kHeavyKL: return (a > T(0) && b > T(0)) ? (a * log(a / b)) : T(0);
    default: return T(0);
  }
}

template <typename T>
__device__ __noinline__ T kde_heavy_finalize(int heavy_id, T acc)
{
  switch (heavy_id) {
    case kHeavyHellinger: {
      const T val = T(1) - acc;
      return sqrt((!signbit(val)) * val);
    }
    case kHeavyJS: return sqrt(T(0.5) * acc);
    default: return acc;
  }
}

template <typename T, DistanceType Metric>
struct KdeDistOp;

template <typename T>
struct KdeDistOp<T, DistanceType::L2Expanded> {
  static constexpr int N_ACC = 1;
  inline __device__ static void init(T* acc) { acc[0] = T(0); }
  inline __device__ static void accumulate(T* acc, T a, T b, T, int)
  {
    T d = a - b;
    acc[0] += d * d;
  }
  inline __device__ static T finalize(T* acc, int, T, int sub_op)
  {
    return sub_op ? sqrt(acc[0]) : acc[0];
  }
};

template <typename T>
struct KdeDistOp<T, DistanceType::L1> {
  static constexpr int N_ACC = 1;
  inline __device__ static void init(T* acc) { acc[0] = T(0); }
  inline __device__ static void accumulate(T* acc, T a, T b, T, int) { acc[0] += abs(a - b); }
  inline __device__ static T finalize(T* acc, int, T, int) { return acc[0]; }
};

template <typename T>
struct KdeDistOp<T, DistanceType::Linf> {
  static constexpr int N_ACC = 1;
  inline __device__ static void init(T* acc) { acc[0] = T(0); }
  inline __device__ static void accumulate(T* acc, T a, T b, T, int)
  {
    acc[0] = max(acc[0], abs(a - b));
  }
  inline __device__ static T finalize(T* acc, int, T, int) { return acc[0]; }
};

template <typename T>
__device__ __noinline__ T kde_lp_term(T a, T b, T p)
{
  return pow(abs(a - b), p);
}

template <typename T>
struct KdeDistOp<T, DistanceType::LpUnexpanded> {
  static constexpr int N_ACC = 1;
  inline __device__ static void init(T* acc) { acc[0] = T(0); }
  inline __device__ static void accumulate(T* acc, T a, T b, T p, int)
  {
    acc[0] += kde_lp_term(a, b, p);
  }
  inline __device__ static T finalize(T* acc, int, T p, int) { return pow(acc[0], T(1) / p); }
};

template <typename T>
struct KdeDistOp<T, DistanceType::CosineExpanded> {
  static constexpr int N_ACC = 3;
  inline __device__ static void init(T* acc) { acc[0] = acc[1] = acc[2] = T(0); }
  inline __device__ static void accumulate(T* acc, T a, T b, T, int)
  {
    acc[0] += a * b;
    acc[1] += a * a;
    acc[2] += b * b;
  }
  inline __device__ static T finalize(T* acc, int, T, int)
  {
    T denom = sqrt(acc[1]) * sqrt(acc[2]);
    return (denom > T(0)) ? (T(1) - acc[0] / denom) : T(0);
  }
};

template <typename T>
struct KdeDistOp<T, DistanceType::CorrelationExpanded> {
  static constexpr int N_ACC = 5;
  inline __device__ static void init(T* acc) { acc[0] = acc[1] = acc[2] = acc[3] = acc[4] = T(0); }
  inline __device__ static void accumulate(T* acc, T a, T b, T, int)
  {
    acc[0] += a;
    acc[1] += b;
    acc[2] += a * a;
    acc[3] += b * b;
    acc[4] += a * b;
  }
  inline __device__ static T finalize(T* acc, int d, T, int)
  {
    T ma  = acc[0] / T(d);
    T mb  = acc[1] / T(d);
    T dot = acc[4] - T(d) * ma * mb;
    T na  = acc[2] - T(d) * ma * ma;
    T nb  = acc[3] - T(d) * mb * mb;
    T den = sqrt(na) * sqrt(nb);
    return (den > T(0)) ? (T(1) - dot / den) : T(0);
  }
};

// Shared op for the 4 transcendental N_ACC=1 metrics (Canberra, Hellinger, JensenShannon, KL).
template <typename T>
struct KdeDistOp<T, DistanceType::Canberra> {
  static constexpr int N_ACC = 1;
  inline __device__ static void init(T* acc) { acc[0] = T(0); }
  inline __device__ static void accumulate(T* acc, T a, T b, T, int heavy_id)
  {
    acc[0] += kde_heavy_term(heavy_id, a, b);
  }
  inline __device__ static T finalize(T* acc, int, T, int heavy_id)
  {
    return kde_heavy_finalize(heavy_id, acc[0]);
  }
};

template <typename T>
struct KdeDistOp<T, DistanceType::HammingUnexpanded> {
  static constexpr int N_ACC = 1;
  inline __device__ static void init(T* acc) { acc[0] = T(0); }
  inline __device__ static void accumulate(T* acc, T a, T b, T, int) { acc[0] += (a != b); }
  inline __device__ static T finalize(T* acc, int d, T, int) { return acc[0] / T(d); }
};

template <typename T>
struct KdeDistOp<T, DistanceType::RusselRaoExpanded> {
  static constexpr int N_ACC = 1;
  inline __device__ static void init(T* acc) { acc[0] = T(0); }
  inline __device__ static void accumulate(T* acc, T a, T b, T, int) { acc[0] += a * b; }
  inline __device__ static T finalize(T* acc, int d, T, int) { return (T(d) - acc[0]) / T(d); }
};

template <typename T>
inline __device__ T eval_log_kernel(int kernel_code, T x, T h)
{
  switch (kernel_code) {
    case 0: return -(x * x) / (T(2) * h * h);         // Gaussian
    case 1: return (x < h) ? T(0) : kde_lowest<T>();  // Tophat
    case 2: {                                         // Epanechnikov
      T z = max(T(1) - (x * x) / (h * h), T(1e-30));
      return (x < h) ? log(z) : kde_lowest<T>();
    }
    case 3: return -x / h;  // Exponential
    case 4: {               // Linear
      T z = max(T(1) - x / h, T(1e-30));
      return (x < h) ? log(z) : kde_lowest<T>();
    }
    case 5: {  // Cosine
      T z = max(cos(T(0.5) * T(M_PI) * x / h), T(1e-30));
      return (x < h) ? log(z) : kde_lowest<T>();
    }
    default: return kde_lowest<T>();
  }
}

template <typename T>
struct kde_logsumexp_state {
  T running_max;
  T running_sum;
};

template <typename T, int N>
struct kde_acc_pack {
  T vals[N];
};

template <typename T, typename DOp>
__device__ __noinline__ kde_logsumexp_state<T> finalize_and_fold_kde_cell(
  kde_acc_pack<T, DOp::N_ACC> cell,
  int d,
  T metric_arg,
  int sub_op,
  T bandwidth,
  int kernel_code,
  const T* __restrict__ weights,
  int train_idx,
  T running_max,
  T running_sum)
{
  T dist  = DOp::finalize(cell.vals, d, metric_arg, sub_op);
  T log_k = eval_log_kernel(kernel_code, dist, bandwidth);
  if (weights) log_k += log(weights[train_idx]);

  if (log_k > running_max) {
    running_sum = running_sum * exp(running_max - log_k) + T(1);
    running_max = log_k;
  } else {
    running_sum += exp(log_k - running_max);
  }
  return {running_max, running_sum};
}

template <typename T, DistanceType Metric, int CELL_TILE>
__global__ void kde_tiled_kernel(const T* __restrict__ query,
                                 const T* __restrict__ train,
                                 const T* __restrict__ weights,
                                 T* __restrict__ out_a,
                                 T* __restrict__ out_b,
                                 int n_query,
                                 int n_train,
                                 int d,
                                 T bandwidth,
                                 int kernel_code,
                                 T metric_arg,
                                 T log_norm,
                                 int train_chunk,
                                 int feat_tile,
                                 int sub_op)
{
  using DOp = KdeDistOp<T, Metric>;

  extern __shared__ char smem_raw[];
  T* smem_train = reinterpret_cast<T*>(smem_raw);

  const int i      = blockIdx.x * blockDim.x + threadIdx.x;
  const bool valid = (i < n_query);

  constexpr int N_ACC = DOp::N_ACC;

  const int j_begin = blockIdx.y * train_chunk;
  const int j_end   = min(j_begin + train_chunk, n_train);

  T running_max = kde_lowest<T>();
  T running_sum = T(0);

  for (int j_base = j_begin; j_base < j_end; j_base += CELL_TILE) {
    const int cells_in_tile = min(CELL_TILE, j_end - j_base);

    T acc[CELL_TILE * N_ACC];
#pragma unroll
    for (int c = 0; c < CELL_TILE; ++c)
      DOp::init(&acc[c * N_ACC]);

    for (int feat_base = 0; feat_base < d; feat_base += feat_tile) {
      const int feats_in_tile = min(feat_tile, d - feat_base);

      const int total_elems = feat_tile * CELL_TILE;
      for (int idx = threadIdx.x; idx < total_elems; idx += blockDim.x) {
        const int cell = idx / feat_tile;
        const int feat = idx % feat_tile;
        T val          = T(0);
        if (cell < cells_in_tile && feat < feats_in_tile) {
          val = train[static_cast<std::size_t>(j_base + cell) * d + feat_base + feat];
        }
        smem_train[feat * CELL_TILE + cell] = val;
      }

      __syncthreads();

      if (valid) {
        for (int f = 0; f < feats_in_tile; ++f) {
          const T val_q = query[static_cast<std::size_t>(i) * d + feat_base + f];
#pragma unroll
          for (int c = 0; c < CELL_TILE; ++c) {
            const T val_t = smem_train[f * CELL_TILE + c];
            DOp::accumulate(&acc[c * N_ACC], val_q, val_t, metric_arg, sub_op);
          }
        }
      }

      __syncthreads();
    }

    if (valid) {
#pragma unroll
      for (int c = 0; c < CELL_TILE; ++c) {
        if (c >= cells_in_tile) break;
        kde_acc_pack<T, N_ACC> cell;
#pragma unroll
        for (int a = 0; a < N_ACC; ++a) {
          cell.vals[a] = acc[c * N_ACC + a];
        }
        auto state  = finalize_and_fold_kde_cell<T, DOp>(cell,
                                                        d,
                                                        metric_arg,
                                                        sub_op,
                                                        bandwidth,
                                                        kernel_code,
                                                        weights,
                                                        j_base + c,
                                                        running_max,
                                                        running_sum);
        running_max = state.running_max;
        running_sum = state.running_sum;
      }
    }
  }

  if (valid) {
    if (out_b == nullptr) {
      out_a[i] = log(running_sum) + running_max - log_norm;
    } else {
      const std::size_t idx = static_cast<std::size_t>(i) * gridDim.y + blockIdx.y;
      out_a[idx]            = running_max;
      out_b[idx]            = running_sum;
    }
  }
}

template <typename T>
__global__ void kde_reduce_kernel(const T* __restrict__ partial_max,
                                  const T* __restrict__ partial_sum,
                                  T* __restrict__ output,
                                  int n_query,
                                  int n_blocks,
                                  T log_norm)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_query) return;

  T rmax = kde_lowest<T>();
  T rsum = T(0);

  for (int b = 0; b < n_blocks; ++b) {
    const std::size_t idx = static_cast<std::size_t>(i) * n_blocks + b;
    const T pm            = partial_max[idx];
    const T ps            = partial_sum[idx];
    if (pm > rmax) {
      rsum = rsum * exp(rmax - pm) + ps;
      rmax = pm;
    } else {
      rsum += ps * exp(pm - rmax);
    }
  }
  output[i] = log(rsum) + rmax - log_norm;
}

template <typename T, DistanceType M>
constexpr int kde_cell_tile()
{
  constexpr int N_ACC    = KdeDistOp<T, M>::N_ACC;
  constexpr int ACC_REGS = sizeof(T) / 4;
  constexpr int RAW_TILE = 128 / (N_ACC * ACC_REGS);
  constexpr int MAX_TILE = (M == DistanceType::LpUnexpanded) ? 32 : 64;
  return RAW_TILE >= MAX_TILE ? MAX_TILE
         : RAW_TILE >= 32     ? 32
         : RAW_TILE >= 16     ? 16
         : RAW_TILE >= 8      ? 8
                              : 4;
}

template <typename T, DistanceType M>
cudaError_t launch_one_kde_metric(const T* query,
                                  const T* train,
                                  const T* weights,
                                  T* out_a,
                                  T* out_b,
                                  int n_query,
                                  int n_train,
                                  int d,
                                  T bandwidth,
                                  int kernel_code,
                                  T metric_arg,
                                  T log_norm,
                                  int train_chunk,
                                  int feat_tile,
                                  int n_query_blocks,
                                  int n_train_blocks,
                                  int threads,
                                  std::size_t smem_bytes,
                                  cudaStream_t stream,
                                  int sub_op = 0)
{
  constexpr int CELL_TILE = kde_cell_tile<T, M>();
  dim3 grid(n_query_blocks, n_train_blocks);
  kde_tiled_kernel<T, M, CELL_TILE><<<grid, threads, smem_bytes, stream>>>(query,
                                                                           train,
                                                                           weights,
                                                                           out_a,
                                                                           out_b,
                                                                           n_query,
                                                                           n_train,
                                                                           d,
                                                                           bandwidth,
                                                                           kernel_code,
                                                                           metric_arg,
                                                                           log_norm,
                                                                           train_chunk,
                                                                           feat_tile,
                                                                           sub_op);
  return cudaPeekAtLastError();
}

}  // namespace

template <typename T>
cudaError_t launch_kde_tiled(DistanceType metric,
                             const T* query,
                             const T* train,
                             const T* weights,
                             T* out_a,
                             T* out_b,
                             int n_query,
                             int n_train,
                             int d,
                             T bandwidth,
                             int kernel_code,
                             T metric_arg,
                             T log_norm,
                             int train_chunk,
                             int feat_tile,
                             int n_query_blocks,
                             int n_train_blocks,
                             int threads,
                             std::size_t smem_bytes,
                             cudaStream_t stream)
{
#define CUVS_KDE_CASE(M, SUB)                                      \
  return launch_one_kde_metric<T, DistanceType::M>(query,          \
                                                   train,          \
                                                   weights,        \
                                                   out_a,          \
                                                   out_b,          \
                                                   n_query,        \
                                                   n_train,        \
                                                   d,              \
                                                   bandwidth,      \
                                                   kernel_code,    \
                                                   metric_arg,     \
                                                   log_norm,       \
                                                   train_chunk,    \
                                                   feat_tile,      \
                                                   n_query_blocks, \
                                                   n_train_blocks, \
                                                   threads,        \
                                                   smem_bytes,     \
                                                   stream,         \
                                                   SUB)
  switch (metric) {
    case DistanceType::L2SqrtUnexpanded: CUVS_KDE_CASE(L2Expanded, 1);
    case DistanceType::L2Expanded: CUVS_KDE_CASE(L2Expanded, 0);
    case DistanceType::L1: CUVS_KDE_CASE(L1, 0);
    case DistanceType::Linf: CUVS_KDE_CASE(Linf, 0);
    case DistanceType::LpUnexpanded: CUVS_KDE_CASE(LpUnexpanded, 0);
    case DistanceType::CosineExpanded: CUVS_KDE_CASE(CosineExpanded, 0);
    case DistanceType::CorrelationExpanded: CUVS_KDE_CASE(CorrelationExpanded, 0);
    case DistanceType::Canberra: CUVS_KDE_CASE(Canberra, kHeavyCanberra);
    case DistanceType::HellingerExpanded: CUVS_KDE_CASE(Canberra, kHeavyHellinger);
    case DistanceType::JensenShannon: CUVS_KDE_CASE(Canberra, kHeavyJS);
    case DistanceType::KLDivergence: CUVS_KDE_CASE(Canberra, kHeavyKL);
    case DistanceType::HammingUnexpanded: CUVS_KDE_CASE(HammingUnexpanded, 0);
    case DistanceType::RusselRaoExpanded: CUVS_KDE_CASE(RusselRaoExpanded, 0);
    default: return cudaErrorInvalidValue;
  }
#undef CUVS_KDE_CASE
}

template <typename T>
cudaError_t launch_kde_reduce(const T* partial_max,
                              const T* partial_sum,
                              T* output,
                              int n_query,
                              int n_blocks,
                              T log_norm,
                              int n_query_blocks,
                              int threads,
                              cudaStream_t stream)
{
  kde_reduce_kernel<T><<<n_query_blocks, threads, 0, stream>>>(
    partial_max, partial_sum, output, n_query, n_blocks, log_norm);
  return cudaPeekAtLastError();
}

}  // namespace cuvs::distance::detail
