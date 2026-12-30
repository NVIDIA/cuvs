/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "distance_nn_helper.cuh"

#include "../../src/distance/unfused_distance_nn.cuh"

#include <cuda/std/limits>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cuda_utils.cuh>

namespace cuvs::neighbors {

namespace {

__global__ void fill_int8_kernel(int8_t* buff, int len, int seed_offset)
{
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  for (int i = tid; i < len; i += blockDim.x * gridDim.x) {
    int hash = (i + seed_offset) * 1103515245 + 12345;
    buff[i]  = static_cast<int8_t>((hash >> 16) & 0xFF);
  }
}

template <typename T>
_RAFT_HOST_DEVICE T ref_max_val()
{
  if constexpr (std::is_same<T, half>::value) {
    return CUDART_MAX_NORMAL_FP16;
  } else {
    return cuda::std::numeric_limits<T>::max();
  }
}

template <typename DataT, typename AccT, typename IdxT>
__device__ AccT l2_distance(const DataT* v1, const DataT* v2, IdxT K)
{
  AccT th_dist = AccT(0.0);
  for (IdxT k = 0; k < K; k++) {
    AccT diff = AccT(v1[k]) - AccT(v2[k]);
    th_dist += (diff * diff);
  }
  return th_dist;
}

template <typename DataT, typename AccT, typename IdxT>
__device__ AccT inner_product(const DataT* v1, const DataT* v2, IdxT K)
{
  AccT result = AccT(0.0);
  for (IdxT k = 0; k < K; k++) {
    result += AccT(v1[k]) * AccT(v2[k]);
  }
  return result;
}

template <typename DataT, typename AccT, typename IdxT>
__device__ AccT cosine_distance(const DataT* v1, const DataT* v2, IdxT K)
{
  AccT v1_norm = AccT(0.0);
  AccT v2_norm = AccT(0.0);
  AccT v1v2    = AccT(0.0);

  for (IdxT k = 0; k < K; k++) {
    v1_norm += (AccT(v1[k]) * AccT(v1[k]));
    v2_norm += (AccT(v2[k]) * AccT(v2[k]));
    v1v2 += (AccT(v1[k]) * AccT(v2[k]));
  }

  v1_norm = raft::sqrt(v1_norm);
  v2_norm = raft::sqrt(v2_norm);
  return AccT(1.0) - (v1v2 / (v1_norm * v2_norm));
}

template <typename DataT, typename AccT, typename OutT, typename IdxT>
__global__ void ref_nn_kernel(
  OutT* out, const DataT* A, const DataT* B, IdxT M, IdxT N, IdxT K, bool sqrt, DistanceType metric)
{
  IdxT tid = threadIdx.x + blockIdx.x * IdxT(blockDim.x);

  for (IdxT m = tid; m < M; m += (blockDim.x * gridDim.x)) {
    IdxT min_index = N + 1;
    AccT min_dist  = ref_max_val<AccT>();
    AccT min_score = ref_max_val<AccT>();

    for (IdxT n = 0; n < N; n++) {
      AccT dist;
      if (metric == DistanceType::L2SqrtExpanded || metric == DistanceType::L2Expanded) {
        dist = l2_distance<DataT, AccT, IdxT>(&A[m * K], &B[n * K], K);
      } else if (metric == DistanceType::CosineExpanded) {
        dist = cosine_distance<DataT, AccT, IdxT>(&A[m * K], &B[n * K], K);
      } else {
        dist = inner_product<DataT, AccT, IdxT>(&A[m * K], &B[n * K], K);
      }
      const auto score = metric == DistanceType::InnerProduct ? -dist : dist;
      if (score < min_score) {
        min_score = score;
        min_dist  = dist;
        min_index = n;
      }
    }

    if constexpr (std::is_fundamental<OutT>::value) {
      static_assert(std::is_same<OutT, AccT>::value, "OutT and AccT are not same type");
      out[m] = AccT(min_dist);
    } else {
      static_assert(std::is_same<OutT, raft::KeyValuePair<IdxT, AccT>>::value,
                    "OutT is not raft::KeyValuePair<> type");
      out[m].key = IdxT(min_index);
      if (sqrt && metric != DistanceType::InnerProduct) {
        out[m].value = raft::sqrt(AccT(min_dist));
      } else {
        out[m].value = AccT(min_dist);
      }
    }
  }
}

template <typename DataT, typename AccT, typename IdxT>
__global__ void ref_nn_selected_kernel(AccT* out,
                                       const IdxT* selected_indices,
                                       const DataT* A,
                                       const DataT* B,
                                       IdxT M,
                                       IdxT N,
                                       IdxT K,
                                       bool sqrt,
                                       DistanceType metric)
{
  IdxT tid = threadIdx.x + blockIdx.x * IdxT(blockDim.x);
  for (IdxT m = tid; m < M; m += blockDim.x * gridDim.x) {
    const auto n = selected_indices[m];
    if (n < 0 || n >= N) {
      out[m] = ref_max_val<AccT>();
      continue;
    }

    AccT dist;
    if (metric == DistanceType::L2SqrtExpanded || metric == DistanceType::L2Expanded) {
      dist = l2_distance<DataT, AccT, IdxT>(&A[m * K], &B[n * K], K);
    } else if (metric == DistanceType::CosineExpanded) {
      dist = cosine_distance<DataT, AccT, IdxT>(&A[m * K], &B[n * K], K);
    } else {
      dist = inner_product<DataT, AccT, IdxT>(&A[m * K], &B[n * K], K);
    }
    out[m] = sqrt && metric != DistanceType::InnerProduct ? raft::sqrt(dist) : dist;
  }
}

}  // namespace

void fill_int8_test_data(int8_t* buff, int len, int seed_offset, cudaStream_t stream)
{
  fill_int8_kernel<<<1000, 256, 0, stream>>>(buff, len, seed_offset);
  RAFT_CUDA_TRY(cudaGetLastError());
}

template <typename DataT, typename AccT, typename OutT, typename IdxT>
void ref_nn(raft::resources const& handle,
            OutT* out,
            const DataT* A,
            const DataT* B,
            IdxT m,
            IdxT n,
            IdxT k,
            bool sqrt,
            DistanceType metric)
{
  const auto stream = raft::resource::get_cuda_stream(handle);
  ref_nn_kernel<DataT, AccT, OutT, IdxT>
    <<<(m + 127) / 128, 128, 0, stream.get()>>>(out, A, B, m, n, k, sqrt, metric);
  RAFT_CUDA_TRY(cudaGetLastError());
}

template <typename DataT, typename AccT, typename IdxT>
void ref_nn_selected(raft::resources const& handle,
                     AccT* out,
                     const IdxT* selected_indices,
                     const DataT* A,
                     const DataT* B,
                     IdxT m,
                     IdxT n,
                     IdxT k,
                     bool sqrt,
                     DistanceType metric)
{
  const auto stream = raft::resource::get_cuda_stream(handle);
  ref_nn_selected_kernel<DataT, AccT, IdxT>
    <<<(m + 127) / 128, 128, 0, stream.get()>>>(out, selected_indices, A, B, m, n, k, sqrt, metric);
  RAFT_CUDA_TRY(cudaGetLastError());
}

template <typename DataT, typename AccT, typename OutT, typename IdxT>
void run_unfused_distance_nn(raft::resources const& handle,
                             OutT* out,
                             const DataT* x,
                             const DataT* y,
                             const AccT* x_norm,
                             const AccT* y_norm,
                             IdxT m,
                             IdxT n,
                             IdxT k,
                             AccT* workspace,
                             bool sqrt,
                             bool init_out,
                             bool is_row_major,
                             DistanceType metric,
                             float metric_arg)
{
  cuvs::distance::unfusedDistanceNNMinReduce<DataT, AccT, OutT, IdxT>(handle,
                                                                      out,
                                                                      x,
                                                                      y,
                                                                      x_norm,
                                                                      y_norm,
                                                                      m,
                                                                      n,
                                                                      k,
                                                                      workspace,
                                                                      sqrt,
                                                                      init_out,
                                                                      is_row_major,
                                                                      metric,
                                                                      metric_arg);
}

#define INSTANTIATE_REF_NN(DataT, AccT, IdxT)                              \
  template void ref_nn<DataT, AccT, raft::KeyValuePair<IdxT, AccT>, IdxT>( \
    raft::resources const&,                                                \
    raft::KeyValuePair<IdxT, AccT>*,                                       \
    const DataT*,                                                          \
    const DataT*,                                                          \
    IdxT,                                                                  \
    IdxT,                                                                  \
    IdxT,                                                                  \
    bool,                                                                  \
    DistanceType)

INSTANTIATE_REF_NN(float, float, int32_t);
INSTANTIATE_REF_NN(float, float, int64_t);
INSTANTIATE_REF_NN(half, float, int32_t);
INSTANTIATE_REF_NN(int8_t, int32_t, int32_t);
INSTANTIATE_REF_NN(int8_t, float, int32_t);
#undef INSTANTIATE_REF_NN

#define INSTANTIATE_REF_NN_SELECTED(DataT, AccT, IdxT)                     \
  template void ref_nn_selected<DataT, AccT, IdxT>(raft::resources const&, \
                                                   AccT*,                  \
                                                   const IdxT*,            \
                                                   const DataT*,           \
                                                   const DataT*,           \
                                                   IdxT,                   \
                                                   IdxT,                   \
                                                   IdxT,                   \
                                                   bool,                   \
                                                   DistanceType)

INSTANTIATE_REF_NN_SELECTED(float, float, int32_t);
INSTANTIATE_REF_NN_SELECTED(float, float, int64_t);
INSTANTIATE_REF_NN_SELECTED(half, float, int32_t);
#undef INSTANTIATE_REF_NN_SELECTED

#define INSTANTIATE_UNFUSED_NN(DataT, AccT, IdxT)                                           \
  template void run_unfused_distance_nn<DataT, AccT, raft::KeyValuePair<IdxT, AccT>, IdxT>( \
    raft::resources const&,                                                                 \
    raft::KeyValuePair<IdxT, AccT>*,                                                        \
    const DataT*,                                                                           \
    const DataT*,                                                                           \
    const AccT*,                                                                            \
    const AccT*,                                                                            \
    IdxT,                                                                                   \
    IdxT,                                                                                   \
    IdxT,                                                                                   \
    AccT*,                                                                                  \
    bool,                                                                                   \
    bool,                                                                                   \
    bool,                                                                                   \
    DistanceType,                                                                           \
    float)

INSTANTIATE_UNFUSED_NN(float, float, int32_t);
INSTANTIATE_UNFUSED_NN(half, float, int32_t);
INSTANTIATE_UNFUSED_NN(int8_t, int32_t, int32_t);
INSTANTIATE_UNFUSED_NN(int8_t, float, int32_t);
#undef INSTANTIATE_UNFUSED_NN

}  // namespace cuvs::neighbors
