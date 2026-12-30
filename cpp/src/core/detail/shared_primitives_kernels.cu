/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "shared_primitives_kernels.hpp"

#include <raft/core/error.hpp>
#include <raft/core/operators.hpp>
#include <raft/linalg/norm.cuh>
#include <raft/linalg/reduce.cuh>
#include <raft/matrix/gather.cuh>
#include <raft/stats/histogram.cuh>
#include <raft/stats/mean.cuh>
#include <raft/util/cudart_utils.hpp>

#include <rmm/exec_policy.hpp>

#include <thrust/transform.h>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::core::detail {
namespace {

template <typename InT, typename OutT>
void launch_row_l2_norm_impl(
  cudaStream_t stream, const InT* input, OutT* out, int64_t n_rows, int64_t n_cols, bool take_sqrt)
{
  if (n_rows <= 0) { return; }
  if (n_cols <= 0) {
    RAFT_CUDA_TRY(cudaMemsetAsync(out, 0, static_cast<size_t>(n_rows) * sizeof(OutT), stream));
    return;
  }
  if (take_sqrt) {
    raft::linalg::rowNorm<raft::linalg::L2Norm, true, InT, int64_t, raft::sqrt_op, OutT>(
      out, input, n_cols, n_rows, stream, raft::sqrt_op{});
  } else {
    raft::linalg::rowNorm<raft::linalg::L2Norm, true, InT, int64_t, raft::identity_op, OutT>(
      out, input, n_cols, n_rows, stream, raft::identity_op{});
  }
}

template <typename T>
void launch_row_sum_impl(
  cudaStream_t stream, const T* input, T* out, int64_t n_rows, int64_t n_cols)
{
  if (n_rows <= 0) { return; }
  if (n_cols <= 0) {
    RAFT_CUDA_TRY(cudaMemsetAsync(out, 0, static_cast<size_t>(n_rows) * sizeof(T), stream));
    return;
  }
  raft::linalg::reduce<true, true, T, T, int64_t>(out, input, n_cols, n_rows, T{0}, stream);
}

template <typename T>
void launch_column_mean_impl(
  cudaStream_t stream, const T* input, T* out, int64_t n_rows, int64_t n_cols)
{
  if (n_cols <= 0) { return; }
  if (n_rows <= 0) {
    RAFT_CUDA_TRY(cudaMemsetAsync(out, 0, static_cast<size_t>(n_cols) * sizeof(T), stream));
    return;
  }
  raft::stats::mean<true, T, int64_t>(out, input, n_cols, n_rows, stream);
}

}  // namespace

void launch_row_l2_norm(cudaStream_t stream,
                        const float* input,
                        float* out,
                        int64_t n_rows,
                        int64_t n_cols,
                        bool take_sqrt)
{
  launch_row_l2_norm_impl<float, float>(stream, input, out, n_rows, n_cols, take_sqrt);
}

void launch_row_l2_norm(cudaStream_t stream,
                        const double* input,
                        double* out,
                        int64_t n_rows,
                        int64_t n_cols,
                        bool take_sqrt)
{
  launch_row_l2_norm_impl<double, double>(stream, input, out, n_rows, n_cols, take_sqrt);
}

void launch_row_l2_norm(cudaStream_t stream,
                        const half* input,
                        float* out,
                        int64_t n_rows,
                        int64_t n_cols,
                        bool take_sqrt)
{
  launch_row_l2_norm_impl<half, float>(stream, input, out, n_rows, n_cols, take_sqrt);
}

void launch_row_l2_norm(cudaStream_t stream,
                        const int8_t* input,
                        float* out,
                        int64_t n_rows,
                        int64_t n_cols,
                        bool take_sqrt)
{
  launch_row_l2_norm_impl<int8_t, float>(stream, input, out, n_rows, n_cols, take_sqrt);
}

void launch_row_l2_norm(cudaStream_t stream,
                        const uint8_t* input,
                        float* out,
                        int64_t n_rows,
                        int64_t n_cols,
                        bool take_sqrt)
{
  launch_row_l2_norm_impl<uint8_t, float>(stream, input, out, n_rows, n_cols, take_sqrt);
}

void launch_row_sum(
  cudaStream_t stream, const float* input, float* out, int64_t n_rows, int64_t n_cols)
{
  launch_row_sum_impl<float>(stream, input, out, n_rows, n_cols);
}

void launch_row_sum(
  cudaStream_t stream, const double* input, double* out, int64_t n_rows, int64_t n_cols)
{
  launch_row_sum_impl<double>(stream, input, out, n_rows, n_cols);
}

void launch_column_mean(
  cudaStream_t stream, const float* input, float* out, int64_t n_rows, int64_t n_cols)
{
  launch_column_mean_impl<float>(stream, input, out, n_rows, n_cols);
}

void launch_column_mean(
  cudaStream_t stream, const double* input, double* out, int64_t n_rows, int64_t n_cols)
{
  launch_column_mean_impl<double>(stream, input, out, n_rows, n_cols);
}

void launch_histogram_auto_u32(cudaStream_t stream,
                               int32_t* bins,
                               int64_t n_bins,
                               const uint32_t* data,
                               int64_t n_rows,
                               int64_t n_cols)
{
  if (n_bins <= 0 || n_cols <= 0) { return; }
  if (n_rows <= 0) {
    RAFT_CUDA_TRY(
      cudaMemsetAsync(bins, 0, static_cast<size_t>(n_cols * n_bins) * sizeof(int32_t), stream));
    return;
  }
  raft::stats::histogram<uint32_t, int64_t>(
    raft::stats::HistTypeAuto, bins, n_bins, data, n_rows, n_cols, stream);
}

void launch_gather_rows_device_bytes(cudaStream_t stream,
                                     const void* input,
                                     int64_t ld,
                                     int64_t n_cols,
                                     int elem_bytes,
                                     const int64_t* indices,
                                     int64_t n_samples,
                                     void* output)
{
  if (n_samples <= 0 || n_cols <= 0) { return; }
  auto run = [&](auto elem_tag) {
    using ElemT = decltype(elem_tag);
    // gatherImpl only checks N > 0; pass 1 since callers validate indices against n_rows_input.
    raft::matrix::detail::gather(static_cast<const ElemT*>(input),
                                 ld,
                                 n_cols,
                                 int64_t{1},
                                 indices,
                                 n_samples,
                                 static_cast<ElemT*>(output),
                                 stream);
  };
  switch (elem_bytes) {
    case 1: run(uint8_t{}); break;
    case 2: run(uint16_t{}); break;
    case 4: run(uint32_t{}); break;
    case 8: run(uint64_t{}); break;
    default: RAFT_FAIL("launch_gather_rows_device_bytes: unsupported elem_bytes=%d", elem_bytes);
  }
}

void launch_cast_i64_to_i32(cudaStream_t stream, const int64_t* in, int* out, int64_t n)
{
  if (n <= 0) { return; }
  thrust::transform(rmm::exec_policy_nosync(stream), in, in + n, out, [] __device__(int64_t v) {
    return static_cast<int>(v);
  });
}

}  // namespace cuvs::core::detail
