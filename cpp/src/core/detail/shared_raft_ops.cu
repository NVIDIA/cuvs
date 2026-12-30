/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../distance/detail/kernels/distance_misc_kernels.hpp"
#include "shared_primitives.hpp"
#include "shared_primitives_kernels.hpp"

#include <raft/core/bitmap.hpp>
#include <raft/core/bitset.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/kvp.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/binary_op.cuh>
#include <raft/linalg/coalesced_reduction.cuh>
#include <raft/linalg/detail/normalize.cuh>
#include <raft/linalg/matrix_vector_op.cuh>
#include <raft/linalg/norm.cuh>
#include <raft/linalg/pca.cuh>
#include <raft/linalg/reduce.cuh>
#include <raft/linalg/reduce_cols_by_key.cuh>
#include <raft/linalg/reduce_rows_by_key.cuh>
#include <raft/linalg/transpose.cuh>
#include <raft/linalg/unary_op.cuh>
#include <raft/matrix/argmin.cuh>
#include <raft/matrix/sample_rows.cuh>
#include <raft/random/rng.cuh>
#include <raft/sparse/convert/coo.cuh>
#include <raft/sparse/convert/csr.cuh>
#include <raft/sparse/linalg/masked_matmul.cuh>
#include <raft/sparse/linalg/norm.cuh>
#include <raft/sparse/linalg/spmm.hpp>
#include <raft/stats/dispersion.cuh>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/iterator>
#include <cuda/stream>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/tabulate.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>

// ---------------------------------------------------------------------------
// 1. Core RAFT entry points (subsampling & sample_rows)
// ---------------------------------------------------------------------------

namespace cuvs::core::detail {

raft::device_vector<int64_t, int64_t> excess_subsample_i64(raft::resources const& handle,
                                                           raft::random::RngState random_state,
                                                           int64_t n_rows_input,
                                                           int64_t n_samples)
{
  RAFT_EXPECTS(n_samples <= n_rows_input, "Cannot have more training samples than dataset vectors");
  if (n_samples == 0) { return raft::make_device_vector<int64_t, int64_t>(handle, 0); }
  return raft::random::excess_subsample<int64_t, int64_t>(
    handle, random_state, n_rows_input, n_samples);
}

raft::device_vector<int, int> excess_subsample_i32(raft::resources const& handle,
                                                   raft::random::RngState random_state,
                                                   int n_rows_input,
                                                   int n_samples)
{
  auto idx_i64 = excess_subsample_i64(
    handle, random_state, static_cast<int64_t>(n_rows_input), static_cast<int64_t>(n_samples));
  auto out = raft::make_device_vector<int, int>(handle, n_samples);
  if (!raft::resource::get_dry_run_flag(handle) && n_samples > 0) {
    launch_cast_i64_to_i32(raft::resource::get_cuda_stream(handle).get(),
                           idx_i64.data_handle(),
                           out.data_handle(),
                           static_cast<int64_t>(n_samples));
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  return out;
}

void sample_rows_bytes_i64(raft::resources const& handle,
                           raft::random::RngState random_state,
                           const void* input,
                           int64_t ld,
                           int64_t n_rows_input,
                           int64_t n_cols,
                           int elem_bytes,
                           int64_t n_samples,
                           void* output)
{
  RAFT_EXPECTS(elem_bytes == 1 || elem_bytes == 2 || elem_bytes == 4 || elem_bytes == 8,
               "sample_rows_bytes_i64: unsupported elem_bytes=%d",
               elem_bytes);
  if (n_samples == 0 || n_cols == 0) { return; }
  auto run = [&](auto elem_tag) {
    using ElemT = decltype(elem_tag);
    auto out_view =
      raft::make_device_matrix_view<ElemT, int64_t>(static_cast<ElemT*>(output), n_samples, n_cols);
    raft::matrix::detail::sample_rows<ElemT, int64_t>(
      handle, random_state, static_cast<const ElemT*>(input), ld, n_rows_input, out_view);
  };
  switch (elem_bytes) {
    case 1: run(uint8_t{}); break;
    case 2: run(uint16_t{}); break;
    case 4: run(uint32_t{}); break;
    case 8: run(uint64_t{}); break;
  }
}

void sample_rows_bytes_i32(raft::resources const& handle,
                           raft::random::RngState random_state,
                           const void* input,
                           int ld,
                           int n_rows_input,
                           int n_cols,
                           int elem_bytes,
                           int n_samples,
                           void* output)
{
  sample_rows_bytes_i64(handle,
                        random_state,
                        input,
                        static_cast<int64_t>(ld),
                        static_cast<int64_t>(n_rows_input),
                        static_cast<int64_t>(n_cols),
                        elem_bytes,
                        static_cast<int64_t>(n_samples),
                        output);
}

}  // namespace cuvs::core::detail

// ---------------------------------------------------------------------------
// 2. Distance RAFT entry points
// ---------------------------------------------------------------------------

namespace cuvs::distance::detail {
namespace {

// op: 0=sqrt, 1=sq, 2=kl_log, 3=kl_exp
template <typename DataT>
struct unary_inplace_op {
  uint8_t op;

  __device__ DataT operator()(DataT val) const
  {
    if constexpr (std::is_same_v<DataT, __half>) {
      const float v = __half2float(val);
      float out     = v;
      if (op == 0) {
        out = sqrtf(v);
      } else if (op == 1) {
        out = v * v;
      } else if (op == 2) {
        const bool z = (v == 0.0f);
        out          = (!z) * logf(v + z);
      } else {
        const bool z = (v == 0.0f);
        out          = (!z) * expf(v);
      }
      return __float2half(out);
    } else {
      if (op == 0) { return sqrt(val); }
      if (op == 1) { return val * val; }
      if (op == 2) {
        const bool z = (val == DataT(0));
        return (!z) * log(val + z);
      }
      const bool z = (val == DataT(0));
      return (!z) * exp(val);
    }
  }
};

}  // namespace

template <typename DataT, typename OutT>
void col_major_row_reduce(const DataT* x,
                          OutT* out,
                          int64_t m,
                          int64_t k,
                          bool squared,
                          bool take_sqrt,
                          cudaStream_t stream)
{
  if (m <= 0) { return; }
  if (!squared) {
    raft::linalg::reduce<false, true>(
      out, x, k, m, OutT(0), stream, false, raft::identity_op(), raft::add_op());
  } else if (take_sqrt) {
    raft::linalg::rowNorm<raft::linalg::L2Norm, false>(out, x, k, m, stream, raft::sqrt_op());
  } else {
    raft::linalg::rowNorm<raft::linalg::L2Norm, false>(out, x, k, m, stream, raft::identity_op());
  }
}

template void col_major_row_reduce<float, float>(
  const float*, float*, int64_t, int64_t, bool, bool, cudaStream_t);
template void col_major_row_reduce<double, double>(
  const double*, double*, int64_t, int64_t, bool, bool, cudaStream_t);
template void col_major_row_reduce<__half, float>(
  const __half*, float*, int64_t, int64_t, bool, bool, cudaStream_t);

void row_major_half_row_sum(const __half* x, float* out, int64_t m, int64_t k, cudaStream_t stream)
{
  if (m <= 0) { return; }
  raft::linalg::reduce<true, true>(
    out, x, k, m, 0.0f, stream, false, raft::identity_op(), raft::add_op());
}

template <typename DataT>
void elementwise_sqrt_inplace(DataT* x, int64_t n, cudaStream_t stream)
{
  if (n <= 0) { return; }
  raft::linalg::unaryOp(x, x, n, unary_inplace_op<DataT>{0}, stream);
}

template <typename DataT>
void elementwise_sq_inplace(DataT* x, int64_t n, cudaStream_t stream)
{
  if (n <= 0) { return; }
  raft::linalg::unaryOp(x, x, n, unary_inplace_op<DataT>{1}, stream);
}

template <typename DataT>
void elementwise_kl_log_inplace(DataT* y, int64_t n, cudaStream_t stream)
{
  if (n <= 0) { return; }
  raft::linalg::unaryOp(y, y, n, unary_inplace_op<DataT>{2}, stream);
}

template <typename DataT>
void elementwise_kl_exp_inplace(DataT* y, int64_t n, cudaStream_t stream)
{
  if (n <= 0) { return; }
  raft::linalg::unaryOp(y, y, n, unary_inplace_op<DataT>{3}, stream);
}

template void elementwise_sqrt_inplace<float>(float*, int64_t, cudaStream_t);
template void elementwise_sqrt_inplace<double>(double*, int64_t, cudaStream_t);
template void elementwise_sqrt_inplace<__half>(__half*, int64_t, cudaStream_t);

template void elementwise_sq_inplace<float>(float*, int64_t, cudaStream_t);
template void elementwise_sq_inplace<double>(double*, int64_t, cudaStream_t);
template void elementwise_sq_inplace<__half>(__half*, int64_t, cudaStream_t);

template void elementwise_kl_log_inplace<float>(float*, int64_t, cudaStream_t);
template void elementwise_kl_log_inplace<double>(double*, int64_t, cudaStream_t);
template void elementwise_kl_log_inplace<__half>(__half*, int64_t, cudaStream_t);

template void elementwise_kl_exp_inplace<float>(float*, int64_t, cudaStream_t);
template void elementwise_kl_exp_inplace<double>(double*, int64_t, cudaStream_t);
template void elementwise_kl_exp_inplace<__half>(__half*, int64_t, cudaStream_t);

}  // namespace cuvs::distance::detail
