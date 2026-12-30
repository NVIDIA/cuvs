/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../distance/detail/kernels/distance_misc_kernels.hpp"
#include "../../distance/top_1_nn_double_kernels.hpp"
#include "../../distance/top_1_nn_float_internal.hpp"
#include "../../distance/unfused_distance_nn.cuh"
#include "../../neighbors/detail/ann_mapping.cuh"
#include "../../neighbors/detail/ann_utils.cuh"
#include "../../neighbors/detail/brute_force_kernels.hpp"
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

template <typename T>
struct merge_scalar_min_op {
  __device__ T operator()(T current, T candidate) const
  {
    return candidate < current ? candidate : current;
  }
};

template <typename IdxT, typename T>
struct merge_kvp_min_op {
  IdxT offset;

  __device__ raft::KeyValuePair<IdxT, T> operator()(raft::KeyValuePair<IdxT, T> current,
                                                    raft::KeyValuePair<IdxT, T> candidate) const
  {
    candidate.key += offset;
    return candidate.value < current.value ? candidate : current;
  }
};

template <typename T>
cudaError_t top_1_nn_merge_tile_impl(void* current,
                                     const void* candidate,
                                     int64_t rows,
                                     int64_t candidate_offset,
                                     uint8_t out_kind,
                                     cudaStream_t stream)
{
  if (rows <= 0) { return cudaSuccess; }
  if (out_kind == 0) {
    auto* cur       = static_cast<T*>(current);
    const auto* can = static_cast<const T*>(candidate);
    raft::linalg::binaryOp(cur, cur, can, rows, merge_scalar_min_op<T>{}, stream);
  } else if (out_kind == 1) {
    auto* cur       = static_cast<raft::KeyValuePair<int, T>*>(current);
    const auto* can = static_cast<const raft::KeyValuePair<int, T>*>(candidate);
    raft::linalg::binaryOp(
      cur, cur, can, rows, merge_kvp_min_op<int, T>{static_cast<int>(candidate_offset)}, stream);
  } else {
    auto* cur       = static_cast<raft::KeyValuePair<int64_t, T>*>(current);
    const auto* can = static_cast<const raft::KeyValuePair<int64_t, T>*>(candidate);
    raft::linalg::binaryOp(
      cur, cur, can, rows, merge_kvp_min_op<int64_t, T>{candidate_offset}, stream);
  }
  return cudaPeekAtLastError();
}

template <typename IdxT>
struct cagra_epilog_op {
  const uint32_t* neighbors;
  float* dist;
  bool take_sqrt;

  __device__ void operator()(IdxT* out, int64_t i) const
  {
    if (take_sqrt) { dist[i] = sqrtf(fmaxf(dist[i], 0.0f)); }
    *out = static_cast<IdxT>(neighbors[i]);
  }
};

template <typename T>
cudaError_t launch_top_1_nn_reduce_min_impl(void* output,
                                            const T* z,
                                            const T* x_norm,
                                            const T* y_norm,
                                            int64_t m,
                                            int64_t n,
                                            uint8_t out_kind,
                                            bool is_cosine,
                                            bool is_sqrt,
                                            bool init_out_buffer,
                                            cudaStream_t stream)
{
  if (m <= 0) { return cudaSuccess; }
  constexpr int kTpb = 128;
  const unsigned blk = static_cast<unsigned>(m);
  if (out_kind == 1) {
    cuvs::distance::reduce_min_kernel<T, int, kTpb>
      <<<blk, kTpb, 0, stream>>>(static_cast<raft::KeyValuePair<int, T>*>(output),
                                 static_cast<T*>(nullptr),
                                 z,
                                 x_norm,
                                 y_norm,
                                 static_cast<int>(m),
                                 static_cast<int>(n),
                                 is_cosine,
                                 is_sqrt,
                                 init_out_buffer);
  } else if (out_kind == 2) {
    cuvs::distance::reduce_min_kernel<T, int64_t, kTpb>
      <<<blk, kTpb, 0, stream>>>(static_cast<raft::KeyValuePair<int64_t, T>*>(output),
                                 static_cast<T*>(nullptr),
                                 z,
                                 x_norm,
                                 y_norm,
                                 m,
                                 n,
                                 is_cosine,
                                 is_sqrt,
                                 init_out_buffer);
  } else {
    cuvs::distance::reduce_min_kernel<T, int64_t, kTpb>
      <<<blk, kTpb, 0, stream>>>(static_cast<raft::KeyValuePair<int64_t, T>*>(nullptr),
                                 static_cast<T*>(output),
                                 z,
                                 x_norm,
                                 y_norm,
                                 m,
                                 n,
                                 is_cosine,
                                 is_sqrt,
                                 init_out_buffer);
  }
  return cudaGetLastError();
}

}  // namespace

cudaError_t launch_top_1_nn_double_reduce_min(void* output,
                                              const double* z,
                                              const double* x_norm,
                                              const double* y_norm,
                                              int64_t m,
                                              int64_t n,
                                              uint8_t out_kind,
                                              bool is_cosine,
                                              bool is_sqrt,
                                              bool init_out_buffer,
                                              cudaStream_t stream)
{
  return launch_top_1_nn_reduce_min_impl<double>(
    output, z, x_norm, y_norm, m, n, out_kind, is_cosine, is_sqrt, init_out_buffer, stream);
}

cudaError_t launch_top_1_nn_float_reduce_min(void* output,
                                             const float* z,
                                             const float* x_norm,
                                             const float* y_norm,
                                             int64_t m,
                                             int64_t n,
                                             uint8_t out_kind,
                                             bool is_cosine,
                                             bool is_sqrt,
                                             bool init_out_buffer,
                                             cudaStream_t stream)
{
  return launch_top_1_nn_reduce_min_impl<float>(
    output, z, x_norm, y_norm, m, n, out_kind, is_cosine, is_sqrt, init_out_buffer, stream);
}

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

cudaError_t launch_top_1_nn_double_merge_tile(void* current,
                                              const void* candidate,
                                              int64_t rows,
                                              int64_t candidate_offset,
                                              uint8_t out_kind,
                                              cudaStream_t stream)
{
  return top_1_nn_merge_tile_impl<double>(
    current, candidate, rows, candidate_offset, out_kind, stream);
}

cudaError_t launch_top_1_nn_float_merge_tile(void* current,
                                             const void* candidate,
                                             int64_t rows,
                                             int64_t candidate_offset,
                                             uint8_t out_kind,
                                             cudaStream_t stream)
{
  return top_1_nn_merge_tile_impl<float>(
    current, candidate, rows, candidate_offset, out_kind, stream);
}

cudaError_t launch_top_1_nn_float_cagra_epilog_kernel(const uint32_t* neighbors,
                                                      float* dist,
                                                      void* nearest_idx,
                                                      int64_t m,
                                                      bool idx_is_i64,
                                                      bool sqrt,
                                                      cudaStream_t stream)
{
  if (m <= 0) { return cudaSuccess; }
  if (idx_is_i64) {
    raft::linalg::writeOnlyUnaryOp(static_cast<int64_t*>(nearest_idx),
                                   m,
                                   cagra_epilog_op<int64_t>{neighbors, dist, sqrt},
                                   stream);
  } else {
    raft::linalg::writeOnlyUnaryOp(
      static_cast<int*>(nearest_idx), m, cagra_epilog_op<int>{neighbors, dist, sqrt}, stream);
  }
  return cudaGetLastError();
}

}  // namespace cuvs::distance::detail

namespace cuvs::distance::kernels::detail {

template <typename math_t>
void csr_row_l2_norm(raft::resources const& handle,
                     const int* indptr,
                     const math_t* values,
                     int nnz,
                     int n_rows,
                     math_t* out)
{
  if (n_rows <= 0) { return; }
  raft::sparse::linalg::rowNormCsr(
    handle, indptr, values, nnz, n_rows, out, raft::linalg::NormType::L2Norm);
}

template <typename math_t>
void csr_dense_spmm(raft::resources const& handle,
                    csr_input_matrix_view_t<math_t> x1,
                    dense_input_matrix_view_t<math_t> x2,
                    dense_output_matrix_view_t<math_t> out)
{
  if (out.extent(0) == 0 || out.extent(1) == 0) { return; }
  math_t alpha = math_t(1.0);
  math_t beta  = math_t(0.0);
  raft::sparse::linalg::spmm(handle, false, true, &alpha, x1, x2, &beta, out);
}

template void csr_row_l2_norm<float>(
  raft::resources const&, const int*, const float*, int, int, float*);
template void csr_row_l2_norm<double>(
  raft::resources const&, const int*, const double*, int, int, double*);

template void csr_dense_spmm<float>(raft::resources const&,
                                    csr_input_matrix_view_t<float>,
                                    dense_input_matrix_view_t<float>,
                                    dense_output_matrix_view_t<float>);
template void csr_dense_spmm<double>(raft::resources const&,
                                     csr_input_matrix_view_t<double>,
                                     dense_input_matrix_view_t<double>,
                                     dense_output_matrix_view_t<double>);

}  // namespace cuvs::distance::kernels::detail

// ---------------------------------------------------------------------------
// 4. Neighbors IVF / Brute-Force RAFT entry points
// ---------------------------------------------------------------------------

namespace cuvs::neighbors::detail {
namespace {

template <typename T>
void bf_masked_matmul_impl(raft::resources const& res,
                           raft::device_matrix_view<const T, int64_t, raft::row_major> queries,
                           raft::device_matrix_view<const T, int64_t, raft::row_major> dataset,
                           const uint32_t* mask_bits,
                           bool is_bitmap,
                           raft::device_csr_matrix_view<float, int64_t, int64_t, int64_t> csr)
{
  const int64_t m = queries.extent(0);
  const int64_t n = dataset.extent(0);
  if (m == 0 || n == 0 || csr.structure_view().get_nnz() == 0) { return; }
  if (is_bitmap) {
    raft::core::bitmap_view<const uint32_t, int64_t> bitmap(mask_bits, m, n);
    raft::sparse::linalg::masked_matmul(res, queries, dataset, bitmap, csr);
  } else {
    raft::core::bitset_view<const uint32_t, int64_t> bitset(mask_bits, n);
    raft::sparse::linalg::masked_matmul(res, queries, dataset, bitset, csr);
  }
}

}  // namespace

CUVS_EXPORT cudaError_t bf_transpose_half(raft::resources const& handle,
                                          const half* in,
                                          half* out,
                                          int64_t n_rows,
                                          int64_t n_cols,
                                          cudaStream_t)
{
  if (n_rows <= 0 || n_cols <= 0) { return cudaSuccess; }
  // Input is (n_rows x n_cols) col-major == (n_cols x n_rows) row-major.
  raft::linalg::transpose(
    handle,
    raft::make_device_matrix_view<const half, int64_t, raft::row_major>(in, n_cols, n_rows),
    raft::make_device_matrix_view<half, int64_t, raft::row_major>(out, n_rows, n_cols));
  return cudaPeekAtLastError();
}

CUVS_EXPORT void bf_masked_matmul_f32(
  raft::resources const& res,
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  raft::device_matrix_view<const float, int64_t, raft::row_major> dataset,
  const uint32_t* mask_bits,
  bool is_bitmap,
  raft::device_csr_matrix_view<float, int64_t, int64_t, int64_t> csr)
{
  bf_masked_matmul_impl<float>(res, queries, dataset, mask_bits, is_bitmap, csr);
}

CUVS_EXPORT void bf_masked_matmul_f16(
  raft::resources const& res,
  raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
  raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
  const uint32_t* mask_bits,
  bool is_bitmap,
  raft::device_csr_matrix_view<float, int64_t, int64_t, int64_t> csr)
{
  bf_masked_matmul_impl<half>(res, queries, dataset, mask_bits, is_bitmap, csr);
}

CUVS_EXPORT cudaError_t bf_csr_to_coo_i64(
  const int64_t* indptr, int64_t n_rows, int64_t* rows, int64_t nnz, cudaStream_t stream)
{
  if (n_rows <= 0 || nnz <= 0) { return cudaSuccess; }
  raft::sparse::convert::csr_to_coo(indptr, n_rows, rows, nnz, stream);
  return cudaPeekAtLastError();
}

}  // namespace cuvs::neighbors::detail
