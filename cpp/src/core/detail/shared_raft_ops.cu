/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "shared_primitives.hpp"
#include "shared_primitives_kernels.hpp"

#include "../../cluster/detail/kmeans_balanced_kernels.hpp"
#include "../../cluster/detail/kmeans_small_kernels.hpp"
#include "../../cluster/detail/single_linkage_ops.hpp"
#include "../../distance/detail/kernels/distance_misc_kernels.hpp"
#include "../../distance/top_1_nn_double_kernels.hpp"
#include "../../distance/top_1_nn_float_internal.hpp"
#include "../../distance/unfused_distance_nn.cuh"
#include "../../neighbors/detail/ann_mapping.cuh"
#include "../../neighbors/detail/ann_utils.cuh"
#include "../../neighbors/detail/brute_force_kernels.hpp"
#include "../../preprocessing/detail/rotation_matrix.cuh"
#include "../../preprocessing/pca/detail/pca_kernels.hpp"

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
// 3. Cluster RAFT entry points
// ---------------------------------------------------------------------------

namespace cuvs::cluster::agglomerative::detail {

void sorted_coo_to_csr_raft_i32(
  const int* rows, size_t nnz, int* indptr, size_t n_rows_plus_1, cudaStream_t stream)
{
  raft::sparse::convert::sorted_coo_to_csr(
    rows, static_cast<int>(nnz), indptr, static_cast<int>(n_rows_plus_1), stream);
}

void sorted_coo_to_csr_raft_i64(
  const int64_t* rows, size_t nnz, int64_t* indptr, size_t n_rows_plus_1, cudaStream_t stream)
{
  raft::sparse::convert::sorted_coo_to_csr(
    rows, static_cast<int64_t>(nnz), indptr, static_cast<int64_t>(n_rows_plus_1), stream);
}

}  // namespace cuvs::cluster::agglomerative::detail

namespace cuvs::cluster::kmeans::detail {
namespace {

template <typename IdxT, typename DataT>
using KvpT = raft::KeyValuePair<IdxT, DataT>;

template <typename IdxT, typename DataT>
void rowwise_argmin_update_impl(
  void* kvp_out, const DataT* dists, IdxT ns, IdxT nc, IdxT c_offset, cudaStream_t stream)
{
  if (ns <= 0 || nc <= 0) { return; }
  auto* out = static_cast<KvpT<IdxT, DataT>*>(kvp_out);
  raft::linalg::coalescedReduction<DataT, KvpT<IdxT, DataT>, IdxT>(
    out,
    dists,
    nc,
    ns,
    KvpT<IdxT, DataT>{IdxT{0}, std::numeric_limits<DataT>::max()},
    stream,
    true,
    [c_offset] __device__(DataT val, IdxT col) -> KvpT<IdxT, DataT> {
      return KvpT<IdxT, DataT>{c_offset + col, val};
    },
    raft::argmin_op{},
    raft::identity_op{});
}

template <typename DataT>
void rowwise_min_update_impl(
  DataT* min_out, const DataT* dists, int64_t ns, int64_t nc, cudaStream_t stream)
{
  if (ns <= 0 || nc <= 0) { return; }
  raft::linalg::coalescedReduction<DataT, DataT, int64_t>(min_out,
                                                          dists,
                                                          nc,
                                                          ns,
                                                          std::numeric_limits<DataT>::max(),
                                                          stream,
                                                          true,
                                                          raft::identity_op{},
                                                          raft::min_op{},
                                                          raft::identity_op{});
}

template <typename CountT>
void scale_rows_mul_impl(
  float* centers, const CountT* sizes, int64_t n_clusters, int64_t dim, cudaStream_t stream)
{
  if (n_clusters <= 0 || dim <= 0) { return; }
  raft::resources res;
  raft::resource::set_cuda_stream(res, stream);
  auto centers_view = raft::make_device_matrix_view<float, int64_t>(centers, n_clusters, dim);
  auto sizes_view   = raft::make_device_vector_view<const CountT, int64_t>(sizes, n_clusters);
  raft::linalg::matrix_vector_op<raft::Apply::ALONG_COLUMNS>(
    res, raft::make_const_mdspan(centers_view), sizes_view, centers_view, raft::mul_op{});
}

template <typename CountT>
void scale_rows_div_checkzero_impl(
  float* centers, const CountT* sizes, int64_t n_clusters, int64_t dim, cudaStream_t stream)
{
  if (n_clusters <= 0 || dim <= 0) { return; }
  raft::resources res;
  raft::resource::set_cuda_stream(res, stream);
  auto centers_view = raft::make_device_matrix_view<float, int64_t>(centers, n_clusters, dim);
  auto sizes_view   = raft::make_device_vector_view<const CountT, int64_t>(sizes, n_clusters);
  raft::linalg::matrix_vector_op<raft::Apply::ALONG_COLUMNS>(
    res, raft::make_const_mdspan(centers_view), sizes_view, centers_view, raft::div_checkzero_op{});
}

struct strided_key_u32_op {
  const char* base;
  std::ptrdiff_t stride;
  bool is_64bit;

  __host__ __device__ __forceinline__ uint32_t operator()(int64_t idx) const
  {
    const char* p = base + idx * stride;
    if (is_64bit) { return static_cast<uint32_t>(*reinterpret_cast<const int64_t*>(p)); }
    return *reinterpret_cast<const uint32_t*>(p);
  }
};

template <typename DataIterT, typename SumsT>
void dispatch_reduce_rows_with_keys(DataIterT d_A,
                                    int64_t lda,
                                    const void* keys_base,
                                    std::ptrdiff_t key_stride_bytes,
                                    bool key_is_64bit,
                                    const SumsT* d_weights,
                                    int64_t nrows,
                                    int64_t ncols,
                                    int64_t nkeys,
                                    SumsT* d_sums,
                                    cudaStream_t stream,
                                    bool reset_sums)
{
  if (!key_is_64bit && key_stride_bytes == static_cast<std::ptrdiff_t>(sizeof(uint32_t))) {
    raft::linalg::reduce_rows_by_key(d_A,
                                     lda,
                                     static_cast<const uint32_t*>(keys_base),
                                     d_weights,
                                     static_cast<char*>(nullptr),
                                     nrows,
                                     ncols,
                                     nkeys,
                                     d_sums,
                                     stream,
                                     reset_sums);
  } else {
    auto key_iter = thrust::make_transform_iterator(
      cuda::counting_iterator<int64_t>(0),
      strided_key_u32_op{static_cast<const char*>(keys_base), key_stride_bytes, key_is_64bit});
    raft::linalg::reduce_rows_by_key(d_A,
                                     lda,
                                     key_iter,
                                     d_weights,
                                     static_cast<char*>(nullptr),
                                     nrows,
                                     ncols,
                                     nkeys,
                                     d_sums,
                                     stream,
                                     reset_sums);
  }
}

}  // namespace

void rowwise_argmin_update_f32_i32(
  void* kvp_out, const float* dists, int ns, int nc, int c_offset, cudaStream_t stream)
{
  rowwise_argmin_update_impl<int, float>(kvp_out, dists, ns, nc, c_offset, stream);
}

void rowwise_argmin_update_f32_i64(
  void* kvp_out, const float* dists, int64_t ns, int64_t nc, int64_t c_offset, cudaStream_t stream)
{
  rowwise_argmin_update_impl<int64_t, float>(kvp_out, dists, ns, nc, c_offset, stream);
}

void rowwise_argmin_update_f64_i32(
  void* kvp_out, const double* dists, int ns, int nc, int c_offset, cudaStream_t stream)
{
  rowwise_argmin_update_impl<int, double>(kvp_out, dists, ns, nc, c_offset, stream);
}

void rowwise_argmin_update_f64_i64(
  void* kvp_out, const double* dists, int64_t ns, int64_t nc, int64_t c_offset, cudaStream_t stream)
{
  rowwise_argmin_update_impl<int64_t, double>(kvp_out, dists, ns, nc, c_offset, stream);
}

void rowwise_min_update_f32(
  float* min_out, const float* dists, int64_t ns, int64_t nc, cudaStream_t stream)
{
  rowwise_min_update_impl<float>(min_out, dists, ns, nc, stream);
}

void rowwise_min_update_f64(
  double* min_out, const double* dists, int64_t ns, int64_t nc, cudaStream_t stream)
{
  rowwise_min_update_impl<double>(min_out, dists, ns, nc, stream);
}

float cluster_dispersion_f32_i32(raft::resources const& handle,
                                 const float* centroids,
                                 const int* cluster_sizes,
                                 int n_clusters,
                                 int n_points,
                                 int dim)
{
  auto centroids_view = raft::make_device_matrix_view<const float, int>(centroids, n_clusters, dim);
  auto sizes_view     = raft::make_device_vector_view<const int, int>(cluster_sizes, n_clusters);
  return raft::stats::cluster_dispersion(
    handle, centroids_view, sizes_view, std::nullopt, n_points);
}

void scale_rows_mul_f32_u32(
  float* centers, const uint32_t* sizes, int64_t n_clusters, int64_t dim, cudaStream_t stream)
{
  scale_rows_mul_impl<uint32_t>(centers, sizes, n_clusters, dim, stream);
}

void scale_rows_mul_f32_u64(float* centers,
                            const unsigned long long* sizes,
                            int64_t n_clusters,
                            int64_t dim,
                            cudaStream_t stream)
{
  scale_rows_mul_impl<unsigned long long>(centers, sizes, n_clusters, dim, stream);
}

void scale_rows_div_checkzero_f32_u32(
  float* centers, const uint32_t* sizes, int64_t n_clusters, int64_t dim, cudaStream_t stream)
{
  scale_rows_div_checkzero_impl<uint32_t>(centers, sizes, n_clusters, dim, stream);
}

void scale_rows_div_checkzero_f32_u64(float* centers,
                                      const unsigned long long* sizes,
                                      int64_t n_clusters,
                                      int64_t dim,
                                      cudaStream_t stream)
{
  scale_rows_div_checkzero_impl<unsigned long long>(centers, sizes, n_clusters, dim, stream);
}

void row_l2_normalize_f32(
  float* data, int64_t n_rows, int64_t n_cols, float eps, cudaStream_t stream)
{
  if (n_rows <= 0 || n_cols <= 0) { return; }
  raft::resources res;
  raft::resource::set_cuda_stream(res, stream);
  rmm::device_uvector<float> norms(static_cast<size_t>(n_rows), stream);
  cuvs::core::detail::launch_row_l2_norm(stream, data, norms.data(), n_rows, n_cols, true);
  auto data_view  = raft::make_device_matrix_view<float, int64_t>(data, n_rows, n_cols);
  auto norms_view = raft::make_device_vector_view<const float, int64_t>(norms.data(), n_rows);
  raft::linalg::matrix_vector_op<raft::Apply::ALONG_COLUMNS>(
    res,
    raft::make_const_mdspan(data_view),
    norms_view,
    data_view,
    [eps] __device__(float x, float n) -> float { return (n > eps) ? (x / n) : x; });
}

void launch_reduce_rows_by_key_raft(int data_kind,
                                    const void* d_A,
                                    int64_t lda,
                                    const void* keys_base,
                                    std::ptrdiff_t key_stride_bytes,
                                    bool key_is_64bit,
                                    const void* d_weights,
                                    int64_t nrows,
                                    int64_t ncols,
                                    int64_t nkeys,
                                    void* d_sums,
                                    cudaStream_t stream,
                                    bool reset_sums,
                                    bool dry_run)
{
  if (dry_run) { return; }
  using map_f32 = cuvs::spatial::knn::detail::utils::mapping<float>;
  switch (data_kind) {
    case 0:
      dispatch_reduce_rows_with_keys(static_cast<const float*>(d_A),
                                     lda,
                                     keys_base,
                                     key_stride_bytes,
                                     key_is_64bit,
                                     static_cast<const float*>(d_weights),
                                     nrows,
                                     ncols,
                                     nkeys,
                                     static_cast<float*>(d_sums),
                                     stream,
                                     reset_sums);
      break;
    case 1:
      dispatch_reduce_rows_with_keys(static_cast<const double*>(d_A),
                                     lda,
                                     keys_base,
                                     key_stride_bytes,
                                     key_is_64bit,
                                     static_cast<const double*>(d_weights),
                                     nrows,
                                     ncols,
                                     nkeys,
                                     static_cast<double*>(d_sums),
                                     stream,
                                     reset_sums);
      break;
    case 2: {
      thrust::transform_iterator<map_f32, const half*> iter(static_cast<const half*>(d_A),
                                                            map_f32{});
      dispatch_reduce_rows_with_keys(iter,
                                     lda,
                                     keys_base,
                                     key_stride_bytes,
                                     key_is_64bit,
                                     static_cast<const float*>(d_weights),
                                     nrows,
                                     ncols,
                                     nkeys,
                                     static_cast<float*>(d_sums),
                                     stream,
                                     reset_sums);
      break;
    }
    case 3: {
      thrust::transform_iterator<map_f32, const int8_t*> iter(static_cast<const int8_t*>(d_A),
                                                              map_f32{});
      dispatch_reduce_rows_with_keys(iter,
                                     lda,
                                     keys_base,
                                     key_stride_bytes,
                                     key_is_64bit,
                                     static_cast<const float*>(d_weights),
                                     nrows,
                                     ncols,
                                     nkeys,
                                     static_cast<float*>(d_sums),
                                     stream,
                                     reset_sums);
      break;
    }
    case 4: {
      thrust::transform_iterator<map_f32, const uint8_t*> iter(static_cast<const uint8_t*>(d_A),
                                                               map_f32{});
      dispatch_reduce_rows_with_keys(iter,
                                     lda,
                                     keys_base,
                                     key_stride_bytes,
                                     key_is_64bit,
                                     static_cast<const float*>(d_weights),
                                     nrows,
                                     ncols,
                                     nkeys,
                                     static_cast<float*>(d_sums),
                                     stream,
                                     reset_sums);
      break;
    }
    case 5: {
      auto decoder = cuvs::spatial::knn::detail::utils::bitwise_decode_op<float, int64_t>(
        static_cast<const uint8_t*>(d_A));
      auto iter = thrust::make_transform_iterator(cuda::counting_iterator<int64_t>(0), decoder);
      dispatch_reduce_rows_with_keys(iter,
                                     lda,
                                     keys_base,
                                     key_stride_bytes,
                                     key_is_64bit,
                                     static_cast<const float*>(d_weights),
                                     nrows,
                                     ncols,
                                     nkeys,
                                     static_cast<float*>(d_sums),
                                     stream,
                                     reset_sums);
      break;
    }
  }
}

void launch_reduce_cols_by_key_f32(const float* weights,
                                   const void* keys_base,
                                   std::ptrdiff_t key_stride_bytes,
                                   bool key_is_64bit,
                                   int64_t n_samples,
                                   int64_t n_clusters,
                                   float* out,
                                   bool reset_sums,
                                   cudaStream_t stream)
{
  auto key_iter = thrust::make_transform_iterator(
    cuda::counting_iterator<int64_t>(0),
    strided_key_u32_op{static_cast<const char*>(keys_base), key_stride_bytes, key_is_64bit});
  raft::linalg::reduce_cols_by_key(
    weights, key_iter, out, int64_t{1}, n_samples, n_clusters, stream, reset_sums);
}

void launch_reduce_cols_by_key_f64(const double* weights,
                                   const void* keys_base,
                                   std::ptrdiff_t key_stride_bytes,
                                   bool key_is_64bit,
                                   int64_t n_samples,
                                   int64_t n_clusters,
                                   double* out,
                                   bool reset_sums,
                                   cudaStream_t stream)
{
  auto key_iter = thrust::make_transform_iterator(
    cuda::counting_iterator<int64_t>(0),
    strided_key_u32_op{static_cast<const char*>(keys_base), key_stride_bytes, key_is_64bit});
  raft::linalg::reduce_cols_by_key(
    weights, key_iter, out, int64_t{1}, n_samples, n_clusters, stream, reset_sums);
}

void launch_rowwise_argmin_f32_u32(
  const float* mat, int64_t n_rows, int64_t n_cols, uint32_t* out_labels, cudaStream_t stream)
{
  if (n_rows <= 0 || n_cols <= 0) { return; }
  raft::resources res;
  raft::resource::set_cuda_stream(res, stream);
  raft::matrix::argmin(res,
                       raft::make_device_matrix_view<const float, int64_t>(mat, n_rows, n_cols),
                       raft::make_device_vector_view<uint32_t, int64_t>(out_labels, n_rows));
}

void launch_bitwise_decode_u8_to_f32(const uint8_t* in,
                                     float* out,
                                     int64_t total_bits,
                                     cudaStream_t stream)
{
  if (total_bits <= 0) { return; }
  thrust::tabulate(rmm::exec_policy_nosync(stream),
                   out,
                   out + total_bits,
                   cuvs::spatial::knn::detail::utils::bitwise_decode_op<float, int64_t>(in));
}

}  // namespace cuvs::cluster::kmeans::detail

// ---------------------------------------------------------------------------
// 4. Neighbors IVF / Brute-Force RAFT entry points
// ---------------------------------------------------------------------------

namespace cuvs::neighbors::ivf_pq::detail {

cudaError_t launch_row_normalize_l2_raw(cudaStream_t stream,
                                        float* data,
                                        int64_t n_rows,
                                        int64_t n_cols)
{
  if (n_rows <= 0 || n_cols <= 0) { return cudaSuccess; }
  raft::linalg::detail::coalesced_normalize(data,
                                            static_cast<const float*>(data),
                                            n_cols,
                                            n_rows,
                                            0.0f,
                                            stream,
                                            raft::sq_op{},
                                            raft::add_op{},
                                            raft::sqrt_op{},
                                            0.0f);
  return cudaPeekAtLastError();
}

cudaError_t launch_fill_normal_f32_raw(cudaStream_t stream, float* dst, size_t n, uint64_t seed)
{
  if (n == 0) { return cudaSuccess; }
  raft::random::RngState rng(seed);
  raft::random::detail::normal(rng, dst, n, 0.0f, 1.0f, stream);
  return cudaPeekAtLastError();
}

}  // namespace cuvs::neighbors::ivf_pq::detail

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

// ---------------------------------------------------------------------------
// 5. Preprocessing RAFT entry points (rotation matrix + PCA)
// ---------------------------------------------------------------------------

namespace cuvs::preprocessing::quantize::rabitq::detail {

void launch_make_rotation_matrix_raw(raft::resources const& res,
                                     uint64_t seed,
                                     uint32_t dim,
                                     float* P_out)
{
  cuvs::preprocessing::detail::make_rotation_matrix(
    res, true, dim, dim, P_out, raft::random::RngState(seed));
}

}  // namespace cuvs::preprocessing::quantize::rabitq::detail

namespace cuvs::preprocessing::pca::detail {
namespace {

inline auto to_raft_params(const params& config) -> raft::linalg::paramsPCA
{
  raft::linalg::paramsPCA prms;
  prms.algorithm    = config.algorithm;
  prms.tol          = config.tol;
  prms.n_iterations = config.n_iterations;
  prms.copy         = config.copy;
  prms.whiten       = config.whiten;
  return prms;
}

}  // namespace

template <typename LayoutT>
void pca_fit_dispatch(raft::resources const& handle,
                      const params& config,
                      raft::device_matrix_view<float, int64_t, LayoutT> input,
                      raft::device_matrix_view<float, int64_t, LayoutT> components,
                      raft::device_vector_view<float, int64_t> explained_var,
                      raft::device_vector_view<float, int64_t> explained_var_ratio,
                      raft::device_vector_view<float, int64_t> singular_vals,
                      raft::device_vector_view<float, int64_t> mu,
                      raft::device_scalar_view<float, int64_t> noise_vars,
                      bool flip_signs_based_on_U)
{
  auto raft_prms = to_raft_params(config);
  raft::linalg::pca_fit(handle,
                        raft_prms,
                        input,
                        components,
                        explained_var,
                        explained_var_ratio,
                        singular_vals,
                        mu,
                        noise_vars,
                        flip_signs_based_on_U);
}

template <typename LayoutT>
void pca_fit_transform_dispatch(raft::resources const& handle,
                                const params& config,
                                raft::device_matrix_view<float, int64_t, LayoutT> input,
                                raft::device_matrix_view<float, int64_t, LayoutT> trans_input,
                                raft::device_matrix_view<float, int64_t, LayoutT> components,
                                raft::device_vector_view<float, int64_t> explained_var,
                                raft::device_vector_view<float, int64_t> explained_var_ratio,
                                raft::device_vector_view<float, int64_t> singular_vals,
                                raft::device_vector_view<float, int64_t> mu,
                                raft::device_scalar_view<float, int64_t> noise_vars,
                                bool flip_signs_based_on_U)
{
  auto raft_prms = to_raft_params(config);
  raft::linalg::pca_fit_transform(handle,
                                  raft_prms,
                                  input,
                                  trans_input,
                                  components,
                                  explained_var,
                                  explained_var_ratio,
                                  singular_vals,
                                  mu,
                                  noise_vars,
                                  flip_signs_based_on_U);
}

template <typename LayoutT>
void pca_transform_dispatch(raft::resources const& handle,
                            const params& config,
                            raft::device_matrix_view<float, int64_t, LayoutT> input,
                            raft::device_matrix_view<float, int64_t, LayoutT> components,
                            raft::device_vector_view<float, int64_t> singular_vals,
                            raft::device_vector_view<float, int64_t> mu,
                            raft::device_matrix_view<float, int64_t, LayoutT> trans_input)
{
  auto raft_prms = to_raft_params(config);
  raft::linalg::pca_transform(handle, raft_prms, input, components, singular_vals, mu, trans_input);
}

template <typename LayoutT>
void pca_inverse_transform_dispatch(raft::resources const& handle,
                                    const params& config,
                                    raft::device_matrix_view<float, int64_t, LayoutT> trans_input,
                                    raft::device_matrix_view<float, int64_t, LayoutT> components,
                                    raft::device_vector_view<float, int64_t> singular_vals,
                                    raft::device_vector_view<float, int64_t> mu,
                                    raft::device_matrix_view<float, int64_t, LayoutT> output)
{
  auto raft_prms = to_raft_params(config);
  raft::linalg::pca_inverse_transform(
    handle, raft_prms, trans_input, components, singular_vals, mu, output);
}

#define CUVS_INST_PCA_DISPATCH(LayoutT)                                                      \
  template void pca_fit_dispatch<LayoutT>(raft::resources const&,                            \
                                          const params&,                                     \
                                          raft::device_matrix_view<float, int64_t, LayoutT>, \
                                          raft::device_matrix_view<float, int64_t, LayoutT>, \
                                          raft::device_vector_view<float, int64_t>,          \
                                          raft::device_vector_view<float, int64_t>,          \
                                          raft::device_vector_view<float, int64_t>,          \
                                          raft::device_vector_view<float, int64_t>,          \
                                          raft::device_scalar_view<float, int64_t>,          \
                                          bool);                                             \
  template void pca_fit_transform_dispatch<LayoutT>(                                         \
    raft::resources const&,                                                                  \
    const params&,                                                                           \
    raft::device_matrix_view<float, int64_t, LayoutT>,                                       \
    raft::device_matrix_view<float, int64_t, LayoutT>,                                       \
    raft::device_matrix_view<float, int64_t, LayoutT>,                                       \
    raft::device_vector_view<float, int64_t>,                                                \
    raft::device_vector_view<float, int64_t>,                                                \
    raft::device_vector_view<float, int64_t>,                                                \
    raft::device_vector_view<float, int64_t>,                                                \
    raft::device_scalar_view<float, int64_t>,                                                \
    bool);                                                                                   \
  template void pca_transform_dispatch<LayoutT>(                                             \
    raft::resources const&,                                                                  \
    const params&,                                                                           \
    raft::device_matrix_view<float, int64_t, LayoutT>,                                       \
    raft::device_matrix_view<float, int64_t, LayoutT>,                                       \
    raft::device_vector_view<float, int64_t>,                                                \
    raft::device_vector_view<float, int64_t>,                                                \
    raft::device_matrix_view<float, int64_t, LayoutT>);                                      \
  template void pca_inverse_transform_dispatch<LayoutT>(                                     \
    raft::resources const&,                                                                  \
    const params&,                                                                           \
    raft::device_matrix_view<float, int64_t, LayoutT>,                                       \
    raft::device_matrix_view<float, int64_t, LayoutT>,                                       \
    raft::device_vector_view<float, int64_t>,                                                \
    raft::device_vector_view<float, int64_t>,                                                \
    raft::device_matrix_view<float, int64_t, LayoutT>);

CUVS_INST_PCA_DISPATCH(raft::col_major)
CUVS_INST_PCA_DISPATCH(raft::row_major)

#undef CUVS_INST_PCA_DISPATCH

}  // namespace cuvs::preprocessing::pca::detail
