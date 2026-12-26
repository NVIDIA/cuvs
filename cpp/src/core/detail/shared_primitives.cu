/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "shared_primitives.hpp"

#include <raft/core/error.hpp>
#include <raft/core/operators.hpp>
#include <raft/linalg/norm.cuh>
#include <raft/linalg/reduce.cuh>
#include <raft/matrix/detail/sample_rows.cuh>
#include <raft/matrix/gather.cuh>
#include <raft/random/sample_without_replacement.cuh>
#include <raft/stats/histogram.cuh>

namespace cuvs::core::detail {
namespace {

template <typename InT, typename OutT>
void row_l2_norm_impl(cudaStream_t stream,
                      const InT* input,
                      OutT* out,
                      int64_t n_rows,
                      int64_t n_cols,
                      bool take_sqrt,
                      bool dry_run)
{
  if (dry_run) { return; }
  if (take_sqrt) {
    raft::linalg::rowNorm<raft::linalg::L2Norm, true>(
      out, input, n_cols, n_rows, stream, raft::sqrt_op{});
  } else {
    raft::linalg::rowNorm<raft::linalg::L2Norm, true>(
      out, input, n_cols, n_rows, stream, raft::identity_op{});
  }
}

struct optional_sqrt_op {
  bool take_sqrt;
  template <typename Type, typename... UnusedArgs>
  RAFT_INLINE_FUNCTION auto operator()(const Type& in, UnusedArgs...) const
  {
    return take_sqrt ? raft::sqrt(in) : in;
  }
};

template <typename InT, typename OutT>
void row_l2_norm_single_op_impl(cudaStream_t stream,
                                const InT* input,
                                OutT* out,
                                int64_t n_rows,
                                int64_t n_cols,
                                bool take_sqrt,
                                bool dry_run)
{
  if (dry_run) { return; }
  raft::linalg::rowNorm<raft::linalg::L2Norm, true>(
    out, input, n_cols, n_rows, stream, optional_sqrt_op{take_sqrt});
}

template <typename T>
void row_sum_impl(
  cudaStream_t stream, const T* input, T* out, int64_t n_rows, int64_t n_cols, bool dry_run)
{
  if (dry_run) { return; }
  raft::linalg::reduce<true, true>(
    out, input, n_cols, n_rows, T{0}, stream, false, raft::identity_op{}, raft::add_op{});
}

template <typename ElemT>
void gather_rows_device_typed(raft::resources const& handle,
                              const void* input,
                              int64_t ld,
                              int64_t n_rows_input,
                              int64_t n_cols,
                              const int64_t* indices,
                              int64_t n_samples,
                              void* output)
{
  auto dataset = raft::make_device_strided_matrix_view<const ElemT, int64_t>(
    static_cast<const ElemT*>(input), n_rows_input, n_cols, ld);
  auto idx_view = raft::make_device_vector_view<const int64_t, int64_t>(indices, n_samples);
  auto out_view =
    raft::make_device_matrix_view<ElemT, int64_t>(static_cast<ElemT*>(output), n_samples, n_cols);
  raft::matrix::gather(handle, dataset, idx_view, out_view);
}

template <typename ElemT, typename IdxT>
void sample_rows_typed(raft::resources const& handle,
                       raft::random::RngState random_state,
                       const void* input,
                       IdxT ld,
                       IdxT n_rows_input,
                       IdxT n_cols,
                       IdxT n_samples,
                       void* output)
{
  auto out_view =
    raft::make_device_matrix_view<ElemT, IdxT>(static_cast<ElemT*>(output), n_samples, n_cols);
  raft::matrix::detail::sample_rows<ElemT, IdxT>(
    handle, random_state, static_cast<const ElemT*>(input), ld, n_rows_input, out_view);
}

}  // namespace

void row_l2_norm(cudaStream_t stream,
                 const float* input,
                 float* out,
                 int64_t n_rows,
                 int64_t n_cols,
                 bool take_sqrt,
                 bool dry_run)
{
  row_l2_norm_impl(stream, input, out, n_rows, n_cols, take_sqrt, dry_run);
}

void row_l2_norm(cudaStream_t stream,
                 const double* input,
                 double* out,
                 int64_t n_rows,
                 int64_t n_cols,
                 bool take_sqrt,
                 bool dry_run)
{
  row_l2_norm_impl(stream, input, out, n_rows, n_cols, take_sqrt, dry_run);
}

void row_l2_norm(cudaStream_t stream,
                 const half* input,
                 float* out,
                 int64_t n_rows,
                 int64_t n_cols,
                 bool take_sqrt,
                 bool dry_run)
{
  row_l2_norm_impl(stream, input, out, n_rows, n_cols, take_sqrt, dry_run);
}

void row_l2_norm(cudaStream_t stream,
                 const int8_t* input,
                 float* out,
                 int64_t n_rows,
                 int64_t n_cols,
                 bool take_sqrt,
                 bool dry_run)
{
  row_l2_norm_single_op_impl(stream, input, out, n_rows, n_cols, take_sqrt, dry_run);
}

void row_l2_norm(cudaStream_t stream,
                 const uint8_t* input,
                 float* out,
                 int64_t n_rows,
                 int64_t n_cols,
                 bool take_sqrt,
                 bool dry_run)
{
  row_l2_norm_single_op_impl(stream, input, out, n_rows, n_cols, take_sqrt, dry_run);
}

void row_sum(
  cudaStream_t stream, const float* input, float* out, int64_t n_rows, int64_t n_cols, bool dry_run)
{
  row_sum_impl(stream, input, out, n_rows, n_cols, dry_run);
}

void row_sum(cudaStream_t stream,
             const double* input,
             double* out,
             int64_t n_rows,
             int64_t n_cols,
             bool dry_run)
{
  row_sum_impl(stream, input, out, n_rows, n_cols, dry_run);
}

void histogram_auto_u32(cudaStream_t stream,
                        int32_t* bins,
                        int64_t n_bins,
                        const uint32_t* data,
                        int64_t n_rows,
                        int64_t n_cols)
{
  raft::stats::histogram<uint32_t, int64_t>(
    raft::stats::HistTypeAuto, bins, n_bins, data, n_rows, n_cols, stream);
}

raft::device_vector<int64_t, int64_t> excess_subsample_i64(raft::resources const& handle,
                                                           raft::random::RngState random_state,
                                                           int64_t n_rows_input,
                                                           int64_t n_samples)
{
  return raft::random::excess_subsample<int64_t, int64_t>(
    handle, random_state, n_rows_input, n_samples);
}

raft::device_vector<int, int> excess_subsample_i32(raft::resources const& handle,
                                                   raft::random::RngState random_state,
                                                   int n_rows_input,
                                                   int n_samples)
{
  return raft::random::excess_subsample<int, int>(handle, random_state, n_rows_input, n_samples);
}

void gather_rows_device_bytes(raft::resources const& handle,
                              const void* input,
                              int64_t ld,
                              int64_t n_rows_input,
                              int64_t n_cols,
                              int elem_bytes,
                              const int64_t* indices,
                              int64_t n_samples,
                              void* output)
{
  switch (elem_bytes) {
    case 1:
      gather_rows_device_typed<uint8_t>(
        handle, input, ld, n_rows_input, n_cols, indices, n_samples, output);
      break;
    case 2:
      gather_rows_device_typed<uint16_t>(
        handle, input, ld, n_rows_input, n_cols, indices, n_samples, output);
      break;
    case 4:
      gather_rows_device_typed<uint32_t>(
        handle, input, ld, n_rows_input, n_cols, indices, n_samples, output);
      break;
    case 8:
      gather_rows_device_typed<uint64_t>(
        handle, input, ld, n_rows_input, n_cols, indices, n_samples, output);
      break;
    default: RAFT_FAIL("gather_rows_device_bytes: unsupported elem_bytes=%d", elem_bytes);
  }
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
  switch (elem_bytes) {
    case 1:
      sample_rows_typed<uint8_t, int64_t>(
        handle, random_state, input, ld, n_rows_input, n_cols, n_samples, output);
      break;
    case 2:
      sample_rows_typed<uint16_t, int64_t>(
        handle, random_state, input, ld, n_rows_input, n_cols, n_samples, output);
      break;
    case 4:
      sample_rows_typed<uint32_t, int64_t>(
        handle, random_state, input, ld, n_rows_input, n_cols, n_samples, output);
      break;
    case 8:
      sample_rows_typed<uint64_t, int64_t>(
        handle, random_state, input, ld, n_rows_input, n_cols, n_samples, output);
      break;
    default: RAFT_FAIL("sample_rows_bytes_i64: unsupported elem_bytes=%d", elem_bytes);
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
  switch (elem_bytes) {
    case 4:
      sample_rows_typed<uint32_t, int>(
        handle, random_state, input, ld, n_rows_input, n_cols, n_samples, output);
      break;
    case 8:
      sample_rows_typed<uint64_t, int>(
        handle, random_state, input, ld, n_rows_input, n_cols, n_samples, output);
      break;
    default: RAFT_FAIL("sample_rows_bytes_i32: unsupported elem_bytes=%d", elem_bytes);
  }
}

}  // namespace cuvs::core::detail
