/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "shared_primitives.hpp"

#ifndef __CUDA_ARCH__
#include <raft/core/copy.cuh>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/pinned_mdarray.hpp>
#endif
#include <raft/core/error.hpp>
#include <raft/core/operators.hpp>
#include <raft/linalg/norm.cuh>
#include <raft/linalg/reduce.cuh>
#include <raft/matrix/gather.cuh>
#include <raft/random/rng.cuh>
#include <raft/stats/histogram.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <omp.h>
#include <raft/util/integer_utils.hpp>

#include <omp.h>

#include <algorithm>
#include <cstring>
#include <utility>

namespace cuvs::core::detail {
namespace {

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

__global__ void cast_i64_to_i32_kernel(const int64_t* __restrict__ in,
                                       int* __restrict__ out,
                                       int64_t n)
{
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) { out[idx] = static_cast<int>(in[idx]); }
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

void gather_rows_host_bytes(raft::resources const& handle,
                            const void* input,
                            int64_t ld,
                            int64_t n_cols,
                            int elem_bytes,
                            const int64_t* indices,
                            int64_t n_samples,
                            void* output)
{
  if (n_samples == 0 || n_cols == 0) { return; }

  const bool dry_run        = raft::resource::get_dry_run_flag(handle);
  const size_t row_bytes    = static_cast<size_t>(n_cols) * static_cast<size_t>(elem_bytes);
  const size_t stride_bytes = static_cast<size_t>(ld) * static_cast<size_t>(elem_bytes);
  auto stream               = raft::resource::get_cuda_stream(handle);

  auto indices_host = raft::make_host_vector<int64_t, int64_t>(n_samples);
  if (!dry_run) { raft::copy(indices_host.data_handle(), indices, n_samples, stream); }

  constexpr size_t kBufferBytes = 32768 * 1024;
  const size_t max_batch_rows =
    std::min<size_t>(raft::round_up_safe<size_t>(std::max<size_t>(1, kBufferBytes / row_bytes), 32),
                     static_cast<size_t>(n_samples));
  const bool need_double_buf = max_batch_rows < static_cast<size_t>(n_samples);

  auto out_tmp1 = raft::make_pinned_vector<std::byte, int64_t>(handle, max_batch_rows * row_bytes);
  auto out_tmp2 = raft::make_pinned_vector<std::byte, int64_t>(
    handle, need_double_buf ? max_batch_rows * row_bytes : size_t{0});

  if (dry_run) { return; }

  raft::resource::sync_stream(handle);

  const auto* src_bytes = static_cast<const std::byte*>(input);
  auto* dst_bytes       = static_cast<std::byte*>(output);
  const int64_t* h_idx  = indices_host.data_handle();

  auto gather_chunk = [&](int64_t offset, int64_t batch_rows, std::byte* dst_buf) {
#pragma omp for
    for (int64_t i = 0; i < batch_rows; ++i) {
      std::memcpy(dst_buf + static_cast<size_t>(i) * row_bytes,
                  src_bytes + static_cast<size_t>(h_idx[offset + i]) * stride_bytes,
                  row_bytes);
    }
  };

#if defined(_OPENMP)
  int n_threads = std::min(omp_get_max_threads(), 32);
#else
  int n_threads = 1;
#endif

#pragma omp parallel if (n_threads > 1) num_threads(n_threads)
  {
    std::byte* cur_buf  = out_tmp1.data_handle();
    std::byte* next_buf = need_double_buf ? out_tmp2.data_handle() : out_tmp1.data_handle();
    int64_t first_rows  = std::min<int64_t>(static_cast<int64_t>(max_batch_rows), n_samples);
    gather_chunk(0, first_rows, cur_buf);

    for (int64_t device_offset = 0; device_offset < n_samples;
         device_offset += static_cast<int64_t>(max_batch_rows)) {
      int64_t batch_rows =
        std::min<int64_t>(static_cast<int64_t>(max_batch_rows), n_samples - device_offset);

#pragma omp master
      raft::copy(dst_bytes + static_cast<size_t>(device_offset) * row_bytes,
                 cur_buf,
                 static_cast<size_t>(batch_rows) * row_bytes,
                 stream);

      int64_t host_offset = device_offset + batch_rows;
      int64_t next_rows =
        std::min<int64_t>(static_cast<int64_t>(max_batch_rows), n_samples - host_offset);
      if (next_rows > 0) { gather_chunk(host_offset, next_rows, next_buf); }

#pragma omp master
      raft::resource::sync_stream(handle);
#pragma omp barrier
      std::swap(cur_buf, next_buf);
    }
  }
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
  row_l2_norm_single_op_impl(stream, input, out, n_rows, n_cols, take_sqrt, dry_run);
}

void row_l2_norm(cudaStream_t stream,
                 const double* input,
                 double* out,
                 int64_t n_rows,
                 int64_t n_cols,
                 bool take_sqrt,
                 bool dry_run)
{
  row_l2_norm_single_op_impl(stream, input, out, n_rows, n_cols, take_sqrt, dry_run);
}

void row_l2_norm(cudaStream_t stream,
                 const half* input,
                 float* out,
                 int64_t n_rows,
                 int64_t n_cols,
                 bool take_sqrt,
                 bool dry_run)
{
  row_l2_norm_single_op_impl(stream, input, out, n_rows, n_cols, take_sqrt, dry_run);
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
  auto idx_i64 = excess_subsample_i64(
    handle, random_state, static_cast<int64_t>(n_rows_input), static_cast<int64_t>(n_samples));
  auto out = raft::make_device_vector<int, int>(handle, n_samples);
  if (!raft::resource::get_dry_run_flag(handle) && n_samples > 0) {
    constexpr int tpb = 256;
    int blocks        = (n_samples + tpb - 1) / tpb;
    cast_i64_to_i32_kernel<<<blocks, tpb, 0, raft::resource::get_cuda_stream(handle).get()>>>(
      idx_i64.data_handle(), out.data_handle(), static_cast<int64_t>(n_samples));
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  return out;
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
  RAFT_EXPECTS(elem_bytes == 1 || elem_bytes == 2 || elem_bytes == 4 || elem_bytes == 8,
               "sample_rows_bytes_i64: unsupported elem_bytes=%d",
               elem_bytes);
  auto train_indices = excess_subsample_i64(handle, random_state, n_rows_input, n_samples);

  cudaPointerAttributes attr;
  RAFT_CUDA_TRY(cudaPointerGetAttributes(&attr, input));
  if (attr.hostPointer != nullptr) {
    gather_rows_host_bytes(handle,
                           attr.hostPointer,
                           ld,
                           n_cols,
                           elem_bytes,
                           train_indices.data_handle(),
                           n_samples,
                           output);
  } else if (attr.devicePointer != nullptr) {
    gather_rows_device_bytes(handle,
                             attr.devicePointer,
                             ld,
                             n_rows_input,
                             n_cols,
                             elem_bytes,
                             train_indices.data_handle(),
                             n_samples,
                             output);
  } else {
    gather_rows_host_bytes(
      handle, input, ld, n_cols, elem_bytes, train_indices.data_handle(), n_samples, output);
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
