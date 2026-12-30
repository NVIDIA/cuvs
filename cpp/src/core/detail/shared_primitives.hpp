/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/bitset.hpp>
#include <cuvs/core/export.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/core/resources.hpp>
#include <raft/random/rng_state.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace cuvs::core::detail {

// ---------------------------------------------------------------------------
// 1. Row-major L2 norm & row sum (int64_t extents)
// ---------------------------------------------------------------------------

template <typename T>
void column_mean(raft::resources const& handle,
                 raft::device_matrix_view<const T, int64_t> input,
                 T* out);

template <typename InT, typename OutT>
inline constexpr bool is_precompiled_row_l2_norm_v =
  (std::is_same_v<InT, float> && std::is_same_v<OutT, float>) ||
  (std::is_same_v<InT, double> && std::is_same_v<OutT, double>) ||
  (std::is_same_v<InT, half> && std::is_same_v<OutT, float>) ||
  (std::is_same_v<InT, int8_t> && std::is_same_v<OutT, float>) ||
  (std::is_same_v<InT, uint8_t> && std::is_same_v<OutT, float>);

template <typename InT, typename OutT>
inline constexpr bool is_precompiled_row_sum_v =
  (std::is_same_v<InT, float> && std::is_same_v<OutT, float>) ||
  (std::is_same_v<InT, double> && std::is_same_v<OutT, double>);

CUVS_EXPORT void row_l2_norm(cudaStream_t stream,
                             const float* input,
                             float* out,
                             int64_t n_rows,
                             int64_t n_cols,
                             bool take_sqrt = false,
                             bool dry_run   = false);

CUVS_EXPORT void row_l2_norm(cudaStream_t stream,
                             const double* input,
                             double* out,
                             int64_t n_rows,
                             int64_t n_cols,
                             bool take_sqrt = false,
                             bool dry_run   = false);

CUVS_EXPORT void row_l2_norm(cudaStream_t stream,
                             const half* input,
                             float* out,
                             int64_t n_rows,
                             int64_t n_cols,
                             bool take_sqrt = false,
                             bool dry_run   = false);

CUVS_EXPORT void row_l2_norm(cudaStream_t stream,
                             const int8_t* input,
                             float* out,
                             int64_t n_rows,
                             int64_t n_cols,
                             bool take_sqrt = false,
                             bool dry_run   = false);

CUVS_EXPORT void row_l2_norm(cudaStream_t stream,
                             const uint8_t* input,
                             float* out,
                             int64_t n_rows,
                             int64_t n_cols,
                             bool take_sqrt = false,
                             bool dry_run   = false);

template <typename InT, typename OutT>
inline void row_l2_norm(raft::resources const& handle,
                        const InT* input,
                        OutT* out,
                        int64_t n_rows,
                        int64_t n_cols,
                        bool take_sqrt = false)
{
  row_l2_norm(raft::resource::get_cuda_stream(handle).get(),
              input,
              out,
              n_rows,
              n_cols,
              take_sqrt,
              raft::resource::get_dry_run_flag(handle));
}

CUVS_EXPORT void row_sum(cudaStream_t stream,
                         const float* input,
                         float* out,
                         int64_t n_rows,
                         int64_t n_cols,
                         bool dry_run = false);

CUVS_EXPORT void row_sum(cudaStream_t stream,
                         const double* input,
                         double* out,
                         int64_t n_rows,
                         int64_t n_cols,
                         bool dry_run = false);

template <typename InT, typename OutT>
inline void row_sum(
  raft::resources const& handle, const InT* input, OutT* out, int64_t n_rows, int64_t n_cols)
{
  row_sum(raft::resource::get_cuda_stream(handle).get(),
          input,
          out,
          n_rows,
          n_cols,
          raft::resource::get_dry_run_flag(handle));
}

// ---------------------------------------------------------------------------
// 2. Bitset / bitmap population count (defined in src/core/bitset.cu)
// ---------------------------------------------------------------------------

CUVS_EXPORT int64_t bitset_count(raft::resources const& handle,
                                 cuvs::core::bitset_view<uint32_t, int64_t> view);

CUVS_EXPORT void bitset_extract_indices(raft::resources const& handle,
                                        cuvs::core::bitset_view<uint32_t, int64_t> view,
                                        int64_t n_elements,
                                        int64_t* out_indices);

// ---------------------------------------------------------------------------
// 3. RAFT auto histogram (uint32_t samples, int64_t extents)
// ---------------------------------------------------------------------------

CUVS_EXPORT void histogram_auto_u32(cudaStream_t stream,
                                    int32_t* bins,
                                    int64_t n_bins,
                                    const uint32_t* data,
                                    int64_t n_rows,
                                    int64_t n_cols = 1);

// ---------------------------------------------------------------------------
// 4. Excess subsampling, row gather, and sample_rows
// ---------------------------------------------------------------------------

CUVS_EXPORT raft::device_vector<int64_t, int64_t> excess_subsample_i64(
  raft::resources const& handle,
  raft::random::RngState random_state,
  int64_t n_rows_input,
  int64_t n_samples);

CUVS_EXPORT raft::device_vector<int, int> excess_subsample_i32(raft::resources const& handle,
                                                               raft::random::RngState random_state,
                                                               int n_rows_input,
                                                               int n_samples);

CUVS_EXPORT void gather_rows_device_bytes(raft::resources const& handle,
                                          const void* input,
                                          int64_t ld,
                                          int64_t n_rows_input,
                                          int64_t n_cols,
                                          int elem_bytes,
                                          const int64_t* indices,
                                          int64_t n_samples,
                                          void* output);

CUVS_EXPORT void sample_rows_bytes_i64(raft::resources const& handle,
                                       raft::random::RngState random_state,
                                       const void* input,
                                       int64_t ld,
                                       int64_t n_rows_input,
                                       int64_t n_cols,
                                       int elem_bytes,
                                       int64_t n_samples,
                                       void* output);

CUVS_EXPORT void sample_rows_bytes_i32(raft::resources const& handle,
                                       raft::random::RngState random_state,
                                       const void* input,
                                       int ld,
                                       int n_rows_input,
                                       int n_cols,
                                       int elem_bytes,
                                       int n_samples,
                                       void* output);

template <typename T>
inline constexpr bool is_precompiled_row_copy_type_v =
  std::is_trivially_copyable_v<T> &&
  (sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8);

template <typename T, typename LayoutT>
inline void gather_rows_device(
  raft::resources const& handle,
  raft::device_mdspan<const T, raft::matrix_extent<int64_t>, LayoutT> dataset,
  raft::device_vector_view<const int64_t, int64_t> indices,
  raft::device_matrix_view<T, int64_t> output)
{
  static_assert(is_precompiled_row_copy_type_v<T>,
                "Unsupported element size for gather_rows_device");
  static_assert(std::is_same_v<LayoutT, raft::row_major> ||
                std::is_same_v<LayoutT, raft::layout_stride>);
  gather_rows_device_bytes(handle,
                           dataset.data_handle(),
                           dataset.stride(0),
                           dataset.extent(0),
                           dataset.extent(1),
                           static_cast<int>(sizeof(T)),
                           indices.data_handle(),
                           indices.extent(0),
                           output.data_handle());
}

template <typename T, typename IdxT, typename AccessorT, typename LayoutT>
inline void sample_rows(
  raft::resources const& handle,
  raft::random::RngState random_state,
  raft::mdspan<const T, raft::matrix_extent<IdxT>, LayoutT, AccessorT> dataset,
  raft::device_matrix_view<T, IdxT> output)
{
  static_assert(is_precompiled_row_copy_type_v<T>, "Unsupported element size for sample_rows");
  static_assert(std::is_same_v<LayoutT, raft::row_major> ||
                std::is_same_v<LayoutT, raft::layout_stride>);
  RAFT_EXPECTS(dataset.extent(1) == output.extent(1),
               "dataset dims must match, but received %ld vs %ld",
               static_cast<long>(dataset.extent(1)),
               static_cast<long>(output.extent(1)));
  if constexpr (std::is_same_v<IdxT, int64_t>) {
    sample_rows_bytes_i64(handle,
                          random_state,
                          dataset.data_handle(),
                          dataset.stride(0),
                          dataset.extent(0),
                          dataset.extent(1),
                          static_cast<int>(sizeof(T)),
                          output.extent(0),
                          output.data_handle());
  } else if constexpr (std::is_same_v<IdxT, int>) {
    sample_rows_bytes_i32(handle,
                          random_state,
                          dataset.data_handle(),
                          dataset.stride(0),
                          dataset.extent(0),
                          dataset.extent(1),
                          static_cast<int>(sizeof(T)),
                          output.extent(0),
                          output.data_handle());
  } else {
    static_assert(std::is_same_v<IdxT, int64_t>, "Unsupported IdxT for sample_rows");
  }
}

template <typename T, typename IdxT, typename AccessorT, typename LayoutT>
inline raft::device_matrix<T, IdxT> sample_rows(
  raft::resources const& handle,
  raft::random::RngState random_state,
  raft::mdspan<const T, raft::matrix_extent<IdxT>, LayoutT, AccessorT> dataset,
  IdxT n_samples)
{
  auto output = raft::make_device_matrix<T, IdxT>(handle, n_samples, dataset.extent(1));
  sample_rows(handle, random_state, dataset, output.view());
  return output;
}

}  // namespace cuvs::core::detail
