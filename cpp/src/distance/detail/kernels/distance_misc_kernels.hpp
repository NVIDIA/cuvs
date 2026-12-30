/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/distance/grammian.hpp>
#include <raft/core/resources.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace cuvs::distance::detail {

void widen_i32_to_i64(int64_t* out, const int* in, int n, cudaStream_t stream);

template <typename DataT, typename OutT>
void col_major_row_reduce(const DataT* x,
                          OutT* out,
                          int64_t m,
                          int64_t k,
                          bool squared,
                          bool take_sqrt,
                          cudaStream_t stream);

void row_major_half_row_sum(const __half* x, float* out, int64_t m, int64_t k, cudaStream_t stream);

template <typename DataT>
void elementwise_sqrt_inplace(DataT* x, int64_t n, cudaStream_t stream);

template <typename DataT>
void elementwise_sq_inplace(DataT* x, int64_t n, cudaStream_t stream);

template <typename DataT>
void elementwise_kl_log_inplace(DataT* y, int64_t n, cudaStream_t stream);

template <typename DataT>
void elementwise_kl_exp_inplace(DataT* y, int64_t n, cudaStream_t stream);

template <typename OutT>
void set_self_distances_zero(OutT* out,
                             int64_t diagonal_size,
                             int64_t leading_dimension,
                             cudaStream_t stream);

}  // namespace cuvs::distance::detail

namespace cuvs::distance::kernels::detail {

template <typename math_t>
void apply_polynomial_kernel(math_t* inout,
                             int ld,
                             int rows,
                             int cols,
                             int exponent,
                             math_t gain,
                             math_t offset,
                             bool is_row_major,
                             cudaStream_t stream);

template <typename math_t>
void apply_tanh_kernel(math_t* inout,
                       int ld,
                       int rows,
                       int cols,
                       math_t gain,
                       math_t offset,
                       bool is_row_major,
                       cudaStream_t stream);

template <typename math_t>
void apply_rbf_kernel_expanded(math_t* inout,
                               int ld,
                               int rows,
                               int cols,
                               const math_t* norm_x1,
                               const math_t* norm_x2,
                               math_t gain,
                               bool is_row_major,
                               cudaStream_t stream);

template <typename math_t>
void csr_row_l2_norm(raft::resources const& handle,
                     const int* indptr,
                     const math_t* values,
                     int nnz,
                     int n_rows,
                     math_t* out);

template <typename math_t>
void csr_dense_spmm(raft::resources const& handle,
                    csr_input_matrix_view_t<math_t> x1,
                    dense_input_matrix_view_t<math_t> x2,
                    dense_output_matrix_view_t<math_t> out);

}  // namespace cuvs::distance::kernels::detail
