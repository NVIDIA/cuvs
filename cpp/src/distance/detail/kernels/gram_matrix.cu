/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/distance/distance.hpp>
#include <cuvs/distance/grammian.hpp>
#include <raft/core/device_csr_matrix.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/gemm.cuh>
#include <raft/sparse/linalg/spmm.hpp>

namespace cuvs::distance::kernels {

/** Convenience function to evaluate the Gram matrix for two vector sets.
 *  Vector sets are provided in Matrix format
 *
 * @param [in] handle raft handle
 * @param [in] x1 dense device matrix view, size [n1*n_cols]
 * @param [in] x2 dense device matrix view, size [n2*n_cols]
 * @param [out] out dense device matrix view for the Gram matrix, size [n1*n2]
 * @param norm_x1 optional L2-norm of x1's rows for computation within RBF.
 * @param norm_x2 optional L2-norm of x2's rows for computation within RBF.
 */
template <typename math_t>
void GramMatrixBase<math_t>::operator()(raft::resources const& handle,
                                        dense_input_matrix_view_t<math_t> x1,
                                        dense_input_matrix_view_t<math_t> x2,
                                        dense_output_matrix_view_t<math_t> out,
                                        math_t* norm_x1,
                                        math_t* norm_x2)
{
  evaluate(handle, x1, x2, out, norm_x1, norm_x2);
}

/** Convenience function to evaluate the Gram matrix for two vector sets.
 *  Vector sets are provided in Matrix format
 *
 * @param [in] handle raft handle
 * @param [in] x1 csr device matrix view, size [n1*n_cols]
 * @param [in] x2 dense device matrix view, size [n2*n_cols]
 * @param [out] out dense device matrix view for the Gram matrix, size [n1*n2]
 * @param norm_x1 optional L2-norm of x1's rows for computation within RBF.
 * @param norm_x2 optional L2-norm of x2's rows for computation within RBF.
 */
template <typename math_t>
void GramMatrixBase<math_t>::operator()(raft::resources const& handle,
                                        csr_input_matrix_view_t<math_t> x1,
                                        dense_input_matrix_view_t<math_t> x2,
                                        dense_output_matrix_view_t<math_t> out,
                                        math_t* norm_x1,
                                        math_t* norm_x2)
{
  evaluate(handle, x1, x2, out, norm_x1, norm_x2);
}

/** Convenience function to evaluate the Gram matrix for two vector sets.
 *  Vector sets are provided in Matrix format
 *
 * @param [in] handle raft handle
 * @param [in] x1 csr device matrix view, size [n1*n_cols]
 * @param [in] x2 csr device matrix view, size [n2*n_cols]
 * @param [out] out dense device matrix view for the Gram matrix, size [n1*n2]
 * @param norm_x1 optional L2-norm of x1's rows for computation within RBF.
 * @param norm_x2 optional L2-norm of x2's rows for computation within RBF.
 */
template <typename math_t>
void GramMatrixBase<math_t>::operator()(raft::resources const& handle,
                                        csr_input_matrix_view_t<math_t> x1,
                                        csr_input_matrix_view_t<math_t> x2,
                                        dense_output_matrix_view_t<math_t> out,
                                        math_t* norm_x1,
                                        math_t* norm_x2)
{
  evaluate(handle, x1, x2, out, norm_x1, norm_x2);
}

// unfortunately, 'evaluate' cannot be templatized as it needs to be virtual

/** Evaluate the Gram matrix for two vector sets using simple dot product.
 *
 * @param [in] handle raft handle
 * @param [in] x1 dense device matrix view, size [n1*n_cols]
 * @param [in] x2 dense device matrix view, size [n2*n_cols]
 * @param [out] out dense device matrix view for the Gram matrix, size [n1*n2]
 * @param norm_x1 unused.
 * @param norm_x2 unused.
 */
template <typename math_t>
void GramMatrixBase<math_t>::evaluate(raft::resources const& handle,
                                      dense_input_matrix_view_t<math_t> x1,
                                      dense_input_matrix_view_t<math_t> x2,
                                      dense_output_matrix_view_t<math_t> out,
                                      math_t* norm_x1,
                                      math_t* norm_x2)
{
  linear(handle, x1, x2, out);
}
/** Evaluate the Gram matrix for two vector sets using simple dot product.
 *
 * @param [in] handle raft handle
 * @param [in] x1 csr device matrix view, size [n1*n_cols]
 * @param [in] x2 dense device matrix view, size [n2*n_cols]
 * @param [out] out dense device matrix view for the Gram matrix, size [n1*n2]
 * @param norm_x1 unused.
 * @param norm_x2 unused.
 */
template <typename math_t>
void GramMatrixBase<math_t>::evaluate(raft::resources const& handle,
                                      csr_input_matrix_view_t<math_t> x1,
                                      dense_input_matrix_view_t<math_t> x2,
                                      dense_output_matrix_view_t<math_t> out,
                                      math_t* norm_x1,
                                      math_t* norm_x2)
{
  linear(handle, x1, x2, out);
}
/** Evaluate the Gram matrix for two vector sets using simple dot product.
 *
 * @param [in] handle raft handle
 * @param [in] x1 csr device matrix view, size [n1*n_cols]
 * @param [in] x2 csr device matrix view, size [n2*n_cols]
 * @param [out] out dense device matrix view for the Gram matrix, size [n1*n2]
 * @param norm_x1 unused.
 * @param norm_x2 unused.
 */
template <typename math_t>
void GramMatrixBase<math_t>::evaluate(raft::resources const& handle,
                                      csr_input_matrix_view_t<math_t> x1,
                                      csr_input_matrix_view_t<math_t> x2,
                                      dense_output_matrix_view_t<math_t> out,
                                      math_t* norm_x1,
                                      math_t* norm_x2)
{
  linear(handle, x1, x2, out);
}

template <typename math_t>
bool GramMatrixBase<math_t>::get_is_row_major(dense_output_matrix_view_t<math_t> matrix)
{
  return (matrix.stride(1) == 1);
}
template <typename math_t>
bool GramMatrixBase<math_t>::get_is_row_major(dense_input_matrix_view_t<math_t> matrix)
{
  return (matrix.stride(1) == 1);
}

template <typename math_t>
bool GramMatrixBase<math_t>::get_is_col_major(dense_output_matrix_view_t<math_t> matrix)
{
  return (matrix.stride(0) == 1);
}

template <typename math_t>
bool GramMatrixBase<math_t>::get_is_col_major(dense_input_matrix_view_t<math_t> matrix)
{
  return (matrix.stride(0) == 1);
}

/** Calculates the Gram matrix using simple dot product between vector sets.
 *
 * out = x1 * x2
 *
 * Can be used as a building block for more complex kernel functions.
 *
 * @param [in] handle raft handle
 * @param [in] x1 dense device matrix view, size [n1*n_cols]
 * @param [in] x2 dense device matrix view, size [n2*n_cols]
 * @param [out] out dense device matrix view for the Gram matrix, size [n1*n2]
 */
template <typename math_t>
void GramMatrixBase<math_t>::linear(raft::resources const& handle,
                                    dense_input_matrix_view_t<math_t> x1,
                                    dense_input_matrix_view_t<math_t> x2,
                                    dense_output_matrix_view_t<math_t> out)
{
  // check is_row_major consistency
  bool is_row_major = get_is_row_major(x1) && get_is_row_major(x2) && get_is_row_major(out);
  bool is_col_major = get_is_col_major(x1) && get_is_col_major(x2) && get_is_col_major(out);
  ASSERT(is_row_major || is_col_major,
         "GramMatrix leading dimensions for x1, x2 and out do not match");

  // check dimensions
  int n1     = out.extent(0);
  int n2     = out.extent(1);
  int n_cols = x1.extent(1);
  ASSERT(x1.extent(0) == n1, "GramMatrix input matrix dimensions for x1 and out do not match");
  ASSERT(x2.extent(0) == n2, "GramMatrix input matrix dimensions for x2 and out do not match");
  ASSERT(x2.extent(1) == n_cols, "GramMatrix input matrix dimensions for x1 and x2 do not match");

  // extract major stride
  int ld1    = is_row_major ? x1.stride(0) : x1.stride(1);
  int ld2    = is_row_major ? x2.stride(0) : x2.stride(1);
  int ld_out = is_row_major ? out.stride(0) : out.stride(1);

  math_t alpha = 1.0;
  math_t beta  = 0.0;
  if (is_row_major) {
    // #TODO: Use mdspan-based API when stride-capable
    // https://github.com/NVIDIA/raft/issues/875
    raft::linalg::gemm(handle,
                       true,
                       false,
                       n2,
                       n1,
                       n_cols,
                       &alpha,
                       x2.data_handle(),
                       ld2,
                       x1.data_handle(),
                       ld1,
                       &beta,
                       out.data_handle(),
                       ld_out,
                       raft::resource::get_cuda_stream(handle).get());
  } else {
    // #TODO: Use mdspan-based API when stride-capable
    // https://github.com/NVIDIA/raft/issues/875
    raft::linalg::gemm(handle,
                       false,
                       true,
                       n1,
                       n2,
                       n_cols,
                       &alpha,
                       x1.data_handle(),
                       ld1,
                       x2.data_handle(),
                       ld2,
                       &beta,
                       out.data_handle(),
                       ld_out,
                       raft::resource::get_cuda_stream(handle).get());
  }
}

/** Calculates the Gram matrix using simple dot product between vector sets.
 *
 * out = x1 * x2
 *
 * Can be used as a building block for more complex kernel functions.
 *
 * @param [in] handle raft handle
 * @param [in] x1 csr device matrix view, size [n1*n_cols]
 * @param [in] x2 dense device matrix view, size [n2*n_cols]
 * @param [out] out dense device matrix view for the Gram matrix, size [n1*n2]
 */
template <typename math_t>
void GramMatrixBase<math_t>::linear(raft::resources const& handle,
                                    csr_input_matrix_view_t<math_t> x1,
                                    dense_input_matrix_view_t<math_t> x2,
                                    dense_output_matrix_view_t<math_t> out)
{
  // check is_row_major consistency
  bool is_row_major = get_is_row_major(x2) && get_is_row_major(out);
  bool is_col_major = get_is_col_major(x2) && get_is_col_major(out);
  ASSERT(is_row_major || is_col_major, "GramMatrix leading dimensions for x2 and out do not match");

  // check dimensions
  auto x1_structure = x1.structure_view();
  ASSERT(x1_structure.get_n_rows() == out.extent(0),
         "GramMatrix input matrix dimensions for x1 and out do not match");
  ASSERT(x2.extent(0) == out.extent(1),
         "GramMatrix input matrix dimensions for x2 and out do not match");
  ASSERT(x2.extent(1) == x1_structure.get_n_cols(),
         "GramMatrix input matrix dimensions for x1 and x2 do not match");

  math_t alpha = 1.0;
  math_t beta  = 0.0;

  raft::sparse::linalg::spmm(handle, false, true, &alpha, x1, x2, &beta, out);
}

/** Calculates the Gram matrix using simple dot product between vector sets.
 *
 * out = x1 * x2
 *
 * Can be used as a building block for more complex kernel functions.
 *
 * @param [in] handle raft handle
 * @param [in] x1 csr device matrix view, size [n1*n_cols]
 * @param [in] x2 csr device matrix view, size [n2*n_cols]
 * @param [out] out dense device matrix view for the Gram matrix, size [n1*n2]
 */
template <typename math_t>
void GramMatrixBase<math_t>::linear(raft::resources const& handle,
                                    csr_input_matrix_view_t<math_t> x1,
                                    csr_input_matrix_view_t<math_t> x2,
                                    dense_output_matrix_view_t<math_t> out)
{
  // check layout consistency (w.r.t. strides a matrix might be both row & col major)
  bool is_row_major_nopad = get_is_row_major(out) && out.stride(0) == out.extent(1);
  bool is_col_major_nopad = get_is_col_major(out) && out.stride(1) == out.extent(0);

  ASSERT(is_row_major_nopad || is_col_major_nopad,
         "Sparse linear Kernel distance does not support ld_out parameter");

  // switch a,b based on is_row_major
  if (is_col_major_nopad) {
    auto out_row_major = raft::make_device_matrix_view<math_t, int, raft::row_major>(
      out.data_handle(), out.extent(1), out.extent(0));

    cuvs::distance::pairwise_distance(
      handle, x2, x1, out_row_major, cuvs::distance::DistanceType::InnerProduct, 0.0);
  } else {
    auto out_row_major = raft::make_device_matrix_view<math_t, int, raft::row_major>(
      out.data_handle(), out.extent(0), out.extent(1));
    cuvs::distance::pairwise_distance(
      handle, x1, x2, out_row_major, cuvs::distance::DistanceType::InnerProduct, 0.0);
  }
}

template class GramMatrixBase<float>;
template class GramMatrixBase<double>;

};  // namespace cuvs::distance::kernels
