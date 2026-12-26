/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../selection/select_k_detail.hpp"
#include "./detail/brute_force_sparse_select_k.cuh"

#include <raft/core/device_mdarray.hpp>
#include <raft/core/error.hpp>
#include <raft/core/nvtx.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/linalg/map.cuh>
#include <raft/matrix/detail/select_k-inl.cuh>
#include <raft/matrix/detail/select_k_layout.cuh>
#include <raft/matrix/select_k_types.hpp>

#include <limits>

namespace cuvs::neighbors::detail {

void brute_force_sparse_select_k(
  raft::resources const& handle,
  raft::device_csr_matrix_view<const float, int64_t, int64_t, int64_t> in_val,
  raft::device_matrix_view<float, int64_t, raft::row_major> out_val,
  raft::device_matrix_view<int64_t, int64_t, raft::row_major> out_idx,
  bool select_min,
  bool sorted)
{
  auto csr_view = in_val.structure_view();
  auto nnz      = csr_view.get_nnz();
  if (nnz == 0) { return; }

  auto batch_size = csr_view.get_n_rows();
  auto len        = csr_view.get_n_cols();
  auto k          = out_val.extent(1);

  raft::common::nvtx::range<raft::common::nvtx::domain::raft> fun_scope(
    "sparse::matrix::select_k(batch_size = %zu, len = %zu, k = %d)", batch_size, len, int(k));

  RAFT_EXPECTS(k <= int64_t(std::numeric_limits<int>::max()), "output k must fit the int type.");
  RAFT_EXPECTS(batch_size == out_val.extent(0), "batch sizes must be equal");
  RAFT_EXPECTS(batch_size == out_idx.extent(0), "batch sizes must be equal");
  RAFT_EXPECTS(k == out_idx.extent(1), "value and index output lengths must be equal");

  using raft::matrix::SelectAlgo;
  namespace select_detail = raft::matrix::detail::select;

  auto algo        = raft::matrix::detail::choose_select_k_algorithm(batch_size, len, int(k));
  auto indptr      = csr_view.get_indptr().data();
  auto in_indices  = csr_view.get_indices().data();
  using row_layout = select_detail::csr_layout<int64_t>;

  switch (algo) {
    case SelectAlgo::kRadix11bits:
    case SelectAlgo::kRadix11bitsExtraPass: {
      bool fused_last_filter = (algo == SelectAlgo::kRadix11bits);
      select_detail::radix::select_k<float, int64_t, 11, 512, row_layout>(
        handle,
        in_val.get_elements().data(),
        in_indices,
        batch_size,
        len,
        int(k),
        out_val.data_handle(),
        out_idx.data_handle(),
        select_min,
        fused_last_filter,
        indptr);

      if (sorted) {
        auto offsets = raft::make_device_mdarray<int64_t, int64_t>(
          handle,
          raft::resource::get_workspace_resource_ref(handle),
          raft::make_extents<int64_t>(batch_size + 1));
        raft::linalg::map_offset(handle, offsets.view(), raft::mul_const_op<int64_t>(k));

        auto keys =
          raft::make_device_vector_view<float, int64_t>(out_val.data_handle(), batch_size * k);
        auto vals =
          raft::make_device_vector_view<int64_t, int64_t>(out_idx.data_handle(), batch_size * k);

        cuvs::selection::detail::segmented_sort_by_key<float, int64_t>(
          handle, raft::make_const_mdspan(offsets.view()), keys, vals, select_min);
      }
      return;
    }
    case SelectAlgo::kWarpDistributedShm:
    case SelectAlgo::kWarpImmediate:
      cuvs::selection::detail::select_k_warpsort_csr<float, int64_t>(handle,
                                                                     in_val.get_elements().data(),
                                                                     in_indices,
                                                                     indptr,
                                                                     batch_size,
                                                                     len,
                                                                     int(k),
                                                                     out_val.data_handle(),
                                                                     out_idx.data_handle(),
                                                                     select_min,
                                                                     algo);
      return;
    default: RAFT_FAIL("K-selection Algorithm not supported.");
  }
}

}  // namespace cuvs::neighbors::detail
