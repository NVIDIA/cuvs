/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/selection/select_k.hpp>
#include <selection/select_k_detail.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/nvtx.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/linalg/map.cuh>
#include <raft/matrix/detail/select_k.cuh>

#include <limits>
#include <type_traits>

namespace cuvs::selection::detail {

template <typename T, typename IdxT>
void select_k(raft::resources const& handle,
              raft::device_matrix_view<const T, int64_t, raft::row_major> in_val,
              std::optional<raft::device_matrix_view<const IdxT, int64_t, raft::row_major>> in_idx,
              raft::device_matrix_view<T, int64_t, raft::row_major> out_val,
              raft::device_matrix_view<IdxT, int64_t, raft::row_major> out_idx,
              bool select_min,
              bool sorted,
              SelectAlgo algo,
              std::optional<raft::device_vector_view<const IdxT, int64_t>> len_i)
{
  RAFT_EXPECTS(out_val.extent(1) <= int64_t(std::numeric_limits<int>::max()),
               "output k must fit the int type.");
  auto batch_size = static_cast<size_t>(in_val.extent(0));
  auto len        = static_cast<size_t>(in_val.extent(1));
  auto k          = int(out_val.extent(1));
  RAFT_EXPECTS(in_val.extent(0) == out_val.extent(0), "batch sizes must be equal");
  RAFT_EXPECTS(in_val.extent(0) == out_idx.extent(0), "batch sizes must be equal");
  if (in_idx.has_value()) {
    RAFT_EXPECTS(in_val.extent(0) == in_idx->extent(0), "batch sizes must be equal");
    RAFT_EXPECTS(in_val.extent(1) == in_idx->extent(1),
                 "value and index input lengths must be equal");
  }
  RAFT_EXPECTS(int64_t(k) == out_idx.extent(1), "value and index output lengths must be equal");

  raft::common::nvtx::range<raft::common::nvtx::domain::raft> fun_scope(
    "matrix::select_k(batch_size = %zu, len = %zu, k = %d)", batch_size, len, k);

  if (algo == SelectAlgo::kAuto) {
    algo = raft::matrix::detail::choose_select_k_algorithm(batch_size, len, k);
  }

  const T* in_val_ptr    = in_val.data_handle();
  const IdxT* in_idx_ptr = in_idx.has_value() ? in_idx->data_handle() : nullptr;
  T* out_val_ptr         = out_val.data_handle();
  IdxT* out_idx_ptr      = out_idx.data_handle();
  const IdxT* len_i_ptr  = len_i.has_value() ? len_i->data_handle() : nullptr;

  switch (algo) {
    case SelectAlgo::kRadix8bits:
    case SelectAlgo::kRadix11bits:
    case SelectAlgo::kRadix11bitsExtraPass: {
      select_k_radix_dense<T, IdxT>(handle,
                                    in_val_ptr,
                                    in_idx_ptr,
                                    batch_size,
                                    len,
                                    k,
                                    out_val_ptr,
                                    out_idx_ptr,
                                    select_min,
                                    algo,
                                    len_i_ptr);
      if (sorted) {
        auto offsets =
          raft::make_device_mdarray<IdxT, IdxT>(handle,
                                                raft::resource::get_workspace_resource_ref(handle),
                                                raft::make_extents<IdxT>(batch_size + 1));
        raft::linalg::map_offset(handle, offsets.view(), raft::mul_const_op<IdxT>(k));

        auto keys = raft::make_device_vector_view<T, IdxT>(out_val_ptr, (IdxT)(batch_size * k));
        auto vals = raft::make_device_vector_view<IdxT, IdxT>(out_idx_ptr, (IdxT)(batch_size * k));

        raft::matrix::detail::segmented_sort_by_key<T, IdxT>(
          handle, raft::make_const_mdspan(offsets.view()), keys, vals, select_min);
      }
      return;
    }
    case SelectAlgo::kWarpDistributed:
    case SelectAlgo::kWarpDistributedShm:
      select_k_warpsort_dist_dense<T, IdxT>(handle,
                                            in_val_ptr,
                                            in_idx_ptr,
                                            batch_size,
                                            len,
                                            k,
                                            out_val_ptr,
                                            out_idx_ptr,
                                            select_min,
                                            algo);
      return;
    case SelectAlgo::kWarpDistributedShmStable:
      if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
        using row_layout = raft::matrix::detail::select::dense_layout<IdxT>;
        namespace ws     = raft::matrix::detail::select::warpsort;
        ws::select_k_impl<T, IdxT, ws::warp_sort_distributed_ext_stable, row_layout>(
          handle, in_val_ptr, in_idx_ptr, batch_size, len, k, out_val_ptr, out_idx_ptr, select_min);
      } else {
        RAFT_FAIL("kWarpDistributedShmStable supports float and half keys only");
      }
      return;
    case SelectAlgo::kWarpAuto:
    case SelectAlgo::kWarpImmediate:
      select_k_warpsort_imm_dense<T, IdxT>(handle,
                                           in_val_ptr,
                                           in_idx_ptr,
                                           batch_size,
                                           len,
                                           k,
                                           out_val_ptr,
                                           out_idx_ptr,
                                           select_min,
                                           algo);
      return;
    case SelectAlgo::kWarpFiltered:
      select_k_warpsort_filt_dense<T, IdxT>(
        handle, in_val_ptr, in_idx_ptr, batch_size, len, k, out_val_ptr, out_idx_ptr, select_min);
      return;
    default: RAFT_FAIL("K-selection Algorithm not supported.");
  }
}

template <typename T, typename IdxT>
void xor_sign_bit_u32(raft::resources const& handle, const uint32_t* in, uint32_t* out, size_t n)
{
  if constexpr (std::is_same_v<T, float> && std::is_same_v<IdxT, uint32_t>) {
    if (n == 0) { return; }
    auto in_view  = raft::make_device_vector_view<const uint32_t, int64_t>(in, n);
    auto out_view = raft::make_device_vector_view<uint32_t, int64_t>(out, n);
    raft::linalg::map(
      handle, out_view, [] __device__(uint32_t x) { return x ^ 0x80000000u; }, in_view);
  }
}

template <typename T, typename IdxT>
void fill_strided_offsets(raft::resources const& handle, IdxT* offsets, size_t n, IdxT stride)
{
  if constexpr (std::is_same_v<T, float> && std::is_same_v<IdxT, int64_t>) {
    auto view = raft::make_device_vector_view<IdxT, IdxT>(offsets, static_cast<IdxT>(n));
    raft::linalg::map_offset(handle, view, raft::mul_const_op<IdxT>(stride));
  }
}

template <typename T, typename IdxT>
void segmented_sort_by_key(raft::resources const& handle,
                           raft::device_vector_view<const IdxT, IdxT> offsets,
                           raft::device_vector_view<T, IdxT> keys,
                           raft::device_vector_view<IdxT, IdxT> values,
                           bool asc)
{
  if constexpr (std::is_same_v<T, float> && std::is_same_v<IdxT, int64_t>) {
    raft::matrix::detail::segmented_sort_by_key<T, IdxT>(handle, offsets, keys, values, asc);
  }
}

}  // namespace cuvs::selection::detail

#define instantiate_cuvs_selection_select_k(T, IdxT)                                      \
  template void cuvs::selection::detail::xor_sign_bit_u32<T, IdxT>(                       \
    raft::resources const&, const uint32_t*, uint32_t*, size_t);                          \
  template void cuvs::selection::detail::fill_strided_offsets<T, IdxT>(                   \
    raft::resources const&, IdxT*, size_t, IdxT);                                         \
  template void cuvs::selection::detail::segmented_sort_by_key<T, IdxT>(                  \
    raft::resources const&,                                                               \
    raft::device_vector_view<const IdxT, IdxT>,                                           \
    raft::device_vector_view<T, IdxT>,                                                    \
    raft::device_vector_view<IdxT, IdxT>,                                                 \
    bool);                                                                                \
  void cuvs::selection::select_k(                                                         \
    raft::resources const& handle,                                                        \
    raft::device_matrix_view<const T, int64_t, raft::row_major> in_val,                   \
    std::optional<raft::device_matrix_view<const IdxT, int64_t, raft::row_major>> in_idx, \
    raft::device_matrix_view<T, int64_t, raft::row_major> out_val,                        \
    raft::device_matrix_view<IdxT, int64_t, raft::row_major> out_idx,                     \
    bool select_min,                                                                      \
    bool sorted,                                                                          \
    SelectAlgo algo,                                                                      \
    std::optional<raft::device_vector_view<const IdxT, int64_t>> len_i)                   \
  {                                                                                       \
    detail::select_k<T, IdxT>(                                                            \
      handle, in_val, in_idx, out_val, out_idx, select_min, sorted, algo, len_i);         \
  }
