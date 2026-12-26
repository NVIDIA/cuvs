/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "select_k_detail.hpp"

#include <cuvs/selection/select_k.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/nvtx.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/linalg/map.cuh>
#include <raft/matrix/detail/select_k-inl.cuh>
#include <raft/matrix/detail/select_radix.cuh>
#include <raft/matrix/detail/select_warpsort.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <cuda_fp16.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>

namespace cuvs::selection::detail {

template <typename = void>
RAFT_KERNEL xor_sign_bit_u32_kernel(const uint32_t* in, uint32_t* out, size_t n)
{
  size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    out[i] = in[i] ^ 0x80000000u;
  }
}

template <typename T, typename IdxT>
void xor_sign_bit_u32(raft::resources const& handle, const uint32_t* in, uint32_t* out, size_t n)
{
  if constexpr (std::is_same_v<T, float> && std::is_same_v<IdxT, uint32_t>) {
    if (n == 0) { return; }
    constexpr int kBlockSize = 256;
    auto grid =
      static_cast<uint32_t>(std::min<size_t>(raft::ceildiv<size_t>(n, kBlockSize), 65535u));
    auto stream = raft::resource::get_cuda_stream(handle);
    xor_sign_bit_u32_kernel<><<<grid, kBlockSize, 0, stream.get()>>>(in, out, n);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
}

template <typename T, typename IdxT>
void segmented_sort_by_key(raft::resources const& handle,
                           raft::device_vector_view<const IdxT, IdxT> offsets,
                           raft::device_vector_view<T, IdxT> keys,
                           raft::device_vector_view<IdxT, IdxT> values,
                           bool asc)
{
  raft::matrix::detail::segmented_sort_by_key<T, IdxT>(handle, offsets, keys, values, asc);
}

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
  auto batch_size = in_val.extent(0);
  auto len        = in_val.extent(1);
  auto k          = int(out_val.extent(1));
  RAFT_EXPECTS(batch_size == out_val.extent(0), "batch sizes must be equal");
  RAFT_EXPECTS(batch_size == out_idx.extent(0), "batch sizes must be equal");
  if (in_idx.has_value()) {
    RAFT_EXPECTS(batch_size == in_idx->extent(0), "batch sizes must be equal");
    RAFT_EXPECTS(len == in_idx->extent(1), "value and index input lengths must be equal");
  }
  RAFT_EXPECTS(int64_t(k) == out_idx.extent(1), "value and index output lengths must be equal");

  raft::common::nvtx::range<raft::common::nvtx::domain::raft> fun_scope(
    "matrix::select_k(batch_size = %zu, len = %zu, k = %d)",
    static_cast<size_t>(batch_size),
    static_cast<size_t>(len),
    k);

  if (algo == SelectAlgo::kAuto) {
    algo = raft::matrix::detail::choose_select_k_algorithm(batch_size, len, k);
  }

  namespace select_ns    = raft::matrix::detail::select;
  using row_layout       = select_ns::dense_layout<IdxT>;
  const IdxT* in_idx_ptr = in_idx.has_value() ? in_idx->data_handle() : nullptr;
  const IdxT* len_i_ptr  = len_i.has_value() ? len_i->data_handle() : nullptr;

  // Legacy variants (kRadix8bits, kWarpFiltered, kWarpDistributed, kWarpAuto) are routed to their
  // faster equivalents so their unused kernels are not instantiated per TU.
  switch (algo) {
    case SelectAlgo::kRadix8bits:
    case SelectAlgo::kRadix11bits:
    case SelectAlgo::kRadix11bitsExtraPass: {
      bool fused_last_filter = (algo != SelectAlgo::kRadix11bitsExtraPass);
      select_ns::radix::select_k<T, IdxT, 11, 512, row_layout>(handle,
                                                               in_val.data_handle(),
                                                               in_idx_ptr,
                                                               batch_size,
                                                               len,
                                                               k,
                                                               out_val.data_handle(),
                                                               out_idx.data_handle(),
                                                               select_min,
                                                               fused_last_filter,
                                                               len_i_ptr);
      if (sorted) {
        auto offsets =
          raft::make_device_mdarray<IdxT, IdxT>(handle,
                                                raft::resource::get_workspace_resource_ref(handle),
                                                raft::make_extents<IdxT>(batch_size + 1));
        raft::linalg::map_offset(handle, offsets.view(), raft::mul_const_op<IdxT>(k));

        auto keys = raft::make_device_vector_view<T, IdxT>(out_val.data_handle(),
                                                           static_cast<IdxT>(batch_size * k));
        auto vals = raft::make_device_vector_view<IdxT, IdxT>(out_idx.data_handle(),
                                                              static_cast<IdxT>(batch_size * k));

        raft::matrix::detail::segmented_sort_by_key<T, IdxT>(
          handle, raft::make_const_mdspan(offsets.view()), keys, vals, select_min);
      }
      return;
    }
    case SelectAlgo::kWarpAuto:
    case SelectAlgo::kWarpFiltered:
    case SelectAlgo::kWarpDistributed:
    case SelectAlgo::kWarpDistributedShm:
      return select_ns::warpsort::
        select_k_impl<T, IdxT, select_ns::warpsort::warp_sort_distributed_ext, row_layout>(
          handle,
          in_val.data_handle(),
          in_idx_ptr,
          batch_size,
          len,
          k,
          out_val.data_handle(),
          out_idx.data_handle(),
          select_min);
    case SelectAlgo::kWarpDistributedShmStable:
      if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
        return select_ns::warpsort::
          select_k_impl<T, IdxT, select_ns::warpsort::warp_sort_distributed_ext_stable, row_layout>(
            handle,
            in_val.data_handle(),
            in_idx_ptr,
            batch_size,
            len,
            k,
            out_val.data_handle(),
            out_idx.data_handle(),
            select_min);
      } else {
        RAFT_FAIL("kWarpDistributedShmStable supports float and half keys only");
      }
    case SelectAlgo::kWarpImmediate:
      return select_ns::warpsort::
        select_k_impl<T, IdxT, select_ns::warpsort::warp_sort_immediate, row_layout>(
          handle,
          in_val.data_handle(),
          in_idx_ptr,
          batch_size,
          len,
          k,
          out_val.data_handle(),
          out_idx.data_handle(),
          select_min);
    default: RAFT_FAIL("K-selection Algorithm not supported.");
  }
}
}  // namespace cuvs::selection::detail

#define instantiate_cuvs_selection_select_k(T, IdxT)                                      \
  template void cuvs::selection::detail::xor_sign_bit_u32<T, IdxT>(                       \
    raft::resources const&, const uint32_t*, uint32_t*, size_t);                          \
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
