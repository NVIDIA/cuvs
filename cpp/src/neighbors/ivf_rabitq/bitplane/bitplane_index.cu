/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "common.cuh"

#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/integer_utils.hpp>

#include <raft/core/memory_type.hpp>

namespace cuvs::neighbors::ivf_rabitq {

namespace {
/** The code dimensionality of `dim` (checked: at most kMaxDim, before anything is allocated). */
auto padded(uint32_t dim) -> uint32_t
{
  RAFT_EXPECTS(dim <= detail::bitplane::kMaxDim,
               "ivf_rabitq bit-plane index: at most %u dimensions are supported, got %u",
               detail::bitplane::kMaxDim,
               dim);
  return raft::round_up_safe<uint32_t>(dim, detail::bitplane::kChunkDim);
}

/**
 * The number of rows (checked: below 2^48, so that with at most kMaxDim dimensions of at most 8
 * bits every size product of the index, n_rows * padded_dim * bits included, stays below 2^63). The
 * supported number of rows is smaller; the build and the loader check it.
 */
auto checked_rows(int64_t n_rows) -> int64_t
{
  RAFT_EXPECTS(n_rows >= 0 && n_rows < (int64_t{1} << 48),
               "ivf_rabitq bit-plane index: invalid number of rows %ld",
               static_cast<long>(n_rows));
  return n_rows;
}
}  // namespace

namespace {
auto code_bytes(int64_t n_rows, uint32_t padded_dim, const std::vector<uint32_t>& level_bits)
  -> int64_t
{
  int64_t total = 0;
  for (auto b : level_bits) {
    total += n_rows * padded_dim * b / 8;
  }
  return total;
}
}  // namespace

template <typename T, typename IdxT>
bitplane_index<T, IdxT>::bitplane_index(raft::resources const& res)
  : centers_(raft::make_device_matrix<float, int64_t>(res, 0, 0)),
    center_norms_(raft::make_device_vector<float, int64_t>(res, 0)),
    rotated_centers_(raft::make_device_matrix<float, int64_t>(res, 0, 0)),
    list_offsets_(raft::make_device_vector<int64_t, int64_t>(res, 0)),
    list_sizes_(raft::make_device_vector<uint32_t, int64_t>(res, 0)),
    max_residual_norms_(raft::make_device_vector<float, int64_t>(res, 0)),
    indices_(raft::make_device_vector<IdxT, int64_t>(res, 0)),
    codes_(raft::make_device_vector<uint8_t, int64_t>(res, 0)),
    factors_(raft::make_device_vector<float, int64_t>(res, 0)),
    factors0_half_(raft::make_device_matrix<half, int64_t>(res, 0, 4)),
    factor0_scales_(raft::make_device_matrix<float, int64_t>(res, 0, 4)),
    rotation_matrix_(raft::make_device_matrix<float, int64_t>(res, 0, 0)),
    fht_rotator_(res)
{
}

template <typename T, typename IdxT>
bitplane_index<T, IdxT>::bitplane_index(raft::resources const& res,
                                        cuvs::distance::DistanceType metric,
                                        int64_t n_rows,
                                        uint32_t dim,
                                        uint32_t n_lists,
                                        const std::vector<uint32_t>& level_bits,
                                        rotation_kind rotation,
                                        factor_dtype level0_factors,
                                        uint32_t device_levels)
  : metric_(metric),
    n_rows_(checked_rows(n_rows)),
    dim_(dim),
    padded_dim_(padded(dim)),
    n_lists_(n_lists),
    level_bits_(level_bits),
    rotation_(rotation),
    f0_dtype_(level0_factors),
    device_levels_(device_levels == 0 ? static_cast<uint32_t>(level_bits.size()) : device_levels),
    centers_(raft::make_device_matrix<float, int64_t>(res, n_lists, dim)),
    center_norms_(raft::make_device_vector<float, int64_t>(res, n_lists)),
    rotated_centers_(raft::make_device_matrix<float, int64_t>(res, n_lists, padded(dim))),
    list_offsets_(raft::make_device_vector<int64_t, int64_t>(res, int64_t{n_lists} + 1)),
    list_sizes_(raft::make_device_vector<uint32_t, int64_t>(res, n_lists)),
    max_residual_norms_(raft::make_device_vector<float, int64_t>(res, n_lists)),
    indices_(raft::make_device_vector<IdxT, int64_t>(res, n_rows)),
    codes_(
      raft::make_device_vector<uint8_t, int64_t>(res, code_bytes(n_rows, padded(dim), level_bits))),
    factors_(
      raft::make_device_vector<float, int64_t>(res,
                                               (static_cast<int64_t>(level_bits.size()) -
                                                (level0_factors == factor_dtype::float16 ? 1 : 0)) *
                                                 n_rows * 4)),
    factors0_half_(raft::make_device_matrix<half, int64_t>(
      res, level0_factors == factor_dtype::float16 ? n_rows : 0, 4)),
    factor0_scales_(raft::make_device_matrix<float, int64_t>(
      res, level0_factors == factor_dtype::float16 ? n_lists : 0, 4)),
    rotation_matrix_(
      raft::make_device_matrix<float, int64_t>(res,
                                               rotation == rotation_kind::haar ? padded(dim) : 0,
                                               rotation == rotation_kind::haar ? padded(dim) : 0)),
    fht_rotator_(res)
{
  detail::bitplane::check_metric(metric);
  const auto layout = detail::bitplane::make_level_layout(level_bits);
  bits_per_dim_     = layout.total_bits;
  RAFT_EXPECTS(level_bits[0] == 1 || level_bits[0] == 2 || level_bits[0] == 4,
               "ivf_rabitq bit-plane index: level 0 must have 1, 2 or 4 bits");
  RAFT_EXPECTS(device_levels_ == n_levels(),
               "ivf_rabitq bit-plane index: levels in host memory are not supported yet "
               "(device_levels must keep every level in device memory)");
  int64_t offset = 0;
  for (auto b : level_bits) {
    level_code_offsets_.push_back(offset);
    offset += n_rows * padded_dim_ * b / 8;
  }
}

template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::centers() noexcept
  -> raft::device_matrix_view<float, int64_t, raft::row_major>
{
  return centers_.view();
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::centers() const noexcept
  -> raft::device_matrix_view<const float, int64_t, raft::row_major>
{
  return raft::make_const_mdspan(centers_.view());
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::center_norms() noexcept -> raft::device_vector_view<float, int64_t>
{
  return center_norms_.view();
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::center_norms() const noexcept
  -> raft::device_vector_view<const float, int64_t>
{
  return raft::make_const_mdspan(center_norms_.view());
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::rotated_centers() noexcept
  -> raft::device_matrix_view<float, int64_t, raft::row_major>
{
  return rotated_centers_.view();
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::rotated_centers() const noexcept
  -> raft::device_matrix_view<const float, int64_t, raft::row_major>
{
  return raft::make_const_mdspan(rotated_centers_.view());
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::list_offsets() noexcept -> raft::device_vector_view<int64_t, int64_t>
{
  return list_offsets_.view();
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::list_offsets() const noexcept
  -> raft::device_vector_view<const int64_t, int64_t>
{
  return raft::make_const_mdspan(list_offsets_.view());
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::list_sizes() noexcept -> raft::device_vector_view<uint32_t, int64_t>
{
  return list_sizes_.view();
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::list_sizes() const noexcept
  -> raft::device_vector_view<const uint32_t, int64_t>
{
  return raft::make_const_mdspan(list_sizes_.view());
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::max_residual_norms() noexcept
  -> raft::device_vector_view<float, int64_t>
{
  return max_residual_norms_.view();
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::max_residual_norms() const noexcept
  -> raft::device_vector_view<const float, int64_t>
{
  return raft::make_const_mdspan(max_residual_norms_.view());
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::indices() noexcept -> raft::device_vector_view<IdxT, int64_t>
{
  return indices_.view();
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::indices() const noexcept
  -> raft::device_vector_view<const IdxT, int64_t>
{
  return raft::make_const_mdspan(indices_.view());
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::rotation_matrix() noexcept
  -> raft::device_matrix_view<float, int64_t, raft::row_major>
{
  return rotation_matrix_.view();
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::rotation_matrix() const noexcept
  -> raft::device_matrix_view<const float, int64_t, raft::row_major>
{
  return raft::make_const_mdspan(rotation_matrix_.view());
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::fht_rotator() const noexcept
  -> const cuvs::preprocessing::quantize::rabitq::rotator<float>&
{
  return fht_rotator_;
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::fht_rotator() noexcept
  -> cuvs::preprocessing::quantize::rabitq::rotator<float>&
{
  return fht_rotator_;
}

template <typename T, typename IdxT>
void bitplane_index<T, IdxT>::update_rows(
  raft::resources const&, raft::device_matrix_view<const T, int64_t, raft::row_major> rows)
{
  RAFT_EXPECTS(rows.extent(0) == n_rows_ && rows.extent(1) == dim_,
               "ivf_rabitq bit-plane index: the rows must be [size(), dim()]");
  rows_ = rows;
}

template <typename T, typename IdxT>
void bitplane_index<T, IdxT>::update_rows(
  raft::resources const&, raft::host_matrix_view<const T, int64_t, raft::row_major> rows)
{
  RAFT_EXPECTS(rows.extent(0) == n_rows_ && rows.extent(1) == dim_,
               "ivf_rabitq bit-plane index: the rows must be [size(), dim()]");
  const auto info = raft::get_pointer_memory_info(rows.data_handle());
  RAFT_EXPECTS(info.type != raft::memory_type::host && info.device_pointer != nullptr,
               "ivf_rabitq bit-plane index: host rows must be accessible from the device (pinned, "
               "registered or managed memory)");
  rows_ = raft::make_device_matrix_view<const T, int64_t>(info.device_pointer, n_rows_, dim_);
}

template struct bitplane_index<float, int64_t>;
template struct bitplane_index<half, int64_t>;

}  // namespace cuvs::neighbors::ivf_rabitq
