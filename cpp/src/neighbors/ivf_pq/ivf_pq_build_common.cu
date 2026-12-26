/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../core/nvtx.hpp"
#include "../../preprocessing/detail/rotation_matrix.cuh"
#include "ivf_pq_build.cuh"
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/ivf_pq.hpp>
#include <raft/core/mdspan_types.hpp>
#include <raft/util/cudart_utils.hpp>

namespace cuvs::neighbors::ivf_pq {
namespace detail {

void row_normalize_l2(raft::resources const& handle, float* data, int64_t n_rows, int64_t n_cols)
{
  auto view = raft::make_device_matrix_view<float, int64_t>(data, n_rows, n_cols);
  raft::linalg::row_normalize<raft::linalg::L2Norm>(handle, raft::make_const_mdspan(view), view);
}

void finalize_flat_residuals(
  raft::resources const& handle,
  float* residuals,
  float* tmp,
  size_t n_rows,
  raft::device_matrix_view<const float, uint32_t, raft::row_major> rotation_matrix,
  raft::device_matrix_view<const float, uint32_t, raft::row_major> centers,
  std::variant<uint32_t, const uint32_t*> labels,
  cuvs::distance::DistanceType metric)
{
  auto stream   = raft::resource::get_cuda_stream(handle);
  auto dim      = rotation_matrix.extent(1);
  auto rot_dim  = rotation_matrix.extent(0);
  auto tmp_view = raft::make_device_vector_view<float, size_t>(tmp, n_rows * size_t(dim));

  if (metric == cuvs::distance::DistanceType::CosineExpanded) {
    auto tmp_matrix_view = raft::make_device_matrix_view<float, int64_t>(
      tmp, static_cast<int64_t>(n_rows), static_cast<int64_t>(dim));
    raft::linalg::row_normalize<raft::linalg::L2Norm>(
      handle, raft::make_const_mdspan(tmp_matrix_view), tmp_matrix_view);
  }

  raft::linalg::map_offset(
    handle,
    tmp_view,
    [centers, labels, dim] __device__(size_t i, float val) {
      auto row_ix = i / dim;
      auto el_ix  = i % dim;
      auto label  = std::holds_alternative<uint32_t>(labels)
                      ? std::get<uint32_t>(labels)
                      : std::get<const uint32_t*>(labels)[row_ix];
      return val - centers(label, el_ix);
    },
    raft::make_const_mdspan(tmp_view));

  float alpha = 1.0f;
  float beta  = 0.0f;
  raft::linalg::gemm(handle,
                     true,
                     false,
                     rot_dim,
                     n_rows,
                     dim,
                     &alpha,
                     rotation_matrix.data_handle(),
                     dim,
                     tmp,
                     dim,
                     &beta,
                     residuals,
                     rot_dim,
                     stream.get());
}

void pad_centers_with_norms(raft::resources const& res,
                            const float* centers,
                            uint32_t n_lists,
                            uint32_t dim,
                            uint32_t dim_ext,
                            float* padded_centers)
{
  auto stream = raft::resource::get_cuda_stream(res);

  // Make sure to have trailing zeroes between dim and dim_ext;
  // We rely on this to enable padded tensor gemm kernels during coarse search.
  cuvs::spatial::knn::detail::utils::memzero(padded_centers, n_lists * dim_ext, stream);
  // combine cluster_centers and their norms
  raft::copy_matrix(padded_centers, dim_ext, centers, dim, dim, n_lists, stream);

  rmm::device_uvector<float> center_norms(n_lists, stream);
  cuvs::core::detail::row_l2_norm(res,
                                  centers,
                                  center_norms.data(),
                                  static_cast<int64_t>(n_lists),
                                  static_cast<int64_t>(dim),
                                  false);
  raft::copy_matrix(
    padded_centers + dim, dim_ext, center_norms.data(), size_t(1), size_t(1), n_lists, stream);
}

auto sample_train_indices(raft::resources const& res,
                          raft::random::RngState random_state,
                          int64_t n_rows_input,
                          int64_t n_samples) -> raft::device_vector<int64_t, int64_t>
{
  return cuvs::core::detail::excess_subsample_i64(res, random_state, n_rows_input, n_samples);
}

template auto clone<int64_t>(const raft::resources& res, const index<int64_t>& source)
  -> index<int64_t>;

template void resize_lists_for_extend<int64_t>(raft::resources const& handle,
                                               index<int64_t>* index,
                                               const uint32_t* new_data_labels,
                                               int64_t n_rows,
                                               cuda::mr::device_resource_ref device_memory);

template void train_index_from_float_trainset<int64_t>(
  raft::resources const& handle,
  const index_params& params,
  owning_impl<int64_t>* impl,
  raft::device_matrix_view<float, int64_t> trainset,
  cuda::mr::device_resource_ref device_memory,
  cuda::mr::device_resource_ref big_memory_resource);

}  // namespace detail

namespace helpers {

void erase_list(raft::resources const& res, index<int64_t>* index, uint32_t label)
{
  detail::erase_list<int64_t>(res, index, label);
}

void reset_index(const raft::resources& res, index<int64_t>* index)
{
  auto stream = raft::resource::get_cuda_stream(res);

  cuvs::spatial::knn::detail::utils::memzero(
    index->accum_sorted_sizes().data_handle(), index->accum_sorted_sizes().size(), stream);
  cuvs::spatial::knn::detail::utils::memzero(
    index->list_sizes().data_handle(), index->list_sizes().size(), stream);
  cuvs::spatial::knn::detail::utils::memzero(
    index->data_ptrs().data_handle(), index->data_ptrs().size(), stream);
  cuvs::spatial::knn::detail::utils::memzero(
    index->inds_ptrs().data_handle(), index->inds_ptrs().size(), stream);
}

void extract_centers(raft::resources const& res,
                     const cuvs::neighbors::ivf_pq::index<int64_t>& index,
                     raft::device_matrix_view<float, int64_t, raft::row_major> cluster_centers)
{
  detail::extract_centers(res, index, cluster_centers);
}

void extract_centers(raft::resources const& res,
                     const cuvs::neighbors::ivf_pq::index<int64_t>& index,
                     raft::host_matrix_view<float, int64_t, raft::row_major> cluster_centers)
{
  detail::extract_centers(res, index, cluster_centers);
}

void recompute_internal_state(const raft::resources& res, index<int64_t>* index)
{
  ivf::detail::recompute_internal_state(res, *index);
}

void make_rotation_matrix(
  raft::resources const& res,
  raft::device_matrix_view<float, uint32_t, raft::row_major> rotation_matrix,
  bool force_random_rotation)
{
  RAFT_EXPECTS(rotation_matrix.extent(0) > 0 && rotation_matrix.extent(1) > 0,
               "rotation_matrix must have non-zero extents");

  uint32_t rot_dim = rotation_matrix.extent(0);
  uint32_t dim     = rotation_matrix.extent(1);

  cuvs::preprocessing::detail::make_rotation_matrix(res,
                                                    force_random_rotation,
                                                    rot_dim,
                                                    dim,
                                                    rotation_matrix.data_handle(),
                                                    raft::random::RngState(7ULL));
}

void pad_centers_with_norms(
  raft::resources const& res,
  raft::device_matrix_view<const float, uint32_t, raft::row_major> centers,
  raft::device_matrix_view<float, uint32_t, raft::row_major> padded_centers)
{
  RAFT_EXPECTS(padded_centers.extent(1) == raft::round_up_safe(centers.extent(1) + 1, 8u),
               "padded_centers must have extent(1) == round_up(centers.extent(1) + 1, 8u). Got "
               "padded_centers.extent(1) = %u, expected %u",
               padded_centers.extent(1),
               raft::round_up_safe(centers.extent(1) + 1, 8u));
  detail::pad_centers_with_norms(res,
                                 centers.data_handle(),
                                 centers.extent(0),
                                 centers.extent(1),
                                 padded_centers.extent(1),
                                 padded_centers.data_handle());
}

void pad_centers_with_norms(
  raft::resources const& res,
  raft::host_matrix_view<const float, uint32_t, raft::row_major> centers,
  raft::device_matrix_view<float, uint32_t, raft::row_major> padded_centers)
{
  RAFT_EXPECTS(padded_centers.extent(1) == raft::round_up_safe(centers.extent(1) + 1, 8u),
               "padded_centers must have extent(1) == round_up(centers.extent(1) + 1, 8u). Got "
               "padded_centers.extent(1) = %u, expected %u",
               padded_centers.extent(1),
               raft::round_up_safe(centers.extent(1) + 1, 8u));
  detail::pad_centers_with_norms(res,
                                 centers.data_handle(),
                                 centers.extent(0),
                                 centers.extent(1),
                                 padded_centers.extent(1),
                                 padded_centers.data_handle());
}

void rotate_padded_centers(
  raft::resources const& res,
  raft::device_matrix_view<const float, uint32_t, raft::row_major> padded_centers,
  raft::device_matrix_view<const float, uint32_t, raft::row_major> rotation_matrix,
  raft::device_matrix_view<float, uint32_t, raft::row_major> rotated_centers)
{
  uint32_t n_lists     = padded_centers.extent(0);
  uint32_t centers_dim = padded_centers.extent(1);
  uint32_t rot_dim     = rotation_matrix.extent(0);
  uint32_t dim         = rotation_matrix.extent(1);

  RAFT_EXPECTS(rotated_centers.extent(0) == n_lists,
               "centers_rot must have extent(0) == n_lists. Got centers_rot.extent(0) = %u, "
               "expected %u",
               rotated_centers.extent(0),
               n_lists);
  RAFT_EXPECTS(rotated_centers.extent(1) == rot_dim,
               "centers_rot must have extent(1) == rot_dim. Got centers_rot.extent(1) = %u, "
               "expected %u",
               rotated_centers.extent(1),
               rot_dim);
  RAFT_EXPECTS(centers_dim >= dim,
               "centers must have at least dim columns. Got centers.extent(1) = %u, "
               "expected >= %u",
               centers_dim,
               dim);

  auto stream = raft::resource::get_cuda_stream(res);

  float alpha = 1.0f;
  float beta  = 0.0f;

  raft::linalg::gemm(res,
                     true,   // transpose rotation_matrix
                     false,  // don't transpose centers
                     rot_dim,
                     n_lists,
                     dim,
                     &alpha,
                     rotation_matrix.data_handle(),
                     dim,  // lda (leading dim of rotation_matrix)
                     padded_centers.data_handle(),
                     centers_dim,  // ldb (leading dim of centers, accounting for potential padding)
                     &beta,
                     rotated_centers.data_handle(),
                     rot_dim,  // ldc (leading dim of output)
                     stream.get());
}

void resize_list(raft::resources const& res,
                 std::shared_ptr<list_data_base<int64_t, uint32_t>>& orig_list,
                 const list_spec_flat<uint32_t, int64_t>& spec,
                 uint32_t new_used_size,
                 uint32_t old_used_size)
{
  auto typed_list = std::static_pointer_cast<list_data_flat<int64_t>>(orig_list);
  cuvs::neighbors::ivf::resize_list(res, typed_list, spec, new_used_size, old_used_size);
  orig_list = typed_list;
}

void resize_list(raft::resources const& res,
                 std::shared_ptr<list_data_base<int64_t, uint32_t>>& orig_list,
                 const list_spec_interleaved<uint32_t, int64_t>& spec,
                 uint32_t new_used_size,
                 uint32_t old_used_size)
{
  auto typed_list = std::static_pointer_cast<list_data_interleaved<int64_t>>(orig_list);
  cuvs::neighbors::ivf::resize_list(res, typed_list, spec, new_used_size, old_used_size);
  orig_list = typed_list;
}

}  // namespace helpers

}  // namespace cuvs::neighbors::ivf_pq
