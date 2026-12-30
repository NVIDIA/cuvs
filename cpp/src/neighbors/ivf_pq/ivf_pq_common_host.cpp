/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../core/nvtx.hpp"
#include "ivf_pq_build.cuh"
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/ivf_pq.hpp>
#include <raft/core/mdspan_types.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/cusolver_dn_handle.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/linalg/detail/cusolver_wrappers.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <variant>

namespace cuvs::neighbors::ivf_pq {
namespace detail {

// Internal zero-RAFT kernel and CUB launchers (ivf_pq_common_kernels.cu, ivf_pq_build_cub.cu).
cudaError_t launch_row_normalize_l2_raw(cudaStream_t stream,
                                        float* data,
                                        int64_t n_rows,
                                        int64_t n_cols);
template <typename T>
cudaError_t launch_convert_to_float_raw(
  cudaStream_t stream, const T* in, float* out, size_t n, bool use_mapping);
template <typename T>
cudaError_t launch_convert_from_float_raw(cudaStream_t stream, const float* in, T* out, size_t n);
cudaError_t launch_subtract_centers_raw(cudaStream_t stream,
                                        float* tmp,
                                        const float* centers,
                                        uint32_t dim,
                                        uint32_t centers_ld,
                                        size_t n_rows,
                                        bool has_const_label,
                                        uint32_t const_label,
                                        const uint32_t* labels_ptr);
template <typename T>
cudaError_t launch_convert_and_subtract_centers_raw(cudaStream_t stream,
                                                    const T* in,
                                                    float* out,
                                                    const float* centers,
                                                    uint32_t dim,
                                                    uint32_t centers_ld,
                                                    size_t n_rows,
                                                    bool has_const_label,
                                                    uint32_t const_label,
                                                    const uint32_t* labels_ptr);
cudaError_t launch_extract_subspace_residuals_raw(cudaStream_t stream,
                                                  const float* rot_src,
                                                  const float* centers_rot,
                                                  const uint32_t* labels,
                                                  float* sub_trainsets,
                                                  uint32_t n_subspaces,
                                                  uint32_t pq_n_rows,
                                                  uint32_t pq_len,
                                                  uint32_t src_stride,
                                                  uint32_t src_col_offset,
                                                  uint32_t rot_dim,
                                                  uint32_t j0);
cudaError_t launch_batched_pq_kmeans_raw(cudaStream_t stream,
                                         const float* X,
                                         uint32_t* labels,
                                         float* pq_centers_out,
                                         uint32_t n_problems,
                                         uint32_t uniform_n_rows,
                                         const size_t* row_offsets,
                                         const uint32_t* row_counts,
                                         const uint32_t* codebook_ids,
                                         uint32_t pq_book_size,
                                         uint32_t pq_len,
                                         uint32_t kmeans_n_iters);
cudaError_t launch_gather_cluster_residuals_i64_raw(cudaStream_t stream,
                                                    const float* trainset,
                                                    const float* centers,
                                                    const int64_t* indices,
                                                    const int64_t* src_offsets,
                                                    const uint32_t* dst_offsets,
                                                    const uint32_t* vec_counts,
                                                    const uint32_t* cluster_ids,
                                                    float* out,
                                                    uint32_t batch_count,
                                                    uint32_t dim,
                                                    uint32_t dim_ext);
cudaError_t launch_gather_and_subtract_center_f32_raw(cudaStream_t stream,
                                                      float* out,
                                                      const float* dataset,
                                                      const int64_t* row_ids,
                                                      const float* center,
                                                      int64_t n_rows,
                                                      uint32_t dim);
cudaError_t launch_transpose_pq_centers_raw(
  cudaStream_t stream, float* dst, const float* src, uint32_t d0, uint32_t d1, uint32_t d2);
cudaError_t launch_copy_selected_f32_raw(cudaStream_t stream,
                                         size_t n_rows,
                                         size_t n_cols,
                                         const float* src,
                                         const uint32_t* row_ids,
                                         size_t ld_src,
                                         float* dst,
                                         size_t ld_dst);
cudaError_t launch_add_u32_inplace_raw(cudaStream_t stream,
                                       uint32_t* dst,
                                       const uint32_t* addend,
                                       uint32_t n);
cudaError_t launch_fill_sequence_i64_raw(cudaStream_t stream, int64_t* out, int64_t n);
cudaError_t launch_fill_normal_f32_raw(cudaStream_t stream, float* dst, size_t n, uint64_t seed);
cudaError_t launch_fill_identity_f32_raw(cudaStream_t stream,
                                         float* dst,
                                         uint32_t n_rows,
                                         uint32_t n_cols);

cudaError_t cub_inclusive_sum_u32_to_i64_raw(void* temp_storage,
                                             size_t& temp_storage_bytes,
                                             const uint32_t* d_in,
                                             int64_t* d_out,
                                             int num_items,
                                             cudaStream_t stream);
cudaError_t cub_reduce_max_u32_raw(void* temp_storage,
                                   size_t& temp_storage_bytes,
                                   const uint32_t* d_in,
                                   uint32_t* d_out,
                                   int num_items,
                                   cudaStream_t stream);
cudaError_t cub_radix_sort_pairs_u32_i64_raw(void* temp_storage,
                                             size_t& temp_storage_bytes,
                                             const uint32_t* d_keys_in,
                                             uint32_t* d_keys_out,
                                             const int64_t* d_values_in,
                                             int64_t* d_values_out,
                                             int num_items,
                                             cudaStream_t stream);

CUVS_EXPORT void row_normalize_l2(raft::resources const& handle,
                                  float* data,
                                  int64_t n_rows,
                                  int64_t n_cols)
{
  RAFT_CUDA_TRY(launch_row_normalize_l2_raw(
    raft::resource::get_cuda_stream(handle).get(), data, n_rows, n_cols));
}

template <typename T>
CUVS_EXPORT void launch_convert_to_float(
  cuda::stream_ref stream, const T* in, float* out, size_t n, bool use_mapping)
{
  RAFT_CUDA_TRY(launch_convert_to_float_raw<T>(stream.get(), in, out, n, use_mapping));
}

template <typename T>
CUVS_EXPORT void launch_convert_from_float(cuda::stream_ref stream,
                                           const float* in,
                                           T* out,
                                           size_t n)
{
  RAFT_CUDA_TRY(launch_convert_from_float_raw<T>(stream.get(), in, out, n));
}

CUVS_EXPORT void launch_subtract_centers(cuda::stream_ref stream,
                                         float* tmp,
                                         const float* centers,
                                         uint32_t dim,
                                         uint32_t centers_ld,
                                         size_t n_rows,
                                         std::variant<uint32_t, const uint32_t*> labels)
{
  const bool has_const_label = std::holds_alternative<uint32_t>(labels);
  const uint32_t const_label = has_const_label ? std::get<uint32_t>(labels) : 0u;
  const uint32_t* labels_ptr = has_const_label ? nullptr : std::get<const uint32_t*>(labels);
  RAFT_CUDA_TRY(launch_subtract_centers_raw(
    stream.get(), tmp, centers, dim, centers_ld, n_rows, has_const_label, const_label, labels_ptr));
}

template <typename T>
CUVS_EXPORT void launch_convert_and_subtract_centers(cuda::stream_ref stream,
                                                     const T* in,
                                                     float* out,
                                                     const float* centers,
                                                     uint32_t dim,
                                                     uint32_t centers_ld,
                                                     size_t n_rows,
                                                     std::variant<uint32_t, const uint32_t*> labels)
{
  const bool has_const_label = std::holds_alternative<uint32_t>(labels);
  const uint32_t const_label = has_const_label ? std::get<uint32_t>(labels) : 0u;
  const uint32_t* labels_ptr = has_const_label ? nullptr : std::get<const uint32_t*>(labels);
  RAFT_CUDA_TRY(launch_convert_and_subtract_centers_raw<T>(stream.get(),
                                                           in,
                                                           out,
                                                           centers,
                                                           dim,
                                                           centers_ld,
                                                           n_rows,
                                                           has_const_label,
                                                           const_label,
                                                           labels_ptr));
}

CUVS_EXPORT void launch_extract_subspace_residuals(raft::resources const& handle,
                                                   const float* rot_src,
                                                   const float* centers_rot,
                                                   const uint32_t* labels,
                                                   float* sub_trainsets,
                                                   uint32_t n_subspaces,
                                                   uint32_t pq_n_rows,
                                                   uint32_t pq_len,
                                                   uint32_t src_stride,
                                                   uint32_t src_col_offset,
                                                   uint32_t rot_dim,
                                                   uint32_t j0)
{
  RAFT_CUDA_TRY(launch_extract_subspace_residuals_raw(raft::resource::get_cuda_stream(handle).get(),
                                                      rot_src,
                                                      centers_rot,
                                                      labels,
                                                      sub_trainsets,
                                                      n_subspaces,
                                                      pq_n_rows,
                                                      pq_len,
                                                      src_stride,
                                                      src_col_offset,
                                                      rot_dim,
                                                      j0));
}

CUVS_EXPORT void launch_batched_pq_kmeans(raft::resources const& handle,
                                          const float* X,
                                          uint32_t* labels,
                                          float* pq_centers_out,
                                          uint32_t n_problems,
                                          uint32_t uniform_n_rows,
                                          const size_t* row_offsets,
                                          const uint32_t* row_counts,
                                          const uint32_t* codebook_ids,
                                          uint32_t pq_book_size,
                                          uint32_t pq_len,
                                          uint32_t kmeans_n_iters)
{
  RAFT_CUDA_TRY(launch_batched_pq_kmeans_raw(raft::resource::get_cuda_stream(handle).get(),
                                             X,
                                             labels,
                                             pq_centers_out,
                                             n_problems,
                                             uniform_n_rows,
                                             row_offsets,
                                             row_counts,
                                             codebook_ids,
                                             pq_book_size,
                                             pq_len,
                                             kmeans_n_iters));
}

CUVS_EXPORT void launch_gather_cluster_residuals_i64(cuda::stream_ref stream,
                                                     const float* trainset,
                                                     const float* centers,
                                                     const int64_t* indices,
                                                     const int64_t* src_offsets,
                                                     const uint32_t* dst_offsets,
                                                     const uint32_t* vec_counts,
                                                     const uint32_t* cluster_ids,
                                                     float* out,
                                                     uint32_t batch_count,
                                                     uint32_t dim,
                                                     uint32_t dim_ext)
{
  RAFT_CUDA_TRY(launch_gather_cluster_residuals_i64_raw(stream.get(),
                                                        trainset,
                                                        centers,
                                                        indices,
                                                        src_offsets,
                                                        dst_offsets,
                                                        vec_counts,
                                                        cluster_ids,
                                                        out,
                                                        batch_count,
                                                        dim,
                                                        dim_ext));
}

CUVS_EXPORT void launch_gather_and_subtract_center_f32(cuda::stream_ref stream,
                                                       float* out,
                                                       const float* dataset,
                                                       const int64_t* row_ids,
                                                       const float* center,
                                                       int64_t n_rows,
                                                       uint32_t dim)
{
  RAFT_CUDA_TRY(launch_gather_and_subtract_center_f32_raw(
    stream.get(), out, dataset, row_ids, center, n_rows, dim));
}

CUVS_EXPORT void launch_transpose_pq_centers(
  cuda::stream_ref stream, float* dst, const float* src, uint32_t d0, uint32_t d1, uint32_t d2)
{
  RAFT_CUDA_TRY(launch_transpose_pq_centers_raw(stream.get(), dst, src, d0, d1, d2));
}

CUVS_EXPORT void launch_copy_selected_f32(cuda::stream_ref stream,
                                          size_t n_rows,
                                          size_t n_cols,
                                          const float* src,
                                          const uint32_t* row_ids,
                                          size_t ld_src,
                                          float* dst,
                                          size_t ld_dst)
{
  RAFT_CUDA_TRY(
    launch_copy_selected_f32_raw(stream.get(), n_rows, n_cols, src, row_ids, ld_src, dst, ld_dst));
}

CUVS_EXPORT void launch_add_u32_inplace(cuda::stream_ref stream,
                                        uint32_t* dst,
                                        const uint32_t* addend,
                                        uint32_t n)
{
  RAFT_CUDA_TRY(launch_add_u32_inplace_raw(stream.get(), dst, addend, n));
}

CUVS_EXPORT auto calculate_offsets_and_indices_i64(int64_t n_rows,
                                                   uint32_t n_lists,
                                                   const uint32_t* labels,
                                                   const uint32_t* cluster_sizes,
                                                   int64_t* cluster_offsets,
                                                   int64_t* data_indices,
                                                   cuda::stream_ref stream) -> uint32_t
{
  cudaStream_t cs = stream.get();
  int64_t cumsum  = 0;
  raft::update_device(cluster_offsets, &cumsum, 1, stream);

  size_t scan_bytes = 0;
  RAFT_CUDA_TRY(cub_inclusive_sum_u32_to_i64_raw(
    nullptr, scan_bytes, cluster_sizes, cluster_offsets + 1, static_cast<int>(n_lists), cs));

  rmm::device_scalar<uint32_t> d_max_size(stream);
  size_t max_bytes = 0;
  RAFT_CUDA_TRY(cub_reduce_max_u32_raw(
    nullptr, max_bytes, cluster_sizes, d_max_size.data(), static_cast<int>(n_lists), cs));

  RAFT_EXPECTS(n_rows <= std::numeric_limits<int>::max(),
               "n_rows (%ld) exceeds INT_MAX",
               static_cast<long>(n_rows));
  rmm::device_uvector<int64_t> seq_indices(n_rows, stream);
  rmm::device_uvector<uint32_t> sorted_labels(n_rows, stream);
  RAFT_CUDA_TRY(launch_fill_sequence_i64_raw(cs, seq_indices.data(), n_rows));

  size_t sort_bytes = 0;
  RAFT_CUDA_TRY(cub_radix_sort_pairs_u32_i64_raw(nullptr,
                                                 sort_bytes,
                                                 labels,
                                                 sorted_labels.data(),
                                                 seq_indices.data(),
                                                 data_indices,
                                                 static_cast<int>(n_rows),
                                                 cs));

  rmm::device_buffer workspace(std::max({scan_bytes, max_bytes, sort_bytes}), stream);
  RAFT_CUDA_TRY(cub_inclusive_sum_u32_to_i64_raw(workspace.data(),
                                                 scan_bytes,
                                                 cluster_sizes,
                                                 cluster_offsets + 1,
                                                 static_cast<int>(n_lists),
                                                 cs));
  RAFT_CUDA_TRY(cub_reduce_max_u32_raw(
    workspace.data(), max_bytes, cluster_sizes, d_max_size.data(), static_cast<int>(n_lists), cs));
  RAFT_CUDA_TRY(cub_radix_sort_pairs_u32_i64_raw(workspace.data(),
                                                 sort_bytes,
                                                 labels,
                                                 sorted_labels.data(),
                                                 seq_indices.data(),
                                                 data_indices,
                                                 static_cast<int>(n_rows),
                                                 cs));

  return d_max_size.value(stream);
}

template CUVS_EXPORT void launch_convert_to_float<float>(
  cuda::stream_ref, const float*, float*, size_t, bool);
template CUVS_EXPORT void launch_convert_to_float<half>(
  cuda::stream_ref, const half*, float*, size_t, bool);
template CUVS_EXPORT void launch_convert_to_float<int8_t>(
  cuda::stream_ref, const int8_t*, float*, size_t, bool);
template CUVS_EXPORT void launch_convert_to_float<uint8_t>(
  cuda::stream_ref, const uint8_t*, float*, size_t, bool);

template CUVS_EXPORT void launch_convert_and_subtract_centers<float>(
  cuda::stream_ref,
  const float*,
  float*,
  const float*,
  uint32_t,
  uint32_t,
  size_t,
  std::variant<uint32_t, const uint32_t*>);
template CUVS_EXPORT void launch_convert_and_subtract_centers<half>(
  cuda::stream_ref,
  const half*,
  float*,
  const float*,
  uint32_t,
  uint32_t,
  size_t,
  std::variant<uint32_t, const uint32_t*>);
template CUVS_EXPORT void launch_convert_and_subtract_centers<int8_t>(
  cuda::stream_ref,
  const int8_t*,
  float*,
  const float*,
  uint32_t,
  uint32_t,
  size_t,
  std::variant<uint32_t, const uint32_t*>);
template CUVS_EXPORT void launch_convert_and_subtract_centers<uint8_t>(
  cuda::stream_ref,
  const uint8_t*,
  float*,
  const float*,
  uint32_t,
  uint32_t,
  size_t,
  std::variant<uint32_t, const uint32_t*>);

template CUVS_EXPORT void launch_convert_from_float<half>(cuda::stream_ref,
                                                          const float*,
                                                          half*,
                                                          size_t);
template CUVS_EXPORT void launch_convert_from_float<int8_t>(cuda::stream_ref,
                                                            const float*,
                                                            int8_t*,
                                                            size_t);
template CUVS_EXPORT void launch_convert_from_float<uint8_t>(cuda::stream_ref,
                                                             const float*,
                                                             uint8_t*,
                                                             size_t);

}  // namespace detail

namespace helpers {

CUVS_EXPORT void make_rotation_matrix(
  raft::resources const& res,
  raft::device_matrix_view<float, uint32_t, raft::row_major> rotation_matrix,
  bool force_random_rotation)
{
  RAFT_EXPECTS(rotation_matrix.extent(0) > 0 && rotation_matrix.extent(1) > 0,
               "rotation_matrix must have non-zero extents");

  const uint32_t n_rows = rotation_matrix.extent(0);
  const uint32_t n_cols = rotation_matrix.extent(1);
  auto stream           = raft::resource::get_cuda_stream(res);
  cudaStream_t cs       = stream.get();
  const bool need_qr    = force_random_rotation || n_rows != n_cols;

  if (need_qr) {
    const uint32_t n = std::max(n_rows, n_cols);
    rmm::device_uvector<float> mat(static_cast<size_t>(n) * n, stream);
    RAFT_CUDA_TRY(detail::launch_fill_normal_f32_raw(cs, mat.data(), mat.size(), 7ULL));

    // In-place QR decomposition (column-major n x n) to extract orthogonal Q.
    auto cusolver   = raft::resource::get_cusolver_dn_handle(res);
    auto is_dry_run = raft::resource::get_dry_run_flag(res);
    const int n_i32 = static_cast<int>(n);
    rmm::device_uvector<float> tau(n, stream);
    if (!is_dry_run) { RAFT_CUDA_TRY(cudaMemsetAsync(tau.data(), 0, sizeof(float) * n, cs)); }
    rmm::device_scalar<int> dev_info(stream);
    int ws_geqrf = 0;
    int ws_orgqr = 0;
    RAFT_CUSOLVER_TRY(raft::linalg::detail::cusolverDngeqrf_bufferSize(
      cusolver, n_i32, n_i32, mat.data(), n_i32, &ws_geqrf));
    RAFT_CUSOLVER_TRY(raft::linalg::detail::cusolverDnorgqr_bufferSize(
      cusolver, n_i32, n_i32, n_i32, mat.data(), n_i32, tau.data(), &ws_orgqr));
    rmm::device_uvector<float> workspace(std::max(ws_geqrf, ws_orgqr), stream);
    if (!is_dry_run) {
      RAFT_CUSOLVER_TRY(raft::linalg::detail::cusolverDngeqrf(cusolver,
                                                              n_i32,
                                                              n_i32,
                                                              mat.data(),
                                                              n_i32,
                                                              tau.data(),
                                                              workspace.data(),
                                                              ws_geqrf,
                                                              dev_info.data(),
                                                              cs));
      RAFT_CUSOLVER_TRY(raft::linalg::detail::cusolverDnorgqr(cusolver,
                                                              n_i32,
                                                              n_i32,
                                                              n_i32,
                                                              mat.data(),
                                                              n_i32,
                                                              tau.data(),
                                                              workspace.data(),
                                                              ws_orgqr,
                                                              dev_info.data(),
                                                              cs));
    }

    RAFT_CUDA_TRY(cudaMemcpy2DAsync(rotation_matrix.data_handle(),
                                    sizeof(float) * n_cols,
                                    mat.data(),
                                    sizeof(float) * n,
                                    sizeof(float) * n_cols,
                                    n_rows,
                                    cudaMemcpyDefault,
                                    cs));
  } else {
    RAFT_CUDA_TRY(
      detail::launch_fill_identity_f32_raw(cs, rotation_matrix.data_handle(), n_rows, n_cols));
  }
}

}  // namespace helpers

}  // namespace cuvs::neighbors::ivf_pq

namespace cuvs::neighbors::ivf_pq {
namespace detail {

void finalize_flat_residuals(
  raft::resources const& handle,
  float* residuals,
  float* tmp,
  size_t n_rows,
  raft::device_matrix_view<const float, uint32_t, raft::row_major> rotation_matrix,
  raft::device_matrix_view<const float, uint32_t, raft::row_major> centers,
  std::variant<uint32_t, const uint32_t*> labels,
  cuvs::distance::DistanceType metric,
  bool subtract_centers)
{
  auto stream  = raft::resource::get_cuda_stream(handle);
  auto dim     = rotation_matrix.extent(1);
  auto rot_dim = rotation_matrix.extent(0);

  if (metric == cuvs::distance::DistanceType::CosineExpanded) {
    row_normalize_l2(handle, tmp, static_cast<int64_t>(n_rows), static_cast<int64_t>(dim));
  }

  if (subtract_centers) {
    launch_subtract_centers(
      stream, tmp, centers.data_handle(), dim, centers.extent(1), n_rows, labels);
  }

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

namespace detail {

#define CUVS_INST_IVF_PQ_BUILD_EXTEND_DETAIL(T)                                                   \
  template auto build<                                                                            \
    T,                                                                                            \
    int64_t,                                                                                      \
    raft::host_device_accessor<cuda::std::default_accessor<const T>, raft::memory_type::device>>( \
    raft::resources const&,                                                                       \
    const index_params&,                                                                          \
    raft::device_matrix_view<const T, int64_t, raft::row_major>) -> index<int64_t>;               \
  template auto build<                                                                            \
    T,                                                                                            \
    int64_t,                                                                                      \
    raft::host_device_accessor<cuda::std::default_accessor<const T>, raft::memory_type::host>>(   \
    raft::resources const&,                                                                       \
    const index_params&,                                                                          \
    raft::host_matrix_view<const T, int64_t, raft::row_major>) -> index<int64_t>;                 \
  template auto extend<T, int64_t>(                                                               \
    raft::resources const&, const index<int64_t>&, const T*, const int64_t*, int64_t)             \
    -> index<int64_t>;                                                                            \
  template void extend<T, int64_t>(                                                               \
    raft::resources const&, index<int64_t>*, const T*, const int64_t*, int64_t);

CUVS_INST_IVF_PQ_BUILD_EXTEND_DETAIL(float);
CUVS_INST_IVF_PQ_BUILD_EXTEND_DETAIL(half);
CUVS_INST_IVF_PQ_BUILD_EXTEND_DETAIL(int8_t);
CUVS_INST_IVF_PQ_BUILD_EXTEND_DETAIL(uint8_t);
#undef CUVS_INST_IVF_PQ_BUILD_EXTEND_DETAIL

}  // namespace detail

}  // namespace cuvs::neighbors::ivf_pq

#include "../../core/nvtx.hpp"
#include "../detail/ann_mapping.cuh"
#include "../ivf_pq_impl.hpp"
#include "ivf_pq_build.cuh"
#include "ivf_pq_contiguous_list_data.cuh"
#include "ivf_pq_list_data.hpp"
#include "ivf_pq_process_and_fill_codes.cuh"
#include "ivf_pq_search.cuh"
#include "ivf_pq_select_clusters.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda/memory_resource>
#include <cuda_fp16.h>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/ivf_pq.hpp>
#include <cuvs/selection/select_k.hpp>
#include <optional>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/mdspan_types.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/gemm.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>
#include <rmm/device_uvector.hpp>
#include <variant>

namespace cuvs::neighbors::ivf_pq::detail {
template <typename T>
cudaError_t launch_convert_from_float_raw(cudaStream_t stream, const float* in, T* out, size_t n);
cudaError_t launch_quantize_centers_int8_raw(cudaStream_t stream,
                                             const float* centers,
                                             int8_t* centers_int8,
                                             uint32_t n_lists,
                                             uint32_t dim,
                                             uint32_t dim_ext,
                                             uint32_t dim_ext_int8);
cudaError_t launch_int32_to_ordered_float_inplace_raw(cudaStream_t stream, int32_t* data, size_t n);
}  // namespace cuvs::neighbors::ivf_pq::detail

namespace cuvs::neighbors::ivf_pq {

template <typename IdxT>
index_impl<IdxT>::index_impl(raft::resources const& handle,
                             cuvs::distance::DistanceType metric,
                             codebook_gen codebook_kind,
                             uint32_t n_lists,
                             uint32_t dim,
                             uint32_t pq_bits,
                             uint32_t pq_dim,
                             bool conservative_memory_allocation,
                             list_layout codes_layout)
  : metric_(metric),
    codebook_kind_(codebook_kind),
    codes_layout_(codes_layout),
    dim_(dim),
    pq_bits_(pq_bits),
    pq_dim_(pq_dim == 0 ? index<IdxT>::calculate_pq_dim(dim) : pq_dim),
    conservative_memory_allocation_(conservative_memory_allocation),
    lists_(n_lists),
    list_sizes_{raft::make_device_vector<uint32_t, uint32_t>(handle, n_lists)},
    data_ptrs_{raft::make_device_vector<uint8_t*, uint32_t>(handle, n_lists)},
    inds_ptrs_{raft::make_device_vector<IdxT*, uint32_t>(handle, n_lists)},
    accum_sorted_sizes_{raft::make_host_vector<IdxT, uint32_t>(n_lists + 1)}
{
  check_consistency();
  accum_sorted_sizes_(n_lists) = 0;
}

template <typename IdxT>
cuvs::distance::DistanceType index_impl<IdxT>::metric() const noexcept
{
  return metric_;
}

template <typename IdxT>
codebook_gen index_impl<IdxT>::codebook_kind() const noexcept
{
  return codebook_kind_;
}

template <typename IdxT>
list_layout index_impl<IdxT>::codes_layout() const noexcept
{
  return codes_layout_;
}

template <typename IdxT>
IdxT index_impl<IdxT>::size() const noexcept
{
  return accum_sorted_sizes_(n_lists());
}

template <typename IdxT>
uint32_t index_impl<IdxT>::dim() const noexcept
{
  return dim_;
}

template <typename IdxT>
uint32_t index_impl<IdxT>::dim_ext() const noexcept
{
  return raft::round_up_safe(dim_ + 1, 8u);
}

template <typename IdxT>
uint32_t index_impl<IdxT>::rot_dim() const noexcept
{
  return pq_len() * pq_dim_;
}

template <typename IdxT>
uint32_t index_impl<IdxT>::pq_bits() const noexcept
{
  return pq_bits_;
}

template <typename IdxT>
uint32_t index_impl<IdxT>::pq_dim() const noexcept
{
  return pq_dim_;
}

template <typename IdxT>
uint32_t index_impl<IdxT>::pq_len() const noexcept
{
  return raft::div_rounding_up_unsafe(dim_, pq_dim_);
}

template <typename IdxT>
uint32_t index_impl<IdxT>::pq_book_size() const noexcept
{
  return 1 << pq_bits_;
}

template <typename IdxT>
uint32_t index_impl<IdxT>::n_lists() const noexcept
{
  return lists_.size();
}

template <typename IdxT>
bool index_impl<IdxT>::conservative_memory_allocation() const noexcept
{
  return conservative_memory_allocation_;
}

template <typename IdxT>
std::vector<std::shared_ptr<list_data_base<IdxT>>>& index_impl<IdxT>::lists() noexcept
{
  return lists_;
}

template <typename IdxT>
const std::vector<std::shared_ptr<list_data_base<IdxT>>>& index_impl<IdxT>::lists() const noexcept
{
  return lists_;
}

template <typename IdxT>
raft::device_vector_view<uint32_t, uint32_t, raft::row_major>
index_impl<IdxT>::list_sizes() noexcept
{
  return list_sizes_.view();
}

template <typename IdxT>
raft::device_vector_view<const uint32_t, uint32_t, raft::row_major> index_impl<IdxT>::list_sizes()
  const noexcept
{
  return list_sizes_.view();
}

template <typename IdxT>
raft::device_vector_view<uint8_t*, uint32_t, raft::row_major> index_impl<IdxT>::data_ptrs() noexcept
{
  return data_ptrs_.view();
}

template <typename IdxT>
raft::device_vector_view<const uint8_t* const, uint32_t, raft::row_major>
index_impl<IdxT>::data_ptrs() const noexcept
{
  return data_ptrs_.view();
}

template <typename IdxT>
raft::device_vector_view<IdxT*, uint32_t, raft::row_major> index_impl<IdxT>::inds_ptrs() noexcept
{
  return inds_ptrs_.view();
}

template <typename IdxT>
raft::device_vector_view<const IdxT* const, uint32_t, raft::row_major> index_impl<IdxT>::inds_ptrs()
  const noexcept
{
  return raft::make_mdspan<const IdxT* const, uint32_t, raft::row_major, false, true>(
    inds_ptrs_.data_handle(), inds_ptrs_.extents());
}

template <typename IdxT>
raft::host_vector_view<IdxT, uint32_t, raft::row_major>
index_impl<IdxT>::accum_sorted_sizes() noexcept
{
  return accum_sorted_sizes_.view();
}

template <typename IdxT>
raft::host_vector_view<const IdxT, uint32_t, raft::row_major> index_impl<IdxT>::accum_sorted_sizes()
  const noexcept
{
  return accum_sorted_sizes_.view();
}

template <typename IdxT>
owning_impl<IdxT>::owning_impl(raft::resources const& handle,
                               cuvs::distance::DistanceType metric,
                               codebook_gen codebook_kind,
                               uint32_t n_lists,
                               uint32_t dim,
                               uint32_t pq_bits,
                               uint32_t pq_dim,
                               bool conservative_memory_allocation,
                               list_layout codes_layout)
  : index_impl<IdxT>(handle,
                     metric,
                     codebook_kind,
                     n_lists,
                     dim,
                     pq_bits,
                     pq_dim,
                     conservative_memory_allocation,
                     codes_layout),
    pq_centers_{raft::make_device_mdarray<float>(
      handle, index<IdxT>::make_pq_centers_extents(dim, pq_dim, pq_bits, codebook_kind, n_lists))},
    centers_{
      raft::make_device_matrix<float, uint32_t>(handle, n_lists, raft::round_up_safe(dim + 1, 8u))},
    centers_rot_{raft::make_device_matrix<float, uint32_t>(
      handle, n_lists, raft::div_rounding_up_unsafe(dim, pq_dim) * pq_dim)},
    rotation_matrix_{raft::make_device_matrix<float, uint32_t>(
      handle, raft::div_rounding_up_unsafe(dim, pq_dim) * pq_dim, dim)}
{
}

template <typename IdxT>
pq_centers_extents index<IdxT>::make_pq_centers_extents(
  uint32_t dim, uint32_t pq_dim, uint32_t pq_bits, codebook_gen codebook_kind, uint32_t n_lists)
{
  uint32_t pq_len       = raft::div_rounding_up_unsafe(dim, pq_dim);
  uint32_t pq_book_size = 1u << pq_bits;
  switch (codebook_kind) {
    case codebook_gen::PER_SUBSPACE:
      return raft::make_extents<uint32_t>(pq_dim, pq_len, pq_book_size);
    case codebook_gen::PER_CLUSTER:
      return raft::make_extents<uint32_t>(n_lists, pq_len, pq_book_size);
    default: RAFT_FAIL("Unreachable code");
  }
}

template <typename IdxT>
view_impl<IdxT>::view_impl(
  raft::resources const& handle,
  cuvs::distance::DistanceType metric,
  codebook_gen codebook_kind,
  uint32_t n_lists,
  uint32_t dim,
  uint32_t pq_bits,
  uint32_t pq_dim,
  bool conservative_memory_allocation,
  raft::device_mdspan<const float, pq_centers_extents, raft::row_major> pq_centers_view,
  raft::device_matrix_view<const float, uint32_t, raft::row_major> centers_view,
  raft::device_matrix_view<const float, uint32_t, raft::row_major> centers_rot_view,
  raft::device_matrix_view<const float, uint32_t, raft::row_major> rotation_matrix_view,
  list_layout codes_layout)
  : index_impl<IdxT>(handle,
                     metric,
                     codebook_kind,
                     n_lists,
                     dim,
                     pq_bits,
                     pq_dim,
                     conservative_memory_allocation,
                     codes_layout),
    pq_centers_view_(pq_centers_view),
    centers_view_(centers_view),
    centers_rot_view_(centers_rot_view),
    rotation_matrix_view_(rotation_matrix_view)
{
}

template <typename IdxT>
raft::device_mdspan<float, pq_centers_extents, raft::row_major>
owning_impl<IdxT>::pq_centers() noexcept
{
  return pq_centers_.view();
}

template <typename IdxT>
raft::device_mdspan<const float, pq_centers_extents, raft::row_major>
owning_impl<IdxT>::pq_centers() const noexcept
{
  return pq_centers_.view();
}

template <typename IdxT>
raft::device_matrix_view<float, uint32_t, raft::row_major> owning_impl<IdxT>::centers() noexcept
{
  return centers_.view();
}

template <typename IdxT>
raft::device_matrix_view<const float, uint32_t, raft::row_major> owning_impl<IdxT>::centers()
  const noexcept
{
  return centers_.view();
}

template <typename IdxT>
raft::device_matrix_view<float, uint32_t, raft::row_major> owning_impl<IdxT>::centers_rot() noexcept
{
  return centers_rot_.view();
}

template <typename IdxT>
raft::device_matrix_view<const float, uint32_t, raft::row_major> owning_impl<IdxT>::centers_rot()
  const noexcept
{
  return centers_rot_.view();
}

template <typename IdxT>
raft::device_matrix_view<float, uint32_t, raft::row_major>
owning_impl<IdxT>::rotation_matrix() noexcept
{
  return rotation_matrix_.view();
}

template <typename IdxT>
raft::device_matrix_view<const float, uint32_t, raft::row_major>
owning_impl<IdxT>::rotation_matrix() const noexcept
{
  return rotation_matrix_.view();
}

template <typename IdxT>
raft::device_mdspan<const float, pq_centers_extents, raft::row_major> view_impl<IdxT>::pq_centers()
  const noexcept
{
  return pq_centers_view_;
}

template <typename IdxT>
raft::device_matrix_view<const float, uint32_t, raft::row_major> view_impl<IdxT>::centers()
  const noexcept
{
  return centers_view_;
}

template <typename IdxT>
raft::device_matrix_view<const float, uint32_t, raft::row_major> view_impl<IdxT>::centers_rot()
  const noexcept
{
  return centers_rot_view_;
}

template <typename IdxT>
raft::device_matrix_view<const float, uint32_t, raft::row_major> view_impl<IdxT>::rotation_matrix()
  const noexcept
{
  return rotation_matrix_view_;
}

index_params index_params::from_dataset(raft::matrix_extent<int64_t> dataset,
                                        cuvs::distance::DistanceType metric)
{
  index_params params;
  params.n_lists =
    dataset.extent(0) < 4 * 2500 ? 4 : static_cast<uint32_t>(std::sqrt(dataset.extent(0)));
  params.n_lists = std::min<uint32_t>(params.n_lists, dataset.extent(0));
  params.pq_dim =
    raft::round_up_safe(static_cast<uint32_t>(dataset.extent(1) / 4), static_cast<uint32_t>(8));
  if (params.pq_dim == 0) params.pq_dim = 8;
  params.pq_bits                  = 8;
  params.kmeans_trainset_fraction = dataset.extent(0) < 10000 ? 1 : 0.1;
  params.metric                   = metric;
  return params;
}

template <typename IdxT>
index<IdxT>::index(std::unique_ptr<index_iface<IdxT>> impl)
  : cuvs::neighbors::index(), impl_(std::move(impl))
{
}

template <typename IdxT>
index<IdxT>::index(raft::resources const& handle)
  : index(std::make_unique<owning_impl<IdxT>>(handle,
                                              cuvs::distance::DistanceType::L2Expanded,
                                              codebook_gen::PER_SUBSPACE,
                                              0,
                                              0,
                                              8,
                                              1,
                                              true))
{
}

template <typename IdxT>
index<IdxT>::index(raft::resources const& handle,
                   cuvs::distance::DistanceType metric,
                   codebook_gen codebook_kind,
                   uint32_t n_lists,
                   uint32_t dim,
                   uint32_t pq_bits,
                   uint32_t pq_dim,
                   bool conservative_memory_allocation)
  : index(
      std::make_unique<owning_impl<IdxT>>(handle,
                                          metric,
                                          codebook_kind,
                                          n_lists,
                                          dim,
                                          pq_bits,
                                          pq_dim == 0 ? index<IdxT>::calculate_pq_dim(dim) : pq_dim,
                                          conservative_memory_allocation))
{
}

template <typename IdxT>
index<IdxT>::index(raft::resources const& handle, const index_params& params, uint32_t dim)
  : index(handle,
          params.metric,
          params.codebook_kind,
          params.n_lists,
          dim,
          params.pq_bits,
          params.pq_dim,
          params.conservative_memory_allocation)
{
}

// Delegation methods - forward to impl accessor methods
template <typename IdxT>
IdxT index<IdxT>::size() const noexcept
{
  return impl_->size();
}

template <typename IdxT>
uint32_t index<IdxT>::dim() const noexcept
{
  return impl_->dim();
}

template <typename IdxT>
uint32_t index<IdxT>::dim_ext() const noexcept
{
  return impl_->dim_ext();
}

template <typename IdxT>
uint32_t index<IdxT>::rot_dim() const noexcept
{
  return impl_->rot_dim();
}

template <typename IdxT>
uint32_t index<IdxT>::pq_bits() const noexcept
{
  return impl_->pq_bits();
}

template <typename IdxT>
uint32_t index<IdxT>::pq_dim() const noexcept
{
  return impl_->pq_dim();
}

template <typename IdxT>
uint32_t index<IdxT>::pq_len() const noexcept
{
  return impl_->pq_len();
}

template <typename IdxT>
uint32_t index<IdxT>::pq_book_size() const noexcept
{
  return impl_->pq_book_size();
}

template <typename IdxT>
cuvs::distance::DistanceType index<IdxT>::metric() const noexcept
{
  return impl_->metric();
}

template <typename IdxT>
codebook_gen index<IdxT>::codebook_kind() const noexcept
{
  return impl_->codebook_kind();
}

template <typename IdxT>
list_layout index<IdxT>::codes_layout() const noexcept
{
  return impl_->codes_layout();
}

template <typename IdxT>
uint32_t index<IdxT>::n_lists() const noexcept
{
  return impl_->n_lists();
}

template <typename IdxT>
bool index<IdxT>::conservative_memory_allocation() const noexcept
{
  return impl_->conservative_memory_allocation();
}

template <typename IdxT>
raft::device_mdspan<const float, pq_centers_extents, raft::row_major> index<IdxT>::pq_centers()
  const noexcept
{
  return impl_->pq_centers();
}

template <typename IdxT>
raft::device_matrix_view<const float, uint32_t, raft::row_major> index<IdxT>::centers()
  const noexcept
{
  return impl_->centers();
}

template <typename IdxT>
raft::device_matrix_view<const float, uint32_t, raft::row_major> index<IdxT>::centers_rot()
  const noexcept
{
  return impl_->centers_rot();
}

template <typename IdxT>
raft::device_matrix_view<const float, uint32_t, raft::row_major> index<IdxT>::rotation_matrix()
  const noexcept
{
  return impl_->rotation_matrix();
}

template <typename IdxT>
std::vector<std::shared_ptr<list_data_base<IdxT>>>& index<IdxT>::lists() noexcept
{
  return impl_->lists();
}

template <typename IdxT>
const std::vector<std::shared_ptr<list_data_base<IdxT>>>& index<IdxT>::lists() const noexcept
{
  return impl_->lists();
}

template <typename IdxT>
raft::device_vector_view<uint8_t*, uint32_t, raft::row_major> index<IdxT>::data_ptrs() noexcept
{
  return impl_->data_ptrs();
}

template <typename IdxT>
raft::device_vector_view<const uint8_t* const, uint32_t, raft::row_major> index<IdxT>::data_ptrs()
  const noexcept
{
  return impl_->data_ptrs();
}

template <typename IdxT>
raft::device_vector_view<IdxT*, uint32_t, raft::row_major> index<IdxT>::inds_ptrs() noexcept
{
  return impl_->inds_ptrs();
}

template <typename IdxT>
raft::device_vector_view<const IdxT* const, uint32_t, raft::row_major> index<IdxT>::inds_ptrs()
  const noexcept
{
  return impl_->inds_ptrs();
}

template <typename IdxT>
raft::host_vector_view<IdxT, uint32_t, raft::row_major> index<IdxT>::accum_sorted_sizes() noexcept
{
  return impl_->accum_sorted_sizes();
}

template <typename IdxT>
raft::host_vector_view<const IdxT, uint32_t, raft::row_major> index<IdxT>::accum_sorted_sizes()
  const noexcept
{
  return impl_->accum_sorted_sizes();
}

template <typename IdxT>
raft::device_vector_view<uint32_t, uint32_t, raft::row_major> index<IdxT>::list_sizes() noexcept
{
  return impl_->list_sizes();
}

template <typename IdxT>
raft::device_vector_view<const uint32_t, uint32_t, raft::row_major> index<IdxT>::list_sizes()
  const noexcept
{
  return impl_->list_sizes();
}

// centers() and centers_rot() are now pure virtual and implemented in derived classes

template <typename IdxT>
uint32_t index<IdxT>::get_list_size_in_bytes(uint32_t label) const
{
  return impl_->get_list_size_in_bytes(label);
}

template <typename IdxT>
void index_impl<IdxT>::check_consistency()
{
  RAFT_EXPECTS(pq_bits_ >= 4 && pq_bits_ <= 8,
               "`pq_bits` must be within closed range [4,8], but got %u.",
               pq_bits_);
  RAFT_EXPECTS((pq_bits_ * pq_dim_) % 8 == 0,
               "`pq_bits * pq_dim` must be a multiple of 8, but got %u * %u = %u.",
               pq_bits_,
               pq_dim_,
               pq_bits_ * pq_dim_);
}

template <typename IdxT>
uint32_t index<IdxT>::calculate_pq_dim(uint32_t dim)
{
  if (dim >= 128) { dim /= 2; }
  auto r = raft::round_down_safe<uint32_t>(dim, 32);
  if (r > 0) return r;
  r = 1;
  while ((r << 1) <= dim) {
    r = r << 1;
  }
  return r;
}

template <typename IdxT>
uint32_t index_impl<IdxT>::get_list_size_in_bytes(uint32_t label) const
{
  RAFT_EXPECTS(label < lists_.size(),
               "Expected label to be less than number of lists in the index");
  return lists_[label]->data_byte_size();
}

template <typename IdxT>
raft::device_matrix_view<const int8_t, uint32_t, raft::row_major>
index_impl<IdxT>::rotation_matrix_int8(const raft::resources& res) const
{
  if (!rotation_matrix_int8_.has_value()) {
    // Get dimensions without calling virtual function that returns matrix view
    uint32_t rot_dim = this->rot_dim();
    uint32_t dim     = this->dim();
    rotation_matrix_int8_.emplace(
      raft::make_device_mdarray<int8_t, uint32_t>(res, raft::make_extents<uint32_t>(rot_dim, dim)));

    // Use vector views to avoid host_device_accessor issues
    // Calculate size manually to avoid calling view().size()
    size_t matrix_size = static_cast<size_t>(rot_dim) * static_cast<size_t>(dim);
    auto output_vec    = raft::make_device_vector_view<int8_t, size_t>(
      rotation_matrix_int8_->data_handle(), matrix_size);
    auto input_vec = raft::make_device_vector_view<const float, size_t>(
      this->rotation_matrix().data_handle(), matrix_size);

    RAFT_CUDA_TRY(
      detail::launch_convert_from_float_raw<int8_t>(raft::resource::get_cuda_stream(res).get(),
                                                    input_vec.data_handle(),
                                                    output_vec.data_handle(),
                                                    matrix_size));
  }
  // Construct the view directly to avoid copy constructor issues
  return raft::make_device_matrix_view<const int8_t, uint32_t>(rotation_matrix_int8_->data_handle(),
                                                               rotation_matrix_int8_->extent(0),
                                                               rotation_matrix_int8_->extent(1));
}

template <typename IdxT>
raft::device_matrix_view<const int8_t, uint32_t, raft::row_major> index_impl<IdxT>::centers_int8(
  const raft::resources& res) const
{
  if (!centers_int8_.has_value()) {
    uint32_t n_lists      = lists().size();
    uint32_t dim          = this->dim();
    uint32_t dim_ext      = raft::round_up_safe(dim + 1, 8u);
    uint32_t dim_ext_int8 = raft::round_up_safe(dim + 2, 16u);
    centers_int8_.emplace(raft::make_device_matrix<int8_t, uint32_t>(res, n_lists, dim_ext_int8));

    // Get the centers matrix view and immediately extract the raw pointer
    auto centers_view   = this->centers();
    const float* inputs = centers_view.data_handle();
    /* NOTE: maximizing the range and the precision of int8_t GEMM

    int8_t has a very limited range [-128, 127], which is problematic when storing both vectors and
    their squared norms in one place.

    We map all dimensions by multiplying by 128. But that means we need to multiply the squared norm
    component by `128^2`, which we cannot afford, since it most likely overflows.
    So, a naive mapping would be:
    ```
      [c_1 * 128, c_2, * 128, ...., c_(dim-1) * 128,  n2 * 128 * 128, 0 ... 0]
      • [q_1 * 128, q_2 * 128, ..., q_(dim-1)*128, -0.5, 0, ... 0]
    ```

    Which is at first can be improved by moving one 128 to the query side:
    ```
      [c_1 * 128, c_2, * 128, ...., c_(dim-1) * 128,  n2 * 128, 0 ... 0]
      • [q_1 * 128, q_2 * 128, ..., q_(dim-1)*128, -64, 0, ... 0]
    ```

    Yet this still only works for vectors with L2 norms not bigger than one and has a rather awful
    granularity of 64. To improve both the range and the precision, we count the number of available
    slots `m > 2` and decompose the squared norm, such that:
    ```
      0.5 * 128 * n2 = 64 * n2 = 128 * z + (m - 1) * y
    ```
    where `y` maximizes the available range while `z` encodes the rounding error.
    Then we get following dot product during the coarse search:
    ```
      [c_1 * 128, c_2, * 128, ...., c_(dim-1) * 128,  z, y, ... y]
      • [q_1 * 128, q_2 * 128, ..., q_(dim-1)*128, 1 - m,  -128, ... -128]
    ```
    `m` is maximum 16, so we get the coefficient much lower than the naive 64 on the query side; and
    it is limited by the range we can cover (the squared norm must be within `m * 2` before
    normalization).
    */
    // Get raw pointer to avoid capturing matrix view in device lambda
    int8_t* centers_int8_ptr = this->centers_int8_->data_handle();
    // Calculate size manually to avoid calling view().size()
    size_t centers_int8_size = static_cast<size_t>(n_lists) * static_cast<size_t>(dim_ext_int8);

    auto centers_int8_vec_view =
      raft::make_device_vector_view<int8_t, size_t>(centers_int8_ptr, centers_int8_size);

    (void)centers_int8_vec_view;
    RAFT_CUDA_TRY(
      detail::launch_quantize_centers_int8_raw(raft::resource::get_cuda_stream(res).get(),
                                               inputs,
                                               centers_int8_ptr,
                                               n_lists,
                                               dim,
                                               dim_ext,
                                               dim_ext_int8));
  }

  // Construct the view directly to avoid copy constructor issues
  return raft::make_device_matrix_view<const int8_t, uint32_t>(
    centers_int8_->data_handle(), centers_int8_->extent(0), centers_int8_->extent(1));
}

template <typename IdxT>
raft::device_matrix_view<const half, uint32_t, raft::row_major>
index_impl<IdxT>::rotation_matrix_half(const raft::resources& res) const
{
  if (!rotation_matrix_half_.has_value()) {
    // Get dimensions without calling virtual function that returns matrix view
    uint32_t rot_dim = this->rot_dim();
    uint32_t dim     = this->dim();
    rotation_matrix_half_.emplace(
      raft::make_device_mdarray<half, uint32_t>(res, raft::make_extents<uint32_t>(rot_dim, dim)));

    // Use vector views to avoid host_device_accessor issues
    // Calculate size manually to avoid calling view().size()
    size_t matrix_size = static_cast<size_t>(rot_dim) * static_cast<size_t>(dim);
    auto output_vec    = raft::make_device_vector_view<half, size_t>(
      rotation_matrix_half_->data_handle(), matrix_size);
    auto input_vec = raft::make_device_vector_view<const float, size_t>(
      this->rotation_matrix().data_handle(), matrix_size);

    RAFT_CUDA_TRY(
      detail::launch_convert_from_float_raw<half>(raft::resource::get_cuda_stream(res).get(),
                                                  input_vec.data_handle(),
                                                  output_vec.data_handle(),
                                                  matrix_size));
  }
  // Construct the view directly to avoid copy constructor issues
  return raft::make_device_matrix_view<const half, uint32_t>(rotation_matrix_half_->data_handle(),
                                                             rotation_matrix_half_->extent(0),
                                                             rotation_matrix_half_->extent(1));
}

template <typename IdxT>
raft::device_matrix_view<const half, uint32_t, raft::row_major> index_impl<IdxT>::centers_half(
  const raft::resources& res) const
{
  if (!centers_half_.has_value()) {
    // Get dimensions without calling virtual function that returns matrix view
    uint32_t n_lists = this->n_lists();
    uint32_t dim_ext = this->dim_ext();
    centers_half_.emplace(raft::make_device_mdarray<half, uint32_t>(
      res, raft::make_extents<uint32_t>(n_lists, dim_ext)));

    // Use vector views to avoid host_device_accessor issues
    // Calculate size manually to avoid calling view().size()
    size_t matrix_size = static_cast<size_t>(n_lists) * static_cast<size_t>(dim_ext);
    auto output_vec =
      raft::make_device_vector_view<half, size_t>(centers_half_->data_handle(), matrix_size);
    auto input_vec = raft::make_device_vector_view<const float, size_t>(
      this->centers().data_handle(), matrix_size);

    RAFT_CUDA_TRY(
      detail::launch_convert_from_float_raw<half>(raft::resource::get_cuda_stream(res).get(),
                                                  input_vec.data_handle(),
                                                  output_vec.data_handle(),
                                                  matrix_size));
  }
  // Construct the view directly to avoid copy constructor issues
  return raft::make_device_matrix_view<const half, uint32_t>(
    centers_half_->data_handle(), centers_half_->extent(0), centers_half_->extent(1));
}

template <typename IdxT>
raft::device_matrix_view<const int8_t, uint32_t, raft::row_major> index<IdxT>::rotation_matrix_int8(
  const raft::resources& res) const
{
  return impl_->rotation_matrix_int8(res);
}

template <typename IdxT>
raft::device_matrix_view<const int8_t, uint32_t, raft::row_major> index<IdxT>::centers_int8(
  const raft::resources& res) const
{
  return impl_->centers_int8(res);
}

template <typename IdxT>
raft::device_matrix_view<const half, uint32_t, raft::row_major> index<IdxT>::rotation_matrix_half(
  const raft::resources& res) const
{
  return impl_->rotation_matrix_half(res);
}

template <typename IdxT>
raft::device_matrix_view<const half, uint32_t, raft::row_major> index<IdxT>::centers_half(
  const raft::resources& res) const
{
  return impl_->centers_half(res);
}

namespace helpers {
size_t compressed_dataset_size(raft::resources const& res,
                               raft::matrix_extent<int64_t> dataset,
                               cuvs::neighbors::ivf_pq::index_params params)
{
  auto idx = cuvs::neighbors::ivf_pq::index<int64_t>(res, params, (uint32_t)dataset.extent(1));
  size_t pq_book_size                         = 1 << params.pq_bits;
  constexpr static uint32_t kIndexGroupSize   = 32;
  constexpr static uint32_t kIndexGroupVecLen = 16;

  size_t pq_chunk = (kIndexGroupVecLen * 8) / params.pq_bits;
  size_t pq_centers =
    (params.codebook_kind == codebook_gen::PER_SUBSPACE ? params.pq_dim : params.n_lists) *
    idx.pq_len() * pq_book_size * sizeof(float);
  size_t pq_dataset =
    raft::div_rounding_up_safe<size_t>(dataset.extent(0), kIndexGroupSize) * kIndexGroupSize *
    raft::div_rounding_up_safe<size_t>(params.pq_dim, pq_chunk) * kIndexGroupVecLen;
  size_t indices         = dataset.extent(0) * sizeof(int64_t);
  size_t rotation_matrix = idx.rot_dim() * idx.dim() * sizeof(float);
  size_t list_offsets    = (params.n_lists + 1) * sizeof(int64_t);
  size_t list_sizes      = params.n_lists * sizeof(int64_t);
  size_t centers         = params.n_lists * idx.dim_ext() * sizeof(float);
  size_t centers_rot     = params.n_lists * idx.rot_dim() * sizeof(float);

  return pq_centers + pq_dataset + indices + rotation_matrix + list_offsets + list_sizes + centers +
         centers_rot;
}
}  // namespace helpers

template class view_impl<int64_t>;
template class owning_impl<int64_t>;
template class index<int64_t>;

}  // namespace cuvs::neighbors::ivf_pq

namespace cuvs::neighbors::ivf_pq::detail {

void convert_int32_to_ordered_float_inplace(int32_t* data, size_t n, cuda::stream_ref stream)
{
  RAFT_CUDA_TRY(launch_int32_to_ordered_float_inplace_raw(stream.get(), data, n));
}

}  // namespace cuvs::neighbors::ivf_pq::detail

namespace cuvs::neighbors::ivf_pq::detail {
/**
 * Select the clusters to probe and, as a side-effect, translate the queries type `T -> float`
 *
 * Assuming the number of clusters is not that big (a few thousands), we do a plain GEMM
 * followed by select_k to select the clusters to probe. There's no need to return the similarity
 * scores here.
 */
void select_clusters(raft::resources const& handle,
                     uint32_t* clusters_to_probe,  // [n_queries, n_probes]
                     float* float_queries,         // [n_queries, dim_ext]
                     uint32_t n_queries,
                     uint32_t n_probes,
                     uint32_t n_lists,
                     uint32_t dim,
                     uint32_t dim_ext,
                     cuvs::distance::DistanceType metric,
                     const void* queries,           // [n_queries, dim]
                     const float* cluster_centers,  // [n_lists, dim_ext]
                     cuda::mr::device_resource_ref mr,
                     const query_converter& converter)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "ivf_pq::search::select_clusters(n_probes = %u, n_queries = %u, n_lists = %u, dim = %u)",
    n_probes,
    n_queries,
    n_lists,
    dim);
  auto stream = raft::resource::get_cuda_stream(handle);
  /* NOTE[qc_distances]

  We compute query-center distances to choose the clusters to probe.
  We accomplish that with just one GEMM operation thanks to some preprocessing:

    L2 distance:
      cluster_centers[i, dim()] contains the squared norm of the center vector i;
      we extend the dimension K of the GEMM to compute it together with all the dot products:

      `qc_distances[i, j] = |cluster_centers[j]|^2 - 2 * (queries[i], cluster_centers[j])`

      This is a monotonous mapping of the proper L2 distance.

    IP distance:
      `qc_distances[i, j] = - (queries[i], cluster_centers[j])`

      This is a negative inner-product distance. We minimize it to find the similar clusters.

      NB: qc_distances is NOT used further in ivfpq_search.

    Cosine distance:
      `qc_distances[i, j] = - (queries[i], cluster_centers[j])`

      This is a negative inner-product distance. The queries and cluster centers are row normalized.
      We minimize it to find the similar clusters.

      NB: qc_distances is NOT used further in ivfpq_search.
 */
  converter.to_float(handle, float_queries, queries, n_queries, dim, dim_ext, metric);

  float alpha;
  float beta;
  switch (metric) {
    case cuvs::distance::DistanceType::L2SqrtExpanded:
    case cuvs::distance::DistanceType::L2Expanded: {
      alpha = -2.0;
      beta  = 0.0;
    } break;
    case cuvs::distance::DistanceType::CosineExpanded:
    case cuvs::distance::DistanceType::InnerProduct: {
      alpha = -1.0;
      beta  = 0.0;
    } break;
    default: RAFT_FAIL("Unsupported distance type %d.", int(metric));
  }
  rmm::device_uvector<float> qc_distances(size_t(n_queries) * size_t(n_lists), stream, mr);
  raft::linalg::gemm(handle,
                     true,
                     false,
                     n_lists,
                     n_queries,
                     dim_ext,
                     &alpha,
                     cluster_centers,
                     dim_ext,
                     float_queries,
                     dim_ext,
                     &beta,
                     qc_distances.data(),
                     n_lists,
                     stream.get());

  // Select neighbor clusters for each query.
  rmm::device_uvector<float> cluster_dists(size_t(n_queries) * size_t(n_probes), stream, mr);
  cuvs::selection::select_k(
    handle,
    raft::make_device_matrix_view<const float, int64_t>(qc_distances.data(), n_queries, n_lists),
    std::nullopt,
    raft::make_device_matrix_view<float, int64_t>(cluster_dists.data(), n_queries, n_probes),
    raft::make_device_matrix_view<uint32_t, int64_t>(clusters_to_probe, n_queries, n_probes),
    true);
}

void select_clusters(raft::resources const& handle,
                     uint32_t* clusters_to_probe,  // [n_queries, n_probes]
                     int8_t* float_queries,        // [n_queries, dim_ext]
                     uint32_t n_queries,
                     uint32_t n_probes,
                     uint32_t n_lists,
                     uint32_t dim,
                     uint32_t dim_ext,
                     cuvs::distance::DistanceType metric,
                     const void* queries,            // [n_queries, dim]
                     const int8_t* cluster_centers,  // [n_lists, dim_ext]
                     cuda::mr::device_resource_ref mr,
                     const query_converter& converter)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "ivf_pq::search::select_clusters(n_probes = %u, n_queries = %u, n_lists = %u, dim = %u)",
    n_probes,
    n_queries,
    n_lists,
    dim);
  auto stream = raft::resource::get_cuda_stream(handle);
  converter.to_int8(handle, float_queries, queries, n_queries, dim, dim_ext, metric);

  using dist_type = int32_t;
  dist_type alpha;
  dist_type beta;
  switch (metric) {
    case cuvs::distance::DistanceType::L2SqrtExpanded:
    case cuvs::distance::DistanceType::L2Expanded: {
      alpha = -2;
      beta  = 0;
    } break;
    case cuvs::distance::DistanceType::CosineExpanded:
    case cuvs::distance::DistanceType::InnerProduct: {
      alpha = -1;
      beta  = 0;
    } break;
    default: RAFT_FAIL("Unsupported distance type %d.", int(metric));
  }
  const size_t n_qc = size_t(n_queries) * size_t(n_lists);
  rmm::device_uvector<dist_type> qc_distances(n_qc, stream, mr);
  raft::linalg::gemm(handle,
                     true,
                     false,
                     n_lists,
                     n_queries,
                     dim_ext,
                     &alpha,
                     cluster_centers,
                     dim_ext,
                     float_queries,
                     dim_ext,
                     &beta,
                     qc_distances.data(),
                     n_lists,
                     stream.get());

  // Select neighbor clusters for each query (cluster_dists is discarded).
  convert_int32_to_ordered_float_inplace(qc_distances.data(), n_qc, stream);
  rmm::device_uvector<float> cluster_dists(size_t(n_queries) * size_t(n_probes), stream, mr);
  cuvs::selection::select_k(
    handle,
    raft::make_device_matrix_view<const float, int64_t>(
      reinterpret_cast<const float*>(qc_distances.data()), n_queries, n_lists),
    std::nullopt,
    raft::make_device_matrix_view<float, int64_t>(cluster_dists.data(), n_queries, n_probes),
    raft::make_device_matrix_view<uint32_t, int64_t>(clusters_to_probe, n_queries, n_probes),
    true);
}

void select_clusters(raft::resources const& handle,
                     uint32_t* clusters_to_probe,  // [n_queries, n_probes]
                     half* float_queries,          // [n_queries, dim_ext]
                     uint32_t n_queries,
                     uint32_t n_probes,
                     uint32_t n_lists,
                     uint32_t dim,
                     uint32_t dim_ext,
                     cuvs::distance::DistanceType metric,
                     const void* queries,          // [n_queries, dim]
                     const half* cluster_centers,  // [n_lists, dim_ext]
                     cuda::mr::device_resource_ref mr,
                     const query_converter& converter)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "ivf_pq::search::select_clusters(n_probes = %u, n_queries = %u, n_lists = %u, dim = %u)",
    n_probes,
    n_queries,
    n_lists,
    dim);
  auto stream = raft::resource::get_cuda_stream(handle);
  converter.to_half(handle, float_queries, queries, n_queries, dim, dim_ext, metric);

  using dist_type = half;
  dist_type alpha;
  dist_type beta;
  switch (metric) {
    case cuvs::distance::DistanceType::L2SqrtExpanded:
    case cuvs::distance::DistanceType::L2Expanded: {
      alpha = -2.0;
      beta  = 0.0;
    } break;
    case cuvs::distance::DistanceType::CosineExpanded:
    case cuvs::distance::DistanceType::InnerProduct: {
      alpha = -1.0;
      beta  = 0.0;
    } break;
    default: RAFT_FAIL("Unsupported distance type %d.", int(metric));
  }
  rmm::device_uvector<dist_type> qc_distances(size_t(n_queries) * size_t(n_lists), stream, mr);
  raft::linalg::gemm(handle,
                     true,
                     false,
                     n_lists,
                     n_queries,
                     dim_ext,
                     &alpha,
                     cluster_centers,
                     dim_ext,
                     float_queries,
                     dim_ext,
                     &beta,
                     qc_distances.data(),
                     n_lists,
                     stream.get());

  // Select neighbor clusters for each query.
  rmm::device_uvector<dist_type> cluster_dists(size_t(n_queries) * size_t(n_probes), stream, mr);
  cuvs::selection::select_k(
    handle,
    raft::make_device_matrix_view<const dist_type, int64_t>(
      qc_distances.data(), n_queries, n_lists),
    std::nullopt,
    raft::make_device_matrix_view<dist_type, int64_t>(cluster_dists.data(), n_queries, n_probes),
    raft::make_device_matrix_view<uint32_t, int64_t>(clusters_to_probe, n_queries, n_probes),
    true);
}

}  // namespace cuvs::neighbors::ivf_pq::detail

namespace cuvs::neighbors::ivf_pq::detail {

cudaError_t launch_unpack_list_data_raw(cudaStream_t stream,
                                        uint32_t pq_bits,
                                        const uint8_t* in_list_data,
                                        uint32_t n_chunks,
                                        uint8_t* out_codes,
                                        uint32_t offset,
                                        const uint32_t* indices,
                                        uint32_t n_rows,
                                        uint32_t pq_dim);
cudaError_t launch_pack_list_data_raw(cudaStream_t stream,
                                      uint32_t pq_bits,
                                      const uint8_t* in_codes,
                                      uint8_t* out_list_data,
                                      uint32_t n_chunks,
                                      uint32_t offset,
                                      const uint32_t* indices,
                                      uint32_t n_rows,
                                      uint32_t pq_dim);
cudaError_t launch_unpack_contiguous_list_data_raw(cudaStream_t stream,
                                                   uint32_t pq_bits,
                                                   const uint8_t* in_list_data,
                                                   uint32_t n_chunks,
                                                   uint8_t* out_codes,
                                                   uint32_t n_rows,
                                                   uint32_t pq_dim,
                                                   uint32_t bytes_per_vector,
                                                   uint32_t offset,
                                                   const uint32_t* indices);
cudaError_t launch_pack_contiguous_list_data_raw(cudaStream_t stream,
                                                 uint32_t pq_bits,
                                                 const uint8_t* in_codes,
                                                 uint8_t* out_list_data,
                                                 uint32_t n_chunks,
                                                 uint32_t n_rows,
                                                 uint32_t pq_dim,
                                                 uint32_t bytes_per_vector,
                                                 uint32_t offset,
                                                 const uint32_t* indices);
cudaError_t launch_process_and_fill_codes_i64_raw(cudaStream_t stream,
                                                  uint32_t pq_bits,
                                                  const float* new_data,
                                                  int64_t n_rows,
                                                  uint32_t pq_dim,
                                                  uint32_t pq_len,
                                                  int64_t src_offset,
                                                  const int64_t* src_indices,
                                                  const uint32_t* new_labels,
                                                  const uint32_t* list_sizes,
                                                  int64_t* const* inds_ptrs,
                                                  uint8_t* const* data_ptrs,
                                                  const float* pq_centers,
                                                  bool per_cluster,
                                                  bool is_flat);

void unpack_list_data(raft::device_matrix_view<uint8_t, uint32_t, raft::row_major> out_codes,
                      raft::device_mdspan<const uint8_t,
                                          list_spec_interleaved<uint32_t, uint32_t>::list_extents,
                                          raft::row_major> in_list_data,
                      std::variant<uint32_t, const uint32_t*> offset_or_indices,
                      uint32_t pq_bits,
                      cuda::stream_ref stream)
{
  RAFT_EXPECTS(
    pq_bits >= 4 && pq_bits <= 8, "Invalid pq_bits (%u), the value must be within [4, 8]", pq_bits);
  const uint32_t offset   = std::holds_alternative<uint32_t>(offset_or_indices)
                              ? std::get<uint32_t>(offset_or_indices)
                              : 0u;
  const uint32_t* indices = std::holds_alternative<const uint32_t*>(offset_or_indices)
                              ? std::get<const uint32_t*>(offset_or_indices)
                              : nullptr;
  RAFT_CUDA_TRY(launch_unpack_list_data_raw(stream.get(),
                                            pq_bits,
                                            in_list_data.data_handle(),
                                            in_list_data.extent(1),
                                            out_codes.data_handle(),
                                            offset,
                                            indices,
                                            out_codes.extent(0),
                                            out_codes.extent(1)));
}

void pack_list_data(raft::device_mdspan<uint8_t,
                                        list_spec_interleaved<uint32_t, uint32_t>::list_extents,
                                        raft::row_major> list_data,
                    raft::device_matrix_view<const uint8_t, uint32_t, raft::row_major> codes,
                    std::variant<uint32_t, const uint32_t*> offset_or_indices,
                    uint32_t pq_bits,
                    cuda::stream_ref stream)
{
  RAFT_EXPECTS(
    pq_bits >= 4 && pq_bits <= 8, "Invalid pq_bits (%u), the value must be within [4, 8]", pq_bits);
  const uint32_t offset   = std::holds_alternative<uint32_t>(offset_or_indices)
                              ? std::get<uint32_t>(offset_or_indices)
                              : 0u;
  const uint32_t* indices = std::holds_alternative<const uint32_t*>(offset_or_indices)
                              ? std::get<const uint32_t*>(offset_or_indices)
                              : nullptr;
  RAFT_CUDA_TRY(launch_pack_list_data_raw(stream.get(),
                                          pq_bits,
                                          codes.data_handle(),
                                          list_data.data_handle(),
                                          list_data.extent(1),
                                          offset,
                                          indices,
                                          codes.extent(0),
                                          codes.extent(1)));
}

void unpack_contiguous_list_data(
  uint8_t* codes,
  raft::device_mdspan<const uint8_t,
                      list_spec_interleaved<uint32_t, uint32_t>::list_extents,
                      raft::row_major> list_data,
  uint32_t n_rows,
  uint32_t pq_dim,
  std::variant<uint32_t, const uint32_t*> offset_or_indices,
  uint32_t pq_bits,
  cuda::stream_ref stream)
{
  RAFT_EXPECTS(
    pq_bits >= 4 && pq_bits <= 8, "Invalid pq_bits (%u), the value must be within [4, 8]", pq_bits);
  const uint32_t offset           = std::holds_alternative<uint32_t>(offset_or_indices)
                                      ? std::get<uint32_t>(offset_or_indices)
                                      : 0u;
  const uint32_t* indices         = std::holds_alternative<const uint32_t*>(offset_or_indices)
                                      ? std::get<const uint32_t*>(offset_or_indices)
                                      : nullptr;
  const uint32_t bytes_per_vector = (pq_dim * pq_bits + 7u) / 8u;
  RAFT_CUDA_TRY(launch_unpack_contiguous_list_data_raw(stream.get(),
                                                       pq_bits,
                                                       list_data.data_handle(),
                                                       list_data.extent(1),
                                                       codes,
                                                       n_rows,
                                                       pq_dim,
                                                       bytes_per_vector,
                                                       offset,
                                                       indices));
}

void pack_contiguous_list_data(
  raft::device_mdspan<uint8_t,
                      list_spec_interleaved<uint32_t, uint32_t>::list_extents,
                      raft::row_major> list_data,
  const uint8_t* codes,
  uint32_t n_rows,
  uint32_t pq_dim,
  std::variant<uint32_t, const uint32_t*> offset_or_indices,
  uint32_t pq_bits,
  cuda::stream_ref stream)
{
  RAFT_EXPECTS(
    pq_bits >= 4 && pq_bits <= 8, "Invalid pq_bits (%u), the value must be within [4, 8]", pq_bits);
  const uint32_t offset           = std::holds_alternative<uint32_t>(offset_or_indices)
                                      ? std::get<uint32_t>(offset_or_indices)
                                      : 0u;
  const uint32_t* indices         = std::holds_alternative<const uint32_t*>(offset_or_indices)
                                      ? std::get<const uint32_t*>(offset_or_indices)
                                      : nullptr;
  const uint32_t bytes_per_vector = (pq_dim * pq_bits + 7u) / 8u;
  RAFT_CUDA_TRY(launch_pack_contiguous_list_data_raw(stream.get(),
                                                     pq_bits,
                                                     codes,
                                                     list_data.data_handle(),
                                                     list_data.extent(1),
                                                     n_rows,
                                                     pq_dim,
                                                     bytes_per_vector,
                                                     offset,
                                                     indices));
}

template <>
void launch_process_and_fill_codes_kernel<int64_t>(
  raft::resources const& handle,
  index<int64_t>& index,
  raft::device_matrix_view<float, int64_t> new_vectors_residual,
  std::variant<int64_t, const int64_t*> src_offset_or_indices,
  const uint32_t* new_labels,
  int64_t n_rows)
{
  RAFT_EXPECTS(index.pq_bits() >= 4 && index.pq_bits() <= 8,
               "Invalid pq_bits (%u), the value must be within [4, 8]",
               index.pq_bits());
  const int64_t src_offset   = std::holds_alternative<int64_t>(src_offset_or_indices)
                                 ? std::get<int64_t>(src_offset_or_indices)
                                 : int64_t{0};
  const int64_t* src_indices = std::holds_alternative<const int64_t*>(src_offset_or_indices)
                                 ? std::get<const int64_t*>(src_offset_or_indices)
                                 : nullptr;
  const uint32_t pq_len      = index.pq_centers().extent(1);
  const uint32_t pq_dim      = static_cast<uint32_t>(new_vectors_residual.extent(1)) / pq_len;
  RAFT_CUDA_TRY(
    launch_process_and_fill_codes_i64_raw(raft::resource::get_cuda_stream(handle).get(),
                                          index.pq_bits(),
                                          new_vectors_residual.data_handle(),
                                          n_rows,
                                          pq_dim,
                                          pq_len,
                                          src_offset,
                                          src_indices,
                                          new_labels,
                                          index.list_sizes().data_handle(),
                                          index.inds_ptrs().data_handle(),
                                          index.data_ptrs().data_handle(),
                                          index.pq_centers().data_handle(),
                                          index.codebook_kind() == codebook_gen::PER_CLUSTER,
                                          index.codes_layout() == list_layout::FLAT));
}

}  // namespace cuvs::neighbors::ivf_pq::detail

namespace cuvs::neighbors::ivf_pq::detail {

cudaError_t launch_reconstruct_list_data_raw(cudaStream_t stream,
                                             uint32_t pq_bits,
                                             const float* pq_centers,
                                             const float* centers_rot,
                                             const uint8_t* in_list_data,
                                             uint32_t n_chunks,
                                             float* out_vectors,
                                             uint32_t offset,
                                             const uint32_t* indices,
                                             uint32_t n_rows,
                                             uint32_t pq_dim,
                                             uint32_t pq_len,
                                             uint32_t label,
                                             bool per_cluster);
cudaError_t launch_encode_list_data_interleaved_raw(cudaStream_t stream,
                                                    uint32_t pq_bits,
                                                    const float* pq_centers,
                                                    const float* in_vectors,
                                                    uint8_t* out_list_data,
                                                    uint32_t n_chunks,
                                                    uint32_t offset,
                                                    const uint32_t* indices,
                                                    uint32_t n_rows,
                                                    uint32_t pq_dim,
                                                    uint32_t pq_len,
                                                    uint32_t label,
                                                    bool per_cluster);
cudaError_t launch_encode_list_data_flat_raw(cudaStream_t stream,
                                             uint32_t pq_bits,
                                             const float* pq_centers,
                                             const float* in_vectors,
                                             uint8_t* out_flat_codes,
                                             uint32_t offset,
                                             const uint32_t* indices,
                                             uint32_t n_rows,
                                             uint32_t pq_dim,
                                             uint32_t pq_len,
                                             uint32_t bytes_per_vector,
                                             uint32_t label,
                                             bool per_cluster);
cudaError_t launch_transform_codes_i64_raw(cudaStream_t stream,
                                           uint32_t pq_bits,
                                           const float* dataset,
                                           const float* pq_centers,
                                           const uint32_t* labels,
                                           uint8_t* out_codes,
                                           int64_t n_rows,
                                           uint32_t pq_dim,
                                           uint32_t pq_len,
                                           int64_t out_codes_stride,
                                           bool per_cluster);

CUVS_EXPORT void launch_reconstruct_list_data_kernel(
  raft::resources const& res,
  uint32_t pq_bits,
  raft::device_matrix_view<float, uint32_t, raft::row_major> out_vectors,
  raft::device_mdspan<const uint8_t,
                      list_spec_interleaved<uint32_t, uint32_t>::list_extents,
                      raft::row_major> in_list_data,
  raft::device_mdspan<const float, raft::extent_3d<uint32_t>, raft::row_major> pq_centers,
  raft::device_matrix_view<const float, uint32_t, raft::row_major> centers_rot,
  codebook_gen codebook_kind,
  uint32_t cluster_ix,
  std::variant<uint32_t, const uint32_t*> offset_or_indices)
{
  RAFT_EXPECTS(
    pq_bits >= 4 && pq_bits <= 8, "Invalid pq_bits (%u), the value must be within [4, 8]", pq_bits);
  const uint32_t offset   = std::holds_alternative<uint32_t>(offset_or_indices)
                              ? std::get<uint32_t>(offset_or_indices)
                              : 0u;
  const uint32_t* indices = std::holds_alternative<const uint32_t*>(offset_or_indices)
                              ? std::get<const uint32_t*>(offset_or_indices)
                              : nullptr;
  const uint32_t pq_len   = pq_centers.extent(1);
  const uint32_t pq_dim   = out_vectors.extent(1) / pq_len;
  RAFT_CUDA_TRY(launch_reconstruct_list_data_raw(raft::resource::get_cuda_stream(res).get(),
                                                 pq_bits,
                                                 pq_centers.data_handle(),
                                                 centers_rot.data_handle(),
                                                 in_list_data.data_handle(),
                                                 in_list_data.extent(1),
                                                 out_vectors.data_handle(),
                                                 offset,
                                                 indices,
                                                 out_vectors.extent(0),
                                                 pq_dim,
                                                 pq_len,
                                                 cluster_ix,
                                                 codebook_kind == codebook_gen::PER_CLUSTER));
}

CUVS_EXPORT void launch_encode_list_data_flat_kernel(
  raft::resources const& res,
  uint32_t pq_bits,
  uint32_t pq_book_size,
  uint8_t* list_data,
  raft::device_matrix_view<const float, uint32_t, raft::row_major> new_vectors,
  raft::device_mdspan<const float, raft::extent_3d<uint32_t>, raft::row_major> pq_centers,
  codebook_gen codebook_kind,
  uint32_t cluster_ix,
  std::variant<uint32_t, const uint32_t*> offset_or_indices,
  uint32_t bytes_per_vector)
{
  (void)pq_book_size;
  RAFT_EXPECTS(
    pq_bits >= 4 && pq_bits <= 8, "Invalid pq_bits (%u), the value must be within [4, 8]", pq_bits);
  const uint32_t offset   = std::holds_alternative<uint32_t>(offset_or_indices)
                              ? std::get<uint32_t>(offset_or_indices)
                              : 0u;
  const uint32_t* indices = std::holds_alternative<const uint32_t*>(offset_or_indices)
                              ? std::get<const uint32_t*>(offset_or_indices)
                              : nullptr;
  const uint32_t pq_len   = pq_centers.extent(1);
  const uint32_t pq_dim   = new_vectors.extent(1) / pq_len;
  RAFT_CUDA_TRY(launch_encode_list_data_flat_raw(raft::resource::get_cuda_stream(res).get(),
                                                 pq_bits,
                                                 pq_centers.data_handle(),
                                                 new_vectors.data_handle(),
                                                 list_data,
                                                 offset,
                                                 indices,
                                                 new_vectors.extent(0),
                                                 pq_dim,
                                                 pq_len,
                                                 bytes_per_vector,
                                                 cluster_ix,
                                                 codebook_kind == codebook_gen::PER_CLUSTER));
}

CUVS_EXPORT void launch_encode_list_data_interleaved_kernel(
  raft::resources const& res,
  uint32_t pq_bits,
  uint32_t pq_book_size,
  raft::device_mdspan<uint8_t,
                      list_spec_interleaved<uint32_t, uint32_t>::list_extents,
                      raft::row_major> list_data,
  raft::device_matrix_view<const float, uint32_t, raft::row_major> new_vectors,
  raft::device_mdspan<const float, raft::extent_3d<uint32_t>, raft::row_major> pq_centers,
  codebook_gen codebook_kind,
  uint32_t cluster_ix,
  std::variant<uint32_t, const uint32_t*> offset_or_indices)
{
  (void)pq_book_size;
  RAFT_EXPECTS(
    pq_bits >= 4 && pq_bits <= 8, "Invalid pq_bits (%u), the value must be within [4, 8]", pq_bits);
  const uint32_t offset   = std::holds_alternative<uint32_t>(offset_or_indices)
                              ? std::get<uint32_t>(offset_or_indices)
                              : 0u;
  const uint32_t* indices = std::holds_alternative<const uint32_t*>(offset_or_indices)
                              ? std::get<const uint32_t*>(offset_or_indices)
                              : nullptr;
  const uint32_t pq_len   = pq_centers.extent(1);
  const uint32_t pq_dim   = new_vectors.extent(1) / pq_len;
  RAFT_CUDA_TRY(
    launch_encode_list_data_interleaved_raw(raft::resource::get_cuda_stream(res).get(),
                                            pq_bits,
                                            pq_centers.data_handle(),
                                            new_vectors.data_handle(),
                                            list_data.data_handle(),
                                            list_data.extent(1),
                                            offset,
                                            indices,
                                            new_vectors.extent(0),
                                            pq_dim,
                                            pq_len,
                                            cluster_ix,
                                            codebook_kind == codebook_gen::PER_CLUSTER));
}

template <typename IdxT>
CUVS_EXPORT void launch_transform_codes_kernel(
  raft::resources const& handle,
  uint32_t pq_bits,
  uint32_t pq_book_size,
  raft::device_matrix_view<float, IdxT> new_vectors_residual,
  raft::device_vector_view<uint32_t, IdxT> new_labels,
  raft::device_matrix_view<uint8_t, IdxT, raft::row_major> out_codes,
  raft::device_mdspan<const float, raft::extent_3d<uint32_t>, raft::row_major> pq_centers,
  codebook_gen codebook_kind)
{
  (void)pq_book_size;
  RAFT_EXPECTS(
    pq_bits >= 4 && pq_bits <= 8, "Invalid pq_bits (%u), the value must be within [4, 8]", pq_bits);
  const uint32_t pq_len = pq_centers.extent(1);
  const uint32_t pq_dim = static_cast<uint32_t>(new_vectors_residual.extent(1)) / pq_len;
  RAFT_CUDA_TRY(launch_transform_codes_i64_raw(raft::resource::get_cuda_stream(handle).get(),
                                               pq_bits,
                                               new_vectors_residual.data_handle(),
                                               pq_centers.data_handle(),
                                               new_labels.data_handle(),
                                               out_codes.data_handle(),
                                               static_cast<int64_t>(new_vectors_residual.extent(0)),
                                               pq_dim,
                                               pq_len,
                                               static_cast<int64_t>(out_codes.extent(1)),
                                               codebook_kind == codebook_gen::PER_CLUSTER));
}

template CUVS_EXPORT void launch_transform_codes_kernel<int64_t>(
  raft::resources const&,
  uint32_t,
  uint32_t,
  raft::device_matrix_view<float, int64_t>,
  raft::device_vector_view<uint32_t, int64_t>,
  raft::device_matrix_view<uint8_t, int64_t, raft::row_major>,
  raft::device_mdspan<const float, raft::extent_3d<uint32_t>, raft::row_major>,
  codebook_gen);

}  // namespace cuvs::neighbors::ivf_pq::detail

namespace cuvs::neighbors::ivf_pq::helpers {

namespace codepacker {

void unpack(raft::resources const& res,
            raft::device_mdspan<const uint8_t,
                                list_spec_interleaved<uint32_t, uint32_t>::list_extents,
                                raft::row_major> list_data,
            uint32_t pq_bits,
            uint32_t offset,
            raft::device_matrix_view<uint8_t, uint32_t, raft::row_major> codes)
{
  detail::unpack_list_data(codes, list_data, offset, pq_bits, raft::resource::get_cuda_stream(res));
}

void unpack_contiguous(raft::resources const& res,
                       raft::device_mdspan<const uint8_t,
                                           list_spec_interleaved<uint32_t, uint32_t>::list_extents,
                                           raft::row_major> list_data,
                       uint32_t pq_bits,
                       uint32_t offset,
                       uint32_t n_rows,
                       uint32_t pq_dim,
                       uint8_t* codes)
{
  detail::unpack_contiguous_list_data(
    codes, list_data, n_rows, pq_dim, offset, pq_bits, raft::resource::get_cuda_stream(res));
}
void pack(raft::resources const& res,
          raft::device_matrix_view<const uint8_t, uint32_t, raft::row_major> codes,
          uint32_t pq_bits,
          uint32_t offset,
          raft::device_mdspan<uint8_t,
                              list_spec_interleaved<uint32_t, uint32_t>::list_extents,
                              raft::row_major> list_data)
{
  detail::pack_list_data(list_data, codes, offset, pq_bits, raft::resource::get_cuda_stream(res));
}

void pack_contiguous(raft::resources const& res,
                     const uint8_t* codes,
                     uint32_t n_rows,
                     uint32_t pq_dim,
                     uint32_t pq_bits,
                     uint32_t offset,
                     raft::device_mdspan<uint8_t,
                                         list_spec_interleaved<uint32_t, uint32_t>::list_extents,
                                         raft::row_major> list_data)
{
  detail::pack_contiguous_list_data(
    list_data, codes, n_rows, pq_dim, offset, pq_bits, raft::resource::get_cuda_stream(res));
}

void pack_list_data(raft::resources const& res,
                    index<int64_t>* index,
                    raft::device_matrix_view<const uint8_t, uint32_t, raft::row_major> codes,
                    uint32_t label,
                    uint32_t offset)
{
  detail::pack_list_data(res, index, codes, label, offset);
}

void pack_contiguous_list_data(raft::resources const& res,
                               index<int64_t>* index,
                               uint8_t* codes,
                               uint32_t n_rows,
                               uint32_t label,
                               uint32_t offset)
{
  detail::pack_contiguous_list_data(res, index, codes, n_rows, label, offset);
}

void unpack_list_data(raft::resources const& res,
                      const index<int64_t>& index,
                      raft::device_matrix_view<uint8_t, uint32_t, raft::row_major> out_codes,
                      uint32_t label,
                      uint32_t offset)
{
  detail::unpack_list_data(res, index, out_codes, label, offset);
}

void unpack_list_data(raft::resources const& res,
                      const index<int64_t>& index,
                      raft::device_vector_view<const uint32_t> in_cluster_indices,
                      raft::device_matrix_view<uint8_t, uint32_t, raft::row_major> out_codes,
                      uint32_t label)
{
  detail::unpack_list_data<int64_t>(res, index, out_codes, label, in_cluster_indices.data_handle());
}

void unpack_contiguous_list_data(raft::resources const& res,
                                 const index<int64_t>& index,
                                 uint8_t* out_codes,
                                 uint32_t n_rows,
                                 uint32_t label,
                                 uint32_t offset)
{
  detail::unpack_contiguous_list_data(res, index, out_codes, n_rows, label, offset);
}

void reconstruct_list_data(raft::resources const& res,
                           const index<int64_t>& index,
                           raft::device_matrix_view<float, uint32_t, raft::row_major> out_vectors,
                           uint32_t label,
                           uint32_t offset)
{
  detail::reconstruct_list_data<float, int64_t>(res, index, out_vectors, label, offset);
}

void reconstruct_list_data(raft::resources const& res,
                           const index<int64_t>& index,
                           raft::device_matrix_view<int8_t, uint32_t, raft::row_major> out_vectors,
                           uint32_t label,
                           uint32_t offset)
{
  detail::reconstruct_list_data<int8_t, int64_t>(res, index, out_vectors, label, offset);
}
void reconstruct_list_data(raft::resources const& res,
                           const index<int64_t>& index,
                           raft::device_matrix_view<uint8_t, uint32_t, raft::row_major> out_vectors,
                           uint32_t label,
                           uint32_t offset)
{
  detail::reconstruct_list_data<uint8_t, int64_t>(res, index, out_vectors, label, offset);
}

void reconstruct_list_data(raft::resources const& res,
                           const index<int64_t>& index,
                           raft::device_vector_view<const uint32_t> in_cluster_indices,
                           raft::device_matrix_view<float, uint32_t, raft::row_major> out_vectors,
                           uint32_t label)
{
  detail::reconstruct_list_data<float, int64_t>(
    res, index, out_vectors, label, in_cluster_indices.data_handle());
}
void reconstruct_list_data(raft::resources const& res,
                           const index<int64_t>& index,
                           raft::device_vector_view<const uint32_t> in_cluster_indices,
                           raft::device_matrix_view<int8_t, uint32_t, raft::row_major> out_vectors,
                           uint32_t label)
{
  detail::reconstruct_list_data<int8_t, int64_t>(
    res, index, out_vectors, label, in_cluster_indices.data_handle());
}
void reconstruct_list_data(raft::resources const& res,
                           const index<int64_t>& index,
                           raft::device_vector_view<const uint32_t> in_cluster_indices,
                           raft::device_matrix_view<uint8_t, uint32_t, raft::row_major> out_vectors,
                           uint32_t label)
{
  detail::reconstruct_list_data<uint8_t, int64_t>(
    res, index, out_vectors, label, in_cluster_indices.data_handle());
}

void extend_list_with_codes(
  raft::resources const& res,
  index<int64_t>* index,
  raft::device_matrix_view<const uint8_t, uint32_t, raft::row_major> new_codes,
  raft::device_vector_view<const int64_t, uint32_t, raft::row_major> new_indices,
  uint32_t label)
{
  detail::extend_list_with_codes<int64_t>(res, index, new_codes, new_indices, label);
}

void extend_list_with_contiguous_codes(
  raft::resources const& res,
  index<int64_t>* index,
  raft::device_matrix_view<const uint8_t, uint32_t, raft::row_major> new_codes,
  raft::device_vector_view<const int64_t, uint32_t, raft::row_major> new_indices,
  uint32_t label)
{
  detail::extend_list_with_contiguous_codes<int64_t>(res, index, new_codes, new_indices, label);
}

void extend_list(raft::resources const& res,
                 index<int64_t>* index,
                 raft::device_matrix_view<const float, uint32_t, raft::row_major> new_vectors,
                 raft::device_vector_view<const int64_t, uint32_t, raft::row_major> new_indices,
                 uint32_t label)
{
  detail::extend_list<float, int64_t>(res, index, new_vectors, new_indices, label);
}
void extend_list(raft::resources const& res,
                 index<int64_t>* index,
                 raft::device_matrix_view<const int8_t, uint32_t, raft::row_major> new_vectors,
                 raft::device_vector_view<const int64_t, uint32_t, raft::row_major> new_indices,
                 uint32_t label)
{
  detail::extend_list<int8_t, int64_t>(res, index, new_vectors, new_indices, label);
}
void extend_list(raft::resources const& res,
                 index<int64_t>* index,
                 raft::device_matrix_view<const uint8_t, uint32_t, raft::row_major> new_vectors,
                 raft::device_vector_view<const int64_t, uint32_t, raft::row_major> new_indices,
                 uint32_t label)
{
  detail::extend_list<uint8_t, int64_t>(res, index, new_vectors, new_indices, label);
}

};  // namespace codepacker

}  // namespace cuvs::neighbors::ivf_pq::helpers

#include "../../util/kvikio_serialize.hpp"
#include "../../util/serialize_validation.hpp"
#include "../ivf_binary/ivf_binary_build.cuh"
#include "../ivf_binary/ivf_binary_search.cuh"
#include "../ivf_flat/ivf_flat_serialize.cuh"

#include <cuvs/neighbors/ivf_binary.hpp>

#include <raft/core/serialize.hpp>

namespace cuvs::neighbors::ivf_binary {
namespace {

// Serialization version of the index: the header, the quantizer and the centers, followed by
// the inverted lists in the IVF-Flat format.
constexpr int kSerializationVersion = 1;

void serialize_impl(raft::resources const& handle, std::ostream& os, const index<int64_t>& idx)
{
  raft::serialize_scalar(handle, os, kSerializationVersion);
  raft::serialize_scalar(handle, os, idx.dim());
  raft::serialize_scalar(handle, os, idx.n_lists());
  raft::serialize_scalar(handle, os, idx.adaptive_centers());
  raft::serialize_scalar(handle, os, idx.conservative_memory_allocation());
  // The zero threshold is implied by the dimension and has no stored thresholds
  const auto* threshold = std::get_if<1>(&idx.quantizer().value);
  raft::serialize_scalar(handle, os, int64_t{threshold != nullptr ? threshold->extent(0) : 0});
  if (threshold != nullptr) { cuvs::util::detail::serialize_mdspan(handle, os, threshold->view()); }
  cuvs::util::detail::serialize_mdspan(handle, os, idx.centers());
  if (idx.adaptive_centers()) {
    cuvs::util::detail::serialize_mdspan(handle, os, idx.center_counts());
  }
  ivf_flat::detail::serialize(handle, os, detail::index_access::lists(idx));
}

template <typename Input>
auto deserialize_impl(raft::resources const& handle, Input& input) -> index<int64_t>
{
  auto& is = cuvs::util::detail::input_stream(input);

  auto version = raft::deserialize_scalar<int>(handle, is);
  RAFT_EXPECTS(version == kSerializationVersion,
               "ivf_binary::deserialize: serialization version mismatch, expected %d, got %d",
               kSerializationVersion,
               version);
  auto dim         = raft::deserialize_scalar<uint32_t>(handle, is);
  auto n_lists     = raft::deserialize_scalar<uint32_t>(handle, is);
  bool adaptive    = raft::deserialize_scalar<bool>(handle, is);
  bool cma         = raft::deserialize_scalar<bool>(handle, is);
  auto n_threshold = raft::deserialize_scalar<int64_t>(handle, is);

  RAFT_EXPECTS(dim > 0 && n_lists > 0 && n_lists <= cuvs::util::kMaxIvfNLists,
               "ivf_binary::deserialize: invalid dimension %u or number of lists %u",
               dim,
               n_lists);
  RAFT_EXPECTS(n_threshold == 0 || n_threshold == static_cast<int64_t>(dim),
               "ivf_binary::deserialize: invalid threshold size %ld",
               static_cast<long>(n_threshold));

  index_params params;
  params.n_lists                        = n_lists;
  params.adaptive_centers               = adaptive;
  params.conservative_memory_allocation = cma;
  index<int64_t> idx(handle, params, dim);

  // The index is created with the zero-threshold quantizer of the given dimension
  if (n_threshold > 0) {
    auto thresholds = raft::make_device_vector<float, int64_t>(handle, n_threshold);
    cuvs::util::detail::deserialize_mdspan(handle, input, thresholds.view());
    detail::index_access::quantizer(idx) =
      cuvs::preprocessing::quantize::binary::quantizer<float>(std::move(thresholds));
  }
  cuvs::util::detail::deserialize_mdspan(handle, input, detail::index_access::centers(idx).view());
  if (adaptive) {
    cuvs::util::detail::deserialize_mdspan(
      handle, input, detail::index_access::center_counts(idx).view());
  }

  auto lists = ivf_flat::detail::deserialize_impl<uint8_t, int64_t>(handle, input);
  RAFT_EXPECTS(lists.n_lists() == n_lists && lists.dim() == idx.storage_dim() &&
                 lists.metric() == cuvs::distance::DistanceType::BitwiseHamming,
               "ivf_binary::deserialize: the lists do not match the index header");
  detail::index_access::lists(idx) = std::move(lists);
  return idx;
}

}  // namespace

auto build(raft::resources const& handle,
           const index_params& index_params,
           device_binary_dataset_view<float, int64_t> dataset) -> index<int64_t>
{
  return detail::build(handle, index_params, dataset);
}

void extend(raft::resources const& handle,
            device_binary_dataset_view<float, int64_t> new_vectors,
            std::optional<raft::device_vector_view<const int64_t, int64_t>> new_indices,
            index<int64_t>* index)
{
  detail::extend(handle, new_vectors, new_indices, index);
}

void search(raft::resources const& handle,
            const search_params& params,
            const index<int64_t>& index,
            raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter)
{
  detail::search(handle, params, index, queries, neighbors, distances, sample_filter);
}

void serialize(raft::resources const& handle, std::ostream& os, const index<int64_t>& index)
{
  serialize_impl(handle, os, index);
}

void serialize(raft::resources const& handle,
               const std::string& filename,
               const index<int64_t>& index)
{
  cuvs::util::kvikio_ofstream of(filename);
  serialize_impl(handle, of, index);
  of.close();
  if (!of) { RAFT_FAIL("Error writing output %s", filename.c_str()); }
}

void deserialize(raft::resources const& handle, std::istream& is, index<int64_t>* index)
{
  *index = deserialize_impl(handle, is);
}

void deserialize(raft::resources const& handle, const std::string& filename, index<int64_t>* index)
{
  cuvs::util::kvikio_file_reader reader(filename);
  *index = deserialize_impl(handle, reader);
}

}  // namespace cuvs::neighbors::ivf_binary
