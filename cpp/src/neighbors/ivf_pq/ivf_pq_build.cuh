/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../core/detail/shared_primitives.hpp"
#include "../../core/nvtx.hpp"
#include "../ivf_common.cuh"
#include "../ivf_list.cuh"
#include "../ivf_pq_impl.hpp"
#include "ivf_pq_contiguous_list_data.cuh"
#include "ivf_pq_list_data.hpp"
#include "ivf_pq_process_and_fill_codes.cuh"
#include <cuda/memory_resource>
#include <cuvs/core/export.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/ivf_pq.hpp>

#include "../detail/ann_utils.cuh"  // utils::mapping

#include <cuvs/cluster/kmeans.hpp>

#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/cuda_stream_pool.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/gemm.cuh>
#include <raft/random/rng_state.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <cuda/stream>
#include <rmm/device_uvector.hpp>

#include <cuda_fp16.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <variant>
#include <vector>

namespace cuvs::cluster::kmeans_balanced::helpers {
template <typename DataT,
          typename MathT,
          typename IndexT,
          typename LabelT,
          typename CounterT,
          typename MappingOpT>
void build_clusters(const raft::resources& handle,
                    const cuvs::cluster::kmeans::balanced_params& params,
                    raft::device_matrix_view<const DataT, IndexT> X,
                    raft::device_matrix_view<MathT, IndexT> centroids,
                    raft::device_vector_view<LabelT, IndexT> labels,
                    raft::device_vector_view<CounterT, IndexT> cluster_sizes,
                    MappingOpT mapping_op,
                    std::optional<raft::device_vector_view<const MathT>> X_norm = std::nullopt);

extern template void build_clusters<float,
                                    float,
                                    int64_t,
                                    uint32_t,
                                    uint32_t,
                                    cuvs::spatial::knn::detail::utils::mapping<float>>(
  const raft::resources& handle,
  const cuvs::cluster::kmeans::balanced_params& params,
  raft::device_matrix_view<const float, int64_t> X,
  raft::device_matrix_view<float, int64_t> centroids,
  raft::device_vector_view<uint32_t, int64_t> labels,
  raft::device_vector_view<uint32_t, int64_t> cluster_sizes,
  cuvs::spatial::knn::detail::utils::mapping<float> mapping_op,
  std::optional<raft::device_vector_view<const float>> X_norm);
}  // namespace cuvs::cluster::kmeans_balanced::helpers

namespace cuvs::neighbors::ivf_pq::detail {
using namespace cuvs::spatial::knn::detail;  // NOLINT

using internal_extents_t = int64_t;  // The default mdspan extent type used internally.

inline cuvs::distance::DistanceType coarse_clustering_metric(
  cuvs::distance::DistanceType metric) noexcept
{
  return metric == cuvs::distance::DistanceType::InnerProduct
           ? cuvs::distance::DistanceType::L2Expanded
           : metric;
}

CUVS_EXPORT void row_normalize_l2(raft::resources const& handle,
                                  float* data,
                                  int64_t n_rows,
                                  int64_t n_cols);

template <typename T>
CUVS_EXPORT void launch_convert_to_float(
  cuda::stream_ref stream, const T* in, float* out, size_t n, bool use_mapping);

template <typename T>
CUVS_EXPORT void launch_convert_from_float(cuda::stream_ref stream,
                                           const float* in,
                                           T* out,
                                           size_t n);

CUVS_EXPORT void launch_subtract_centers(cuda::stream_ref stream,
                                         float* tmp,
                                         const float* centers,
                                         uint32_t dim,
                                         uint32_t centers_ld,
                                         size_t n_rows,
                                         std::variant<uint32_t, const uint32_t*> labels);

template <typename T>
CUVS_EXPORT void launch_convert_and_subtract_centers(
  cuda::stream_ref stream,
  const T* in,
  float* out,
  const float* centers,
  uint32_t dim,
  uint32_t centers_ld,
  size_t n_rows,
  std::variant<uint32_t, const uint32_t*> labels);

CUVS_EXPORT void launch_gather_and_subtract_center_f32(cuda::stream_ref stream,
                                                       float* out,
                                                       const float* dataset,
                                                       const int64_t* row_ids,
                                                       const float* center,
                                                       int64_t n_rows,
                                                       uint32_t dim);

CUVS_EXPORT void launch_transpose_pq_centers(
  cuda::stream_ref stream, float* dst, const float* src, uint32_t d0, uint32_t d1, uint32_t d2);

CUVS_EXPORT void launch_copy_selected_f32(cuda::stream_ref stream,
                                          size_t n_rows,
                                          size_t n_cols,
                                          const float* src,
                                          const uint32_t* row_ids,
                                          size_t ld_src,
                                          float* dst,
                                          size_t ld_dst);

CUVS_EXPORT void launch_add_u32_inplace(cuda::stream_ref stream,
                                        uint32_t* dst,
                                        const uint32_t* addend,
                                        uint32_t n);

CUVS_EXPORT auto calculate_offsets_and_indices_i64(int64_t n_rows,
                                                   uint32_t n_lists,
                                                   const uint32_t* labels,
                                                   const uint32_t* cluster_sizes,
                                                   int64_t* cluster_offsets,
                                                   int64_t* data_indices,
                                                   cuda::stream_ref stream) -> uint32_t;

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
  std::variant<uint32_t, const uint32_t*> offset_or_indices);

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
  uint32_t bytes_per_vector);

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
  std::variant<uint32_t, const uint32_t*> offset_or_indices);

/**
 * @brief Compute residual vectors from the source dataset given by selected indices.
 *
 * The residual has the form `rotation_matrix %* (dataset[row_ids, :] - center)`
 *
 */
template <typename T, typename IdxT>
void select_residuals(raft::resources const& handle,
                      float* residuals,
                      IdxT n_rows,
                      uint32_t dim,
                      uint32_t rot_dim,
                      const float* rotation_matrix,  // [rot_dim, dim]
                      const float* center,           // [dim]
                      const T* dataset,              // [.., dim]
                      const IdxT* row_ids,           // [n_rows]
                      cuda::mr::device_resource_ref device_memory

)
{
  static_assert(std::is_same_v<T, float> && std::is_same_v<IdxT, int64_t>);
  auto stream = raft::resource::get_cuda_stream(handle);
  rmm::device_uvector<float> tmp(size_t(n_rows) * size_t(dim), stream, device_memory);
  launch_gather_and_subtract_center_f32(stream, tmp.data(), dataset, row_ids, center, n_rows, dim);

  float alpha = 1.0;
  float beta  = 0.0;
  raft::linalg::gemm(handle,
                     true,
                     false,
                     rot_dim,
                     n_rows,
                     dim,
                     &alpha,
                     rotation_matrix,
                     dim,
                     tmp.data(),
                     dim,
                     &beta,
                     residuals,
                     rot_dim,
                     stream.get());
}

/**
 * @brief Compute residual vectors from the source dataset given by selected indices.
 *
 * The residual has the form
 *  `rotation_matrix %* (dataset[:, :] - centers[labels[:], 0:dim])`
 *
 * For cosine metric, normalizes the data after type conversion before computing residuals.
 */
void finalize_flat_residuals(
  raft::resources const& handle,
  float* residuals,
  float* tmp,
  size_t n_rows,
  raft::device_matrix_view<const float, uint32_t, raft::row_major> rotation_matrix,
  raft::device_matrix_view<const float, uint32_t, raft::row_major> centers,
  std::variant<uint32_t, const uint32_t*> labels,
  cuvs::distance::DistanceType metric,
  bool subtract_centers = true);

auto sample_train_indices(raft::resources const& res,
                          raft::random::RngState random_state,
                          int64_t n_rows_input,
                          int64_t n_samples) -> raft::device_vector<int64_t, int64_t>;

template <typename T>
void sample_dataset_rows(raft::resources const& res,
                         raft::random::RngState random_state,
                         const T* input,
                         int64_t ld,
                         int64_t n_rows_input,
                         raft::device_matrix_view<T, int64_t> output)
{
  int64_t n_dim      = output.extent(1);
  int64_t n_samples  = output.extent(0);
  auto train_indices = sample_train_indices(res, random_state, n_rows_input, n_samples);

  auto gather_from_host = [&](const T* host_ptr) {
    auto stream = raft::resource::get_cuda_stream(res);
    std::vector<int64_t> h_indices(static_cast<size_t>(n_samples));
    raft::update_host(h_indices.data(), train_indices.data_handle(), n_samples, stream);
    raft::resource::sync_stream(res);
    std::vector<T> h_out(static_cast<size_t>(n_samples) * static_cast<size_t>(n_dim));
    const size_t row_bytes = static_cast<size_t>(n_dim) * sizeof(T);
    for (int64_t i = 0; i < n_samples; ++i) {
      std::memcpy(h_out.data() + static_cast<size_t>(i) * n_dim,
                  host_ptr + static_cast<size_t>(h_indices[i]) * static_cast<size_t>(ld),
                  row_bytes);
    }
    raft::update_device(output.data_handle(), h_out.data(), h_out.size(), stream);
    raft::resource::sync_stream(res);
  };

  cudaPointerAttributes attr;
  RAFT_CUDA_TRY(cudaPointerGetAttributes(&attr, input));
  if (attr.hostPointer != nullptr) {
    gather_from_host(reinterpret_cast<const T*>(attr.hostPointer));
  } else if (attr.devicePointer != nullptr) {
    const T* ptr = reinterpret_cast<const T*>(attr.devicePointer);
    auto dataset =
      raft::make_device_strided_matrix_view<const T, int64_t>(ptr, n_rows_input, n_dim, ld);
    cuvs::core::detail::gather_rows_device(
      res, dataset, raft::make_const_mdspan(train_indices.view()), output);
  } else {
    gather_from_host(input);
  }
}

template <typename T, typename IdxT>
void flat_compute_residuals(
  raft::resources const& handle,
  float* residuals,  // [n_rows, rot_dim]
  IdxT n_rows,
  raft::device_matrix_view<const float, uint32_t, raft::row_major>
    rotation_matrix,                                                         // [rot_dim, dim]
  raft::device_matrix_view<const float, uint32_t, raft::row_major> centers,  // [n_lists, dim_ext]
  const T* dataset,                                                          // [n_rows, dim]
  std::variant<uint32_t, const uint32_t*> labels,                            // [n_rows]
  cuda::mr::device_resource_ref device_memory,
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded)
{
  auto stream = raft::resource::get_cuda_stream(handle);
  auto dim    = rotation_matrix.extent(1);
  rmm::device_uvector<float> tmp(
    static_cast<size_t>(n_rows) * static_cast<size_t>(dim), stream, device_memory);
  if (metric == cuvs::distance::DistanceType::CosineExpanded) {
    launch_convert_to_float<T>(stream, dataset, tmp.data(), tmp.size(), false);
    finalize_flat_residuals(handle,
                            residuals,
                            tmp.data(),
                            size_t(n_rows),
                            rotation_matrix,
                            centers,
                            labels,
                            metric,
                            true);
  } else {
    launch_convert_and_subtract_centers<T>(stream,
                                           dataset,
                                           tmp.data(),
                                           centers.data_handle(),
                                           dim,
                                           centers.extent(1),
                                           size_t(n_rows),
                                           labels);
    finalize_flat_residuals(handle,
                            residuals,
                            tmp.data(),
                            size_t(n_rows),
                            rotation_matrix,
                            centers,
                            labels,
                            metric,
                            false);
  }
}

/**
 * @brief Calculate cluster offsets and arrange data indices into clusters.
 *
 * @param n_rows
 * @param n_lists
 * @param[in] labels output of k-means prediction [n_rows]
 * @param[in] cluster_sizes [n_lists]
 * @param[out] cluster_offsets [n_lists+1]
 * @param[out] data_indices [n_rows]
 *
 * @return size of the largest cluster
 */
template <typename IdxT>
auto calculate_offsets_and_indices(IdxT n_rows,
                                   uint32_t n_lists,
                                   const uint32_t* labels,
                                   const uint32_t* cluster_sizes,
                                   IdxT* cluster_offsets,
                                   IdxT* data_indices,
                                   cuda::stream_ref stream) -> uint32_t
{
  static_assert(std::is_same_v<IdxT, int64_t>);
  return calculate_offsets_and_indices_i64(
    n_rows, n_lists, labels, cluster_sizes, cluster_offsets, data_indices, stream);
}

void pad_centers_with_norms(raft::resources const& res,
                            const float* centers,
                            uint32_t n_lists,
                            uint32_t dim,
                            uint32_t dim_ext,
                            float* padded_centers);

template <typename IdxT>
void set_centers(raft::resources const& handle,
                 owning_impl<IdxT>* index,
                 const float* cluster_centers)
{
  pad_centers_with_norms(handle,
                         cluster_centers,
                         index->n_lists(),
                         index->dim(),
                         index->dim_ext(),
                         index->centers().data_handle());

  cuvs::neighbors::ivf_pq::helpers::rotate_padded_centers(
    handle, index->centers(), index->rotation_matrix(), index->centers_rot());
}

template <typename IdxT>
void transpose_pq_centers(const raft::resources& handle,
                          owning_impl<IdxT>* impl,
                          const float* pq_centers_source)
{
  auto extents = impl->pq_centers().extents();
  static_assert(extents.rank() == 3);
  launch_transpose_pq_centers(raft::resource::get_cuda_stream(handle),
                              impl->pq_centers().data_handle(),
                              pq_centers_source,
                              extents.extent(0),
                              extents.extent(1),
                              extents.extent(2));
}

inline constexpr uint32_t kBatchedPqKmeansMaxDim     = 16;
inline constexpr size_t kBatchedPqKmeansMaxSmemBytes = 36864;

inline auto can_use_batched_pq_kmeans(uint32_t n_problems,
                                      uint32_t max_n_rows,
                                      uint32_t pq_book_size,
                                      uint32_t pq_len) noexcept -> bool
{
  if (n_problems == 0 || pq_book_size == 0 || pq_book_size > 256 || pq_len == 0 ||
      pq_len > kBatchedPqKmeansMaxDim) {
    return false;
  }
  const size_t smem_bytes =
    (2 * static_cast<size_t>(pq_book_size) * static_cast<size_t>(pq_len) + pq_book_size) *
    sizeof(float);
  if (smem_bytes > kBatchedPqKmeansMaxSmemBytes) { return false; }
  return n_problems >= 16 || max_n_rows <= 16384;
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
                                                   uint32_t j0);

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
                                          uint32_t kmeans_n_iters);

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
                                                     uint32_t dim_ext);

template <typename IdxT>
void train_per_subset(raft::resources const& handle,
                      owning_impl<IdxT>* impl,
                      size_t n_rows,
                      const float* trainset,   // [n_rows, dim]
                      const uint32_t* labels,  // [n_rows]
                      uint32_t kmeans_n_iters,
                      uint32_t max_train_points_per_pq_code,
                      bool is_identity_rotation = false)
{
  auto stream        = raft::resource::get_cuda_stream(handle);
  auto device_memory = raft::resource::get_workspace_resource_ref(handle);

  // Subsampling the train set for codebook generation based on max_train_points_per_pq_code.
  size_t big_enough = max_train_points_per_pq_code * size_t(impl->pq_book_size());
  auto pq_n_rows    = uint32_t(std::min(big_enough, n_rows));

  const bool use_batched =
    pq_n_rows >= impl->pq_book_size() &&
    can_use_batched_pq_kmeans(impl->pq_dim(), pq_n_rows, impl->pq_book_size(), impl->pq_len());

  constexpr size_t kTargetSubspaceBatchBytes = size_t{32} << 20;
  const size_t free_ws                       = raft::resource::get_workspace_free_bytes(handle);
  const size_t budget = std::min(kTargetSubspaceBatchBytes, std::max<size_t>(free_ws / 4, 1));
  const size_t bytes_per_subspace =
    static_cast<size_t>(pq_n_rows) *
    ((is_identity_rotation ? size_t{1} : size_t{2}) * impl->pq_len() * sizeof(float) +
     (use_batched ? sizeof(uint32_t) : size_t{0}));
  const uint32_t max_batch_subspaces = std::clamp<uint32_t>(
    static_cast<uint32_t>(budget / std::max<size_t>(bytes_per_subspace, 1)), 1u, impl->pq_dim());

  rmm::device_uvector<float> sub_trainsets(
    static_cast<size_t>(max_batch_subspaces) * pq_n_rows * impl->pq_len(), stream, device_memory);
  rmm::device_uvector<float> rot_chunk(
    is_identity_rotation ? size_t{0}
                         : static_cast<size_t>(pq_n_rows) * max_batch_subspaces * impl->pq_len(),
    stream,
    device_memory);
  rmm::device_uvector<uint32_t> sub_labels(use_batched
                                             ? static_cast<size_t>(max_batch_subspaces) * pq_n_rows
                                             : static_cast<size_t>(pq_n_rows),
                                           stream,
                                           device_memory);
  rmm::device_uvector<float> pq_centers_tmp(
    use_batched ? size_t{0} : impl->pq_centers().size(), stream, device_memory);
  rmm::device_uvector<uint32_t> pq_cluster_sizes(
    use_batched ? size_t{0} : static_cast<size_t>(impl->pq_book_size()), stream, device_memory);

  cuvs::cluster::kmeans::balanced_params kmeans_params;
  kmeans_params.n_iters = kmeans_n_iters;
  kmeans_params.metric  = cuvs::distance::DistanceType::L2Expanded;
  // Preserve the historical donor selection behavior for IVF-PQ recall stability.
  kmeans_params.donor_selection         = cuvs::cluster::kmeans::balanced_donor_selection::Random;
  kmeans_params.balance_lower_tolerance = 0.25f;
  kmeans_params.balance_upper_tolerance = 4.0f;
  kmeans_params.centroid_offset         = 0.05f;

  for (uint32_t j0 = 0; j0 < impl->pq_dim(); j0 += max_batch_subspaces) {
    const uint32_t n_subspaces = std::min(max_batch_subspaces, impl->pq_dim() - j0);
    const uint32_t chunk_cols  = n_subspaces * impl->pq_len();
    raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> pq_per_subspace_scope(
      "ivf_pq::build::per_subspace[%u..%u)", j0, j0 + n_subspaces);

    const float* rot_src = trainset;
    uint32_t src_stride  = impl->dim();
    uint32_t src_col_off = j0 * impl->pq_len();
    if (!is_identity_rotation) {
      float alpha = 1.0f;
      float beta  = 0.0f;
      raft::linalg::gemm(handle,
                         true,
                         false,
                         chunk_cols,
                         pq_n_rows,
                         impl->dim(),
                         &alpha,
                         impl->rotation_matrix().data_handle() +
                           static_cast<size_t>(impl->dim()) * impl->pq_len() * j0,
                         impl->dim(),
                         trainset,
                         impl->dim(),
                         &beta,
                         rot_chunk.data(),
                         chunk_cols,
                         stream.get());
      rot_src     = rot_chunk.data();
      src_stride  = chunk_cols;
      src_col_off = 0;
    }

    launch_extract_subspace_residuals(handle,
                                      rot_src,
                                      impl->centers_rot().data_handle(),
                                      labels,
                                      sub_trainsets.data(),
                                      n_subspaces,
                                      pq_n_rows,
                                      impl->pq_len(),
                                      src_stride,
                                      src_col_off,
                                      impl->rot_dim(),
                                      j0);

    if (use_batched) {
      launch_batched_pq_kmeans(handle,
                               sub_trainsets.data(),
                               sub_labels.data(),
                               impl->pq_centers().data_handle() +
                                 static_cast<size_t>(j0) * impl->pq_len() * impl->pq_book_size(),
                               n_subspaces,
                               pq_n_rows,
                               nullptr,
                               nullptr,
                               nullptr,
                               impl->pq_book_size(),
                               impl->pq_len(),
                               kmeans_n_iters);
    } else {
      for (uint32_t b = 0; b < n_subspaces; ++b) {
        const uint32_t j       = j0 + b;
        auto sub_trainset_view = raft::make_device_matrix_view<const float, internal_extents_t>(
          sub_trainsets.data() + static_cast<size_t>(b) * pq_n_rows * impl->pq_len(),
          pq_n_rows,
          impl->pq_len());
        auto centers_tmp_view = raft::make_device_matrix_view<float, internal_extents_t>(
          pq_centers_tmp.data() + static_cast<size_t>(impl->pq_book_size()) * impl->pq_len() * j,
          impl->pq_book_size(),
          impl->pq_len());
        auto sub_labels_view =
          raft::make_device_vector_view<uint32_t, internal_extents_t>(sub_labels.data(), pq_n_rows);
        auto cluster_sizes_view = raft::make_device_vector_view<uint32_t, internal_extents_t>(
          pq_cluster_sizes.data(), impl->pq_book_size());
        cuvs::cluster::kmeans_balanced::helpers::build_clusters(handle,
                                                                kmeans_params,
                                                                sub_trainset_view,
                                                                centers_tmp_view,
                                                                sub_labels_view,
                                                                cluster_sizes_view,
                                                                utils::mapping<float>{});
      }
    }
  }
  if (!use_batched) { transpose_pq_centers(handle, impl, pq_centers_tmp.data()); }
}

template <typename IdxT>
void train_per_cluster(raft::resources const& handle,
                       owning_impl<IdxT>* impl,
                       size_t n_rows,
                       const float* trainset,   // [n_rows, dim]
                       const uint32_t* labels,  // [n_rows]
                       uint32_t kmeans_n_iters,
                       uint32_t max_train_points_per_pq_code,
                       bool is_identity_rotation = false)
{
  auto stream        = raft::resource::get_cuda_stream(handle);
  auto device_memory = raft::resource::get_workspace_resource_ref(handle);
  rmm::device_uvector<uint32_t> cluster_sizes(impl->n_lists(), stream, device_memory);
  rmm::device_uvector<IdxT> indices_buf(n_rows, stream, device_memory);
  rmm::device_uvector<IdxT> offsets_buf(impl->n_lists() + 1, stream, device_memory);

  cuvs::core::detail::histogram_auto_u32(stream.get(),
                                         reinterpret_cast<int32_t*>(cluster_sizes.data()),
                                         static_cast<int64_t>(impl->n_lists()),
                                         labels,
                                         static_cast<int64_t>(n_rows),
                                         1);

  auto cluster_offsets      = offsets_buf.data();
  auto indices              = indices_buf.data();
  uint32_t max_cluster_size = calculate_offsets_and_indices(
    IdxT(n_rows), impl->n_lists(), labels, cluster_sizes.data(), cluster_offsets, indices, stream);

  // The loop below reads the per-cluster sizes and offsets on the host
  std::vector<uint32_t> cluster_sizes_host(impl->n_lists());
  std::vector<IdxT> cluster_offsets_host(impl->n_lists());
  raft::update_host(cluster_sizes_host.data(), cluster_sizes.data(), impl->n_lists(), stream);
  raft::update_host(cluster_offsets_host.data(), cluster_offsets, impl->n_lists(), stream);
  raft::resource::sync_stream(handle);

  const size_t big_enough =
    max_train_points_per_pq_code * std::max<size_t>(impl->pq_book_size(), impl->pq_dim());
  uint32_t n_nonempty      = 0;
  uint32_t min_pq_n_rows   = std::numeric_limits<uint32_t>::max();
  uint32_t max_pq_n_rows   = 0;
  uint32_t max_vecs_needed = 0;
  for (uint32_t l = 0; l < impl->n_lists(); l++) {
    const uint32_t cs = cluster_sizes_host[l];
    if (cs == 0) { continue; }
    const uint32_t pq_n_rows =
      static_cast<uint32_t>(std::min(big_enough, static_cast<size_t>(cs) * impl->pq_dim()));
    const uint32_t vecs_needed = raft::div_rounding_up_safe<uint32_t>(pq_n_rows, impl->pq_dim());
    ++n_nonempty;
    min_pq_n_rows   = std::min(min_pq_n_rows, pq_n_rows);
    max_pq_n_rows   = std::max(max_pq_n_rows, pq_n_rows);
    max_vecs_needed = std::max(max_vecs_needed, vecs_needed);
  }

  const bool use_batched =
    n_nonempty > 0 && min_pq_n_rows >= impl->pq_book_size() &&
    can_use_batched_pq_kmeans(n_nonempty, max_pq_n_rows, impl->pq_book_size(), impl->pq_len());

  if (use_batched) {
    constexpr size_t kTargetClusterBatchBytes = size_t{32} << 20;
    const size_t free_ws                      = raft::resource::get_workspace_free_bytes(handle);
    const size_t budget = std::min(kTargetClusterBatchBytes, std::max<size_t>(free_ws / 4, 1));
    const size_t bytes_per_vec =
      (static_cast<size_t>(impl->dim()) + (is_identity_rotation ? size_t{0} : impl->rot_dim())) *
        sizeof(float) +
      static_cast<size_t>(impl->pq_dim()) * sizeof(uint32_t);
    const uint32_t max_batch_vecs = std::max<uint32_t>(
      max_vecs_needed, static_cast<uint32_t>(budget / std::max<size_t>(bytes_per_vec, 1)));

    std::vector<IdxT> h_src_offsets;
    std::vector<uint32_t> h_dst_offsets;
    std::vector<uint32_t> h_vec_counts;
    std::vector<uint32_t> h_cluster_ids;
    std::vector<size_t> h_row_offsets;
    std::vector<uint32_t> h_row_counts;
    h_src_offsets.reserve(n_nonempty);
    h_dst_offsets.reserve(n_nonempty);
    h_vec_counts.reserve(n_nonempty);
    h_cluster_ids.reserve(n_nonempty);
    h_row_offsets.reserve(n_nonempty);
    h_row_counts.reserve(n_nonempty);

    struct cluster_batch {
      uint32_t start;
      uint32_t count;
      uint32_t total_vecs;
    };
    std::vector<cluster_batch> batches;
    uint32_t cur_start       = 0;
    uint32_t cur_vecs        = 0;
    uint32_t peak_batch_vecs = 0;

    for (uint32_t l = 0; l < impl->n_lists(); l++) {
      const uint32_t cs = cluster_sizes_host[l];
      if (cs == 0) { continue; }
      const uint32_t pq_n_rows =
        static_cast<uint32_t>(std::min(big_enough, static_cast<size_t>(cs) * impl->pq_dim()));
      const uint32_t vecs_needed = raft::div_rounding_up_safe<uint32_t>(pq_n_rows, impl->pq_dim());
      const uint32_t cur_idx     = static_cast<uint32_t>(h_cluster_ids.size());
      if (cur_idx > cur_start && cur_vecs + vecs_needed > max_batch_vecs) {
        batches.push_back({cur_start, cur_idx - cur_start, cur_vecs});
        peak_batch_vecs = std::max(peak_batch_vecs, cur_vecs);
        cur_start       = cur_idx;
        cur_vecs        = 0;
      }
      h_src_offsets.push_back(cluster_offsets_host[l]);
      h_dst_offsets.push_back(cur_vecs);
      h_vec_counts.push_back(vecs_needed);
      h_cluster_ids.push_back(l);
      h_row_offsets.push_back(static_cast<size_t>(cur_vecs) * impl->pq_dim());
      h_row_counts.push_back(pq_n_rows);
      cur_vecs += vecs_needed;
    }
    if (h_cluster_ids.size() > cur_start) {
      batches.push_back(
        {cur_start, static_cast<uint32_t>(h_cluster_ids.size()) - cur_start, cur_vecs});
      peak_batch_vecs = std::max(peak_batch_vecs, cur_vecs);
    }

    rmm::device_uvector<IdxT> d_src_offsets(n_nonempty, stream, device_memory);
    rmm::device_uvector<uint32_t> d_dst_offsets(n_nonempty, stream, device_memory);
    rmm::device_uvector<uint32_t> d_vec_counts(n_nonempty, stream, device_memory);
    rmm::device_uvector<uint32_t> d_cluster_ids(n_nonempty, stream, device_memory);
    rmm::device_uvector<size_t> d_row_offsets(n_nonempty, stream, device_memory);
    rmm::device_uvector<uint32_t> d_row_counts(n_nonempty, stream, device_memory);
    raft::update_device(d_src_offsets.data(), h_src_offsets.data(), n_nonempty, stream);
    raft::update_device(d_dst_offsets.data(), h_dst_offsets.data(), n_nonempty, stream);
    raft::update_device(d_vec_counts.data(), h_vec_counts.data(), n_nonempty, stream);
    raft::update_device(d_cluster_ids.data(), h_cluster_ids.data(), n_nonempty, stream);
    raft::update_device(d_row_offsets.data(), h_row_offsets.data(), n_nonempty, stream);
    raft::update_device(d_row_counts.data(), h_row_counts.data(), n_nonempty, stream);
    // Sync before host metadata vectors go out of scope (stream is already idle after host read).
    raft::resource::sync_stream(handle);

    rmm::device_uvector<float> tmp_batch(
      static_cast<size_t>(peak_batch_vecs) * impl->dim(), stream, device_memory);
    rmm::device_uvector<float> rot_batch(
      is_identity_rotation ? size_t{0} : static_cast<size_t>(peak_batch_vecs) * impl->rot_dim(),
      stream,
      device_memory);
    rmm::device_uvector<uint32_t> pq_labels(
      static_cast<size_t>(peak_batch_vecs) * impl->pq_dim(), stream, device_memory);

    for (const auto& batch : batches) {
      raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> pq_per_cluster_scope(
        "ivf_pq::build::per_cluster_batch(count = %u, vecs = %u)", batch.count, batch.total_vecs);
      static_assert(std::is_same_v<IdxT, int64_t>);
      launch_gather_cluster_residuals_i64(stream,
                                          trainset,
                                          impl->centers().data_handle(),
                                          indices,
                                          d_src_offsets.data() + batch.start,
                                          d_dst_offsets.data() + batch.start,
                                          d_vec_counts.data() + batch.start,
                                          d_cluster_ids.data() + batch.start,
                                          tmp_batch.data(),
                                          batch.count,
                                          impl->dim(),
                                          impl->dim_ext());

      const float* rot_ptr = tmp_batch.data();
      if (!is_identity_rotation) {
        float alpha = 1.0f;
        float beta  = 0.0f;
        raft::linalg::gemm(handle,
                           true,
                           false,
                           impl->rot_dim(),
                           batch.total_vecs,
                           impl->dim(),
                           &alpha,
                           impl->rotation_matrix().data_handle(),
                           impl->dim(),
                           tmp_batch.data(),
                           impl->dim(),
                           &beta,
                           rot_batch.data(),
                           impl->rot_dim(),
                           stream.get());
        rot_ptr = rot_batch.data();
      }

      launch_batched_pq_kmeans(handle,
                               rot_ptr,
                               pq_labels.data(),
                               impl->pq_centers().data_handle(),
                               batch.count,
                               0u,
                               d_row_offsets.data() + batch.start,
                               d_row_counts.data() + batch.start,
                               d_cluster_ids.data() + batch.start,
                               impl->pq_book_size(),
                               impl->pq_len(),
                               kmeans_n_iters);
    }
    return;
  }

  rmm::device_uvector<float> pq_centers_tmp(impl->pq_centers().size(), stream, device_memory);
  rmm::device_uvector<uint32_t> pq_labels(
    size_t(max_cluster_size) * size_t(impl->pq_dim()), stream, device_memory);
  rmm::device_uvector<uint32_t> pq_cluster_sizes(impl->pq_book_size(), stream, device_memory);
  rmm::device_uvector<float> rot_vectors(
    size_t(max_cluster_size) * size_t(impl->rot_dim()), stream, device_memory);

  for (uint32_t l = 0; l < impl->n_lists(); l++) {
    auto cluster_size = cluster_sizes_host[l];
    if (cluster_size == 0) continue;
    raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> pq_per_cluster_scope(
      "ivf_pq::build::per_cluster[%u](size = %u)", l, cluster_size);

    select_residuals(handle,
                     rot_vectors.data(),
                     IdxT(cluster_size),
                     impl->dim(),
                     impl->rot_dim(),
                     impl->rotation_matrix().data_handle(),
                     impl->centers().data_handle() + size_t(l) * size_t(impl->dim_ext()),
                     trainset,
                     indices + cluster_offsets_host[l],
                     device_memory);

    // limit the cluster size to bound the training time based on max_train_points_per_pq_code
    // If pq_book_size is less than pq_dim, use max_train_points_per_pq_code per pq_dim instead
    // [sic] we interpret the data as pq_len-dimensional
    size_t available_rows = size_t(cluster_size) * size_t(impl->pq_dim());
    auto pq_n_rows        = uint32_t(std::min(big_enough, available_rows));
    // train PQ codebook for this cluster
    auto rot_vectors_view = raft::make_device_matrix_view<const float, internal_extents_t>(
      rot_vectors.data(), pq_n_rows, impl->pq_len());
    auto centers_tmp_view = raft::make_device_matrix_view<float, internal_extents_t>(
      pq_centers_tmp.data() + static_cast<size_t>(impl->pq_book_size()) *
                                static_cast<size_t>(impl->pq_len()) * static_cast<size_t>(l),
      impl->pq_book_size(),
      impl->pq_len());
    auto pq_labels_view =
      raft::make_device_vector_view<uint32_t, internal_extents_t>(pq_labels.data(), pq_n_rows);
    auto pq_cluster_sizes_view = raft::make_device_vector_view<uint32_t, internal_extents_t>(
      pq_cluster_sizes.data(), impl->pq_book_size());
    cuvs::cluster::kmeans::balanced_params kmeans_params;
    kmeans_params.n_iters = kmeans_n_iters;
    kmeans_params.metric  = cuvs::distance::DistanceType::L2Expanded;
    // Preserve the historical donor selection behavior for IVF-PQ recall stability.
    kmeans_params.donor_selection         = cuvs::cluster::kmeans::balanced_donor_selection::Random;
    kmeans_params.balance_lower_tolerance = 0.25f;
    kmeans_params.balance_upper_tolerance = 4.0f;
    kmeans_params.centroid_offset         = 0.05f;
    RAFT_LOG_DEBUG("tolerance: %f, %f, centroid_offset: %f",
                   kmeans_params.balance_lower_tolerance,
                   kmeans_params.balance_upper_tolerance,
                   kmeans_params.centroid_offset);
    cuvs::cluster::kmeans_balanced::helpers::build_clusters(handle,
                                                            kmeans_params,
                                                            rot_vectors_view,
                                                            centers_tmp_view,
                                                            pq_labels_view,
                                                            pq_cluster_sizes_view,
                                                            utils::mapping<float>{});
  }
  transpose_pq_centers(handle, impl, pq_centers_tmp.data());
}

/** A consumer for the `run_on_list` and `run_on_vector` that approximates the original input data.
 */
/** Decode the list data; see the public interface for the api and usage. */
template <typename T, typename IdxT>
void reconstruct_list_data(raft::resources const& res,
                           const index<IdxT>& index,
                           raft::device_matrix_view<T, uint32_t, raft::row_major> out_vectors,
                           uint32_t label,
                           std::variant<uint32_t, const uint32_t*> offset_or_indices)
{
  auto n_rows = out_vectors.extent(0);
  if (n_rows == 0) { return; }
  // Currently only supports interleaved layout
  RAFT_EXPECTS(index.codes_layout() == list_layout::INTERLEAVED,
               "reconstruct_list_data currently only supports INTERLEAVED layout");
  auto& list_data_base_ptr = index.lists()[label];
  auto typed_list = std::static_pointer_cast<const list_data_interleaved<IdxT>>(list_data_base_ptr);
  if (std::holds_alternative<uint32_t>(offset_or_indices)) {
    auto n_skip = std::get<uint32_t>(offset_or_indices);
    // sic! I'm using the upper bound `list.size` instead of exact `list_sizes(label)`
    // to avoid an extra device-host data raft::copy and the stream sync.
    RAFT_EXPECTS(n_skip + n_rows <= typed_list->size.load(),
                 "offset + output size must be not bigger than the cluster size.");
  }

  auto tmp =
    raft::make_device_mdarray<float>(res,
                                     raft::resource::get_workspace_resource_ref(res),
                                     raft::make_extents<uint32_t>(n_rows, index.rot_dim()));

  launch_reconstruct_list_data_kernel(res,
                                      index.pq_bits(),
                                      tmp.view(),
                                      typed_list->data.view(),
                                      index.pq_centers(),
                                      index.centers_rot(),
                                      index.codebook_kind(),
                                      label,
                                      offset_or_indices);

  float* out_float_ptr = nullptr;
  rmm::device_uvector<float> out_float_buf(
    0, raft::resource::get_cuda_stream(res), raft::resource::get_workspace_resource_ref(res));
  if constexpr (std::is_same_v<T, float>) {
    out_float_ptr = out_vectors.data_handle();
  } else {
    out_float_buf.resize(size_t{n_rows} * size_t{index.dim()},
                         raft::resource::get_cuda_stream(res));
    out_float_ptr = out_float_buf.data();
  }
  // Rotate the results back to the original space
  float alpha = 1.0;
  float beta  = 0.0;
  raft::linalg::gemm(res,
                     false,
                     false,
                     index.dim(),
                     n_rows,
                     index.rot_dim(),
                     &alpha,
                     index.rotation_matrix().data_handle(),
                     index.dim(),
                     tmp.data_handle(),
                     index.rot_dim(),
                     &beta,
                     out_float_ptr,
                     index.dim(),
                     raft::resource::get_cuda_stream(res).get());
  // Transform the data to the original type, if necessary
  if constexpr (!std::is_same_v<T, float>) {
    launch_convert_from_float<T>(raft::resource::get_cuda_stream(res),
                                 out_float_ptr,
                                 out_vectors.data_handle(),
                                 size_t{n_rows} * size_t{index.dim()});
  }
}

template <typename T, typename IdxT>
void encode_list_data(raft::resources const& res,
                      index<IdxT>* index,
                      raft::device_matrix_view<const T, uint32_t, raft::row_major> new_vectors,
                      uint32_t label,
                      std::variant<uint32_t, const uint32_t*> offset_or_indices)
{
  auto n_rows = new_vectors.extent(0);
  if (n_rows == 0) { return; }

  auto mr = raft::resource::get_workspace_resource_ref(res);

  auto new_vectors_residual = raft::make_device_mdarray<float>(
    res, mr, raft::make_extents<uint32_t>(n_rows, index->rot_dim()));

  flat_compute_residuals<T, uint32_t>(res,
                                      new_vectors_residual.data_handle(),
                                      n_rows,
                                      index->rotation_matrix(),
                                      index->centers(),
                                      new_vectors.data_handle(),
                                      label,
                                      mr,
                                      index->metric());

  if (index->codes_layout() == list_layout::FLAT) {
    const uint32_t bytes_per_vector =
      raft::div_rounding_up_safe(index->pq_dim() * index->pq_bits(), 8u);
    launch_encode_list_data_flat_kernel(res,
                                        index->pq_bits(),
                                        index->pq_book_size(),
                                        index->lists()[label]->data_ptr(),
                                        new_vectors_residual.view(),
                                        index->pq_centers(),
                                        index->codebook_kind(),
                                        label,
                                        offset_or_indices,
                                        bytes_per_vector);
  } else {
    auto typed_list = std::static_pointer_cast<list_data_interleaved<IdxT>>(index->lists()[label]);
    launch_encode_list_data_interleaved_kernel(res,
                                               index->pq_bits(),
                                               index->pq_book_size(),
                                               typed_list->data.view(),
                                               new_vectors_residual.view(),
                                               index->pq_centers(),
                                               index->codebook_kind(),
                                               label,
                                               offset_or_indices);
  }
}

/**
 * Assuming the index already has some data and allocated the space for more, write more data in it.
 * There must be enough free space in `pq_dataset()` and `indices()`, as computed using
 * `list_offsets()` and `list_sizes()`.
 *
 * NB: Since the pq_dataset is stored in the interleaved blocked format (see ivf_pq_types.hpp), one
 * cannot just concatenate the old and the new codes; the positions for the codes are determined the
 * same way as in the ivfpq_compute_similarity_kernel (see ivf_pq_search.cuh).
 *
 * @tparam T
 * @tparam IdxT
 *
 * @param handle
 * @param index
 * @param[in] new_vectors
 *    a pointer to a row-major device array [index.dim(), n_rows];
 * @param[in] src_offset_or_indices
 *    references for the new data:
 *      either a starting index for the auto-indexing
 *      or a pointer to a device array of explicit indices [n_rows];
 * @param[in] new_labels
 *    cluster ids (first-level quantization) - a device array [n_rows];
 * @param n_rows
 *    the number of records to write in.
 * @param mr
 *    a memory resource to use for device allocations
 */
template <typename T, typename IdxT>
void process_and_fill_codes(raft::resources const& handle,
                            index<IdxT>& index,
                            const T* new_vectors,
                            std::variant<IdxT, const IdxT*> src_offset_or_indices,
                            const uint32_t* new_labels,
                            IdxT n_rows,
                            cuda::mr::device_resource_ref mr)
{
  auto new_vectors_residual =
    raft::make_device_mdarray<float>(handle, mr, raft::make_extents<IdxT>(n_rows, index.rot_dim()));

  flat_compute_residuals<T, IdxT>(handle,
                                  new_vectors_residual.data_handle(),
                                  n_rows,
                                  index.rotation_matrix(),
                                  index.centers(),
                                  new_vectors,
                                  new_labels,
                                  mr,
                                  index.metric());

  launch_process_and_fill_codes_kernel(
    handle, index, new_vectors_residual.view(), src_offset_or_indices, new_labels, n_rows);
}

/**
 * Helper function: allocate enough space in the list, compute the offset, at which to start
 * writing, and fill-in indices.
 *
 * @return offset for writing the data
 */
template <typename IdxT>
auto extend_list_prepare(
  raft::resources const& res,
  index<IdxT>* index,
  raft::device_vector_view<const IdxT, uint32_t, raft::row_major> new_indices,
  uint32_t label) -> uint32_t
{
  uint32_t n_rows = new_indices.extent(0);
  uint32_t offset;
  // Allocate the lists to fit the new data
  raft::copy(res,
             raft::make_host_scalar_view(&offset),
             raft::make_device_scalar_view(index->list_sizes().data_handle() + label));
  raft::resource::sync_stream(res);
  uint32_t new_size = offset + n_rows;
  raft::copy(res,
             raft::make_device_scalar_view(index->list_sizes().data_handle() + label),
             raft::make_host_scalar_view(&new_size));
  auto& list_data_base_ptr = index->lists()[label];
  if (index->codes_layout() == list_layout::FLAT) {
    auto spec = list_spec_flat<uint32_t, IdxT>{
      index->pq_bits(), index->pq_dim(), index->conservative_memory_allocation()};
    cuvs::neighbors::ivf_pq::helpers::resize_list(res, list_data_base_ptr, spec, new_size, offset);
  } else {
    auto spec = list_spec_interleaved<uint32_t, IdxT>{
      index->pq_bits(), index->pq_dim(), index->conservative_memory_allocation()};
    cuvs::neighbors::ivf_pq::helpers::resize_list(res, list_data_base_ptr, spec, new_size, offset);
  }
  raft::copy(res,
             raft::make_device_vector_view<IdxT, uint32_t>(
               list_data_base_ptr->indices_ptr() + offset, n_rows),
             new_indices);
  return offset;
}

/**
 * Extend one list of the index in-place, by the list label, skipping the classification and
 * encoding steps.
 * See the public interface for the api and usage.
 */
template <typename IdxT>
void extend_list_with_codes(
  raft::resources const& res,
  index<IdxT>* index,
  raft::device_matrix_view<const uint8_t, uint32_t, raft::row_major> new_codes,
  raft::device_vector_view<const IdxT, uint32_t, raft::row_major> new_indices,
  uint32_t label)
{
  // Allocate memory and write indices
  auto offset = extend_list_prepare(res, index, new_indices, label);
  // Pack the data
  pack_list_data(res, index, new_codes, label, offset);
  // Update the pointers and the sizes
  cuvs::neighbors::ivf_pq::helpers::recompute_internal_state(res, index);
}

/**
 * Extend one list of the index in-place, by the list label, skipping the classification and
 * encoding steps. Uses contiguous/packed codes format.
 * See the public interface for the api and usage.
 */
template <typename IdxT>
void extend_list_with_contiguous_codes(
  raft::resources const& res,
  index<IdxT>* index,
  raft::device_matrix_view<const uint8_t, uint32_t, raft::row_major> new_codes,
  raft::device_vector_view<const IdxT, uint32_t, raft::row_major> new_indices,
  uint32_t label)
{
  uint32_t n_rows = new_indices.extent(0);
  auto offset     = extend_list_prepare(res, index, new_indices, label);
  pack_contiguous_list_data(res, index, new_codes.data_handle(), n_rows, label, offset);
  cuvs::neighbors::ivf_pq::helpers::recompute_internal_state(res, index);
}

/**
 * Extend one list of the index in-place, by the list label, skipping the classification step.
 * See the public interface for the api and usage.
 */
template <typename T, typename IdxT>
void extend_list(raft::resources const& res,
                 index<IdxT>* index,
                 raft::device_matrix_view<const T, uint32_t, raft::row_major> new_vectors,
                 raft::device_vector_view<const IdxT, uint32_t, raft::row_major> new_indices,
                 uint32_t label)
{
  // Allocate memory and write indices
  auto offset = extend_list_prepare(res, index, new_indices, label);
  // Encode the data
  encode_list_data<T, IdxT>(res, index, new_vectors, label, offset);
  // Update the pointers and the sizes
  cuvs::neighbors::ivf_pq::helpers::recompute_internal_state(res, index);
}

/**
 * Remove all data from a single list.
 * See the public interface for the api and usage.
 */
template <typename IdxT>
void erase_list(raft::resources const& res, index<IdxT>* index, uint32_t label)
{
  uint32_t zero = 0;
  raft::copy(res,
             raft::make_device_scalar_view(index->list_sizes().data_handle() + label),
             raft::make_host_scalar_view(&zero));
  index->lists()[label].reset();
  ivf::detail::recompute_internal_state(res, *index);
}

/** raft::copy the state of an index into a new index, but share the list data among the two. */
template <typename IdxT>
auto clone(const raft::resources& res, const index<IdxT>& source) -> index<IdxT>
{
  // Create owning_impl directly to get mutable access for copying
  auto impl = std::make_unique<owning_impl<IdxT>>(res,
                                                  source.metric(),
                                                  source.codebook_kind(),
                                                  source.n_lists(),
                                                  source.dim(),
                                                  source.pq_bits(),
                                                  source.pq_dim(),
                                                  source.conservative_memory_allocation(),
                                                  source.codes_layout());

  // Copy the independent parts using mutable accessors
  raft::copy(res, impl->list_sizes(), source.list_sizes());
  raft::copy(res, impl->rotation_matrix(), source.rotation_matrix());
  raft::copy(res, impl->pq_centers(), source.pq_centers());
  raft::copy(res, impl->centers(), source.centers());
  raft::copy(res, impl->centers_rot(), source.centers_rot());

  // raft::copy shared pointers
  impl->lists() = source.lists();

  // Wrap in index and recompute internal state
  index<IdxT> target(std::move(impl));
  ivf::detail::recompute_internal_state(res, target);

  return target;
}

extern template auto clone<int64_t>(const raft::resources& res, const index<int64_t>& source)
  -> index<int64_t>;

template <typename IdxT>
void resize_lists_for_extend(raft::resources const& handle,
                             index<IdxT>* index,
                             const uint32_t* new_data_labels,
                             IdxT n_rows,
                             cuda::mr::device_resource_ref device_memory)
{
  auto stream           = raft::resource::get_cuda_stream(handle);
  const auto n_clusters = index->n_lists();
  auto list_sizes       = index->list_sizes().data_handle();
  // store the current cluster sizes, because we'll need them later
  rmm::device_uvector<uint32_t> orig_list_sizes(n_clusters, stream, device_memory);
  raft::copy(handle,
             raft::make_device_vector_view(orig_list_sizes.data(), n_clusters),
             raft::make_device_vector_view<const uint32_t>(list_sizes, n_clusters));

  // Get the combined cluster sizes
  cuvs::core::detail::histogram_auto_u32(stream.get(),
                                         reinterpret_cast<int32_t*>(list_sizes),
                                         static_cast<int64_t>(n_clusters),
                                         new_data_labels,
                                         static_cast<int64_t>(n_rows),
                                         1);
  launch_add_u32_inplace(stream, list_sizes, orig_list_sizes.data(), n_clusters);

  // Allocate the lists to fit the new data
  {
    std::vector<uint32_t> new_cluster_sizes(n_clusters);
    std::vector<uint32_t> old_cluster_sizes(n_clusters);
    raft::copy(handle,
               raft::make_host_vector_view(new_cluster_sizes.data(), n_clusters),
               raft::make_device_vector_view<const uint32_t>(list_sizes, n_clusters));
    raft::copy(handle,
               raft::make_host_vector_view(old_cluster_sizes.data(), n_clusters),
               raft::make_device_vector_view<const uint32_t>(orig_list_sizes.data(), n_clusters));
    raft::resource::sync_stream(handle);
    if (index->codes_layout() == list_layout::FLAT) {
      auto spec = list_spec_flat<uint32_t, IdxT>{
        index->pq_bits(), index->pq_dim(), index->conservative_memory_allocation()};
      for (uint32_t label = 0; label < n_clusters; label++) {
        cuvs::neighbors::ivf_pq::helpers::resize_list(
          handle, index->lists()[label], spec, new_cluster_sizes[label], old_cluster_sizes[label]);
      }
    } else {
      auto spec = list_spec_interleaved<uint32_t, IdxT>{
        index->pq_bits(), index->pq_dim(), index->conservative_memory_allocation()};
      for (uint32_t label = 0; label < n_clusters; label++) {
        cuvs::neighbors::ivf_pq::helpers::resize_list(
          handle, index->lists()[label], spec, new_cluster_sizes[label], old_cluster_sizes[label]);
      }
    }
  }

  // Update the pointers and the sizes
  ivf::detail::recompute_internal_state(handle, *index);

  // Recover old cluster sizes: they are used as counters in the fill-codes kernel
  raft::copy(handle,
             raft::make_device_vector_view(list_sizes, n_clusters),
             raft::make_device_vector_view<const uint32_t>(orig_list_sizes.data(), n_clusters));
}

extern template void resize_lists_for_extend<int64_t>(raft::resources const& handle,
                                                      index<int64_t>* index,
                                                      const uint32_t* new_data_labels,
                                                      int64_t n_rows,
                                                      cuda::mr::device_resource_ref device_memory);

/**
 * Extend the index in-place.
 * See cuvs::spatial::knn::ivf_pq::extend docs.
 */
template <typename T, typename IdxT>
void extend(raft::resources const& handle,
            index<IdxT>* index,
            const T* new_vectors,
            const IdxT* new_indices,
            IdxT n_rows)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "ivf_pq::extend(%zu, %u)", size_t(n_rows), index->dim());

  auto stream           = raft::resource::get_cuda_stream(handle);
  const auto n_clusters = index->n_lists();

  RAFT_EXPECTS(new_indices != nullptr || index->size() == 0,
               "You must pass data indices when the index is non-empty.");

  static_assert(std::is_same_v<T, float> || std::is_same_v<T, half> || std::is_same_v<T, uint8_t> ||
                  std::is_same_v<T, int8_t>,
                "Unsupported data type");

  cuda::mr::device_resource_ref device_memory = raft::resource::get_workspace_resource_ref(handle);
  cuda::mr::device_resource_ref large_memory =
    raft::resource::get_large_workspace_resource_ref(handle);

  // Try to allocate an index with the same parameters and the projected new size
  // (which can be slightly larger than index->size() + n_rows, due to padding for interleaved).
  // If this fails, the index would be too big to fit in the device anyway.
  std::optional<list_data_interleaved<IdxT, size_t>> placeholder_list_interleaved;
  std::optional<raft::device_matrix<uint8_t, IdxT, raft::row_major>> placeholder_list_flat;
  if (index->codes_layout() == list_layout::FLAT) {
    auto spec = list_spec_flat<uint32_t, IdxT>{
      index->pq_bits(), index->pq_dim(), index->conservative_memory_allocation()};
    placeholder_list_flat.emplace(raft::make_device_matrix<uint8_t, IdxT>(
      handle, n_rows, static_cast<IdxT>(spec.bytes_per_vector())));
  } else {
    auto spec = list_spec_interleaved<uint32_t, IdxT>{
      index->pq_bits(), index->pq_dim(), index->conservative_memory_allocation()};
    placeholder_list_interleaved.emplace(
      handle,
      list_spec_interleaved<size_t, IdxT>{spec},
      n_rows + (kIndexGroupSize - 1) * std::min<IdxT>(n_clusters, n_rows));
  }

  // Available device memory
  size_t free_mem = raft::resource::get_workspace_free_bytes(handle);

  // We try to use the workspace memory by default here.
  // If the workspace limit is too small, we change the resource for batch data to the
  // `large_workspace_resource`, which does not have the explicit allocation limit. The user may opt
  // to populate the `large_workspace_resource` memory resource with managed memory for easier
  // scaling.
  cuda::mr::device_resource_ref labels_mr  = device_memory;
  cuda::mr::device_resource_ref batches_mr = device_memory;
  if (n_rows * (index->dim() * sizeof(T) + index->pq_dim() + sizeof(IdxT) + sizeof(uint32_t)) >
      free_mem) {
    labels_mr = large_memory;
  }
  // Allocate a buffer for the new labels (classifying the new data)
  rmm::device_uvector<uint32_t> new_data_labels(n_rows, stream, labels_mr);
  free_mem = raft::resource::get_workspace_free_bytes(handle);

  // Calculate the batch size for the input data if it's not accessible directly from the device
  constexpr size_t kReasonableMaxBatchSize = 65536;
  size_t max_batch_size                    = std::min<size_t>(n_rows, kReasonableMaxBatchSize);
  {
    size_t size_factor = 0;
    // we'll use two temporary buffers for converted inputs when computing the codes.
    size_factor += (index->dim() + index->rot_dim()) * sizeof(float);
    // ...and another buffer for indices
    size_factor += sizeof(IdxT);
    // if the input data is not accessible on device, we'd need a buffer for it.
    switch (utils::check_pointer_residency(new_vectors)) {
      case utils::pointer_residency::device_only:
      case utils::pointer_residency::host_and_device: break;
      default: size_factor += index->dim() * sizeof(T);
    }
    // the same with indices
    if (new_indices != nullptr) {
      switch (utils::check_pointer_residency(new_indices)) {
        case utils::pointer_residency::device_only:
        case utils::pointer_residency::host_and_device: break;
        default: size_factor += sizeof(IdxT);
      }
    }
    // make the batch size fit into the remaining memory
    while (size_factor * max_batch_size > free_mem && max_batch_size > 128) {
      max_batch_size >>= 1;
    }
    if (size_factor * max_batch_size > free_mem) {
      // if that still doesn't fit, resort to the UVM
      batches_mr     = large_memory;
      max_batch_size = kReasonableMaxBatchSize;
    } else {
      // If we're keeping the batches in device memory, update the available mem tracker.
      free_mem -= size_factor * max_batch_size;
    }
  }

  // Determine if a stream pool exist and make sure there is at least one stream in it so we
  // could use the stream for kernel/copy overlapping by enabling prefetch.
  auto copy_stream = raft::resource::get_cuda_stream(handle);  // Using the main stream by default
  bool enable_prefetch = false;
  if (handle.has_resource_factory(raft::resource::resource_type::CUDA_STREAM_POOL)) {
    if (raft::resource::get_stream_pool_size(handle) >= 1) {
      enable_prefetch = true;
      copy_stream     = raft::resource::get_stream_from_stream_pool(handle);
    }
  }
  // Predict the cluster labels for the new data, in batches if necessary
  auto vec_batches = utils::make_batch_load_iterator<T>(handle,
                                                        new_vectors,
                                                        n_rows,
                                                        index->dim(),
                                                        max_batch_size,
                                                        copy_stream,
                                                        device_memory,
                                                        enable_prefetch);
  // Release the placeholder memory, because we don't intend to allocate any more long-living
  // temporary buffers before we allocate the index data.
  // This memory could potentially speed up UVM accesses, if any.
  placeholder_list_interleaved.reset();
  placeholder_list_flat.reset();
  {
    // The cluster centers in the index are stored padded, which is not acceptable by
    // the kmeans_balanced::predict. Thus, we need the restructuring raft::copy.
    rmm::device_uvector<float> cluster_centers(
      size_t(n_clusters) * size_t(index->dim()), stream, device_memory);
    raft::copy_matrix(cluster_centers.data(),
                      index->dim(),
                      index->centers().data_handle(),
                      index->dim_ext(),
                      index->dim(),
                      n_clusters,
                      stream);
    vec_batches.prefetch_next_batch();
    for (const auto& batch : vec_batches) {
      auto batch_data_view = raft::make_device_matrix_view<const T, internal_extents_t>(
        batch.data(), batch.size(), index->dim());
      auto batch_labels_view = raft::make_device_vector_view<uint32_t, internal_extents_t>(
        new_data_labels.data() + batch.offset(), batch.size());
      auto centers_view = raft::make_device_matrix_view<const float, internal_extents_t>(
        cluster_centers.data(), n_clusters, index->dim());
      cuvs::cluster::kmeans::balanced_params kmeans_params;
      kmeans_params.metric = coarse_clustering_metric(index->metric());
      cuvs::cluster::kmeans::predict(
        handle, kmeans_params, batch_data_view, centers_view, batch_labels_view);
      vec_batches.prefetch_next_batch();
      // User needs to make sure kernel finishes its work before we overwrite batch in the next
      // iteration if different streams are used for kernel and copy.
      raft::resource::sync_stream(handle);
    }
  }

  resize_lists_for_extend<IdxT>(handle, index, new_data_labels.data(), n_rows, device_memory);

  // By this point, the index state is updated and valid except it doesn't contain the new data
  // Fill the extended index with the new data (possibly, in batches)
  auto idx_batches = utils::make_batch_load_iterator<IdxT>(
    handle, new_indices, n_rows, IdxT{1}, max_batch_size, stream, batches_mr);
  vec_batches.reset();
  vec_batches.prefetch_next_batch();
  for (const auto& vec_batch : vec_batches) {
    const auto& idx_batch = *idx_batches++;
    process_and_fill_codes(handle,
                           *index,
                           vec_batch.data(),
                           new_indices != nullptr
                             ? std::variant<IdxT, const IdxT*>(idx_batch.data())
                             : std::variant<IdxT, const IdxT*>(IdxT(idx_batch.offset())),
                           new_data_labels.data() + vec_batch.offset(),
                           IdxT(vec_batch.size()),
                           batches_mr);
    vec_batches.prefetch_next_batch();
    // User needs to make sure kernel finishes its work before we overwrite batch in the next
    // iteration if different streams are used for kernel and copy.
    raft::resource::sync_stream(handle);
  }
}

/**
 * Create a new index that contains more data.
 * See cuvs::spatial::knn::ivf_pq::extend docs.
 */
template <typename T, typename IdxT>
auto extend(raft::resources const& handle,
            const index<IdxT>& orig_index,
            const T* new_vectors,
            const IdxT* new_indices,
            IdxT n_rows) -> index<IdxT>
{
  auto ext_index = clone(handle, orig_index);
  detail::extend(handle, &ext_index, new_vectors, new_indices, n_rows);
  return ext_index;
}

template <typename IdxT>
void train_index_from_float_trainset(raft::resources const& handle,
                                     const index_params& params,
                                     owning_impl<IdxT>* impl,
                                     raft::device_matrix_view<float, int64_t> trainset,
                                     cuda::mr::device_resource_ref device_memory,
                                     cuda::mr::device_resource_ref big_memory_resource)
{
  auto stream         = raft::resource::get_cuda_stream(handle);
  size_t n_rows_train = trainset.extent(0);

  // NB: here cluster_centers is used as if it is [n_clusters, data_dim] not [n_clusters,
  // dim_ext]!
  rmm::device_uvector<float> cluster_centers_buf(
    impl->n_lists() * impl->dim(), stream, device_memory);
  auto cluster_centers = cluster_centers_buf.data();

  // Train balanced hierarchical kmeans clustering
  auto trainset_const_view = raft::make_const_mdspan(trainset);
  auto centers_view        = raft::make_device_matrix_view<float, internal_extents_t>(
    cluster_centers, impl->n_lists(), impl->dim());
  cuvs::cluster::kmeans::balanced_params kmeans_params;
  kmeans_params.n_iters = params.kmeans_n_iters;
  kmeans_params.metric  = coarse_clustering_metric(impl->metric());
  // Use the default SizeSorted donor selection to prioritize balanced coarse partitions.
  if (impl->metric() == distance::DistanceType::CosineExpanded) {
    row_normalize_l2(handle, trainset.data_handle(), trainset.extent(0), trainset.extent(1));
  }
  cuvs::cluster::kmeans::fit(handle, kmeans_params, trainset_const_view, centers_view);

  // Trainset labels are needed for training PQ codebooks
  rmm::device_uvector<uint32_t> labels(n_rows_train, stream, big_memory_resource);
  auto centers_const_view = raft::make_device_matrix_view<const float, internal_extents_t>(
    cluster_centers, impl->n_lists(), impl->dim());
  if (impl->metric() == distance::DistanceType::CosineExpanded) {
    row_normalize_l2(
      handle, centers_view.data_handle(), centers_view.extent(0), centers_view.extent(1));
  }
  auto labels_view =
    raft::make_device_vector_view<uint32_t, internal_extents_t>(labels.data(), n_rows_train);
  cuvs::cluster::kmeans::predict(
    handle, kmeans_params, trainset_const_view, centers_const_view, labels_view);

  // Make rotation matrix
  helpers::make_rotation_matrix(handle, impl->rotation_matrix(), params.force_random_rotation);
  const bool is_identity_rotation =
    !params.force_random_rotation && (impl->rot_dim() == impl->dim());

  set_centers(handle, impl, cluster_centers);

  // Train PQ codebooks
  switch (impl->codebook_kind()) {
    case codebook_gen::PER_SUBSPACE:
      train_per_subset(handle,
                       impl,
                       n_rows_train,
                       trainset.data_handle(),
                       labels.data(),
                       params.kmeans_n_iters,
                       params.max_train_points_per_pq_code,
                       is_identity_rotation);
      break;
    case codebook_gen::PER_CLUSTER:
      train_per_cluster(handle,
                        impl,
                        n_rows_train,
                        trainset.data_handle(),
                        labels.data(),
                        params.kmeans_n_iters,
                        params.max_train_points_per_pq_code,
                        is_identity_rotation);
      break;
    default: RAFT_FAIL("Unreachable code");
  }
}

extern template void train_index_from_float_trainset<int64_t>(
  raft::resources const& handle,
  const index_params& params,
  owning_impl<int64_t>* impl,
  raft::device_matrix_view<float, int64_t> trainset,
  cuda::mr::device_resource_ref device_memory,
  cuda::mr::device_resource_ref big_memory_resource);

template <typename T, typename IdxT, typename accessor>
auto build(raft::resources const& handle,
           const index_params& params,
           raft::mdspan<const T, raft::matrix_extent<IdxT>, raft::row_major, accessor> dataset)
  -> index<IdxT>
{
  IdxT n_rows = dataset.extent(0);
  IdxT dim    = dataset.extent(1);
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "ivf_pq::build(%zu, %u)", size_t(n_rows), dim);
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, half> || std::is_same_v<T, uint8_t> ||
                  std::is_same_v<T, int8_t>,
                "Unsupported data type");

  RAFT_EXPECTS(n_rows > 0 && dim > 0, "empty dataset");
  RAFT_EXPECTS(n_rows >= params.n_lists, "number of rows can't be less than n_lists");

  auto impl = std::make_unique<cuvs::neighbors::ivf_pq::owning_impl<IdxT>>(
    handle,
    params.metric,
    params.codebook_kind,
    params.n_lists,
    dim,
    params.pq_bits,
    params.pq_dim == 0 ? index<IdxT>::calculate_pq_dim(dim) : params.pq_dim,
    params.conservative_memory_allocation,
    params.codes_layout);

  auto stream = raft::resource::get_cuda_stream(handle);
  utils::memzero(
    impl->accum_sorted_sizes().data_handle(), impl->accum_sorted_sizes().size(), stream);
  utils::memzero(impl->list_sizes().data_handle(), impl->list_sizes().size(), stream);
  utils::memzero(impl->data_ptrs().data_handle(), impl->data_ptrs().size(), stream);
  utils::memzero(impl->inds_ptrs().data_handle(), impl->inds_ptrs().size(), stream);

  {
    raft::random::RngState random_state{137};
    auto trainset_ratio = std::max<size_t>(
      1,
      size_t(n_rows) / std::max<size_t>(params.kmeans_trainset_fraction * n_rows, impl->n_lists()));
    size_t n_rows_train = n_rows / trainset_ratio;

    cuda::mr::device_resource_ref device_memory =
      raft::resource::get_workspace_resource_ref(handle);

    // If the trainset is small enough to comfortably fit into device memory, put it there.
    // Otherwise, use the managed memory.
    constexpr size_t kTolerableRatio = 4;
    cuda::mr::device_resource_ref big_memory_resource =
      raft::resource::get_large_workspace_resource_ref(handle);
    if (sizeof(float) * n_rows_train * impl->dim() * kTolerableRatio <
        raft::resource::get_workspace_free_bytes(handle)) {
      big_memory_resource = device_memory;
    }

    // Besides just sampling, we transform the input dataset into floats to make it easier
    // to use gemm operations from cublas.
    auto trainset = raft::make_device_mdarray<float>(
      handle, big_memory_resource, raft::make_extents<int64_t>(0, 0));
    try {
      trainset = raft::make_device_mdarray<float>(
        handle, big_memory_resource, raft::make_extents<int64_t>(n_rows_train, dim));
    } catch (raft::logic_error& e) {
      RAFT_LOG_ERROR(
        "Insufficient memory for kmeans training set allocation. Please decrease "
        "kmeans_trainset_fraction, or set large_workspace_resource appropriately.");
      throw;
    }
    // TODO: a proper sampling
    if constexpr (std::is_same_v<T, float>) {
      sample_dataset_rows<T>(
        handle, random_state, dataset.data_handle(), dataset.stride(0), n_rows, trainset.view());
    } else {
      raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
        "   ivf_pq::build(%zu, %zu)/sample rows with tmp trainset (%zu rows).",
        size_t(n_rows),
        size_t(dim),
        size_t(n_rows_train));

      // TODO(tfeher): Enable codebook generation with any type T, and then remove trainset tmp.
      auto trainset_tmp = raft::make_device_mdarray<T>(
        handle, big_memory_resource, raft::make_extents<int64_t>(n_rows_train, dim));

      sample_dataset_rows<T>(handle,
                             random_state,
                             dataset.data_handle(),
                             dataset.stride(0),
                             n_rows,
                             trainset_tmp.view());

      launch_convert_to_float<T>(
        stream, trainset_tmp.data_handle(), trainset.data_handle(), trainset.size(), true);
    }

    train_index_from_float_trainset<IdxT>(
      handle, params, impl.get(), trainset.view(), device_memory, big_memory_resource);
  }
  index<IdxT> idx(std::move(impl));

  // add the data if necessary
  if (params.add_data_on_build) {
    detail::extend<T, IdxT>(handle, &idx, dataset.data_handle(), nullptr, n_rows);
  }
  return idx;
}

template <typename T, typename IdxT, typename accessor>
void build(raft::resources const& handle,
           const index_params& params,
           raft::mdspan<const T, raft::matrix_extent<int64_t>, raft::row_major, accessor> dataset,
           index<IdxT>* index)
{
  *index = build(handle, params, dataset);
}

template <typename IdxT>
auto build(raft::resources const& handle,
           const cuvs::neighbors::ivf_pq::index_params& index_params,
           const uint32_t dim,
           raft::device_mdspan<const float, raft::extent_3d<uint32_t>, raft::row_major> pq_centers,
           raft::device_matrix_view<const float, uint32_t, raft::row_major> centers,
           raft::device_matrix_view<const float, uint32_t, raft::row_major> centers_rot,
           raft::device_matrix_view<const float, uint32_t, raft::row_major> rotation_matrix)
  -> cuvs::neighbors::ivf_pq::index<IdxT>
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("ivf_pq::build(%u)", dim);
  auto stream = raft::resource::get_cuda_stream(handle);

  auto pq_dim = index_params.pq_dim == 0 ? index<IdxT>::calculate_pq_dim(dim) : index_params.pq_dim;
  auto expected_pq_centers_extents = index<IdxT>::make_pq_centers_extents(
    dim, pq_dim, index_params.pq_bits, index_params.codebook_kind, index_params.n_lists);
  RAFT_EXPECTS(pq_centers.extent(0) == expected_pq_centers_extents.extent(0) &&
                 pq_centers.extent(1) == expected_pq_centers_extents.extent(1) &&
                 pq_centers.extent(2) == expected_pq_centers_extents.extent(2),
               "pq_centers must have extent [%u, %u, %u]. Got [%u, %u, %u]",
               expected_pq_centers_extents.extent(0),
               expected_pq_centers_extents.extent(1),
               expected_pq_centers_extents.extent(2),
               pq_centers.extent(0),
               pq_centers.extent(1),
               pq_centers.extent(2));

  RAFT_EXPECTS(
    centers.extent(0) == index_params.n_lists &&
      centers.extent(1) == raft::round_up_safe(dim + 1, 8u),
    "centers must have extent [n_lists, round_up(dim + 1, 8)]. Expected [%u, %u], got [%u, %u]",
    index_params.n_lists,
    raft::round_up_safe(dim + 1, 8u),
    centers.extent(0),
    centers.extent(1));

  auto pq_len = raft::div_rounding_up_unsafe(dim, pq_dim);
  RAFT_EXPECTS(rotation_matrix.extent(0) == pq_len * pq_dim && rotation_matrix.extent(1) == dim,
               "rotation_matrix must have extent [rot_dim, dim] = [%u, %u]. Got [%u, %u]",
               pq_len * pq_dim,
               dim,
               rotation_matrix.extent(0),
               rotation_matrix.extent(1));

  RAFT_EXPECTS(
    centers_rot.extent(0) == index_params.n_lists && centers_rot.extent(1) == pq_len * pq_dim,
    "centers_rot must have extent [n_lists, pq_len * pq_dim]. Expected [%u, %u], got [%u, %u]",
    index_params.n_lists,
    pq_len * pq_dim,
    centers_rot.extent(0),
    centers_rot.extent(1));

  auto impl = std::make_unique<view_impl<IdxT>>(handle,
                                                index_params.metric,
                                                index_params.codebook_kind,
                                                index_params.n_lists,
                                                dim,
                                                index_params.pq_bits,
                                                pq_dim,
                                                index_params.conservative_memory_allocation,
                                                pq_centers,
                                                centers,
                                                centers_rot,
                                                rotation_matrix,
                                                index_params.codes_layout);

  index<IdxT> view_index(std::move(impl));

  utils::memzero(
    view_index.accum_sorted_sizes().data_handle(), view_index.accum_sorted_sizes().size(), stream);
  utils::memzero(view_index.list_sizes().data_handle(), view_index.list_sizes().size(), stream);
  utils::memzero(view_index.data_ptrs().data_handle(), view_index.data_ptrs().size(), stream);
  utils::memzero(view_index.inds_ptrs().data_handle(), view_index.inds_ptrs().size(), stream);

  return view_index;
}

template <typename IdxT>
void build(raft::resources const& handle,
           const cuvs::neighbors::ivf_pq::index_params& index_params,
           const uint32_t dim,
           raft::device_mdspan<const float, raft::extent_3d<uint32_t>, raft::row_major> pq_centers,
           raft::device_matrix_view<const float, uint32_t, raft::row_major> centers,
           raft::device_matrix_view<const float, uint32_t, raft::row_major> centers_rot,
           raft::device_matrix_view<const float, uint32_t, raft::row_major> rotation_matrix,
           index<IdxT>* idx)
{
  *idx = build<IdxT>(handle, index_params, dim, pq_centers, centers, centers_rot, rotation_matrix);
}

template <typename T, typename IdxT, typename accessor, typename accessor2>
auto extend(
  raft::resources const& handle,
  raft::mdspan<const T, raft::matrix_extent<int64_t>, raft::row_major, accessor> new_vectors,
  std::optional<raft::mdspan<const IdxT, raft::vector_extent<int64_t>, raft::row_major, accessor2>>
    new_indices,
  const cuvs::neighbors::ivf_pq::index<IdxT>& orig_index) -> index<IdxT>
{
  ASSERT(new_vectors.extent(1) == orig_index.dim(),
         "new_vectors should have the same dimension as the index");

  IdxT n_rows = new_vectors.extent(0);
  if (new_indices.has_value()) {
    ASSERT(n_rows == new_indices.value().extent(0),
           "new_vectors and new_indices have different number of rows");
  }

  return extend(handle,
                orig_index,
                new_vectors.data_handle(),
                new_indices.has_value() ? new_indices.value().data_handle() : nullptr,
                n_rows);
}

// True in-place extend (does not clone the index)
template <typename T, typename IdxT, typename accessor, typename accessor2>
void extend(
  raft::resources const& handle,
  raft::mdspan<const T, raft::matrix_extent<int64_t>, raft::row_major, accessor> new_vectors,
  std::optional<raft::mdspan<const IdxT, raft::vector_extent<int64_t>, raft::row_major, accessor2>>
    new_indices,
  index<IdxT>* index)
{
  ASSERT(new_vectors.extent(1) == index->dim(),
         "new_vectors should have the same dimension as the index");

  IdxT n_rows = new_vectors.extent(0);
  if (new_indices.has_value()) {
    ASSERT(n_rows == new_indices.value().extent(0),
           "new_vectors and new_indices have different number of rows");
  }

  // Call the true in-place extend (line 972) instead of clone-and-replace
  extend(handle,
         index,
         new_vectors.data_handle(),
         new_indices.has_value() ? new_indices.value().data_handle() : nullptr,
         n_rows);
}

template <typename IdxT>
auto build(
  raft::resources const& handle,
  const cuvs::neighbors::ivf_pq::index_params& index_params,
  const uint32_t dim,
  raft::host_mdspan<const float, raft::extent_3d<uint32_t>, raft::row_major> pq_centers,
  raft::host_matrix_view<const float, uint32_t, raft::row_major> centers,
  std::optional<raft::host_matrix_view<const float, uint32_t, raft::row_major>> centers_rot,
  std::optional<raft::host_matrix_view<const float, uint32_t, raft::row_major>> rotation_matrix)
  -> cuvs::neighbors::ivf_pq::index<IdxT>
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "ivf_pq::build_from_host(%u)", dim);
  auto stream = raft::resource::get_cuda_stream(handle);

  auto pq_dim = index_params.pq_dim == 0 ? index<IdxT>::calculate_pq_dim(dim) : index_params.pq_dim;

  auto impl = std::make_unique<owning_impl<IdxT>>(handle,
                                                  index_params.metric,
                                                  index_params.codebook_kind,
                                                  index_params.n_lists,
                                                  dim,
                                                  index_params.pq_bits,
                                                  pq_dim,
                                                  index_params.conservative_memory_allocation,
                                                  index_params.codes_layout);

  utils::memzero(
    impl->accum_sorted_sizes().data_handle(), impl->accum_sorted_sizes().size(), stream);
  utils::memzero(impl->list_sizes().data_handle(), impl->list_sizes().size(), stream);
  utils::memzero(impl->data_ptrs().data_handle(), impl->data_ptrs().size(), stream);
  utils::memzero(impl->inds_ptrs().data_handle(), impl->inds_ptrs().size(), stream);

  RAFT_EXPECTS(
    (centers.extent(1) == dim || centers.extent(1) == raft::round_up_safe(dim + 1, 8u)) &&
      centers.extent(0) == impl->n_lists(),
    "centers must have extent [n_lists, dim] or [n_lists, round_up(dim + 1, 8)]. "
    "Got centers.extent(1)=%u, expected dim=%u or round_up(dim + 1, 8)=%u, and "
    "centers.extent(0)=%u, expected n_lists=%u",
    centers.extent(1),
    dim,
    raft::round_up_safe(dim + 1, 8u),
    centers.extent(0),
    impl->n_lists());

  if (centers.extent(1) == impl->dim_ext()) {
    raft::copy(handle, impl->centers(), centers);
  } else {
    cuvs::neighbors::ivf_pq::helpers::pad_centers_with_norms(handle, centers, impl->centers());
  }

  if (rotation_matrix.has_value()) {
    RAFT_EXPECTS(rotation_matrix.value().extent(0) == impl->rot_dim() &&
                   rotation_matrix.value().extent(1) == dim,
                 "rotation_matrix must have extent [rot_dim, dim] = [%u, %u]. Got [%u, %u]",
                 impl->rot_dim(),
                 dim,
                 rotation_matrix.value().extent(0),
                 rotation_matrix.value().extent(1));
    raft::copy(handle, impl->rotation_matrix(), rotation_matrix.value());
  } else {
    helpers::make_rotation_matrix(
      handle, impl->rotation_matrix(), index_params.force_random_rotation);
  }

  if (centers_rot.has_value()) {
    RAFT_EXPECTS(centers_rot.value().extent(0) == impl->n_lists() &&
                   centers_rot.value().extent(1) == impl->rot_dim(),
                 "centers_rot must have extent [n_lists, rot_dim]. Expected [%u, %u], got [%u, %u]",
                 impl->n_lists(),
                 impl->rot_dim(),
                 centers_rot.value().extent(0),
                 centers_rot.value().extent(1));
    raft::copy(handle, impl->centers_rot(), centers_rot.value());
  } else {
    cuvs::neighbors::ivf_pq::helpers::rotate_padded_centers(
      handle, impl->centers(), impl->rotation_matrix(), impl->centers_rot());
  }

  RAFT_EXPECTS(pq_centers.extent(0) == impl->pq_centers().extent(0) &&
                 pq_centers.extent(1) == impl->pq_centers().extent(1) &&
                 pq_centers.extent(2) == impl->pq_centers().extent(2),
               "pq_centers must have extent [%u, %u, %u]. Got [%u, %u, %u]",
               impl->pq_centers().extent(0),
               impl->pq_centers().extent(1),
               impl->pq_centers().extent(2),
               pq_centers.extent(0),
               pq_centers.extent(1),
               pq_centers.extent(2));
  raft::copy(handle, impl->pq_centers(), pq_centers);

  // Wrap the impl in an index and return
  return index<IdxT>(std::move(impl));
}

template <typename IdxT>
void build(
  raft::resources const& handle,
  const cuvs::neighbors::ivf_pq::index_params& index_params,
  const uint32_t dim,
  raft::host_mdspan<const float, raft::extent_3d<uint32_t>, raft::row_major> pq_centers,
  raft::host_matrix_view<const float, uint32_t, raft::row_major> centers,
  std::optional<raft::host_matrix_view<const float, uint32_t, raft::row_major>> centers_rot,
  std::optional<raft::host_matrix_view<const float, uint32_t, raft::row_major>> rotation_matrix,
  index<IdxT>* idx)
{
  *idx = build<IdxT>(handle, index_params, dim, pq_centers, centers, centers_rot, rotation_matrix);
}

template <typename output_mdspan_type>
inline void extract_centers(raft::resources const& res,
                            const cuvs::neighbors::ivf_pq::index<int64_t>& index,
                            output_mdspan_type cluster_centers)
{
  RAFT_EXPECTS(cluster_centers.extent(0) == index.n_lists(),
               "Number of rows in the output buffer for cluster centers must be equal to the "
               "number of IVF lists");
  RAFT_EXPECTS(
    cluster_centers.extent(1) == index.dim(),
    "Number of columns in the output buffer for cluster centers and index dim are different");
  auto stream = raft::resource::get_cuda_stream(res);
  raft::copy_matrix(cluster_centers.data_handle(),
                    index.dim(),
                    index.centers().data_handle(),
                    index.dim_ext(),
                    index.dim(),
                    index.n_lists(),
                    stream);
}
}  // namespace cuvs::neighbors::ivf_pq::detail
