/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../core/nvtx.hpp"
#include "../detail/ann_utils.cuh"
#include "ivf_pq_build.cuh"

#include <cuvs/cluster/kmeans.hpp>
#include <cuvs/core/export.hpp>
#include <cuvs/neighbors/ivf_pq.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/cuda_stream_pool.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cstdint>

namespace cuvs::neighbors::ivf_pq::detail {

template <typename IdxT>
CUVS_EXPORT void launch_transform_codes_kernel(
  raft::resources const& handle,
  uint32_t pq_bits,
  uint32_t pq_book_size,
  raft::device_matrix_view<float, IdxT> new_vectors_residual,
  raft::device_vector_view<uint32_t, IdxT> new_labels,
  raft::device_matrix_view<uint8_t, IdxT, raft::row_major> out_codes,
  raft::device_mdspan<const float, raft::extent_3d<uint32_t>, raft::row_major> pq_centers,
  codebook_gen codebook_kind);

extern template CUVS_EXPORT void launch_transform_codes_kernel<int64_t>(
  raft::resources const&,
  uint32_t,
  uint32_t,
  raft::device_matrix_view<float, int64_t>,
  raft::device_vector_view<uint32_t, int64_t>,
  raft::device_matrix_view<uint8_t, int64_t, raft::row_major>,
  raft::device_mdspan<const float, raft::extent_3d<uint32_t>, raft::row_major>,
  codebook_gen);

template <typename T, typename IdxT>
void transform_batch(raft::resources const& handle,
                     const index<IdxT>& index,
                     raft::device_matrix_view<const T, IdxT, raft::row_major> dataset,
                     raft::device_matrix_view<const float, IdxT, raft::row_major> cluster_centers,
                     raft::device_vector_view<uint32_t, IdxT> output_labels,
                     raft::device_matrix_view<uint8_t, IdxT, raft::row_major> output_dataset)
{
  const IdxT n_rows = dataset.extent(0);
  if (n_rows == 0) { return; }

  auto device_memory = raft::resource::get_workspace_resource_ref(handle);

  cuvs::cluster::kmeans::balanced_params kmeans_params;
  kmeans_params.metric = coarse_clustering_metric(index.metric());
  cuvs::cluster::kmeans::predict(handle, kmeans_params, dataset, cluster_centers, output_labels);

  auto new_vectors_residual = raft::make_device_mdarray<float>(
    handle, device_memory, raft::make_extents<IdxT>(n_rows, index.rot_dim()));

  flat_compute_residuals<T, IdxT>(handle,
                                  new_vectors_residual.data_handle(),
                                  n_rows,
                                  index.rotation_matrix(),
                                  index.centers(),
                                  dataset.data_handle(),
                                  output_labels.data_handle(),
                                  device_memory,
                                  index.metric());

  launch_transform_codes_kernel<IdxT>(handle,
                                      index.pq_bits(),
                                      index.pq_book_size(),
                                      new_vectors_residual.view(),
                                      output_labels,
                                      output_dataset,
                                      index.pq_centers(),
                                      index.codebook_kind());
}

template <typename T, typename IdxT>
void transform(raft::resources const& handle,
               const index<IdxT>& index,
               raft::device_matrix_view<const T, IdxT, raft::row_major> dataset,
               raft::device_vector_view<uint32_t, IdxT> output_labels,
               raft::device_matrix_view<uint8_t, IdxT, raft::row_major> output_dataset)
{
  const IdxT n_rows = dataset.extent(0);
  const IdxT dim    = dataset.extent(1);
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "ivf_pq::transform(%zu, %zu)", static_cast<size_t>(n_rows), static_cast<size_t>(dim));

  RAFT_EXPECTS(dim == static_cast<IdxT>(index.dim()),
               "Input dataset dimension (%zu) must match index dimension (%zu)",
               static_cast<size_t>(dim),
               static_cast<size_t>(index.dim()));
  RAFT_EXPECTS(output_labels.extent(0) == n_rows,
               "Output labels size (%zu) must match input dataset rows (%zu)",
               static_cast<size_t>(output_labels.extent(0)),
               static_cast<size_t>(n_rows));
  RAFT_EXPECTS(output_dataset.extent(0) == n_rows,
               "Output dataset rows (%zu) must match input dataset rows (%zu)",
               static_cast<size_t>(output_dataset.extent(0)),
               static_cast<size_t>(n_rows));
  const IdxT expected_out_cols =
    raft::div_rounding_up_safe<IdxT>(index.pq_dim() * index.pq_bits(), 8);
  RAFT_EXPECTS(output_dataset.extent(1) == expected_out_cols,
               "Output dataset columns (%zu) must be ceil(pq_dim * pq_bits / 8) = %zu",
               static_cast<size_t>(output_dataset.extent(1)),
               static_cast<size_t>(expected_out_cols));

  if (n_rows == 0) { return; }

  auto stream        = raft::resource::get_cuda_stream(handle);
  auto device_memory = raft::resource::get_workspace_resource_ref(handle);
  auto n_clusters    = index.n_lists();

  // The cluster centers in the index are stored padded, which is not acceptable by
  // kmeans::predict. Thus, we need the restructuring raft::copy.
  rmm::device_uvector<float> cluster_centers(
    size_t(n_clusters) * size_t(index.dim()), stream, device_memory);
  raft::copy_matrix(cluster_centers.data(),
                    index.dim(),
                    index.centers().data_handle(),
                    index.dim_ext(),
                    index.dim(),
                    n_clusters,
                    stream);
  auto centers_view = raft::make_device_matrix_view<const float, IdxT>(
    cluster_centers.data(), n_clusters, index.dim());

  const IdxT max_batch_size =
    std::min<IdxT>(n_rows, std::max<IdxT>(1, (1 << 20) / std::max<IdxT>(1, index.rot_dim())));
  for (IdxT offset = 0; offset < n_rows; offset += max_batch_size) {
    const IdxT batch_size = std::min<IdxT>(max_batch_size, n_rows - offset);
    auto batch_in         = raft::make_device_matrix_view<const T, IdxT>(
      dataset.data_handle() + offset * dim, batch_size, dim);
    auto batch_labels = raft::make_device_vector_view<uint32_t, IdxT>(
      output_labels.data_handle() + offset, batch_size);
    auto batch_out = raft::make_device_matrix_view<uint8_t, IdxT>(
      output_dataset.data_handle() + offset * expected_out_cols, batch_size, expected_out_cols);
    transform_batch<T, IdxT>(handle, index, batch_in, centers_view, batch_labels, batch_out);
  }
}

template <typename T, typename IdxT>
void transform(raft::resources const& handle,
               const index<IdxT>& index,
               raft::host_matrix_view<const T, IdxT, raft::row_major> dataset,
               raft::host_vector_view<uint32_t, IdxT> output_labels,
               raft::host_matrix_view<uint8_t, IdxT, raft::row_major> output_dataset)
{
  const IdxT n_rows = dataset.extent(0);
  const IdxT dim    = dataset.extent(1);
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "ivf_pq::transform_host(%zu, %zu)", static_cast<size_t>(n_rows), static_cast<size_t>(dim));

  RAFT_EXPECTS(dim == static_cast<IdxT>(index.dim()),
               "Input dataset dimension (%zu) must match index dimension (%zu)",
               static_cast<size_t>(dim),
               static_cast<size_t>(index.dim()));
  RAFT_EXPECTS(output_labels.extent(0) == n_rows,
               "Output labels size (%zu) must match input dataset rows (%zu)",
               static_cast<size_t>(output_labels.extent(0)),
               static_cast<size_t>(n_rows));
  RAFT_EXPECTS(output_dataset.extent(0) == n_rows,
               "Output dataset rows (%zu) must match input dataset rows (%zu)",
               static_cast<size_t>(output_dataset.extent(0)),
               static_cast<size_t>(n_rows));
  const IdxT expected_out_cols =
    raft::div_rounding_up_safe<IdxT>(index.pq_dim() * index.pq_bits(), 8);
  RAFT_EXPECTS(output_dataset.extent(1) == expected_out_cols,
               "Output dataset columns (%zu) must be ceil(pq_dim * pq_bits / 8) = %zu",
               static_cast<size_t>(output_dataset.extent(1)),
               static_cast<size_t>(expected_out_cols));

  if (n_rows == 0) { return; }

  auto stream        = raft::resource::get_cuda_stream(handle);
  auto device_memory = raft::resource::get_workspace_resource_ref(handle);
  auto n_clusters    = index.n_lists();

  rmm::device_uvector<float> cluster_centers(
    size_t(n_clusters) * size_t(index.dim()), stream, device_memory);
  raft::copy_matrix(cluster_centers.data(),
                    index.dim(),
                    index.centers().data_handle(),
                    index.dim_ext(),
                    index.dim(),
                    n_clusters,
                    stream);
  auto centers_view = raft::make_device_matrix_view<const float, IdxT>(
    cluster_centers.data(), n_clusters, index.dim());

  const IdxT max_batch_size =
    std::min<IdxT>(n_rows, std::max<IdxT>(1, (1 << 20) / std::max<IdxT>(1, index.rot_dim())));
  auto d_batch_in = raft::make_device_mdarray<T>(
    handle, device_memory, raft::make_extents<IdxT>(max_batch_size, dim));
  auto d_batch_labels = raft::make_device_mdarray<uint32_t>(
    handle, device_memory, raft::make_extents<IdxT>(max_batch_size));
  auto d_batch_out = raft::make_device_mdarray<uint8_t>(
    handle, device_memory, raft::make_extents<IdxT>(max_batch_size, expected_out_cols));

  for (IdxT offset = 0; offset < n_rows; offset += max_batch_size) {
    const IdxT batch_size = std::min<IdxT>(max_batch_size, n_rows - offset);
    raft::update_device(d_batch_in.data_handle(),
                        dataset.data_handle() + offset * dim,
                        static_cast<size_t>(batch_size) * static_cast<size_t>(dim),
                        stream);
    auto batch_in_view =
      raft::make_device_matrix_view<const T, IdxT>(d_batch_in.data_handle(), batch_size, dim);
    auto batch_labels_view =
      raft::make_device_vector_view<uint32_t, IdxT>(d_batch_labels.data_handle(), batch_size);
    auto batch_out_view = raft::make_device_matrix_view<uint8_t, IdxT>(
      d_batch_out.data_handle(), batch_size, expected_out_cols);
    transform_batch<T, IdxT>(
      handle, index, batch_in_view, centers_view, batch_labels_view, batch_out_view);
    raft::update_host(output_labels.data_handle() + offset,
                      d_batch_labels.data_handle(),
                      static_cast<size_t>(batch_size),
                      stream);
    raft::update_host(output_dataset.data_handle() + offset * expected_out_cols,
                      d_batch_out.data_handle(),
                      static_cast<size_t>(batch_size) * static_cast<size_t>(expected_out_cols),
                      stream);
    raft::resource::sync_stream(handle);
  }
}

}  // namespace cuvs::neighbors::ivf_pq::detail
