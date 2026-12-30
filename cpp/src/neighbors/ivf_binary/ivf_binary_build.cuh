/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../core/nvtx.hpp"
#include "../../distance/detail/distance_ops/bitwise_hamming.cuh"
#include "../../distance/detail/pairwise_matrix/dispatch.cuh"
#include "../detail/ann_utils.cuh"
#include "../ivf_common.cuh"
#include "../ivf_flat/ivf_flat_helpers.cuh"
#include "ivf_binary_index_access.hpp"
#include "ivf_binary_kernels.hpp"

#include <cuvs/cluster/kmeans.hpp>
#include <cuvs/neighbors/ivf_binary.hpp>
#include <cuvs/preprocessing/quantize/binary.hpp>

#include "../../core/detail/shared_primitives.hpp"
#include <raft/core/copy.cuh>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <optional>
#include <vector>

namespace cuvs::neighbors::ivf_binary::detail {

using namespace cuvs::spatial::knn::detail;  // NOLINT

// Uses precompiled pairwise_matrix_dispatch<bitwise_hamming_distance_op> in bounded-memory
// batches instead of instantiating 4 fusedDistanceNNkernel<uint8_t> variants in this TU.
inline void predict_bitwise_hamming_batched(raft::resources const& handle,
                                            const uint8_t* dataset,
                                            int64_t n_rows,
                                            int64_t dim,
                                            const uint8_t* centers,
                                            int64_t n_lists,
                                            uint32_t* labels)
{
  if (n_rows == 0) { return; }
  auto stream = raft::resource::get_cuda_stream(handle);
  auto mr     = raft::resource::get_workspace_resource_ref(handle);

  constexpr size_t kMaxBatchBytes = size_t{64} << 20;  // 64 MiB
  const int64_t batch_rows        = std::min<int64_t>(
    n_rows, std::max<int64_t>(1, static_cast<int64_t>(kMaxBatchBytes / (size_t(n_lists) * 4))));
  rmm::device_uvector<uint32_t> dists(size_t(batch_rows) * size_t(n_lists), stream, mr);

  cuvs::distance::detail::ops::bitwise_hamming_distance_op<uint8_t, uint32_t, int64_t> distance_op{
    dim};
  for (int64_t row_off = 0; row_off < n_rows; row_off += batch_rows) {
    const int64_t cur_rows = std::min<int64_t>(batch_rows, n_rows - row_off);
    cuvs::distance::detail::pairwise_matrix_dispatch<decltype(distance_op),
                                                     uint8_t,
                                                     uint32_t,
                                                     uint32_t,
                                                     raft::identity_op,
                                                     int64_t>(distance_op,
                                                              cur_rows,
                                                              n_lists,
                                                              dim,
                                                              dataset + row_off * dim,
                                                              centers,
                                                              nullptr,
                                                              nullptr,
                                                              dists.data(),
                                                              raft::identity_op{},
                                                              stream.get(),
                                                              true);
    argmin_u32_rows(dists.data(), cur_rows, n_lists, labels + row_off, stream);
  }
}

/** The rows of the codes must be as long as the dimension of the quantizer requires. */
inline void check_dataset(device_binary_dataset_view<float, int64_t> dataset)
{
  RAFT_EXPECTS(dataset.dim() > 0, "The dimension of the dataset must be positive.");
  RAFT_EXPECTS(
    dataset.data_const_view().extent(1) == raft::div_rounding_up_safe<int64_t>(dataset.dim(), 8),
    "The row length of the codes must be ceil(dim / 8) bytes.");
}

/** See cuvs::neighbors::ivf_binary::extend docs */
inline void extend(raft::resources const& handle,
                   device_binary_dataset_view<float, int64_t> dataset,
                   std::optional<raft::device_vector_view<const int64_t, int64_t>> indices,
                   index<int64_t>* idx)
{
  using LabelT = uint32_t;
  RAFT_EXPECTS(idx != nullptr, "index cannot be empty.");
  check_dataset(dataset);
  RAFT_EXPECTS(dataset.dim() == idx->dim(),
               "The dimension of the vectors must equal the dimension of the index.");
  const int64_t n_rows = dataset.n_rows();
  if (indices.has_value()) {
    RAFT_EXPECTS(n_rows == indices->extent(0),
                 "new_vectors and new_indices have different number of rows");
  }
  const uint8_t* new_vectors = dataset.data_const_view().data_handle();
  const int64_t* new_indices = indices.has_value() ? indices->data_handle() : nullptr;
  RAFT_EXPECTS(new_indices != nullptr || idx->size() == 0,
               "You must pass data indices when the index is non-empty.");
  if (n_rows == 0) { return; }

  auto stream  = raft::resource::get_cuda_stream(handle);
  auto& lists  = index_access::lists(*idx);
  auto n_lists = idx->n_lists();
  auto dim     = idx->storage_dim();
  cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "ivf_binary::extend(%zu, %u)", size_t(n_rows), dim);

  auto& centers = index_access::centers(*idx);
  auto labels =
    raft::make_device_mdarray<LabelT>(handle,
                                      raft::resource::get_large_workspace_resource_ref(handle),
                                      raft::make_extents<int64_t>(n_rows));
  predict_bitwise_hamming_batched(
    handle, new_vectors, n_rows, dim, centers.data_handle(), n_lists, labels.data_handle());

  auto* list_sizes_ptr = lists.list_sizes().data_handle();
  auto old_list_sizes_dev =
    raft::make_device_mdarray<uint32_t>(handle,
                                        raft::resource::get_workspace_resource_ref(handle),
                                        raft::make_extents<int64_t>(n_lists));
  raft::copy(handle,
             old_list_sizes_dev.view(),
             raft::make_device_vector_view<const uint32_t, int64_t>(list_sizes_ptr, n_lists));

  cuvs::core::detail::histogram_auto_u32(stream.get(),
                                         reinterpret_cast<int32_t*>(list_sizes_ptr),
                                         static_cast<int64_t>(n_lists),
                                         labels.data_handle(),
                                         n_rows,
                                         1);
  add_u32_inplace(list_sizes_ptr, old_list_sizes_dev.data_handle(), n_lists, stream);

  // Adaptive centers are the majority bits of everything added so far. The exact per-bit counts are
  // kept, because rounding a previous mean back to a sum could flip an exact majority tie.
  if (idx->adaptive_centers()) {
    auto& counts = index_access::center_counts(*idx);
    update_adaptive_centers(new_vectors,
                            labels.data_handle(),
                            counts.data_handle(),
                            list_sizes_ptr,
                            centers.data_handle(),
                            n_rows,
                            n_lists,
                            dim,
                            stream);
  }

  // Calculate and allocate new list data
  ivf_flat::list_spec<uint32_t, uint8_t, int64_t> list_device_spec{
    dim, idx->conservative_memory_allocation()};
  std::vector<uint32_t> new_list_sizes(n_lists);
  std::vector<uint32_t> old_list_sizes(n_lists);
  raft::copy(handle,
             raft::make_host_vector_view(old_list_sizes.data(), n_lists),
             raft::make_device_vector_view(old_list_sizes_dev.data_handle(), n_lists));
  raft::copy(handle,
             raft::make_host_vector_view(new_list_sizes.data(), n_lists),
             raft::make_device_vector_view(list_sizes_ptr, n_lists));
  raft::resource::sync_stream(handle);
  for (uint32_t label = 0; label < n_lists; label++) {
    ivf_flat::detail::resize_ivf_flat_list<uint8_t>(
      handle, lists.lists()[label], list_device_spec, new_list_sizes[label], old_list_sizes[label]);
  }
  ivf_flat::helpers::recompute_internal_state(handle, &lists);
  // Restart from the old sizes: the kernel below uses them as the atomic counters of the lists.
  raft::copy(
    handle,
    raft::make_device_vector_view(list_sizes_ptr, n_lists),
    raft::make_device_vector_view<const uint32_t>(old_list_sizes_dev.data_handle(), n_lists));

  ivf_flat::detail::launch_build_index<uint8_t, int64_t, int64_t, false>(
    handle,
    labels.data_handle(),
    new_vectors,
    new_indices,
    lists.data_ptrs().data_handle(),
    lists.inds_ptrs().data_handle(),
    list_sizes_ptr,
    n_rows,
    dim,
    lists.veclen());
}

/** See cuvs::neighbors::ivf_binary::build docs */
inline auto build(raft::resources const& handle,
                  const index_params& params,
                  device_binary_dataset_view<float, int64_t> dataset) -> index<int64_t>
{
  check_dataset(dataset);
  auto stream          = raft::resource::get_cuda_stream(handle);
  const int64_t n_rows = dataset.n_rows();
  const auto codes     = dataset.data_const_view();
  const auto manifest  = dataset.const_manifest_view();
  cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "ivf_binary::build(%zu, %u)", size_t(n_rows), dataset.dim());

  RAFT_EXPECTS(params.n_lists > 0, "n_lists must be positive");
  RAFT_EXPECTS(n_rows > 0, "empty dataset");
  RAFT_EXPECTS(n_rows >= params.n_lists, "number of rows can't be less than n_lists");

  index<int64_t> idx(handle, params, dataset.dim());
  const auto dim = idx.storage_dim();
  auto& lists    = index_access::lists(idx);

  // The index starts with the zero-threshold quantizer of the dataset dimension
  if (const auto* threshold = std::get_if<1>(&manifest.value)) {
    auto thresholds = raft::make_device_vector<float, int64_t>(handle, threshold->extent(0));
    raft::copy(handle, thresholds.view(), *threshold);
    index_access::quantizer(idx) =
      cuvs::preprocessing::quantize::binary::quantizer<float>(std::move(thresholds));
  }

  utils::memzero(
    lists.accum_sorted_sizes().data_handle(), lists.accum_sorted_sizes().size(), stream);
  utils::memzero(lists.list_sizes().data_handle(), lists.list_sizes().size(), stream);
  utils::memzero(lists.data_ptrs().data_handle(), lists.data_ptrs().size(), stream);
  utils::memzero(lists.inds_ptrs().data_handle(), lists.inds_ptrs().size(), stream);

  // Train the k-means clustering on the expanded bits and pack the centers again
  {
    auto trainset_ratio = std::max<size_t>(
      1, n_rows / std::max<size_t>(params.kmeans_trainset_fraction * n_rows, params.n_lists));
    auto n_rows_train = n_rows / trainset_ratio;

    rmm::device_uvector<uint8_t> trainset(
      n_rows_train * dim, stream, raft::resource::get_large_workspace_resource_ref(handle));
    // TODO: a proper sampling
    raft::copy_matrix(
      trainset.data(), dim, codes.data_handle(), dim * trainset_ratio, dim, n_rows_train, stream);

    cuvs::cluster::kmeans::balanced_params kmeans_params;
    kmeans_params.n_iters          = params.kmeans_n_iters;
    kmeans_params.metric           = cuvs::distance::DistanceType::L2Expanded;
    kmeans_params.is_packed_binary = true;

    rmm::device_uvector<float> decoded_centers(
      size_t(params.n_lists) * dim * 8, stream, raft::resource::get_workspace_resource_ref(handle));
    auto decoded_centers_view = raft::make_device_matrix_view<float, int64_t>(
      decoded_centers.data(), params.n_lists, int64_t(dim) * 8);
    // Use the precompiled uint8_t kmeans_balanced::fit (mapping_op is unused for packed binary).
    cuvs::cluster::kmeans::fit(
      handle,
      kmeans_params,
      raft::make_device_matrix_view<const uint8_t, int64_t>(trainset.data(), n_rows_train, dim),
      decoded_centers_view);

    cuvs::preprocessing::quantize::binary::quantizer<float> zero_threshold(idx.dim());
    cuvs::preprocessing::quantize::binary::transform(handle,
                                                     zero_threshold,
                                                     raft::make_const_mdspan(decoded_centers_view),
                                                     index_access::centers(idx).view());
  }

  if (params.add_data_on_build) { detail::extend(handle, dataset, std::nullopt, &idx); }
  return idx;
}

}  // namespace cuvs::neighbors::ivf_binary::detail
