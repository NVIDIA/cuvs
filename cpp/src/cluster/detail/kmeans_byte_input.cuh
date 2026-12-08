/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "kmeans_common.cuh"
#include "kmeans_fp16_input.cuh"

#include <raft/linalg/map.cuh>

#include <type_traits>

namespace cuvs::cluster::kmeans::detail {

// Lloyd assignment of int8 / uint8 rows. Rows are converted, without scaling, to MathT in bounded
// chunks, so the dataset is never promoted as a whole. MathT is the precision of the
// nearest-centroid search: FP32 uses the FP32 batch path, FP16 the FP16 path of fp16_kmeans_input
// against an FP16 shadow of the FP32 centroids. Byte values are exact in both.
template <typename InputT, typename MathT, typename IndexT>
class byte_kmeans_input {
  static_assert(std::is_same_v<InputT, int8_t> || std::is_same_v<InputT, uint8_t>);
  static_assert(std::is_same_v<MathT, float> || std::is_same_v<MathT, half>);

 public:
  explicit byte_kmeans_input(raft::resources const& handle)
    : fp16_(handle),
      converted_(0, raft::resource::get_cuda_stream(handle)),
      promoted_(0, raft::resource::get_cuda_stream(handle))
  {
  }

  void refresh(raft::resources const& handle,
               raft::device_matrix_view<const float, IndexT> centroids)
  {
    if constexpr (std::is_same_v<MathT, half>) { fp16_.refresh(handle, centroids); }
  }

  raft::device_matrix_view<const float, IndexT> promote(
    raft::resources const& handle, raft::device_matrix_view<const InputT, IndexT> input)
  {
    return convert(handle, input, promoted_);
  }

  void process(raft::resources const& handle,
               raft::device_matrix_view<const InputT, IndexT> input,
               raft::device_vector_view<const float, IndexT> weights,
               raft::device_matrix_view<const float, IndexT> centroids,
               cuvs::distance::DistanceType metric,
               int batch_samples,
               int batch_centroids,
               rmm::device_uvector<char>& output,
               raft::device_vector_view<const float, IndexT> input_norms,
               rmm::device_uvector<float>& distance_buffer,
               rmm::device_uvector<char>& workspace,
               raft::device_matrix_view<float, IndexT> sums,
               raft::device_vector_view<float, IndexT> counts,
               raft::device_scalar_view<float> cost,
               rmm::device_uvector<char>& reduction_workspace,
               raft::device_scalar_view<float> batch_cost)
  {
    const IndexT rows = input.extent(0), d = input.extent(1);
    // Each chunk runs the whole assignment, so small chunks are launch bound: convert up to
    // 512 MiB at a time, as balanced KMeans does, and at least `batch_samples` rows.
    const IndexT budget = std::max<IndexT>(1, (IndexT{1} << 29) / (d * IndexT(sizeof(MathT))));
    const IndexT tile   = std::min(rows, std::max(budget, IndexT(batch_samples)));
    for (IndexT offset = 0; offset < rows; offset += tile) {
      const IndexT size = std::min(tile, rows - offset);
      const auto chunk  = raft::make_device_matrix_view<const InputT, IndexT>(
        input.data_handle() + static_cast<std::size_t>(offset) * d, size, d);
      const auto chunk_weights =
        raft::make_device_vector_view<const float, IndexT>(weights.data_handle() + offset, size);
      const auto chunk_norms = raft::make_device_vector_view<const float, IndexT>(
        input_norms.data_handle() + offset, size);
      if constexpr (std::is_same_v<MathT, half>) {
        fp16_.process(handle,
                      convert(handle, chunk, converted_),
                      chunk_weights,
                      centroids,
                      metric,
                      batch_samples,
                      batch_centroids,
                      output,
                      chunk_norms,
                      distance_buffer,
                      workspace,
                      sums,
                      counts,
                      cost,
                      reduction_workspace,
                      batch_cost);
      } else {
        process_batch<float, IndexT>(handle,
                                     convert(handle, chunk, promoted_),
                                     chunk_weights,
                                     centroids,
                                     metric,
                                     batch_samples,
                                     batch_centroids,
                                     output,
                                     chunk_norms,
                                     std::nullopt,
                                     distance_buffer,
                                     workspace,
                                     sums,
                                     counts,
                                     cost,
                                     reduction_workspace,
                                     batch_cost);
      }
    }
  }

 private:
  template <typename OutT>
  static raft::device_matrix_view<const OutT, IndexT> convert(
    raft::resources const& handle,
    raft::device_matrix_view<const InputT, IndexT> input,
    rmm::device_uvector<OutT>& buffer)
  {
    if (buffer.size() < input.size()) {
      buffer.resize(input.size(), raft::resource::get_cuda_stream(handle));
    }
    auto converted =
      raft::make_device_matrix_view<OutT, IndexT>(buffer.data(), input.extent(0), input.extent(1));
    raft::linalg::map(handle, converted, raft::cast_op<OutT>{}, input);
    return raft::make_const_mdspan(converted);
  }

  fp16_kmeans_input<IndexT> fp16_;
  rmm::device_uvector<half> converted_;
  rmm::device_uvector<float> promoted_;
};

}  // namespace cuvs::cluster::kmeans::detail
