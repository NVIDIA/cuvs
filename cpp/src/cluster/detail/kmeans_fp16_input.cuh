/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "kmeans_common.cuh"
#include "kmeans_emeans.cuh"

#include <raft/linalg/coalesced_reduction.cuh>
#include <raft/linalg/unary_op.cuh>

namespace cuvs::cluster::kmeans::detail {

// Split separation must survive assignment rounding: 1*(1 +/- 1e-4) both round to 1 in FP16.
template <>
__device__ inline half emeans_next_value(half value)
{
  unsigned short bits  = __half_as_ushort(value);
  const auto magnitude = bits & 0x7fff;
  unsigned short next  = magnitude == 0 ? 1 : (bits & 0x8000 ? bits - 1 : bits + 1);
  // At the largest finite positive value, move inward instead of producing infinity.
  if ((next & 0x7fff) >= 0x7c00) {
    next = magnitude == 0 ? 0x8001 : (bits & 0x8000 ? bits + 1 : bits - 1);
  }
  return __ushort_as_half(next);
}

// Owns only the low-precision assignment representation and bounded fallback scratch.
// The training loop continues to own FP32 centroids, statistics and convergence state.
// For example, a centroid at 1.0001 remains FP32 state even though assignment sees its
// FP16-rounded shadow. Refresh that shadow once per Lloyd iteration or logical EMA batch;
// physical chunks within the batch all consume the same frozen representation.
template <typename IndexT>
class fp16_kmeans_input {
 public:
  explicit fp16_kmeans_input(raft::resources const& handle)
    : shadow_(0, raft::resource::get_cuda_stream(handle)),
      norms_(0, raft::resource::get_cuda_stream(handle)),
      aligned_norms_(0, raft::resource::get_cuda_stream(handle)),
      promoted_(0, raft::resource::get_cuda_stream(handle))
  {
  }

  void refresh(raft::resources const& handle,
               raft::device_matrix_view<const float, IndexT> centroids)
  {
    const auto stream = raft::resource::get_cuda_stream(handle);
    if (shadow_.size() < centroids.size()) shadow_.resize(centroids.size(), stream);
    if (norms_.size() < std::size_t(centroids.extent(0)))
      norms_.resize(centroids.extent(0), stream);
    raft::linalg::unaryOp(shadow_.data(),
                          centroids.data_handle(),
                          centroids.size(),
                          raft::cast_op<half>{},
                          stream.get());
    auto represented = raft::make_device_matrix_view<const half, IndexT>(
      shadow_.data(), centroids.extent(0), centroids.extent(1));
    raft::linalg::coalesced_reduction(
      handle,
      represented,
      raft::make_device_vector_view<float, IndexT>(norms_.data(), centroids.extent(0)),
      0.f,
      false,
      [] __device__(half value, IndexT) {
        const float v = float(value);
        return v * v;
      },
      raft::add_op{},
      raft::identity_op{});
  }

  raft::device_matrix_view<const float, IndexT> promote(
    raft::resources const& handle, raft::device_matrix_view<const half, IndexT> input)
  {
    const auto stream = raft::resource::get_cuda_stream(handle);
    if (promoted_.size() < input.size()) promoted_.resize(input.size(), stream);
    raft::linalg::unaryOp(
      promoted_.data(), input.data_handle(), input.size(), raft::cast_op<float>{}, stream.get());
    return raft::make_device_matrix_view<const float, IndexT>(
      promoted_.data(), input.extent(0), input.extent(1));
  }

  void process(raft::resources const& handle,
               raft::device_matrix_view<const half, IndexT> input,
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
               raft::device_scalar_view<float> batch_cost,
               bool collect_cost = true)
  {
    using namespace cuvs::distance;
    const auto stream = raft::resource::get_cuda_stream(handle);
    const IndexT rows = input.extent(0), clusters = centroids.extent(0), d = input.extent(1);
    distance::detail::Top1nnTuning tuning{};
    tuning.unfused.row_tile =
      std::min<std::size_t>(tuning.unfused.row_tile, getDataBatchSize(batch_samples, rows));
    tuning.unfused.candidate_tile = std::min<std::size_t>(
      tuning.unfused.candidate_tile, getCentroidsBatchSize(batch_centroids, clusters));
    const auto plan = probe_top_1_nn(handle,
                                     input.data_handle(),
                                     shadow_.data(),
                                     rows,
                                     clusters,
                                     d,
                                     tuning,
                                     metric,
                                     distance::detail::Top1nnBackend::Auto);
    if (!plan.available) {
      // CUDA 12 / cuTile-unavailable devices retain the existing FP32 AUTO path.
      // Promote only a reusable caller-level batch, never the complete dataset.
      const IndexT tile = getDataBatchSize(batch_samples > 0 ? batch_samples : 32768, rows);
      for (IndexT offset = 0; offset < rows;) {
        const IndexT size = std::min(tile, rows - offset);
        const auto batch  = promote(handle,
                                   raft::make_device_matrix_view<const half, IndexT>(
                                     input.data_handle() + std::size_t(offset) * d, size, d));
        process_batch<float, IndexT>(
          handle,
          batch,
          raft::make_device_vector_view<const float, IndexT>(weights.data_handle() + offset, size),
          centroids,
          metric,
          batch_samples,
          batch_centroids,
          output,
          raft::make_device_vector_view<const float, IndexT>(input_norms.data_handle() + offset,
                                                             size),
          std::nullopt,
          distance_buffer,
          workspace,
          sums,
          counts,
          cost,
          reduction_workspace,
          batch_cost,
          distance::detail::Top1nnBackend::Auto,
          nullptr,
          collect_cost);
        offset += size;
      }
      return;
    }
    if (output.size() < plan.output_bytes) output.resize(plan.output_bytes, stream);
    if (workspace.size() < plan.workspace_bytes) workspace.resize(plan.workspace_bytes, stream);
    // A logical batch can start at any row, even when every FP16 input row is aligned.
    // Preserve the primitive's norm-alignment contract without copying aligned slices.
    auto* row_norms = input_norms.data_handle();
    if (reinterpret_cast<std::uintptr_t>(row_norms) % plan.norm_alignment != 0) {
      if (aligned_norms_.size() < static_cast<std::size_t>(rows)) {
        aligned_norms_.resize(rows, stream);
      }
      raft::copy(aligned_norms_.data(), row_norms, rows, stream);
      row_norms = aligned_norms_.data();
    }
    auto result = bind_top_1_nn_result_view<half, IndexT>(plan, rows, output.data(), output.size());
    result.visit_native(
      [&](auto* indices, auto* distances) {
        top_1_nn<half, IndexT>(handle,
                               Top1nnOutput<IndexT, float>{indices, distances},
                               input.data_handle(),
                               shadow_.data(),
                               row_norms,
                               norms_.data(),
                               rows,
                               clusters,
                               d,
                               tuning,
                               workspace.data(),
                               workspace.size(),
                               metric == DistanceType::L2SqrtExpanded,
                               true,
                               true,
                               metric,
                               0.f,
                               plan);
      },
      [&](auto*) { RAFT_FAIL("FP16 KMeans requires separate FP32 distances"); });
    result.visit_indices([&](auto labels) {
      compute_centroid_adjustments(
        handle, input, weights, labels, clusters, sums, counts, reduction_workspace, false);
    });
    if (!collect_cost) { return; }
    weightAndComputeClusterCost<float, IndexT, half>(
      handle, result, weights, metric, workspace, batch_cost);
    raft::linalg::add(
      cost.data_handle(), cost.data_handle(), batch_cost.data_handle(), 1, stream.get());
  }

 private:
  rmm::device_uvector<half> shadow_;
  rmm::device_uvector<float> norms_, aligned_norms_, promoted_;
};

}  // namespace cuvs::cluster::kmeans::detail
