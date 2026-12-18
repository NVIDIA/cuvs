/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "kmeans_common.cuh"

#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/linalg/norm.cuh>
#include <raft/linalg/unary_op.cuh>

#include <thrust/count.h>

#include <optional>

namespace cuvs::cluster::kmeans::detail {

inline constexpr float kFp16Max = 65504.f;
struct outside_fp16_range {
  __device__ bool operator()(float v) const { return !(fabsf(v) <= kFp16Max); }
};

// Expects FP32 centroid values to be finite and within the FP16 range.
template <typename IndexT>
void expect_fp16_range(raft::resources const& handle,
                       raft::device_matrix_view<const float, IndexT> centroids)
{
  if (raft::resource::get_dry_run_flag(handle)) { return; }
  const auto outside = thrust::count_if(raft::resource::get_thrust_policy(handle),
                                        centroids.data_handle(),
                                        centroids.data_handle() + centroids.size(),
                                        outside_fp16_range{});
  RAFT_EXPECTS(outside == 0,
               "With float16 input, centroids must be finite and within the float16 range "
               "[-65504, 65504]; %zu centroid values are not",
               static_cast<std::size_t>(outside));
}

/**
 * Rows per chunk of FP16 rows: batch_rows() of the rows themselves when the native FP16 kernel
 * assigns them in place, else promoted_batch_rows() for their FP32 copy. Accurate distances always
 * use the FP32 copy.
 */
template <typename IndexT>
IndexT fp16_chunk_rows(raft::resources const& handle,
                       const half* x,
                       IndexT n_rows,
                       IndexT n_clusters,
                       IndexT n_features,
                       cuvs::distance::DistanceType metric,
                       bool accurate_distances = false)
{
  if (!accurate_distances &&
      fp16_assigns_natively(handle, x, n_rows, n_clusters, n_features, metric)) {
    return batch_rows(handle, n_rows, n_features, sizeof(half) * n_features);
  }
  return promoted_batch_rows(handle, n_rows, n_features);
}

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
    if (shadow_.size() < centroids.size()) resize_scratch(shadow_, centroids.size(), stream);
    if (norms_.size() < std::size_t(centroids.extent(0))) {
      resize_scratch(norms_, centroids.extent(0), stream);
    }
    raft::linalg::unaryOp(shadow_.data(),
                          centroids.data_handle(),
                          centroids.size(),
                          raft::cast_op<half>{},
                          stream.get());
    n_clusters_ = centroids.extent(0);
    // The norms are of the FP16 copy, as the FP16 distance kernel compares against that copy.
    raft::linalg::norm<raft::linalg::L2Norm, raft::Apply::ALONG_ROWS>(
      handle,
      raft::make_device_matrix_view<const half, IndexT>(
        shadow_.data(), n_clusters_, centroids.extent(1)),
      raft::make_device_vector_view<float, IndexT>(norms_.data(), n_clusters_));
  }

  raft::device_matrix_view<const float, IndexT> promote(
    raft::resources const& handle, raft::device_matrix_view<const half, IndexT> input)
  {
    const auto stream = raft::resource::get_cuda_stream(handle);
    if (promoted_.size() < input.size()) resize_scratch(promoted_, input.size(), stream);
    raft::linalg::unaryOp(
      promoted_.data(), input.data_handle(), input.size(), raft::cast_op<float>{}, stream.get());
    return raft::make_device_matrix_view<const float, IndexT>(
      promoted_.data(), input.extent(0), input.extent(1));
  }

  /**
   * Native FP16 nearest-centroid assignment of `input` against the centroid shadow from the
   * last `refresh`. Returns std::nullopt, and leaves `input` untouched, when no native FP16
   * backend (for example cuTile) is available for this invocation; callers then promote the
   * input and use the FP32 path. The returned view refers to `output`, so it is valid until
   * `output` is next resized.
   */
  std::optional<MinClusterAndDistanceResult<half, IndexT>> assign(
    raft::resources const& handle,
    raft::device_matrix_view<const half, IndexT> input,
    raft::device_vector_view<const float, IndexT> input_norms,
    cuvs::distance::DistanceType metric,
    int batch_samples,
    int batch_centroids,
    rmm::device_uvector<char>& output,
    rmm::device_uvector<char>& workspace)
  {
    using namespace cuvs::distance;
    const auto stream = raft::resource::get_cuda_stream(handle);
    const IndexT rows = input.extent(0), d = input.extent(1), clusters = n_clusters_;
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
    if (!plan.available) { return std::nullopt; }

    if (output.size() < plan.output_bytes) resize_scratch(output, plan.output_bytes, stream);
    if (workspace.size() < plan.workspace_bytes) {
      resize_scratch(workspace, plan.workspace_bytes, stream);
    }

    // A data batch can start at any row, even when every FP16 input row is aligned.
    // Preserve the primitive's norm-alignment contract without copying aligned slices.
    auto* row_norms = input_norms.data_handle();
    if (reinterpret_cast<std::uintptr_t>(row_norms) % plan.norm_alignment != 0) {
      if (aligned_norms_.size() < static_cast<std::size_t>(rows)) {
        resize_scratch(aligned_norms_, rows, stream);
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
    return result;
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
               rmm::device_uvector<char>& workspace,
               raft::device_matrix_view<float, IndexT> sums,
               raft::device_vector_view<float, IndexT> counts,
               raft::device_scalar_view<float> cost,
               rmm::device_uvector<char>& reduction_workspace,
               raft::device_scalar_view<float> batch_cost)
  {
    const auto stream     = raft::resource::get_cuda_stream(handle);
    const IndexT clusters = centroids.extent(0);
    const auto result =
      assign(handle, input, input_norms, metric, batch_samples, batch_centroids, output, workspace);
    if (!result.has_value()) {
      // No native FP16 backend (CUDA 12, cuTile unavailable): take the FP32 path on FP32 copies,
      // promoted in chunks that stay in L2.
      const IndexT rows = input.extent(0), d = input.extent(1);
      const IndexT tile = promoted_batch_rows(handle, rows, d);
      for (IndexT offset = 0; offset < rows;) {
        const IndexT size = std::min(tile, rows - offset);
        process_batch<float, IndexT>(
          handle,
          promote(handle,
                  raft::make_device_matrix_view<const half, IndexT>(
                    input.data_handle() + static_cast<std::size_t>(offset) * d, size, d)),
          raft::make_device_vector_view<const float, IndexT>(weights.data_handle() + offset, size),
          centroids,
          metric,
          batch_samples,
          batch_centroids,
          output,
          raft::make_device_vector_view<const float, IndexT>(input_norms.data_handle() + offset,
                                                             size),
          std::nullopt,
          workspace,
          sums,
          counts,
          cost,
          reduction_workspace,
          batch_cost,
          distance::detail::Top1nnBackend::Auto,
          nullptr);
        offset += size;
      }
      return;
    }
    result->visit_indices([&](auto labels) {
      compute_centroid_adjustments(
        handle, input, weights, labels, clusters, sums, counts, reduction_workspace, false);
    });
    weightAndComputeClusterCost(handle, *result, weights, metric, workspace, batch_cost);
    raft::linalg::add(
      cost.data_handle(), cost.data_handle(), batch_cost.data_handle(), 1, stream.get());
  }

 private:
  // FP16 copy of the FP32 centroids, refreshed once per Lloyd iteration.
  rmm::device_uvector<half> shadow_;
  // Number of centroids in the FP16 copy.
  IndexT n_clusters_ = 0;
  // Squared L2 norms of the FP16 copy.
  rmm::device_uvector<float> norms_;
  // Copy of a chunk's norms, used when the chunk's norm pointer isn't aligned.
  rmm::device_uvector<float> aligned_norms_;
  // FP32 copy of one FP16 input chunk, for the promote fallback.
  rmm::device_uvector<float> promoted_;
};

}  // namespace cuvs::cluster::kmeans::detail
