/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//
// RaBitQ pipeline — orchestration only. Composes the rotator launchers and the
// fused quantizer entry points, including centroid subtraction.
//

#include "../../../detail/rotation/rotator.cuh"
#include "pipeline.cuh"
#include "quantize.cuh"

#include <raft/core/error.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/matrix/linewise_op.cuh>
#include <raft/util/cuda_rt_essentials.hpp>

#include <cuda_runtime.h>

namespace cuvs::preprocessing::quantize::rabitq::detail {

namespace {

/// residuals = rotate(pad(data)) [- rotate(pad(centroid))].
/// need_distance_factors: distance factors always needs the rotated-centroid
/// buffer (zero-filled when there is no centroid).
void prepare_residuals(raft::resources const& res,
                       raft::device_matrix_view<const float, int64_t, raft::row_major> data,
                       rotator_view<const float> rotator,
                       std::optional<raft::device_vector_view<const float, int64_t>> centroid,
                       raft::device_vector_view<float, int64_t> rotated_centroid,
                       raft::device_matrix_view<float, int64_t, raft::row_major> residuals,
                       bool need_distance_factors)
{
  const int64_t D = rotator.padded_dim;
  auto stream     = raft::resource::get_cuda_stream(res);
  rotation::detail::rotate(res, rotator, data, residuals);
  if (centroid.has_value()) {
    rotation::detail::rotate(
      res,
      rotator,
      raft::make_device_matrix_view<const float, int64_t>(
        centroid->data_handle(), 1, data.extent(1)),
      raft::make_device_matrix_view<float, int64_t>(rotated_centroid.data_handle(), 1, D));
    raft::matrix::linewise_op<raft::Apply::ALONG_ROWS>(
      res,
      raft::make_const_mdspan(residuals),
      residuals,
      raft::sub_op{},
      raft::make_device_vector_view<const float, int64_t>(rotated_centroid.data_handle(), D));
  } else if (need_distance_factors) {
    RAFT_CUDA_TRY(cudaMemsetAsync(
      rotated_centroid.data_handle(), 0, static_cast<size_t>(D) * sizeof(float), stream.get()));
  }
}

}  // namespace

template <typename CodeT>
void quantize_data(raft::resources const& res,
                   raft::device_matrix_view<const float, int64_t> data,
                   quantizer_view<const float> state,
                   raft::device_matrix_view<CodeT, int64_t> codes,
                   std::optional<raft::device_matrix_view<float, int64_t>> factors,
                   raft::device_matrix_view<float, int64_t> residuals,
                   raft::device_vector_view<float, int64_t> rotated_centroid,
                   float* delta,
                   float* vl)
{
  prepare_residuals(
    res, data, state.rotator, state.centroid, rotated_centroid, residuals, factors.has_value());
  quantize_on_residuals(raft::resource::get_cuda_stream(res).get(),
                        raft::make_const_mdspan(residuals),
                        raft::make_const_mdspan(rotated_centroid),
                        state.encoder,
                        codes,
                        factors,
                        delta,
                        vl);
}

template void quantize_data<uint8_t>(raft::resources const&,
                                     raft::device_matrix_view<const float, int64_t>,
                                     quantizer_view<const float>,
                                     raft::device_matrix_view<uint8_t, int64_t>,
                                     std::optional<raft::device_matrix_view<float, int64_t>>,
                                     raft::device_matrix_view<float, int64_t>,
                                     raft::device_vector_view<float, int64_t>,
                                     float*,
                                     float*);

template void quantize_data<uint16_t>(raft::resources const&,
                                      raft::device_matrix_view<const float, int64_t>,
                                      quantizer_view<const float>,
                                      raft::device_matrix_view<uint16_t, int64_t>,
                                      std::optional<raft::device_matrix_view<float, int64_t>>,
                                      raft::device_matrix_view<float, int64_t>,
                                      raft::device_vector_view<float, int64_t>,
                                      float*,
                                      float*);

}  // namespace cuvs::preprocessing::quantize::rabitq::detail
