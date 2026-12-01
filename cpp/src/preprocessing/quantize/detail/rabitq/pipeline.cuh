/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/preprocessing/quantize/rabitq.hpp>
#include <optional>

namespace cuvs::preprocessing::quantize::rabitq::detail {

// Shared by the allocating C++ API and the existing C caller-buffer API.
CUVS_EXPORT auto make_rotator(raft::resources const& res, params const& p, int64_t dim)
  -> rotator<float>;
CUVS_EXPORT auto make_encoder(raft::resources const& res, params const& p, int64_t dim) -> encoder;

template <typename CodeT, typename Accessor>
void quantize_into(
  raft::resources const& res,
  quantizer_view<const float> state,
  raft::mdspan<const float, raft::matrix_extent<int64_t>, raft::row_major, Accessor> input,
  typename cuvs::device_rabitq_dataset<float, int64_t, float, CodeT>::data_view_type output,
  bool residual_input                                                            = false,
  std::optional<raft::device_vector_view<const float, int64_t>> rotated_centroid = std::nullopt);

/// Rotate and optionally center raw rows, then encode into the dataset's outputs.
/// residuals and rotated_centroid are temporary workspace, never retained by outputs.
template <typename CodeT>
void quantize_data(raft::resources const& res,
                   raft::device_matrix_view<const float, int64_t> data,
                   quantizer_view<const float> state,
                   raft::device_matrix_view<CodeT, int64_t> codes,
                   std::optional<raft::device_matrix_view<float, int64_t>> factors,
                   raft::device_matrix_view<float, int64_t> residuals,
                   raft::device_vector_view<float, int64_t> rotated_centroid,
                   float* delta,
                   float* vl);

}  // namespace cuvs::preprocessing::quantize::rabitq::detail
