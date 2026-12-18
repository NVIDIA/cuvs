/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_runtime.h>
#include <cuvs/preprocessing/quantize/rabitq.hpp>
#include <optional>

namespace cuvs::preprocessing::quantize::rabitq::detail {

/// Encode rotated, padded residuals. The centroid is read only for distance factors.
/// Outputs are supplied by the caller. delta/vl are either both null or both valid.
/// Calls enqueue work on stream; buffers must remain alive until it completes.
template <typename CodeT>
void quantize_on_residuals(cudaStream_t stream,
                           raft::device_matrix_view<const float, int64_t> residuals,
                           raft::device_vector_view<const float, int64_t> centroid,
                           encoder const& q,
                           raft::device_matrix_view<CodeT, int64_t> codes,
                           std::optional<raft::device_matrix_view<float, int64_t>> factors,
                           float* delta,
                           float* vl);

}  // namespace cuvs::preprocessing::quantize::rabitq::detail
