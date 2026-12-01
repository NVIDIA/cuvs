/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/dataset/rabitq.hpp>

namespace CUVS_EXPORT cuvs {
namespace preprocessing::quantize::rabitq {

/** @defgroup rabitq RaBitQ quantizer utilities
 * @{ */

/**
 * @brief Quantizes input rows into an owning RaBitQ dataset.
 *
 * For existing C++ callers, replace make_quantizer() followed by transform() with
 * quantize(res, params, input). The returned dataset owns its codes, requested
 * factors and quantizer state. Access them with data_const_view() and
 * const_manifest_view(); use quantize(res, existing_state, input) to reuse state.
 * Replace transform_residuals() with quantize_residuals(res, existing_state, residuals).
 * Residuals must already be rotated, padded and centered; the state's optional
 * centroid stays in original coordinates. Choose factor_mode to retain distance
 * factors, reconstruction factors or both. The existing C entry points remain available.
 *
 * The returned dataset owns row-major unpacked codes, the requested factors,
 * and the exact rotation and encoder state.
 * An optional centroid is copied into the manifest in its original unpadded
 * coordinate space. Input rows may be on host or device; the output is on device.
 *
 * `factor_mode::distance` retains the distance triplet `(f_add, f_rescale, f_error)`.
 * `factor_mode::reconstruction` retains only `delta` and `vl` for affine reconstruction.
 * `factor_mode::distance_and_reconstruction` retains both, computed in one pass.
 * Unrequested factor buffers are absent; this choice is preserved for empty input.
 *
 * The returned dataset owns all output buffers; its views borrow those buffers
 * and are invalidated when the dataset is destroyed. GPU work is stream-ordered
 * on `res`. Device inputs must remain alive until that work
 * completes; host input rows are no longer read after this call returns.
 *
 * @code{.cpp}
 * auto encoded = quantize(res, params, input, factor_mode::distance);
 * auto codes = encoded.data_const_view().codes;
 * auto state = encoded.const_manifest_view();
 * @endcode
 *
 * @tparam CodeT code element type: uint8_t, or uint16_t for nine-bit codes
 * @param[in] res raft resource
 * @param[in] params quantizer parameters
 * @param[in] dataset row-major `n_rows x dim` host or device input
 * @param[in] mode which per-vector factors to retain
 * @param[in] centroid optional unrotated `dim` device vector, copied into the result
 * @return an owning device RaBitQ dataset with the original logical dimension
 */
template <typename CodeT = uint8_t>
auto quantize(raft::resources const& res,
              params const& params,
              raft::device_matrix_view<const float, int64_t, raft::row_major> dataset,
              factor_mode mode = factor_mode::distance,
              std::optional<raft::device_vector_view<const float, int64_t>> centroid = std::nullopt)
  -> cuvs::device_rabitq_dataset<float, int64_t, float, CodeT>;

/** @copydoc quantize */
template <typename CodeT = uint8_t>
auto quantize(raft::resources const& res,
              params const& params,
              raft::host_matrix_view<const float, int64_t, raft::row_major> dataset,
              factor_mode mode = factor_mode::distance,
              std::optional<raft::device_vector_view<const float, int64_t>> centroid = std::nullopt)
  -> cuvs::device_rabitq_dataset<float, int64_t, float, CodeT>;

/**
 * @brief Quantizes another set of rows using existing rotation and encoder state.
 *
 * No rotation initialization or scaling-factor estimation is repeated. The
 * supplied state, including its optional original-space centroid, is copied
 * into the returned owning dataset. This copies the rotation matrix or flip
 * bits on device; the input state must remain alive until work on res completes.
 * To use a different centroid, copy the manifest view and set its centroid field.
 *
 * @code{.cpp}
 * auto state = first.const_manifest_view();
 * auto next = quantize(res, state, next_input);
 * @endcode
 *
 * @tparam CodeT code element type: uint8_t, or uint16_t for nine-bit codes
 * @param[in] res raft resource
 * @param[in] state existing encoder, rotation and optional centroid
 * @param[in] dataset row-major n_rows x state.encoder.dim host or device input
 * @param[in] mode which per-vector factors to retain
 * @return an owning device RaBitQ dataset, independent of the supplied state
 */
template <typename CodeT = uint8_t>
auto quantize(raft::resources const& res,
              quantizer_view<const float> state,
              raft::device_matrix_view<const float, int64_t, raft::row_major> dataset,
              factor_mode mode = factor_mode::distance)
  -> cuvs::device_rabitq_dataset<float, int64_t, float, CodeT>;

/** @copydoc quantize */
template <typename CodeT = uint8_t>
auto quantize(raft::resources const& res,
              quantizer_view<const float> state,
              raft::host_matrix_view<const float, int64_t, raft::row_major> dataset,
              factor_mode mode = factor_mode::distance)
  -> cuvs::device_rabitq_dataset<float, int64_t, float, CodeT>;

/**
 * @brief Quantizes already-rotated, padded residual rows into an owning dataset.
 *
 * Input rows must have state.encoder.padded_dim columns and already have the
 * rotated centroid subtracted. No data rotation or centroid subtraction is
 * repeated. The optional original-space centroid in state is rotated only to
 * compute distance factors. Rotation and encoder state are copied into the
 * result as for quantize(existing_state, input). Residual storage and source
 * state buffers must remain valid until work on res completes.
 *
 * @tparam CodeT unsigned code element type: uint8_t or uint16_t
 * @param[in] res raft resource
 * @param[in] state existing encoder, rotation and optional original-space centroid
 * @param[in] residuals row-major n_rows x padded_dim device input
 * @param[in] mode which per-vector factors to retain
 * @return an owning device dataset with the original logical dimension
 */
template <typename CodeT = uint8_t>
auto quantize_residuals(raft::resources const& res,
                        quantizer_view<const float> state,
                        raft::device_matrix_view<const float, int64_t, raft::row_major> residuals,
                        factor_mode mode = factor_mode::distance)
  -> cuvs::device_rabitq_dataset<float, int64_t, float, CodeT>;

/**
 * @brief Zero-pads rows if needed and applies the random rotation.
 *
 * Input must be `n_rows x dim`, with `1 <= dim <= rotator::padded_dim`;
 * missing columns are zero-filled before rotation. Output must be
 * `n_rows x rotator::padded_dim`. In-place operation
 * (`in.data_handle() == out.data_handle()`) requires already-padded input and
 * is supported by `rotator_kind::fht_kac` only.
 *
 * Zero-padding is implicit in the matrix multiplication or fused into the FHT
 * input loads; no separate padding kernel or temporary buffer is needed.
 *
 * Use this to rotate queries or externally computed centroids so that they live
 * in the same rotated space as the codes.
 *
 * Usage example:
 * @code{.cpp}
 * auto rotated = raft::make_device_matrix<float, int64_t>(res, n_queries, rotator.padded_dim);
 * cuvs::preprocessing::quantize::rabitq::rotate(res, rotator, queries, rotated.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] rotator a RaBitQ rotator
 * @param[in] in a row-major `n_rows x dim` matrix view on device, `1 <= dim <= padded_dim`
 * @param[out] out a row-major `n_rows x padded_dim` matrix view on device
 *
 * Power-of-two FHT warp execution requires 16-byte aligned output and,
 * for full-width input, 16-byte aligned input. Unsupported alignment throws.
 */
void rotate(raft::resources const& res,
            rotator_view<const float> rotator,
            raft::device_matrix_view<const float, int64_t, raft::row_major> in,
            raft::device_matrix_view<float, int64_t, raft::row_major> out);

/** @} */  // end of group rabitq

}  // namespace preprocessing::quantize::rabitq
}  // namespace CUVS_EXPORT cuvs
