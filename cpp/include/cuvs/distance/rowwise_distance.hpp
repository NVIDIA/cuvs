/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/export.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resources.hpp>

#include <cstdint>
#include <optional>

namespace CUVS_EXPORT cuvs {
namespace distance {

/** Metric to evaluate for each pair of rows. */
enum class RowwiseMetric : int {
  InnerProduct     = 0,  ///< Sum of the elementwise products.
  SquaredL2        = 1,  ///< Sum of the squared differences.
  CosineSimilarity = 2,  ///< Inner product divided by the product of the L2 norms.
};

/** Read-only view of a packed validity mask in device memory. */
struct BitmaskView {
  /** Packed words, with the least significant bit first. */
  raft::device_vector_view<const std::uint32_t, std::int64_t> words;
  /** Index of the first logical bit in words. */
  std::int64_t bit_offset = 0;
};

/** Optional validity masks for a contiguous row-major input. */
struct InputValidity {
  /** One bit per row. */
  std::optional<BitmaskView> rows;
  /** One bit per element, in row-major order. */
  std::optional<BitmaskView> elements;
};

/** @defgroup rowwise_distance Row-wise Distances
 * @{
 */

/**
 * @brief Compute one score per pair of corresponding rows.
 *
 * Inputs are contiguous row-major FP32 matrices with the same number of columns.
 * With equal row counts, score i compares row i of x with row i of y. Either
 * input can have one row, which is paired with every row of the other input.
 * A singleton paired with a zero-row input produces zero scores.
 *
 * An empty vector (zero columns) yields NaN. Cosine similarity also yields NaN
 * when either norm is zero. NaN elements propagate through the calculation.
 *
 * The score buffer must be disjoint from the inputs. Work is enqueued on the
 * stream in @p handle. The caller keeps the buffers alive until the work on
 * that stream completes.
 *
 * @param[in] handle RAFT resources.
 * @param[in] x Left-hand input matrix.
 * @param[in] y Right-hand input matrix.
 * @param[out] out One score per row after broadcasting.
 * @param[in] metric Metric to evaluate.
 */
void rowwise_distance(
  raft::resources const& handle,
  raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous> x,
  raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous> y,
  raft::device_vector_view<float, std::int64_t> out,
  RowwiseMetric metric);

/**
 * @brief Compute row-wise scores and an output validity mask.
 *
 * Shapes, broadcasting and numeric results follow the overload above.
 * Each omitted input mask represents an all-valid mask. A score is valid
 * only if both rows and all their elements are valid. Invalid score slots
 * are left untouched. A NaN score can be valid.
 *
 * All masks use 32-bit words with 1 meaning valid. A row mask has one bit
 * per input row. In an input with D columns, feature j of row i uses element
 * bit i * D + j. Each supplied mask starts at its bit_offset and its word
 * buffer must cover that offset and all the mask entries. Broadcast inputs
 * use their original masks for every comparison.
 *
 * The output mask starts at bit 0 and requires ceil(out.size() / 32) words.
 * Unused bits in its last word are set to 0. Its buffer must be disjoint
 * from the other buffers and stay alive until the work on the stream completes.
 *
 * @param[in] handle RAFT resources.
 * @param[in] x Left-hand input matrix.
 * @param[in] y Right-hand input matrix.
 * @param[out] out One score per row after broadcasting.
 * @param[in] metric Metric to evaluate.
 * @param[in] x_validity Row and element masks for x.
 * @param[in] y_validity Row and element masks for y.
 * @param[out] out_validity Packed mask with one bit per score.
 */
void rowwise_distance(
  raft::resources const& handle,
  raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous> x,
  raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous> y,
  raft::device_vector_view<float, std::int64_t> out,
  RowwiseMetric metric,
  InputValidity x_validity,
  InputValidity y_validity,
  raft::device_vector_view<std::uint32_t, std::int64_t> out_validity);

/** @} */

}  // namespace distance
}  // namespace CUVS_EXPORT cuvs
