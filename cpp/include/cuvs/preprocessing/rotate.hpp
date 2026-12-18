/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/export.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resources.hpp>

#include <cstdint>
#include <type_traits>

namespace CUVS_EXPORT cuvs {
namespace preprocessing::rotation {

/**
 * @defgroup rotation Random rotation utilities
 * @{
 */

/**
 * @brief Random-rotation implementation.
 *
 * Both kinds produce an orthogonal transform of the padded working dimension;
 * they differ only in cost and in the amount of state they carry.
 */
enum class rotator_kind : uint8_t {
  /** Dense `padded_dim x padded_dim` random orthogonal matrix (cuBLAS GEMM), O(n * dim^2). */
  matmul,
  /** Fast Hadamard Transform combined with Kac's walk, O(n * dim * log(dim)). */
  fht_kac
};

/**
 * @brief Non-owning view of a rotator, with the constness semantics of an mdspan:
 * `rotator_view<T>` can modify the rotation state, `rotator_view<const T>` cannot.
 *
 * @tparam T element type of the rotation matrix, possibly const
 */
template <typename T = float>
struct rotator_view {
  using flip_type = std::conditional_t<std::is_const_v<T>, const uint8_t, uint8_t>;

  /** Which implementation the state below belongs to. */
  rotator_kind kind = rotator_kind::fht_kac;
  /** Working dimension: `dim` rounded up to a multiple of 32. */
  int64_t padded_dim = 0;
  /** See rotator::rotation_matrix. */
  raft::device_matrix_view<T, int64_t, raft::row_major> rotation_matrix;
  /** See rotator::flip_bits. */
  raft::device_vector_view<flip_type, int64_t> flip_bits;

  /** A mutable view decays to the read-only one, the way an mdspan does. */
  template <typename U>
    requires(!std::is_const_v<T> && std::is_same_v<U, const T>)
  operator rotator_view<U>() const noexcept  // NOLINT(google-explicit-constructor)
  {
    return {kind,
            padded_dim,
            raft::make_const_mdspan(rotation_matrix),
            raft::make_const_mdspan(flip_bits)};
  }
};

/**
 * @brief Reusable random rotation.
 *
 * The state is drawn from the supplied seed and defines the coordinate
 * transform. Keep it to apply the same transform to other inputs, or share its
 * views with multiple algorithms. Views borrow the state and must not outlive it.
 * There is no serialization API; callers can retain the matrix or flip-bit buffers
 * in their own storage format.
 *
 * Creating another rotator with the same seed and kind reproduces the state
 * only with the same padded width, GPU model and library version.
 *
 * @tparam T element type of the rotation matrix
 */
template <typename T = float>
struct rotator {
  static_assert(!std::is_const_v<T>, "An owning rotator cannot hold const elements.");

  /** Which implementation the state below belongs to. */
  rotator_kind kind = rotator_kind::fht_kac;
  /**
   * Working dimension: `dim` rounded up to a multiple of 32.
   *
   * This is the rotator's full identity alongside `kind` and the state below —
   * both transforms operate purely on the padded width (`fht_kac` derives its
   * segment size as `2^floor_log2(padded_dim)`), so the original unpadded `dim`
   * is not part of the rotator.
   */
  int64_t padded_dim = 0;
  /**
   * `padded_dim x padded_dim` row-major random orthogonal matrix `R`; rotate()
   * maps each row `x` to `R pad(x)`. Empty unless `kind == rotator_kind::matmul`.
   */
  raft::device_matrix<T, int64_t, raft::row_major> rotation_matrix;
  /**
   * Packed sign bits of the four Kac's-walk passes (`4 * padded_dim / 8` bytes).
   * Empty unless `kind == rotator_kind::fht_kac`.
   */
  raft::device_vector<uint8_t, int64_t> flip_bits;

  /** @brief Construct an empty (uninitialized) rotator. */
  explicit rotator(raft::resources const& res)
    : rotation_matrix(raft::make_device_matrix<T, int64_t, raft::row_major>(res, 0, 0)),
      flip_bits(raft::make_device_vector<uint8_t, int64_t>(res, 0))
  {
  }

  using view_type       = rotator_view<T>;
  using const_view_type = rotator_view<const T>;

  /** A non-owning view of the rotator. */
  [[nodiscard]] auto view() noexcept -> view_type
  {
    return {kind, padded_dim, rotation_matrix.view(), flip_bits.view()};
  }
  /** A read-only non-owning view of the rotator. */
  [[nodiscard]] auto view() const noexcept -> const_view_type
  {
    return {kind, padded_dim, rotation_matrix.view(), flip_bits.view()};
  }
};

/**
 * @brief Creates a random rotation independent of the input data.
 *
 * The working dimension is `dim` rounded up to a multiple of 32 and must be
 * below 65536. Keep the returned state to apply the same transform again;
 * regenerating it from a seed can depend on the GPU and library version.
 *
 * @param[in] res raft resource
 * @param[in] dim logical input dimension, positive
 * @param[in] kind rotation implementation
 * @param[in] seed seed used to generate the rotation state
 * @return an owning rotator with device-resident state
 */
auto make_rotator(raft::resources const& res,
                  int64_t dim,
                  rotator_kind kind = rotator_kind::fht_kac,
                  uint64_t seed     = 12345ULL) -> rotator<float>;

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
 * Reuse the same rotator to apply an identical transform to other rows, such as
 * queries or centroids.
 *
 * Usage example:
 * @code{.cpp}
 * auto rotated = raft::make_device_matrix<float, int64_t>(res, n_queries, rotator.padded_dim);
 * cuvs::preprocessing::rotation::rotate(res, rotator, queries, rotated.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] rotator a rotation state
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

/** @} */  // end of group rotation

}  // namespace preprocessing::rotation
}  // namespace CUVS_EXPORT cuvs
