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
#include <variant>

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

  using matrix_type    = raft::device_matrix_view<T, int64_t, raft::row_major>;
  using flip_bits_type = raft::device_vector_view<flip_type, int64_t>;

  /** Working dimension: logical width rounded up to a multiple of 32. */
  int64_t padded_dim = 0;
  /** Dense rotation matrix or packed FHT/Kac sign-flip bits. */
  std::variant<matrix_type, flip_bits_type> state;

  /** The implementation is determined by the active state. */
  [[nodiscard]] auto kind() const noexcept -> rotator_kind
  {
    return std::holds_alternative<matrix_type>(state) ? rotator_kind::matmul
                                                      : rotator_kind::fht_kac;
  }
  [[nodiscard]] auto rotation_matrix() const -> matrix_type { return std::get<matrix_type>(state); }
  [[nodiscard]] auto flip_bits() const -> flip_bits_type { return std::get<flip_bits_type>(state); }

  /** A mutable view decays to the read-only one, the way an mdspan does. */
  template <typename U>
    requires(!std::is_const_v<T> && std::is_same_v<U, const T>)
  operator rotator_view<U>() const noexcept  // NOLINT(google-explicit-constructor)
  {
    return std::visit(
      [&](auto buffer) -> rotator_view<U> { return {padded_dim, raft::make_const_mdspan(buffer)}; },
      state);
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

  using matrix_type    = raft::device_matrix<T, int64_t, raft::row_major>;
  using flip_bits_type = raft::device_vector<uint8_t, int64_t>;
  using state_type     = std::variant<matrix_type, flip_bits_type>;

  /** Working dimension: logical width rounded up to a multiple of 32. */
  int64_t padded_dim;
  /**
   * Either a row-major `padded_dim x padded_dim` orthogonal matrix, or the packed
   * sign bits of four FHT/Kac passes (`4 * padded_dim / 8` bytes).
   */
  state_type state;

  /**
   * @brief Construct a random rotation using the requested implementation.
   *
   * @param[in] res raft resource
   * @param[in] dim positive logical width; rounded up to a multiple of 32, below 65536
   * @param[in] kind rotation implementation; unsupported dimension/device combinations throw
   * @param[in] seed seed used to generate the rotation state
   */
  rotator(raft::resources const& res, int64_t dim, rotator_kind kind, uint64_t seed = 12345ULL);

  /**
   * @brief Construct an FHT/Kac rotation when supported, otherwise use dense GEMM.
   *
   * Selection checks the padded width and the device's shared-memory limit.
   * @param[in] res raft resource
   * @param[in] dim positive logical width; rounded up to a multiple of 32, below 65536
   * @param[in] seed seed used to generate the rotation state
   */
  rotator(raft::resources const& res, int64_t dim, uint64_t seed = 12345ULL);

  /**
   * @brief Adopt an existing device matrix or packed flip-bit buffer without copying.
   *
   * Checks the state shape and device support. The working width is derived
   * from the buffer shape; no random state is generated.
   * @param[in] res raft resource
   * @param[in] state existing rotation state whose ownership is transferred
   */
  rotator(raft::resources const& res, state_type state);

  /** The implementation is determined by the active state. */
  [[nodiscard]] auto kind() const noexcept -> rotator_kind
  {
    return std::holds_alternative<matrix_type>(state) ? rotator_kind::matmul
                                                      : rotator_kind::fht_kac;
  }
  [[nodiscard]] auto rotation_matrix() -> matrix_type& { return std::get<matrix_type>(state); }
  [[nodiscard]] auto rotation_matrix() const -> matrix_type const&
  {
    return std::get<matrix_type>(state);
  }
  [[nodiscard]] auto flip_bits() -> flip_bits_type& { return std::get<flip_bits_type>(state); }
  [[nodiscard]] auto flip_bits() const -> flip_bits_type const&
  {
    return std::get<flip_bits_type>(state);
  }

  using view_type       = rotator_view<T>;
  using const_view_type = rotator_view<const T>;

  /** A non-owning view of the rotator. */
  [[nodiscard]] auto view() noexcept -> view_type
  {
    return std::visit([&](auto& buffer) -> view_type { return {padded_dim, buffer.view()}; },
                      state);
  }
  /** A read-only non-owning view of the rotator. */
  [[nodiscard]] auto view() const noexcept -> const_view_type
  {
    return std::visit(
      [&](auto const& buffer) -> const_view_type { return {padded_dim, buffer.view()}; }, state);
  }
};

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
 * Power-of-two FHT warp execution requires 16-byte aligned output and,
 * for full-width input, 16-byte aligned input. Unsupported alignment throws.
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
 */
void rotate(raft::resources const& res,
            rotator_view<const float> rotator,
            raft::device_matrix_view<const float, int64_t, raft::row_major> in,
            raft::device_matrix_view<float, int64_t, raft::row_major> out);

/** @} */  // end of group rotation

}  // namespace preprocessing::rotation
}  // namespace CUVS_EXPORT cuvs
