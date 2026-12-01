/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/mdarray.hpp>
#include <raft/core/resources.hpp>

#include <cuvs/core/dataset/type.hpp>
#include <cuvs/core/export.hpp>

#include <cstdint>
#include <optional>
#include <type_traits>

namespace CUVS_EXPORT cuvs {
namespace preprocessing {
namespace quantize {
namespace rabitq {

/**
 * @defgroup rabitq_types RaBitQ representation types
 *
 * @{
 */

/**
 * @brief Random-rotation implementation used before quantization.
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
 * @brief Rule used to derive the per-vector reconstruction scale `delta`.
 *
 * Used when quantize() requests reconstruction factors. Distance factors do not depend
 * on this setting.
 *
 * In the formulas below, `code` means the signed levels `c - (2^ex_bits - 0.5)` of the stored
 * code values `c`, not `c` itself.
 *
 * - `reconstruction`: `delta = (|residual| / |code|) * cos(residual, code)`; minimizes
 *   reconstruction error.
 * - `unbiased`: `delta = (|residual| / |code|) / cos(residual, code)`; unbiased inner-product
 *   estimate.
 * - `plain`: `delta = |residual| / |code|`; preserves the residual norm, no angular correction.
 */
enum class delta_kind : uint8_t { reconstruction = 0, unbiased = 1, plain = 2 };

/** Factors retained by the allocating quantize() API. */
enum class factor_mode : uint8_t {
  /** Store the distance-factor triplet only. */
  distance,
  /** Store only `delta` and `vl` for affine reconstruction. */
  reconstruction,
  /** Also store `delta` and `vl` for `delta * code + vl` reconstruction. */
  distance_and_reconstruction
};

/**
 * @brief RaBitQ quantizer parameters.
 *
 * These parameters fully describe the quantizer: RaBitQ is data-oblivious, so
 * none of them are learned from a dataset (see quantize).
 */
struct params {
  /**
   * Number of *extended* bits per dimension. The total code width is
   * `ex_bits + 1` bits (one sign bit plus `ex_bits` magnitude bits), so
   * `ex_bits = 0` is plain 1-bit RaBitQ and `ex_bits = 3` is the common
   * 4-bit configuration. `ex_bits = 8` needs `uint16_t` codes; `uint8_t` codes are
   * rejected.
   *
   * Possible value range: [0, 8].
   */
  uint32_t ex_bits = 3;
  /** Random-rotation implementation. */
  rotator_kind rotator = rotator_kind::fht_kac;
  /**
   * Seed for the RNGs that draw the rotation state and the random probe
   * vectors used to estimate the constant scaling factor.
   */
  uint64_t seed = 12345ULL;
  /** Rule used to derive the per-vector `delta` / `vl` pair. */
  delta_kind delta_mode = delta_kind::reconstruction;
  /**
   * When true, every vector is quantized with a single pre-estimated scaling
   * factor (`encoder::const_scaling_factor`) instead of running the
   * per-vector rescale search. This is substantially faster and is the
   * recommended setting; disable it to trade build throughput for slightly
   * tighter codes.
   */
  bool use_fast = true;
  /** Number of samples in the coarse stage of the per-vector rescale search. */
  uint32_t coarse_samples = 64;
  /** Number of samples in the refinement stage of the per-vector rescale search. */
  uint32_t fine_samples = 64;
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
 * @brief Random rotation applied to the data before quantization.
 *
 * The rotator carries no learned information - its state is drawn from
 * `params::seed` - but it *is* part of the code representation: codes produced
 * with one rotator are only comparable to queries transformed by the very same
 * rotator. There is deliberately no serialization API here, so the caller owns
 * this object and is responsible for keeping it alongside the codes, by
 * embedding the buffers below in its own index format. Quantizing again with
 * the same `params` reproduces the rotation state only with the same padded
 * width, GPU model and library version.
 *
 * A rotator is an independent peer of the encoder: neither contains the
 * other, and a single rotator may be shared by several encoders.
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
 * @brief Stores the (data-independent) configuration used to quantize rotated residuals.
 *
 * RaBitQ needs no training data, so this is plain metadata plus the single
 * scalar estimated at init time. Like the rotator, it is owned by the caller
 * and has no serialization API - it is cheap to rebuild from `params` and
 * `dim`.
 */
struct encoder {
  /** Parameters used to build this encoder. */
  params params_quantizer;
  /**
   * Scaling factor shared by all vectors on the `params::use_fast` path,
   * estimated from random Gaussian probe vectors at init time.
   * Left at 1.0 (and unused) when `params::use_fast` is false.
   */
  float const_scaling_factor = 1.0f;
  /** Dimensionality of the un-rotated input vectors. */
  int64_t dim = 0;
  /** Working dimension: `dim` rounded up to a multiple of 32. */
  int64_t padded_dim = 0;
};

/**
 * @brief Non-owning view of a quantizer, with the constness semantics of an mdspan.
 *
 * The encoder holds no buffers, so it is its own view.
 *
 * @tparam T element type of the rotation matrix, possibly const
 */
template <typename T = float>
struct quantizer_view {
  /** Rotation applied before encoding. */
  rotator_view<T> rotator;
  /** Encoder applied to the rotated residuals. */
  rabitq::encoder encoder;
  /** Optional centroid in the original, unpadded input space. */
  std::optional<raft::device_vector_view<T, int64_t>> centroid;

  /** A mutable view decays to the read-only one, the way an mdspan does. */
  template <typename U>
    requires(!std::is_const_v<T> && std::is_same_v<U, const T>)
  operator quantizer_view<U>() const noexcept  // NOLINT(google-explicit-constructor)
  {
    return {rotator,
            encoder,
            centroid ? std::make_optional(raft::make_const_mdspan(*centroid)) : std::nullopt};
  }
};

/**
 * @brief A RaBitQ quantizer: the rotator and the encoder applied after it.
 *
 * Created by quantize() and owned by the returned dataset. It holds the exact
 * rotation and encoder state and, when centering is requested, the original
 * unpadded centroid. Access it through the dataset's manifest view; rotate()
 * accepts that view's rotator to transform queries into the same space.
 *
 * @tparam T element type of the rotation matrix
 */
template <typename T = float>
struct quantizer {
  /** Rotation applied before encoding. */
  rabitq::rotator<T> rotator;
  /** Encoder applied to the rotated residuals. */
  rabitq::encoder encoder;
  /** Optional owned centroid in the original, unpadded input space.
   * Empty when quantize() is called without a centroid. */
  std::optional<raft::device_vector<T, int64_t>> centroid;

  /** @brief Construct an empty (uninitialized) quantizer. */
  explicit quantizer(raft::resources const& res) : rotator(res) {}

  using view_type       = quantizer_view<T>;
  using const_view_type = quantizer_view<const T>;

  /** A non-owning view of the quantizer. */
  [[nodiscard]] auto view() noexcept -> view_type
  {
    return {
      rotator.view(), encoder, centroid ? std::make_optional(centroid->view()) : std::nullopt};
  }
  /** A read-only non-owning view of the quantizer. */
  [[nodiscard]] auto view() const noexcept -> const_view_type
  {
    return {
      rotator.view(), encoder, centroid ? std::make_optional(centroid->view()) : std::nullopt};
  }
};

/** @} */  // end of group rabitq_types

}  // namespace rabitq
}  // namespace quantize
}  // namespace preprocessing

/**
 * RaBitQ-quantized dataset specification.
 *
 * The data holds everything that scales with the number of rows:
 *   - `codes` [n_rows, padded_dim]: one `CodeT` per padded dimension, each holding an
 *     unsigned `ex_bits + 1` bit value;
 *   - optional `factors` [n_rows, 3]: the per-row `(f_add, f_rescale, f_error)` triplet.
 *   - optional `delta` and `vl` [n_rows]: affine reconstruction factors requested
 *     in either mode that requests reconstruction factors.
 * quantize() constructs this dataset and can additionally retain `delta` and `vl`.
 *
 * The manifest is the RaBitQ quantizer (rotator and encoder) that produced them. It also knows the
 * logical dimension `dim`, which the codes cannot tell: their width is padded to a multiple of 32.
 * When centering is requested, the manifest owns the unrotated centroid as well.
 *
 * @tparam MathT the element type of the rotation matrix of the quantizer
 * @tparam CodeT the element type of the codes (`uint8_t` or `uint16_t`)
 * @tparam CodePolicy the container policy of the codes (elements of `CodeT`)
 * @tparam FactorPolicy the container policy of the factors (elements of `float`)
 */
template <typename MathT, typename CodeT, typename CodePolicy, typename FactorPolicy>
struct rabitq_spec {
  using codes_type =
    raft::mdarray<CodeT, raft::matrix_extent<int64_t>, raft::layout_c_contiguous, CodePolicy>;
  using factors_type =
    raft::mdarray<float, raft::matrix_extent<int64_t>, raft::layout_c_contiguous, FactorPolicy>;

  using vector_type =
    raft::mdarray<float, raft::vector_extent<int64_t>, raft::layout_c_contiguous, FactorPolicy>;

  // The codes and the factors of the same rows, owning or viewed alike.
  template <typename CodesT, typename FactorsT, typename VectorT>
  struct data_of {
    CodesT codes;
    std::optional<FactorsT> factors;
    std::optional<VectorT> delta;
    std::optional<VectorT> vl;
  };
  using data_type            = data_of<codes_type, factors_type, vector_type>;
  using data_view_type       = data_of<typename codes_type::view_type,
                                       typename factors_type::view_type,
                                       typename vector_type::view_type>;
  using const_data_view_type = data_of<typename codes_type::const_view_type,
                                       typename factors_type::const_view_type,
                                       typename vector_type::const_view_type>;

  // The element type of the rotation matrix; the input and the factors are always `float`.
  using math_type = MathT;

  using manifest_type            = preprocessing::quantize::rabitq::quantizer<math_type>;
  using manifest_view_type       = preprocessing::quantize::rabitq::quantizer_view<math_type>;
  using const_manifest_view_type = preprocessing::quantize::rabitq::quantizer_view<const math_type>;

  template <typename T, typename IdxT>
  struct apply {
    // The dataset stores codes, but it still represents vectors of `T`.
    using value_type = std::remove_cv_t<T>;
    using index_type = std::remove_cv_t<IdxT>;
    using code_type  = CodeT;
    // NOTE: re-exported rather than declared here, so that they do not belong to one instantiation
    // of `apply`; qualified lookup into `apply` does not reach the enclosing spec on its own.
    using math_type                = rabitq_spec::math_type;
    using codes_type               = rabitq_spec::codes_type;
    using factors_type             = rabitq_spec::factors_type;
    using data_type                = rabitq_spec::data_type;
    using data_view_type           = rabitq_spec::data_view_type;
    using const_data_view_type     = rabitq_spec::const_data_view_type;
    using manifest_type            = rabitq_spec::manifest_type;
    using manifest_view_type       = rabitq_spec::manifest_view_type;
    using const_manifest_view_type = rabitq_spec::const_manifest_view_type;

    [[nodiscard]] static auto get_data_view(data_type& data) noexcept -> data_view_type
    {
      return {data.codes.view(),
              data.factors ? std::make_optional(data.factors->view()) : std::nullopt,
              data.delta ? std::make_optional(data.delta->view()) : std::nullopt,
              data.vl ? std::make_optional(data.vl->view()) : std::nullopt};
    }
    [[nodiscard]] static auto get_data_const_view(const data_type& data) noexcept
      -> const_data_view_type
    {
      return {data.codes.view(),
              data.factors ? std::make_optional(data.factors->view()) : std::nullopt,
              data.delta ? std::make_optional(data.delta->view()) : std::nullopt,
              data.vl ? std::make_optional(data.vl->view()) : std::nullopt};
    }
    [[nodiscard]] static auto get_data_const_view(data_view_type data) noexcept
      -> const_data_view_type
    {
      return {
        raft::make_const_mdspan(data.codes),
        data.factors ? std::make_optional(raft::make_const_mdspan(*data.factors)) : std::nullopt,
        data.delta ? std::make_optional(raft::make_const_mdspan(*data.delta)) : std::nullopt,
        data.vl ? std::make_optional(raft::make_const_mdspan(*data.vl)) : std::nullopt};
    }
    // NOTE: the shape accessors take the data and the manifest in either form - the storage an
    // owning dataset holds, or the views a `dataset_view` holds.
    [[nodiscard]] static auto get_n_rows(const auto& data) noexcept -> index_type
    {
      return static_cast<index_type>(data.codes.extent(0));
    }
    [[nodiscard]] static auto get_dim(const auto&, const auto& manifest) noexcept -> uint32_t
    {
      return static_cast<uint32_t>(manifest.encoder.dim);
    }
    [[nodiscard]] static auto get_manifest_view(manifest_type& manifest) noexcept
      -> manifest_view_type
    {
      return manifest.view();
    }
    [[nodiscard]] static auto get_manifest_const_view(const manifest_type& manifest) noexcept
      -> const_manifest_view_type
    {
      return manifest.view();
    }
    [[nodiscard]] static auto get_manifest_const_view(manifest_view_type manifest) noexcept
      -> const_manifest_view_type
    {
      return manifest;
    }
  };
};

template <typename T,
          typename IdxT,
          typename MathT,
          typename CodeT,
          typename CodePolicy,
          typename FactorPolicy>
using rabitq_dataset = dataset<T, IdxT, rabitq_spec<MathT, CodeT, CodePolicy, FactorPolicy>>;
template <typename T, typename IdxT, typename MathT = float, typename CodeT = uint8_t>
using device_rabitq_dataset =
  rabitq_dataset<T,
                 IdxT,
                 MathT,
                 CodeT,
                 raft::device_accessor<raft::device_container_policy<CodeT>>,
                 raft::device_accessor<raft::device_container_policy<float>>>;
/** The codes and the factors are on host; the manifest (the quantizer) is on device. */
template <typename T, typename IdxT, typename MathT = float, typename CodeT = uint8_t>
using host_rabitq_dataset = rabitq_dataset<T,
                                           IdxT,
                                           MathT,
                                           CodeT,
                                           raft::host_accessor<raft::host_container_policy<CodeT>>,
                                           raft::host_accessor<raft::host_container_policy<float>>>;

/** A read-only non-owning view of a RaBitQ-quantized dataset in device memory. */
template <typename T, typename IdxT, typename MathT = float, typename CodeT = uint8_t>
using device_rabitq_dataset_view =
  typename device_rabitq_dataset<T, IdxT, MathT, CodeT>::const_view_type;

}  // namespace CUVS_EXPORT cuvs
