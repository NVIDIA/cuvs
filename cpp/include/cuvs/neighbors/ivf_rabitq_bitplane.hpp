/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_fp16.h>

#include <cuvs/core/export.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/preprocessing/quantize/rabitq.hpp>

#include <raft/core/device_csr_matrix.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/resources.hpp>

#include <cstdint>
#include <istream>
#include <optional>
#include <ostream>
#include <string>
#include <type_traits>
#include <vector>

namespace CUVS_EXPORT cuvs {
namespace neighbors {
namespace ivf_rabitq {

/**
 * @defgroup ivf_rabitq_cpp_bitplane_index_params IVF-RaBitQ bit-plane index build parameters
 * @{
 */
/** The random rotation applied before quantization. */
enum class rotation_kind : uint8_t {
  /**
   * A Haar-random orthogonal matrix (QR of a Gaussian matrix, with the signs of the diagonal of R
   * folded into Q), stored in the index and applied with a fixed-order kernel. The failure
   * probabilities of `range_search_params` hold for this rotation.
   */
  haar = 0,
  /**
   * The fast Hadamard transform with Kac's walk of `cuvs::preprocessing::quantize::rabitq`
   * (`rotator_kind::fht_kac`): cheaper to apply and to store, but not Haar distributed. The
   * failure probabilities are then the Haar-model values, not guarantees.
   */
  fht_kac = 1,
};

/** Storage type of the level-0 correction factors. */
enum class factor_dtype : uint8_t {
  /** 16 bytes per row. */
  float32 = 0,
  /**
   * 8 bytes per row: fp16 values scaled by a per-list fp32 maximum. The decision bound adds the
   * rounding of the stored values (the error factors are rounded up), so decisions stay rigorous;
   * the slightly wider bound leaves a few more pairs to the next level.
   */
  float16 = 1,
};

/**
 * @brief Build parameters of an IVF-RaBitQ bit-plane index (`bitplane_index`).
 *
 * A bit-plane index stores the RaBitQ codes of `cuvs::preprocessing::quantize::rabitq` (a
 * `bits_per_dim`-bit code per padded dimension of each vector's rotated residual to its IVF list
 * centroid) most significant bits first, split into code levels: level `k` holds the next
 * `level_bits[k]` bits of every dimension, as a bit stream per row. Levels `0..k` together are a
 * valid shorter code (a prefix), and every prefix has its own correction factors. A range search
 * scans level 0 of the probed lists, reads further levels only for the pairs a prefix cannot
 * decide, and reads the vector itself only for the pairs no level decides.
 *
 * Supported metrics: `L2Expanded` (squared Euclidean distance), `InnerProduct` and
 * `CosineExpanded` (`1 - cos`; vectors are normalized before clustering and quantization; a
 * zero-norm query or vector has no cosine and is never in range, as `range_search.hpp` defines).
 *
 * An index holds at most 2^31 - 1 rows of at most 4096 dimensions.
 *
 * See `bitplane_memory` for the memory an index takes.
 */
struct bitplane_index_params : cuvs::neighbors::index_params {
  /** The number of inverted lists (clusters), at most `cuvs::util::kMaxIvfNLists`. */
  uint32_t n_lists = 1024;
  /** The number of code bits per dimension, in [1, 8]. */
  uint32_t bits_per_dim = 6;
  /**
   * The bits of every code level, most significant first; they sum to `bits_per_dim`. Level 0 is
   * the level the search scans: 1, 2 or 4 bits. Later levels: 1 to 4 bits each. Empty: 2-bit
   * levels (e.g. {2, 2, 2} for 6 bits; `bits_per_dim` must then be even). A 1-bit level 0 scans
   * the least data per row (for very large indexes); wider first levels decide more pairs at once.
   */
  std::vector<uint32_t> level_bits;
  /** Storage type of the level-0 factors (the ones every scanned row reads). */
  factor_dtype level0_factors = factor_dtype::float32;
  /** The number of iterations searching for k-means centers. */
  uint32_t kmeans_n_iters = 20;
  /**
   * The k-means that trains the list centers: balanced (`KMeansBalanced`, the default: lists of
   * about equal size) or Lloyd's (`KMeans`: random initial centers from the training sample, at
   * most `kmeans_n_iters` iterations, squared L2 distances for every metric, rows normalized for
   * cosine; rows are then assigned to their nearest center in L2).
   *
   * A range search may prefer Lloyd's on clustered data: its centers follow the clusters, so
   * each query's answer lies in fewer lists, the calibrated probe margins are tighter, and fewer
   * rows are scanned for the same recall. The price is list-size skew: the work of a query
   * depends on how large the lists it probes are, which widens the latency tail, and a batch
   * whose queries probe the same large lists scans them in fewer, longer work units; the skew
   * grows with the dataset, so check the list sizes (`list_sizes()`) at very large sizes.
   */
  cuvs::cluster::kmeans::kmeans_type kmeans_type =
    cuvs::cluster::kmeans::kmeans_type::KMeansBalanced;
  /** The number of data vectors per cluster used to train the k-means centers (at least 1). */
  uint32_t max_train_points_per_cluster = 256;
  /** The random rotation applied before quantization. */
  rotation_kind rotation = rotation_kind::haar;
  /**
   * Quantize every vector with one pre-estimated scaling factor (faster build). When false, each
   * vector's code is found by a rescale search, which gives slightly tighter codes. See
   * `cuvs::preprocessing::quantize::rabitq::params::use_fast`.
   */
  bool fast_quantize = true;
  /**
   * Seed of the random rotation. The rotation is stored in the index, so searches do not depend on
   * the GPU; a rebuild from the same data and seed can differ, though, on another GPU type (the
   * Gaussian draw depends on the launch geometry) and in the last bits of the k-means centers
   * (which accumulate with atomics).
   */
  uint64_t seed = 12345ULL;
  /**
   * The number of leading code levels (and their factors) kept in device memory; 0 keeps every
   * level there. Level 0 is always in device memory. (Levels in host memory are not supported
   * yet: 0 or the number of levels.)
   */
  uint32_t device_levels = 0;
  /**
   * The number of rows encoded per batch. The dataset is read in order, batch by batch (a host
   * dataset through two pinned staging buffers), and each batch's codes are written to their list
   * positions. A batch needs about `batch_size * (9 * padded_dim + 64)` bytes of device memory
   * (two fp32 rows and one code byte per dimension, the staged rows, per-row scratch), on top of
   * the index, `n_rows * 24` bytes of labels and permutations, and the k-means trainset
   * (`max_train_points_per_cluster * n_lists * dim * 4` bytes).
   */
  int64_t batch_size = int64_t{1} << 16;
};
/**
 * @}
 */

static_assert(std::is_aggregate_v<bitplane_index_params>);

/**
 * @defgroup ivf_rabitq_cpp_bitplane_index IVF-RaBitQ bit-plane index
 * @{
 */
/**
 * @brief An IVF-RaBitQ index with its codes stored as most-significant-first code levels.
 *
 * Rows are stored list by list ("positions"): the rows of list `l` occupy positions
 * `[list_offsets()[l], list_offsets()[l + 1])`, and `indices()` maps a position to the row's index
 * in the dataset. Code levels and factors are in position order.
 *
 * The index does not own the rows its exact level reads: they are attached with `update_rows`
 * (the device-memory build attaches its dataset, as CAGRA keeps its dataset), must outlive every
 * search, and are not serialized.
 *
 * @tparam T data type of the rows (`float` or `half`)
 * @tparam IdxT type of the indices in the source dataset
 */
template <typename T, typename IdxT>
struct bitplane_index : cuvs::neighbors::index {
  static_assert(std::is_same_v<IdxT, int64_t>, "IdxT must be int64_t");
  using index_params_type = ivf_rabitq::bitplane_index_params;
  using index_type        = IdxT;
  using value_type        = T;

  bitplane_index(const bitplane_index&)                    = delete;
  bitplane_index(bitplane_index&&)                         = default;
  auto operator=(const bitplane_index&) -> bitplane_index& = delete;
  auto operator=(bitplane_index&&) -> bitplane_index&      = default;
  ~bitplane_index()                                        = default;

  /** @brief Construct an empty index. */
  explicit bitplane_index(raft::resources const& res);

  /**
   * @brief Construct an index of the given shape, its arrays allocated but not filled.
   *
   * @param[in] res raft resources
   * @param[in] metric distance metric
   * @param[in] n_rows number of rows
   * @param[in] dim dimensionality of the rows
   * @param[in] n_lists number of IVF lists
   * @param[in] level_bits the bits of every code level (see `bitplane_index_params`)
   * @param[in] rotation the random rotation
   * @param[in] level0_factors storage type of the level-0 factors
   * @param[in] device_levels the number of leading levels in device memory (0: every level)
   */
  bitplane_index(raft::resources const& res,
                 cuvs::distance::DistanceType metric,
                 int64_t n_rows,
                 uint32_t dim,
                 uint32_t n_lists,
                 const std::vector<uint32_t>& level_bits,
                 rotation_kind rotation,
                 factor_dtype level0_factors = factor_dtype::float32,
                 uint32_t device_levels      = 0);

  /** Distance metric. */
  [[nodiscard]] auto metric() const noexcept -> cuvs::distance::DistanceType { return metric_; }
  /** Number of indexed rows. */
  [[nodiscard]] auto size() const noexcept -> IdxT { return n_rows_; }
  /** Dimensionality of the rows. */
  [[nodiscard]] auto dim() const noexcept -> uint32_t { return dim_; }
  /** Dimensionality of the codes: `dim` rounded up to a multiple of 64. */
  [[nodiscard]] auto padded_dim() const noexcept -> uint32_t { return padded_dim_; }
  /** Number of IVF lists. */
  [[nodiscard]] auto n_lists() const noexcept -> uint32_t { return n_lists_; }
  /** Code bits per dimension (the sum of `level_bits()`). */
  [[nodiscard]] auto bits_per_dim() const noexcept -> uint32_t { return bits_per_dim_; }
  /** The bits of every code level, most significant first. */
  [[nodiscard]] auto level_bits() const noexcept -> const std::vector<uint32_t>&
  {
    return level_bits_;
  }
  /** Number of code levels. */
  [[nodiscard]] auto n_levels() const noexcept -> uint32_t
  {
    return static_cast<uint32_t>(level_bits_.size());
  }
  /** Bytes of one row of level `k` (`padded_dim * level_bits()[k] / 8`). */
  [[nodiscard]] auto level_row_bytes(uint32_t k) const noexcept -> uint64_t
  {
    return uint64_t{padded_dim_} * level_bits_[k] / 8;
  }
  /** The random rotation. */
  [[nodiscard]] auto rotation() const noexcept -> rotation_kind { return rotation_; }
  /** Storage type of the level-0 factors. */
  [[nodiscard]] auto level0_factor_dtype() const noexcept -> factor_dtype { return f0_dtype_; }
  /** The number of leading levels kept in device memory. */
  [[nodiscard]] auto device_levels() const noexcept -> uint32_t { return device_levels_; }

  /**
   * Device-accessible pointer to the codes of level `k` [n_rows, level_row_bytes(k)]: dimension
   * `d` of a row at bits `[d b, d b + b)` of the row's little-endian bit stream (`b` the level's
   * bits). The level holds bits `[B - P_k, B - P_k + b)` of every `B`-bit code, with `P_k` the
   * bits of levels `0..k`.
   */
  [[nodiscard]] auto level_data(uint32_t k) const noexcept -> const uint8_t*
  {
    return codes_.data_handle() + level_code_offsets_[k];
  }
  [[nodiscard]] auto level_data(uint32_t k) noexcept -> uint8_t*
  {
    return codes_.data_handle() + level_code_offsets_[k];
  }
  /**
   * Device-accessible pointer to the fp32 factors of code level `k` [n_rows, 4] (null for level 0
   * with fp16 factors). Level `k`'s code is the prefix of levels `0..k`; its factors are
   * `(f_rescale, f_add, f_error, f_rescale * |y|)` in the score form of the metric (see the
   * developer notes of the implementation).
   */
  [[nodiscard]] auto level_factor_data(uint32_t k) const noexcept -> const float*
  {
    if (k == 0 && f0_dtype_ == factor_dtype::float16) { return nullptr; }
    return factors_.data_handle() + (static_cast<int64_t>(k) - factor_level_shift()) * n_rows_ * 4;
  }
  [[nodiscard]] auto level_factor_data(uint32_t k) noexcept -> float*
  {
    if (k == 0 && f0_dtype_ == factor_dtype::float16) { return nullptr; }
    return factors_.data_handle() + (static_cast<int64_t>(k) - factor_level_shift()) * n_rows_ * 4;
  }
  /** fp16 level-0 factors [n_rows, 4] (empty unless `level0_factor_dtype()` is float16). */
  [[nodiscard]] auto level0_factors_half() const noexcept
    -> raft::device_matrix_view<const half, int64_t, raft::row_major>
  {
    return raft::make_const_mdspan(factors0_half_.view());
  }
  [[nodiscard]] auto level0_factors_half() noexcept
    -> raft::device_matrix_view<half, int64_t, raft::row_major>
  {
    return factors0_half_.view();
  }
  /**
   * Per-list scales of the fp16 level-0 factors [n_lists, 4].
   *
   * A stored value times its list's scale is the factor (empty unless `level0_factor_dtype()` is
   * float16).
   */
  [[nodiscard]] auto level0_factor_scales() const noexcept
    -> raft::device_matrix_view<const float, int64_t, raft::row_major>
  {
    return raft::make_const_mdspan(factor0_scales_.view());
  }
  [[nodiscard]] auto level0_factor_scales() noexcept
    -> raft::device_matrix_view<float, int64_t, raft::row_major>
  {
    return factor0_scales_.view();
  }
  /** Every level's codes, concatenated in level order. */
  [[nodiscard]] auto codes() const noexcept -> raft::device_vector_view<const uint8_t, int64_t>
  {
    return raft::make_const_mdspan(codes_.view());
  }
  /** Every fp32 factor, concatenated in level order ([n_levels or n_levels - 1, n_rows, 4]). */
  [[nodiscard]] auto factors() const noexcept -> raft::device_vector_view<const float, int64_t>
  {
    return raft::make_const_mdspan(factors_.view());
  }

  /** IVF list centroids [n_lists, dim]. */
  [[nodiscard]] auto centers() noexcept
    -> raft::device_matrix_view<float, int64_t, raft::row_major>;
  [[nodiscard]] auto centers() const noexcept
    -> raft::device_matrix_view<const float, int64_t, raft::row_major>;
  /** Upward-rounded L2 norms of the centroids [n_lists]. */
  [[nodiscard]] auto center_norms() noexcept -> raft::device_vector_view<float, int64_t>;
  [[nodiscard]] auto center_norms() const noexcept
    -> raft::device_vector_view<const float, int64_t>;
  /** Rotated, zero-padded centroids [n_lists, padded_dim]. */
  [[nodiscard]] auto rotated_centers() noexcept
    -> raft::device_matrix_view<float, int64_t, raft::row_major>;
  [[nodiscard]] auto rotated_centers() const noexcept
    -> raft::device_matrix_view<const float, int64_t, raft::row_major>;
  /** First position of every list, and the total [n_lists + 1]. */
  [[nodiscard]] auto list_offsets() noexcept -> raft::device_vector_view<int64_t, int64_t>;
  [[nodiscard]] auto list_offsets() const noexcept
    -> raft::device_vector_view<const int64_t, int64_t>;
  /** Number of rows of every list [n_lists]. */
  [[nodiscard]] auto list_sizes() noexcept -> raft::device_vector_view<uint32_t, int64_t>;
  [[nodiscard]] auto list_sizes() const noexcept
    -> raft::device_vector_view<const uint32_t, int64_t>;
  /** Largest residual norm |x - c_l| of every list, rounded up [n_lists]. */
  [[nodiscard]] auto max_residual_norms() noexcept -> raft::device_vector_view<float, int64_t>;
  [[nodiscard]] auto max_residual_norms() const noexcept
    -> raft::device_vector_view<const float, int64_t>;
  /** Dataset index of the row at every position [n_rows]. */
  [[nodiscard]] auto indices() noexcept -> raft::device_vector_view<IdxT, int64_t>;
  [[nodiscard]] auto indices() const noexcept -> raft::device_vector_view<const IdxT, int64_t>;
  /** The Haar rotation matrix [padded_dim, padded_dim] (empty for `rotation_kind::fht_kac`). */
  [[nodiscard]] auto rotation_matrix() noexcept
    -> raft::device_matrix_view<float, int64_t, raft::row_major>;
  [[nodiscard]] auto rotation_matrix() const noexcept
    -> raft::device_matrix_view<const float, int64_t, raft::row_major>;
  /** The `fht_kac` rotator (empty for `rotation_kind::haar`). */
  [[nodiscard]] auto fht_rotator() const noexcept
    -> const cuvs::preprocessing::quantize::rabitq::rotator<float>&;
  [[nodiscard]] auto fht_rotator() noexcept
    -> cuvs::preprocessing::quantize::rabitq::rotator<float>&;
  /** The RaBitQ encoder the codes were made with. */
  [[nodiscard]] auto encoder() const noexcept
    -> const cuvs::preprocessing::quantize::rabitq::encoder&
  {
    return encoder_;
  }
  /**
   * For the build and the deserializer only: the encoder must be the one the codes were made with.
   */
  void set_encoder(const cuvs::preprocessing::quantize::rabitq::encoder& e) { encoder_ = e; }
  /**
   * Bound on the relative floating-point error of the rotation as applied to a vector.
   *
   * The measured orthogonality defect plus rounding, set at build time. It widens every code-level
   * bound slightly, so that floating-point error cannot flip a code decision.
   */
  [[nodiscard]] auto rotation_error() const noexcept -> float { return rotation_error_; }
  /**
   * Set the rotation's error bound (for the build and the deserializer only).
   *
   * A value below the rotation's actual error makes the code-level bounds non-rigorous.
   */
  void set_rotation_error(float e) noexcept { rotation_error_ = e; }

  /** The attached rows [n_rows, dim] in dataset order, if any. */
  [[nodiscard]] auto rows() const noexcept
    -> const std::optional<raft::device_matrix_view<const T, int64_t, raft::row_major>>&
  {
    return rows_;
  }
  /**
   * @brief Attach the rows the exact level reads (non-owning; they must outlive every search).
   *
   * @param[in] res raft resources
   * @param[in] rows the dataset rows [n_rows, dim] on device, in dataset order
   */
  void update_rows(raft::resources const& res,
                   raft::device_matrix_view<const T, int64_t, raft::row_major> rows);
  /**
   * @brief Attach rows in host memory that the device can access (pinned or managed memory).
   *
   * @param[in] res raft resources
   * @param[in] rows the dataset rows [n_rows, dim], in dataset order
   */
  void update_rows(raft::resources const& res,
                   raft::host_matrix_view<const T, int64_t, raft::row_major> rows);

 private:
  [[nodiscard]] auto factor_level_shift() const noexcept -> int64_t
  {
    return f0_dtype_ == factor_dtype::float16 ? 1 : 0;
  }

  cuvs::distance::DistanceType metric_ = cuvs::distance::DistanceType::L2Expanded;
  int64_t n_rows_                      = 0;
  uint32_t dim_                        = 0;
  uint32_t padded_dim_                 = 0;
  uint32_t n_lists_                    = 0;
  uint32_t bits_per_dim_               = 0;
  std::vector<uint32_t> level_bits_;
  std::vector<int64_t> level_code_offsets_;
  rotation_kind rotation_ = rotation_kind::haar;
  factor_dtype f0_dtype_  = factor_dtype::float32;
  uint32_t device_levels_ = 0;
  float rotation_error_   = 0;
  raft::device_matrix<float, int64_t, raft::row_major> centers_;
  raft::device_vector<float, int64_t> center_norms_;
  raft::device_matrix<float, int64_t, raft::row_major> rotated_centers_;
  raft::device_vector<int64_t, int64_t> list_offsets_;
  raft::device_vector<uint32_t, int64_t> list_sizes_;
  raft::device_vector<float, int64_t> max_residual_norms_;
  raft::device_vector<IdxT, int64_t> indices_;
  raft::device_vector<uint8_t, int64_t> codes_;
  raft::device_vector<float, int64_t> factors_;
  raft::device_matrix<half, int64_t, raft::row_major> factors0_half_;
  raft::device_matrix<float, int64_t, raft::row_major> factor0_scales_;
  raft::device_matrix<float, int64_t, raft::row_major> rotation_matrix_;
  cuvs::preprocessing::quantize::rabitq::rotator<float> fht_rotator_;
  cuvs::preprocessing::quantize::rabitq::encoder encoder_;
  std::optional<raft::device_matrix_view<const T, int64_t, raft::row_major>> rows_;
};
/**
 * @}
 */

/**
 * @defgroup ivf_rabitq_cpp_bitplane_memory IVF-RaBitQ bit-plane index memory
 * @{
 */
/** The memory a bit-plane index takes (see `bitplane_memory`). */
struct bitplane_memory_estimate {
  /** One code level. */
  struct level {
    uint32_t bits         = 0;  ///< code bits per dimension
    uint64_t code_bytes   = 0;  ///< n_rows * padded_dim * bits / 8
    uint64_t factor_bytes = 0;  ///< n_rows * 16 (or 8 for fp16 level-0 factors)
    bool on_device        = true;
  };
  std::vector<level> levels;
  /** Device memory of the index: levels and factors in device memory, lists, centroids, rotation.
   */
  uint64_t device_bytes = 0;
  /** Pinned host memory of the index: the levels kept in host memory. */
  uint64_t host_bytes = 0;
  /** The rows the exact level reads, wherever they are attached (`n_rows * dim * row_size`). */
  uint64_t row_bytes = 0;
};

/**
 * @brief The memory a bit-plane index of `n_rows` rows of `dim` dimensions takes with `params`.
 *
 * Example: 10^9 rows of D = 768 in 2^16 lists, `level_bits = {1, 2, 3}`, fp16 level-0 factors,
 * level 0 in device memory and levels 1 and 2 in host memory (`device_levels = 1`):
 * - level 0: 96 GB of codes + 8 GB of factors (device);
 * - level 1: 192 GB + 16 GB; level 2: 288 GB + 16 GB (host);
 * - ids, lists and centroids: about 8.4 GB (device);
 * - fp16 rows: 1.5 TB (attached with `update_rows`).
 *
 * @param[in] n_rows number of rows
 * @param[in] dim dimensionality
 * @param[in] params build parameters
 * @param[in] row_size bytes per element of the rows (2 for half, 4 for float)
 * @return the estimate
 */
auto bitplane_memory(int64_t n_rows,
                     uint32_t dim,
                     const bitplane_index_params& params,
                     size_t row_size = sizeof(half)) -> bitplane_memory_estimate;

/**
 * @}
 */

/**
 * @defgroup ivf_rabitq_cpp_bitplane_index_build IVF-RaBitQ bit-plane index build
 * @{
 */
/**
 * @brief Build a bit-plane index from a dataset in device memory, and attach it as the index's
 * rows.
 *
 * Usage example:
 * @code{.cpp}
 *   using namespace cuvs::neighbors;
 *   ivf_rabitq::bitplane_index_params params;
 *   params.metric       = cuvs::distance::DistanceType::InnerProduct;
 *   params.n_lists      = 4096;
 *   params.bits_per_dim = 6;
 *   params.level_bits   = {2, 2, 2};
 *   auto index = ivf_rabitq::build(res, params, dataset);
 * @endcode
 *
 * @param[in] res raft resources
 * @param[in] params build parameters
 * @param[in] dataset a row-major matrix [n_rows, dim] on device; it must outlive the index's
 *   searches (or be replaced with `update_rows`)
 * @return the index; row `i` of `dataset` has index `i`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::ivf_rabitq::bitplane_index_params& params,
           raft::device_matrix_view<const float, int64_t, raft::row_major> dataset)
  -> cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>;

/** @brief Build a bit-plane index from half-precision device rows (see the float overload). */
auto build(raft::resources const& res,
           const cuvs::neighbors::ivf_rabitq::bitplane_index_params& params,
           raft::device_matrix_view<const half, int64_t, raft::row_major> dataset)
  -> cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>;

/**
 * @brief Build a bit-plane index from a dataset in host memory (for example an mmap of a file).
 *
 * The dataset is read once in order for the labels and once for the codes, in batches of
 * `params.batch_size` rows staged through pinned buffers; only the codes and factors are kept. No
 * rows are attached: call `update_rows` before searching.
 *
 * @param[in] res raft resources
 * @param[in] params build parameters
 * @param[in] dataset a row-major matrix [n_rows, dim] on host
 * @return the index; row `i` of `dataset` has index `i`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::ivf_rabitq::bitplane_index_params& params,
           raft::host_matrix_view<const float, int64_t, raft::row_major> dataset)
  -> cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>;

/** @brief Build a bit-plane index from half-precision host rows (see the float overload). */
auto build(raft::resources const& res,
           const cuvs::neighbors::ivf_rabitq::bitplane_index_params& params,
           raft::host_matrix_view<const half, int64_t, raft::row_major> dataset)
  -> cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>;
/**
 * @}
 */

/**
 * @defgroup ivf_rabitq_cpp_bitplane_serialize IVF-RaBitQ bit-plane index serialize
 * @{
 */
/**
 * @brief Write a bit-plane index to a stream. The attached rows are not written.
 *
 * @param[in] res raft resources
 * @param[out] os the output stream
 * @param[in] index the index
 */
void serialize(raft::resources const& res,
               std::ostream& os,
               const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>& index);
/** @brief Write a bit-plane index with half-precision rows to a stream. */
void serialize(raft::resources const& res,
               std::ostream& os,
               const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>& index);
/**
 * @brief Write a bit-plane index to a file. The attached rows are not written.
 *
 * @param[in] res raft resources
 * @param[in] filename the file to write
 * @param[in] index the index
 */
void serialize(raft::resources const& res,
               const std::string& filename,
               const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>& index);
/** @brief Write a bit-plane index with half-precision rows to a file. */
void serialize(raft::resources const& res,
               const std::string& filename,
               const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>& index);
/**
 * @brief Read a bit-plane index from a stream written by `serialize`. Attach its rows with
 * `update_rows` before searching.
 *
 * @param[in] res raft resources
 * @param[in] is the input stream
 * @param[out] index the index
 */
void deserialize(raft::resources const& res,
                 std::istream& is,
                 cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>* index);
/** @brief Read a bit-plane index with half-precision rows from a stream. */
void deserialize(raft::resources const& res,
                 std::istream& is,
                 cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>* index);
/**
 * @brief Read a bit-plane index from a file written by `serialize`.
 *
 * @param[in] res raft resources
 * @param[in] filename the file to read
 * @param[out] index the index
 */
void deserialize(raft::resources const& res,
                 const std::string& filename,
                 cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>* index);
/** @brief Read a bit-plane index with half-precision rows from a file. */
void deserialize(raft::resources const& res,
                 const std::string& filename,
                 cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>* index);
/**
 * @}
 */

namespace helpers {
/**
 * @defgroup ivf_rabitq_cpp_bitplane_helpers IVF-RaBitQ bit-plane index helpers
 * @{
 */
namespace bitplane_codepacker {
/**
 * @brief Pack per-dimension RaBitQ codes into most-significant-first code levels.
 *
 * `codes` is the layout `cuvs::preprocessing::quantize::rabitq::transform_residuals` writes: one
 * byte per padded dimension holding a `sum(level_bits)`-bit value. Level `k` holds the next
 * `level_bits[k]` bits below the levels before it, as a little-endian bit stream per row
 * (dimension `d` at bits `[d b, d b + b)`, `b = level_bits[k]`), all levels concatenated in level
 * order.
 *
 * @param[in] res raft resources
 * @param[in] codes per-dimension codes [n_rows, padded_dim] on device (`padded_dim` a multiple of
 *   32, data 4-byte aligned)
 * @param[in] level_bits bits of every level (each in [1, 8], summing to at most 8)
 * @param[out] levels [n_rows * padded_dim * sum(level_bits) / 8] on device
 */
void pack(raft::resources const& res,
          raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> codes,
          const std::vector<uint32_t>& level_bits,
          raft::device_vector_view<uint8_t, int64_t> levels);

/**
 * @brief Unpack the leading `n_levels` levels into per-dimension code prefixes (the inverse of
 * `pack` when `n_levels` is every level).
 *
 * @param[in] res raft resources
 * @param[in] levels packed levels as `pack` writes them, on device
 * @param[in] level_bits bits of every level of `levels`
 * @param[in] n_levels number of leading levels to unpack
 * @param[out] codes [n_rows, padded_dim] on device: the prefix of each code (the top
 *   `sum(level_bits[0..n_levels))` bits, as an integer)
 */
void unpack(raft::resources const& res,
            raft::device_vector_view<const uint8_t, int64_t> levels,
            const std::vector<uint32_t>& level_bits,
            uint32_t n_levels,
            raft::device_matrix_view<uint8_t, int64_t, raft::row_major> codes);
}  // namespace bitplane_codepacker

/**
 * @}
 */
}  // namespace helpers

}  // namespace ivf_rabitq
}  // namespace neighbors
}  // namespace CUVS_EXPORT cuvs
