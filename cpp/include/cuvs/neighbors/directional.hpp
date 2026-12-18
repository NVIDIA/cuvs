/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/cuda_fp16.hpp>
#include <cuvs/core/export.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/preprocessing/quantize/rabitq.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/memory_type.hpp>
#include <raft/core/resources.hpp>

#include <cstdint>
#include <iosfwd>
#include <string>
#include <type_traits>

namespace CUVS_EXPORT cuvs {
namespace neighbors {
namespace experimental {
namespace directional {

/**
 * @defgroup directional_cpp_index_params Directional index build parameters
 * @{
 */

/**
 * @brief Parameters used to build a directional index on top of a CAGRA graph.
 *
 * A directional index adds, to every edge `u -> v` of an existing graph, a 1-bit RaBitQ code of
 * the direction of `v - u`. Directional beam search scores the neighbors of an expanded node from
 * these codes instead of reading their vectors, and computes exact distances only for the nodes it
 * expands.
 *
 * The codes cover the first `rq_dim() = 8 * k_ranks` coordinates of the randomly rotated vectors,
 * so they cost `rq_dim() / 8 + 4` bytes per edge.
 *
 * Supported metrics: `L2Expanded` and `InnerProduct`. When building from a CAGRA index, the
 * metric of the CAGRA index is used and `metric` is ignored.
 */
struct index_params : cuvs::neighbors::index_params {
  /**
   * Size of the per-edge codes, in units of 8 dimensions: each edge's code covers
   * `8 * k_ranks` rotated coordinates. Must be 0, 4, 8, 16 or 32. Larger values estimate distances
   * more accurately and use more memory. Recall is best when the codes cover every coordinate, that
   * is, when `8 * k_ranks` is at least the dimension rounded up to a multiple of 32.
   *
   * 0 (the default) picks the value from the dimension: 16 for up to 128 dimensions, where the
   * codes cover every coordinate, and 32 above that. Use `index::k_ranks()` to read the value used.
   */
  uint32_t k_ranks = 0;
  /** Random rotation applied to the vectors before coding them. */
  cuvs::preprocessing::quantize::rabitq::rotator_kind rotator =
    cuvs::preprocessing::quantize::rabitq::rotator_kind::fht_kac;
  /** Seed of the random rotation. */
  uint64_t seed = 12345ULL;
  /**
   * Largest number of graph nodes whose edges are encoded in one batch. 0 picks a batch whose
   * temporary buffers take about 512 MiB.
   */
  int64_t max_batch_size = 0;
  /**
   * Where the index stores its arrays (the rotated vectors, the graph and the edge codes and
   * scales): `raft::memory_type::device` (the default) or `raft::memory_type::pinned`, page-locked
   * host memory that search reads over the PCIe bus. A pinned index takes almost no device memory,
   * so it can hold datasets that do not fit on the GPU, at a large cost in search throughput.
   * Building a pinned index also reads the neighbors' rotated vectors over the bus.
   */
  raft::memory_type memory_type = raft::memory_type::device;
};

static_assert(std::is_aggregate_v<index_params>);

/** @} */

/**
 * @defgroup directional_cpp_search_params Directional index search parameters
 * @{
 */

/**
 * @brief Parameters for directional beam search. Each call can use different values.
 *
 * The search keeps a list of candidates sorted by estimated distance. Each step expands the best
 * candidate not expanded yet: it computes that node's exact distance, which enters the top-k, and
 * scores its neighbors from their edge codes, without reading their vectors.
 */
struct search_params : cuvs::neighbors::search_params {
  /**
   * Number of best candidates that may be expanded. The search stops once the `beam_width` best
   * candidates have all been expanded. Must be at least `k`. Larger values give higher recall and
   * lower throughput.
   */
  uint32_t beam_width = 64;
  /**
   * Number of extra candidates kept past `beam_width`. When the search stops, the best `rerank`
   * candidates that were not expanded get an exact distance and compete for the top-k, one vector
   * read each. `beam_width + rerank` must be at most 1024.
   */
  uint32_t rerank = 0;
  /**
   * Adaptive stop rule (Adaptive Beam Search, Al-Jazzazi et al. 2025). With a value `>= 0`, the
   * search also stops before expanding a candidate whose estimate is past the `k`-th best estimate
   * among the other candidates by a factor of `1 + adaptive_gamma` in distance (L2), or by a
   * relative gap of `adaptive_gamma` (inner product). Negative values turn the rule off.
   */
  float adaptive_gamma = -1.0f;
  /** Largest number of nodes expanded per query. 0 means no limit. */
  uint32_t max_iterations = 0;
};

static_assert(std::is_aggregate_v<search_params>);

/** @} */

namespace detail {
struct index_access;
}  // namespace detail

/**
 * @defgroup directional_cpp_index Directional index type
 * @{
 */

/**
 * @brief A graph index with RaBitQ-coded edge directions, for directional beam search.
 *
 * The index is self-contained: it owns a copy of the graph, a randomly rotated copy of the
 * dataset, the rotation, and the per-edge codes. The rotation is in device memory. The other arrays
 * are in device memory from the current device memory resource or, if the index was built or
 * loaded with `raft::memory_type::pinned`, in pinned host memory that the search kernel reads
 * directly; see `memory_type()`.
 *
 * Per edge `u -> v` (slot `e` of row `u` of the graph) it stores:
 *
 * - `edge_codes()`: the signs of the first `rq_dim()` coordinates of `R v - R u`, where `R` is
 *   the rotation. Bit `d % 32` of word `w = d / 32` is 1 if coordinate `d` is non-negative. The
 *   words of a node are stored word-major, at column `w * graph_degree() + e` of row `u`, so that
 *   consecutive edges of one word are contiguous.
 * - `edge_rescale()`: `1 / <x, n>`, where `n` is the unit vector along those coordinates of
 *   `R v - R u` and `x` is its code, with each bit mapped to `+-1/2`. It is 0 if those
 *   coordinates of `R v - R u` are all zero.
 * - `edge_mag_sq()`: `||v - u||^2` over all dimensions, as the bit pattern of a bfloat16.
 *
 * Coordinates past `padded_dim()` are zero on both sides, so when `rq_dim() > padded_dim()` the
 * extra bits are unused.
 *
 * Only `T = float` and `T = half` with `IdxT = uint32_t` are instantiated.
 *
 * @tparam T data element type
 * @tparam IdxT type of the vector IDs
 */
template <typename T, typename IdxT>
struct index : cuvs::neighbors::index {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, half>,
                "The directional index supports only float and half data");
  static_assert(std::is_same_v<IdxT, uint32_t>, "The directional index supports only uint32_t IDs");

 public:
  index(const index&)                    = delete;
  index(index&&)                         = default;
  auto operator=(const index&) -> index& = delete;
  auto operator=(index&&) -> index&      = default;
  ~index()                               = default;

  /** Construct an empty index, for example as the target of `deserialize`. */
  explicit index(raft::resources const& res,
                 cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded)
    : cuvs::neighbors::index(),
      metric_(metric),
      rotator_(res),
      dataset_(raft::make_device_matrix<T, int64_t>(res, 0, 0)),
      graph_(raft::make_device_matrix<IdxT, int64_t>(res, 0, 0)),
      edge_codes_(raft::make_device_matrix<uint32_t, int64_t>(res, 0, 0)),
      edge_rescale_(raft::make_device_matrix<half, int64_t>(res, 0, 0)),
      edge_mag_sq_(raft::make_device_matrix<uint16_t, int64_t>(res, 0, 0))
  {
  }

  /** Distance metric used for search. */
  [[nodiscard]] constexpr inline auto metric() const noexcept -> cuvs::distance::DistanceType
  {
    return metric_;
  }

  /** Number of vectors. */
  [[nodiscard]] inline auto size() const noexcept -> IdxT
  {
    return static_cast<IdxT>(dataset_.extent(0));
  }

  /** Dimensionality of the input vectors. */
  [[nodiscard]] constexpr inline auto dim() const noexcept -> uint32_t { return dim_; }

  /** Width of the rotated vectors: `dim()` rounded up to a multiple of 32. */
  [[nodiscard]] inline auto padded_dim() const noexcept -> uint32_t
  {
    return static_cast<uint32_t>(rotator_.padded_dim);
  }

  /** Out-degree of every node of the graph. */
  [[nodiscard]] inline auto graph_degree() const noexcept -> uint32_t
  {
    return static_cast<uint32_t>(graph_.extent(1));
  }

  /** See index_params::k_ranks. */
  [[nodiscard]] constexpr inline auto k_ranks() const noexcept -> uint32_t { return k_ranks_; }

  /**
   * Where the arrays of the index live: `raft::memory_type::device` or `raft::memory_type::pinned`.
   * The views returned below are device-accessible in both cases.
   */
  [[nodiscard]] constexpr inline auto memory_type() const noexcept -> raft::memory_type
  {
    return memory_type_;
  }

  /** Number of rotated coordinates covered by each edge code, `8 * k_ranks()`. */
  [[nodiscard]] constexpr inline auto rq_dim() const noexcept -> uint32_t { return 8 * k_ranks_; }

  /** Number of 32-bit words in each edge code, `rq_dim() / 32`. */
  [[nodiscard]] constexpr inline auto code_words() const noexcept -> uint32_t
  {
    return rq_dim() / 32;
  }

  /** The vector closest to the mean of the dataset: the default search entry point. */
  [[nodiscard]] constexpr inline auto medoid() const noexcept -> IdxT { return medoid_; }

  /** The random rotation. Queries must be rotated by it before they are compared to the index. */
  [[nodiscard]] inline auto rotator() const noexcept
    -> cuvs::preprocessing::quantize::rabitq::rotator<float> const&
  {
    return rotator_;
  }

  /** Adjacency lists, `[size(), graph_degree()]`. Entries `>= size()` are not edges. */
  [[nodiscard]] inline auto graph() const noexcept
    -> raft::device_matrix_view<const IdxT, int64_t, raft::row_major>
  {
    return graph_.view();
  }

  /** The rotated vectors, `[size(), padded_dim()]`. */
  [[nodiscard]] inline auto rotated_dataset() const noexcept
    -> raft::device_matrix_view<const T, int64_t, raft::row_major>
  {
    return dataset_.view();
  }

  /** Edge sign codes, `[size(), code_words() * graph_degree()]`. See the class description. */
  [[nodiscard]] inline auto edge_codes() const noexcept
    -> raft::device_matrix_view<const uint32_t, int64_t, raft::row_major>
  {
    return edge_codes_.view();
  }

  /** Edge rescale factors, `[size(), graph_degree()]`. See the class description. */
  [[nodiscard]] inline auto edge_rescale() const noexcept
    -> raft::device_matrix_view<const half, int64_t, raft::row_major>
  {
    return edge_rescale_.view();
  }

  /** Edge squared lengths as bfloat16 bit patterns, `[size(), graph_degree()]`. */
  [[nodiscard]] inline auto edge_mag_sq() const noexcept
    -> raft::device_matrix_view<const uint16_t, int64_t, raft::row_major>
  {
    return edge_mag_sq_.view();
  }

 private:
  friend struct detail::index_access;

  cuvs::distance::DistanceType metric_;
  uint32_t dim_                  = 0;
  uint32_t k_ranks_              = 16;
  IdxT medoid_                   = 0;
  raft::memory_type memory_type_ = raft::memory_type::device;

  cuvs::preprocessing::quantize::rabitq::rotator<float> rotator_;
  /** [n, padded_dim] rotated vectors; the padding columns are rotated zeros, not zeros. */
  raft::device_matrix<T, int64_t, raft::row_major> dataset_;
  /** [n, graph_degree] neighbor IDs. */
  raft::device_matrix<IdxT, int64_t, raft::row_major> graph_;
  /** [n, code_words * graph_degree] sign bits, word-major within a row. */
  raft::device_matrix<uint32_t, int64_t, raft::row_major> edge_codes_;
  /** [n, graph_degree] 1 / <x, n>. */
  raft::device_matrix<half, int64_t, raft::row_major> edge_rescale_;
  /** [n, graph_degree] bfloat16 bits of ||v - u||^2. */
  raft::device_matrix<uint16_t, int64_t, raft::row_major> edge_mag_sq_;
};

/** @} */

/**
 * @defgroup directional_cpp_index_build Directional index build
 * @{
 */

/**
 * @brief Build a directional index from a CAGRA index.
 *
 * The graph and the dataset are copied out of the CAGRA index, so it is not needed afterwards.
 * The CAGRA index must hold its dataset and have graph degree 32 or 64. The metric of the CAGRA
 * index is used.
 *
 * Usage example:
 * @code{.cpp}
 *   namespace directional = cuvs::neighbors::experimental::directional;
 *   raft::resources res;
 *   auto cagra_index = cuvs::neighbors::cagra::build(res, cagra_params, dataset);
 *   directional::index_params params;
 *   auto index = directional::build(res, params, cagra_index);
 * @endcode
 *
 * @param[in] res raft resources
 * @param[in] params build parameters
 * @param[in] cagra_index a CAGRA index with its dataset attached
 *
 * @return the built index
 */
auto build(raft::resources const& res,
           const index_params& params,
           const cuvs::neighbors::cagra::index<float, uint32_t>& cagra_index)
  -> index<float, uint32_t>;

/** @brief Build a directional index from a CAGRA index over half-precision data. */
auto build(raft::resources const& res,
           const index_params& params,
           const cuvs::neighbors::cagra::index<half, uint32_t>& cagra_index)
  -> index<half, uint32_t>;

/**
 * @brief Build a directional index from a graph and its dataset.
 *
 * Both are copied into the index. `params.metric` is used.
 *
 * @param[in] res raft resources
 * @param[in] params build parameters
 * @param[in] graph device matrix view, row-major `[n_rows, graph_degree]`, with graph degree 32
 *   or 64. Entries `>= n_rows` are not edges.
 * @param[in] dataset device matrix view, row-major `[n_rows, dim]`
 *
 * @return the built index
 */
auto build(raft::resources const& res,
           const index_params& params,
           raft::device_matrix_view<const uint32_t, int64_t, raft::row_major> graph,
           raft::device_matrix_view<const float, int64_t, raft::row_major> dataset)
  -> index<float, uint32_t>;

/** @brief Build a directional index from a graph and its half-precision dataset. */
auto build(raft::resources const& res,
           const index_params& params,
           raft::device_matrix_view<const uint32_t, int64_t, raft::row_major> graph,
           raft::device_matrix_view<const half, int64_t, raft::row_major> dataset)
  -> index<half, uint32_t>;

/** @} */

/**
 * @defgroup directional_cpp_index_search Directional index search
 * @{
 */

/**
 * @brief Search a directional index for the `k` nearest neighbors of each query.
 *
 * `k` is the number of columns of `neighbors`. Queries are given in the original space; the search
 * rotates them. The returned distances are exact: squared L2 distances for `L2Expanded`, and
 * inner products for `InnerProduct`, where larger is closer. If fewer than `k` results are found,
 * the remaining entries hold `std::numeric_limits<uint32_t>::max()` and the worst possible
 * distance for the metric.
 *
 * Usage example:
 * @code{.cpp}
 *   directional::search_params params;
 *   params.beam_width = 128;
 *   directional::search(res, params, index, queries, neighbors, distances);
 * @endcode
 *
 * @param[in] res raft resources
 * @param[in] params search parameters
 * @param[in] idx the index
 * @param[in] queries device matrix view, row-major `[n_queries, dim]`
 * @param[out] neighbors device matrix view, row-major `[n_queries, k]`
 * @param[out] distances device matrix view, row-major `[n_queries, k]`
 */
void search(raft::resources const& res,
            const search_params& params,
            const index<float, uint32_t>& idx,
            raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances);

/** @brief Search a directional index over half-precision data. */
void search(raft::resources const& res,
            const search_params& params,
            const index<half, uint32_t>& idx,
            raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances);

/** @} */

/**
 * @defgroup directional_cpp_serialize Directional index serialize
 * @{
 */

/**
 * @brief Write the index to an output stream.
 *
 * Experimental: the serialization format may change.
 *
 * @param[in] res raft resources
 * @param[in] os output stream
 * @param[in] idx the index
 */
void serialize(raft::resources const& res, std::ostream& os, const index<float, uint32_t>& idx);

/** @brief Write a half-precision index to an output stream. */
void serialize(raft::resources const& res, std::ostream& os, const index<half, uint32_t>& idx);

/**
 * @brief Write the index to a file.
 *
 * @param[in] res raft resources
 * @param[in] filename path of the file to write
 * @param[in] idx the index
 */
void serialize(raft::resources const& res,
               const std::string& filename,
               const index<float, uint32_t>& idx);

/** @brief Write a half-precision index to a file. */
void serialize(raft::resources const& res,
               const std::string& filename,
               const index<half, uint32_t>& idx);

/**
 * @brief Read an index from an input stream, replacing the contents of `idx`.
 *
 * The rotation is read from the stream, so the index gives the same results on any GPU. The
 * stream does not record where the index was stored: an index saved from device memory can be
 * loaded into pinned host memory and the other way around.
 *
 * @param[in] res raft resources
 * @param[in] is input stream
 * @param[out] idx the index to fill
 * @param[in] memory_type where to store the arrays of the index: `raft::memory_type::device` or
 *   `raft::memory_type::pinned`. See index_params::memory_type.
 */
void deserialize(raft::resources const& res,
                 std::istream& is,
                 index<float, uint32_t>* idx,
                 raft::memory_type memory_type = raft::memory_type::device);

/** @brief Read a half-precision index from an input stream. */
void deserialize(raft::resources const& res,
                 std::istream& is,
                 index<half, uint32_t>* idx,
                 raft::memory_type memory_type = raft::memory_type::device);

/**
 * @brief Read an index from a file, replacing the contents of `idx`.
 *
 * @param[in] res raft resources
 * @param[in] filename path of the file to read
 * @param[out] idx the index to fill
 * @param[in] memory_type where to store the arrays of the index: `raft::memory_type::device` or
 *   `raft::memory_type::pinned`. See index_params::memory_type.
 */
void deserialize(raft::resources const& res,
                 const std::string& filename,
                 index<float, uint32_t>* idx,
                 raft::memory_type memory_type = raft::memory_type::device);

/** @brief Read a half-precision index from a file. */
void deserialize(raft::resources const& res,
                 const std::string& filename,
                 index<half, uint32_t>* idx,
                 raft::memory_type memory_type = raft::memory_type::device);

/** @} */

}  // namespace directional
}  // namespace experimental
}  // namespace neighbors
}  // namespace CUVS_EXPORT cuvs
