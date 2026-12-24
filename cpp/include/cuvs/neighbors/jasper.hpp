/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/cuda_fp16.hpp>
#include <cuvs/core/export.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/common.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resources.hpp>

#include <cstdint>
#include <iosfwd>
#include <string>
#include <type_traits>

namespace CUVS_EXPORT cuvs {
namespace neighbors {
namespace jasper {

/**
 * @defgroup jasper_cpp_index_params Jasper index build parameters
 * @{
 */

/**
 * @brief Parameters used to build a Jasper index.
 *
 * Jasper builds a Vamana-style navigable graph on the GPU by inserting vectors in batches of
 * geometrically increasing size. Each batch is searched against the graph built so far, its
 * candidates are robust-pruned into forward edges, and the reverse edges are merged and pruned
 * into the targets' edge lists. By default a second pass then re-inserts every vector into the
 * finished graph, as in Vamana.
 *
 * Supported metrics: `L2Expanded` and `InnerProduct`.
 */
struct index_params : cuvs::neighbors::index_params {
  /**
   * Maximum out-degree of the graph (the R parameter of Vamana). Must be 16, 32 or 64.
   */
  uint32_t graph_degree = 64;
  /**
   * Beam width of the searches run while inserting vectors (the L parameter of Vamana).
   * Must be between 16 and 192. Larger values give a better graph and a slower build.
   */
  uint32_t build_beam_width = 128;
  /**
   * Robust-prune factor. 1.0 keeps only the closest non-occluded neighbors; values above 1.0 keep
   * longer edges, which helps navigation. Must be at least 1.0.
   */
  float alpha = 1.2f;
  /**
   * Number of construction passes over the dataset, as in Vamana. With 2 or more, the first pass
   * inserts every vector with alpha 1.0 and each later pass re-inserts every vector with `alpha`,
   * merging its new candidates with its current edges. 1 runs a single pass with `alpha`. Each pass
   * costs about as much as the first. Must be at least 1.
   */
  uint32_t build_passes = 2;
  /**
   * Largest number of vectors inserted in one batch. Batches start at one vector and double until
   * they reach this size. Larger batches build faster; above about 10% of the dataset they also
   * give a slightly worse graph. 0 selects 10% of the dataset (at least 1024). Any value is
   * reduced so that the batch workspace fits in 1/8 of the device memory.
   */
  uint32_t max_batch_size = 0;
  /**
   * Number of slots to allocate for the index, so that later calls to `extend` do not need to
   * grow the storage. 0 allocates exactly the dataset size. Values below the dataset size are
   * raised to the dataset size.
   */
  int64_t initial_capacity = 0;
};

static_assert(std::is_aggregate_v<index_params>);

/** @} */

/**
 * @defgroup jasper_cpp_search_params Jasper index search parameters
 * @{
 */

/** @brief Parameters for searching a Jasper index. Each call can use different values. */
struct search_params : cuvs::neighbors::search_params {
  /**
   * Number of candidates kept during the graph walk. Must be at least `k` and at most 1983
   * (`beam_width + 64` must stay below 2048). Larger values give higher recall and lower
   * throughput.
   */
  uint32_t beam_width = 64;
  /**
   * Largest number of nodes expanded per query. 0 means no limit beyond the convergence of the
   * beam.
   */
  uint32_t max_iterations = 0;
};

static_assert(std::is_aggregate_v<search_params>);

/** @brief Parameters for inserting vectors into an existing Jasper index. */
struct extend_params {
  /** Robust-prune factor used to select the new vectors' edges. Must be at least 1.0. */
  float alpha = 1.2f;
  /**
   * Beam width of the searches that find the new vectors' neighbors. Must be between 16 and 192;
   * normally the `build_beam_width` the index was built with.
   */
  uint32_t beam_width = 128;
  /**
   * Largest number of new vectors wired into the graph in one batch. 0 selects 10% of the index
   * size after the extend (at least 1024). Any value is reduced so that the batch workspace fits in
   * 1/8 of the device memory.
   */
  uint32_t max_batch_size = 0;
};

/** @brief Parameters for repairing the graph around deleted vectors. */
struct consolidate_params {
  /** Robust-prune factor used when replacing edges to deleted vectors. Must be at least 1.0. */
  float alpha = 1.2f;
};

/** @} */

namespace detail {
struct index_access;
}  // namespace detail

/**
 * @defgroup jasper_cpp_index Jasper index type
 * @{
 */

/**
 * @brief An updatable GPU graph index.
 *
 * The index owns its dataset, its graph and its deletion state, all in device memory allocated
 * through the memory resource of the `raft::resources` it was created with. It has room for
 * `capacity()` vectors and grows geometrically when `extend` needs more.
 *
 * Every vector has two numbers:
 *
 * - a *slot*, its row in `dataset()` and `graph()`. Slots are dense and `compact` renumbers them.
 * - a *stable ID*, which `build` and `extend` assign and `search` returns. A stable ID never
 *   changes and is never reused, including across `compact`. `slot_ids()` maps slots to stable
 *   IDs.
 *
 * Until the first `compact` that reclaims space, the stable ID of each vector equals its slot.
 *
 * Deleting is a three-step process:
 *
 * 1. `remove` marks vectors as deleted. `search` never returns them from then on, but the graph
 *    still routes through them.
 * 2. `consolidate` repairs the edges that pointed at deleted vectors.
 * 3. `compact` reclaims their slots, so the index occupies exactly `size()` slots again.
 *
 * Concurrency: updates (`extend`, `remove`, `consolidate`, `compact`, `deserialize`) must not run
 * concurrently with each other or with `search` on the same index. The caller is responsible for
 * this synchronization; the index takes no locks. Concurrent searches are safe.
 *
 * Only `T = half` and `IdxT = uint32_t` are instantiated.
 *
 * @tparam T data element type
 * @tparam IdxT type of the stable IDs and slots
 */
template <typename T, typename IdxT>
struct index : cuvs::neighbors::index {
  static_assert(std::is_same_v<T, half>, "Jasper supports only half (fp16) data");
  static_assert(std::is_same_v<IdxT, uint32_t>, "Jasper supports only uint32_t IDs");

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
      dataset_(raft::make_device_matrix<T, int64_t>(res, 0, 0)),
      graph_(raft::make_device_matrix<IdxT, int64_t>(res, 0, 0)),
      graph_dists_(raft::make_device_matrix<uint16_t, int64_t>(res, 0, 0)),
      degrees_(raft::make_device_vector<uint8_t, int64_t>(res, 0)),
      slot_ids_(raft::make_device_vector<IdxT, int64_t>(res, 0)),
      tombstones_(raft::make_device_vector<uint32_t, int64_t>(res, 0))
  {
  }

  /** Distance metric used for build and search. */
  [[nodiscard]] constexpr inline auto metric() const noexcept -> cuvs::distance::DistanceType
  {
    return metric_;
  }

  /** Number of live vectors: those that were inserted and not removed. */
  [[nodiscard]] constexpr inline auto size() const noexcept -> IdxT
  {
    return static_cast<IdxT>(n_slots_ - n_deleted_);
  }

  /** Number of occupied slots: live vectors plus removed vectors that are not yet compacted. */
  [[nodiscard]] constexpr inline auto n_slots() const noexcept -> IdxT
  {
    return static_cast<IdxT>(n_slots_);
  }

  /** Number of removed vectors whose slots are not yet reclaimed by `compact`. */
  [[nodiscard]] constexpr inline auto n_deleted() const noexcept -> IdxT
  {
    return static_cast<IdxT>(n_deleted_);
  }

  /** Number of allocated slots. */
  [[nodiscard]] inline auto capacity() const noexcept -> IdxT
  {
    return static_cast<IdxT>(dataset_.extent(0));
  }

  /** Dimensionality of the vectors. */
  [[nodiscard]] constexpr inline auto dim() const noexcept -> uint32_t { return dim_; }

  /** Maximum out-degree of the graph. */
  [[nodiscard]] constexpr inline auto graph_degree() const noexcept -> uint32_t
  {
    return graph_degree_;
  }

  /**
   * One past the largest stable ID assigned so far. A bitset filter passed to `search` must
   * cover IDs `[0, next_id())`.
   */
  [[nodiscard]] constexpr inline auto next_id() const noexcept -> IdxT { return next_id_; }

  /** Slot of the search entry point. */
  [[nodiscard]] constexpr inline auto medoid() const noexcept -> IdxT { return medoid_; }

  /**
   * Adjacency lists, `[n_slots(), graph_degree()]`. Values are slots, not stable IDs. Each row
   * holds the node's neighbors first; unused entries are `std::numeric_limits<IdxT>::max()`.
   * Rows of removed vectors are emptied by `consolidate`.
   */
  [[nodiscard]] inline auto graph() const noexcept
    -> raft::device_matrix_view<const IdxT, int64_t, raft::row_major>
  {
    return raft::make_device_matrix_view<const IdxT, int64_t>(
      graph_.data_handle(), n_slots_, graph_degree_);
  }

  /**
   * The stored vectors, `[n_slots(), dim()]`. Rows are padded to a multiple of 16 bytes, so the
   * row stride is at least `dim()`.
   */
  [[nodiscard]] inline auto dataset() const noexcept
    -> raft::device_matrix_view<const T, int64_t, raft::layout_stride>
  {
    return raft::make_device_strided_matrix_view<const T, int64_t, raft::row_major>(
      dataset_.data_handle(), n_slots_, dim_, dataset_.extent(1));
  }

  /** Stable ID of the vector in each slot, `[n_slots()]`. */
  [[nodiscard]] inline auto slot_ids() const noexcept
    -> raft::device_vector_view<const IdxT, int64_t>
  {
    return raft::make_device_vector_view<const IdxT, int64_t>(slot_ids_.data_handle(), n_slots_);
  }

 private:
  friend struct detail::index_access;

  cuvs::distance::DistanceType metric_;
  uint32_t dim_          = 0;
  uint32_t graph_degree_ = 0;
  int64_t n_slots_       = 0;
  int64_t n_deleted_     = 0;
  IdxT next_id_          = 0;
  IdxT medoid_           = 0;

  /** [capacity, padded_dim]; the padding columns are zero. */
  raft::device_matrix<T, int64_t, raft::row_major> dataset_;
  /** [capacity, graph_degree] neighbor slots. */
  raft::device_matrix<IdxT, int64_t, raft::row_major> graph_;
  /** [capacity, graph_degree] bfloat16 bit patterns of the distance to each neighbor. */
  raft::device_matrix<uint16_t, int64_t, raft::row_major> graph_dists_;
  /** [capacity] number of valid entries in each row of `graph_`. */
  raft::device_vector<uint8_t, int64_t> degrees_;
  /** [capacity] stable ID of each slot. */
  raft::device_vector<IdxT, int64_t> slot_ids_;
  /** [ceil(capacity / 32)] tombstone bits; bit `s % 32` of word `s / 32` is set if slot `s` is
   * removed. */
  raft::device_vector<uint32_t, int64_t> tombstones_;
};

/** @} */

/**
 * @defgroup jasper_cpp_index_build Jasper index build
 * @{
 */

/**
 * @brief Build a Jasper index from a device dataset.
 *
 * The dataset is copied into the index. The vector in row `i` gets stable ID `i`.
 *
 * Usage example:
 * @code{.cpp}
 *   using namespace cuvs::neighbors;
 *   raft::resources res;
 *   jasper::index_params index_params;
 *   auto index = jasper::build(res, index_params, dataset);
 *   jasper::search_params search_params;
 *   jasper::search(res, search_params, index, queries, neighbors, distances);
 * @endcode
 *
 * @param[in] res raft resources
 * @param[in] params build parameters
 * @param[in] dataset device matrix view, row-major `[n_rows, dim]`
 *
 * @return the built index
 */
auto build(raft::resources const& res,
           const index_params& params,
           raft::device_matrix_view<const half, int64_t, raft::row_major> dataset)
  -> index<half, uint32_t>;

/** @} */

/**
 * @defgroup jasper_cpp_index_search Jasper index search
 * @{
 */

/**
 * @brief Search a Jasper index for the `k` nearest neighbors of each query.
 *
 * `k` is the number of columns of `neighbors`. Removed vectors are never returned. If fewer than
 * `k` results are found, the remaining entries hold `std::numeric_limits<uint32_t>::max()` and
 * the worst possible distance for the metric.
 *
 * For `InnerProduct`, the returned distances are inner products and larger is closer, matching
 * CAGRA and brute force.
 *
 * @param[in] res raft resources
 * @param[in] params search parameters
 * @param[in] idx the index
 * @param[in] queries device matrix view, row-major `[n_queries, dim]`
 * @param[out] neighbors device matrix view, row-major `[n_queries, k]`; stable IDs
 * @param[out] distances device matrix view, row-major `[n_queries, k]`
 * @param[in] sample_filter an optional filter over stable IDs. Supported types are
 *   `none_sample_filter` and `bitset_filter<uint32_t, int64_t>`; a bitset must cover IDs
 *   `[0, idx.next_id())`. Filtered vectors still route the search, so a very selective filter
 *   can return fewer than `k` results.
 */
void search(raft::resources const& res,
            const search_params& params,
            const index<half, uint32_t>& idx,
            raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/** @} */

/**
 * @defgroup jasper_cpp_index_update Jasper index updates
 * @{
 */

/**
 * @brief Insert vectors into a Jasper index.
 *
 * The new vectors are placed in slots `[n_slots(), n_slots() + n_new)` and wired into the graph
 * with the same search-and-prune procedure as `build`. Storage grows geometrically if needed.
 * Each vector gets a fresh stable ID, written to `new_ids` in input order.
 *
 * @param[in] res raft resources
 * @param[in] params extend parameters
 * @param[in] new_vectors device matrix view, row-major `[n_new, dim]`
 * @param[out] new_ids device vector view `[n_new]` that receives the assigned stable IDs
 * @param[inout] idx the index to extend
 */
void extend(raft::resources const& res,
            const extend_params& params,
            raft::device_matrix_view<const half, int64_t, raft::row_major> new_vectors,
            raft::device_vector_view<uint32_t, int64_t> new_ids,
            index<half, uint32_t>* idx);

/**
 * @brief Mark vectors as deleted.
 *
 * Search stops returning the vectors immediately. The graph still routes through them until
 * `consolidate`, and their slots stay allocated until `compact`.
 *
 * Every ID must be a live stable ID of the index and appear at most once; otherwise the call
 * throws and the index is left unchanged. If the search entry point is removed, a live neighbor of
 * it becomes the new entry point.
 *
 * @param[in] res raft resources
 * @param[in] ids device vector view of stable IDs to remove
 * @param[inout] idx the index
 */
void remove(raft::resources const& res,
            raft::device_vector_view<const uint32_t, int64_t> ids,
            index<half, uint32_t>* idx);

/**
 * @brief Repair the graph around removed vectors.
 *
 * Every edge `n -> d` from a live vector `n` to a removed vector `d` is replaced by candidate
 * edges `n -> m` for the live neighbors `m` of `d`, robust-pruned into `n`'s edge list
 * (FreshDiskANN-style). Afterwards no live vector has an edge to a removed vector, and removed
 * vectors have no edges. The removed vectors keep their slots until `compact`.
 *
 * @param[in] res raft resources
 * @param[in] params consolidate parameters
 * @param[inout] idx the index
 */
void consolidate(raft::resources const& res,
                 const consolidate_params& params,
                 index<half, uint32_t>* idx);

/**
 * @brief Reclaim the slots of removed vectors.
 *
 * Runs `consolidate` with default parameters first, then moves live vectors from the end of the
 * slot range into the holes left by removed vectors, so that the live vectors occupy slots
 * `[0, size())`. Stable IDs do not change. Capacity is not released.
 *
 * @param[in] res raft resources
 * @param[inout] idx the index
 */
void compact(raft::resources const& res, index<half, uint32_t>* idx);

/** @} */

/**
 * @defgroup jasper_cpp_serialize Jasper index serialize
 * @{
 */

/**
 * @brief Write the index to an output stream, including its removed-but-not-compacted vectors.
 *
 * Experimental: the serialization format may change.
 *
 * @param[in] res raft resources
 * @param[in] os output stream
 * @param[in] idx the index
 */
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
               const index<half, uint32_t>& idx);

/**
 * @brief Read an index from an input stream, replacing the contents of `idx`.
 *
 * @param[in] res raft resources
 * @param[in] is input stream
 * @param[out] idx the index to fill
 */
void deserialize(raft::resources const& res, std::istream& is, index<half, uint32_t>* idx);

/**
 * @brief Read an index from a file, replacing the contents of `idx`.
 *
 * @param[in] res raft resources
 * @param[in] filename path of the file to read
 * @param[out] idx the index to fill
 */
void deserialize(raft::resources const& res,
                 const std::string& filename,
                 index<half, uint32_t>* idx);

/** @} */

}  // namespace jasper
}  // namespace neighbors
}  // namespace CUVS_EXPORT cuvs
