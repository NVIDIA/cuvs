/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/bitset.hpp>
#include <cuvs/core/dataset/bbq.hpp>
#include <cuvs/core/export.hpp>
#include <cuvs/distance/distance_type.hpp>
#include <cuvs/neighbors/brute_force.hpp>
#include <cuvs/neighbors/cagra_params.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/gpipnn.hpp>
#include <cuvs/neighbors/ivf_pq.hpp>
#include <cuvs/neighbors/nn_descent.hpp>
#include <cuvs/util/file_io.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/mdspan.hpp>
#include <raft/core/mdspan_types.hpp>
#include <raft/core/numpy_serializer.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/integer_utils.hpp>

#include <fcntl.h>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

namespace CUVS_EXPORT cuvs {
namespace neighbors {
namespace cagra {
namespace detail {
struct fd_transfer;
}

/**
 * @defgroup cagra_cpp_index CAGRA index type
 * @{
 */

/**
 * @brief CAGRA index.
 *
 * The index stores the dataset and a kNN graph in device memory.
 *
 * @tparam T data element type
 * @tparam IdxT the data type used to store the neighbor indices in the  search graph.
 *              It must be large enough to represent values up to dataset.extent(0).
 * @tparam DatasetViewT concrete non-owning dataset view type stored by the index
 *
 */
template <typename T,
          typename IdxT,
          ann_dataset_view DatasetViewT = device_padded_dataset_view<T, int64_t>>
struct CUVS_EXPORT index : cuvs::neighbors::index {
  using index_params_type  = cagra::index_params;
  using search_params_type = cagra::search_params;
  using index_type         = IdxT;
  using value_type         = T;
  using dataset_index_type = int64_t;
  using graph_index_type   = uint32_t;

  static_assert(!raft::is_narrowing_v<uint32_t, IdxT>,
                "IdxT must be able to represent all values of uint32_t");

 public:
  /** Distance metric used for clustering. */
  [[nodiscard]] constexpr inline auto metric() const noexcept -> cuvs::distance::DistanceType
  {
    return metric_;
  }

  /** Total length of the index (number of vectors). */
  [[nodiscard]] constexpr inline auto size() const noexcept -> IdxT
  {
    if (dataset_fd_.has_value() || graph_fd_.has_value()) { return n_rows_; }
    auto data_rows = dataset_.n_rows();
    return data_rows > 0 ? data_rows : graph_view_.extent(0);
  }

  /** Dimensionality of the data. */
  [[nodiscard]] constexpr inline auto dim() const noexcept -> uint32_t
  {
    return dataset_fd_.has_value() ? dim_ : dataset_.dim();
  }
  /** Graph degree */
  [[nodiscard]] constexpr inline auto graph_degree() const noexcept -> uint32_t
  {
    return graph_fd_.has_value() ? graph_degree_ : graph_view_.extent(1);
  }

  /** Number of rows represented by the graph. */
  [[nodiscard]] constexpr inline auto graph_size() const noexcept -> IdxT
  {
    return graph_fd_.has_value() ? static_cast<IdxT>(n_rows_)
                                 : static_cast<IdxT>(graph_view_.extent(0));
  }

  /** Non-owning dataset binding stored by the index. */
  [[nodiscard]] inline auto dataset() const noexcept -> DatasetViewT const& { return dataset_; }

  /** neighborhood graph [size, graph-degree] */
  [[nodiscard]] inline auto graph() const noexcept
    -> raft::device_matrix_view<const graph_index_type, int64_t, raft::row_major>
  {
    return graph_view_;
  }

  /** Mapping from internal graph node indices to the original user-provided indices. */
  [[nodiscard]] inline auto source_indices() const noexcept
    -> std::optional<raft::device_vector_view<const index_type, int64_t>>
  {
    return source_indices_.has_value()
             ? std::optional<raft::device_vector_view<const index_type, int64_t>>(
                 source_indices_->view())
             : std::nullopt;
  }

  /** Get the dataset file descriptor (for disk-backed index) */
  [[nodiscard]] inline auto dataset_fd() const noexcept
    -> const std::optional<cuvs::util::file_descriptor>&
  {
    return dataset_fd_;
  }

  /** Get the graph file descriptor (for disk-backed index) */
  [[nodiscard]] inline auto graph_fd() const noexcept
    -> const std::optional<cuvs::util::file_descriptor>&
  {
    return graph_fd_;
  }

  /** Get the mapping file descriptor (for disk-backed index) */
  [[nodiscard]] inline auto mapping_fd() const noexcept
    -> const std::optional<cuvs::util::file_descriptor>&
  {
    return mapping_fd_;
  }

  /** Dataset norms for cosine distance [size] */
  [[nodiscard]] inline auto dataset_norms() const noexcept
    -> std::optional<raft::device_vector_view<const float, int64_t>>
  {
    if (dataset_norms_.has_value()) { return raft::make_const_mdspan(dataset_norms_->view()); }
    return std::nullopt;
  }

  // Don't allow copying the index for performance reasons (try avoiding copying data)
  /** \cond */
  index(const index&)                    = delete;
  index(index&&)                         = default;
  auto operator=(const index&) -> index& = delete;
  auto operator=(index&&) -> index&      = default;
  ~index()                               = default;
  /** \endcond */

  /** Construct a graph-only index with a zero-row dataset view placeholder. */
  explicit index(raft::resources const& res,
                 cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded)
    requires(cuvs::neighbors::ann_dataset_view<DatasetViewT, int64_t>)
    : cuvs::neighbors::index(),
      metric_(metric),
      graph_(raft::make_device_matrix<graph_index_type, int64_t>(res, 0, 0)),
      dataset_{cuvs::neighbors::detail::make_empty_dataset_view<DatasetViewT>()},
      dataset_norms_(std::nullopt)
  {
  }

  /** Construct an index from a `dataset_view` and knn_graph.
   *
   * Stores a shallow copy of the dataset view. The index stores a **non-owning** view; the caller
   * must keep the underlying host or device storage alive for the index lifetime.
   *
   * Example — **non-owning** `make_device_padded_dataset_view` (wraps an existing device matrix;
   * that matrix must outlive the index):
   * @code{.cpp}
   *   raft::device_matrix_view<const float, int64_t, raft::row_major> dataset = ...;
   *   auto view = cuvs::neighbors::make_device_padded_dataset_view(res, dataset);
   *   auto graph = raft::make_device_matrix_view<const uint32_t, int64_t>(...);
   *   cuvs::neighbors::cagra::device_padded_index<float> idx(res, metric, view,
   *                                                       raft::make_const_mdspan(graph));
   * @endcode
   *
   * Example — **owning** `make_device_padded_dataset` returns owning storage (`std::unique_ptr`).
   * You must
   * **keep that object alive** (e.g. hold the `unique_ptr` in a variable or member) for as long as
   * the index uses the dataset; the index does not take ownership of the buffer.
   * @code{.cpp}
   *   auto padded_owner = cuvs::neighbors::make_device_padded_dataset(res, dataset_mdspan);
   *   auto view         = padded_owner->view();
   *   cuvs::neighbors::cagra::device_padded_index<float> idx(res, metric, view,
   *                                                       raft::make_const_mdspan(graph));
   *   // `padded_owner` must outlive `idx` (do not let it go out of scope while `idx` is used).
   * @endcode
   */
  template <typename graph_accessor>
  index(raft::resources const& res,
        cuvs::distance::DistanceType metric,
        DatasetViewT const& dataset,
        raft::mdspan<const graph_index_type,
                     raft::matrix_extent<int64_t>,
                     raft::row_major,
                     graph_accessor> knn_graph)
    : cuvs::neighbors::index(),
      metric_(metric),
      graph_(raft::make_device_matrix<graph_index_type, int64_t>(res, 0, 0)),
      dataset_(dataset),
      dataset_norms_(std::nullopt)
  {
    RAFT_EXPECTS(dataset.n_rows() == static_cast<int64_t>(knn_graph.extent(0)),
                 "Dataset and knn_graph must have equal number of rows");
    update_graph(res, knn_graph);

    if constexpr (cuvs::neighbors::is_device_dataset_view_v<DatasetViewT>) {
      if (metric_ == cuvs::distance::DistanceType::CosineExpanded && dataset.n_rows() > 0) {
        compute_dataset_norms_(res);
      }
    }

    raft::resource::sync_stream(res);
  }

  /* Construct an index with a new dataset type by moving the old index and passing in a new
   * dataset*/
  template <ann_dataset_view SrcDatasetViewT>
  index(raft::resources const& res, index<T, IdxT, SrcDatasetViewT>&& other, DatasetViewT dataset)
    : metric_(other.metric_),
      graph_(std::move(other.graph_)),
      graph_view_(other.graph_view_),
      dataset_(dataset),
      source_indices_(std::move(other.source_indices_)),
      dataset_norms_(std::nullopt),
      graph_fd_(std::move(other.graph_fd_)),
      mapping_fd_(std::move(other.mapping_fd_)),
      n_rows_(other.n_rows_),
      dim_(other.dim_),
      graph_degree_(other.graph_degree_)
  {
    if constexpr (is_device_dataset_view_v<DatasetViewT>) {
      if (metric() == cuvs::distance::DistanceType::CosineExpanded) {
        if (dataset_.n_rows() > 0) { compute_dataset_norms_(res); }
      }
    }
  }

  /**
   * Replace the graph with a new graph.
   *
   * Since the new graph is a device array, we store a reference to that, and it is
   * the caller's responsibility to ensure that knn_graph stays alive as long as the index.
   */
  void update_graph(
    raft::resources const& res,
    raft::device_matrix_view<const graph_index_type, int64_t, raft::row_major> knn_graph)
  {
    graph_view_ = knn_graph;
  }

  /**
   * Replace the graph by taking ownership of an existing device matrix.
   */
  void update_graph(raft::resources const&,
                    raft::device_matrix<graph_index_type, int64_t, raft::row_major>&& knn_graph)
  {
    graph_      = std::move(knn_graph);
    graph_view_ = graph_.view();
  }

  /**
   * Replace the graph with a new graph.
   *
   * We create a copy of the graph on the device. The index manages the lifetime of this copy.
   */
  void update_graph(
    raft::resources const& res,
    raft::host_matrix_view<const graph_index_type, int64_t, raft::row_major> knn_graph)
  {
    RAFT_LOG_DEBUG("Copying CAGRA knn graph from host to device");

    if ((graph_.extent(0) != knn_graph.extent(0)) || (graph_.extent(1) != knn_graph.extent(1))) {
      // clear existing memory before allocating to prevent OOM errors on large graphs
      if (graph_.size()) {
        graph_ = raft::make_device_matrix<graph_index_type, int64_t>(res, 0, 0);
      }
      graph_ = raft::make_device_matrix<graph_index_type, int64_t>(
        res, knn_graph.extent(0), knn_graph.extent(1));
    }
    raft::copy(graph_.data_handle(),
               knn_graph.data_handle(),
               knn_graph.size(),
               raft::resource::get_cuda_stream(res));
    graph_view_ = graph_.view();
  }

  /**
   * Replace the source indices with a new source indices taking the ownership of the passed vector.
   */
  void update_source_indices(raft::device_vector<index_type, int64_t>&& source_indices)
  {
    RAFT_EXPECTS(source_indices.extent(0) == size(),
                 "Source indices must have the same number of rows as the index");
    source_indices_.emplace(std::move(source_indices));
  }

  /**
   * Copy the provided source indices into the index.
   */
  template <typename Accessor>
  void update_source_indices(
    raft::resources const& res,
    raft::mdspan<const index_type, raft::vector_extent<int64_t>, raft::row_major, Accessor>
      source_indices)
  {
    RAFT_EXPECTS(source_indices.extent(0) == size(),
                 "Source indices must have the same number of rows as the index");
    // Reset the array if it's not compatible to avoid using more memory than necessary.
    // NB: this likely is never triggered because we check the invariant above (but it doesn't
    // hurt).
    if (source_indices_.has_value()) {
      if (source_indices_->extent(0) != source_indices.extent(0)) { source_indices_.reset(); }
    }
    // Allocate the new array if needed.
    if (!source_indices_.has_value()) {
      source_indices_.emplace(
        raft::make_device_vector<index_type, int64_t>(res, source_indices.extent(0)));
    }
    // Copy the data.
    raft::copy(source_indices_->data_handle(),
               source_indices.data_handle(),
               source_indices.extent(0),
               raft::resource::get_cuda_stream(res));
  }

  /**
   * Update the dataset from a disk file using a file descriptor.
   *
   * This method configures the index to use a disk-based dataset.
   * The dataset file should contain a numpy header followed by vectors in row-major format.
   * The number of rows and dimensionality are read from the numpy header.
   *
   * @param[in] res raft resources
   * @param[in] fd File descriptor (will be moved into the index for lifetime management)
   */
  void update_dataset(raft::resources const& res, cuvs::util::file_descriptor&& fd)
  {
    RAFT_EXPECTS(fd.is_valid(), "Invalid file descriptor provided for dataset");

    auto stream = fd.make_istream();
    if (lseek(fd.get(), 0, SEEK_SET) == -1) {
      RAFT_FAIL("Failed to seek to beginning of dataset file");
    }
    auto header = raft::numpy_serializer::read_header(stream);
    RAFT_EXPECTS(header.shape.size() == 2,
                 "Dataset file should be 2D, got %zu dimensions",
                 header.shape.size());

    n_rows_ = header.shape[0];
    dim_    = header.shape[1];

    RAFT_LOG_DEBUG("ACE: Dataset has shape [%zu, %zu]", n_rows_, dim_);

    // Re-open the file descriptor in read-only mode for subsequent operations
    dataset_fd_.emplace(std::move(fd));

    if constexpr (cuvs::neighbors::is_dense_row_major_dataset_view_v<DatasetViewT> ||
                  cuvs::neighbors::is_empty_dataset_view_v<DatasetViewT>) {
      dataset_ = cuvs::neighbors::detail::make_empty_dataset_view<DatasetViewT>(dim_);
    } else {
      RAFT_FAIL("update_dataset(fd): unsupported DatasetViewT for disk-backed dataset");
    }
    dataset_norms_.reset();
  }

  /**
   * Update the graph from a disk file using a file descriptor.
   *
   * This method configures the index to use a disk-based graph.
   * The graph file should contain a numpy header followed by neighbor indices in row-major format.
   * The number of rows and graph degree are read from the numpy header.
   *
   * @param[in] res raft resources
   * @param[in] fd File descriptor (will be moved into the index for lifetime management)
   */
  void update_graph(raft::resources const& res, cuvs::util::file_descriptor&& fd)
  {
    RAFT_EXPECTS(fd.is_valid(), "Invalid file descriptor provided for graph");

    auto stream = fd.make_istream();
    if (lseek(fd.get(), 0, SEEK_SET) == -1) {
      RAFT_FAIL("Failed to seek to beginning of graph file");
    }
    auto header = raft::numpy_serializer::read_header(stream);
    RAFT_EXPECTS(
      header.shape.size() == 2, "Graph file should be 2D, got %zu dimensions", header.shape.size());

    if (dataset_fd_.has_value() && n_rows_ != 0) {
      RAFT_EXPECTS(n_rows_ == header.shape[0],
                   "Graph size (%zu) must match dataset size (%zu)",
                   header.shape[0],
                   n_rows_);
    }

    n_rows_       = header.shape[0];
    graph_degree_ = header.shape[1];

    RAFT_LOG_DEBUG("ACE: Graph has shape [%zu, %zu]", n_rows_, graph_degree_);

    // Re-open the file descriptor in read-only mode for subsequent operations
    graph_fd_.emplace(std::move(fd));

    graph_      = raft::make_device_matrix<IdxT, int64_t>(res, 0, 0);
    graph_view_ = graph_.view();
  }

  /**
   * Update the dataset mapping from a disk file using a file descriptor.
   *
   * This method configures the index to use a disk-based dataset mapping.
   * The mapping file should contain a numpy header followed by index mappings.
   *
   * @param[in] res raft resources
   * @param[in] fd File descriptor (will be moved into the index for lifetime management)
   */
  void update_mapping(raft::resources const& res, cuvs::util::file_descriptor&& fd)
  {
    RAFT_EXPECTS(fd.is_valid(), "Invalid file descriptor provided for mapping");

    // Read header from file using ifstream
    auto stream = fd.make_istream();
    if (lseek(fd.get(), 0, SEEK_SET) == -1) {
      RAFT_FAIL("Failed to seek to beginning of mapping file");
    }
    auto header = raft::numpy_serializer::read_header(stream);
    RAFT_EXPECTS(header.shape.size() == 1,
                 "Mapping file should be 1D, got %zu dimensions",
                 header.shape.size());

    if (dataset_fd_.has_value() && n_rows_ != 0) {
      RAFT_EXPECTS(header.shape[0] == n_rows_,
                   "Mapping size (%zu) must match dataset size (%zu)",
                   header.shape[0],
                   n_rows_);
    }

    RAFT_LOG_DEBUG("ACE: Mapping has %zu elements", header.shape[0]);

    mapping_fd_.emplace(std::move(fd));
  }

 private:
  template <typename, typename, ann_dataset_view>
  friend struct index;

  friend struct detail::fd_transfer;

  [[nodiscard]] inline auto steal_dataset_fd_() noexcept
    -> std::optional<cuvs::util::file_descriptor>
  {
    return std::exchange(dataset_fd_, std::nullopt);
  }

  [[nodiscard]] inline auto steal_graph_fd_() noexcept -> std::optional<cuvs::util::file_descriptor>
  {
    return std::exchange(graph_fd_, std::nullopt);
  }

  [[nodiscard]] inline auto steal_mapping_fd_() noexcept
    -> std::optional<cuvs::util::file_descriptor>
  {
    return std::exchange(mapping_fd_, std::nullopt);
  }

  cuvs::distance::DistanceType metric_;
  raft::device_matrix<graph_index_type, int64_t, raft::row_major> graph_;
  raft::device_matrix_view<const graph_index_type, int64_t, raft::row_major> graph_view_;
  DatasetViewT dataset_;
  // Mapping from internal graph node indices to the original user-provided indices.
  std::optional<raft::device_vector<IdxT, int64_t>> source_indices_;
  // only float distances supported at the moment
  std::optional<raft::device_vector<float, int64_t>> dataset_norms_;
  // File descriptors for disk-backed index components (ACE disk mode)
  std::optional<cuvs::util::file_descriptor> dataset_fd_;
  std::optional<cuvs::util::file_descriptor> graph_fd_;
  std::optional<cuvs::util::file_descriptor> mapping_fd_;

  CUVS_EXPORT void compute_dataset_norms_(raft::resources const& res);
  size_t n_rows_       = 0;
  size_t dim_          = 0;
  size_t graph_degree_ = 0;
};

/** CAGRA index with the usual padded device dataset view (graph build output type). */
template <typename T, typename IdxT = uint32_t>
using device_padded_index = index<T, IdxT, cuvs::neighbors::device_padded_dataset_view<T, int64_t>>;

/** CAGRA index with a host-resident padded dataset view (returned by host build path). */
template <typename T, typename IdxT = uint32_t>
using host_padded_index = index<T, IdxT, cuvs::neighbors::host_padded_dataset_view<T, int64_t>>;

/** CAGRA index with a device-resident standard (arbitrary stride) dataset view. */
template <typename T, typename IdxT = uint32_t>
using device_standard_index =
  index<T, IdxT, cuvs::neighbors::device_standard_dataset_view<T, int64_t>>;

/** CAGRA index with a host-resident standard dataset view. */
template <typename T, typename IdxT = uint32_t>
using host_standard_index = index<T, IdxT, cuvs::neighbors::host_standard_dataset_view<T, int64_t>>;

/** CAGRA index with a device-resident VPQ dataset. */
template <typename T, typename IdxT = uint32_t, typename CodebookT = half>
using device_pq_index =
  index<T, IdxT, cuvs::neighbors::device_vpq_dataset_view<CodebookT, int64_t>>;

/** CAGRA index with a device-resident BBQ-quantized dataset. */
template <typename T, typename IdxT = uint32_t>
using device_bbq_index = index<T, IdxT, cuvs::neighbors::device_bbq_dataset_view<T, int64_t>>;

/** Index type returned by `cagra::build(res, params, dataset_view)`. */
template <typename DatasetViewT>
using cagra_index_t =
  std::conditional_t<cuvs::neighbors::is_device_vpq_f16_dataset_view_v<DatasetViewT>,
                     device_pq_index<float>,
                     index<cuvs::neighbors::cagra_view_element_type_t<DatasetViewT>,
                           uint32_t,
                           cuvs::neighbors::dataset_view_type_t<DatasetViewT>>>;

/**
 * @}
 */

/**
 * @defgroup cagra_cpp_index_build CAGRA index build functions
 * @{
 */

/**
 * @brief Build the index from a `dataset_view`.
 *
 * Dense device/host views support the usual graph-build algorithms. A device VPQ view with FP16
 * codebooks is built with iterative CAGRA search and must use L2Expanded, 8-bit PQ codes, and a
 * supported PQ subvector length.
 *
 * When `index_params.attach_dataset_on_build = true` (the default), a dense `dataset` view is
 * stored in the returned index as a **non-owning view** — no copy is made. The caller must keep the
 * underlying storage alive for the lifetime of the index. An index backed by a device view is then
 * ready to search immediately.
 *
 * When `index_params.attach_dataset_on_build = false`, only the search graph is built and the
 * returned index holds no dataset.
 *
 * An index backed by a host view cannot be searched. Call the type-changing `update_dataset` with
 * a user-provided device-padded dataset view to obtain a search-ready `device_padded_index`.
 *
 * Note: disk-based ACE builds (`ace_params::use_disk = true`) always set a file-descriptor
 * dataset internally (also host-typed); `attach_dataset_on_build` is ignored there too.
 *
 * Note: Iterative graph construction requires device-resident input. Dense datasets must be a
 * device-padded dataset view. Iterative CAGRA-Q accepts a device-resident VPQ dataset.
 * Host datasets are not supported by iterative construction.
 */
// Concrete non-template overloads for all supported build dataset view types.
// This keeps the public header explicit and stable while implementation remains shared internally.
/**
 * @brief Build directly from a device VPQ dataset view with FP16 codebooks.
 *
 * A VPQ input can only use iterative CAGRA graph construction. When `graph_build_params` is
 * `std::monostate`, iterative construction is selected automatically; explicitly selecting another
 * graph builder is an error. The metric must be `L2Expanded`, PQ codes must be 8-bit, and the PQ
 * subvector length must be 2, 4, or 8.
 *
 * The returned index accepts float queries and stores a non-owning copy of `dataset` when
 * `attach_dataset_on_build` is true. The owning `device_vpq_dataset` must outlive the index.
 *
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset device VPQ dataset view
 * @return built `index<float, uint32_t, device_vpq_dataset_view<half, int64_t>>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_vpq_dataset_view<half, int64_t> dataset)
  -> cuvs::neighbors::cagra::device_pq_index<float, uint32_t, half>;

/**
 * @brief Build from a device padded dataset view (`float`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset device padded dataset view [n_rows, dim]
 * @return built `device_padded_index<float, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_padded_dataset_view<float, int64_t> dataset)
  -> cuvs::neighbors::cagra::device_padded_index<float, uint32_t>;

/**
 * @brief Build from a device standard dataset view (`float`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset device standard dataset view [n_rows, dim]
 * @return built `device_standard_index<float, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_standard_dataset_view<float, int64_t> dataset)
  -> cuvs::neighbors::cagra::device_standard_index<float, uint32_t>;

/**
 * @brief Build from a host padded dataset view (`float`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset host padded dataset view [n_rows, dim]
 * @return built `host_padded_index<float, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::host_padded_dataset_view<float, int64_t> dataset)
  -> cuvs::neighbors::cagra::host_padded_index<float, uint32_t>;

/**
 * @brief Build from a host standard dataset view (`float`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset host standard dataset view [n_rows, dim]
 * @return built `host_standard_index<float, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::host_standard_dataset_view<float, int64_t> dataset)
  -> cuvs::neighbors::cagra::host_standard_index<float, uint32_t>;

/**
 * @brief Build from a device padded dataset view (`half`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset device padded dataset view [n_rows, dim]
 * @return built `device_padded_index<half, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_padded_dataset_view<half, int64_t> dataset)
  -> cuvs::neighbors::cagra::device_padded_index<half, uint32_t>;

/**
 * @brief Build from a device standard dataset view (`half`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset device standard dataset view [n_rows, dim]
 * @return built `device_standard_index<half, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_standard_dataset_view<half, int64_t> dataset)
  -> cuvs::neighbors::cagra::device_standard_index<half, uint32_t>;

/**
 * @brief Build from a host padded dataset view (`half`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset host padded dataset view [n_rows, dim]
 * @return built `host_padded_index<half, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::host_padded_dataset_view<half, int64_t> dataset)
  -> cuvs::neighbors::cagra::host_padded_index<half, uint32_t>;

/**
 * @brief Build from a host standard dataset view (`half`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset host standard dataset view [n_rows, dim]
 * @return built `host_standard_index<half, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::host_standard_dataset_view<half, int64_t> dataset)
  -> cuvs::neighbors::cagra::host_standard_index<half, uint32_t>;

/**
 * @brief Build from a device padded dataset view (`int8_t`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset device padded dataset view [n_rows, dim]
 * @return built `device_padded_index<int8_t, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_padded_dataset_view<int8_t, int64_t> dataset)
  -> cuvs::neighbors::cagra::device_padded_index<int8_t, uint32_t>;

/**
 * @brief Build from a device standard dataset view (`int8_t`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset device standard dataset view [n_rows, dim]
 * @return built `device_standard_index<int8_t, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_standard_dataset_view<int8_t, int64_t> dataset)
  -> cuvs::neighbors::cagra::device_standard_index<int8_t, uint32_t>;

/**
 * @brief Build from a host padded dataset view (`int8_t`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset host padded dataset view [n_rows, dim]
 * @return built `host_padded_index<int8_t, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::host_padded_dataset_view<int8_t, int64_t> dataset)
  -> cuvs::neighbors::cagra::host_padded_index<int8_t, uint32_t>;

/**
 * @brief Build from a host standard dataset view (`int8_t`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset host standard dataset view [n_rows, dim]
 * @return built `host_standard_index<int8_t, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::host_standard_dataset_view<int8_t, int64_t> dataset)
  -> cuvs::neighbors::cagra::host_standard_index<int8_t, uint32_t>;

/**
 * @brief Build from a device padded dataset view (`uint8_t`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset device padded dataset view [n_rows, dim]
 * @return built `device_padded_index<uint8_t, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_padded_dataset_view<uint8_t, int64_t> dataset)
  -> cuvs::neighbors::cagra::device_padded_index<uint8_t, uint32_t>;

/**
 * @brief Build from a device standard dataset view (`uint8_t`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset device standard dataset view [n_rows, dim]
 * @return built `device_standard_index<uint8_t, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_standard_dataset_view<uint8_t, int64_t> dataset)
  -> cuvs::neighbors::cagra::device_standard_index<uint8_t, uint32_t>;

/**
 * @brief Build from a host padded dataset view (`uint8_t`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset host padded dataset view [n_rows, dim]
 * @return built `host_padded_index<uint8_t, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::host_padded_dataset_view<uint8_t, int64_t> dataset)
  -> cuvs::neighbors::cagra::host_padded_index<uint8_t, uint32_t>;

/**
 * @brief Build from a host standard dataset view (`uint8_t`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset host standard dataset view [n_rows, dim]
 * @return built `host_standard_index<uint8_t, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::host_standard_dataset_view<uint8_t, int64_t> dataset)
  -> cuvs::neighbors::cagra::host_standard_index<uint8_t, uint32_t>;

/**
 * @brief Build from a device BBQ-quantized dataset view, optionally against a second, wider
 * encoding of the same rows.
 *
 * The kNN graph is built from the quantized codes alone, so the uncompressed vectors are never
 * needed and peak memory is driven by the code size. Without @p dataset_query, distances are
 * symmetric between the codes of @p dataset; with it, they are asymmetric between the codes of
 * @p dataset (document side) and the codes of @p dataset_query (query side). The supported
 * (dataset, dataset_query) layout pairs are (packed_1b, packed_4b), (packed_1b, transposed_2b),
 * (packed_1b, transposed_4b) and (transposed_2b, transposed_4b); both datasets must hold the same
 * rows, encoded against the same centroid.
 *
 * Only nn-descent graph construction is available (IVF-PQ, iterative CAGRA search, and ACE all read
 * uncompressed vectors), and the metric must be one of L2Expanded, L2SqrtExpanded, CosineExpanded,
 * or InnerProduct and must match the metric the quantizer corrections were generated for.
 *
 * The returned index refers to @p dataset when `params.attach_dataset_on_build` is set, and cannot
 * be searched: CAGRA has no BBQ search kernels. Call the type-changing `update_dataset` with an
 * uncompressed device-padded dataset to search the resulting graph.
 *
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset device BBQ dataset view read on the document side [n_rows, dim]
 * @param[in] dataset_query optional device BBQ dataset view read on the query side [n_rows, dim]
 * @return built `device_bbq_index<float, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_bbq_dataset_view<float, int64_t> dataset,
           std::optional<cuvs::neighbors::device_bbq_dataset_view<float, int64_t>> dataset_query =
             std::nullopt) -> cuvs::neighbors::cagra::device_bbq_index<float, uint32_t>;

/** @copydoc build(raft::resources const& res, const cuvs::neighbors::cagra::index_params& params,
 * cuvs::neighbors::device_bbq_dataset_view<float, int64_t> dataset,
 * std::optional<cuvs::neighbors::device_bbq_dataset_view<float, int64_t>> dataset_query) */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_bbq_dataset_view<half, int64_t> dataset,
           std::optional<cuvs::neighbors::device_bbq_dataset_view<half, int64_t>> dataset_query =
             std::nullopt) -> cuvs::neighbors::cagra::device_bbq_index<half, uint32_t>;

/** @copydoc build(raft::resources const& res, const cuvs::neighbors::cagra::index_params& params,
 * cuvs::neighbors::device_bbq_dataset_view<float, int64_t> dataset,
 * std::optional<cuvs::neighbors::device_bbq_dataset_view<float, int64_t>> dataset_query) */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_bbq_dataset_view<int8_t, int64_t> dataset,
           std::optional<cuvs::neighbors::device_bbq_dataset_view<int8_t, int64_t>> dataset_query =
             std::nullopt) -> cuvs::neighbors::cagra::device_bbq_index<int8_t, uint32_t>;

/** @copydoc build(raft::resources const& res, const cuvs::neighbors::cagra::index_params& params,
 * cuvs::neighbors::device_bbq_dataset_view<float, int64_t> dataset,
 * std::optional<cuvs::neighbors::device_bbq_dataset_view<float, int64_t>> dataset_query) */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_bbq_dataset_view<uint8_t, int64_t> dataset,
           std::optional<cuvs::neighbors::device_bbq_dataset_view<uint8_t, int64_t>> dataset_query =
             std::nullopt) -> cuvs::neighbors::cagra::device_bbq_index<uint8_t, uint32_t>;

/**
 * @}
 */

/**
 * @defgroup cagra_cpp_index_extend CAGRA extend functions
 * @{
 */

// Concrete non-template overloads for all supported index types.
// Previously a single template <T, IdxT, DatasetViewT> covered all index types; it has been
// replaced with explicit overloads to maintain a stable non-template ABI. When a new index
// type is added (e.g. a future host_padded_index extend), add a corresponding overload here.
// Index types for which extend is not meaningful (e.g. VPQ — read-only compressed codes)
// are intentionally omitted.

/** @brief Add new vectors to a CAGRA index
 *
 * Note: `extend` does not concatenate datasets. The caller owns the final dataset and must
 * pre-populate a single padded device matrix of size `(n_old + n_new) x dim` (or overallocation
 * with a view whose logical `n_rows` is `n_old + n_new`):
 *   - rows `[0, new_start_row)` hold the original vectors attached to `idx`
 *   - rows `[new_start_row, n_rows)` hold the additional vectors
 * `new_start_row` must equal `idx.size()` today. The library only extends the graph and rebinds
 * the index to `extended_dataset`. Keep that view alive for the index lifetime.
 *
 * Usage example:
 * @code{.cpp}
 *   using namespace cuvs::neighbors;
 *   // Build `extended` = old || new on device, padded for CAGRA.
 *   auto extended = make_device_padded_dataset(res, concatenated_view);
 *   auto extended_view = extended->view();
 *
 *   cagra::extend_params params;
 *   int64_t new_start_row = static_cast<int64_t>(index.size());
 *   cagra::extend(res, params, extended_view, new_start_row, index);
 * @endcode
 *
 * @param[in] handle raft resources
 * @param[in] params extend params
 * @param[in] extended_dataset caller-owned device-padded view already containing old || new rows
 * @param[in] new_start_row row index where the additional vectors begin (must equal `idx.size()`)
 * @param[in,out] idx CAGRA index; graph is extended and dataset view is rebound
 */
void extend(raft::resources const& handle,
            const cagra::extend_params& params,
            cuvs::neighbors::device_padded_dataset_view<float, int64_t> extended_dataset,
            int64_t new_start_row,
            cuvs::neighbors::cagra::device_padded_index<float, uint32_t>& idx);

/** @brief Add new vectors to a CAGRA index. See the float overload for the full contract. */
void extend(raft::resources const& handle,
            const cagra::extend_params& params,
            cuvs::neighbors::device_padded_dataset_view<half, int64_t> extended_dataset,
            int64_t new_start_row,
            cuvs::neighbors::cagra::device_padded_index<half, uint32_t>& idx);

/** @brief Add new vectors to a CAGRA index. See the float overload for the full contract. */
void extend(raft::resources const& handle,
            const cagra::extend_params& params,
            cuvs::neighbors::device_padded_dataset_view<int8_t, int64_t> extended_dataset,
            int64_t new_start_row,
            cuvs::neighbors::cagra::device_padded_index<int8_t, uint32_t>& idx);

/** @brief Add new vectors to a CAGRA index. See the float overload for the full contract. */
void extend(raft::resources const& handle,
            const cagra::extend_params& params,
            cuvs::neighbors::device_padded_dataset_view<uint8_t, int64_t> extended_dataset,
            int64_t new_start_row,
            cuvs::neighbors::cagra::device_padded_index<uint8_t, uint32_t>& idx);

/**
 * @}
 */

/**
 * @defgroup cagra_cpp_index_search CAGRA search functions
 * @{
 */

// Concrete non-template overloads for all supported index types.
// Explicit overloads (not a single template) keep a stable link ABI for the C API.
// When a new index type is added, add matching overloads here and in cagra_search_inst.cu.in.

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built device_padded_index with uint32_t neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_padded_index<float, uint32_t>& index,
            raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built device_padded_index with uint32_t neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_padded_index<half, uint32_t>& index,
            raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built device_padded_index with uint32_t neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_padded_index<int8_t, uint32_t>& index,
            raft::device_matrix_view<const int8_t, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built device_padded_index with uint32_t neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_padded_index<uint8_t, uint32_t>& index,
            raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built device_padded_index with int64_t neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_padded_index<float, uint32_t>& index,
            raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built device_padded_index with int64_t neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_padded_index<half, uint32_t>& index,
            raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built device_padded_index with int64_t neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_padded_index<int8_t, uint32_t>& index,
            raft::device_matrix_view<const int8_t, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built device_padded_index with int64_t neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_padded_index<uint8_t, uint32_t>& index,
            raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

// device_standard_index overloads (uint32_t neighbor indices)
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_standard_index<float, uint32_t>& index,
            raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_standard_index<half, uint32_t>& index,
            raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_standard_index<int8_t, uint32_t>& index,
            raft::device_matrix_view<const int8_t, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_standard_index<uint8_t, uint32_t>& index,
            raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

// device_standard_index overloads (int64_t neighbor indices)
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_standard_index<float, uint32_t>& index,
            raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_standard_index<half, uint32_t>& index,
            raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_standard_index<int8_t, uint32_t>& index,
            raft::device_matrix_view<const int8_t, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_standard_index<uint8_t, uint32_t>& index,
            raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

// FP16-codebook VPQ index overloads (uint32_t neighbor indices)
/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built VPQ index with FP16 codebooks and uint32_t
 * neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_pq_index<float, uint32_t, half>& index,
            raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built VPQ index with FP16 codebooks and uint32_t
 * neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_pq_index<half, uint32_t, half>& index,
            raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built VPQ index with FP16 codebooks and uint32_t
 * neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_pq_index<int8_t, uint32_t, half>& index,
            raft::device_matrix_view<const int8_t, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built VPQ index with FP16 codebooks and uint32_t
 * neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_pq_index<uint8_t, uint32_t, half>& index,
            raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

// FP16-codebook VPQ index overloads (int64_t neighbor indices)
/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built VPQ index with FP16 codebooks and int64_t
 * neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_pq_index<float, uint32_t, half>& index,
            raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built VPQ index with FP16 codebooks and int64_t
 * neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_pq_index<half, uint32_t, half>& index,
            raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built VPQ index with FP16 codebooks and int64_t
 * neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_pq_index<int8_t, uint32_t, half>& index,
            raft::device_matrix_view<const int8_t, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built VPQ index with FP16 codebooks and int64_t
 * neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_pq_index<uint8_t, uint32_t, half>& index,
            raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

// TODO: Create an abstraction for multi-partition indices.
// Reference issue: https://github.com/NVIDIA/cuvs/issues/2281
/**
 * @brief Search multiple CAGRA index partitions concurrently and return the global top-k per
 * query.
 *
 * For each query row in @p queries, the kernel searches all partitions in parallel into an
 * internal intermediate buffer, applies per-partition distance post-processing, runs a batched
 * top-k merge across partitions, and writes the final outputs. The call returns when all work
 * has been submitted to the stream associated with @p res (not necessarily completed); call
 * @c raft::resource::sync_stream on @p res to wait for completion.
 *
 * @note Calling this API with a single partition (@p indices of size 1) still exercises the
 * multi-partition implementation rather than the single-index search overloads above, and the
 * behaviors are not guaranteed to be equivalent.
 *
 * @note All index partitions must use the same distance metric and graph degree; partition sizes
 * may differ. Compressed (VPQ) datasets are not currently supported in multi-partition search, so
 * partitions must be built on in-memory strided datasets.
 *
 * @param[in]  res            raft resources
 * @param[in]  params         search parameters (shared across partitions)
 * @param[in]  indices        CAGRA index objects, one per partition
 * @param[in]  queries        queries matrix, shape [n_queries, dim]; searched against every
 *                            partition
 * @param[out] partition_ids  which partition each neighbor came from, shape [n_queries, k]
 * @param[out] neighbors      ordinal in the corresponding partition's dataset, shape
 *                            [n_queries, k]
 * @param[out] distances      post-processed distance for each (query, neighbor), shape
 *                            [n_queries, k]
 */
void search(
  raft::resources const& res,
  cuvs::neighbors::cagra::search_params const& params,
  const std::vector<const cuvs::neighbors::cagra::index<float, uint32_t>*>& indices,
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> partition_ids,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
  raft::device_matrix_view<float, int64_t, raft::row_major> distances,
  const std::vector<cuvs::core::bitset_view<std::uint32_t, int64_t>>& partition_bitsets = {});

/**
 * @brief Search multiple CAGRA index partitions concurrently and return the global top-k per
 * query.
 *
 * For each query row in @p queries, the kernel searches all partitions in parallel into an
 * internal intermediate buffer, applies per-partition distance post-processing, runs a batched
 * top-k merge across partitions, and writes the final outputs. The call returns when all work
 * has been submitted to the stream associated with @p res (not necessarily completed); call
 * @c raft::resource::sync_stream on @p res to wait for completion.
 *
 * @note Calling this API with a single partition (@p indices of size 1) still exercises the
 * multi-partition implementation rather than the single-index search overloads above, and the
 * behaviors are not guaranteed to be equivalent.
 *
 * @note All index partitions must use the same distance metric and graph degree; partition sizes
 * may differ. Compressed (VPQ) datasets are not currently supported in multi-partition search, so
 * partitions must be built on in-memory strided datasets.
 *
 * @param[in]  res            raft resources
 * @param[in]  params         search parameters (shared across partitions)
 * @param[in]  indices        CAGRA index objects, one per partition
 * @param[in]  queries        queries matrix, shape [n_queries, dim]; searched against every
 *                            partition
 * @param[out] partition_ids  which partition each neighbor came from, shape [n_queries, k]
 * @param[out] neighbors      ordinal in the corresponding partition's dataset, shape
 *                            [n_queries, k]
 * @param[out] distances      post-processed distance for each (query, neighbor), shape
 *                            [n_queries, k]
 */
void search(
  raft::resources const& res,
  cuvs::neighbors::cagra::search_params const& params,
  const std::vector<const cuvs::neighbors::cagra::index<float, uint32_t>*>& indices,
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> partition_ids,
  raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
  raft::device_matrix_view<float, int64_t, raft::row_major> distances,
  const std::vector<cuvs::core::bitset_view<std::uint32_t, int64_t>>& partition_bitsets = {});

/**
 * @brief Search multiple CAGRA index partitions concurrently and return the global top-k per
 * query.
 *
 * For each query row in @p queries, the kernel searches all partitions in parallel into an
 * internal intermediate buffer, applies per-partition distance post-processing, runs a batched
 * top-k merge across partitions, and writes the final outputs. The call returns when all work
 * has been submitted to the stream associated with @p res (not necessarily completed); call
 * @c raft::resource::sync_stream on @p res to wait for completion.
 *
 * @note Calling this API with a single partition (@p indices of size 1) still exercises the
 * multi-partition implementation rather than the single-index search overloads above, and the
 * behaviors are not guaranteed to be equivalent.
 *
 * @note All index partitions must use the same distance metric and graph degree; partition sizes
 * may differ. Compressed (VPQ) datasets are not currently supported in multi-partition search, so
 * partitions must be built on in-memory strided datasets.
 *
 * @param[in]  res            raft resources
 * @param[in]  params         search parameters (shared across partitions)
 * @param[in]  indices        CAGRA index objects, one per partition
 * @param[in]  queries        queries matrix, shape [n_queries, dim]; searched against every
 *                            partition
 * @param[out] partition_ids  which partition each neighbor came from, shape [n_queries, k]
 * @param[out] neighbors      ordinal in the corresponding partition's dataset, shape
 *                            [n_queries, k]
 * @param[out] distances      post-processed distance for each (query, neighbor), shape
 *                            [n_queries, k]
 */
void search(
  raft::resources const& res,
  cuvs::neighbors::cagra::search_params const& params,
  const std::vector<const cuvs::neighbors::cagra::index<half, uint32_t>*>& indices,
  raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> partition_ids,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
  raft::device_matrix_view<float, int64_t, raft::row_major> distances,
  const std::vector<cuvs::core::bitset_view<std::uint32_t, int64_t>>& partition_bitsets = {});

/**
 * @brief Search multiple CAGRA index partitions concurrently and return the global top-k per
 * query.
 *
 * For each query row in @p queries, the kernel searches all partitions in parallel into an
 * internal intermediate buffer, applies per-partition distance post-processing, runs a batched
 * top-k merge across partitions, and writes the final outputs. The call returns when all work
 * has been submitted to the stream associated with @p res (not necessarily completed); call
 * @c raft::resource::sync_stream on @p res to wait for completion.
 *
 * @note Calling this API with a single partition (@p indices of size 1) still exercises the
 * multi-partition implementation rather than the single-index search overloads above, and the
 * behaviors are not guaranteed to be equivalent.
 *
 * @note All index partitions must use the same distance metric and graph degree; partition sizes
 * may differ. Compressed (VPQ) datasets are not currently supported in multi-partition search, so
 * partitions must be built on in-memory strided datasets.
 *
 * @param[in]  res            raft resources
 * @param[in]  params         search parameters (shared across partitions)
 * @param[in]  indices        CAGRA index objects, one per partition
 * @param[in]  queries        queries matrix, shape [n_queries, dim]; searched against every
 *                            partition
 * @param[out] partition_ids  which partition each neighbor came from, shape [n_queries, k]
 * @param[out] neighbors      ordinal in the corresponding partition's dataset, shape
 *                            [n_queries, k]
 * @param[out] distances      post-processed distance for each (query, neighbor), shape
 *                            [n_queries, k]
 */
void search(
  raft::resources const& res,
  cuvs::neighbors::cagra::search_params const& params,
  const std::vector<const cuvs::neighbors::cagra::index<half, uint32_t>*>& indices,
  raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> partition_ids,
  raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
  raft::device_matrix_view<float, int64_t, raft::row_major> distances,
  const std::vector<cuvs::core::bitset_view<std::uint32_t, int64_t>>& partition_bitsets = {});

/**
 * @brief Search multiple CAGRA index partitions concurrently and return the global top-k per
 * query.
 *
 * For each query row in @p queries, the kernel searches all partitions in parallel into an
 * internal intermediate buffer, applies per-partition distance post-processing, runs a batched
 * top-k merge across partitions, and writes the final outputs. The call returns when all work
 * has been submitted to the stream associated with @p res (not necessarily completed); call
 * @c raft::resource::sync_stream on @p res to wait for completion.
 *
 * @note Calling this API with a single partition (@p indices of size 1) still exercises the
 * multi-partition implementation rather than the single-index search overloads above, and the
 * behaviors are not guaranteed to be equivalent.
 *
 * @note All index partitions must use the same distance metric and graph degree; partition sizes
 * may differ. Compressed (VPQ) datasets are not currently supported in multi-partition search, so
 * partitions must be built on in-memory strided datasets.
 *
 * @param[in]  res            raft resources
 * @param[in]  params         search parameters (shared across partitions)
 * @param[in]  indices        CAGRA index objects, one per partition
 * @param[in]  queries        queries matrix, shape [n_queries, dim]; searched against every
 *                            partition
 * @param[out] partition_ids  which partition each neighbor came from, shape [n_queries, k]
 * @param[out] neighbors      ordinal in the corresponding partition's dataset, shape
 *                            [n_queries, k]
 * @param[out] distances      post-processed distance for each (query, neighbor), shape
 *                            [n_queries, k]
 */
void search(
  raft::resources const& res,
  cuvs::neighbors::cagra::search_params const& params,
  const std::vector<const cuvs::neighbors::cagra::index<int8_t, uint32_t>*>& indices,
  raft::device_matrix_view<const int8_t, int64_t, raft::row_major> queries,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> partition_ids,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
  raft::device_matrix_view<float, int64_t, raft::row_major> distances,
  const std::vector<cuvs::core::bitset_view<std::uint32_t, int64_t>>& partition_bitsets = {});

/**
 * @brief Search multiple CAGRA index partitions concurrently and return the global top-k per
 * query.
 *
 * For each query row in @p queries, the kernel searches all partitions in parallel into an
 * internal intermediate buffer, applies per-partition distance post-processing, runs a batched
 * top-k merge across partitions, and writes the final outputs. The call returns when all work
 * has been submitted to the stream associated with @p res (not necessarily completed); call
 * @c raft::resource::sync_stream on @p res to wait for completion.
 *
 * @note Calling this API with a single partition (@p indices of size 1) still exercises the
 * multi-partition implementation rather than the single-index search overloads above, and the
 * behaviors are not guaranteed to be equivalent.
 *
 * @note All index partitions must use the same distance metric and graph degree; partition sizes
 * may differ. Compressed (VPQ) datasets are not currently supported in multi-partition search, so
 * partitions must be built on in-memory strided datasets.
 *
 * @param[in]  res            raft resources
 * @param[in]  params         search parameters (shared across partitions)
 * @param[in]  indices        CAGRA index objects, one per partition
 * @param[in]  queries        queries matrix, shape [n_queries, dim]; searched against every
 *                            partition
 * @param[out] partition_ids  which partition each neighbor came from, shape [n_queries, k]
 * @param[out] neighbors      ordinal in the corresponding partition's dataset, shape
 *                            [n_queries, k]
 * @param[out] distances      post-processed distance for each (query, neighbor), shape
 *                            [n_queries, k]
 */
void search(
  raft::resources const& res,
  cuvs::neighbors::cagra::search_params const& params,
  const std::vector<const cuvs::neighbors::cagra::index<int8_t, uint32_t>*>& indices,
  raft::device_matrix_view<const int8_t, int64_t, raft::row_major> queries,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> partition_ids,
  raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
  raft::device_matrix_view<float, int64_t, raft::row_major> distances,
  const std::vector<cuvs::core::bitset_view<std::uint32_t, int64_t>>& partition_bitsets = {});

/**
 * @brief Search multiple CAGRA index partitions concurrently and return the global top-k per
 * query.
 *
 * For each query row in @p queries, the kernel searches all partitions in parallel into an
 * internal intermediate buffer, applies per-partition distance post-processing, runs a batched
 * top-k merge across partitions, and writes the final outputs. The call returns when all work
 * has been submitted to the stream associated with @p res (not necessarily completed); call
 * @c raft::resource::sync_stream on @p res to wait for completion.
 *
 * @note Calling this API with a single partition (@p indices of size 1) still exercises the
 * multi-partition implementation rather than the single-index search overloads above, and the
 * behaviors are not guaranteed to be equivalent.
 *
 * @note All index partitions must use the same distance metric and graph degree; partition sizes
 * may differ. Compressed (VPQ) datasets are not currently supported in multi-partition search, so
 * partitions must be built on in-memory strided datasets.
 *
 * @param[in]  res            raft resources
 * @param[in]  params         search parameters (shared across partitions)
 * @param[in]  indices        CAGRA index objects, one per partition
 * @param[in]  queries        queries matrix, shape [n_queries, dim]; searched against every
 *                            partition
 * @param[out] partition_ids  which partition each neighbor came from, shape [n_queries, k]
 * @param[out] neighbors      ordinal in the corresponding partition's dataset, shape
 *                            [n_queries, k]
 * @param[out] distances      post-processed distance for each (query, neighbor), shape
 *                            [n_queries, k]
 */
void search(
  raft::resources const& res,
  cuvs::neighbors::cagra::search_params const& params,
  const std::vector<const cuvs::neighbors::cagra::index<uint8_t, uint32_t>*>& indices,
  raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> queries,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> partition_ids,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
  raft::device_matrix_view<float, int64_t, raft::row_major> distances,
  const std::vector<cuvs::core::bitset_view<std::uint32_t, int64_t>>& partition_bitsets = {});

/**
 * @brief Search multiple CAGRA index partitions concurrently and return the global top-k per
 * query.
 *
 * For each query row in @p queries, the kernel searches all partitions in parallel into an
 * internal intermediate buffer, applies per-partition distance post-processing, runs a batched
 * top-k merge across partitions, and writes the final outputs. The call returns when all work
 * has been submitted to the stream associated with @p res (not necessarily completed); call
 * @c raft::resource::sync_stream on @p res to wait for completion.
 *
 * @note Calling this API with a single partition (@p indices of size 1) still exercises the
 * multi-partition implementation rather than the single-index search overloads above, and the
 * behaviors are not guaranteed to be equivalent.
 *
 * @note All index partitions must use the same distance metric and graph degree; partition sizes
 * may differ. Compressed (VPQ) datasets are not currently supported in multi-partition search, so
 * partitions must be built on in-memory strided datasets.
 *
 * @param[in]  res            raft resources
 * @param[in]  params         search parameters (shared across partitions)
 * @param[in]  indices        CAGRA index objects, one per partition
 * @param[in]  queries        queries matrix, shape [n_queries, dim]; searched against every
 *                            partition
 * @param[out] partition_ids  which partition each neighbor came from, shape [n_queries, k]
 * @param[out] neighbors      ordinal in the corresponding partition's dataset, shape
 *                            [n_queries, k]
 * @param[out] distances      post-processed distance for each (query, neighbor), shape
 *                            [n_queries, k]
 */
void search(
  raft::resources const& res,
  cuvs::neighbors::cagra::search_params const& params,
  const std::vector<const cuvs::neighbors::cagra::index<uint8_t, uint32_t>*>& indices,
  raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> queries,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> partition_ids,
  raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
  raft::device_matrix_view<float, int64_t, raft::row_major> distances,
  const std::vector<cuvs::core::bitset_view<std::uint32_t, int64_t>>& partition_bitsets = {});

/**
 * @}
 */

/**
 * @defgroup cagra_cpp_serialize CAGRA serialize functions
 * @{
 */

/** Dataset storage kind recorded in a serialized CAGRA index. */
enum class serialized_dataset_kind : std::uint32_t {
  /** The serialized index does not contain a dataset payload. */
  none = 0,
  /** Device-resident dataset using CAGRA's padded row layout. */
  device_padded = 1,
  /** Device-resident dataset using its standard row layout. */
  device_standard = 2,
  /** Host-resident dataset using CAGRA's padded row layout. */
  host_padded = 3,
  /** Host-resident dataset using its standard row layout. */
  host_standard = 4,
};

/** Current experimental CAGRA serialization format version. */
inline constexpr int cagra_serialization_version = 6;

// Serialize and deserialize are overloaded for device/host and padded/standard dense indexes.
// They use the same strided dataset payload; the serialized dataset kind selects the matching
// owning dataset type during deserialization. To support a new dataset kind, add matching
// overloads here and a corresponding deserialize_<kind> in detail/dataset_serialize.hpp.

/**
 * Save the index to file.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create a string with a filepath
 * std::string filename("/path/to/index");
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize(handle, filename, index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] filename the file name for saving the index
 * @param[in] index CAGRA index
 * @param[in] include_dataset Whether or not to write out the dataset to the file.
 *
 */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_padded_index<float>& index,
               bool include_dataset = true);

/**
 * Load index from file.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create a string with a filepath
 * std::string filename("/path/to/index");

 * cuvs::neighbors::cagra::device_padded_index<float> index;
 * cuvs::neighbors::cagra::deserialize(handle, filename, &index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] filename the name of the file that stores the index
 * @param[out] index the cagra index
 * @param[out] out_dataset if non-null, on success may be set to an owned deserialized dataset
 *            when the file includes dataset data; may be left unchanged otherwise. Optional; pass
 *            nullptr to ignore.
 */
void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::device_padded_index<float>* index,
  std::unique_ptr<cuvs::neighbors::device_padded_dataset<float, int64_t>>* out_dataset = nullptr);

/**
 * Write the index to an output stream
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create an output stream
 * std::ostream os(std::cout.rdbuf());
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize(handle, os, index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] os output stream
 * @param[in] index CAGRA index
 * @param[in] include_dataset Whether or not to write out the dataset to the file.
 */
void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_padded_index<float>& index,
               bool include_dataset = true);

/**
 * Load index from input stream
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create an input stream
 * std::istream is(std::cin.rdbuf());
 * cuvs::neighbors::cagra::device_padded_index<float> index;
 * cuvs::neighbors::cagra::deserialize(handle, is, &index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] is input stream
 * @param[out] index the cagra index
 * @param[out] out_dataset if non-null, on success may be set to an owned deserialized dataset
 *            when the stream includes dataset data; may be left unchanged otherwise. Optional; pass
 *            nullptr to ignore.
 */
void deserialize(
  raft::resources const& handle,
  std::istream& is,
  cuvs::neighbors::cagra::device_padded_index<float>* index,
  std::unique_ptr<cuvs::neighbors::device_padded_dataset<float, int64_t>>* out_dataset = nullptr);
/**
 * Save the index to file.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create a string with a filepath
 * std::string filename("/path/to/index");
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize(handle, filename, index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] filename the file name for saving the index
 * @param[in] index CAGRA index
 * @param[in] include_dataset Whether or not to write out the dataset to the file.
 *
 */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_padded_index<half>& index,
               bool include_dataset = true);

/**
 * Load index from file.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create a string with a filepath
 * std::string filename("/path/to/index");

 * cuvs::neighbors::cagra::device_padded_index<half> index;
 * cuvs::neighbors::cagra::deserialize(handle, filename, &index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] filename the name of the file that stores the index
 * @param[out] index the cagra index
 * @param[out] out_dataset if non-null, on success may be set to an owned deserialized dataset
 *            when the file includes dataset data; may be left unchanged otherwise. Optional; pass
 *            nullptr to ignore.
 */
void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::device_padded_index<half>* index,
  std::unique_ptr<cuvs::neighbors::device_padded_dataset<half, int64_t>>* out_dataset = nullptr);

/**
 * Write the index to an output stream
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create an output stream
 * std::ostream os(std::cout.rdbuf());
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize(handle, os, index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] os output stream
 * @param[in] index CAGRA index
 * @param[in] include_dataset Whether or not to write out the dataset to the file.
 */
void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_padded_index<half>& index,
               bool include_dataset = true);

/**
 * Load index from input stream
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create an input stream
 * std::istream is(std::cin.rdbuf());
 * cuvs::neighbors::cagra::device_padded_index<half> index;
 * cuvs::neighbors::cagra::deserialize(handle, is, &index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] is input stream
 * @param[out] index the cagra index
 * @param[out] out_dataset if non-null, on success may be set to an owned deserialized dataset
 *            when the stream includes dataset data; may be left unchanged otherwise. Optional; pass
 *            nullptr to ignore.
 */
void deserialize(
  raft::resources const& handle,
  std::istream& is,
  cuvs::neighbors::cagra::device_padded_index<half>* index,
  std::unique_ptr<cuvs::neighbors::device_padded_dataset<half, int64_t>>* out_dataset = nullptr);

/**
 * Save the index to file.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create a string with a filepath
 * std::string filename("/path/to/index");
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize(handle, filename, index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] filename the file name for saving the index
 * @param[in] index CAGRA index
 * @param[in] include_dataset Whether or not to write out the dataset to the file.
 */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_padded_index<int8_t>& index,
               bool include_dataset = true);

/**
 * Load index from file.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create a string with a filepath
 * std::string filename("/path/to/index");

 * cuvs::neighbors::cagra::device_padded_index<int8_t> index;
 * cuvs::neighbors::cagra::deserialize(handle, filename, &index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] filename the name of the file that stores the index
 * @param[out] index the cagra index
 * @param[out] out_dataset if non-null, on success may be set to an owned deserialized dataset
 *            when the file includes dataset data; may be left unchanged otherwise. Optional; pass
 *            nullptr to ignore.
 */
void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::device_padded_index<int8_t>* index,
  std::unique_ptr<cuvs::neighbors::device_padded_dataset<int8_t, int64_t>>* out_dataset = nullptr);

/**
 * Write the index to an output stream
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create an output stream
 * std::ostream os(std::cout.rdbuf());
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize(handle, os, index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] os output stream
 * @param[in] index CAGRA index
 * @param[in] include_dataset Whether or not to write out the dataset to the file.
 */
void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_padded_index<int8_t>& index,
               bool include_dataset = true);

/**
 * Load index from input stream
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create an input stream
 * std::istream is(std::cin.rdbuf());
 * cuvs::neighbors::cagra::device_padded_index<int8_t> index;
 * cuvs::neighbors::cagra::deserialize(handle, is, &index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] is input stream
 * @param[out] index the cagra index
 * @param[out] out_dataset if non-null, on success may be set to an owned deserialized dataset
 *            when the stream includes dataset data; may be left unchanged otherwise. Optional; pass
 *            nullptr to ignore.
 */
void deserialize(
  raft::resources const& handle,
  std::istream& is,
  cuvs::neighbors::cagra::device_padded_index<int8_t>* index,
  std::unique_ptr<cuvs::neighbors::device_padded_dataset<int8_t, int64_t>>* out_dataset = nullptr);

/**
 * Save the index to file.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create a string with a filepath
 * std::string filename("/path/to/index");
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize(handle, filename, index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] filename the file name for saving the index
 * @param[in] index CAGRA index
 * @param[in] include_dataset Whether or not to write out the dataset to the file.
 */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_padded_index<uint8_t>& index,
               bool include_dataset = true);

/**
 * Load index from file.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create a string with a filepath
 * std::string filename("/path/to/index");

 * cuvs::neighbors::cagra::device_padded_index<uint8_t> index;
 * cuvs::neighbors::cagra::deserialize(handle, filename, &index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] filename the name of the file that stores the index
 * @param[out] index the cagra index
 * @param[out] out_dataset if non-null, on success may be set to an owned deserialized dataset
 *            when the file includes dataset data; may be left unchanged otherwise. Optional; pass
 *            nullptr to ignore.
 */
void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::device_padded_index<uint8_t>* index,
  std::unique_ptr<cuvs::neighbors::device_padded_dataset<uint8_t, int64_t>>* out_dataset = nullptr);

/**
 * Write the index to an output stream
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create an output stream
 * std::ostream os(std::cout.rdbuf());
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize(handle, os, index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] os output stream
 * @param[in] index CAGRA index
 * @param[in] include_dataset Whether or not to write out the dataset to the file.
 */
void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_padded_index<uint8_t>& index,
               bool include_dataset = true);

/**
 * Load index from input stream
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create an input stream
 * std::istream is(std::cin.rdbuf());
 * cuvs::neighbors::cagra::device_padded_index<uint8_t> index;
 * cuvs::neighbors::cagra::deserialize(handle, is, &index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] is input stream
 * @param[out] index the cagra index
 * @param[out] out_dataset if non-null, on success may be set to an owned deserialized dataset
 *            when the stream includes dataset data; may be left unchanged otherwise. Optional; pass
 *            nullptr to ignore.
 */
void deserialize(
  raft::resources const& handle,
  std::istream& is,
  cuvs::neighbors::cagra::device_padded_index<uint8_t>* index,
  std::unique_ptr<cuvs::neighbors::device_padded_dataset<uint8_t, int64_t>>* out_dataset = nullptr);

void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_standard_index<float>& index,
               bool include_dataset = true);

void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::device_standard_index<float>* index,
  std::unique_ptr<cuvs::neighbors::device_standard_dataset<float, int64_t>>* out_dataset = nullptr);

void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_standard_index<float>& index,
               bool include_dataset = true);

void deserialize(
  raft::resources const& handle,
  std::istream& is,
  cuvs::neighbors::cagra::device_standard_index<float>* index,
  std::unique_ptr<cuvs::neighbors::device_standard_dataset<float, int64_t>>* out_dataset = nullptr);

void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_standard_index<half>& index,
               bool include_dataset = true);

void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::device_standard_index<half>* index,
  std::unique_ptr<cuvs::neighbors::device_standard_dataset<half, int64_t>>* out_dataset = nullptr);

void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_standard_index<half>& index,
               bool include_dataset = true);

void deserialize(
  raft::resources const& handle,
  std::istream& is,
  cuvs::neighbors::cagra::device_standard_index<half>* index,
  std::unique_ptr<cuvs::neighbors::device_standard_dataset<half, int64_t>>* out_dataset = nullptr);

void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_standard_index<int8_t>& index,
               bool include_dataset = true);

void deserialize(raft::resources const& handle,
                 const std::string& filename,
                 cuvs::neighbors::cagra::device_standard_index<int8_t>* index,
                 std::unique_ptr<cuvs::neighbors::device_standard_dataset<int8_t, int64_t>>*
                   out_dataset = nullptr);

void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_standard_index<int8_t>& index,
               bool include_dataset = true);

void deserialize(raft::resources const& handle,
                 std::istream& is,
                 cuvs::neighbors::cagra::device_standard_index<int8_t>* index,
                 std::unique_ptr<cuvs::neighbors::device_standard_dataset<int8_t, int64_t>>*
                   out_dataset = nullptr);

void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_standard_index<uint8_t>& index,
               bool include_dataset = true);

void deserialize(raft::resources const& handle,
                 const std::string& filename,
                 cuvs::neighbors::cagra::device_standard_index<uint8_t>* index,
                 std::unique_ptr<cuvs::neighbors::device_standard_dataset<uint8_t, int64_t>>*
                   out_dataset = nullptr);

void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_standard_index<uint8_t>& index,
               bool include_dataset = true);

void deserialize(raft::resources const& handle,
                 std::istream& is,
                 cuvs::neighbors::cagra::device_standard_index<uint8_t>* index,
                 std::unique_ptr<cuvs::neighbors::device_standard_dataset<uint8_t, int64_t>>*
                   out_dataset = nullptr);

/* FP16-codebook device_pq_index graph-only overloads (CAGRA-Q).
 *
 * These overloads persist the graph and index metadata, but not the attached PQ dataset. Attach a
 * compatible dataset with `update_dataset` after deserialization before searching.
 */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_pq_index<float>& index);

void deserialize(raft::resources const& handle,
                 const std::string& filename,
                 cuvs::neighbors::cagra::device_pq_index<float>* index);

void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_pq_index<float>& index);

void deserialize(raft::resources const& handle,
                 std::istream& is,
                 cuvs::neighbors::cagra::device_pq_index<float>* index);

void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_pq_index<half>& index);

void deserialize(raft::resources const& handle,
                 const std::string& filename,
                 cuvs::neighbors::cagra::device_pq_index<half>* index);

void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_pq_index<half>& index);

void deserialize(raft::resources const& handle,
                 std::istream& is,
                 cuvs::neighbors::cagra::device_pq_index<half>* index);

void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_pq_index<int8_t>& index);

void deserialize(raft::resources const& handle,
                 const std::string& filename,
                 cuvs::neighbors::cagra::device_pq_index<int8_t>* index);

void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_pq_index<int8_t>& index);

void deserialize(raft::resources const& handle,
                 std::istream& is,
                 cuvs::neighbors::cagra::device_pq_index<int8_t>* index);

void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_pq_index<uint8_t>& index);

void deserialize(raft::resources const& handle,
                 const std::string& filename,
                 cuvs::neighbors::cagra::device_pq_index<uint8_t>* index);

void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_pq_index<uint8_t>& index);

void deserialize(raft::resources const& handle,
                 std::istream& is,
                 cuvs::neighbors::cagra::device_pq_index<uint8_t>* index);

/* device_bbq_index graph-only overloads (CAGRA + BBQ).
 *
 * These overloads persist the graph and index metadata, but not the attached BBQ dataset
 * Attach a compatible dataset with `update_dataset` after deserialization before searching.
 */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_bbq_index<float>& index);

void deserialize(raft::resources const& handle,
                 const std::string& filename,
                 cuvs::neighbors::cagra::device_bbq_index<float>* index);

void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_bbq_index<float>& index);

void deserialize(raft::resources const& handle,
                 std::istream& is,
                 cuvs::neighbors::cagra::device_bbq_index<float>* index);

void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_bbq_index<half>& index);

void deserialize(raft::resources const& handle,
                 const std::string& filename,
                 cuvs::neighbors::cagra::device_bbq_index<half>* index);

void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_bbq_index<half>& index);

void deserialize(raft::resources const& handle,
                 std::istream& is,
                 cuvs::neighbors::cagra::device_bbq_index<half>* index);

void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_bbq_index<int8_t>& index);

void deserialize(raft::resources const& handle,
                 const std::string& filename,
                 cuvs::neighbors::cagra::device_bbq_index<int8_t>* index);

void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_bbq_index<int8_t>& index);

void deserialize(raft::resources const& handle,
                 std::istream& is,
                 cuvs::neighbors::cagra::device_bbq_index<int8_t>* index);

void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_bbq_index<uint8_t>& index);

void deserialize(raft::resources const& handle,
                 const std::string& filename,
                 cuvs::neighbors::cagra::device_bbq_index<uint8_t>* index);

void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_bbq_index<uint8_t>& index);

void deserialize(raft::resources const& handle,
                 std::istream& is,
                 cuvs::neighbors::cagra::device_bbq_index<uint8_t>* index);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::host_padded_index<float>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::host_padded_index<float>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::host_standard_index<float>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::host_standard_index<float>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::host_padded_index<half>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::host_padded_index<half>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::host_standard_index<half>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::host_standard_index<half>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::host_padded_index<int8_t>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::host_padded_index<int8_t>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::host_standard_index<int8_t>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::host_standard_index<int8_t>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::host_padded_index<uint8_t>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::host_padded_index<uint8_t>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::host_standard_index<uint8_t>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::host_standard_index<uint8_t>& index,
               bool include_dataset = true);

/** @copydoc deserialize */
void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::host_padded_index<float>* index,
  std::unique_ptr<cuvs::neighbors::host_padded_dataset<float, int64_t>>* out_dataset = nullptr);

/** @copydoc deserialize */
void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::host_standard_index<float>* index,
  std::unique_ptr<cuvs::neighbors::host_standard_dataset<float, int64_t>>* out_dataset = nullptr);

/** @copydoc deserialize */
void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::host_padded_index<half>* index,
  std::unique_ptr<cuvs::neighbors::host_padded_dataset<half, int64_t>>* out_dataset = nullptr);

/** @copydoc deserialize */
void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::host_standard_index<half>* index,
  std::unique_ptr<cuvs::neighbors::host_standard_dataset<half, int64_t>>* out_dataset = nullptr);

/** @copydoc deserialize */
void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::host_padded_index<int8_t>* index,
  std::unique_ptr<cuvs::neighbors::host_padded_dataset<int8_t, int64_t>>* out_dataset = nullptr);

/** @copydoc deserialize */
void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::host_standard_index<int8_t>* index,
  std::unique_ptr<cuvs::neighbors::host_standard_dataset<int8_t, int64_t>>* out_dataset = nullptr);

/** @copydoc deserialize */
void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::host_padded_index<uint8_t>* index,
  std::unique_ptr<cuvs::neighbors::host_padded_dataset<uint8_t, int64_t>>* out_dataset = nullptr);

/** @copydoc deserialize */
void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::host_standard_index<uint8_t>* index,
  std::unique_ptr<cuvs::neighbors::host_standard_dataset<uint8_t, int64_t>>* out_dataset = nullptr);

/**
 * Write the CAGRA built index as a base layer HNSW index to an output stream
 * NOTE: The saved index can only be read by the hnswlib wrapper in cuVS,
 *       as the serialization format is not compatible with the original hnswlib.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create an output stream
 * std::ostream os(std::cout.rdbuf());
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize_to_hnswlib(handle, os, index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] os output stream
 * @param[in] index CAGRA index
 * @param[in] dataset [optional] host array that stores the dataset, required if the index
 *            does not contain the dataset.
 *
 */
void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::device_padded_index<float>& index,
  std::optional<raft::host_matrix_view<const float, int64_t, raft::row_major>> dataset =
    std::nullopt);

/**
 * Save a CAGRA build index in hnswlib base-layer-only serialized format
 * NOTE: The saved index can only be read by the hnswlib wrapper in cuVS,
 *       as the serialization format is not compatible with the original hnswlib.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create a string with a filepath
 * std::string filename("/path/to/index");
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize_to_hnswlib(handle, filename, index);
 * @endcode
 *
 *
 * @param[in] handle the raft handle
 * @param[in] filename the file name for saving the index
 * @param[in] index CAGRA index
 * @param[in] dataset [optional] host array that stores the dataset, required if the index
 *            does not contain the dataset.
 *
 */
void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::device_padded_index<float>& index,
  std::optional<raft::host_matrix_view<const float, int64_t, raft::row_major>> dataset =
    std::nullopt);

/**
 * Write the CAGRA built index as a base layer HNSW index to an output stream
 * NOTE: The saved index can only be read by the hnswlib wrapper in cuVS,
 *       as the serialization format is not compatible with the original hnswlib.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create an output stream
 * std::ostream os(std::cout.rdbuf());
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize_to_hnswlib(handle, os, index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] os output stream
 * @param[in] index CAGRA index
 * @param[in] dataset [optional] host array that stores the dataset, required if the index
 *            does not contain the dataset.
 *
 */
void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::device_padded_index<half>& index,
  std::optional<raft::host_matrix_view<const half, int64_t, raft::row_major>> dataset =
    std::nullopt);

/**
 * Save a CAGRA build index in hnswlib base-layer-only serialized format
 * NOTE: The saved index can only be read by the hnswlib wrapper in cuVS,
 *       as the serialization format is not compatible with the original hnswlib.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create a string with a filepath
 * std::string filename("/path/to/index");
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize_to_hnswlib(handle, filename, index);
 * @endcode
 *
 *
 * @param[in] handle the raft handle
 * @param[in] filename the file name for saving the index
 * @param[in] index CAGRA index
 * @param[in] dataset [optional] host array that stores the dataset, required if the index
 *            does not contain the dataset.
 *
 */
void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::device_padded_index<half>& index,
  std::optional<raft::host_matrix_view<const half, int64_t, raft::row_major>> dataset =
    std::nullopt);

/**
 * Write the CAGRA built index as a base layer HNSW index to an output stream
 * NOTE: The saved index can only be read by the hnswlib wrapper in cuVS,
 *       as the serialization format is not compatible with the original hnswlib.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create an output stream
 * std::ostream os(std::cout.rdbuf());
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize_to_hnswlib(handle, os, index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] os output stream
 * @param[in] index CAGRA index
 * @param[in] dataset [optional] host array that stores the dataset, required if the index
 *            does not contain the dataset.
 *
 */
void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::device_padded_index<int8_t>& index,
  std::optional<raft::host_matrix_view<const int8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

/**
 * Save a CAGRA build index in hnswlib base-layer-only serialized format
 * NOTE: The saved index can only be read by the hnswlib wrapper in cuVS,
 *       as the serialization format is not compatible with the original hnswlib.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create a string with a filepath
 * std::string filename("/path/to/index");
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize_to_hnswlib(handle, filename, index);
 * @endcode
 *
 *
 * @param[in] handle the raft handle
 * @param[in] filename the file name for saving the index
 * @param[in] index CAGRA index
 * @param[in] dataset [optional] host array that stores the dataset, required if the index
 *            does not contain the dataset.
 *
 */
void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::device_padded_index<int8_t>& index,
  std::optional<raft::host_matrix_view<const int8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

/**
 * Write the CAGRA built index as a base layer HNSW index to an output stream
 * NOTE: The saved index can only be read by the hnswlib wrapper in cuVS,
 *       as the serialization format is not compatible with the original hnswlib.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create an output stream
 * std::ostream os(std::cout.rdbuf());
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize_to_hnswlib(handle, os, index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] os output stream
 * @param[in] index CAGRA index
 * @param[in] dataset [optional] host array that stores the dataset, required if the index
 *            does not contain the dataset.
 *
 */
void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::device_padded_index<uint8_t>& index,
  std::optional<raft::host_matrix_view<const uint8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

/**
 * Save a CAGRA build index in hnswlib base-layer-only serialized format
 * NOTE: The saved index can only be read by the hnswlib wrapper in cuVS,
 *       as the serialization format is not compatible with the original hnswlib.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create a string with a filepath
 * std::string filename("/path/to/index");
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize_to_hnswlib(handle, filename, index);
 * @endcode
 *
 *
 * @param[in] handle the raft handle
 * @param[in] filename the file name for saving the index
 * @param[in] index CAGRA index
 * @param[in] dataset [optional] host array that stores the dataset, required if the index
 *            does not contain the dataset.
 *
 */
void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::device_padded_index<uint8_t>& index,
  std::optional<raft::host_matrix_view<const uint8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::device_standard_index<float>& index,
  std::optional<raft::host_matrix_view<const float, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::device_standard_index<float>& index,
  std::optional<raft::host_matrix_view<const float, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::device_standard_index<half>& index,
  std::optional<raft::host_matrix_view<const half, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::device_standard_index<half>& index,
  std::optional<raft::host_matrix_view<const half, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::device_standard_index<int8_t>& index,
  std::optional<raft::host_matrix_view<const int8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::device_standard_index<int8_t>& index,
  std::optional<raft::host_matrix_view<const int8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::device_standard_index<uint8_t>& index,
  std::optional<raft::host_matrix_view<const uint8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::device_standard_index<uint8_t>& index,
  std::optional<raft::host_matrix_view<const uint8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

/**
 * Write the CAGRA built index as a base layer HNSW index to an output stream.
 * Requires `dataset` — host builds do not store vectors in the index.
 */
void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::host_padded_index<float>& index,
  std::optional<raft::host_matrix_view<const float, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::host_padded_index<float>& index,
  std::optional<raft::host_matrix_view<const float, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::host_padded_index<half>& index,
  std::optional<raft::host_matrix_view<const half, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::host_padded_index<half>& index,
  std::optional<raft::host_matrix_view<const half, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::host_padded_index<int8_t>& index,
  std::optional<raft::host_matrix_view<const int8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::host_padded_index<int8_t>& index,
  std::optional<raft::host_matrix_view<const int8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::host_padded_index<uint8_t>& index,
  std::optional<raft::host_matrix_view<const uint8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::host_padded_index<uint8_t>& index,
  std::optional<raft::host_matrix_view<const uint8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

/**
 * Write the CAGRA built index as a base layer HNSW index to an output stream.
 * Requires `dataset` — host builds do not store vectors in the index.
 */
void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::host_standard_index<float>& index,
  std::optional<raft::host_matrix_view<const float, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::host_standard_index<float>& index,
  std::optional<raft::host_matrix_view<const float, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::host_standard_index<half>& index,
  std::optional<raft::host_matrix_view<const half, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::host_standard_index<half>& index,
  std::optional<raft::host_matrix_view<const half, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::host_standard_index<int8_t>& index,
  std::optional<raft::host_matrix_view<const int8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::host_standard_index<int8_t>& index,
  std::optional<raft::host_matrix_view<const int8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::host_standard_index<uint8_t>& index,
  std::optional<raft::host_matrix_view<const uint8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::host_standard_index<uint8_t>& index,
  std::optional<raft::host_matrix_view<const uint8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

/**
 * @}
 */

/**
 * @defgroup cagra_cpp_index_merge CAGRA index build functions
 * @{
 */

enum class merge_algo {
  /** Select Fastener when its complete preflight succeeds, otherwise preserve rebuild behavior. */
  AUTO,
  /** Require Fastener and reject unsupported configurations. */
  FASTENER,
  /** Concatenate datasets and rebuild the graph. */
  REBUILD,
};

/** C++ controls for physical CAGRA index merge. */
struct merge_params {
  merge_algo algo        = merge_algo::AUTO;
  uint32_t levels        = 2;
  uint32_t root_fanout   = 2;
  uint32_t lower_fanout  = 3;
  double leader_fraction = 0.02;
  uint32_t max_leaders   = 1024;
  uint32_t leaf_size     = 256;
  uint32_t leaf_degree   = 4;
};

/** @brief Merge multiple physical CAGRA indices into one.
 *
 * The caller is responsible for concatenating every input index's dataset into a single
 * `merged_dataset` buffer (see `concatenate_datasets()`). `merge()` only builds/merges the graph
 * and rebinds the returned index to `merged_dataset` -- it never allocates or copies dataset rows
 * itself. This mirrors the `extend()` contract.
 *
 * The caller is responsible for concatenating every input index's dataset into a single
 * `merged_dataset` buffer (see `concatenate_datasets()`). `merge()` only builds/merges the graph
 * and rebinds the returned index to `merged_dataset` -- it never allocates or copies dataset rows
 * itself. This mirrors the `extend()` contract.
 *
 * `merge_params` selects the algorithm and defaults to `merge_algo::AUTO`. AUTO runs Fastener only
 * after a non-mutating preflight validates every input and option; otherwise it calls the existing
 * rebuild implementation. REBUILD always preserves every input dataset.
 *
 * Fastener supports uncompressed `float`, `half`, `int8_t`, and `uint8_t` indices using
 * L2Expanded and `uint32_t` graph IDs. Fastener uses `root_fanout` at the first split and
 * `lower_fanout` at every later split. Fanouts from 1 through 32, leader fractions in (0, 1],
 * leader caps through 8192, leaf sizes from 1 through 256, and leaf degrees from 1 through 8 are
 * supported. The configured spill width times `leaf_degree` must not exceed 255.
 * `index_params::graph_degree` is the final output degree.
 *
 * `merge()` never mutates the input indices. The caller owns `merged_dataset` and must keep it
 * alive for the lifetime of the returned index, which holds only a view of it.
 *
 * @note This API only supports physical merge (`merge_strategy = MERGE_STRATEGY_PHYSICAL`).
 * All input indices must use the same `DatasetViewT` (dense padded or standard device views),
 * and must share one row stride.
 *
 * Usage example:
 * @code{.cpp}
 *   using namespace cuvs::neighbors;
 *   std::vector<cagra::index<float, uint32_t>*> indices{&index0, &index1};
 *
 *   auto merged      = concatenate_datasets<float>(res, indices->as_dataset_view_vector());
 *   auto merged_view = merged->as_dataset_view();
 *
 *   auto merged_index = cagra::merge(res, index_params, indices, merged_view);
 * @endcode
 *
 * @param[in] res RAFT resources used for the merge.
 * @param[in] params Parameters for the returned CAGRA index.
 * @param[in] indices CAGRA indices to merge.
 * @param[in] merged_dataset Caller-owned storage already containing the concatenated dataset rows
 * (one row per vector, same dimension and stride as the input datasets).
 * @return The merged physical CAGRA index.
 */
auto merge(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           std::vector<cuvs::neighbors::cagra::device_padded_index<float, uint32_t>*>& indices,
           cuvs::neighbors::device_padded_dataset_view<float, int64_t> merged_dataset,
           const cuvs::neighbors::cagra::merge_params& merge_params = {})
  -> cuvs::neighbors::cagra::device_padded_index<float, uint32_t>;

auto merge(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           std::vector<cuvs::neighbors::cagra::device_standard_index<float, uint32_t>*>& indices,
           cuvs::neighbors::device_standard_dataset_view<float, int64_t> merged_dataset,
           const cuvs::neighbors::cagra::merge_params& merge_params = {})
  -> cuvs::neighbors::cagra::device_standard_index<float, uint32_t>;

auto merge(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           std::vector<cuvs::neighbors::cagra::device_padded_index<half, uint32_t>*>& indices,
           cuvs::neighbors::device_padded_dataset_view<half, int64_t> merged_dataset,
           const cuvs::neighbors::cagra::merge_params& merge_params = {})
  -> cuvs::neighbors::cagra::device_padded_index<half, uint32_t>;

auto merge(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           std::vector<cuvs::neighbors::cagra::device_standard_index<half, uint32_t>*>& indices,
           cuvs::neighbors::device_standard_dataset_view<half, int64_t> merged_dataset,
           const cuvs::neighbors::cagra::merge_params& merge_params = {})
  -> cuvs::neighbors::cagra::device_standard_index<half, uint32_t>;

auto merge(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           std::vector<cuvs::neighbors::cagra::device_padded_index<int8_t, uint32_t>*>& indices,
           cuvs::neighbors::device_padded_dataset_view<int8_t, int64_t> merged_dataset,
           const cuvs::neighbors::cagra::merge_params& merge_params = {})
  -> cuvs::neighbors::cagra::device_padded_index<int8_t, uint32_t>;

auto merge(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           std::vector<cuvs::neighbors::cagra::device_standard_index<int8_t, uint32_t>*>& indices,
           cuvs::neighbors::device_standard_dataset_view<int8_t, int64_t> merged_dataset,
           const cuvs::neighbors::cagra::merge_params& merge_params = {})
  -> cuvs::neighbors::cagra::device_standard_index<int8_t, uint32_t>;

auto merge(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           std::vector<cuvs::neighbors::cagra::device_padded_index<uint8_t, uint32_t>*>& indices,
           cuvs::neighbors::device_padded_dataset_view<uint8_t, int64_t> merged_dataset,
           const cuvs::neighbors::cagra::merge_params& merge_params = {})
  -> cuvs::neighbors::cagra::device_padded_index<uint8_t, uint32_t>;

auto merge(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           std::vector<cuvs::neighbors::cagra::device_standard_index<uint8_t, uint32_t>*>& indices,
           cuvs::neighbors::device_standard_dataset_view<uint8_t, int64_t> merged_dataset,
           const cuvs::neighbors::cagra::merge_params& merge_params = {})
  -> cuvs::neighbors::cagra::device_standard_index<uint8_t, uint32_t>;

/**
 * @}
 */

/// \defgroup mg_cpp_index_build ANN MG index build

/// \ingroup mg_cpp_index_build
/**
 * @brief Builds a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index_params configure the index building
 * @param[in] index_dataset a row-major matrix on host [n_rows, dim]
 *
 * @return the constructed CAGRA MG index
 */
auto build(const raft::resources& clique,
           const cuvs::neighbors::mg_index_params<cagra::index_params>& index_params,
           cuvs::neighbors::host_standard_dataset_view<float, int64_t> index_dataset)
  -> cuvs::neighbors::mg_index<cagra::device_standard_index<float, uint32_t>, float, uint32_t>;

/// \ingroup mg_cpp_index_build
/**
 * @brief Builds a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index_params configure the index building
 * @param[in] index_dataset a row-major matrix on host [n_rows, dim]
 *
 * @return the constructed CAGRA MG index
 */
auto build(const raft::resources& clique,
           const cuvs::neighbors::mg_index_params<cagra::index_params>& index_params,
           cuvs::neighbors::host_standard_dataset_view<half, int64_t> index_dataset)
  -> cuvs::neighbors::mg_index<cagra::device_standard_index<half, uint32_t>, half, uint32_t>;

/// \ingroup mg_cpp_index_build
/**
 * @brief Builds a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index_params configure the index building
 * @param[in] index_dataset a row-major matrix on host [n_rows, dim]
 *
 * @return the constructed CAGRA MG index
 */
auto build(const raft::resources& clique,
           const cuvs::neighbors::mg_index_params<cagra::index_params>& index_params,
           cuvs::neighbors::host_standard_dataset_view<int8_t, int64_t> index_dataset)
  -> cuvs::neighbors::mg_index<cagra::device_standard_index<int8_t, uint32_t>, int8_t, uint32_t>;

/// \ingroup mg_cpp_index_build
/**
 * @brief Builds a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index_params configure the index building
 * @param[in] index_dataset a row-major matrix on host [n_rows, dim]
 *
 * @return the constructed CAGRA MG index
 */
auto build(const raft::resources& clique,
           const cuvs::neighbors::mg_index_params<cagra::index_params>& index_params,
           cuvs::neighbors::host_standard_dataset_view<uint8_t, int64_t> index_dataset)
  -> cuvs::neighbors::mg_index<cagra::device_standard_index<uint8_t, uint32_t>, uint8_t, uint32_t>;

/// \ingroup mg_cpp_index_build
/**
 * @brief Builds a multi-GPU index from a padded host dataset (`float`).
 *
 * The index takes the padded row width (the row stride of `index_dataset`) as its dimension, so
 * the search queries must be this wide. The padding is zero and does not change the L2, inner
 * product and cosine distances, so zero-pad the queries to the index dimension.
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index_params configure the index building
 * @param[in] index_dataset a padded row-major matrix on host [n_rows, row stride]
 *
 * @return the constructed CAGRA MG index
 */
auto build(const raft::resources& clique,
           const cuvs::neighbors::mg_index_params<cagra::index_params>& index_params,
           cuvs::neighbors::host_padded_dataset_view<float, int64_t> index_dataset)
  -> cuvs::neighbors::mg_index<cagra::device_padded_index<float, uint32_t>, float, uint32_t>;

/// \ingroup mg_cpp_index_build
/**
 * @brief Builds a multi-GPU index from a padded host dataset (`half`).
 *
 * The index takes the padded row width (the row stride of `index_dataset`) as its dimension, so
 * the search queries must be this wide. The padding is zero and does not change the L2, inner
 * product and cosine distances, so zero-pad the queries to the index dimension.
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index_params configure the index building
 * @param[in] index_dataset a padded row-major matrix on host [n_rows, row stride]
 *
 * @return the constructed CAGRA MG index
 */
auto build(const raft::resources& clique,
           const cuvs::neighbors::mg_index_params<cagra::index_params>& index_params,
           cuvs::neighbors::host_padded_dataset_view<half, int64_t> index_dataset)
  -> cuvs::neighbors::mg_index<cagra::device_padded_index<half, uint32_t>, half, uint32_t>;

/// \ingroup mg_cpp_index_build
/**
 * @brief Builds a multi-GPU index from a padded host dataset (`int8_t`).
 *
 * The index takes the padded row width (the row stride of `index_dataset`) as its dimension, so
 * the search queries must be this wide. The padding is zero and does not change the L2, inner
 * product and cosine distances, so zero-pad the queries to the index dimension.
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index_params configure the index building
 * @param[in] index_dataset a padded row-major matrix on host [n_rows, row stride]
 *
 * @return the constructed CAGRA MG index
 */
auto build(const raft::resources& clique,
           const cuvs::neighbors::mg_index_params<cagra::index_params>& index_params,
           cuvs::neighbors::host_padded_dataset_view<int8_t, int64_t> index_dataset)
  -> cuvs::neighbors::mg_index<cagra::device_padded_index<int8_t, uint32_t>, int8_t, uint32_t>;

/// \ingroup mg_cpp_index_build
/**
 * @brief Builds a multi-GPU index from a padded host dataset (`uint8_t`).
 *
 * The index takes the padded row width (the row stride of `index_dataset`) as its dimension, so
 * the search queries must be this wide. The padding is zero and does not change the L2, inner
 * product and cosine distances, so zero-pad the queries to the index dimension.
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index_params configure the index building
 * @param[in] index_dataset a padded row-major matrix on host [n_rows, row stride]
 *
 * @return the constructed CAGRA MG index
 */
auto build(const raft::resources& clique,
           const cuvs::neighbors::mg_index_params<cagra::index_params>& index_params,
           cuvs::neighbors::host_padded_dataset_view<uint8_t, int64_t> index_dataset)
  -> cuvs::neighbors::mg_index<cagra::device_padded_index<uint8_t, uint32_t>, uint8_t, uint32_t>;

/**
 * @brief Consume a standard MG CAGRA index and attach a padded dataset for search.
 *
 * This moves each rank-local CAGRA graph into the returned padded MG index.
 */
auto update_dataset(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_standard_index<float, uint32_t>, float, uint32_t>&& idx,
  cuvs::neighbors::device_padded_dataset_view<float, int64_t> padded_dataset)
  -> cuvs::neighbors::mg_index<cagra::device_padded_index<float, uint32_t>, float, uint32_t>;

auto update_dataset(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_standard_index<half, uint32_t>, half, uint32_t>&& idx,
  cuvs::neighbors::device_padded_dataset_view<half, int64_t> padded_dataset)
  -> cuvs::neighbors::mg_index<cagra::device_padded_index<half, uint32_t>, half, uint32_t>;

auto update_dataset(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_standard_index<int8_t, uint32_t>, int8_t, uint32_t>&& idx,
  cuvs::neighbors::device_padded_dataset_view<int8_t, int64_t> padded_dataset)
  -> cuvs::neighbors::mg_index<cagra::device_padded_index<int8_t, uint32_t>, int8_t, uint32_t>;

auto update_dataset(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_standard_index<uint8_t, uint32_t>, uint8_t, uint32_t>&&
    idx,
  cuvs::neighbors::device_padded_dataset_view<uint8_t, int64_t> padded_dataset)
  -> cuvs::neighbors::mg_index<cagra::device_padded_index<uint8_t, uint32_t>, uint8_t, uint32_t>;

/**
 * @brief Update an existing padded MG CAGRA index with a padded dataset of the same layout.
 */
void update_dataset(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_padded_index<float, uint32_t>, float, uint32_t>& idx,
  cuvs::neighbors::device_padded_dataset_view<float, int64_t> padded_dataset);

void update_dataset(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_padded_index<half, uint32_t>, half, uint32_t>& idx,
  cuvs::neighbors::device_padded_dataset_view<half, int64_t> padded_dataset);

void update_dataset(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_padded_index<int8_t, uint32_t>, int8_t, uint32_t>& idx,
  cuvs::neighbors::device_padded_dataset_view<int8_t, int64_t> padded_dataset);

void update_dataset(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_padded_index<uint8_t, uint32_t>, uint8_t, uint32_t>& idx,
  cuvs::neighbors::device_padded_dataset_view<uint8_t, int64_t> padded_dataset);

/// \defgroup mg_cpp_index_extend ANN MG index extend

/// \ingroup mg_cpp_index_extend
/**
 * @brief Extends a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::cagra::extend(clique, index, new_vectors, std::nullopt);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] new_vectors host dataset view [n_rows, dim]
 * @param[in] new_indices optional vector on host [n_rows],
 * `std::nullopt` means default continuous range `[0...n_rows)`
 *
 */
void extend(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_padded_index<float, uint32_t>, float, uint32_t>& index,
  cuvs::neighbors::host_padded_dataset_view<float, int64_t> new_vectors,
  std::optional<raft::host_vector_view<const uint32_t, int64_t>> new_indices);

/// \ingroup mg_cpp_index_extend
/**
 * @brief Extends a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::cagra::extend(clique, index, new_vectors, std::nullopt);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] new_vectors host dataset view [n_rows, dim]
 * @param[in] new_indices optional vector on host [n_rows],
 * `std::nullopt` means default continuous range `[0...n_rows)`
 *
 */
void extend(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_standard_index<float, uint32_t>, float, uint32_t>& index,
  cuvs::neighbors::host_standard_dataset_view<float, int64_t> new_vectors,
  std::optional<raft::host_vector_view<const uint32_t, int64_t>> new_indices);

/// \ingroup mg_cpp_index_extend
/**
 * @brief Extends a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::cagra::extend(clique, index, new_vectors, std::nullopt);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] new_vectors host dataset view [n_rows, dim]
 * @param[in] new_indices optional vector on host [n_rows],
 * `std::nullopt` means default continuous range `[0...n_rows)`
 *
 */
void extend(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_padded_index<half, uint32_t>, half, uint32_t>& index,
  cuvs::neighbors::host_padded_dataset_view<half, int64_t> new_vectors,
  std::optional<raft::host_vector_view<const uint32_t, int64_t>> new_indices);

/** @copydoc extend */
void extend(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_standard_index<half, uint32_t>, half, uint32_t>& index,
  cuvs::neighbors::host_standard_dataset_view<half, int64_t> new_vectors,
  std::optional<raft::host_vector_view<const uint32_t, int64_t>> new_indices);

/// \ingroup mg_cpp_index_extend
/**
 * @brief Extends a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::cagra::extend(clique, index, new_vectors, std::nullopt);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] new_vectors host dataset view [n_rows, dim]
 * @param[in] new_indices optional vector on host [n_rows],
 * `std::nullopt` means default continuous range `[0...n_rows)`
 *
 */
void extend(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_padded_index<int8_t, uint32_t>, int8_t, uint32_t>& index,
  cuvs::neighbors::host_padded_dataset_view<int8_t, int64_t> new_vectors,
  std::optional<raft::host_vector_view<const uint32_t, int64_t>> new_indices);

/** @copydoc extend */
void extend(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_standard_index<int8_t, uint32_t>, int8_t, uint32_t>&
    index,
  cuvs::neighbors::host_standard_dataset_view<int8_t, int64_t> new_vectors,
  std::optional<raft::host_vector_view<const uint32_t, int64_t>> new_indices);

/// \ingroup mg_cpp_index_extend
/**
 * @brief Extends a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::cagra::extend(clique, index, new_vectors, std::nullopt);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] new_vectors host dataset view [n_rows, dim]
 * @param[in] new_indices optional vector on host [n_rows],
 * `std::nullopt` means default continuous range `[0...n_rows)`
 *
 */
void extend(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_padded_index<uint8_t, uint32_t>, uint8_t, uint32_t>&
    index,
  cuvs::neighbors::host_padded_dataset_view<uint8_t, int64_t> new_vectors,
  std::optional<raft::host_vector_view<const uint32_t, int64_t>> new_indices);

/** @copydoc extend */
void extend(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_standard_index<uint8_t, uint32_t>, uint8_t, uint32_t>&
    index,
  cuvs::neighbors::host_standard_dataset_view<uint8_t, int64_t> new_vectors,
  std::optional<raft::host_vector_view<const uint32_t, int64_t>> new_indices);

/// \defgroup mg_cpp_index_search ANN MG index search

/// \ingroup mg_cpp_index_search
/**
 * @brief Searches a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::mg_search_params<cagra::search_params> search_params;
 * cuvs::neighbors::cagra::search(clique, index, search_params, queries, neighbors,
 * distances);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] search_params configure the index search
 * @param[in] queries a row-major matrix on host [n_rows, dim]
 * @param[out] neighbors a row-major matrix on host [n_rows, n_neighbors]
 * @param[out] distances a row-major matrix on host [n_rows, n_neighbors]
 *
 */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_padded_index<float, uint32_t>, float, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const float, int64_t, row_major> queries,
  raft::host_matrix_view<int64_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/** @copydoc search */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_standard_index<float, uint32_t>, float, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const float, int64_t, row_major> queries,
  raft::host_matrix_view<int64_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/// \ingroup mg_cpp_index_search
/**
 * @brief Searches a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::mg_search_params<cagra::search_params> search_params;
 * cuvs::neighbors::cagra::search(clique, index, search_params, queries, neighbors,
 * distances);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] search_params configure the index search
 * @param[in] queries a row-major matrix on host [n_rows, dim]
 * @param[out] neighbors a row-major matrix on host [n_rows, n_neighbors]
 * @param[out] distances a row-major matrix on host [n_rows, n_neighbors]
 *
 */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_padded_index<half, uint32_t>, half, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const half, int64_t, row_major> queries,
  raft::host_matrix_view<int64_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/** @copydoc search */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_standard_index<half, uint32_t>, half, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const half, int64_t, row_major> queries,
  raft::host_matrix_view<int64_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/// \ingroup mg_cpp_index_search
/**
 * @brief Searches a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::mg_search_params<cagra::search_params> search_params;
 * cuvs::neighbors::cagra::search(clique, index, search_params, queries, neighbors,
 * distances);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] search_params configure the index search
 * @param[in] queries a row-major matrix on host [n_rows, dim]
 * @param[out] neighbors a row-major matrix on host [n_rows, n_neighbors]
 * @param[out] distances a row-major matrix on host [n_rows, n_neighbors]
 *
 */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_padded_index<int8_t, uint32_t>, int8_t, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const int8_t, int64_t, row_major> queries,
  raft::host_matrix_view<int64_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/** @copydoc search */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_standard_index<int8_t, uint32_t>, int8_t, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const int8_t, int64_t, row_major> queries,
  raft::host_matrix_view<int64_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/// \ingroup mg_cpp_index_search
/**
 * @brief Searches a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::mg_search_params<cagra::search_params> search_params;
 * cuvs::neighbors::cagra::search(clique, index, search_params, queries, neighbors,
 * distances);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] search_params configure the index search
 * @param[in] queries a row-major matrix on host [n_rows, dim]
 * @param[out] neighbors a row-major matrix on host [n_rows, n_neighbors]
 * @param[out] distances a row-major matrix on host [n_rows, n_neighbors]
 *
 */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_padded_index<uint8_t, uint32_t>, uint8_t, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const uint8_t, int64_t, row_major> queries,
  raft::host_matrix_view<int64_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/** @copydoc search */
void search(const raft::resources& clique,
            const cuvs::neighbors::
              mg_index<cagra::device_standard_index<uint8_t, uint32_t>, uint8_t, uint32_t>& index,
            const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
            raft::host_matrix_view<const uint8_t, int64_t, row_major> queries,
            raft::host_matrix_view<int64_t, int64_t, row_major> neighbors,
            raft::host_matrix_view<float, int64_t, row_major> distances);

/// \ingroup mg_cpp_index_search
/**
 * @brief Searches a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::mg_search_params<cagra::search_params> search_params;
 * cuvs::neighbors::cagra::search(clique, index, search_params, queries, neighbors,
 * distances);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] search_params configure the index search
 * @param[in] queries a row-major matrix on host [n_rows, dim]
 * @param[out] neighbors a row-major matrix on host [n_rows, n_neighbors]
 * @param[out] distances a row-major matrix on host [n_rows, n_neighbors]
 *
 */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_padded_index<float, uint32_t>, float, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const float, int64_t, row_major> queries,
  raft::host_matrix_view<uint32_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/** @copydoc search */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_standard_index<float, uint32_t>, float, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const float, int64_t, row_major> queries,
  raft::host_matrix_view<uint32_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/// \ingroup mg_cpp_index_search
/**
 * @brief Searches a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::mg_search_params<cagra::search_params> search_params;
 * cuvs::neighbors::cagra::search(clique, index, search_params, queries, neighbors,
 * distances);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] search_params configure the index search
 * @param[in] queries a row-major matrix on host [n_rows, dim]
 * @param[out] neighbors a row-major matrix on host [n_rows, n_neighbors]
 * @param[out] distances a row-major matrix on host [n_rows, n_neighbors]
 *
 */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_padded_index<half, uint32_t>, half, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const half, int64_t, row_major> queries,
  raft::host_matrix_view<uint32_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/** @copydoc search */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_standard_index<half, uint32_t>, half, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const half, int64_t, row_major> queries,
  raft::host_matrix_view<uint32_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/// \ingroup mg_cpp_index_search
/**
 * @brief Searches a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::mg_search_params<cagra::search_params> search_params;
 * cuvs::neighbors::cagra::search(clique, index, search_params, queries, neighbors,
 * distances);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] search_params configure the index search
 * @param[in] queries a row-major matrix on host [n_rows, dim]
 * @param[out] neighbors a row-major matrix on host [n_rows, n_neighbors]
 * @param[out] distances a row-major matrix on host [n_rows, n_neighbors]
 *
 */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_padded_index<int8_t, uint32_t>, int8_t, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const int8_t, int64_t, row_major> queries,
  raft::host_matrix_view<uint32_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/** @copydoc search */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_standard_index<int8_t, uint32_t>, int8_t, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const int8_t, int64_t, row_major> queries,
  raft::host_matrix_view<uint32_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/// \ingroup mg_cpp_index_search
/**
 * @brief Searches a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::mg_search_params<cagra::search_params> search_params;
 * cuvs::neighbors::cagra::search(clique, index, search_params, queries, neighbors,
 * distances);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] search_params configure the index search
 * @param[in] queries a row-major matrix on host [n_rows, dim]
 * @param[out] neighbors a row-major matrix on host [n_rows, n_neighbors]
 * @param[out] distances a row-major matrix on host [n_rows, n_neighbors]
 *
 */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_padded_index<uint8_t, uint32_t>, uint8_t, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const uint8_t, int64_t, row_major> queries,
  raft::host_matrix_view<uint32_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/** @copydoc search */
void search(const raft::resources& clique,
            const cuvs::neighbors::
              mg_index<cagra::device_standard_index<uint8_t, uint32_t>, uint8_t, uint32_t>& index,
            const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
            raft::host_matrix_view<const uint8_t, int64_t, row_major> queries,
            raft::host_matrix_view<uint32_t, int64_t, row_major> neighbors,
            raft::host_matrix_view<float, int64_t, row_major> distances);

/// \defgroup mg_cpp_serialize ANN MG index serialization

/// \ingroup mg_cpp_serialize
/**
 * @brief Serializes a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * const std::string filename = "mg_index.cuvs";
 * cuvs::neighbors::cagra::serialize(clique, index, filename);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] filename path to the file to be serialized
 *
 */
void serialize(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_padded_index<float, uint32_t>, float, uint32_t>&
    index,
  const std::string& filename);

/** @copydoc serialize */
void serialize(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_standard_index<float, uint32_t>, float, uint32_t>&
    index,
  const std::string& filename);

/// \ingroup mg_cpp_serialize
/**
 * @brief Serializes a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * const std::string filename = "mg_index.cuvs";
 * cuvs::neighbors::cagra::serialize(clique, index, filename);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] filename path to the file to be serialized
 *
 */
void serialize(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_padded_index<half, uint32_t>, half, uint32_t>&
    index,
  const std::string& filename);

/** @copydoc serialize */
void serialize(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_standard_index<half, uint32_t>, half, uint32_t>&
    index,
  const std::string& filename);

/// \ingroup mg_cpp_serialize
/**
 * @brief Serializes a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * const std::string filename = "mg_index.cuvs";
 * cuvs::neighbors::cagra::serialize(clique, index, filename);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] filename path to the file to be serialized
 *
 */
void serialize(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_padded_index<int8_t, uint32_t>, int8_t, uint32_t>&
    index,
  const std::string& filename);

/** @copydoc serialize */
void serialize(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_standard_index<int8_t, uint32_t>, int8_t, uint32_t>&
    index,
  const std::string& filename);

/// \ingroup mg_cpp_serialize
/**
 * @brief Serializes a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * const std::string filename = "mg_index.cuvs";
 * cuvs::neighbors::cagra::serialize(clique, index, filename);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] filename path to the file to be serialized
 *
 */
void serialize(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_padded_index<uint8_t, uint32_t>, uint8_t, uint32_t>&
    index,
  const std::string& filename);

/** @copydoc serialize */
void serialize(const raft::resources& clique,
               const cuvs::neighbors::mg_index<cagra::device_standard_index<uint8_t, uint32_t>,
                                               uint8_t,
                                               uint32_t>& index,
               const std::string& filename);

/// \defgroup mg_cpp_deserialize ANN MG index deserialization

/// \ingroup mg_cpp_deserialize
/**
 * @brief Deserializes a CAGRA multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * const std::string filename = "mg_index.cuvs";
 * cuvs::neighbors::cagra::serialize(clique, index, filename);
 * cuvs::neighbors::mg_index<cagra::device_standard_index<float, uint32_t>, float, uint32_t>
 *   new_index(clique, REPLICATED);
 * cuvs::neighbors::cagra::deserialize(clique, filename, &new_index);
 *
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] filename path to the file to be deserialized
 *
 */
void deserialize(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_padded_index<float, uint32_t>, float, uint32_t>* index);

void deserialize(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_standard_index<float, uint32_t>, float, uint32_t>* index);

void deserialize(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_padded_index<half, uint32_t>, half, uint32_t>* index);

void deserialize(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_standard_index<half, uint32_t>, half, uint32_t>* index);

void deserialize(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_padded_index<int8_t, uint32_t>, int8_t, uint32_t>* index);

void deserialize(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_standard_index<int8_t, uint32_t>, int8_t, uint32_t>*
    index);

void deserialize(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_padded_index<uint8_t, uint32_t>, uint8_t, uint32_t>*
    index);

void deserialize(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_standard_index<uint8_t, uint32_t>, uint8_t, uint32_t>*
    index);

/// \defgroup mg_cpp_distribute ANN MG local index distribution

/// \ingroup mg_cpp_distribute
/**
 * @brief Replicates a locally built and serialized CAGRA index to all GPUs to form a distributed
 * multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::cagra::index_params index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * const std::string filename = "local_index.cuvs";
 * cuvs::neighbors::cagra::serialize(clique, filename, index);
 * cuvs::neighbors::mg_index<cagra::device_standard_index<float, uint32_t>, float, uint32_t>
 *   distributed_index(clique, REPLICATED);
 * cuvs::neighbors::cagra::distribute(clique, filename, &distributed_index);
 *
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] filename path to the file to be deserialized : a local index
 *
 */
void distribute(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_padded_index<float, uint32_t>, float, uint32_t>* index);

void distribute(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_standard_index<float, uint32_t>, float, uint32_t>* index);

void distribute(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_padded_index<half, uint32_t>, half, uint32_t>* index);

void distribute(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_standard_index<half, uint32_t>, half, uint32_t>* index);

void distribute(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_padded_index<int8_t, uint32_t>, int8_t, uint32_t>* index);

void distribute(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_standard_index<int8_t, uint32_t>, int8_t, uint32_t>*
    index);

void distribute(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_padded_index<uint8_t, uint32_t>, uint8_t, uint32_t>*
    index);

void distribute(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_standard_index<uint8_t, uint32_t>, uint8_t, uint32_t>*
    index);

/**
 * @brief Build an exact kNN graph using brute-force search.
 * @ingroup cagra_cpp_index_build
 *
 * Each row of the output contains the nearest neighbor indices for the corresponding dataset
 * point, ordered by distance and excluding the point itself. The graph is stored in host memory.
 * The full dataset is copied to device memory and must fit alongside the search workspace.
 *
 * @param[in] res RAFT resources.
 * @param[in] dataset Row-major host dataset of float values, with shape [n_rows, dim].
 * @param[out] knn_graph Host output with shape [n_rows, degree], where degree is in [1, n_rows -
 * 1].
 * @param[in] build_params Brute-force index and search parameters. Supported metrics are
 * L2Expanded, L2SqrtExpanded, InnerProduct and CosineExpanded.
 */
void build_knn_graph(raft::resources const& res,
                     raft::host_matrix_view<const float, int64_t, raft::row_major> dataset,
                     raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
                     graph_build_params::brute_force_params build_params);

/**
 * @brief Build an exact kNN graph using brute-force search.
 * @ingroup cagra_cpp_index_build
 *
 * Each row of the output contains the nearest neighbor indices for the corresponding dataset
 * point, ordered by distance and excluding the point itself. The graph is stored in host memory.
 * The dataset is processed in chunks, allowing graphs larger than available device memory to be
 * built.
 *
 * @param[in] res RAFT resources.
 * @param[in] dataset Row-major device dataset of float values, with shape [n_rows, dim].
 * @param[out] knn_graph Host output with shape [n_rows, degree], where degree is in [1, n_rows -
 * 1].
 * @param[in] build_params Brute-force index and search parameters. Supported metrics are
 * L2Expanded, L2SqrtExpanded, InnerProduct and CosineExpanded.
 */
void build_knn_graph(raft::resources const& res,
                     raft::device_matrix_view<const float, int64_t, raft::row_major> dataset,
                     raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
                     graph_build_params::brute_force_params build_params);

/**
 * @brief Build an exact kNN graph using brute-force search.
 * @ingroup cagra_cpp_index_build
 *
 * Each row of the output contains the nearest neighbor indices for the corresponding dataset
 * point, ordered by distance and excluding the point itself. The graph is stored in host memory.
 * The full dataset is copied to device memory and must fit alongside the search workspace.
 *
 * @param[in] res RAFT resources.
 * @param[in] dataset Row-major host dataset of half values, with shape [n_rows, dim].
 * @param[out] knn_graph Host output with shape [n_rows, degree], where degree is in [1, n_rows -
 * 1].
 * @param[in] build_params Brute-force index and search parameters. Supported metrics are
 * L2Expanded, L2SqrtExpanded, InnerProduct and CosineExpanded.
 */
void build_knn_graph(raft::resources const& res,
                     raft::host_matrix_view<const half, int64_t, raft::row_major> dataset,
                     raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
                     graph_build_params::brute_force_params build_params);

/**
 * @brief Build an exact kNN graph using brute-force search.
 * @ingroup cagra_cpp_index_build
 *
 * Each row of the output contains the nearest neighbor indices for the corresponding dataset
 * point, ordered by distance and excluding the point itself. The graph is stored in host memory.
 * The dataset is processed in chunks, allowing graphs larger than available device memory to be
 * built.
 *
 * @param[in] res RAFT resources.
 * @param[in] dataset Row-major device dataset of half values, with shape [n_rows, dim].
 * @param[out] knn_graph Host output with shape [n_rows, degree], where degree is in [1, n_rows -
 * 1].
 * @param[in] build_params Brute-force index and search parameters. Supported metrics are
 * L2Expanded, L2SqrtExpanded, InnerProduct and CosineExpanded.
 */
void build_knn_graph(raft::resources const& res,
                     raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
                     raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
                     graph_build_params::brute_force_params build_params);

/**
 * @brief Build a kNN graph using IVF-PQ.
 *
 * The kNN graph is the first building block for CAGRA index.
 *
 * The output is a dense matrix that stores the neighbor indices for each point in the dataset.
 * Each point has the same number of neighbors.
 *
 * See [cagra::build](#cagra::build) for an alternative method.
 *
 * The following distance metrics are supported:
 * - L2Expanded
 * - InnerProduct
 *
 * Usage example:
 * @code{.cpp}
 *   using namespace cuvs::neighbors;
 *   // raft::host_matrix_view<const float, int64_t, raft::row_major> dataset;
 *   auto metric       = cuvs::distance::DistanceType::L2Expanded;
 *   auto build_params = cagra::graph_build_params::ivf_pq_params(dataset.extents(), metric);
 *   auto knn_graph = raft::make_host_matrix<uint32_t, int64_t>(dataset.extent(0), 128);
 *   // create knn graph
 *   cagra::build_knn_graph(res, dataset, knn_graph.view(), build_params);
 *   auto optimized_graph = raft::make_host_matrix<uint32_t, int64_t>(dataset.extent(0), 64);
 *   cagra::helpers::optimize(res, knn_graph.view(), optimized_graph.view());
 *   // Construct an index from dataset and optimized knn_graph
 *   auto dataset_view = make_host_standard_dataset_view(dataset);
 *   auto index = cagra::host_standard_index<float, uint32_t>(
 *     res, metric, dataset_view, raft::make_const_mdspan(optimized_graph.view()));
 * @endcode
 *
 * @param[in] res raft resources
 * @param[in] dataset a matrix view (host or device) to a row-major matrix [n_rows, dim]
 * @param[out] knn_graph a host matrix view to store the output knn graph [n_rows, graph_degree]
 * @param[in] build_params ivf-pq parameters for graph build
 */
void build_knn_graph(raft::resources const& res,
                     raft::host_matrix_view<const float, int64_t, raft::row_major> dataset,
                     raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
                     cuvs::neighbors::cagra::graph_build_params::ivf_pq_params build_params);

/**
 * @brief Build a kNN graph using IVF-PQ.
 *
 * The kNN graph is the first building block for CAGRA index.
 *
 * The output is a dense matrix that stores the neighbor indices for each point in the dataset.
 * Each point has the same number of neighbors.
 *
 * See [cagra::build](#cagra::build) for an alternative method.
 *
 * The following distance metrics are supported:
 * - L2Expanded
 * - InnerProduct
 *
 * Usage example:
 * @code{.cpp}
 *   using namespace cuvs::neighbors;
 *   // raft::host_matrix_view<const half, int64_t, raft::row_major> dataset;
 *   auto metric       = cuvs::distance::DistanceType::L2Expanded;
 *   auto build_params = cagra::graph_build_params::ivf_pq_params(dataset.extents(), metric);
 *   auto knn_graph = raft::make_host_matrix<uint32_t, int64_t>(dataset.extent(0), 128);
 *   // create knn graph
 *   cagra::build_knn_graph(res, dataset, knn_graph.view(), build_params);
 *   auto optimized_graph = raft::make_host_matrix<uint32_t, int64_t>(dataset.extent(0), 64);
 *   cagra::helpers::optimize(res, knn_graph.view(), optimized_graph.view());
 *   // Construct an index from dataset and optimized knn_graph
 *   auto dataset_view = make_host_standard_dataset_view(dataset);
 *   auto index = cagra::host_standard_index<half, uint32_t>(
 *     res, metric, dataset_view, raft::make_const_mdspan(optimized_graph.view()));
 * @endcode
 *
 * @param[in] res raft resources
 * @param[in] dataset a matrix view (host or device) to a row-major matrix [n_rows, dim]
 * @param[out] knn_graph a host matrix view to store the output knn graph [n_rows, graph_degree]
 * @param[in] build_params ivf-pq parameters for graph build
 */
void build_knn_graph(raft::resources const& res,
                     raft::host_matrix_view<const half, int64_t, raft::row_major> dataset,
                     raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
                     cuvs::neighbors::cagra::graph_build_params::ivf_pq_params build_params);

/**
 * @brief Build a kNN graph using IVF-PQ.
 *
 * The kNN graph is the first building block for CAGRA index.
 *
 * The output is a dense matrix that stores the neighbor indices for each point in the dataset.
 * Each point has the same number of neighbors.
 *
 * See [cagra::build](#cagra::build) for an alternative method.
 *
 * The following distance metrics are supported:
 * - L2Expanded
 * - InnerProduct
 *
 * Usage example:
 * @code{.cpp}
 *   using namespace cuvs::neighbors;
 *   // raft::host_matrix_view<const int8_t, int64_t, raft::row_major> dataset;
 *   auto metric       = cuvs::distance::DistanceType::L2Expanded;
 *   auto build_params = cagra::graph_build_params::ivf_pq_params(dataset.extents(), metric);
 *   auto knn_graph = raft::make_host_matrix<uint32_t, int64_t>(dataset.extent(0), 128);
 *   // create knn graph
 *   cagra::build_knn_graph(res, dataset, knn_graph.view(), build_params);
 *   auto optimized_graph = raft::make_host_matrix<uint32_t, int64_t>(dataset.extent(0), 64);
 *   cagra::helpers::optimize(res, knn_graph.view(), optimized_graph.view());
 *   // Construct an index from dataset and optimized knn_graph
 *   auto dataset_view = make_host_standard_dataset_view(dataset);
 *   auto index = cagra::host_standard_index<int8_t, uint32_t>(
 *     res, metric, dataset_view, raft::make_const_mdspan(optimized_graph.view()));
 * @endcode
 *
 * @param[in] res raft resources
 * @param[in] dataset a matrix view (host or device) to a row-major matrix [n_rows, dim]
 * @param[out] knn_graph a host matrix view to store the output knn graph [n_rows, graph_degree]
 * @param[in] build_params ivf-pq parameters for graph build
 */
void build_knn_graph(raft::resources const& res,
                     raft::host_matrix_view<const int8_t, int64_t, raft::row_major> dataset,
                     raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
                     cuvs::neighbors::cagra::graph_build_params::ivf_pq_params build_params);

/**
 * @brief Build a kNN graph using IVF-PQ.
 *
 * The kNN graph is the first building block for CAGRA index.
 *
 * The output is a dense matrix that stores the neighbor indices for each point in the dataset.
 * Each point has the same number of neighbors.
 *
 * See [cagra::build](#cagra::build) for an alternative method.
 *
 * The following distance metrics are supported:
 * - L2Expanded
 * - InnerProduct
 *
 * Usage example:
 * @code{.cpp}
 *   using namespace cuvs::neighbors;
 *   // raft::host_matrix_view<const uint8_t, int64_t, raft::row_major> dataset;
 *   auto metric       = cuvs::distance::DistanceType::L2Expanded;
 *   auto build_params = cagra::graph_build_params::ivf_pq_params(dataset.extents(), metric);
 *   auto knn_graph = raft::make_host_matrix<uint32_t, int64_t>(dataset.extent(0), 128);
 *   // create knn graph
 *   cagra::build_knn_graph(res, dataset, knn_graph.view(), build_params);
 *   auto optimized_graph = raft::make_host_matrix<uint32_t, int64_t>(dataset.extent(0), 64);
 *   cagra::helpers::optimize(res, knn_graph.view(), optimized_graph.view());
 *   // Construct an index from dataset and optimized knn_graph
 *   auto dataset_view = make_host_standard_dataset_view(dataset);
 *   auto index = cagra::host_standard_index<uint8_t, uint32_t>(
 *     res, metric, dataset_view, raft::make_const_mdspan(optimized_graph.view()));
 * @endcode
 *
 * @param[in] res raft resources
 * @param[in] dataset a matrix view (host or device) to a row-major matrix [n_rows, dim]
 * @param[out] knn_graph a host matrix view to store the output knn graph [n_rows, graph_degree]
 * @param[in] build_params ivf-pq parameters for graph build
 */
void build_knn_graph(raft::resources const& res,
                     raft::host_matrix_view<const uint8_t, int64_t, raft::row_major> dataset,
                     raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
                     cuvs::neighbors::cagra::graph_build_params::ivf_pq_params build_params);

namespace detail {

/**
 * @brief Internal helper to transfer ACE disk FDs between CAGRA indexes.
 *
 * @internal
 */
struct fd_transfer {
  template <typename T,
            typename IdxT,
            cuvs::neighbors::ann_dataset_view SrcDatasetViewT,
            cuvs::neighbors::ann_dataset_view DstDatasetViewT>
  static inline void steal_disk_fds_to(raft::resources const& res,
                                       index<T, IdxT, SrcDatasetViewT>& src,
                                       index<T, IdxT, DstDatasetViewT>& dst)
  {
    if (src.dataset_fd().has_value()) {
      dst.update_dataset(res, std::move(*src.steal_dataset_fd_()));
    }
    if (src.graph_fd().has_value()) { dst.update_graph(res, std::move(*src.steal_graph_fd_())); }
    if (src.mapping_fd().has_value()) {
      dst.update_mapping(res, std::move(*src.steal_mapping_fd_()));
    }
  }
};

}  // namespace detail

/**
 * @brief Convert a standard-device index into a padded-device index and attach padded dataset.
 *
 * CAGRA search requires padded device layout. This helper copies graph/source-indices from
 * `standard_idx` into a new `device_padded_index` and attaches `padded_dataset`.
 *
 * @param[in] res             RAFT resources
 * @param[in] standard_idx    index returned by `build` with a standard device dataset view
 * @param[in] padded_dataset  device padded dataset view (caller owns underlying memory)
 * @return device padded index with graph and dataset ready for search
 */
template <typename T, typename IdxT>
auto convert_standard_to_padded_index(
  raft::resources const& res,
  index<T, IdxT, cuvs::neighbors::device_standard_dataset_view<T, int64_t>> const& standard_idx,
  cuvs::neighbors::device_padded_dataset_view<T, int64_t> padded_dataset)
  -> device_padded_index<T, IdxT>
{
  RAFT_EXPECTS(padded_dataset.n_rows() == standard_idx.size(),
               "Padded dataset row count must match the index size");

  using GraphIndexType =
    typename index<T, IdxT, cuvs::neighbors::device_standard_dataset_view<T, int64_t>>::
      graph_index_type;
  auto graph_host = raft::make_host_matrix<GraphIndexType, int64_t>(standard_idx.graph().extent(0),
                                                                    standard_idx.graph().extent(1));
  if (standard_idx.graph().size() > 0) {
    raft::copy(graph_host.data_handle(),
               standard_idx.graph().data_handle(),
               standard_idx.graph().size(),
               raft::resource::get_cuda_stream(res));
    raft::resource::sync_stream(res);
  }
  device_padded_index<T, IdxT> out(
    res, standard_idx.metric(), padded_dataset, raft::make_const_mdspan(graph_host.view()));
  if (standard_idx.source_indices().has_value()) {
    out.update_source_indices(res, standard_idx.source_indices().value());
  }
  return out;
}

auto update_dataset(
  raft::resources const& res,
  index<float, uint32_t, host_standard_dataset_view<float, int64_t>>&& cagra_index,
  device_padded_dataset_view<float, int64_t> dataset)
  -> index<float, uint32_t, device_padded_dataset_view<float, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<half, uint32_t, host_standard_dataset_view<half, int64_t>>&& cagra_index,
                    device_padded_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_padded_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<int8_t, uint32_t, host_standard_dataset_view<int8_t, int64_t>>&& cagra_index,
  device_padded_dataset_view<int8_t, int64_t> dataset)
  -> index<int8_t, uint32_t, device_padded_dataset_view<int8_t, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<uint8_t, uint32_t, host_standard_dataset_view<uint8_t, int64_t>>&& cagra_index,
  device_padded_dataset_view<uint8_t, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_padded_dataset_view<uint8_t, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<float, uint32_t, host_standard_dataset_view<float, int64_t>>&& cagra_index,
  device_standard_dataset_view<float, int64_t> dataset)
  -> index<float, uint32_t, device_standard_dataset_view<float, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<half, uint32_t, host_standard_dataset_view<half, int64_t>>&& cagra_index,
                    device_standard_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_standard_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<int8_t, uint32_t, host_standard_dataset_view<int8_t, int64_t>>&& cagra_index,
  device_standard_dataset_view<int8_t, int64_t> dataset)
  -> index<int8_t, uint32_t, device_standard_dataset_view<int8_t, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<uint8_t, uint32_t, host_standard_dataset_view<uint8_t, int64_t>>&& cagra_index,
  device_standard_dataset_view<uint8_t, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_standard_dataset_view<uint8_t, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<float, uint32_t, host_padded_dataset_view<float, int64_t>>&& cagra_index,
                    device_padded_dataset_view<float, int64_t> dataset)
  -> index<float, uint32_t, device_padded_dataset_view<float, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<half, uint32_t, host_padded_dataset_view<half, int64_t>>&& cagra_index,
                    device_padded_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_padded_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<int8_t, uint32_t, host_padded_dataset_view<int8_t, int64_t>>&& cagra_index,
  device_padded_dataset_view<int8_t, int64_t> dataset)
  -> index<int8_t, uint32_t, device_padded_dataset_view<int8_t, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<uint8_t, uint32_t, host_padded_dataset_view<uint8_t, int64_t>>&& cagra_index,
  device_padded_dataset_view<uint8_t, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_padded_dataset_view<uint8_t, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<float, uint32_t, device_standard_dataset_view<float, int64_t>>&& cagra_index,
  device_padded_dataset_view<float, int64_t> dataset)
  -> index<float, uint32_t, device_padded_dataset_view<float, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<half, uint32_t, device_standard_dataset_view<half, int64_t>>&& cagra_index,
  device_padded_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_padded_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<int8_t, uint32_t, device_standard_dataset_view<int8_t, int64_t>>&& cagra_index,
  device_padded_dataset_view<int8_t, int64_t> dataset)
  -> index<int8_t, uint32_t, device_padded_dataset_view<int8_t, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<uint8_t, uint32_t, device_standard_dataset_view<uint8_t, int64_t>>&& cagra_index,
  device_padded_dataset_view<uint8_t, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_padded_dataset_view<uint8_t, int64_t>>;

auto update_dataset(
  raft::resources const& res,
  index<float, uint32_t, device_standard_dataset_view<float, int64_t>>&& cagra_index,
  device_standard_dataset_view<float, int64_t> dataset)
  -> index<float, uint32_t, device_standard_dataset_view<float, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<half, uint32_t, device_standard_dataset_view<half, int64_t>>&& cagra_index,
  device_standard_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_standard_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<int8_t, uint32_t, device_standard_dataset_view<int8_t, int64_t>>&& cagra_index,
  device_standard_dataset_view<int8_t, int64_t> dataset)
  -> index<int8_t, uint32_t, device_standard_dataset_view<int8_t, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<uint8_t, uint32_t, device_standard_dataset_view<uint8_t, int64_t>>&& cagra_index,
  device_standard_dataset_view<uint8_t, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_standard_dataset_view<uint8_t, int64_t>>;

auto update_dataset(
  raft::resources const& res,
  index<float, uint32_t, device_padded_dataset_view<float, int64_t>>&& cagra_index,
  device_padded_dataset_view<float, int64_t> dataset)
  -> index<float, uint32_t, device_padded_dataset_view<float, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<half, uint32_t, device_padded_dataset_view<half, int64_t>>&& cagra_index,
                    device_padded_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_padded_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<int8_t, uint32_t, device_padded_dataset_view<int8_t, int64_t>>&& cagra_index,
  device_padded_dataset_view<int8_t, int64_t> dataset)
  -> index<int8_t, uint32_t, device_padded_dataset_view<int8_t, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<uint8_t, uint32_t, device_padded_dataset_view<uint8_t, int64_t>>&& cagra_index,
  device_padded_dataset_view<uint8_t, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_padded_dataset_view<uint8_t, int64_t>>;

auto update_dataset(
  raft::resources const& res,
  index<float, uint32_t, host_standard_dataset_view<float, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<float, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<half, uint32_t, host_standard_dataset_view<half, int64_t>>&& cagra_index,
                    device_vpq_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<int8_t, uint32_t, host_standard_dataset_view<int8_t, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<int8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<uint8_t, uint32_t, host_standard_dataset_view<uint8_t, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>;

auto update_dataset(raft::resources const& res,
                    index<float, uint32_t, host_padded_dataset_view<float, int64_t>>&& cagra_index,
                    device_vpq_dataset_view<half, int64_t> dataset)
  -> index<float, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<half, uint32_t, host_padded_dataset_view<half, int64_t>>&& cagra_index,
                    device_vpq_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<int8_t, uint32_t, host_padded_dataset_view<int8_t, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<int8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<uint8_t, uint32_t, host_padded_dataset_view<uint8_t, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>;

auto update_dataset(
  raft::resources const& res,
  index<float, uint32_t, device_standard_dataset_view<float, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<float, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<half, uint32_t, device_standard_dataset_view<half, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<int8_t, uint32_t, device_standard_dataset_view<int8_t, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<int8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<uint8_t, uint32_t, device_standard_dataset_view<uint8_t, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>;

auto update_dataset(
  raft::resources const& res,
  index<float, uint32_t, device_padded_dataset_view<float, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<float, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<half, uint32_t, device_padded_dataset_view<half, int64_t>>&& cagra_index,
                    device_vpq_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<int8_t, uint32_t, device_padded_dataset_view<int8_t, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<int8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<uint8_t, uint32_t, device_padded_dataset_view<uint8_t, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>;

auto update_dataset(raft::resources const& res,
                    index<float, uint32_t, device_vpq_dataset_view<half, int64_t>>&& cagra_index,
                    device_padded_dataset_view<float, int64_t> dataset)
  -> index<float, uint32_t, device_padded_dataset_view<float, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<half, uint32_t, device_vpq_dataset_view<half, int64_t>>&& cagra_index,
                    device_padded_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_padded_dataset_view<half, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<int8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>&& cagra_index,
                    device_padded_dataset_view<int8_t, int64_t> dataset)
  -> index<int8_t, uint32_t, device_padded_dataset_view<int8_t, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<uint8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>&& cagra_index,
                    device_padded_dataset_view<uint8_t, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_padded_dataset_view<uint8_t, int64_t>>;

auto update_dataset(raft::resources const& res,
                    index<float, uint32_t, device_vpq_dataset_view<half, int64_t>>&& cagra_index,
                    device_vpq_dataset_view<half, int64_t> dataset)
  -> index<float, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<half, uint32_t, device_vpq_dataset_view<half, int64_t>>&& cagra_index,
                    device_vpq_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<int8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>&& cagra_index,
                    device_vpq_dataset_view<half, int64_t> dataset)
  -> index<int8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<uint8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>&& cagra_index,
                    device_vpq_dataset_view<half, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>;

auto update_dataset(raft::resources const& res,
                    index<float, uint32_t, device_bbq_dataset_view<float, int64_t>>&& cagra_index,
                    device_padded_dataset_view<float, int64_t> dataset)
  -> index<float, uint32_t, device_padded_dataset_view<float, int64_t>>;

auto update_dataset(raft::resources const& res,
                    index<half, uint32_t, device_bbq_dataset_view<half, int64_t>>&& cagra_index,
                    device_padded_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_padded_dataset_view<half, int64_t>>;

auto update_dataset(raft::resources const& res,
                    index<int8_t, uint32_t, device_bbq_dataset_view<int8_t, int64_t>>&& cagra_index,
                    device_padded_dataset_view<int8_t, int64_t> dataset)
  -> index<int8_t, uint32_t, device_padded_dataset_view<int8_t, int64_t>>;

auto update_dataset(
  raft::resources const& res,
  index<uint8_t, uint32_t, device_bbq_dataset_view<uint8_t, int64_t>>&& cagra_index,
  device_padded_dataset_view<uint8_t, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_padded_dataset_view<uint8_t, int64_t>>;

auto update_dataset(raft::resources const& res,
                    index<float, uint32_t, device_bbq_dataset_view<float, int64_t>>&& cagra_index,
                    device_vpq_dataset_view<half, int64_t> dataset)
  -> index<float, uint32_t, device_vpq_dataset_view<half, int64_t>>;

auto update_dataset(raft::resources const& res,
                    index<half, uint32_t, device_bbq_dataset_view<half, int64_t>>&& cagra_index,
                    device_vpq_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_vpq_dataset_view<half, int64_t>>;

auto update_dataset(raft::resources const& res,
                    index<int8_t, uint32_t, device_bbq_dataset_view<int8_t, int64_t>>&& cagra_index,
                    device_vpq_dataset_view<half, int64_t> dataset)
  -> index<int8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>;

auto update_dataset(
  raft::resources const& res,
  index<uint8_t, uint32_t, device_bbq_dataset_view<uint8_t, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>;

}  // namespace cagra
}  // namespace neighbors
}  // namespace CUVS_EXPORT cuvs
namespace CUVS_EXPORT cuvs {
namespace neighbors {
namespace cagra {
namespace helpers {

/** Calculates the workspace for graph optimization
 *
 * @param[in] n_rows number of rows in the dataset (or number of points in the graph)
 * @param[in] graph_degree degree of the output graph
 * @param[in] intermediate_graph_degree degree of the input graph for the optimization process
 * @param[in] index_size
 * @param[in] mst_optimize whether to use MST optimization
 * @return tuple of [host_size, device_size, host_fixed_size, device_fixed_size] memory sizes in
 * bytes
 */
std::tuple<size_t, size_t, size_t, size_t> optimize_workspace_size(size_t n_rows,
                                                                   size_t graph_degree,
                                                                   size_t intermediate_degree,
                                                                   size_t index_size,
                                                                   bool mst_optimize = false);

/**
 * Calculate memory usage of CAGRA build.
 *
 * @param[in] res raft resource
 * @param[in] dataset shape of the dataset
 * @param[in] dtype element type of the dataset
 *            (e.g. `CUDA_R_32F`, `CUDA_R_16F`, `CUDA_R_8I`, `CUDA_R_8U`)
 * @param[in] cparams CAGRA index building parameters
 *
 * @return pair of [host_size, device_size] memory sizes in bytes
 */
std::pair<size_t, size_t> cagra_build_mem_usage(raft::resources const& res,
                                                raft::matrix_extent<int64_t> dataset,
                                                cudaDataType_t dtype,
                                                cuvs::neighbors::cagra::index_params cparams);

/**
 * @brief Optimize a KNN graph into a CAGRA graph.
 *
 * This function optimizes a host-side k-NN graph to create a CAGRA graph.
 * The input/output graphs must be on host memory.
 *
 * Usage example:
 * @code{.cpp}
 *   raft::resources res;
 *   auto h_knn = raft::make_host_matrix<uint32_t, int64_t>(N, K_in);
 *   // Fill h_knn with KNN graph
 *   auto h_out = raft::make_host_matrix<uint32_t, int64_t>(N, K_out);
 *   cuvs::neighbors::cagra::helpers::optimize(res, h_knn.view(), h_out.view());
 * @endcode
 *
 * @param[in] handle RAFT resources
 * @param[in] knn_graph Input KNN graph on host [n_rows, k_in]
 * @param[out] new_graph Output CAGRA graph on host [n_rows, k_out]
 * @param[in] guarantee_connectivity Run the MST pass so the pruned graph is guaranteed
 *            to be connected
 */
void optimize(raft::resources const& handle,
              raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
              raft::host_matrix_view<uint32_t, int64_t, raft::row_major> new_graph,
              bool guarantee_connectivity = false);

/**
 * @brief Optimize a KNN graph into a CAGRA graph.
 *
 * This function optimizes a device-side k-NN graph to create a CAGRA graph.
 * The input/output graphs must be on device memory.
 *
 * Usage example:
 * @code{.cpp}
 *   raft::resources res;
 *   auto d_knn = raft::make_device_matrix<uint32_t, int64_t>(res, N, K_in);
 *   // Fill d_knn with the KNN graph
 *   auto d_out = raft::make_device_matrix<uint32_t, int64_t>(res, N, K_out);
 *   cuvs::neighbors::cagra::helpers::optimize(res, d_knn.view(), d_out.view());
 * @endcode
 *
 * @param[in] handle RAFT resources
 * @param[in] knn_graph Input KNN graph on device [n_rows, k_in]
 * @param[out] new_graph Output CAGRA graph on device [n_rows, k_out]
 * @param[in] guarantee_connectivity Run the MST pass so the pruned graph is guaranteed
 *            to be connected
 */
void optimize(raft::resources const& handle,
              raft::device_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
              raft::device_matrix_view<uint32_t, int64_t, raft::row_major> new_graph,
              bool guarantee_connectivity = false);

}  // namespace helpers
}  // namespace cagra
}  // namespace neighbors
}  // namespace CUVS_EXPORT cuvs
