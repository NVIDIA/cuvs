/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../core/nvtx.hpp"
#include "../../core/omp_wrapper.hpp"
#include "hnsw_half_distance.hpp"
#include "hnsw_layered_format.hpp"

#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/hnsw.hpp>
#include <cuvs/util/file_io.hpp>
#include <cuvs/util/host_memory.hpp>

#include <kvikio/file_handle.hpp>

#include <raft/core/copy.cuh>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/numpy_serializer.hpp>
#include <raft/core/pinned_mdarray.hpp>
#include <raft/util/cudart_utils.hpp>

#include <hnswlib/hnswalg.h>
#include <hnswlib/hnswlib.h>

#include <library_types.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define CUVS_HNSW_NOINLINE __attribute__((noinline))
#else
#define CUVS_HNSW_NOINLINE
#endif

namespace cuvs::neighbors::hnsw::detail {

inline int hnsw_omp_threads_for_rows(int64_t n_rows, int requested_threads = 0)
{
  if (requested_threads > 0) { return requested_threads; }
  const int max_t = std::max(1, cuvs::core::omp::get_max_threads());
  if (n_rows < 1024) { return 1; }
  if (n_rows < 2048) { return std::min(4, max_t); }
  if (n_rows < 8192) { return std::min(8, max_t); }
  if (n_rows < 16384) { return std::min(16, max_t); }
  return max_t;
}

inline int hnsw_omp_threads_for_work(int64_t n_items, int requested_threads = 0)
{
  if (requested_threads > 0) { return requested_threads; }
  const int max_t = std::max(1, cuvs::core::omp::get_max_threads());
  if (n_items < 16) { return 1; }
  if (n_items <= 512) { return std::min(4, max_t); }
  if (n_items <= 2048) { return std::min(8, max_t); }
  if (n_items <= 8192) { return std::min(16, max_t); }
  return max_t;
}

// Writes to a sibling temp path and publishes with link(2) only after the write succeeds.
class exclusive_hnsw_temp_file {
 public:
  explicit exclusive_hnsw_temp_file(std::filesystem::path output_path)
    : output_path_{std::move(output_path)}
  {
    std::string temporary_path = output_path_.string() + ".tmp.XXXXXX";
    int fd                     = ::mkstemp(temporary_path.data());
    RAFT_EXPECTS(fd != -1,
                 "Cannot create temporary file for %s (errno: %d, %s)",
                 output_path_.c_str(),
                 errno,
                 strerror(errno));
    temporary_path_ = std::move(temporary_path);

    if (::close(fd) != 0) {
      const int error = errno;
      cleanup();
      RAFT_FAIL("Cannot close temporary file for %s (errno: %d, %s)",
                output_path_.c_str(),
                error,
                strerror(error));
    }
  }

  exclusive_hnsw_temp_file(const exclusive_hnsw_temp_file&)            = delete;
  exclusive_hnsw_temp_file& operator=(const exclusive_hnsw_temp_file&) = delete;

  ~exclusive_hnsw_temp_file() { cleanup(); }

  [[nodiscard]] const std::filesystem::path& output_path() const { return output_path_; }
  [[nodiscard]] const std::string& temporary_path() const { return temporary_path_; }

  void publish()
  {
    if (::link(temporary_path_.c_str(), output_path_.c_str()) != 0) {
      const int error = errno;
      RAFT_FAIL("Cannot publish HNSW index %s (errno: %d, %s)",
                output_path_.c_str(),
                error,
                strerror(error));
    }
  }

 private:
  void cleanup() noexcept
  {
    if (!temporary_path_.empty()) { (void)::unlink(temporary_path_.c_str()); }
  }

  std::filesystem::path output_path_;
  std::string temporary_path_;
};

class exclusive_hnsw_output_file {
 public:
  explicit exclusive_hnsw_output_file(std::filesystem::path output_path)
    : temp_{std::move(output_path)}
  {
    stream_ = std::make_unique<cuvs::util::kvikio_ofstream>(temp_.temporary_path());
  }

  exclusive_hnsw_output_file(const exclusive_hnsw_output_file&)            = delete;
  exclusive_hnsw_output_file& operator=(const exclusive_hnsw_output_file&) = delete;

  ~exclusive_hnsw_output_file() { stream_.reset(); }

  std::ostream& stream() { return *stream_; }

  void publish()
  {
    stream_->close();
    RAFT_EXPECTS(*stream_, "Error writing output %s", temp_.output_path().c_str());
    stream_.reset();
    temp_.publish();
  }

 private:
  exclusive_hnsw_temp_file temp_;
  std::unique_ptr<cuvs::util::kvikio_ofstream> stream_;
};

template <typename T, typename CagraIndexT>
inline constexpr bool is_cagra_hnsw_export_index_v =
  std::is_same_v<CagraIndexT, cuvs::neighbors::cagra::device_padded_index<T, uint32_t>> ||
  std::is_same_v<CagraIndexT, cuvs::neighbors::cagra::device_standard_index<T, uint32_t>> ||
  std::is_same_v<CagraIndexT, cuvs::neighbors::cagra::host_padded_index<T, uint32_t>> ||
  std::is_same_v<CagraIndexT, cuvs::neighbors::cagra::host_standard_index<T, uint32_t>>;

template <typename T, typename CagraIndexT>
inline constexpr bool is_host_cagra_hnsw_export_index_v =
  std::is_same_v<CagraIndexT, cuvs::neighbors::cagra::host_padded_index<T, uint32_t>> ||
  std::is_same_v<CagraIndexT, cuvs::neighbors::cagra::host_standard_index<T, uint32_t>>;

template <typename T, typename CagraIndexT>
inline constexpr bool is_device_cagra_hnsw_export_index_v =
  std::is_same_v<CagraIndexT, cuvs::neighbors::cagra::device_padded_index<T, uint32_t>> ||
  std::is_same_v<CagraIndexT, cuvs::neighbors::cagra::device_standard_index<T, uint32_t>>;

// This is needed as hnswlib hardcodes the distance type to float
// or int32_t in certain places. However, we can solve uint8 or int8
// natively with the patch cuVS applies. We could potentially remove
// all the hardcodes and propagate templates throughout hnswlib, but
// as of now it's not needed.

template <typename T>
struct cagra_export_view {
  bool is_host_index                  = false;
  int64_t size                        = 0;
  int64_t dim                         = 0;
  uint32_t graph_degree               = 0;
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded;
  const uint32_t* graph_data          = nullptr;
  int64_t graph_rows                  = 0;
  int64_t graph_cols                  = 0;
  const T* device_dataset_data        = nullptr;
  int64_t device_dataset_rows         = 0;
  int64_t device_dataset_dim          = 0;
  int64_t device_dataset_stride       = 0;
  const std::optional<cuvs::util::file_descriptor>* graph_fd   = nullptr;
  const std::optional<cuvs::util::file_descriptor>* dataset_fd = nullptr;
  const std::optional<cuvs::util::file_descriptor>* mapping_fd = nullptr;
};

template <typename T, typename CagraIndexT>
cagra_export_view<T> make_cagra_export_view(const CagraIndexT& cagra_index)
{
  cagra_export_view<T> v;
  v.is_host_index = is_host_cagra_hnsw_export_index_v<T, CagraIndexT>;
  v.size          = static_cast<int64_t>(cagra_index.size());
  v.dim           = static_cast<int64_t>(cagra_index.dim());
  v.graph_degree  = static_cast<uint32_t>(cagra_index.graph_degree());
  v.metric        = cagra_index.metric();
  auto g          = cagra_index.graph();
  v.graph_data    = g.data_handle();
  v.graph_rows    = g.extent(0);
  v.graph_cols    = g.extent(1);
  if constexpr (!is_host_cagra_hnsw_export_index_v<T, CagraIndexT>) {
    auto dv                 = cagra_index.dataset();
    auto dcv                = dv.data_const_view();
    v.device_dataset_data   = dcv.data_handle();
    v.device_dataset_rows   = dv.n_rows();
    v.device_dataset_dim    = dv.dim();
    v.device_dataset_stride = dcv.stride(0);
  }
  v.graph_fd   = &cagra_index.graph_fd();
  v.dataset_fd = &cagra_index.dataset_fd();
  v.mapping_fd = &cagra_index.mapping_fd();
  return v;
}

template <typename T, typename IdxT>
struct batch_reader_ref {
  using fn_t = void (*)(void*,
                        int64_t,
                        int64_t,
                        raft::host_matrix_view<IdxT, int64_t, raft::row_major>,
                        raft::host_matrix_view<T, int64_t, raft::row_major>,
                        raft::host_vector_view<uint32_t, int64_t>);
  void* ctx  = nullptr;
  fn_t fn    = nullptr;

  template <typename F>
  static batch_reader_ref from(F& f)
  {
    return batch_reader_ref{&f,
                            [](void* p,
                               int64_t start_row,
                               int64_t rows_to_read,
                               raft::host_matrix_view<IdxT, int64_t, raft::row_major> graph_buf,
                               raft::host_matrix_view<T, int64_t, raft::row_major> dataset_buf,
                               raft::host_vector_view<uint32_t, int64_t> label_buf) {
                              (*static_cast<F*>(p))(
                                start_row, rows_to_read, graph_buf, dataset_buf, label_buf);
                            }};
  }

  void operator()(int64_t start_row,
                  int64_t rows_to_read,
                  raft::host_matrix_view<IdxT, int64_t, raft::row_major> graph_buf,
                  raft::host_matrix_view<T, int64_t, raft::row_major> dataset_buf,
                  raft::host_vector_view<uint32_t, int64_t> label_buf) const
  {
    fn(ctx, start_row, rows_to_read, graph_buf, dataset_buf, label_buf);
  }
};

template <typename IdxT>
struct upper_layer_callback_ref {
  using fn_t = void (*)(void*, size_t, size_t, const raft::host_matrix<IdxT, int64_t>&);
  void* ctx  = nullptr;
  fn_t fn    = nullptr;

  template <typename F>
  static upper_layer_callback_ref from(F& f)
  {
    return upper_layer_callback_ref{
      &f,
      [](void* p, size_t pt_level, size_t start_idx, const raft::host_matrix<IdxT, int64_t>& n) {
        (*static_cast<F*>(p))(pt_level, start_idx, n);
      }};
  }

  void operator()(size_t pt_level,
                  size_t start_idx,
                  const raft::host_matrix<IdxT, int64_t>& neighbors) const
  {
    fn(ctx, pt_level, start_idx, neighbors);
  }
};

template <typename T>
struct hnsw_dist_t {
  using type = void;
};

template <>
struct hnsw_dist_t<float> {
  using type = float;
};

template <>
struct hnsw_dist_t<half> {
  using type = float;
};

template <>
struct hnsw_dist_t<uint8_t> {
  using type = int;
};

template <>
struct hnsw_dist_t<int8_t> {
  using type = int;
};

/**
 * hnswlib space for half vectors: squared L2 distance, or 1 - inner product.
 *
 * Same data layout as `hnswlib::L2Space<half, float>` / `hnswlib::InnerProductSpace<half, float>`,
 * but each element is widened to float (see hnsw_half_distance.hpp) instead of rounding every
 * difference or product to fp16 with the host `cuda_fp16` operators.
 */
template <bool InnerProduct>
class half_space : public hnswlib::SpaceInterface<float> {
 public:
  explicit half_space(size_t dim) : dim_{dim}, dist_func_{select_half_distance<InnerProduct>()} {}

  auto get_data_size() -> size_t override { return dim_ * sizeof(half); }

  auto get_dist_func() -> hnswlib::DISTFUNC<float> override { return dist_func_; }

  auto get_dist_func_param() -> void* override { return &dim_; }

 private:
  size_t dim_;
  hnswlib::DISTFUNC<float> dist_func_;
};

// Map the dataset element type to a cudaDataType_t. This is a host-only helper that
// intentionally avoids pulling CUDA/device dependencies.
template <typename T>
cudaDataType_t to_cuda_data_type();
template <>
inline cudaDataType_t to_cuda_data_type<float>()
{
  return CUDA_R_32F;
}
template <>
inline cudaDataType_t to_cuda_data_type<half>()
{
  return CUDA_R_16F;
}
template <>
inline cudaDataType_t to_cuda_data_type<int8_t>()
{
  return CUDA_R_8I;
}
template <>
inline cudaDataType_t to_cuda_data_type<uint8_t>()
{
  return CUDA_R_8U;
}

template <typename T>
struct index_impl : index<T> {
 public:
  /**
   * @brief load a base-layer-only hnswlib index originally saved from a built CAGRA index
   *
   * @param[in] filepath path to the index
   * @param[in] dim dimensions of the training dataset
   * @param[in] metric distance metric to search. Supported metrics ("L2Expanded", "InnerProduct")
   * @param[in] hierarchy hierarchy used for upper HNSW layers
   * @param[in] output_format output artifact format
   */
  index_impl(int dim,
             cuvs::distance::DistanceType metric,
             HnswHierarchy hierarchy,
             HnswOutputFormat output_format = HnswOutputFormat::HNSWLIB)
    : index<T>{dim, metric, hierarchy, output_format}
  {
    if constexpr (std::is_same_v<T, half>) {
      static_assert(sizeof(half) == sizeof(uint16_t), "half must be IEEE binary16");
      if (metric == cuvs::distance::DistanceType::InnerProduct) {
        space_ = std::make_unique<half_space<true>>(dim);
      } else if (metric == cuvs::distance::DistanceType::L2Expanded) {
        space_ = std::make_unique<half_space<false>>(dim);
      }
    } else if (metric == cuvs::distance::DistanceType::InnerProduct) {
      space_ = std::make_unique<hnswlib::InnerProductSpace<T, typename hnsw_dist_t<T>::type>>(dim);
    } else if (metric == cuvs::distance::DistanceType::L2Expanded) {
      if constexpr (std::is_same_v<T, float>) {
        space_ = std::make_unique<hnswlib::L2Space<T, typename hnsw_dist_t<T>::type>>(dim);
      } else if constexpr (std::is_same_v<T, std::int8_t> or std::is_same_v<T, std::uint8_t>) {
        space_ = std::make_unique<hnswlib::L2SpaceI<T>>(dim);
      }
    }

    RAFT_EXPECTS(space_ != nullptr, "Unsupported metric type was used");
  }

  /**
  @brief Get hnswlib index
  */
  auto get_index() const -> void const* override { return appr_alg_.get(); }

  /**
  @brief Set ef for search
  */
  void set_ef(int ef) const override
  {
    ensure_loaded();
    appr_alg_->ef_ = ef;
  }

  /**
  @brief Set index
   */
  void set_index(std::unique_ptr<hnswlib::HierarchicalNSW<typename hnsw_dist_t<T>::type>>&& index)
  {
    appr_alg_ = std::move(index);
  }

  /**
  @brief Get space
   */
  auto get_space() const -> hnswlib::SpaceInterface<typename hnsw_dist_t<T>::type>*
  {
    return space_.get();
  }

  /**
  @brief Set file descriptor for disk-backed index
   */
  void set_file_descriptor(cuvs::util::file_descriptor&& fd) { hnsw_fd_.emplace(std::move(fd)); }

  /**
  @brief Get file descriptor
   */
  auto file_descriptor() const -> const std::optional<cuvs::util::file_descriptor>&
  {
    return hnsw_fd_;
  }

  /**
  @brief Get file path for disk-backed index
   */
  std::string file_path() const override
  {
    if (hnsw_fd_.has_value() && hnsw_fd_->is_valid()) { return hnsw_fd_->get_path(); }
    return "";
  }

  /**
  @brief Ensure the index is loaded into memory.
         If the index is disk-backed and not yet loaded, this will load it from the file.
   */
  void ensure_loaded() const
  {
    if (appr_alg_ != nullptr) { return; }  // Already loaded

    // Check if we have a file descriptor to load from
    if (!hnsw_fd_.has_value() || !hnsw_fd_->is_valid()) {
      RAFT_FAIL("Cannot load HNSW index: no file descriptor available and index not in memory");
    }

    std::string filepath = hnsw_fd_->get_path();
    RAFT_EXPECTS(!filepath.empty(), "Cannot load HNSW index: file path is empty");
    RAFT_EXPECTS(std::filesystem::exists(filepath),
                 "Cannot load HNSW index: file does not exist: %s",
                 filepath.c_str());

    RAFT_LOG_INFO("Loading HNSW index from disk: %s", filepath.c_str());

    try {
      RAFT_EXPECTS(this->output_format() != HnswOutputFormat::GRAPH_ONLY,
                   "Layered HNSW indexes must be loaded with the two-filename hnsw::deserialize "
                   "overload so a local dataset can be provided.");
      appr_alg_ = std::make_unique<hnswlib::HierarchicalNSW<typename hnsw_dist_t<T>::type>>(
        space_.get(), filepath);
      if (this->hierarchy() == HnswHierarchy::NONE) { appr_alg_->base_layer_only = true; }
    } catch (const std::bad_alloc& e) {
      RAFT_FAIL(
        "Failed to load HNSW index from '%s': insufficient host memory. "
        "The index is too large to fit in available RAM. "
        "Consider using a machine with more memory or reducing the dataset size.",
        filepath.c_str());
    }
  }

 private:
  mutable std::unique_ptr<hnswlib::HierarchicalNSW<typename hnsw_dist_t<T>::type>> appr_alg_;
  std::unique_ptr<hnswlib::SpaceInterface<typename hnsw_dist_t<T>::type>> space_;
  std::optional<cuvs::util::file_descriptor> hnsw_fd_;
};

template <typename T>
CUVS_HNSW_NOINLINE std::unique_ptr<index<T>> from_cagra_cpu(
  raft::resources const& res,
  const index_params& params,
  cagra_export_view<T> const& cagra_index,
  std::optional<raft::host_matrix_view<const T, int64_t, raft::row_major>> dataset)
{
  common::nvtx::range<common::nvtx::domain::cuvs> fun_scope("hnsw::from_cagra<CPU>");
  auto host_dataset = raft::make_host_matrix<T, int64_t>(0, 0);
  raft::host_matrix_view<const T, int64_t, raft::row_major> host_dataset_view(
    host_dataset.data_handle(), host_dataset.extent(0), host_dataset.extent(1));
  if (dataset.has_value()) {
    host_dataset_view = dataset.value();
  } else if (cagra_index.is_host_index) {
    RAFT_FAIL("hnsw::from_cagra<CPU> requires dataset for host CAGRA index");
  } else {
    // move dataset to host, remove padding
    RAFT_EXPECTS(cagra_index.device_dataset_rows > 0,
                 "Invalid CAGRA dataset of size 0, shape %zux%zu",
                 static_cast<size_t>(cagra_index.device_dataset_rows),
                 static_cast<size_t>(cagra_index.device_dataset_dim));
    host_dataset = raft::make_host_matrix<T, int64_t>(cagra_index.device_dataset_rows,
                                                      cagra_index.device_dataset_dim);
    raft::copy_matrix(host_dataset.data_handle(),
                      host_dataset.extent(1),
                      cagra_index.device_dataset_data,
                      cagra_index.device_dataset_stride,
                      host_dataset.extent(1),
                      cagra_index.device_dataset_rows,
                      raft::resource::get_cuda_stream(res));
    raft::resource::sync_stream(res);
    host_dataset_view = host_dataset.view();
  }
  // build upper layers of hnsw index
  int dim         = host_dataset_view.extent(1);
  auto hnsw_index = std::make_unique<index_impl<T>>(dim, cagra_index.metric, HnswHierarchy::CPU);
  auto appr_algo  = std::make_unique<hnswlib::HierarchicalNSW<typename hnsw_dist_t<T>::type>>(
    hnsw_index->get_space(),
    host_dataset_view.extent(0),
    (cagra_index.graph_cols + 1) / 2,
    params.ef_construction);
  appr_algo->base_layer_init = false;  // tell hnswlib to build upper layers only
  [[maybe_unused]] const int nt_add =
    hnsw_omp_threads_for_work(host_dataset_view.extent(0), params.num_threads);
#pragma omp parallel for if (nt_add > 1) num_threads(nt_add)
  for (int64_t i = 0; i < host_dataset_view.extent(0); i++) {
    appr_algo->addPoint((void*)(host_dataset_view.data_handle() + i * host_dataset_view.extent(1)),
                        i);
  }
  appr_algo->base_layer_init = true;  // reset to true to allow addition of new points

  // move cagra graph to host or access it from host if available
  auto host_graph_view = raft::make_host_matrix_view<const uint32_t, int64_t, raft::row_major>(
    cagra_index.graph_data, cagra_index.graph_rows, cagra_index.graph_cols);
  auto host_graph = raft::make_host_matrix<uint32_t, int64_t>(0, 0);
  if (!raft::is_host_accessible(raft::get_pointer_memory_info(cagra_index.graph_data).type)) {
    // copy cagra graph to host
    host_graph =
      raft::make_host_matrix<uint32_t, int64_t>(cagra_index.graph_rows, cagra_index.graph_cols);
    raft::copy(res,
               host_graph.view(),
               raft::make_device_matrix_view<const uint32_t, int64_t, raft::row_major>(
                 cagra_index.graph_data, cagra_index.graph_rows, cagra_index.graph_cols));
    raft::resource::sync_stream(res);
    host_graph_view = host_graph.view();
  }

  // copy cagra graph to hnswlib base layer
  [[maybe_unused]] const int nt_copy =
    hnsw_omp_threads_for_rows(host_graph_view.extent(0), params.num_threads);
#pragma omp parallel for if (nt_copy > 1) num_threads(nt_copy)
  for (size_t i = 0; i < static_cast<size_t>(host_graph_view.extent(0)); ++i) {
    auto hnsw_internal_id = appr_algo->label_lookup_.find(i)->second;
    auto ll_i             = appr_algo->get_linklist0(hnsw_internal_id);
    size_t actual_count   = 0;
    auto* data            = (uint32_t*)(ll_i + 1);
    for (size_t j = 0; j < static_cast<size_t>(host_graph_view.extent(1)); ++j) {
      auto neighbor_id = host_graph(i, j);
      if (neighbor_id == cuvs::neighbors::cagra::kInvalidNeighbor<uint32_t>) { break; }
      auto neighbor_internal_id = appr_algo->label_lookup_.find(neighbor_id)->second;
      data[actual_count]        = neighbor_internal_id;
      actual_count++;
    }
    appr_algo->setListCount(ll_i, actual_count);
  }

  hnsw_index->set_index(std::move(appr_algo));
  return hnsw_index;
}

template <typename T, typename DistT>
int initialize_point_in_hnsw(hnswlib::HierarchicalNSW<DistT>* appr_algo,
                             raft::host_matrix_view<const T, int64_t, raft::row_major> dataset,
                             int64_t real_index,
                             int32_t curlevel)
{
  auto cur_c                        = appr_algo->cur_element_count++;
  appr_algo->element_levels_[cur_c] = curlevel;
  memset(appr_algo->data_level0_memory_ + cur_c * appr_algo->size_data_per_element_ +
           appr_algo->offsetLevel0_,
         0,
         appr_algo->size_data_per_element_);

  // Initialisation of the data and label
  memcpy(appr_algo->getExternalLabeLp(cur_c), &real_index, sizeof(hnswlib::labeltype));
  memcpy(appr_algo->getDataByInternalId(cur_c),
         dataset.data_handle() + real_index * dataset.extent(1),
         appr_algo->data_size_);

  if (curlevel) {
    appr_algo->linkLists_[cur_c] = (char*)malloc(appr_algo->size_links_per_element_ * curlevel + 1);
    if (appr_algo->linkLists_[cur_c] == nullptr)
      throw std::runtime_error("Not enough memory: addPoint failed to allocate linklist");
    memset(appr_algo->linkLists_[cur_c], 0, appr_algo->size_links_per_element_ * curlevel + 1);
  }
  return cur_c;
}

template <typename T>
void all_neighbors_graph(raft::resources const& res,
                         raft::host_matrix_view<const T, int64_t, raft::row_major> dataset,
                         raft::host_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
                         cuvs::distance::DistanceType metric)
{
  // FIXME: choose better heuristic
  bool use_nn_decent = neighbors.size() < 1e7;
  if (use_nn_decent) {
    nn_descent::index_params nn_params;
    nn_params.graph_degree              = neighbors.extent(1);
    nn_params.intermediate_graph_degree = neighbors.extent(1) * 2;
    nn_params.metric                    = metric;
    nn_params.return_distances          = false;
    auto nn_index                       = nn_descent::build(res, nn_params, dataset, neighbors);
  } else {
    // TODO: choose parameters to minimize memory consumption
    cagra::graph_build_params::ivf_pq_params ivfpq_params(dataset.extents(), metric);
    cagra::build_knn_graph(res, dataset, neighbors, ivfpq_params);
  }
}

/** Host-side plan that groups dataset rows by their maximum HNSW level.
 *
 * `row_ids_by_level[position]` maps a level-grouped position to the original dataset row ID. Rows
 * whose maximum level is 0 come first, followed by rows whose maximum level is 1, and so on. Within
 * each level, rows retain their original order. `position_by_row_id[row_id]` is the inverse
 * mapping. `levels[row_id]` stores the maximum level assigned to that original row. The large
 * row-sized arrays use RAFT host vectors so resource dry-run includes them in host-memory
 * estimates.
 */
struct hnsw_level_plan {
  size_t n_rows = 0;
  std::vector<size_t> hist;
  // Bucket-end offsets after row ordering. Level L starts at offsets[L - 1].
  std::vector<size_t> offsets;
  raft::host_vector<size_t, int64_t> row_ids_by_level;
  raft::host_vector<size_t, int64_t> position_by_row_id;
  raft::host_vector<uint8_t, int64_t> levels;

  explicit hnsw_level_plan(raft::resources const& res)
    : row_ids_by_level{raft::make_host_vector<size_t, int64_t>(res, 0)},
      position_by_row_id{raft::make_host_vector<size_t, int64_t>(res, 0)},
      levels{raft::make_host_vector<uint8_t, int64_t>(res, 0)}
  {
  }

  hnsw_level_plan(raft::resources const& res,
                  size_t n_rows,
                  raft::host_vector<uint8_t, int64_t>&& levels,
                  bool build_position_by_row_id)
    : n_rows{n_rows},
      row_ids_by_level{raft::make_host_vector<size_t, int64_t>(res, n_rows)},
      position_by_row_id{raft::make_host_vector<size_t, int64_t>(
        res, build_position_by_row_id ? n_rows : size_t{0})},
      levels{std::move(levels)}
  {
  }

  [[nodiscard]] auto max_level() const -> int
  {
    return hist.empty() ? 0 : static_cast<int>(hist.size() - 1);
  }

  [[nodiscard]] auto promoted_count() const -> size_t
  {
    return hist.empty() ? 0 : n_rows - hist[0];
  }
};

inline auto hnsw_upper_layer_degree(size_t row_count, size_t M) -> size_t
{
  return row_count > M ? M : row_count > 0 ? row_count - 1 : 0;
}

inline auto elapsed_ms_since(std::chrono::steady_clock::time_point start) -> int64_t
{
  return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
                                                               start)
    .count();
}

inline auto elapsed_ms(std::chrono::steady_clock::duration elapsed) -> double
{
  return std::chrono::duration<double, std::milli>(elapsed).count();
}

inline auto to_gib(size_t bytes) -> double
{
  return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
}

inline auto throughput_gib_per_s(size_t bytes, int64_t elapsed_ms) -> double
{
  return elapsed_ms > 0 ? to_gib(bytes) / (elapsed_ms / 1000.0) : 0.0;
}

inline auto throughput_gib_per_s(size_t bytes, std::chrono::steady_clock::duration elapsed)
  -> double
{
  const auto elapsed_s = std::chrono::duration<double>(elapsed).count();
  return elapsed_s > 0.0 ? to_gib(bytes) / elapsed_s : 0.0;
}

inline auto progress_step_10(size_t completed, size_t total) -> size_t
{
  if (total == 0) { return 100; }
  const auto percent = (std::min(completed, total) * 100) / total;
  return completed >= total ? 100 : (percent / 10) * 10;
}

inline auto make_hnsw_level_plan_from_levels(raft::resources const& res,
                                             size_t n_rows,
                                             raft::host_vector<uint8_t, int64_t>&& levels,
                                             bool build_position_by_row_id,
                                             const char* log_prefix = nullptr) -> hnsw_level_plan
{
  RAFT_EXPECTS(n_rows > 0, "HNSW hierarchy requires at least one row");
  RAFT_EXPECTS(levels.size() == n_rows,
               "HNSW level count (%zu) must match row count (%zu)",
               levels.size(),
               n_rows);
  hnsw_level_plan plan{res, n_rows, std::move(levels), build_position_by_row_id};

  for (size_t i = 0; i < n_rows; ++i) {
    const auto level = plan.levels(i);
    while (static_cast<size_t>(level) >= plan.hist.size()) {
      plan.hist.push_back(0);
    }
    plan.hist[level]++;
  }

  plan.offsets.resize(plan.hist.size() + 1, 0);
  for (size_t i = 0; i < plan.hist.size() - 1; ++i) {
    plan.offsets[i + 1] = plan.offsets[i] + plan.hist[i];
    if (log_prefix != nullptr) {
      RAFT_LOG_INFO("%s%zu : %zu", log_prefix, i + 1, n_rows - plan.offsets[i + 1]);
    }
  }

  for (size_t i = 0; i < n_rows; ++i) {
    const auto level = static_cast<size_t>(plan.levels(i));
    if (build_position_by_row_id) { plan.position_by_row_id(i) = plan.offsets[level]; }
    plan.row_ids_by_level(plan.offsets[level]++) = i;
  }

  return plan;
}

struct hnsw_storage_view {
  char* data_level0_memory;
  char** link_lists;
  std::vector<int>* element_levels;
  size_t offset_level0;
  size_t size_data_per_element;
  size_t label_offset;
  size_t offset_data;
  size_t data_size;
  size_t size_links_level0;
  size_t size_links_per_element;
  size_t maxM;
  size_t maxM0;
  size_t M;
  double mult;
  size_t ef_construction;
  int* maxlevel;
  hnswlib::tableint* enterpoint_node;
  void* rng_ctx;
  int (*get_random_level)(void*, double);

  hnswlib::linklistsizeint* get_linklist0(hnswlib::tableint internal_id) const
  {
    return reinterpret_cast<hnswlib::linklistsizeint*>(
      data_level0_memory + static_cast<size_t>(internal_id) * size_data_per_element +
      offset_level0);
  }

  char* get_data_by_internal_id(hnswlib::tableint internal_id) const
  {
    return data_level0_memory + static_cast<size_t>(internal_id) * size_data_per_element +
           offset_data;
  }

  hnswlib::labeltype* get_external_label_ptr(hnswlib::tableint internal_id) const
  {
    return reinterpret_cast<hnswlib::labeltype*>(
      data_level0_memory + static_cast<size_t>(internal_id) * size_data_per_element + label_offset);
  }

  hnswlib::linklistsizeint* get_linklist(hnswlib::tableint internal_id, int level) const
  {
    return reinterpret_cast<hnswlib::linklistsizeint*>(
      link_lists[internal_id] + static_cast<size_t>(level - 1) * size_links_per_element);
  }

  void set_list_count(hnswlib::linklistsizeint* ptr, unsigned short int size) const
  {
    std::memcpy(ptr, &size, sizeof(size));
  }
};

template <typename HnswAlgo>
inline hnsw_storage_view make_hnsw_storage_view(HnswAlgo& appr_algo)
{
  return hnsw_storage_view{
    appr_algo.data_level0_memory_,
    appr_algo.linkLists_,
    &appr_algo.element_levels_,
    appr_algo.offsetLevel0_,
    appr_algo.size_data_per_element_,
    appr_algo.label_offset_,
    appr_algo.offsetData_,
    appr_algo.data_size_,
    appr_algo.size_links_level0_,
    appr_algo.size_links_per_element_,
    appr_algo.maxM_,
    appr_algo.maxM0_,
    appr_algo.M_,
    appr_algo.mult_,
    appr_algo.ef_construction_,
    &appr_algo.maxlevel_,
    &appr_algo.enterpoint_node_,
    &appr_algo,
    [](void* p, double mult) -> int { return static_cast<HnswAlgo*>(p)->getRandomLevel(mult); }};
}

struct cagra_export_view_raw {
  bool is_host_index                  = false;
  int64_t size                        = 0;
  int64_t dim                         = 0;
  uint32_t graph_degree               = 0;
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded;
  const uint32_t* graph_data          = nullptr;
  int64_t graph_rows                  = 0;
  int64_t graph_cols                  = 0;
  const void* device_dataset_data     = nullptr;
  int64_t device_dataset_rows         = 0;
  int64_t device_dataset_dim          = 0;
  int64_t device_dataset_stride       = 0;
  const std::optional<cuvs::util::file_descriptor>* graph_fd   = nullptr;
  const std::optional<cuvs::util::file_descriptor>* dataset_fd = nullptr;
  const std::optional<cuvs::util::file_descriptor>* mapping_fd = nullptr;
};

template <typename T>
inline cagra_export_view_raw to_raw_export_view(const cagra_export_view<T>& v)
{
  return cagra_export_view_raw{v.is_host_index,
                               v.size,
                               v.dim,
                               v.graph_degree,
                               v.metric,
                               v.graph_data,
                               v.graph_rows,
                               v.graph_cols,
                               v.device_dataset_data,
                               v.device_dataset_rows,
                               v.device_dataset_dim,
                               v.device_dataset_stride,
                               v.graph_fd,
                               v.dataset_fd,
                               v.mapping_fd};
}

using all_neighbors_raw_fn = void (*)(raft::resources const&,
                                      void const*,
                                      int64_t,
                                      int64_t,
                                      raft::host_matrix_view<uint32_t, int64_t, raft::row_major>,
                                      cuvs::distance::DistanceType);

template <typename T>
CUVS_HNSW_NOINLINE void all_neighbors_graph_raw_adapter(
  raft::resources const& res,
  void const* queries_data,
  int64_t n_queries,
  int64_t dim,
  raft::host_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
  cuvs::distance::DistanceType metric)
{
  auto view = raft::make_host_matrix_view<const T, int64_t, raft::row_major>(
    static_cast<T const*>(queries_data), n_queries, dim);
  all_neighbors_graph(res, view, neighbors, metric);
}

struct raw_batch_reader_ref {
  using fn_t = void (*)(void*,
                        int64_t,
                        int64_t,
                        raft::host_matrix_view<uint32_t, int64_t, raft::row_major>,
                        raft::host_matrix_view<uint8_t, int64_t, raft::row_major>,
                        raft::host_vector_view<uint32_t, int64_t>);
  void* ctx  = nullptr;
  fn_t fn    = nullptr;

  template <typename F>
  static raw_batch_reader_ref from(F& f)
  {
    return raw_batch_reader_ref{
      &f,
      [](void* p,
         int64_t start_row,
         int64_t rows_to_read,
         raft::host_matrix_view<uint32_t, int64_t, raft::row_major> graph_buf,
         raft::host_matrix_view<uint8_t, int64_t, raft::row_major> dataset_buf,
         raft::host_vector_view<uint32_t, int64_t> label_buf) {
        (*static_cast<F*>(p))(start_row, rows_to_read, graph_buf, dataset_buf, label_buf);
      }};
  }

  void operator()(int64_t start_row,
                  int64_t rows_to_read,
                  raft::host_matrix_view<uint32_t, int64_t, raft::row_major> graph_buf,
                  raft::host_matrix_view<uint8_t, int64_t, raft::row_major> dataset_buf,
                  raft::host_vector_view<uint32_t, int64_t> label_buf) const
  {
    fn(ctx, start_row, rows_to_read, graph_buf, dataset_buf, label_buf);
  }
};

CUVS_HNSW_NOINLINE inline auto make_random_hnsw_level_plan_raw(raft::resources const& res,
                                                               size_t n_rows,
                                                               const hnsw_storage_view& storage,
                                                               const char* log_prefix)
  -> hnsw_level_plan
{
  auto levels = raft::make_host_vector<uint8_t, int64_t>(res, n_rows);
  for (int64_t i = 0; i < static_cast<int64_t>(n_rows); ++i) {
    const auto pt_level = storage.get_random_level(storage.rng_ctx, storage.mult);
    RAFT_EXPECTS(pt_level <= std::numeric_limits<uint8_t>::max(),
                 "HNSW serialization only supports levels up to %u",
                 static_cast<unsigned int>(std::numeric_limits<uint8_t>::max()));
    levels(i) = static_cast<uint8_t>(pt_level);
  }

  return make_hnsw_level_plan_from_levels(res, n_rows, std::move(levels), true, log_prefix);
}

CUVS_HNSW_NOINLINE inline void build_hnsw_upper_layer_graphs_raw(
  raft::resources const& res,
  const uint8_t* promoted_bytes,
  size_t dim,
  size_t elem_size,
  const hnsw_level_plan& plan,
  size_t M,
  cuvs::distance::DistanceType metric,
  all_neighbors_raw_fn compute_neighbors,
  upper_layer_callback_ref<uint32_t> callback)
{
  const size_t row_bytes = dim * elem_size;
  for (size_t pt_level = 1; pt_level < plan.hist.size(); ++pt_level) {
    const auto start_idx     = plan.offsets[pt_level - 1];
    const auto removed_rows  = start_idx - plan.offsets[0];
    const auto row_count     = plan.n_rows - start_idx;
    const auto neighbor_size = hnsw_upper_layer_degree(row_count, M);

    RAFT_LOG_INFO("Layered HNSW artifact: computing upper-layer neighbors level=%zu", pt_level);
    auto host_neighbors = raft::make_host_matrix<uint32_t, int64_t>(
      static_cast<int64_t>(row_count), static_cast<int64_t>(neighbor_size));

    if (neighbor_size > 0) {
      compute_neighbors(res,
                        promoted_bytes + removed_rows * row_bytes,
                        static_cast<int64_t>(row_count),
                        static_cast<int64_t>(dim),
                        host_neighbors.view(),
                        metric);
    }

    callback(pt_level, start_idx, host_neighbors);
  }
}

template <typename HnswAlgo>
auto make_random_hnsw_level_plan(raft::resources const& res,
                                 size_t n_rows,
                                 HnswAlgo& appr_algo,
                                 const char* log_prefix) -> hnsw_level_plan
{
  auto levels = raft::make_host_vector<uint8_t, int64_t>(res, n_rows);
  for (int64_t i = 0; i < static_cast<int64_t>(n_rows); ++i) {
    const auto pt_level = appr_algo.getRandomLevel(appr_algo.mult_);
    RAFT_EXPECTS(pt_level <= std::numeric_limits<uint8_t>::max(),
                 "HNSW serialization only supports levels up to %u",
                 static_cast<unsigned int>(std::numeric_limits<uint8_t>::max()));
    levels(i) = static_cast<uint8_t>(pt_level);
  }

  return make_hnsw_level_plan_from_levels(res, n_rows, std::move(levels), true, log_prefix);
}

template <typename T, typename IdxT>
void build_hnsw_upper_layer_graphs_impl(
  raft::resources const& res,
  raft::host_matrix_view<const T, int64_t, raft::row_major> promoted_dataset,
  const hnsw_level_plan& plan,
  size_t M,
  cuvs::distance::DistanceType metric,
  upper_layer_callback_ref<IdxT> callback)
{
  static_assert(std::is_same_v<IdxT, uint32_t>,
                "HNSW upper-layer graph construction expects uint32_t neighbor ids");

  const auto dim = static_cast<size_t>(promoted_dataset.extent(1));
  for (size_t pt_level = 1; pt_level < plan.hist.size(); ++pt_level) {
    const auto start_idx     = plan.offsets[pt_level - 1];
    const auto removed_rows  = start_idx - plan.offsets[0];
    const auto row_count     = plan.n_rows - start_idx;
    const auto neighbor_size = hnsw_upper_layer_degree(row_count, M);

    RAFT_LOG_INFO("Layered HNSW artifact: computing upper-layer neighbors level=%zu", pt_level);
    auto host_neighbors = raft::make_host_matrix<IdxT, int64_t>(
      static_cast<int64_t>(row_count), static_cast<int64_t>(neighbor_size));

    if (neighbor_size > 0) {
      auto layer_dataset_view = raft::make_host_matrix_view<const T, int64_t, raft::row_major>(
        promoted_dataset.data_handle() + removed_rows * dim,
        static_cast<int64_t>(row_count),
        promoted_dataset.extent(1));
      all_neighbors_graph(res, layer_dataset_view, host_neighbors.view(), metric);
    }

    callback(pt_level, start_idx, host_neighbors);
  }
}

template <typename T, typename IdxT, typename Callback>
void build_hnsw_upper_layer_graphs(
  raft::resources const& res,
  raft::host_matrix_view<const T, int64_t, raft::row_major> promoted_dataset,
  const hnsw_level_plan& plan,
  size_t M,
  cuvs::distance::DistanceType metric,
  Callback&& callback)
{
  build_hnsw_upper_layer_graphs_impl<T, IdxT>(
    res, promoted_dataset, plan, M, metric, upper_layer_callback_ref<IdxT>::from(callback));
}

struct layered_hnsw_layer_info {
  size_t level       = 0;
  size_t row_count   = 0;
  size_t degree      = 0;
  size_t node_offset = 0;
  size_t link_offset = 0;
};

struct layered_hnsw_file_metadata {
  size_t n_rows               = 0;
  size_t dim                  = 0;
  size_t M                    = 0;
  size_t maxM                 = 0;
  size_t maxM0                = 0;
  size_t ef_construction      = 0;
  size_t base_degree          = 0;
  size_t levels_bytes         = 0;
  size_t base_nodes_bytes     = 0;
  size_t base_link_row_bytes  = 0;
  size_t base_links_bytes     = 0;
  size_t upper_nodes_count    = 0;
  size_t upper_nodes_bytes    = 0;
  size_t upper_link_row_bytes = 0;
  size_t upper_links_bytes    = 0;
  double mult                 = 0.0;
  int maxlevel                = 0;
  int enterpoint_node         = 0;
  std::vector<layered_hnsw_layer_info> layers;
};

inline auto align_up(size_t value, size_t alignment) -> size_t
{
  return ((value + alignment - 1) / alignment) * alignment;
}

template <typename T>
constexpr auto layered_dtype_code() -> layered_hnsw_dtype
{
  if constexpr (std::is_same_v<T, float>) {
    return layered_hnsw_dtype::float32;
  } else if constexpr (std::is_same_v<T, half>) {
    return layered_hnsw_dtype::float16;
  } else if constexpr (std::is_same_v<T, uint8_t>) {
    return layered_hnsw_dtype::uint8;
  } else if constexpr (std::is_same_v<T, int8_t>) {
    return layered_hnsw_dtype::int8;
  } else {
    return layered_hnsw_dtype::unknown;
  }
}

inline auto is_supported_layered_dtype(layered_hnsw_dtype dtype) -> bool
{
  switch (dtype) {
    case layered_hnsw_dtype::float32:
    case layered_hnsw_dtype::float16:
    case layered_hnsw_dtype::uint8:
    case layered_hnsw_dtype::int8: return true;
    default: return false;
  }
}

inline auto metric_name(cuvs::distance::DistanceType metric) -> const char*
{
  switch (metric) {
    case cuvs::distance::DistanceType::L2Expanded: return "L2Expanded";
    case cuvs::distance::DistanceType::InnerProduct: return "InnerProduct";
    default: return "Unknown";
  }
}

template <typename T>
auto make_layered_hnsw_header(const layered_hnsw_file_metadata& metadata,
                              cuvs::distance::DistanceType metric) -> layered_hnsw_file_header
{
  layered_hnsw_file_header header{};
  std::strncpy(header.magic, layered_hnsw_magic, sizeof(header.magic) - 1);
  header.version              = layered_hnsw_version;
  header.construction_dtype   = static_cast<uint32_t>(layered_dtype_code<T>());
  header.metric               = static_cast<uint32_t>(metric);
  header.num_layers           = static_cast<uint32_t>(metadata.layers.size());
  header.n_rows               = metadata.n_rows;
  header.dim                  = metadata.dim;
  header.M                    = metadata.M;
  header.maxM                 = metadata.maxM;
  header.maxM0                = metadata.maxM0;
  header.ef_construction      = metadata.ef_construction;
  header.base_degree          = metadata.base_degree;
  header.levels_bytes         = metadata.levels_bytes;
  header.base_nodes_bytes     = metadata.base_nodes_bytes;
  header.base_link_row_bytes  = metadata.base_link_row_bytes;
  header.base_links_bytes     = metadata.base_links_bytes;
  header.upper_nodes_count    = metadata.upper_nodes_count;
  header.upper_nodes_bytes    = metadata.upper_nodes_bytes;
  header.upper_link_row_bytes = metadata.upper_link_row_bytes;
  header.upper_links_bytes    = metadata.upper_links_bytes;
  header.mult                 = metadata.mult;
  header.maxlevel             = metadata.maxlevel;
  header.enterpoint_node      = metadata.enterpoint_node;
  return header;
}

inline auto layered_hnsw_metadata_from_header(const layered_hnsw_file_header& header)
  -> layered_hnsw_file_metadata
{
  layered_hnsw_file_metadata metadata;
  metadata.n_rows               = header.n_rows;
  metadata.dim                  = header.dim;
  metadata.M                    = header.M;
  metadata.maxM                 = header.maxM;
  metadata.maxM0                = header.maxM0;
  metadata.ef_construction      = header.ef_construction;
  metadata.base_degree          = header.base_degree;
  metadata.levels_bytes         = header.levels_bytes;
  metadata.base_nodes_bytes     = header.base_nodes_bytes;
  metadata.base_link_row_bytes  = header.base_link_row_bytes;
  metadata.base_links_bytes     = header.base_links_bytes;
  metadata.upper_nodes_count    = header.upper_nodes_count;
  metadata.upper_nodes_bytes    = header.upper_nodes_bytes;
  metadata.upper_link_row_bytes = header.upper_link_row_bytes;
  metadata.upper_links_bytes    = header.upper_links_bytes;
  metadata.mult                 = header.mult;
  metadata.maxlevel             = header.maxlevel;
  metadata.enterpoint_node      = header.enterpoint_node;
  return metadata;
}

struct npy_file {
  cuvs::util::file_descriptor fd;
  size_t header_size = 0;
  std::vector<size_t> shape;
  std::string dtype;
  bool fortran_order = false;
};

inline auto open_npy_file(const std::string& path) -> npy_file
{
  std::ifstream stream(path, std::ios::binary);
  RAFT_EXPECTS(stream.good(), "Failed to open numpy file: %s", path.c_str());
  auto header      = raft::numpy_serializer::read_header(stream);
  auto header_size = static_cast<size_t>(stream.tellg());
  auto fd          = cuvs::util::file_descriptor(path, O_RDONLY);
  return {std::move(fd), header_size, header.shape, header.dtype.to_string(), header.fortran_order};
}

template <typename T>
inline void validate_npy_file(const npy_file& file, const std::string& path, const char* name)
{
  const auto expected_dtype = cuvs::util::detail::numpy_dtype_string<T>();
  RAFT_EXPECTS(file.dtype == expected_dtype,
               "%s dtype (%s) does not match expected dtype (%s): %s",
               name,
               file.dtype.c_str(),
               expected_dtype.c_str(),
               path.c_str());
  RAFT_EXPECTS(
    !file.fortran_order, "%s must be row-major, got Fortran-order layout: %s", name, path.c_str());
}

inline auto ends_with(const std::string& value, const std::string& suffix) -> bool
{
  return value.size() >= suffix.size() &&
         value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

inline void copy_file_overwrite(const std::filesystem::path& src, const std::filesystem::path& dst)
{
  std::error_code ec;
  if (src == dst ||
      (std::filesystem::exists(dst, ec) && std::filesystem::equivalent(src, dst, ec))) {
    return;
  }
  if (!dst.parent_path().empty()) { std::filesystem::create_directories(dst.parent_path()); }
  std::filesystem::copy_file(src, dst, std::filesystem::copy_options::overwrite_existing);
}

template <typename T>
inline auto open_layered_dataset_file(const std::string& path) -> npy_file
{
  if (std::filesystem::path(path).extension() == ".npy") { return open_npy_file(path); }

  std::ifstream stream(path, std::ios::binary);
  RAFT_EXPECTS(stream.good(), "Failed to open dataset file: %s", path.c_str());
  std::array<uint32_t, 2> header{};
  stream.read(reinterpret_cast<char*>(header.data()), sizeof(uint32_t) * header.size());
  RAFT_EXPECTS(stream.gcount() == static_cast<std::streamsize>(sizeof(uint32_t) * header.size()),
               "Failed to read ANN benchmark binary dataset header: %s",
               path.c_str());

  const auto ext = std::filesystem::path(path).extension().string();
  if constexpr (std::is_same_v<T, float>) {
    RAFT_EXPECTS(ext == ".fbin" && !ends_with(path, ".fp16.fbin"),
                 "Expected a .fbin dataset for float layered HNSW load: %s",
                 path.c_str());
  } else if constexpr (std::is_same_v<T, half>) {
    RAFT_EXPECTS(ext == ".f16bin" || ends_with(path, ".fp16.fbin"),
                 "Expected a .f16bin or .fp16.fbin dataset for half layered HNSW load: %s",
                 path.c_str());
  } else if constexpr (std::is_same_v<T, uint8_t>) {
    RAFT_EXPECTS(
      ext == ".u8bin", "Expected a .u8bin dataset for uint8 layered HNSW load: %s", path.c_str());
  } else if constexpr (std::is_same_v<T, int8_t>) {
    RAFT_EXPECTS(
      ext == ".i8bin", "Expected a .i8bin dataset for int8 layered HNSW load: %s", path.c_str());
  }

  auto fd = cuvs::util::file_descriptor(path, O_RDONLY);
  return {std::move(fd),
          sizeof(uint32_t) * header.size(),
          {header[0], header[1]},
          cuvs::util::detail::numpy_dtype_string<T>(),
          false};
}

inline void write_layered_base_links_from_disk(
  const std::optional<cuvs::util::file_descriptor>& graph_fd_opt,
  const std::optional<cuvs::util::file_descriptor>& mapping_fd_opt,
  int64_t index_size,
  uint32_t index_graph_degree,
  const cuvs::util::file_descriptor& output_fd,
  size_t base_nodes_offset,
  size_t base_links_offset,
  size_t base_link_row_bytes,
  size_t maxM0)
{
  using IdxT = uint32_t;
  RAFT_EXPECTS(graph_fd_opt.has_value() && graph_fd_opt->is_valid(),
               "Graph file descriptor is not available");
  RAFT_EXPECTS(mapping_fd_opt.has_value() && mapping_fd_opt->is_valid(),
               "Mapping file descriptor is not available");

  const auto graph_path   = graph_fd_opt->get_path();
  const auto mapping_path = mapping_fd_opt->get_path();
  RAFT_EXPECTS(!graph_path.empty(), "Unable to get path from graph file descriptor");
  RAFT_EXPECTS(!mapping_path.empty(), "Unable to get path from mapping file descriptor");

  auto graph_npy   = open_npy_file(graph_path);
  auto mapping_npy = open_npy_file(mapping_path);

  validate_npy_file<IdxT>(graph_npy, graph_path, "Graph file");
  validate_npy_file<IdxT>(mapping_npy, mapping_path, "Mapping file");
  RAFT_EXPECTS(graph_npy.shape.size() == 2, "Graph file should be 2D");
  RAFT_EXPECTS(mapping_npy.shape.size() == 1, "Mapping file should be 1D");
  const auto n_rows = graph_npy.shape[0];
  const auto degree = graph_npy.shape[1];
  RAFT_EXPECTS(mapping_npy.shape[0] == n_rows,
               "Mapping elements (%zu) != graph rows (%zu)",
               mapping_npy.shape[0],
               n_rows);
  RAFT_EXPECTS(n_rows == static_cast<size_t>(index_size),
               "Graph rows (%zu) != index size (%zu)",
               n_rows,
               static_cast<size_t>(index_size));
  RAFT_EXPECTS(degree == static_cast<size_t>(index_graph_degree),
               "Graph degree (%zu) != index graph degree (%zu)",
               degree,
               static_cast<size_t>(index_graph_degree));
  RAFT_EXPECTS(degree > 0, "Graph degree must be nonzero");
  RAFT_EXPECTS(
    degree <= maxM0, "Base graph degree (%zu) must not exceed HNSW maxM0 (%zu)", degree, maxM0);
  RAFT_EXPECTS(base_link_row_bytes >= sizeof(hnswlib::linklistsizeint) + maxM0 * sizeof(IdxT),
               "Base link row size is too small");

  RAFT_LOG_INFO("Layered HNSW artifact: loading ACE row mapping (%zu rows)", n_rows);
  const auto mapping_start_time = std::chrono::steady_clock::now();
  const auto mapping_bytes      = n_rows * sizeof(IdxT);
  std::vector<IdxT> reordered_to_original(n_rows);
  cuvs::util::read_large_file(
    mapping_npy.fd, reordered_to_original.data(), mapping_bytes, mapping_npy.header_size);
  for (size_t reordered_id = 0; reordered_id < n_rows; ++reordered_id) {
    const auto original_id = static_cast<size_t>(reordered_to_original[reordered_id]);
    RAFT_EXPECTS(original_id < n_rows,
                 "Invalid original id %zu in ACE dataset mapping at row %zu",
                 original_id,
                 reordered_id);
  }
  const auto mapping_elapsed_ms = elapsed_ms_since(mapping_start_time);
  RAFT_LOG_INFO("Layered HNSW artifact: ACE row mapping loaded in %ld ms (%.2f GiB, %.2f GiB/s)",
                mapping_elapsed_ms,
                to_gib(mapping_bytes),
                throughput_gib_per_s(mapping_bytes, mapping_elapsed_ms));

  RAFT_LOG_INFO(
    "Layered HNSW artifact: writing base topology with source-sequential graph reads "
    "(rows=%zu degree=%zu maxM0=%zu)",
    n_rows,
    degree,
    maxM0);

  const auto total_start_time       = std::chrono::steady_clock::now();
  const auto graph_row_bytes        = degree * sizeof(IdxT);
  const auto base_node_row_bytes    = sizeof(IdxT);
  const auto base_topology_row_size = graph_row_bytes + base_node_row_bytes + base_link_row_bytes;
  const size_t target_batch_bytes   = 64 * 1024 * 1024;
  const size_t batch_size =
    std::min(n_rows, std::max<size_t>(1, target_batch_bytes / base_topology_row_size));
  auto graph_buffer = raft::make_host_matrix<IdxT, int64_t>(static_cast<int64_t>(batch_size),
                                                            static_cast<int64_t>(degree));
  std::vector<IdxT> base_node_buffer(batch_size);
  std::vector<char> base_link_buffer(batch_size * base_link_row_bytes);

  size_t graph_bytes_read   = 0;
  size_t node_bytes_written = 0;
  size_t link_bytes_written = 0;
  RAFT_LOG_INFO(
    "Layered HNSW artifact: base topology batch_size=%zu graph_row=%zu bytes node_row=%zu bytes "
    "link_row=%zu bytes",
    batch_size,
    graph_row_bytes,
    base_node_row_bytes,
    base_link_row_bytes);
  size_t next_report_percent = 10;
  for (size_t source_start = 0; source_start < n_rows; source_start += batch_size) {
    const auto current_batch_size = std::min(batch_size, n_rows - source_start);
    const auto batch_bytes        = current_batch_size * graph_row_bytes;
    cuvs::util::read_large_file(graph_npy.fd,
                                graph_buffer.data_handle(),
                                batch_bytes,
                                graph_npy.header_size + source_start * graph_row_bytes);
    graph_bytes_read += batch_bytes;

    // Rows stay in source (ACE-reordered) order so the artifact is written sequentially on the
    // build node. Each row records its original ID in base_nodes and remaps its neighbors to
    // original IDs. The search node scatters each row into get_linklist0(original_id) on load.
    bool invalid_neighbor         = false;
    [[maybe_unused]] const int nt = hnsw_omp_threads_for_rows(current_batch_size);
#pragma omp parallel for if (nt > 1) num_threads(nt) reduction(|| : invalid_neighbor)
    for (int64_t batch_idx = 0; batch_idx < static_cast<int64_t>(current_batch_size); ++batch_idx) {
      const auto source_row       = source_start + static_cast<size_t>(batch_idx);
      const auto original_id      = static_cast<size_t>(reordered_to_original[source_row]);
      base_node_buffer[batch_idx] = static_cast<IdxT>(original_id);
      auto* dst_row_ptr           = base_link_buffer.data() + batch_idx * base_link_row_bytes;
      auto* dst = reinterpret_cast<IdxT*>(dst_row_ptr + sizeof(hnswlib::linklistsizeint));
      auto* src = graph_buffer.data_handle() + batch_idx * degree;
      // Variable-degree graphs pad unused neighbor slots with kInvalidNeighbor; the per-node
      // hnswlib link-list size is the number of valid neighbors before the first sentinel.
      size_t valid_degree = degree;
      for (size_t j = 0; j < degree; ++j) {
        if (src[j] == cuvs::neighbors::cagra::kInvalidNeighbor<IdxT>) {
          valid_degree = j;
          break;
        }
        const auto neighbor = static_cast<size_t>(src[j]);
        if (neighbor >= n_rows) {
          invalid_neighbor = true;
          continue;
        }
        dst[j] = reordered_to_original[neighbor];
      }
      std::memset(dst + valid_degree, 0, (degree - valid_degree) * sizeof(IdxT));
      hnswlib::linklistsizeint list_count = static_cast<hnswlib::linklistsizeint>(valid_degree);
      std::memcpy(dst_row_ptr, &list_count, sizeof(list_count));
      const auto written_bytes = sizeof(hnswlib::linklistsizeint) + degree * sizeof(IdxT);
      if (written_bytes < base_link_row_bytes) {
        std::memset(dst_row_ptr + written_bytes, 0, base_link_row_bytes - written_bytes);
      }
    }
    RAFT_EXPECTS(!invalid_neighbor, "Invalid reordered neighbor id in ACE graph");

    const auto current_node_bytes = current_batch_size * sizeof(IdxT);
    const auto current_link_bytes = current_batch_size * base_link_row_bytes;
    cuvs::util::write_large_file(output_fd,
                                 base_node_buffer.data(),
                                 current_node_bytes,
                                 base_nodes_offset + source_start * sizeof(IdxT));
    cuvs::util::write_large_file(output_fd,
                                 base_link_buffer.data(),
                                 current_link_bytes,
                                 base_links_offset + source_start * base_link_row_bytes);
    node_bytes_written += current_node_bytes;
    link_bytes_written += current_link_bytes;

    const auto completed_rows = source_start + current_batch_size;
    const auto report_percent = progress_step_10(completed_rows, n_rows);
    if (report_percent >= next_report_percent) {
      const auto elapsed = elapsed_ms_since(total_start_time);
      RAFT_LOG_INFO(
        "Layered HNSW artifact: base topology progress %zu%% (%zu/%zu rows, read=%.2f GiB "
        "write=%.2f GiB, %ld ms)",
        report_percent,
        completed_rows,
        n_rows,
        to_gib(graph_bytes_read),
        to_gib(node_bytes_written + link_bytes_written),
        elapsed);
      next_report_percent = report_percent + 10;
    }
  }

  const auto total_elapsed_ms = elapsed_ms_since(total_start_time);
  RAFT_LOG_INFO(
    "Layered HNSW artifact: base topology written in %ld ms (graph_read=%.2f GiB %.2f GiB/s, "
    "artifact_write=%.2f GiB %.2f GiB/s, nodes=%.2f GiB links=%.2f GiB)",
    total_elapsed_ms,
    to_gib(graph_bytes_read),
    throughput_gib_per_s(graph_bytes_read, total_elapsed_ms),
    to_gib(node_bytes_written + link_bytes_written),
    throughput_gib_per_s(node_bytes_written + link_bytes_written, total_elapsed_ms),
    to_gib(node_bytes_written),
    to_gib(link_bytes_written));
}

CUVS_HNSW_NOINLINE inline auto serialize_to_layered_hnswlib_from_disk_raw(
  raft::resources const& res,
  const cagra_export_view_raw& index_,
  const void* dataset_data,
  int64_t dataset_rows,
  int64_t dataset_cols,
  size_t elem_size,
  layered_hnsw_dtype dtype_code,
  const hnsw_storage_view& storage,
  all_neighbors_raw_fn compute_neighbors) -> std::string
{
  using IdxT = uint32_t;
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("hnsw::serialize_layered");
  const auto total_start_time = std::chrono::steady_clock::now();

  RAFT_EXPECTS(index_.graph_fd->has_value() && index_.mapping_fd->has_value(),
               "Layered HNSW serialization requires a disk-backed ACE graph and mapping.");
  RAFT_EXPECTS(static_cast<size_t>(dataset_rows) == static_cast<size_t>(index_.size),
               "Dataset rows (%zu) must match index size (%zu)",
               static_cast<size_t>(dataset_rows),
               static_cast<size_t>(index_.size));
  RAFT_EXPECTS(static_cast<size_t>(dataset_cols) == static_cast<size_t>(index_.dim),
               "Dataset cols (%zu) must match index dimensions (%zu)",
               static_cast<size_t>(dataset_cols),
               static_cast<size_t>(index_.dim));

  const auto graph_path = (*index_.graph_fd)->get_path();
  RAFT_EXPECTS(!graph_path.empty(), "Unable to get path from graph file descriptor");
  const auto ace_dir       = std::filesystem::path(graph_path).parent_path();
  const auto artifact_file = ace_dir / "hnsw_index.cuvs";
  std::filesystem::create_directories(ace_dir);

  auto n_rows           = static_cast<size_t>(index_.size);
  auto dim              = static_cast<size_t>(index_.dim);
  auto graph_degree_int = static_cast<int>(index_.graph_degree);

  RAFT_LOG_INFO("Layered HNSW artifact: generating hierarchy levels");
  const auto hierarchy_start_time = std::chrono::steady_clock::now();
  auto hierarchy                  = make_random_hnsw_level_plan_raw(res, n_rows, storage, nullptr);
  const auto hierarchy_elapsed_ms = elapsed_ms_since(hierarchy_start_time);
  RAFT_LOG_INFO(
    "Layered HNSW artifact: hierarchy levels generated in %ld ms (max_level=%d promoted=%zu)",
    hierarchy_elapsed_ms,
    hierarchy.max_level(),
    hierarchy.promoted_count());

  layered_hnsw_file_metadata metadata;
  metadata.n_rows          = n_rows;
  metadata.dim             = dim;
  metadata.M               = storage.M;
  metadata.maxM            = storage.maxM;
  metadata.maxM0           = storage.maxM0;
  metadata.ef_construction = storage.ef_construction;
  metadata.mult            = storage.mult;
  metadata.maxlevel        = hierarchy.max_level();
  metadata.enterpoint_node =
    static_cast<int>(hierarchy.row_ids_by_level(hierarchy.row_ids_by_level.size() - 1));
  metadata.base_degree          = static_cast<size_t>(graph_degree_int);
  metadata.levels_bytes         = n_rows * sizeof(uint8_t);
  metadata.base_nodes_bytes     = n_rows * sizeof(IdxT);
  metadata.base_link_row_bytes  = storage.size_links_level0;
  metadata.base_links_bytes     = n_rows * metadata.base_link_row_bytes;
  metadata.upper_link_row_bytes = storage.size_links_per_element;
  size_t next_upper_node_offset = 0;
  size_t next_upper_link_offset = 0;
  for (size_t pt_level = 1; pt_level < hierarchy.hist.size(); pt_level++) {
    auto start_idx    = hierarchy.offsets[pt_level - 1];
    auto row_count    = n_rows - start_idx;
    auto layer_degree = hnsw_upper_layer_degree(row_count, storage.M);
    metadata.layers.push_back(
      {pt_level, row_count, layer_degree, next_upper_node_offset, next_upper_link_offset});
    next_upper_node_offset += row_count;
    next_upper_link_offset += row_count;
  }
  metadata.upper_nodes_count = next_upper_node_offset;
  metadata.upper_nodes_bytes = metadata.upper_nodes_count * sizeof(IdxT);
  metadata.upper_links_bytes = next_upper_link_offset * metadata.upper_link_row_bytes;

  layered_hnsw_file_header header{};
  std::strncpy(header.magic, layered_hnsw_magic, sizeof(header.magic) - 1);
  header.version              = layered_hnsw_version;
  header.construction_dtype   = static_cast<uint32_t>(dtype_code);
  header.metric               = static_cast<uint32_t>(index_.metric);
  header.num_layers           = static_cast<uint32_t>(metadata.layers.size());
  header.n_rows               = metadata.n_rows;
  header.dim                  = metadata.dim;
  header.M                    = metadata.M;
  header.maxM                 = metadata.maxM;
  header.maxM0                = metadata.maxM0;
  header.ef_construction      = metadata.ef_construction;
  header.base_degree          = metadata.base_degree;
  header.levels_bytes         = metadata.levels_bytes;
  header.base_nodes_bytes     = metadata.base_nodes_bytes;
  header.base_link_row_bytes  = metadata.base_link_row_bytes;
  header.base_links_bytes     = metadata.base_links_bytes;
  header.upper_nodes_count    = metadata.upper_nodes_count;
  header.upper_nodes_bytes    = metadata.upper_nodes_bytes;
  header.upper_link_row_bytes = metadata.upper_link_row_bytes;
  header.upper_links_bytes    = metadata.upper_links_bytes;
  header.mult                 = metadata.mult;
  header.maxlevel             = metadata.maxlevel;
  header.enterpoint_node      = metadata.enterpoint_node;

  std::vector<layered_hnsw_layer_descriptor> layer_descriptors(metadata.layers.size());
  for (size_t i = 0; i < metadata.layers.size(); ++i) {
    const auto& layer    = metadata.layers[i];
    layer_descriptors[i] = {static_cast<uint64_t>(layer.level),
                            static_cast<uint64_t>(layer.row_count),
                            static_cast<uint64_t>(layer.degree),
                            static_cast<uint64_t>(layer.node_offset),
                            static_cast<uint64_t>(layer.link_offset)};
  }
  const auto descriptors_offset = sizeof(layered_hnsw_file_header);
  const auto descriptors_bytes  = layer_descriptors.size() * sizeof(layered_hnsw_layer_descriptor);

  const auto payload_offset =
    align_up(descriptors_offset + descriptors_bytes, layered_hnsw_alignment);
  const auto levels_offset      = payload_offset;
  const auto base_nodes_offset  = levels_offset + metadata.levels_bytes;
  const auto base_links_offset  = base_nodes_offset + metadata.base_nodes_bytes;
  const auto upper_nodes_offset = base_links_offset + metadata.base_links_bytes;
  const auto upper_links_offset = upper_nodes_offset + metadata.upper_nodes_bytes;
  const auto final_file_size    = upper_links_offset + metadata.upper_links_bytes;

  exclusive_hnsw_temp_file output(artifact_file);
  cuvs::util::file_descriptor artifact_fd(output.temporary_path(), O_RDWR);
  const auto fallocate_result = posix_fallocate(artifact_fd.get(), 0, final_file_size);
  RAFT_EXPECTS(fallocate_result == 0,
               "Failed to pre-allocate layered HNSW artifact %s: %s",
               artifact_file.string().c_str(),
               std::strerror(fallocate_result));
  cuvs::util::write_large_file(artifact_fd, &header, sizeof(header), 0);
  if (descriptors_bytes > 0) {
    cuvs::util::write_large_file(
      artifact_fd, layer_descriptors.data(), descriptors_bytes, descriptors_offset);
  }

  const auto levels_start_time = std::chrono::steady_clock::now();
  cuvs::util::write_large_file(
    artifact_fd, hierarchy.levels.data_handle(), metadata.levels_bytes, levels_offset);
  const auto levels_elapsed_ms = elapsed_ms_since(levels_start_time);
  RAFT_LOG_INFO("Layered HNSW artifact: levels section written in %ld ms (%.2f GiB, %.2f GiB/s)",
                levels_elapsed_ms,
                to_gib(metadata.levels_bytes),
                throughput_gib_per_s(metadata.levels_bytes, levels_elapsed_ms));

  RAFT_LOG_INFO("Layered HNSW artifact: writing hnswlib-ready base topology section");
  const auto layer0_start_time = std::chrono::steady_clock::now();
  write_layered_base_links_from_disk(*index_.graph_fd,
                                     *index_.mapping_fd,
                                     index_.size,
                                     index_.graph_degree,
                                     artifact_fd,
                                     base_nodes_offset,
                                     base_links_offset,
                                     metadata.base_link_row_bytes,
                                     metadata.maxM0);
  const auto layer0_elapsed_ms = elapsed_ms_since(layer0_start_time);
  static_cast<void>(layer0_elapsed_ms);
  RAFT_LOG_INFO(
    "Layered HNSW artifact: base topology section written in %ld ms (%.2f GiB, %.2f GiB/s)",
    layer0_elapsed_ms,
    to_gib(metadata.base_nodes_bytes + metadata.base_links_bytes),
    throughput_gib_per_s(metadata.base_nodes_bytes + metadata.base_links_bytes, layer0_elapsed_ms));

  size_t upper_graph_bytes_written = 0;
  if (hierarchy.hist.size() > 1) {
    RAFT_LOG_INFO("Layered HNSW artifact: gathering promoted vectors");
    const auto gather_start_time = std::chrono::steady_clock::now();
    const size_t row_bytes       = dim * elem_size;
    auto host_query_set          = raft::make_host_matrix<uint8_t, int64_t>(
      static_cast<int64_t>(hierarchy.promoted_count()), static_cast<int64_t>(row_bytes));
    const auto* src_bytes                = static_cast<const uint8_t*>(dataset_data);
    [[maybe_unused]] const int nt_gather = hnsw_omp_threads_for_rows(n_rows);
#pragma omp parallel for if (nt_gather > 1) num_threads(nt_gather)
    for (int64_t i = 0; i < static_cast<int64_t>(n_rows); i++) {
      if (hierarchy.levels(i) > 0) {
        const auto query_row = hierarchy.position_by_row_id(i) - hierarchy.hist[0];
        auto* dst            = host_query_set.data_handle() + query_row * row_bytes;
        std::memcpy(dst, src_bytes + static_cast<size_t>(i) * row_bytes, row_bytes);
      }
    }
    const auto gather_elapsed_ms = elapsed_ms_since(gather_start_time);
    const auto gathered_bytes    = hierarchy.promoted_count() * row_bytes;
    RAFT_LOG_INFO(
      "Layered HNSW artifact: promoted vectors gathered in %ld ms (%.2f GiB copied, %.2f GiB/s)",
      gather_elapsed_ms,
      to_gib(gathered_bytes),
      throughput_gib_per_s(gathered_bytes, gather_elapsed_ms));

    const auto upper_layers_start_time = std::chrono::steady_clock::now();
    auto write_upper_layer             = [&](size_t pt_level,
                                 size_t start_idx,
                                 const raft::host_matrix<uint32_t, int64_t>& host_neighbors) {
      const auto& layer = metadata.layers[pt_level - 1];
      RAFT_LOG_DEBUG("Layered HNSW artifact: writing upper layer level=%zu rows=%zu degree=%zu",
                     layer.level,
                     layer.row_count,
                     layer.degree);
      const auto layer_write_start_time = std::chrono::steady_clock::now();
      const size_t target_batch_bytes   = 64 * 1024 * 1024;
      const size_t layer_row_bytes      = sizeof(IdxT) + metadata.upper_link_row_bytes;
      const size_t batch_size =
        std::min(layer.row_count, std::max<size_t>(1, target_batch_bytes / layer_row_bytes));
      std::vector<IdxT> node_buffer(batch_size);
      std::vector<char> link_buffer(batch_size * metadata.upper_link_row_bytes);
      for (size_t batch_start = 0; batch_start < layer.row_count; batch_start += batch_size) {
        const auto current_batch_size = std::min(batch_size, layer.row_count - batch_start);
        std::fill(link_buffer.begin(),
                  link_buffer.begin() + current_batch_size * metadata.upper_link_row_bytes,
                  0);
        // Upper-layer rows stay in promoted (per-level) order for sequential writes. node_buffer
        // records each node's original ID and neighbors are remapped to original IDs. The search
        // node scatters each row into get_linklist(original_id, level) on load.
        [[maybe_unused]] const int nt_layer = hnsw_omp_threads_for_rows(current_batch_size);
#pragma omp parallel for if (nt_layer > 1) num_threads(nt_layer)
        for (int64_t batch_idx = 0; batch_idx < static_cast<int64_t>(current_batch_size);
             ++batch_idx) {
          const auto row         = batch_start + static_cast<size_t>(batch_idx);
          node_buffer[batch_idx] = static_cast<IdxT>(hierarchy.row_ids_by_level(start_idx + row));
          auto* link_row         = link_buffer.data() + batch_idx * metadata.upper_link_row_bytes;
          hnswlib::linklistsizeint list_count = static_cast<hnswlib::linklistsizeint>(layer.degree);
          std::memcpy(link_row, &list_count, sizeof(list_count));
          auto* dst = reinterpret_cast<IdxT*>(link_row + sizeof(hnswlib::linklistsizeint));
          if (layer.degree > 0) {
            auto* src = host_neighbors.data_handle() + row * layer.degree;
            for (size_t j = 0; j < layer.degree; ++j) {
              dst[j] = static_cast<IdxT>(hierarchy.row_ids_by_level(src[j] + start_idx));
            }
          }
        }
        cuvs::util::write_large_file(
          artifact_fd,
          node_buffer.data(),
          current_batch_size * sizeof(IdxT),
          upper_nodes_offset + (layer.node_offset + batch_start) * sizeof(IdxT));
        cuvs::util::write_large_file(
          artifact_fd,
          link_buffer.data(),
          current_batch_size * metadata.upper_link_row_bytes,
          upper_links_offset + (layer.link_offset + batch_start) * metadata.upper_link_row_bytes);
      }
      const auto layer_bytes = layer.row_count * (sizeof(IdxT) + metadata.upper_link_row_bytes);
      upper_graph_bytes_written += layer_bytes;
      const auto layer_write_elapsed_ms = elapsed_ms_since(layer_write_start_time);
      static_cast<void>(layer_write_elapsed_ms);
      RAFT_LOG_INFO(
        "Layered HNSW artifact: upper layer level=%zu written in %ld ms (%.2f GiB, %.2f GiB/s)",
        layer.level,
        layer_write_elapsed_ms,
        to_gib(layer_bytes),
        throughput_gib_per_s(layer_bytes, layer_write_elapsed_ms));
    };
    build_hnsw_upper_layer_graphs_raw(res,
                                      host_query_set.data_handle(),
                                      dim,
                                      elem_size,
                                      hierarchy,
                                      storage.M,
                                      index_.metric,
                                      compute_neighbors,
                                      upper_layer_callback_ref<uint32_t>::from(write_upper_layer));
    const auto upper_layers_elapsed_ms = elapsed_ms_since(upper_layers_start_time);
    RAFT_LOG_INFO(
      "Layered HNSW artifact: upper layers generated and written in %ld ms (%.2f GiB, %.2f "
      "GiB/s)",
      upper_layers_elapsed_ms,
      to_gib(upper_graph_bytes_written),
      throughput_gib_per_s(upper_graph_bytes_written, upper_layers_elapsed_ms));
  }

  const auto total_elapsed_ms = elapsed_ms_since(total_start_time);
  RAFT_LOG_INFO("Layered HNSW artifact: wrote %s in %ld ms (artifact=%.2f GiB, %.2f GiB/s)",
                artifact_file.string().c_str(),
                total_elapsed_ms,
                to_gib(final_file_size),
                throughput_gib_per_s(final_file_size, total_elapsed_ms));
  artifact_fd.close();
  output.publish();
  return artifact_file.string();
}

template <typename T>
auto serialize_to_layered_hnswlib_from_disk(
  raft::resources const& res,
  const cuvs::neighbors::hnsw::index_params& params,
  const cagra_export_view<T>& index_,
  raft::host_matrix_view<const T, int64_t, raft::row_major> dataset) -> std::string
{
  auto graph_degree_int = static_cast<int>(index_.graph_degree);
  auto hnsw_index = std::make_unique<index_impl<T>>(index_.dim, index_.metric, params.hierarchy);
  auto appr_algo  = std::make_unique<hnswlib::HierarchicalNSW<typename hnsw_dist_t<T>::type>>(
    hnsw_index->get_space(), 1, (graph_degree_int + 1) / 2, params.ef_construction);
  auto storage = make_hnsw_storage_view(*appr_algo);
  return serialize_to_layered_hnswlib_from_disk_raw(res,
                                                    to_raw_export_view(index_),
                                                    dataset.data_handle(),
                                                    dataset.extent(0),
                                                    dataset.extent(1),
                                                    sizeof(T),
                                                    layered_dtype_code<T>(),
                                                    storage,
                                                    &all_neighbors_graph_raw_adapter<T>);
}

CUVS_HNSW_NOINLINE inline void serialize_to_hnswlib_batched_raw(
  raft::resources const& res,
  std::ostream& os_raw,
  const cuvs::neighbors::hnsw::index_params& params,
  int64_t n_rows,
  int64_t dim,
  int graph_degree_int,
  cuvs::distance::DistanceType metric,
  size_t elem_size,
  const hnsw_storage_view& storage,
  all_neighbors_raw_fn compute_neighbors,
  raw_batch_reader_ref read_batch)
{
  using IdxT = uint32_t;
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("cagra::serialize");

  auto start_time = std::chrono::system_clock::now();

  cuvs::util::buffered_ofstream os(&os_raw, 1 << 20 /*1MB*/);

  RAFT_EXPECTS(params.hierarchy != HnswHierarchy::CPU,
               "Disk serialization not supported for CPU hierarchy.");

  RAFT_LOG_INFO("Saving CAGRA index to hnswlib format, size %zu, dim %zu, graph_degree %zu",
                static_cast<size_t>(n_rows),
                static_cast<size_t>(dim),
                static_cast<size_t>(graph_degree_int));

  const size_t data_row_bytes = static_cast<size_t>(dim) * elem_size;
  const size_t row_size_bytes = graph_degree_int * sizeof(IdxT) + data_row_bytes + sizeof(uint32_t);
  const size_t target_batch_bytes = 64 * 1024 * 1024;
  const size_t batch_size         = std::max<size_t>(1, target_batch_bytes / row_size_bytes);

  RAFT_LOG_DEBUG("Using batch size %zu rows (~%.2f MiB/batch)",
                 batch_size,
                 (batch_size * row_size_bytes) / (1024.0 * 1024.0));

  auto graph_buffer = raft::make_host_matrix<IdxT, int64_t>(batch_size, graph_degree_int);
  auto dataset_buffer =
    raft::make_host_matrix<uint8_t, int64_t>(batch_size, static_cast<int64_t>(data_row_bytes));
  auto label_buffer = raft::make_host_vector<uint32_t, int64_t>(batch_size);

  int odd_graph_degree  = graph_degree_int % 2;
  bool create_hierarchy = params.hierarchy != HnswHierarchy::NONE;

  hnsw_level_plan hierarchy{res};
  if (create_hierarchy) {
    RAFT_LOG_INFO("Sort points by levels");
    hierarchy = make_random_hnsw_level_plan_raw(res, n_rows, storage, "Level ");
  }
  const auto& hist               = hierarchy.hist;
  const auto& row_ids_by_level   = hierarchy.row_ids_by_level;
  const auto& position_by_row_id = hierarchy.position_by_row_id;
  const auto& levels             = hierarchy.levels;
  const auto& offsets            = hierarchy.offsets;

  *storage.enterpoint_node = create_hierarchy ? row_ids_by_level(row_ids_by_level.size() - 1)
                                              : static_cast<size_t>(n_rows / 2);
  *storage.maxlevel        = create_hierarchy ? hierarchy.max_level() : 1;

  size_t offset_level0         = storage.offset_level0;
  size_t num_elements          = static_cast<size_t>(n_rows);
  size_t size_data_per_element = storage.size_data_per_element;
  size_t label_offset          = storage.label_offset;
  size_t offset_data           = storage.offset_data;
  int maxlevel                 = *storage.maxlevel;
  int enterpoint_node          = static_cast<int>(*storage.enterpoint_node);
  size_t maxM                  = storage.maxM;
  size_t maxM0                 = storage.maxM0;
  size_t M                     = storage.M;
  double mult                  = storage.mult;
  size_t ef_construction       = storage.ef_construction;

  os.write(reinterpret_cast<char*>(&offset_level0), sizeof(std::size_t));
  os.write(reinterpret_cast<char*>(&num_elements), sizeof(std::size_t));
  os.write(reinterpret_cast<char*>(&num_elements), sizeof(std::size_t));
  os.write(reinterpret_cast<char*>(&size_data_per_element), sizeof(std::size_t));
  os.write(reinterpret_cast<char*>(&label_offset), sizeof(std::size_t));
  os.write(reinterpret_cast<char*>(&offset_data), sizeof(std::size_t));
  os.write(reinterpret_cast<char*>(&maxlevel), sizeof(int));
  os.write(reinterpret_cast<char*>(&enterpoint_node), sizeof(int));
  os.write(reinterpret_cast<char*>(&maxM), sizeof(std::size_t));
  os.write(reinterpret_cast<char*>(&maxM0), sizeof(std::size_t));
  os.write(reinterpret_cast<char*>(&M), sizeof(std::size_t));
  os.write(reinterpret_cast<char*>(&mult), sizeof(double));
  os.write(reinterpret_cast<char*>(&ef_construction), sizeof(std::size_t));

  auto host_query_set = raft::make_host_matrix<uint8_t, int64_t>(
    create_hierarchy ? n_rows - hist[0] : 0, static_cast<int64_t>(data_row_bytes));

  int64_t d_report_offset    = n_rows / 10;
  int64_t next_report_offset = d_report_offset;
  auto start_clock           = std::chrono::system_clock::now();

  RAFT_EXPECTS(
    size_data_per_element == data_row_bytes + maxM0 * sizeof(IdxT) + sizeof(int) + sizeof(size_t),
    "Size data per element mismatch");

  RAFT_LOG_INFO("Writing base level");
  size_t bytes_written = 0;
  float GiB            = 1 << 30;
  IdxT zero            = 0;

  for (int64_t batch_start = 0; batch_start < n_rows; batch_start += batch_size) {
    const int64_t current_batch_size = std::min<int64_t>(batch_size, n_rows - batch_start);

    read_batch(batch_start,
               current_batch_size,
               graph_buffer.view(),
               dataset_buffer.view(),
               label_buffer.view());

    for (int64_t batch_idx = 0; batch_idx < current_batch_size; batch_idx++) {
      const int64_t i = batch_start + batch_idx;

      const IdxT* graph_row = &graph_buffer(batch_idx, 0);
      int actual_degree_int = graph_degree_int;
      for (int gj = 0; gj < graph_degree_int; gj++) {
        if (graph_row[gj] == cuvs::neighbors::cagra::kInvalidNeighbor<IdxT>) {
          actual_degree_int = gj;
          break;
        }
      }
      os.write(reinterpret_cast<char*>(&actual_degree_int), sizeof(int));
      os.write(reinterpret_cast<const char*>(graph_row), sizeof(IdxT) * graph_degree_int);

      if (odd_graph_degree) {
        RAFT_EXPECTS(odd_graph_degree == static_cast<int>(maxM0) - graph_degree_int,
                     "Odd graph degree mismatch");
        os.write(reinterpret_cast<char*>(&zero), sizeof(IdxT));
      }

      const uint8_t* data_row = &dataset_buffer(batch_idx, 0);
      os.write(reinterpret_cast<const char*>(data_row), data_row_bytes);

      if (create_hierarchy && levels(i) > 0) {
        std::memcpy(&host_query_set(position_by_row_id(i) - hist[0], 0), data_row, data_row_bytes);
      }

      auto label = static_cast<size_t>(label_buffer(batch_idx));
      os.write(reinterpret_cast<char*>(&label), sizeof(std::size_t));

      bytes_written += size_data_per_element;

      const auto end_clock = std::chrono::system_clock::now();
      if (i > next_report_offset) {
        next_report_offset += d_report_offset;
        const auto time =
          std::chrono::duration_cast<std::chrono::microseconds>(end_clock - start_clock).count() *
          1e-6;
        float throughput      = bytes_written / GiB / time;
        float rows_throughput = i / time;
        float ETA             = (n_rows - i) / rows_throughput;
        RAFT_LOG_INFO(
          "# Writing rows %12lu / %12lu (%3.2f %%), %3.2f GiB/sec, ETA %d:%3.1f, written %3.2f "
          "GiB\r",
          i,
          n_rows,
          i / static_cast<double>(n_rows) * 100,
          throughput,
          int(ETA / 60),
          std::fmod(ETA, 60.0f),
          bytes_written / GiB);
      }
    }
  }

  RAFT_LOG_DEBUG("Completed writing %ld base level rows", n_rows);

  std::vector<raft::host_matrix<IdxT, int64_t>> host_neighbors;
  if (create_hierarchy) {
    for (size_t pt_level = 1; pt_level < hist.size(); pt_level++) {
      auto num_pts       = n_rows - offsets[pt_level - 1];
      auto neighbor_size = num_pts > M ? M : num_pts - 1;
      host_neighbors.emplace_back(raft::make_host_matrix<IdxT, int64_t>(num_pts, neighbor_size));
    }
    for (size_t pt_level = 1; pt_level < hist.size(); pt_level++) {
      RAFT_LOG_INFO("Compute hierarchy neighbors level %zu", pt_level);
      auto removed_rows  = offsets[pt_level - 1] - offsets[0];
      auto neighbor_view = host_neighbors[pt_level - 1].view();
      compute_neighbors(res,
                        host_query_set.data_handle() + removed_rows * data_row_bytes,
                        host_query_set.extent(0) - removed_rows,
                        dim,
                        neighbor_view,
                        metric);
    }
  }

  if (create_hierarchy) {
    RAFT_LOG_INFO("Assemble hierarchy linklists");
    next_report_offset = d_report_offset;
  }
  bytes_written = 0;
  start_clock   = std::chrono::system_clock::now();

  for (int64_t i = 0; i < n_rows; i++) {
    size_t cur_level = create_hierarchy ? levels(i) : 0;
    unsigned int linkListSize =
      create_hierarchy && cur_level > 0 ? storage.size_links_per_element * cur_level : 0;
    os.write(reinterpret_cast<char*>(&linkListSize), sizeof(int));
    bytes_written += sizeof(int);
    if (linkListSize) {
      for (size_t pt_level = 1; pt_level <= cur_level; pt_level++) {
        auto neighbor_view = host_neighbors[pt_level - 1].view();
        auto my_row        = position_by_row_id(i) - offsets[pt_level - 1];

        IdxT* neighbors     = &neighbor_view(my_row, 0);
        unsigned int extent = neighbor_view.extent(1);
        os.write(reinterpret_cast<char*>(&extent), sizeof(int));
        for (unsigned int j = 0; j < extent; j++) {
          const IdxT converted = row_ids_by_level(neighbors[j] + offsets[pt_level - 1]);
          os.write(reinterpret_cast<const char*>(&converted), sizeof(IdxT));
        }
        auto remainder = M - neighbor_view.extent(1);
        for (size_t j = 0; j < remainder; j++) {
          os.write(reinterpret_cast<char*>(&zero), sizeof(IdxT));
        }
        bytes_written += (neighbor_view.extent(1) + remainder) * sizeof(IdxT) + sizeof(int);
        RAFT_EXPECTS(storage.size_links_per_element ==
                       (neighbor_view.extent(1) + remainder) * sizeof(IdxT) + sizeof(int),
                     "Size links per element mismatch");
      }
    }

    const auto end_clock = std::chrono::system_clock::now();
    if (i > next_report_offset) {
      next_report_offset += d_report_offset;
      const auto time =
        std::chrono::duration_cast<std::chrono::microseconds>(end_clock - start_clock).count() *
        1e-6;
      float throughput      = bytes_written / GiB / time;
      float rows_throughput = i / time;
      float ETA             = (n_rows - i) / rows_throughput;
      RAFT_LOG_INFO(
        "# Writing rows %12lu / %12lu (%3.2f %%), %3.2f GiB/sec, ETA %d:%3.1f, written %3.2f GiB\r",
        i,
        n_rows,
        i / static_cast<double>(n_rows) * 100,
        throughput,
        int(ETA / 60),
        std::fmod(ETA, 60.0f),
        bytes_written / GiB);
    }
  }

  os.flush();
  os_raw.flush();
  auto final_pos = os_raw.tellp();
  RAFT_LOG_DEBUG("HNSW file size: %ld bytes", static_cast<int64_t>(final_pos));
  if (!os_raw.good()) { RAFT_LOG_WARN("Output stream is not in good state after serialization"); }

  auto end_time = std::chrono::system_clock::now();
  auto elapsed_time =
    std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time).count();
  RAFT_LOG_INFO("HNSW serialization complete in %ld ms", elapsed_time);
}

CUVS_HNSW_NOINLINE inline void serialize_to_hnswlib_from_disk_raw(
  raft::resources const& res,
  std::ostream& os_raw,
  const cuvs::neighbors::hnsw::index_params& params,
  const cagra_export_view_raw& index_,
  size_t elem_size,
  const hnsw_storage_view& storage,
  all_neighbors_raw_fn compute_neighbors)
{
  using IdxT = uint32_t;
  RAFT_EXPECTS(index_.dataset_fd->has_value() && index_.graph_fd->has_value(),
               "Function only implements serialization from disk.");

  auto n_rows           = index_.size;
  auto dim              = index_.dim;
  auto graph_degree_int = static_cast<int>(index_.graph_degree);

  const auto& graph_fd_opt   = *index_.graph_fd;
  const auto& dataset_fd_opt = *index_.dataset_fd;
  const auto& mapping_fd_opt = *index_.mapping_fd;

  RAFT_EXPECTS(graph_fd_opt.has_value() && graph_fd_opt->is_valid(),
               "Graph file descriptor is not available");
  RAFT_EXPECTS(dataset_fd_opt.has_value() && dataset_fd_opt->is_valid(),
               "Dataset file descriptor is not available");
  RAFT_EXPECTS(mapping_fd_opt.has_value() && mapping_fd_opt->is_valid(),
               "Mapping file descriptor is not available");

  std::string graph_path   = graph_fd_opt->get_path();
  std::string dataset_path = dataset_fd_opt->get_path();
  std::string mapping_path = mapping_fd_opt->get_path();

  RAFT_EXPECTS(!graph_path.empty(), "Unable to get path from graph file descriptor");
  RAFT_EXPECTS(!dataset_path.empty(), "Unable to get path from dataset file descriptor");
  RAFT_EXPECTS(!mapping_path.empty(), "Unable to get path from mapping file descriptor");

  kvikio::FileHandle graph_kv(graph_path, "r");
  kvikio::FileHandle dataset_kv(dataset_path, "r");
  kvikio::FileHandle label_kv(mapping_path, "r");

  size_t graph_header_size = 0;
  size_t graph_n_rows      = 0;
  size_t graph_n_cols      = 0;
  {
    std::ifstream graph_stream(graph_path, std::ios::binary);
    RAFT_EXPECTS(graph_stream.good(), "Failed to open graph file: %s", graph_path.c_str());

    auto header       = raft::numpy_serializer::read_header(graph_stream);
    graph_header_size = static_cast<size_t>(graph_stream.tellg());
    RAFT_EXPECTS(
      header.shape.size() == 2, "Graph file should be 2D, got %zu dimensions", header.shape.size());

    graph_n_rows = header.shape[0];
    graph_n_cols = header.shape[1];
  }

  size_t dataset_header_size = 0;
  size_t dataset_n_rows      = 0;
  size_t dataset_n_cols      = 0;
  {
    std::ifstream dataset_stream(dataset_path, std::ios::binary);
    RAFT_EXPECTS(dataset_stream.good(), "Failed to open dataset file: %s", dataset_path.c_str());

    auto header         = raft::numpy_serializer::read_header(dataset_stream);
    dataset_header_size = static_cast<size_t>(dataset_stream.tellg());
    RAFT_EXPECTS(header.shape.size() == 2,
                 "Dataset file should be 2D, got %zu dimensions",
                 header.shape.size());

    dataset_n_rows = header.shape[0];
    dataset_n_cols = header.shape[1];
  }

  size_t label_header_size = 0;
  size_t label_n_elements  = 0;
  {
    std::ifstream mapping_stream(mapping_path, std::ios::binary);
    RAFT_EXPECTS(mapping_stream.good(), "Failed to open mapping file: %s", mapping_path.c_str());

    auto header       = raft::numpy_serializer::read_header(mapping_stream);
    label_header_size = static_cast<size_t>(mapping_stream.tellg());
    RAFT_EXPECTS(header.shape.size() == 1,
                 "Mapping file should be 1D, got %zu dimensions",
                 header.shape.size());

    label_n_elements = header.shape[0];
  }

  RAFT_EXPECTS(graph_n_rows == static_cast<size_t>(n_rows),
               "Graph rows (%zu) != index size (%zu)",
               graph_n_rows,
               static_cast<size_t>(n_rows));
  RAFT_EXPECTS(dataset_n_rows == static_cast<size_t>(n_rows),
               "Dataset rows (%zu) != index size (%zu)",
               dataset_n_rows,
               static_cast<size_t>(n_rows));
  RAFT_EXPECTS(label_n_elements == static_cast<size_t>(n_rows),
               "Label elements (%zu) != index size (%zu)",
               label_n_elements,
               static_cast<size_t>(n_rows));
  RAFT_EXPECTS(graph_n_cols == static_cast<size_t>(graph_degree_int),
               "Graph cols (%zu) != graph degree (%d)",
               graph_n_cols,
               graph_degree_int);
  RAFT_EXPECTS(dataset_n_cols == static_cast<size_t>(dim),
               "Dataset cols (%zu) != dimensions (%zu)",
               dataset_n_cols,
               static_cast<size_t>(dim));

  auto read_batch = [&](int64_t start_row,
                        int64_t rows_to_read,
                        raft::host_matrix_view<IdxT, int64_t, raft::row_major> graph_buf,
                        raft::host_matrix_view<uint8_t, int64_t, raft::row_major> dataset_buf,
                        raft::host_vector_view<uint32_t, int64_t> label_buf) {
    RAFT_EXPECTS(start_row >= 0 && rows_to_read >= 0,
                 "Batch start row and row count must be non-negative");
    const size_t row          = static_cast<size_t>(start_row);
    const size_t rows         = static_cast<size_t>(rows_to_read);
    const size_t graph_degree = static_cast<size_t>(graph_degree_int);
    const size_t dim_bytes    = static_cast<size_t>(dim) * elem_size;

    const size_t graph_bytes   = rows * graph_degree * sizeof(IdxT);
    const size_t dataset_bytes = rows * dim_bytes;
    const size_t label_bytes   = rows * sizeof(uint32_t);

    const size_t graph_offset   = graph_header_size + row * graph_degree * sizeof(IdxT);
    const size_t dataset_offset = dataset_header_size + row * dim_bytes;
    const size_t label_offset   = label_header_size + row * sizeof(uint32_t);

    auto graph_future = graph_kv.pread(graph_buf.data_handle(), graph_bytes, graph_offset);
    auto dataset_future =
      dataset_kv.pread(dataset_buf.data_handle(), dataset_bytes, dataset_offset);
    auto label_future = label_kv.pread(label_buf.data_handle(), label_bytes, label_offset);

    std::exception_ptr read_error;
    auto drain = [&read_error](auto& fut) -> size_t {
      try {
        return fut.get();
      } catch (...) {
        if (!read_error) { read_error = std::current_exception(); }
        return 0;
      }
    };
    const size_t graph_read   = drain(graph_future);
    const size_t dataset_read = drain(dataset_future);
    const size_t label_read   = drain(label_future);
    if (read_error) { std::rethrow_exception(read_error); }
    RAFT_EXPECTS(graph_read == graph_bytes,
                 "Short graph read at row %ld: expected %zu, got %zu",
                 start_row,
                 graph_bytes,
                 graph_read);
    RAFT_EXPECTS(dataset_read == dataset_bytes,
                 "Short dataset read at row %ld: expected %zu, got %zu",
                 start_row,
                 dataset_bytes,
                 dataset_read);
    RAFT_EXPECTS(label_read == label_bytes,
                 "Short label read at row %ld: expected %zu, got %zu",
                 start_row,
                 label_bytes,
                 label_read);
  };

  serialize_to_hnswlib_batched_raw(res,
                                   os_raw,
                                   params,
                                   n_rows,
                                   dim,
                                   graph_degree_int,
                                   index_.metric,
                                   elem_size,
                                   storage,
                                   compute_neighbors,
                                   raw_batch_reader_ref::from(read_batch));
}

template <typename T>
void serialize_to_hnswlib_from_disk(raft::resources const& res,
                                    std::ostream& os_raw,
                                    const cuvs::neighbors::hnsw::index_params& params,
                                    cagra_export_view<T> const& index_)
{
  auto graph_degree_int = static_cast<int>(index_.graph_degree);
  auto hnsw_index = std::make_unique<index_impl<T>>(index_.dim, index_.metric, params.hierarchy);
  auto appr_algo  = std::make_unique<hnswlib::HierarchicalNSW<typename hnsw_dist_t<T>::type>>(
    hnsw_index->get_space(), 1, (graph_degree_int + 1) / 2, params.ef_construction);
  auto storage = make_hnsw_storage_view(*appr_algo);
  serialize_to_hnswlib_from_disk_raw(res,
                                     os_raw,
                                     params,
                                     to_raw_export_view(index_),
                                     sizeof(T),
                                     storage,
                                     &all_neighbors_graph_raw_adapter<T>);
}

CUVS_HNSW_NOINLINE inline void serialize_to_hnswlib_from_inmem_raw(
  raft::resources const& res,
  std::ostream& os_raw,
  const cuvs::neighbors::hnsw::index_params& params,
  const cagra_export_view_raw& index_,
  const void* host_dataset_data,
  int64_t host_dataset_rows,
  int64_t host_dataset_cols,
  size_t elem_size,
  const hnsw_storage_view& storage,
  all_neighbors_raw_fn compute_neighbors)
{
  using IdxT  = uint32_t;
  auto stream = raft::resource::get_cuda_stream(res);
  [[maybe_unused]] auto num_threads =
    params.num_threads == 0 ? cuvs::core::omp::get_max_threads() : params.num_threads;

  const uint8_t* source_dataset = nullptr;
  int64_t n_rows, dim, source_stride;
  bool device_dataset;
  if (host_dataset_data != nullptr) {
    n_rows         = host_dataset_rows;
    dim            = host_dataset_cols;
    device_dataset = false;
    source_dataset = static_cast<const uint8_t*>(host_dataset_data);
    source_stride  = dim;
  } else if (index_.is_host_index) {
    RAFT_FAIL("serialize_to_hnswlib_from_inmem requires dataset for host CAGRA index");
  } else if (index_.device_dataset_data != nullptr) {
    n_rows         = index_.device_dataset_rows;
    dim            = index_.device_dataset_dim;
    device_dataset = true;
    source_dataset = static_cast<const uint8_t*>(index_.device_dataset_data);
    source_stride  = index_.device_dataset_stride;
  } else {
    RAFT_FAIL("serialize_to_hnswlib_from_inmem: No dataset provided");
  }

  const int64_t degree       = index_.graph_cols;
  const int graph_degree_int = static_cast<int>(degree);
  RAFT_EXPECTS(index_.graph_rows == n_rows,
               "Graph rows (%zu) != dataset rows (%zu)",
               static_cast<size_t>(index_.graph_rows),
               static_cast<size_t>(n_rows));

  const IdxT* graph_ptr = index_.graph_data;
  cudaPointerAttributes attr;
  RAFT_CUDA_TRY(cudaPointerGetAttributes(&attr, graph_ptr));
  bool graph_host_accessible = false;
  if (attr.type == cudaMemoryTypeUnregistered) {
    graph_host_accessible = true;
  } else if (attr.hostPointer != nullptr) {
    graph_ptr             = static_cast<const IdxT*>(attr.hostPointer);
    graph_host_accessible = true;
  }

  const size_t dim_bytes    = static_cast<size_t>(dim) * elem_size;
  const size_t stride_bytes = static_cast<size_t>(source_stride) * elem_size;

  auto read_batch = [&](int64_t start_row,
                        int64_t rows_to_read,
                        raft::host_matrix_view<IdxT, int64_t, raft::row_major> graph_buf,
                        raft::host_matrix_view<uint8_t, int64_t, raft::row_major> dataset_buf,
                        raft::host_vector_view<uint32_t, int64_t> label_buf) {
    // graph rows
    [[maybe_unused]] const int nt_batch =
      hnsw_omp_threads_for_rows(rows_to_read, params.num_threads);
    if (graph_host_accessible) {
#pragma omp parallel for if (nt_batch > 1) num_threads(nt_batch)
      for (int64_t r = 0; r < rows_to_read; r++) {
        std::copy(graph_ptr + (start_row + r) * degree,
                  graph_ptr + (start_row + r + 1) * degree,
                  &graph_buf(r, 0));
      }
    } else {
      raft::copy_matrix(graph_buf.data_handle(),
                        degree,
                        graph_ptr + start_row * degree,
                        degree,
                        degree,
                        rows_to_read,
                        stream);
      raft::resource::sync_stream(res);
    }

    if (!device_dataset) {
#pragma omp parallel for if (nt_batch > 1) num_threads(nt_batch)
      for (int64_t r = 0; r < rows_to_read; r++) {
        std::memcpy(&dataset_buf(r, 0),
                    source_dataset + static_cast<size_t>(start_row + r) * stride_bytes,
                    dim_bytes);
      }
    } else {
      raft::copy_matrix(dataset_buf.data_handle(),
                        dim_bytes,
                        source_dataset + static_cast<size_t>(start_row) * stride_bytes,
                        stride_bytes,
                        dim_bytes,
                        rows_to_read,
                        stream);
      raft::resource::sync_stream(res);
    }

    std::iota(label_buf.data_handle(),
              label_buf.data_handle() + rows_to_read,
              static_cast<uint32_t>(start_row));
  };

  serialize_to_hnswlib_batched_raw(res,
                                   os_raw,
                                   params,
                                   n_rows,
                                   dim,
                                   graph_degree_int,
                                   index_.metric,
                                   elem_size,
                                   storage,
                                   compute_neighbors,
                                   raw_batch_reader_ref::from(read_batch));
}

template <typename T>
void serialize_to_hnswlib_from_inmem(
  raft::resources const& res,
  std::ostream& os_raw,
  const cuvs::neighbors::hnsw::index_params& params,
  cagra_export_view<T> const& index_,
  std::optional<raft::host_matrix_view<const T, int64_t, raft::row_major>> dataset)
{
  int64_t dim = dataset.has_value() ? dataset->extent(1) : index_.device_dataset_dim;
  if (dim == 0) { dim = index_.dim; }
  auto graph_degree_int = static_cast<int>(index_.graph_cols);
  auto hnsw_index       = std::make_unique<index_impl<T>>(dim, index_.metric, params.hierarchy);
  auto appr_algo        = std::make_unique<hnswlib::HierarchicalNSW<typename hnsw_dist_t<T>::type>>(
    hnsw_index->get_space(), 1, (graph_degree_int + 1) / 2, params.ef_construction);
  auto storage = make_hnsw_storage_view(*appr_algo);
  serialize_to_hnswlib_from_inmem_raw(res,
                                      os_raw,
                                      params,
                                      to_raw_export_view(index_),
                                      dataset ? dataset->data_handle() : nullptr,
                                      dataset ? dataset->extent(0) : 0,
                                      dataset ? dataset->extent(1) : 0,
                                      sizeof(T),
                                      storage,
                                      &all_neighbors_graph_raw_adapter<T>);
}

CUVS_HNSW_NOINLINE inline void populate_from_cagra_gpu_raw(raft::resources const& res,
                                                           const index_params& params,
                                                           const cagra_export_view_raw& cagra_index,
                                                           const void* source_dataset_void,
                                                           int64_t n_rows,
                                                           int64_t dim,
                                                           int64_t source_stride,
                                                           bool device_copy,
                                                           size_t elem_size,
                                                           const hnsw_storage_view& storage,
                                                           all_neighbors_raw_fn compute_neighbors)
{
  auto num_threads =
    params.num_threads == 0 ? cuvs::core::omp::get_max_threads() : params.num_threads;
  auto& levels              = *storage.element_levels;
  const size_t stride_bytes = static_cast<size_t>(source_stride) * elem_size;
  const size_t dim_bytes    = static_cast<size_t>(dim) * elem_size;
  const auto* source_bytes  = static_cast<const uint8_t*>(source_dataset_void);

  {
    common::nvtx::range<common::nvtx::domain::cuvs> block_scope(
      "parallel::initialize_data<%s>(%d threads)", device_copy ? "device" : "host", num_threads);
    const int64_t max_batch_size =
      device_copy
        ? std::max<int64_t>(
            1,
            std::min<int64_t>(n_rows,
                              raft::div_rounding_up_safe<int64_t>(64 * 1024 * 1024, stride_bytes)))
        : n_rows;
    auto n_batches   = raft::div_rounding_up_safe<int64_t>(n_rows, max_batch_size);
    uint8_t* bufs[2] = {nullptr, nullptr};
    std::optional<raft::pinned_matrix<uint8_t, int64_t>> bufs_storage = std::nullopt;
    if (device_copy) {
      const int64_t n_bufs = n_batches > 1 ? 2 : 1;
      bufs_storage.emplace(std::move(raft::make_pinned_matrix<uint8_t, int64_t>(
        res, max_batch_size * n_bufs, static_cast<int64_t>(stride_bytes))));
      bufs[0] = bufs_storage->data_handle();
      bufs[1] = n_bufs > 1 ? bufs[0] + max_batch_size * stride_bytes : bufs[0];
    }
    for (int64_t batch_i = -1; batch_i < n_batches; batch_i++) {
      if (device_copy) {
        if (batch_i >= 0) { raft::resource::sync_stream(res); }
        auto next_batch_i = batch_i + 1;
        if (next_batch_i < n_batches) {
          auto offset     = next_batch_i * max_batch_size;
          auto batch_size = std::min(max_batch_size, n_rows - offset);
          raft::copy(res,
                     raft::make_host_vector_view(bufs[next_batch_i % 2], batch_size * stride_bytes),
                     raft::make_device_vector_view(source_bytes + offset * stride_bytes,
                                                   batch_size * stride_bytes));
        }
      }
      if (batch_i < 0) { continue; }
      const auto i0                   = batch_i * max_batch_size;
      const auto i1                   = std::min(i0 + max_batch_size, n_rows);
      [[maybe_unused]] const int nt_b = hnsw_omp_threads_for_rows(i1 - i0, params.num_threads);
#pragma omp parallel for if (nt_b > 1) num_threads(nt_b)
      for (int64_t i = i0; i < i1; i++) {
        memset(storage.get_linklist0(i), 0, storage.size_links_level0);
        const auto* source_ptr = device_copy ? bufs[batch_i % 2] + (i - i0) * stride_bytes
                                             : source_bytes + i * stride_bytes;
        memcpy(storage.get_data_by_internal_id(i), source_ptr, storage.data_size);
        *storage.get_external_label_ptr(i) = static_cast<hnswlib::labeltype>(i);
        int32_t curlevel = storage.get_random_level(storage.rng_ctx, storage.mult);
        levels[i]        = curlevel;
        if (curlevel) {
          storage.link_lists[i] = (char*)malloc(storage.size_links_per_element * curlevel + 1);
          if (storage.link_lists[i] == nullptr)
            throw std::runtime_error("Not enough memory: addPoint failed to allocate linklist");
          memset(storage.link_lists[i], 0, storage.size_links_per_element * curlevel + 1);
        }
      }
    }
  }

  std::vector<size_t> hist;
  std::vector<size_t> order(n_rows);
  for (int64_t i = 0; i < n_rows; i++) {
    auto pt_level = levels[i];
    while (pt_level >= static_cast<int32_t>(hist.size()))
      hist.push_back(0);
    hist[pt_level]++;
  }

  std::vector<size_t> offsets(hist.size() + 1, 0);
  for (size_t i = 0; i < hist.size() - 1; i++) {
    offsets[i + 1] = offsets[i] + hist[i];
  }

  for (int64_t i = 0; i < n_rows; i++) {
    auto pt_level              = levels[i];
    order[offsets[pt_level]++] = i;
  }

  *storage.enterpoint_node = order.back();
  *storage.maxlevel        = hist.size() - 1;

  for (size_t pt_level = hist.size() - 1; pt_level >= 1; pt_level--) {
    common::nvtx::range<common::nvtx::domain::cuvs> level_scope("level %zu", pt_level);
    auto start_idx = offsets[pt_level - 1];
    auto end_idx   = offsets[hist.size() - 1];
    auto num_pts   = end_idx - start_idx;
    if (num_pts <= 1) { continue; }

    const int64_t knn_degree = std::min<int64_t>(storage.maxM0, num_pts - 1);
    const int64_t out_degree = std::min<int64_t>(storage.maxM, knn_degree);

    // gather points from dataset to form query set on host
    auto host_query_set =
      raft::make_host_matrix<uint8_t, int64_t>(num_pts, static_cast<int64_t>(dim_bytes));
    // TODO: Use `raft::matrix::gather` when available as a public API
    // Issue: https://github.com/NVIDIA/raft/issues/2572
    [[maybe_unused]] const int nt_lvl =
      hnsw_omp_threads_for_rows(static_cast<int64_t>(num_pts), params.num_threads);
#pragma omp parallel for if (nt_lvl > 1) num_threads(nt_lvl)
    for (auto i = start_idx; i < end_idx; i++) {
      auto pt_id = order[i];
      auto* src  = storage.get_data_by_internal_id(pt_id);
      std::memcpy(&host_query_set(i - start_idx, 0), src, dim_bytes);
    }

    auto host_neighbors = raft::make_host_matrix<uint32_t, int64_t>(num_pts, out_degree);
    if (knn_degree > out_degree) {
      auto host_knn = raft::make_host_matrix<uint32_t, int64_t>(num_pts, knn_degree);
      compute_neighbors(
        res, host_query_set.data_handle(), num_pts, dim, host_knn.view(), cagra_index.metric);
      cuvs::neighbors::cagra::helpers::optimize(res, host_knn.view(), host_neighbors.view());
    } else {
      compute_neighbors(
        res, host_query_set.data_handle(), num_pts, dim, host_neighbors.view(), cagra_index.metric);
    }

    {
      common::nvtx::range<common::nvtx::domain::cuvs> copy_scope(
        "get_linklist(%zu, %zu)", start_idx, end_idx);
      // add points to the HNSW index upper layers
#pragma omp parallel for if (nt_lvl > 1) num_threads(nt_lvl)
      for (auto i = start_idx; i < end_idx; i++) {
        auto pt_id  = order[i];
        auto ll_cur = storage.get_linklist(pt_id, pt_level);
        storage.set_list_count(ll_cur, host_neighbors.extent(1));
        auto* data     = (uint32_t*)(ll_cur + 1);
        auto neighbors = &host_neighbors(i - start_idx, 0);
        for (auto j = 0; j < host_neighbors.extent(1); j++) {
          data[j] = order[neighbors[j] + start_idx];
        }
      }
    }
  }

  auto graph_ptr = cagra_index.graph_data;
  cudaPointerAttributes attr;
  RAFT_CUDA_TRY(cudaPointerGetAttributes(&attr, graph_ptr));
  bool is_host_accessible = false;
  int64_t degree          = cagra_index.graph_cols;
  if (attr.type == cudaMemoryTypeUnregistered) {
    is_host_accessible = true;
  } else if (attr.hostPointer != nullptr) {
    graph_ptr          = static_cast<uint32_t*>(attr.hostPointer);
    is_host_accessible = true;
  }

  // copy cagra graph to hnswlib base layer
  [[maybe_unused]] const int nt_base = hnsw_omp_threads_for_rows(n_rows, params.num_threads);
  if (is_host_accessible) {
    common::nvtx::range<common::nvtx::domain::cuvs> copy_scope("get_linklist0<host>");
#pragma omp parallel for if (nt_base > 1) num_threads(nt_base)
    for (int64_t i = 0; i < n_rows; i++) {
      auto ll_i            = storage.get_linklist0(i);
      auto* data           = (uint32_t*)(ll_i + 1);
      int64_t actual_count = 0;
      for (int64_t j = 0; j < degree; j++) {
        auto neighbor_id = graph_ptr[i * degree + j];
        if (neighbor_id == cuvs::neighbors::cagra::kInvalidNeighbor<uint32_t>) { break; }
        data[actual_count] = neighbor_id;
        actual_count++;
      }
      storage.set_list_count(ll_i, actual_count);
    }
  } else {
    common::nvtx::range<common::nvtx::domain::cuvs> copy_scope("get_linklist0<device>");
    RAFT_CUDA_TRY(cudaMemcpy2DAsync(storage.get_linklist0(0) + 1,
                                    storage.size_data_per_element,
                                    graph_ptr,
                                    degree * sizeof(uint32_t),
                                    degree * sizeof(uint32_t),
                                    n_rows,
                                    cudaMemcpyDefault,
                                    raft::resource::get_cuda_stream(res).get()));
    raft::resource::sync_stream(res);
#pragma omp parallel for if (nt_base > 1) num_threads(nt_base)
    for (int64_t i = 0; i < n_rows; i++) {
      auto ll_i            = storage.get_linklist0(i);
      auto* data           = (uint32_t*)(ll_i + 1);
      int64_t actual_count = degree;
      for (int64_t j = 0; j < degree; j++) {
        if (data[j] == cuvs::neighbors::cagra::kInvalidNeighbor<uint32_t>) {
          actual_count = j;
          break;
        }
      }
      storage.set_list_count(ll_i, actual_count);
    }
  }
}

template <typename T>
CUVS_HNSW_NOINLINE std::unique_ptr<index<T>> from_cagra_gpu(
  raft::resources const& res,
  const index_params& params,
  cagra_export_view<T> const& cagra_index,
  std::optional<raft::host_matrix_view<const T, int64_t, raft::row_major>> dataset)
{
  common::nvtx::range<common::nvtx::domain::cuvs> fun_scope("hnsw::from_cagra<GPU>");

  const void* source_dataset = nullptr;
  int64_t n_rows, dim, source_stride;
  bool device_copy;
  if (dataset.has_value()) {
    n_rows         = dataset->extent(0);
    dim            = dataset->extent(1);
    device_copy    = false;
    source_dataset = dataset->data_handle();
    source_stride  = dim;
  } else if (cagra_index.is_host_index) {
    RAFT_FAIL("hnsw::from_cagra<GPU> requires dataset for host CAGRA index");
  } else if (cagra_index.device_dataset_data != nullptr) {
    n_rows         = cagra_index.device_dataset_rows;
    dim            = cagra_index.device_dataset_dim;
    device_copy    = true;
    source_dataset = cagra_index.device_dataset_data;
    source_stride  = cagra_index.device_dataset_stride;
  } else {
    RAFT_FAIL("hnsw::from_cagra<GPU>: No dataset provided");
  }

  auto hnsw_index = std::make_unique<index_impl<T>>(dim, cagra_index.metric, HnswHierarchy::GPU);
  auto appr_algo  = std::make_unique<hnswlib::HierarchicalNSW<typename hnsw_dist_t<T>::type>>(
    hnsw_index->get_space(), n_rows, (cagra_index.graph_cols + 1) / 2, params.ef_construction);
  appr_algo->cur_element_count = n_rows;

  auto storage = make_hnsw_storage_view(*appr_algo);
  populate_from_cagra_gpu_raw(res,
                              params,
                              to_raw_export_view(cagra_index),
                              source_dataset,
                              n_rows,
                              dim,
                              source_stride,
                              device_copy,
                              sizeof(T),
                              storage,
                              &all_neighbors_graph_raw_adapter<T>);

  hnsw_index->set_index(std::move(appr_algo));
  return hnsw_index;
}

inline std::pair<size_t, size_t> get_available_memory(
  std::optional<double> max_host_memory_gb = std::nullopt,
  std::optional<double> max_gpu_memory_gb  = std::nullopt)
{
  size_t available_host_memory = cuvs::util::get_free_host_memory();
  if (max_host_memory_gb.has_value() && max_host_memory_gb.value() > 0) {
    const auto configured_host_memory =
      static_cast<size_t>(max_host_memory_gb.value() * (1ULL << 30));
    if (available_host_memory < configured_host_memory) {
      RAFT_LOG_WARN(
        "ACE: Actual host memory (%.2f GiB) is less than configured limit (%.2f GiB). Using "
        "actual host memory.",
        static_cast<double>(available_host_memory) / (1ULL << 30),
        max_host_memory_gb.value());
    } else {
      available_host_memory = configured_host_memory;
      RAFT_LOG_INFO("ACE: Using overridden host memory limit: %.2f GiB",
                    max_host_memory_gb.value());
    }
  }
  // Note: We use total device memory rather than free memory because RMM pools
  // and other allocators may report artificially low free memory. The assumption
  // is that the full device memory will be available for the build operation.
  size_t available_device_memory = rmm::available_device_memory().second;
  if (max_gpu_memory_gb.has_value() && max_gpu_memory_gb.value() > 0) {
    available_device_memory = static_cast<size_t>(max_gpu_memory_gb.value() * (1ULL << 30));
    RAFT_LOG_INFO("ACE: Using overridden GPU memory limit: %.2f GiB", max_gpu_memory_gb.value());
  }
  return std::make_pair(available_host_memory, available_device_memory);
}

inline void validate_output_format(const index_params& params)
{
  switch (params.output_format) {
    case HnswOutputFormat::HNSWLIB: return;
    case HnswOutputFormat::GRAPH_ONLY:
      RAFT_EXPECTS(params.hierarchy == HnswHierarchy::GPU,
                   "GRAPH_ONLY requires HnswHierarchy::GPU");
      return;
  }
  RAFT_FAIL("Unsupported HNSW output format");
}

CUVS_HNSW_NOINLINE inline std::string validate_disk_cagra_index_directory(
  const std::optional<cuvs::util::file_descriptor>& graph_fd)
{
  RAFT_EXPECTS(graph_fd.has_value() && graph_fd->is_valid(),
               "Graph file descriptor is not available for disk-backed index");

  std::string graph_path = graph_fd->get_path();
  RAFT_EXPECTS(!graph_path.empty(), "Unable to get path from graph file descriptor");

  std::string index_directory = std::filesystem::path(graph_path).parent_path().string();
  RAFT_EXPECTS(
    std::filesystem::exists(index_directory) && std::filesystem::is_directory(index_directory),
    "Directory '%s' does not exist",
    index_directory.c_str());
  return index_directory;
}

CUVS_HNSW_NOINLINE inline std::optional<std::string> maybe_prepare_hnsw_spill_filename(
  const index_params& params, int64_t n_rows, int graph_degree_int, size_t size_data_per_element)
{
  size_t per_element = size_data_per_element;
  per_element += sizeof(void*) + sizeof(int) + sizeof(std::mutex);
  per_element += 56;
  if (params.hierarchy != HnswHierarchy::NONE) {
    int m_used = std::max(2, (graph_degree_int + 1) / 2);
    size_t size_links_per_element =
      static_cast<size_t>(m_used) * sizeof(uint32_t) + sizeof(uint32_t);
    per_element +=
      static_cast<size_t>(size_links_per_element / std::log(static_cast<double>(m_used)));
  }
  size_t required_host = static_cast<size_t>(n_rows) * per_element;

  std::optional<double> max_host_memory_gb = std::nullopt;
  if (std::holds_alternative<graph_build_params::ace_params>(params.graph_build_params)) {
    const auto& ace = std::get<graph_build_params::ace_params>(params.graph_build_params);
    if (ace.max_host_memory_gb > 0) { max_host_memory_gb = ace.max_host_memory_gb; }
  }
  size_t available_host = get_available_memory(max_host_memory_gb).first;

  RAFT_LOG_INFO("hnsw::from_cagra - in-memory HNSW requires ~%4.1f GB host mem, available %4.1f GB",
                required_host / 1e9,
                available_host / 1e9);

  if (required_host < available_host) { return std::nullopt; }

  RAFT_LOG_INFO("Not enough host memory for in-memory HNSW. Spilling HNSW index to disk.");
  std::string index_directory;
  if (std::holds_alternative<graph_build_params::ace_params>(params.graph_build_params)) {
    const auto& ace = std::get<graph_build_params::ace_params>(params.graph_build_params);
    if (!ace.build_dir.empty()) { index_directory = ace.build_dir; }
  }
  if (index_directory.empty()) {
    std::random_device rd;
    std::mt19937_64 gen(rd());
    std::filesystem::path candidate;
    do {
      candidate = std::filesystem::temp_directory_path() / ("cuvs_hnsw_" + std::to_string(gen()));
    } while (std::filesystem::exists(candidate));
    index_directory = candidate.string();
  }
  std::filesystem::create_directories(index_directory);
  RAFT_EXPECTS(
    std::filesystem::exists(index_directory) && std::filesystem::is_directory(index_directory),
    "Directory '%s' does not exist",
    index_directory.c_str());

  return (std::filesystem::path(index_directory) / "hnsw_index.bin").string();
}

template <typename T>
CUVS_HNSW_NOINLINE std::unique_ptr<index<T>> from_cagra_impl(
  raft::resources const& res,
  const index_params& params,
  cagra_export_view<T> const& cagra_index,
  std::optional<raft::host_matrix_view<const T, int64_t, raft::row_major>> dataset,
  const void* raw_cagra_index,
  void (*serialize_none_fn)(
    raft::resources const&,
    const std::string&,
    const void*,
    std::optional<raft::host_matrix_view<const T, int64_t, raft::row_major>>))
{
  validate_output_format(params);

  if (cagra_index.is_host_index) {
    if (!cagra_index.dataset_fd->has_value() && !dataset.has_value()) {
      RAFT_FAIL("hnsw::from_cagra requires dataset for host CAGRA index");
    }
  }

  if (cagra_index.dataset_fd->has_value() && cagra_index.graph_fd->has_value()) {
    std::string index_directory = validate_disk_cagra_index_directory(*cagra_index.graph_fd);
    if (params.output_format == HnswOutputFormat::GRAPH_ONLY) {
      RAFT_EXPECTS(dataset.has_value(),
                   "Layered HNSW serialization requires the original-order dataset.");
      auto artifact_path =
        serialize_to_layered_hnswlib_from_disk<T>(res, params, cagra_index, dataset.value());

      auto hnsw_index = std::make_unique<index_impl<T>>(
        cagra_index.dim, cagra_index.metric, params.hierarchy, params.output_format);
      hnsw_index->set_file_descriptor(cuvs::util::file_descriptor(artifact_path, O_RDONLY));
      return hnsw_index;
    }

    std::string index_filename =
      (std::filesystem::path(index_directory) / "hnsw_index.bin").string();
    exclusive_hnsw_output_file output(index_filename);

    serialize_to_hnswlib_from_disk<T>(res, output.stream(), params, cagra_index);
    output.publish();

    auto hnsw_index = std::make_unique<index_impl<T>>(
      cagra_index.dim, cagra_index.metric, params.hierarchy, params.output_format);
    hnsw_index->set_file_descriptor(cuvs::util::file_descriptor(index_filename, O_RDONLY));

    RAFT_LOG_INFO("HNSW index written to disk at: %s", index_filename.c_str());
    return hnsw_index;
  }

  RAFT_EXPECTS(params.output_format == HnswOutputFormat::HNSWLIB,
               "GRAPH_ONLY requires disk-backed ACE build artifacts");

  if (params.hierarchy == HnswHierarchy::NONE || params.hierarchy == HnswHierarchy::GPU) {
    int64_t n_rows       = dataset.has_value() ? dataset->extent(0) : cagra_index.size;
    int64_t dim          = dataset.has_value() ? dataset->extent(1) : cagra_index.dim;
    int graph_degree_int = static_cast<int>(cagra_index.graph_cols);

    auto dummy_index = std::make_unique<index_impl<T>>(dim, cagra_index.metric, params.hierarchy);
    auto dummy_algo  = std::make_unique<hnswlib::HierarchicalNSW<typename hnsw_dist_t<T>::type>>(
      dummy_index->get_space(), 1, (graph_degree_int + 1) / 2, params.ef_construction);

    if (auto spill_file = maybe_prepare_hnsw_spill_filename(
          params, n_rows, graph_degree_int, dummy_algo->size_data_per_element_)) {
      exclusive_hnsw_output_file output(*spill_file);
      serialize_to_hnswlib_from_inmem<T>(res, output.stream(), params, cagra_index, dataset);
      output.publish();

      auto hnsw_index = std::make_unique<index_impl<T>>(dim, cagra_index.metric, params.hierarchy);
      hnsw_index->set_file_descriptor(cuvs::util::file_descriptor(*spill_file, O_RDONLY));

      RAFT_LOG_INFO("HNSW index written to disk at: %s", spill_file->c_str());
      return hnsw_index;
    }
  }

  if (params.hierarchy == HnswHierarchy::NONE) {
    common::nvtx::range<common::nvtx::domain::cuvs> fun_scope("hnsw::from_cagra<NONE>");
    std::random_device dev;
    std::mt19937 rng(dev());
    std::uniform_int_distribution<std::mt19937::result_type> dist(0);
    auto uuid            = std::to_string(dist(rng));
    std::string filepath = "/tmp/" + uuid + ".bin";
    serialize_none_fn(res, filepath, raw_cagra_index, dataset);

    index<T>* hnsw_index = nullptr;
    int dim              = dataset.has_value() ? static_cast<int>(dataset.value().extent(1))
                                               : static_cast<int>(cagra_index.dim);
    cuvs::neighbors::hnsw::deserialize(res, params, filepath, dim, cagra_index.metric, &hnsw_index);
    std::filesystem::remove(filepath);
    return std::unique_ptr<index<T>>(hnsw_index);
  } else if (params.hierarchy == HnswHierarchy::CPU) {
    return from_cagra_cpu<T>(res, params, cagra_index, dataset);
  } else if (params.hierarchy == HnswHierarchy::GPU) {
    return from_cagra_gpu<T>(res, params, cagra_index, dataset);
  } else {
    RAFT_FAIL("Unsupported hierarchy type");
  }
}

template <typename T, typename CagraIndexT>
  requires is_cagra_hnsw_export_index_v<T, CagraIndexT>
std::unique_ptr<index<T>> from_cagra(
  raft::resources const& res,
  const index_params& params,
  CagraIndexT const& cagra_index,
  std::optional<raft::host_matrix_view<const T, int64_t, raft::row_major>> dataset)
{
  auto view = make_cagra_export_view<T>(cagra_index);
  auto serialize_none =
    +[](raft::resources const& r,
        const std::string& filepath,
        const void* raw,
        std::optional<raft::host_matrix_view<const T, int64_t, raft::row_major>> ds) {
      cuvs::neighbors::cagra::serialize_to_hnswlib(
        r, filepath, *static_cast<const CagraIndexT*>(raw), ds);
    };
  return from_cagra_impl<T>(res, params, view, dataset, &cagra_index, serialize_none);
}

template <typename T>
void extend(raft::resources const& res,
            const extend_params& params,
            raft::host_matrix_view<const T, int64_t, raft::row_major> additional_dataset,
            index<T>& idx)
{
  // If the index is disk-backed, load it into memory first
  auto* idx_impl = dynamic_cast<index_impl<T>*>(&idx);
  if (idx_impl) { idx_impl->ensure_loaded(); }

  auto* hnswlib_index = reinterpret_cast<hnswlib::HierarchicalNSW<typename hnsw_dist_t<T>::type>*>(
    const_cast<void*>(idx.get_index()));
  auto current_element_count = hnswlib_index->getCurrentElementCount();
  auto new_element_count     = additional_dataset.extent(0);
  [[maybe_unused]] const int nt_ext =
    hnsw_omp_threads_for_work(new_element_count, params.num_threads);

  hnswlib_index->resizeIndex(current_element_count + new_element_count);
#pragma omp parallel for if (nt_ext > 1) num_threads(nt_ext)
  for (int64_t i = 0; i < additional_dataset.extent(0); i++) {
    hnswlib_index->addPoint(
      (void*)(additional_dataset.data_handle() + i * additional_dataset.extent(1)),
      current_element_count + i);
  }
}

template <typename T>
void get_search_knn_results(hnswlib::HierarchicalNSW<typename hnsw_dist_t<T>::type> const* idx,
                            const T* query,
                            int k,
                            uint64_t* indices,
                            float* distances)
{
  auto result = idx->searchKnn(query, k);
  assert(result.size() >= static_cast<size_t>(k));

  for (int i = k - 1; i >= 0; --i) {
    indices[i]   = result.top().second;
    distances[i] = result.top().first;
    result.pop();
  }
}

template <typename T>
void search(raft::resources const& res,
            const search_params& params,
            const index<T>& idx,
            raft::host_matrix_view<const T, int64_t, raft::row_major> queries,
            raft::host_matrix_view<uint64_t, int64_t, raft::row_major> neighbors,
            raft::host_matrix_view<float, int64_t, raft::row_major> distances)
{
  // If the index is disk-backed, load it into memory first
  auto* idx_impl = dynamic_cast<const index_impl<T>*>(&idx);
  if (idx_impl) { idx_impl->ensure_loaded(); }

  RAFT_EXPECTS(queries.extent(0) == neighbors.extent(0) && queries.extent(0) == distances.extent(0),
               "Number of rows in output neighbors and distances matrices must equal the number of "
               "queries.");

  RAFT_EXPECTS(neighbors.extent(1) == distances.extent(1),
               "Number of columns in output neighbors and distances matrices must equal k");
  RAFT_EXPECTS(queries.extent(1) == idx.dim(),
               "Number of query dimensions should equal number of dimensions in the index.");

  idx.set_ef(params.ef);
  auto const* hnswlib_index =
    reinterpret_cast<hnswlib::HierarchicalNSW<typename hnsw_dist_t<T>::type> const*>(
      idx.get_index());

  // When num_threads == 0, scale OpenMP thread count to query count to avoid oversubscription on
  // small batches while saturating all cores on large query batches.
  [[maybe_unused]] const int nt = hnsw_omp_threads_for_work(queries.extent(0), params.num_threads);
#pragma omp parallel for if (nt > 1) num_threads(nt)
  for (int64_t i = 0; i < queries.extent(0); ++i) {
    get_search_knn_results(hnswlib_index,
                           queries.data_handle() + i * queries.extent(1),
                           neighbors.extent(1),
                           neighbors.data_handle() + i * neighbors.extent(1),
                           distances.data_handle() + i * distances.extent(1));
  }
}

template <typename T>
void serialize(raft::resources const& res, const std::string& filename, const index<T>& idx)
{
  auto* idx_impl = dynamic_cast<const index_impl<T>*>(&idx);

  // Check if this is a disk-based index (created from disk-backed CAGRA)
  if (idx_impl && idx_impl->file_descriptor().has_value()) {
    // For disk-based indexes, copy the existing file to the new location
    std::string source_path = idx_impl->file_path();
    RAFT_EXPECTS(!source_path.empty(), "Disk-based index has invalid file path");
    RAFT_EXPECTS(std::filesystem::exists(source_path),
                 "Disk-based index file does not exist: %s",
                 source_path.c_str());

    if (idx_impl->output_format() == HnswOutputFormat::GRAPH_ONLY) {
      copy_file_overwrite(source_path, filename);
      RAFT_LOG_INFO(
        "Copied layered HNSW index from %s to %s", source_path.c_str(), filename.c_str());
      return;
    }

    // Copy the file to the new location
    std::filesystem::copy_file(
      source_path, filename, std::filesystem::copy_options::overwrite_existing);
    RAFT_LOG_INFO(
      "Copied disk-based HNSW index from %s to %s", source_path.c_str(), filename.c_str());
    return;
  }

  auto* hnswlib_index = reinterpret_cast<hnswlib::HierarchicalNSW<typename hnsw_dist_t<T>::type>*>(
    const_cast<void*>(idx.get_index()));
  hnswlib_index->saveIndex(filename);
}

struct layered_hnsw_load_context {
  cuvs::util::file_descriptor artifact_fd;
  layered_hnsw_file_metadata metadata;
  cuvs::distance::DistanceType metric;
  int dim;
  size_t base_nodes_offset;
  size_t base_links_offset;
  size_t upper_nodes_offset;
  size_t upper_links_offset;
  size_t deserialize_progress_total_bytes;
  size_t deserialize_progress_bytes;
  size_t deserialize_next_progress_percent;
  std::vector<uint8_t> levels_u8;
  std::chrono::steady_clock::time_point total_start_time;
};

CUVS_HNSW_NOINLINE inline auto read_layered_hnswlib_header_and_levels(
  const std::string& artifact_path,
  const std::string& dataset_path,
  size_t elem_size,
  npy_file& dataset_file_out,
  void (*validate_dataset_fn)(const npy_file&, const std::string&, const char*),
  npy_file (*open_dataset_fn)(const std::string&)) -> layered_hnsw_load_context
{
  const auto total_start_time    = std::chrono::steady_clock::now();
  const auto metadata_start_time = std::chrono::steady_clock::now();
  cuvs::util::file_descriptor artifact_fd(artifact_path, O_RDONLY);
  layered_hnsw_file_header header{};
  cuvs::util::read_large_file(artifact_fd, &header, sizeof(header), 0);
  RAFT_EXPECTS(std::strncmp(header.magic, layered_hnsw_magic, sizeof(header.magic)) == 0,
               "Invalid layered HNSW artifact magic: %s",
               artifact_path.c_str());
  RAFT_EXPECTS(header.version == layered_hnsw_version,
               "Unsupported layered HNSW artifact version %u",
               header.version);
  const auto construction_dtype = static_cast<layered_hnsw_dtype>(header.construction_dtype);
  RAFT_EXPECTS(is_supported_layered_dtype(construction_dtype),
               "Layered HNSW artifact contains unsupported construction dtype code %u",
               header.construction_dtype);
  const auto metric = static_cast<cuvs::distance::DistanceType>(header.metric);
  RAFT_EXPECTS(metric == cuvs::distance::DistanceType::L2Expanded ||
                 metric == cuvs::distance::DistanceType::InnerProduct,
               "Layered HNSW artifact contains unsupported metric code %u",
               header.metric);
  RAFT_EXPECTS(header.dim <= static_cast<uint64_t>(std::numeric_limits<int>::max()),
               "Layered HNSW artifact dimension (%zu) exceeds supported maximum (%d)",
               static_cast<size_t>(header.dim),
               std::numeric_limits<int>::max());
  const auto dim = static_cast<int>(header.dim);

  const auto artifact_size      = static_cast<size_t>(std::filesystem::file_size(artifact_path));
  const auto descriptors_offset = sizeof(layered_hnsw_file_header);
  const auto descriptors_bytes =
    static_cast<size_t>(header.num_layers) * sizeof(layered_hnsw_layer_descriptor);
  RAFT_EXPECTS(descriptors_offset + descriptors_bytes <= artifact_size,
               "Layered HNSW layer descriptors are outside artifact: offset=%zu size=%zu "
               "artifact=%zu",
               descriptors_offset,
               descriptors_bytes,
               artifact_size);

  std::vector<layered_hnsw_layer_descriptor> layer_descriptors(header.num_layers);
  if (descriptors_bytes > 0) {
    cuvs::util::read_large_file(
      artifact_fd, layer_descriptors.data(), descriptors_bytes, descriptors_offset);
  }
  auto metadata = layered_hnsw_metadata_from_header(header);
  metadata.layers.reserve(layer_descriptors.size());
  for (const auto& descriptor : layer_descriptors) {
    metadata.layers.push_back({static_cast<size_t>(descriptor.level),
                               static_cast<size_t>(descriptor.row_count),
                               static_cast<size_t>(descriptor.degree),
                               static_cast<size_t>(descriptor.node_offset),
                               static_cast<size_t>(descriptor.link_offset)});
  }
  const auto metadata_elapsed_ms = elapsed_ms_since(metadata_start_time);

  RAFT_EXPECTS(metadata.n_rows > 0, "Layered HNSW artifact must contain at least one row");
  RAFT_EXPECTS(metadata.dim > 0, "Layered HNSW artifact must contain at least one dimension");
  RAFT_EXPECTS(metadata.enterpoint_node >= 0 &&
                 static_cast<size_t>(metadata.enterpoint_node) < metadata.n_rows,
               "Layered HNSW enterpoint node (%d) outside valid range [0, %zu)",
               metadata.enterpoint_node,
               metadata.n_rows);
  RAFT_EXPECTS(metadata.layers.size() == static_cast<size_t>(metadata.maxlevel),
               "Layered HNSW artifact has %zu upper layers, expected %d",
               metadata.layers.size(),
               metadata.maxlevel);

  RAFT_EXPECTS(!dataset_path.empty(), "Layered HNSW deserialization requires a dataset filename");

  const auto payload_offset =
    align_up(descriptors_offset + descriptors_bytes, layered_hnsw_alignment);
  const auto levels_offset      = payload_offset;
  const auto base_nodes_offset  = levels_offset + metadata.levels_bytes;
  const auto base_links_offset  = base_nodes_offset + metadata.base_nodes_bytes;
  const auto upper_nodes_offset = base_links_offset + metadata.base_links_bytes;
  const auto upper_links_offset = upper_nodes_offset + metadata.upper_nodes_bytes;
  const auto expected_file_size = upper_links_offset + metadata.upper_links_bytes;
  RAFT_EXPECTS(artifact_size >= expected_file_size,
               "Layered HNSW artifact is truncated: expected at least %zu bytes, got %zu",
               expected_file_size,
               artifact_size);
  RAFT_LOG_INFO("Layered HNSW load: metadata read in %ld ms (rows=%zu dim=%zu artifact=%.2f GiB)",
                metadata_elapsed_ms,
                metadata.n_rows,
                metadata.dim,
                to_gib(artifact_size));

  const auto dataset_open_start_time = std::chrono::steady_clock::now();
  dataset_file_out                   = open_dataset_fn(dataset_path);
  const auto dataset_open_elapsed_ms = elapsed_ms_since(dataset_open_start_time);

  RAFT_EXPECTS(dataset_file_out.shape.size() == 2 && dataset_file_out.shape[0] == metadata.n_rows &&
                 dataset_file_out.shape[1] == metadata.dim,
               "Layered HNSW dataset shape mismatch: artifact rows=%zu dim=%zu, dataset rows=%zu "
               "dim=%zu path=%s",
               metadata.n_rows,
               metadata.dim,
               dataset_file_out.shape.size() > 0 ? dataset_file_out.shape[0] : 0,
               dataset_file_out.shape.size() > 1 ? dataset_file_out.shape[1] : 0,
               dataset_path.c_str());
  validate_dataset_fn(dataset_file_out, dataset_path, "Layered HNSW dataset");
  RAFT_EXPECTS(metadata.levels_bytes == metadata.n_rows * sizeof(uint8_t),
               "Layered HNSW levels section size mismatch");
  RAFT_EXPECTS(metadata.base_nodes_bytes == metadata.n_rows * sizeof(uint32_t),
               "Layered HNSW base node section size mismatch");
  RAFT_EXPECTS(metadata.base_links_bytes == metadata.n_rows * metadata.base_link_row_bytes,
               "Layered HNSW base links section size mismatch");
  RAFT_EXPECTS(metadata.upper_nodes_bytes == metadata.upper_nodes_count * sizeof(uint32_t),
               "Layered HNSW upper node section size mismatch");
  RAFT_EXPECTS(
    metadata.upper_links_bytes == metadata.upper_nodes_count * metadata.upper_link_row_bytes,
    "Layered HNSW upper link section size mismatch");
  RAFT_EXPECTS(metadata.base_degree <= metadata.maxM0,
               "Layered HNSW base degree (%zu) exceeds maxM0 (%zu)",
               metadata.base_degree,
               metadata.maxM0);

  RAFT_LOG_INFO("Layered HNSW load: dataset header validated in %ld ms (%s)",
                dataset_open_elapsed_ms,
                dataset_path.c_str());

  const auto dataset_total_bytes = metadata.n_rows * metadata.dim * elem_size;
  const auto deserialize_progress_total_bytes =
    metadata.levels_bytes + dataset_total_bytes + metadata.base_nodes_bytes +
    metadata.base_links_bytes + metadata.upper_nodes_bytes + metadata.upper_links_bytes;

  const auto levels_start_time = std::chrono::steady_clock::now();
  std::vector<uint8_t> levels_u8(metadata.n_rows);
  cuvs::util::read_large_file(artifact_fd, levels_u8.data(), metadata.levels_bytes, levels_offset);
  const auto max_level_in_levels = *std::max_element(levels_u8.begin(), levels_u8.end());
  RAFT_EXPECTS(static_cast<int>(max_level_in_levels) == metadata.maxlevel,
               "Layered HNSW levels max level (%d) does not match artifact maxlevel (%d)",
               static_cast<int>(max_level_in_levels),
               metadata.maxlevel);
  const auto levels_elapsed_ms = elapsed_ms_since(levels_start_time);
  RAFT_LOG_INFO("Layered HNSW load: levels read in %ld ms (%.2f MiB)",
                levels_elapsed_ms,
                static_cast<double>(metadata.levels_bytes) / (1024.0 * 1024.0));

  size_t progress_bytes = std::min(deserialize_progress_total_bytes, metadata.levels_bytes);
  size_t next_percent   = 10;
  if (deserialize_progress_total_bytes > 0) {
    const auto p    = (progress_bytes * 100) / deserialize_progress_total_bytes;
    const auto step = std::min<size_t>(100, (p / 10) * 10);
    if (step >= next_percent) {
      RAFT_LOG_INFO("Layered HNSW load: deserialize progress %zu%% (%.2f/%.2f GiB)",
                    step,
                    to_gib(progress_bytes),
                    to_gib(deserialize_progress_total_bytes));
      next_percent = step + 10;
    }
  }

  return layered_hnsw_load_context{std::move(artifact_fd),
                                   std::move(metadata),
                                   metric,
                                   dim,
                                   base_nodes_offset,
                                   base_links_offset,
                                   upper_nodes_offset,
                                   upper_links_offset,
                                   deserialize_progress_total_bytes,
                                   progress_bytes,
                                   next_percent,
                                   std::move(levels_u8),
                                   total_start_time};
}

CUVS_HNSW_NOINLINE inline void populate_layered_hnswlib_storage(layered_hnsw_load_context& ctx,
                                                                const npy_file& dataset_file,
                                                                size_t elem_size,
                                                                const hnsw_storage_view& storage)
{
  const auto& metadata  = ctx.metadata;
  auto& artifact_fd     = ctx.artifact_fd;
  const auto& levels_u8 = ctx.levels_u8;

  auto log_deserialize_progress = [&](size_t bytes_loaded) {
    if (ctx.deserialize_progress_total_bytes == 0) { return; }
    ctx.deserialize_progress_bytes =
      std::min(ctx.deserialize_progress_total_bytes, ctx.deserialize_progress_bytes + bytes_loaded);
    const auto progress_percent =
      (ctx.deserialize_progress_bytes * 100) / ctx.deserialize_progress_total_bytes;
    const auto progress_step = std::min<size_t>(100, (progress_percent / 10) * 10);
    if (progress_step >= ctx.deserialize_next_progress_percent) {
      RAFT_LOG_INFO("Layered HNSW load: deserialize progress %zu%% (%.2f/%.2f GiB)",
                    progress_step,
                    to_gib(ctx.deserialize_progress_bytes),
                    to_gib(ctx.deserialize_progress_total_bytes));
      ctx.deserialize_next_progress_percent = progress_step + 10;
    }
  };

  RAFT_EXPECTS(storage.size_links_level0 == metadata.base_link_row_bytes,
               "Layered HNSW base link row size mismatch");
  RAFT_EXPECTS(storage.size_links_per_element == metadata.upper_link_row_bytes,
               "Layered HNSW upper link row size mismatch");
  RAFT_EXPECTS(storage.maxM0 == metadata.maxM0 && storage.maxM == metadata.maxM,
               "Layered HNSW M parameter mismatch");

  [[maybe_unused]] const auto num_threads = cuvs::core::omp::get_max_threads();

  const size_t target_batch_bytes = 64 * 1024 * 1024;
  const size_t dataset_row_bytes  = metadata.dim * elem_size;
  const size_t batch_size =
    std::min(metadata.n_rows, std::max<size_t>(1, target_batch_bytes / dataset_row_bytes));
  auto dataset_buffer = raft::make_host_matrix<uint8_t, int64_t>(
    static_cast<int64_t>(batch_size), static_cast<int64_t>(dataset_row_bytes));

  const auto base_start_time = std::chrono::steady_clock::now();
  std::chrono::steady_clock::duration dataset_read_time{};
  std::chrono::steady_clock::duration base_copy_time{};
  size_t dataset_bytes_read = 0;
  for (size_t batch_start = 0; batch_start < metadata.n_rows; batch_start += batch_size) {
    const auto current_batch_size    = std::min(batch_size, metadata.n_rows - batch_start);
    const auto current_dataset_bytes = current_batch_size * dataset_row_bytes;
    auto batch_timer                 = std::chrono::steady_clock::now();
    cuvs::util::read_large_file(dataset_file.fd,
                                dataset_buffer.data_handle(),
                                current_dataset_bytes,
                                dataset_file.header_size + batch_start * dataset_row_bytes);
    dataset_read_time += std::chrono::steady_clock::now() - batch_timer;
    dataset_bytes_read += current_dataset_bytes;

    bool link_list_allocation_failed  = false;
    batch_timer                       = std::chrono::steady_clock::now();
    [[maybe_unused]] const int nt_cur = hnsw_omp_threads_for_rows(current_batch_size);
#pragma omp parallel for if (nt_cur > 1) num_threads(nt_cur) \
  reduction(|| : link_list_allocation_failed)
    for (int64_t batch_idx = 0; batch_idx < static_cast<int64_t>(current_batch_size); ++batch_idx) {
      const auto i                 = batch_start + static_cast<size_t>(batch_idx);
      auto level                   = static_cast<int32_t>(levels_u8[i]);
      (*storage.element_levels)[i] = level;
      memcpy(storage.get_data_by_internal_id(i),
             dataset_buffer.data_handle() + static_cast<size_t>(batch_idx) * dataset_row_bytes,
             storage.data_size);
      *storage.get_external_label_ptr(i) = static_cast<hnswlib::labeltype>(i);
      if (level > 0) {
        const auto link_list_size = storage.size_links_per_element * level + 1;
        storage.link_lists[i]     = static_cast<char*>(malloc(link_list_size));
        if (storage.link_lists[i] == nullptr) {
          link_list_allocation_failed = true;
          continue;
        }
      }
    }
    if (link_list_allocation_failed) {
      for (size_t i = 0; i < metadata.n_rows; ++i) {
        free(storage.link_lists[i]);
        storage.link_lists[i] = nullptr;
      }
      throw std::runtime_error("Not enough memory to allocate HNSW upper linklists");
    }
    base_copy_time += std::chrono::steady_clock::now() - batch_timer;
    log_deserialize_progress(current_dataset_bytes);
  }
  const auto base_elapsed_ms = elapsed_ms_since(base_start_time);
  RAFT_LOG_INFO(
    "Layered HNSW load: hnswlib data and levels initialized in %ld ms "
    "(dataset read %.2f ms %.2f GiB %.2f GiB/s, copy %.2f ms)",
    base_elapsed_ms,
    elapsed_ms(dataset_read_time),
    to_gib(dataset_bytes_read),
    throughput_gib_per_s(dataset_bytes_read, dataset_read_time),
    elapsed_ms(base_copy_time));

  const auto base_topology_start_time = std::chrono::steady_clock::now();
  std::chrono::steady_clock::duration base_topology_read_time{};
  std::chrono::steady_clock::duration base_topology_copy_time{};
  size_t base_topology_bytes_read      = 0;
  const size_t base_topology_row_bytes = sizeof(uint32_t) + metadata.base_link_row_bytes;
  const size_t base_topology_batch_size =
    std::min(metadata.n_rows, std::max<size_t>(1, target_batch_bytes / base_topology_row_bytes));
  std::vector<uint32_t> base_node_buffer(base_topology_batch_size);
  std::vector<char> base_link_buffer(base_topology_batch_size * metadata.base_link_row_bytes);
  for (size_t batch_start = 0; batch_start < metadata.n_rows;
       batch_start += base_topology_batch_size) {
    const auto current_batch_size =
      std::min(base_topology_batch_size, metadata.n_rows - batch_start);
    const auto current_base_topology_bytes =
      current_batch_size * (sizeof(uint32_t) + metadata.base_link_row_bytes);
    auto batch_timer = std::chrono::steady_clock::now();
    cuvs::util::read_large_file(artifact_fd,
                                base_node_buffer.data(),
                                current_batch_size * sizeof(uint32_t),
                                ctx.base_nodes_offset + batch_start * sizeof(uint32_t));
    cuvs::util::read_large_file(artifact_fd,
                                base_link_buffer.data(),
                                current_batch_size * metadata.base_link_row_bytes,
                                ctx.base_links_offset + batch_start * metadata.base_link_row_bytes);
    base_topology_read_time += std::chrono::steady_clock::now() - batch_timer;
    base_topology_bytes_read += current_base_topology_bytes;

    batch_timer                       = std::chrono::steady_clock::now();
    bool invalid_node_id              = false;
    [[maybe_unused]] const int nt_cur = hnsw_omp_threads_for_rows(current_batch_size);
#pragma omp parallel for if (nt_cur > 1) num_threads(nt_cur) reduction(|| : invalid_node_id)
    for (int64_t batch_idx = 0; batch_idx < static_cast<int64_t>(current_batch_size); ++batch_idx) {
      const auto node_id = static_cast<size_t>(base_node_buffer[batch_idx]);
      if (node_id >= metadata.n_rows) {
        invalid_node_id = true;
        continue;
      }
      auto ll0 = storage.get_linklist0(node_id);
      memcpy(ll0,
             base_link_buffer.data() + batch_idx * metadata.base_link_row_bytes,
             metadata.base_link_row_bytes);
    }
    RAFT_EXPECTS(!invalid_node_id, "Invalid base-layer node id in layered HNSW artifact");
    base_topology_copy_time += std::chrono::steady_clock::now() - batch_timer;
    log_deserialize_progress(current_base_topology_bytes);
  }
  const auto base_topology_elapsed_ms = elapsed_ms_since(base_topology_start_time);
  RAFT_LOG_INFO(
    "Layered HNSW load: base-layer topology loaded in %ld ms "
    "(read %.2f ms %.2f GiB %.2f GiB/s, scatter-copy %.2f ms)",
    base_topology_elapsed_ms,
    elapsed_ms(base_topology_read_time),
    to_gib(base_topology_bytes_read),
    throughput_gib_per_s(base_topology_bytes_read, base_topology_read_time),
    elapsed_ms(base_topology_copy_time));

  const auto upper_start_time = std::chrono::steady_clock::now();
  std::chrono::steady_clock::duration upper_read_time{};
  std::chrono::steady_clock::duration upper_copy_time{};
  size_t upper_bytes_read = 0;
  for (const auto& layer : metadata.layers) {
    const auto layer_row_bytes = sizeof(uint32_t) + metadata.upper_link_row_bytes;
    const auto layer_batch_size =
      std::min(std::max<size_t>(1, target_batch_bytes / layer_row_bytes), layer.row_count);
    std::vector<uint32_t> node_buffer(layer_batch_size);
    std::vector<char> link_buffer(layer_batch_size * metadata.upper_link_row_bytes);
    for (size_t batch_start = 0; batch_start < layer.row_count; batch_start += layer_batch_size) {
      const auto current_batch_size = std::min(layer_batch_size, layer.row_count - batch_start);
      const auto current_upper_bytes =
        current_batch_size * (sizeof(uint32_t) + metadata.upper_link_row_bytes);
      auto batch_timer = std::chrono::steady_clock::now();
      cuvs::util::read_large_file(
        artifact_fd,
        node_buffer.data(),
        current_batch_size * sizeof(uint32_t),
        ctx.upper_nodes_offset + (layer.node_offset + batch_start) * sizeof(uint32_t));
      cuvs::util::read_large_file(
        artifact_fd,
        link_buffer.data(),
        current_batch_size * metadata.upper_link_row_bytes,
        ctx.upper_links_offset + (layer.link_offset + batch_start) * metadata.upper_link_row_bytes);
      upper_read_time += std::chrono::steady_clock::now() - batch_timer;
      upper_bytes_read += current_upper_bytes;
      batch_timer                       = std::chrono::steady_clock::now();
      bool invalid_node_id              = false;
      bool invalid_node_level           = false;
      [[maybe_unused]] const int nt_cur = hnsw_omp_threads_for_rows(current_batch_size);
#pragma omp parallel for if (nt_cur > 1) num_threads(nt_cur) \
  reduction(|| : invalid_node_id, invalid_node_level)
      for (int64_t batch_idx = 0; batch_idx < static_cast<int64_t>(current_batch_size);
           ++batch_idx) {
        const auto node_id = static_cast<size_t>(node_buffer[batch_idx]);
        if (node_id >= metadata.n_rows) {
          invalid_node_id = true;
          continue;
        }
        if (layer.level > static_cast<size_t>(levels_u8[node_id])) {
          invalid_node_level = true;
          continue;
        }
        auto ll = storage.get_linklist(node_id, layer.level);
        memcpy(ll,
               link_buffer.data() + batch_idx * metadata.upper_link_row_bytes,
               metadata.upper_link_row_bytes);
      }
      RAFT_EXPECTS(!invalid_node_id, "Invalid upper-layer node id in layered HNSW artifact");
      RAFT_EXPECTS(!invalid_node_level,
                   "Layered HNSW artifact references a node at an invalid upper level");
      upper_copy_time += std::chrono::steady_clock::now() - batch_timer;
      log_deserialize_progress(current_upper_bytes);
    }
  }
  const auto upper_elapsed_ms = elapsed_ms_since(upper_start_time);
  RAFT_LOG_INFO(
    "Layered HNSW load: upper layers loaded in %ld ms "
    "(read %.2f ms %.2f GiB %.2f GiB/s, validate+copy %.2f ms)",
    upper_elapsed_ms,
    elapsed_ms(upper_read_time),
    to_gib(upper_bytes_read),
    throughput_gib_per_s(upper_bytes_read, upper_read_time),
    elapsed_ms(upper_copy_time));
}

template <typename T>
auto deserialize_layered_hnswlib(raft::resources const& res,
                                 const std::string& artifact_path,
                                 const std::string& dataset_path) -> std::unique_ptr<index<T>>
{
  common::nvtx::range<common::nvtx::domain::cuvs> fun_scope("hnsw::deserialize_layered");
  npy_file dataset_file;
  auto ctx = read_layered_hnswlib_header_and_levels(artifact_path,
                                                    dataset_path,
                                                    sizeof(T),
                                                    dataset_file,
                                                    &validate_npy_file<T>,
                                                    &open_layered_dataset_file<T>);

  const auto allocation_start_time = std::chrono::steady_clock::now();
  auto hnsw_index                  = std::make_unique<index_impl<T>>(
    ctx.dim, ctx.metric, HnswHierarchy::GPU, HnswOutputFormat::GRAPH_ONLY);
  auto appr_algo = std::make_unique<hnswlib::HierarchicalNSW<typename hnsw_dist_t<T>::type>>(
    hnsw_index->get_space(), ctx.metadata.n_rows, ctx.metadata.M, ctx.metadata.ef_construction);
  appr_algo->cur_element_count = ctx.metadata.n_rows;
  appr_algo->maxlevel_         = ctx.metadata.maxlevel;
  appr_algo->enterpoint_node_  = ctx.metadata.enterpoint_node;
  std::fill_n(appr_algo->linkLists_, ctx.metadata.n_rows, nullptr);
  const auto allocation_elapsed_ms = elapsed_ms_since(allocation_start_time);
  RAFT_LOG_INFO(
    "Layered HNSW load: allocated hnswlib storage in %ld ms (base=%.2f GiB upper=%.2f GiB)",
    allocation_elapsed_ms,
    to_gib(ctx.metadata.n_rows * appr_algo->size_data_per_element_),
    to_gib(ctx.metadata.upper_nodes_count * ctx.metadata.upper_link_row_bytes));

  auto storage = make_hnsw_storage_view(*appr_algo);
  populate_layered_hnswlib_storage(ctx, dataset_file, sizeof(T), storage);

  hnsw_index->set_index(std::move(appr_algo));
  RAFT_LOG_INFO("Layered HNSW load: total deserialize completed in %ld ms",
                elapsed_ms_since(ctx.total_start_time));
  return hnsw_index;
}

template <typename T>
void deserialize(raft::resources const& res,
                 const index_params& params,
                 const std::string& filename,
                 int dim,
                 cuvs::distance::DistanceType metric,
                 index<T>** idx)
{
  validate_output_format(params);
  RAFT_EXPECTS(params.output_format == HnswOutputFormat::HNSWLIB,
               "GRAPH_ONLY must be loaded with the two-filename hnsw::deserialize "
               "overload");

  try {
    auto hnsw_index = std::make_unique<index_impl<T>>(dim, metric, params.hierarchy);
    auto appr_algo  = std::make_unique<hnswlib::HierarchicalNSW<typename hnsw_dist_t<T>::type>>(
      hnsw_index->get_space(), filename);
    if (params.hierarchy == HnswHierarchy::NONE) { appr_algo->base_layer_only = true; }
    hnsw_index->set_index(std::move(appr_algo));
    *idx = hnsw_index.release();
  } catch (const std::bad_alloc& e) {
    RAFT_FAIL(
      "Failed to deserialize HNSW index from '%s': insufficient host memory. "
      "The index is too large to fit in available RAM. "
      "Consider using a machine with more memory or reducing the dataset size.",
      filename.c_str());
  }
}

template <typename T>
void deserialize(raft::resources const& res,
                 const std::string& graph_filename,
                 const std::string& dataset_filename,
                 index<T>** idx)
{
  auto hnsw_index = deserialize_layered_hnswlib<T>(res, graph_filename, dataset_filename);
  *idx            = hnsw_index.release();
}

/**
 * @brief Build an HNSW index on the GPU using CAGRA graph building algorithm
 *
 * This function builds an HNSW index
 * 1. Converting HNSW parameters to CAGRA parameters
 * 2. Inspect memory requirements (fall back to ACE algorithm if memory constrained)
 * 3. Building a CAGRA index with the chosen algorithm in (2)
 * 4. Converting the CAGRA index to HNSW format (in-memory or disk-backed)
 */
CUVS_HNSW_NOINLINE inline cuvs::neighbors::cagra::index_params prepare_hnsw_build_cagra_params(
  raft::resources const& res,
  const index_params& params,
  raft::matrix_extent<int64_t> extents,
  cudaDataType_t dtype)
{
  validate_output_format(params);

  if (params.output_format == HnswOutputFormat::GRAPH_ONLY) {
    RAFT_EXPECTS(std::holds_alternative<graph_build_params::ace_params>(params.graph_build_params),
                 "GRAPH_ONLY requires ACE parameters to be configured");
    const auto& ace = std::get<graph_build_params::ace_params>(params.graph_build_params);
    RAFT_EXPECTS(ace.use_disk, "GRAPH_ONLY requires ACE disk mode (ace_params.use_disk = true)");
    RAFT_EXPECTS(!ace.build_dir.empty(), "GRAPH_ONLY requires ace_params.build_dir to be set");
  }

  cuvs::neighbors::cagra::index_params cagra_params =
    cagra::index_params::from_hnsw_params(extents,
                                          params.M,
                                          params.ef_construction,
                                          cagra::hnsw_heuristic_type::SAME_GRAPH_FOOTPRINT,
                                          params.metric);
  cagra_params.metric = params.metric;

  bool use_ace = std::holds_alternative<graph_build_params::ace_params>(params.graph_build_params);

  if (std::holds_alternative<std::monostate>(params.graph_build_params)) {
    auto [required_host, required_dev] =
      cuvs::neighbors::cagra::helpers::cagra_build_mem_usage(res, extents, dtype, cagra_params);
    auto [available_host, available_dev] = get_available_memory();

    RAFT_LOG_INFO("CAGRA in memory build, required host mem %4.1f GB, GPU mem %4.1f GB",
                  required_host / 1e9,
                  required_dev / 1e9);
    RAFT_LOG_INFO("Available                       host mem %4.1f GB, GPU mem %4.1f GB",
                  available_host / 1e9,
                  available_dev / 1e9);
    if (required_host < available_host && required_dev < available_dev) {
      RAFT_LOG_INFO("We have sufficient memory to proceed with in memory build");
    } else {
      use_ace = true;
      RAFT_LOG_INFO(
        "Not enough host or device memory. Falling back to ACE build with optional disk spilling");
    }
  }
  if (use_ace) {
    auto ace_params =
      std::holds_alternative<graph_build_params::ace_params>(params.graph_build_params)
        ? std::get<graph_build_params::ace_params>(params.graph_build_params)
        : graph_build_params::ace_params{};

    cuvs::neighbors::cagra::graph_build_params::ace_params cagra_ace_params;
    cagra_ace_params.npartitions        = ace_params.npartitions;
    cagra_ace_params.ef_construction    = params.ef_construction;
    cagra_ace_params.build_dir          = ace_params.build_dir;
    cagra_ace_params.use_disk           = ace_params.use_disk;
    cagra_ace_params.max_host_memory_gb = ace_params.max_host_memory_gb;
    cagra_ace_params.max_gpu_memory_gb  = ace_params.max_gpu_memory_gb;
    cagra_params.graph_build_params     = cagra_ace_params;
  }
  return cagra_params;
}

template <typename T>
std::unique_ptr<index<T>> build(raft::resources const& res,
                                const index_params& params,
                                raft::host_matrix_view<const T, int64_t, raft::row_major> dataset)
{
  common::nvtx::range<common::nvtx::domain::cuvs> fun_scope("hnsw::build<ACE>");
  auto cagra_params =
    prepare_hnsw_build_cagra_params(res, params, dataset.extents(), to_cuda_data_type<T>());

  auto host_standard_view = cuvs::neighbors::make_host_standard_dataset_view(dataset);
  auto ace_host_index     = cuvs::neighbors::cagra::build(res, cagra_params, host_standard_view);

  RAFT_LOG_INFO("hnsw::build - Converting CAGRA index to HNSW format");
  return from_cagra<T>(res, params, ace_host_index, std::make_optional(dataset));
}

}  // namespace cuvs::neighbors::hnsw::detail

#undef CUVS_HNSW_NOINLINE
