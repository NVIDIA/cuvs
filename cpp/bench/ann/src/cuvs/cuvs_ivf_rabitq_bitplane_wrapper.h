/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../common/ann_types.hpp"
#include "../common/conf.hpp"
#include "../common/range_groundtruth.hpp"
#include "cuvs_ann_bench_utils.h"
#include "cuvs_range_utils.hpp"

#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>
#include <cuvs/neighbors/range_search.hpp>
#include <cuvs/util/file_io.hpp>
#include <raft/core/copy.hpp>
#include <raft/core/device_csr_matrix.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>

#include <cuda_runtime_api.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace cuvs::bench {

/** Device memory in use on the current device (for differences around an allocation). */
inline auto device_bytes_in_use() -> int64_t
{
  size_t free = 0, total = 0;
  RAFT_CUDA_TRY(cudaMemGetInfo(&free, &total));
  return static_cast<int64_t>(total - free);
}

/** Resident host memory of the process (pinned memory counts once written). */
inline auto host_bytes_resident() -> int64_t
{
  std::ifstream statm("/proc/self/statm");
  int64_t pages = 0, resident = 0;
  statm >> pages >> resident;
  return resident * static_cast<int64_t>(sysconf(_SC_PAGESIZE));
}

/**
 * The path of a file a bit-plane build writes (`row_file_path`, `level_file_path`): a relative path
 * is taken from the directory of the dataset's base file, so one name serves every dataset.
 */
inline auto bitplane_file_path(const std::string& path) -> std::string
{
  if (path.empty() || path.front() == '/') { return path; }
  const auto& base = configuration::singleton().get_dataset_conf().base_file;
  const auto slash = base.rfind('/');
  return slash == std::string::npos ? path : base.substr(0, slash + 1) + path;
}

/** Whether two paths name the same existing file (device and inode, through links). */
inline auto same_file(const std::string& a, const std::string& b) -> bool
{
  struct stat sa{};
  struct stat sb{};
  return ::stat(a.c_str(), &sa) == 0 && ::stat(b.c_str(), &sb) == 0 && sa.st_dev == sb.st_dev &&
         sa.st_ino == sb.st_ino;
}

/**
 * The benchmark's base set (a read-only file mapping) registered with CUDA read-only, so the device
 * reads the rows in place from the page cache, without a pinned copy. Unregistered on destruction.
 */
inline auto register_rows_read_only(const void* rows, size_t bytes) -> std::shared_ptr<void>
{
  const auto page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
  const auto b    = reinterpret_cast<uintptr_t>(rows) & ~(page - 1);
  const auto e    = (reinterpret_cast<uintptr_t>(rows) + bytes + page - 1) & ~(page - 1);
  void* p         = reinterpret_cast<void*>(b);
  int device = 0, read_only = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&device));
  RAFT_CUDA_TRY(
    cudaDeviceGetAttribute(&read_only, cudaDevAttrHostRegisterReadOnlySupported, device));
  if (read_only == 0) {
    throw std::runtime_error(
      "rows: mapped needs read-only host registration (cudaDevAttrHostRegisterReadOnlySupported), "
      "which this GPU and driver do not support; use rows: host (a pinned copy of the rows)");
  }
  RAFT_CUDA_TRY(cudaHostRegister(
    p, e - b, cudaHostRegisterPortable | cudaHostRegisterMapped | cudaHostRegisterReadOnly));
  return std::shared_ptr<void>(p, [](void* q) { cudaHostUnregister(q); });
}

/**
 * Whether every file is read with O_DIRECT here: the decision the library's file readers make when
 * they open it (`cuvs::util::file_record_reader::direct_io`). Where the file system does not
 * support O_DIRECT they read through the page cache instead.
 */
inline auto o_direct_takes_effect(const std::vector<std::string>& files) -> bool
{
  for (const auto& f : files) {
    if (!cuvs::util::file_record_reader(f, 0, 1, 1, true, 1).direct_io()) { return false; }
  }
  return !files.empty();
}

/** Log the list-size skew of a bit-plane index (min, median, p99, max rows per list). */
template <typename IndexT>
void log_list_sizes(raft::resources const& res, const IndexT& index, const std::string& what)
{
  std::vector<uint32_t> sizes(index.n_lists());
  raft::copy(sizes.data(),
             index.list_sizes().data_handle(),
             sizes.size(),
             raft::resource::get_cuda_stream(res));
  raft::resource::sync_stream(res);
  if (sizes.empty()) { return; }
  std::sort(sizes.begin(), sizes.end());
  const double mean = double(index.size()) / double(sizes.size());
  log_info(
    "bitplane lists %s: %zu lists; rows per list min %u, median %u, p99 %u, max %u (max/mean %.2f)",
    what.c_str(),
    sizes.size(),
    sizes.front(),
    sizes[sizes.size() / 2],
    sizes[std::min(sizes.size() - 1, sizes.size() * 99 / 100)],
    sizes.back(),
    sizes.back() / mean);
}

/**
 * Log the `bitplane_memory()` estimate of an index next to the memory measured around its load:
 * device memory (the growth of the memory pool, so up to its initial size less, plus the load's
 * temporaries) and resident host memory (0 for a shard: the shards load concurrently, and their
 * total is logged once). `host_levels`: the refine levels past `device_levels` the load kept in
 * pinned host memory (the others on a level file); default: all of them.
 */
template <typename T>
void log_bitplane_memory(const std::string& what,
                         int64_t n_rows,
                         uint32_t dim,
                         const cuvs::neighbors::ivf_rabitq::bitplane_index_params& params,
                         int64_t device_delta,
                         int64_t host_delta,
                         std::optional<uint32_t> host_levels = std::nullopt)
{
  using cuvs::neighbors::ivf_rabitq::level_placement;
  const auto e =
    cuvs::neighbors::ivf_rabitq::bitplane_memory(n_rows, dim, params, sizeof(T), host_levels);
  std::string levels;
  for (const auto& l : e.levels) {
    char buf[64];
    snprintf(buf,
             sizeof(buf),
             " %u-bit %.3f+%.3f GB (%s)",
             l.bits,
             l.code_bytes / 1e9,
             l.factor_bytes / 1e9,
             l.placement == level_placement::device ? "device"
             : l.placement == level_placement::host ? "host"
                                                    : "file");
    levels += buf;
  }
  log_info(
    "bitplane memory %s: %ld rows; estimate: device %.3f GB, pinned host %.3f GB, rows %.3f GB; "
    "levels:%s; measured: device %+.3f GB, host resident %+.3f GB",
    what.c_str(),
    n_rows,
    e.device_bytes / 1e9,
    e.host_bytes / 1e9,
    e.row_bytes / 1e9,
    levels.c_str(),
    device_delta / 1e9,
    host_delta / 1e9);
}

/**
 * The IVF-RaBitQ bit-plane index, which supports range search only: it is benchmarked in the
 * range-search mode of cuvs-bench.
 */
template <typename T, typename IdxT>
class cuvs_ivf_rabitq_bitplane : public algo<T>, public algo_gpu {
 public:
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, half>);
  static_assert(std::is_same_v<IdxT, int64_t>);
  using search_param_base = typename algo<T>::search_param;
  using index_type        = cuvs::neighbors::ivf_rabitq::bitplane_index<T, int64_t>;

  /** Where the rows the exact level reads come from. */
  enum class rows_source { device, host, file, mapped };

  struct search_param : public search_param_base {
    cuvs::neighbors::ivf_rabitq::range_search_params params;
    /**
     * The rows of the exact level: the dataset copied to device memory, the dataset in pinned host
     * memory (read over PCIe), read from the dataset's base file in place, or the dataset's file
     * mapping registered read-only (`mapped`: read over PCIe, no copy; the registration pins every
     * page of the file in host memory, the footprint of `host`).
     */
    rows_source rows = rows_source::device;
    /**
     * File rows only: how the rows are read (`pinned`: the whole file loaded into pinned memory the
     * index owns when the rows are attached; `buffered`: `pread` through the page cache; `direct`:
     * `O_DIRECT` where the file system supports it), and the most `pread` threads of one search
     * call (0: the library's default, four times the hardware threads, between 16 and 64).
     */
    cuvs::neighbors::ivf_rabitq::io_mode io_mode = cuvs::neighbors::ivf_rabitq::io_mode::buffered;
    uint32_t io_threads                          = 0;
    /**
     * File rows only: the order of the rows read. `dataset` reads the base file; `index` reads the
     * build's index-ordered file (`row_file_path`), in which the rows of a list are contiguous, so
     * the rows a batch takes from a list share pages.
     */
    cuvs::neighbors::ivf_rabitq::row_order row_order =
      cuvs::neighbors::ivf_rabitq::row_order::dataset;
    /**
     * The refine levels past `device_levels` kept in pinned host memory, in [0, n_levels -
     * device_levels] (empty: all of them, as built); the levels after them are read from the
     * build's level file (`level_file_path`) while searching, by `levels_io_mode` (`buffered` or
     * `direct`), with `io_threads`. With a level file, the pinned levels are read from it when the
     * search attaches them (again when `host_levels`, or for the levels on the file
     * `levels_io_mode` or `io_threads`, changes).
     */
    std::optional<uint32_t> host_levels{std::nullopt};
    cuvs::neighbors::ivf_rabitq::io_mode levels_io_mode =
      cuvs::neighbors::ivf_rabitq::io_mode::buffered;
    /** The probe margin of every query; empty probes by the certified rule. */
    std::optional<float> probe_margin{std::nullopt};
    /** Probe by the margins calibrated when the index was built. */
    bool calibrated = false;
    /** Replay each batch size's call from a CUDA graph (captured on first use). */
    bool cuda_graph = false;
    /** The exact level reads the rows: the benchmark passes them to the index. */
    [[nodiscard]] auto needs_dataset() const -> bool override { return true; }
  };

  /**
   * The library's build parameters. `row_file_path` names the index-ordered row file (relative to
   * the base file's directory), which the build writes, or with `reorder` the library's
   * `reorder_rows` writes from the base file once the index is built (the same bytes).
   * `level_file_path` names the level file (`write_level_file`, after the build); a saved index
   * with one is loaded without its refine levels (`deserialize` with the level file).
   */
  struct build_param : public cuvs::neighbors::ivf_rabitq::bitplane_index_params {
    bool reorder = false;
    std::string level_file_path;
  };

  cuvs_ivf_rabitq_bitplane(Metric metric, int dim, const build_param& param)
    : algo<T>(metric, dim), index_params_(param), dimension_(dim)
  {
    index_params_.metric = parse_metric_type(metric);
  }

  void build(const T* dataset, size_t nrow) final;
  void set_search_param(const search_param_base& param, const void* filter_bitset) override;
  void set_search_dataset(const T* dataset, size_t nrow) override;

  void search(const T*, int, int, algo_base::index_type*, float*) const override
  {
    throw std::runtime_error("the IVF-RaBitQ bit-plane index supports range search only");
  }

  [[nodiscard]] auto supports_range_search() const -> bool override { return true; }
  /**
   * Every file of `search_files` read `direct`, where O_DIRECT takes effect, around the page cache.
   */
  [[nodiscard]] auto search_files_direct() const -> bool override
  {
    using cuvs::neighbors::ivf_rabitq::io_mode;
    const bool rows   = reads_row_file();
    const bool levels = reads_level_file();
    return (rows || levels) && (!rows || attached_io_mode_ == io_mode::direct) &&
           (!levels || attached_levels_->io_mode == io_mode::direct) &&
           o_direct_takes_effect(search_files());
  }
  [[nodiscard]] auto range_counters() const -> std::vector<std::pair<std::string, double>> override
  {
    // Calibrated margins of the bit-plane index always use the gap rule.
    if (search_param_.calibrated) { return {{"probe_rule", 0.0}}; }
    return {};
  }
  /**
   * The files read `buffered` or `direct` (`pinned` reads them at attach): with `rows: file` the
   * base file, or the index-ordered file with `row_order: index`; with refine levels on the level
   * file (`host_levels` below the refine levels past `device_levels`) the level file.
   */
  [[nodiscard]] auto search_files() const -> std::vector<std::string> override
  {
    std::vector<std::string> files;
    if (reads_row_file()) { files.push_back(attached_file_); }
    if (reads_level_file()) { files.push_back(bitplane_file_path(index_params_.level_file_path)); }
    return files;
  }

  auto range_search(const range_query_t<T>* queries,
                    int batch_size,
                    const float* radii,
                    int64_t* row_offsets,
                    algo_base::index_type* indices,
                    float* distances,
                    int64_t capacity) const -> range_search_output override;

  /** Calibrate the probe margins after the build (see cuvs_ivf_flat). */
  void set_range_calibration_params(cuvs::neighbors::range_calibration_params params)
  {
    range_calibration_params_ = std::move(params);
  }

  [[nodiscard]] auto get_sync_stream() const noexcept -> cudaStream_t override
  {
    return handle_.get_sync_stream().get();
  }

  [[nodiscard]] auto get_preference() const -> algo_property override
  {
    algo_property property;
    // The build streams the rows from host memory; the rows the exact level reads are attached
    // for search in the placement the search parameters ask for (device, pinned host or file).
    property.dataset_memory_type = MemoryType::kHostMmap;
    property.query_memory_type   = MemoryType::kDevice;
    return property;
  }

  void save(const std::string& file) const override;
  void load(const std::string& file) override;
  std::unique_ptr<algo<T>> copy() override;

 private:
  // handle_ must go first to make sure it dies last and all memory allocated in pool
  configured_raft_resources handle_{};
  build_param index_params_;
  int dimension_;
  std::shared_ptr<index_type> index_;
  // Rows the exact level reads: the benchmark's base set (set_search_dataset), attached in the
  // placement the search parameters ask for (set_search_param).
  const T* dataset_       = nullptr;
  size_t dataset_rows_    = 0;
  const T* attached_rows_ = nullptr;
  std::optional<rows_source> attached_source_{};
  cuvs::neighbors::ivf_rabitq::io_mode attached_io_mode_ =
    cuvs::neighbors::ivf_rabitq::io_mode::buffered;  // rows: file, the reader options attached
  uint32_t attached_io_threads_ = 0;
  cuvs::neighbors::ivf_rabitq::row_order attached_order_ =
    cuvs::neighbors::ivf_rabitq::row_order::dataset;
  std::string attached_file_;
  // The level file attached (its `host_levels` and reader options); empty while the refine levels
  // are in memory as built, and an empty path after a failed attach.
  std::optional<cuvs::neighbors::ivf_rabitq::level_file> attached_levels_{};
  std::shared_ptr<raft::device_matrix<T, int64_t, raft::row_major>> device_rows_;
  std::shared_ptr<T> pinned_rows_;
  std::shared_ptr<void> registered_rows_;

  void attach_rows(rows_source source);
  void attach_levels();
  [[nodiscard]] auto reads_row_file() const -> bool
  {
    return attached_source_ == rows_source::file &&
           attached_io_mode_ != cuvs::neighbors::ivf_rabitq::io_mode::pinned;
  }
  /** The refine levels past `device_levels`. */
  [[nodiscard]] auto refine_levels() const -> uint32_t
  {
    return index_->n_levels() - index_->device_levels();
  }
  [[nodiscard]] auto reads_level_file() const -> bool
  {
    return attached_levels_.has_value() && !attached_levels_->path.empty() &&
           attached_levels_->host_levels < refine_levels();
  }

  search_param search_param_;
  std::shared_ptr<rmm::device_uvector<float>> probe_margin_;
  std::optional<cuvs::neighbors::range_calibration_params> range_calibration_params_;
  std::optional<cuvs::neighbors::range_calibration> range_calibration_;

  using csr_type = raft::device_csr_matrix<float, int64_t, int64_t, int64_t>;
  mutable std::shared_ptr<csr_type> range_fallback_;
  mutable std::shared_ptr<range_call_state<range_query_t<T>>> range_state_;

  void calibrate_range();
};

template <typename T, typename IdxT>
void cuvs_ivf_rabitq_bitplane<T, IdxT>::build(const T* dataset, size_t nrow)
{
  const auto& ds        = configuration::singleton().get_dataset_conf();
  const auto row_file   = bitplane_file_path(index_params_.row_file_path);
  const auto level_file = bitplane_file_path(index_params_.level_file_path);
  if (index_params_.reorder &&
      (ds.subset_first_row != 0 || (ds.subset_size != 0 && ds.subset_size != nrow))) {
    throw std::runtime_error("reorder reads the whole base file; it cannot use a subset");
  }
  // The files the build writes (as `<path>.tmp`, then renamed) must not be the base file: for a
  // dataset in device memory the library cannot tell.
  for (const auto& [path, key] :
       {std::pair{row_file, "row_file_path"}, std::pair{level_file, "level_file_path"}}) {
    if (!path.empty() &&
        (same_file(path, ds.base_file) || same_file(path + ".tmp", ds.base_file))) {
      throw std::runtime_error(std::string(key) + " names the base file (" + ds.base_file +
                               "), which the build would overwrite");
    }
  }
  if (!row_file.empty() && (row_file == level_file || same_file(row_file, level_file))) {
    throw std::runtime_error("row_file_path and level_file_path name the same file");
  }
  // The index-ordered row file: written by the build, or with `reorder` from the base file.
  cuvs::neighbors::ivf_rabitq::bitplane_index_params params = index_params_;
  params.row_file_path = index_params_.reorder ? std::string{} : row_file;

  index_ = std::make_shared<index_type>(cuvs::neighbors::ivf_rabitq::build(
    handle_, params, raft::make_host_matrix_view<const T, int64_t>(dataset, nrow, dimension_)));
  if (index_params_.reorder) {
    cuvs::neighbors::ivf_rabitq::row_file in;
    in.path    = ds.base_file;
    in.offset  = cuvs::util::read_bin_file_header(ds.base_file, sizeof(T)).data_offset;
    in.io_mode = cuvs::neighbors::ivf_rabitq::io_mode::direct;
    cuvs::neighbors::ivf_rabitq::reorder_rows(handle_, *index_, in, row_file);
  }
  if (!level_file.empty()) {
    cuvs::neighbors::ivf_rabitq::write_level_file(handle_, *index_, level_file);
  }
  if (range_calibration_params_.has_value()) {
    // A failed calibration (for example out of device memory next to a large index) must not lose
    // the build: the index is saved without margins, and a calibrated search reports them missing.
    try {
      calibrate_range();
    } catch (const std::exception& e) {
      range_calibration_.reset();
      log_error("range calibration failed; the index is saved without margins: %s", e.what());
    }
  }
}

template <typename T, typename IdxT>
void cuvs_ivf_rabitq_bitplane<T, IdxT>::calibrate_range()
{
  const auto& ds = configuration::singleton().get_dataset_conf();
  if (!ds.range.has_value() || !ds.range->tune_query_file.has_value() ||
      !ds.range->tune_groundtruth_file.has_value()) {
    throw std::runtime_error(
      "range calibration needs the dataset's range.tune_query_file and "
      "range.tune_groundtruth_file");
  }
  auto params = *range_calibration_params_;
  if (params.radii.empty()) {
    for (const auto& r : ds.range->radii) {
      if (r.radius.has_value()) { params.radii.push_back(*r.radius); }
    }
  }
  size_t nq = 0, dim = 0;
  auto h_queries = read_range_queries<float>(*ds.range->tune_query_file, nq, dim);
  auto gt        = read_range_csr(*ds.range->tune_groundtruth_file);
  if (gt.offsets.size() != nq + 1) {
    throw std::runtime_error(
      "range calibration: the tuning ground truth does not match the queries");
  }
  auto stream  = raft::resource::get_cuda_stream(handle_);
  auto queries = raft::make_device_matrix<float, int64_t>(handle_, nq, dim);
  raft::copy(queries.data_handle(), h_queries.data(), h_queries.size(), stream);
  // The ground truth stays in pinned host memory: the calibration reads it in place, chunk by
  // chunk (it may not fit on the device next to a large index).
  auto pinned_copy = [](const auto& src) {
    using V = typename std::decay_t<decltype(src)>::value_type;
    V* p    = nullptr;
    RAFT_CUDA_TRY(cudaMallocHost(&p, std::max<size_t>(1, src.size()) * sizeof(V)));
    std::shared_ptr<V> host(p, [](V* q) { cudaFreeHost(q); });
    std::copy(src.begin(), src.end(), p);
    void* d = nullptr;
    RAFT_CUDA_TRY(cudaHostGetDevicePointer(&d, p, 0));
    return std::make_pair(
      host, raft::make_device_vector_view<const V, int64_t>(static_cast<const V*>(d), src.size()));
  };
  const auto offsets   = pinned_copy(gt.offsets);
  const auto ids       = pinned_copy(gt.ids);
  const auto distances = pinned_copy(gt.distances);
  range_calibration_ =
    cuvs::neighbors::ivf_rabitq::calibrate_range(handle_,
                                                 params,
                                                 *index_,
                                                 raft::make_const_mdspan(queries.view()),
                                                 offsets.second,
                                                 ids.second,
                                                 distances.second);
  raft::resource::sync_stream(handle_);
}

template <typename T, typename IdxT>
void cuvs_ivf_rabitq_bitplane<T, IdxT>::set_search_dataset(const T* dataset, size_t nrow)
{
  // Attached in set_search_param, once the placement of the rows is known.
  dataset_      = dataset;
  dataset_rows_ = nrow;
}

template <typename T, typename IdxT>
void cuvs_ivf_rabitq_bitplane<T, IdxT>::attach_rows(rows_source source)
{
  if (dataset_ == nullptr) {
    throw std::runtime_error("the bit-plane index needs its dataset rows");
  }
  // The attach key: the placement, the rows and, for file rows, the reader options and the order.
  const bool same_reader =
    source != rows_source::file || (attached_io_mode_ == search_param_.io_mode &&
                                    attached_io_threads_ == search_param_.io_threads &&
                                    attached_order_ == search_param_.row_order);
  if (attached_source_ == source && attached_rows_ == dataset_ && same_reader) { return; }
  auto stream  = raft::resource::get_cuda_stream(handle_);
  const auto n = static_cast<int64_t>(dataset_rows_);
  device_rows_.reset();
  pinned_rows_.reset();
  registered_rows_.reset();
  if (source == rows_source::mapped) {
    registered_rows_ = register_rows_read_only(dataset_, sizeof(T) * n * dimension_);
    index_->update_rows(handle_,
                        raft::make_host_matrix_view<const T, int64_t>(dataset_, n, dimension_));
  } else if (source == rows_source::file) {
    const auto& ds = configuration::singleton().get_dataset_conf();
    const bool index_order =
      search_param_.row_order == cuvs::neighbors::ivf_rabitq::row_order::index;
    // Dataset order reads the base file; the index's order reads the file written at build time
    // (the index checks either against the rows it was built from).
    const auto path = index_order ? bitplane_file_path(index_params_.row_file_path) : ds.base_file;
    if (!index_order &&
        (ds.subset_first_row != 0 || (ds.subset_size != 0 && ds.subset_size != dataset_rows_))) {
      throw std::runtime_error("rows: file reads the whole base file; it cannot use a subset");
    }
    const auto header = cuvs::util::read_bin_file_header(path, sizeof(T));
    cuvs::neighbors::ivf_rabitq::row_file file;
    file.path       = path;
    file.offset     = header.data_offset;
    file.io_mode    = search_param_.io_mode;
    file.order      = search_param_.row_order;
    file.io_threads = search_param_.io_threads;
    index_->update_rows(handle_, file);
    attached_file_ = path;
  } else {
    cudaPointerAttributes attr{};
    RAFT_CUDA_TRY(cudaPointerGetAttributes(&attr, dataset_));
    const bool on_device = attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged;
    const bool pinned    = attr.type == cudaMemoryTypeHost;
    const T* rows        = dataset_;
    if (source == rows_source::device && !on_device) {
      device_rows_ = std::make_shared<raft::device_matrix<T, int64_t, raft::row_major>>(
        raft::make_device_matrix<T, int64_t>(handle_, n, dimension_));
      raft::copy(device_rows_->data_handle(), dataset_, n * dimension_, stream);
      rows = device_rows_->data_handle();
    } else if (source == rows_source::host && !pinned && !on_device) {
      T* p = nullptr;
      RAFT_CUDA_TRY(cudaMallocHost(&p, sizeof(T) * n * dimension_));
      pinned_rows_ = std::shared_ptr<T>(p, [](T* q) { cudaFreeHost(q); });
      // Parallel copy: the base set may be a memory-mapped file of hundreds of GB.
      const size_t total = static_cast<size_t>(n) * dimension_;
      const size_t n_threads =
        std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()));
      const size_t step = (total + n_threads - 1) / n_threads;
      std::vector<std::thread> workers;
      for (size_t t = 0; t < n_threads; t++) {
        const size_t b = std::min(total, t * step), e = std::min(total, b + step);
        workers.emplace_back([=, this] { std::copy(dataset_ + b, dataset_ + e, p + b); });
      }
      for (auto& w : workers) {
        w.join();
      }
      rows = p;
    }
    if (source == rows_source::device || on_device) {
      index_->update_rows(handle_,
                          raft::make_device_matrix_view<const T, int64_t>(rows, n, dimension_));
    } else {
      index_->update_rows(handle_,
                          raft::make_host_matrix_view<const T, int64_t>(rows, n, dimension_));
    }
  }
  raft::resource::sync_stream(handle_);
  attached_rows_       = dataset_;
  attached_source_     = source;
  attached_io_mode_    = search_param_.io_mode;
  attached_io_threads_ = search_param_.io_threads;
  attached_order_      = search_param_.row_order;
}

template <typename T, typename IdxT>
void cuvs_ivf_rabitq_bitplane<T, IdxT>::attach_levels()
{
  const uint32_t n_off = refine_levels();
  const uint32_t h     = search_param_.host_levels.value_or(n_off);
  if (h > n_off) {
    throw std::runtime_error("host_levels (" + std::to_string(h) + ") is more than the " +
                             std::to_string(n_off) + " refine levels past device_levels");
  }
  if (index_params_.level_file_path.empty()) {
    if (h < n_off) {
      throw std::runtime_error(
        "host_levels below the refine levels past device_levels reads the others from the build's "
        "level file: build with level_file_path");
    }
    return;  // the refine levels are in memory, as built
  }
  // Every refine level pinned, as built: the level file is not read.
  if (h == n_off && !attached_levels_.has_value()) { return; }
  cuvs::neighbors::ivf_rabitq::level_file file;
  file.path        = bitplane_file_path(index_params_.level_file_path);
  file.io_mode     = search_param_.levels_io_mode;
  file.io_threads  = search_param_.io_threads;
  file.host_levels = h;
  // The attach key: the pinned levels and, for levels on the file, the reader options.
  const auto& a = attached_levels_;
  if (a.has_value() && a->path == file.path && a->host_levels == h &&
      (h == n_off || (a->io_mode == file.io_mode && a->io_threads == file.io_threads))) {
    return;
  }
  attached_levels_.emplace();  // a failed attach drops the levels: the next search attaches again
  index_->update_levels(handle_, file);
  raft::resource::sync_stream(handle_);
  attached_levels_ = file;
}

template <typename T, typename IdxT>
void cuvs_ivf_rabitq_bitplane<T, IdxT>::set_search_param(const search_param_base& param,
                                                         const void* filter_bitset)
{
  if (filter_bitset != nullptr) {
    throw std::runtime_error("the IVF-RaBitQ bit-plane index does not support filters");
  }
  search_param_             = dynamic_cast<const search_param&>(param);
  const bool levels_on_file = search_param_.host_levels.value_or(refine_levels()) < refine_levels();
  if (search_param_.cuda_graph && (search_param_.rows == rows_source::file || levels_on_file)) {
    throw std::runtime_error(
      "cuda_graph cannot be used with rows: file or refine levels on the level file (host_levels "
      "below the refine levels past device_levels): a file gather synchronizes the stream");
  }
  if (search_param_.row_order == cuvs::neighbors::ivf_rabitq::row_order::index) {
    if (search_param_.rows != rows_source::file) {
      throw std::runtime_error("row_order: index reads the index-ordered row file: use rows: file");
    }
    if (index_params_.row_file_path.empty()) {
      throw std::runtime_error(
        "row_order: index needs an index-ordered row file: build with row_file_path (written by "
        "the build, or by reorder_rows with reorder: true)");
    }
  }
  attach_levels();
  attach_rows(search_param_.rows);
  if (search_param_.calibrated && search_param_.probe_margin.has_value()) {
    throw std::runtime_error("give either probe_margin or calibrated, not both");
  }
  if (search_param_.calibrated && !range_calibration_.has_value()) {
    throw std::runtime_error(
      "the index has no range calibration: build it with the calibrate build parameter");
  }
  probe_margin_.reset();
  if (search_param_.probe_margin.has_value()) {
    auto stream   = raft::resource::get_cuda_stream(handle_);
    probe_margin_ = std::make_shared<rmm::device_uvector<float>>(1, stream);
    raft::copy(probe_margin_->data(), &search_param_.probe_margin.value(), 1, stream);
    raft::resource::sync_stream(handle_);
  }
}

template <typename T, typename IdxT>
void cuvs_ivf_rabitq_bitplane<T, IdxT>::save(const std::string& file) const
{
  cuvs::neighbors::ivf_rabitq::serialize(handle_, file, *index_);
  if (range_calibration_.has_value()) {
    std::ofstream os(file + ".range_calibration", std::ios::binary);
    cuvs::neighbors::serialize_range_calibration(handle_, os, *range_calibration_);
  }
}

template <typename T, typename IdxT>
void cuvs_ivf_rabitq_bitplane<T, IdxT>::load(const std::string& file)
{
  index_.reset();
  const auto device_before = device_bytes_in_use();
  const auto host_before   = host_bytes_resident();
  index_                   = std::make_shared<index_type>(handle_);
  // With a level file, the refine levels past device_levels stay on it: the load allocates no
  // memory for them (a search reads its `host_levels` into pinned memory when it attaches them).
  std::optional<cuvs::neighbors::ivf_rabitq::level_file> levels;
  if (!index_params_.level_file_path.empty()) {
    levels.emplace();
    levels->path = bitplane_file_path(index_params_.level_file_path);
  }
  cuvs::neighbors::ivf_rabitq::deserialize(handle_,
                                           file,
                                           index_.get(),
                                           std::make_optional(index_params_.device_levels),
                                           std::make_optional(index_params_.id_map),
                                           levels);
  raft::resource::sync_stream(handle_);
  attached_levels_ = levels;
  log_info("bitplane index: %.3f GB of pinned host memory%s",
           static_cast<double>(index_->pinned_bytes()) / 1e9,
           levels.has_value() ? " (refine levels on the level file)" : "");
  log_bitplane_memory<T>("index",
                         index_->size(),
                         dimension_,
                         index_params_,
                         device_bytes_in_use() - device_before,
                         host_bytes_resident() - host_before,
                         levels.has_value() ? std::optional<uint32_t>{0} : std::nullopt);
  log_list_sizes(handle_, *index_, "index");
  attached_rows_ = nullptr;
  attached_source_.reset();
  device_rows_.reset();
  pinned_rows_.reset();
  registered_rows_.reset();
  range_calibration_.reset();
  std::ifstream is(file + ".range_calibration", std::ios::binary);
  if (is) {
    range_calibration_.emplace();
    cuvs::neighbors::deserialize_range_calibration(handle_, is, &*range_calibration_);
  }
}

template <typename T, typename IdxT>
std::unique_ptr<algo<T>> cuvs_ivf_rabitq_bitplane<T, IdxT>::copy()
{
  auto c = std::make_unique<cuvs_ivf_rabitq_bitplane<T, IdxT>>(*this);
  c->range_fallback_.reset();  // per-copy range output storage
  c->range_state_.reset();
  return c;
}

template <typename T, typename IdxT>
auto cuvs_ivf_rabitq_bitplane<T, IdxT>::range_search(const range_query_t<T>* queries,
                                                     int batch_size,
                                                     const float* radii,
                                                     int64_t* row_offsets,
                                                     algo_base::index_type* indices,
                                                     float* distances,
                                                     int64_t capacity) const -> range_search_output
{
  auto stream = raft::resource::get_cuda_stream(handle_);
  auto r      = raft::make_device_vector_view<const float, int64_t>(radii, batch_size);
  if (!range_state_) { range_state_ = std::make_shared<range_call_state<float>>(); }
  const float* m_ptr = nullptr;
  int64_t n_m        = 0;
  if (probe_margin_) {
    m_ptr = probe_margin_->data();
    n_m   = 1;
  } else if (search_param_.calibrated) {
    m_ptr = range_state_->margins(radii, batch_size, stream.get(), [&](float* out) {
      cuvs::neighbors::compute_probe_margins(
        handle_,
        *range_calibration_,
        r,
        raft::make_device_vector_view<float, int64_t>(out, batch_size));
    });
    n_m   = batch_size;
  }
  auto params         = search_param_.params;
  range_state_->max_k = params.max_k;
  // With a result cap and without exact totals, a truncated query's count is a lower bound.
  const bool lower_bound_totals = params.max_k > 0 && !params.exact_totals;
  auto& res = const_cast<raft::resources&>(static_cast<const raft::resources&>(handle_));
  auto call = range_state_->call(
    res,
    search_param_.cuda_graph,
    queries,
    batch_size,
    index_->dim(),
    radii,
    m_ptr,
    n_m,
    row_offsets,
    indices,
    distances,
    capacity,
    [&](const float* qp, const float* rp, const float* mp, int64_t* d_n, auto* d_status) {
      std::optional<raft::device_vector_view<const float, int64_t>> margins = std::nullopt;
      if (mp != nullptr) { margins = raft::make_device_vector_view<const float, int64_t>(mp, n_m); }
      cuvs::neighbors::ivf_rabitq::range_search(
        res,
        params,
        *index_,
        raft::make_device_matrix_view<const float, int64_t>(qp, batch_size, index_->dim()),
        raft::make_device_vector_view<const float, int64_t>(rp, batch_size),
        margins,
        raft::make_device_vector_view<int64_t, int64_t>(row_offsets, batch_size + 1),
        raft::make_device_vector_view<int64_t, int64_t>(indices, capacity),
        std::make_optional(raft::make_device_vector_view<float, int64_t>(distances, capacity)),
        raft::make_device_scalar_view<int64_t>(d_n),
        std::make_optional(raft::make_device_vector_view<cuvs::neighbors::range_status, int64_t>(
          d_status, batch_size)));
    });
  const int64_t n       = call.n_neighbors;
  const int64_t n_rerun = call.n_incomplete;
  if (n_rerun == 0) {
    return {row_offsets,
            indices,
            distances,
            n,
            0,
            0,
            0,
            call.n_truncated,
            lower_bound_totals ? call.n_truncated : 0};
  }
  // Some queries did not complete: search only those again (owning form, on the sub-batch) and
  // merge their rows with the others.
  auto merged = range_state_->search_incomplete(
    res,
    batch_size,
    index_->dim(),
    queries,
    radii,
    m_ptr,
    n_m,
    row_offsets,
    indices,
    distances,
    [&](const float* qs, const float* rs, const float* ms, int64_t n_sub) {
      std::optional<raft::device_vector_view<const float, int64_t>> sub_margins = std::nullopt;
      if (ms != nullptr) {
        sub_margins = raft::make_device_vector_view<const float, int64_t>(ms, n_m == 1 ? 1 : n_sub);
      }
      range_fallback_ =
        std::make_shared<csr_type>(raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(
          handle_, n_sub, static_cast<int64_t>(index_->size())));
      auto q_sub = raft::make_device_matrix_view<const float, int64_t>(qs, n_sub, index_->dim());
      auto r_sub = raft::make_device_vector_view<const float, int64_t>(rs, n_sub);
      cuvs::neighbors::ivf_rabitq::range_search(
        handle_, params, *index_, q_sub, r_sub, sub_margins, *range_fallback_);
      auto structure = range_fallback_->structure_view();
      typename range_call_state<float>::csr_rows out;
      out.row_offsets = structure.get_indptr().data();
      out.indices     = structure.get_indices().data();
      out.distances   = range_fallback_->get_elements().data();
      out.n_neighbors = structure.get_nnz();
      return out;
    });
  return {merged.row_offsets,
          merged.indices,
          merged.distances,
          merged.n_neighbors,
          static_cast<int64_t>(n_rerun),
          call.n_overflow,
          call.n_band,
          call.n_truncated + merged.n_truncated,
          lower_bound_totals ? call.n_truncated + merged.n_truncated : 0};
}

}  // namespace cuvs::bench
