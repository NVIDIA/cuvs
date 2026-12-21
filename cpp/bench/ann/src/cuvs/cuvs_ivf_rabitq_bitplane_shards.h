/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "cuvs_ivf_rabitq_bitplane_wrapper.h"

#include <raft/core/device_resources.hpp>
#include <raft/core/resource/cuda_stream_pool.hpp>
#include <rmm/cuda_stream_pool.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <cmath>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <set>
#include <sstream>

namespace cuvs::bench {

namespace detail::bitplane_shards {

constexpr int kMaxShards = 8;

/** The row CSRs of the shards (all in the memory of the first device), concatenated per row. */
struct shard_rows {
  const int64_t* offsets[kMaxShards];
  const int64_t* indices[kMaxShards];
  const float* distances[kMaxShards];
  int64_t first_row[kMaxShards];
  int n_shards;
};

/** Row q of the output: the shards' rows q in shard order, their indices offset to dataset ids. */
template <typename Unused = void>
__global__ void concatenate_rows(
  shard_rows in, int64_t n_rows, int64_t* out_offsets, int64_t* out_indices, float* out_distances)
{
  const int64_t q = blockIdx.x;
  if (q >= n_rows) { return; }
  int64_t pos = 0;
  for (int s = 0; s < in.n_shards; s++) {
    pos += in.offsets[s][q];
  }
  if (blockIdx.y == 0 && threadIdx.x == 0) {
    out_offsets[q] = pos;
    if (q == n_rows - 1) {
      int64_t end = 0;
      for (int s = 0; s < in.n_shards; s++) {
        end += in.offsets[s][n_rows];
      }
      out_offsets[n_rows] = end;
    }
  }
  const int64_t stride = int64_t{blockDim.x} * gridDim.y;
  for (int s = 0; s < in.n_shards; s++) {
    const int64_t b = in.offsets[s][q];
    const int64_t e = in.offsets[s][q + 1];
    for (int64_t i = b + int64_t{blockIdx.y} * blockDim.x + threadIdx.x; i < e; i += stride) {
      out_indices[pos + i - b]   = in.indices[s][i] + in.first_row[s];
      out_distances[pos + i - b] = in.distances[s][i];
    }
    pos += e - b;
  }
}

/** Peer access from the current device to `peer` (already enabled is fine). */
inline void enable_peer_access(int peer)
{
  const auto err = cudaDeviceEnablePeerAccess(peer, 0);
  if (err == cudaErrorPeerAccessAlreadyEnabled) {
    (void)cudaGetLastError();
    return;
  }
  RAFT_CUDA_TRY(err);
}

/** A pinned host array of `n` values and its device pointer (mapped memory), freed together. */
template <typename V>
auto pinned_array(size_t n) -> std::pair<std::shared_ptr<V>, V*>
{
  V* p = nullptr;
  RAFT_CUDA_TRY(cudaMallocHost(&p, std::max<size_t>(1, n) * sizeof(V)));
  std::shared_ptr<V> host(p, [](V* q) { cudaFreeHost(q); });
  void* d = nullptr;
  RAFT_CUDA_TRY(cudaHostGetDevicePointer(&d, p, 0));
  return {host, static_cast<V*>(d)};
}

/** A memory pool as the current resource of the current device (once per device, kept). */
inline void use_device_pool(int device)
{
  static std::mutex mutex;
  static std::set<int> done;
  static std::vector<cuda::mr::any_device_resource> previous;
  std::lock_guard guard(mutex);
  if (!done.insert(device).second) { return; }
  previous.push_back(rmm::mr::set_current_device_resource(
    rmm::mr::pool_memory_resource{rmm::mr::get_current_device_resource_ref(), size_t{1} << 30}));
}

/**
 * One persistent thread per shard after the first, each bound to its shard's device; `run(f)`
 * calls f(s) for every shard s (shard 0 on the calling thread) and returns when all are done.
 */
class shard_threads {
 public:
  explicit shard_threads(std::vector<int> devices) : devices_(std::move(devices))
  {
    for (size_t s = 1; s < devices_.size(); s++) {
      threads_.emplace_back([this, s] { loop(static_cast<int>(s)); });
    }
  }
  shard_threads(const shard_threads&)                    = delete;
  auto operator=(const shard_threads&) -> shard_threads& = delete;
  ~shard_threads()
  {
    {
      std::lock_guard guard(mutex_);
      stop_ = true;
    }
    wake_.notify_all();
    for (auto& t : threads_) {
      t.join();
    }
  }

  void run(const std::function<void(int)>& f)
  {
    {
      std::lock_guard guard(mutex_);
      task_    = &f;
      pending_ = static_cast<int>(threads_.size());
      errors_.assign(devices_.size(), nullptr);
      generation_++;
    }
    wake_.notify_all();
    try {
      f(0);
    } catch (...) {
      errors_[0] = std::current_exception();
    }
    std::unique_lock lock(mutex_);
    done_.wait(lock, [this] { return pending_ == 0; });
    for (auto& e : errors_) {
      if (e) { std::rethrow_exception(e); }
    }
  }

 private:
  void loop(int s)
  {
    RAFT_CUDA_TRY(cudaSetDevice(devices_[s]));
    uint64_t seen = 0;
    for (;;) {
      const std::function<void(int)>* task = nullptr;
      {
        std::unique_lock lock(mutex_);
        wake_.wait(lock, [&] { return stop_ || generation_ != seen; });
        if (stop_) { return; }
        seen = generation_;
        task = task_;
      }
      std::exception_ptr error;
      try {
        (*task)(s);
      } catch (...) {
        error = std::current_exception();
      }
      std::lock_guard guard(mutex_);
      errors_[s] = error;
      if (--pending_ == 0) { done_.notify_one(); }
    }
  }

  std::vector<int> devices_;
  std::vector<std::thread> threads_;
  std::mutex mutex_;
  std::condition_variable wake_, done_;
  const std::function<void(int)>* task_ = nullptr;
  uint64_t generation_                  = 0;
  int pending_                          = 0;
  bool stop_                            = false;
  std::vector<std::exception_ptr> errors_;
};

}  // namespace detail::bitplane_shards

/**
 * The IVF-RaBitQ bit-plane index split by row ranges into one index per GPU (a benchmark option,
 * `shards: N` in the build parameters; not a library feature). Shard s holds rows
 * [s * n / N, (s + 1) * n / N) on the s-th GPU counted from the current device, and is built,
 * calibrated and searched by its own thread and stream. A search sends the queries to every shard,
 * and each query's answer is the concatenation of the shards' answers in shard order: the latency
 * is the slowest shard's plus the gather (copies to the first device and one kernel). The copies
 * between the first device and the others are peer-to-peer where the GPUs allow it, and staged
 * through host memory otherwise (the constructor logs which).
 *
 * Each shard writes into buffers of about 1/N of the benchmark's output capacity (a quarter more
 * than an even share). The queries of a shard whose rows do not fit, or whose internal buffers do
 * not, are searched again in that shard only, with the owning form, as in the single-GPU wrapper.
 * The rerun counters count each query once, whatever the number of shards it was rerun in.
 *
 * Rows from a file (`rows: file`): each shard reads its row range of the base file in place.
 *
 * Calibration: each shard is calibrated on the tuning queries' matches in its rows at miscoverage
 * alpha / N, so that by the union bound a query's matches are covered in every shard, and hence
 * overall, except for a share alpha of the queries. The tuning files are read once and split by
 * row range. A shard whose calibration fails is saved without margins, as in the single-GPU
 * wrapper (a calibrated search then reports them missing).
 */
template <typename T, typename IdxT>
class cuvs_ivf_rabitq_bitplane_shards : public algo<T>, public algo_gpu {
 public:
  using single            = cuvs_ivf_rabitq_bitplane<T, IdxT>;
  using search_param      = typename single::search_param;
  using build_param       = typename single::build_param;
  using rows_source       = typename single::rows_source;
  using search_param_base = typename algo<T>::search_param;
  using index_type        = cuvs::neighbors::ivf_rabitq::bitplane_index<T, int64_t>;

  cuvs_ivf_rabitq_bitplane_shards(Metric metric, int dim, const build_param& param, int n_shards)
    : algo<T>(metric, dim), index_params_(param), dimension_(dim)
  {
    index_params_.metric = parse_metric_type(metric);
    if (!index_params_.row_file_path.empty() || !index_params_.level_file_path.empty()) {
      throw std::runtime_error(
        "shards: row_file_path and level_file_path are not supported (each shard would need its "
        "own file)");
    }
    int n_devices = 0;
    RAFT_CUDA_TRY(cudaGetDevice(&device0_));
    RAFT_CUDA_TRY(cudaGetDeviceCount(&n_devices));
    if (n_shards < 1 || n_shards > detail::bitplane_shards::kMaxShards || n_shards > n_devices) {
      throw std::runtime_error("shards: between 1 and the number of GPUs (at most 8)");
    }
    std::vector<int> devices;
    for (int s = 0; s < n_shards; s++) {
      devices.push_back((device0_ + s) % n_devices);
    }
    set_ = std::make_shared<shard_set>(devices);
    set_->threads.run([&](int s) {
      auto& sh  = set_->shards[s];
      sh.device = devices[s];
      if (s == 0) { return; }  // the benchmark's own resources (and memory pool) on the first GPU
      detail::bitplane_shards::use_device_pool(sh.device);
      RAFT_CUDA_TRY(cudaStreamCreateWithFlags(&sh.stream, cudaStreamNonBlocking));
      sh.res = std::make_unique<raft::device_resources>(cuda::stream_ref(sh.stream));
      raft::resource::set_cuda_stream_pool(*sh.res, std::make_shared<rmm::cuda_stream_pool>(1));
      // Peer access between this GPU and the first, both ways, where the GPUs allow it.
      int to_first = 0, from_first = 0;
      RAFT_CUDA_TRY(cudaDeviceCanAccessPeer(&to_first, sh.device, device0_));
      RAFT_CUDA_TRY(cudaDeviceCanAccessPeer(&from_first, device0_, sh.device));
      sh.peer = to_first != 0 && from_first != 0;
      if (sh.peer) { detail::bitplane_shards::enable_peer_access(device0_); }
    });
    std::ostringstream on, off;
    for (int s = 1; s < n_shards; s++) {
      const auto& sh = set_->shards[s];
      if (sh.peer) { detail::bitplane_shards::enable_peer_access(sh.device); }
      (sh.peer ? on : off) << " " << sh.device;
    }
    if (n_shards > 1) {
      log_info("shards: peer-to-peer copies with GPU %d: on for GPUs [%s ], off for GPUs [%s ]%s",
               device0_,
               on.str().c_str(),
               off.str().c_str(),
               off.str().empty() ? "" : " (their copies are staged through host memory)");
    }
  }

  ~cuvs_ivf_rabitq_bitplane_shards() override
  {
    // Free each shard's per-call buffers on its own device.
    if (calls_) {
      set_->threads.run([&](int s) { (*calls_)[s].reset(); });
    }
  }

  void build(const T* dataset, size_t nrow) final;
  void set_search_param(const search_param_base& param, const void* filter_bitset) override;
  void set_search_dataset(const T* dataset, size_t nrow) override
  {
    dataset_      = dataset;
    dataset_rows_ = nrow;
  }

  void search(const T*, int, int, algo_base::index_type*, float*) const override
  {
    throw std::runtime_error("the IVF-RaBitQ bit-plane index supports range search only");
  }

  [[nodiscard]] auto supports_range_search() const -> bool override { return true; }
  /** File rows read `direct`, where O_DIRECT takes effect, bypass the page cache. */
  [[nodiscard]] auto search_files_direct() const -> bool override
  {
    return attached_source_ == rows_source::file &&
           attached_io_mode_ == cuvs::neighbors::ivf_rabitq::io_mode::direct &&
           o_direct_takes_effect(search_files());
  }
  [[nodiscard]] auto range_counters() const -> std::vector<std::pair<std::string, double>> override
  {
    // As the single-GPU wrapper: calibrated margins of the bit-plane index use the gap rule.
    if (search_param_.calibrated) { return {{"probe_rule", 0.0}}; }
    return {};
  }
  /** The base file with `rows: file` read `buffered` or `direct` (`pinned` reads it at attach). */
  [[nodiscard]] auto search_files() const -> std::vector<std::string> override
  {
    if (attached_source_ != rows_source::file ||
        attached_io_mode_ == cuvs::neighbors::ivf_rabitq::io_mode::pinned) {
      return {};
    }
    return {configuration::singleton().get_dataset_conf().base_file};
  }

  auto range_search(const range_query_t<T>* queries,
                    int batch_size,
                    const float* radii,
                    int64_t* row_offsets,
                    algo_base::index_type* indices,
                    float* distances,
                    int64_t capacity) const -> range_search_output override;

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
    property.dataset_memory_type = MemoryType::kHostMmap;
    property.query_memory_type   = MemoryType::kDevice;
    return property;
  }

  void save(const std::string& file) const override;
  void load(const std::string& file) override;
  std::unique_ptr<algo<T>> copy() override;

 private:
  using csr_type = raft::device_csr_matrix<float, int64_t, int64_t, int64_t>;

  /** A shard: its rows, device, resources and index. */
  struct shard {
    int device        = 0;
    bool peer         = false;  // peer access with the first device (both ways)
    int64_t first_row = 0;
    int64_t n_rows    = 0;
    cudaStream_t stream{};
    std::unique_ptr<raft::device_resources> res;  // empty for shard 0 (the benchmark's resources)
    std::shared_ptr<index_type> index;
    std::optional<cuvs::neighbors::range_calibration> calibration;
    std::shared_ptr<raft::device_matrix<T, int64_t, raft::row_major>> device_rows;
    std::shared_ptr<T> pinned_rows;
    ~shard()
    {
      if (stream != nullptr) { cudaStreamDestroy(stream); }
    }
  };

  struct shard_set {
    explicit shard_set(std::vector<int> devices) : shards(devices.size()), threads(devices) {}
    ~shard_set()
    {
      // Free each shard's index and rows on its own device.
      threads.run([&](int s) {
        auto& sh = shards[s];
        sh.index.reset();
        sh.device_rows.reset();
        sh.pinned_rows.reset();
        sh.res.reset();
      });
    }
    std::vector<shard> shards;
    detail::bitplane_shards::shard_threads threads;
  };

  /** Per-copy, per-shard search buffers (on the shard's device). */
  struct shard_call {
    std::optional<rmm::device_uvector<float>> queries, radii;
    std::optional<rmm::device_uvector<int64_t>> offsets, indices;
    std::optional<rmm::device_uvector<float>> distances;
    std::optional<rmm::device_uvector<float>> probe_margin;
    std::shared_ptr<csr_type> fallback;
    range_call_state<float> state;
    // The shard's answer in the memory of the first device (shard 0: its own buffers).
    std::optional<rmm::device_uvector<int64_t>> d0_offsets, d0_indices;
    std::optional<rmm::device_uvector<float>> d0_distances;
    // The per-query statuses of the shard's call when some query was searched again.
    std::vector<cuvs::neighbors::range_status> status;
    int64_t n          = 0;
    int64_t n_rerun    = 0;
    bool copied        = false;
    const int64_t* off = nullptr;
    const int64_t* ids = nullptr;
    const float* dst   = nullptr;
  };

  configured_raft_resources handle_{};
  build_param index_params_;
  int dimension_;
  int device0_ = 0;
  std::shared_ptr<shard_set> set_;
  const T* dataset_    = nullptr;
  size_t dataset_rows_ = 0;
  std::optional<rows_source> attached_source_{};
  cuvs::neighbors::ivf_rabitq::io_mode attached_io_mode_ =
    cuvs::neighbors::ivf_rabitq::io_mode::buffered;  // rows: file, the reader options attached
  uint32_t attached_io_threads_ = 0;
  std::shared_ptr<void> registered_rows_;  // rows: mapped (the whole base set, registered once)
  search_param search_param_;
  std::optional<cuvs::neighbors::range_calibration_params> range_calibration_params_;

  /** An output of this copy, for answers larger than the benchmark's output. */
  struct owned_output {
    std::optional<rmm::device_uvector<int64_t>> offsets, indices;
    std::optional<rmm::device_uvector<float>> distances;
  };
  mutable std::shared_ptr<std::vector<std::unique_ptr<shard_call>>> calls_;
  mutable std::shared_ptr<owned_output> out_;

  [[nodiscard]] auto shard_res(int s) const -> raft::resources&
  {
    auto& sh = set_->shards[s];
    if (s == 0) {
      return const_cast<raft::resources&>(static_cast<const raft::resources&>(handle_));
    }
    return *sh.res;
  }
  [[nodiscard]] auto shard_stream(int s) const -> cudaStream_t
  {
    return s == 0 ? get_sync_stream() : set_->shards[s].stream;
  }
  [[nodiscard]] auto n_shards() const -> int { return static_cast<int>(set_->shards.size()); }

  /** The tuning queries and their ground truth, read once for every shard's calibration. */
  struct tuning_set {
    std::vector<float> queries;
    size_t n_queries = 0;
    size_t dim       = 0;
    range_csr gt;
    std::vector<float> radii;  // the calibration radii (the dataset's if the parameters give none)
  };

  [[nodiscard]] auto read_tuning_set() const -> tuning_set;
  void calibrate(int s, const tuning_set& tune);
  void attach_rows(int s, rows_source source);
  void search_shard(
    int s, const float* queries, int64_t batch, const float* radii, int64_t capacity) const;
};

template <typename T, typename IdxT>
void cuvs_ivf_rabitq_bitplane_shards<T, IdxT>::build(const T* dataset, size_t nrow)
{
  const auto n = static_cast<int64_t>(nrow);
  const int ns = n_shards();
  for (int s = 0; s < ns; s++) {
    auto& sh     = set_->shards[s];
    sh.first_row = n * s / ns;
    sh.n_rows    = n * (s + 1) / ns - sh.first_row;
  }
  // The tuning data, read once: each shard calibrates on the matches in its rows. A failed
  // calibration (for example out of memory next to a large index) must not lose the build, as in
  // the single-GPU wrapper: the shard is saved without margins.
  std::optional<tuning_set> tune;
  if (range_calibration_params_.has_value()) {
    try {
      tune = read_tuning_set();
    } catch (const std::exception& e) {
      log_error("range calibration failed; the shards are saved without margins: %s", e.what());
    }
  }
  set_->threads.run([&](int s) {
    auto& sh      = set_->shards[s];
    auto& res     = shard_res(s);
    const auto t0 = std::chrono::steady_clock::now();
    sh.index      = std::make_shared<index_type>(cuvs::neighbors::ivf_rabitq::build(
      res,
      index_params_,
      raft::make_host_matrix_view<const T, int64_t>(
        dataset + sh.first_row * dimension_, sh.n_rows, dimension_)));
    raft::resource::sync_stream(res);
    log_info("shard %d (GPU %d): rows [%ld, %ld) built in %.1f s",
             s,
             sh.device,
             sh.first_row,
             sh.first_row + sh.n_rows,
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    sh.calibration.reset();
    if (tune.has_value()) {
      try {
        calibrate(s, *tune);
      } catch (const std::exception& e) {
        sh.calibration.reset();
        log_error("shard %d: range calibration failed; the shard is saved without margins: %s",
                  s,
                  e.what());
      }
    }
  });
}

template <typename T, typename IdxT>
auto cuvs_ivf_rabitq_bitplane_shards<T, IdxT>::read_tuning_set() const -> tuning_set
{
  const auto& ds = configuration::singleton().get_dataset_conf();
  if (!ds.range.has_value() || !ds.range->tune_query_file.has_value() ||
      !ds.range->tune_groundtruth_file.has_value()) {
    throw std::runtime_error(
      "range calibration needs the dataset's range.tune_query_file and "
      "range.tune_groundtruth_file");
  }
  tuning_set tune;
  tune.queries = read_range_queries<float>(*ds.range->tune_query_file, tune.n_queries, tune.dim);
  tune.gt      = read_range_csr(*ds.range->tune_groundtruth_file);
  if (tune.gt.offsets.size() != tune.n_queries + 1) {
    throw std::runtime_error(
      "range calibration: the tuning ground truth does not match the queries");
  }
  tune.radii = range_calibration_params_->radii;
  if (tune.radii.empty()) {
    for (const auto& r : ds.range->radii) {
      if (r.radius.has_value()) { tune.radii.push_back(*r.radius); }
    }
  }
  return tune;
}

template <typename T, typename IdxT>
void cuvs_ivf_rabitq_bitplane_shards<T, IdxT>::calibrate(int s, const tuning_set& tune)
{
  auto params = *range_calibration_params_;
  params.alpha /= n_shards();  // union bound over the shards
  params.radii   = tune.radii;
  auto& sh       = set_->shards[s];
  auto& res      = shard_res(s);
  const auto& gt = tune.gt;
  const auto nq  = tune.n_queries;
  const auto lo = sh.first_row, hi = sh.first_row + sh.n_rows;
  // The matches in this shard's rows, as shard row numbers, written straight into pinned host
  // memory: the calibration reads them in place, chunk by chunk.
  auto offsets = detail::bitplane_shards::pinned_array<int64_t>(nq + 1);
  int64_t* off = offsets.first.get();
  off[0]       = 0;
  for (size_t q = 0; q < nq; q++) {
    int64_t c = 0;
    for (auto i = gt.offsets[q]; i < gt.offsets[q + 1]; i++) {
      c += gt.ids[i] >= lo && gt.ids[i] < hi;
    }
    off[q + 1] = off[q] + c;
  }
  const int64_t n_pairs = off[nq];
  auto ids              = detail::bitplane_shards::pinned_array<int64_t>(n_pairs);
  auto dists            = detail::bitplane_shards::pinned_array<float>(n_pairs);
  int64_t* h_ids        = ids.first.get();
  float* h_dists        = dists.first.get();
  for (size_t q = 0, k = 0; q < nq; q++) {
    for (auto i = gt.offsets[q]; i < gt.offsets[q + 1]; i++) {
      if (gt.ids[i] >= lo && gt.ids[i] < hi) {
        h_ids[k]   = gt.ids[i] - lo;
        h_dists[k] = gt.distances[i];
        k++;
      }
    }
  }
  auto stream  = raft::resource::get_cuda_stream(res);
  auto queries = raft::make_device_matrix<float, int64_t>(res, nq, tune.dim);
  raft::copy(queries.data_handle(), tune.queries.data(), tune.queries.size(), stream);
  sh.calibration = cuvs::neighbors::ivf_rabitq::calibrate_range(
    res,
    params,
    *sh.index,
    raft::make_const_mdspan(queries.view()),
    raft::make_device_vector_view<const int64_t, int64_t>(offsets.second, nq + 1),
    raft::make_device_vector_view<const int64_t, int64_t>(ids.second, n_pairs),
    raft::make_device_vector_view<const float, int64_t>(dists.second, n_pairs));
  raft::resource::sync_stream(res);
  // Per radius: the tuning queries with matches in this shard and the margin. At alpha / N the
  // conformal rank exceeds the number of such queries sooner, and the margin is then infinite.
  const auto& cal = *sh.calibration;
  std::ostringstream os;
  for (size_t i = 0; i < cal.radii.size(); i++) {
    os << " " << cal.radii[i] << ": " << (i < cal.n_queries.size() ? cal.n_queries[i] : int64_t{-1})
       << " queries, margin " << cal.margins[i] << ";";
  }
  log_info(
    "shard %d: calibrated at alpha %g on %ld tuning pairs (radius: tuning queries with "
    "matches, margin):%s",
    s,
    params.alpha,
    static_cast<long>(n_pairs),
    os.str().c_str());
  for (size_t i = 0; i < cal.radii.size(); i++) {
    if (!std::isfinite(cal.margins[i])) {
      log_warn(
        "shard %d: the margin at radius %g is infinite (%ld tuning queries with matches are too "
        "few at alpha %g): a calibrated search probes every list of the shard at that radius",
        s,
        cal.radii[i],
        static_cast<long>(i < cal.n_queries.size() ? cal.n_queries[i] : -1),
        params.alpha);
    }
  }
}

template <typename T, typename IdxT>
void cuvs_ivf_rabitq_bitplane_shards<T, IdxT>::attach_rows(int s, rows_source source)
{
  auto& sh     = set_->shards[s];
  auto& res    = shard_res(s);
  auto stream  = raft::resource::get_cuda_stream(res);
  const T* src = dataset_ + sh.first_row * dimension_;
  const auto n = sh.n_rows;
  sh.device_rows.reset();
  sh.pinned_rows.reset();
  if (source == rows_source::mapped) {
    sh.index->update_rows(res, raft::make_host_matrix_view<const T, int64_t>(src, n, dimension_));
  } else if (source == rows_source::file) {
    const auto& ds = configuration::singleton().get_dataset_conf();
    if (ds.subset_first_row != 0 || (ds.subset_size != 0 && ds.subset_size != dataset_rows_)) {
      throw std::runtime_error("rows: file reads the whole base file; it cannot use a subset");
    }
    // Each shard reads its row range of the base file in place (a row file is a region).
    const auto header = cuvs::util::read_bin_file_header(ds.base_file, sizeof(T));
    cuvs::neighbors::ivf_rabitq::row_file file;
    file.path       = ds.base_file;
    file.offset     = header.data_offset + uint64_t(sh.first_row) * dimension_ * sizeof(T);
    file.io_mode    = search_param_.io_mode;
    file.io_threads = search_param_.io_threads;
    sh.index->update_rows(res, file);
  } else if (source == rows_source::device) {
    sh.device_rows = std::make_shared<raft::device_matrix<T, int64_t, raft::row_major>>(
      raft::make_device_matrix<T, int64_t>(res, n, dimension_));
    raft::copy(sh.device_rows->data_handle(), src, n * dimension_, stream);
    sh.index->update_rows(res, raft::make_const_mdspan(sh.device_rows->view()));
  } else {
    T* p = nullptr;
    RAFT_CUDA_TRY(cudaMallocHost(&p, sizeof(T) * n * dimension_));
    sh.pinned_rows     = std::shared_ptr<T>(p, [](T* q) { cudaFreeHost(q); });
    const size_t total = static_cast<size_t>(n) * dimension_;
    const size_t n_threads =
      std::max<size_t>(1, std::min<size_t>(8, std::thread::hardware_concurrency() / n_shards()));
    const size_t step = (total + n_threads - 1) / n_threads;
    std::vector<std::thread> workers;
    for (size_t t = 0; t < n_threads; t++) {
      const size_t b = std::min(total, t * step), e = std::min(total, b + step);
      workers.emplace_back([=] { std::copy(src + b, src + e, p + b); });
    }
    for (auto& w : workers) {
      w.join();
    }
    sh.index->update_rows(res, raft::make_host_matrix_view<const T, int64_t>(p, n, dimension_));
  }
  raft::resource::sync_stream(res);
}

template <typename T, typename IdxT>
void cuvs_ivf_rabitq_bitplane_shards<T, IdxT>::set_search_param(const search_param_base& param,
                                                                const void* filter_bitset)
{
  if (filter_bitset != nullptr) {
    throw std::runtime_error("the IVF-RaBitQ bit-plane index does not support filters");
  }
  if (dataset_ == nullptr) {
    throw std::runtime_error("the bit-plane index needs its dataset rows");
  }
  search_param_ = dynamic_cast<const search_param&>(param);
  if (search_param_.cuda_graph) {
    throw std::runtime_error("shards: cuda_graph is not supported (one graph workspace per GPU)");
  }
  if (search_param_.params.max_k > 0) {
    // The concatenation of the shards' capped rows would hold up to N x max_k pairs.
    throw std::runtime_error("shards: max_k is not supported yet");
  }
  if (search_param_.calibrated && search_param_.probe_margin.has_value()) {
    throw std::runtime_error("give either probe_margin or calibrated, not both");
  }
  if (search_param_.calibrated) {
    for (const auto& sh : set_->shards) {
      if (!sh.calibration.has_value()) {
        throw std::runtime_error(
          "the index has no range calibration: build it with the calibrate build parameter");
      }
    }
  }
  if (search_param_.params.select != cuvs::neighbors::range_select::any) {
    // The concatenation of the shards' rows is sorted by shard, not from the best pair.
    throw std::runtime_error("shards: select: best is not supported yet");
  }
  if (search_param_.row_order != cuvs::neighbors::ivf_rabitq::row_order::dataset) {
    throw std::runtime_error("shards: row_order: index is not supported");
  }
  if (search_param_.host_levels.has_value()) {
    throw std::runtime_error("shards: host_levels is not supported (no level files)");
  }
  // The attach key: the placement and, for file rows, the reader options.
  const bool same_reader =
    search_param_.rows != rows_source::file || (attached_io_mode_ == search_param_.io_mode &&
                                                attached_io_threads_ == search_param_.io_threads);
  if (attached_source_ != search_param_.rows || !same_reader) {
    const auto t0 = std::chrono::steady_clock::now();
    registered_rows_.reset();
    if (search_param_.rows == rows_source::mapped) {
      // Registered once (portable, read through every shard's GPU): every GPU must support it.
      for (const auto& sh : set_->shards) {
        int read_only = 0;
        RAFT_CUDA_TRY(
          cudaDeviceGetAttribute(&read_only, cudaDevAttrHostRegisterReadOnlySupported, sh.device));
        if (read_only == 0) {
          throw std::runtime_error(
            "rows: mapped needs read-only host registration on every GPU (GPU " +
            std::to_string(sh.device) + " lacks it); use rows: host");
        }
      }
      registered_rows_ = register_rows_read_only(dataset_, sizeof(T) * dataset_rows_ * dimension_);
    }
    set_->threads.run([&](int s) { attach_rows(s, search_param_.rows); });
    attached_source_     = search_param_.rows;
    attached_io_mode_    = search_param_.io_mode;
    attached_io_threads_ = search_param_.io_threads;
    log_info("shards: rows attached in %.1f s",
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  calls_.reset();  // per-call buffers (and probe margins) follow the search parameters
}

template <typename T, typename IdxT>
void cuvs_ivf_rabitq_bitplane_shards<T, IdxT>::save(const std::string& file) const
{
  std::ofstream os(file);
  os << "bitplane_shards " << n_shards() << "\n";
  for (const auto& sh : set_->shards) {
    os << sh.first_row << " " << sh.n_rows << "\n";
  }
  os.close();
  set_->threads.run([&](int s) {
    const auto& sh = set_->shards[s];
    const auto f   = file + ".shard" + std::to_string(s);
    cuvs::neighbors::ivf_rabitq::serialize(shard_res(s), f, *sh.index);
    if (sh.calibration.has_value()) {
      std::ofstream cs(f + ".range_calibration", std::ios::binary);
      cuvs::neighbors::serialize_range_calibration(shard_res(s), cs, *sh.calibration);
    } else {
      std::remove((f + ".range_calibration").c_str());  // no stale margins for a new index
    }
  });
}

template <typename T, typename IdxT>
void cuvs_ivf_rabitq_bitplane_shards<T, IdxT>::load(const std::string& file)
{
  std::ifstream is(file);
  std::string tag;
  int ns = 0;
  is >> tag >> ns;
  if (!is || tag != "bitplane_shards" || ns != n_shards()) {
    throw std::runtime_error("not an index of " + std::to_string(n_shards()) + " shards: " + file);
  }
  for (auto& sh : set_->shards) {
    is >> sh.first_row >> sh.n_rows;
  }
  attached_source_.reset();
  calls_.reset();
  set_->threads.run([&](int s) {
    auto& sh = set_->shards[s];
    sh.index.reset();
    sh.device_rows.reset();
    sh.pinned_rows.reset();
  });
  const auto host_before = host_bytes_resident();
  set_->threads.run([&](int s) {
    auto& sh                 = set_->shards[s];
    auto& res                = shard_res(s);
    const auto f             = file + ".shard" + std::to_string(s);
    const auto device_before = device_bytes_in_use();
    sh.index                 = std::make_shared<index_type>(res);
    cuvs::neighbors::ivf_rabitq::deserialize(res,
                                             f,
                                             sh.index.get(),
                                             std::make_optional(index_params_.device_levels),
                                             std::make_optional(index_params_.id_map));
    raft::resource::sync_stream(res);
    log_bitplane_memory<T>("shard " + std::to_string(s),
                           sh.n_rows,
                           dimension_,
                           index_params_,
                           device_bytes_in_use() - device_before,
                           0);
    log_list_sizes(res, *sh.index, "shard " + std::to_string(s));
    sh.calibration.reset();
    std::ifstream cs(f + ".range_calibration", std::ios::binary);
    if (cs) {
      sh.calibration.emplace();
      cuvs::neighbors::deserialize_range_calibration(res, cs, &*sh.calibration);
    }
  });
  log_info("bitplane memory shards: host resident %+.3f GB (all %d shards)",
           (host_bytes_resident() - host_before) / 1e9,
           n_shards());
}

template <typename T, typename IdxT>
std::unique_ptr<algo<T>> cuvs_ivf_rabitq_bitplane_shards<T, IdxT>::copy()
{
  if (benchmark_n_threads > 1) {
    throw std::runtime_error("shards: one benchmark thread only (the shards' threads are shared)");
  }
  auto c = std::make_unique<cuvs_ivf_rabitq_bitplane_shards<T, IdxT>>(*this);
  c->calls_.reset();  // per-copy search buffers
  c->out_.reset();
  return c;
}

template <typename T, typename IdxT>
void cuvs_ivf_rabitq_bitplane_shards<T, IdxT>::search_shard(
  int s, const float* queries, int64_t batch, const float* radii, int64_t capacity) const
{
  auto& sh       = set_->shards[s];
  auto& c        = *(*calls_)[s];
  auto& res      = shard_res(s);
  auto stream    = shard_stream(s);
  const auto dim = static_cast<int64_t>(dimension_);
  auto grow      = [&](auto& buf, size_t n) {
    if (!buf.has_value() || buf->size() < n) { buf.emplace(n, stream); }
  };
  const float* q = queries;
  const float* r = radii;
  if (sh.device != device0_) {
    grow(c.queries, batch * dim);
    grow(c.radii, batch);
    RAFT_CUDA_TRY(cudaMemcpyPeerAsync(
      c.queries->data(), sh.device, queries, device0_, batch * dim * sizeof(float), stream));
    RAFT_CUDA_TRY(cudaMemcpyPeerAsync(
      c.radii->data(), sh.device, radii, device0_, batch * sizeof(float), stream));
    q = c.queries->data();
    r = c.radii->data();
  }
  const float* m_ptr = nullptr;
  int64_t n_m        = 0;
  if (search_param_.probe_margin.has_value()) {
    if (!c.probe_margin.has_value()) {
      c.probe_margin.emplace(1, stream);
      raft::copy(c.probe_margin->data(), &search_param_.probe_margin.value(), 1, stream);
    }
    m_ptr = c.probe_margin->data();
    n_m   = 1;
  } else if (search_param_.calibrated) {
    // Keyed by the benchmark's radius pointer (the staged copy on this device is reused).
    m_ptr = c.state.margins(radii, batch, stream, [&](float* out) {
      cuvs::neighbors::compute_probe_margins(
        res,
        *sh.calibration,
        raft::make_device_vector_view<const float, int64_t>(r, batch),
        raft::make_device_vector_view<float, int64_t>(out, batch));
    });
    n_m   = batch;
  }
  grow(c.offsets, batch + 1);
  grow(c.indices, capacity);
  grow(c.distances, capacity);
  auto params = search_param_.params;
  auto call   = c.state.call(
    res,
    search_param_.cuda_graph,
    q,
    batch,
    dim,
    r,
    m_ptr,
    n_m,
    c.offsets->data(),
    c.indices->data(),
    c.distances->data(),
    capacity,
    [&](const float* qp, const float* rp, const float* mp, int64_t* d_n, auto* d_status) {
      std::optional<raft::device_vector_view<const float, int64_t>> margins = std::nullopt;
      if (mp != nullptr) { margins = raft::make_device_vector_view<const float, int64_t>(mp, n_m); }
      cuvs::neighbors::ivf_rabitq::range_search(
        res,
        params,
        *sh.index,
        raft::make_device_matrix_view<const float, int64_t>(qp, batch, dim),
        raft::make_device_vector_view<const float, int64_t>(rp, batch),
        margins,
        raft::make_device_vector_view<int64_t, int64_t>(c.offsets->data(), batch + 1),
        raft::make_device_vector_view<int64_t, int64_t>(c.indices->data(), capacity),
        std::make_optional(
          raft::make_device_vector_view<float, int64_t>(c.distances->data(), capacity)),
        raft::make_device_scalar_view<int64_t>(d_n),
        std::make_optional(
          raft::make_device_vector_view<cuvs::neighbors::range_status, int64_t>(d_status, batch)));
    });
  c.n       = call.n_neighbors;
  c.n_rerun = call.n_incomplete;
  c.off     = c.offsets->data();
  c.ids     = c.indices->data();
  c.dst     = c.distances->data();
  c.status.clear();
  if (c.n_rerun > 0) {
    // Some queries did not complete in this shard: search only those again (owning form, on the
    // sub-batch) and merge their rows with the others, as the single-GPU wrapper does.
    const auto* h_status = c.state.last_status();
    c.status.assign(h_status, h_status + batch);
    auto merged = c.state.search_incomplete(
      res,
      batch,
      dim,
      q,
      r,
      m_ptr,
      n_m,
      c.offsets->data(),
      c.indices->data(),
      c.distances->data(),
      [&](const float* qs, const float* rs, const float* ms, int64_t n_sub) {
        std::optional<raft::device_vector_view<const float, int64_t>> sub_margins = std::nullopt;
        if (ms != nullptr) {
          sub_margins =
            raft::make_device_vector_view<const float, int64_t>(ms, n_m == 1 ? 1 : n_sub);
        }
        c.fallback = std::make_shared<csr_type>(
          raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, n_sub, sh.n_rows));
        cuvs::neighbors::ivf_rabitq::range_search(
          res,
          params,
          *sh.index,
          raft::make_device_matrix_view<const float, int64_t>(qs, n_sub, dim),
          raft::make_device_vector_view<const float, int64_t>(rs, n_sub),
          sub_margins,
          *c.fallback);
        auto structure = c.fallback->structure_view();
        typename range_call_state<float>::csr_rows out;
        out.row_offsets = structure.get_indptr().data();
        out.indices     = structure.get_indices().data();
        out.distances   = c.fallback->get_elements().data();
        out.n_neighbors = structure.get_nnz();
        return out;
      });
    c.n   = merged.n_neighbors;
    c.off = merged.row_offsets;
    c.ids = merged.indices;
    c.dst = merged.distances;
  }
  // The answer into the first device's memory (if it fits the staging buffers sized there).
  c.copied = false;
  if (sh.device != device0_ && c.d0_indices.has_value() &&
      c.d0_indices->size() >= static_cast<size_t>(c.n)) {
    RAFT_CUDA_TRY(cudaMemcpyPeerAsync(
      c.d0_offsets->data(), device0_, c.off, sh.device, (batch + 1) * sizeof(int64_t), stream));
    RAFT_CUDA_TRY(cudaMemcpyPeerAsync(
      c.d0_indices->data(), device0_, c.ids, sh.device, c.n * sizeof(int64_t), stream));
    RAFT_CUDA_TRY(cudaMemcpyPeerAsync(
      c.d0_distances->data(), device0_, c.dst, sh.device, c.n * sizeof(float), stream));
    c.copied = true;
  }
  RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
}

template <typename T, typename IdxT>
auto cuvs_ivf_rabitq_bitplane_shards<T, IdxT>::range_search(const range_query_t<T>* queries,
                                                            int batch_size,
                                                            const float* radii,
                                                            int64_t* row_offsets,
                                                            algo_base::index_type* indices,
                                                            float* distances,
                                                            int64_t capacity) const
  -> range_search_output
{
  const int ns   = n_shards();
  auto stream0   = get_sync_stream();
  const auto bsz = static_cast<int64_t>(batch_size);
  if (!calls_) {
    calls_ = std::make_shared<std::vector<std::unique_ptr<shard_call>>>();
    calls_->resize(ns);
    set_->threads.run([&](int s) { (*calls_)[s] = std::make_unique<shard_call>(); });
  }
  // Each shard's output (and its staging copy on the first device) holds about 1/N of the
  // benchmark's capacity: a quarter more than an even share. Rows that do not fit are searched
  // again in their shard only (`search_shard`).
  const int64_t shard_capacity =
    ns == 1 ? capacity : std::min(capacity, capacity / ns + capacity / (4 * ns) + 1024);
  for (int s = 1; s < ns; s++) {
    auto& c = *(*calls_)[s];
    if (!c.d0_indices.has_value() || c.d0_indices->size() < static_cast<size_t>(shard_capacity) ||
        c.d0_offsets->size() < static_cast<size_t>(bsz + 1)) {
      c.d0_offsets.emplace(std::max<int64_t>(bsz + 1, 1), stream0);
      c.d0_indices.emplace(std::max<int64_t>(shard_capacity, 1), stream0);
      c.d0_distances.emplace(std::max<int64_t>(shard_capacity, 1), stream0);
      RAFT_CUDA_TRY(cudaStreamSynchronize(stream0));
    }
  }
  set_->threads.run([&](int s) { search_shard(s, queries, bsz, radii, shard_capacity); });

  detail::bitplane_shards::shard_rows in{};
  in.n_shards    = ns;
  int64_t total  = 0;
  bool any_rerun = false;
  for (int s = 0; s < ns; s++) {
    auto& c = *(*calls_)[s];
    if (s > 0 && !c.copied) {
      // Larger than the staging buffers: grow them and copy here.
      c.d0_offsets.emplace(bsz + 1, stream0);
      c.d0_indices.emplace(std::max<int64_t>(c.n, 1), stream0);
      c.d0_distances.emplace(std::max<int64_t>(c.n, 1), stream0);
      const int dev = set_->shards[s].device;
      RAFT_CUDA_TRY(cudaMemcpyPeerAsync(
        c.d0_offsets->data(), device0_, c.off, dev, (bsz + 1) * sizeof(int64_t), stream0));
      RAFT_CUDA_TRY(cudaMemcpyPeerAsync(
        c.d0_indices->data(), device0_, c.ids, dev, c.n * sizeof(int64_t), stream0));
      RAFT_CUDA_TRY(cudaMemcpyPeerAsync(
        c.d0_distances->data(), device0_, c.dst, dev, c.n * sizeof(float), stream0));
    }
    in.offsets[s]   = s == 0 ? c.off : c.d0_offsets->data();
    in.indices[s]   = s == 0 ? c.ids : c.d0_indices->data();
    in.distances[s] = s == 0 ? c.dst : c.d0_distances->data();
    in.first_row[s] = set_->shards[s].first_row;
    total += c.n;
    any_rerun = any_rerun || c.n_rerun > 0;
  }
  // The rerun counters count each query once: a query searched again in several shards is one
  // rerun; it counts as `incomplete` if an internal buffer did not fit in any shard, else as
  // `overflow` if its output did not fit in some shard.
  int64_t n_rerun = 0, n_overflow = 0, n_band = 0;
  if (any_rerun) {
    using status_t = cuvs::neighbors::range_status;
    for (int64_t i = 0; i < bsz; i++) {
      bool rerun = false, overflow = false, band = false;
      for (int s = 0; s < ns; s++) {
        const auto& st = (*calls_)[s]->status;
        if (st.empty()) { continue; }
        rerun    = rerun || st[i] != status_t::complete;
        overflow = overflow || st[i] == status_t::overflow;
        band     = band || st[i] == status_t::incomplete;
      }
      n_rerun += rerun;
      n_band += band;
      n_overflow += overflow && !band;
    }
  }
  int64_t* out_off = row_offsets;
  int64_t* out_ids = indices;
  float* out_dst   = distances;
  if (total > capacity) {
    // Larger than the benchmark's output: an owning output of this copy.
    if (!out_) { out_ = std::make_shared<owned_output>(); }
    if (!out_->indices.has_value() || out_->indices->size() < static_cast<size_t>(total)) {
      out_->indices.emplace(total, stream0);
      out_->distances.emplace(total, stream0);
    }
    if (!out_->offsets.has_value() || out_->offsets->size() < static_cast<size_t>(bsz + 1)) {
      out_->offsets.emplace(bsz + 1, stream0);
    }
    out_off = out_->offsets->data();
    out_ids = out_->indices->data();
    out_dst = out_->distances->data();
  }
  const dim3 grid(static_cast<unsigned>(bsz), 32);
  detail::bitplane_shards::concatenate_rows<<<grid, 256, 0, stream0>>>(
    in, bsz, out_off, out_ids, out_dst);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  RAFT_CUDA_TRY(cudaStreamSynchronize(stream0));
  return {out_off, out_ids, out_dst, total, n_rerun, n_overflow, n_band};
}

}  // namespace cuvs::bench
