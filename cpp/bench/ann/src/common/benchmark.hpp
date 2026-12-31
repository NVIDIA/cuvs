/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "ann_types.hpp"
#include "conf.hpp"
#include "dataset.hpp"
#include "nvtx_stats.hpp"
#include "range_groundtruth.hpp"
#include "range_topk.hpp"
#include "util.hpp"

#include <benchmark/benchmark.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace cuvs::bench {

static inline std::unique_ptr<algo_base> current_algo{nullptr};
static inline std::unique_ptr<algo_property> current_algo_props{nullptr};

using kv_series = std::vector<std::tuple<std::string, std::vector<nlohmann::json>>>;

inline auto apply_overrides(const std::vector<nlohmann::json>& configs,
                            const kv_series& overrides,
                            std::size_t override_idx = 0) -> std::vector<nlohmann::json>
{
  std::vector<nlohmann::json> results{};
  if (override_idx >= overrides.size()) {
    auto n = configs.size();
    for (size_t i = 0; i < n; i++) {
      auto c               = configs[i];
      c["override_suffix"] = n > 1 ? "/" + std::to_string(i) : "";
      results.push_back(c);
    }
    return results;
  }
  auto rec_configs = apply_overrides(configs, overrides, override_idx + 1);
  auto [key, vals] = overrides[override_idx];
  auto n           = vals.size();
  for (size_t i = 0; i < n; i++) {
    const auto& val = vals[i];
    for (auto rc : rec_configs) {
      if (n > 1) {
        rc["override_suffix"] =
          static_cast<std::string>(rc["override_suffix"]) + "/" + std::to_string(i);
      }
      rc[key] = val;
      results.push_back(rc);
    }
  }
  return results;
}

inline auto apply_overrides(const nlohmann::json& config,
                            const kv_series& overrides,
                            std::size_t override_idx = 0)
{
  return apply_overrides(std::vector{config}, overrides, 0);
}

inline void dump_parameters(::benchmark::State& state, nlohmann::json params)
{
  std::string label = "";
  bool label_empty  = true;
  for (auto& [key, val] : params.items()) {
    if (val.is_number()) {
      state.counters.insert({{key, val}});
    } else if (val.is_boolean()) {
      state.counters.insert({{key, val ? 1.0 : 0.0}});
    } else {
      auto kv = key + "=" + val.dump();
      if (label_empty) {
        label = kv;
      } else {
        label += "#" + kv;
      }
      label_empty = false;
    }
  }
  if (!label_empty) { state.SetLabel(label); }
}

inline auto parse_algo_property(algo_property prop, const nlohmann::json& conf) -> algo_property
{
  if (conf.contains("dataset_memory_type")) {
    prop.dataset_memory_type = parse_memory_type(conf.at("dataset_memory_type"));
  }
  if (conf.contains("query_memory_type")) {
    prop.query_memory_type = parse_memory_type(conf.at("query_memory_type"));
  }
  return prop;
};

template <typename T>
void bench_build(::benchmark::State& state,
                 std::shared_ptr<const dataset<T>> dataset,
                 const configuration::index& index,
                 bool force_overwrite,
                 bool no_lap_sync)
{
  // NB: these two thread-local vars can be used within algo wrappers
  cuvs::bench::benchmark_thread_id = state.thread_index();
  cuvs::bench::benchmark_n_threads = state.threads();
  dump_parameters(state, index.build_param);
  if (file_exists(index.file)) {
    if (force_overwrite) {
      log_info("Overwriting file: %s", index.file.c_str());
    } else {
      return state.SkipWithMessage(
        "Index file already exists (use --force to overwrite the index).");
    }
  }

  std::unique_ptr<algo<T>> algo;
  try {
    algo = create_algo<T>(index.algo, dataset->distance(), dataset->dim(), index.build_param);
  } catch (const std::exception& e) {
    return state.SkipWithError("Failed to create an algo: " + std::string(e.what()));
  }

  const auto algo_property = parse_algo_property(algo->get_preference(), index.build_param);

  const T* base_set      = dataset->base_set(algo_property.dataset_memory_type);
  std::size_t index_size = dataset->base_set_size();

  cuda_timer gpu_timer{algo};
  {
    nvtx_stats nvtx_stats{state};
    nvtx_case nvtx{state.name()};
    /* Note: GPU timing

    The GPU time is measured between construction and destruction of `cuda_lap` objects (`gpu_all`
    and `gpu_lap` variables) and added to the `gpu_timer` object.

    We sync with the GPU (cudaEventSynchronize) either each iteration (lifetime of the `gpu_lap`
    variable) or once per benchmark loop (lifetime of the `gpu_all` variable). The decision is

    controlled by the `no_lap_sync` argument. In either case, we need at least one sync throughout
    the benchmark loop to make sure the GPU has finished its work before we measure the total run
    time.
    */
    [[maybe_unused]] auto gpu_all = gpu_timer.lap(no_lap_sync);
    for (auto _ : state) {
      [[maybe_unused]] auto ntx_lap = nvtx.lap();
      [[maybe_unused]] auto gpu_lap = gpu_timer.lap(!no_lap_sync);
      try {
        algo->build(base_set, index_size);
      } catch (const std::exception& e) {
        state.SkipWithError(std::string(e.what()));
      }
    }
  }
  if (gpu_timer.active()) {
    state.counters.insert({"GPU", {gpu_timer.total_time(), benchmark::Counter::kAvgIterations}});
  }
  state.counters.insert({{"index_size", index_size}});

  if (state.skipped()) { return; }
  make_sure_parent_dir_exists(index.file);
  algo->save(index.file);
}

template <typename T>
void bench_search(::benchmark::State& state,
                  const configuration::index& index,
                  std::size_t search_param_ix,
                  std::shared_ptr<const dataset<T>> dataset,
                  bool no_lap_sync)
{
  // NB: these two thread-local vars can be used within algo wrappers
  cuvs::bench::benchmark_thread_id = state.thread_index();
  cuvs::bench::benchmark_n_threads = state.threads();
  std::size_t queries_processed    = 0;

  const auto& sp_json = index.search_params[search_param_ix];

  if (state.thread_index() == 0) { dump_parameters(state, sp_json); }

  // NB: `k` and `n_queries` are guaranteed to be populated in conf.cpp
  const std::uint32_t k = sp_json["k"];
  // Amount of data processes in one go
  const std::size_t n_queries = sp_json["n_queries"];
  // Round down the query data to a multiple of the batch size to loop over full batches of data
  const std::size_t query_set_size = (dataset->query_set_size() / n_queries) * n_queries;

  if (dataset->query_set_size() < n_queries) {
    std::stringstream msg;
    msg << "Not enough queries in benchmark set. Expected " << n_queries << ", actual "
        << dataset->query_set_size();
    state.SkipWithError(msg.str());
    return;
  }

  // Each thread start from a different offset, so that the queries that they process do not
  // overlap.
  std::ptrdiff_t batch_offset   = (state.thread_index() * n_queries) % query_set_size;
  std::ptrdiff_t queries_stride = state.threads() * n_queries;
  // Output is saved into a contiguous buffer (separate buffers for each thread).
  std::ptrdiff_t out_offset = 0;

  const T* query_set = nullptr;

  if (!file_exists(index.file)) {
    state.SkipWithError("Index file is missing. Run the benchmark in the build mode first.");
    return;
  }

  /**
   * Make sure the first thread loads the algo and dataset
   */
  progress_barrier load_barrier{};
  if (load_barrier.arrive(1) == 0) {
    // algo is static to cache it between close search runs to save time on index loading
    static std::string index_file = "";
    if (index.file != index_file) {
      current_algo.reset();
      index_file = index.file;
    }

    std::unique_ptr<typename algo<T>::search_param> search_param;
    algo<T>* a;
    try {
      if (!current_algo || (a = dynamic_cast<algo<T>*>(current_algo.get())) == nullptr) {
        auto ualgo =
          create_algo<T>(index.algo, dataset->distance(), dataset->dim(), index.build_param);
        a = ualgo.get();
        a->load(index_file);
        current_algo = std::move(ualgo);
      }
      search_param = create_search_param<T>(index.algo, sp_json);
    } catch (const std::exception& e) {
      state.SkipWithError("Failed to create an algo: " + std::string(e.what()));
      return;
    }

    current_algo_props =
      std::make_unique<algo_property>(std::move(parse_algo_property(a->get_preference(), sp_json)));

    if (search_param->needs_dataset()) {
      try {
        a->set_search_dataset(dataset->base_set(current_algo_props->dataset_memory_type),
                              dataset->base_set_size());
      } catch (const std::exception& ex) {
        state.SkipWithError("The algorithm '" + index.name +
                            "' requires the base set, but it's not available. " +
                            "Exception: " + std::string(ex.what()));
        return;
      }
    }
    try {
      a->set_search_param(*search_param,
                          dataset->filter_bitset(current_algo_props->dataset_memory_type));
    } catch (const std::exception& ex) {
      state.SkipWithError("An error occurred setting search parameters: " + std::string(ex.what()));
      return;
    }

    query_set = dataset->query_set(current_algo_props->query_memory_type);
    load_barrier.arrive(state.threads());
  } else {
    // All other threads will wait for the first thread to initialize the algo.
    load_barrier.wait(state.threads() * 2);
    // gbench ensures that all threads are synchronized at the start of the benchmark loop.
    // We are accessing shared variables (like current_algo, current_algo_probs) before the
    // benchmark loop, therefore the synchronization here is necessary.
  }
  query_set = dataset->query_set(current_algo_props->query_memory_type);

  /**
   * Each thread will manage its own outputs
   */
  using index_type                 = algo_base::index_type;
  constexpr size_t kAlignResultBuf = 64;
  size_t result_elem_count         = k * query_set_size;
  result_elem_count =
    ((result_elem_count + kAlignResultBuf - 1) / kAlignResultBuf) * kAlignResultBuf;
  auto& result_buf =
    get_result_buffer_from_global_pool(result_elem_count * (sizeof(float) + sizeof(index_type)));
  auto* neighbors_ptr =
    reinterpret_cast<index_type*>(result_buf.data(current_algo_props->query_memory_type));
  auto* distances_ptr = reinterpret_cast<float*>(neighbors_ptr + result_elem_count);

  {
    nvtx_stats nvtx_stats{state};
    nvtx_case nvtx{state.name()};

    std::unique_ptr<algo<T>> a{nullptr};
    try {
      dynamic_cast<algo<T>*>(current_algo.get())->copy().swap(a);
    } catch (const std::exception& e) {
      state.SkipWithError("Algo::copy: " + std::string(e.what()));
      return;
    }
    // Initialize with algo, so that the timer.lap() object can sync with algo::get_sync_stream()
    cuda_timer gpu_timer{a};
    auto start = std::chrono::high_resolution_clock::now();
    {
      /* See the note above: GPU timing */
      [[maybe_unused]] auto gpu_all = gpu_timer.lap(no_lap_sync);
      for (auto _ : state) {
        [[maybe_unused]] auto ntx_lap = nvtx.lap();
        [[maybe_unused]] auto gpu_lap = gpu_timer.lap(!no_lap_sync);
        try {
          a->search(query_set + batch_offset * dataset->dim(),
                    n_queries,
                    k,
                    neighbors_ptr + out_offset * k,
                    distances_ptr + out_offset * k);
        } catch (const std::exception& e) {
          state.SkipWithError("Benchmark loop: " + std::string(e.what()));
          break;
        }

        // advance to the next batch
        batch_offset = (batch_offset + queries_stride) % query_set_size;
        out_offset   = (out_offset + n_queries) % query_set_size;

        queries_processed += n_queries;
      }
    }
    auto end      = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::duration<double>>(end - start).count();
    if (state.thread_index() == 0) { state.counters.insert({{"end_to_end", duration}}); }
    state.counters.insert({"Latency", {duration, benchmark::Counter::kAvgIterations}});

    if (gpu_timer.active()) {
      state.counters.insert({"GPU", {gpu_timer.total_time(), benchmark::Counter::kAvgIterations}});
    }
  }

  state.SetItemsProcessed(queries_processed);

  // This will be the total number of queries across all threads
  state.counters.insert({{"total_queries", queries_processed}});

  if (state.skipped()) { return; }

  // Record the estimated work: each counter only if the algorithm provides its estimate.
  const auto work      = dynamic_cast<algo<T>*>(current_algo.get())->estimate_work(n_queries, k);
  const auto n_batches = queries_processed / n_queries;
  if (work.bytes) { state.SetBytesProcessed(*work.bytes * n_batches); }
  if (work.flops) {
    state.counters.insert({"flops", {*work.flops * n_batches, benchmark::Counter::kIsRate}});
  }

  // Each thread calculates recall on their partition of queries.
  // evaluate recall
  if (dataset->max_k() >= k && dataset->gt_maps().has_value()) {
    // gt_maps[i] is a hash map of {id, neighbor_rank} for query i
    const auto& gt_maps = dataset->gt_maps();
    result_buf.transfer_data(MemoryType::kHost, current_algo_props->query_memory_type);
    auto* neighbors_host    = reinterpret_cast<index_type*>(result_buf.data(MemoryType::kHost));
    std::size_t rows        = std::min(queries_processed, query_set_size);
    std::size_t match_count = 0;
    std::size_t total_count = 0;

    // Map result-buffer row -> original query index using the same stride as the
    // timed search loop. Parallelize once over all `rows` (not once per search
    // batch): when n_queries==1 the old per-batch spawn/join dominated wall time.
    const size_t start_batch_offset = (state.thread_index() * n_queries) % query_set_size;
    auto orig_query_idx             = [&](size_t i_out_idx) -> size_t {
      const size_t batch_num  = i_out_idx / n_queries;
      const size_t i_in_batch = i_out_idx % n_queries;
      const size_t batch_offset =
        (start_batch_offset + batch_num * queries_stride) % query_set_size;
      return batch_offset + i_in_batch;
    };

    // Avoid CPU oversubscription when parallelizing recall calculation
    int num_workers =
      static_cast<int>(std::thread::hardware_concurrency()) / benchmark_n_threads;  // includes main
    if (num_workers < 1) { num_workers = 1; }
    // No benefit from more workers than rows
    num_workers                  = std::min(num_workers, std::max(1, static_cast<int>(rows)));
    const int num_helper_threads = num_workers - 1;

    std::vector<std::thread> recall_workers;
    recall_workers.reserve(num_helper_threads);
    std::vector<std::size_t> local_match_count(num_workers, 0);
    std::vector<std::size_t> local_total_count(num_workers, 0);

    auto recall_range = [&](size_t start, size_t end, int tid) {
      for (size_t i_out_idx = start; i_out_idx < end; ++i_out_idx) {
        auto* candidates       = neighbors_host + i_out_idx * k;
        auto [matching, total] = gt_maps->count_matches(orig_query_idx(i_out_idx), candidates, k);
        local_match_count[tid] += matching;
        local_total_count[tid] += total;
      }
    };

    const size_t chunk_size = rows / static_cast<size_t>(num_workers);
    const size_t remainder  = rows % static_cast<size_t>(num_workers);
    size_t start            = 0;
    for (int tid = 0; tid < num_helper_threads; ++tid) {
      size_t end = start + chunk_size + (static_cast<size_t>(tid) < remainder ? 1 : 0);
      recall_workers.emplace_back(recall_range, start, end, tid);
      start = end;
    }
    // main thread works on last chunk
    recall_range(start, rows, num_helper_threads);
    for (auto& worker : recall_workers) {
      worker.join();
    }
    match_count = std::accumulate(local_match_count.begin(), local_match_count.end(), size_t{0});
    total_count = std::accumulate(local_total_count.begin(), local_total_count.end(), size_t{0});

    double actual_recall = static_cast<double>(match_count) / static_cast<double>(total_count);
    /* NOTE: recall in the throughput mode & filtering

    When filtering is enabled, `total_count` may vary between individual threads, but we still take
    the simple average across in-thread recalls. Strictly speaking, this is incorrect, but it's good
    enough under assumption that the filtering is more-or-less uniform.
    */
    state.counters.insert({"Recall", {actual_recall, benchmark::Counter::kAvgThreads}});
  }
}

/** Device-side inputs of the range-search mode, released before the CUDA resources go away. */
struct range_inputs_base {
  virtual ~range_inputs_base() = default;
  virtual void release()       = 0;
};

namespace detail {
inline std::vector<std::shared_ptr<range_inputs_base>> range_inputs_registry;

/** Open-loop serving mode of the range benchmarks (`--mode=open_loop`). */
struct open_loop_conf {
  bool enabled        = false;
  double arrival_rate = 0;   // queries per second (Poisson)
  double duration     = 10;  // measured seconds
  double warmup       = 2;   // seconds at the start that are not measured
  int servers         = 1;   // server threads (batches in flight)
  uint64_t seed       = 7;   // seed of the arrival process
  /** The most arrivals of one experiment (rate x (warm-up + duration)); larger runs are rejected.
   */
  static constexpr double kMaxArrivals = double{1 << 24};
};
inline open_loop_conf open_loop{};

/**
 * The memory of `b` in `loc`, or an error naming `what` and its size: ws_buffer::data returns null
 * when its allocation fails, and the range mode's buffers are outputs of the searches, which must
 * not be handed a null pointer. The failed allocation's error (not sticky) is cleared, so that the
 * context stays usable.
 */
inline auto checked_data(const ws_buffer& b, MemoryType loc, const char* what) -> void*
{
  void* p = b.data(loc);
  if (p == nullptr && b.size() > 0) {
    size_t free_bytes = 0, total_bytes = 0;
#ifndef BUILD_CPU_ONLY
    (void)cudaGetLastError();
    (void)cudaMemGetInfo(&free_bytes, &total_bytes);
#endif
    throw std::runtime_error(
      std::string("out of ") + (loc == MemoryType::kDevice ? "device" : "host") +
      " memory: " + what + " of " + std::to_string(b.size()) + " bytes (device free " +
      std::to_string(free_bytes) + " of " + std::to_string(total_bytes) + " bytes)");
  }
  return p;
}

/** Whether an error is the device running out of memory (checked buffers, rmm, raft, cudaMalloc) */
inline auto is_out_of_device_memory(const std::exception& e) -> bool
{
  const std::string m = e.what();
  for (const char* s : {"out of device memory",
                        "out_of_memory",
                        "Failed to allocate",
                        "cudaErrorMemoryAllocation",
                        "cudaMalloc failed with code 2"}) {
    if (m.find(s) != std::string::npos) { return true; }
  }
  return false;
}

/**
 * The rows of the top-k path's refine in pinned host memory, as the pointer its re-score kernel
 * reads them through (over the bus). The dataset holds one copy of its rows: a device copy moves to
 * host memory first (which frees it), a host copy is pinned in place, pinned rows stay as they are.
 */
template <typename T, typename DatasetT>
auto host_refine_rows(const DatasetT& dataset) -> const T*
{
#ifndef BUILD_CPU_ONLY
  bool on_device = true;
  try {
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, dataset.base_set()) == cudaSuccess) {
      on_device = attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged;
    }
  } catch (const std::exception&) {
    // A device copy that cannot be allocated: it is moved to host memory as well.
  }
  (void)cudaGetLastError();
  if (on_device) { (void)dataset.base_set(MemoryType::kHost); }
  const T* rows = dataset.base_set(MemoryType::kHostPinned);
  void* mapped  = nullptr;
  if (cudaHostGetDevicePointer(&mapped, const_cast<T*>(rows), 0) != cudaSuccess) {
    (void)cudaGetLastError();
    throw std::runtime_error("the pinned refine rows are not accessible from the device");
  }
  return reinterpret_cast<const T*>(mapped);
#else
  return dataset.base_set(MemoryType::kHost);
#endif
}

/**
 * The scratch of the range mode's top-k path (candidates, scores, flags, counts) for one caller of
 * one benchmark: released when it ends (once the device is idle), so that each configuration starts
 * with the memory a fresh process would have, whatever the top-k of an earlier one.
 */
class topk_scratch {
 public:
  topk_scratch() = default;
  explicit topk_scratch(size_t size)
    : buf_{std::make_unique<ws_buffer>(size, get_stream_from_global_pool())}
  {
  }
  topk_scratch(topk_scratch&&) noexcept = default;
  auto operator=(topk_scratch&& other) noexcept -> topk_scratch&
  {
    if (this != &other) {
      release();
      buf_ = std::move(other.buf_);
    }
    return *this;
  }
  topk_scratch(const topk_scratch&)                    = delete;
  auto operator=(const topk_scratch&) -> topk_scratch& = delete;
  ~topk_scratch() noexcept { release(); }
  [[nodiscard]] auto buffer() const -> const ws_buffer& { return *buf_; }

 private:
  void release() noexcept
  {
#ifndef BUILD_CPU_ONLY
    // the searches that wrote it run on other streams
    if (buf_) { (void)cudaDeviceSynchronize(); }
#endif
    buf_.reset();
  }
  std::unique_ptr<ws_buffer> buf_;
};

inline void copy_to_host(void* dst, const void* src, size_t bytes)
{
  if (bytes == 0) { return; }
#ifndef BUILD_CPU_ONLY
  cudaMemcpy(dst, src, bytes, cudaMemcpyDefault);
#else
  std::memcpy(dst, src, bytes);
#endif
}

inline void copy_to_device(void* dst, const void* src, size_t bytes)
{
  if (bytes == 0) { return; }
#ifndef BUILD_CPU_ONLY
  cudaMemcpy(dst, src, bytes, cudaMemcpyDefault);
#else
  std::memcpy(dst, src, bytes);
#endif
}

inline void sync_stream([[maybe_unused]] cudaStream_t stream)
{
#ifndef BUILD_CPU_ONLY
  cudaStreamSynchronize(stream);
#endif
}

/** GPU time of every batch from a pair of events on the algorithm's stream. */
struct batch_events {
  std::vector<double> times;

  explicit batch_events([[maybe_unused]] const algo_gpu* algo)
  {
#ifndef BUILD_CPU_ONLY
    if (algo == nullptr) { return; }
    stream_ = algo->get_sync_stream();
    cudaEventCreate(&start_);
    cudaEventCreate(&stop_);
    active_ = true;
#endif
  }
  batch_events(const batch_events&)                    = delete;
  auto operator=(const batch_events&) -> batch_events& = delete;
  ~batch_events()
  {
#ifndef BUILD_CPU_ONLY
    if (active_) {
      cudaEventDestroy(start_);
      cudaEventDestroy(stop_);
    }
#endif
  }
  void start()
  {
#ifndef BUILD_CPU_ONLY
    if (active_) { cudaEventRecord(start_, stream_); }
#endif
  }
  void stop()
  {
#ifndef BUILD_CPU_ONLY
    if (!active_) { return; }
    cudaEventRecord(stop_, stream_);
    cudaEventSynchronize(stop_);
    float ms = 0;
    cudaEventElapsedTime(&ms, start_, stop_);
    times.push_back(ms * 1e-3);
#endif
  }

 private:
  bool active_ = false;
#ifndef BUILD_CPU_ONLY
  cudaStream_t stream_ = nullptr;
  cudaEvent_t start_   = nullptr;
  cudaEvent_t stop_    = nullptr;
#endif
};
}  // namespace detail

/**
 * Inputs of the range-search mode for one radius: the queries (in the range query type of the
 * dataset), the radius of each query, and the ground truth.
 */
template <typename QT>
struct range_inputs : public range_inputs_base {
  std::string radius_name;
  std::shared_ptr<const range_groundtruth> groundtruth;
  size_t n_queries = 0;
  size_t dim       = 0;
  std::unique_ptr<ws_buffer> queries;
  std::unique_ptr<ws_buffer> radii;
  /** The queries in the dataset type, on the device (input of the top-k path's search). */
  mutable std::unique_ptr<ws_buffer> base_type_queries_;

  void release() override
  {
    queries.reset();
    radii.reset();
    base_type_queries_.reset();
  }

  /** The queries in the dataset type `T` on the device (converted once). */
  template <typename T>
  [[nodiscard]] auto base_type_queries() const -> const T*
  {
    if constexpr (std::is_same_v<T, QT>) {
      return query_data(MemoryType::kDevice);
    } else {
#ifndef BUILD_CPU_ONLY
      if (!base_type_queries_) {
        // Kept only once converted: after a failure, the next call allocates and converts again.
        auto stream     = get_stream_from_global_pool();
        auto buf        = std::make_unique<ws_buffer>(n_queries * dim * sizeof(T), stream);
        auto* converted = reinterpret_cast<T*>(
          detail::checked_data(*buf, MemoryType::kDevice, "the top-k queries"));
        topk_range_ops_instance<T>.convert_queries(
          query_data(MemoryType::kDevice), converted, n_queries * dim, stream);
        detail::sync_stream(stream);
        base_type_queries_ = std::move(buf);
      }
      return reinterpret_cast<const T*>(
        detail::checked_data(*base_type_queries_, MemoryType::kDevice, "the top-k queries"));
#else
      throw std::runtime_error("the top-k path of the range mode needs a GPU build");
#endif
    }
  }

  /** Queries in the given memory type. */
  [[nodiscard]] auto query_data(MemoryType mem) const -> const QT*
  {
    // Allocated (and checked) before the copy, which would otherwise copy to a null buffer.
    auto* p = detail::checked_data(*queries, mem, "the range queries");
    if (mem == MemoryType::kDevice) {
      queries->transfer_data(MemoryType::kDevice, MemoryType::kHost);
    }
    return reinterpret_cast<const QT*>(p);
  }
  /** Radii in the given memory type. */
  [[nodiscard]] auto radii_data(MemoryType mem) const -> const float*
  {
    auto* p = detail::checked_data(*radii, mem, "the range radii");
    if (mem == MemoryType::kDevice) {
      radii->transfer_data(MemoryType::kDevice, MemoryType::kHost);
    }
    return reinterpret_cast<const float*>(p);
  }
};

template <typename QT>
auto make_range_inputs(const configuration::dataset_conf& dataset_conf,
                       const std::string& radius_name) -> std::shared_ptr<range_inputs<QT>>
{
  if (!dataset_conf.range.has_value()) {
    throw std::runtime_error("dataset '" + dataset_conf.name + "' has no range configuration");
  }
  const auto& rc = *dataset_conf.range;
  auto it        = std::find_if(
    rc.radii.begin(), rc.radii.end(), [&](const auto& r) { return r.name == radius_name; });
  if (it == rc.radii.end()) {
    throw std::runtime_error("dataset '" + dataset_conf.name + "' has no radius '" + radius_name +
                             "'");
  }
  auto in         = std::make_shared<range_inputs<QT>>();
  in->radius_name = radius_name;
  in->groundtruth = std::make_shared<range_groundtruth>(it->groundtruth_file,
                                                        dataset_conf.distance == "inner_product",
                                                        rc.tie_tolerance,
                                                        it->radius,
                                                        it->radii_file,
                                                        rc.eta);
  size_t n_rows = 0, n_cols = 0;
  auto host_queries =
    read_range_queries<QT>(rc.query_file.value_or(dataset_conf.query_file), n_rows, n_cols);
  if (n_rows != in->groundtruth->n_queries()) {
    throw std::runtime_error("the range ground truth of radius '" + radius_name + "' has " +
                             std::to_string(in->groundtruth->n_queries()) +
                             " queries, the query file " + std::to_string(n_rows));
  }
  in->n_queries = n_rows;
  in->dim       = n_cols;
  auto stream   = get_stream_from_global_pool();
  in->queries   = std::make_unique<ws_buffer>(host_queries.size() * sizeof(QT), stream);
  std::memcpy(detail::checked_data(*in->queries, MemoryType::kHost, "the range queries"),
              host_queries.data(),
              host_queries.size() * sizeof(QT));
  const auto& radii = in->groundtruth->radii();
  in->radii         = std::make_unique<ws_buffer>(radii.size() * sizeof(float), stream);
  std::memcpy(detail::checked_data(*in->radii, MemoryType::kHost, "the range radii"),
              radii.data(),
              radii.size() * sizeof(float));
  detail::range_inputs_registry.push_back(in);
  return in;
}

/** Percentile (nearest rank) of a sample. */
inline auto percentile(std::vector<double> v, double p) -> double
{
  if (v.empty()) { return 0.0; }
  std::sort(v.begin(), v.end());
  auto rank = static_cast<size_t>(std::ceil(p / 100.0 * static_cast<double>(v.size())));
  rank      = std::min(std::max<size_t>(rank, 1), v.size());
  return v[rank - 1];
}

namespace detail {
/** The read calls and storage bytes of this process so far (Linux `/proc/self/io`; 0 elsewhere). */
struct io_counts {
  uint64_t reads = 0;
  uint64_t bytes = 0;
};
inline auto process_io() -> io_counts
{
  io_counts c;
  std::ifstream f("/proc/self/io");
  std::string key;
  uint64_t value = 0;
  while (f >> key >> value) {
    if (key == "syscr:") { c.reads = value; }
    if (key == "read_bytes:") { c.bytes = value; }
  }
  return c;
}

/** The per-query quality log of the range mode (`--range_query_log=<file>`; empty: none). */
inline std::string range_query_log;  // NOLINT
/** The returned pairs of the range quality pass (`--range_pairs_out=<prefix>`; empty: none). */
inline std::string range_pairs_out;  // NOLINT

/**
 * The page-cache protocol of the files a range search reads while it searches (`cache: cold |
 * warm`). Cold evicts the files' pages from the page cache with
 * `posix_fadvise(POSIX_FADV_DONTNEED)`: only these files' clean pages, no privileges needed and no
 * other file touched. A search that reads files must state the protocol; for one that reads none,
 * it does not apply.
 */
class page_cache {
 public:
  page_cache() = default;
  page_cache(const std::vector<std::string>& files, const std::string& mode)
  {
    if (files.empty()) { return; }
    if (mode != "cold" && mode != "warm") {
      throw std::runtime_error(mode.empty()
                                 ? "this search reads files: give `cache: cold` or `cache: warm`"
                                 : "invalid cache: '" + mode + "' (cold or warm)");
    }
    cold_ = mode == "cold";
    for (const auto& f : files) {
      const int fd = ::open(f.c_str(), O_RDONLY | O_CLOEXEC);
      if (fd < 0) { throw std::runtime_error("cache: cannot open '" + f + "'"); }
      fds_.push_back(fd);
    }
  }
  page_cache(const page_cache&)                    = delete;
  auto operator=(const page_cache&) -> page_cache& = delete;
  page_cache(page_cache&& o) noexcept : fds_(std::move(o.fds_)), cold_(o.cold_) { o.fds_.clear(); }
  auto operator=(page_cache&& o) noexcept -> page_cache&
  {
    std::swap(fds_, o.fds_);
    std::swap(cold_, o.cold_);
    return *this;
  }
  ~page_cache() noexcept
  {
    for (int fd : fds_) {
      ::close(fd);
    }
  }
  [[nodiscard]] auto active() const -> bool { return !fds_.empty(); }
  [[nodiscard]] auto cold() const -> bool { return active() && cold_; }
  [[nodiscard]] auto warm() const -> bool { return active() && !cold_; }
  /** Evicts the files' pages; returns the seconds it took. */
  auto drop() const -> double
  {
    const auto t0 = std::chrono::steady_clock::now();
    for (int fd : fds_) {
      if (const int rc = ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); rc != 0) {
        throw std::runtime_error(std::string("cache: cold: posix_fadvise: ") + std::strerror(rc));
      }
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  /** The share of the files' pages in the page cache (mincore over read-only mappings). */
  [[nodiscard]] auto resident_share() const -> double
  {
    const auto page   = static_cast<uint64_t>(::sysconf(_SC_PAGESIZE));
    uint64_t resident = 0;
    uint64_t total    = 0;
    std::vector<unsigned char> in_core;
    for (int fd : fds_) {
      struct stat st{};
      if (::fstat(fd, &st) != 0 || st.st_size <= 0) { continue; }
      const auto size           = static_cast<uint64_t>(st.st_size);
      constexpr uint64_t kChunk = uint64_t{1} << 30;  // a multiple of the page size
      for (uint64_t off = 0; off < size; off += kChunk) {
        const uint64_t len = std::min(kChunk, size - off);
        void* p = ::mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, static_cast<off_t>(off));
        if (p == MAP_FAILED) { return std::numeric_limits<double>::quiet_NaN(); }
        in_core.assign((len + page - 1) / page, 0);
        if (::mincore(p, len, in_core.data()) == 0) {
          for (auto v : in_core) {
            resident += v & 1;
          }
        }
        ::munmap(p, len);
        total += in_core.size();
      }
    }
    return total == 0 ? 0.0 : static_cast<double>(resident) / static_cast<double>(total);
  }

 private:
  std::vector<int> fds_;
  bool cold_ = true;
};
}  // namespace detail

template <typename T>
void bench_range_search(::benchmark::State& state,
                        const configuration::index& index,
                        std::size_t search_param_ix,
                        std::shared_ptr<const dataset<T>> dataset,
                        std::shared_ptr<const range_inputs<range_query_t<T>>> inputs,
                        bool no_lap_sync,
                        std::string latency_log)
{
  using QT                         = range_query_t<T>;
  cuvs::bench::benchmark_thread_id = state.thread_index();
  cuvs::bench::benchmark_n_threads = state.threads();
  std::size_t queries_processed    = 0;

  // A sticky CUDA error (a kernel fault such as an illegal address) makes every later CUDA call of
  // the process fail. The first one is recorded once: when the configuration that caused it ends
  // skipped (`poison_guard`), or at the entry of the next run, before any work of its own. Found at
  // the entry of the configuration that ran last (`last_config`, whose previous run ended
  // unskipped with the fault pending), it is that configuration's own error; found at any other
  // entry, it was left by an earlier benchmark or by unsynchronized work. From then on, every run
  // of the configuration that owns it fails with "CUDA error <error> in an earlier run of this
  // configuration (...)", and every other configuration of the process, including the finder of a
  // fault that is not its own, is not run: "not run: context poisoned by <error>, config <name>"
  // (or ", found at the entry of <name>", which names the finder; the source is likely the
  // benchmark that ran just before it, unless an untracked k-NN benchmark ran in between). A
  // benchmark process runs one dataset type and starts clean.
  static std::mutex poisoned_mutex;
  static std::string poisoned_error, poisoned_where, poisoned_config, last_config;
  auto sticky_error = []() -> std::string {
#ifndef BUILD_CPU_ONLY
    (void)cudaGetLastError();                 // clears a non-sticky error (a failed allocation)
    cudaError_t e = cudaDeviceSynchronize();  // reports a fault still in flight
    if (e == cudaSuccess) { e = cudaPeekAtLastError(); }
    if (e != cudaSuccess) {
      return std::string(cudaGetErrorName(e)) + " (" + cudaGetErrorString(e) + ")";
    }
#endif
    return {};
  };
  {
    std::lock_guard<std::mutex> lock(poisoned_mutex);
    if (poisoned_error.empty()) {
      poisoned_error = sticky_error();
      if (!poisoned_error.empty()) { poisoned_where = "found at the entry of " + state.name(); }
      // found after a run of this same configuration that did not end skipped: its own fault
      if (!poisoned_error.empty() && last_config == state.name()) {
        poisoned_where  = "config " + state.name();
        poisoned_config = state.name();
      }
    }
    last_config = state.name();
    if (!poisoned_error.empty() && poisoned_config == state.name()) {
      state.SkipWithError(
        "CUDA error " + poisoned_error +
        " in an earlier run of this configuration (its warm-up or an earlier repetition)");
      return;
    }
    if (!poisoned_error.empty()) {
      state.SkipWithError("not run: context poisoned by " + poisoned_error + ", " + poisoned_where);
      return;
    }
  }
  struct poison_check {
    ::benchmark::State& state;
    decltype(sticky_error)& check;
    ~poison_check()
    {
      if (!state.skipped()) { return; }
      auto e = check();
      if (e.empty()) { return; }
      std::lock_guard<std::mutex> lock(poisoned_mutex);
      if (poisoned_error.empty()) {
        poisoned_error  = e;
        poisoned_where  = "config " + state.name();
        poisoned_config = state.name();
      }
    }
  } poison_guard{state, sticky_error};

  const auto& sp_json = index.search_params[search_param_ix];
  if (state.thread_index() == 0) { dump_parameters(state, sp_json); }

  // The top-k path: any top-k algorithm answers a range search as "search the `topk` nearest
  // candidates, optionally score them exactly against the dataset (`refine`), keep those within
  // the radius". Without `topk`, the algorithm's own range search is used.
  const bool topk_path        = sp_json.contains("topk");
  const int64_t topk          = topk_path ? sp_json.at("topk").get<int64_t>() : 0;
  const bool refine           = topk_path && sp_json.value("refine", false);
  const bool larger_is_better = dataset->distance() == "inner_product";
  // Where the refine rows live: on the device (`refine_rows: device`), in pinned host memory read
  // over the bus (`host`), or `auto` (the default): on the device, moving to host memory when their
  // device copy leaves the untimed set-up too little memory, for the algorithms whose stock search
  // has its own refine (CAGRA, IVF-PQ: a refine there replaces theirs). For the others `auto` is
  // the device: the refine is an add-on of this mode, and an add-on that does not fit fails.
  const std::string refine_rows_mode = sp_json.value("refine_rows", std::string{"auto"});
  const bool stock_refines           = index.algo == "cuvs_cagra" || index.algo == "cuvs_ivf_pq";
  const bool rows_fallback =
    refine && refine_rows_mode == "auto" && stock_refines && state.threads() == 1;
  // The repeated runs of a configuration (gbench's warm-up, repetitions) keep its rows in host
  // memory once its first run moved them there, and so do the later configurations of an index
  // beside which the device row copy itself did not fit.
  static std::string rows_host_config;  // NOLINT
  static std::string rows_host_index;   // NOLINT
  const bool rows_known_host =
    rows_fallback && (rows_host_config == state.name() || rows_host_index == index.file);
  bool rows_host = refine && (refine_rows_mode == "host" || rows_known_host);
  std::string rows_fallback_reason;
  // Errors of the set-up and the timed loop; a refine whose device rows leave too little memory is
  // labelled as such.
  auto fail = [&](const std::string& where, const std::exception& e) {
    std::string m = where + ": " + e.what();
    if (refine && !rows_host && detail::is_out_of_device_memory(e)) {
      m = "refine does not fit (device row copy): " + m;
    }
    state.SkipWithError(m);
  };
  // A result cap (`max_k`, the algorithm's own range search) or the top-k path's `topk` bounds
  // the pairs of a query: the quality is then also measured against the capped truth.
  const int64_t max_k = sp_json.value("max_k", int64_t{0});
  const int64_t cap_k = max_k > 0 ? max_k : topk;
  // A best-k answer (`select: best` under a cap, or the top-k path, which keeps the nearest `topk`
  // candidates) is also measured against the nearest pairs within the radius.
  const std::string select = sp_json.value("select", std::string{"any"});
  const bool best_k        = cap_k > 0 && (topk_path || select == "best");

  const std::size_t n_queries      = sp_json["n_queries"];
  const std::size_t query_set_size = (inputs->n_queries / n_queries) * n_queries;
  if (inputs->n_queries < n_queries) {
    state.SkipWithError("Not enough queries in the range query set. Expected " +
                        std::to_string(n_queries) + ", actual " +
                        std::to_string(inputs->n_queries));
    return;
  }
  if (!file_exists(index.file)) {
    state.SkipWithError("Index file is missing. Run the benchmark in the build mode first.");
    return;
  }
  if (max_k < 0) {
    state.SkipWithError("max_k must not be negative (0: no cap)");
    return;
  }
  if (select != "any" && select != "best") {
    state.SkipWithError("select must be any or best");
    return;
  }
  if (topk_path && sp_json.contains("select")) {
    state.SkipWithError("select picks the pairs of the algorithm's own capped range search");
    return;
  }
  if (topk_path && max_k > 0) {
    state.SkipWithError(
      "max_k caps the algorithm's own range search; the top-k path is capped by "
      "topk (a capped run at k = topk)");
    return;
  }
  if (topk_path) {
    if (topk <= 0) {
      state.SkipWithError("topk must be positive");
      return;
    }
    if (topk_range_ops_instance<T>.count == nullptr) {
      state.SkipWithError("The top-k path of the range mode needs a GPU benchmark executable.");
      return;
    }
    if (refine && !std::is_same_v<QT, float>) {
      state.SkipWithError("refine needs float queries (float or half datasets).");
      return;
    }
    if (refine_rows_mode != "auto" && refine_rows_mode != "device" && refine_rows_mode != "host") {
      state.SkipWithError("refine_rows must be auto, device or host");
      return;
    }
    try {
      (void)configured_distance_sign(sp_json, index.algo, larger_is_better);
    } catch (const std::exception& e) {
      state.SkipWithError(e.what());
      return;
    }
    if (refine && sp_json.value("refine_ratio", 1.0) > 1.0) {
      // The refine moves the dataset's rows, so the base set the algorithm was given for its own
      // refine would be gone.
      state.SkipWithError("refine re-scores the candidates itself: drop the refine_ratio");
      return;
    }
  }

  // The timed loop cycles over the first `timed_queries` queries (in whole batches) if given, for
  // example to time the same queries as another benchmark; the quality pass uses all of them.
  size_t timed_set_size = query_set_size;
  if (sp_json.contains("timed_queries")) {
    const auto limit = std::min<size_t>(sp_json.at("timed_queries").get<size_t>(), query_set_size);
    timed_set_size   = std::max(n_queries, (limit / n_queries) * n_queries);
  }
  std::ptrdiff_t batch_offset   = (state.thread_index() * n_queries) % timed_set_size;
  std::ptrdiff_t queries_stride = state.threads() * n_queries;

  progress_barrier load_barrier{};
  if (load_barrier.arrive(1) == 0) {
    static std::string index_file = "";
    if (index.file != index_file) {
      current_algo.reset();
      index_file = index.file;
    }
    std::unique_ptr<typename algo<T>::search_param> search_param;
    algo<T>* a;
    try {
      if (!current_algo || (a = dynamic_cast<algo<T>*>(current_algo.get())) == nullptr) {
        auto ualgo =
          create_algo<T>(index.algo, dataset->distance(), dataset->dim(), index.build_param);
        a = ualgo.get();
        a->load(index_file);
        current_algo = std::move(ualgo);
      }
      search_param = create_search_param<T>(index.algo, sp_json);
    } catch (const std::exception& e) {
      state.SkipWithError("Failed to create an algo: " + std::string(e.what()));
      return;
    }
    if (!topk_path && !a->supports_range_search()) {
      state.SkipWithError("The algorithm '" + index.algo +
                          "' has no range search; set `topk` to use its top-k search.");
      return;
    }
    current_algo_props =
      std::make_unique<algo_property>(std::move(parse_algo_property(a->get_preference(), sp_json)));
    if (topk_path && (current_algo_props->query_memory_type != MemoryType::kDevice ||
                      dynamic_cast<algo_gpu*>(a) == nullptr)) {
      state.SkipWithError("The top-k path of the range mode needs a GPU algorithm.");
      return;
    }
    if (search_param->needs_dataset()) {
      // With the refine rows in pinned host memory, an algorithm that reads the base set from the
      // host gets that copy: the dataset holds one copy of its rows, which another type moves.
      const auto mem = current_algo_props->dataset_memory_type;
      const bool host_memory =
        mem == MemoryType::kHost || mem == MemoryType::kHostMmap || mem == MemoryType::kHostPinned;
      // Host rows would free a base set the algorithm searches on the device.
      if (refine && refine_rows_mode == "host" && !host_memory) {
        state.SkipWithError("refine_rows: host would move the base set the algorithm searches");
        return;
      }
      try {
        const T* base_rows = nullptr;
        if (refine && rows_host && host_memory) {
          (void)detail::host_refine_rows<T>(*dataset);
          base_rows = dataset->base_set(MemoryType::kHostPinned);
        } else {
          base_rows = dataset->base_set(mem);
        }
        a->set_search_dataset(base_rows, dataset->base_set_size());
      } catch (const std::exception& ex) {
        state.SkipWithError(
          "The algorithm '" + index.name +
          "' requires the base set, but it's not available. Exception: " + std::string(ex.what()));
        return;
      }
    }
    try {
      a->set_search_param(*search_param,
                          dataset->filter_bitset(current_algo_props->dataset_memory_type));
    } catch (const std::exception& ex) {
      state.SkipWithError("An error occurred setting search parameters: " + std::string(ex.what()));
      return;
    }
    // Make the device copies of the inputs once, before the threads read them.
    try {
      (void)inputs->query_data(current_algo_props->query_memory_type);
      (void)inputs->radii_data(current_algo_props->query_memory_type);
      if (topk_path) {
        (void)inputs->template base_type_queries<T>();
        if (refine && !rows_host) {
          try {
            (void)dataset->base_set(MemoryType::kDevice);
          } catch (const std::exception& ex) {
            if (!rows_fallback || !detail::is_out_of_device_memory(ex)) { throw; }
#ifndef BUILD_CPU_ONLY
            (void)cudaGetLastError();
#endif
            rows_host            = true;
            rows_fallback_reason = ex.what();
            rows_host_config     = state.name();
            rows_host_index      = index.file;
          }
        }
        if (refine && rows_host) { (void)detail::host_refine_rows<T>(*dataset); }
      }
    } catch (const std::exception& ex) {
      fail("Preparing the range inputs", ex);
      return;
    }
    load_barrier.arrive(state.threads());
  } else {
    load_barrier.wait(state.threads() * 2);
  }
  if (state.skipped()) { return; }
  const auto mem     = current_algo_props->query_memory_type;
  const auto dim     = inputs->dim;
  const QT* queries  = reinterpret_cast<const QT*>(inputs->queries->data(mem));
  const float* radii = reinterpret_cast<const float*>(inputs->radii->data(mem));

  // Output capacity: the largest answer of any batch in the ground truth (which holds the pairs
  // within the radius widened by the tie tolerance), with some room for false positives.
  // An algorithm whose answer does not fit searches again into its own storage; the top-k path
  // grows the buffer (its answer has at most n_queries * topk pairs).
  const auto& gt  = *inputs->groundtruth;
  size_t capacity = 0;
  for (size_t b = 0; b < query_set_size; b += n_queries) {
    size_t c = 0;
    for (size_t q = b; q < b + n_queries; q++) {
      c += gt.n_stored(q);
    }
    capacity = std::max(capacity, c);
  }
  capacity += capacity / 8 + 1024;
  if (topk_path) { capacity = std::min(capacity, n_queries * static_cast<size_t>(topk)); }

  constexpr size_t kAlign = 64;
  auto align              = [](size_t x) { return ((x + kAlign - 1) / kAlign) * kAlign; };
  const T* queries_base   = nullptr;
  const T* dataset_rows   = nullptr;
  // The factor of the cut's scores without refine: from the metric and the search parameters
  // (configured_distance_sign), never from the candidates.
  float distance_sign = 1.0f;
  if (topk_path) {
    queries_base = inputs->template base_type_queries<T>();
    if (refine) {
      dataset_rows =
        rows_host ? detail::host_refine_rows<T>(*dataset) : dataset->base_set(MemoryType::kDevice);
    }
  }
  // Moves the refine rows to host memory (freeing their device copy) after `reason`.
  auto rows_to_host = [&](const std::string& reason) {
#ifndef BUILD_CPU_ONLY
    (void)cudaGetLastError();
#endif
    rows_host            = true;
    rows_fallback_reason = reason;
    rows_host_config     = state.name();
    dataset_rows         = detail::host_refine_rows<T>(*dataset);
  };

  // Buffers of one caller of the range search (the benchmark thread, or one server of the
  // open-loop mode): the CSR output and, for the top-k path, the candidates and their scores.
  // They come from the per-thread pools of the calling thread.
  struct range_ctx {
    detail::topk_scratch scratch;
    int64_t* indices     = nullptr;
    float* distances     = nullptr;
    int64_t* offsets     = nullptr;
    size_t capacity      = 0;
    int64_t* cand_ids    = nullptr;
    float* cand_dists    = nullptr;
    uint8_t* cand_flags  = nullptr;
    int64_t* cand_counts = nullptr;
  };
  auto acquire_output = [&](range_ctx& c, size_t cap) {
    const size_t idx_bytes  = align(cap * sizeof(int64_t));
    const size_t dist_bytes = align(cap * sizeof(float));
    const size_t off_bytes  = (n_queries + 1) * sizeof(int64_t);
    auto& out_buf = get_result_buffer_from_global_pool(idx_bytes + dist_bytes + off_bytes);
    auto* out_base =
      reinterpret_cast<uint8_t*>(detail::checked_data(out_buf, mem, "the range output"));
    c.indices   = reinterpret_cast<int64_t*>(out_base);
    c.distances = reinterpret_cast<float*>(out_base + idx_bytes);
    c.offsets   = reinterpret_cast<int64_t*>(out_base + idx_bytes + dist_bytes);
    c.capacity  = cap;
  };
  auto make_ctx = [&](size_t cap) -> range_ctx {
    range_ctx c;
    acquire_output(c, cap);
    if (topk_path) {
      const size_t nk        = n_queries * static_cast<size_t>(topk);
      const size_t ids_bytes = align(nk * sizeof(int64_t));
      const size_t d_bytes   = align(nk * sizeof(float));
      const size_t f_bytes   = align(nk);
      c.scratch              = detail::topk_scratch(ids_bytes + d_bytes + f_bytes + n_queries * 8);
      auto* base             = reinterpret_cast<uint8_t*>(
        detail::checked_data(c.scratch.buffer(), MemoryType::kDevice, "the top-k candidates"));
      c.cand_ids    = reinterpret_cast<int64_t*>(base);
      c.cand_dists  = reinterpret_cast<float*>(base + ids_bytes);
      c.cand_flags  = base + ids_bytes + d_bytes;
      c.cand_counts = reinterpret_cast<int64_t*>(base + ids_bytes + d_bytes + f_bytes);
    }
    return c;
  };
  range_ctx ctx;
  try {
    ctx = make_ctx(capacity);
  } catch (const std::exception& ex) {
    if (!rows_fallback || rows_host || !detail::is_out_of_device_memory(ex)) {
      fail("Allocating the range buffers", ex);
      return;
    }
    try {
      rows_to_host(ex.what());
      ctx = make_ctx(capacity);
    } catch (const std::exception& ex2) {
      fail("Allocating the range buffers", ex2);
      return;
    }
  }

  // One call: `m` (at most n_queries) queries from `offset`, through the algorithm's range search
  // or top-k + optional refine + cut.
  auto run_batch = [&](const algo<T>& alg, range_ctx& c, size_t offset, size_t m, bool timed)
    -> range_search_output {
    if (!topk_path) {
      return alg.range_search(queries + offset * dim,
                              static_cast<int>(m),
                              radii + offset,
                              c.offsets,
                              c.indices,
                              c.distances,
                              static_cast<int64_t>(c.capacity));
    }
    alg.search(queries_base + offset * dim, static_cast<int>(m), topk, c.cand_ids, c.cand_dists);
    topk_cut_args<T> args;
    args.n_queries        = static_cast<int64_t>(m);
    args.k                = topk;
    args.dim              = dim;
    args.neighbors        = c.cand_ids;
    args.distances        = c.cand_dists;
    args.radii            = radii + offset;
    args.larger_is_better = larger_is_better;
    args.distance_sign    = distance_sign;
    args.refine           = refine;
    args.inner_product    = larger_is_better;
    args.dataset          = dataset_rows;
    args.n_rows           = static_cast<int64_t>(dataset->base_set_size());
    if constexpr (std::is_same_v<QT, float>) { args.queries = queries + offset * dim; }
    args.scores      = c.cand_dists;
    args.flags       = c.cand_flags;
    args.counts      = c.cand_counts;
    args.row_offsets = c.offsets;
    args.capacity    = static_cast<int64_t>(c.capacity);
    args.stream      = dynamic_cast<const algo_gpu&>(alg).get_sync_stream();
    auto total       = topk_range_ops_instance<T>.count(args);
    int64_t reruns   = 0;
    if (total > args.capacity) {
      // Grow the output (rare: only false positives exceed the ground-truth based capacity).
      std::vector<int64_t> h_offsets(m + 1);
      detail::copy_to_host(h_offsets.data(), c.offsets, h_offsets.size() * sizeof(int64_t));
      acquire_output(c, static_cast<size_t>(total + total / 8));
      detail::copy_to_device(c.offsets, h_offsets.data(), h_offsets.size() * sizeof(int64_t));
      args.row_offsets = c.offsets;
      args.capacity    = static_cast<int64_t>(c.capacity);
      reruns           = timed ? 1 : 0;
    }
    args.indices       = c.indices;
    args.out_distances = c.distances;
    topk_range_ops_instance<T>.compact(args);
    range_search_output out;
    out.row_offsets     = c.offsets;
    out.indices         = c.indices;
    out.distances       = c.distances;
    out.n_neighbors     = total;
    out.n_rerun_queries = reruns;
    return out;
  };

  int64_t n_rerun_queries    = 0;
  int64_t n_rerun_overflow   = 0;
  int64_t n_rerun_incomplete = 0;
  std::vector<double> latencies;
  std::vector<double> gpu_latencies;

  {
    nvtx_stats nvtx_stats{state};
    nvtx_case nvtx{state.name()};
    std::unique_ptr<algo<T>> a{nullptr};
    try {
      dynamic_cast<algo<T>*>(current_algo.get())->copy().swap(a);
    } catch (const std::exception& e) {
      state.SkipWithError("Algo::copy: " + std::string(e.what()));
      return;
    }
    if (topk_path && !refine) {
      // The sign of the scores, checked against the slot order of one untimed search of the first
      // batch into reset candidates: a disagreement is logged, never applied.
      try {
        const size_t nk   = n_queries * static_cast<size_t>(topk);
        const auto stream = dynamic_cast<const algo_gpu&>(*a).get_sync_stream();
        detail::invalidate_candidates(ctx.cand_ids, ctx.cand_dists, nk, stream);
        a->search(queries_base, n_queries, topk, ctx.cand_ids, ctx.cand_dists);
        detail::sync_stream(stream);
        std::vector<int64_t> h_ids(nk);
        std::vector<float> h_dists(nk);
        detail::copy_to_host(h_ids.data(), ctx.cand_ids, nk * sizeof(int64_t));
        detail::copy_to_host(h_dists.data(), ctx.cand_dists, nk * sizeof(float));
        const auto sign = choose_distance_sign(sp_json,
                                               index.algo,
                                               larger_is_better,
                                               h_ids,
                                               h_dists,
                                               static_cast<int64_t>(n_queries),
                                               topk,
                                               static_cast<int64_t>(dataset->base_set_size()));
        distance_sign   = sign.applied;
        if (state.thread_index() == 0) {
          state.counters.insert({{"distance_sign_detected", static_cast<double>(sign.detected)}});
        }
        if (sign.detected != sign.applied) {
          log_warn("%s: the first batch's slot order suggests distance_sign %+.0f, kept %+.0f",
                   state.name().c_str(),
                   static_cast<double>(sign.detected),
                   static_cast<double>(sign.applied));
        }
      } catch (const std::exception& e) {
        state.SkipWithError("Top-k search: " + std::string(e.what()));
        return;
      }
    }
    if (rows_fallback && !rows_host) {
      // One untimed call with the refine rows on the device; if it runs out of memory (the stock
      // search's workspace, beside the rows), the rows move to host memory and it runs once more.
      auto preflight = [&]() {
        (void)run_batch(*a, ctx, 0, n_queries, false);
        detail::sync_stream(dynamic_cast<const algo_gpu&>(*a).get_sync_stream());
      };
      try {
        preflight();
      } catch (const std::exception& e) {
        if (!detail::is_out_of_device_memory(e)) {
          fail("Top-k search", e);
          return;
        }
        try {
          rows_to_host(e.what());
          preflight();
        } catch (const std::exception& e2) {
          fail("Top-k search", e2);
          return;
        }
      }
    }
    if (refine && state.thread_index() == 0) {
      state.counters.insert({{"refine_rows_host", rows_host ? 1.0 : 0.0}});
      if (!rows_fallback_reason.empty()) {
        log_warn("refine rows: host (device copy left too little memory: %s)",
                 rows_fallback_reason.c_str());
      }
    }
    // The page-cache protocol of the files the search reads (`rows: file`, or refine levels on the
    // level file, read `buffered` or `direct`). `cache: cold` evicts them before every timed call
    // and every call of the quality pass (outside the timing; files read with O_DIRECT once, before
    // the timed loop), and once before an open-loop experiment; `cache: warm` searches every timed
    // query once before the timed loop. `page_cache_share_start`: the share of the files' pages in
    // the page cache when the timing starts.
    detail::page_cache cache;
    double dropped_s   = 0;  // eviction time inside the timed loop, taken out of its latency
    bool drop_per_call = false;
    try {
      cache = detail::page_cache(a->search_files(), sp_json.value("cache", std::string{}));
      // Cold evicts the files read through the page cache before every timed call. With several
      // search threads, one thread's eviction would drop pages another is reading mid-call, so it
      // needs one thread. Files read with O_DIRECT bypass the page cache: they are evicted once,
      // here (before every thread starts timing), with any number of threads.
      const bool direct = cache.active() && a->search_files_direct();
      drop_per_call     = cache.cold() && !direct;
      if (drop_per_call && state.threads() > 1) {
        throw std::runtime_error(
          "cache: cold evicts the files before every call, which would drop pages another search "
          "thread is reading: use one search thread, cache: warm or io_mode: direct (on a file "
          "system with O_DIRECT)");
      }
      if (drop_per_call && no_lap_sync) {
        throw std::runtime_error("cache: cold needs the per-batch sync (no --no-lap-sync)");
      }
      if (cache.warm()) {
        for (size_t b = 0; b < timed_set_size; b += n_queries) {
          (void)run_batch(*a, ctx, b, n_queries, false);
        }
      }
      if (cache.cold()) { (void)cache.drop(); }
      if (cache.active() && state.thread_index() == 0) {
        state.counters.insert({{"page_cache_share_start", cache.resident_share()}});
        state.counters.insert({{"files_o_direct", direct ? 1.0 : 0.0}});
      }
    } catch (const std::exception& e) {
      state.SkipWithError("Page cache: " + std::string(e.what()));
      return;
    }
    if (detail::open_loop.enabled) {
      // Open-loop serving: Poisson arrivals of single queries (in query order, wrapping around),
      // served by `servers` threads that each take every query waiting, up to n_queries, as one
      // batch (a contiguous slice of the queries). Latency: from arrival to the end of its batch.
      const auto& ol      = detail::open_loop;
      const int n_servers = std::max(ol.servers, 1);
      const auto nq_all   = static_cast<int64_t>(inputs->n_queries);
      const auto bmax     = static_cast<int64_t>(n_queries);
      // Output capacity of any slice of up to bmax consecutive queries.
      std::vector<size_t> prefix(nq_all + 1, 0);
      for (int64_t q = 0; q < nq_all; q++) {
        prefix[q + 1] = prefix[q] + gt.n_stored(q);
      }
      size_t win_cap = 0;
      for (int64_t q = 0; q < nq_all; q++) {
        win_cap = std::max(win_cap, prefix[std::min(q + bmax, nq_all)] - prefix[q]);
      }
      win_cap += win_cap / 8 + 1024;
      if (topk_path) { win_cap = std::min(win_cap, n_queries * static_cast<size_t>(topk)); }
      using clk        = std::chrono::steady_clock;
      const auto total = static_cast<int64_t>(ol.arrival_rate * (ol.warmup + ol.duration));
      // Arrival times are the scheduled times (not the generator's wake-up times), so that a late
      // generator does not hide queueing delay (coordinated omission); its lag is reported.
      std::vector<clk::time_point> arrive(total), done(total, clk::time_point::min());
      std::vector<int64_t> batch_of(total, 0);
      std::vector<float> lag(total, 0.0f);
      std::mutex mu;
      std::condition_variable cv;
      int64_t arrived = 0, head = 0, max_backlog = 0, unserved = 0;
      int64_t backlog_meas = -1, backlog_end = 0;  // waiting queries when the window opens / ends
      bool finished       = false;
      auto drain_deadline = clk::time_point::max();
      std::atomic<int> ready{0};
      std::atomic<bool> failed{false};
      std::string fail_msg;
      std::vector<std::thread> servers;
      for (int w = 0; w < n_servers; w++) {
        servers.emplace_back([&, w] {
          // Each server has its own algorithm copy (resources, stream) and buffers.
          cuvs::bench::benchmark_thread_id = w;
          cuvs::bench::benchmark_n_threads = n_servers;
          std::unique_ptr<algo<T>> alg;
          range_ctx c;
          try {
            dynamic_cast<algo<T>*>(current_algo.get())->copy().swap(alg);
            c = make_ctx(win_cap);
            // Warm-up: at the largest and smallest batch, and at every batch size when the calls
            // are replayed from CUDA graphs (one graph per batch size, captured on first use), so
            // that no capture falls in the measured window.
            run_batch(*alg, c, 0, n_queries, false);
            run_batch(*alg, c, 0, 1, false);
            if (sp_json.value("cuda_graph", false)) {
              for (size_t b = 2; b < n_queries; b++) {
                run_batch(*alg, c, 0, b, false);
              }
            }
          } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(mu);
            failed   = true;
            fail_msg = e.what();
          }
          ready++;
          for (;;) {
            int64_t i0 = 0, m = 0;
            {
              std::unique_lock<std::mutex> lk(mu);
              cv.wait(lk, [&] { return head < arrived || finished; });
              if (head >= arrived && finished) { break; }
              if (finished && clk::now() >= drain_deadline) {
                // Past the drain deadline: the queries still waiting are not served.
                unserved += arrived - head;
                head = arrived;
                break;
              }
              i0 = head;
              m  = std::min(arrived - head, bmax);
              m  = std::min(m, nq_all - i0 % nq_all);  // a slice does not wrap around
              head += m;
            }
            if (!failed) {
              try {
                run_batch(*alg, c, static_cast<size_t>(i0 % nq_all), static_cast<size_t>(m), true);
              } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lk(mu);
                failed   = true;
                fail_msg = e.what();
              }
            }
            const auto t = clk::now();
            for (int64_t i = i0; i < i0 + m; i++) {
              done[i]     = t;
              batch_of[i] = m;
            }
          }
        });
      }
      while (ready.load() < n_servers) {
        std::this_thread::yield();
      }
      if (cache.cold()) { (void)cache.drop(); }
      std::mt19937_64 rng(ol.seed);
      std::exponential_distribution<double> gap(ol.arrival_rate);
      int64_t n_iter = 0;
      const auto t0  = clk::now();
      const auto t_meas0 =
        t0 + std::chrono::duration_cast<clk::duration>(std::chrono::duration<double>(ol.warmup));
      for (auto _ : state) {
        double t_next = 0;
        for (int64_t i = 0; i < total && !failed; i++) {
          t_next += gap(rng);
          const auto when =
            t0 + std::chrono::duration_cast<clk::duration>(std::chrono::duration<double>(t_next));
          // Sleep until shortly before the arrival, then spin.
          constexpr auto kSpin = std::chrono::microseconds(200);
          if (when - clk::now() > 2 * kSpin) { std::this_thread::sleep_until(when - kSpin); }
          while (clk::now() < when) {}
          {
            std::lock_guard<std::mutex> lk(mu);
            const auto now = clk::now();
            arrive[i]      = when;
            lag[i]         = std::chrono::duration<float>(now - when).count();
            if (backlog_meas < 0 && when >= t_meas0) { backlog_meas = arrived - head; }
            arrived     = i + 1;
            max_backlog = std::max(max_backlog, arrived - head);
          }
          cv.notify_one();
        }
        {
          std::lock_guard<std::mutex> lk(mu);
          finished    = true;
          backlog_end = arrived - head;
          // The servers drain the backlog for at most max(1 s, the measured duration).
          drain_deadline =
            clk::now() + std::chrono::duration_cast<clk::duration>(
                           std::chrono::duration<double>(std::max(1.0, ol.duration)));
        }
        cv.notify_all();
        for (auto& th : servers) {
          th.join();
        }
        n_iter++;
      }
      cuvs::bench::benchmark_thread_id = 0;
      cuvs::bench::benchmark_n_threads = 1;
      if (failed) {
        state.SkipWithError("Open-loop serving: " + fail_msg);
        return;
      }
      // Statistics over the queries arriving after the warm-up.
      const auto t_meas =
        t0 + std::chrono::duration_cast<clk::duration>(std::chrono::duration<double>(ol.warmup));
      std::vector<double> lat;
      std::vector<double> lags;
      std::map<int64_t, int64_t> batch_hist;  // batches by size, power-of-two buckets
      clk::time_point first = clk::time_point::max(), last = clk::time_point::min();
      int64_t unserved_meas = 0;
      for (int64_t i = 0; i < arrived; i++) {
        if (arrive[i] < t_meas) { continue; }
        lags.push_back(lag[i]);
        if (done[i] == clk::time_point::min()) {
          unserved_meas++;
          continue;
        }
        lat.push_back(std::chrono::duration<double>(done[i] - arrive[i]).count());
        first = std::min(first, arrive[i]);
        last  = std::max(last, done[i]);
      }
      for (int64_t i = 0; i < arrived;) {
        const auto m = std::max<int64_t>(batch_of[i], 1);
        if (arrive[i] >= t_meas && done[i] != clk::time_point::min()) {
          int64_t bucket = 1;
          while (bucket * 2 <= m) {
            bucket *= 2;
          }
          batch_hist[bucket]++;
        }
        i += m;
      }
      const double offered = ol.arrival_rate;
      const double span = lat.empty() ? 0.0 : std::chrono::duration<double>(last - first).count();
      const double achieved = span > 0 ? static_cast<double>(lat.size()) / span : 0.0;
      // Overloaded: the backlog grew over the measured window by more than the servers take in one
      // round plus three standard deviations of the Poisson arrival count, or queries were left
      // unserved at the drain deadline. A stable system keeps a bounded backlog; an overloaded one
      // adds (offered - served rate) x duration.
      const double growth = static_cast<double>(backlog_end - std::max<int64_t>(backlog_meas, 0));
      const double tolerance = static_cast<double>(n_servers * bmax) +
                               3.0 * std::sqrt(std::max(1.0, offered * ol.duration));
      const bool overloaded = growth > tolerance || unserved > 0;
      state.SetItemsProcessed(static_cast<int64_t>(lat.size()) * std::max<int64_t>(n_iter, 1));
      state.counters.insert({{"open_loop_offered_qps", offered}});
      state.counters.insert({{"open_loop_achieved_qps", achieved}});
      state.counters.insert({{"open_loop_servers", static_cast<double>(n_servers)}});
      state.counters.insert({{"open_loop_max_batch", static_cast<double>(bmax)}});
      state.counters.insert({{"open_loop_queries", static_cast<double>(lat.size())}});
      state.counters.insert({{"open_loop_max_backlog", static_cast<double>(max_backlog)}});
      state.counters.insert({{"open_loop_overloaded", overloaded ? 1.0 : 0.0}});
      state.counters.insert({{"open_loop_backlog_growth", growth}});
      state.counters.insert({{"open_loop_unserved", static_cast<double>(unserved_meas)}});
      if (!lags.empty()) {
        state.counters.insert({{"open_loop_generator_lag_p99", percentile(lags, 99.0)}});
        state.counters.insert(
          {{"open_loop_generator_lag_max", *std::max_element(lags.begin(), lags.end())}});
      }
      for (const auto& [bucket, count] : batch_hist) {
        state.counters.insert(
          {{"open_loop_batches_" + std::to_string(bucket), static_cast<double>(count)}});
      }
      // The percentiles are always reported; with `open_loop_overloaded` they describe a run whose
      // queue grew, i.e. mostly the waiting time.
      if (!lat.empty()) {
        double sum = 0;
        for (auto x : lat) {
          sum += x;
        }
        state.counters.insert({{"Latency", sum / static_cast<double>(lat.size())}});
        state.counters.insert({{"Latency_p50", percentile(lat, 50.0)}});
        state.counters.insert({{"Latency_p99", percentile(lat, 99.0)}});
        state.counters.insert({{"Latency_p999", percentile(lat, 99.9)}});
      }
      if (!latency_log.empty()) {
        static std::mutex log_mutex;
        std::lock_guard<std::mutex> guard(log_mutex);
        std::ofstream log(latency_log, std::ios::app);
        nlohmann::json j;
        j["name"]            = state.name();
        j["radius"]          = inputs->radius_name;
        j["mode"]            = "open_loop";
        j["offered_qps"]     = offered;
        j["servers"]         = n_servers;
        j["max_batch"]       = bmax;
        j["overloaded"]      = overloaded;
        j["unserved"]        = unserved_meas;
        j["query_latency_s"] = lat;
        log << j.dump() << "\n";
      }
      return;
    }
    cuda_timer gpu_timer{a};
    // Per-batch GPU time: events on the algorithm's stream around each call (the calls return a
    // complete answer, so the stop event has completed when they return).
    detail::batch_events events{dynamic_cast<const algo_gpu*>(a.get())};
    auto start = std::chrono::high_resolution_clock::now();
    {
      [[maybe_unused]] auto gpu_all = gpu_timer.lap(no_lap_sync);
      for (auto _ : state) {
        if (drop_per_call) {
          std::string error;
          state.PauseTiming();
          try {
            dropped_s += cache.drop();
          } catch (const std::exception& e) {
            error = e.what();
          }
          state.ResumeTiming();
          if (!error.empty()) {
            state.SkipWithError("Page cache: " + error);
            break;
          }
        }
        auto t0 = std::chrono::high_resolution_clock::now();
        {
          [[maybe_unused]] auto ntx_lap = nvtx.lap();
          [[maybe_unused]] auto gpu_lap = gpu_timer.lap(!no_lap_sync);
          try {
            events.start();
            auto out = run_batch(*a, ctx, batch_offset, n_queries, true);
            events.stop();
            n_rerun_queries += out.n_rerun_queries;
            n_rerun_overflow += out.n_rerun_overflow;
            n_rerun_incomplete += out.n_rerun_incomplete;
          } catch (const std::exception& e) {
            fail("Benchmark loop", e);
            break;
          }
        }
        latencies.push_back(std::chrono::duration_cast<std::chrono::duration<double>>(
                              std::chrono::high_resolution_clock::now() - t0)
                              .count());
        batch_offset = (batch_offset + queries_stride) % timed_set_size;
        queries_processed += n_queries;
      }
    }
    auto end = std::chrono::high_resolution_clock::now();
    auto duration =
      std::chrono::duration_cast<std::chrono::duration<double>>(end - start).count() - dropped_s;
    if (state.thread_index() == 0) { state.counters.insert({{"end_to_end", duration}}); }
    state.counters.insert({"Latency", {duration, benchmark::Counter::kAvgIterations}});
    if (gpu_timer.active()) {
      state.counters.insert({"GPU", {gpu_timer.total_time(), benchmark::Counter::kAvgIterations}});
    }
    gpu_latencies = std::move(events.times);
  }
  state.SetItemsProcessed(queries_processed);
  state.counters.insert({{"total_queries", queries_processed}});
  state.counters.insert({{"rerun_queries", static_cast<double>(n_rerun_queries)}});
  state.counters.insert({{"rerun_overflow", static_cast<double>(n_rerun_overflow)}});
  state.counters.insert({{"rerun_incomplete", static_cast<double>(n_rerun_incomplete)}});
  if (state.skipped()) { return; }

  // Per-batch latencies (one batch per iteration; meaningful with the per-iteration sync, which is
  // the default).
  if (state.thread_index() == 0) {
    state.counters.insert({{"Latency_p50", percentile(latencies, 50.0)}});
    state.counters.insert({{"Latency_p99", percentile(latencies, 99.0)}});
    if (!gpu_latencies.empty()) {
      state.counters.insert({{"GPU_p50", percentile(gpu_latencies, 50.0)}});
      state.counters.insert({{"GPU_p99", percentile(gpu_latencies, 99.0)}});
    }
    if (!latency_log.empty()) {
      static std::mutex log_mutex;
      std::lock_guard<std::mutex> guard(log_mutex);
      std::ofstream log(latency_log, std::ios::app);
      nlohmann::json j;
      j["name"]        = state.name();
      j["radius"]      = inputs->radius_name;
      j["n_queries"]   = n_queries;
      j["threads"]     = state.threads();
      j["iterations"]  = state.iterations();
      j["latencies_s"] = latencies;
      if (!gpu_latencies.empty()) { j["gpu_latencies_s"] = gpu_latencies; }
      log << j.dump() << "\n";
    }
  }

  // The quality of the answers, from one untimed pass over all full batches. The answers do not
  // depend on the batch a query is searched in, so this pass sees what the timed loop returned.
  // Google Benchmark calls this function once per trial (growing the iteration count); the pass
  // runs in the first trial only and later trials report its counters.
  if (state.thread_index() != 0) { return; }
  static std::map<std::string, std::vector<std::pair<std::string, double>>> eval_cache;
  const auto eval_key = state.name() + "#" + inputs->radius_name + "#" + std::to_string(n_queries);
  if (auto it = eval_cache.find(eval_key); it != eval_cache.end()) {
    for (const auto& [name, value] : it->second) {
      state.counters.insert({{name, value}});
    }
    return;
  }
  std::unique_ptr<algo<T>> a{nullptr};
  dynamic_cast<algo<T>*>(current_algo.get())->copy().swap(a);
  range_metrics metrics;
  capped_metrics capped;
  capped_metrics best;
  const std::vector<float>* kth = best_k ? &gt.kth_best(static_cast<size_t>(cap_k)) : nullptr;
  size_t n_truncated            = 0;
  size_t n_lower_bound          = 0;  // truncated queries whose total is a lower bound
  size_t n_returned             = 0;
  size_t n_duplicates           = 0;
  std::vector<int64_t> row;
  std::vector<int64_t> h_offsets(n_queries + 1);
  std::vector<int64_t> h_indices;
  // eta-tolerant metrics (the search's `eta` > 0): the tie tolerance replaced by eta
  const double eta = sp_json.value("eta", 0.0);
  range_metrics metrics_eta;
  // `--range_pairs_out`: the returned pairs (duplicates and order as returned), in the range
  // ground-truth layout, written after the pass (not timed)
  const bool pairs_out = !detail::range_pairs_out.empty();
  std::vector<int64_t> p_counts, p_ids;
  std::vector<float> p_dist, h_dist;
  // Optional per-query quality log (`--range_query_log=<file>`, one JSON line per benchmark): for
  // every query of the quality pass, its index, its true answer size (strict and tie-tolerant), the
  // pairs returned (with and without duplicates), the tie-tolerant true positives and its recall.
  const bool query_log = !detail::range_query_log.empty();
  std::vector<int64_t> q_index, q_true, q_hard, q_tp_hard, q_returned, q_unique;
  // The quality pass also times every batch once: the latency over all queries.
  std::vector<double> all_latencies;
  std::vector<double> all_answers;  // true pairs per query, averaged over each batch
  detail::batch_events all_events{dynamic_cast<const algo_gpu*>(a.get())};
  // Rows read from a file: the process's read calls and storage bytes over the pass (one read per
  // row; O_DIRECT reads count their whole blocks).
  const bool file_rows = sp_json.value("rows", std::string{}) == "file";
  const auto io_before = file_rows ? detail::process_io() : detail::io_counts{};
  // The timed loop's page-cache protocol also holds for this pass (cold: evicted before each call).
  detail::page_cache cache;
  try {
    cache = detail::page_cache(a->search_files(), sp_json.value("cache", std::string{}));
  } catch (const std::exception& e) {
    state.SkipWithError("Page cache: " + std::string(e.what()));
    return;
  }
  const bool files_direct = cache.active() && a->search_files_direct();
  for (size_t b = 0; b < query_set_size; b += n_queries) {
    range_search_output out;
    try {
      if (cache.cold() && (b == 0 || !files_direct)) { (void)cache.drop(); }
      if (topk_path) {  // outside the batch's timing
        detail::invalidate_candidates(ctx.cand_ids,
                                      ctx.cand_dists,
                                      n_queries * static_cast<size_t>(topk),
                                      dynamic_cast<const algo_gpu&>(*a).get_sync_stream());
      }
      auto t0 = std::chrono::high_resolution_clock::now();
      all_events.start();
      out = run_batch(*a, ctx, b, n_queries, false);
      all_events.stop();
      all_latencies.push_back(std::chrono::duration_cast<std::chrono::duration<double>>(
                                std::chrono::high_resolution_clock::now() - t0)
                                .count());
      if (!topk_path) {
        n_truncated += static_cast<size_t>(out.n_truncated);
        n_lower_bound += static_cast<size_t>(out.n_total_lower_bound);
      }
      size_t answer = 0;
      for (size_t q = b; q < b + n_queries; q++) {
        answer += gt.n_true(q);
      }
      all_answers.push_back(static_cast<double>(answer) / static_cast<double>(n_queries));
    } catch (const std::exception& e) {
      state.SkipWithError("Recall evaluation: " + std::string(e.what()));
      return;
    }
    detail::copy_to_host(h_offsets.data(), out.row_offsets, h_offsets.size() * sizeof(int64_t));
    h_indices.resize(out.n_neighbors);
    detail::copy_to_host(h_indices.data(), out.indices, h_indices.size() * sizeof(int64_t));
    if (pairs_out) {
      h_dist.assign(out.n_neighbors, std::numeric_limits<float>::quiet_NaN());
      if (out.distances != nullptr) {
        detail::copy_to_host(h_dist.data(), out.distances, h_dist.size() * sizeof(float));
      }
      for (size_t i = 0; i < n_queries; i++) {
        p_counts.push_back(h_offsets[i + 1] - h_offsets[i]);
      }
      p_ids.insert(p_ids.end(), h_indices.begin(), h_indices.end());
      p_dist.insert(p_dist.end(), h_dist.begin(), h_dist.end());
    }
    for (size_t i = 0; i < n_queries; i++) {
      const auto row_begin = h_offsets[i] - h_offsets[0];
      const auto row_len   = h_offsets[i + 1] - h_offsets[i];
      // Pairs returned twice count once (and are reported as duplicates).
      row.assign(h_indices.begin() + row_begin, h_indices.begin() + row_begin + row_len);
      std::sort(row.begin(), row.end());
      const auto n_unique = std::unique(row.begin(), row.end()) - row.begin();
      n_returned += row_len;
      n_duplicates += row_len - n_unique;
      const auto counts = gt.compare(b + i, row.data(), n_unique);
      metrics.add(counts);
      if (eta > 0) { metrics_eta.add(gt.compare(b + i, row.data(), n_unique, eta)); }
      if (cap_k > 0) { capped.add(counts, static_cast<size_t>(cap_k)); }
      if (best_k) {
        const auto [num, den] =
          gt.compare_best(b + i, row.data(), n_unique, static_cast<size_t>(cap_k), *kth);
        best.add(num, den);
      }
      if (query_log) {
        q_index.push_back(static_cast<int64_t>(b + i));
        q_true.push_back(static_cast<int64_t>(counts.n_true));
        q_hard.push_back(static_cast<int64_t>(counts.n_hard));
        q_tp_hard.push_back(static_cast<int64_t>(counts.tp_hard));
        q_returned.push_back(row_len);
        q_unique.push_back(n_unique);
      }
      // Every one of the top-k candidates is in range: the answer may be cut short at k.
      if (topk_path && row_len >= topk) { n_truncated++; }
    }
  }
  if (query_log) {
    static std::mutex query_log_mutex;
    std::lock_guard<std::mutex> guard(query_log_mutex);
    std::ofstream log(detail::range_query_log, std::ios::app);
    nlohmann::json j;
    j["name"]       = state.name();
    j["radius"]     = inputs->radius_name;
    j["batch_size"] = n_queries;
    j["n_queries"]  = q_index.size();  // the queries of the quality pass (whole batches)
    j["query"]      = q_index;         // index in the query set
    j["n_true"]     = q_true;          // pairs within the radius
    j["n_hard"]     = q_hard;          // pairs within the radius tightened by the tie tolerance
    j["tp_hard"]    = q_tp_hard;       // returned pairs within the tightened radius
    j["returned"]   = q_returned;      // pairs returned, duplicates included
    j["unique"]     = q_unique;        // distinct pairs returned
    j["recall"]     = metrics.recall;  // tp_hard / n_hard (1 when n_hard is 0)
    log << j.dump() << "\n";
  }
  if (pairs_out) {
    // <radius>.b<batch>.<16 hex digits of the FNV-1a hash of the benchmark name>: a benchmark name
    // can be longer than a file name may be; the sidecar holds the name
    uint64_t h = 14695981039346656037ULL;
    for (const unsigned char ch : state.name()) {
      h = (h ^ ch) * 1099511628211ULL;
    }
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(h));
    std::string tag = inputs->radius_name + ".b" + std::to_string(n_queries) + "." + hex;
    for (auto& ch : tag) {
      if (!std::isalnum(static_cast<unsigned char>(ch)) && ch != '.' && ch != '-' && ch != '=') {
        ch = '_';
      }
    }
    const auto path = detail::range_pairs_out + "." + tag;
    if (std::ifstream(path + ".bin").good()) {
      state.SkipWithError("--range_pairs_out: " + path + ".bin exists");
      return;
    }
    const bool wide = p_counts.size() > INT32_MAX || p_ids.size() > INT32_MAX;
    std::ofstream f(path + ".bin", std::ios::binary);
    auto put = [&](int64_t v) {
      const int32_t v32 = static_cast<int32_t>(v);
      f.write(wide ? reinterpret_cast<const char*>(&v) : reinterpret_cast<const char*>(&v32),
              wide ? 8 : 4);
    };
    put(static_cast<int64_t>(p_counts.size()));
    put(static_cast<int64_t>(p_ids.size()));
    for (auto v : p_counts) {
      put(v);
    }
    for (auto v : p_ids) {
      put(v);
    }
    f.write(reinterpret_cast<const char*>(p_dist.data()),
            static_cast<std::streamsize>(p_dist.size() * sizeof(float)));
    nlohmann::json side = {{"name", state.name()},
                           {"radius", inputs->radius_name},
                           {"batch_size", n_queries},
                           {"n_queries", p_counts.size()},
                           {"n_pairs", p_ids.size()},
                           {"eta", eta},
                           {"search", sp_json},
                           {"file", tag + ".bin"}};
    std::ofstream(path + ".json") << side.dump() << "\n";
    if (!f) {
      state.SkipWithError("--range_pairs_out: cannot write " + path + ".bin");
      return;
    }
  }
  const double nq = static_cast<double>(std::max<size_t>(metrics.n_queries, 1));
  state.counters.insert({{"Recall", metrics.pair_recall()}});
  state.counters.insert({{"recall_mean", metrics.recall_mean()}});
  state.counters.insert({{"recall_p01", metrics.recall_quantile(0.01)}});
  state.counters.insert({{"share_q_recall_ge_0.99", metrics.share_ge_0_99()}});
  state.counters.insert({{"meets_target", metrics.share_ge_0_99() >= 0.99 ? 1.0 : 0.0}});
  state.counters.insert({{"precision", metrics.precision()}});
  state.counters.insert({{"pair_recall_strict", metrics.pair_recall_strict()}});
  state.counters.insert({{"precision_strict", metrics.precision_strict()}});
  state.counters.insert({{"answer_mean", static_cast<double>(metrics.n_true) / nq}});
  state.counters.insert({{"answer_max", static_cast<double>(metrics.answer_max)}});
  state.counters.insert({{"returned_mean", static_cast<double>(metrics.returned) / nq}});
  state.counters.insert({{"evaluated_queries", static_cast<double>(metrics.n_queries)}});
  if (!all_latencies.empty()) {
    double sum = 0;
    for (auto x : all_latencies) {
      sum += x;
    }
    state.counters.insert({{"Latency_all_mean", sum / static_cast<double>(all_latencies.size())}});
    state.counters.insert({{"Latency_all_p50", percentile(all_latencies, 50.0)}});
    state.counters.insert({{"Latency_all_p99", percentile(all_latencies, 99.0)}});
  }
  if (!all_events.times.empty()) {
    state.counters.insert({{"GPU_all_p50", percentile(all_events.times, 50.0)}});
    state.counters.insert({{"GPU_all_p99", percentile(all_events.times, 99.0)}});
  }
  state.counters.insert(
    {{"duplicate_share",
      static_cast<double>(n_duplicates) / static_cast<double>(std::max<size_t>(n_returned, 1))}});
  if (topk_path) { state.counters.insert({{"distance_sign", static_cast<double>(distance_sign)}}); }
  if (cap_k > 0) {
    // Truncated: the top-k path's rows that hold topk pairs, or the queries the algorithm reports
    // `truncated` at its cap.
    state.counters.insert({{"truncated_share", static_cast<double>(n_truncated) / nq}});
    state.counters.insert({{"capped_recall", capped.recall()}});
    state.counters.insert({{"capped_recall_mean", capped.recall_mean()}});
    state.counters.insert({{"capped_share_q_recall_ge_0.99", capped.share_ge_0_99()}});
    state.counters.insert({{"capped_meets_target", capped.share_ge_0_99() >= 0.99 ? 1.0 : 0.0}});
  }
  if (best_k) {
    state.counters.insert({{"best_recall", best.recall()}});
    state.counters.insert({{"best_recall_mean", best.recall_mean()}});
    state.counters.insert({{"best_share_q_recall_ge_0.99", best.share_ge_0_99()}});
    state.counters.insert({{"best_meets_target", best.share_ge_0_99() >= 0.99 ? 1.0 : 0.0}});
  }
  if (max_k > 0) {
    state.counters.insert({{"total_lower_bound_share", static_cast<double>(n_lower_bound) / nq}});
  }
  if (file_rows) {
    const auto io = detail::process_io();
    state.counters.insert(
      {{"file_reads_per_query", static_cast<double>(io.reads - io_before.reads) / nq}});
    state.counters.insert(
      {{"file_bytes_per_query", static_cast<double>(io.bytes - io_before.bytes) / nq}});
  }
  std::vector<std::string> extra_names;
  // Latency of the quality pass by answer size (true pairs per query of the batch), so that the
  // typical queries and the heavy tail are reported apart.
  {
    struct bucket {
      const char* name;
      double lo, hi;
    };
    const bucket buckets[] = {{"answers_0", 0, 1},
                              {"answers_1_99", 1, 100},
                              {"answers_100_999", 100, 1000},
                              {"answers_1k_10k", 1000, 10000},
                              {"answers_10k_100k", 10000, 100000},
                              {"answers_ge_100k", 100000, 1e300}};
    for (const auto& bk : buckets) {
      std::vector<double> lat;
      for (size_t i = 0; i < all_latencies.size() && i < all_answers.size(); i++) {
        if (all_answers[i] >= bk.lo && all_answers[i] < bk.hi) { lat.push_back(all_latencies[i]); }
      }
      if (lat.empty()) { continue; }
      for (const auto& [suffix, value] :
           {std::pair<const char*, double>{"_n", static_cast<double>(lat.size())},
            std::pair<const char*, double>{"_p50", percentile(lat, 50.0)},
            std::pair<const char*, double>{"_p99", percentile(lat, 99.0)}}) {
        const auto name = std::string(bk.name) + suffix;
        state.counters.insert({{name, value}});
        extra_names.push_back(name);
      }
    }
  }
  for (const auto& [name, value] : a->range_counters()) {
    state.counters.insert({{name, value}});
    extra_names.push_back(name);
  }
  // eta-tolerant pair recall and precision: exact only on ground truth widened by at least eta
  if (eta > 0 && eta <= gt.widening()) {
    for (const auto& [name, value] :
         {std::pair<const char*, double>{"pair_recall_eta", metrics_eta.pair_recall()},
          std::pair<const char*, double>{"recall_mean_eta", metrics_eta.recall_mean()},
          std::pair<const char*, double>{"precision_eta", metrics_eta.precision()}}) {
      state.counters.insert({{name, value}});
      extra_names.push_back(name);
    }
  } else if (eta > 0) {
    log_warn("eta %g: no eta-tolerant metrics, the ground truth reaches only %g past the radius",
             eta,
             gt.widening());
  }
  auto& cached = eval_cache[eval_key];
  for (const auto& name : extra_names) {
    cached.emplace_back(name, state.counters.at(name).value);
  }
  for (const auto& name : {"Recall",
                           "recall_mean",
                           "recall_p01",
                           "share_q_recall_ge_0.99",
                           "meets_target",
                           "precision",
                           "pair_recall_strict",
                           "precision_strict",
                           "answer_mean",
                           "answer_max",
                           "returned_mean",
                           "evaluated_queries",
                           "Latency_all_mean",
                           "Latency_all_p50",
                           "Latency_all_p99",
                           "GPU_all_p50",
                           "GPU_all_p99",
                           "duplicate_share",
                           "truncated_share",
                           "distance_sign",
                           "capped_recall",
                           "capped_recall_mean",
                           "capped_share_q_recall_ge_0.99",
                           "capped_meets_target",
                           "best_recall",
                           "best_recall_mean",
                           "best_share_q_recall_ge_0.99",
                           "best_meets_target",
                           "total_lower_bound_share",
                           "file_reads_per_query",
                           "file_bytes_per_query"}) {
    if (auto c = state.counters.find(name); c != state.counters.end()) {
      cached.emplace_back(name, c->second.value);
    }
  }
}

inline void printf_usage()
{
  ::benchmark::PrintDefaultHelp();
  fprintf(
    stdout,
    "          [--build|--search] \n"
    "          [--force]\n"
    "          [--data_prefix=<prefix>]\n"
    "          [--index_prefix=<prefix>]\n"
    "          [--override_kv=<key:value1:value2:...:valueN>]\n"
    "          [--mode=<latency|throughput|open_loop>\n"
    "          [--threads=min[:max]]\n"
    "          [--no-lap-sync]\n"
    "          [--range_query_log=<file>]\n"
    "          [--range_pairs_out=<prefix>]\n"
    "          [--latency_log=<file>]\n"
    "          [--arrival_rate=<qps> --duration=<s> --warmup=<s> --seed=<n>] (open_loop)\n"
    "          <conf>.json\n"
    "\n"
    "Note the non-standard benchmark parameters:\n"
    "  --build: build mode, will build index\n"
    "  --search: search mode, will search using the built index\n"
    "            one and only one of --build and --search should be specified\n"
    "  --force: force overwriting existing index files\n"
    "  --data_prefix=<prefix>:"
    " prepend <prefix> to dataset file paths specified in the <conf>.json (default = "
    "'data/').\n"
    "  --index_prefix=<prefix>:"
    " prepend <prefix> to index file paths specified in the <conf>.json (default = "
    "'index/').\n"
    "  --override_kv=<key:value1:value2:...:valueN>:"
    " override a build/search key one or more times multiplying the number of configurations;"
    " you can use this parameter multiple times to get the Cartesian product of benchmark"
    " configs.\n"
    "  --mode=<latency|throughput|open_loop>"
    " run the benchmarks in latency (accumulate times spent in each batch) or "
    " throughput (pipeline batches and measure end-to-end) mode\n"
    "  --mode=open_loop (range search: the configuration's search radius): Poisson arrivals of\n"
    "    single queries at --arrival_rate queries/s (> 0) for --warmup (>= 0) + --duration (> 0)\n"
    "    seconds (default 2 + 10, --seed=7; at most 2^24 arrivals), served by --threads servers;\n"
    "    each takes every waiting query, up to n_queries, as one batch. Reports the achieved "
    "rate,\n"
    "    the latency from each query's scheduled arrival to the end of its batch, and\n"
    "    open_loop_overloaded when the backlog grew. The experiment runs once\n"
    "    (--benchmark_min_warmup_time is ignored).\n"
    "  --threads=min[:max] specify the number threads to use for throughput benchmark."
    " Power of 2 values between 'min' and 'max' will be used. If only 'min' is specified,"
    " then a single test is run with 'min' threads. By default min=1, max=<num hyper"
    " threads>.\n"
    "  --no-lap-sync disable CUDA event synchronization between benchmark iterations. If a GPU"
    " algorithm has no sync with CPU, this can make the GPU processing significantly lag behind the"
    " CPU scheduling. Then this also hides the scheduling latencies and thus improves the measured"
    " throughput (QPS). Note there's a sync at the end of the benchmark loop in any case.\n"
    "  --latency_log=<file> range search mode: append the per-batch latencies of every benchmark to"
    " <file> as JSON lines (inputs for serving simulations).\n"
    "  --range_query_log=<file> range search mode: append, per benchmark, every query's index,\n"
    "    answer sizes (n_true, n_hard), pairs returned (returned, unique), tp_hard and recall as\n"
    "    one JSON line.\n"
    "  --range_pairs_out=<prefix> range search mode: write, per benchmark, the pairs of its\n"
    "    untimed quality pass to <prefix>.<radius>.b<batch>.<hash of its name>.bin (the range\n"
    "    ground-truth layout) and a .json sidecar that names it.\n"
    "\n"
    "Range search mode: when the configuration's search_basic_param has a \"radius\" entry, the"
    " search benchmarks run range search with that radius of the dataset's \"range\" block and "
    "report"
    " tie-tolerant range metrics instead of the top-k recall.\n");
}

template <typename T>
void register_build(std::shared_ptr<const dataset<T>> dataset,
                    std::vector<configuration::index>& indices,
                    bool force_overwrite,
                    bool no_lap_sync)
{
  for (auto& index : indices) {
    auto suf      = static_cast<std::string>(index.build_param["override_suffix"]);
    auto file_suf = suf;
    index.build_param.erase("override_suffix");
    std::replace(file_suf.begin(), file_suf.end(), '/', '-');
    index.file += file_suf;
    auto* b = ::benchmark::RegisterBenchmark(
      index.name + suf, bench_build<T>, dataset, index, force_overwrite, no_lap_sync);
    b->Unit(benchmark::kSecond);
    b->MeasureProcessCPUTime();
    b->UseRealTime();
  }
}

template <typename T>
void register_search(std::shared_ptr<const dataset<T>> dataset,
                     std::vector<configuration::index>& indices,
                     Mode metric_objective,
                     const std::vector<int>& threads,
                     bool no_lap_sync)
{
  for (auto& index : indices) {
    for (std::size_t i = 0; i < index.search_params.size(); i++) {
      auto suf = static_cast<std::string>(index.search_params[i]["override_suffix"]);
      index.search_params[i].erase("override_suffix");

      auto* b = ::benchmark::RegisterBenchmark(
                  index.name + suf, bench_search<T>, index, i, dataset, no_lap_sync)
                  ->Unit(benchmark::kMillisecond)
                  /**
                   * The following are important for getting accuracy QPS measurements on both CPU
                   * and GPU These make sure that
                   *   - `end_to_end` ~ (`Time` * `Iterations`)
                   *   - `items_per_second` ~ (`total_queries` / `end_to_end`)
                   *   - Throughput = `items_per_second`
                   */
                  ->MeasureProcessCPUTime()
                  ->UseRealTime();

      if (metric_objective == Mode::kThroughput) { b->ThreadRange(threads[0], threads[1]); }
    }
  }
}

template <typename T>
void register_range_search(std::shared_ptr<const dataset<T>> dataset,
                           std::shared_ptr<const range_inputs<range_query_t<T>>> inputs,
                           std::vector<configuration::index>& indices,
                           Mode metric_objective,
                           const std::vector<int>& threads,
                           bool no_lap_sync,
                           const std::string& latency_log)
{
  for (auto& index : indices) {
    for (std::size_t i = 0; i < index.search_params.size(); i++) {
      auto suf = static_cast<std::string>(index.search_params[i]["override_suffix"]);
      index.search_params[i].erase("override_suffix");
      auto* b = ::benchmark::RegisterBenchmark(index.name + suf,
                                               bench_range_search<T>,
                                               index,
                                               i,
                                               dataset,
                                               inputs,
                                               no_lap_sync,
                                               latency_log)
                  ->Unit(benchmark::kMillisecond)
                  ->MeasureProcessCPUTime()
                  ->UseRealTime();
      if (detail::open_loop.enabled) {
        // One open-loop experiment per benchmark: no warm-up run, no iteration search.
        b->Iterations(1)->MinWarmUpTime(0.0);
      } else if (metric_objective == Mode::kThroughput) {
        b->ThreadRange(threads[0], threads[1]);
      }
    }
  }
}

template <typename T>
void dispatch_benchmark(std::string cmdline,
                        configuration& conf,
                        bool force_overwrite,
                        bool build_mode,
                        bool search_mode,
                        kv_series override_kv,
                        Mode metric_objective,
                        const std::vector<int>& threads,
                        bool no_lap_sync,
                        const std::string& latency_log)
{
  ::benchmark::AddCustomContext("command_line", cmdline);
  for (auto [key, value] : host_info()) {
    ::benchmark::AddCustomContext(key, value);
  }
  if (cudart.found()) {
    for (auto [key, value] : cuda_info()) {
      ::benchmark::AddCustomContext(key, value);
    }
  }
  auto& dataset_conf = conf.get_dataset_conf();
  auto base_file     = dataset_conf.base_file;
  auto query_file    = dataset_conf.query_file;
  auto gt_file       = dataset_conf.groundtruth_neighbors_file;
  auto dataset =
    std::make_shared<bench::dataset<T>>(dataset_conf.name,
                                        base_file,
                                        dataset_conf.subset_first_row,
                                        dataset_conf.subset_size,
                                        query_file,
                                        dataset_conf.distance,
                                        gt_file,
                                        search_mode ? dataset_conf.filtering_rate : std::nullopt);
  ::benchmark::AddCustomContext("dataset", dataset_conf.name);
  ::benchmark::AddCustomContext("distance", dataset_conf.distance);
  std::vector<configuration::index>& indices = conf.get_indices();
  if (build_mode) {
    if (file_exists(base_file)) {
      log_info("Using the dataset file '%s'", base_file.c_str());
      ::benchmark::AddCustomContext("n_records", std::to_string(dataset->base_set_size()));
      ::benchmark::AddCustomContext("dim", std::to_string(dataset->dim()));
    } else {
      log_warn("dataset file '%s' does not exist; benchmarking index building is impossible.",
               base_file.c_str());
    }
    std::vector<configuration::index> more_indices{};
    for (auto& index : indices) {
      for (auto param : apply_overrides(index.build_param, override_kv)) {
        auto modified_index        = index;
        modified_index.build_param = param;
        more_indices.push_back(modified_index);
      }
    }
    std::swap(more_indices, indices);  // update the config in case algorithms need to access it
    register_build<T>(dataset, indices, force_overwrite, no_lap_sync);
  } else if (search_mode) {
    if (file_exists(query_file)) {
      log_info("Using the query file '%s'", query_file.c_str());
      ::benchmark::AddCustomContext("max_n_queries", std::to_string(dataset->query_set_size()));
      ::benchmark::AddCustomContext("dim", std::to_string(dataset->dim()));
      if (gt_file.has_value()) {
        if (file_exists(*gt_file)) {
          log_info("Using the ground truth file '%s'", gt_file->c_str());
          ::benchmark::AddCustomContext("max_k", std::to_string(dataset->max_k()));
        } else {
          log_warn("Ground truth file '%s' does not exist; the recall won't be reported.",
                   gt_file->c_str());
        }
      } else {
        log_warn(
          "Ground truth file is not provided; the recall won't be reported. NB: use "
          "the 'groundtruth_neighbors_file' alongside the 'query_file' key to specify the "
          "path to "
          "the ground truth in your conf.json.");
      }
    } else {
      log_warn("Query file '%s' does not exist; benchmarking search is impossible.",
               query_file.c_str());
    }
    for (auto& index : indices) {
      index.search_params = apply_overrides(index.search_params, override_kv);
    }
    const auto range_radius = indices.empty() ? std::nullopt : indices.front().range_radius;
    if (range_radius.has_value()) {
      ::benchmark::AddCustomContext("range_radius", *range_radius);
      auto inputs = make_range_inputs<range_query_t<T>>(dataset_conf, *range_radius);
      log_info(
        "Range search with radius '%s' over %zu queries", range_radius->c_str(), inputs->n_queries);
      register_range_search<T>(
        dataset, inputs, indices, metric_objective, threads, no_lap_sync, latency_log);
    } else {
      register_search<T>(dataset, indices, metric_objective, threads, no_lap_sync);
    }
  }
}

inline auto parse_bool_flag(const char* arg, const char* pat, bool& result) -> bool
{
  if (strcmp(arg, pat) == 0) {
    result = true;
    return true;
  }
  return false;
}

inline auto parse_string_flag(const char* arg, const char* pat, std::string& result) -> bool
{
  auto n = strlen(pat);
  if (strncmp(pat, arg, strlen(pat)) == 0) {
    result = arg + n + 1;
    return true;
  }
  return false;
}

inline auto run_main(int argc, char** argv) -> int
{
  bool force_overwrite        = false;
  bool build_mode             = false;
  bool search_mode            = false;
  bool no_lap_sync            = false;
  std::string data_prefix     = "data";
  std::string index_prefix    = "index";
  std::string new_override_kv = "";
  std::string mode            = "latency";
  std::string threads_arg_txt = "";
  std::string latency_log     = "";
  std::string arrival_rate    = "";
  std::string ol_duration     = "";
  std::string ol_warmup       = "";
  std::string ol_seed         = "";
  std::vector<int> threads    = {1, -1};  // min_thread, max_thread
  kv_series override_kv{};

  char arg0_default[] = "benchmark";  // NOLINT
  char* args_default  = arg0_default;
  if (!argv) {
    argc = 1;
    argv = &args_default;
  }
  if (argc == 1) {
    printf_usage();
    return -1;
  }
  // Save command line for reproducibility.
  std::string cmdline(argv[0]);
  for (int i = 1; i < argc; i++) {
    cmdline += " " + std::string(argv[i]);
  }

  char* conf_path = argv[--argc];
  std::ifstream conf_stream(conf_path);

  // --range_query_log=<file>: the per-query quality log of the range mode.
  for (int i = 1; i < argc; i++) {
    if (parse_string_flag(argv[i], "--range_query_log", detail::range_query_log) ||
        parse_string_flag(argv[i], "--range_pairs_out", detail::range_pairs_out)) {
      for (int j = i; j < argc - 1; j++) {
        argv[j] = argv[j + 1];
      }
      argc--;
      i--;
    }
  }

  for (int i = 1; i < argc; i++) {
    if (parse_bool_flag(argv[i], "--force", force_overwrite) ||
        parse_bool_flag(argv[i], "--build", build_mode) ||
        parse_bool_flag(argv[i], "--search", search_mode) ||
        parse_bool_flag(argv[i], "--no-lap-sync", no_lap_sync) ||
        parse_string_flag(argv[i], "--data_prefix", data_prefix) ||
        parse_string_flag(argv[i], "--index_prefix", index_prefix) ||
        parse_string_flag(argv[i], "--mode", mode) ||
        parse_string_flag(argv[i], "--override_kv", new_override_kv) ||
        parse_string_flag(argv[i], "--threads", threads_arg_txt) ||
        parse_string_flag(argv[i], "--latency_log", latency_log) ||
        parse_string_flag(argv[i], "--arrival_rate", arrival_rate) ||
        parse_string_flag(argv[i], "--duration", ol_duration) ||
        parse_string_flag(argv[i], "--warmup", ol_warmup) ||
        parse_string_flag(argv[i], "--seed", ol_seed)) {
      if (!threads_arg_txt.empty()) {
        auto threads_arg = split(threads_arg_txt, ':');
        threads[0]       = std::stoi(threads_arg[0]);
        if (threads_arg.size() > 1) {
          threads[1] = std::stoi(threads_arg[1]);
        } else {
          threads[1] = threads[0];
        }
        threads_arg_txt = "";
      }
      if (!new_override_kv.empty()) {
        auto kvv = split(new_override_kv, ':');
        auto key = kvv[0];
        std::vector<nlohmann::json> vals{};
        for (std::size_t j = 1; j < kvv.size(); j++) {
          vals.push_back(nlohmann::json::parse(kvv[j]));
        }
        override_kv.emplace_back(key, vals);
        new_override_kv = "";
      }
      for (int j = i; j < argc - 1; j++) {
        argv[j] = argv[j + 1];
      }
      argc--;
      i--;
    }
  }

  Mode metric_objective = Mode::kLatency;
  if (mode == "throughput") { metric_objective = Mode::kThroughput; }
  if (mode == "open_loop") {
    // Range search only: one benchmark thread offers the load, --threads servers take it.
    auto& ol   = detail::open_loop;
    ol.enabled = true;
    if (arrival_rate.empty()) {
      log_error("--mode=open_loop needs --arrival_rate=<queries per second>");
      return -1;
    }
    ol.arrival_rate = std::stod(arrival_rate);
    if (!ol_duration.empty()) { ol.duration = std::stod(ol_duration); }
    if (!ol_warmup.empty()) { ol.warmup = std::stod(ol_warmup); }
    if (!ol_seed.empty()) { ol.seed = std::stoull(ol_seed); }
    if (!(ol.arrival_rate > 0) || !(ol.duration > 0) || !(ol.warmup >= 0) ||
        !std::isfinite(ol.arrival_rate * (ol.warmup + ol.duration))) {
      log_error("--mode=open_loop needs --arrival_rate > 0, --duration > 0 and --warmup >= 0");
      return -1;
    }
    if (ol.arrival_rate * (ol.warmup + ol.duration) > detail::open_loop_conf::kMaxArrivals) {
      log_error(
        "--mode=open_loop: at most %.0f arrivals per experiment (arrival rate x (warm-up + "
        "duration))",
        detail::open_loop_conf::kMaxArrivals);
      return -1;
    }
    ol.servers = std::max(threads[1] > 0 ? threads[1] : threads[0], 1);
    threads    = {1, 1};
    // One experiment per benchmark: Google Benchmark's own warm-up would run it twice, and a
    // per-benchmark warm-up of 0 does not override the flag, so the flag is dropped here.
    for (int i = 1; i < argc; i++) {
      if (std::string_view(argv[i]).rfind("--benchmark_min_warmup_time", 0) == 0) {
        log_info("--mode=open_loop: %s ignored (the mode's own --warmup applies)", argv[i]);
        for (int j = i; j < argc - 1; j++) {
          argv[j] = argv[j + 1];
        }
        argc--;
        i--;
      }
    }
  } else if (!arrival_rate.empty() || !ol_duration.empty() || !ol_warmup.empty() ||
             !ol_seed.empty()) {
    log_error("--arrival_rate, --duration, --warmup and --seed apply to --mode=open_loop only");
    return -1;
  }

  int max_threads =
    (metric_objective == Mode::kThroughput) ? std::thread::hardware_concurrency() : 1;
  if (threads[1] == -1) threads[1] = max_threads;

  if (metric_objective == Mode::kLatency) {
    if (threads[0] != 1 || threads[1] != 1) {
      log_warn("Latency mode enabled. Overriding threads arg, running with single thread.");
      threads = {1, 1};
    }
  }

  if (build_mode == search_mode) {
    log_error("One and only one of --build and --search should be specified");
    printf_usage();
    return -1;
  }

  if (!conf_stream) {
    log_error("Can't open configuration file: %s", conf_path);
    return -1;
  }

  if (cudart.needed() && !cudart.found()) {
    log_warn("cudart library is not found, GPU-based indices won't work.");
  }

  auto& conf        = bench::configuration::initialize(conf_stream, data_prefix, index_prefix);
  std::string dtype = conf.get_dataset_conf().dtype;
  if (detail::open_loop.enabled &&
      (conf.get_indices().empty() || !conf.get_indices().front().range_radius.has_value())) {
    log_error(
      "--mode=open_loop is a range-search mode: the configuration needs a range radius "
      "(search_basic_param.radius; --range-radius in cuvs_bench.run)");
    return -1;
  }

  if (dtype == "float") {
    dispatch_benchmark<float>(cmdline,
                              conf,
                              force_overwrite,
                              build_mode,
                              search_mode,
                              override_kv,
                              metric_objective,
                              threads,
                              no_lap_sync,
                              latency_log);
  } else if (dtype == "half") {
    dispatch_benchmark<half>(cmdline,
                             conf,
                             force_overwrite,
                             build_mode,
                             search_mode,
                             override_kv,
                             metric_objective,
                             threads,
                             no_lap_sync,
                             latency_log);
  } else if (dtype == "uint8") {
    dispatch_benchmark<std::uint8_t>(cmdline,
                                     conf,
                                     force_overwrite,
                                     build_mode,
                                     search_mode,
                                     override_kv,
                                     metric_objective,
                                     threads,
                                     no_lap_sync,
                                     latency_log);
  } else if (dtype == "int8") {
    dispatch_benchmark<std::int8_t>(cmdline,
                                    conf,
                                    force_overwrite,
                                    build_mode,
                                    search_mode,
                                    override_kv,
                                    metric_objective,
                                    threads,
                                    no_lap_sync,
                                    latency_log);
  } else {
    log_error("datatype '%s' is not supported", dtype.c_str());
    return -1;
  }

  ::benchmark::Initialize(&argc, argv, printf_usage);
  if (::benchmark::ReportUnrecognizedArguments(argc, argv)) return -1;
  ::benchmark::RunSpecifiedBenchmarks();
  ::benchmark::Shutdown();
  // Release a possibly cached algo object, so that it cannot be alive longer than the handle
  // to a shared library it depends on (dynamic benchmark executable).
  current_algo.reset();
  current_algo_props.reset();
  for (auto& inputs : detail::range_inputs_registry) {
    inputs->release();
  }
  detail::range_inputs_registry.clear();
  reset_global_device_resources();
  return 0;
}
};  // namespace cuvs::bench
