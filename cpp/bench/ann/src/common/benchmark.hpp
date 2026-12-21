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
#include "util.hpp"

#include <benchmark/benchmark.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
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

/** Per-thread scratch of the range mode's top-k path (candidates, scores, flags, counts). */
inline std::vector<std::unique_ptr<ws_buffer>> topk_scratch_pool;
inline std::mutex topk_scratch_mutex;

inline auto get_topk_scratch(size_t size) -> ws_buffer&
{
  auto stream = get_stream_from_global_pool();
  std::lock_guard guard(topk_scratch_mutex);
  if (static_cast<int>(topk_scratch_pool.size()) < benchmark_n_threads) {
    topk_scratch_pool.resize(benchmark_n_threads);
  }
  auto& b = topk_scratch_pool[benchmark_thread_id];
  if (!b || b->size() < size) { b = std::make_unique<ws_buffer>(size, stream); }
  return *b;
}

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
        auto stream        = get_stream_from_global_pool();
        base_type_queries_ = std::make_unique<ws_buffer>(n_queries * dim * sizeof(T), stream);
        topk_range_ops_instance<T>.convert_queries(
          query_data(MemoryType::kDevice),
          reinterpret_cast<T*>(base_type_queries_->data(MemoryType::kDevice)),
          n_queries * dim,
          stream);
        detail::sync_stream(stream);
      }
      return reinterpret_cast<const T*>(base_type_queries_->data(MemoryType::kDevice));
#else
      throw std::runtime_error("the top-k path of the range mode needs a GPU build");
#endif
    }
  }

  /** Queries in the given memory type. */
  [[nodiscard]] auto query_data(MemoryType mem) const -> const QT*
  {
    if (mem == MemoryType::kDevice) {
      queries->transfer_data(MemoryType::kDevice, MemoryType::kHost);
    }
    return reinterpret_cast<const QT*>(queries->data(mem));
  }
  /** Radii in the given memory type. */
  [[nodiscard]] auto radii_data(MemoryType mem) const -> const float*
  {
    if (mem == MemoryType::kDevice) {
      radii->transfer_data(MemoryType::kDevice, MemoryType::kHost);
    }
    return reinterpret_cast<const float*>(radii->data(mem));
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
                                                        it->radii_file);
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
  std::memcpy(
    in->queries->data(MemoryType::kHost), host_queries.data(), host_queries.size() * sizeof(QT));
  const auto& radii = in->groundtruth->radii();
  in->radii         = std::make_unique<ws_buffer>(radii.size() * sizeof(float), stream);
  std::memcpy(in->radii->data(MemoryType::kHost), radii.data(), radii.size() * sizeof(float));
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

/**
 * Turns the factor of an algorithm's distances into scores: +1 if its top-k distances are ordered
 * best first in the direction of the metric, -1 if they are negated (e.g. a negated inner product).
 */
inline auto detect_distance_sign(const std::vector<int64_t>& ids,
                                 const std::vector<float>& distances,
                                 int64_t n_queries,
                                 int64_t k,
                                 int64_t n_rows,
                                 bool larger_is_better) -> float
{
  for (int64_t q = 0; q < n_queries; q++) {
    int64_t first = -1, last = -1;
    for (int64_t j = 0; j < k; j++) {
      auto id = ids[q * k + j];
      if (id < 0 || id >= n_rows) { continue; }
      if (first < 0) { first = j; }
      last = j;
    }
    if (first < 0 || last == first) { continue; }
    auto d0 = distances[q * k + first];
    auto d1 = distances[q * k + last];
    if (d0 == d1) { continue; }
    return (larger_is_better ? d0 > d1 : d0 < d1) ? 1.0f : -1.0f;
  }
  return 1.0f;
}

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
      try {
        a->set_search_dataset(dataset->base_set(current_algo_props->dataset_memory_type),
                              dataset->base_set_size());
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
        if (refine) { (void)dataset->base_set(MemoryType::kDevice); }
      }
    } catch (const std::exception& ex) {
      state.SkipWithError("Preparing the range inputs: " + std::string(ex.what()));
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
  int64_t* indices_ptr    = nullptr;
  float* distances_ptr    = nullptr;
  int64_t* offsets_ptr    = nullptr;
  auto acquire_output     = [&](size_t cap) {
    const size_t idx_bytes  = align(cap * sizeof(int64_t));
    const size_t dist_bytes = align(cap * sizeof(float));
    const size_t off_bytes  = (n_queries + 1) * sizeof(int64_t);
    auto& out_buf  = get_result_buffer_from_global_pool(idx_bytes + dist_bytes + off_bytes);
    auto* out_base = reinterpret_cast<uint8_t*>(out_buf.data(mem));
    indices_ptr    = reinterpret_cast<int64_t*>(out_base);
    distances_ptr  = reinterpret_cast<float*>(out_base + idx_bytes);
    offsets_ptr    = reinterpret_cast<int64_t*>(out_base + idx_bytes + dist_bytes);
    capacity       = cap;
  };
  acquire_output(capacity);

  // Scratch of the top-k path: candidates and their distances / scores, flags, counts.
  int64_t* cand_ids     = nullptr;
  float* cand_dists     = nullptr;
  uint8_t* cand_flags   = nullptr;
  int64_t* cand_counts  = nullptr;
  const T* queries_base = nullptr;
  const T* dataset_rows = nullptr;
  float distance_sign   = 1.0f;
  if (topk_path) {
    const size_t nk        = n_queries * static_cast<size_t>(topk);
    const size_t ids_bytes = align(nk * sizeof(int64_t));
    const size_t d_bytes   = align(nk * sizeof(float));
    const size_t f_bytes   = align(nk);
    auto& scratch = detail::get_topk_scratch(ids_bytes + d_bytes + f_bytes + n_queries * 8);
    auto* base    = reinterpret_cast<uint8_t*>(scratch.data(MemoryType::kDevice));
    cand_ids      = reinterpret_cast<int64_t*>(base);
    cand_dists    = reinterpret_cast<float*>(base + ids_bytes);
    cand_flags    = base + ids_bytes + d_bytes;
    cand_counts   = reinterpret_cast<int64_t*>(base + ids_bytes + d_bytes + f_bytes);
    queries_base  = inputs->template base_type_queries<T>();
    if (refine) { dataset_rows = dataset->base_set(MemoryType::kDevice); }
  }

  // One batch: the algorithm's range search, or top-k + optional refine + cut.
  auto run_batch = [&](const algo<T>& alg, size_t offset, bool timed) -> range_search_output {
    if (!topk_path) {
      return alg.range_search(queries + offset * dim,
                              n_queries,
                              radii + offset,
                              offsets_ptr,
                              indices_ptr,
                              distances_ptr,
                              static_cast<int64_t>(capacity));
    }
    alg.search(queries_base + offset * dim, n_queries, topk, cand_ids, cand_dists);
    topk_cut_args<T> args;
    args.n_queries        = n_queries;
    args.k                = topk;
    args.dim              = dim;
    args.neighbors        = cand_ids;
    args.distances        = cand_dists;
    args.radii            = radii + offset;
    args.larger_is_better = larger_is_better;
    args.distance_sign    = distance_sign;
    args.refine           = refine;
    args.inner_product    = larger_is_better;
    args.dataset          = dataset_rows;
    args.n_rows           = static_cast<int64_t>(dataset->base_set_size());
    if constexpr (std::is_same_v<QT, float>) { args.queries = queries + offset * dim; }
    args.scores      = cand_dists;
    args.flags       = cand_flags;
    args.counts      = cand_counts;
    args.row_offsets = offsets_ptr;
    args.capacity    = static_cast<int64_t>(capacity);
    args.stream      = dynamic_cast<const algo_gpu&>(alg).get_sync_stream();
    auto total       = topk_range_ops_instance<T>.count(args);
    int64_t reruns   = 0;
    if (total > args.capacity) {
      // Grow the output (rare: only false positives exceed the ground-truth based capacity).
      std::vector<int64_t> h_offsets(n_queries + 1);
      detail::copy_to_host(h_offsets.data(), offsets_ptr, h_offsets.size() * sizeof(int64_t));
      acquire_output(static_cast<size_t>(total + total / 8));
      detail::copy_to_device(offsets_ptr, h_offsets.data(), h_offsets.size() * sizeof(int64_t));
      args.row_offsets = offsets_ptr;
      args.capacity    = static_cast<int64_t>(capacity);
      reruns           = timed ? 1 : 0;
    }
    args.indices       = indices_ptr;
    args.out_distances = distances_ptr;
    topk_range_ops_instance<T>.compact(args);
    range_search_output out;
    out.row_offsets     = offsets_ptr;
    out.indices         = indices_ptr;
    out.distances       = distances_ptr;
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
      // The direction of the algorithm's distances, from one untimed search of the first batch.
      try {
        const size_t nk = n_queries * static_cast<size_t>(topk);
        a->search(queries_base, n_queries, topk, cand_ids, cand_dists);
        detail::sync_stream(dynamic_cast<const algo_gpu&>(*a).get_sync_stream());
        std::vector<int64_t> h_ids(nk);
        std::vector<float> h_dists(nk);
        detail::copy_to_host(h_ids.data(), cand_ids, nk * sizeof(int64_t));
        detail::copy_to_host(h_dists.data(), cand_dists, nk * sizeof(float));
        distance_sign = detect_distance_sign(h_ids,
                                             h_dists,
                                             n_queries,
                                             topk,
                                             static_cast<int64_t>(dataset->base_set_size()),
                                             larger_is_better);
      } catch (const std::exception& e) {
        state.SkipWithError("Top-k search: " + std::string(e.what()));
        return;
      }
    }
    cuda_timer gpu_timer{a};
    // Per-batch GPU time: events on the algorithm's stream around each call (the calls return a
    // complete answer, so the stop event has completed when they return).
    detail::batch_events events{dynamic_cast<const algo_gpu*>(a.get())};
    auto start = std::chrono::high_resolution_clock::now();
    {
      [[maybe_unused]] auto gpu_all = gpu_timer.lap(no_lap_sync);
      for (auto _ : state) {
        auto t0 = std::chrono::high_resolution_clock::now();
        {
          [[maybe_unused]] auto ntx_lap = nvtx.lap();
          [[maybe_unused]] auto gpu_lap = gpu_timer.lap(!no_lap_sync);
          try {
            events.start();
            auto out = run_batch(*a, batch_offset, true);
            events.stop();
            n_rerun_queries += out.n_rerun_queries;
            n_rerun_overflow += out.n_rerun_overflow;
            n_rerun_incomplete += out.n_rerun_incomplete;
          } catch (const std::exception& e) {
            state.SkipWithError("Benchmark loop: " + std::string(e.what()));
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
    auto end      = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::duration<double>>(end - start).count();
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
  size_t n_truncated  = 0;
  size_t n_returned   = 0;
  size_t n_duplicates = 0;
  std::vector<int64_t> row;
  std::vector<int64_t> h_offsets(n_queries + 1);
  std::vector<int64_t> h_indices;
  // The quality pass also times every batch once: the latency over all queries.
  std::vector<double> all_latencies;
  std::vector<double> all_answers;  // true pairs per query, averaged over each batch
  detail::batch_events all_events{dynamic_cast<const algo_gpu*>(a.get())};
  for (size_t b = 0; b < query_set_size; b += n_queries) {
    range_search_output out;
    try {
      auto t0 = std::chrono::high_resolution_clock::now();
      all_events.start();
      out = run_batch(*a, b, false);
      all_events.stop();
      all_latencies.push_back(std::chrono::duration_cast<std::chrono::duration<double>>(
                                std::chrono::high_resolution_clock::now() - t0)
                                .count());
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
    for (size_t i = 0; i < n_queries; i++) {
      const auto row_begin = h_offsets[i] - h_offsets[0];
      const auto row_len   = h_offsets[i + 1] - h_offsets[i];
      // Pairs returned twice count once (and are reported as duplicates).
      row.assign(h_indices.begin() + row_begin, h_indices.begin() + row_begin + row_len);
      std::sort(row.begin(), row.end());
      const auto n_unique = std::unique(row.begin(), row.end()) - row.begin();
      n_returned += row_len;
      n_duplicates += row_len - n_unique;
      metrics.add(gt.compare(b + i, row.data(), n_unique));
      // Every one of the top-k candidates is in range: the answer may be cut short at k.
      if (topk_path && row_len >= topk) { n_truncated++; }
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
  if (topk_path) {
    state.counters.insert({{"truncated_share", static_cast<double>(n_truncated) / nq}});
    state.counters.insert({{"distance_sign", static_cast<double>(distance_sign)}});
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
  auto& cached = eval_cache[eval_key];
  for (const auto& name : extra_names) {
    cached.emplace_back(name, state.counters.at(name).value);
  }
  for (const auto& name :
       {"Recall",           "recall_mean",     "recall_p01",         "share_q_recall_ge_0.99",
        "meets_target",     "precision",       "pair_recall_strict", "precision_strict",
        "answer_mean",      "answer_max",      "returned_mean",      "evaluated_queries",
        "Latency_all_mean", "Latency_all_p50", "Latency_all_p99",    "GPU_all_p50",
        "GPU_all_p99",      "duplicate_share", "truncated_share",    "distance_sign"}) {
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
    "          [--mode=<latency|throughput>\n"
    "          [--threads=min[:max]]\n"
    "          [--no-lap-sync]\n"
    "          [--latency_log=<file>]\n"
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
    "  --mode=<latency|throughput>"
    " run the benchmarks in latency (accumulate times spent in each batch) or "
    " throughput (pipeline batches and measure end-to-end) mode\n"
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
      if (metric_objective == Mode::kThroughput) { b->ThreadRange(threads[0], threads[1]); }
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
        parse_string_flag(argv[i], "--latency_log", latency_log)) {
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
  detail::topk_scratch_pool.clear();
  reset_global_device_resources();
  return 0;
}
};  // namespace cuvs::bench
