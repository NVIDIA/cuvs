/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "ann_types.hpp"
#include "conf.hpp"
#include "dataset.hpp"
#include "nvtx_stats.hpp"
#include "util.hpp"

#include <benchmark/benchmark.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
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

/**
 * Per-query quality of a filtered search, summed over the scored queries.
 *
 * A returned id outside [0, rows) means "no result" (an algorithm returns such a sentinel when
 * fewer than k rows pass the filter), whatever its value.
 */
struct query_quality {
  double recall_sum         = 0.0;  // sum of per-query recall over queries with a non-empty truth
  double recall_min         = 1.0;  // the worst per-query recall among them
  std::size_t scored        = 0;    // number of queries with a non-empty truth
  std::size_t short_results = 0;    // queries with fewer valid results than min(k, truth size)
  std::size_t failing       = 0;    // returned in-range ids that fail the query's filter
  std::size_t empty_truth   = 0;    // queries whose truth is empty (their filter passes no row)
  std::size_t truth_failing = 0;    // true neighbors that fail the query's filter

  template <typename IdxT, typename index_type>
  void add(const query_filter_set& filters,
           const ground_truth_map<IdxT>& gt_maps,
           std::size_t query_idx,
           const index_type* candidates,
           std::uint32_t k,
           std::size_t matching,
           std::size_t total)
  {
    const auto filter = filters.filter_of(query_idx);
    const auto n_rows = filters.n_rows();
    auto in_range = [n_rows](auto id) { return id >= 0 && static_cast<std::size_t>(id) < n_rows; };
    std::size_t n_valid = 0;
    for (std::uint32_t i = 0; i < k; i++) {
      auto id = candidates[i];
      if (!in_range(id)) { continue; }
      n_valid++;
      if (!filters.passes(filter, id)) { failing++; }
    }
    if (!gt_maps.has_truth(query_idx)) { return; }
    const auto& truth = gt_maps.truth(query_idx);
    for (const auto& [id, rank] : truth) {
      if (!in_range(id) || !filters.passes(filter, id)) { truth_failing++; }
    }
    if (truth.empty()) {
      empty_truth++;
      return;
    }
    // `total` is min(k, truth size), as computed by `ground_truth_map::count_matches`
    auto recall = static_cast<double>(matching) / static_cast<double>(total);
    recall_sum += recall;
    recall_min = std::min(recall_min, recall);
    scored++;
    if (n_valid < total) { short_results++; }
  }

  void merge(const query_quality& other)
  {
    recall_sum += other.recall_sum;
    recall_min = std::min(recall_min, other.recall_min);
    scored += other.scored;
    short_results += other.short_results;
    failing += other.failing;
    empty_truth += other.empty_truth;
    truth_failing += other.truth_failing;
  }
};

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

    if (const auto* qf = dataset->query_filters(); qf != nullptr) {
      try {
        a->set_query_filters(query_filters{
          qf->n_rows(),
          qf->n_words(),
          qf->n_filters(),
          qf->host_bitset(0),
          [qf]() { return qf->device_bitsets().data(); },
          qf->map(),
          qf->filtering_rates().data(),
          n_queries,
          query_set_size,
        });
      } catch (const std::exception& ex) {
        state.SkipWithError("Query filters: " + std::string(ex.what()));
        return;
      }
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
          a->select_batch(batch_offset);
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

    // With query filters, also score every query on its own.
    const auto* qf = dataset->query_filters();
    std::vector<query_quality> local_quality(num_workers);

    auto recall_range = [&](size_t start, size_t end, int tid) {
      for (size_t i_out_idx = start; i_out_idx < end; ++i_out_idx) {
        auto* candidates       = neighbors_host + i_out_idx * k;
        auto query_idx         = orig_query_idx(i_out_idx);
        auto [matching, total] = gt_maps->count_matches(query_idx, candidates, k);
        local_match_count[tid] += matching;
        local_total_count[tid] += total;
        if (qf != nullptr) {
          local_quality[tid].add(*qf, *gt_maps, query_idx, candidates, k, matching, total);
        }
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

    if (qf != nullptr) {
      query_quality quality{};
      for (const auto& q : local_quality) {
        quality.merge(q);
      }
      if (quality.truth_failing > 0) {
        state.SkipWithError(
          "The ground truth doesn't match the query filters: " +
          std::to_string(quality.truth_failing) +
          " true neighbors fail the filter of their query. The ground truth must hold the exact "
          "answers under 'query_filter_file'.");
        return;
      }
      /* NOTE: quality counters in the throughput mode

      Like `Recall`, the counters are averaged over the threads. Each thread scores the queries of
      its own result buffer; given enough iterations, every thread scores the whole query set.
      */
      const auto avg = benchmark::Counter::kAvgThreads;
      if (quality.scored > 0) {
        state.counters.insert(
          {"RecallMean", {quality.recall_sum / static_cast<double>(quality.scored), avg}});
        state.counters.insert({"RecallMin", {quality.recall_min, avg}});
      }
      state.counters.insert({"Short", {static_cast<double>(quality.short_results), avg}});
      state.counters.insert({"Failing", {static_cast<double>(quality.failing), avg}});
      state.counters.insert({"EmptyTruth", {static_cast<double>(quality.empty_truth), avg}});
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
    " throughput (QPS). Note there's a sync at the end of the benchmark loop in any case.\n");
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
void dispatch_benchmark(std::string cmdline,
                        configuration& conf,
                        bool force_overwrite,
                        bool build_mode,
                        bool search_mode,
                        kv_series override_kv,
                        Mode metric_objective,
                        const std::vector<int>& threads,
                        bool no_lap_sync)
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
  // Query filters are used in the search mode only.
  auto filters_file      = search_mode ? dataset_conf.filters_file : std::nullopt;
  auto query_filter_file = search_mode ? dataset_conf.query_filter_file : std::nullopt;
  auto dataset =
    std::make_shared<bench::dataset<T>>(dataset_conf.name,
                                        base_file,
                                        dataset_conf.subset_first_row,
                                        dataset_conf.subset_size,
                                        query_file,
                                        dataset_conf.distance,
                                        gt_file,
                                        search_mode ? dataset_conf.filtering_rate : std::nullopt,
                                        filters_file,
                                        query_filter_file);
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
    register_search<T>(dataset, indices, metric_objective, threads, no_lap_sync);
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
        parse_string_flag(argv[i], "--threads", threads_arg_txt)) {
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
                              no_lap_sync);
  } else if (dtype == "half") {
    dispatch_benchmark<half>(cmdline,
                             conf,
                             force_overwrite,
                             build_mode,
                             search_mode,
                             override_kv,
                             metric_objective,
                             threads,
                             no_lap_sync);
  } else if (dtype == "uint8") {
    dispatch_benchmark<std::uint8_t>(cmdline,
                                     conf,
                                     force_overwrite,
                                     build_mode,
                                     search_mode,
                                     override_kv,
                                     metric_objective,
                                     threads,
                                     no_lap_sync);
  } else if (dtype == "int8") {
    dispatch_benchmark<std::int8_t>(cmdline,
                                    conf,
                                    force_overwrite,
                                    build_mode,
                                    search_mode,
                                    override_kv,
                                    metric_objective,
                                    threads,
                                    no_lap_sync);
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
  reset_global_device_resources();
  return 0;
}
};  // namespace cuvs::bench
