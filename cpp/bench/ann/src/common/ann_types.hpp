/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "cuda_stub.hpp"  // cudaStream_t

#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace cuvs::bench {

/** Benchmark mode: measuring latency vs throughput. */
enum class Mode {
  kThroughput,  // See how many vectors we can push through
  kLatency      // See how fast we can push a vector through
};

enum class MemoryType {
  kHost,
  kHostMmap,
  kHostPinned,
  kDevice,
  kManaged,
};

/** Request 2MB huge pages support for an allocation */
enum class HugePages {
  /** Don't use huge pages if possible. */
  kDisable = 0,
  /** Enable huge pages if possible, ignore otherwise. */
  kAsk = 1,
  /** Enable huge pages if possible, warn the user otherwise. */
  kRequire = 2,
  /** Force enable huge pages, throw an exception if not possible. */
  kDemand = 3
};

enum class Metric {
  kInnerProduct,
  kEuclidean,
};

inline auto parse_metric(const std::string& metric_str) -> Metric
{
  if (metric_str == "inner_product") {
    return cuvs::bench::Metric::kInnerProduct;
  } else if (metric_str == "euclidean") {
    return cuvs::bench::Metric::kEuclidean;
  } else {
    throw std::runtime_error("invalid metric: '" + metric_str + "'");
  }
}

inline auto parse_memory_type(const std::string& memory_type) -> MemoryType
{
  if (memory_type == "host") {
    return MemoryType::kHost;
  } else if (memory_type == "mmap") {
    return MemoryType::kHostMmap;
  } else if (memory_type == "pinned") {
    return MemoryType::kHostPinned;
  } else if (memory_type == "device") {
    return MemoryType::kDevice;
  } else if (memory_type == "managed") {
    return MemoryType::kManaged;
  } else {
    throw std::runtime_error("invalid memory type: '" + memory_type + "'");
  }
}

struct algo_property {
  MemoryType dataset_memory_type;
  // neighbors/distances should have same memory type as queries
  MemoryType query_memory_type;
};

/**
 * Estimated work done by one search() call, used for throughput counters.
 * A field is empty if the algorithm cannot estimate it.
 */
struct work_estimate {
  std::optional<double> flops;
  std::optional<size_t> bytes;
};

/**
 * Query type of a range search on a dataset of type `T`: half datasets are searched with float
 * queries (the distances are accumulated in fp32 against the stored half rows).
 */
template <typename T>
using range_query_t = std::conditional_t<std::is_same_v<T, half>, float, T>;

/**
 * Output of one range search call: a CSR matrix with one row per query, in the algorithm's query
 * memory type. The pointers stay valid until the next range search call on the same algo object.
 */
struct range_search_output {
  /** [batch_size + 1] row offsets, starting at 0. */
  const int64_t* row_offsets = nullptr;
  /** [n_neighbors] dataset ids (the order within a row is up to the algorithm). */
  const int64_t* indices = nullptr;
  /** [n_neighbors] distances, or nullptr if the algorithm does not return them. */
  const float* distances = nullptr;
  /** Number of pairs in the output. */
  int64_t n_neighbors = 0;
  /** Queries searched a second time because an output or internal buffer was too small. */
  int64_t n_rerun_queries = 0;
  /** Of those, the queries whose output did not fit (`overflow`) and those whose internal buffer
   * did not fit (`incomplete`). */
  int64_t n_rerun_overflow   = 0;
  int64_t n_rerun_incomplete = 0;
  /** With a result cap (`max_k`): the queries truncated at the cap, and of those the queries whose
   * total count is a lower bound (the bit-plane index without `exact_totals`). */
  int64_t n_truncated         = 0;
  int64_t n_total_lower_bound = 0;
};

/**
 * One batch of the range mode's top-k path, which answers a range search with any top-k
 * algorithm: search the `k` nearest candidates, optionally score them exactly against the dataset
 * rows ("refine"), and keep the candidates within each query's radius. All pointers are in device
 * memory.
 */
template <typename T>
struct topk_cut_args {
  int64_t n_queries = 0;
  int64_t k         = 0;
  int64_t dim       = 0;
  /** [n_queries, k] top-k ids and distances of `algo::search`. */
  const int64_t* neighbors = nullptr;
  const float* distances   = nullptr;
  /** [n_queries] radii. */
  const float* radii = nullptr;
  /** Whether a larger score is closer (inner product). */
  bool larger_is_better = false;
  /** Factor that turns the algorithm's distances into scores (-1 if it reports negated scores). */
  float distance_sign = 1.0f;
  /** Score the candidates exactly (fp32 accumulation) against `dataset` with `queries`. */
  bool refine = false;
  /** The exact score: inner product, or squared L2 distance. */
  bool inner_product = false;
  /** [n_rows, dim] dataset rows and [n_queries, dim] float queries (refine only). */
  const T* dataset     = nullptr;
  int64_t n_rows       = 0;
  const float* queries = nullptr;
  /** Scratch: [n_queries, k] scores and flags, [n_queries] counts. */
  float* scores   = nullptr;
  uint8_t* flags  = nullptr;
  int64_t* counts = nullptr;
  /** Output CSR: [n_queries + 1] row offsets, [capacity] ids and scores. */
  int64_t* row_offsets = nullptr;
  int64_t* indices     = nullptr;
  float* out_distances = nullptr;
  int64_t capacity     = 0;
  cudaStream_t stream  = nullptr;
};

/**
 * Device helpers of the top-k path, provided by the GPU benchmark executables (empty otherwise).
 */
template <typename T>
struct topk_range_ops {
  /** Convert [n] float values to T. */
  void (*convert_queries)(const float* in, T* out, size_t n, cudaStream_t stream) = nullptr;
  /** Score and count the candidates in range, fill `row_offsets` and return the number of pairs
   * (synchronizes the stream). */
  int64_t (*count)(const topk_cut_args<T>& args) = nullptr;
  /** Write the pairs in range, in candidate order (synchronizes the stream). */
  void (*compact)(const topk_cut_args<T>& args) = nullptr;
};

template <typename T>
inline topk_range_ops<T> topk_range_ops_instance{};

class algo_base {
 public:
  using index_type = int64_t;

  inline algo_base(Metric metric, int dim) : metric_(metric), dim_(dim) {}
  virtual ~algo_base() noexcept = default;

 protected:
  Metric metric_;
  int dim_;
};

/**
 * The GPU-based algorithms, which do not perform CPU synchronization at the end of their build or
 * search methods, must implement this interface.
 *
 * The `cuda_timer` / `cuda_lap`  from `util.hpp` uses this stream to record GPU times with events
 * and, if necessary, also synchronize (via events) between iterations.
 *
 * If the algo does not implement this interface, GPU timings are disabled.
 */
class algo_gpu {
 public:
  /**
   * Return the main cuda stream for this algorithm.
   * If any work is done in multiple streams, they should synchornize with the main stream at the
   * end.
   */
  [[nodiscard]] virtual auto get_sync_stream() const noexcept -> cudaStream_t = 0;
  /**
   * By default a GPU algorithm uses a fixed stream to order GPU operations.
   * However, an algorithm may need to synchronize with the host at the end of its execution.
   * In that case, also synchronizing with a benchmark event would put it at disadvantage.
   *
   * We can disable event sync by passing `false` here
   *   - ONLY IF THE ALGORITHM HAS PRODUCED ITS OUTPUT BY THE TIME IT SYNCHRONIZES WITH CPU.
   */
  [[nodiscard]] virtual auto uses_stream() const noexcept -> bool { return true; }
  virtual ~algo_gpu() noexcept = default;
};

template <typename T>
class algo : public algo_base {
 public:
  struct search_param {
    virtual ~search_param() = default;
    [[nodiscard]] virtual auto needs_dataset() const -> bool { return false; };
  };

  inline algo(Metric metric, int dim) : algo_base(metric, dim) {}
  ~algo() noexcept override = default;

  virtual void build(const T* dataset, size_t nrow) = 0;

  virtual void set_search_param(const search_param& param, const void* filter_bitset) = 0;
  // TODO(snanditale): this assumes that an algorithm can always return k results.
  // This is not always possible.
  virtual void search(const T* queries,
                      int batch_size,
                      int k,
                      algo_base::index_type* neighbors,
                      float* distances) const = 0;

  virtual void save(const std::string& file) const = 0;
  virtual void load(const std::string& file)       = 0;

  [[nodiscard]] virtual auto get_preference() const -> algo_property = 0;

  /**
   * Estimate the work done by one search() call of `n_queries` queries with the current search
   * parameters. The caller multiplies it by the number of calls.
   * Algorithms that cannot provide an estimate return an empty work_estimate (the default).
   */
  [[nodiscard]] virtual auto estimate_work(int /*n_queries*/, int /*k*/) const -> work_estimate
  {
    return {};
  }

  /** Whether the algorithm implements range_search(). */
  [[nodiscard]] virtual auto supports_range_search() const -> bool { return false; }
  /** Extra counters of the algorithm's range search (for example its probe rule). */
  [[nodiscard]] virtual auto range_counters() const -> std::vector<std::pair<std::string, double>>
  {
    return {};
  }
  /**
   * The files the range search reads while it searches, with the current search parameters (the
   * page-cache protocol, `cache: cold | warm`, acts on them); empty if it reads none.
   */
  [[nodiscard]] virtual auto search_files() const -> std::vector<std::string> { return {}; }
  /**
   * Whether the search reads every file of `search_files()` with O_DIRECT, around the page cache,
   * as it takes effect (not only as configured: without O_DIRECT support the reads fall back to the
   * page cache): `cache: cold` then evicts them once before the timed loop instead of before every
   * call.
   */
  [[nodiscard]] virtual auto search_files_direct() const -> bool { return false; }

  /**
   * Range search: for every query, every indexed row within its radius (`distance >= radius` for
   * inner product, `distance <= radius` for the squared euclidean distance).
   *
   * The output buffers are allocated by the benchmark in the algorithm's query memory type and
   * sized from the ground truth; an algorithm whose answer does not fit may search again into its
   * own storage and return pointers to it.
   *
   * @param[in] queries [batch_size, dim] queries
   * @param[in] batch_size number of queries
   * @param[in] radii [batch_size] radius of each query
   * @param[out] row_offsets [batch_size + 1]
   * @param[out] indices [capacity]
   * @param[out] distances [capacity]
   * @param[in] capacity number of pairs the output buffers can hold
   * @return where the answer is
   */
  virtual auto range_search(const range_query_t<T>* /*queries*/,
                            int /*batch_size*/,
                            const float* /*radii*/,
                            int64_t* /*row_offsets*/,
                            algo_base::index_type* /*indices*/,
                            float* /*distances*/,
                            int64_t /*capacity*/) const -> range_search_output
  {
    throw std::runtime_error("this algorithm does not support range search");
  }

  // Some algorithms don't save the building dataset in their indices.
  // So they should be given the access to that dataset during searching.
  // The advantage of this way is that index has smaller size
  // and many indices can share one dataset.
  //
  // search_param::needs_dataset() of such algorithm should be true,
  // and set_search_dataset() should save the passed-in pointer somewhere.
  // The client code should call set_search_dataset() before searching,
  // and should not release dataset before searching is finished.
  virtual void set_search_dataset(const T* /*dataset*/, size_t /*nrow*/) {};

  /**
   * Make a shallow copy of the algo wrapper that shares the resources and ensures thread-safe
   * access to them. */
  virtual auto copy() -> std::unique_ptr<algo<T>> = 0;
};

}  // namespace cuvs::bench

#define REGISTER_ALGO_INSTANCE(DataT)                                                              \
  template auto cuvs::bench::create_algo<DataT>(                                                   \
    const std::string&, const std::string&, int, const nlohmann::json&)                            \
    -> std::unique_ptr<cuvs::bench::algo<DataT>>;                                                  \
  template auto cuvs::bench::create_search_param<DataT>(const std::string&, const nlohmann::json&) \
    -> std::unique_ptr<typename cuvs::bench::algo<DataT>::search_param>;
