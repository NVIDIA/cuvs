/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cub/block/block_radix_sort.cuh>
#include <cuda/stream>
#include <cuvs/neighbors/common.hpp>
#include <math_constants.h>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <unordered_map>

namespace cuvs::neighbors::detail {

// Float radix ordering followed by the original candidate position makes merge ties deterministic.
__device__ inline uint64_t refine_key(float score, uint32_t position)
{
  const auto bits = __float_as_uint(score == 0.0f ? 0.0f : score);
  return (uint64_t{bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u)} << 32) | position;
}

template <typename IdxT>
__device__ void write_refine_key(
  uint64_t key, const IdxT* candidates, bool inner_product, IdxT& id, float& distance)
{
  const auto ordered = static_cast<uint32_t>(key >> 32);
  const bool valid   = key != std::numeric_limits<uint64_t>::max();
  id                 = valid ? candidates[static_cast<uint32_t>(key)] : raft::upper_bound<IdxT>();
  const float score =
    valid ? __uint_as_float(ordered ^ ((ordered >> 31) ? 0x80000000u : 0xffffffffu)) : CUDART_INF_F;
  distance = inner_product ? -score : score;
}

inline __host__ __device__ int64_t refine_div_up(int64_t n, int64_t d)
{
  return n / d + (n % d != 0);
}

// A level contains full runs plus one possible partial run. Truncating each run to
// k is exact because every discarded candidate already has k predecessors in that run.
inline __host__ __device__ int64_t refine_run_entries(int64_t count, int64_t width, int64_t k)
{
  const auto tail = count % width;
  return count / width * (k < width ? k : width) + (k < tail ? k : tail);
}

constexpr int refine_merge_threads = 256;
constexpr int refine_merge_items   = 8;

/**
 * @brief Rescore a query's candidates directly from the dataset and write the best k.
 *
 * One block handles one tile of a query. Groups of four lanes read consecutive features and reduce
 * their partial scores with warp shuffles. The block sorts the scores in shared memory and
 * carries candidate positions alongside them to recover the original dataset IDs.
 *
 * @tparam BlockSize Number of threads per block
 * @tparam ItemsPerThread Number of items each thread contributes to the block sort
 * @tparam IdxT Dataset index type
 * @param[in] dataset Row-major dataset, shape [n_rows, dim]
 * @param[in] queries Row-major query matrix, shape [n_queries, dim]
 * @param[in] candidate_ids Dataset IDs for each query, shape [n_queries, candidate_count]
 * @param[in] dim Number of features per vector
 * @param[in] candidate_count Number of candidate slots per query
 * @param[in] k Number of results per query
 * @param[in] inner_product Select inner product when true, squared L2 otherwise
 * @param[out] output_ids Ranked dataset IDs, shape [n_queries, k]
 * @param[out] output_scores Scores in metric order, shape [n_queries, k]
 * @param[out] runs Packed keys for a tiled sort, or null for a single-tile sort
 * @param[in] entries Number of packed keys per query
 * @param[in] tasks Total number of tiles across queries
 */
template <int BlockSize, int ItemsPerThread, typename IdxT>
__global__ void direct_refine_kernel(const float* dataset,
                                     const float* queries,
                                     const IdxT* candidate_ids,
                                     int dim,
                                     uint32_t candidate_count,
                                     uint32_t k,
                                     bool inner_product,
                                     IdxT* output_ids,
                                     float* output_scores,
                                     uint64_t* runs,
                                     int64_t entries,
                                     int64_t tasks)
{
  constexpr int lanes_per_candidate = 4;
  constexpr auto invalid_output     = raft::upper_bound<IdxT>();
  // This radix key sorts after every real candidate, including positive infinity
  const float padding_key = __uint_as_float(0x7fffffffu);
  using Sort              = cub::BlockRadixSort<float, BlockSize, ItemsPerThread, int>;

  // The sort starts after all scores are loaded into registers, so both phases can share storage.
  __shared__ union {
    typename Sort::TempStorage sort;
    float scores[BlockSize * ItemsPerThread];
  } scratch;

  constexpr int capacity = BlockSize * ItemsPerThread;
  const auto tiles       = refine_div_up(candidate_count, capacity);
  for (int64_t task = blockIdx.x; task < tasks; task += gridDim.x) {
    const auto query_id    = tiles == 1 ? task : task / tiles;
    const auto tile        = tiles == 1 ? 0 : task % tiles;
    const auto first       = tile * capacity;
    const int tile_count   = min(int64_t{capacity}, candidate_count - first);
    const float* query     = queries + query_id * dim;
    const IdxT* candidates = candidate_ids + query_id * candidate_count + first;
    const int lane         = threadIdx.x % lanes_per_candidate;
    const unsigned mask    = 0xfu << (threadIdx.x % 32 - lane);

    for (int c = threadIdx.x / lanes_per_candidate; c < tile_count;
         c += BlockSize / lanes_per_candidate) {
      const auto id = candidates[c];
      // ANN search can leave sentinel IDs when it finds fewer candidates than requested
      if (id == ivf::kInvalidRecord<IdxT> || id == invalid_output) {
        if (lane == 0) { scratch.scores[c] = padding_key; }
        continue;
      }

      const float* row = dataset + static_cast<int64_t>(id) * dim;
      float sum        = 0;

      for (int d = lane; d < dim; d += lanes_per_candidate) {
        const float x = query[d], y = row[d], diff = x - y;
        sum += inner_product ? x * y : diff * diff;
      }

      for (int step = lanes_per_candidate / 2; step > 0; step /= 2) {
        sum += __shfl_down_sync(mask, sum, step, lanes_per_candidate);
      }
      // Negate inner products so both metrics use an ascending sort.
      if (lane == 0) {
        if (inner_product && !isfinite(sum)) {
          // A lane can overflow before terms in other lanes cancel it. Recompute in feature order.
          double wide_sum = 0.0;
          for (int d = 0; d < dim; ++d) {
            wide_sum += static_cast<double>(query[d]) * static_cast<double>(row[d]);
          }
          sum = static_cast<float>(wide_sum);
        }
        scratch.scores[c] =
          isnan(sum) ? CUDART_INF_F : (sum == 0.0f ? 0.0f : (inner_product ? -sum : sum));
      }
    }
    __syncthreads();

    // CUB expects consecutive items per thread. Pad unused slots to the tile capacity.
    int positions[ItemsPerThread];
    float keys[ItemsPerThread];
    for (int i = 0; i < ItemsPerThread; ++i) {
      const int position = threadIdx.x * ItemsPerThread + i;
      positions[i]       = position;
      keys[i]            = position < tile_count ? scratch.scores[position] : padding_key;
    }
    __syncthreads();
    Sort(scratch.sort).Sort(keys, positions);

    for (int i = 0; i < ItemsPerThread; ++i) {
      const int rank = threadIdx.x * ItemsPerThread + i;
      if (rank < tile_count && static_cast<uint32_t>(rank) < k) {
        const auto key = __float_as_uint(keys[i]) == __float_as_uint(padding_key)
                           ? std::numeric_limits<uint64_t>::max()
                           : refine_key(keys[i], first + positions[i]);
        if (runs != nullptr) {
          runs[query_id * entries + tile * min(k, uint32_t{capacity}) + rank] = key;
        } else {
          const auto offset = query_id * k + rank;
          write_refine_key(
            key, candidates, inner_product, output_ids[offset], output_scores[offset]);
        }
      }
    }
    if (task + gridDim.x < tasks) { __syncthreads(); }
  }
}

/**
 * @brief Merge adjacent sorted runs, keeping at most k entries per pair.
 *
 * Each thread finds the inputs for a short consecutive output range by binary search.
 * The final pass unpacks keys directly into the caller's output buffers.
 */
template <typename IdxT>
__global__ void merge_refine_runs(const uint64_t* input,
                                  uint64_t* output,
                                  int64_t count,
                                  int64_t width,
                                  int64_t k,
                                  int64_t blocks_per_pair,
                                  int64_t pairs,
                                  int64_t tasks,
                                  const IdxT* candidates,
                                  bool inner_product,
                                  IdxT* ids,
                                  float* distances)
{
  const auto input_entries  = refine_run_entries(count, width, k);
  const auto output_entries = refine_run_entries(count, 2 * width, k);

  for (int64_t task = blockIdx.x; task < tasks; task += gridDim.x) {

    const auto query     = task / (pairs * blocks_per_pair);
    const auto pair      = task / blocks_per_pair % pairs;
    const auto first     = (task % blocks_per_pair * blockDim.x + threadIdx.x) * refine_merge_items;
    const auto remaining = count - pair * 2 * width;
    const auto a_size    = min(k, min(width, remaining));
    const auto b_size    = min(k, max(int64_t{0}, min(width, remaining - width)));
    const auto last      = min(first + refine_merge_items, min(k, a_size + b_size));

    if (first >= last) { continue; }

    const auto* a = input + query * input_entries + 2 * pair * min(k, width);
    const auto* b = a + a_size;
    // Partition the merge at output rank first, with ties taken from the left run.
    auto lo = max(int64_t{0}, first - b_size);
    auto hi = min(first, a_size);

    while (lo < hi) {
      const auto mid = lo + (hi - lo) / 2;
      if (b[first - mid - 1] >= a[mid]) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }

    auto ai = lo;
    auto bi = first - lo;

    for (auto rank = first; rank < last; ++rank) {

      const auto key = bi == b_size || (ai < a_size && a[ai] <= b[bi]) ? a[ai++] : b[bi++];
      if (output != nullptr) {
        output[query * output_entries + pair * min(k, 2 * width) + rank] = key;
      } else {
        const auto offset = query * k + rank;
        write_refine_key(
          key, candidates + query * count, inner_product, ids[offset], distances[offset]);
      }
    }
  }
}

template <typename IdxT>
struct refine_config {
  using kernel_type = decltype(&direct_refine_kernel<64, 1, IdxT>);
  kernel_type kernel;
  int threads;
  int tile;
};

template <typename IdxT>
auto refine_configs()
{
  using Config = refine_config<IdxT>;
  return std::array{Config{direct_refine_kernel<64, 1, IdxT>, 64, 64},
                    Config{direct_refine_kernel<128, 1, IdxT>, 128, 128},
                    Config{direct_refine_kernel<256, 1, IdxT>, 256, 256},
                    Config{direct_refine_kernel<256, 2, IdxT>, 256, 512},
                    Config{direct_refine_kernel<256, 4, IdxT>, 256, 1024},
                    Config{direct_refine_kernel<256, 8, IdxT>, 256, 2048},
                    Config{direct_refine_kernel<256, 16, IdxT>, 256, 4096},
                    Config{direct_refine_kernel<256, 32, IdxT>, 256, 8192}};
}

template <typename IdxT>
struct refine_device_model {
  std::array<int, std::tuple_size_v<decltype(refine_configs<IdxT>())>> blocks;
  int merge_blocks;
  int sms;
  int grid_limit;
  double core_hz;
  double memory_bytes_per_second;
};

template <typename IdxT>
auto get_refine_device_model()
{
  // Occupancy depends on the compiled kernel and the current device. Query once per device.
  static std::mutex mutex;
  static std::unordered_map<int, refine_device_model<IdxT>> models;
  int device;

  RAFT_CUDA_TRY(cudaGetDevice(&device));
  std::lock_guard<std::mutex> lock(mutex);
  const auto existing = models.find(device);
  if (existing != models.end()) { return existing->second; }

  cudaDeviceProp props;
  RAFT_CUDA_TRY(cudaGetDeviceProperties(&props, device));
  int clock_khz;
  int memory_clock_khz;
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, device));
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&memory_clock_khz, cudaDevAttrMemoryClockRate, device));
  refine_device_model<IdxT> model{};

  const auto configs = refine_configs<IdxT>();

  for (size_t i = 0; i < configs.size(); ++i) {
    RAFT_CUDA_TRY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &model.blocks[i], configs[i].kernel, configs[i].threads, 0));
  }
  RAFT_CUDA_TRY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    &model.merge_blocks, merge_refine_runs<IdxT>, refine_merge_threads, 0));
  model.sms        = props.multiProcessorCount;
  model.grid_limit = props.maxGridSize[0];
  model.core_hz    = std::max(1, clock_khz) * 1000.0;
  model.memory_bytes_per_second =
    std::max(1.0, memory_clock_khz * 2000.0 * props.memoryBusWidth / 8);
  models.emplace(device, model);
  return model;
}

/**
 * @brief Rank valid tile configurations using GPU occupancy and estimated work.
 *
 * The coefficients express estimated SM cycles and kernel launch latency. Clocks and
 * memory bandwidth come from the current device. Every tile supports arbitrary matrix widths
 * by scheduling more runs, so the model only affects performance.
 */
template <typename IdxT>
auto choose_refine_config(
  const refine_device_model<IdxT>& model, int64_t queries, int dim, int64_t count, int64_t k)
{
  // Relative weights fitted by measuring all configurations over a mix of query counts,
  // dimensions and k on an RTX 5070 Ti. Device properties scale the features at runtime.
  constexpr double score_step_cycles  = 0.34;
  constexpr double radix_item_cycles  = 545;
  constexpr double radix_setup_cycles = 556;
  constexpr double input_traffic_cost = 5.3;
  constexpr double merge_traffic_cost = 0.25;
  constexpr double merge_item_cycles  = 87;
  constexpr double launch_seconds     = 1.9e-6;
  constexpr int saturation_threads    = 256;
  const auto configs                  = refine_configs<IdxT>();
  auto best                           = configs.front();
  auto best_cost                      = std::numeric_limits<double>::infinity();

  const auto bandwidth = [&](int64_t blocks, int threads) {
    return model.memory_bytes_per_second *
           std::min(1.0, double(blocks) * threads / (model.sms * saturation_threads));
  };

  for (size_t i = 0; i < configs.size(); ++i) {

    const auto& config = configs[i];
    if (model.blocks[i] == 0) { continue; }
    const auto tasks = queries * refine_div_up(count, config.tile);
    const auto waves = refine_div_up(tasks, int64_t{model.sms} * model.blocks[i]);
    const auto score_steps =
      refine_div_up(std::min<int64_t>(config.tile, count), config.threads / 4) *
      refine_div_up(dim, 4);
    const auto tile_cycles = score_step_cycles * score_steps + radix_setup_cycles +
                             radix_item_cycles * config.tile / config.threads;
    const auto input_bytes = double(queries) * count * (double(dim) * sizeof(float) + sizeof(IdxT));
    double cost            = tile_cycles * waves / model.core_hz +
                  input_traffic_cost * input_bytes / bandwidth(tasks, config.threads);
    if (count > config.tile) { cost += launch_seconds; }  // Temporary buffers and dispatch.
    for (int64_t width = config.tile; width < count; width *= 2) {

      const auto read  = refine_run_entries(count, width, k);
      const auto write = refine_run_entries(count, 2 * width, k);
      const auto pairs = refine_div_up(count, 2 * width);
      const auto blocks_per_pair =
        refine_div_up(std::min(k, 2 * width), refine_merge_threads * refine_merge_items);
      const auto blocks          = queries * pairs * blocks_per_pair;
      const auto waves           = refine_div_up(blocks, int64_t{model.sms} * model.merge_blocks);
      const auto partition_steps = std::log2(static_cast<double>(std::min(k, width)));
      const auto merge_cycles =
        merge_item_cycles * (std::min<int64_t>(refine_merge_items, k) + partition_steps);
      cost += launch_seconds + merge_cycles * waves / model.core_hz +
              merge_traffic_cost * double(queries) * (read + write) * sizeof(uint64_t) /
                bandwidth(blocks, refine_merge_threads);
    }

    if (cost < best_cost) {
      best_cost = cost;
      best      = config;
    }
  }
  return best;
}

/** @brief Launch the tiled refine and its truncated merge passes on the caller's stream. */
template <typename IdxT>
void direct_refine(const refine_config<IdxT>& config,
                   int grid_limit,
                   const float* dataset,
                   const float* queries,
                   const IdxT* candidates,
                   uint32_t query_count,
                   int dim,
                   uint32_t candidate_count,
                   uint32_t k,
                   bool inner_product,
                   IdxT* indices,
                   float* distances,
                   cuda::stream_ref stream,
                   rmm::device_async_resource_ref workspace)
{
  const auto tiles   = refine_div_up(candidate_count, config.tile);
  const auto tasks   = query_count * tiles;
  const auto entries = refine_run_entries(candidate_count, config.tile, k);
  const auto grid    = [&](int64_t blocks) { return std::min<int64_t>(blocks, grid_limit); };

  if (tiles == 1) {
    config.kernel<<<grid(tasks), config.threads, 0, stream.get()>>>(dataset,
                                                                    queries,
                                                                    candidates,
                                                                    dim,
                                                                    candidate_count,
                                                                    k,
                                                                    inner_product,
                                                                    indices,
                                                                    distances,
                                                                    nullptr,
                                                                    0,
                                                                    tasks);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    return;
  }

  // Each level has at most Q * N eight-byte entries, and the final pass writes directly
  // to the output. The two buffers together use at most 16 bytes per candidate.
  // IVF-Flat staging needs a 4-byte label, an 8-byte ID and at least one float per
  // candidate while building its temporary lists.
  rmm::device_uvector<uint64_t> runs(query_count * entries, stream, workspace);
  const auto next_entries = refine_run_entries(candidate_count, 2 * config.tile, k);
  rmm::device_uvector<uint64_t> merged(
    tiles > 2 ? query_count * next_entries : 0, stream, workspace);
  config.kernel<<<grid(tasks), config.threads, 0, stream.get()>>>(dataset,
                                                                  queries,
                                                                  candidates,
                                                                  dim,
                                                                  candidate_count,
                                                                  k,
                                                                  inner_product,
                                                                  indices,
                                                                  distances,
                                                                  runs.data(),
                                                                  entries,
                                                                  tasks);
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  auto* input  = runs.data();
  auto* output = merged.data();

  for (int64_t width = config.tile; width < candidate_count; width *= 2) {
    const auto pairs = refine_div_up(candidate_count, 2 * width);
    const auto blocks_per_pair =
      refine_div_up(std::min<int64_t>(k, 2 * width), refine_merge_threads * refine_merge_items);
    const auto merge_tasks = query_count * pairs * blocks_per_pair;
    merge_refine_runs<<<grid(merge_tasks), refine_merge_threads, 0, stream.get()>>>(
      input,
      pairs == 1 ? nullptr : output,
      candidate_count,
      width,
      k,
      blocks_per_pair,
      pairs,
      merge_tasks,
      candidates,
      inner_product,
      indices,
      distances);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    std::swap(input, output);
  }
}

}  // namespace cuvs::neighbors::detail
