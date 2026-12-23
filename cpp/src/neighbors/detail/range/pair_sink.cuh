/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "range_common.cuh"

#include <cuvs/core/export.hpp>
#include <cuvs/neighbors/range_search.hpp>

#include <raft/core/detail/macros.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/device_properties.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/integer_utils.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/error.hpp>

#include <cuda/memory_resource>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>

/**
 * The staging buffer ("pair sink") the range-search scan kernels append to, and its conversion to
 * the caller's CSR output.
 *
 * Scan kernels push every in-range pair (query, dataset index, distance). Per query, the sink
 * counts every pair found (`total`), even when its buffer is full, and the pairs it kept
 * (`staged`). The CSR row offsets come from `total`, so they are always exact; a row is written
 * only if it fits below the capacity and `staged == total`. With a per-query cap (`max_k`), a
 * query's pairs past the first max_k are counted but not staged, and its row holds min(total,
 * max_k) pairs. To keep the best max_k pairs instead (`best`), the pairs are staged and the
 * finalization ranks them; under a cap, a pair past its query's bound on the max_k-th best key
 * (when the search has one) is counted, not staged.
 *
 * The sink holds at most `staging_capacity()` pairs per call: a workspace budget, independent of
 * the absolute output capacity (slots before the caller's first slot n_in cost nothing). Rows
 * that do not fit in it are reported as `overflow`, like rows past the capacity.
 *
 * finalize_range_output and its kernels are compiled once, in pair_sink.cu.
 */
namespace cuvs::neighbors::detail::range {

/**
 * The rank of a distance in the best-first order (`best`): its float order (numerical, -0 before
 * +0, NaNs by their bits), complemented for a similarity, so that the best distance ranks first.
 */
__device__ __forceinline__ auto best_rank(float d, bool sim) -> uint32_t
{
  const uint32_t b = __float_as_uint(d);
  const uint32_t o = (b & 0x80000000u) != 0 ? ~b : b | 0x80000000u;
  return sim ? ~o : o;
}

/**
 * A pair's best-first key (rank, index) packed in 64 bits, to compare with a bound: the rank, and
 * the index when it is in [0, 2^32), else 0 (the smallest index of its rank). See bound_key.
 */
__device__ __forceinline__ auto gate_key(float d, int64_t id, bool sim) -> unsigned long long
{
  const unsigned long long lo =
    id >= 0 && id <= 0xffffffffll ? static_cast<unsigned long long>(id) : 0ull;
  return (static_cast<unsigned long long>(best_rank(d, sim)) << 32) | lo;
}

/**
 * The bound a pair sets (as one of a query's max_k best): its packed key, with the index half
 * the largest (all ones) for an index outside [0, 2^32). Then a pair whose (rank, index) is at most
 * a bounding pair's has gate_key <= bound_key: a pair whose gate_key exceeds the max_k-th smallest
 * bound_key of max_k in-range pairs is not among the max_k best. (Indices outside [0, 2^32) only
 * lose the tie-break within a rank.)
 */
__device__ __forceinline__ auto bound_key(float d, int64_t id, bool sim) -> unsigned long long
{
  const unsigned long long lo =
    id >= 0 && id <= 0xffffffffll ? static_cast<unsigned long long>(id) : 0xffffffffull;
  return (static_cast<unsigned long long>(best_rank(d, sim)) << 32) | lo;
}

/** No bound (every pair passes). */
constexpr unsigned long long kNoBound = ~0ull;

/** Device view of a pair sink, passed to kernels by value. */
struct pair_sink_view {
  uint32_t* queries                = nullptr;  ///< [capacity]
  int64_t* indices                 = nullptr;  ///< [capacity]
  float* distances                 = nullptr;  ///< [capacity], may be null
  uint64_t capacity                = 0;
  unsigned long long* total        = nullptr;  ///< [1] pairs pushed (may exceed capacity)
  unsigned long long* query_counts = nullptr;  ///< [n_queries] pairs found per query
  /**
   * [n_queries] set by index code when a query lost candidates: the per-query capacity of the
   * index's candidate buffers that keeps them all (0: the query lost none).
   */
  unsigned long long* incomplete = nullptr;
  /**
   * [n_queries] set by index code when it stopped deciding a query's candidates because the query
   * already has `max_k` pairs (only when `lower_bound_totals`): its count is then a lower bound.
   */
  unsigned int* stopped = nullptr;
  /** Pairs staged per query at most (0: no cap); the counts keep counting past it. */
  unsigned long long max_k = 0;
  /**
   * With a cap: a query with at least max_k pairs needs no more candidates decided (index code may
   * stop deciding them, see `stopped`); its count is then a lower bound, and a lost candidate
   * (`incomplete`) does not matter for it.
   */
  bool lower_bound_totals = false;
  /**
   * With `best` (pair_sink::best; null otherwise): [n_queries] a bound on the key of each query's
   * max_k-th best pair (bound_key; kNoBound: none). A pair whose gate_key is larger is not among
   * the query's best: it is counted, not staged.
   */
  const unsigned long long* bound = nullptr;
  /** With `best`: [n_queries] the pairs of every query that passed its bound (staged or lost). */
  unsigned long long* passed = nullptr;
  /** With `best`: larger distances are better (the rank of the bound). */
  bool similarity = false;

  /** Whether pair (q, index, dist) passes its query's bound (always without `best`). */
  __device__ __forceinline__ auto passes(uint32_t q, int64_t index, float dist) const -> bool
  {
    return bound == nullptr || gate_key(dist, index, similarity) <= bound[q];
  }

  /**
   * Counts `n` pairs of query `q` and returns how many of them to stage: all of them without a
   * cap, else those within the query's first max_k pairs.
   */
  __device__ __forceinline__ auto stage_count(uint32_t q, unsigned long long n) const
    -> unsigned long long
  {
    const auto old = atomicAdd(query_counts + q, n);
    if (max_k == 0) { return n; }
    return old >= max_k ? 0ull : (max_k - old < n ? max_k - old : n);
  }

  /** Appends one pair (one thread). */
  __device__ __forceinline__ void push(uint32_t q, int64_t index, float dist) const
  {
    if (max_k == 0) {
      atomicAdd(query_counts + q, 1ull);  // no cap: the count needs no reply
    } else if (stage_count(q, 1ull) == 0) {
      return;
    }
    if (!passes(q, index, dist)) { return; }
    if (passed != nullptr) { atomicAdd(passed + q, 1ull); }
    const auto slot = atomicAdd(total, 1ull);
    if (slot < capacity) {
      queries[slot] = q;
      indices[slot] = index;
      if (distances != nullptr) { distances[slot] = dist; }
    }
  }

  /**
   * Appends the pairs of the lanes with `pred` set, all for the same query `q`: two atomics per
   * warp instead of two per pair. Every lane of the warp must call it with the same `q`. Under a
   * cap, the lanes past it (in lane order) are counted but not staged; with a bound (`best`), the
   * lanes whose pairs do not pass it.
   */
  __device__ __forceinline__ void push_warp(uint32_t q, bool pred, int64_t index, float dist) const
  {
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t bits = __ballot_sync(0xffffffffu, pred);
    if (bits == 0) { return; }
    if (bound != nullptr) {
      const bool pass         = pred && passes(q, index, dist);
      const uint32_t keep     = __ballot_sync(0xffffffffu, pass);
      unsigned long long base = 0;
      if (lane == __ffs(bits) - 1) {
        atomicAdd(query_counts + q, static_cast<unsigned long long>(__popc(bits)));  // no cap
        if (keep != 0) {
          atomicAdd(passed + q, static_cast<unsigned long long>(__popc(keep)));
          base = atomicAdd(total, static_cast<unsigned long long>(__popc(keep)));
        }
      }
      base = __shfl_sync(0xffffffffu, base, __ffs(bits) - 1);
      if (pass) {
        const auto slot = base + __popc(keep & ((1u << lane) - 1u));
        if (slot < capacity) {
          queries[slot] = q;
          indices[slot] = index;
          if (distances != nullptr) { distances[slot] = dist; }
        }
      }
      return;
    }
    const uint32_t count       = __popc(bits);
    const uint32_t first       = __ffs(bits) - 1;
    unsigned long long base    = 0;
    unsigned long long staging = count;
    if (lane == first) {
      if (max_k == 0) {  // no cap: the count needs no reply
        atomicAdd(query_counts + q, static_cast<unsigned long long>(count));
      } else {
        staging = stage_count(q, static_cast<unsigned long long>(count));
      }
      if (staging > 0) { base = atomicAdd(total, staging); }
    }
    base               = __shfl_sync(0xffffffffu, base, first);
    staging            = __shfl_sync(0xffffffffu, staging, first);
    const uint32_t pos = __popc(bits & ((1u << lane) - 1u));
    if (pred && pos < staging) {
      const auto slot = base + pos;
      if (slot < capacity) {
        queries[slot] = q;
        indices[slot] = index;
        if (distances != nullptr) { distances[slot] = dist; }
      }
    }
  }

  /**
   * push_warp for a sink with neither a cap (`max_k == 0`) nor a bound (`bound == nullptr`), as the
   * caller knows: every pair is counted and staged, without the code of either.
   */
  __device__ __forceinline__ void push_warp_plain(uint32_t q,
                                                  bool pred,
                                                  int64_t index,
                                                  float dist) const
  {
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t bits = __ballot_sync(0xffffffffu, pred);
    if (bits == 0) { return; }
    const uint32_t count    = __popc(bits);
    const uint32_t first    = __ffs(bits) - 1;
    unsigned long long base = 0;
    if (lane == first) {
      atomicAdd(query_counts + q, static_cast<unsigned long long>(count));
      base = atomicAdd(total, static_cast<unsigned long long>(count));
    }
    base = __shfl_sync(0xffffffffu, base, first);
    if (pred) {
      const auto slot = base + __popc(bits & ((1u << lane) - 1u));
      if (slot < capacity) {
        queries[slot] = q;
        indices[slot] = index;
        if (distances != nullptr) { distances[slot] = dist; }
      }
    }
  }

  /**
   * Marks query `q` as having lost candidates (it must be searched again); `need` is the per-query
   * capacity of the index's candidate buffers that keeps them (the largest one marked is kept).
   */
  __device__ __forceinline__ void mark_incomplete(uint32_t q, unsigned long long need) const
  {
    atomicMax(incomplete + q, need);
  }

  /** Marks query `q` as having candidates left undecided under the cap (see `stopped`). */
  __device__ __forceinline__ void mark_stopped(uint32_t q) const { stopped[q] = 1u; }
};

/**
 * Owning buffers of a pair sink: one allocation from the given resource (usually the workspace).
 */
struct pair_sink {
  int64_t n_queries;
  uint64_t capacity;
  bool with_distances;
  rmm::device_uvector<char> storage;
  device_array<uint32_t> queries;
  device_array<int64_t> indices;
  device_array<float> distances;
  /**
   * [1 + n_queries]: total, per-query counts; followed by `incomplete`, `stopped` and `passed`
   * (reset by one memset).
   */
  device_array<unsigned long long> counters;
  device_array<unsigned long long> incomplete;  ///< [n_queries] (see pair_sink_view)
  device_array<unsigned int> stopped;           ///< [n_queries] (see pair_sink_view)
  device_array<unsigned long long> passed;      ///< [n_queries] (see pair_sink_view)
  device_array<unsigned long long> bound;       ///< [n_queries] (see pair_sink_view, set_bound)
  /** Pairs per row at most (0: no cap; see pair_sink_view::max_k). */
  uint64_t max_k = 0;
  /**
   * See pair_sink_view::lower_bound_totals; with `best`, the counts of `stopped` queries are lower
   * bounds, but a query that lost candidates is still `incomplete` (they may be among its best).
   */
  bool lower_bound_totals = false;
  /**
   * Rows hold the best max_k pairs of their queries (`range_select::best`), sorted from the best,
   * ties by index: every pair is staged (the view has no cap) and the finalization ranks them. A
   * sink for it must be built with distances.
   */
  bool best = false;
  /** With `best`: larger distances are better (a similarity, `InnerProduct`). */
  bool similarity = false;

  pair_sink(raft::resources const& res,
            int64_t n_queries,
            uint64_t capacity,
            bool with_distances,
            cuda::mr::device_resource_ref mr)
    : n_queries(n_queries),
      capacity(capacity),
      with_distances(with_distances),
      storage(layout(nullptr).bytes, raft::resource::get_cuda_stream(res), mr)
  {
    layout(this);
  }

  /**
   * Empties the sink (asynchronously, one memset); with `best` (set it first), no bound either (a
   * second memset, see set_bound).
   */
  void reset(raft::resources const& res)
  {
    const size_t bytes = reinterpret_cast<char*>(passed.data() + passed.size()) -
                         reinterpret_cast<char*>(counters.data());
    auto stream = raft::resource::get_cuda_stream(res).get();
    RAFT_CUDA_TRY(cudaMemsetAsync(counters.data(), 0, bytes, stream));
    if (best) {
      RAFT_CUDA_TRY(cudaMemsetAsync(bound.data(), 0xff, bound.size() * sizeof(uint64_t), stream));
    }
  }

  /**
   * With `best`: the bound of every query (see pair_sink_view::bound) from `in` [n_queries] on the
   * device, e.g. the bounds an earlier search of the queries returned (null: none).
   */
  void set_bound(raft::resources const& res, const unsigned long long* in)
  {
    if (in == nullptr || n_queries == 0) { return; }
    RAFT_CUDA_TRY(cudaMemcpyAsync(bound.data(),
                                  in,
                                  bound.size() * sizeof(uint64_t),
                                  cudaMemcpyDeviceToDevice,
                                  raft::resource::get_cuda_stream(res).get()));
  }

  /** The device view. A sink built without distances ignores the distances pushed to it. */
  [[nodiscard]] auto view() -> pair_sink_view
  {
    pair_sink_view v;
    v.queries            = queries.data();
    v.indices            = indices.data();
    v.distances          = distances.size() > 0 ? distances.data() : nullptr;
    v.capacity           = capacity;
    v.total              = counters.data();
    v.query_counts       = counters.data() + 1;
    v.incomplete         = incomplete.data();
    v.stopped            = stopped.data();
    v.max_k              = best ? 0 : max_k;
    v.lower_bound_totals = lower_bound_totals;
    v.bound              = best ? bound.data() : nullptr;
    v.passed             = best ? passed.data() : nullptr;
    v.similarity         = similarity;
    return v;
  }

 private:
  auto layout(pair_sink* p) const -> buffer_layout
  {
    buffer_layout l;
    const auto c     = static_cast<size_t>(capacity);
    const auto nq    = static_cast<size_t>(n_queries);
    const size_t o_q = l.add<uint32_t>(c), o_i = l.add<int64_t>(c);
    const size_t o_d = l.add<float>(with_distances ? c : 0);
    // the counters, the incomplete and stopped flags and the passed counts are adjacent: reset()
    // clears them with one memset
    const size_t o_c = l.bytes;
    l.bytes += (1 + nq) * sizeof(unsigned long long);
    const size_t o_f = l.bytes;
    l.bytes += nq * sizeof(unsigned long long);
    const size_t o_s = l.add<unsigned int>(nq);
    const size_t o_p = l.add<unsigned long long>(nq);
    const size_t o_b = l.add<unsigned long long>(nq);
    if (p != nullptr) {
      void* b       = p->storage.data();
      p->queries    = buffer_layout::carve<uint32_t>(b, o_q, c);
      p->indices    = buffer_layout::carve<int64_t>(b, o_i, c);
      p->distances  = buffer_layout::carve<float>(b, o_d, with_distances ? c : 0);
      p->counters   = buffer_layout::carve<unsigned long long>(b, o_c, 1 + nq);
      p->incomplete = buffer_layout::carve<unsigned long long>(b, o_f, nq);
      p->stopped    = buffer_layout::carve<unsigned int>(b, o_s, nq);
      p->passed     = buffer_layout::carve<unsigned long long>(b, o_p, nq);
      p->bound      = buffer_layout::carve<unsigned long long>(b, o_b, nq);
    }
    return l;
  }
};

/**
 * Sink capacities from which the finalization sorts the rows with the radix sort, when the free
 * workspace also holds its second buffer (see finalize_range_output); smaller sinks take the
 * per-row buckets, whose fewer kernels cost less than the sort's passes save on few pairs.
 */
constexpr int64_t kRadixMinPairs = int64_t{1} << 17;

/**
 * The fewest queries of a call (with a nonzero `radix_min_pairs`, as the call sites pass) whose
 * rows the finalization sorts with the radix sort; on fewer rows the sort's extra kernels can cost
 * more than they save. A call can hold fewer queries than the search's batch (the owning form's
 * later chunks and re-runs).
 */
constexpr int64_t kRadixMinQueries = 64;

/**
 * Workspace bytes per sink slot during a call: the sink (16 B) and the finalization's per-bucket
 * state (about 0.3 B: one bucket per ~64-128 pairs), with a margin. The radix sort's second buffer
 * is not counted: the finalization takes it only from the workspace left (see
 * finalize_range_output).
 */
constexpr uint64_t kStagingBytesPerPair = 20;

/**
 * Pairs a range search stages in one call: at most `capacity` (the absolute output capacity, an
 * upper bound of what the call can write), and at most what fits in half of the free workspace.
 * The first free slot (`n_neighbors`) is on the device, so the host cannot subtract it: a
 * count-only call or an append near the end of a large output still reserves this much.
 */
inline auto staging_capacity(raft::resources const& res, int64_t capacity) -> uint64_t
{
  const uint64_t budget = raft::resource::get_workspace_free_bytes(res) / 2 / kStagingBytesPerPair;
  return std::min<uint64_t>(static_cast<uint64_t>(std::max<int64_t>(capacity, 0)), budget);
}

/**
 * Workspace bytes per sink slot of a call with `best`: those of kStagingBytesPerPair, and the
 * finalization's copy of the pairs, which it ranks (12 B).
 */
constexpr uint64_t kBestStagingBytesPerPair = kStagingBytesPerPair + 12;

/**
 * Pairs a range search with `best` stages in one call: every pair it finds, whatever its capacity
 * (only a call without any slot, `capacity <= 0`, stages none), at most what fits in half of the
 * free workspace at kBestStagingBytesPerPair per pair. A caller that bounds what a call can find
 * takes the smaller of that bound and this budget: the bit-plane index's best path stages at most
 * its queries' check buffers (best_staging_slots); IVF-Flat's stages this budget.
 */
inline auto best_staging_capacity(raft::resources const& res, int64_t capacity) -> uint64_t
{
  if (capacity <= 0) { return 0; }
  return raft::resource::get_workspace_free_bytes(res) / 2 / kBestStagingBytesPerPair;
}

/**
 * Workspace bytes per output slot of a call of the owning form (range_search_owning): its dataset
 * index and distance.
 */
constexpr uint64_t kOwningSlotBytes = sizeof(int64_t) + sizeof(float);
/**
 * Workspace bytes per query of a call of the owning form: its row offset, status, candidate need
 * and count; with `best` under a cap, kOwningBoundBytes more (its bound).
 */
constexpr uint64_t kOwningQueryBytes =
  sizeof(int64_t) + sizeof(cuvs::neighbors::range_status) + 2 * sizeof(int64_t);
constexpr uint64_t kOwningBoundBytes = sizeof(unsigned long long);

/**
 * Workspace bytes of a call of the owning form besides its slots and per-query buffers: the row
 * offset past the last and the count, and up to 256 bytes of alignment for each of its buffers and
 * of the search's gathered inputs (at most 12).
 */
constexpr uint64_t kOwningCallBytes = 2 * sizeof(int64_t) + 12 * 256;

/**
 * Workspace bytes per pair of a call of the owning form: its output slots come from the workspace
 * too, and a call of `c` slots stages at most half of the free workspace left after them (see
 * staging_capacity and best_staging_capacity), which holds `c` pairs when the free workspace left
 * after the call's other buffers is at least 2 kStagingBytesPerPair + kOwningSlotBytes = 52 bytes
 * per pair (with `best`, 2 kBestStagingBytesPerPair + kOwningSlotBytes = 76).
 */
constexpr uint64_t owning_bytes_per_pair(bool best)
{
  return 2 * (best ? kBestStagingBytesPerPair : kStagingBytesPerPair) + kOwningSlotBytes;
}

/**
 * Pairs one call of the owning form over `n_queries` queries can stage, when every query takes
 * `query_bytes` of workspace before the search sizes its staging (its kOwningQueryBytes, and in a
 * call over a subset the subset's index and the search's gathered inputs): the free workspace,
 * less kOwningCallBytes and the queries' bytes, over owning_bytes_per_pair (0 if none is left).
 */
inline auto owning_staging_capacity(raft::resources const& res,
                                    bool best,
                                    uint64_t n_queries,
                                    uint64_t query_bytes) -> uint64_t
{
  const uint64_t ws_free = raft::resource::get_workspace_free_bytes(res);
  const uint64_t fixed   = kOwningCallBytes + n_queries * query_bytes;
  if (ws_free <= fixed) { return 0; }
  return std::min<uint64_t>((ws_free - fixed) / owning_bytes_per_pair(best), uint64_t{1} << 62);
}

/** staging_capacity, and at most `max_k` pairs per query when `max_k > 0` (see max_k). */
inline auto staging_capacity(raft::resources const& res,
                             int64_t capacity,
                             int64_t n_queries,
                             int64_t max_k) -> uint64_t
{
  const uint64_t c = staging_capacity(res, capacity);
  if (max_k <= 0 || n_queries <= 0) { return c; }
  const auto nq = static_cast<uint64_t>(n_queries), k = static_cast<uint64_t>(max_k);
  return k > c / nq ? c : std::min<uint64_t>(c, nq * k);
}

/**
 * A pair sink of `capacity` slots, or of the largest halving of it that `mr` can allocate, down to
 * `min_capacity` slots (below it the allocation error is rethrown); with `best`, together with the
 * finalization's ranking scratch (kBestStagingBytesPerPair per slot in all, which a best-k call
 * would otherwise fail to allocate after its search). The staging budgets above come from the
 * workspace's free bytes, which can exceed what the device holds (a large index, another process,
 * a workspace limit above the memory behind it). A smaller sink stays correct: the queries whose
 * pairs it cannot hold are `overflow`, and the owning form searches them again (with `best` under
 * a cap, with the bound of their kept pairs).
 */
inline auto make_pair_sink(raft::resources const& res,
                           int64_t n_queries,
                           uint64_t capacity,
                           bool with_distances,
                           bool best,
                           cuda::mr::device_resource_ref mr,
                           uint64_t min_capacity) -> pair_sink
{
  constexpr uint64_t kSinkBytesPerPair = sizeof(uint32_t) + sizeof(int64_t) + sizeof(float);
  const uint64_t scratch_per_pair      = best ? kBestStagingBytesPerPair - kSinkBytesPerPair : 0;
  while (true) {
    try {
      pair_sink sink(res, n_queries, capacity, with_distances, mr);
      if (scratch_per_pair > 0) {  // released here, allocated by the finalization
        rmm::device_buffer scratch(
          scratch_per_pair * capacity, raft::resource::get_cuda_stream(res), mr);
      }
      return sink;
    } catch (const rmm::out_of_memory&) {
      if (capacity / 2 < min_capacity) { throw; }
      capacity /= 2;
    }
  }
}

/**
 * Converts the content of a pair sink to the caller's CSR output (no host synchronization).
 *
 * - `n_neighbors` is read as the first slot (n_in) and increased by the number of pairs found;
 *   `row_offsets` are absolute: `row_offsets[0] == n_in`, `row_offsets[q + 1] - row_offsets[q]` =
 *   pairs found for query q.
 * - A query's pairs are written, sorted by increasing index (equal indices, from an index extended
 *   with duplicate indices, by distance), only if its whole row ends within the capacity
 *   (`indices.extent(0)`, absolute, 64-bit) and the sink kept all of them. Slots at or past the
 *   capacity are never written; slots of a row within the capacity that could not be written hold
 *   index -1.
 * - A query flagged by index code (lost candidates) is never written, like a row that does not
 *   fit: a written row is always complete.
 * - `status` (optional): `incomplete` if index code flagged the query (its count is a lower
 *   bound), else `overflow` if its row was not written (its count is exact), else `truncated` if
 *   its row holds max_k of more pairs (or, with `lower_bound_totals`, of at least max_k), else
 *   `complete`.
 * - With a cap (`sink.max_k > 0`), a row holds min(count, max_k) pairs: `row_offsets` and
 *   `n_neighbors` count those. With `sink.lower_bound_totals`, a query with at least max_k pairs
 *   is never `incomplete` (its lost candidates do not matter), and its count is a lower bound.
 * - With `sink.best`, a row holds the min(count, max_k) best pairs of the query (every pair
 *   without a cap), sorted from the best: by increasing distance (decreasing with
 *   `sink.similarity`), ties by increasing index (copies of one pair in either order). It is
 *   written only if the sink kept all of the query's pairs that passed its bound. A query whose
 *   pairs that passed are fewer than its row (index code counted pairs it dropped before they
 *   could pass, and one of them was among the best: a failed code bound of the bit-plane pruning)
 *   is not written either: it is `incomplete` with no candidate need (`incomplete` stays 0), and
 *   no row reads more pairs than it ranked.
 * - `total_neighbors` (optional, [n_queries]): every query's count (exact, or a lower bound for
 *   `incomplete` queries and, with `lower_bound_totals`, for queries with at least max_k pairs).
 * - `best_bounds` (optional, with `sink.best` and a cap, [n_queries], in and out): a query whose
 *   sink kept at least max_k of its pairs, written or not, lowers its bound to the bound_key of
 *   the max_k-th best kept pair, so that a search again with it (pair_sink::set_bound) stages only
 *   the pairs that can be among its best.
 *
 * @param[in] res raft resources
 * @param[in] sink the pairs of the search (its `n_queries` defines the output rows)
 * @param[out] row_offsets [n_queries + 1]
 * @param[out] indices [capacity]
 * @param[out] distances optional, [capacity]
 * @param[inout] n_neighbors first slot on entry, first free slot on exit
 * @param[out] status optional, [n_queries]
 * @param[out] total_neighbors optional (null: none), [n_queries]
 * @param[inout] best_bounds optional (null: none), [n_queries]
 * @param[in] one_query_path false: a call of one query takes the general kernels too, whatever its
 *            pairs (for tests; the output is the same, bit for bit)
 * @param[in] id_bits the dataset indices the caller expects: in [0, 2^id_bits) (1 to 32; e.g.
 *            radix_id_bits of the index's size). Only a speed hint: see below.
 * @param[in] radix_min_pairs the sink capacity from which the rows are sorted with the radix sort;
 *            a nonzero value also needs a call of at least kRadixMinQueries queries (for tests: 0
 *            always, whatever the batch, a larger value than the capacity never; the output is the
 *            same, bit for bit)
 * @param[out] path optional (null: none), [2] on the device (for tests): first 0 if the call
 *            took the per-row buckets (or the one-query CTA), 1 the radix sort, 2 the buckets after
 *            the radix path found an index outside [0, 2^id_bits); then, with the radix sort, the
 *            mask of its passes that ran (bit p: the pass of the key's digit p, 8 bits each)
 *
 * A call of one query whose sink holds at most a CTA tile of pairs is finalized by one CTA (the
 * same rules, sorts, order and writers as the general kernels, which return at once, or are not
 * launched when the sink cannot hold more pairs).
 *
 * Without `best`, a call of more than one query (with a nonzero `radix_min_pairs`, at least
 * kRadixMinQueries) whose key `query << id_bits | dataset index` fits 32 bits, with a sink of at
 * least `radix_min_pairs` (and fewer than 2^32) slots, is finalized by a stable LSD radix sort of
 * the kept pairs on the device instead of the per-row buckets: by that key, then the copies of one
 * index in a row by distance. The host decides from the arguments only (a call of one query, a
 * smaller batch, or a wider key is faster with the buckets); the passes read the kept count on the
 * device, and a pass whose digit is the same in every key is skipped. The sort's second buffer
 * takes 8 more bytes per sink slot, from the free workspace left after the staging (which it does
 * not change); without it, or when a kept index is outside [0, 2^id_bits) (decided on the device
 * before the sort moves any pair), the call takes the per-row buckets. Both give the same output,
 * bit for bit.
 *
 * Exported from libcuvs only for its unit tests (NEIGHBORS_ANN_IVF_FLAT_RANGE_TEST); not public
 * API.
 */
CUVS_EXPORT void finalize_range_output(
  raft::resources const& res,
  pair_sink& sink,
  raft::device_vector_view<int64_t, int64_t> row_offsets,
  raft::device_vector_view<int64_t, int64_t> indices,
  std::optional<raft::device_vector_view<float, int64_t>> distances,
  raft::device_scalar_view<int64_t> n_neighbors,
  std::optional<raft::device_vector_view<cuvs::neighbors::range_status, int64_t>> status,
  int64_t* total_neighbors        = nullptr,
  unsigned long long* best_bounds = nullptr,
  bool one_query_path             = true,
  int id_bits                     = 32,
  int64_t radix_min_pairs         = kRadixMinPairs,
  unsigned int* path              = nullptr);

/**
 * The id_bits hint of finalize_range_output for an index of `n_rows` rows whose dataset indices
 * are their positions in the build (0 to n_rows - 1): the bits of n_rows - 1 (at least 1, at most
 * 32).
 */
inline auto radix_id_bits(int64_t n_rows) -> int
{
  int bits = 1;
  while (bits < 32 && (int64_t{1} << bits) < n_rows) {
    bits++;
  }
  return bits;
}

}  // namespace cuvs::neighbors::detail::range
