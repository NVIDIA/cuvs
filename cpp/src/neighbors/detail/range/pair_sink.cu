/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "pair_sink.cuh"

#include "../../../core/nvtx.hpp"

#include <raft/core/detail/macros.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/device_properties.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/integer_utils.hpp>

#include <cub/block/block_merge_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/warp/warp_merge_sort.cuh>

#include <algorithm>
#include <limits>
#include <type_traits>

/*
 * Finalization of a pair sink into the caller's CSR output, in four kernels and no host
 * synchronization (whatever the number of queries):
 *
 *   1. finalize_rows: one pass over the kept pairs (per row: the pairs kept, and the range of
 *      the row's dataset indices); then the last CTA to finish scans the rows (row offsets,
 *      n_neighbors, which rows are written, statuses) and splits every written row into buckets
 *      of about kBucketTarget pairs by the top bits of its indices, relative to the row's own
 *      index range;
 *   2. finalize_buckets: one pass over the pairs counting the pairs of every (row, bucket); then
 *      the last CTA turns the counts into the first output slot of every bucket;
 *   3. finalize_scatter: one pass over the pairs moving every pair of a written row to its bucket,
 *      in the caller's output (the bucket's slots are within the row's slots);
 *   4. finalize_sort: every bucket is sorted in place, by one warp (at most kWarpTile pairs, in
 *      tiles of 64, 128 or 256) or one CTA (at most kBlockTile pairs, else a merge sort of
 *      kBlockTile runs through the sink's buffers); then the rows within the capacity that could
 *      not be written are filled with index -1.
 *
 * Rows come out sorted by dataset index, and copies of one index (an index extended with duplicate
 * indices) by distance, in a total order on the distance bits (numerical order, -0 before +0, NaNs
 * by their bits), so the output does not depend on the order of the pushes. Buckets bound the
 * sorting work per CTA, unlike a segmented sort of whole rows, whose largest rows (a few queries
 * with far more pairs than the others) leave all but a few CTAs idle.
 *
 * Best-first rows (`pair_sink::best`) take the same kernels with another key: a pair's rank (its
 * distance bits in the order above, complemented for a similarity) before its index, as one
 * 96-bit key split over the two fields the index sort orders by (see best_key). A row is split
 * into buckets by its keys over all of the query's pairs, which go to a copy of the pairs at the
 * row's staging offset instead of the output: buckets after the ones that hold the row's first
 * min(count, max_k) pairs are dropped (neither copied nor sorted); the sorted buckets then give
 * the row's first pairs in order, and 5. finalize_best_rows copies them to the output.
 *
 * A call of one query whose sink holds at most kOneQueryPairs pairs (the common case: a single
 * query's row, a few to a few thousand pairs) is finalized by one CTA instead (finalize_one_query:
 * the same per-row rules, the same sorts of a bucket of that size, the same order and the same
 * best-row writer, so the same output bit for bit). The kernels above are still launched (the host
 * does not know the count) and return at once when it did, on the same read-only predicate; they
 * are not launched when the sink cannot hold more pairs (a staging or, without `best`, a cap of at
 * most kOneQueryPairs).
 */
namespace cuvs::neighbors::detail::range {

namespace {

constexpr int kRowThreads           = 1024;  // CTA of the two kernels whose last CTA scans
constexpr int kSortThreads          = 256;
constexpr int kSortItems            = 8;
constexpr int kWarpTile             = 32 * kSortItems;            // one warp sorts up to this
constexpr int kBlockTile            = kSortThreads * kSortItems;  // one CTA sorts up to this
constexpr int64_t kBucketTarget     = 128;                        // pairs per bucket (about)
constexpr int kMaxBucketsPerRowLog2 = 12;

/** A total order on float bits (numerical order, -0 before +0, NaNs by their bits). */
__device__ __forceinline__ uint32_t float_order(float f)
{
  const uint32_t b = __float_as_uint(f);
  return (b & 0x80000000u) != 0 ? ~b : b | 0x80000000u;
}

/** The float with the given float_order. */
__device__ __forceinline__ float float_of_order(uint32_t o)
{
  return __uint_as_float((o & 0x80000000u) != 0 ? o & 0x7fffffffu : ~o);
}

/**
 * A pair of the output as integers: dataset index and the float_order of its distance (so the
 * sort never moves a float value: no NaN or signed-zero handling can change the bits).
 */
struct sort_item {
  int64_t id;
  uint32_t order;
};

/** Order of the output: by index, then by distance bits (pairs equal in both are identical). */
struct item_less {
  __device__ __forceinline__ bool operator()(const sort_item& a, const sort_item& b) const
  {
    return a.id < b.id || (a.id == b.id && a.order < b.order);
  }
  __device__ __forceinline__ bool operator()(int64_t a, int64_t b) const { return a < b; }
};

/** The sort key type: the pair with distances, the index alone without. */
template <bool kDist>
using key_t = std::conditional_t<kDist, sort_item, int64_t>;

template <bool kDist>
__device__ __forceinline__ auto oob_key() -> key_t<kDist>
{
  if constexpr (kDist) {
    return sort_item{std::numeric_limits<int64_t>::max(), 0xffffffffu};
  } else {
    return std::numeric_limits<int64_t>::max();
  }
}

template <bool kDist>
__device__ __forceinline__ auto load_key(const int64_t* ids, const float* dists, int64_t i)
  -> key_t<kDist>
{
  if constexpr (kDist) {
    return sort_item{ids[i], float_order(dists[i])};
  } else {
    return ids[i];
  }
}

template <bool kDist>
__device__ __forceinline__ void store_key(int64_t* ids, float* dists, int64_t i, key_t<kDist> k)
{
  if constexpr (kDist) {
    ids[i]   = k.id;
    dists[i] = float_of_order(k.order);
  } else {
    ids[i] = k;
  }
}

/** An order-preserving map of the signed dataset indices to unsigned keys. */
__device__ __forceinline__ unsigned long long id_key(int64_t id)
{
  return static_cast<unsigned long long>(id) ^ (1ull << 63);
}

/**
 * The upper 64 bits of a pair's best-first key, (rank, id_key) in 96 bits: the rank and the upper
 * half of the id key. The lower half goes to the sort item's distance order (see best_item).
 */
__device__ __forceinline__ unsigned long long best_key(float d, int64_t id, bool sim)
{
  return (static_cast<unsigned long long>(best_rank(d, sim)) << 32) | (id_key(id) >> 32);
}

/**
 * The pair as the (index, distance) of a sort item that the index sort (item_less) orders by its
 * best-first key: the upper 64 bits as the "index", biased so that the signed order is the
 * unsigned one, the lower 32 bits as the "distance" (stored as the float of that order).
 */
__device__ __forceinline__ void best_item(float d, int64_t id, bool sim, int64_t& hi, float& lo)
{
  hi = static_cast<int64_t>(best_key(d, id, sim) ^ (1ull << 63));
  lo = float_of_order(static_cast<uint32_t>(id_key(id)));
}

/** The pair of a best_item (inverse of best_item). */
__device__ __forceinline__ void best_pair(int64_t hi, float lo, bool sim, int64_t& id, float& d)
{
  const unsigned long long k = static_cast<unsigned long long>(hi) ^ (1ull << 63);
  const auto rank            = static_cast<uint32_t>(k >> 32);
  id                         = static_cast<int64_t>(((k << 32) | float_order(lo)) ^ (1ull << 63));
  d                          = float_of_order(sim ? ~rank : rank);
}

/** The cursor of a dropped bucket (best-first rows): no slot is reserved past it. */
constexpr unsigned long long kDroppedBucket = 1ull << 62;

/**
 * Flags of a best-first row's row_shift (above its shift, at most 64): it is ranked only to give
 * its bound (it is not written), and it is then filled (it is within the capacity).
 */
constexpr int32_t kRankOnly = 1 << 8;
constexpr int32_t kRankFill = 1 << 9;

/** Per-call temporaries of the finalization (one workspace allocation). */
struct finalize_ws {
  // zero-initialized (one memset)
  unsigned long long* kept;     ///< [n] pairs the sink kept, per row (only when it overflowed)
  unsigned long long* id_max;   ///< [n] largest id_key of the row
  unsigned long long* id_nmax;  ///< [n] largest complemented id_key of the row (= ~smallest)
  unsigned int* tickets;        ///< [2] finished CTAs of finalize_rows and finalize_buckets
  // written by the row scan
  int64_t* row_bucket0;  ///< [n] first bucket of the row
  int32_t* row_shift;    ///< [n] bucket = (id_key - smallest) >> shift; -1: not written; -2: fill
  /**
   * [n + 1] offset of the row among the written pairs (sink scratch, the copy); with `best`, row
   * q's ranked pairs are [row_stage[q], row_stage[q + 1]).
   */
  int64_t* row_stage;
  unsigned long long* bucket_count;   ///< [bucket capacity] pairs per bucket
  unsigned long long* bucket_cursor;  ///< [bucket capacity] next output slot of the bucket
  uint32_t* bucket_row;               ///< [bucket capacity] row of the bucket
  int64_t* n_buckets;                 ///< [1]
};

/** Whether this CTA is the last of the grid to get here (its writes and atomics are then done). */
__device__ __forceinline__ bool last_cta(unsigned int* ticket)
{
  __shared__ bool s_last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) { s_last = atomicAdd(ticket, 1u) == gridDim.x - 1; }
  __syncthreads();
  if (s_last) { __threadfence(); }
  return s_last;
}

/** The bucket of a pair of a written row (row_shift >= 0), by its key (id_key or best_key). */
__device__ __forceinline__ int64_t bucket_of(const finalize_ws& ws,
                                             uint32_t q,
                                             unsigned long long key)
{
  const unsigned long long lo = ~__ldg(ws.id_nmax + q);
  return __ldg(ws.row_bucket0 + q) +
         static_cast<int64_t>((key - lo) >> (__ldg(ws.row_shift + q) & 0xff));
}

/** The key that splits the rows into buckets: the index, or the best-first key. */
__device__ __forceinline__ unsigned long long bucket_key(const pair_sink_view& sink,
                                                         uint64_t i,
                                                         bool best,
                                                         bool sim)
{
  return best ? best_key(sink.distances[i], sink.indices[i], sim) : id_key(sink.indices[i]);
}

struct int64_pair {
  int64_t a, b;
};
struct int64_pair_sum {
  __device__ __forceinline__ int64_pair operator()(const int64_pair& x, const int64_pair& y) const
  {
    return {x.a + y.a, x.b + y.b};
  }
};

/** A value of a segmented scan: the sum since the last segment head, and whether there was one. */
struct seg_value {
  int64_t v;
  int head;
};
struct seg_sum {
  __device__ __forceinline__ seg_value operator()(const seg_value& x, const seg_value& y) const
  {
    return {y.head ? y.v : x.v + y.v, x.head | y.head};
  }
};

/** The most pairs of a one-query call that finalize_one_query sorts alone (one CTA tile). */
constexpr int64_t kOneQueryPairs = kBlockTile;

/**
 * Whether finalize_one_query finalized the call (a call of one query whose sink holds at most
 * kOneQueryPairs pairs): the kernels of the general path return at once when it did. A read-only
 * predicate (the sink's total is final once the search is done), the same in every kernel.
 */
__device__ __forceinline__ bool one_query_done(const pair_sink_view& sink, bool one_query)
{
  if (!one_query) { return false; }
  const uint64_t total = *sink.total;
  return (total < sink.capacity ? total : sink.capacity) <= static_cast<uint64_t>(kOneQueryPairs);
}

/** A row's sizes: the query's pairs, those its row holds (at most max_k), those the sink keeps. */
struct row_sizes {
  unsigned long long found;  ///< pairs of the query (a lower bound with lower_bound_totals)
  int64_t cnt;               ///< pairs of the row: min(found, max_k), all of them without a cap
  int64_t need;              ///< pairs the sink must keep: with `best`, every pair that passed
};

__device__ __forceinline__ auto row_sizes_of(
  const pair_sink_view& sink, int64_t q, bool in, unsigned long long max_k, bool best) -> row_sizes
{
  // the row holds the query's pairs, at most max_k (with `best`, ranked from all of them)
  const unsigned long long found = in ? sink.query_counts[q] : 0ull;
  const int64_t cnt              = static_cast<int64_t>(max_k > 0 && found > max_k ? max_k : found);
  // pairs the sink must keep: with `best`, every pair that passed the query's bound
  const int64_t need = best ? (in ? static_cast<int64_t>(sink.passed[q]) : 0) : cnt;
  return {found, cnt, need};
}

/** What the finalization does with a row (see finalize_rows). */
struct row_rule {
  cuvs::neighbors::range_status status;
  bool write;      ///< the row is written
  bool rank_only;  ///< not written, but ranked for its bound (`best`)
  bool rank_fill;  ///< a rank_only row within the capacity: filled with -1 after ranking
  bool fill;       ///< not written, not ranked, within the capacity: filled with -1
  int64_t n_rank;  ///< pairs ranked (a written row with pairs, or a rank_only row)
};

/**
 * The rules of a row (query q) that ends at output slot `end`, of which the sink kept `kept_q`
 * pairs (see finalize_rows' comment). Shared by finalize_rows and finalize_one_query.
 */
__device__ __forceinline__ auto row_rule_of(const pair_sink_view& sink,
                                            int64_t q,
                                            const row_sizes& z,
                                            uint64_t kept_q,
                                            int64_t end,
                                            int64_t capacity,
                                            unsigned long long max_k,
                                            bool best,
                                            bool rank_unwritten) -> row_rule
{
  // an incomplete row (lost candidates) is never written: a written row is complete. Under
  // a cap with lower-bound counts, a query that has max_k pairs needs no more candidates.
  const bool full    = max_k > 0 && z.found >= max_k;
  const bool flagged = sink.incomplete[q] != 0;
  // with `best`, fewer pairs passed than the row holds: the index dropped one of its best
  // pairs before ranking (a code bound of the bit-plane pruning failed). The row is not
  // written and the query is `incomplete`, with no candidate capacity (`incomplete` stays
  // 0): the owning form searches it again without pruning.
  const bool unranked = best && z.need < z.cnt;
  const bool lost     = (flagged && !(sink.lower_bound_totals && full && !best)) || unranked;
  const bool write =
    !lost && (z.cnt == 0 || (end <= capacity && kept_q >= static_cast<uint64_t>(z.need)));
  // truncated: the query has more pairs than its row, or may have (a lower-bound count)
  const bool truncated =
    full && (z.found > max_k || (sink.lower_bound_totals && (flagged || sink.stopped[q] != 0)));
  row_rule r;
  r.status = lost        ? cuvs::neighbors::range_status::incomplete
             : !write    ? cuvs::neighbors::range_status::overflow
             : truncated ? cuvs::neighbors::range_status::truncated
                         : cuvs::neighbors::range_status::complete;
  r.write  = write;
  // with `best`, a row not written whose kept pairs hold max_k is ranked all the same: its
  // max_k-th kept pair bounds the query's best (see finalize_best_rows)
  r.rank_only = rank_unwritten && !write && max_k > 0 && kept_q >= max_k && kept_q > 0;
  r.rank_fill = r.rank_only && end <= capacity;
  r.n_rank    = write ? z.need : (r.rank_only ? static_cast<int64_t>(kept_q) : 0);
  // within the capacity, but some of its pairs were lost: filled with -1
  r.fill = !write && !r.rank_only && end <= capacity;
  return r;
}

}  // namespace

namespace kernels {

/**
 * Pass 1 over the kept pairs (per row: the pairs kept, when the sink overflowed, and the range of
 * the bucket keys), then, in the last CTA, the scan of the rows. A row holds min(count, max_k)
 * pairs (all of them without a cap). It is written iff index code did not flag it, and it is
 * empty or it ends within the capacity and the sink kept its pairs (with `best`, all of the
 * query's pairs, which it ranks: their buckets and offsets are those of the copy). Its status is
 * `incomplete` if index code flagged it (its count is then a lower bound; it is not written; see
 * lower_bound_totals for the exception), else `overflow` if it was not written (its count is
 * exact), else `truncated` if the query has more pairs than its row (or may have, with
 * lower-bound counts), else `complete`.
 */
RAFT_KERNEL __launch_bounds__(kRowThreads)
  finalize_rows(pair_sink_view sink,
                finalize_ws ws,
                int64_t n_queries,
                int64_t capacity,
                int64_t bucket_capacity,
                unsigned long long max_k,
                bool best,
                bool sim,
                bool rank_unwritten,
                bool one_query,
                int64_t* __restrict__ row_offsets,
                int64_t* __restrict__ n_neighbors,
                cuvs::neighbors::range_status* __restrict__ status,
                int64_t* __restrict__ totals)
{
  if (one_query_done(sink, one_query)) { return; }
  const uint64_t total  = *sink.total;
  const uint64_t n_kept = total < sink.capacity ? total : sink.capacity;
  const bool overflowed = total > sink.capacity;
  const uint32_t lane   = threadIdx.x % 32;
  const uint64_t warp   = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const uint64_t warps  = uint64_t(gridDim.x) * blockDim.x / 32;
  for (uint64_t base = warp * 32; base < n_kept; base += warps * 32) {
    const uint64_t i             = base + lane;
    const bool valid             = i < n_kept;
    const uint32_t q             = valid ? sink.queries[i] : 0xffffffffu;
    const unsigned long long key = valid ? bucket_key(sink, i, best, sim) : 0ull;
    // the pairs of a row come in runs of consecutive slots (scan kernels push whole warps of
    // one query): reduce every run of equal rows in the warp, one set of atomics per run
    const uint32_t prev   = __shfl_up_sync(0xffffffffu, q, 1);
    const uint32_t next   = __shfl_down_sync(0xffffffffu, q, 1);
    const uint32_t heads  = __ballot_sync(0xffffffffu, lane == 0 || prev != q);
    const int head        = 31 - __clz(heads & (lane == 31 ? 0xffffffffu : (2u << lane) - 1u));
    unsigned long long mx = key, nmx = valid ? ~key : 0ull;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const unsigned long long omx  = __shfl_up_sync(0xffffffffu, mx, d);
      const unsigned long long onmx = __shfl_up_sync(0xffffffffu, nmx, d);
      if (static_cast<int>(lane) - d >= head) {
        mx  = omx > mx ? omx : mx;
        nmx = onmx > nmx ? onmx : nmx;
      }
    }
    if (valid && (lane == 31 || next != q)) {  // the last lane of the run
      atomicMax(ws.id_max + q, mx);
      atomicMax(ws.id_nmax + q, nmx);
      if (overflowed) {
        atomicAdd(ws.kept + q, static_cast<unsigned long long>(static_cast<int>(lane) - head + 1));
      }
    }
  }
  if (!last_cta(ws.tickets)) { return; }

  // the row scan, by the last CTA
  using scan1_t = cub::BlockScan<int64_t, kRowThreads>;
  using scan2_t = cub::BlockScan<int64_pair, kRowThreads>;
  __shared__ union {
    typename scan1_t::TempStorage s1;
    typename scan2_t::TempStorage s2;
  } tmp;
  __shared__ int64_t s_bucket_end[kRowThreads];
  __shared__ int64_t s_start, s_rows, s_buckets, s_stage;
  if (threadIdx.x == 0) {
    s_start        = *n_neighbors;
    s_rows         = 0;
    s_buckets      = 0;
    s_stage        = 0;
    row_offsets[0] = s_start;
  }
  __syncthreads();
  for (int64_t c0 = 0; c0 < n_queries; c0 += kRowThreads) {
    const int64_t q    = c0 + threadIdx.x;
    const bool in      = q < n_queries;
    const row_sizes z  = row_sizes_of(sink, q, in, max_k, best);
    const int64_t cnt  = z.cnt;
    const int64_t need = z.need;
    int64_t incl;
    scan1_t(tmp.s1).InclusiveSum(cnt, incl);
    const int64_t end = s_start + s_rows + incl;
    int32_t shift     = -1;
    int64_pair own{0, 0};  // buckets, written pairs
    if (in) {
      row_offsets[q + 1]    = end;
      const uint64_t kept_q = overflowed ? __ldcg(ws.kept + q) : static_cast<uint64_t>(need);
      const row_rule r =
        row_rule_of(sink, q, z, kept_q, end, capacity, max_k, best, rank_unwritten);
      if (status != nullptr) { status[q] = r.status; }
      if (totals != nullptr) { totals[q] = static_cast<int64_t>(z.found); }
      if ((r.write && cnt > 0) || r.rank_only) {
        const int64_t n_rank = r.n_rank;
        const int64_t want   = raft::div_rounding_up_safe<int64_t>(n_rank, kBucketTarget);
        int lg               = 0;
        while (lg < kMaxBucketsPerRowLog2 && (int64_t(1) << lg) < want) {
          lg++;
        }
        const unsigned long long range = __ldcg(ws.id_max + q) - ~__ldcg(ws.id_nmax + q);
        const int bits = range == 0 ? 0 : 64 - __clzll(static_cast<long long>(range));
        shift          = bits > lg ? bits - lg : 0;
        own            = {int64_t(1) << lg, n_rank};
        if (r.rank_only) { shift |= kRankOnly | (r.rank_fill ? kRankFill : 0); }
      } else if (r.fill) {
        shift = -2;  // within the capacity, but some of its pairs were lost: filled with -1
      }
    }
    __syncthreads();  // tmp reuse
    int64_pair excl, chunk;
    scan2_t(tmp.s2).ExclusiveScan(own, excl, int64_pair{0, 0}, int64_pair_sum{}, chunk);
    const int64_t bucket0 = s_buckets + excl.a;
    if (in) {
      ws.row_bucket0[q] = bucket0;
      ws.row_shift[q]   = shift;
      ws.row_stage[q]   = s_stage + excl.b;
    }
    s_bucket_end[threadIdx.x] = bucket0 + own.a;
    __syncthreads();
    // the chunk's buckets: their row, and a zero count
    const int64_t first = s_buckets, last = s_buckets + chunk.a;
    for (int64_t k = first + threadIdx.x; k < last && k < bucket_capacity; k += kRowThreads) {
      int lo = 0, hi = kRowThreads - 1;  // first row of the chunk whose buckets end after k
      while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (s_bucket_end[mid] > k) {
          hi = mid;
        } else {
          lo = mid + 1;
        }
      }
      ws.bucket_row[k]   = static_cast<uint32_t>(c0 + lo);
      ws.bucket_count[k] = 0;
    }
    __syncthreads();
    if (threadIdx.x == kRowThreads - 1) {
      s_rows += incl;
      s_buckets += chunk.a;
      s_stage += chunk.b;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    *n_neighbors            = s_start + s_rows;
    *ws.n_buckets           = s_buckets < bucket_capacity ? s_buckets : bucket_capacity;
    ws.row_stage[n_queries] = s_stage;
  }
}

/**
 * Pass 2 over the kept pairs: the pairs of every (written row, bucket); then, in the last CTA, the
 * first output slot of every bucket (the row's first slot plus the pairs of its previous buckets).
 * With `best`, the slots are those of the copy (from the row's staging offset), and a bucket that
 * starts at or past the row's length is dropped (no pair, no slot).
 */
RAFT_KERNEL __launch_bounds__(kRowThreads) finalize_buckets(pair_sink_view sink,
                                                            finalize_ws ws,
                                                            const int64_t* __restrict__ row_offsets,
                                                            bool best,
                                                            bool sim,
                                                            bool one_query)
{
  if (one_query_done(sink, one_query)) { return; }
  const uint64_t total  = *sink.total;
  const uint64_t n_kept = total < sink.capacity ? total : sink.capacity;
  const uint32_t lane   = threadIdx.x % 32;
  const uint64_t warp   = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const uint64_t warps  = uint64_t(gridDim.x) * blockDim.x / 32;
  for (uint64_t base = warp * 32; base < n_kept; base += warps * 32) {
    const uint64_t i = base + lane;
    int64_t k        = -1;
    if (i < n_kept) {
      const uint32_t q = sink.queries[i];
      if (__ldg(ws.row_shift + q) >= 0) { k = bucket_of(ws, q, bucket_key(sink, i, best, sim)); }
    }
    const uint32_t peers = __match_any_sync(0xffffffffu, static_cast<unsigned long long>(k));
    if (k >= 0 && lane == __ffs(peers) - 1) {
      atomicAdd(ws.bucket_count + k, static_cast<unsigned long long>(__popc(peers)));
    }
  }
  if (!last_cta(ws.tickets + 1)) { return; }

  // segmented exclusive scan of the bucket counts, a segment per row
  using scan_t = cub::BlockScan<seg_value, kRowThreads>;
  __shared__ typename scan_t::TempStorage tmp;
  __shared__ seg_value s_carry;
  if (threadIdx.x == 0) { s_carry = {0, 0}; }
  __syncthreads();
  const int64_t nb = *ws.n_buckets;
  for (int64_t c0 = 0; c0 < nb; c0 += kRowThreads) {
    const int64_t k = c0 + threadIdx.x;
    seg_value own{0, 0};
    uint32_t row = 0;
    if (k < nb) {
      row = ws.bucket_row[k];
      own = {static_cast<int64_t>(__ldcg(ws.bucket_count + k)), k == ws.row_bucket0[row] ? 1 : 0};
    }
    seg_value incl, chunk;
    scan_t(tmp).InclusiveScan(own, incl, seg_sum{}, chunk);
    const seg_value carry = s_carry;
    if (k < nb) {
      const int64_t before = (incl.head ? incl.v : carry.v + incl.v) - own.v;
      if (!best) {
        ws.bucket_cursor[k] = static_cast<unsigned long long>(row_offsets[row] + before);
      } else if (before < row_offsets[row + 1] - row_offsets[row]) {
        ws.bucket_cursor[k] = static_cast<unsigned long long>(ws.row_stage[row] + before);
      } else {
        ws.bucket_cursor[k] = kDroppedBucket;
        ws.bucket_count[k]  = 0;
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) { s_carry = seg_sum{}(carry, chunk); }
    __syncthreads();
  }
}

/**
 * Pass 3 over the kept pairs: every pair of a written row to the next slot of its bucket, in the
 * output; with `best`, as its best_item, in the copy (`indices`, `distances`), unless its bucket
 * was dropped.
 */
RAFT_KERNEL finalize_scatter(pair_sink_view sink,
                             finalize_ws ws,
                             int64_t* __restrict__ indices,
                             float* __restrict__ distances,
                             bool best,
                             bool sim,
                             bool one_query)
{
  if (one_query_done(sink, one_query)) { return; }
  const uint64_t total  = *sink.total;
  const uint64_t n_kept = total < sink.capacity ? total : sink.capacity;
  const uint32_t lane   = threadIdx.x % 32;
  const uint64_t warp   = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const uint64_t warps  = uint64_t(gridDim.x) * blockDim.x / 32;
  for (uint64_t base = warp * 32; base < n_kept; base += warps * 32) {
    const uint64_t i = base + lane;
    int64_t k        = -1;
    int64_t id       = 0;
    if (i < n_kept) {
      const uint32_t q = sink.queries[i];
      if (__ldg(ws.row_shift + q) >= 0) {
        id = sink.indices[i];
        k  = bucket_of(ws, q, bucket_key(sink, i, best, sim));
      }
    }
    const uint32_t peers     = __match_any_sync(0xffffffffu, static_cast<unsigned long long>(k));
    const int leader         = __ffs(peers) - 1;
    unsigned long long slot0 = 0;
    if (k >= 0 && static_cast<int>(lane) == leader) {
      slot0 = atomicAdd(ws.bucket_cursor + k, static_cast<unsigned long long>(__popc(peers)));
    }
    slot0 = __shfl_sync(0xffffffffu, slot0, leader);
    if (k >= 0 && !(best && slot0 >= kDroppedBucket)) {
      const auto slot = static_cast<int64_t>(slot0) + __popc(peers & ((1u << lane) - 1u));
      if (best) {
        best_item(sink.distances[i], id, sim, indices[slot], distances[slot]);
      } else {
        indices[slot] = id;
        if (distances != nullptr) { distances[slot] = sink.distances[i]; }
      }
    }
  }
}

/** Fills output slots [first, end) of a row that could not be written: index -1, NaN distance. */
__device__ __forceinline__ void fill_row(int64_t first,
                                         int64_t end,
                                         int64_t* __restrict__ indices,
                                         float* __restrict__ distances)
{
  for (int64_t i = first + threadIdx.x; i < end; i += blockDim.x) {
    indices[i] = -1;
    if (distances != nullptr) { distances[i] = std::numeric_limits<float>::quiet_NaN(); }
  }
}

/**
 * The output of best-first row q (with `best`, after its ranked pairs were sorted), by the CTA:
 * `shift` is the row's row_shift (-2: filled; >= 0: ranked, with the kRankOnly and kRankFill
 * flags), its slots are [first, end), its sorted pairs (best_item) [stage, stage_end) of the copy.
 * A ranked row of at least max_k pairs lowers its query's bound to the bound_key of its max_k-th
 * pair (see pair_sink_view::bound). Shared by finalize_best_rows and finalize_one_query.
 */
__device__ __forceinline__ void best_row_out(int64_t q,
                                             int32_t shift,
                                             int64_t first,
                                             int64_t end,
                                             int64_t stage,
                                             int64_t stage_end,
                                             const int64_t* __restrict__ ranked_hi,
                                             const float* __restrict__ ranked_lo,
                                             bool sim,
                                             unsigned long long max_k,
                                             unsigned long long* __restrict__ bounds,
                                             int64_t* __restrict__ indices,
                                             float* __restrict__ distances)
{
  const int64_t n    = end - first;
  const bool ranked  = shift >= 0;
  const bool written = ranked && (shift & kRankOnly) == 0;
  // the row's ranked pairs: never more are read (finalize_rows writes a row only when it ranks
  // at least its length; the clamp keeps every row within its own copy all the same)
  const int64_t n_ranked = ranked ? stage_end - stage : 0;
  const int64_t n_read   = n < n_ranked ? n : n_ranked;
  if (ranked && bounds != nullptr && max_k > 0 && n_read == static_cast<int64_t>(max_k) &&
      threadIdx.x == 0) {
    int64_t id;
    float d;
    best_pair(ranked_hi[stage + n_read - 1], ranked_lo[stage + n_read - 1], sim, id, d);
    const unsigned long long b = bound_key(d, id, sim);
    if (b < bounds[q]) { bounds[q] = b; }
  }
  if (!written && !(shift == -2 || (ranked && (shift & kRankFill) != 0))) { return; }
  for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
    int64_t id = -1;
    float d    = std::numeric_limits<float>::quiet_NaN();
    if (written && i < n_read) {
      best_pair(ranked_hi[stage + i], ranked_lo[stage + i], sim, id, d);
    }
    indices[first + i] = id;
    if (distances != nullptr) { distances[first + i] = d; }
  }
}

template <bool kDist, int kItems>
using warp_sort_t = cub::WarpMergeSort<key_t<kDist>, kItems, 32>;

/** Sorts the `cnt` pairs at `begin` in place with one warp, kItems pairs per lane. */
template <bool kDist, int kItems>
__device__ __forceinline__ void warp_sort_bucket(
  typename warp_sort_t<kDist, kItems>::TempStorage& tmp,
  int64_t* indices,
  float* distances,
  int64_t begin,
  int64_t cnt,
  int lane)
{
  using key     = key_t<kDist>;
  using wsort   = warp_sort_t<kDist, kItems>;
  const key oob = oob_key<kDist>();
  key items[kItems];
#pragma unroll
  for (int j = 0; j < kItems; j++) {
    const int64_t e = lane * kItems + j;
    items[j]        = e < cnt ? load_key<kDist>(indices, distances, begin + e) : oob;
  }
  wsort(tmp).Sort(items, item_less{}, static_cast<int>(cnt), oob);
#pragma unroll
  for (int j = 0; j < kItems; j++) {
    const int64_t e = lane * kItems + j;
    if (e < cnt) { store_key<kDist>(indices, distances, begin + e, items[j]); }
  }
  __syncwarp();
}

/** Shared memory of a CTA's sorts (kSortThreads threads): a warp sort per warp, or a block sort. */
template <bool kDist>
union sort_storage {
  union warp_tmp {
    typename warp_sort_t<kDist, 2>::TempStorage t2;
    typename warp_sort_t<kDist, 4>::TempStorage t4;
    typename warp_sort_t<kDist, kSortItems>::TempStorage t8;
  } w[kSortThreads / 32];
  typename cub::BlockMergeSort<key_t<kDist>, kSortThreads, kSortItems>::TempStorage b;
};

/** Sorts the `n` (at most kBlockTile) pairs at `begin` in place with the whole CTA. */
template <bool kDist>
__device__ __forceinline__ void block_sort_tile(
  sort_storage<kDist>& tmp, int64_t* indices, float* distances, int64_t begin, int64_t n)
{
  using key     = key_t<kDist>;
  using bsort   = cub::BlockMergeSort<key, kSortThreads, kSortItems>;
  const key oob = oob_key<kDist>();
  key items[kSortItems];
#pragma unroll
  for (int j = 0; j < kSortItems; j++) {
    const int64_t e = threadIdx.x * kSortItems + j;
    items[j]        = e < n ? load_key<kDist>(indices, distances, begin + e) : oob;
  }
  bsort(tmp.b).Sort(items, item_less{}, static_cast<int>(n), oob);
#pragma unroll
  for (int j = 0; j < kSortItems; j++) {
    const int64_t e = threadIdx.x * kSortItems + j;
    if (e < n) { store_key<kDist>(indices, distances, begin + e, items[j]); }
  }
  __syncthreads();
}

/**
 * Sorts the `cnt` (at most kWarpTile) pairs at `begin` in place with warp `warp` of the CTA, in the
 * tile finalize_sort takes for a bucket of that size.
 */
template <bool kDist>
__device__ __forceinline__ void warp_sort_any(sort_storage<kDist>& tmp,
                                              int64_t* indices,
                                              float* distances,
                                              int64_t begin,
                                              int64_t cnt,
                                              int warp)
{
  const int lane = threadIdx.x % 32;
  if (cnt <= 64) {
    warp_sort_bucket<kDist, 2>(tmp.w[warp].t2, indices, distances, begin, cnt, lane);
  } else if (cnt <= 128) {
    warp_sort_bucket<kDist, 4>(tmp.w[warp].t4, indices, distances, begin, cnt, lane);
  } else {
    warp_sort_bucket<kDist, kSortItems>(tmp.w[warp].t8, indices, distances, begin, cnt, lane);
  }
}

/**
 * Sorts every bucket in place (see the file comment), then fills the rows within the capacity
 * that could not be written (index -1, NaN distance), so the output never holds a partial row.
 */
template <bool kDist>
RAFT_KERNEL __launch_bounds__(kSortThreads) finalize_sort(pair_sink_view sink,
                                                          finalize_ws ws,
                                                          const int64_t* __restrict__ row_offsets,
                                                          int64_t n_queries,
                                                          int64_t* __restrict__ indices,
                                                          float* __restrict__ distances,
                                                          int64_t* __restrict__ scratch_indices,
                                                          float* __restrict__ scratch_distances,
                                                          bool one_query)
{
  if (one_query_done(sink, one_query)) { return; }
  using key            = key_t<kDist>;
  constexpr int kWarps = kSortThreads / 32;
  __shared__ sort_storage<kDist> tmp;
  const int64_t nb    = *ws.n_buckets;
  const int warp      = threadIdx.x / 32;
  const item_less cmp = {};

  // buckets of at most kWarpTile pairs: one warp each
  for (int64_t k = int64_t(blockIdx.x) * kWarps + warp; k < nb; k += int64_t(gridDim.x) * kWarps) {
    const auto cnt = static_cast<int64_t>(ws.bucket_count[k]);
    if (cnt < 2 || cnt > kWarpTile) { continue; }
    const int64_t begin = static_cast<int64_t>(ws.bucket_cursor[k]) - cnt;
    warp_sort_any<kDist>(tmp, indices, distances, begin, cnt, warp);
  }
  __syncthreads();

  // larger buckets: the whole CTA
  for (int64_t k = blockIdx.x; k < nb; k += gridDim.x) {
    const auto cnt = static_cast<int64_t>(ws.bucket_count[k]);
    if (cnt <= kWarpTile) { continue; }
    const int64_t begin = static_cast<int64_t>(ws.bucket_cursor[k]) - cnt;
    // runs of kBlockTile pairs sorted in shared memory
    for (int64_t r0 = 0; r0 < cnt; r0 += kBlockTile) {
      const int64_t n = cnt - r0 < kBlockTile ? cnt - r0 : kBlockTile;
      block_sort_tile<kDist>(tmp, indices, distances, begin + r0, n);
    }
    if (cnt <= kBlockTile) { continue; }
    // more than one run (only when the indices of a row are very unevenly spread): merge the runs
    // pairwise, between the output and the sink's buffers (free by now) at the row's staging offset
    const uint32_t row  = ws.bucket_row[k];
    const int64_t stage = ws.row_stage[row] + (begin - row_offsets[row]);
    int64_t* src_i      = indices + begin;
    float* src_d        = kDist ? distances + begin : nullptr;
    int64_t* dst_i      = scratch_indices + stage;
    float* dst_d        = kDist ? scratch_distances + stage : nullptr;
    for (int64_t w = kBlockTile; w < cnt; w *= 2) {
      for (int64_t lo = 0; lo < cnt; lo += 2 * w) {
        const int64_t mid = lo + w < cnt ? lo + w : cnt;
        const int64_t hi  = lo + 2 * w < cnt ? lo + 2 * w : cnt;
        const int64_t na = mid - lo, nb2 = hi - mid;
        for (int64_t d0 = threadIdx.x * int64_t(kSortItems); d0 < na + nb2;
             d0 += int64_t(kSortThreads) * kSortItems) {
          // merge path: how many of the first run's pairs are among the first d0 merged pairs
          int64_t l = d0 > nb2 ? d0 - nb2 : 0, h = d0 < na ? d0 : na;
          while (l < h) {
            const int64_t m = (l + h) / 2;
            if (!cmp(load_key<kDist>(src_i, src_d, mid + d0 - 1 - m),
                     load_key<kDist>(src_i, src_d, lo + m))) {
              l = m + 1;
            } else {
              h = m;
            }
          }
          int64_t a = l, b = d0 - l;
          for (int j = 0; j < kSortItems && d0 + j < na + nb2; j++) {
            const bool take_a = a < na && (b >= nb2 || !cmp(load_key<kDist>(src_i, src_d, mid + b),
                                                            load_key<kDist>(src_i, src_d, lo + a)));
            const key v       = take_a ? load_key<kDist>(src_i, src_d, lo + a++)
                                       : load_key<kDist>(src_i, src_d, mid + b++);
            store_key<kDist>(dst_i, dst_d, lo + d0 + j, v);
          }
        }
      }
      __syncthreads();
      int64_t* ti = src_i;
      float* td   = src_d;
      src_i       = dst_i;
      src_d       = dst_d;
      dst_i       = ti;
      dst_d       = td;
    }
    if (src_i != indices + begin) {  // the result is in the scratch buffers
      for (int64_t e = threadIdx.x; e < cnt; e += kSortThreads) {
        indices[begin + e] = src_i[e];
        if constexpr (kDist) { distances[begin + e] = src_d[e]; }
      }
    }
    __syncthreads();
  }

  // rows within the capacity that lost pairs
  for (int64_t q = blockIdx.x; q < n_queries; q += gridDim.x) {
    if (ws.row_shift[q] != -2) { continue; }
    fill_row(row_offsets[q], row_offsets[q + 1], indices, distances);
  }
}

/**
 * With `best`, after finalize_sort over the copy (whose rows start at their staging offsets): the
 * first pairs of every written row of the copy, in order, to the output; the rows within the
 * capacity that could not be written are filled (index -1, NaN distance), as finalize_sort does
 * for the other rows. With `bounds` ([n_queries], in and out), a ranked row of at least max_k
 * pairs (written, or ranked for its bound only) lowers its query's bound to the bound_key of its
 * max_k-th pair (see pair_sink_view::bound).
 */
RAFT_KERNEL finalize_best_rows(pair_sink_view sink,
                               finalize_ws ws,
                               const int64_t* __restrict__ row_offsets,
                               int64_t n_queries,
                               const int64_t* __restrict__ ranked_hi,
                               const float* __restrict__ ranked_lo,
                               bool sim,
                               unsigned long long max_k,
                               unsigned long long* __restrict__ bounds,
                               int64_t* __restrict__ indices,
                               float* __restrict__ distances,
                               bool one_query)
{
  if (one_query_done(sink, one_query)) { return; }
  for (int64_t q = blockIdx.x; q < n_queries; q += gridDim.x) {
    const int32_t shift = ws.row_shift[q];
    if (shift == -1) { continue; }
    const int64_t stage = ws.row_stage[q];
    best_row_out(q,
                 shift,
                 row_offsets[q],
                 row_offsets[q + 1],
                 stage,
                 shift >= 0 ? ws.row_stage[q + 1] : stage,
                 ranked_hi,
                 ranked_lo,
                 sim,
                 max_k,
                 bounds,
                 indices,
                 distances);
  }
}

/**
 * The finalization of a call of one query, by one CTA, when its sink holds at most
 * kOneQueryPairs pairs (one_query_done; the general kernels then return at once): the row's
 * sizes and rules as finalize_rows decides them (with the sink's kept pairs, all of them the
 * query's, as its kept count), its pairs moved to the row's slots (with `best`, to the copy) and
 * sorted there as finalize_sort sorts a bucket of their number (a warp, or the CTA; the same
 * key and comparator), then the row written as the general path writes it (with `best`: by
 * best_row_out). Any correct sort of the same pairs gives the same output: the keys are a total
 * order on distinct pairs, and pairs with equal keys are identical. When the sink holds more
 * pairs, the kernel only zeroes the counters of the general path (the memset that a call of
 * several queries issues).
 */
template <bool kDist>
RAFT_KERNEL __launch_bounds__(kSortThreads)
  finalize_one_query(pair_sink_view sink,
                     finalize_ws ws,
                     int64_t capacity,
                     unsigned long long max_k,
                     bool best,
                     bool sim,
                     bool rank_unwritten,
                     int64_t* __restrict__ row_offsets,
                     int64_t* __restrict__ n_neighbors,
                     cuvs::neighbors::range_status* __restrict__ status,
                     int64_t* __restrict__ totals,
                     int64_t* __restrict__ indices,
                     float* __restrict__ distances,
                     int64_t* __restrict__ ranked_hi,
                     float* __restrict__ ranked_lo,
                     unsigned long long* __restrict__ bounds)
{
  __shared__ sort_storage<kDist> tmp;
  if (!one_query_done(sink, true)) {
    if (threadIdx.x == 0) {  // the general path finalizes the call: its zeroed counters
      ws.kept[0]    = 0;
      ws.id_max[0]  = 0;
      ws.id_nmax[0] = 0;
      ws.tickets[0] = 0;
      ws.tickets[1] = 0;
    }
    return;
  }
  const uint64_t total  = *sink.total;
  const uint64_t n_kept = total < sink.capacity ? total : sink.capacity;
  const bool overflowed = total > sink.capacity;
  const row_sizes z     = row_sizes_of(sink, 0, true, max_k, best);
  const int64_t start   = *n_neighbors;
  const int64_t end     = start + z.cnt;
  // every kept pair is the query's: its kept count (finalize_rows counts it when the sink
  // overflowed)
  const uint64_t kept_q = overflowed ? n_kept : static_cast<uint64_t>(z.need);
  const row_rule r = row_rule_of(sink, 0, z, kept_q, end, capacity, max_k, best, rank_unwritten);
  __syncthreads();  // every thread read n_neighbors
  if (threadIdx.x == 0) {
    row_offsets[0] = start;
    row_offsets[1] = end;
    *n_neighbors   = end;
    if (status != nullptr) { status[0] = r.status; }
    if (totals != nullptr) { totals[0] = static_cast<int64_t>(z.found); }
  }
  const bool ranked = (r.write && z.cnt > 0) || r.rank_only;
  if (ranked) {
    // the row's pairs to their slots as finalize_scatter moves them, then sorted in place as
    // finalize_sort sorts a bucket of that size. With `best`, all of them, as best_item, to the
    // copy (best_row_out reads at most the row's length of it); else at most the row's slots (a
    // written row's kept pairs are exactly its pairs, see row_rule_of)
    const auto kept       = static_cast<int64_t>(n_kept);
    const int64_t n_store = best || kept < z.cnt ? kept : z.cnt;
    int64_t* out_i        = best ? ranked_hi : indices + start;
    float* out_d          = best ? ranked_lo : distances + (distances != nullptr ? start : 0);
    for (int64_t e = threadIdx.x; e < n_store; e += kSortThreads) {
      if (best) {
        best_item(sink.distances[e], sink.indices[e], sim, out_i[e], out_d[e]);
      } else {
        out_i[e] = sink.indices[e];
        if (out_d != nullptr) { out_d[e] = sink.distances[e]; }
      }
    }
    __syncthreads();
    if (n_store > kWarpTile) {
      block_sort_tile<kDist>(tmp, out_i, out_d, 0, n_store);
    } else if (n_store >= 2) {
      if (threadIdx.x < 32) { warp_sort_any<kDist>(tmp, out_i, out_d, 0, n_store, 0); }
      __syncthreads();
    }
  }
  if (best) {
    __syncthreads();  // the copy is sorted (every thread reads it)
    const int32_t shift =
      ranked ? (r.rank_only ? (kRankOnly | (r.rank_fill ? kRankFill : 0)) : 0) : (r.fill ? -2 : -1);
    if (shift != -1) {
      best_row_out(0,
                   shift,
                   start,
                   end,
                   0,
                   r.n_rank,
                   ranked_hi,
                   ranked_lo,
                   sim,
                   max_k,
                   bounds,
                   indices,
                   distances);
    }
  } else if (r.fill) {
    fill_row(start, end, indices, distances);
  }
}

}  // namespace kernels

void finalize_range_output(
  raft::resources const& res,
  pair_sink& sink,
  raft::device_vector_view<int64_t, int64_t> row_offsets,
  raft::device_vector_view<int64_t, int64_t> indices,
  std::optional<raft::device_vector_view<float, int64_t>> distances,
  raft::device_scalar_view<int64_t> n_neighbors,
  std::optional<raft::device_vector_view<cuvs::neighbors::range_status, int64_t>> status,
  int64_t* total_neighbors,
  unsigned long long* best_bounds,
  bool one_query_path)
{
  cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> stage("range::finalize");
  const int64_t n_queries = sink.n_queries;
  const int64_t capacity  = indices.extent(0);
  RAFT_EXPECTS(row_offsets.extent(0) == n_queries + 1,
               "row_offsets must have n_queries + 1 elements");
  RAFT_EXPECTS(!distances.has_value() || distances->extent(0) == capacity,
               "indices and distances must have the same capacity");
  RAFT_EXPECTS(!distances.has_value() || sink.with_distances,
               "The search did not record distances");
  RAFT_EXPECTS(!status.has_value() || status->extent(0) == n_queries,
               "status must have one element per query");
  RAFT_EXPECTS(!sink.best || sink.with_distances,
               "A search that keeps the best pairs must record distances");
  auto stream     = raft::resource::get_cuda_stream(res);
  auto view       = sink.view();
  const bool best = sink.best, sim = sink.similarity;

  // one workspace allocation for every temporary
  const auto sink_cap = static_cast<int64_t>(sink.capacity);
  const int64_t n     = n_queries;
  const int64_t bucket_capacity =
    2 * (sink_cap / kBucketTarget + 1) + 2 * std::min<int64_t>(n, sink_cap) + 1;
  auto align              = [](size_t b) { return raft::round_up_safe<size_t>(b, 16); };
  const size_t zero_bytes = align(3 * n * sizeof(unsigned long long) + 2 * sizeof(unsigned int));
  const size_t row_bytes =
    align(n * sizeof(int64_t)) + align((n + 1) * sizeof(int64_t)) + align(n * sizeof(int32_t));
  const size_t bkt_bytes = align(bucket_capacity * sizeof(unsigned long long)) * 2 +
                           align(bucket_capacity * sizeof(uint32_t)) + align(sizeof(int64_t));
  // with `best`: the copy of the pairs that finalize_sort ranks (see best_item)
  const size_t copy_bytes =
    best ? align(sink_cap * sizeof(int64_t)) + align(sink_cap * sizeof(float)) : 0;
  rmm::device_uvector<char> buf(zero_bytes + row_bytes + bkt_bytes + copy_bytes,
                                stream,
                                raft::resource::get_workspace_resource_ref(res));
  int64_t* ranked_hi = nullptr;
  float* ranked_lo   = nullptr;
  finalize_ws ws;
  {
    char* p    = buf.data();
    ws.kept    = reinterpret_cast<unsigned long long*>(p);
    ws.id_max  = ws.kept + n;
    ws.id_nmax = ws.id_max + n;
    ws.tickets = reinterpret_cast<unsigned int*>(ws.id_nmax + n);
    p += zero_bytes;
    ws.row_bucket0 = reinterpret_cast<int64_t*>(p);
    p += align(n * sizeof(int64_t));
    ws.row_stage = reinterpret_cast<int64_t*>(p);
    p += align((n + 1) * sizeof(int64_t));
    ws.row_shift = reinterpret_cast<int32_t*>(p);
    p += align(n * sizeof(int32_t));
    ws.bucket_count = reinterpret_cast<unsigned long long*>(p);
    p += align(bucket_capacity * sizeof(unsigned long long));
    ws.bucket_cursor = reinterpret_cast<unsigned long long*>(p);
    p += align(bucket_capacity * sizeof(unsigned long long));
    ws.bucket_row = reinterpret_cast<uint32_t*>(p);
    p += align(bucket_capacity * sizeof(uint32_t));
    ws.n_buckets = reinterpret_cast<int64_t*>(p);
    p += align(sizeof(int64_t));
    if (best) {
      ranked_hi = reinterpret_cast<int64_t*>(p);
      p += align(sink_cap * sizeof(int64_t));
      ranked_lo = reinterpret_cast<float*>(p);
    }
  }
  float* out_d         = distances.has_value() ? distances->data_handle() : nullptr;
  const bool one_query = n_queries == 1 && one_query_path;
  if (one_query) {
    // one CTA finalizes a call of one query with few pairs; with more, it zeroes the counters of
    // the general path (in place of the memset) and the kernels below finalize it
    auto one = best || out_d != nullptr ? kernels::finalize_one_query<true>
                                        : kernels::finalize_one_query<false>;
    one<<<1, kSortThreads, 0, stream.get()>>>(view,
                                              ws,
                                              capacity,
                                              static_cast<unsigned long long>(sink.max_k),
                                              best,
                                              sim,
                                              best && best_bounds != nullptr,
                                              row_offsets.data_handle(),
                                              n_neighbors.data_handle(),
                                              status.has_value() ? status->data_handle() : nullptr,
                                              total_neighbors,
                                              indices.data_handle(),
                                              out_d,
                                              ranked_hi,
                                              ranked_lo,
                                              best_bounds);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  } else {
    RAFT_CUDA_TRY(cudaMemsetAsync(buf.data(), 0, zero_bytes, stream.get()));
  }

  // the host knows that the one CTA finalizes the call when the sink cannot hold more pairs than
  // it sorts: a staging of at most kOneQueryPairs slots, or (without `best`) a cap of at most
  // kOneQueryPairs, past which a query's pairs are not staged (one_query_done always holds then)
  if (one_query && (sink_cap <= kOneQueryPairs ||
                    (!best && sink.max_k > 0 && sink.max_k <= uint64_t(kOneQueryPairs)))) {
    return;
  }

  const int sms = raft::resource::get_device_properties(res).multiProcessorCount;
  auto grid     = [sms](int64_t items, int64_t per_cta, int64_t max_per_sm) {
    return static_cast<int>(std::clamp<int64_t>(
      raft::div_rounding_up_safe<int64_t>(items, per_cta), 1, int64_t(sms) * max_per_sm));
  };
  // 1. row offsets, statuses, buckets
  kernels::finalize_rows<<<grid(sink_cap, 4 * kRowThreads, 2), kRowThreads, 0, stream.get()>>>(
    view,
    ws,
    n_queries,
    capacity,
    bucket_capacity,
    static_cast<unsigned long long>(sink.max_k),
    best,
    sim,
    best && best_bounds != nullptr,
    one_query,
    row_offsets.data_handle(),
    n_neighbors.data_handle(),
    status.has_value() ? status->data_handle() : nullptr,
    total_neighbors);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  if (n_queries == 0) { return; }
  if (sink_cap > 0) {
    // 2. bucket slots, 3. scatter to the buckets
    kernels::finalize_buckets<<<grid(sink_cap, 4 * kRowThreads, 2), kRowThreads, 0, stream.get()>>>(
      view, ws, row_offsets.data_handle(), best, sim, one_query);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    kernels::finalize_scatter<<<grid(sink_cap, 1024, 8), 256, 0, stream.get()>>>(
      view,
      ws,
      best ? ranked_hi : indices.data_handle(),
      best ? ranked_lo : out_d,
      best,
      sim,
      one_query);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  // 4. sort the buckets, fill the rows that lost pairs
  const int sort_grid = grid(std::max(bucket_capacity, n_queries), kSortThreads / 32, 8);
  if (best) {
    // the copy's buckets (its rows start at their staging offsets); 5. its rows to the output
    kernels::finalize_sort<true><<<sort_grid, kSortThreads, 0, stream.get()>>>(
      view, ws, ws.row_stage, 0, ranked_hi, ranked_lo, view.indices, view.distances, one_query);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    kernels::finalize_best_rows<<<grid(n_queries, 1, 8), 256, 0, stream.get()>>>(
      view,
      ws,
      row_offsets.data_handle(),
      n_queries,
      ranked_hi,
      ranked_lo,
      sim,
      static_cast<unsigned long long>(sink.max_k),
      best_bounds,
      indices.data_handle(),
      out_d,
      one_query);
  } else if (out_d != nullptr) {
    kernels::finalize_sort<true>
      <<<sort_grid, kSortThreads, 0, stream.get()>>>(view,
                                                     ws,
                                                     row_offsets.data_handle(),
                                                     n_queries,
                                                     indices.data_handle(),
                                                     out_d,
                                                     view.indices,
                                                     view.distances,
                                                     one_query);
  } else {
    kernels::finalize_sort<false>
      <<<sort_grid, kSortThreads, 0, stream.get()>>>(view,
                                                     ws,
                                                     row_offsets.data_handle(),
                                                     n_queries,
                                                     indices.data_handle(),
                                                     nullptr,
                                                     view.indices,
                                                     nullptr,
                                                     one_query);
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

}  // namespace cuvs::neighbors::detail::range
