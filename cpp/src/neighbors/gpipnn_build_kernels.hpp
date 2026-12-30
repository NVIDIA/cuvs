/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

#include <cstring>
#include <cub/util_type.cuh>
#include <cuda_fp16.h>
#include <type_traits>

namespace cuvs::neighbors::experimental::gpipnn::build_detail {

/** Index type used for point ids and graph entries throughout the build. */
using id_t = uint32_t;

/** Sentinel marking an unused slot. */
inline constexpr id_t kInvalidId = static_cast<id_t>(-1);

/**
 * Maps a float to a uint32_t whose unsigned ordering matches the float's ordering, for the low
 * half of a 64-bit radix sort key.
 */
__host__ __device__ inline auto order_preserving_u32(float x) -> uint32_t
{
  uint32_t bits;
#ifdef __CUDA_ARCH__
  bits = __float_as_uint(x);
#else
  static_assert(sizeof(float) == sizeof(uint32_t));
  __builtin_memcpy(&bits, &x, sizeof(bits));
#endif
  // For positive floats the sign bit is 0 and the remaining bits already sort correctly, so
  // setting the sign bit preserves order. For negative floats the ordering is reversed, so all
  // bits are flipped.
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

/** Inverse of order_preserving_u32, over the whole float range. */
__host__ __device__ inline auto from_order_preserving_u32(uint32_t key) -> float
{
  // The high bit says which branch produced the key.
  const uint32_t bits = (key & 0x80000000u) ? (key & 0x7fffffffu) : ~key;
#ifdef __CUDA_ARCH__
  return __uint_as_float(bits);
#else
  float x;
  __builtin_memcpy(&x, &bits, sizeof(x));
  return x;
#endif
}

/** Packs an owner id and a distance into a single sortable key: owner major, distance minor. */
__host__ __device__ inline auto make_sort_key(id_t owner, float dist) -> uint64_t
{
  return (static_cast<uint64_t>(owner) << 32) | static_cast<uint64_t>(order_preserving_u32(dist));
}

/** Get the distance from a key built by make_sort_key. */
__host__ __device__ inline auto key_dist(uint64_t key) -> float
{
  return from_order_preserving_u32(static_cast<uint32_t>(key & 0xffffffffu));
}

/** Sentinel value to mark an empty slot. Sorts after every real value. */
inline constexpr uint64_t kInvalidKey = ~uint64_t{0};

/** Distance score to mark an empty slot. Sorts after every real value. */
inline constexpr float kMaskedScore = __builtin_huge_valf();

/**
 * Largest `k` `segmented_topk` can select, set by the per-lane register lists in
 * `fused_topk_kernel`. Every `k` the builder asks for is a fanout or `leaf_degree`, so
 * `check_params` bounds those rather than leaving the limit to be discovered at launch.
 */
inline constexpr int64_t kMaxSelectK = 32;

/** One independent top-K subproblem: a block of query rows scored against a block of candidates. */
struct segment {
  int64_t query_begin;
  int64_t query_count;
  int64_t cand_begin;
  int64_t cand_count;
};

/** Device-side mirror of `segment`, with the counts narrowed to what a single launch can cover. */
struct segment_dev {
  int64_t query_begin;
  int64_t cand_begin;
  int32_t query_count;
  int32_t cand_count;
};

/** Narrows a `segment` into the form the kernels read. */
inline auto to_device(const segment& s) -> segment_dev
{
  return segment_dev{s.query_begin,
                     s.cand_begin,
                     static_cast<int32_t>(s.query_count),
                     static_cast<int32_t>(s.cand_count)};
}

/**
 * Per-row tie-break permutation of the candidate column, used by topk selection to avoid
 * duplicate candidates from the same leaf.
 *
 * Uses a hash function using the golden-ratio constant and finalizers to produce a unique
 * value for each query. The result is XOR-ed with the candidate column to break ties.
 */
__host__ __device__ inline auto row_salt(id_t q_id) -> uint32_t
{
  uint32_t salt = q_id * 0x9e3779b9u + 0x85ebca6bu;  // golden-ratio constant
  salt ^= salt >> 16;
  salt *= 0x7feb352du;
  salt ^= salt >> 15;
  return salt;
}

/**
 * One kernel for the whole of a leaf self-join: gather, dot products, scoring and selection, with
 * the score matrix never leaving registers. Output is bit-identical to the unfused path, which
 * materializes the score matrix and reads it back to select from.
 */

/** Padding in halves on each shared-memory row, to break the stride on operand reads. */
inline constexpr int kFusedSmemPadH = 8;

/** Threads per CTA. */
inline constexpr int kFusedThreads = 1024;

/**
 * Neighbours the fused leaf join selects per row, and the largest `k` it accepts.
 *
 * Fixed rather than a template parameter: the per-lane register lists make a larger value a
 * register-pressure question. A smaller `k` still runs here, selecting `kFusedK` per row and
 * emitting the leading `k` of them. That carries a wider register list and a longer drain than the
 * request needs, but the mainloop is the bulk of the kernel and its cost does not depend on `k` at
 * all, so truncating still beats handing the segment to the batched path.
 * `plan_fused_segments` sends anything above this there instead.
 */
inline constexpr int kFusedK = 4;

/**
 * Geometry of one fused tile, parameterized on the query rows it covers.
 *
 * Per candidate chunk the operand traffic is `BlockN * dim * 2` bytes against
 * `BlockM * BlockN * dim * 2` FLOP of maths, so arithmetic intensity is `BlockM` alone: the tile
 * wants to be tall and narrow rather than square, unlike a normal GEMM. That holds only while the Q
 * tile stays shared-memory resident across every chunk, so `BlockM` trades against `dim` for one
 * shared budget -- hence two instantiations, with `fused_leaf_tile_m` picking between them.
 * `BlockN = 32` is the narrowest that keeps every warp holding an n8 tile.
 */
template <int BlockM>
struct fused_tile_geometry {
  static constexpr int kBlockM    = BlockM;
  static constexpr int kBlockN    = 32;
  static constexpr int kWarps     = kFusedThreads / 32;
  static constexpr int kRowGroups = kBlockM / 16;
  static constexpr int kColGroups = kWarps / kRowGroups;
  static constexpr int kNTiles    = kBlockN / kColGroups / 8;

  static_assert(kBlockM % 16 == 0, "a row group is one 16-row mma tile");
  static_assert(kRowGroups * kColGroups == kWarps, "warps must tile the output exactly");
  static_assert(kNTiles >= 1, "every warp must own at least one n8 tile");
};

/** One unit of work: the `m_begin`-th row block of a segment. Built on the host. */
struct fused_tile {
  int32_t seg_id;
  int32_t m_begin;
};

/**
 * Bytes of the candidate region, which doubles as the drain's scratch for the per-column-group
 * partial lists and so is sized for whichever is larger. The two never overlap in time: the partial
 * lists go live after the last chunk, once the candidate buffers are dead.
 */
template <typename Geom>
__host__ __device__ inline auto fused_cand_region_halves(int64_t dim_pad) -> int64_t
{
  constexpr int64_t part = static_cast<int64_t>(Geom::kBlockM) * Geom::kColGroups * kFusedK *
                           sizeof(uint64_t) / static_cast<int64_t>(sizeof(half));
  const int64_t buffers = 2 * Geom::kBlockN * dim_pad;
  return buffers > part ? buffers : part;
}

/** Dynamic shared memory one fused tile needs. */
template <typename Geom>
inline auto fused_smem_bytes(int64_t dim) -> size_t
{
  const int64_t dim_pad = dim + kFusedSmemPadH;
  const size_t meta     = (Geom::kBlockM + Geom::kBlockN) * (sizeof(float) + sizeof(id_t)) +
                      Geom::kBlockM * sizeof(uint32_t);
  return (Geom::kBlockM * dim_pad + fused_cand_region_halves<Geom>(dim_pad)) * sizeof(half) + meta;
}

/**
 * One carve round's decision for a single run: where its members sit in `runs::members`, and the
 * range of child slots it was given.
 *
 * A run that passes the round through untouched still reserves one slot, so `is_split` rather
 * than `slot_count` is what tells the two kernels which case they are in.
 */
struct run_plan {
  int64_t member_begin;
  int64_t member_count;
  int64_t slot_begin;
  int64_t slot_count;
  bool is_split;
  /** Where this run starts sampling leaders; see `run_sampling_seed`. */
  uint64_t seed;
};
cudaError_t prune_occupancy(int* blocks, size_t smem);

cudaError_t fused_leaf_attributes(cudaFuncAttributes* attr);

cudaError_t widen_keys(const uint32_t* src, uint64_t* dst, int64_t count, cudaStream_t stream);

cudaError_t sort_pairs_large(void* temp,
                             size_t& bytes,
                             cub::DoubleBuffer<uint64_t>& keys,
                             cub::DoubleBuffer<uint32_t>& vals,
                             int64_t n,
                             int bits,
                             cudaStream_t stream);

cudaError_t launch_finite_max_abs(dim3 grid,
                                  dim3 block,
                                  size_t smem,
                                  cudaStream_t stream,
                                  const float* data,
                                  int64_t n,
                                  uint32_t* out_bits);

cudaError_t launch_count_equal(dim3 grid,
                               dim3 block,
                               size_t smem,
                               cudaStream_t stream,
                               const uint32_t* data,
                               int64_t n,
                               uint32_t target,
                               unsigned long long* out);

cudaError_t launch_count_equal(dim3 grid,
                               dim3 block,
                               size_t smem,
                               cudaStream_t stream,
                               const uint64_t* data,
                               int64_t n,
                               uint64_t target,
                               unsigned long long* out);

cudaError_t launch_cast_to_half(dim3 grid,
                                dim3 block,
                                size_t smem,
                                cudaStream_t stream,
                                const float* src,
                                half* dst,
                                int64_t n,
                                float scale,
                                int* overflowed);

cudaError_t launch_cast_to_half(dim3 grid,
                                dim3 block,
                                size_t smem,
                                cudaStream_t stream,
                                const half* src,
                                half* dst,
                                int64_t n,
                                float scale,
                                int* overflowed);

cudaError_t launch_cast_to_half(dim3 grid,
                                dim3 block,
                                size_t smem,
                                cudaStream_t stream,
                                const uint8_t* src,
                                half* dst,
                                int64_t n,
                                float scale,
                                int* overflowed);

cudaError_t launch_cast_to_half(dim3 grid,
                                dim3 block,
                                size_t smem,
                                cudaStream_t stream,
                                const int8_t* src,
                                half* dst,
                                int64_t n,
                                float scale,
                                int* overflowed);

cudaError_t launch_fill_value(
  dim3 grid, dim3 block, size_t smem, cudaStream_t stream, uint32_t* dst, int64_t n, uint32_t val);

cudaError_t launch_iota_u32(
  dim3 grid, dim3 block, size_t smem, cudaStream_t stream, id_t* dst, int64_t n);

cudaError_t launch_lower_bound_shifted(dim3 grid,
                                       dim3 block,
                                       size_t smem,
                                       cudaStream_t stream,
                                       const uint32_t* sorted_keys,
                                       int64_t n_valid,
                                       int64_t n_queries,
                                       int shift,
                                       int64_t* out_pos);

cudaError_t launch_lower_bound_shifted(dim3 grid,
                                       dim3 block,
                                       size_t smem,
                                       cudaStream_t stream,
                                       const uint64_t* sorted_keys,
                                       int64_t n_valid,
                                       int64_t n_queries,
                                       int shift,
                                       int64_t* out_pos);

cudaError_t launch_normalize_rows_to_half(dim3 grid,
                                          dim3 block,
                                          size_t smem,
                                          cudaStream_t stream,
                                          const float* src,
                                          half* dst,
                                          int64_t n_rows,
                                          int64_t dim);

cudaError_t launch_normalize_rows_to_half(dim3 grid,
                                          dim3 block,
                                          size_t smem,
                                          cudaStream_t stream,
                                          const half* src,
                                          half* dst,
                                          int64_t n_rows,
                                          int64_t dim);

cudaError_t launch_normalize_rows_to_half(dim3 grid,
                                          dim3 block,
                                          size_t smem,
                                          cudaStream_t stream,
                                          const uint8_t* src,
                                          half* dst,
                                          int64_t n_rows,
                                          int64_t dim);

cudaError_t launch_normalize_rows_to_half(dim3 grid,
                                          dim3 block,
                                          size_t smem,
                                          cudaStream_t stream,
                                          const int8_t* src,
                                          half* dst,
                                          int64_t n_rows,
                                          int64_t dim);

cudaError_t launch_fused_leaf_topk(dim3 grid,
                                   dim3 block,
                                   size_t smem,
                                   cudaStream_t stream,
                                   int tile_m,
                                   const half* dataset,
                                   const float* norms,
                                   const id_t* query_ids,
                                   const id_t* cand_ids,
                                   const segment_dev* segs,
                                   const fused_tile* tiles,
                                   int64_t dim,
                                   bool exclude_self,
                                   int64_t k,
                                   id_t* out_ids,
                                   float* out_dists,
                                   id_t* out_cand_slots);

cudaError_t launch_gather_padded(dim3 grid,
                                 dim3 block,
                                 size_t smem,
                                 cudaStream_t stream,
                                 const half* dataset,
                                 const id_t* ids,
                                 const segment_dev* segs,
                                 bool use_query_side,
                                 int64_t pad,
                                 int64_t dim,
                                 half* slab);

cudaError_t launch_gather_padded_vec(dim3 grid,
                                     dim3 block,
                                     size_t smem,
                                     cudaStream_t stream,
                                     const uint4* dataset,
                                     const id_t* ids,
                                     const segment_dev* segs,
                                     bool use_query_side,
                                     int64_t pad,
                                     int64_t vecs_per_row,
                                     int64_t n_slab_rows,
                                     uint4* slab);

cudaError_t launch_fused_topk(dim3 grid,
                              dim3 block,
                              size_t smem,
                              cudaStream_t stream,
                              int max_k,
                              const float* dots,
                              const float* norms,
                              const id_t* query_ids,
                              const id_t* cand_ids,
                              const segment_dev* segs,
                              int64_t rows,
                              int64_t query_pad,
                              int64_t cand_pad,
                              bool exclude_self,
                              int64_t k,
                              id_t* out_ids,
                              float* out_dists,
                              id_t* out_cand_slots);

cudaError_t launch_sample_leaders(dim3 grid,
                                  dim3 block,
                                  size_t smem,
                                  cudaStream_t stream,
                                  const id_t* members,
                                  const run_plan* plan,
                                  int64_t n_runs,
                                  id_t* leaders);

cudaError_t launch_emit_pairs(dim3 grid,
                              dim3 block,
                              size_t smem,
                              cudaStream_t stream,
                              const id_t* members,
                              const run_plan* plan,
                              const id_t* sel_slots,
                              int64_t n_runs,
                              int64_t fanout,
                              id_t* keys,
                              id_t* vals);

cudaError_t launch_emit_edge_records(dim3 grid,
                                     dim3 block,
                                     size_t smem,
                                     cudaStream_t stream,
                                     const id_t* members,
                                     const id_t* sel_ids,
                                     const float* sel_dists,
                                     int64_t n_members,
                                     int64_t k,
                                     uint64_t* keys,
                                     id_t* targets);

cudaError_t launch_hash_prune_merge(dim3 grid,
                                    dim3 block,
                                    size_t smem,
                                    cudaStream_t stream,
                                    const uint64_t* keys,
                                    const id_t* targets,
                                    const int64_t* row_begin,
                                    const float* sketches,
                                    int64_t n_rows,
                                    int32_t hash_bits,
                                    int64_t l_max,
                                    id_t* acc_ids,
                                    float* acc_dists,
                                    uint16_t* acc_hashes,
                                    uint32_t* acc_counts);

cudaError_t launch_direct_edge_prune(dim3 grid,
                                     dim3 block,
                                     size_t smem,
                                     cudaStream_t stream,
                                     const id_t* acc_ids,
                                     const float* acc_dists,
                                     const uint32_t* acc_counts,
                                     const id_t* row_order,
                                     int64_t n_rows,
                                     int64_t l_max,
                                     int32_t slots,
                                     int64_t degree,
                                     float alpha,
                                     id_t* graph);

cudaError_t launch_first_leaf(dim3 grid,
                              dim3 block,
                              size_t smem,
                              cudaStream_t stream,
                              const id_t* members,
                              const int64_t* offsets,
                              int64_t n_leaves,
                              uint32_t* label);

}  // namespace cuvs::neighbors::experimental::gpipnn::build_detail
