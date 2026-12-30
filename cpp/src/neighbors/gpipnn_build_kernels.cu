/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gpipnn_build_kernels.hpp"

#include <cuda/stream>
#include <rmm/device_buffer.hpp>
#include <rmm/exec_policy.hpp>

#include <cub/block/block_reduce.cuh>
#include <cub/device/device_reduce.cuh>
#include <cuda/iterator>
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/fill.h>
#include <thrust/sequence.h>
#include <thrust/transform.h>

namespace cuvs::neighbors::experimental::gpipnn::build_detail {

namespace {
/**
 * Writes one rank's final id, distance and candidate slot, given the key that won it.
 */
__device__ inline void emit_rank(uint64_t key,
                                 uint32_t salt,
                                 id_t q_id,
                                 const id_t* __restrict__ cand_ids,
                                 int64_t cand_begin,
                                 bool exclude_self,
                                 int64_t out_slot,
                                 id_t* __restrict__ out_ids,
                                 float* __restrict__ out_dists,
                                 id_t* __restrict__ out_cand_slots)
{
  id_t global_id = kInvalidId;
  id_t cand_slot = kInvalidId;
  float dist     = kMaskedScore;

  if (key != kInvalidKey) {
    const uint32_t local_c = static_cast<uint32_t>(key & 0xffffffffu) ^ salt;
    const id_t c_id        = cand_ids[cand_begin + local_c];
    if (!(exclude_self && c_id == q_id)) {
      cand_slot = static_cast<id_t>(cand_begin + local_c);
      global_id = c_id;
      // Clamps the small negatives the expansion rounds to for near-identical points. Applied
      // after packing so the ordering is untouched.
      dist = fmaxf(from_order_preserving_u32(static_cast<uint32_t>(key >> 32)), 0.0f);
    }
  }

  out_ids[out_slot] = global_id;
  if (out_dists != nullptr) { out_dists[out_slot] = dist; }
  if (out_cand_slots != nullptr) { out_cand_slots[out_slot] = cand_slot; }
}

struct finite_max_abs_op {
  __device__ __forceinline__ float operator()(float a, float b) const
  {
    const float fa = isfinite(a) ? fabsf(a) : 0.0f;
    const float fb = isfinite(b) ? fabsf(b) : 0.0f;
    return fmaxf(fa, fb);
  }
};

template <typename T>
struct cast_to_half_op {
  float scale;
  int* overflowed;

  __device__ __forceinline__ half operator()(T x) const
  {
    const float v = static_cast<float>(x) * scale;
    const half h  = __float2half(v);
    if (overflowed != nullptr && isfinite(v) && !isfinite(__half2float(h))) {
      atomicOr(overflowed, 1);
    }
    return h;
  }
};

template <typename T>
struct equal_to_ull_op {
  T target;
  __host__ __device__ __forceinline__ unsigned long long operator()(T x) const
  {
    return x == target ? 1ULL : 0ULL;
  }
};

template <typename KeyT>
struct shift_query_op {
  int shift;
  __host__ __device__ __forceinline__ KeyT operator()(int64_t q) const
  {
    return static_cast<KeyT>(q) << shift;
  }
};

/**
 * Accumulator width for `normalize_rows_to_half_kernel`.
 *
 * Only a float row can push the squared norm out of fp32: squaring halves the exponent headroom,
 * so magnitudes past ~1e18 saturate the sum to inf and magnitudes under ~1e-23 round it to zero,
 * both of which land on the zero-row branch and silently flatten a valid direction to all zeros.
 * The narrower types cannot reach either end -- the largest half squares to 4.3e9, so overflowing
 * would take a row of 1e29 elements, and the smallest nonzero square is 3.6e-15 for half and 1 for
 * the integer types, decades clear of underflow. They therefore stay on fp32 bit-for-bit.
 */
template <typename T>
using norm_acc_t = std::conditional_t<std::is_same_v<T, float>, double, float>;

/** `rsqrt` per accumulator width, keeping the fp32 path on the intrinsic it already used. */
__device__ inline auto norm_rsqrt(float x) -> float { return rsqrtf(x); }
__device__ inline auto norm_rsqrt(double x) -> double { return rsqrt(x); }

/** Applies the row's reciprocal norm to one element and rounds it to half, once. */
__device__ inline auto norm_to_half(float v, float s) -> half { return __float2half(v * s); }
__device__ inline auto norm_to_half(double v, double s) -> half { return __double2half(v * s); }

/**
 * Casts a buffer of `T` to half with each row scaled to unit L2 norm.
 * This normalization enables cosine support and can use the remaining code from the L2 path.
 *
 * One block per row, so `dim` does not bound the block size.
 */
template <typename T, int BlockSize>
__global__ void normalize_rows_to_half_kernel(const T* __restrict__ src,
                                              half* __restrict__ dst,
                                              int64_t n_rows,
                                              int64_t dim)
{
  using acc_t       = norm_acc_t<T>;
  const int64_t row = blockIdx.x;
  if (row >= n_rows) { return; }
  const T* in = src + row * dim;
  half* out   = dst + row * dim;

  acc_t acc = acc_t{0};
  for (int64_t i = threadIdx.x; i < dim; i += BlockSize) {
    const acc_t v = static_cast<acc_t>(in[i]);
    acc           = fma(v, v, acc);
  }

  using BlockReduce = cub::BlockReduce<acc_t, BlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  acc = BlockReduce(temp_storage).Sum(acc);
  __shared__ acc_t scale;
  // Zero for a zero row, so the stores below stay finite without a second branch. Sum is valid
  // only in thread 0.
  if (threadIdx.x == 0) { scale = acc > acc_t{0} ? norm_rsqrt(acc) : acc_t{0}; }
  __syncthreads();

  // The scale stays at accumulator width: a row of float subnormals normalizes by ~1e43, which
  // only fp32 inputs can produce and which fp32 cannot hold.
  const acc_t s = scale;
  for (int64_t i = threadIdx.x; i < dim; i += BlockSize) {
    out[i] = norm_to_half(static_cast<acc_t>(in[i]), s);
  }
}

/** Ascending insert into a short sorted register list, dropping what falls off the end. */
template <int K>
__device__ inline void fused_insert_sorted(uint64_t (&best)[K], uint64_t x)
{
  if (x >= best[K - 1]) { return; }
#pragma unroll
  for (int i = 0; i < K; i++) {
    const uint64_t b = best[i];
    const bool take  = x < b;
    best[i]          = take ? x : b;
    x                = take ? b : x;
  }
}

/** Drops the head of such a list, refilling the tail with `kInvalidKey`. */
template <int K>
__device__ inline void fused_pop_front(uint64_t (&best)[K])
{
#pragma unroll
  for (int i = 0; i < K - 1; i++) {
    best[i] = best[i + 1];
  }
  best[K - 1] = kInvalidKey;
}

/**
 * Whether the mainloop can be built for the architecture currently being targeted.
 *
 * `mma.sync.m16n8k16`, `ldmatrix` and `cp.async` are sm_80 instructions, and ptxas rejects the
 * whole translation unit rather than the one instruction when asked for an older target, so the
 * guard has to be a preprocessor one rather than a runtime branch.
 *
 * Defined as 1 during the host pass, where `__CUDA_ARCH__` is undefined, so the launcher and the
 * kernel signature stay visible to host code whatever the target set is; only the bodies vary. The
 * stub writes no output, so a launch built this way would produce an empty graph rather than
 * fail -- `gpipnn_arch_problem` is what keeps that from happening.
 */
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define GPIPNN_FUSED_LEAF_DEVICE 1
#else
#define GPIPNN_FUSED_LEAF_DEVICE 0
#endif

/**
 * PTX the mainloop is written against. All four are reached only from inside the kernel's own
 * `#if GPIPNN_FUSED_LEAF_DEVICE` body, so one guard around the group is enough and the
 * sm_80-and-later definitions need no stub counterparts. `cp.async.commit_group` and
 * `cp.async.wait_group` are single operandless instructions and are written out at their use
 * sites instead.
 */
#if GPIPNN_FUSED_LEAF_DEVICE

/** `mma.sync.m16n8k16` on fp16 operands with fp32 accumulate. */
__device__ inline void fused_mma_m16n8k16(float (&d)[4],
                                          const uint32_t (&a)[4],
                                          const uint32_t (&b)[2])
{
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

/**
 * `ldmatrix` fragment loads.
 *
 * For x4 the four 8x8 tiles come out as (rows 0-7, k 0-7), (rows 8-15, k 0-7), (rows 0-7, k 8-15),
 * (rows 8-15, k 8-15) -- exactly the order the mma A operand wants, so the destination registers
 * need no shuffling.
 */
__device__ inline void fused_ldmatrix_x4(uint32_t (&d)[4], const half* addr)
{
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(addr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(a));
}

__device__ inline void fused_ldmatrix_x2(uint32_t (&d)[2], const half* addr)
{
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(addr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(d[0]), "=r"(d[1])
               : "r"(a));
}

/** 16-byte async global-to-shared copy. */
__device__ inline void fused_cp_async_16(half* dst, const half* src)
{
  uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
}

#endif

/** Everything the epilogue needs about one of a lane's two rows, read once per tile. */
struct fused_row_consts {
  id_t id;
  float norm;
  uint32_t salt;
  bool live;  // false for a row past the end of the segment
};

template <typename Geom>
__global__ void __launch_bounds__(kFusedThreads)
  fused_leaf_topk_kernel(const half* __restrict__ dataset,
                         const float* __restrict__ norms,
                         const id_t* __restrict__ query_ids,
                         const id_t* __restrict__ cand_ids,
                         const segment_dev* __restrict__ segs,
                         const fused_tile* __restrict__ tiles,
                         int64_t dim,
                         bool exclude_self,
                         int64_t k,
                         id_t* __restrict__ out_ids,
                         float* __restrict__ out_dists,
                         id_t* __restrict__ out_cand_slots)
{
#if !GPIPNN_FUSED_LEAF_DEVICE
  // Stub for pre-sm_80 targets; see GPIPNN_FUSED_LEAF_DEVICE. Reaching this would write no output
  // at all, so `gpipnn_arch_problem` rejects the build before any launch can get here.
  return;
#else
  constexpr int kBlockM = Geom::kBlockM;
  constexpr int kBlockN = Geom::kBlockN;

  const fused_tile t    = tiles[blockIdx.x];
  const segment_dev s   = segs[t.seg_id];
  const int64_t dim_pad = dim + kFusedSmemPadH;
  const int tid         = static_cast<int>(threadIdx.x);
  const int warp        = tid / 32;
  const int lane        = tid % 32;
  const int64_t n_cand  = s.cand_count;
  const int64_t m_rows =
    min(static_cast<int64_t>(kBlockM), static_cast<int64_t>(s.query_count) - t.m_begin);

  const int group = lane / 4;  // the fragment's row within an 8-wide group
  const int tig   = lane % 4;  // which pair of columns this lane holds
  const int m_off = 16 * (warp % Geom::kRowGroups);
  const int cg    = warp / Geom::kRowGroups;
  const int n_off = (kBlockN / Geom::kColGroups) * cg;

  extern __shared__ char fused_smem_raw[];
  auto* sQ = reinterpret_cast<half*>(fused_smem_raw);
  // Two candidate tiles, so the next chunk's `cp.async` is in flight while this one's mma runs.
  auto* sC        = sQ + kBlockM * dim_pad;
  auto* sQNorm    = reinterpret_cast<float*>(sC + fused_cand_region_halves<Geom>(dim_pad));
  auto* sCandNorm = sQNorm + kBlockM;
  auto* sQId      = reinterpret_cast<id_t*>(sCandNorm + kBlockN);
  auto* sCandId   = sQId + kBlockM;
  auto* sSalt     = reinterpret_cast<uint32_t*>(sCandId + kBlockN);

  // A tall tile leaves padding on the last tile of a segment. Row groups that lie wholly past the
  // end skip the mma below, so only rows that the surviving groups actually read are staged here.
  const int64_t m_active = min(static_cast<int64_t>(kBlockM), (m_rows + 15) / 16 * 16);
  for (int64_t idx = tid; idx < m_active * dim; idx += kFusedThreads) {
    const int64_t r = idx / dim;
    const int64_t c = idx - r * dim;
    half v          = __float2half(0.0f);
    if (r < m_rows) { v = dataset[query_ids[s.query_begin + t.m_begin + r] * dim + c]; }
    sQ[r * dim_pad + c] = v;
  }
  // A lane owns rows `m_off + group` and `m_off + group + 8`, and nothing else.
  uint64_t best[2][kFusedK];
#pragma unroll
  for (int i = 0; i < 2; i++) {
#pragma unroll
    for (int j = 0; j < kFusedK; j++) {
      best[i][j] = kInvalidKey;
    }
  }
  for (int64_t r = tid; r < m_rows; r += kFusedThreads) {
    const id_t q = query_ids[s.query_begin + t.m_begin + r];
    sQId[r]      = q;
    sQNorm[r]    = norms[q];
    sSalt[r]     = row_salt(q);
  }

  // A chunk is `kBlockN` rows of `dim` halves, copied 16 bytes at a time, which needs `dim` to be
  // a multiple of 8 halves and the dataset base 16-byte aligned -- both guaranteed by
  // `plan_fused_segments`.
  const int64_t vec_per_row = dim / 8;
  const int64_t vecs        = kBlockN * vec_per_row;
  auto issue_chunk          = [&](int64_t base, half* dst) {
    for (int64_t v = tid; v < vecs; v += kFusedThreads) {
      const int64_t r = v / vec_per_row;
      const int64_t c = (v - r * vec_per_row) * 8;
      if (base + r < n_cand) {
        fused_cp_async_16(dst + r * dim_pad + c,
                          dataset + cand_ids[s.cand_begin + base + r] * dim + c);
      } else {
        *reinterpret_cast<uint4*>(dst + r * dim_pad + c) = uint4{0, 0, 0, 0};
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  issue_chunk(0, sC);
  __syncthreads();

  // The barrier above also publishes the per-row metadata, so the two rows this lane owns can be
  // pulled into registers now and never re-read.
  fused_row_consts rc[2];
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int r = m_off + group + 8 * h;
    rc[h].live  = r < m_rows;
    rc[h].id    = rc[h].live ? sQId[r] : kInvalidId;
    rc[h].norm  = rc[h].live ? sQNorm[r] : 0.0f;
    rc[h].salt  = rc[h].live ? sSalt[r] : 0u;
  }

  int buf = 0;
  for (int64_t n0 = 0; n0 < n_cand; n0 += kBlockN, buf ^= 1) {
    const int64_t n_rows = min(static_cast<int64_t>(kBlockN), n_cand - n0);
    const bool has_next  = n0 + kBlockN < n_cand;
    if (has_next) { issue_chunk(n0 + kBlockN, sC + (buf ^ 1) * kBlockN * dim_pad); }
    // Ordinary loads, issued here so their latency hides behind the wait below.
    for (int64_t r = tid; r < n_rows; r += kFusedThreads) {
      const id_t c = cand_ids[s.cand_begin + n0 + r];
      sCandId[r]   = c;
      sCandNorm[r] = norms[c];
    }
    if (has_next) {
      asm volatile("cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();
    const half* sCur = sC + buf * kBlockN * dim_pad;

    const int ld_row  = lane % 16;
    const int ld_k    = (lane / 16) * 8;
    const int ldb_row = lane % 8;
    const int ldb_k   = ((lane % 16) / 8) * 8;

    // `m_off` is warp-uniform, so a warp whose 16 rows are all padding drops the whole mma chain.
    // It still loads and still reaches the barriers, since those are CTA-wide.
    float acc[Geom::kNTiles][4] = {};
    if (m_off < m_rows) {
      for (int64_t k0 = 0; k0 < dim; k0 += 16) {
        uint32_t a[4];
        fused_ldmatrix_x4(a, sQ + (m_off + ld_row) * dim_pad + k0 + ld_k);
#pragma unroll
        for (int j = 0; j < Geom::kNTiles; j++) {
          uint32_t b[2];
          fused_ldmatrix_x2(b, sCur + (n_off + 8 * j + ldb_row) * dim_pad + k0 + ldb_k);
          fused_mma_m16n8k16(acc[j], a, b);
        }
      }
    }

    // Fold the mma accumulator straight into the per-lane running lists; no score tile is ever
    // materialized. The `m16n8k16` C fragment gives lane `4g + p` the values for rows `g` and
    // `g + 8` of the warp's sixteen, at columns `8j + 2p` and `8j + 2p + 1` of each n8 tile, so a
    // row's columns live in exactly one quad of four lanes and a lane carries lists for two rows.
    // A lane's two rows share a column, so the candidate's id and norm are read once and used
    // twice. Running the row as the inner loop is what makes that possible.
#pragma unroll
    for (int j = 0; j < Geom::kNTiles; j++) {
#pragma unroll
      for (int p = 0; p < 2; p++) {
        const int local_c = n_off + 8 * j + tig * 2 + p;
        const int64_t c   = n0 + local_c;
        if (c >= n_cand) { continue; }
        const id_t c_id      = sCandId[local_c];
        const float c_norm   = sCandNorm[local_c];
        const uint32_t c_low = static_cast<uint32_t>(c);
#pragma unroll
        for (int h = 0; h < 2; h++) {
          if (!rc[h].live) { continue; }
          const bool masked = exclude_self && c_id == rc[h].id;
          const float score =
            masked ? kMaskedScore : rc[h].norm + c_norm - 2.0f * acc[j][2 * h + p];
          fused_insert_sorted(best[h],
                              (static_cast<uint64_t>(order_preserving_u32(score)) << 32) |
                                static_cast<uint64_t>(c_low ^ rc[h].salt));
        }
      }
    }
    // Only the operand buffers are shared, so the one barrier before the next chunk's tile is
    // written is all that is needed.
    __syncthreads();
  }

  // Epilogue: reduce each row's quad to a kFusedK-list, publish the per-column-group partial lists,
  // then merge and emit. Runs once per tile, so its cost amortizes over every chunk. `sPart`
  // aliases the candidate buffers, which are dead by now.
  //
  // The shuffles are masked to the quad rather than the warp: whether a row exists is decided
  // per quad, since `m_rows` can land inside a CTA's rows, so quads diverge here and a
  // full-warp mask would be undefined.
  uint64_t* __restrict__ sPart = reinterpret_cast<uint64_t*>(sC);
  const uint32_t qmask         = 0xfu << (4 * group);
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int r = m_off + group + 8 * h;
    if (r >= m_rows) { continue; }
    for (int j = 0; j < kFusedK; j++) {
      uint64_t m = best[h][0];
      m          = min(m, __shfl_xor_sync(qmask, m, 1));
      m          = min(m, __shfl_xor_sync(qmask, m, 2));
      if (tig == 0) { sPart[(r * Geom::kColGroups + cg) * kFusedK + j] = m; }
      // Keys carry their column and each column lives in exactly one lane of the quad, so at most
      // one lane matches and the pop needs no further arbitration.
      if (m != kInvalidKey && best[h][0] == m) { fused_pop_front(best[h]); }
    }
  }
  __syncthreads();

  for (int64_t r = tid; r < m_rows; r += kFusedThreads) {
    uint64_t fin[kFusedK];
#pragma unroll
    for (int i = 0; i < kFusedK; i++) {
      fin[i] = kInvalidKey;
    }
#pragma unroll
    for (int c = 0; c < Geom::kColGroups; c++) {
#pragma unroll
      for (int j = 0; j < kFusedK; j++) {
        fused_insert_sorted(fin, sPart[(r * Geom::kColGroups + c) * kFusedK + j]);
      }
    }
    // `fin` holds `kFusedK` ranks; `plan_fused_segments` guarantees `k` is no larger, and the
    // surplus is dropped here rather than never computed. See `kFusedK`.
    for (int64_t j = 0; j < k; j++) {
      emit_rank(fin[j],
                sSalt[r],
                sQId[r],
                cand_ids,
                s.cand_begin,
                exclude_self,
                (s.query_begin + t.m_begin + r) * k + j,
                out_ids,
                out_dists,
                out_cand_slots);
    }
  }
#endif
}

/**
 * Gathers rows named by `ids` into a padded slab of `n_seg * pad` rows. Rows past a segment's
 * true count are zero-filled so the GEMM produces finite garbage that selection masks.
 *
 * Not `raft::matrix::gather` because the padded destination layout has no source row to name for
 * the padding slots.
 */
__global__ void gather_padded_kernel(const half* __restrict__ dataset,
                                     const id_t* __restrict__ ids,
                                     const segment_dev* __restrict__ segs,
                                     bool use_query_side,
                                     int64_t pad,
                                     int64_t dim,
                                     half* __restrict__ slab)
{
  const int64_t slab_row = blockIdx.x;
  const int64_t seg      = slab_row / pad;
  const int64_t local    = slab_row - seg * pad;

  const segment_dev s = segs[seg];
  const int64_t count = use_query_side ? s.query_count : s.cand_count;
  const int64_t begin = use_query_side ? s.query_begin : s.cand_begin;

  half* dst = slab + slab_row * dim;
  if (local >= count) {
    for (int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
      dst[i] = __float2half(0.0f);
    }
    return;
  }
  const half* src = dataset + static_cast<int64_t>(ids[begin + local]) * dim;
  for (int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
    dst[i] = src[i];
  }
}

/**
 * The same gather, moving 16 bytes per thread instead of 2.
 *
 * Indexing flat over 16-byte vectors decouples the block shape from `dim`, so a warp moves 512
 * contiguous bytes at any dimension rather than the scalar kernel's 64.
 *
 * Only launched when `dim` is a whole number of 16-byte vectors and both buffers are 16-byte
 * aligned, which is what keeps every vector aligned.
 */
__global__ void gather_padded_vec_kernel(const uint4* __restrict__ dataset,
                                         const id_t* __restrict__ ids,
                                         const segment_dev* __restrict__ segs,
                                         bool use_query_side,
                                         int64_t pad,
                                         int64_t vecs_per_row,
                                         int64_t n_slab_rows,
                                         uint4* __restrict__ slab)
{
  const int64_t total  = n_slab_rows * vecs_per_row;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    const int64_t slab_row = idx / vecs_per_row;
    const int64_t v        = idx - slab_row * vecs_per_row;
    const int64_t seg      = slab_row / pad;
    const int64_t local    = slab_row - seg * pad;

    const segment_dev s = segs[seg];
    const int64_t count = use_query_side ? s.query_count : s.cand_count;
    const int64_t begin = use_query_side ? s.query_begin : s.cand_begin;

    uint4* dst = slab + slab_row * vecs_per_row + v;
    if (local >= count) {
      *dst = uint4{0u, 0u, 0u, 0u};
      continue;
    }
    *dst = dataset[static_cast<int64_t>(ids[begin + local]) * vecs_per_row + v];
  }
}

/**
 * Reduces one row of the dot-product matrix straight to its `k` nearest candidates.
 *
 * Scores are never materialized. Ordering uses one unsigned 64-bit key per candidate:
 * order-preserving score in the high half, the candidate's column in the low half.
 *
 * One warp per query row. Each lane sweeps a strided slice, so reads coalesce, and keeps its own
 * `K` best in registers; a butterfly minimum reduces the lists to the global best `k`.
 *
 * @tparam K per-lane list length; must be at least `k`.
 */
template <int K>
__global__ void fused_topk_kernel(const float* __restrict__ dots,
                                  const float* __restrict__ norms,
                                  const id_t* __restrict__ query_ids,
                                  const id_t* __restrict__ cand_ids,
                                  const segment_dev* __restrict__ segs,
                                  int64_t rows,
                                  int64_t query_pad,
                                  int64_t cand_pad,
                                  bool exclude_self,
                                  int64_t k,
                                  id_t* __restrict__ out_ids,
                                  float* __restrict__ out_dists,
                                  id_t* __restrict__ out_cand_slots)
{
  const int lane    = static_cast<int>(threadIdx.x) & (warpSize - 1);
  const int n_warps = static_cast<int>(blockDim.x) / warpSize;
  const int64_t row =
    static_cast<int64_t>(blockIdx.x) * n_warps + static_cast<int>(threadIdx.x) / warpSize;
  // Warp-uniform, as is every branch below, so all 32 lanes reach the butterfly at the end.
  if (row >= rows) { return; }

  const int64_t seg     = row / query_pad;
  const int64_t local_q = row - seg * query_pad;
  const segment_dev s   = segs[seg];

  // A padded row has no output slot; the emit indexes by `s.query_begin + local_q`.
  if (local_q >= s.query_count) { return; }

  const id_t q_id      = query_ids[s.query_begin + local_q];
  const float q_norm   = norms[q_id];
  const float* dot_row = dots + row * cand_pad;
  const int64_t n_cand = s.cand_count;

  const uint32_t salt = row_salt(q_id);

  uint64_t best[K];
#pragma unroll
  for (int i = 0; i < K; i++) {
    best[i] = kInvalidKey;
  }

  // Columns past the segment's candidate count are batch padding and are not visited.
  for (int64_t c = lane; c < n_cand; c += warpSize) {
    const id_t c_id   = cand_ids[s.cand_begin + c];
    const bool masked = exclude_self && c_id == q_id;
    const float score = masked ? kMaskedScore : q_norm + norms[c_id] - 2.0f * dot_row[c];
    fused_insert_sorted<K>(best,
                           (static_cast<uint64_t>(order_preserving_u32(score)) << 32) |
                             static_cast<uint64_t>(static_cast<uint32_t>(c) ^ salt));
  }

  for (int64_t j = 0; j < k; j++) {
    uint64_t m = best[0];
#pragma unroll
    for (int off = warpSize / 2; off > 0; off >>= 1) {
      const uint64_t v = __shfl_xor_sync(0xffffffffu, m, off);
      m                = v < m ? v : m;
    }
    if (lane == 0) {
      // No real key collides with `kInvalidKey`: the high half tops out at +inf's 0xff800000.
      emit_rank(m,
                salt,
                q_id,
                cand_ids,
                s.cand_begin,
                exclude_self,
                (s.query_begin + local_q) * k + j,
                out_ids,
                out_dists,
                out_cand_slots);
    }
    // Each column lives in exactly one lane, so at most one lane matches and the pop needs no
    // further arbitration.
    if (m != kInvalidKey && best[0] == m) { fused_pop_front(best); }
  }
}

/**
 * Picks `plan[r].slot_count` leaders out of run `r` by striding through it from a random offset.
 *
 * Striding rather than drawing independently is simpler and guarantees distinct picks whenever the
 * leader count does not exceed the run size.
 */
__global__ void sample_leaders_kernel(const id_t* __restrict__ members,
                                      const run_plan* __restrict__ plan,
                                      int64_t n_runs,
                                      id_t* __restrict__ leaders)
{
  const int64_t r = blockIdx.x;
  if (r >= n_runs) { return; }
  const run_plan p    = plan[r];
  const int64_t size  = p.member_count;
  const int64_t count = p.slot_count;
  if (count <= 0 || size <= 0) { return; }

  const int64_t offset = static_cast<int64_t>(p.seed % static_cast<uint64_t>(size));
  const int64_t stride = size / count > 0 ? size / count : 1;

  for (int64_t j = threadIdx.x; j < count; j += blockDim.x) {
    const int64_t pos         = (offset + j * stride) % size;
    leaders[p.slot_begin + j] = members[p.member_begin + pos];
  }
}

/**
 * Emits one (slot, point) pair per assignment slot, at a fixed position so the result does not
 * depend on scheduling. Unused slots get `kInvalidId`, which sorts to the end of the array and
 * is then trimmed. Runs that were not subdivided send all their members to one reserved slot.
 *
 * Each thread owns a member and writes that member's whole `fanout`-wide group, so a warp's store
 * covers `32 * fanout` elements to land 32 of them.
 *
 * The grid is two-dimensional because runs alone do not supply enough blocks: round 0 carves a
 * single run covering the whole dataset, which would use one block. `blockIdx.y` slices a run's
 * members, and the caller adds slices only when the run count cannot fill the device.
 */
__global__ void emit_pairs_kernel(const id_t* __restrict__ members,
                                  const run_plan* __restrict__ plan,
                                  const id_t* __restrict__ sel_slots,
                                  int64_t n_runs,
                                  int64_t fanout,
                                  id_t* __restrict__ keys,
                                  id_t* __restrict__ vals)
{
  const int64_t r = blockIdx.x;
  if (r >= n_runs) { return; }
  const run_plan p    = plan[r];
  const int64_t begin = p.member_begin;
  const int64_t size  = p.member_count;
  const bool split    = p.is_split;
  const id_t own_slot = static_cast<id_t>(p.slot_begin);

  const int64_t slice_stride = static_cast<int64_t>(blockDim.x) * gridDim.y;
  for (int64_t j = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x; j < size;
       j += slice_stride) {
    const int64_t row = begin + j;
    const id_t point  = members[row];
    for (int64_t f = 0; f < fanout; f++) {
      const int64_t out = row * fanout + f;
      keys[out]         = split ? sel_slots[out] : (f == 0 ? own_slot : kInvalidId);
      vals[out]         = point;
    }
  }
}

/**
 * Turns each selected leaf-mate into a pair of records, one per direction.
 *
 * Adding reverse edges makes selection asymmetric which more closely matches real-world dataset
 * conditions.
 */
__global__ void emit_edge_records_kernel(const id_t* __restrict__ members,
                                         const id_t* __restrict__ sel_ids,
                                         const float* __restrict__ sel_dists,
                                         int64_t n_members,
                                         int64_t k,
                                         uint64_t* __restrict__ keys,
                                         id_t* __restrict__ targets)
{
  const int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_members * k) { return; }

  const id_t owner  = members[i / k];
  const id_t target = sel_ids[i];
  const float dist  = sel_dists[i];

  const int64_t fwd = i * 2;
  const int64_t rev = fwd + 1;
  if (target == kInvalidId || target == owner) {
    keys[fwd]    = kInvalidKey;
    keys[rev]    = kInvalidKey;
    targets[fwd] = kInvalidId;
    targets[rev] = kInvalidId;
    return;
  }
  keys[fwd]    = make_sort_key(owner, dist);
  targets[fwd] = target;
  keys[rev]    = make_sort_key(target, dist);
  targets[rev] = owner;
}

/**
 * Merges one batch of an owner's distance-sorted candidate run into its bounded reservoir,
 * one warp per row.
 *
 * Independent of traversal order, what HashPrune computes is
 *
 *   reservoir(p) = the l_max smallest, by distance, of the per-bucket nearest candidates
 *
 * a pure function of the *set* of records owned by p. The input arrives ascending by distance so
 * the first arrivals to the buckets are assigned, collisions can be skipped, and overflows are
 * simply truncated at capacity.
 *
 * That order-independence is what enables batching: held entries merge back in at the low end of
 * the input stream, and truncating to l_max each time loses nothing, since a candidate is only
 * dropped when better ones are present. Ties resolve to the held entry (`<=` in the take-held
 * test) and held entries come from earlier batches, so the result is independent of batch size.
 *
 * There is no separate duplicate-target scan: `h` is a pure function of `(p, t)`, so a repeated
 * target already has its bucket bit set and the hash test rejects it.
 *
 * Both streams are read through a 32-wide warp window. Indexing `acc_dists[row + j]` and friends
 * directly has every lane issue the same address, fetching a 32-byte sector to deliver four or
 * eight bytes, on the loop's dependency chain. Loading 32 consecutive entries coalesced and
 * reading entry `j` back with `__shfl_sync` shortens that chain, which is the only lever this
 * kernel has: it is latency bound, one 32-thread block per row against a 24-block-per-SM cap.
 */
__global__ void hash_prune_merge_kernel(const uint64_t* __restrict__ keys,
                                        const id_t* __restrict__ targets,
                                        const int64_t* __restrict__ row_begin,
                                        const float* __restrict__ sketches,
                                        int64_t n_rows,
                                        int32_t hash_bits,
                                        int64_t l_max,
                                        id_t* __restrict__ acc_ids,
                                        float* __restrict__ acc_dists,
                                        uint16_t* __restrict__ acc_hashes,
                                        uint32_t* __restrict__ acc_counts)
{
  const int64_t p = blockIdx.x;
  if (p >= n_rows) { return; }
  const int32_t lane = static_cast<int32_t>(threadIdx.x);

  const int64_t begin = row_begin[p];
  const int64_t end   = row_begin[p + 1];
  if (begin >= end) { return; }  // this batch brought nothing for this row

  const int64_t row  = p * l_max;
  const int32_t held = static_cast<int32_t>(acc_counts[p]);

  // The inputs are ascending, so if the farthest existing entry is nearer than the batch's nearest
  // candidate, there is no need to merge. This keeps the per-batch cost proportional to the
  // number of records received rather than to the reservoir depth and the batch count.
  if (held >= l_max && !(key_dist(keys[begin]) < acc_dists[row + l_max - 1])) { return; }

  extern __shared__ uint32_t smem[];
  const int32_t n_words = ((1 << hash_bits) + 31) / 32;
  uint32_t* hash_seen   = smem;  // one bit per hash value
  auto* out_ids         = reinterpret_cast<id_t*>(smem + n_words);
  auto* out_dists       = reinterpret_cast<float*>(out_ids + l_max);
  auto* out_hashes      = reinterpret_cast<uint16_t*>(out_dists + l_max);

  for (int32_t i = lane; i < n_words; i += warpSize) {
    hash_seen[i] = 0u;
  }
  __syncwarp();

  const float* p_sketch = sketches + p * hash_bits;
  int32_t count         = 0;
  int32_t j             = 0;      // cursor over the entries the row already holds
  int64_t i             = begin;  // cursor over this batch's run

  // The loaded window of each stream: lane `x` holds the entry at `base + x`. Every read below
  // is guarded by the same bound the unwindowed loads had -- `k < held` against a reservoir of
  // `l_max`, and `k < end` against `end <= records.n_valid` -- so the windows touch nothing the
  // element-at-a-time form did not.
  int32_t held_base  = -1;
  float held_dist    = 0.0f;
  uint32_t held_hash = 0u;
  id_t held_id       = 0u;
  int64_t rec_base   = -1;
  uint64_t rec_key   = 0u;
  id_t rec_target    = 0u;

  while (count < l_max && (j < held || i < end)) {
    if (j < held) {
      const int32_t base = j & ~31;
      if (base != held_base) {
        held_base       = base;
        const int32_t k = base + lane;
        const bool in   = k < held;
        held_dist       = in ? acc_dists[row + k] : 0.0f;
        held_hash       = in ? acc_hashes[row + k] : 0u;
        held_id         = in ? acc_ids[row + k] : kInvalidId;
      }
    }
    if (i < end) {
      const int64_t base = (i - begin) & ~int64_t{31};
      if (base != rec_base) {
        rec_base        = base;
        const int64_t k = begin + base + lane;
        const bool in   = k < end;
        rec_key         = in ? keys[k] : kInvalidKey;
        rec_target      = in ? targets[k] : kInvalidId;
      }
    }
    const float cur_dist = j < held ? __shfl_sync(0xffffffffu, held_dist, j & 31) : 0.0f;
    const uint64_t cur_key =
      i < end ? __shfl_sync(0xffffffffu, rec_key, static_cast<int>((i - begin) & 31)) : 0u;

    const bool take_held = (i >= end) || (j < held && cur_dist <= key_dist(cur_key));

    if (take_held) {
      const uint32_t hash = __shfl_sync(0xffffffffu, held_hash, j & 31);
      const id_t hid      = __shfl_sync(0xffffffffu, held_id, j & 31);
      const uint32_t word = hash >> 5;
      const uint32_t mask = 1u << (hash & 31u);
      j++;
      // First-wins applies to what the row already holds exactly as it does to a new record: a
      // nearer record in the same bucket displaces the held entry rather than joining it. The
      // number of distinct buckets is unchanged by such a swap, so a row's fill still only
      // grows.
      if ((hash_seen[word] & mask) != 0u) { continue; }
      if (lane == 0) {
        hash_seen[word]   = hash_seen[word] | mask;
        out_ids[count]    = hid;
        out_dists[count]  = cur_dist;
        out_hashes[count] = static_cast<uint16_t>(hash);
      }
      __syncwarp();
      count++;
      continue;
    }

    const id_t t  = __shfl_sync(0xffffffffu, rec_target, static_cast<int>((i - begin) & 31));
    const float d = key_dist(cur_key);
    i++;
    if (t == static_cast<id_t>(p)) { continue; }

    // h_p(t): the sign pattern of the residual sketch. Lane j owns bit j.
    const float* t_sketch = sketches + static_cast<int64_t>(t) * hash_bits;
    const bool bit        = lane < hash_bits && (t_sketch[lane] - p_sketch[lane]) > 0.0f;
    const uint32_t hash   = __ballot_sync(0xffffffffu, bit) & ((1u << hash_bits) - 1u);

    const uint32_t word = hash >> 5;
    const uint32_t mask = 1u << (hash & 31u);
    if ((hash_seen[word] & mask) != 0u) { continue; }

    if (lane == 0) {
      hash_seen[word]   = hash_seen[word] | mask;
      out_ids[count]    = t;
      out_dists[count]  = d;
      out_hashes[count] = static_cast<uint16_t>(hash);
    }
    __syncwarp();
    count++;
  }

  for (int32_t x = lane; x < count; x += warpSize) {
    acc_ids[row + x]    = out_ids[x];
    acc_dists[row + x]  = out_dists[x];
    acc_hashes[row + x] = out_hashes[x];
  }
  if (lane == 0) { acc_counts[p] = static_cast<uint32_t>(count); }
}

/**
 * Sparsifies one accumulator row into a graph row using the alpha-occlusion rule.
 *
 * The rule is the alpha-RNG test of the reference implementation: candidate q is dropped once some
 * already-accepted neighbour p* satisfies d(owner, q) > cur_alpha * d(p*, q). Both distances are
 * *squared* L2 and `alpha` is applied unscaled (per the paper, scaling the true alpha to ~1.095).
 *
 * The distinguishing property of DirectEdgePrune (GPiPNN Sec 5.4) is that it recomputes no
 * distances: a candidate can only be occluded by an accepted neighbour that already lists it in
 * its own reservoir. Missing witnesses do not occlude, so the graph is potentially denser than a
 * true RobustPrune would give.
 *
 * Rather than rescan an accepted neighbour's row per candidate, each acceptance does one parallel
 * pass over that row and probes a shared hash table of this row's candidates, turning the cost
 * per row from cubic in the reservoir size into linear. Both knobs on that scan are parameters
 * rather than derived here:
 *
 *   `slots` must be a power of two so the wrap is a mask rather than a division on the dependency
 *   chain between the id load and the probe. Ids are unique, so the slot count changes only the
 *   probe chain length, never what a lookup returns; that is what lets the host size it for
 *   occupancy.
 *
 *   `row_order`, when given, is the order blocks take rows in. Taking rows in leaf order rather
 *   than id order shrinks the set of accumulator rows the resident blocks touch, since a row's
 *   accepted neighbours are its own near neighbours. Every row is still handled by exactly one
 *   block writing only its own graph row, so the permutation cannot change the graph.
 */
__global__ void direct_edge_prune_kernel(const id_t* __restrict__ acc_ids,
                                         const float* __restrict__ acc_dists,
                                         const uint32_t* __restrict__ acc_counts,
                                         const id_t* __restrict__ row_order,
                                         int64_t n_rows,
                                         int64_t l_max,
                                         int32_t slots,
                                         int64_t degree,
                                         float alpha,
                                         id_t* __restrict__ graph)
{
  if (blockIdx.x >= static_cast<uint64_t>(n_rows)) { return; }
  const int64_t p    = row_order == nullptr ? static_cast<int64_t>(blockIdx.x)
                                            : static_cast<int64_t>(row_order[blockIdx.x]);
  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  const int32_t nthr = static_cast<int32_t>(blockDim.x);

  const int32_t c = static_cast<int32_t>(acc_counts[p]);
  // A power of two, so `& slot_mask` is `% slots`. `direct_edge_prune` guarantees it.
  const uint32_t slot_mask = static_cast<uint32_t>(slots) - 1u;

  // The byte-wide array goes last so every 4-byte array stays naturally aligned.
  extern __shared__ char de_smem[];
  id_t* cand_ids     = reinterpret_cast<id_t*>(de_smem);
  float* cand_dists  = reinterpret_cast<float*>(cand_ids + l_max);
  float* occ         = reinterpret_cast<float*>(cand_dists + l_max);
  id_t* table_id     = reinterpret_cast<id_t*>(occ + l_max);
  int32_t* table_idx = reinterpret_cast<int32_t*>(table_id + slots);
  uint8_t* accepted  = reinterpret_cast<uint8_t*>(table_idx + slots);

  for (int32_t i = tid; i < c; i += nthr) {
    cand_ids[i]   = acc_ids[p * l_max + i];
    cand_dists[i] = acc_dists[p * l_max + i];
    occ[i]        = 0.0f;
    accepted[i]   = 0;
  }
  for (int32_t i = tid; i < slots; i += nthr) {
    table_id[i] = kInvalidId;
  }
  __syncthreads();

  // Open-addressed map from candidate id to its position in this row. Ids are unique because
  // HashPrune already deduplicated them, so no slot is ever contested by the same key.
  for (int32_t i = tid; i < c; i += nthr) {
    const id_t key = cand_ids[i];
    int32_t slot   = static_cast<int32_t>((key * 2654435761u) & slot_mask);
    while (atomicCAS(&table_id[slot], kInvalidId, key) != kInvalidId) {
      slot = static_cast<int32_t>(static_cast<uint32_t>(slot + 1) & slot_mask);
    }
    table_idx[slot] = i;
  }

  __shared__ int32_t n_accepted;
  if (tid == 0) { n_accepted = 0; }
  __syncthreads();

  // The ramp: strictest threshold first, so the diverse edges get their slots before the
  // near-duplicates do, growing by this factor between rounds.
  constexpr float kAlphaRampStep = 1.2f;
  for (float cur_alpha = 1.0f; cur_alpha <= alpha && n_accepted < degree;
       cur_alpha *= kAlphaRampStep) {
    for (int32_t i = 0; i < c && n_accepted < degree; i++) {
      // Occluded at this threshold, or already accepted in an earlier round.
      if (occ[i] > cur_alpha) { continue; }
      const id_t p_star = cand_ids[i];
      if (tid == 0) {
        graph[p * degree + n_accepted] = p_star;
        n_accepted++;
        accepted[i] = 1;
      }
      __syncthreads();
      if (n_accepted >= degree) { break; }

      // Everything p* witnesses that this row also holds and has not yet reached is a
      // candidate for occlusion.
      const int32_t c_star = static_cast<int32_t>(acc_counts[p_star]);
      for (int32_t j = tid; j < c_star; j += nthr) {
        const id_t q         = acc_ids[static_cast<int64_t>(p_star) * l_max + j];
        const float d_star_q = acc_dists[static_cast<int64_t>(p_star) * l_max + j];
        int32_t slot         = static_cast<int32_t>((q * 2654435761u) & slot_mask);
        int32_t probes       = 0;
        while (probes < slots && table_id[slot] != kInvalidId) {
          if (table_id[slot] == q) {
            const int32_t li = table_idx[slot];
            // Only candidates not yet reached can still be occluded. p*'s row holds each id
            // once, so no two threads reach the same `li` and the maximum needs no atomic.
            if (li > i && occ[li] <= alpha) {
              // Occlusion factor of q seen from the owner: d(owner, q) / d(p*, q).
              const float f = d_star_q == 0.0f ? kMaskedScore : cand_dists[li] / d_star_q;
              occ[li]       = fmaxf(occ[li], f);
            }
            break;
          }
          slot = static_cast<int32_t>(static_cast<uint32_t>(slot + 1) & slot_mask);
          probes++;
        }
      }
      // Bars re-acceptance by a later ramp round without disturbing the witnessed factors.
      if (tid == 0) { occ[i] = kMaskedScore; }
      __syncthreads();
    }
  }

  // Fill under-full accepted lists with previously occluded candidates in ascending order.
  if (tid == 0) {
    for (int32_t i = 0; i < c && n_accepted < degree; i++) {
      if (accepted[i] != 0) { continue; }
      graph[p * degree + n_accepted] = cand_ids[i];
      n_accepted++;
    }

    auto row_holds = [&](id_t key) {
      int32_t slot   = static_cast<int32_t>((key * 2654435761u) & slot_mask);
      int32_t probes = 0;
      while (probes < slots && table_id[slot] != kInvalidId) {
        if (table_id[slot] == key) { return true; }
        slot = static_cast<int32_t>(static_cast<uint32_t>(slot + 1) & slot_mask);
        probes++;
      }
      return false;
    };

    // CAGRA requires every slot to hold a valid id, so whatever is still empty gets a
    // deterministic ring entry. The loop above exhausts the reservoir, so reaching here means
    // the row held fewer than `degree` candidates and the ids to avoid are exactly those
    // candidates plus `p` itself. Walking the ring past them keeps each filler distinct from
    // the edges already written, and from the earlier fillers because the offset only grows.
    int64_t offset = 1;
    for (int32_t i = n_accepted; i < degree; i++) {
      while (offset < n_rows && row_holds(static_cast<id_t>((p + offset) % n_rows))) {
        offset++;
      }
      // `n_rows > degree` leaves more free ids than slots to fill, so the ring cannot run out.
      // The clamp only keeps a wrap onto `p` from turning a future invariant change into a
      // self-loop.
      if (offset >= n_rows) { offset = n_rows - 1; }
      graph[p * degree + i] = static_cast<id_t>((p + offset) % n_rows);
      offset++;
    }
  }
}

/** Lowest-numbered leaf each point belongs to, one block per leaf. */
__global__ void first_leaf_kernel(const id_t* __restrict__ members,
                                  const int64_t* __restrict__ offsets,
                                  int64_t n_leaves,
                                  uint32_t* __restrict__ label)
{
  const int64_t leaf = blockIdx.x;
  if (leaf >= n_leaves) { return; }
  const int64_t end = offsets[leaf + 1];
  for (int64_t i = offsets[leaf] + threadIdx.x; i < end; i += blockDim.x) {
    atomicMin(&label[members[i]], static_cast<uint32_t>(leaf));
  }
}

}  // namespace
cudaError_t prune_occupancy(int* blocks, size_t smem)
{
  return cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks, direct_edge_prune_kernel, 128, smem);
}

cudaError_t fused_leaf_attributes(cudaFuncAttributes* attr)
{
  return cudaFuncGetAttributes(attr, fused_leaf_topk_kernel<fused_tile_geometry<256>>);
}
cudaError_t widen_keys(const uint32_t* src, uint64_t* dst, int64_t count, cudaStream_t stream)
{
  if (count <= 0) { return cudaSuccess; }
  thrust::copy(rmm::exec_policy_nosync(cuda::stream_ref{stream}), src, src + count, dst);
  return cudaPeekAtLastError();
}

cudaError_t launch_finite_max_abs(
  dim3, dim3, size_t, cudaStream_t stream, const float* data, int64_t n, uint32_t* out_bits)
{
  if (n <= 0) { return cudaSuccess; }
  auto* out_f  = reinterpret_cast<float*>(out_bits);
  size_t bytes = 0;
  auto err =
    cub::DeviceReduce::Reduce(nullptr, bytes, data, out_f, n, finite_max_abs_op{}, 0.0f, stream);
  if (err != cudaSuccess) { return err; }
  rmm::device_buffer temp(bytes, cuda::stream_ref{stream});
  return cub::DeviceReduce::Reduce(
    temp.data(), bytes, data, out_f, n, finite_max_abs_op{}, 0.0f, stream);
}

namespace {
template <typename T>
cudaError_t count_equal_impl(
  cudaStream_t stream, const T* data, int64_t n, T target, unsigned long long* out)
{
  if (n <= 0) { return cudaSuccess; }
  auto it      = cuda::transform_iterator(data, equal_to_ull_op<T>{target});
  size_t bytes = 0;
  auto err     = cub::DeviceReduce::Sum(nullptr, bytes, it, out, n, stream);
  if (err != cudaSuccess) { return err; }
  rmm::device_buffer temp(bytes, cuda::stream_ref{stream});
  return cub::DeviceReduce::Sum(temp.data(), bytes, it, out, n, stream);
}

template <typename T>
cudaError_t cast_to_half_impl(
  cudaStream_t stream, const T* src, half* dst, int64_t n, float scale, int* overflowed)
{
  if (n <= 0) { return cudaSuccess; }
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                    src,
                    src + n,
                    dst,
                    cast_to_half_op<T>{scale, overflowed});
  return cudaPeekAtLastError();
}

template <typename KeyT>
cudaError_t lower_bound_shifted_impl(cudaStream_t stream,
                                     const KeyT* sorted_keys,
                                     int64_t n_valid,
                                     int64_t n_queries,
                                     int shift,
                                     int64_t* out_pos)
{
  if (n_queries <= 0) { return cudaSuccess; }
  auto q_begin =
    cuda::transform_iterator(cuda::counting_iterator<int64_t>{0}, shift_query_op<KeyT>{shift});
  thrust::lower_bound(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                      sorted_keys,
                      sorted_keys + n_valid,
                      q_begin,
                      q_begin + n_queries,
                      out_pos);
  return cudaPeekAtLastError();
}
}  // namespace

cudaError_t launch_count_equal(dim3,
                               dim3,
                               size_t,
                               cudaStream_t stream,
                               const uint32_t* data,
                               int64_t n,
                               uint32_t target,
                               unsigned long long* out)
{
  return count_equal_impl(stream, data, n, target, out);
}

cudaError_t launch_count_equal(dim3,
                               dim3,
                               size_t,
                               cudaStream_t stream,
                               const uint64_t* data,
                               int64_t n,
                               uint64_t target,
                               unsigned long long* out)
{
  return count_equal_impl(stream, data, n, target, out);
}

cudaError_t launch_cast_to_half(dim3,
                                dim3,
                                size_t,
                                cudaStream_t stream,
                                const float* src,
                                half* dst,
                                int64_t n,
                                float scale,
                                int* overflowed)
{
  return cast_to_half_impl(stream, src, dst, n, scale, overflowed);
}

cudaError_t launch_cast_to_half(dim3,
                                dim3,
                                size_t,
                                cudaStream_t stream,
                                const half* src,
                                half* dst,
                                int64_t n,
                                float scale,
                                int* overflowed)
{
  return cast_to_half_impl(stream, src, dst, n, scale, overflowed);
}

cudaError_t launch_cast_to_half(dim3,
                                dim3,
                                size_t,
                                cudaStream_t stream,
                                const uint8_t* src,
                                half* dst,
                                int64_t n,
                                float scale,
                                int* overflowed)
{
  return cast_to_half_impl(stream, src, dst, n, scale, overflowed);
}

cudaError_t launch_cast_to_half(dim3,
                                dim3,
                                size_t,
                                cudaStream_t stream,
                                const int8_t* src,
                                half* dst,
                                int64_t n,
                                float scale,
                                int* overflowed)
{
  return cast_to_half_impl(stream, src, dst, n, scale, overflowed);
}

cudaError_t launch_fill_value(
  dim3, dim3, size_t, cudaStream_t stream, uint32_t* dst, int64_t n, uint32_t val)
{
  if (n <= 0) { return cudaSuccess; }
  thrust::fill_n(rmm::exec_policy_nosync(cuda::stream_ref{stream}), dst, n, val);
  return cudaPeekAtLastError();
}

cudaError_t launch_iota_u32(dim3, dim3, size_t, cudaStream_t stream, id_t* dst, int64_t n)
{
  if (n <= 0) { return cudaSuccess; }
  thrust::sequence(rmm::exec_policy_nosync(cuda::stream_ref{stream}), dst, dst + n, id_t{0});
  return cudaPeekAtLastError();
}

cudaError_t launch_lower_bound_shifted(dim3,
                                       dim3,
                                       size_t,
                                       cudaStream_t stream,
                                       const uint32_t* sorted_keys,
                                       int64_t n_valid,
                                       int64_t n_queries,
                                       int shift,
                                       int64_t* out_pos)
{
  return lower_bound_shifted_impl(stream, sorted_keys, n_valid, n_queries, shift, out_pos);
}

cudaError_t launch_lower_bound_shifted(dim3,
                                       dim3,
                                       size_t,
                                       cudaStream_t stream,
                                       const uint64_t* sorted_keys,
                                       int64_t n_valid,
                                       int64_t n_queries,
                                       int shift,
                                       int64_t* out_pos)
{
  return lower_bound_shifted_impl(stream, sorted_keys, n_valid, n_queries, shift, out_pos);
}

cudaError_t launch_normalize_rows_to_half(dim3 grid,
                                          dim3 block,
                                          size_t smem,
                                          cudaStream_t stream,
                                          const float* src,
                                          half* dst,
                                          int64_t n_rows,
                                          int64_t dim)
{
  normalize_rows_to_half_kernel<float, 256><<<grid, block, smem, stream>>>(src, dst, n_rows, dim);
  return cudaPeekAtLastError();
}

cudaError_t launch_normalize_rows_to_half(dim3 grid,
                                          dim3 block,
                                          size_t smem,
                                          cudaStream_t stream,
                                          const half* src,
                                          half* dst,
                                          int64_t n_rows,
                                          int64_t dim)
{
  normalize_rows_to_half_kernel<half, 256><<<grid, block, smem, stream>>>(src, dst, n_rows, dim);
  return cudaPeekAtLastError();
}

cudaError_t launch_normalize_rows_to_half(dim3 grid,
                                          dim3 block,
                                          size_t smem,
                                          cudaStream_t stream,
                                          const uint8_t* src,
                                          half* dst,
                                          int64_t n_rows,
                                          int64_t dim)
{
  normalize_rows_to_half_kernel<uint8_t, 256><<<grid, block, smem, stream>>>(src, dst, n_rows, dim);
  return cudaPeekAtLastError();
}

cudaError_t launch_normalize_rows_to_half(dim3 grid,
                                          dim3 block,
                                          size_t smem,
                                          cudaStream_t stream,
                                          const int8_t* src,
                                          half* dst,
                                          int64_t n_rows,
                                          int64_t dim)
{
  normalize_rows_to_half_kernel<int8_t, 256><<<grid, block, smem, stream>>>(src, dst, n_rows, dim);
  return cudaPeekAtLastError();
}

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
                                   id_t* out_cand_slots)
{
  auto dispatch = [&](auto tag) {
    using geom  = fused_tile_geometry<decltype(tag)::value>;
    auto status = cudaFuncSetAttribute(fused_leaf_topk_kernel<geom>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       static_cast<int>(smem));
    if (status != cudaSuccess) { return status; }
    fused_leaf_topk_kernel<geom><<<grid, block, smem, stream>>>(dataset,
                                                                norms,
                                                                query_ids,
                                                                cand_ids,
                                                                segs,
                                                                tiles,
                                                                dim,
                                                                exclude_self,
                                                                k,
                                                                out_ids,
                                                                out_dists,
                                                                out_cand_slots);
    return cudaPeekAtLastError();
  };
  return tile_m == 256 ? dispatch(std::integral_constant<int, 256>{})
                       : dispatch(std::integral_constant<int, 128>{});
}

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
                                 half* slab)
{
  gather_padded_kernel<<<grid, block, smem, stream>>>(
    dataset, ids, segs, use_query_side, pad, dim, slab);
  return cudaPeekAtLastError();
}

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
                                     uint4* slab)
{
  gather_padded_vec_kernel<<<grid, block, smem, stream>>>(
    dataset, ids, segs, use_query_side, pad, vecs_per_row, n_slab_rows, slab);
  return cudaPeekAtLastError();
}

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
                              id_t* out_cand_slots)
{
  switch (max_k) {
    case 4:
      fused_topk_kernel<4><<<grid, block, smem, stream>>>(dots,
                                                          norms,
                                                          query_ids,
                                                          cand_ids,
                                                          segs,
                                                          rows,
                                                          query_pad,
                                                          cand_pad,
                                                          exclude_self,
                                                          k,
                                                          out_ids,
                                                          out_dists,
                                                          out_cand_slots);
      break;
    case 16:
      fused_topk_kernel<16><<<grid, block, smem, stream>>>(dots,
                                                           norms,
                                                           query_ids,
                                                           cand_ids,
                                                           segs,
                                                           rows,
                                                           query_pad,
                                                           cand_pad,
                                                           exclude_self,
                                                           k,
                                                           out_ids,
                                                           out_dists,
                                                           out_cand_slots);
      break;
    case 32:
      fused_topk_kernel<32><<<grid, block, smem, stream>>>(dots,
                                                           norms,
                                                           query_ids,
                                                           cand_ids,
                                                           segs,
                                                           rows,
                                                           query_pad,
                                                           cand_pad,
                                                           exclude_self,
                                                           k,
                                                           out_ids,
                                                           out_dists,
                                                           out_cand_slots);
      break;
    default: return cudaErrorInvalidConfiguration;
  }
  return cudaPeekAtLastError();
}

cudaError_t launch_sample_leaders(dim3 grid,
                                  dim3 block,
                                  size_t smem,
                                  cudaStream_t stream,
                                  const id_t* members,
                                  const run_plan* plan,
                                  int64_t n_runs,
                                  id_t* leaders)
{
  sample_leaders_kernel<<<grid, block, smem, stream>>>(members, plan, n_runs, leaders);
  return cudaPeekAtLastError();
}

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
                              id_t* vals)
{
  emit_pairs_kernel<<<grid, block, smem, stream>>>(
    members, plan, sel_slots, n_runs, fanout, keys, vals);
  return cudaPeekAtLastError();
}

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
                                     id_t* targets)
{
  emit_edge_records_kernel<<<grid, block, smem, stream>>>(
    members, sel_ids, sel_dists, n_members, k, keys, targets);
  return cudaPeekAtLastError();
}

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
                                    uint32_t* acc_counts)
{
  hash_prune_merge_kernel<<<grid, block, smem, stream>>>(keys,
                                                         targets,
                                                         row_begin,
                                                         sketches,
                                                         n_rows,
                                                         hash_bits,
                                                         l_max,
                                                         acc_ids,
                                                         acc_dists,
                                                         acc_hashes,
                                                         acc_counts);
  return cudaPeekAtLastError();
}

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
                                     id_t* graph)
{
  direct_edge_prune_kernel<<<grid, block, smem, stream>>>(
    acc_ids, acc_dists, acc_counts, row_order, n_rows, l_max, slots, degree, alpha, graph);
  return cudaPeekAtLastError();
}

cudaError_t launch_first_leaf(dim3 grid,
                              dim3 block,
                              size_t smem,
                              cudaStream_t stream,
                              const id_t* members,
                              const int64_t* offsets,
                              int64_t n_leaves,
                              uint32_t* label)
{
  first_leaf_kernel<<<grid, block, smem, stream>>>(members, offsets, n_leaves, label);
  return cudaPeekAtLastError();
}

}  // namespace cuvs::neighbors::experimental::gpipnn::build_detail
