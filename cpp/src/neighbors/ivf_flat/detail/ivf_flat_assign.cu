/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "ivf_flat_assign.hpp"

#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cublas_handle.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/util_type.cuh>
#include <cublas_v2.h>
#include <cuda/functional>
#include <cuda/stream_ref>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <vector>

namespace cuvs::neighbors::ivf_flat::detail {

namespace {

using KV = cub::KeyValuePair<int, float>;

// Row-major, list-major TF32 copy of the lists of an ivf_flat index, as the cuBLAS GEMM loop reads
// them (the fallback for GPUs the fused kernel does not support).
struct index {
  explicit index(raft::resources const& res)
    : perm_centroids(raft::make_device_matrix<float, int64_t>(res, 0, 0)),
      perm_bias(raft::make_device_vector<float, int64_t>(res, 0))
  {
  }
  uint32_t n_centroids = 0;
  uint32_t dim         = 0;
  uint32_t n_lists     = 0;
  uint32_t tile_align  = 0;  // list row counts are padded to a multiple of this for the GEMMs
  bool l2              = false;
  raft::device_matrix<float, int64_t, raft::row_major> perm_centroids;  // list-major, TF32
  raft::device_vector<float, int64_t> perm_bias;                        // |c|^2/2 (L2), else empty
  std::vector<int32_t> list_offset;                                     // first row of each list
  std::vector<int32_t> list_size;
};

struct ArgMaxOp {
  __device__ KV operator()(const KV& a, const KV& b) const
  {
    return (b.value > a.value || (b.value == a.value && b.key < a.key)) ? b : a;
  }
};

constexpr int kBlock = 256;

// score(r, c) = scores[r * stride + c] - (bias ? bias[c] : 0). One block per row; writes the
// winner (its column, which is its row in the list) of pair `pairs[row]`.
__global__ void argmax_scatter_kernel(const float* scores,
                                      int cols,
                                      int stride,
                                      const float* bias,
                                      const int* pairs,
                                      float* res_score,
                                      int* res_id)
{
  const float* row = scores + (size_t)blockIdx.x * stride;
  KV loc(0, -INFINITY);
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    float v = row[c] - (bias ? bias[c] : 0.f);
    if (v > loc.value) loc = KV(c, v);
  }
  using BR = cub::BlockReduce<KV, kBlock>;
  __shared__ typename BR::TempStorage t;
  KV r = BR(t).Reduce(loc, ArgMaxOp());
  if (threadIdx.x == 0) {
    int slot        = pairs[blockIdx.x];
    res_score[slot] = r.value;
    res_id[slot]    = r.key;
  }
}

// Each row's `p` best columns (after the bias), best first.
__global__ void top_p_kernel(
  const float* scores, int cols, int stride, const float* bias, int p, int* out)
{
  extern __shared__ float row[];
  for (int c = threadIdx.x; c < cols; c += blockDim.x)
    row[c] = scores[(size_t)blockIdx.x * stride + c] - (bias ? bias[c] : 0.f);
  __syncthreads();
  using BR = cub::BlockReduce<KV, kBlock>;
  __shared__ typename BR::TempStorage t;
  for (int j = 0; j < p; j++) {
    KV loc(0, -INFINITY);
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
      if (row[c] > loc.value) loc = KV(c, row[c]);
    KV r = BR(t).Reduce(loc, ArgMaxOp());
    if (threadIdx.x == 0) {
      out[(size_t)blockIdx.x * p + j] = r.key;
      row[r.key]                      = -INFINITY;
    }
    __syncthreads();
  }
}

// `cudaFuncAttributeMaxDynamicSharedMemorySize` of `top_p_kernel` is set per device, and it is only
// ever raised: a concurrent launch that needs less can then never see a value below its own
// requirement. The high-water mark is therefore tracked per device.
//
// This follows `safely_launch_kernel_with_smem_size` (neighbors/detail/smem_utils.cuh), keyed by
// device instead of by kernel type: a lock-free fast path reads the device's high-water mark with
// acquire semantics, and only growth takes the lock. The attribute is set before the mark is
// published with release semantics, so a launch that sees `mark >= smem_bytes` also sees the
// attribute. Setting it under the lock keeps one thread's smaller value from overwriting another's
// larger one.
static void ensure_top_p_smem(size_t smem_bytes)
{
  // One entry per visible device, sized once (the initialization of a function-local static is
  // thread-safe, and the visible device set is fixed). Atomics cannot be moved, so the vector is
  // never resized.
  static const auto n_devices = [] {
    int n = 0;
    RAFT_CUDA_TRY(cudaGetDeviceCount(&n));
    return static_cast<size_t>(n);
  }();
  static std::vector<std::atomic<uint32_t>> high_water(n_devices);  // zero-initialized
  static std::mutex mutex;
  int device = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&device));
  RAFT_EXPECTS(
    device >= 0 && static_cast<size_t>(device) < n_devices, "unexpected device ordinal %d", device);
  const auto need = static_cast<uint32_t>(smem_bytes);
  if (need <= high_water[device].load(std::memory_order_acquire)) { return; }
  std::lock_guard<std::mutex> guard(mutex);
  // Re-check under the lock: the decision above can be stale.
  if (need > high_water[device].load(std::memory_order_relaxed)) {
    RAFT_CUDA_TRY(cudaFuncSetAttribute(
      top_p_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(need)));
    high_water[device].store(need, std::memory_order_release);
  }
}

// Dynamic shared memory that `top_p_kernel` needs for `n_lists` lists (one row of float scores).
static size_t top_p_smem_bytes(int n_lists) { return static_cast<size_t>(n_lists) * sizeof(float); }

// Static shared memory of `top_p_kernel` (the CUB reduction storage). It counts against the same
// per-block limit as the dynamic part.
static size_t top_p_static_smem_bytes()
{
  cudaFuncAttributes attr{};
  RAFT_CUDA_TRY(cudaFuncGetAttributes(&attr, top_p_kernel));
  return attr.sharedSizeBytes;
}

// Static plus dynamic shared memory of one `top_p_kernel` block. Beyond the default 48 KiB the
// launch needs an opt-in (see `assign_impl`).
static size_t top_p_total_smem_bytes(int n_lists)
{
  return top_p_static_smem_bytes() + top_p_smem_bytes(n_lists);
}

// Rejects a number of non-empty lists that the device cannot score per query, before any routing
// table is uploaded. The index lives on the device that runs assign.
static void check_top_p_fits(int n_lists)
{
  const size_t bytes = top_p_total_smem_bytes(n_lists);
  if (bytes > 48 * 1024) {
    int dev = 0, smem_optin = 0;
    RAFT_CUDA_TRY(cudaGetDevice(&dev));
    RAFT_CUDA_TRY(
      cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    RAFT_EXPECTS(bytes <= static_cast<size_t>(smem_optin),
                 "%d lists is more than the device can score per query (at most %zu); use fewer "
                 "lists (n_lists)",
                 n_lists,
                 (static_cast<size_t>(smem_optin) - top_p_static_smem_bytes()) / sizeof(float));
  }
}

__global__ void init_pairs_kernel(const int* lists, int n, int* keys, int* vals)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    keys[i] = lists[i];
    vals[i] = i;
  }
}

__global__ void count_keys_kernel(const int* keys, int n, int* counts)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(counts + keys[i], 1);
}

// Pair `sorted_vals[off + r]` is (query * p + probe); copy that query's row into out[r].
__global__ void gather_queries_kernel(
  const float* q, int dim, const int* sorted_vals, int off, int p, float* out)
{
  int query         = sorted_vals[off + blockIdx.x] / p;
  const float4* src = reinterpret_cast<const float4*>(q + (size_t)query * dim);
  float4* dst       = reinterpret_cast<float4*>(out + (size_t)blockIdx.x * dim);
  for (int c = threadIdx.x; c < dim / 4; c += blockDim.x)
    dst[c] = src[c];
}

// Each query's best candidate among its `p` probed lists: the list (as numbered by the kept
// lists) and the row in it. A query without a finite score takes row 0 of its first probe.
__global__ void merge_winner_kernel(const float* res_score,
                                    const int* res_id,
                                    const int* probes,
                                    int p,
                                    int nq,
                                    int* win_list,
                                    int* win_pos)
{
  int q = blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= nq) return;
  float best = -INFINITY;
  int list   = probes[(size_t)q * p];
  int pos    = 0;
  for (int j = 0; j < p; j++) {
    float s = res_score[(size_t)q * p + j];
    if (s > best) {
      best = s;
      list = probes[(size_t)q * p + j];
      pos  = res_id[(size_t)q * p + j];
    }
  }
  win_list[q] = list;
  win_pos[q]  = pos;
}

// Row r of x scaled to unit norm (a zero row is left alone). The row is first divided by its
// largest magnitude, so squaring cannot overflow (or underflow to zero) for very large (or small)
// values.
__global__ void normalize_rows_kernel(float* x, int dim)
{
  float* row = x + (size_t)blockIdx.x * dim;
  using BR   = cub::BlockReduce<float, kBlock>;
  __shared__ typename BR::TempStorage tm;
  __shared__ typename BR::TempStorage t;
  __shared__ float scale, rsq;
  float m = 0;
  for (int c = threadIdx.x; c < dim; c += blockDim.x)
    m = fmaxf(m, fabsf(row[c]));
  float mx = BR(tm).Reduce(m, cuda::maximum<>());
  if (threadIdx.x == 0) scale = (mx > 0 && isfinite(mx)) ? mx : 1.0f;
  __syncthreads();
  float s = 0;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    const float v = row[c] / scale;
    s += v * v;
  }
  float tot = BR(t).Sum(s);
  if (threadIdx.x == 0) {
    if (tot > 0 && isfinite(tot)) {
      rsq = rsqrtf(tot);
    } else {
      rsq   = 1.0f;  // zero or non-finite row: leave it unscaled
      scale = 1.0f;
    }
  }
  __syncthreads();
  // (x / scale) * rsq, not x * (rsq / scale): 1 / scale overflows for subnormal scales.
  for (int c = threadIdx.x; c < dim; c += blockDim.x)
    row[c] = (row[c] / scale) * rsq;
}

__global__ void half_sq_norm_kernel(const float* x, int dim, float* out)
{
  const float* row = x + (size_t)blockIdx.x * dim;
  float s          = 0;
  for (int c = threadIdx.x; c < dim; c += blockDim.x)
    s += row[c] * row[c];
  using BR = cub::BlockReduce<float, kBlock>;
  __shared__ typename BR::TempStorage t;
  float tot = BR(t).Sum(s);
  if (threadIdx.x == 0) out[blockIdx.x] = 0.5f * tot;
}

// C (column-major [n, m], leading dimension ldc) = A^T B for row-major A [n, dim] and
// B [m, dim]; i.e. row-major C[m, n] = B A^T. TF32 tensor cores, fp32 accumulate.
void gemm_tf32(raft::resources const& res,
               int n,
               int m,
               int dim,
               const float* A,
               const float* B,
               float* C,
               int ldc)
{
  const float one = 1.f, zero = 0.f;
  cublasHandle_t h = raft::resource::get_cublas_handle(res);
  RAFT_CUBLAS_TRY(cublasSetStream(h, raft::resource::get_cuda_stream(res).get()));
  RAFT_CUBLAS_TRY(cublasGemmEx(h,
                               CUBLAS_OP_T,
                               CUBLAS_OP_N,
                               n,
                               m,
                               dim,
                               &one,
                               A,
                               CUDA_R_32F,
                               dim,
                               B,
                               CUDA_R_32F,
                               dim,
                               &zero,
                               C,
                               CUDA_R_32F,
                               ldc,
                               CUBLAS_COMPUTE_32F_FAST_TF32,
                               CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

inline int round_up(int x, int a) { return (x + a - 1) / a * a; }

// Default number of probed lists when the caller does not choose. A rule of thumb, not an accuracy
// guarantee: with about sqrt(K) lists, 16 probes matched the exhaustive assignment on at least 99%
// of the vectors for 4096 to 131072 centroids on every dataset measured (dimensions 96 to 2048).
constexpr int kDefaultProbes = 16;

inline int resolve_n_probes(uint32_t requested, int n_lists)
{
  const int p = requested != 0
                  ? static_cast<int>(std::min<uint32_t>(requested, static_cast<uint32_t>(n_lists)))
                  : kDefaultProbes;
  return std::clamp(p, 1, n_lists);
}

// ---------------------------------------------------------------------------------------------
// Fused assignment: one persistent kernel replaces the per-list gather + GEMM + argmax launches.
//
// Work items are (list, tile of 128 queries) in order of decreasing list size, claimed through an
// atomic counter. An item streams its queries (gathered through cp.async, no copy) against the
// list's centroids with TF32 tensor-core MMAs and keeps a running argmax, so no score matrix is
// materialized. The centroid tile covers `BN` columns (a whole list in one pass when it fits), so
// the query tile is read from memory once per list instead of once per 64 centroids; this is what
// makes the kernel compute-bound instead of memory-bound.
// ---------------------------------------------------------------------------------------------
constexpr int kFusedBM      = 128;  // queries per tile
constexpr int kFusedBK      = 32;   // k extent of a pipeline stage
constexpr int kFusedStages  = 3;
constexpr int kFusedLds     = kFusedBK + 4;  // padded shared-memory row, avoids bank conflicts
constexpr int kFusedThreads = 256;           // 8 warps: kFusedWM x kFusedWN
[[maybe_unused]] constexpr int kFusedWM = 2;
constexpr int kFusedWN                  = 4;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define CUVS_IVF_ASSIGN_FUSED_ARCH 1
#endif

[[maybe_unused]] __device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool pred)
{
#ifdef CUVS_IVF_ASSIGN_FUSED_ARCH
  unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  int sz     = pred ? 16 : 0;  // 0 bytes: zero-fill
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(sz));
#endif
}

[[maybe_unused]] __device__ __forceinline__ void cp_commit()
{
#ifdef CUVS_IVF_ASSIGN_FUSED_ARCH
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_wait()
{
#ifdef CUVS_IVF_ASSIGN_FUSED_ARCH
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

// Round to nearest (ties away from zero), the rounding cuBLAS applies for TF32 inputs.
[[maybe_unused]] __device__ __forceinline__ unsigned to_tf32_rna(float x)
{
  unsigned r = 0;
#ifdef CUVS_IVF_ASSIGN_FUSED_ARCH
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
#endif
  return r;
}

[[maybe_unused]] __device__ __forceinline__ void mma_tf32(float* c,
                                                          const unsigned* a,
                                                          const unsigned* b)
{
#ifdef CUVS_IVF_ASSIGN_FUSED_ARCH
  asm volatile(
    "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
    "{%0,%1,%2,%3};\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

// Rounds x to TF32 in place (the centroids are rounded once at build so the fused kernel can feed
// them to the tensor cores without converting).
// dst row p = src row perm[p], for p < n_rows. One block per row; dim is a multiple of 4, so rows
// are 16-byte aligned and are moved as float4.
__global__ void gather_rows_kernel(
  const float* src, const int32_t* perm, float* dst, int64_t n_rows, int dim)
{
  const int64_t p = blockIdx.x;
  if (p >= n_rows) return;
  const auto* s = reinterpret_cast<const float4*>(src + static_cast<size_t>(perm[p]) * dim);
  auto* d       = reinterpret_cast<float4*>(dst + static_cast<size_t>(p) * dim);
  for (int c = threadIdx.x; c < dim / 4; c += blockDim.x)
    d[c] = s[c];
}

__global__ void round_tf32_kernel(float* x, size_t n)
{
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
       i += (size_t)gridDim.x * blockDim.x) {
    uint32_t u = __float_as_uint(x[i]);
    u          = (u + 0x1000u) & 0xFFFFE000u;
    x[i]       = __uint_as_float(u);
  }
}

// Marks every (query, probe) result as "no candidate" so lists without centroids cannot win.
__global__ void init_results_kernel(float* res_score, int* res_id, int64_t n)
{
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i < n) {
    res_score[i] = -INFINITY;
    res_id[i]    = 0;
  }
}

// From the per-list pair counts: pair offsets by list id, and the prefix sum of the number of
// 128-query tiles over the lists in `order` (widest first); also resets the work counter.
__global__ void build_work_table_kernel(const int* __restrict__ pair_counts,
                                        const int* __restrict__ list_size,
                                        const int* __restrict__ order,
                                        int n_lists,
                                        int* __restrict__ pair_offset,
                                        int* __restrict__ tile_prefix,
                                        int* __restrict__ counter)
{
  using BS = cub::BlockScan<int, 256>;
  __shared__ typename BS::TempStorage tmp;
  int carry_pairs = 0, carry_tiles = 0;
  for (int base = 0; base < n_lists; base += 256) {
    const int i = base + threadIdx.x;
    int c       = i < n_lists ? pair_counts[i] : 0, ex, tot;
    BS(tmp).ExclusiveSum(c, ex, tot);
    if (i < n_lists) pair_offset[i] = carry_pairs + ex;
    carry_pairs += tot;
    __syncthreads();
    int t = 0;
    if (i < n_lists) {
      const int m = order[i];
      t = list_size[m] > 0 ? pair_counts[m] / kFusedBM + (pair_counts[m] % kFusedBM != 0) : 0;
    }
    BS(tmp).ExclusiveSum(t, ex, tot);
    if (i < n_lists) tile_prefix[i] = carry_tiles + ex;
    carry_tiles += tot;
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    tile_prefix[n_lists] = carry_tiles;
    *counter             = 0;
  }
}

struct fused_args {
  const float* queries;
  int dim;
  int n_probes;
  const int* sorted_pairs;  // (query * n_probes + probe), bucketed by list
  const int* list_size;     // centroids per list
  const int* pair_offset;   // first pair of each list in `sorted_pairs`
  const int* pair_count;    // pairs (probing queries) per list
  int* counter;             // work counter
  float* res_score;         // [n_queries * n_probes] best score per (query, probe)
  int* res_id;              // its row in the list
  const int* order;         // lists by decreasing size
  const int* tile_prefix;   // tiles of the lists in `order`, prefix sum
  int n_lists;
  // The lists of a regular ivf_flat index, read in place.
  const float* const* list_data;  // [n_lists] interleaved data of each list
  const float* norms;             // per-row L2 half norm or cosine inverse norm (see `mode`)
  const int* norm_off;            // [n_lists] first entry of each list in `norms`
  int mode;                       // 0: plain dot product, 1: L2 (subtract norm), 2: cosine
};

template <int BN>
constexpr size_t fused_smem_bytes()
{
  return ((size_t)kFusedStages * (kFusedBM + BN) * kFusedLds + 2 * (size_t)kFusedWN * kFusedBM) *
         sizeof(float);
}

// Reads the interleaved lists of an ivf_flat index in place (groups of 32 rows; within a group,
// chunks of 4 consecutive components of the 32 rows follow each other).
template <int BN>
__global__ void __launch_bounds__(kFusedThreads, 1) fused_assign_kernel(fused_args a)
{
#ifdef CUVS_IVF_ASSIGN_FUSED_ARCH
  constexpr int BM = kFusedBM, BK = kFusedBK, ST = kFusedStages, LDS = kFusedLds;
  constexpr int WM = kFusedWM, WN = kFusedWN;
  constexpr int MI  = BM / (16 * WM);
  constexpr int NI  = BN / (8 * WN);
  constexpr int NBL = BN / 32;  // centroid rows each thread loads per stage
  extern __shared__ __align__(16) float smem[];
  float* sA  = smem;                // [ST][BM][LDS]
  float* sB  = sA + ST * BM * LDS;  // [ST][BN][LDS]
  float* sRs = sB + ST * BN * LDS;  // [WN][BM]
  int* sRi   = reinterpret_cast<int*>(sRs + WN * BM);
  __shared__ int s_list, s_tile;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp % WM, wn = warp / WM;
  const int g = lane >> 2, t = lane & 3;
  const int dim = a.dim, P = a.n_probes;
  const int KT = (dim + BK - 1) / BK;  // the last stage is zero-filled past dim (dim % 4 == 0)
  for (;;) {
    if (tid == 0) {
      const int it = atomicAdd(a.counter, 1);
      int mm = -1, tt = 0;
      if (it < a.tile_prefix[a.n_lists]) {
        int lo = 0, hi = a.n_lists;  // tile_prefix[lo] <= it < tile_prefix[hi]
        while (hi - lo > 1) {
          const int mid = (lo + hi) >> 1;
          if (a.tile_prefix[mid] <= it)
            lo = mid;
          else
            hi = mid;
        }
        mm = a.order[lo];
        tt = it - a.tile_prefix[lo];
      }
      s_list = mm;
      s_tile = tt;
    }
    __syncthreads();
    const int m = s_list, tile = s_tile;
    __syncthreads();
    if (m < 0) break;
    const int n         = a.list_size[m];
    const int row0      = tile * BM;
    const int nrows     = min(BM, a.pair_count[m] - row0);
    const int base_pair = a.pair_offset[m] + row0;
    const float* bbase  = a.list_data[m];
    const float* arow[4];
    bool aok[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int r = (tid >> 3) + 32 * i;
      aok[i]      = r < nrows;
      arow[i] = aok[i] ? a.queries + (size_t)(a.sorted_pairs[base_pair + r] / P) * dim : a.queries;
    }
    float bs[MI][2];
    int bi[MI][2];
#pragma unroll
    for (int x = 0; x < MI; x++)
#pragma unroll
      for (int y = 0; y < 2; y++) {
        bs[x][y] = -INFINITY;
        bi[x][y] = 0;
      }

    const int ntiles = (n + BN - 1) / BN;
    for (int nt = 0; nt < ntiles; nt++) {
      float acc[MI][NI][4];
#pragma unroll
      for (int x = 0; x < MI; x++)
#pragma unroll
        for (int y = 0; y < NI; y++)
#pragma unroll
          for (int z = 0; z < 4; z++)
            acc[x][y][z] = 0.f;
      const float* nrm = a.norms + a.norm_off[m];
      const int nmode  = a.mode;
      const float* brow[NBL];
      bool bok[NBL];
#pragma unroll
      for (int i = 0; i < NBL; i++) {
        // Thread -> (row, k chunk): 8 lanes per row, 4 rows per warp. Chunk c of row r lives at
        // c*128 + r*4 floats within its group of 32 rows.
        const int col = nt * BN + 32 * i + (tid >> 3);
        bok[i]        = col < n;
        brow[i] = bok[i] ? bbase + (size_t)(nt * (BN / 32) + i) * 32 * dim + (tid >> 3) * 4 : bbase;
      }
      auto load_stage = [&](int stage, int kt) {
        const int kc = kt * BK + (tid & 7) * 4;
        // The last stage may extend past dim: those chunks are zero-filled, which adds nothing to
        // the dot products. dim % 4 == 0, so a chunk is either inside the row or entirely outside.
        const bool kok = kc < dim;
        const int koff = kok ? kc : 0;
#pragma unroll
        for (int i = 0; i < 4; i++)
          cp_async16(&sA[(stage * BM + (tid >> 3) + 32 * i) * LDS + (tid & 7) * 4],
                     arow[i] + koff,
                     aok[i] && kok);
        const int coff = kok ? kc * 32 : 0;  // chunk kc/4, 128 floats per chunk
#pragma unroll
        for (int i = 0; i < NBL; i++)
          cp_async16(&sB[(stage * BN + (tid >> 3) + 32 * i) * LDS + (tid & 7) * 4],
                     brow[i] + coff,
                     bok[i] && kok);
      };
      // A warp whose whole column range lies past the end of the list skips its MMAs.
      const bool warp_active = nt * BN + wn * (NI * 8) < n;
#pragma unroll
      for (int s = 0; s < ST - 1; s++) {
        if (s < KT) load_stage(s, s);
        cp_commit();
      }
      for (int kt = 0; kt < KT; kt++) {
        cp_wait<ST - 2>();
        __syncthreads();
        const int nk = kt + ST - 1;
        if (nk < KT) load_stage(nk % ST, nk);
        cp_commit();
        if (warp_active) {
          const float* A = sA + (kt % ST) * BM * LDS;
          const float* B = sB + (kt % ST) * BN * LDS;
#pragma unroll
          for (int kk = 0; kk < BK / 8; kk++) {
            unsigned af[MI][4], bf[NI][2];
#pragma unroll
            for (int mi = 0; mi < MI; mi++) {
              const int r = wm * (MI * 16) + mi * 16 + g;
              af[mi][0]   = to_tf32_rna(A[r * LDS + kk * 8 + t]);
              af[mi][1]   = to_tf32_rna(A[(r + 8) * LDS + kk * 8 + t]);
              af[mi][2]   = to_tf32_rna(A[r * LDS + kk * 8 + t + 4]);
              af[mi][3]   = to_tf32_rna(A[(r + 8) * LDS + kk * 8 + t + 4]);
            }
#pragma unroll
            for (int ni = 0; ni < NI; ni++) {
              const int nn = wn * (NI * 8) + ni * 8 + g;
              // raw fp32 lists: round here, the same rounding the norms were computed from
              bf[ni][0] = to_tf32_rna(B[nn * LDS + kk * 8 + t]);
              bf[ni][1] = to_tf32_rna(B[nn * LDS + kk * 8 + t + 4]);
            }
#pragma unroll
            for (int mi = 0; mi < MI; mi++)
#pragma unroll
              for (int ni = 0; ni < NI; ni++)
                mma_tf32(acc[mi][ni], af[mi], bf[ni]);
          }
        }
      }
      cp_wait<0>();
      __syncthreads();
      // Per-column norms are shared by all MI row blocks: load them once.
      float nv[NI][2];
#pragma unroll
      for (int ni = 0; ni < NI; ni++)
#pragma unroll
        for (int c = 0; c < 2; c++) {
          nv[ni][c]     = 0.f;
          const int col = nt * BN + wn * (NI * 8) + ni * 8 + 2 * t + c;
          if (nmode != 0 && col < n) nv[ni][c] = nrm[col];
        }
#pragma unroll
      for (int mi = 0; mi < MI; mi++)
#pragma unroll
        for (int ni = 0; ni < NI; ni++)
#pragma unroll
          for (int e = 0; e < 4; e++) {
            const int col = nt * BN + wn * (NI * 8) + ni * 8 + 2 * t + (e & 1);
            if (col < n) {
              float sc = acc[mi][ni][e];
              if (nmode == 1) {
                sc -= nv[ni][e & 1];
              } else if (nmode == 2) {
                sc *= nv[ni][e & 1];
              }
              if (sc > bs[mi][e >> 1]) {
                bs[mi][e >> 1] = sc;
                bi[mi][e >> 1] = col;
              }
            }
          }
    }
    // Reduce across the quad of lanes sharing a row, then across the WN column warps.
#pragma unroll
    for (int mi = 0; mi < MI; mi++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        float sc = bs[mi][h];
        int id   = bi[mi][h];
#pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
          const float s2 = __shfl_xor_sync(0xffffffffu, sc, off);
          const int i2   = __shfl_xor_sync(0xffffffffu, id, off);
          if (s2 > sc || (s2 == sc && i2 < id)) {
            sc = s2;
            id = i2;
          }
        }
        const int row = wm * (MI * 16) + mi * 16 + g + 8 * h;
        if (t == 0) {
          sRs[wn * BM + row] = sc;
          sRi[wn * BM + row] = id;
        }
      }
    __syncthreads();
    if (tid < nrows) {
      float sc = sRs[tid];
      int id   = sRi[tid];
#pragma unroll
      for (int w = 1; w < WN; w++) {
        const float s2 = sRs[w * BM + tid];
        const int i2   = sRi[w * BM + tid];
        if (s2 > sc || (s2 == sc && i2 < id)) {
          sc = s2;
          id = i2;
        }
      }
      const int slot    = a.sorted_pairs[base_pair + tid];
      a.res_score[slot] = sc;
      a.res_id[slot]    = id;
    }
    __syncthreads();
  }
#endif  // CUVS_IVF_ASSIGN_FUSED_ARCH
}

struct fused_plan {
  int bn      = 0;  // centroid columns per pass; 0: the fused kernel cannot be used
  size_t smem = 0;
  int grid    = 0;
};

// Picks the widest tile whose shared memory fits and checks that the kernel really was compiled
// for sm_80 or newer (the body is empty for older architectures).
template <int BN>
bool try_fused_plan(int smem_optin, int num_sms, fused_plan& plan)
{
  const size_t smem = fused_smem_bytes<BN>() + 16;  // + static shared variables
  if (smem > static_cast<size_t>(smem_optin)) return false;
  cudaFuncAttributes attr;
  if (cudaFuncGetAttributes(&attr, fused_assign_kernel<BN>) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (attr.ptxVersion < 80) return false;
  RAFT_CUDA_TRY(cudaFuncSetAttribute(fused_assign_kernel<BN>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(fused_smem_bytes<BN>())));
  int per_sm = 0;
  RAFT_CUDA_TRY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    &per_sm, fused_assign_kernel<BN>, kFusedThreads, fused_smem_bytes<BN>()));
  if (per_sm < 1) return false;
  plan.bn   = BN;
  plan.smem = fused_smem_bytes<BN>();
  plan.grid = num_sms * per_sm;
  return true;
}

inline fused_plan plan_fused(int dim)
{
  fused_plan plan;
  if (dim % 4 != 0) return plan;  // 16-byte cp.async rows; the k-tail is zero-filled
  int dev = 0, major = 0, smem_optin = 0, num_sms = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&dev));
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  if (major < 8) return plan;
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev));
  // Widest first; a wider tile reads the queries fewer times per list.
  if (try_fused_plan<256>(smem_optin, num_sms, plan)) return plan;
  if (try_fused_plan<192>(smem_optin, num_sms, plan)) return plan;
  if (try_fused_plan<128>(smem_optin, num_sms, plan)) return plan;
  (void)try_fused_plan<64>(smem_optin, num_sms, plan);
  return plan;
}

inline void launch_fused(const fused_plan& plan, const fused_args& args, cudaStream_t stream)
{
  switch (plan.bn) {
    case 256:
      fused_assign_kernel<256><<<plan.grid, kFusedThreads, plan.smem, stream>>>(args);
      break;
    case 192:
      fused_assign_kernel<192><<<plan.grid, kFusedThreads, plan.smem, stream>>>(args);
      break;
    case 128:
      fused_assign_kernel<128><<<plan.grid, kFusedThreads, plan.smem, stream>>>(args);
      break;
    default: fused_assign_kernel<64><<<plan.grid, kFusedThreads, plan.smem, stream>>>(args); break;
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

// Per-row norms of the interleaved lists, for the lists that at least one query probes. One block
// per group of 32 rows. mode 1 (L2): half the squared norm; mode 2 (cosine): the inverse norm. The
// values are rounded to TF32 first, as the fused kernel rounds them before the tensor cores, so the
// score is that of the rounded centroid.
__global__ void flat_norms_kernel(const float* const* __restrict__ list_data,
                                  const int* __restrict__ group_prefix,
                                  const int* __restrict__ norm_off,
                                  int n_lists,
                                  int dim,
                                  int mode,
                                  float* __restrict__ out)
{
  const int gid = blockIdx.x;
  int lo = 0, hi = n_lists;  // group_prefix[lo] <= gid < group_prefix[hi]
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if (group_prefix[mid] <= gid)
      lo = mid;
    else
      hi = mid;
  }
  const int m       = lo;
  const int g       = gid - group_prefix[m];
  const int row     = threadIdx.x & 31;
  const int w       = threadIdx.x >> 5;
  const float* base = list_data[m] + static_cast<size_t>(g) * 32 * dim;
  auto rounded      = [](float v) {
    return __uint_as_float((__float_as_uint(v) + 0x1000u) & 0xFFFFE000u);
  };
  __shared__ float part[4][32];
  // Cosine: the sum of squares is taken after dividing by the row's largest magnitude, so that it
  // cannot overflow (or underflow to zero) for very large (or small) values.
  float scale = 1.f;
  if (mode == 2) {
    float mx = 0;
    for (int c = w; c < dim / 4; c += 4) {
      const float4 v =
        *reinterpret_cast<const float4*>(base + static_cast<size_t>(c) * 128 + row * 4);
      mx = fmaxf(mx,
                 fmaxf(fmaxf(fabsf(rounded(v.x)), fabsf(rounded(v.y))),
                       fmaxf(fabsf(rounded(v.z)), fabsf(rounded(v.w)))));
    }
    part[w][row] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(part[0][row], part[1][row]), fmaxf(part[2][row], part[3][row]));
    __syncthreads();
    scale = (mx > 0 && isfinite(mx)) ? mx : 1.f;
  }
  const float inv_scale = 1.f / scale;
  float s               = 0;
  for (int c = w; c < dim / 4; c += 4) {
    const float4 v =
      *reinterpret_cast<const float4*>(base + static_cast<size_t>(c) * 128 + row * 4);
    const float x[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float r = mode == 2 ? rounded(x[i]) * inv_scale : rounded(x[i]);
      s += r * r;
    }
  }
  part[w][row] = s;
  __syncthreads();
  if (w == 0) {
    const float tot = part[0][row] + part[1][row] + part[2][row] + part[3][row];
    float v;
    if (mode == 1) {
      v = 0.5f * tot;
    } else {
      // 1 / (scale * sqrt(tot)); a zero or non-finite row, or a norm too small to invert, scores
      // as 1 (a zero vector has no direction).
      v = (tot > 0 && isfinite(tot)) ? rsqrtf(tot) / scale : 1.0f;
      if (!isfinite(v)) v = 1.0f;
    }
    out[norm_off[m] + g * 32 + row] = v;
  }
}

}  // namespace

namespace {

// Fallback for GPUs and dimensions the fused kernel does not support: for every probed list,
// gather the queries probing it, run one dense TF32 GEMM against the list's centroids and take
// the row argmax. Synchronizes the stream once to read the per-list query counts.
void assign_gemm_loop(raft::resources const& res,
                      const index& idx,
                      const float* queries,
                      int P,
                      const int* vals_sorted,
                      const int* d_counts,
                      float* res_score,
                      int* res_id)
{
  const int M         = static_cast<int>(idx.n_lists);
  const int dim       = static_cast<int>(idx.dim);
  const int align     = static_cast<int>(idx.tile_align);
  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
  std::vector<int> counts(M);
  RAFT_CUDA_TRY(cudaMemcpyAsync(
    counts.data(), d_counts, (size_t)M * sizeof(int), cudaMemcpyDeviceToHost, stream));
  raft::resource::sync_stream(res);

  int max_g = 0, max_cols = 0;
  for (int m = 0; m < M; m++) {
    if (counts[m] > 0 && idx.list_size[m] > 0) {
      max_g    = std::max(max_g, counts[m]);
      max_cols = std::max(max_cols, round_up(idx.list_size[m], align));
    }
  }
  if (max_g == 0) return;
  auto qg = raft::make_device_matrix<float, int64_t>(res, max_g, dim);
  auto sc = raft::make_device_matrix<float, int64_t>(res, max_g, max_cols);
  int off = 0;
  for (int m = 0; m < M; m++) {
    const int g = counts[m], n = idx.list_size[m];
    if (g > 0 && n > 0) {
      const int npad = round_up(n, align);
      const int row0 = idx.list_offset[m];
      gather_queries_kernel<<<g, kBlock, 0, stream>>>(
        queries, dim, vals_sorted, off, P, qg.data_handle());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      gemm_tf32(res,
                npad,
                g,
                dim,
                idx.perm_centroids.data_handle() + (size_t)row0 * dim,
                qg.data_handle(),
                sc.data_handle(),
                npad);
      argmax_scatter_kernel<<<g, kBlock, 0, stream>>>(
        sc.data_handle(),
        n,
        npad,
        idx.l2 ? idx.perm_bias.data_handle() + row0 : nullptr,
        vals_sorted + off,
        res_score,
        res_id);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
    off += g;
  }
}

}  // namespace

// What the index keeps between calls: the per-row norms of its lists.
struct norms_buffer {
  rmm::device_uvector<float> data;
  int64_t rows;
};

// The one place that reaches into the index's private slot for derived data.
struct fast_top1_access {
  static auto slot(const cuvs::neighbors::ivf_flat::index<float, int64_t>& fi) -> derived_slot&
  {
    return fi.norms_cache_;
  }
};

// The lists of a regular ivf_flat index, as the fused kernel reads them in place: pointers and
// tables over the non-empty lists (O(n_lists)), plus the per-row norms (one float per row).
struct flat_src {
  int M            = 0;
  int dim          = 0;
  int mode         = 0;  // 0: dot product, 1: L2, 2: cosine
  int total_groups = 0;
  std::vector<int> kept;    // the index lists that are not empty, in order
  std::vector<int> h_size;  // their sizes
  std::vector<const float*> h_data;
  std::vector<const int64_t*> h_ids;
  raft::device_matrix<float, int64_t> centers;
  raft::device_vector<float, int64_t> center_bias;
  raft::device_vector<const float*, int64_t> list_data;
  raft::device_vector<const int64_t*, int64_t> list_ids;
  raft::device_vector<int, int64_t> list_size, list_order, norm_off, group_prefix;
  std::shared_ptr<const struct norms_buffer> norms_hold;  // keeps `norms` alive
  const float* norms = nullptr;
  explicit flat_src(raft::resources const& res)
    : centers(raft::make_device_matrix<float, int64_t>(res, 0, 0)),
      center_bias(raft::make_device_vector<float, int64_t>(res, 0)),
      list_data(raft::make_device_vector<const float*, int64_t>(res, 0)),
      list_ids(raft::make_device_vector<const int64_t*, int64_t>(res, 0)),
      list_size(raft::make_device_vector<int, int64_t>(res, 0)),
      list_order(raft::make_device_vector<int, int64_t>(res, 0)),
      norm_off(raft::make_device_vector<int, int64_t>(res, 0)),
      group_prefix(raft::make_device_vector<int, int64_t>(res, 0))
  {
  }
};

// `rm` is the row-major copy of the lists that the GEMM loop needs; null when the fused kernel is
// used.
// Finds each query's (approximately) best row: its list, as numbered by `fs.kept`, and its row in
// that list.
static void assign_core(raft::resources const& res,
                        const assign_params& params,
                        const flat_src& fs,
                        const index* rm,
                        raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                        int* win_list,
                        int* win_pos)
{
  RAFT_EXPECTS(queries.extent(0) <= std::numeric_limits<int>::max(),
               "too many queries in one call (%ld); split the batch",
               static_cast<long>(queries.extent(0)));
  const int B   = static_cast<int>(queries.extent(0));
  const int dim = fs.dim;
  RAFT_EXPECTS(queries.extent(1) == dim, "query dimension does not match the index");
  // Both the fused kernel (cp.async) and the gather of the GEMM loop load rows 16 bytes at a time.
  RAFT_EXPECTS(reinterpret_cast<uintptr_t>(queries.data_handle()) % 16 == 0,
               "the queries must be 16-byte aligned");
  if (B == 0) return;
  const int M      = fs.M;
  const int P      = resolve_n_probes(params.n_probes, M);
  const int64_t NP = (int64_t)B * P;
  RAFT_EXPECTS(NP < (int64_t{1} << 31), "batch * n_probes is too large");
  const size_t top_p_smem = top_p_smem_bytes(M);  // `build` checked that the device allows this
  const bool top_p_optin  = top_p_total_smem_bytes(M) > 48 * 1024;
  cudaStream_t stream     = raft::resource::get_cuda_stream(res).get();

  // (1) list scores and each query's top-P lists
  const int Mpad = round_up(M, 8);
  auto s1        = raft::make_device_matrix<float, int64_t>(res, B, Mpad);
  auto probes    = raft::make_device_vector<int, int64_t>(res, NP);
  gemm_tf32(
    res, M, B, dim, fs.centers.data_handle(), queries.data_handle(), s1.data_handle(), Mpad);
  if (top_p_optin) { ensure_top_p_smem(top_p_smem); }
  top_p_kernel<<<B, kBlock, top_p_smem, stream>>>(
    s1.data_handle(),
    M,
    Mpad,
    fs.mode == 1 ? fs.center_bias.data_handle() : nullptr,
    P,
    probes.data_handle());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  // (2) bucket the (list, query) pairs by list
  auto keys        = raft::make_device_vector<int, int64_t>(res, NP);
  auto vals        = raft::make_device_vector<int, int64_t>(res, NP);
  auto keys_sorted = raft::make_device_vector<int, int64_t>(res, NP);
  auto vals_sorted = raft::make_device_vector<int, int64_t>(res, NP);
  auto d_counts    = raft::make_device_vector<int, int64_t>(res, M);
  init_pairs_kernel<<<(NP + 255) / 256, 256, 0, stream>>>(
    probes.data_handle(), (int)NP, keys.data_handle(), vals.data_handle());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  RAFT_CUDA_TRY(cudaMemsetAsync(d_counts.data_handle(), 0, (size_t)M * 4, stream));
  count_keys_kernel<<<(NP + 255) / 256, 256, 0, stream>>>(
    keys.data_handle(), (int)NP, d_counts.data_handle());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  const int end_bit = std::max(1, (int)std::ceil(std::log2((double)M)));
  size_t sort_bytes = 0;
  RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(nullptr,
                                                sort_bytes,
                                                keys.data_handle(),
                                                keys_sorted.data_handle(),
                                                vals.data_handle(),
                                                vals_sorted.data_handle(),
                                                (int)NP,
                                                0,
                                                end_bit,
                                                stream));
  auto sort_tmp = raft::make_device_vector<uint8_t, int64_t>(res, sort_bytes);
  RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(sort_tmp.data_handle(),
                                                sort_bytes,
                                                keys.data_handle(),
                                                keys_sorted.data_handle(),
                                                vals.data_handle(),
                                                vals_sorted.data_handle(),
                                                (int)NP,
                                                0,
                                                end_bit,
                                                stream));
  auto res_score = raft::make_device_vector<float, int64_t>(res, NP);
  auto res_id    = raft::make_device_vector<int, int64_t>(res, NP);
  // A list without centroids produces no candidate; make sure a stale value cannot win.
  init_results_kernel<<<(NP + 255) / 256, 256, 0, stream>>>(
    res_score.data_handle(), res_id.data_handle(), NP);
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  // (3) per list: the queries probing it against its centroids, row argmax
  const fused_plan plan = params.algo == assign_algo::GEMM_LOOP ? fused_plan{} : plan_fused(dim);
  // The fused kernel is used whenever it can run. With large lists (about 1000 or more centroids)
  // and large batches the per-list cuBLAS GEMMs of the fallback can be up to ~1.4x faster on an
  // H100, because cuBLAS uses wgmma; the fused kernel's launch-free scheduling wins for small
  // batches and small lists.
  RAFT_EXPECTS(params.algo != assign_algo::FUSED || plan.bn != 0,
               "assign_algo::FUSED needs compute capability >= 8.0 and enough shared memory");
  RAFT_EXPECTS(plan.bn != 0 || rm != nullptr, "the GEMM loop needs the row-major lists");
  if (plan.bn != 0) {
    auto pair_offset          = raft::make_device_vector<int, int64_t>(res, M);
    auto tile_prefix          = raft::make_device_vector<int, int64_t>(res, M + 1);
    auto counter              = raft::make_device_vector<int, int64_t>(res, 1);
    const int* list_size_ptr  = fs.list_size.data_handle();
    const int* list_order_ptr = fs.list_order.data_handle();
    build_work_table_kernel<<<1, 256, 0, stream>>>(d_counts.data_handle(),
                                                   list_size_ptr,
                                                   list_order_ptr,
                                                   M,
                                                   pair_offset.data_handle(),
                                                   tile_prefix.data_handle(),
                                                   counter.data_handle());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    fused_args args;
    args.queries      = queries.data_handle();
    args.dim          = dim;
    args.n_probes     = P;
    args.sorted_pairs = vals_sorted.data_handle();
    args.list_size    = list_size_ptr;
    args.pair_offset  = pair_offset.data_handle();
    args.pair_count   = d_counts.data_handle();
    args.counter      = counter.data_handle();
    args.res_score    = res_score.data_handle();
    args.res_id       = res_id.data_handle();
    args.order        = list_order_ptr;
    args.tile_prefix  = tile_prefix.data_handle();
    args.n_lists      = M;
    args.list_data    = fs.list_data.data_handle();
    args.norms        = fs.norms;
    args.norm_off     = fs.norm_off.data_handle();
    args.mode         = fs.mode;
    launch_fused(plan, args, stream);
  } else {
    assign_gemm_loop(res,
                     *rm,
                     queries.data_handle(),
                     P,
                     vals_sorted.data_handle(),
                     d_counts.data_handle(),
                     res_score.data_handle(),
                     res_id.data_handle());
  }

  // (4) merge each query's P partial winners
  merge_winner_kernel<<<(B + 255) / 256, 256, 0, stream>>>(
    res_score.data_handle(), res_id.data_handle(), probes.data_handle(), P, B, win_list, win_pos);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

namespace {

// Source id of each query's winner, as the label.
__global__ void winner_label_kernel(const int* win_list,
                                    const int* win_pos,
                                    const int64_t* const* list_ids,
                                    int64_t nq,
                                    uint32_t* labels)
{
  const int64_t q = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q < nq) labels[q] = static_cast<uint32_t>(list_ids[win_list[q]][win_pos[q]]);
}

// The per-row norms of the lists, computed by the first call that needs them and kept by the index
// until its lists may change. The interleaved lists store no norms; one pass over the rows computes
// them. Concurrent first calls wait for one computation.
static auto cached_norms(raft::resources const& res,
                         const cuvs::neighbors::ivf_flat::index<float, int64_t>& fi,
                         const flat_src& fs,
                         int64_t total) -> std::shared_ptr<const norms_buffer>
{
  auto& slot = fast_top1_access::slot(fi);
  std::lock_guard<std::mutex> lock(slot.mutex);
  // A buffer for a different number of rows is stale (lists changed without a call to the
  // non-const `lists()`): recompute it rather than read past its end.
  if (!slot.value || std::static_pointer_cast<norms_buffer>(slot.value)->rows != total) {
    cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
    // The index keeps the buffer, possibly beyond this call's stream and workspace: allocate it on
    // the default stream from the device's current resource.
    auto buf = std::make_shared<norms_buffer>(norms_buffer{
      rmm::device_uvector<float>(static_cast<size_t>(total), cuda::stream_ref{cudaStreamLegacy}),
      total});
    RAFT_CUDA_TRY(cudaStreamSynchronize(cudaStreamLegacy));
    flat_norms_kernel<<<fs.total_groups, 128, 0, stream>>>(fs.list_data.data_handle(),
                                                           fs.group_prefix.data_handle(),
                                                           fs.norm_off.data_handle(),
                                                           fs.M,
                                                           fs.dim,
                                                           fs.mode,
                                                           buf->data.data());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    // Other streams and threads may read the norms as soon as they are published.
    raft::resource::sync_stream(res);
    slot.value = std::move(buf);
  }
  return std::static_pointer_cast<const norms_buffer>(slot.value);
}

// Gathers what the kernels need from a regular ivf_flat index: pointers to the lists (read in
// place), per-list tables, routing centers and per-row norms. Empty lists are dropped, so a probe
// is never spent on one. The lists are not copied; `fi` must stay unchanged while the result is
// used.
static auto make_flat_src(raft::resources const& res,
                          const cuvs::neighbors::ivf_flat::index<float, int64_t>& fi) -> flat_src
{
  using cuvs::distance::DistanceType;
  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
  const int M0        = static_cast<int>(fi.n_lists());
  const int dim       = static_cast<int>(fi.dim());
  RAFT_EXPECTS(M0 > 0, "the ivf_flat index has no lists");
  RAFT_EXPECTS(dim > 0 && dim % 4 == 0 && fi.veclen() == 4,
               "the IVF assignment needs a dimension divisible by 4");
  const auto metric = fi.metric();
  const bool l2     = metric == DistanceType::L2Expanded || metric == DistanceType::L2SqrtExpanded;
  const bool cosine = metric == DistanceType::CosineExpanded;
  RAFT_EXPECTS(l2 || cosine || metric == DistanceType::InnerProduct,
               "the IVF assignment supports L2, cosine and inner-product metrics");

  flat_src fs(res);
  fs.dim  = dim;
  fs.mode = l2 ? 1 : (cosine ? 2 : 0);

  std::vector<int> h_norm_off, h_group_prefix(1, 0), h_order, h_center_rows;
  int norm_total = 0;
  for (int m = 0; m < M0; m++) {
    const auto& l = fi.lists()[m];
    const int n   = l ? static_cast<int>(l->get_size()) : 0;
    if (n == 0) continue;
    fs.kept.push_back(m);
    fs.h_size.push_back(n);
    fs.h_data.push_back(l->data_ptr());
    fs.h_ids.push_back(l->indices_ptr());
    const int groups = (n + 31) / 32;
    h_norm_off.push_back(norm_total);
    norm_total += groups * 32;
    h_group_prefix.push_back(h_group_prefix.back() + groups);
  }
  const int M = static_cast<int>(fs.kept.size());
  RAFT_EXPECTS(M > 0, "the ivf_flat index is empty");
  // Only the non-empty lists are scored, so they (not `n_lists`) must fit in shared memory.
  check_top_p_fits(M);
  fs.M            = M;
  fs.total_groups = h_group_prefix.back();
  h_order.resize(M);
  std::iota(h_order.begin(), h_order.end(), 0);
  std::stable_sort(
    h_order.begin(), h_order.end(), [&](int x, int y) { return fs.h_size[x] > fs.h_size[y]; });

  auto upload = [&](auto& dst, const auto& src) {
    using T = std::decay_t<decltype(src[0])>;
    dst     = raft::make_device_vector<T, int64_t>(res, static_cast<int64_t>(src.size()));
    raft::update_device(dst.data_handle(), src.data(), src.size(), stream);
  };
  upload(fs.list_data, fs.h_data);
  upload(fs.list_ids, fs.h_ids);
  upload(fs.list_size, fs.h_size);
  upload(fs.list_order, h_order);
  upload(fs.norm_off, h_norm_off);
  upload(fs.group_prefix, h_group_prefix);
  if (fs.mode != 0) {
    fs.norms_hold = cached_norms(res, fi, fs, norm_total);
    fs.norms      = fs.norms_hold->data.data();
  }

  // Routing centers of the kept lists (the index keeps its own; cosine ranks lists by direction).
  auto kept_d = raft::make_device_vector<int32_t, int64_t>(res, M);
  raft::update_device(kept_d.data_handle(), fs.kept.data(), M, stream);
  fs.centers = raft::make_device_matrix<float, int64_t>(res, M, dim);
  gather_rows_kernel<<<M, kBlock, 0, stream>>>(
    fi.centers().data_handle(), kept_d.data_handle(), fs.centers.data_handle(), M, dim);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  if (cosine) {
    normalize_rows_kernel<<<M, kBlock, 0, stream>>>(fs.centers.data_handle(), dim);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  fs.center_bias = raft::make_device_vector<float, int64_t>(res, l2 ? M : 0);
  if (l2) {
    half_sq_norm_kernel<<<M, kBlock, 0, stream>>>(
      fs.centers.data_handle(), dim, fs.center_bias.data_handle());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  // The host tables above go out of scope on return; the copies from pageable memory are staged
  // by the driver before the calls return, so nothing queued refers to them.
  return fs;
}

// The row-major, list-major TF32 copy of the lists that the GEMM-loop fallback reads (it needs
// row-major centroid matrices for cuBLAS). Used only where the fused kernel cannot run, and then
// built on every call.
static auto make_row_major(raft::resources const& res,
                           const cuvs::neighbors::ivf_flat::index<float, int64_t>& fi,
                           const flat_src& fs) -> index
{
  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
  const int dim       = fs.dim;
  const int M         = fs.M;
  const int align     = 256;
  int64_t K           = 0;
  for (int s : fs.h_size)
    K += s;

  index rm(res);
  rm.n_centroids = static_cast<uint32_t>(K);
  rm.dim         = dim;
  rm.n_lists     = M;
  rm.tile_align  = align;
  rm.l2          = fs.mode == 1;
  rm.list_size   = fs.h_size;
  rm.list_offset.assign(M + 1, 0);
  for (int j = 0; j < M; j++)
    rm.list_offset[j + 1] = rm.list_offset[j] + rm.list_size[j];
  // The GEMM of the last list may read up to `align` rows past it; keep them zero.
  const int64_t rows = K + align;
  rm.perm_centroids  = raft::make_device_matrix<float, int64_t>(res, rows, dim);
  RAFT_CUDA_TRY(cudaMemsetAsync(
    rm.perm_centroids.data_handle(), 0, (size_t)rows * dim * sizeof(float), stream));
  for (int j = 0; j < M; j++) {
    const int n   = rm.list_size[j];
    const int off = rm.list_offset[j];
    auto& lst     = fi.lists()[fs.kept[j]];
    cuvs::neighbors::ivf_flat::helpers::codepacker::unpack(
      res,
      lst->data.view(),
      fi.veclen(),
      0,
      raft::make_device_matrix_view<float, uint32_t, raft::row_major>(
        rm.perm_centroids.data_handle() + (size_t)off * dim, n, dim));
  }
  if (fs.mode == 2) {
    normalize_rows_kernel<<<K, kBlock, 0, stream>>>(rm.perm_centroids.data_handle(), dim);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  round_tf32_kernel<<<1024, kBlock, 0, stream>>>(rm.perm_centroids.data_handle(),
                                                 static_cast<size_t>(rows) * dim);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  rm.perm_bias = raft::make_device_vector<float, int64_t>(res, rm.l2 ? rows : 0);
  if (rm.l2) {
    half_sq_norm_kernel<<<rows, kBlock, 0, stream>>>(
      rm.perm_centroids.data_handle(), dim, rm.perm_bias.data_handle());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  return rm;
}

// One warp per query: the source id of the winner and its fp32 distance, computed from the row
// itself rather than from the TF32 score that picked it. The values follow ivf_flat::search:
// squared L2, L2 (sqrt), the raw inner product, or 1 - cosine (1 for a zero vector).
__global__ void winner_search_kernel(const float* queries,
                                     int dim,
                                     cuvs::distance::DistanceType metric,
                                     const int* win_list,
                                     const int* win_pos,
                                     const float* const* list_data,
                                     const int64_t* const* list_ids,
                                     int64_t nq,
                                     int64_t* neighbors,
                                     float* distances)
{
  const int64_t q = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane  = threadIdx.x & 31;
  if (q >= nq) return;
  const int m   = win_list[q];
  const int pos = win_pos[q];
  // Interleaved layout: groups of 32 rows, 4 consecutive dimensions of a row together.
  const float* row = list_data[m] + static_cast<size_t>(pos >> 5) * 32 * dim + (pos & 31) * 4;
  const float* qr  = queries + static_cast<size_t>(q) * dim;
  float dot = 0, qq = 0, xx = 0, d2 = 0;
  for (int c = lane; c < dim / 4; c += 32) {
    const float4 x = *reinterpret_cast<const float4*>(row + static_cast<size_t>(c) * 128);
    const float4 y = *reinterpret_cast<const float4*>(qr + 4 * c);
    dot += x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
    qq += y.x * y.x + y.y * y.y + y.z * y.z + y.w * y.w;
    xx += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    const float a = x.x - y.x, b = x.y - y.y, e = x.z - y.z, f = x.w - y.w;
    d2 += a * a + b * b + e * e + f * f;
  }
  for (int off = 16; off > 0; off >>= 1) {
    dot += __shfl_xor_sync(0xffffffffu, dot, off);
    qq += __shfl_xor_sync(0xffffffffu, qq, off);
    xx += __shfl_xor_sync(0xffffffffu, xx, off);
    d2 += __shfl_xor_sync(0xffffffffu, d2, off);
  }
  if (lane == 0) {
    neighbors[q] = list_ids[m][pos];
    float v;
    switch (metric) {
      case cuvs::distance::DistanceType::L2Expanded: v = d2; break;
      case cuvs::distance::DistanceType::L2SqrtExpanded: v = sqrtf(d2); break;
      case cuvs::distance::DistanceType::CosineExpanded: {
        const float denom = sqrtf(qq) * sqrtf(xx);
        v                 = (denom > 0 && isfinite(denom)) ? 1.0f - dot / denom : 1.0f;
        break;
      }
      default: v = dot; break;
    }
    distances[q] = v;
  }
}

}  // namespace

// Runs the assigner over `fi` and hands the winners to `finish(fs, win_list, win_pos)`, which
// queues the output kernel.
template <typename FinishF>
static void run_top1(raft::resources const& res,
                     const assign_params& params,
                     const cuvs::neighbors::ivf_flat::index<float, int64_t>& fi,
                     raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                     FinishF&& finish)
{
  try {
    const auto fs = make_flat_src(res, fi);
    std::optional<index> rm;
    if (params.algo == assign_algo::GEMM_LOOP || plan_fused(fs.dim).bn == 0) {
      rm.emplace(make_row_major(res, fi, fs));
    }
    const int64_t B = queries.extent(0);
    auto win_list   = raft::make_device_vector<int, int64_t>(res, B);
    auto win_pos    = raft::make_device_vector<int, int64_t>(res, B);
    // The scratch of one call is about (4 * n_lists + 28 * n_probes) bytes per query: the list
    // scores, then the (query, probe) pairs, their sort and the partial results. Tile the queries
    // so that it takes at most half of the free workspace and the pair count stays within int.
    const int P             = resolve_n_probes(params.n_probes, fs.M);
    const int64_t per_query = 4ll * round_up(fs.M, 8) + 28ll * P;
    const int64_t by_memory =
      static_cast<int64_t>(raft::resource::get_workspace_free_bytes(res) / 2) / per_query;
    const int64_t by_pairs = (int64_t{1} << 31) / P - 1;
    const int64_t tile     = std::max<int64_t>(1, std::min({B, by_memory, by_pairs}));
    for (int64_t offset = 0; offset < B; offset += tile) {
      const int64_t rows = std::min(tile, B - offset);
      assign_core(res,
                  params,
                  fs,
                  rm ? &*rm : nullptr,
                  raft::make_device_matrix_view<const float, int64_t, raft::row_major>(
                    queries.data_handle() + offset * fs.dim, rows, fs.dim),
                  win_list.data_handle() + offset,
                  win_pos.data_handle() + offset);
    }
    if (B > 0) { finish(fs, win_list.data_handle(), win_pos.data_handle()); }
    // `fs` and `rm` are released when this returns, while the work queued above may still read
    // them. Stream-ordered frees make that safe for device memory; the host tables are not read by
    // the device.
  } catch (...) {
    // Work already queued on the stream still reads `fi` and the queries. Let it finish before
    // the error reaches the caller, who may then destroy or replace them.
    try {
      raft::resource::sync_stream(res);
    } catch (...) {
    }
    throw;
  }
}

void check_fast_top1(const cuvs::neighbors::ivf_flat::index<float, int64_t>& fi)
{
  using cuvs::distance::DistanceType;
  const auto metric = fi.metric();
  RAFT_EXPECTS(metric == DistanceType::L2Expanded || metric == DistanceType::L2SqrtExpanded ||
                 metric == DistanceType::CosineExpanded || metric == DistanceType::InnerProduct,
               "fast_top1_mode::ON supports the L2, L2 (sqrt), cosine and inner-product metrics");
  RAFT_EXPECTS(fi.dim() > 0 && fi.dim() % 4 == 0 && fi.veclen() == 4,
               "fast_top1_mode::ON needs a dimension divisible by 4");
  RAFT_EXPECTS(fi.size() > 0, "fast_top1_mode::ON needs a non-empty index");
  RAFT_EXPECTS(fused_available(static_cast<int>(fi.dim())),
               "fast_top1_mode::ON needs compute capability >= 8.0, enough shared memory and an "
               "sm_80+ kernel image");
}

void assign(raft::resources const& res,
            const assign_params& params,
            const cuvs::neighbors::ivf_flat::index<float, int64_t>& fi,
            raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
            raft::device_vector_view<uint32_t, int64_t> labels)
{
  RAFT_EXPECTS(labels.extent(0) >= queries.extent(0), "labels is too small");
  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
  const int64_t B     = queries.extent(0);
  run_top1(
    res, params, fi, queries, [&](const flat_src& fs, const int* win_list, const int* win_pos) {
      winner_label_kernel<<<(B + 255) / 256, 256, 0, stream>>>(
        win_list, win_pos, fs.list_ids.data_handle(), B, labels.data_handle());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    });
}

static void search_top1_aligned(
  raft::resources const& res,
  const assign_params& params,
  const cuvs::neighbors::ivf_flat::index<float, int64_t>& fi,
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  raft::device_vector_view<int64_t, int64_t> neighbors,
  raft::device_vector_view<float, int64_t> distances)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
  const int64_t B     = queries.extent(0);
  const auto metric   = fi.metric();
  run_top1(
    res, params, fi, queries, [&](const flat_src& fs, const int* win_list, const int* win_pos) {
      winner_search_kernel<<<(B + 7) / 8, 256, 0, stream>>>(queries.data_handle(),
                                                            fs.dim,
                                                            metric,
                                                            win_list,
                                                            win_pos,
                                                            fs.list_data.data_handle(),
                                                            fs.list_ids.data_handle(),
                                                            B,
                                                            neighbors.data_handle(),
                                                            distances.data_handle());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    });
}

void search_top1(raft::resources const& res,
                 const assign_params& params,
                 const cuvs::neighbors::ivf_flat::index<float, int64_t>& fi,
                 raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                 raft::device_vector_view<int64_t, int64_t> neighbors,
                 raft::device_vector_view<float, int64_t> distances)
{
  check_fast_top1(fi);
  const int64_t B = queries.extent(0);
  RAFT_EXPECTS(neighbors.extent(0) >= B && distances.extent(0) >= B,
               "neighbors and distances are too small");
  if (B == 0) { return; }
  if (reinterpret_cast<uintptr_t>(queries.data_handle()) % 16 == 0) {
    search_top1_aligned(res, params, fi, queries, neighbors, distances);
    return;
  }
  // The kernels load rows 16 bytes at a time: a view that starts mid-allocation is staged into
  // aligned chunks of at most a quarter of the free workspace (and 1M rows).
  const int64_t dim       = queries.extent(1);
  const int64_t row_bytes = dim * static_cast<int64_t>(sizeof(float));
  const int64_t by_memory =
    static_cast<int64_t>(raft::resource::get_workspace_free_bytes(res) / 4) / row_bytes;
  const int64_t chunk =
    std::min<int64_t>(B, std::max<int64_t>(1, std::min<int64_t>(by_memory, 1 << 20)));
  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
  rmm::device_uvector<float> staged(
    static_cast<size_t>(chunk * dim), stream, raft::resource::get_workspace_resource_ref(res));
  for (int64_t offset = 0; offset < B; offset += chunk) {
    const int64_t rows = std::min(chunk, B - offset);
    raft::copy(staged.data(), queries.data_handle() + offset * dim, rows * dim, stream);
    search_top1_aligned(
      res,
      params,
      fi,
      raft::make_device_matrix_view<const float, int64_t, raft::row_major>(
        staged.data(), rows, dim),
      raft::make_device_vector_view<int64_t, int64_t>(neighbors.data_handle() + offset, rows),
      raft::make_device_vector_view<float, int64_t>(distances.data_handle() + offset, rows));
  }
}

bool fused_available(int dim) { return plan_fused(dim).bn != 0; }

}  // namespace cuvs::neighbors::ivf_flat::detail
