/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "faiss_select/Select.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#ifndef CUVS_FUSED_L2_KNN_KERNELS_ONLY
#include "../../core/detail/shared_primitives.hpp"
#include "../../distance/detail/distance_ops/l2_exp.cuh"
#include "../../distance/detail/distance_ops/l2_unexp.cuh"
#include "../../distance/detail/pairwise_distance_base.cuh"
#include <cuvs/distance/distance.hpp>
#include <raft/core/error.hpp>
#include <raft/core/operators.hpp>
#include <raft/linalg/contractions.cuh>
#include <raft/util/cuda_utils.cuh>
#include <rmm/device_uvector.hpp>
#endif

namespace cuvs::neighbors::detail {

void fused_l2_check_cuda(cudaError_t err);
[[noreturn]] void fused_l2_fail(const char* msg);

namespace fused_l2_detail {

__device__ __forceinline__ int lane_id() { return static_cast<int>(threadIdx.x & 31u); }

template <typename T>
__device__ __forceinline__ T shfl(T val, int src_lane)
{
  return __shfl_sync(0xffffffffu, val, src_lane);
}

template <typename T>
__host__ __device__ __forceinline__ T ceil_div(T a, T b)
{
  return (a + b - T{1}) / b;
}

struct IdentityOp {
  template <typename T>
  __device__ __forceinline__ T operator()(T a, T) const
  {
    return a;
  }
};

struct Policy2x8F32 {
  static constexpr int Kblk         = 16;
  static constexpr int Veclen       = 1;
  static constexpr int AccRowsPerTh = 2;
  static constexpr int AccColsPerTh = 8;
  static constexpr int AccThRows    = 8;
  static constexpr int AccThCols    = 32;
  static constexpr int Nthreads     = AccThRows * AccThCols;       // 256
  static constexpr int Mblk         = AccRowsPerTh * AccThRows;    // 16
  static constexpr int Nblk         = AccColsPerTh * AccThCols;    // 256
  static constexpr int LdgThRow     = Kblk / Veclen;               // 16
  static constexpr int LdgPerThX    = Mblk * LdgThRow / Nthreads;  // 1
  static constexpr int LdgPerThY    = Nblk * LdgThRow / Nthreads;  // 16
  static constexpr int LdgRowsX     = Mblk / LdgPerThX;            // 16
  static constexpr int LdgRowsY     = Nblk / LdgPerThY;            // 16
  static constexpr int SmemStride   = Kblk + Veclen;               // 17
  static constexpr int SmemPageX    = SmemStride * Mblk;
  static constexpr int SmemPageY    = SmemStride * Nblk;
  static constexpr int SmemPage     = SmemPageX + SmemPageY;
  static constexpr int SmemSize     = 2 * SmemPage * static_cast<int>(sizeof(float));
};

template <typename DataType, typename AccType, typename IdxType>
struct L2UnexpOp {
  using DataT = DataType;
  using AccT  = AccType;
  using IdxT  = IdxType;

  bool sqrt;
  explicit L2UnexpOp(bool sqrt_) noexcept : sqrt(sqrt_) {}

  static constexpr bool use_norms            = false;
  static constexpr bool expensive_inner_loop = false;

  template <typename Policy>
  static constexpr size_t shared_mem_size()
  {
    return Policy::SmemSize;
  }

  __device__ __forceinline__ void core(AccT& acc, DataT& x, DataT& y) const
  {
    if constexpr (std::is_same_v<AccT, float> && std::is_same_v<DataT, half>) {
      const float diff = __half2float(x) - __half2float(y);
      acc += diff * diff;
    } else {
      const auto diff = x - y;
      acc += diff * diff;
    }
  }

  template <typename Policy>
  __device__ __forceinline__ void epilog(
    AccT acc[Policy::AccRowsPerTh][Policy::AccColsPerTh], AccT*, AccT*, IdxT, IdxT) const
  {
    if (sqrt) {
#pragma unroll
      for (int i = 0; i < Policy::AccRowsPerTh; ++i) {
#pragma unroll
        for (int j = 0; j < Policy::AccColsPerTh; ++j) {
          acc[i][j] = sqrtf(acc[i][j]);
        }
      }
    }
  }
};

template <typename DataType, typename AccType, typename IdxType>
struct L2ExpOp {
  using DataT = DataType;
  using AccT  = AccType;
  using IdxT  = IdxType;

  const bool sqrt;
  explicit L2ExpOp(bool sqrt_) noexcept : sqrt(sqrt_) {}

  static constexpr bool use_norms            = true;
  static constexpr bool expensive_inner_loop = false;

  template <typename Policy>
  static constexpr size_t shared_mem_size()
  {
    return Policy::SmemSize + ((Policy::Mblk + Policy::Nblk) * sizeof(AccT));
  }

  __device__ __forceinline__ void core(AccT& acc, DataT& x, DataT& y) const
  {
    if constexpr (std::is_same_v<AccT, float> && std::is_same_v<DataT, half>) {
      acc += __half2float(x) * __half2float(y);
    } else {
      acc += x * y;
    }
  }

  template <typename Policy>
  __device__ __forceinline__ void epilog(AccT acc[Policy::AccRowsPerTh][Policy::AccColsPerTh],
                                         AccT* regxn,
                                         AccT* regyn,
                                         IdxT,
                                         IdxT) const
  {
#pragma unroll
    for (int i = 0; i < Policy::AccRowsPerTh; ++i) {
#pragma unroll
      for (int j = 0; j < Policy::AccColsPerTh; ++j) {
        const AccT val = regxn[i] + regyn[j] - static_cast<AccT>(2.0) * acc[i][j];
        acc[i][j]      = val < AccT{0} ? AccT{0} : val;
      }
    }
    if (sqrt) {
#pragma unroll
      for (int i = 0; i < Policy::AccRowsPerTh; ++i) {
#pragma unroll
        for (int j = 0; j < Policy::AccColsPerTh; ++j) {
          acc[i][j] = sqrtf(acc[i][j]);
        }
      }
    }
  }
};

template <typename DataT,
          typename OutT,
          typename IdxT,
          typename Policy,
          typename OpT,
          typename EpilogueLambda,
          typename FinalLambda,
          typename rowEpilogueLambda>
struct PairwiseDistancesRowMajor {
  using AccT = typename OpT::AccT;
  using P    = Policy;

 private:
  IdxT m;
  IdxT n;
  IdxT k;
  IdxT lda;
  IdxT ldb;
  const DataT* x_base;
  const DataT* y_base;
  int srowid;
  int scolid;
  int accrowid;
  int acccolid;
  DataT* sx;
  DataT* sy;
  int pageWr;
  int pageRd;
  DataT regx[P::AccRowsPerTh][P::Veclen];
  DataT regy[P::AccColsPerTh][P::Veclen];
  DataT ldgDataX[P::LdgPerThX][P::Veclen];
  DataT ldgDataY[P::LdgPerThY][P::Veclen];
  const OutT* xn;
  const OutT* yn;
  char* smem;
  OpT distance_op;
  EpilogueLambda epilog_op;
  rowEpilogueLambda rowEpilog_op;
  const IdxT grid_stride_m;
  const IdxT grid_stride_n;
  const IdxT grid_offset_m;
  const IdxT grid_offset_n;
  AccT acc[P::AccRowsPerTh][P::AccColsPerTh];

  __device__ __forceinline__ void ldgXY(IdxT tile_idx_m, IdxT tile_idx_n, IdxT kidx)
  {
    const IdxT xrowid  = tile_idx_m + srowid;
    const DataT* x     = x_base + xrowid * lda;
    const IdxT koffset = kidx + scolid;
#pragma unroll
    for (int i = 0; i < P::LdgPerThX; ++i) {
      if (koffset < lda && (xrowid + i * P::LdgRowsX) < m) {
        ldgDataX[i][0] = __ldg(x + i * P::LdgRowsX * lda + koffset);
      } else {
        ldgDataX[i][0] = DataT{0};
      }
    }
    const IdxT yrowid = tile_idx_n + srowid;
    const DataT* y    = y_base + yrowid * ldb;
#pragma unroll
    for (int i = 0; i < P::LdgPerThY; ++i) {
      if (koffset < ldb && (yrowid + i * P::LdgRowsY) < n) {
        ldgDataY[i][0] = __ldg(y + i * P::LdgRowsY * ldb + koffset);
      } else {
        ldgDataY[i][0] = DataT{0};
      }
    }
  }

  __device__ __forceinline__ void stsXY()
  {
    DataT* saddrX = sx + pageWr * P::SmemPage + srowid * P::SmemStride + scolid;
#pragma unroll
    for (int i = 0; i < P::LdgPerThX; ++i) {
      saddrX[i * P::LdgRowsX * P::SmemStride] = ldgDataX[i][0];
    }
    DataT* saddrY = sy + pageWr * P::SmemPage + srowid * P::SmemStride + scolid;
#pragma unroll
    for (int i = 0; i < P::LdgPerThY; ++i) {
      saddrY[i * P::LdgRowsY * P::SmemStride] = ldgDataY[i][0];
    }
  }

  __device__ __forceinline__ void ldsXY(int kidx)
  {
    const DataT* saddrX = sx + pageRd * P::SmemPage + accrowid * P::SmemStride + kidx;
#pragma unroll
    for (int i = 0; i < P::AccRowsPerTh; ++i) {
      regx[i][0] = saddrX[i * P::AccThRows * P::SmemStride];
    }
    const DataT* saddrY = sy + pageRd * P::SmemPage + acccolid * P::SmemStride + kidx;
#pragma unroll
    for (int i = 0; i < P::AccColsPerTh; ++i) {
      regy[i][0] = saddrY[i * P::AccThCols * P::SmemStride];
    }
  }

  __device__ __forceinline__ void ldgNextGridStride(IdxT tile_idx_m, IdxT tile_idx_n)
  {
    const auto next_n = tile_idx_n + grid_stride_n;
    const auto next_m = tile_idx_m + grid_stride_m;
    if (next_n < n) {
      ldgXY(tile_idx_m, next_n, 0);
    } else if (next_m < m) {
      ldgXY(next_m, grid_offset_n, 0);
    }
  }

  __device__ __forceinline__ void accumulate_reg_tile()
  {
#pragma unroll
    for (int i = 0; i < P::AccRowsPerTh; ++i) {
#pragma unroll
      for (int j = 0; j < P::AccColsPerTh; ++j) {
        distance_op.core(acc[i][j], regx[i][0], regy[j][0]);
      }
    }
  }

  __device__ __forceinline__ void accumulate()
  {
    ldsXY(0);
#pragma unroll
    for (int ki = 1; ki < P::Kblk; ++ki) {
      accumulate_reg_tile();
      ldsXY(ki);
    }
    accumulate_reg_tile();
  }

  __device__ __forceinline__ void load_norms(IdxT tile_idx_m,
                                             IdxT tile_idx_n,
                                             OutT (&regxn)[P::AccRowsPerTh],
                                             OutT (&regyn)[P::AccColsPerTh])
  {
    OutT* sxNorm = reinterpret_cast<OutT*>(smem + P::SmemSize);
    OutT* syNorm = sxNorm + P::Mblk;
    if (tile_idx_n == blockIdx.x * P::Nblk) {
      for (int i = threadIdx.x; i < P::Mblk; i += P::Nthreads) {
        const auto idx = tile_idx_m + i;
        sxNorm[i]      = idx < m ? xn[idx] : OutT(0);
      }
    }
    for (int i = threadIdx.x; i < P::Nblk; i += P::Nthreads) {
      const auto idx = tile_idx_n + i;
      syNorm[i]      = idx < n ? yn[idx] : OutT(0);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < P::AccRowsPerTh; ++i) {
      regxn[i] = sxNorm[i * P::AccThRows + accrowid];
    }
#pragma unroll
    for (int i = 0; i < P::AccColsPerTh; ++i) {
      regyn[i] = syNorm[i * P::AccThCols + acccolid];
    }
  }

 public:
  __device__ __forceinline__ PairwiseDistancesRowMajor(const DataT* _x,
                                                       const DataT* _y,
                                                       IdxT _m,
                                                       IdxT _n,
                                                       IdxT _k,
                                                       IdxT _lda,
                                                       IdxT _ldb,
                                                       IdxT /*_ldd*/,
                                                       const OutT* _xn,
                                                       const OutT* _yn,
                                                       OutT* /*_dOutput*/,
                                                       char* _smem,
                                                       OpT _distance_op,
                                                       EpilogueLambda _epilog_op,
                                                       FinalLambda /*_fin_op*/,
                                                       rowEpilogueLambda _rowEpilog_op)
    : m(_m),
      n(_n),
      k(_k),
      lda(_lda),
      ldb(_ldb),
      x_base(_x),
      y_base(_y),
      srowid(threadIdx.x / P::LdgThRow),
      scolid((threadIdx.x % P::LdgThRow) * P::Veclen),
      accrowid(threadIdx.x / P::AccThCols),
      acccolid(threadIdx.x % P::AccThCols),
      sx(reinterpret_cast<DataT*>(_smem)),
      sy(sx + P::SmemPageX),
      pageWr(0),
      pageRd(0),
      xn(_xn),
      yn(_yn),
      smem(_smem),
      distance_op(_distance_op),
      epilog_op(_epilog_op),
      rowEpilog_op(_rowEpilog_op),
      grid_stride_m(P::Mblk * gridDim.y),
      grid_stride_n(P::Nblk * gridDim.x),
      grid_offset_m(P::Mblk * blockIdx.y),
      grid_offset_n(P::Nblk * blockIdx.x)
  {
  }

  __device__ __forceinline__ void run()
  {
    for (auto tile_idx_m = grid_offset_m; tile_idx_m < m; tile_idx_m += grid_stride_m) {
      ldgXY(tile_idx_m, grid_offset_n, 0);
      for (auto tile_idx_n = grid_offset_n; tile_idx_n < n; tile_idx_n += grid_stride_n) {
#pragma unroll
        for (int i = 0; i < P::AccRowsPerTh; ++i) {
#pragma unroll
          for (int j = 0; j < P::AccColsPerTh; ++j) {
            acc[i][j] = AccT{0};
          }
        }
        stsXY();
        __syncthreads();
        pageWr ^= 1;

        for (int kidx = P::Kblk; kidx < k; kidx += P::Kblk) {
          ldgXY(tile_idx_m, tile_idx_n, kidx);
          accumulate();
          stsXY();
          __syncthreads();
          pageWr ^= 1;
          pageRd ^= 1;
        }
        accumulate();
        pageRd ^= 1;

        if constexpr (OpT::use_norms) {
          OutT regxn[P::AccRowsPerTh], regyn[P::AccColsPerTh];
          load_norms(tile_idx_m, tile_idx_n, regxn, regyn);
          ldgNextGridStride(tile_idx_m, tile_idx_n);
          distance_op.template epilog<Policy>(acc, regxn, regyn, tile_idx_n, tile_idx_m);
          epilog_op(acc, regxn, regyn, tile_idx_n, tile_idx_m);
        } else {
          ldgNextGridStride(tile_idx_m, tile_idx_n);
          distance_op.template epilog<Policy>(acc, nullptr, nullptr, tile_idx_n, tile_idx_m);
          epilog_op(acc, nullptr, nullptr, tile_idx_n, tile_idx_m);
        }
      }
      rowEpilog_op(tile_idx_m);
    }
  }
};

template <typename P, typename IdxT, typename T>
dim3 launch_config_generator(IdxT m, IdxT n, std::size_t sMemSize, T func)
{
  int devId = 0;
  fused_l2_check_cuda(cudaGetDevice(&devId));
  int numSMs = 0;
  fused_l2_check_cuda(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, devId));

  int numBlocksPerSm = 0;
  fused_l2_check_cuda(
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocksPerSm, func, P::Nthreads, sMemSize));
  const std::size_t minGridSize = static_cast<std::size_t>(numSMs) * numBlocksPerSm;
  const std::size_t yChunks     = ceil_div<std::size_t>(static_cast<std::size_t>(m), P::Mblk);
  const std::size_t xChunks     = ceil_div<std::size_t>(static_cast<std::size_t>(n), P::Nblk);
  dim3 grid;
  grid.y = static_cast<unsigned>(yChunks > minGridSize ? minGridSize : yChunks);
  grid.x = static_cast<unsigned>(minGridSize <= grid.y ? 1 : xChunks);
  if (grid.x != 1) {
    std::size_t i = 1;
    while (static_cast<std::size_t>(grid.y) * i < minGridSize) {
      ++i;
    }
    grid.x = static_cast<unsigned>(i >= xChunks ? xChunks : i);
  }
  return grid;
}

}  // namespace fused_l2_detail

template <typename AccT>
struct FusedL2Pair {
  uint32_t key;
  AccT value;
};

template <typename Policy, typename Pair, typename myWarpSelect, typename IdxT>
__device__ __forceinline__ void loadAllWarpQShmem(myWarpSelect** heapArr,
                                                  Pair* shDumpKV,
                                                  const IdxT m,
                                                  const unsigned int numOfNN)
{
  const int lid = fused_l2_detail::lane_id();
#pragma unroll
  for (int i = 0; i < Policy::AccRowsPerTh; ++i) {
    const auto rowId = (threadIdx.x / Policy::AccThCols) + i * Policy::AccThRows;
    if (rowId < m) {
#pragma unroll
      for (int j = 0; j < myWarpSelect::kNumWarpQRegisters; ++j) {
        const int idx = j * warpSize + lid;
        if (idx < numOfNN) {
          Pair KVPair          = shDumpKV[rowId * numOfNN + idx];
          heapArr[i]->warpV[j] = KVPair.key;
          heapArr[i]->warpK[j] = KVPair.value;
        }
      }
    }
  }
}

template <typename Policy, typename Pair, typename myWarpSelect>
__device__ __forceinline__ void loadWarpQShmem(myWarpSelect* heapArr,
                                               Pair* shDumpKV,
                                               const int rowId,
                                               const unsigned int numOfNN)
{
  const int lid = fused_l2_detail::lane_id();
#pragma unroll
  for (int j = 0; j < myWarpSelect::kNumWarpQRegisters; ++j) {
    const int idx = j * warpSize + lid;
    if (idx < numOfNN) {
      Pair KVPair       = shDumpKV[rowId * numOfNN + idx];
      heapArr->warpV[j] = KVPair.key;
      heapArr->warpK[j] = KVPair.value;
    }
  }
}

template <typename Policy, typename Pair, typename myWarpSelect, typename IdxT>
__device__ __forceinline__ void storeWarpQShmem(myWarpSelect* heapArr,
                                                Pair* shDumpKV,
                                                const IdxT rowId,
                                                const unsigned int numOfNN)
{
  const int lid = fused_l2_detail::lane_id();

#pragma unroll
  for (int j = 0; j < myWarpSelect::kNumWarpQRegisters; ++j) {
    const int idx = j * warpSize + lid;
    if (idx < numOfNN) {
      Pair otherKV                    = Pair(heapArr->warpV[j], heapArr->warpK[j]);
      shDumpKV[rowId * numOfNN + idx] = otherKV;
    }
  }
}

template <typename Policy, typename Pair, typename myWarpSelect, typename IdxT, typename OutT>
__device__ __forceinline__ void storeWarpQGmem(myWarpSelect** heapArr,
                                               volatile OutT* out_dists,
                                               volatile IdxT* out_inds,
                                               const IdxT m,
                                               const unsigned int numOfNN,
                                               const IdxT starty)
{
  const int lid = fused_l2_detail::lane_id();
#pragma unroll
  for (int i = 0; i < Policy::AccRowsPerTh; ++i) {
    const auto gmemRowId = starty + i * Policy::AccThRows;
    if (gmemRowId < m) {
#pragma unroll
      for (int j = 0; j < myWarpSelect::kNumWarpQRegisters; ++j) {
        const auto idx = j * warpSize + lid;
        if (idx < numOfNN) {
          out_dists[std::size_t(gmemRowId) * numOfNN + idx] = heapArr[i]->warpK[j];
          out_inds[std::size_t(gmemRowId) * numOfNN + idx]  = (IdxT)heapArr[i]->warpV[j];
        }
      }
    }
  }
}

template <typename Policy, typename Pair, typename myWarpSelect, typename IdxT, typename OutT>
__device__ __forceinline__ void loadPrevTopKsGmemWarpQ(myWarpSelect** heapArr,
                                                       volatile OutT* out_dists,
                                                       volatile IdxT* out_inds,
                                                       const IdxT m,
                                                       const unsigned int numOfNN,
                                                       const IdxT starty)
{
  const int lid = fused_l2_detail::lane_id();
#pragma unroll
  for (int i = 0; i < Policy::AccRowsPerTh; ++i) {
    const auto gmemRowId = starty + i * Policy::AccThRows;
    if (gmemRowId < m) {
#pragma unroll
      for (int j = 0; j < myWarpSelect::kNumWarpQRegisters; ++j) {
        const auto idx = j * warpSize + lid;
        if (idx < numOfNN) {
          heapArr[i]->warpK[j] = out_dists[std::size_t(gmemRowId) * numOfNN + idx];
          heapArr[i]->warpV[j] = (uint32_t)out_inds[std::size_t(gmemRowId) * numOfNN + idx];
        }
      }
      static constexpr auto kLaneWarpKTop = myWarpSelect::kNumWarpQRegisters - 1;
      heapArr[i]->warpKTop =
        fused_l2_detail::shfl(heapArr[i]->warpK[kLaneWarpKTop], heapArr[i]->kLane);
    }
  }
}

template <typename AccT, int N>
struct RowAccVals {
  AccT v[N];
};

// Outlined by-value helper keeps the warp queue in registers (STACK:0) while avoiding duplicated
// warp-shuffle / BRA.DIV cold stubs across unrolled row iterations in fusedL2kNN.
template <typename AccT, typename Pair, int NumWarpQRegs>
__device__ __forceinline__
  cuvs::neighbors::detail::faiss_select::KVRegArray<AccT, uint32_t, NumWarpQRegs>
  updateSortedWarpQRegs(
    cuvs::neighbors::detail::faiss_select::KVRegArray<AccT, uint32_t, NumWarpQRegs> warp_q,
    const Pair* allWarpTopKs,
    int rowId,
    int finalNumVals,
    int startId = 0)
{
  constexpr uint32_t mask = 0xffffffffu;
  const int lid           = fused_l2_detail::lane_id();
  // calculate srcLane such that tid 0 -> 31, 1 -> 0,... 31 -> 30.
  // warp around 0 to 31 required for NN > 32
  const auto srcLane = (warpSize + (lid - 1)) & (warpSize - 1);

  for (int k = startId; k < finalNumVals; k++) {
    Pair KVPair = allWarpTopKs[rowId * (256) + k];
#pragma unroll
    for (int i = 0; i < NumWarpQRegs; i++) {
      unsigned activeLanes = __ballot_sync(mask, KVPair.value < warp_q.k[i]);
      if (activeLanes) {
        Pair tempKV;
        tempKV.value               = fused_l2_detail::shfl(warp_q.k[i], srcLane);
        tempKV.key                 = fused_l2_detail::shfl(warp_q.v[i], srcLane);
        const auto firstActiveLane = __ffs(activeLanes) - 1;
        if (firstActiveLane == lid) {
          warp_q.k[i] = KVPair.value;
          warp_q.v[i] = KVPair.key;
        } else if (lid > firstActiveLane) {
          warp_q.k[i] = tempKV.value;
          warp_q.v[i] = tempKV.key;
        }
        if constexpr (NumWarpQRegs > 1) {
          if (i == 0) {
            warp_q.k[1] = __shfl_up_sync(mask, warp_q.k[1], 1);
            warp_q.v[1] = __shfl_up_sync(mask, warp_q.v[1], 1);
            if (lid == 0) {
              warp_q.k[1] = tempKV.value;
              warp_q.v[1] = tempKV.key;
            }
            break;
          }
        }
      }
    }
  }
  return warp_q;
}

template <typename Pair, int NumWarpQRegs, typename myWarpSelect>
__device__ __forceinline__ void updateSortedWarpQ(
  myWarpSelect& heapArr, Pair* allWarpTopKs, int rowId, int finalNumVals, int startId = 0)
{
  using AccT = std::remove_reference_t<decltype(heapArr->warpK[0])>;
  cuvs::neighbors::detail::faiss_select::KVRegArray<AccT, uint32_t, NumWarpQRegs> warp_q;
#pragma unroll
  for (int i = 0; i < NumWarpQRegs; ++i) {
    warp_q.k[i] = heapArr->warpK[i];
    warp_q.v[i] = heapArr->warpV[i];
  }
  warp_q = updateSortedWarpQRegs<AccT, Pair, NumWarpQRegs>(
    warp_q, allWarpTopKs, rowId, finalNumVals, startId);
#pragma unroll
  for (int i = 0; i < NumWarpQRegs; ++i) {
    heapArr->warpK[i] = warp_q.k[i];
    heapArr->warpV[i] = warp_q.v[i];
  }
}

template <typename AccT,
          typename IdxT,
          typename Pair,
          typename Policy,
          int NumWarpQ,
          int NumThreadQ>
__device__ __noinline__ void initRowWarpSelect(RowAccVals<AccT, Policy::AccColsPerTh> vals,
                                               IdxT startx,
                                               IdxT ldd,
                                               unsigned int numOfNN,
                                               Pair* shDumpKV,
                                               int shMemRowId)
{
  constexpr uint32_t mask = 0xffffffffu;
  constexpr auto identity = std::numeric_limits<AccT>::max();
  constexpr auto keyMax   = std::numeric_limits<uint32_t>::max();
  using namespace cuvs::neighbors::detail::faiss_select;
  WarpSelect<AccT, uint32_t, false, Comparator<AccT>, NumWarpQ, NumThreadQ, 32> heap(
    identity, keyMax, numOfNN);

#pragma unroll
  for (int j = 0; j < Policy::AccColsPerTh; ++j) {
    const auto colId = startx + j * Policy::AccThCols;
    Pair otherKV     = {keyMax, identity};
    if (colId < ldd) {
      otherKV.value = vals.v[j];
      otherKV.key   = colId;
    }
    heap.addThreadQ(otherKV.value, otherKV.key);
    if (j >= NumThreadQ - 1) { heap.checkThreadQ(); }
  }

  bool needSort = __any_sync(mask, heap.numVals > 0);
  if (needSort) { heap.reduce(); }
  storeWarpQShmem<Policy, Pair>(&heap, shDumpKV, shMemRowId, numOfNN);
}

template <typename AccT,
          typename OutT,
          typename IdxT,
          typename Policy,
          typename Pair,
          int NumWarpQ,
          int NumThreadQ>
__device__ __forceinline__ void fusedL2RowEpilog(Pair* shDumpKV,
                                                 IdxT m,
                                                 unsigned int numOfNN,
                                                 IdxT gridStrideY,
                                                 volatile OutT* out_dists,
                                                 volatile IdxT* out_inds,
                                                 volatile int* mutexes)
{
  constexpr auto identity = std::numeric_limits<AccT>::max();
  constexpr auto keyMax   = std::numeric_limits<uint32_t>::max();
  using namespace cuvs::neighbors::detail::faiss_select;
  using myWarpSelect =
    WarpSelect<AccT, uint32_t, false, Comparator<AccT>, NumWarpQ, NumThreadQ, 32>;

  const int lid     = threadIdx.x % warpSize;
  const IdxT starty = gridStrideY + (threadIdx.x / Policy::AccThCols);

  if (blockIdx.x == 0) {
    auto cta_processed = 0;
    myWarpSelect heapArr1(identity, keyMax, numOfNN);
    myWarpSelect heapArr2(identity, keyMax, numOfNN);
    myWarpSelect* heapArr[] = {&heapArr1, &heapArr2};
    __syncwarp();

    loadAllWarpQShmem<Policy, Pair>(heapArr, &shDumpKV[0], m, numOfNN);

    while (cta_processed < gridDim.x - 1) {
      if (threadIdx.x == 0) {
        while (atomicCAS((int*)&mutexes[gridStrideY / Policy::Mblk], -2, -1) != -2)
          ;
      }
      __threadfence();
      __syncthreads();

#pragma unroll
      for (int i = 0; i < Policy::AccRowsPerTh; ++i) {
        const auto rowId = starty + i * Policy::AccThRows;
        if (rowId < m) {
#pragma unroll
          for (int j = 0; j < myWarpSelect::kNumWarpQRegisters; ++j) {
            Pair otherKV;
            otherKV.value  = identity;
            otherKV.key    = keyMax;
            const auto idx = j * warpSize + lid;
            if (idx < numOfNN) {
              otherKV.value         = out_dists[rowId * numOfNN + idx];
              otherKV.key           = (uint32_t)out_inds[rowId * numOfNN + idx];
              const auto shMemRowId = (threadIdx.x / Policy::AccThCols) + i * Policy::AccThRows;
              shDumpKV[shMemRowId * numOfNN + idx] = otherKV;
            }
          }
        }
      }
      __threadfence();
      __syncthreads();

      if (threadIdx.x == 0) { atomicExch((int*)&mutexes[gridStrideY / Policy::Mblk], 0); }
      __threadfence();

#pragma unroll
      for (int i = 0; i < Policy::AccRowsPerTh; ++i) {
        const auto rowId = starty + i * Policy::AccThRows;
        if (rowId < m) {
#pragma unroll
          for (int j = 0; j < myWarpSelect::kNumWarpQRegisters; ++j) {
            Pair otherKV;
            otherKV.value  = identity;
            otherKV.key    = keyMax;
            const auto idx = j * warpSize + lid;
            if (idx < numOfNN) {
              const auto shMemRowId = (threadIdx.x / Policy::AccThCols) + i * Policy::AccThRows;
              otherKV               = shDumpKV[shMemRowId * numOfNN + idx];
            }
            heapArr[i]->add(otherKV.value, otherKV.key);
          }
        }
      }
      cta_processed++;
    }
#pragma unroll
    for (int i = 0; i < Policy::AccRowsPerTh; ++i) {
      const auto rowId = starty + i * Policy::AccThRows;
      if (rowId < m) {
        bool needSort = (heapArr[i]->numVals > 0);
        needSort      = __any_sync(0xffffffff, needSort);
        if (needSort) { heapArr[i]->reduce(); }
      }
    }
    storeWarpQGmem<Policy, Pair>(heapArr, out_dists, out_inds, m, numOfNN, starty);
  } else {
    if (threadIdx.x == 0) {
      while (atomicCAS((int*)&mutexes[gridStrideY / Policy::Mblk], 0, 1) != 0)
        ;
    }
    __threadfence();
    __syncthreads();

#pragma unroll
    for (int i = 0; i < Policy::AccRowsPerTh; ++i) {
      const auto rowId = starty + i * Policy::AccThRows;
      if (rowId < m) {
        for (int idx = lid; idx < numOfNN; idx += warpSize) {
          const auto shMemRowId = (threadIdx.x / Policy::AccThCols) + i * Policy::AccThRows;
          Pair KVPair           = shDumpKV[shMemRowId * numOfNN + idx];
          out_dists[rowId * numOfNN + idx] = KVPair.value;
          out_inds[rowId * numOfNN + idx]  = (IdxT)KVPair.key;
        }
      }
    }
    __threadfence();
    __syncthreads();

    if (threadIdx.x == 0) { atomicExch((int*)&mutexes[gridStrideY / Policy::Mblk], -2); }
    __threadfence();
  }
}

template <typename DataT,
          typename OutT,
          typename IdxT,
          typename Policy,
          typename OpT,
          typename FinalLambda,
          int NumWarpQ,
          int NumThreadQ,
          bool usePrevTopKs = false,
          bool isRowMajor   = true>
__launch_bounds__(Policy::Nthreads, 2) __global__ void fusedL2kNN(const DataT* x,
                                                                  const DataT* y,
                                                                  const OutT* _xn,
                                                                  const OutT* _yn,
                                                                  const IdxT m,
                                                                  const IdxT n,
                                                                  const IdxT k,
                                                                  const IdxT lda,
                                                                  const IdxT ldb,
                                                                  const IdxT ldd,
                                                                  OpT distance_op,
                                                                  FinalLambda fin_op,
                                                                  unsigned int numOfNN,
                                                                  volatile int* mutexes,
                                                                  volatile OutT* out_dists,
                                                                  volatile IdxT* out_inds)
{
  using AccT = typename OpT::AccT;
  extern __shared__ char smem[];

  using Pair              = FusedL2Pair<AccT>;
  constexpr auto identity = std::numeric_limits<AccT>::max();
  constexpr auto keyMax   = std::numeric_limits<uint32_t>::max();
  constexpr auto Dir      = false;
  using namespace cuvs::neighbors::detail::faiss_select;
  typedef WarpSelect<AccT, uint32_t, Dir, Comparator<AccT>, NumWarpQ, NumThreadQ, 32> myWarpSelect;

  auto rowEpilog_lambda = [m, numOfNN, out_dists, out_inds, mutexes] __device__(IdxT gridStrideY) {
    if (gridDim.x == 1) { return; }
    int smem_offset = OpT::template shared_mem_size<Policy>();
    Pair* shDumpKV  = (Pair*)(&smem[smem_offset]);
    fusedL2RowEpilog<AccT, OutT, IdxT, Policy, Pair, NumWarpQ, NumThreadQ>(
      shDumpKV, m, numOfNN, gridStrideY, out_dists, out_inds, mutexes);
  };

  // epilogue operation lambda for final value calculation
  auto epilog_lambda =
    [&distance_op, numOfNN, m, n, ldd, out_dists, out_inds, keyMax, identity] __device__(
      AccT acc[Policy::AccRowsPerTh][Policy::AccColsPerTh],
      OutT * regxn,
      OutT * regyn,
      IdxT gridStrideX,
      IdxT gridStrideY) {
      // Use ::template to disambiguate (See:
      // https://en.cppreference.com/w/cpp/language/dependent_name)
      int smem_offset = OpT::template shared_mem_size<Policy>();
      Pair* shDumpKV  = (Pair*)(&smem[smem_offset]);

      constexpr uint32_t mask = 0xffffffffu;
      const IdxT starty       = gridStrideY + (threadIdx.x / Policy::AccThCols);
      const IdxT startx       = gridStrideX + (threadIdx.x % Policy::AccThCols);
      const int lid           = fused_l2_detail::lane_id();

      if (gridStrideX > blockIdx.x * Policy::Nblk) {
        AccT warpKTop[Policy::AccRowsPerTh];
#pragma unroll
        for (int i = 0; i < Policy::AccRowsPerTh; ++i) {
          const auto rowId = (threadIdx.x / Policy::AccThCols) + i * Policy::AccThRows;
          Pair tempKV      = shDumpKV[(rowId * numOfNN) + numOfNN - 1];
          warpKTop[i]      = tempKV.value;
        }

        // total vals can at most be 256, (32*8)
        int numValsWarpTopK[Policy::AccRowsPerTh];
        int anyWarpTopKs = 0;
#pragma unroll
        for (int i = 0; i < Policy::AccRowsPerTh; ++i) {
          const auto rowId   = starty + i * Policy::AccThRows;
          numValsWarpTopK[i] = 0;
          if (rowId < m) {
#pragma unroll
            for (int j = 0; j < Policy::AccColsPerTh; ++j) {
              const auto colId = startx + j * Policy::AccThCols;
              if (colId < ldd) {
                if (acc[i][j] < warpKTop[i]) { numValsWarpTopK[i]++; }
              }
            }
            anyWarpTopKs += numValsWarpTopK[i];
          }
        }
        anyWarpTopKs = __syncthreads_or(anyWarpTopKs > 0);
        if (anyWarpTopKs) {
          Pair* allWarpTopKs = (Pair*)(&smem[0]);
          uint32_t needScanSort[Policy::AccRowsPerTh];
          KVRegArray<AccT, uint32_t, myWarpSelect::kNumWarpQRegisters> warpQ[Policy::AccRowsPerTh];

#pragma unroll
          for (int i = 0; i < Policy::AccRowsPerTh; ++i) {
            const auto gmemRowId = starty + i * Policy::AccThRows;
            needScanSort[i]      = 0;
            if (gmemRowId < m) {
              int myVals      = numValsWarpTopK[i];
              needScanSort[i] = __ballot_sync(mask, myVals > 0);
              if (needScanSort[i]) {
#pragma unroll
                for (unsigned int k = 1; k <= 16; k *= 2) {
                  const unsigned int n = __shfl_up_sync(mask, numValsWarpTopK[i], k);
                  if (lid >= k) { numValsWarpTopK[i] += n; }
                }
              }
              // As each thread will know its total vals to write.
              // we only store its starting location.
              numValsWarpTopK[i] -= myVals;
            }

            if (needScanSort[i]) {
              const auto rowId = (threadIdx.x / Policy::AccThCols) + i * Policy::AccThRows;
              if (gmemRowId < m) {
                if (needScanSort[i] & ((uint32_t)1 << lid)) {
#pragma unroll
                  for (int j = 0; j < Policy::AccColsPerTh; ++j) {
                    const auto colId = startx + j * Policy::AccThCols;
                    if (colId < ldd) {
                      if (acc[i][j] < warpKTop[i]) {
                        Pair otherKV = {static_cast<uint32_t>(colId), acc[i][j]};
                        allWarpTopKs[rowId * (256) + numValsWarpTopK[i]] = otherKV;
                        numValsWarpTopK[i]++;
                      }
                    }
                  }
                }
                __syncwarp();
                const int finalNumVals = fused_l2_detail::shfl(numValsWarpTopK[i], 31);
#pragma unroll
                for (int j = 0; j < myWarpSelect::kNumWarpQRegisters; ++j) {
                  const auto idx = j * warpSize + lid;
                  if (idx < numOfNN) {
                    Pair kv       = shDumpKV[rowId * numOfNN + idx];
                    warpQ[i].k[j] = kv.value;
                    warpQ[i].v[j] = kv.key;
                  } else {
                    warpQ[i].k[j] = identity;
                    warpQ[i].v[j] = keyMax;
                  }
                }
                warpQ[i] = updateSortedWarpQRegs<AccT, Pair, myWarpSelect::kNumWarpQRegisters>(
                  warpQ[i], &allWarpTopKs[0], rowId, finalNumVals, 0);
              }
            }
          }
          __syncthreads();
#pragma unroll
          for (int i = 0; i < Policy::AccRowsPerTh; ++i) {
            if (needScanSort[i]) {
              const auto rowId     = (threadIdx.x / Policy::AccThCols) + i * Policy::AccThRows;
              const auto gmemRowId = starty + i * Policy::AccThRows;
              if (gmemRowId < m) {
#pragma unroll
                for (int j = 0; j < myWarpSelect::kNumWarpQRegisters; ++j) {
                  const auto idx = j * warpSize + lid;
                  if (idx < numOfNN) {
                    Pair kv;
                    kv.value                        = warpQ[i].k[j];
                    kv.key                          = warpQ[i].v[j];
                    shDumpKV[rowId * numOfNN + idx] = kv;
                  }
                }
              }
            }
          }
        }
      } else {
#pragma unroll
        for (int i = 0; i < Policy::AccRowsPerTh; ++i) {
          const auto gmemRowId  = starty + i * Policy::AccThRows;
          const auto shMemRowId = (threadIdx.x / Policy::AccThCols) + i * Policy::AccThRows;
          if (gmemRowId < m) {
            RowAccVals<AccT, Policy::AccColsPerTh> row_vals;
#pragma unroll
            for (int j = 0; j < Policy::AccColsPerTh; ++j) {
              row_vals.v[j] = acc[i][j];
            }
            initRowWarpSelect<AccT, IdxT, Pair, Policy, NumWarpQ, NumThreadQ>(
              row_vals, startx, ldd, numOfNN, shDumpKV, shMemRowId);
          }
        }
      }

      if (((gridStrideX + Policy::Nblk * gridDim.x) >= n) && gridDim.x == 1) {
      // This is last iteration of grid stride X
#pragma unroll
        for (int i = 0; i < Policy::AccRowsPerTh; ++i) {
          const auto rowId = starty + i * Policy::AccThRows;
          if (rowId < m) {
            const auto shMemRowId = (threadIdx.x / Policy::AccThCols) + i * Policy::AccThRows;
            for (unsigned int idx = lid; idx < numOfNN; idx += warpSize) {
              const Pair kv                    = shDumpKV[shMemRowId * numOfNN + idx];
              out_dists[rowId * numOfNN + idx] = kv.value;
              out_inds[rowId * numOfNN + idx]  = static_cast<IdxT>(kv.key);
            }
          }
        }
      }
    };

  fused_l2_detail::PairwiseDistancesRowMajor<DataT,
                                             OutT,
                                             IdxT,
                                             Policy,
                                             OpT,
                                             decltype(epilog_lambda),
                                             FinalLambda,
                                             decltype(rowEpilog_lambda)>
    obj(x,
        y,
        m,
        n,
        k,
        lda,
        ldb,
        ldd,
        _xn,
        _yn,
        nullptr,  // output ptr, can be null as write_out == false.
        smem,
        distance_op,
        epilog_lambda,
        fin_op,
        rowEpilog_lambda);
  obj.run();
}

template <typename DataT,
          typename AccT,
          typename OutT,
          typename IdxT,
          int VecLen,
          bool usePrevTopKs,
          bool isRowMajor>
void fusedL2UnexpKnnImpl(const DataT* x,
                         const DataT* y,
                         IdxT m,
                         IdxT n,
                         IdxT k,
                         IdxT lda,
                         IdxT ldb,
                         IdxT ldd,
                         bool sqrt,
                         OutT* out_dists,
                         IdxT* out_inds,
                         IdxT numOfNN,
                         cudaStream_t stream,
                         void* workspace,
                         size_t& worksize)
{
  using KPolicy = fused_l2_detail::Policy2x8F32;

  static_assert(isRowMajor, "Only Row major inputs are allowed");

  dim3 blk(KPolicy::Nthreads);
  // Accumulation operation lambda
  using Pair = FusedL2Pair<AccT>;

  fused_l2_detail::L2UnexpOp<DataT, AccT, IdxT> distance_op{sqrt};
  fused_l2_detail::IdentityOp fin_op{};

  if constexpr (isRowMajor) {
    constexpr auto fusedL2UnexpKnn32RowMajor = fusedL2kNN<DataT,
                                                          OutT,
                                                          IdxT,
                                                          KPolicy,
                                                          decltype(distance_op),
                                                          decltype(fin_op),
                                                          32,
                                                          2,
                                                          usePrevTopKs,
                                                          isRowMajor>;
    constexpr auto fusedL2UnexpKnn64RowMajor = fusedL2kNN<DataT,
                                                          OutT,
                                                          IdxT,
                                                          KPolicy,
                                                          decltype(distance_op),
                                                          decltype(fin_op),
                                                          64,
                                                          3,
                                                          usePrevTopKs,
                                                          isRowMajor>;

    auto fusedL2UnexpKnnRowMajor = fusedL2UnexpKnn32RowMajor;
    if (numOfNN <= 32) {
      fusedL2UnexpKnnRowMajor = fusedL2UnexpKnn32RowMajor;
    } else if (numOfNN <= 64) {
      fusedL2UnexpKnnRowMajor = fusedL2UnexpKnn64RowMajor;
    } else {
      if (!(numOfNN <= 64)) { fused_l2_fail("fusedL2kNN: num of nearest neighbors must be <= 64"); }
    }

    const auto sharedMemSize =
      distance_op.template shared_mem_size<KPolicy>() + KPolicy::Mblk * numOfNN * sizeof(Pair);

    dim3 grid = fused_l2_detail::launch_config_generator<KPolicy>(
      m, n, sharedMemSize, fusedL2UnexpKnnRowMajor);

    if (grid.x > 1) {
      const auto numMutexes = fused_l2_detail::ceil_div<int>(m, KPolicy::Mblk);
      if (workspace == nullptr || worksize < (sizeof(int32_t) * numMutexes)) {
        worksize = sizeof(int32_t) * numMutexes;
        return;
      } else {
        fused_l2_check_cuda(cudaMemsetAsync(workspace, 0, sizeof(int32_t) * numMutexes, stream));
      }
    }

    fusedL2UnexpKnnRowMajor<<<grid, blk, sharedMemSize, stream>>>(x,
                                                                  y,
                                                                  nullptr,
                                                                  nullptr,
                                                                  m,
                                                                  n,
                                                                  k,
                                                                  lda,
                                                                  ldb,
                                                                  ldd,
                                                                  distance_op,
                                                                  fin_op,
                                                                  (uint32_t)numOfNN,
                                                                  (int*)workspace,
                                                                  out_dists,
                                                                  out_inds);
  } else {
  }

  fused_l2_check_cuda(cudaGetLastError());
}

template <typename DataT,
          typename AccT,
          typename OutT,
          typename IdxT,
          bool usePrevTopKs,
          bool isRowMajor>
void fusedL2UnexpKnn(IdxT m,
                     IdxT n,
                     IdxT k,
                     IdxT lda,
                     IdxT ldb,
                     IdxT ldd,
                     const DataT* x,
                     const DataT* y,
                     bool sqrt,
                     OutT* out_dists,
                     IdxT* out_inds,
                     IdxT numOfNN,
                     cudaStream_t stream,
                     void* workspace,
                     size_t& worksize)
{
  fusedL2UnexpKnnImpl<DataT, AccT, OutT, IdxT, 1, usePrevTopKs, isRowMajor>(
    x, y, m, n, k, lda, ldb, ldd, sqrt, out_dists, out_inds, numOfNN, stream, workspace, worksize);
}

template <typename DataT,
          typename AccT,
          typename OutT,
          typename IdxT,
          int VecLen,
          bool usePrevTopKs,
          bool isRowMajor>
void fusedL2ExpKnnImpl(const DataT* x,
                       const DataT* y,
                       const AccT* xn,
                       const AccT* yn,
                       IdxT m,
                       IdxT n,
                       IdxT k,
                       IdxT lda,
                       IdxT ldb,
                       IdxT ldd,
                       bool sqrt,
                       OutT* out_dists,
                       IdxT* out_inds,
                       IdxT numOfNN,
                       cudaStream_t stream,
                       void* workspace,
                       size_t& worksize)
{
  using KPolicy = fused_l2_detail::Policy2x8F32;

  static_assert(isRowMajor, "Only Row major inputs are allowed");

  if (((x != y) && (worksize < static_cast<size_t>(m + n) * sizeof(AccT))) ||
      (worksize < static_cast<size_t>(m) * sizeof(AccT))) {
    fused_l2_fail("workspace size error");
  }
  if (workspace == nullptr) { fused_l2_fail("workspace is null"); }

  dim3 blk(KPolicy::Nthreads);

  using Pair = FusedL2Pair<AccT>;

  fused_l2_detail::L2ExpOp<DataT, AccT, IdxT> distance_op{sqrt};
  fused_l2_detail::IdentityOp fin_op{};

  if constexpr (isRowMajor) {
    constexpr auto fusedL2ExpKnn32RowMajor = fusedL2kNN<DataT,
                                                        OutT,
                                                        IdxT,
                                                        KPolicy,
                                                        decltype(distance_op),
                                                        decltype(fin_op),
                                                        32,
                                                        2,
                                                        usePrevTopKs,
                                                        isRowMajor>;
    constexpr auto fusedL2ExpKnn64RowMajor = fusedL2kNN<DataT,
                                                        OutT,
                                                        IdxT,
                                                        KPolicy,
                                                        decltype(distance_op),
                                                        decltype(fin_op),
                                                        64,
                                                        3,
                                                        usePrevTopKs,
                                                        isRowMajor>;

    auto fusedL2ExpKnnRowMajor = fusedL2ExpKnn32RowMajor;
    if (numOfNN <= 32) {
      fusedL2ExpKnnRowMajor = fusedL2ExpKnn32RowMajor;
    } else if (numOfNN <= 64) {
      fusedL2ExpKnnRowMajor = fusedL2ExpKnn64RowMajor;
    } else {
      if (!(numOfNN <= 64)) { fused_l2_fail("fusedL2kNN: num of nearest neighbors must be <= 64"); }
    }

    const auto sharedMemSize =
      distance_op.template shared_mem_size<KPolicy>() + (KPolicy::Mblk * numOfNN * sizeof(Pair));
    dim3 grid =
      fused_l2_detail::launch_config_generator<KPolicy>(m, n, sharedMemSize, fusedL2ExpKnnRowMajor);
    int32_t* mutexes = nullptr;
    if (grid.x > 1) {
      const auto numMutexes   = fused_l2_detail::ceil_div<int>(m, KPolicy::Mblk);
      const auto normsSize    = (x != y) ? (m + n) * sizeof(AccT) : n * sizeof(AccT);
      const auto requiredSize = sizeof(int32_t) * numMutexes + normsSize;
      if (worksize < requiredSize) {
        worksize = requiredSize;
        return;
      } else {
        mutexes = (int32_t*)((char*)workspace + normsSize);
        fused_l2_check_cuda(cudaMemsetAsync(mutexes, 0, sizeof(int32_t) * numMutexes, stream));
      }
    }

#ifndef CUVS_FUSED_L2_KNN_KERNELS_ONLY
    // calculate norms if they haven't been passed in
    if (!xn) {
      AccT* xn_ = (AccT*)workspace;
      workspace = xn_ + m;
      cuvs::core::detail::row_l2_norm(
        stream, x, xn_, static_cast<int64_t>(m), static_cast<int64_t>(k), false);
      xn = xn_;
    }
    if (!yn) {
      if (x == y) {
        yn = xn;
      } else {
        AccT* yn_ = (AccT*)(workspace);
        cuvs::core::detail::row_l2_norm(
          stream, y, yn_, static_cast<int64_t>(n), static_cast<int64_t>(k), false);
        yn = yn_;
      }
    }
#endif

    fusedL2ExpKnnRowMajor<<<grid, blk, sharedMemSize, stream>>>(x,
                                                                y,
                                                                xn,
                                                                yn,
                                                                m,
                                                                n,
                                                                k,
                                                                lda,
                                                                ldb,
                                                                ldd,
                                                                distance_op,
                                                                fin_op,
                                                                (uint32_t)numOfNN,
                                                                mutexes,
                                                                out_dists,
                                                                out_inds);
  } else {
  }

  fused_l2_check_cuda(cudaGetLastError());
}

template <typename DataT,
          typename AccT,
          typename OutT,
          typename IdxT,
          bool usePrevTopKs,
          bool isRowMajor>
void fusedL2ExpKnn(IdxT m,
                   IdxT n,
                   IdxT k,
                   IdxT lda,
                   IdxT ldb,
                   IdxT ldd,
                   const DataT* x,
                   const DataT* y,
                   const AccT* xn,
                   const AccT* yn,
                   bool sqrt,
                   OutT* out_dists,
                   IdxT* out_inds,
                   IdxT numOfNN,
                   cudaStream_t stream,
                   void* workspace,
                   size_t& worksize)
{
  fusedL2ExpKnnImpl<DataT, AccT, OutT, IdxT, 1, usePrevTopKs, isRowMajor>(x,
                                                                          y,
                                                                          xn,
                                                                          yn,
                                                                          m,
                                                                          n,
                                                                          k,
                                                                          lda,
                                                                          ldb,
                                                                          ldd,
                                                                          sqrt,
                                                                          out_dists,
                                                                          out_inds,
                                                                          numOfNN,
                                                                          stream,
                                                                          workspace,
                                                                          worksize);
}

/**
 * Compute the k-nearest neighbors using L2 expanded/unexpanded distance.

 * @tparam value_idx
 * @tparam value_t
 * @param[out] out_inds output indices array on device (size n_query_rows * k)
 * @param[out] out_dists output dists array on device (size n_query_rows * k)
 * @param[in] index input index array on device (size n_index_rows * D)
 * @param[in] query input query array on device (size n_query_rows * D)
 * @param[in] n_index_rows number of rows in index array
 * @param[in] n_query_rows number of rows in query array
 * @param[in] k number of closest neighbors to return
 * @param[in] rowMajorIndex are the index arrays in row-major layout?
 * @param[in] rowMajorQuery are the query array in row-major layout?
 * @param[in] stream stream to order kernel launch
 */
#ifndef CUVS_FUSED_L2_KNN_KERNELS_ONLY
template <typename value_idx,
          typename value_t,
          bool usePrevTopKs   = false,
          typename distance_t = float>
void fusedL2Knn(size_t D,
                value_idx* out_inds,
                distance_t* out_dists,
                const value_t* index,
                const value_t* query,
                size_t n_index_rows,
                size_t n_query_rows,
                int k,
                bool rowMajorIndex,
                bool rowMajorQuery,
                cudaStream_t stream,
                cuvs::distance::DistanceType metric,
                const distance_t* index_norms = NULL,
                const distance_t* query_norms = NULL)
{
  // Validate the input data
  ASSERT(k > 0, "l2Knn: k must be > 0");
  ASSERT(D > 0, "l2Knn: D must be > 0");
  ASSERT(n_index_rows > 0, "l2Knn: n_index_rows must be > 0");
  ASSERT(index, "l2Knn: index must be provided (passed null)");
  ASSERT(n_query_rows > 0, "l2Knn: n_query_rows must be > 0");
  ASSERT(query, "l2Knn: query must be provided (passed null)");
  ASSERT(out_dists, "l2Knn: out_dists must be provided (passed null)");
  ASSERT(out_inds, "l2Knn: out_inds must be provided (passed null)");
  // Currently we only support same layout for x & y inputs.
  ASSERT(rowMajorIndex == rowMajorQuery,
         "l2Knn: rowMajorIndex and rowMajorQuery should have same layout");
  // TODO: Add support for column major layout
  ASSERT(rowMajorIndex == true, "l2Knn: only rowMajor inputs are supported for now.");

  // Even for L2 Sqrt distance case we use non-sqrt version as FAISS bfKNN only support
  // non-sqrt metric & some tests in RAFT/cuML (like Linkage) fails if we use L2 sqrt.
  constexpr bool sqrt = false;

  size_t worksize = 0, tempWorksize = 0;
  rmm::device_uvector<char> workspace(worksize, stream);
  value_idx lda = D, ldb = D, ldd = n_index_rows;
  // <cuvs::distance::DistanceType::L2Expanded, float, float, float, value_idx>
  switch (metric) {
    case cuvs::distance::DistanceType::L2SqrtExpanded:
    case cuvs::distance::DistanceType::L2Expanded:
      // half expanded L2 routes through tiled GEMM (knn_brute_force.cuh), so avoid instantiating
      // the dead half fusedL2ExpKnn kernels.
      if constexpr (!std::is_same_v<value_t, half>) {
        tempWorksize = (n_query_rows + n_index_rows) * sizeof(distance_t);
        worksize     = tempWorksize;
        workspace.resize(worksize, stream);
        fusedL2ExpKnn<value_t, distance_t, distance_t, value_idx, usePrevTopKs, true>(
          n_query_rows,
          n_index_rows,
          D,
          lda,
          ldb,
          ldd,
          query,
          index,
          query_norms,
          index_norms,
          sqrt,
          out_dists,
          out_inds,
          k,
          stream,
          workspace.data(),
          worksize);
        if (worksize > tempWorksize) {
          workspace.resize(worksize, stream);
          fusedL2ExpKnn<value_t, distance_t, distance_t, value_idx, usePrevTopKs, true>(
            n_query_rows,
            n_index_rows,
            D,
            lda,
            ldb,
            ldd,
            query,
            index,
            query_norms,
            index_norms,
            sqrt,
            out_dists,
            out_inds,
            k,
            stream,
            workspace.data(),
            worksize);
        }
      } else {
        RAFT_FAIL("fusedL2Knn does not support L2Expanded or L2SqrtExpanded for half");
      }
      break;
    case cuvs::distance::DistanceType::L2Unexpanded:
    case cuvs::distance::DistanceType::L2SqrtUnexpanded:
      fusedL2UnexpKnn<value_t, distance_t, distance_t, value_idx, usePrevTopKs, true>(
        n_query_rows,
        n_index_rows,
        D,
        lda,
        ldb,
        ldd,
        query,
        index,
        sqrt,
        out_dists,
        out_inds,
        k,
        stream,
        workspace.data(),
        worksize);
      if (worksize) {
        workspace.resize(worksize, stream);
        fusedL2UnexpKnn<value_t, distance_t, distance_t, value_idx, usePrevTopKs, true>(
          n_query_rows,
          n_index_rows,
          D,
          lda,
          ldb,
          ldd,
          query,
          index,
          sqrt,
          out_dists,
          out_inds,
          k,
          stream,
          workspace.data(),
          worksize);
      }
      break;
    default: printf("only L2 distance metric is supported\n"); break;
  };
}

#endif  // !CUVS_FUSED_L2_KNN_KERNELS_ONLY

}  // namespace cuvs::neighbors::detail
