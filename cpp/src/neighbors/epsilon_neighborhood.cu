/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "epsilon_neighborhood_kernels.hpp"

#include <raft/core/operators.hpp>
#include <raft/linalg/contractions.cuh>
#include <raft/util/cuda_dev_essentials.cuh>
#include <raft/util/device_utils.cuh>

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::neighbors::epsilon_neighborhood::detail {
namespace {

template <typename DataT,
          typename IdxT,
          typename Policy,
          typename BaseClass = raft::linalg::Contractions_NT<DataT, IdxT, Policy>>
struct EpsUnexpL2SqNeighborhood : public BaseClass {
 private:
  typedef Policy P;

  bool* adj;
  DataT eps;
  void* vd;
  bool vd_is_64bit;

  char* smem;  // for final reductions

  DataT acc[P::AccRowsPerTh][P::AccColsPerTh];

  size_t n_blocks_y;
  size_t block_x;
  size_t block_y;

 public:
  DI EpsUnexpL2SqNeighborhood(bool* _adj,
                              void* _vd,
                              bool _vd_is_64bit,
                              const DataT* _x,
                              const DataT* _y,
                              IdxT _m,
                              IdxT _n,
                              IdxT _k,
                              DataT _eps,
                              char* _smem,
                              size_t _n_blocks_y)
    : BaseClass(_x, _y, _m, _n, _k, _smem),
      adj(_adj),
      eps(_eps),
      vd(_vd),
      vd_is_64bit(_vd_is_64bit),
      smem(_smem),
      n_blocks_y(_n_blocks_y)
  {
    block_x = static_cast<size_t>(blockIdx.x) / n_blocks_y;
    block_y = static_cast<size_t>(blockIdx.x) % n_blocks_y;
  }

  DI void run()
  {
    prolog();
    loop();
    epilog();
  }

 private:
  DI void prolog()
  {
    this->ldgXY(block_x * P::Mblk, block_y * P::Nblk, 0);
#pragma unroll
    for (int i = 0; i < P::AccRowsPerTh; ++i) {
#pragma unroll
      for (int j = 0; j < P::AccColsPerTh; ++j) {
        acc[i][j] = BaseClass::Zero();
      }
    }
    this->stsXY();
    __syncthreads();
    this->switch_write_buffer();
  }

  DI void loop()
  {
    for (int kidx = P::Kblk; kidx < this->k; kidx += P::Kblk) {
      this->ldgXY(block_x * P::Mblk, block_y * P::Nblk, kidx);
      accumulate();  // on the previous k-block
      this->stsXY();
      __syncthreads();
      this->switch_write_buffer();
      this->switch_read_buffer();
    }
    accumulate();  // last iteration
  }

  DI void epilog()
  {
    IdxT startx = block_x * P::Mblk + this->accrowid;
    IdxT starty = block_y * P::Nblk + this->acccolid;
    IdxT sums[P::AccRowsPerTh];
#pragma unroll
    for (int i = 0; i < P::AccRowsPerTh; ++i) {
      sums[i]  = 0;
      auto xid = startx + i * P::AccThRows;
#pragma unroll
      for (int j = 0; j < P::AccColsPerTh; ++j) {
        auto yid      = starty + j * P::AccThCols;
        auto is_neigh = acc[i][j] <= eps;
        if (xid < this->m && yid < this->n) {
          adj[xid * this->n + yid] = is_neigh;
          sums[i] += is_neigh;
        }
      }
    }
    if (vd != nullptr) { updateVertexDegree(sums); }
  }

  DI void accumulate()
  {
#pragma unroll
    for (int ki = 0; ki < P::Kblk; ki += P::Veclen) {
      this->ldsXY(ki);
#pragma unroll
      for (int i = 0; i < P::AccRowsPerTh; ++i) {
#pragma unroll
        for (int j = 0; j < P::AccColsPerTh; ++j) {
#pragma unroll
          for (int v = 0; v < P::Veclen; ++v) {
            auto diff = this->regx[i][v] - this->regy[j][v];
            acc[i][j] += diff * diff;
          }
        }
      }
    }
  }

  DI void updateVertexDegree(IdxT (&sums)[P::AccRowsPerTh])
  {
    __syncthreads();
    int gid       = this->accrowid;
    int lid       = this->acccolid;
    auto cidx     = block_x * P::Mblk + gid;
    IdxT totalSum = 0;
#pragma unroll
    for (int i = 0; i < P::AccRowsPerTh; ++i) {
      auto cid = cidx + i * P::AccThRows;
      sums[i]  = raft::logicalWarpReduce<P::AccThCols>(sums[i], raft::add_op());
      if (lid == 0 && cid < this->m) {
        atomicUpdate(cid, sums[i]);
        totalSum += sums[i];
      }
      __syncthreads();
    }
    totalSum = raft::blockReduce<IdxT>(totalSum, smem);
    if (threadIdx.x == 0) { atomicUpdate(this->m, totalSum); }
  }

  DI void atomicUpdate(IdxT addrId, IdxT val)
  {
    if (vd_is_64bit) {
      auto* vd64 = static_cast<unsigned long long*>(vd);
      atomicAdd(vd64 + addrId, static_cast<unsigned long long>(val));
    } else {
      auto* vd32 = static_cast<unsigned*>(vd);
      atomicAdd(vd32 + addrId, static_cast<unsigned>(val));
    }
  }
};

template <typename DataT, typename IdxT, typename Policy>
__launch_bounds__(Policy::Nthreads, 2) __global__ void epsUnexpL2SqNeighKernel(bool* adj,
                                                                               void* vd,
                                                                               bool vd_is_64bit,
                                                                               const DataT* x,
                                                                               const DataT* y,
                                                                               IdxT m,
                                                                               IdxT n,
                                                                               IdxT k,
                                                                               DataT eps,
                                                                               size_t n_blocks_y)
{
  extern __shared__ char smem[];
  EpsUnexpL2SqNeighborhood<DataT, IdxT, Policy> obj(
    adj, vd, vd_is_64bit, x, y, m, n, k, eps, smem, n_blocks_y);
  obj.run();
}

template <typename DataT, int VecLen>
cudaError_t epsUnexpL2SqNeighImpl(bool* adj,
                                  void* vd,
                                  bool vd_is_64bit,
                                  const DataT* x,
                                  const DataT* y,
                                  int64_t m,
                                  int64_t n,
                                  int64_t k,
                                  DataT eps,
                                  cudaStream_t stream)
{
  using Policy      = typename raft::linalg::Policy4x4<DataT, VecLen>::Policy;
  size_t n_blocks_x = (static_cast<size_t>(m) + Policy::Mblk - 1) / Policy::Mblk;
  size_t n_blocks_y = (static_cast<size_t>(n) + Policy::Nblk - 1) / Policy::Nblk;
  dim3 grid(static_cast<unsigned int>(n_blocks_x * n_blocks_y));
  dim3 blk(Policy::Nthreads);
  epsUnexpL2SqNeighKernel<DataT, int64_t, Policy>
    <<<grid, blk, Policy::SmemSize, stream>>>(adj, vd, vd_is_64bit, x, y, m, n, k, eps, n_blocks_y);
  return cudaGetLastError();
}

}  // namespace

template <typename DataT>
cudaError_t launch_eps_unexp_l2_sq_neighborhood(bool* adj,
                                                void* vd,
                                                bool vd_is_64bit,
                                                const DataT* x,
                                                const DataT* y,
                                                int64_t m,
                                                int64_t n,
                                                int64_t k,
                                                DataT eps,
                                                cudaStream_t stream)
{
  if (vd != nullptr) {
    const size_t elem_size = vd_is_64bit ? sizeof(int64_t) : sizeof(int);
    auto err               = cudaMemsetAsync(vd, 0, static_cast<size_t>(m + 1) * elem_size, stream);
    if (err != cudaSuccess) { return err; }
  }

  const size_t bytes = sizeof(DataT) * static_cast<size_t>(k);
  if (16 % sizeof(DataT) == 0 && bytes % 16 == 0) {
    return epsUnexpL2SqNeighImpl<DataT, 16 / sizeof(DataT)>(
      adj, vd, vd_is_64bit, x, y, m, n, k, eps, stream);
  } else if (8 % sizeof(DataT) == 0 && bytes % 8 == 0) {
    return epsUnexpL2SqNeighImpl<DataT, 8 / sizeof(DataT)>(
      adj, vd, vd_is_64bit, x, y, m, n, k, eps, stream);
  } else {
    return epsUnexpL2SqNeighImpl<DataT, 1>(adj, vd, vd_is_64bit, x, y, m, n, k, eps, stream);
  }
}

template cudaError_t launch_eps_unexp_l2_sq_neighborhood<float>(
  bool*, void*, bool, const float*, const float*, int64_t, int64_t, int64_t, float, cudaStream_t);
template cudaError_t launch_eps_unexp_l2_sq_neighborhood<double>(bool*,
                                                                 void*,
                                                                 bool,
                                                                 const double*,
                                                                 const double*,
                                                                 int64_t,
                                                                 int64_t,
                                                                 int64_t,
                                                                 double,
                                                                 cudaStream_t);

}  // namespace cuvs::neighbors::epsilon_neighborhood::detail
