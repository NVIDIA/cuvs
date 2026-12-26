/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/neighbors/epsilon_neighborhood.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/linalg/contractions.cuh>
#include <raft/util/device_utils.cuh>

namespace cuvs::neighbors::epsilon_neighborhood::detail {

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
    auto lid    = raft::laneId();
    IdxT sums[P::AccRowsPerTh];
#pragma unroll
    for (int i = 0; i < P::AccRowsPerTh; ++i) {
      sums[i]  = 0;
      auto xid = startx + i * P::AccThRows;
#pragma unroll
      for (int j = 0; j < P::AccColsPerTh; ++j) {
        auto yid      = starty + j * P::AccThCols;
        auto is_neigh = acc[i][j] <= eps;
        ///@todo: fix uncoalesced writes using shared mem
        if (xid < this->m && yid < this->n) {
          adj[xid * this->n + yid] = is_neigh;
          sums[i] += is_neigh;
        }
      }
    }
    // perform reduction of adjacency values to compute vertex degrees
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
    __syncthreads();  // so that we can safely reuse smem
    int gid       = this->accrowid;
    int lid       = this->acccolid;
    auto cidx     = block_x * P::Mblk + gid;
    IdxT totalSum = 0;
    // update the individual vertex degrees
#pragma unroll
    for (int i = 0; i < P::AccRowsPerTh; ++i) {
      // P::AccThCols neighboring threads need to reduce
      // -> we have P::Nblk/P::AccThCols individual reductions
      auto cid = cidx + i * P::AccThRows;
      sums[i]  = raft::logicalWarpReduce<P::AccThCols>(sums[i], raft::add_op());
      if (lid == 0 && cid < this->m) {
        atomicUpdate(cid, sums[i]);
        totalSum += sums[i];
      }
      __syncthreads();  // for safe smem reuse
    }
    // update the total edge count
    totalSum = raft::blockReduce<IdxT>(totalSum, smem);
    if (threadIdx.x == 0) { atomicUpdate(this->m, totalSum); }
  }

  DI void atomicUpdate(IdxT addrId, IdxT val)
  {
    if (vd_is_64bit) {
      raft::myAtomicAdd<unsigned long long>(reinterpret_cast<unsigned long long*>(vd) + addrId,
                                            static_cast<unsigned long long>(val));
    } else {
      raft::myAtomicAdd<unsigned>(reinterpret_cast<unsigned*>(vd) + addrId,
                                  static_cast<unsigned>(val));
    }
  }
};  // struct EpsUnexpL2SqNeighborhood

template <typename DataT, typename IdxT, typename Policy>
__launch_bounds__(Policy::Nthreads, 2) RAFT_KERNEL epsUnexpL2SqNeighKernel(bool* adj,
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

template <typename DataT, typename IdxT, int VecLen>
void epsUnexpL2SqNeighImpl(bool* adj,
                           void* vd,
                           bool vd_is_64bit,
                           const DataT* x,
                           const DataT* y,
                           IdxT m,
                           IdxT n,
                           IdxT k,
                           DataT eps,
                           cudaStream_t stream)
{
  typedef typename raft::linalg::Policy4x4<DataT, VecLen>::Policy Policy;
  size_t n_blocks_x = raft::ceildiv<size_t>(m, Policy::Mblk);
  size_t n_blocks_y = raft::ceildiv<size_t>(n, Policy::Nblk);
  dim3 grid(n_blocks_x * n_blocks_y);
  dim3 blk(Policy::Nthreads);
  epsUnexpL2SqNeighKernel<DataT, IdxT, Policy>
    <<<grid, blk, Policy::SmemSize, stream>>>(adj, vd, vd_is_64bit, x, y, m, n, k, eps, n_blocks_y);
  RAFT_CUDA_TRY(cudaGetLastError());
}

/**
 * @brief Computes epsilon neighborhood for the L2-Squared distance metric
 *
 * @tparam DataT   IO and math type
 * @tparam IdxT    Index type
 *
 * @param[out] adj    adjacency matrix [row-major] [on device] [dim = m x n]
 * @param[out] vd     vertex degree array [on device] [len = m + 1]
 *                    `vd + m` stores the total number of edges in the adjacency
 *                    matrix. Pass a nullptr if you don't need this info.
 * @param[in]  x      first matrix [row-major] [on device] [dim = m x k]
 * @param[in]  y      second matrix [row-major] [on device] [dim = n x k]
 * @param[in]  eps    defines epsilon neighborhood radius (should be passed as
 *                    squared as we compute L2-squared distance in this method)
 * @param[in]  fop    device lambda to do any other custom functions
 * @param[in]  stream cuda stream
 */
template <typename DataT, typename IdxT>
void epsUnexpL2SqNeighborhood(bool* adj,
                              IdxT* vd,
                              const DataT* x,
                              const DataT* y,
                              IdxT m,
                              IdxT n,
                              IdxT k,
                              DataT eps,
                              cudaStream_t stream)
{
  if (vd != nullptr) { RAFT_CUDA_TRY(cudaMemsetAsync(vd, 0, (m + 1) * sizeof(IdxT), stream)); }

  constexpr bool kVdIs64Bit = sizeof(IdxT) == 8;
  size_t bytes              = sizeof(DataT) * k;
  if (16 % sizeof(DataT) == 0 && bytes % 16 == 0) {
    epsUnexpL2SqNeighImpl<DataT, int64_t, 16 / sizeof(DataT)>(
      adj, vd, kVdIs64Bit, x, y, m, n, k, eps, stream);
  } else if (8 % sizeof(DataT) == 0 && bytes % 8 == 0) {
    epsUnexpL2SqNeighImpl<DataT, int64_t, 8 / sizeof(DataT)>(
      adj, vd, kVdIs64Bit, x, y, m, n, k, eps, stream);
  } else {
    epsUnexpL2SqNeighImpl<DataT, int64_t, 1>(adj, vd, kVdIs64Bit, x, y, m, n, k, eps, stream);
  }
}

template <typename value_t, typename idx_t, typename matrix_idx_t>
void compute(raft::resources const& handle,
             raft::device_matrix_view<const value_t, matrix_idx_t, raft::row_major> x,
             raft::device_matrix_view<const value_t, matrix_idx_t, raft::row_major> y,
             raft::device_matrix_view<bool, matrix_idx_t, raft::row_major> adj,
             raft::device_vector_view<idx_t, matrix_idx_t> vd,
             value_t eps,
             cuvs::distance::DistanceType metric)
{
  // Currently only L2Unexpanded metric is supported
  RAFT_EXPECTS(metric == cuvs::distance::DistanceType::L2Unexpanded,
               "Currently only L2Unexpanded distance metric is supported. "
               "Other metrics will be supported in future versions.");

  epsUnexpL2SqNeighborhood<value_t, idx_t>(adj.data_handle(),
                                           vd.data_handle(),
                                           x.data_handle(),
                                           y.data_handle(),
                                           x.extent(0),
                                           y.extent(0),
                                           x.extent(1),
                                           eps,
                                           raft::resource::get_cuda_stream(handle).get());
}

}  // namespace cuvs::neighbors::epsilon_neighborhood::detail
