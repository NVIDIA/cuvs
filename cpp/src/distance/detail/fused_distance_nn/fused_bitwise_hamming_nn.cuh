/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../distance_ops/bitwise_hamming.cuh"  // ops::bitwise_hamming_distance_op
#include "../pairwise_distance_base.cuh"        // PairwiseDistances
#include "helper_structs.cuh"
#include "simt_kernel.cuh"
#include <cuvs/distance/distance_type.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>

#include <cstdint>
#include <limits>
#include <type_traits>

namespace cuvs {
namespace distance {
namespace detail {

/**
 * @brief Fused BitwiseHamming distance and 1-nearest-neighbor
 *
 * This implementation is only meaningful for uint8_t data type.
 * The if constexpr in fusedDistanceNNImpl ensures it's only called for uint8_t.
 */
template <typename DataT,
          typename OutT,
          typename IdxT,
          typename Policy,
          typename ReduceOpT,
          typename KVPReduceOpT>
void fusedBitwiseHammingNN(OutT* min,
                           const DataT* x,
                           const DataT* y,
                           const DataT* xn,
                           const DataT* yn,
                           IdxT m,
                           IdxT n,
                           IdxT k,
                           int* workspace,
                           ReduceOpT redOp,
                           KVPReduceOpT pairRedOp,
                           bool sqrt,
                           cudaStream_t stream)
{
  typedef Policy P;

  dim3 blk(P::Nthreads);
  constexpr auto maxVal  = std::numeric_limits<uint32_t>::max();
  using distance_op_type = ops::bitwise_hamming_distance_op<DataT, uint32_t, IdxT>;
  distance_op_type distance_op{k};
  auto kernel = fusedDistanceNNkernel<DataT,
                                      OutT,
                                      IdxT,
                                      P,
                                      ReduceOpT,
                                      KVPReduceOpT,
                                      distance_op_type,
                                      raft::identity_op>;

  constexpr size_t shmemSize = P::SmemSize;

  dim3 grid = launchConfigGenerator<P>(m, n, shmemSize, kernel);

  kernel<<<grid, blk, shmemSize, stream>>>(min,
                                           x,
                                           y,
                                           nullptr,
                                           nullptr,
                                           m,
                                           n,
                                           k,
                                           maxVal,
                                           workspace,
                                           redOp,
                                           pairRedOp,
                                           distance_op,
                                           raft::identity_op{});

  RAFT_CUDA_TRY(cudaGetLastError());
}

template <typename OutT, typename IdxT>
void fusedBitwiseHammingNNMinReduce(raft::resources const& handle,
                                    OutT* min,
                                    const uint8_t* x,
                                    const uint8_t* y,
                                    IdxT m,
                                    IdxT n,
                                    IdxT k,
                                    void* workspace,
                                    bool initOutBuffer,
                                    bool isRowMajor,
                                    cuvs::distance::DistanceType metric)
{
  static_assert(
    std::is_same_v<OutT, raft::KeyValuePair<IdxT, uint32_t>> || std::is_same_v<OutT, uint32_t>,
    "BitwiseHamming supports uint32_t KVP or scalar distance output");
  RAFT_EXPECTS(isRowMajor, "fusedDistanceNN only supports row major inputs");
  RAFT_EXPECTS(m >= 0 && n >= 0 && k >= 0, "Distance dimensions must be non-negative");
  RAFT_EXPECTS(metric == cuvs::distance::DistanceType::BitwiseHamming,
               "uint8_t fused distance only supports BitwiseHamming");
  RAFT_EXPECTS(static_cast<uint64_t>(k) <= std::numeric_limits<uint32_t>::max() / 8,
               "BitwiseHamming distance exceeds the uint32_t accumulator range");
  if (m == 0) { return; }

  MinAndDistanceReduceOpImpl<IdxT, uint32_t> redOp;
  KVPMinReduceImpl<IdxT, uint32_t> pairRedOp;
  const auto stream = raft::resource::get_cuda_stream(handle);

  auto launch = [&]<typename Policy>() {
    auto nblks = raft::ceildiv<int>(m, Policy::Nthreads);
    RAFT_CUDA_TRY(cudaMemsetAsync(workspace, 0, sizeof(int) * m, stream.get()));
    if (initOutBuffer) {
      initKernel<uint32_t, OutT, IdxT, decltype(redOp)>
        <<<nblks, Policy::Nthreads, 0, stream.get()>>>(
          min, m, std::numeric_limits<uint32_t>::max(), redOp);
      RAFT_CUDA_TRY(cudaGetLastError());
    }
    if (n == 0) { return; }
    fusedBitwiseHammingNN<uint8_t, OutT, IdxT, Policy>(min,
                                                       x,
                                                       y,
                                                       nullptr,
                                                       nullptr,
                                                       m,
                                                       n,
                                                       k,
                                                       static_cast<int*>(workspace),
                                                       redOp,
                                                       pairRedOp,
                                                       false,
                                                       stream.get());
  };

  const bool is_skinny = k < 32;
  const size_t bytes   = static_cast<size_t>(k);
  const auto px        = reinterpret_cast<uintptr_t>(x);
  const auto py        = reinterpret_cast<uintptr_t>(y);
  if (bytes % 8 == 0 && px % 8 == 0 && py % 8 == 0) {
    if (is_skinny) {
      launch.template operator()<typename raft::linalg::Policy4x4Skinny<uint8_t, 4>::Policy>();
    } else {
      launch.template operator()<typename raft::linalg::Policy4x4<uint8_t, 4>::Policy>();
    }
  } else {
    if (is_skinny) {
      launch.template operator()<typename raft::linalg::Policy4x4Skinny<uint8_t, 1>::Policy>();
    } else {
      launch.template operator()<typename raft::linalg::Policy4x4<uint8_t, 1>::Policy>();
    }
  }
}

}  // namespace detail
}  // namespace distance
}  // namespace cuvs
