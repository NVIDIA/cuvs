/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_runtime_api.h>

#ifdef CUVS_FUSED_DISTANCE_NN_USE_EXTERN_CUTLASS

#include "../distance_ops/l2_exp.cuh"
#include "helper_structs.cuh"
#include <raft/core/kvp.hpp>

#include <cstdint>

namespace cuvs {
namespace distance {
namespace detail {

template <typename DataT,
          typename AccT,
          typename OutT,
          typename IdxT,
          int VecLen,
          typename CGReduceOpT,
          typename DistanceFn,
          typename ReduceOpT,
          typename KVPReduceOpT>
void cutlassFusedDistanceNN(const DataT* x,
                            const DataT* y,
                            const DataT* xn,
                            const DataT* yn,
                            IdxT m,
                            IdxT n,
                            IdxT k,
                            IdxT lda,
                            IdxT ldb,
                            IdxT ldd,
                            OutT* dOutput,
                            int* mutexes,
                            CGReduceOpT cg_reduce_op,
                            DistanceFn dist_op,
                            ReduceOpT redOp,
                            KVPReduceOpT pairRedOp,
                            cudaStream_t stream);

#define CUVS_EXTERN_CUTLASS_FUSED_DISTANCE_NN(DataT, OutT, IdxT, VecLen)                  \
  extern template void cutlassFusedDistanceNN<DataT,                                      \
                                              DataT,                                      \
                                              OutT,                                       \
                                              IdxT,                                       \
                                              VecLen,                                     \
                                              kvp_cg_min_reduce_op<DataT, IdxT, OutT>,    \
                                              ops::l2_or_cosine_cutlass_op<DataT, DataT>, \
                                              MinAndDistanceReduceOpImpl<IdxT, DataT>,    \
                                              KVPMinReduceImpl<IdxT, DataT>>(             \
    const DataT*,                                                                         \
    const DataT*,                                                                         \
    const DataT*,                                                                         \
    const DataT*,                                                                         \
    IdxT,                                                                                 \
    IdxT,                                                                                 \
    IdxT,                                                                                 \
    IdxT,                                                                                 \
    IdxT,                                                                                 \
    IdxT,                                                                                 \
    OutT*,                                                                                \
    int*,                                                                                 \
    kvp_cg_min_reduce_op<DataT, IdxT, OutT>,                                              \
    ops::l2_or_cosine_cutlass_op<DataT, DataT>,                                           \
    MinAndDistanceReduceOpImpl<IdxT, DataT>,                                              \
    KVPMinReduceImpl<IdxT, DataT>,                                                        \
    cudaStream_t)

using cutlass_kvp_i32_f32_t = raft::KeyValuePair<int, float>;
using cutlass_kvp_i64_f32_t = raft::KeyValuePair<int64_t, float>;

CUVS_EXTERN_CUTLASS_FUSED_DISTANCE_NN(float, cutlass_kvp_i32_f32_t, int, 1);
CUVS_EXTERN_CUTLASS_FUSED_DISTANCE_NN(float, cutlass_kvp_i32_f32_t, int, 2);
CUVS_EXTERN_CUTLASS_FUSED_DISTANCE_NN(float, cutlass_kvp_i32_f32_t, int, 4);
CUVS_EXTERN_CUTLASS_FUSED_DISTANCE_NN(float, cutlass_kvp_i64_f32_t, int64_t, 1);
CUVS_EXTERN_CUTLASS_FUSED_DISTANCE_NN(float, cutlass_kvp_i64_f32_t, int64_t, 2);
CUVS_EXTERN_CUTLASS_FUSED_DISTANCE_NN(float, cutlass_kvp_i64_f32_t, int64_t, 4);
CUVS_EXTERN_CUTLASS_FUSED_DISTANCE_NN(float, float, int64_t, 1);
CUVS_EXTERN_CUTLASS_FUSED_DISTANCE_NN(float, float, int64_t, 2);
CUVS_EXTERN_CUTLASS_FUSED_DISTANCE_NN(float, float, int64_t, 4);

#undef CUVS_EXTERN_CUTLASS_FUSED_DISTANCE_NN

};  // namespace detail
};  // namespace distance
};  // namespace cuvs

#else  // !CUVS_FUSED_DISTANCE_NN_USE_EXTERN_CUTLASS

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wstrict-aliasing"
#pragma GCC diagnostic ignored "-Wtautological-compare"

// We define CUTLASS_NAMESPACE in case
// RAFT cmake is not used
#ifndef CUTLASS_NAMESPACE
#define cutlass cuvs_cutlass
#endif

#include "../../../util/cutlass_utils.hpp"  // CUVS_CUTLASS_TRY
#include "epilogue_elementwise.cuh"         // FusedDistanceNNEpilogueElementwise
#include "gemm.h"                           // FusedDistanceNNGemm
#include <raft/util/cudart_utils.hpp>       // getMultiProcessorCount

#include <rmm/device_uvector.hpp>

#include <cuda/semaphore>

#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm_grouped.h>
#include <cutlass/layout/matrix.h>
#include <cutlass/layout/tensor.h>
#include <cutlass/matrix_coord.h>
#include <cutlass/tensor_view.h>

namespace cuvs {
namespace distance {
namespace detail {

template <typename IdxT>
RAFT_KERNEL initBinMutexKernel(cuda::binary_semaphore<cuda::thread_scope_device>* mut, IdxT m)
{
  auto tid = IdxT(blockIdx.x) * blockDim.x + threadIdx.x;

  if (tid < m) { mut[tid].release(); }
}

template <typename DataT,
          typename AccT,
          typename OutT,
          typename IdxT,
          int VecLen,
          typename CGReduceOpT,
          typename DistanceFn,
          typename ReduceOpT,
          typename KVPReduceOpT>
void cutlassFusedDistanceNN(const DataT* x,
                            const DataT* y,
                            const DataT* xn,
                            const DataT* yn,
                            IdxT m,
                            IdxT n,
                            IdxT k,
                            IdxT lda,
                            IdxT ldb,
                            IdxT ldd,
                            OutT* dOutput,
                            int* mutexes,
                            CGReduceOpT cg_reduce_op,
                            DistanceFn dist_op,
                            ReduceOpT redOp,
                            KVPReduceOpT pairRedOp,
                            cudaStream_t stream)
{
  using EpilogueOutputOp = cuvs::epilogue::thread::FusedDistanceNNEpilogueElementwise<
    DataT,  // ElementC_
    AccT,   // ElementAccumulator_
    DataT,  // ElementCompute_
    AccT,   // ElementZ_
    OutT,   // ElementT_
    // 128 / cutlass::sizeof_bits<DataT>::value,
    1,  // Elements per access 1
    DistanceFn,
    CGReduceOpT,
    ReduceOpT,
    KVPReduceOpT>;
  constexpr int batch_count = 1;

  rmm::device_uvector<cuda::binary_semaphore<cuda::thread_scope_device>> bin_mutex(m, stream);

  int blks_ = (m / 256) + 1;

  initBinMutexKernel<<<blks_, 256, 0, stream>>>(bin_mutex.data(), m);

  typename EpilogueOutputOp::Params epilog_op_param(
    dist_op, cg_reduce_op, redOp, pairRedOp, mutexes, bin_mutex.data());

  // Number of pipelines you want to use
  constexpr int NumStages = 3;
  // Alignment
  constexpr int Alignment = VecLen;

  // default initialize problem size with row major inputs
  auto problem_size = cutlass::gemm::GemmCoord(m, n, k);

  constexpr bool isRowMajor = true;

  using fusedDistanceNNKernel =
    typename cuvs::gemm::kernel::FusedDistanceNNGemm<DataT,
                                                     Alignment,
                                                     DataT,
                                                     Alignment,
                                                     AccT,
                                                     AccT,
                                                     EpilogueOutputOp,
                                                     NumStages,  // Number of pipeline stages
                                                     isRowMajor>::GemmKernel;

  using fusedDistanceNN = cutlass::gemm::device::GemmGrouped<fusedDistanceNNKernel>;

  int num_blocks_per_sm   = fusedDistanceNN::maximum_active_blocks();
  int num_sms             = raft::getMultiProcessorCount();
  int full_wave           = num_blocks_per_sm * num_sms;
  constexpr int mmaShapeM = fusedDistanceNNKernel::Mma::Shape::kM;
  constexpr int mmaShapeN = fusedDistanceNNKernel::Mma::Shape::kN;
  int columnTiles         = (problem_size.n() - 1 + mmaShapeN) / mmaShapeN;
  int rowTiles            = (problem_size.m() - 1 + mmaShapeM) / mmaShapeM;
  int totalTiles          = columnTiles * rowTiles;
  int thread_blocks =
    rowTiles < full_wave ? (totalTiles < full_wave ? totalTiles : full_wave) : rowTiles;

  typename fusedDistanceNN::Arguments arguments{
    problem_size,
    batch_count,  // num of problems.
    thread_blocks,
    epilog_op_param,
    x,
    y,
    xn,            // C matrix eq vector param, which here is A norm
    (DataT*)yn,    // this is broadcast vec, which is required to be non-const param
    dOutput,       // Output distance matrix
    (int64_t)lda,  // stride A
    (int64_t)ldb,  // stride B
    (int64_t)1,    // stride A norm
    (int64_t)ldd   // stride Output matrix
  };

  // Using the arguments, query for extra workspace required for matrix multiplication computation
  size_t workspace_size = fusedDistanceNN::get_workspace_size(arguments);
  // Allocate workspace memory
  rmm::device_uvector<uint8_t> workspace(workspace_size, stream);
  // Instantiate CUTLASS kernel depending on templates
  fusedDistanceNN fusedDistanceNN_op;
  // Check the problem size is supported or not
  CUVS_CUTLASS_TRY(fusedDistanceNN_op.can_implement(arguments));
  // Initialize CUTLASS kernel with arguments and workspace pointer
  CUVS_CUTLASS_TRY(fusedDistanceNN_op.initialize(arguments, workspace.data(), stream));
  // Launch initialized CUTLASS kernel
  CUVS_CUTLASS_TRY(fusedDistanceNN_op.run(stream));
}

};  // namespace detail
};  // namespace distance
};  // namespace cuvs

#pragma GCC diagnostic pop

#endif  // CUVS_FUSED_DISTANCE_NN_USE_EXTERN_CUTLASS
