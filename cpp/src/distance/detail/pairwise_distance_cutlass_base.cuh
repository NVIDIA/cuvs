/*
 * SPDX-FileCopyrightText: Copyright (c) 2018-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wstrict-aliasing"
#pragma GCC diagnostic ignored "-Wtautological-compare"

// We define CUTLASS_NAMESPACE in case
// RAFT cmake is not used
#ifndef CUTLASS_NAMESPACE
#define cutlass cuvs_cutlass
#endif

#include "pairwise_distance_epilogue_elementwise.h"
#include "pairwise_distance_gemm.h"

#include "../../util/cutlass_utils.hpp"
#include "distance_ops/cutlass.cuh"
#include "pairwise_matrix/params.cuh"
#include <raft/core/math.hpp>

#include <rmm/device_uvector.hpp>

#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/layout/matrix.h>
#include <cutlass/layout/tensor.h>
#include <cutlass/matrix_coord.h>
#include <cutlass/tensor_view.h>

#include <type_traits>

namespace cuvs {
namespace distance {
namespace detail {

// Unified SM80+ epilogue functor shared by expanded L2 and cosine pairwise distance kernels so
// both ops reuse one set of compiled CUTLASS GEMM mainloop kernels per DataT.
template <typename DataT, typename AccT>
struct pairwise_cutlass_op {
  pairwise_cutlass_mode mode;

  __host__ __device__ constexpr pairwise_cutlass_op(
    pairwise_cutlass_mode m = pairwise_cutlass_mode::l2) noexcept
    : mode(m)
  {
  }

#ifdef __CUDACC__
  inline __device__ AccT operator()(AccT aNorm, AccT bNorm, AccT accVal) const noexcept
  {
    if (mode == pairwise_cutlass_mode::cosine) {
      return static_cast<AccT>(1.0) - static_cast<AccT>(accVal / (aNorm * bNorm));
    }
    AccT outVal = aNorm + bNorm - AccT(2.0) * accVal;
    // Expanded L2 can be slightly negative due to round-off; clamp to zero.
    outVal = outVal < AccT{0} ? AccT{0} : outVal;
    return (mode == pairwise_cutlass_mode::l2_sqrt) ? raft::sqrt(outVal) : outVal;
  }

  __device__ AccT operator()(DataT aData) const noexcept
  {
    if constexpr (std::is_same_v<DataT, half> && std::is_same_v<AccT, float>) {
      return __half2float(aData);
    } else {
      return aData;
    }
  }
#endif
};

template <typename DataT,
          typename AccT,
          typename OutT,
          typename IdxT,
          int VecLen,
          typename FinalLambda,
          typename DistanceFn,
          bool isRowMajor>
void cutlassDistanceKernelWithOp(const DataT* x,
                                 const DataT* y,
                                 const OutT* xn,
                                 const OutT* yn,
                                 IdxT m,
                                 IdxT n,
                                 IdxT k,
                                 IdxT lda,
                                 IdxT ldb,
                                 IdxT ldd,
                                 OutT* dOutput,
                                 FinalLambda fin_op,
                                 DistanceFn dist_op,
                                 cudaStream_t stream)
{
  static_assert(!(std::is_same<OutT, bool>::value),
                "OutType bool is not supported use uint8_t instead");
  using EpilogueOutputOp =
    epilogue::thread::PairwiseDistanceEpilogueElementwise<OutT,  // ElementC_
                                                          AccT,  // ElementAccumulator_
                                                          AccT,  // ElementCompute_
                                                          OutT,  // ElementZ_
                                                          OutT,  // ElementT_
                                                          1,     // Elements per access 1
                                                          DistanceFn,
                                                          FinalLambda>;
  constexpr int batch_count = 1;

  constexpr auto mode = cutlass::gemm::GemmUniversalMode::kGemm;

  typename EpilogueOutputOp::Params epilog_op_param(dist_op, fin_op);

  // Number of pipelines you want to use
  constexpr int NumStages = 3;
  // Alignment
  constexpr int Alignment = VecLen;

  using cutlassDistKernel =
    typename gemm::kernel::PairwiseDistanceGemm<DataT,
                                                Alignment,
                                                DataT,
                                                Alignment,
                                                AccT,
                                                AccT,
                                                EpilogueOutputOp,
                                                NumStages,  // Number of pipeline stages
                                                isRowMajor>::GemmKernel;

  using cutlassDist = cutlass::gemm::device::GemmUniversalAdapter<cutlassDistKernel>;

  constexpr uint32_t gridYZMax      = ((1 << (sizeof(uint16_t) * 8)) - 1);
  constexpr uint32_t max_batch_size = gridYZMax * cutlassDistKernel::ThreadblockShape::kN;
  IdxT numNbatches                  = (n - 1 + max_batch_size) / max_batch_size;

  for (IdxT i = 0; i < numNbatches; i++) {
    const DataT *a, *b;
    IdxT gemm_lda, gemm_ldb;
    size_t offsetN = i * max_batch_size;

    if constexpr (isRowMajor) {
      gemm_lda = ldb;
      gemm_ldb = lda;
      a        = y + offsetN * gemm_lda;
      b        = x;
    } else {
      gemm_lda = lda;
      gemm_ldb = ldb;
      a        = x;
      b        = y + offsetN;
    }
    IdxT chunkN   = (i + 1) * max_batch_size;
    IdxT currentN = (chunkN < n) ? max_batch_size : (n - offsetN);

    // default initialize problem size with row major inputs
    auto problem_size = isRowMajor ? cutlass::gemm::GemmCoord(currentN, m, k)
                                   : cutlass::gemm::GemmCoord(m, currentN, k);

    typename cutlassDist::Arguments arguments{
      mode,
      problem_size,
      batch_count,
      epilog_op_param,
      a,
      b,
      xn,                   // C matrix eq vector param, which here is A norm
      nullptr,              // tensor_Z,
      (OutT*)yn + offsetN,  // this is broadcast vec, which is required to be non-const param
      dOutput + offsetN,    // Output distance matrix
      (int64_t)0,           // batch stride A
      (int64_t)0,           // batch stride B
      (int64_t)0,           // batch stride Norm A
      (int64_t)0,
      (int64_t)0,  // batch stride Norm B
      (int64_t)0,  // batch stride Output
      gemm_lda,    // stride A
      gemm_ldb,    // stride B
      1,           // stride A norm
      0,           // this is no-op for Z
      0,           // This must be zero
      ldd          // stride Output matrix
    };

    // Using the arguments, query for extra workspace required for matrix multiplication computation
    size_t workspace_size = cutlassDist::get_workspace_size(arguments);
    // Allocate workspace memory
    rmm::device_uvector<uint8_t> workspace(workspace_size, stream);
    // Instantiate CUTLASS kernel depending on templates
    cutlassDist cutlassDist_op;
    // Check the problem size is supported or not
    CUVS_CUTLASS_TRY(cutlassDist_op.can_implement(arguments));

    // Initialize CUTLASS kernel with arguments and workspace pointer
    CUVS_CUTLASS_TRY(cutlassDist_op.initialize(arguments, workspace.data(), stream));

    // Launch initialized CUTLASS kernel
    CUVS_CUTLASS_TRY(cutlassDist_op(stream));
  }
}

template <typename DataT,
          typename AccT,
          typename OutT,
          typename IdxT,
          int VecLen,
          typename FinalLambda,
          typename OpT,
          bool isRowMajor>
std::enable_if_t<ops::has_cutlass_op<OpT>::value> cutlassDistanceKernel(const DataT* x,
                                                                        const DataT* y,
                                                                        const OutT* xn,
                                                                        const OutT* yn,
                                                                        IdxT m,
                                                                        IdxT n,
                                                                        IdxT k,
                                                                        IdxT lda,
                                                                        IdxT ldb,
                                                                        IdxT ldd,
                                                                        OutT* dOutput,
                                                                        FinalLambda fin_op,
                                                                        OpT distance_op,
                                                                        cudaStream_t stream)
{
  cutlassDistanceKernelWithOp<DataT,
                              AccT,
                              OutT,
                              IdxT,
                              VecLen,
                              FinalLambda,
                              decltype(distance_op.get_cutlass_op()),
                              isRowMajor>(
    x, y, xn, yn, m, n, k, lda, ldb, ldd, dOutput, fin_op, distance_op.get_cutlass_op(), stream);
}

};  // namespace detail
};  // namespace distance
};  // namespace cuvs

#pragma GCC diagnostic pop
