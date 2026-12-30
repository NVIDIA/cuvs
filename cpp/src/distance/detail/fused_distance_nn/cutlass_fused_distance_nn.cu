/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Bypass CUTLASS 3.x / CuTe / RMM headers on device passes (and all headers on pre-SM80)
// by assembling the SM80 2.x persistent GEMM kernel directly from DefaultMma.
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wstrict-aliasing"
#pragma GCC diagnostic ignored "-Wtautological-compare"

#ifndef CUTLASS_NAMESPACE
#define cutlass cuvs_cutlass
#endif

#include <cutlass/cutlass.h>
#include <cutlass/device_kernel.h>
#include <cutlass/gemm/threadblock/default_mma.h>
#include <cutlass/gemm/threadblock/default_mma_core_sm80.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>
#include <cutlass/layout/matrix.h>
#include <cutlass/layout/pitch_linear.h>
#include <cutlass/layout/tensor.h>
#include <cutlass/matrix_coord.h>

#include "../distance_ops/l2_exp.cuh"
#include "epilogue.cuh"
#include "epilogue_elementwise.cuh"
#include "helper_structs.cuh"
#include "persistent_gemm.h"

#include <cuda/semaphore>
#include <cuda_runtime_api.h>

#ifndef __CUDA_ARCH__
#include "../../../util/cutlass_utils.hpp"
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>
#endif

#include <cstdint>
#include <type_traits>

namespace cuvs::distance::detail {

template <typename IdxT>
RAFT_KERNEL initBinMutexKernel(cuda::binary_semaphore<cuda::thread_scope_device>* mut, IdxT m)
{
  auto tid = IdxT(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < m) { mut[tid].release(); }
}

}  // namespace cuvs::distance::detail

namespace cuvs::gemm::kernel {

template <typename DataT, int VecLen>
struct LeanFusedDistanceNNGemm;

template <typename DataT,
          int Alignment,
          typename ThreadblockShape_,
          typename WarpShape_,
          typename InstructionShape_,
          typename Operator_>
struct LeanFusedDistanceNNGemmBase {
  using KVP32      = raft::KeyValuePair<int, DataT>;
  using CGReduceOp = cuvs::distance::detail::kvp_cg_min_reduce_op<DataT, int, KVP32>;
  using DistOp     = cuvs::distance::detail::ops::l2_or_cosine_cutlass_op<DataT, DataT>;
  using RedOp      = cuvs::distance::detail::UnifiedFusedNNReduceOp<DataT>;
  using PairRedOp  = cuvs::distance::detail::KVPMinReduceImpl<int, DataT>;

  using EpilogueOutputOp = cuvs::epilogue::thread::FusedDistanceNNEpilogueElementwise<DataT,
                                                                                      DataT,
                                                                                      DataT,
                                                                                      DataT,
                                                                                      KVP32,
                                                                                      1,
                                                                                      DistOp,
                                                                                      CGReduceOp,
                                                                                      RedOp,
                                                                                      PairRedOp>;

  using ThreadblockShape   = ThreadblockShape_;
  using WarpShape          = WarpShape_;
  using InstructionShape   = InstructionShape_;
  using Operator           = Operator_;
  using OperatorClass      = cutlass::arch::OpClassTensorOp;
  using ArchTag            = cutlass::arch::Sm80;
  using ThreadblockSwizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
  using LayoutOutput       = cutlass::layout::RowMajor;
  using NormXLayout        = cutlass::layout::RowMajor;
  using LayoutA_           = cutlass::layout::RowMajor;
  using LayoutB_           = cutlass::layout::ColumnMajor;

  using Mma =
    typename cutlass::gemm::threadblock::DefaultMma<DataT,
                                                    LayoutA_,
                                                    Alignment,
                                                    DataT,
                                                    LayoutB_,
                                                    Alignment,
                                                    DataT,
                                                    LayoutOutput,
                                                    OperatorClass,
                                                    ArchTag,
                                                    ThreadblockShape,
                                                    WarpShape,
                                                    InstructionShape,
                                                    3,
                                                    Operator,
                                                    false,
                                                    cutlass::gemm::SharedMemoryClearOption::kNone,
                                                    false,
                                                    false,
                                                    cutlass::layout::NoPermute,
                                                    cutlass::layout::NoPermute>::ThreadblockMma;

  static constexpr int kPartitionsK = ThreadblockShape::kK / WarpShape::kK;

  using Epilogue = typename cuvs::epilogue::threadblock::FusedDistanceNNEpilogue<
    ThreadblockShape,
    typename Mma::Operator,
    kPartitionsK,
    DataT,
    typename EpilogueOutputOp::ElementT,
    DataT,
    EpilogueOutputOp,
    NormXLayout,
    EpilogueOutputOp::kCount>::Epilogue;

  using GemmKernel =
    FusedDistanceNNPersistent<Mma,
                              Epilogue,
                              ThreadblockSwizzle,
                              cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>;
};

template <>
struct LeanFusedDistanceNNGemm<float, 1>
  : LeanFusedDistanceNNGemmBase<float,
                                1,
                                cutlass::gemm::GemmShape<32, 128, 16>,
                                cutlass::gemm::GemmShape<32, 32, 16>,
                                cutlass::gemm::GemmShape<16, 8, 4>,
                                cutlass::arch::OpMultiplyAddFastF32> {};

template <>
struct LeanFusedDistanceNNGemm<float, 2>
  : LeanFusedDistanceNNGemmBase<float,
                                2,
                                cutlass::gemm::GemmShape<32, 256, 16>,
                                cutlass::gemm::GemmShape<32, 64, 16>,
                                cutlass::gemm::GemmShape<16, 8, 4>,
                                cutlass::arch::OpMultiplyAddFastF32> {};

template <>
struct LeanFusedDistanceNNGemm<float, 4>
  : LeanFusedDistanceNNGemmBase<float,
                                4,
                                cutlass::gemm::GemmShape<32, 256, 16>,
                                cutlass::gemm::GemmShape<32, 64, 16>,
                                cutlass::gemm::GemmShape<16, 8, 4>,
                                cutlass::arch::OpMultiplyAddFastF32> {};

template <>
struct LeanFusedDistanceNNGemm<double, 1>
  : LeanFusedDistanceNNGemmBase<double,
                                1,
                                cutlass::gemm::GemmShape<64, 64, 16>,
                                cutlass::gemm::GemmShape<32, 32, 16>,
                                cutlass::gemm::GemmShape<8, 8, 4>,
                                cutlass::arch::OpMultiplyAdd> {};

}  // namespace cuvs::gemm::kernel

#ifndef __CUDA_ARCH__

namespace cuvs::distance::detail {

namespace {

template <typename GemmKernel>
int get_max_active_blocks()
{
  thread_local int cached_device = -1;
  thread_local int cached_blocks = -1;
  int current_device             = -1;
  if (cudaGetDevice(&current_device) != cudaSuccess) { return -1; }
  if (current_device != cached_device) {
    constexpr int kSmem = int(sizeof(typename GemmKernel::SharedStorage));
    if constexpr (kSmem >= (48 << 10)) {
      if (cudaFuncSetAttribute(cutlass::Kernel<GemmKernel>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               kSmem) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
      }
    }
    int max_active_blocks = -1;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &max_active_blocks, cutlass::Kernel<GemmKernel>, GemmKernel::kThreadCount, kSmem) !=
        cudaSuccess) {
      (void)cudaGetLastError();
      return -1;
    }
    cached_device = current_device;
    cached_blocks = max_active_blocks;
  }
  return cached_blocks;
}

}  // namespace

template <typename DataT, int VecLen>
void launchCutlassFusedDistanceNN(const DataT* x,
                                  const DataT* y,
                                  const DataT* xn,
                                  const DataT* yn,
                                  int64_t m,
                                  int64_t n,
                                  int64_t k,
                                  int64_t lda,
                                  int64_t ldb,
                                  int64_t ldd,
                                  void* dOutput,
                                  FusedNNOutputMode output_mode,
                                  int* mutexes,
                                  ops::l2_or_cosine_mode dist_mode,
                                  cudaStream_t stream)
{
  using Gemm                  = cuvs::gemm::kernel::LeanFusedDistanceNNGemm<DataT, VecLen>;
  using EpilogueOutputOp      = typename Gemm::EpilogueOutputOp;
  using CGReduceOp            = typename Gemm::CGReduceOp;
  using DistOp                = typename Gemm::DistOp;
  using RedOp                 = typename Gemm::RedOp;
  using PairRedOp             = typename Gemm::PairRedOp;
  using fusedDistanceNNKernel = typename Gemm::GemmKernel;
  static_assert(!fusedDistanceNNKernel::ProblemVisitor::kRequiresPrecomputation);

  constexpr int batch_count = 1;

  rmm::device_uvector<cuda::binary_semaphore<cuda::thread_scope_device>> bin_mutex(m, stream);
  int blks_ = (m / 256) + 1;
  initBinMutexKernel<<<blks_, 256, 0, stream>>>(bin_mutex.data(), m);

  typename EpilogueOutputOp::Params epilog_op_param(
    DistOp{dist_mode}, CGReduceOp{}, RedOp{output_mode}, PairRedOp{}, mutexes, bin_mutex.data());

  auto problem_size = cutlass::gemm::GemmCoord(m, n, k);

  int num_blocks_per_sm   = get_max_active_blocks<fusedDistanceNNKernel>();
  int num_sms             = raft::getMultiProcessorCount();
  int full_wave           = num_blocks_per_sm * num_sms;
  constexpr int mmaShapeM = fusedDistanceNNKernel::Mma::Shape::kM;
  constexpr int mmaShapeN = fusedDistanceNNKernel::Mma::Shape::kN;
  int columnTiles         = (problem_size.n() - 1 + mmaShapeN) / mmaShapeN;
  int rowTiles            = (problem_size.m() - 1 + mmaShapeM) / mmaShapeM;
  int totalTiles          = columnTiles * rowTiles;
  int thread_blocks =
    rowTiles < full_wave ? (totalTiles < full_wave ? totalTiles : full_wave) : rowTiles;

  typename fusedDistanceNNKernel::Arguments arguments{problem_size,
                                                      batch_count,
                                                      thread_blocks,
                                                      epilog_op_param,
                                                      x,
                                                      y,
                                                      xn,
                                                      const_cast<DataT*>(yn),
                                                      dOutput,
                                                      lda,
                                                      ldb,
                                                      int64_t{1},
                                                      ldd};

  CUVS_CUTLASS_TRY(fusedDistanceNNKernel::can_implement(arguments));
  typename fusedDistanceNNKernel::Params kernel_params(arguments, nullptr);

  if (!kernel_params.problem_visitor.problem_count) { return; }

  constexpr int kSmem = int(sizeof(typename fusedDistanceNNKernel::SharedStorage));
  dim3 grid(kernel_params.threadblock_count, 1, 1);
  dim3 block(fusedDistanceNNKernel::kThreadCount, 1, 1);
  cutlass::Kernel<fusedDistanceNNKernel><<<grid, block, kSmem, stream>>>(kernel_params);
  if (cudaGetLastError() != cudaSuccess) { CUVS_CUTLASS_TRY(cutlass::Status::kErrorInternal); }
}

#define CUVS_INST_CUTLASS_FUSED_DISTANCE_NN(DataT, VecLen)                          \
  template void launchCutlassFusedDistanceNN<DataT, VecLen>(const DataT*,           \
                                                            const DataT*,           \
                                                            const DataT*,           \
                                                            const DataT*,           \
                                                            int64_t,                \
                                                            int64_t,                \
                                                            int64_t,                \
                                                            int64_t,                \
                                                            int64_t,                \
                                                            int64_t,                \
                                                            void*,                  \
                                                            FusedNNOutputMode,      \
                                                            int*,                   \
                                                            ops::l2_or_cosine_mode, \
                                                            cudaStream_t)

CUVS_INST_CUTLASS_FUSED_DISTANCE_NN(float, 1);
CUVS_INST_CUTLASS_FUSED_DISTANCE_NN(float, 2);
CUVS_INST_CUTLASS_FUSED_DISTANCE_NN(float, 4);
CUVS_INST_CUTLASS_FUSED_DISTANCE_NN(double, 1);

#undef CUVS_INST_CUTLASS_FUSED_DISTANCE_NN

}  // namespace cuvs::distance::detail

#else

template __global__ void cuvs::distance::detail::initBinMutexKernel<int64_t>(
  cuda::binary_semaphore<cuda::thread_scope_device>*, int64_t);
template __global__ void
  cutlass::Kernel<cuvs::gemm::kernel::LeanFusedDistanceNNGemm<float, 1>::GemmKernel>(
    cuvs::gemm::kernel::LeanFusedDistanceNNGemm<float, 1>::GemmKernel::Params);
template __global__ void
  cutlass::Kernel<cuvs::gemm::kernel::LeanFusedDistanceNNGemm<float, 2>::GemmKernel>(
    cuvs::gemm::kernel::LeanFusedDistanceNNGemm<float, 2>::GemmKernel::Params);
template __global__ void
  cutlass::Kernel<cuvs::gemm::kernel::LeanFusedDistanceNNGemm<float, 4>::GemmKernel>(
    cuvs::gemm::kernel::LeanFusedDistanceNNGemm<float, 4>::GemmKernel::Params);
template __global__ void
  cutlass::Kernel<cuvs::gemm::kernel::LeanFusedDistanceNNGemm<double, 1>::GemmKernel>(
    cuvs::gemm::kernel::LeanFusedDistanceNNGemm<double, 1>::GemmKernel::Params);

#endif

#pragma GCC diagnostic pop

#endif
