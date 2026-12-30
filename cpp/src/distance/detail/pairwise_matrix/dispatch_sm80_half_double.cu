/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)

#include <cuda_fp16.h>

namespace raft {
struct identity_op;
}

namespace cuvs::distance::detail {

template <typename DataT, typename AccT, typename OutT, typename FinOpT>
__global__ void pairwise_matrix_sm80_arch_probe_kernel()
{
}

template __global__ void
pairwise_matrix_sm80_arch_probe_kernel<half, float, float, raft::identity_op>();
template __global__ void
pairwise_matrix_sm80_arch_probe_kernel<double, double, double, raft::identity_op>();

}  // namespace cuvs::distance::detail

#else  // !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wstrict-aliasing"
#pragma GCC diagnostic ignored "-Wtautological-compare"

#ifndef CUTLASS_NAMESPACE
#define cutlass cuvs_cutlass
#endif

#include <cutlass/cutlass.h>
#include <cutlass/device_kernel.h>
#include <cutlass/gemm/kernel/gemm_with_fused_epilogue.h>
#include <cutlass/gemm/threadblock/default_mma.h>
#include <cutlass/gemm/threadblock/default_mma_core_sm80.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>
#include <cutlass/layout/matrix.h>
#include <cutlass/layout/pitch_linear.h>

#include <distance/detail/pairwise_distance_epilogue.h>
#include <distance/detail/pairwise_distance_epilogue_elementwise.h>
#include <distance/detail/pairwise_matrix/params.cuh>
#include <raft/core/operators.hpp>

#ifndef __CUDA_ARCH__
#include <distance/detail/pairwise_matrix/dispatch_layout.cuh>
#include <raft/util/arch.cuh>
#include <util/cutlass_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <limits>
#endif

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace cuvs::distance::detail {

template <typename DataT, typename AccT, typename OutT, typename FinOpT>
__global__ void pairwise_matrix_sm80_arch_probe_kernel()
{
}

template <typename DataT, typename AccT>
struct pairwise_cutlass_op {
  pairwise_cutlass_mode mode;

  __host__ __device__ constexpr pairwise_cutlass_op(
    pairwise_cutlass_mode m = pairwise_cutlass_mode::l2) noexcept
    : mode(m)
  {
  }

  inline __device__ AccT operator()(AccT aNorm, AccT bNorm, AccT accVal) const noexcept
  {
    if (mode == pairwise_cutlass_mode::cosine) {
      return static_cast<AccT>(1.0) - static_cast<AccT>(accVal / (aNorm * bNorm));
    }
    AccT outVal = aNorm + bNorm - AccT(2.0) * accVal;
    outVal      = outVal < AccT{0} ? AccT{0} : outVal;
    return (mode == pairwise_cutlass_mode::l2_sqrt) ? ::sqrt(outVal) : outVal;
  }

  __device__ AccT operator()(DataT aData) const noexcept
  {
    if constexpr (std::is_same_v<DataT, half> && std::is_same_v<AccT, float>) {
      return __half2float(aData);
    } else {
      return aData;
    }
  }
};

}  // namespace cuvs::distance::detail

namespace cuvs::gemm::kernel {

template <typename BaseGemmKernel>
struct Sm80OnlyGemmKernel : BaseGemmKernel {
  using BaseGemmKernel::BaseGemmKernel;

  CUTLASS_DEVICE
  static void invoke(typename BaseGemmKernel::Params const& params,
                     typename BaseGemmKernel::SharedStorage& shared_storage)
  {
    BaseGemmKernel::invoke(params, shared_storage);
  }

  CUTLASS_DEVICE
  void operator()(typename BaseGemmKernel::Params const& params,
                  typename BaseGemmKernel::SharedStorage& shared_storage)
  {
    BaseGemmKernel::operator()(params, shared_storage);
  }
};

template <typename DataT, typename AccT, typename OutT, bool IsRowMajor>
struct LeanHalfDoubleGemm;

template <bool IsRowMajor>
struct LeanHalfDoubleGemm<half, float, float, IsRowMajor> {
  using EpilogueOutputOp = cuvs::epilogue::thread::PairwiseDistanceEpilogueElementwise<
    float,
    float,
    float,
    float,
    float,
    1,
    cuvs::distance::detail::pairwise_cutlass_op<half, float>,
    raft::identity_op>;
  using ThreadblockShape   = cutlass::gemm::GemmShape<128, 128, 32>;
  using WarpShape          = cutlass::gemm::GemmShape<64, 64, 32>;
  using InstructionShape   = cutlass::gemm::GemmShape<16, 8, 16>;
  using Operator           = cutlass::arch::OpMultiplyAdd;
  using OperatorClass      = cutlass::arch::OpClassTensorOp;
  using ArchTag            = cutlass::arch::Sm80;
  using ThreadblockSwizzle = cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle;
  using LayoutOutput       = cutlass::layout::RowMajor;
  using NormXLayout =
    std::conditional_t<IsRowMajor, cutlass::layout::RowMajor, cutlass::layout::ColumnMajor>;
  using LayoutA_ =
    std::conditional_t<IsRowMajor, cutlass::layout::RowMajor, cutlass::layout::ColumnMajor>;
  using LayoutB_ =
    std::conditional_t<IsRowMajor, cutlass::layout::ColumnMajor, cutlass::layout::RowMajor>;

  using Mma =
    typename cutlass::gemm::threadblock::DefaultMma<cutlass::half_t,
                                                    LayoutA_,
                                                    2,
                                                    cutlass::half_t,
                                                    LayoutB_,
                                                    2,
                                                    float,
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

  using Epilogue = typename cuvs::epilogue::threadblock::PairwiseDistanceEpilogue<
    ThreadblockShape,
    typename Mma::Operator,
    kPartitionsK,
    float,
    typename EpilogueOutputOp::ElementT,
    float,
    EpilogueOutputOp,
    NormXLayout,
    EpilogueOutputOp::kCount>::Epilogue;

  using GemmKernel = Sm80OnlyGemmKernel<
    cutlass::gemm::kernel::GemmWithFusedEpilogue<Mma, Epilogue, ThreadblockSwizzle>>;
};

template <bool IsRowMajor>
struct LeanHalfDoubleGemm<double, double, double, IsRowMajor> {
  using EpilogueOutputOp = cuvs::epilogue::thread::PairwiseDistanceEpilogueElementwise<
    double,
    double,
    double,
    double,
    double,
    1,
    cuvs::distance::detail::pairwise_cutlass_op<double, double>,
    raft::identity_op>;
  using ThreadblockShape   = cutlass::gemm::GemmShape<64, 64, 16>;
  using WarpShape          = cutlass::gemm::GemmShape<32, 32, 16>;
  using InstructionShape   = cutlass::gemm::GemmShape<8, 8, 4>;
  using Operator           = cutlass::arch::OpMultiplyAdd;
  using OperatorClass      = cutlass::arch::OpClassTensorOp;
  using ArchTag            = cutlass::arch::Sm80;
  using ThreadblockSwizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
  using LayoutOutput       = cutlass::layout::RowMajor;
  using NormXLayout =
    std::conditional_t<IsRowMajor, cutlass::layout::RowMajor, cutlass::layout::ColumnMajor>;
  using LayoutA_ =
    std::conditional_t<IsRowMajor, cutlass::layout::RowMajor, cutlass::layout::ColumnMajor>;
  using LayoutB_ =
    std::conditional_t<IsRowMajor, cutlass::layout::ColumnMajor, cutlass::layout::RowMajor>;

  using Mma =
    typename cutlass::gemm::threadblock::DefaultMma<double,
                                                    LayoutA_,
                                                    1,
                                                    double,
                                                    LayoutB_,
                                                    1,
                                                    double,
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

  using Epilogue = typename cuvs::epilogue::threadblock::PairwiseDistanceEpilogue<
    ThreadblockShape,
    typename Mma::Operator,
    kPartitionsK,
    double,
    typename EpilogueOutputOp::ElementT,
    double,
    EpilogueOutputOp,
    NormXLayout,
    EpilogueOutputOp::kCount>::Epilogue;

  using GemmKernel = Sm80OnlyGemmKernel<
    cutlass::gemm::kernel::GemmWithFusedEpilogue<Mma, Epilogue, ThreadblockSwizzle>>;
};

}  // namespace cuvs::gemm::kernel

#ifndef __CUDA_ARCH__

namespace cuvs::distance::detail {

namespace {

template <typename GemmKernel>
cutlass::Status get_device_props(int32_t& device_sms, int32_t& sm_occupancy)
{
  thread_local int cached_device  = -1;
  thread_local int32_t cached_sms = 0;
  thread_local int32_t cached_occ = 0;
  int current_device              = -1;
  if (cudaGetDevice(&current_device) != cudaSuccess) { return cutlass::Status::kErrorInternal; }
  if (current_device != cached_device) {
    constexpr size_t kSmem = sizeof(typename GemmKernel::SharedStorage);
    if (cudaDeviceGetAttribute(&cached_sms, cudaDevAttrMultiProcessorCount, current_device) !=
        cudaSuccess) {
      return cutlass::Status::kErrorInternal;
    }
    if constexpr (kSmem >= (48 << 10)) {
      if (cudaFuncSetAttribute(cutlass::Kernel2<GemmKernel>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(kSmem)) != cudaSuccess) {
        return cutlass::Status::kErrorInternal;
      }
    }
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
          &cached_occ,
          cutlass::Kernel2<GemmKernel>,
          GemmKernel::kThreadCount,
          kSmem,
          cudaOccupancyDisableCachingOverride) != cudaSuccess) {
      return cutlass::Status::kErrorInternal;
    }
    cached_device = current_device;
  }
  device_sms   = cached_sms;
  sm_occupancy = cached_occ;
  return cutlass::Status::kSuccess;
}

template <typename DataT, typename AccT, typename OutT, bool IsRowMajor>
void launch_half_double_cutlass(
  pairwise_cutlass_mode mode,
  pairwise_matrix_params<int64_t, DataT, OutT, raft::identity_op> params,
  cudaStream_t stream)
{
  using Gemm              = cuvs::gemm::kernel::LeanHalfDoubleGemm<DataT, AccT, OutT, IsRowMajor>;
  using EpilogueOutputOp  = typename Gemm::EpilogueOutputOp;
  using cutlassDistKernel = typename Gemm::GemmKernel;
  constexpr size_t kSmem  = sizeof(typename cutlassDistKernel::SharedStorage);

  pairwise_cutlass_op<DataT, AccT> cutlass_op{mode};
  typename EpilogueOutputOp::Params epilog_op_param(cutlass_op, params.fin_op);

  constexpr int batch_count         = 1;
  constexpr auto gemm_mode          = cutlass::gemm::GemmUniversalMode::kGemm;
  constexpr uint32_t gridYZMax      = ((1 << (sizeof(uint16_t) * 8)) - 1);
  constexpr uint32_t max_batch_size = gridYZMax * cutlassDistKernel::ThreadblockShape::kN;
  int64_t numNbatches               = (params.n - 1 + max_batch_size) / max_batch_size;

  int32_t device_sms   = 0;
  int32_t sm_occupancy = 0;
  CUVS_CUTLASS_TRY(get_device_props<cutlassDistKernel>(device_sms, sm_occupancy));

  for (int64_t i = 0; i < numNbatches; i++) {
    const DataT *a, *b;
    int64_t gemm_lda, gemm_ldb;
    size_t offsetN = i * max_batch_size;

    if constexpr (IsRowMajor) {
      gemm_lda = params.ldy;
      gemm_ldb = params.ldx;
      a        = params.y + offsetN * gemm_lda;
      b        = params.x;
    } else {
      gemm_lda = params.ldx;
      gemm_ldb = params.ldy;
      a        = params.x;
      b        = params.y + offsetN;
    }
    int64_t chunkN   = (i + 1) * max_batch_size;
    int64_t currentN = (chunkN < params.n) ? max_batch_size : (params.n - offsetN);

    auto problem_size = IsRowMajor ? cutlass::gemm::GemmCoord(currentN, params.m, params.k)
                                   : cutlass::gemm::GemmCoord(params.m, currentN, params.k);

    typename cutlassDistKernel::Arguments arguments{gemm_mode,
                                                    problem_size,
                                                    batch_count,
                                                    epilog_op_param,
                                                    a,
                                                    b,
                                                    params.x_norm,
                                                    nullptr,
                                                    const_cast<OutT*>(params.y_norm) + offsetN,
                                                    params.out + offsetN,
                                                    int64_t{0},
                                                    int64_t{0},
                                                    int64_t{0},
                                                    int64_t{0},
                                                    int64_t{0},
                                                    int64_t{0},
                                                    gemm_lda,
                                                    gemm_ldb,
                                                    1,
                                                    0,
                                                    0,
                                                    params.ld_out};

    // Match GemmUniversalAdapter::to_underlying_arguments (kInternalTranspose iff LayoutC is
    // RowMajor).
    auto underlying_args = IsRowMajor ? arguments.transposed_problem() : arguments;
    typename cutlassDistKernel::Params kernel_params(underlying_args, device_sms, sm_occupancy);
    dim3 grid = kernel_params.get_grid_dims();
    if (!(grid.y <= std::numeric_limits<uint16_t>::max() &&
          grid.z <= std::numeric_limits<uint16_t>::max())) {
      CUVS_CUTLASS_TRY(cutlass::Status::kErrorInvalidProblem);
    }
    CUVS_CUTLASS_TRY(cutlassDistKernel::can_implement(underlying_args));

    size_t workspace_size = kernel_params.get_workspace_size();
    rmm::device_uvector<uint8_t> workspace(workspace_size, stream);
    CUVS_CUTLASS_TRY(kernel_params.init_workspace(workspace.data(), stream));

    dim3 block(cutlassDistKernel::kThreadCount, 1, 1);
    cutlass::Kernel2<cutlassDistKernel><<<grid, block, kSmem, stream>>>(kernel_params);
    if (cudaGetLastError() != cudaSuccess) { CUVS_CUTLASS_TRY(cutlass::Status::kErrorInternal); }
  }
}

}  // namespace

template <typename DataT, typename AccT, typename OutT, typename FinOpT>
bool try_pairwise_matrix_sm80_dispatch(pairwise_cutlass_mode mode,
                                       pairwise_matrix_params<int64_t, DataT, OutT, FinOpT> params,
                                       cudaStream_t stream)
{
  namespace arch     = raft::util::arch;
  auto cutlass_range = arch::SM_range(arch::SM_80(), arch::SM_future());
  auto kernel        = pairwise_matrix_sm80_arch_probe_kernel<DataT, AccT, OutT, FinOpT>;
  void* kernel_ptr   = reinterpret_cast<void*>(kernel);
  auto runtime_arch  = arch::kernel_virtual_arch(kernel_ptr);

  bool unsupported_half = (sizeof(DataT) == 2) && ((params.k % 2) != 0);
  if (unsupported_half || !cutlass_range.contains(runtime_arch)) { return false; }

  (void)determine_vec_len(params);

  if (params.is_row_major) {
    launch_half_double_cutlass<DataT, AccT, OutT, true>(mode, params, stream);
  } else {
    launch_half_double_cutlass<DataT, AccT, OutT, false>(mode, params, stream);
  }
  return true;
}

template bool try_pairwise_matrix_sm80_dispatch<half, float, float, raft::identity_op>(
  pairwise_cutlass_mode mode,
  pairwise_matrix_params<int64_t, half, float, raft::identity_op> params,
  cudaStream_t stream);

template bool try_pairwise_matrix_sm80_dispatch<double, double, double, raft::identity_op>(
  pairwise_cutlass_mode mode,
  pairwise_matrix_params<int64_t, double, double, raft::identity_op> params,
  cudaStream_t stream);

}  // namespace cuvs::distance::detail

#else

template __global__ void cuvs::distance::detail::
  pairwise_matrix_sm80_arch_probe_kernel<half, float, float, raft::identity_op>();
template __global__ void cuvs::distance::detail::
  pairwise_matrix_sm80_arch_probe_kernel<double, double, double, raft::identity_op>();
template __global__ void
  cutlass::Kernel2<cuvs::gemm::kernel::LeanHalfDoubleGemm<half, float, float, true>::GemmKernel>(
    cuvs::gemm::kernel::LeanHalfDoubleGemm<half, float, float, true>::GemmKernel::Params);
template __global__ void
  cutlass::Kernel2<cuvs::gemm::kernel::LeanHalfDoubleGemm<half, float, float, false>::GemmKernel>(
    cuvs::gemm::kernel::LeanHalfDoubleGemm<half, float, float, false>::GemmKernel::Params);
template __global__ void cutlass::Kernel2<
  cuvs::gemm::kernel::LeanHalfDoubleGemm<double, double, double, true>::GemmKernel>(
  cuvs::gemm::kernel::LeanHalfDoubleGemm<double, double, double, true>::GemmKernel::Params);
template __global__ void cutlass::Kernel2<
  cuvs::gemm::kernel::LeanHalfDoubleGemm<double, double, double, false>::GemmKernel>(
  cuvs::gemm::kernel::LeanHalfDoubleGemm<double, double, double, false>::GemmKernel::Params);

#endif

#pragma GCC diagnostic pop

#endif
