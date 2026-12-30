/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)

namespace raft {
struct identity_op;
}

namespace cuvs::distance::detail {

template <typename DataT, typename AccT, typename OutT, typename FinOpT>
__global__ void pairwise_matrix_sm80_arch_probe_kernel()
{
}

template __global__ void
pairwise_matrix_sm80_arch_probe_kernel<float, float, float, raft::identity_op>();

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

  __device__ AccT operator()(DataT aData) const noexcept { return aData; }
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

template <int VecLen>
struct LeanFloatRowGemm {
  using EpilogueOutputOp = cuvs::epilogue::thread::PairwiseDistanceEpilogueElementwise<
    float,
    float,
    float,
    float,
    float,
    1,
    cuvs::distance::detail::pairwise_cutlass_op<float, float>,
    raft::identity_op>;
  using ThreadblockShape   = cutlass::gemm::GemmShape<128, 128, 16>;
  using WarpShape          = cutlass::gemm::GemmShape<64, 64, 16>;
  using InstructionShape   = cutlass::gemm::GemmShape<16, 8, 4>;
  using Operator           = cutlass::arch::OpMultiplyAddFastF32;
  using OperatorClass      = cutlass::arch::OpClassTensorOp;
  using ArchTag            = cutlass::arch::Sm80;
  using ThreadblockSwizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
  using LayoutOutput       = cutlass::layout::RowMajor;
  using NormXLayout        = cutlass::layout::RowMajor;
  using LayoutA_           = cutlass::layout::RowMajor;
  using LayoutB_           = cutlass::layout::ColumnMajor;

  using Mma =
    typename cutlass::gemm::threadblock::DefaultMma<float,
                                                    LayoutA_,
                                                    VecLen,
                                                    float,
                                                    LayoutB_,
                                                    VecLen,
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

template <int VecLen>
void launch_float_row_cutlass(
  pairwise_cutlass_mode mode,
  pairwise_matrix_params<int64_t, float, float, raft::identity_op> params,
  cudaStream_t stream)
{
  using Gemm              = cuvs::gemm::kernel::LeanFloatRowGemm<VecLen>;
  using EpilogueOutputOp  = typename Gemm::EpilogueOutputOp;
  using cutlassDistKernel = typename Gemm::GemmKernel;
  constexpr size_t kSmem  = sizeof(typename cutlassDistKernel::SharedStorage);

  pairwise_cutlass_op<float, float> cutlass_op{mode};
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
    size_t offsetN   = i * max_batch_size;
    int64_t chunkN   = (i + 1) * max_batch_size;
    int64_t currentN = (chunkN < params.n) ? max_batch_size : (params.n - offsetN);

    auto problem_size = cutlass::gemm::GemmCoord(currentN, params.m, params.k);

    typename cutlassDistKernel::Arguments arguments{gemm_mode,
                                                    problem_size,
                                                    batch_count,
                                                    epilog_op_param,
                                                    params.y + offsetN * params.ldy,
                                                    params.x,
                                                    params.x_norm,
                                                    nullptr,
                                                    const_cast<float*>(params.y_norm) + offsetN,
                                                    params.out + offsetN,
                                                    int64_t{0},
                                                    int64_t{0},
                                                    int64_t{0},
                                                    int64_t{0},
                                                    int64_t{0},
                                                    int64_t{0},
                                                    params.ldy,
                                                    params.ldx,
                                                    1,
                                                    0,
                                                    0,
                                                    params.ld_out};

    // Match GemmUniversalAdapter::to_underlying_arguments (kInternalTranspose is true for RowMajor
    // C).
    auto underlying_args = arguments.transposed_problem();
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

template <typename DataT, typename AccT, typename OutT, typename FinOpT, bool IsRowMajor>
void pairwise_matrix_sm80_launch_layout(pairwise_cutlass_mode mode,
                                        pairwise_matrix_params<int64_t, DataT, OutT, FinOpT> params,
                                        int vec_len,
                                        cudaStream_t stream)
{
  switch (vec_len) {
    case 4: launch_float_row_cutlass<4>(mode, params, stream); break;
    case 2: launch_float_row_cutlass<2>(mode, params, stream); break;
    default: launch_float_row_cutlass<1>(mode, params, stream); break;
  }
}

extern template void
pairwise_matrix_sm80_launch_layout<float, float, float, raft::identity_op, false>(
  pairwise_cutlass_mode,
  pairwise_matrix_params<int64_t, float, float, raft::identity_op>,
  int,
  cudaStream_t);

template void pairwise_matrix_sm80_launch_layout<float, float, float, raft::identity_op, true>(
  pairwise_cutlass_mode mode,
  pairwise_matrix_params<int64_t, float, float, raft::identity_op> params,
  int vec_len,
  cudaStream_t stream);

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

  if (!cutlass_range.contains(runtime_arch)) { return false; }

  int vec_len = determine_vec_len(params);
  if (params.is_row_major) {
    pairwise_matrix_sm80_launch_layout<DataT, AccT, OutT, FinOpT, true>(
      mode, params, vec_len, stream);
  } else {
    pairwise_matrix_sm80_launch_layout<DataT, AccT, OutT, FinOpT, false>(
      mode, params, vec_len, stream);
  }
  return true;
}

template bool try_pairwise_matrix_sm80_dispatch<float, float, float, raft::identity_op>(
  pairwise_cutlass_mode mode,
  pairwise_matrix_params<int64_t, float, float, raft::identity_op> params,
  cudaStream_t stream);

}  // namespace cuvs::distance::detail

#else

template __global__ void cuvs::distance::detail::
  pairwise_matrix_sm80_arch_probe_kernel<float, float, float, raft::identity_op>();
template __global__ void cutlass::Kernel2<cuvs::gemm::kernel::LeanFloatRowGemm<4>::GemmKernel>(
  cuvs::gemm::kernel::LeanFloatRowGemm<4>::GemmKernel::Params);
template __global__ void cutlass::Kernel2<cuvs::gemm::kernel::LeanFloatRowGemm<2>::GemmKernel>(
  cuvs::gemm::kernel::LeanFloatRowGemm<2>::GemmKernel::Params);
template __global__ void cutlass::Kernel2<cuvs::gemm::kernel::LeanFloatRowGemm<1>::GemmKernel>(
  cuvs::gemm::kernel::LeanFloatRowGemm<1>::GemmKernel::Params);

#endif

#pragma GCC diagnostic pop

#endif
