/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#define CUVS_NN_DESCENT_BBQ_INST

#include <neighbors/detail/nn_descent.cuh>

namespace cuvs::neighbors::nn_descent::detail {

CUVS_EXPORT void check_bbq_wmma_arch()
{
  auto kernel       = local_join_kernel_bbq_wmma<bbq_code_layout::packed_4b,
                                                 bbq_code_layout::packed_4b,
                                                 int,
                                                 InternalID_t<int>,
                                                 raft::identity_op>;
  auto runtime_arch = raft::util::arch::kernel_virtual_arch(reinterpret_cast<void*>(kernel));
  RAFT_EXPECTS(
    raft::util::arch::SM_range(raft::util::arch::SM_75(), raft::util::arch::SM_future())
      .contains(runtime_arch),
    "The BBQ packed_4b layout requires int4 tensor cores (compute capability 7.5 or newer), but "
    "the local join kernel resolves to %d.%d here. Use transposed_4b for 4-bit codes instead.",
    runtime_arch.value() / 100,
    (runtime_arch.value() / 10) % 10);
}

template CUVS_EXPORT void launch_local_join_bbq<int, raft::identity_op>(
  cudaStream_t stream,
  size_t nrow,
  const int* graph_new,
  const int* rev_graph_new,
  const int2* sizes_new,
  const int* graph_old,
  const int* rev_graph_old,
  const int2* sizes_old,
  bbq_encoding_view_t dataset_document,
  bbq_encoding_view_t dataset_query,
  bbq_code_layout d_layout,
  bbq_code_layout q_layout,
  uint32_t quantizer_dim,
  raft::device_scalar_view<const float, int64_t> centroid_norm_sq,
  InternalID_t<int>* graph,
  DistData_t* dists,
  int* locks,
  cuvs::distance::DistanceType metric,
  raft::identity_op dist_epilogue);

}  // namespace cuvs::neighbors::nn_descent::detail
