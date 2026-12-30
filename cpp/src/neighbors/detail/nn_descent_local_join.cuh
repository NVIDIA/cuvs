/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "nn_descent_kernels.cuh"
#include "nn_descent_local_join.hpp"

namespace cuvs::neighbors::nn_descent::detail {

template <typename T>
void launch_local_join(cudaStream_t stream,
                       size_t nrow,
                       bool use_simt,
                       const int* graph_new,
                       const int* rev_graph_new,
                       const int2* sizes_new,
                       const int* graph_old,
                       const int* rev_graph_old,
                       const int2* sizes_old,
                       const T* data,
                       size_t ndim,
                       InternalID_t<int>* graph_buffer,
                       DistData_t* dists_buffer,
                       int* locks,
                       DistData_t* l2_norms,
                       cuvs::distance::DistanceType metric,
                       const float* core_dists,
                       float alpha,
                       size_t n)
{
  if (use_simt) {
    local_join_kernel_simt<<<nrow, BLOCK_SIZE, 0, stream>>>(
      graph_new,
      rev_graph_new,
      sizes_new,
      graph_old,
      rev_graph_old,
      sizes_old,
      NUM_SAMPLES,
      data,
      ndim,
      graph_buffer,
      dists_buffer,
      locks,
      l2_norms,
      metric,
      reachability_epilogue{core_dists, alpha, n});
  } else {
    local_join_kernel_wmma<<<nrow, BLOCK_SIZE, 0, stream>>>(
      graph_new,
      rev_graph_new,
      sizes_new,
      graph_old,
      rev_graph_old,
      sizes_old,
      NUM_SAMPLES,
      data,
      ndim,
      graph_buffer,
      dists_buffer,
      locks,
      l2_norms,
      metric,
      reachability_epilogue{core_dists, alpha, n});
  }
}

}  // namespace cuvs::neighbors::nn_descent::detail
