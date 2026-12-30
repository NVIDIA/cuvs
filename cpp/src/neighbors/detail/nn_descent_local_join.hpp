/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

#include "nn_descent_types.hpp"
#include <cuda_fp16.h>
#include <cuvs/distance/distance_type.hpp>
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
                       size_t n);

}  // namespace cuvs::neighbors::nn_descent::detail
