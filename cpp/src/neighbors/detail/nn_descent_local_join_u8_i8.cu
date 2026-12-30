/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "nn_descent_local_join.cuh"

namespace cuvs::neighbors::nn_descent::detail {

template void launch_local_join(cudaStream_t stream,
                                size_t nrow,
                                bool use_simt,
                                const int* graph_new,
                                const int* rev_graph_new,
                                const int2* sizes_new,
                                const int* graph_old,
                                const int* rev_graph_old,
                                const int2* sizes_old,
                                const uint8_t* data,
                                size_t ndim,
                                InternalID_t<int>* graph_buffer,
                                DistData_t* dists_buffer,
                                int* locks,
                                DistData_t* l2_norms,
                                cuvs::distance::DistanceType metric,
                                const float* core_dists,
                                float alpha,
                                size_t n);
template void launch_local_join(cudaStream_t stream,
                                size_t nrow,
                                bool use_simt,
                                const int* graph_new,
                                const int* rev_graph_new,
                                const int2* sizes_new,
                                const int* graph_old,
                                const int* rev_graph_old,
                                const int2* sizes_old,
                                const int8_t* data,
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
