/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "nn_descent_bbq_types.hpp"
#include "nn_descent_types.hpp"

namespace cuvs::neighbors::nn_descent::detail {

namespace bbq_raw = cuvs::neighbors::detail::bbq;
cudaError_t launch_bbq_join(cudaStream_t stream,
                            size_t nrow,
                            const int* graph_new,
                            const int* rev_graph_new,
                            const int2* sizes_new,
                            const int* graph_old,
                            const int* rev_graph_old,
                            const int2* sizes_old,
                            bbq_raw::encoding dataset_document,
                            bbq_raw::encoding dataset_query,
                            bbq_raw::bbq_code_layout d_layout,
                            bbq_raw::bbq_code_layout q_layout,
                            uint32_t quantizer_dim,
                            const float* centroid_norm_sq,
                            InternalID_t<int>* graph,
                            DistData_t* dists,
                            int* locks,
                            cuvs::distance::DistanceType metric);

cudaError_t bbq_wmma_arch(cudaFuncAttributes* attr);

}  // namespace cuvs::neighbors::nn_descent::detail
