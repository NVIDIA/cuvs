/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "../nn_descent_bbq_types.hpp"

namespace cuvs::neighbors::cagra::detail::graph {

namespace bbq_raw = cuvs::neighbors::detail::bbq;
void launch_sort_bbq(cudaStream_t stream,
                     bbq_raw::encoding encoding_document,
                     bbq_raw::bbq_code_layout document_layout,
                     bbq_raw::encoding encoding_query,
                     bbq_raw::bbq_code_layout query_layout,
                     uint32_t dim,
                     const float* centroid_norm_sq,
                     uint32_t* graph,
                     uint32_t graph_size,
                     uint32_t graph_degree,
                     cuvs::distance::DistanceType metric);

}  // namespace cuvs::neighbors::cagra::detail::graph
