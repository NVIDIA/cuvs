/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "./detail/brute_force_fused_l2.cuh"
#include "./detail/fused_l2_knn.cuh"

namespace cuvs::neighbors::detail {

void launch_fused_l2_knn(size_t D,
                         int64_t* out_inds,
                         float* out_dists,
                         const float* index,
                         const float* query,
                         size_t n_index_rows,
                         size_t n_query_rows,
                         int k,
                         bool rowMajorIndex,
                         bool rowMajorQuery,
                         cudaStream_t stream,
                         cuvs::distance::DistanceType metric,
                         const float* index_norms,
                         const float* query_norms)
{
  fusedL2Knn(D,
             out_inds,
             out_dists,
             index,
             query,
             n_index_rows,
             n_query_rows,
             k,
             rowMajorIndex,
             rowMajorQuery,
             stream,
             metric,
             index_norms,
             query_norms);
}

}  // namespace cuvs::neighbors::detail
