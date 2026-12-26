/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "./detail/brute_force_inst.cuh"

namespace cuvs::neighbors::detail {

void haversine_knn_f32(int64_t* out_inds,
                       float* out_dists,
                       const void* index,
                       const void* query,
                       size_t n_index_rows,
                       size_t n_query_rows,
                       int k,
                       bool is_half,
                       cudaStream_t stream)
{
  haversine_knn_f32_kernel<int64_t, 1024>
    <<<n_query_rows, 128, 0, stream>>>(out_inds, out_dists, index, query, n_index_rows, k, is_half);
}

}  // namespace cuvs::neighbors::detail

namespace CUVS_EXPORT cuvs {
namespace neighbors {
namespace brute_force {

CUVS_INST_BFKNN(float, float);

template class cuvs::neighbors::brute_force::index<float, float>;

}  // namespace brute_force
}  // namespace neighbors
}  // namespace CUVS_EXPORT cuvs
