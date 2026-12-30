/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#define CUVS_FUSED_L2_KNN_KERNELS_ONLY 1
#include "./detail/fused_l2_knn.cuh"

namespace cuvs::neighbors::detail {

void fused_l2_exp_knn_f32_raw(int64_t m,
                              int64_t n,
                              int64_t k,
                              int64_t lda,
                              int64_t ldb,
                              int64_t ldd,
                              const float* x,
                              const float* y,
                              const float* xn,
                              const float* yn,
                              bool sqrt,
                              float* out_dists,
                              int64_t* out_inds,
                              int64_t numOfNN,
                              cudaStream_t stream,
                              void* workspace,
                              size_t& worksize)
{
  fusedL2ExpKnn<float, float, float, int64_t, false, true>(m,
                                                           n,
                                                           k,
                                                           lda,
                                                           ldb,
                                                           ldd,
                                                           x,
                                                           y,
                                                           xn,
                                                           yn,
                                                           sqrt,
                                                           out_dists,
                                                           out_inds,
                                                           numOfNN,
                                                           stream,
                                                           workspace,
                                                           worksize);
}

}  // namespace cuvs::neighbors::detail
