/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gmm_kernels.cuh"
#include "gmm_kernels_launch.hpp"

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/random/rng.cuh>
#include <raft/random/rng_state.hpp>

#include <rmm/exec_policy.hpp>
#include <thrust/fill.h>
#include <thrust/for_each.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace cuvs::cluster::gmm::detail {

template <typename T>
void launch_e_step_log_prob_small(const T* X,
                                  const T* weights,
                                  const T* means,
                                  const T* prec_chol,
                                  const T* log_det,
                                  int n,
                                  int d,
                                  int K,
                                  int prec_pc,
                                  T* log_prob,
                                  cudaStream_t stream)
{
  const int blk = (sizeof(T) == 8 && d >= 50) ? 32 : E_STEP_BLOCK;
  dim3 block(blk);
  dim3 grid((n + blk - 1) / blk, K);
  size_t shmem = ((size_t)d + upper_tri_size(d) + (size_t)blk * d) * sizeof(T);
  if (shmem > 48 * 1024) {
    cudaFuncSetAttribute(
      e_step_log_prob_small_kernel<T, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem);
  }
  e_step_log_prob_small_kernel<T, 0><<<grid, block, shmem, stream>>>(
    X, weights, means, prec_chol, log_det, n, d, K, prec_pc, log_prob);
}

template <typename T>
void launch_e_step_log_prob_large64(const T* X,
                                    const T* weights,
                                    const T* means,
                                    const T* prec_chol,
                                    const T* log_det,
                                    int n,
                                    int d,
                                    int K,
                                    int prec_pc,
                                    T* log_prob,
                                    cudaStream_t stream)
{
  dim3 block(E_STEP_THREAD64_BLOCK);
  dim3 grid((n - 1) / E_STEP_THREAD64_BLOCK + 1, K);
  size_t shmem =
    ((size_t)E_STEP_LARGE64_TILE + (size_t)E_STEP_LARGE64_TILE * E_STEP_LARGE64_TILE) * sizeof(T);
  e_step_log_prob_large_d_thread64_kernel<T, E_STEP_LARGE64_TILE><<<grid, block, shmem, stream>>>(
    X, weights, means, prec_chol, log_det, n, d, K, prec_pc, log_prob);
}

template <typename T>
void launch_e_step_center(
  const T* X, const T* means, int n, int d, int k, T* centered, cudaStream_t stream)
{
  int threads = 256;
  int blocks  = (int)(((size_t)n * d + threads - 1) / threads);
  e_step_center_kernel<T><<<blocks, threads, 0, stream>>>(X, means, n, d, k, centered);
}

template <typename T>
void launch_fused_center_proj(
  const T* prec_chol, const T* means, int d, int K, int prec_pc, T* c_out, cudaStream_t stream)
{
  int threads = 256;
  int blocks  = (int)(((size_t)K * d + threads - 1) / threads);
  fused_center_proj_kernel<T>
    <<<blocks, threads, 0, stream>>>(prec_chol, means, d, K, prec_pc, c_out);
}

template <typename T>
void launch_e_step_log_prob_from_y(const T* y,
                                   const T* weights,
                                   const T* log_det,
                                   int n,
                                   int d,
                                   int K,
                                   int k,
                                   T* log_prob,
                                   cudaStream_t stream)
{
  int threads = 256;
  int blocks  = (n + threads - 1) / threads;
  e_step_log_prob_from_y_kernel<T>
    <<<blocks, threads, 0, stream>>>(y, weights, log_det, n, d, K, k, log_prob);
}

template <typename T>
void launch_e_step_normalize(
  const T* log_prob, int n, int K, T* resp, T* log_prob_norm, cudaStream_t stream)
{
  int nb = 32;
  while (nb < K && nb < 256)
    nb <<= 1;
  e_step_normalize_kernel<T><<<dim3(n), dim3(nb), 0, stream>>>(log_prob, n, K, resp, log_prob_norm);
}

template <typename T>
void launch_m_step_finalize_means(
  const T* N_k, const T* num, T* weights, T* means, T eps, int n, int d, int K, cudaStream_t stream)
{
  m_step_finalize_means_kernel<T>
    <<<dim3(K), dim3(256), 0, stream>>>(N_k, num, weights, means, eps, n, d, K);
}

template <typename T>
void launch_weighted_center(const T* X,
                            const T* resp,
                            const T* means,
                            int n,
                            int d,
                            int K,
                            int k,
                            T* centered,
                            cudaStream_t stream)
{
  int threads = 256;
  int blocks  = (int)(((size_t)n * d + threads - 1) / threads);
  weighted_center_kernel<T><<<blocks, threads, 0, stream>>>(X, resp, means, n, d, K, k, centered);
}

template <typename T>
void launch_m_step_finalize_cov_full(
  const T* N_k, T* cov, T reg_covar, T eps, int d, int K, cudaStream_t stream)
{
  m_step_finalize_cov_full_kernel<T>
    <<<dim3(K), dim3(256), 0, stream>>>(N_k, cov, reg_covar, eps, d, K);
}

template <typename T>
void launch_elementwise_square(const T* in, size_t n, T* out, cudaStream_t stream)
{
  int threads = 256;
  int blocks  = (int)((n + threads - 1) / threads);
  elementwise_square_kernel<T><<<blocks, threads, 0, stream>>>(in, n, out);
}

template <typename T>
void launch_m_step_finalize_diag(const T* N_k,
                                 const T* num2,
                                 const T* means,
                                 T reg_covar,
                                 T eps,
                                 int d,
                                 int K,
                                 T* out,
                                 cudaStream_t stream)
{
  m_step_finalize_diag_kernel<T>
    <<<dim3(K), dim3(256), 0, stream>>>(N_k, num2, means, reg_covar, eps, d, K, out);
}

template <typename T>
void launch_m_step_spherical_from_diag(const T* diag_var, int d, int K, T* out, cudaStream_t stream)
{
  m_step_spherical_from_diag_kernel<T><<<dim3(K), dim3(256), 0, stream>>>(diag_var, d, K, out);
}

template <typename T>
void launch_scale_rows_by(
  const T* means, const T* N_k, T eps, int d, int K, T* out, cudaStream_t stream)
{
  scale_rows_by_kernel<T><<<dim3(K), dim3(256), 0, stream>>>(means, N_k, eps, d, K, out);
}

template <typename T>
void launch_m_step_finalize_tied(
  const T* XtX, const T* weighted_outer, T sum_nk, T reg_covar, int d, T* cov, cudaStream_t stream)
{
  size_t total = (size_t)d * d;
  int threads  = 256;
  int blocks   = (int)((total + threads - 1) / threads);
  m_step_finalize_tied_kernel<T>
    <<<blocks, threads, 0, stream>>>(XtX, weighted_outer, sum_nk, reg_covar, d, cov);
}

template <typename T>
void launch_recip_sqrt(const T* in, size_t n, T* out, cudaStream_t stream)
{
  recip_sqrt_kernel<T><<<dim3((unsigned)((n + 255) / 256)), dim3(256), 0, stream>>>(in, n, out);
}

template <typename T>
void launch_log_det_full(const T* prec_chol, int d, int K, T* log_det, cudaStream_t stream)
{
  log_det_full_kernel<T><<<dim3(K), dim3(REDUCE_BLOCK), 0, stream>>>(prec_chol, d, K, log_det);
}

template <typename T>
void launch_log_det_tied(const T* prec_chol, int d, int K, T* log_det, cudaStream_t stream)
{
  log_det_tied_kernel<T><<<dim3(1), dim3(REDUCE_BLOCK), 0, stream>>>(prec_chol, d, K, log_det);
}

template <typename T>
void launch_log_det_diag(const T* prec_chol, int d, int K, T* log_det, cudaStream_t stream)
{
  log_det_diag_kernel<T><<<dim3(K), dim3(REDUCE_BLOCK), 0, stream>>>(prec_chol, d, K, log_det);
}

template <typename T>
void launch_log_det_spherical(const T* prec_chol, int d, int K, T* log_det, cudaStream_t stream)
{
  log_det_spherical_kernel<T>
    <<<dim3((K + 255) / 256), dim3(256), 0, stream>>>(prec_chol, d, K, log_det);
}

template <typename T>
void launch_set_identity(T* mat, int d, cudaStream_t stream)
{
  set_identity_kernel<T>
    <<<dim3((int)(((size_t)d * d + 255) / 256)), dim3(256), 0, stream>>>(mat, d);
}

template <typename T>
void launch_set_identity_batched(T* mat, int d, int K, cudaStream_t stream)
{
  set_identity_batched_kernel<T>
    <<<dim3((int)(((size_t)K * d * d + 255) / 256)), dim3(256), 0, stream>>>(mat, d, K);
}

template <typename T>
void launch_argmax(const T* resp, int n, int K, int* labels, cudaStream_t stream)
{
  argmax_kernel<T><<<dim3((n + 255) / 256), dim3(256), 0, stream>>>(resp, n, K, labels);
}

template <typename T>
void launch_labels_to_onehot(const int* labels, int n, int K, T* resp, cudaStream_t stream)
{
  labels_to_onehot_kernel<T><<<dim3((n + 255) / 256), dim3(256), 0, stream>>>(labels, n, K, resp);
}

template <typename T>
void launch_scatter_onehot_tile(
  const int* rfd_idx, int K, int t0, int nt, T* resp, cudaStream_t stream)
{
  scatter_onehot_tile_kernel<T>
    <<<dim3((K + 255) / 256), dim3(256), 0, stream>>>(rfd_idx, K, t0, nt, resp);
}

template <typename T>
void launch_normalize_rows(T* resp, int n, int K, cudaStream_t stream)
{
  normalize_rows_kernel<T><<<dim3((n + 255) / 256), dim3(256), 0, stream>>>(resp, n, K);
}

template <typename T>
void launch_fused_const(
  const T* weights, const T* log_det, int d, int K, T* const_k, cudaStream_t stream)
{
  fused_const_kernel<T>
    <<<dim3((K + 255) / 256), dim3(256), 0, stream>>>(weights, log_det, d, K, const_k);
}

template <typename T>
void launch_fused_lse_init(T* rmax, T* rsum, T* best_lp, int* labels, int n, cudaStream_t stream)
{
  int threads = 256;
  int blocks  = (n + threads - 1) / threads;
  fused_lse_init_kernel<T><<<blocks, threads, 0, stream>>>(rmax, rsum, best_lp, labels, n);
}

template <typename T>
void launch_fused_fold_from_y(const T* y,
                              const T* const_k,
                              const T* c,
                              int n,
                              int d,
                              int k,
                              T* rmax,
                              T* rsum,
                              T* best_lp,
                              int* labels,
                              cudaStream_t stream)
{
  int threads = 256;
  int blocks  = (n + threads - 1) / threads;
  fused_fold_from_y_kernel<T>
    <<<blocks, threads, 0, stream>>>(y, const_k, c, n, d, k, rmax, rsum, best_lp, labels);
}

template <typename T>
void launch_fused_lse_finalize(
  const T* rmax, const T* rsum, int n, T* log_prob_norm, cudaStream_t stream)
{
  int threads = 256;
  int blocks  = (n + threads - 1) / threads;
  fused_lse_finalize_kernel<T><<<blocks, threads, 0, stream>>>(rmax, rsum, n, log_prob_norm);
}

template <typename T>
void launch_estep_tiled(const T* X,
                        const T* means,
                        const T* prec_chol,
                        const T* const_k,
                        int n,
                        int d,
                        int K,
                        bool diag,
                        T* log_prob_norm,
                        int* labels,
                        T* log_prob,
                        cudaStream_t stream)
{
  constexpr int FEAT = 32;
  constexpr int CELL = (sizeof(T) == 4) ? 64 : 32;
  constexpr int TPB  = 256;
  int gb             = (n - 1) / TPB + 1;
  if (diag) {
    estep_tiled_kernel<T, CELL, FEAT, true><<<gb, TPB, 0, stream>>>(
      X, means, prec_chol, const_k, n, d, K, log_prob_norm, labels, log_prob);
  } else {
    estep_tiled_kernel<T, CELL, FEAT, false><<<gb, TPB, 0, stream>>>(
      X, means, prec_chol, const_k, n, d, K, log_prob_norm, labels, log_prob);
  }
}

template <typename T>
void launch_fill_scalar(T* dst, size_t n, T val, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::fill_n(rmm::exec_policy_nosync(stream), dst, n, val);
}

template <typename T>
void launch_check_positive(const T* in, size_t n, int* nonpos_flag, cudaStream_t stream)
{
  if (n == 0) { return; }
  thrust::for_each(rmm::exec_policy_nosync(stream), in, in + n, [nonpos_flag] __device__(T v) {
    if (v <= T(0)) { *nonpos_flag = 1; }
  });
}

template <typename T>
void launch_fill_uniform_philox(T* out, size_t n, uint64_t seed, cudaStream_t stream)
{
  if (n == 0) { return; }
  raft::resources res;
  raft::resource::set_cuda_stream(res, stream);
  raft::random::RngState rng(seed);
  raft::random::uniform(res, rng, out, n, T(0), T(1));
}

#define INSTANTIATE_GMM_LAUNCHERS(T)                                                              \
  template void launch_e_step_log_prob_small<T>(                                                  \
    const T*, const T*, const T*, const T*, const T*, int, int, int, int, T*, cudaStream_t);      \
  template void launch_e_step_log_prob_large64<T>(                                                \
    const T*, const T*, const T*, const T*, const T*, int, int, int, int, T*, cudaStream_t);      \
  template void launch_e_step_center<T>(const T*, const T*, int, int, int, T*, cudaStream_t);     \
  template void launch_fused_center_proj<T>(const T*, const T*, int, int, int, T*, cudaStream_t); \
  template void launch_e_step_log_prob_from_y<T>(                                                 \
    const T*, const T*, const T*, int, int, int, int, T*, cudaStream_t);                          \
  template void launch_e_step_normalize<T>(const T*, int, int, T*, T*, cudaStream_t);             \
  template void launch_m_step_finalize_means<T>(                                                  \
    const T*, const T*, T*, T*, T, int, int, int, cudaStream_t);                                  \
  template void launch_weighted_center<T>(                                                        \
    const T*, const T*, const T*, int, int, int, int, T*, cudaStream_t);                          \
  template void launch_m_step_finalize_cov_full<T>(const T*, T*, T, T, int, int, cudaStream_t);   \
  template void launch_elementwise_square<T>(const T*, size_t, T*, cudaStream_t);                 \
  template void launch_m_step_finalize_diag<T>(                                                   \
    const T*, const T*, const T*, T, T, int, int, T*, cudaStream_t);                              \
  template void launch_m_step_spherical_from_diag<T>(const T*, int, int, T*, cudaStream_t);       \
  template void launch_scale_rows_by<T>(const T*, const T*, T, int, int, T*, cudaStream_t);       \
  template void launch_m_step_finalize_tied<T>(const T*, const T*, T, T, int, T*, cudaStream_t);  \
  template void launch_recip_sqrt<T>(const T*, size_t, T*, cudaStream_t);                         \
  template void launch_log_det_full<T>(const T*, int, int, T*, cudaStream_t);                     \
  template void launch_log_det_tied<T>(const T*, int, int, T*, cudaStream_t);                     \
  template void launch_log_det_diag<T>(const T*, int, int, T*, cudaStream_t);                     \
  template void launch_log_det_spherical<T>(const T*, int, int, T*, cudaStream_t);                \
  template void launch_set_identity<T>(T*, int, cudaStream_t);                                    \
  template void launch_set_identity_batched<T>(T*, int, int, cudaStream_t);                       \
  template void launch_argmax<T>(const T*, int, int, int*, cudaStream_t);                         \
  template void launch_labels_to_onehot<T>(const int*, int, int, T*, cudaStream_t);               \
  template void launch_scatter_onehot_tile<T>(const int*, int, int, int, T*, cudaStream_t);       \
  template void launch_normalize_rows<T>(T*, int, int, cudaStream_t);                             \
  template void launch_fused_const<T>(const T*, const T*, int, int, T*, cudaStream_t);            \
  template void launch_fused_lse_init<T>(T*, T*, T*, int*, int, cudaStream_t);                    \
  template void launch_fused_fold_from_y<T>(                                                      \
    const T*, const T*, const T*, int, int, int, T*, T*, T*, int*, cudaStream_t);                 \
  template void launch_fused_lse_finalize<T>(const T*, const T*, int, T*, cudaStream_t);          \
  template void launch_estep_tiled<T>(                                                            \
    const T*, const T*, const T*, const T*, int, int, int, bool, T*, int*, T*, cudaStream_t);     \
  template void launch_fill_scalar<T>(T*, size_t, T, cudaStream_t);                               \
  template void launch_check_positive<T>(const T*, size_t, int*, cudaStream_t);                   \
  template void launch_fill_uniform_philox<T>(T*, size_t, uint64_t, cudaStream_t);

INSTANTIATE_GMM_LAUNCHERS(float)
INSTANTIATE_GMM_LAUNCHERS(double)

#undef INSTANTIATE_GMM_LAUNCHERS

}  // namespace cuvs::cluster::gmm::detail
