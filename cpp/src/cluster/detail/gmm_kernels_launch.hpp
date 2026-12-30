/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::cluster::gmm::detail {

constexpr int E_STEP_BLOCK          = 64;
constexpr int E_STEP_LARGE64_TILE   = 64;
constexpr int E_STEP_THREAD64_BLOCK = 512;
constexpr int REDUCE_BLOCK          = 256;

inline size_t upper_tri_size(size_t d) { return (d * (d + 1)) / 2; }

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
                                  cudaStream_t stream);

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
                                    cudaStream_t stream);

template <typename T>
void launch_e_step_center(
  const T* X, const T* means, int n, int d, int k, T* centered, cudaStream_t stream);

template <typename T>
void launch_fused_center_proj(
  const T* prec_chol, const T* means, int d, int K, int prec_pc, T* c_out, cudaStream_t stream);

template <typename T>
void launch_e_step_log_prob_from_y(const T* y,
                                   const T* weights,
                                   const T* log_det,
                                   int n,
                                   int d,
                                   int K,
                                   int k,
                                   T* log_prob,
                                   cudaStream_t stream);

template <typename T>
void launch_e_step_normalize(
  const T* log_prob, int n, int K, T* resp, T* log_prob_norm, cudaStream_t stream);

template <typename T>
void launch_m_step_finalize_means(const T* N_k,
                                  const T* num,
                                  T* weights,
                                  T* means,
                                  T eps,
                                  int n,
                                  int d,
                                  int K,
                                  cudaStream_t stream);

template <typename T>
void launch_weighted_center(const T* X,
                            const T* resp,
                            const T* means,
                            int n,
                            int d,
                            int K,
                            int k,
                            T* centered,
                            cudaStream_t stream);

template <typename T>
void launch_m_step_finalize_cov_full(
  const T* N_k, T* cov, T reg_covar, T eps, int d, int K, cudaStream_t stream);

template <typename T>
void launch_elementwise_square(const T* in, size_t n, T* out, cudaStream_t stream);

template <typename T>
void launch_m_step_finalize_diag(const T* N_k,
                                 const T* num2,
                                 const T* means,
                                 T reg_covar,
                                 T eps,
                                 int d,
                                 int K,
                                 T* out,
                                 cudaStream_t stream);

template <typename T>
void launch_m_step_spherical_from_diag(
  const T* diag_var, int d, int K, T* out, cudaStream_t stream);

template <typename T>
void launch_scale_rows_by(
  const T* means, const T* N_k, T eps, int d, int K, T* out, cudaStream_t stream);

template <typename T>
void launch_m_step_finalize_tied(
  const T* XtX, const T* weighted_outer, T sum_nk, T reg_covar, int d, T* cov, cudaStream_t stream);

template <typename T>
void launch_recip_sqrt(const T* in, size_t n, T* out, cudaStream_t stream);

template <typename T>
void launch_log_det_full(const T* prec_chol, int d, int K, T* log_det, cudaStream_t stream);

template <typename T>
void launch_log_det_tied(const T* prec_chol, int d, int K, T* log_det, cudaStream_t stream);

template <typename T>
void launch_log_det_diag(const T* prec_chol, int d, int K, T* log_det, cudaStream_t stream);

template <typename T>
void launch_log_det_spherical(const T* prec_chol, int d, int K, T* log_det, cudaStream_t stream);

template <typename T>
void launch_set_identity(T* mat, int d, cudaStream_t stream);

template <typename T>
void launch_set_identity_batched(T* mat, int d, int K, cudaStream_t stream);

template <typename T>
void launch_argmax(const T* resp, int n, int K, int* labels, cudaStream_t stream);

template <typename T>
void launch_labels_to_onehot(const int* labels, int n, int K, T* resp, cudaStream_t stream);

template <typename T>
void launch_scatter_onehot_tile(
  const int* rfd_idx, int K, int t0, int nt, T* resp, cudaStream_t stream);

template <typename T>
void launch_normalize_rows(T* resp, int n, int K, cudaStream_t stream);

template <typename T>
void launch_fused_const(
  const T* weights, const T* log_det, int d, int K, T* const_k, cudaStream_t stream);

template <typename T>
void launch_fused_lse_init(T* rmax, T* rsum, T* best_lp, int* labels, int n, cudaStream_t stream);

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
                              cudaStream_t stream);

template <typename T>
void launch_fused_lse_finalize(
  const T* rmax, const T* rsum, int n, T* log_prob_norm, cudaStream_t stream);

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
                        cudaStream_t stream);

template <typename T>
void launch_fill_scalar(T* dst, size_t n, T val, cudaStream_t stream);

template <typename T>
void launch_check_positive(const T* in, size_t n, int* nonpos_flag, cudaStream_t stream);

template <typename T>
void launch_fill_uniform_philox(T* out, size_t n, uint64_t seed, cudaStream_t stream);

}  // namespace cuvs::cluster::gmm::detail
