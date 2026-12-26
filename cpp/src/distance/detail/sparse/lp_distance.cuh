/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "common.hpp"
#include "coo_spmv.cuh"

#include <raft/core/operators.cuh>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/sparse/convert/coo.cuh>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>

namespace cuvs {
namespace distance {
namespace detail {
namespace sparse {

template <typename value_idx = int,
          typename value_t   = float,
          typename product_f,
          typename accum_f,
          typename write_f>
void unexpanded_lp_distances(value_t* out_dists,
                             const distances_config_t<value_idx, value_t>* config_,
                             product_f product_func,
                             accum_f accum_func,
                             write_f write_func)
{
  rmm::device_uvector<value_idx> coo_rows(std::max(config_->b_nnz, config_->a_nnz),
                                          raft::resource::get_cuda_stream(config_->handle));

  raft::sparse::convert::csr_to_coo(config_->b_indptr,
                                    config_->b_nrows,
                                    coo_rows.data(),
                                    config_->b_nnz,
                                    raft::resource::get_cuda_stream(config_->handle).get());

  balanced_coo_pairwise_generalized_spmv<value_idx, value_t>(
    out_dists, *config_, coo_rows.data(), product_func, accum_func, write_func);

  raft::sparse::convert::csr_to_coo(config_->a_indptr,
                                    config_->a_nrows,
                                    coo_rows.data(),
                                    config_->a_nnz,
                                    raft::resource::get_cuda_stream(config_->handle).get());

  balanced_coo_pairwise_generalized_spmv_rev<value_idx, value_t>(
    out_dists, *config_, coo_rows.data(), product_func, accum_func, write_func);
}

template <typename value_idx = int, typename value_t = float>
class l1_unexpanded_distances_t : public distances_t<value_t> {
 public:
  l1_unexpanded_distances_t(const distances_config_t<value_idx, value_t>& config) : config_(&config)
  {
  }

  void compute(value_t* out_dists)
  {
    unexpanded_lp_distances<value_idx, value_t>(
      out_dists,
      config_,
      sparse_algebraic_product_op<value_t>{sparse_algebraic_op_kind::absdiff},
      raft::add_op(),
      raft::atomic_add_op());
  }

 private:
  const distances_config_t<value_idx, value_t>* config_;
};

template <typename value_idx = int, typename value_t = float>
class l2_unexpanded_distances_t : public distances_t<value_t> {
 public:
  l2_unexpanded_distances_t(const distances_config_t<value_idx, value_t>& config) : config_(&config)
  {
  }

  void compute(value_t* out_dists)
  {
    unexpanded_lp_distances<value_idx, value_t>(
      out_dists,
      config_,
      sparse_algebraic_product_op<value_t>{sparse_algebraic_op_kind::sqdiff},
      raft::add_op(),
      raft::atomic_add_op());
  }

 protected:
  const distances_config_t<value_idx, value_t>* config_;
};

template <typename value_idx = int, typename value_t = float>
class l2_sqrt_unexpanded_distances_t : public l2_unexpanded_distances_t<value_idx, value_t> {
 public:
  l2_sqrt_unexpanded_distances_t(const distances_config_t<value_idx, value_t>& config)
    : l2_unexpanded_distances_t<value_idx, value_t>(config)
  {
  }

  void compute(value_t* out_dists)
  {
    l2_unexpanded_distances_t<value_idx, value_t>::compute(out_dists);

    uint64_t n = (uint64_t)this->config_->a_nrows * (uint64_t)this->config_->b_nrows;
    launch_sparse_postprocess(out_dists,
                              n,
                              sparse_postprocess_kind::l2_sqrt_unexpanded,
                              raft::resource::get_cuda_stream(this->config_->handle).get());
  }
};

template <typename value_idx = int, typename value_t = float>
class linf_unexpanded_distances_t : public distances_t<value_t> {
 public:
  explicit linf_unexpanded_distances_t(const distances_config_t<value_idx, value_t>& config)
    : config_(&config)
  {
  }

  void compute(value_t* out_dists)
  {
    unexpanded_lp_distances<value_idx, value_t>(
      out_dists, config_, raft::absdiff_op(), raft::max_op(), raft::atomic_max_op());
  }

 private:
  const distances_config_t<value_idx, value_t>* config_;
};

template <typename value_idx = int, typename value_t = float>
class canberra_unexpanded_distances_t : public distances_t<value_t> {
 public:
  explicit canberra_unexpanded_distances_t(const distances_config_t<value_idx, value_t>& config)
    : config_(&config)
  {
  }

  void compute(value_t* out_dists)
  {
    unexpanded_lp_distances<value_idx, value_t>(
      out_dists,
      config_,
      sparse_algebraic_product_op<value_t>{sparse_algebraic_op_kind::canberra},
      raft::add_op(),
      raft::atomic_add_op());
  }

 private:
  const distances_config_t<value_idx, value_t>* config_;
};

template <typename value_idx = int, typename value_t = float>
class lp_unexpanded_distances_t : public distances_t<value_t> {
 public:
  explicit lp_unexpanded_distances_t(const distances_config_t<value_idx, value_t>& config,
                                     value_t p_)
    : config_(&config), p(p_)
  {
  }

  void compute(value_t* out_dists)
  {
    unexpanded_lp_distances<value_idx, value_t>(
      out_dists,
      config_,
      sparse_transcendental_product_op<value_t>{sparse_transcendental_op_kind::lp, p},
      raft::add_op(),
      raft::atomic_add_op());

    uint64_t n         = (uint64_t)this->config_->a_nrows * (uint64_t)this->config_->b_nrows;
    value_t one_over_p = value_t{1} / p;
    launch_sparse_postprocess(out_dists,
                              n,
                              sparse_postprocess_kind::pow,
                              raft::resource::get_cuda_stream(config_->handle).get(),
                              one_over_p);
  }

 private:
  const distances_config_t<value_idx, value_t>* config_;
  value_t p;
};

template <typename value_idx = int, typename value_t = float>
class hamming_unexpanded_distances_t : public distances_t<value_t> {
 public:
  explicit hamming_unexpanded_distances_t(const distances_config_t<value_idx, value_t>& config)
    : config_(&config)
  {
  }

  void compute(value_t* out_dists)
  {
    unexpanded_lp_distances<value_idx, value_t>(
      out_dists,
      config_,
      sparse_algebraic_product_op<value_t>{sparse_algebraic_op_kind::notequal},
      raft::add_op(),
      raft::atomic_add_op());

    uint64_t n     = (uint64_t)config_->a_nrows * (uint64_t)config_->b_nrows;
    value_t n_cols = value_t{1} / static_cast<value_t>(config_->a_ncols);
    launch_sparse_postprocess(out_dists,
                              n,
                              sparse_postprocess_kind::scale,
                              raft::resource::get_cuda_stream(config_->handle).get(),
                              n_cols);
  }

 private:
  const distances_config_t<value_idx, value_t>* config_;
};

template <typename value_idx = int, typename value_t = float>
class jensen_shannon_unexpanded_distances_t : public distances_t<value_t> {
 public:
  explicit jensen_shannon_unexpanded_distances_t(
    const distances_config_t<value_idx, value_t>& config)
    : config_(&config)
  {
  }

  void compute(value_t* out_dists)
  {
    unexpanded_lp_distances<value_idx, value_t>(
      out_dists,
      config_,
      sparse_transcendental_product_op<value_t>{sparse_transcendental_op_kind::jensen_shannon},
      raft::add_op(),
      raft::atomic_add_op());

    uint64_t n = (uint64_t)this->config_->a_nrows * (uint64_t)this->config_->b_nrows;
    launch_sparse_postprocess(out_dists,
                              n,
                              sparse_postprocess_kind::jensen_shannon,
                              raft::resource::get_cuda_stream(config_->handle).get());
  }

 private:
  const distances_config_t<value_idx, value_t>* config_;
};

template <typename value_idx = int, typename value_t = float>
class kl_divergence_unexpanded_distances_t : public distances_t<value_t> {
 public:
  explicit kl_divergence_unexpanded_distances_t(
    const distances_config_t<value_idx, value_t>& config)
    : config_(&config)
  {
  }

  void compute(value_t* out_dists)
  {
    auto stream = raft::resource::get_cuda_stream(config_->handle).get();
    rmm::device_uvector<value_idx> coo_rows(std::max(config_->b_nnz, config_->a_nnz),
                                            raft::resource::get_cuda_stream(config_->handle));

    raft::sparse::convert::csr_to_coo(
      config_->b_indptr, config_->b_nrows, coo_rows.data(), config_->b_nnz, stream);

    balanced_coo_pairwise_generalized_spmv<value_idx, value_t>(
      out_dists,
      *config_,
      coo_rows.data(),
      sparse_transcendental_product_op<value_t>{sparse_transcendental_op_kind::kl_divergence},
      raft::add_op(),
      raft::atomic_add_op());

    uint64_t n = (uint64_t)this->config_->a_nrows * (uint64_t)this->config_->b_nrows;
    launch_sparse_postprocess(out_dists, n, sparse_postprocess_kind::scale, stream, value_t(0.5));
  }

 private:
  const distances_config_t<value_idx, value_t>* config_;
};

}  // END namespace sparse
}  // END namespace detail
}  // END namespace distance
}  // END namespace cuvs
