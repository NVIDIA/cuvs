/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "detail/jit_lto_kernels/kernel_def.cuh"
#include "ivf_pq_compute_similarity.hpp"  // cuvs::neighbors::ivf_pq::detail::selected
#include "ivf_pq_fp_8bit.cuh"
#include <cuvs/neighbors/ivf_pq.hpp>         // codebook_gen
#include <raft/util/cuda_rt_essentials.hpp>  // RAFT_CHECK_CUDA

#include <cuda/stream>  // cuda::stream_ref

#include <cstdint>

namespace cuvs::neighbors::ivf_pq::detail {

/**
 * Maximum value of k for the fused calculate & select in ivfpq.
 *
 * If runtime value of k is larger than this, the main search operation
 * is split into two kernels (per batch, first calculate distance, then select top-k).
 */
static constexpr int kMaxCapacity = 128;
static_assert((kMaxCapacity >= 32) && !(kMaxCapacity & (kMaxCapacity - 1)),
              "kMaxCapacity must be a power of two, not smaller than the WarpSize.");

// using weak attribute here, because it may be compiled multiple times.
auto RAFT_WEAK_FUNCTION is_local_topk_feasible(uint32_t k, uint32_t n_probes, uint32_t n_queries)
  -> bool
{
  if (k > kMaxCapacity) { return false; }            // warp_sort not possible
  if (n_queries * n_probes <= 16) { return false; }  // overall amount of work is too small
  return true;
}

template <typename OutT, typename LutT>
void compute_similarity_run(selected<OutT, LutT> s,
                            cuda::stream_ref stream,
                            uint32_t dim,
                            uint32_t n_probes,
                            uint32_t pq_dim,
                            uint32_t n_queries,
                            uint32_t queries_offset,
                            codebook_gen codebook_kind,
                            uint32_t topk,
                            uint32_t max_samples,
                            const float* cluster_centers,
                            const float* pq_centers,
                            const uint8_t* const* pq_dataset,
                            const uint32_t* cluster_labels,
                            const uint32_t* _chunk_indices,
                            const float* queries,
                            const uint32_t* index_list,
                            float* query_kths,
                            const int64_t* const* inds_ptrs,
                            uint32_t* bitset_ptr,
                            int64_t bitset_len,
                            int64_t original_nbits,
                            LutT* lut_scores,
                            OutT* _out_scores,
                            uint32_t* _out_indices)
{
  s.launcher->template dispatch<compute_similarity_func_t<OutT, LutT>>(stream.get(),
                                                                       s.grid_dim,
                                                                       s.block_dim,
                                                                       s.smem_size,
                                                                       dim,
                                                                       n_probes,
                                                                       pq_dim,
                                                                       n_queries,
                                                                       queries_offset,
                                                                       codebook_kind,
                                                                       topk,
                                                                       max_samples,
                                                                       cluster_centers,
                                                                       pq_centers,
                                                                       pq_dataset,
                                                                       cluster_labels,
                                                                       _chunk_indices,
                                                                       queries,
                                                                       index_list,
                                                                       query_kths,
                                                                       inds_ptrs,
                                                                       bitset_ptr,
                                                                       bitset_len,
                                                                       original_nbits,
                                                                       lut_scores,
                                                                       _out_scores,
                                                                       _out_indices);
  RAFT_CHECK_CUDA(stream.get());
}

}  // namespace cuvs::neighbors::ivf_pq::detail
