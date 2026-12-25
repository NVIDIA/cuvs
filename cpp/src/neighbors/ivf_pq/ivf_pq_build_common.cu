/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../core/nvtx.hpp"
#include "../../preprocessing/detail/rotation_matrix.cuh"
#include "ivf_pq_build.cuh"
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/ivf_pq.hpp>
#include <raft/core/mdspan_types.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <algorithm>
#include <type_traits>

namespace cuvs::neighbors::ivf_pq {

namespace detail {

namespace {

template <uint32_t BlockSize>
__launch_bounds__(BlockSize) __global__
  void extract_subspace_residuals_kernel(const float* __restrict__ rot_src,
                                         const float* __restrict__ centers_rot,
                                         const uint32_t* __restrict__ labels,
                                         float* __restrict__ sub_trainsets,
                                         uint32_t n_subspaces,
                                         uint32_t pq_n_rows,
                                         uint32_t pq_len,
                                         uint32_t src_stride,
                                         uint32_t src_col_offset,
                                         uint32_t rot_dim,
                                         uint32_t j0)
{
  const uint32_t chunk_cols = n_subspaces * pq_len;
  const size_t total        = static_cast<size_t>(pq_n_rows) * chunk_cols;
  const size_t stride       = static_cast<size_t>(gridDim.x) * BlockSize;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * BlockSize + threadIdx.x; idx < total;
       idx += stride) {
    const uint32_t i   = static_cast<uint32_t>(idx / chunk_cols);
    const uint32_t col = static_cast<uint32_t>(idx % chunk_cols);
    const uint32_t b   = col / pq_len;
    const uint32_t d   = col % pq_len;
    const uint32_t lbl = labels[i];
    const float val    = rot_src[static_cast<size_t>(i) * src_stride + src_col_offset + col] -
                      centers_rot[static_cast<size_t>(lbl) * rot_dim + j0 * pq_len + col];
    sub_trainsets[(static_cast<size_t>(b) * pq_n_rows + i) * pq_len + d] = val;
  }
}

template <uint32_t BlockSize, uint32_t FixedDim>
__launch_bounds__(BlockSize) __global__
  void batched_pq_kmeans_kernel(const float* __restrict__ X_all,
                                uint32_t* __restrict__ labels_all,
                                float* __restrict__ pq_centers_out,
                                uint32_t uniform_n_rows,
                                const size_t* __restrict__ row_offsets,
                                const uint32_t* __restrict__ row_counts,
                                const uint32_t* __restrict__ codebook_ids,
                                uint32_t K,
                                uint32_t runtime_dim,
                                uint32_t kmeans_n_iters)
{
  const uint32_t b   = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t D   = FixedDim == 0 ? runtime_dim : FixedDim;
  const uint32_t N   = row_counts != nullptr ? row_counts[b] : uniform_n_rows;
  if (N == 0) { return; }

  const size_t row_off =
    row_offsets != nullptr ? row_offsets[b] : static_cast<size_t>(b) * uniform_n_rows;
  const uint32_t out_id = codebook_ids != nullptr ? codebook_ids[b] : b;

  const float* __restrict__ X     = X_all + row_off * D;
  uint32_t* __restrict__ labels   = labels_all + row_off;
  float* __restrict__ out_centers = pq_centers_out + static_cast<size_t>(out_id) * D * K;

  extern __shared__ float smem[];
  float* s_centers  = smem;
  float* s_sums     = s_centers + K * D;
  uint32_t* s_sizes = reinterpret_cast<uint32_t*>(s_sums + K * D);
  __shared__ uint32_t s_update_count;
  __shared__ uint32_t s_random_stride;

  if (tid == 0) {
    uint32_t stride = K > 1 ? K : 1u;
    while (true) {
      uint32_t a = stride;
      uint32_t m = N;
      while (m != 0) {
        uint32_t t = a % m;
        a          = m;
        m          = t;
      }
      if (a == 1u) { break; }
      ++stride;
    }
    s_random_stride = stride;
  }

  const uint32_t KD = K * D;
  for (uint32_t idx = tid; idx < KD; idx += BlockSize) {
    s_sums[idx] = 0.0f;
  }
  if (tid < K) { s_sizes[tid] = 0u; }
  __syncthreads();

  for (uint32_t i = tid; i < N; i += BlockSize) {
    const uint32_t k = i % K;
    const float* xi  = X + static_cast<size_t>(i) * D;
#pragma unroll
    for (uint32_t d = 0; d < D; ++d) {
      atomicAdd(&s_sums[k * D + d], xi[d]);
    }
    atomicAdd(&s_sizes[k], 1u);
  }
  __syncthreads();

  for (uint32_t idx = tid; idx < KD; idx += BlockSize) {
    const uint32_t cnt = s_sizes[idx / D];
    s_centers[idx]     = cnt > 0 ? s_sums[idx] / static_cast<float>(cnt) : 0.0f;
  }
  __syncthreads();

  constexpr uint32_t kBalancingPullback = 2;
  constexpr float kLowerTol             = 0.25f;
  constexpr float kCentroidOffset       = 0.05f;
  const bool random_donor_active        = (K >= 2 && N > 0);
  const float lower_threshold  = (static_cast<float>(N) / static_cast<float>(K)) * kLowerTol;
  const uint32_t average_u     = N / K;
  const uint32_t random_stride = s_random_stride;

  uint32_t n_iters           = kmeans_n_iters;
  uint32_t balancing_counter = kBalancingPullback;

  for (uint32_t iter = 0; iter < n_iters; ++iter) {
    if (iter > 0 && random_donor_active) {
      if (tid == 0) { s_update_count = 0u; }
      __syncthreads();

      if (tid < K && static_cast<float>(s_sizes[tid]) < lower_threshold) {
        // Same prime table and coprime receiver-indexed candidate sequence as kmeans_balanced.cuh.
        constexpr uint32_t kPrimes[40] = {
          29,   71,   113,  173,  229,  281,  349,  409,  463,  541,  601,  659,  733,  809,
          863,  941,  1013, 1069, 1151, 1223, 1291, 1373, 1451, 1511, 1583, 1657, 1733, 1811,
          1889, 1987, 2053, 2129, 2213, 2287, 2357, 2423, 2531, 2617, 2687, 2741};
        uint32_t i_primes = iter;
        uint32_t ofst;
        do {
          ofst = kPrimes[i_primes++ % 40u];
        } while (N % ofst == 0);

        uint32_t donor_row = N;
        uint32_t attempt   = 0;
        do {
          const int64_t counter =
            static_cast<int64_t>(attempt) * static_cast<int64_t>(random_stride) +
            static_cast<int64_t>(tid);
          const uint32_t candidate = static_cast<uint32_t>(
            (static_cast<int64_t>(ofst) * (counter + 1)) % static_cast<int64_t>(N));
          const uint32_t donor_size = s_sizes[labels[candidate]];
          if (donor_size >= average_u && static_cast<float>(donor_size) >= lower_threshold) {
            donor_row = candidate;
          }
          ++attempt;
        } while (donor_row >= N && attempt < N);

        if (donor_row < N) {
          atomicAdd(&s_update_count, 1u);
          const uint32_t donor_cluster = labels[donor_row];
          const float* donor_pt        = X + static_cast<size_t>(donor_row) * D;
#pragma unroll
          for (uint32_t d = 0; d < D; ++d) {
            const float dc         = s_centers[donor_cluster * D + d];
            s_centers[tid * D + d] = dc + kCentroidOffset * (donor_pt[d] - dc);
          }
        }
      }
      __syncthreads();

      if (s_update_count > 0u) {
        if (balancing_counter++ >= kBalancingPullback) {
          balancing_counter -= kBalancingPullback;
          ++n_iters;
        }
      }
    }

    for (uint32_t idx = tid; idx < KD; idx += BlockSize) {
      s_sums[idx] = 0.0f;
    }
    if (tid < K) { s_sizes[tid] = 0u; }
    __syncthreads();

    for (uint32_t i = tid; i < N; i += BlockSize) {
      float x_reg[FixedDim == 0 ? kBatchedPqKmeansMaxDim : FixedDim];
      const float* xi = X + static_cast<size_t>(i) * D;
#pragma unroll
      for (uint32_t d = 0; d < D; ++d) {
        x_reg[d] = xi[d];
      }

      uint32_t best_k = 0;
      float best_dist = 0.0f;
#pragma unroll
      for (uint32_t d = 0; d < D; ++d) {
        const float diff = x_reg[d] - s_centers[d];
        best_dist += diff * diff;
      }
      for (uint32_t k = 1; k < K; ++k) {
        float dist      = 0.0f;
        const float* ck = s_centers + k * D;
#pragma unroll
        for (uint32_t d = 0; d < D; ++d) {
          const float diff = x_reg[d] - ck[d];
          dist += diff * diff;
        }
        if (dist < best_dist) {
          best_dist = dist;
          best_k    = k;
        }
      }

      labels[i] = best_k;
#pragma unroll
      for (uint32_t d = 0; d < D; ++d) {
        atomicAdd(&s_sums[best_k * D + d], x_reg[d]);
      }
      atomicAdd(&s_sizes[best_k], 1u);
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < KD; idx += BlockSize) {
      const uint32_t cnt = s_sizes[idx / D];
      s_centers[idx]     = cnt > 0 ? s_sums[idx] / static_cast<float>(cnt) : 0.0f;
    }
    __syncthreads();
  }

  for (uint32_t idx = tid; idx < KD; idx += BlockSize) {
    const uint32_t d = idx / K;
    const uint32_t k = idx % K;
    out_centers[idx] = s_centers[k * D + d];
  }
}

}  // namespace

void launch_extract_subspace_residuals(raft::resources const& handle,
                                       const float* rot_src,
                                       const float* centers_rot,
                                       const uint32_t* labels,
                                       float* sub_trainsets,
                                       uint32_t n_subspaces,
                                       uint32_t pq_n_rows,
                                       uint32_t pq_len,
                                       uint32_t src_stride,
                                       uint32_t src_col_offset,
                                       uint32_t rot_dim,
                                       uint32_t j0)
{
  const size_t total = static_cast<size_t>(pq_n_rows) * n_subspaces * pq_len;
  if (total == 0) { return; }
  constexpr uint32_t kBlockSize = 256;
  const uint32_t blocks         = static_cast<uint32_t>(
    std::min<size_t>(raft::div_rounding_up_safe<size_t>(total, kBlockSize), 65535u));
  auto stream = raft::resource::get_cuda_stream(handle);
  extract_subspace_residuals_kernel<kBlockSize>
    <<<blocks, kBlockSize, 0, stream.get()>>>(rot_src,
                                              centers_rot,
                                              labels,
                                              sub_trainsets,
                                              n_subspaces,
                                              pq_n_rows,
                                              pq_len,
                                              src_stride,
                                              src_col_offset,
                                              rot_dim,
                                              j0);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void launch_batched_pq_kmeans(raft::resources const& handle,
                              const float* X,
                              uint32_t* labels,
                              float* pq_centers_out,
                              uint32_t n_problems,
                              uint32_t uniform_n_rows,
                              const size_t* row_offsets,
                              const uint32_t* row_counts,
                              const uint32_t* codebook_ids,
                              uint32_t pq_book_size,
                              uint32_t pq_len,
                              uint32_t kmeans_n_iters)
{
  if (n_problems == 0) { return; }
  constexpr uint32_t kBlockSize = 256;
  const size_t smem_bytes =
    (2 * static_cast<size_t>(pq_book_size) * pq_len + pq_book_size) * sizeof(float);
  auto stream = raft::resource::get_cuda_stream(handle);
  auto launch = [&](auto dim_tag) {
    constexpr uint32_t kDim = decltype(dim_tag)::value;
    batched_pq_kmeans_kernel<kBlockSize, kDim>
      <<<n_problems, kBlockSize, smem_bytes, stream.get()>>>(X,
                                                             labels,
                                                             pq_centers_out,
                                                             uniform_n_rows,
                                                             row_offsets,
                                                             row_counts,
                                                             codebook_ids,
                                                             pq_book_size,
                                                             pq_len,
                                                             kmeans_n_iters);
  };
  switch (pq_len) {
    case 1: launch(std::integral_constant<uint32_t, 1>{}); break;
    case 2: launch(std::integral_constant<uint32_t, 2>{}); break;
    case 4: launch(std::integral_constant<uint32_t, 4>{}); break;
    case 8: launch(std::integral_constant<uint32_t, 8>{}); break;
    default: launch(std::integral_constant<uint32_t, 0>{}); break;
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

}  // namespace detail
namespace helpers {

namespace codepacker {

void unpack(raft::resources const& res,
            raft::device_mdspan<const uint8_t,
                                list_spec_interleaved<uint32_t, uint32_t>::list_extents,
                                raft::row_major> list_data,
            uint32_t pq_bits,
            uint32_t offset,
            raft::device_matrix_view<uint8_t, uint32_t, raft::row_major> codes)
{
  detail::unpack_list_data(codes, list_data, offset, pq_bits, raft::resource::get_cuda_stream(res));
}

void unpack_contiguous(raft::resources const& res,
                       raft::device_mdspan<const uint8_t,
                                           list_spec_interleaved<uint32_t, uint32_t>::list_extents,
                                           raft::row_major> list_data,
                       uint32_t pq_bits,
                       uint32_t offset,
                       uint32_t n_rows,
                       uint32_t pq_dim,
                       uint8_t* codes)
{
  detail::unpack_contiguous_list_data(
    codes, list_data, n_rows, pq_dim, offset, pq_bits, raft::resource::get_cuda_stream(res));
}
void pack(raft::resources const& res,
          raft::device_matrix_view<const uint8_t, uint32_t, raft::row_major> codes,
          uint32_t pq_bits,
          uint32_t offset,
          raft::device_mdspan<uint8_t,
                              list_spec_interleaved<uint32_t, uint32_t>::list_extents,
                              raft::row_major> list_data)
{
  detail::pack_list_data(list_data, codes, offset, pq_bits, raft::resource::get_cuda_stream(res));
}

void pack_contiguous(raft::resources const& res,
                     const uint8_t* codes,
                     uint32_t n_rows,
                     uint32_t pq_dim,
                     uint32_t pq_bits,
                     uint32_t offset,
                     raft::device_mdspan<uint8_t,
                                         list_spec_interleaved<uint32_t, uint32_t>::list_extents,
                                         raft::row_major> list_data)
{
  detail::pack_contiguous_list_data(
    list_data, codes, n_rows, pq_dim, offset, pq_bits, raft::resource::get_cuda_stream(res));
}

void pack_list_data(raft::resources const& res,
                    index<int64_t>* index,
                    raft::device_matrix_view<const uint8_t, uint32_t, raft::row_major> codes,
                    uint32_t label,
                    uint32_t offset)
{
  detail::pack_list_data(res, index, codes, label, offset);
}

void pack_contiguous_list_data(raft::resources const& res,
                               index<int64_t>* index,
                               uint8_t* codes,
                               uint32_t n_rows,
                               uint32_t label,
                               uint32_t offset)
{
  detail::pack_contiguous_list_data(res, index, codes, n_rows, label, offset);
}

void unpack_list_data(raft::resources const& res,
                      const index<int64_t>& index,
                      raft::device_matrix_view<uint8_t, uint32_t, raft::row_major> out_codes,
                      uint32_t label,
                      uint32_t offset)
{
  detail::unpack_list_data(res, index, out_codes, label, offset);
}

void unpack_list_data(raft::resources const& res,
                      const index<int64_t>& index,
                      raft::device_vector_view<const uint32_t> in_cluster_indices,
                      raft::device_matrix_view<uint8_t, uint32_t, raft::row_major> out_codes,
                      uint32_t label)
{
  detail::unpack_list_data<int64_t>(res, index, out_codes, label, in_cluster_indices.data_handle());
}

void unpack_contiguous_list_data(raft::resources const& res,
                                 const index<int64_t>& index,
                                 uint8_t* out_codes,
                                 uint32_t n_rows,
                                 uint32_t label,
                                 uint32_t offset)
{
  detail::unpack_contiguous_list_data(res, index, out_codes, n_rows, label, offset);
}

void reconstruct_list_data(raft::resources const& res,
                           const index<int64_t>& index,
                           raft::device_matrix_view<float, uint32_t, raft::row_major> out_vectors,
                           uint32_t label,
                           uint32_t offset)
{
  detail::reconstruct_list_data<float, int64_t>(res, index, out_vectors, label, offset);
}

void reconstruct_list_data(raft::resources const& res,
                           const index<int64_t>& index,
                           raft::device_matrix_view<int8_t, uint32_t, raft::row_major> out_vectors,
                           uint32_t label,
                           uint32_t offset)
{
  detail::reconstruct_list_data<int8_t, int64_t>(res, index, out_vectors, label, offset);
}
void reconstruct_list_data(raft::resources const& res,
                           const index<int64_t>& index,
                           raft::device_matrix_view<uint8_t, uint32_t, raft::row_major> out_vectors,
                           uint32_t label,
                           uint32_t offset)
{
  detail::reconstruct_list_data<uint8_t, int64_t>(res, index, out_vectors, label, offset);
}

void reconstruct_list_data(raft::resources const& res,
                           const index<int64_t>& index,
                           raft::device_vector_view<const uint32_t> in_cluster_indices,
                           raft::device_matrix_view<float, uint32_t, raft::row_major> out_vectors,
                           uint32_t label)
{
  detail::reconstruct_list_data<float, int64_t>(
    res, index, out_vectors, label, in_cluster_indices.data_handle());
}
void reconstruct_list_data(raft::resources const& res,
                           const index<int64_t>& index,
                           raft::device_vector_view<const uint32_t> in_cluster_indices,
                           raft::device_matrix_view<int8_t, uint32_t, raft::row_major> out_vectors,
                           uint32_t label)
{
  detail::reconstruct_list_data<int8_t, int64_t>(
    res, index, out_vectors, label, in_cluster_indices.data_handle());
}
void reconstruct_list_data(raft::resources const& res,
                           const index<int64_t>& index,
                           raft::device_vector_view<const uint32_t> in_cluster_indices,
                           raft::device_matrix_view<uint8_t, uint32_t, raft::row_major> out_vectors,
                           uint32_t label)
{
  detail::reconstruct_list_data<uint8_t, int64_t>(
    res, index, out_vectors, label, in_cluster_indices.data_handle());
}

void extend_list_with_codes(
  raft::resources const& res,
  index<int64_t>* index,
  raft::device_matrix_view<const uint8_t, uint32_t, raft::row_major> new_codes,
  raft::device_vector_view<const int64_t, uint32_t, raft::row_major> new_indices,
  uint32_t label)
{
  detail::extend_list_with_codes<int64_t>(res, index, new_codes, new_indices, label);
}

void extend_list_with_contiguous_codes(
  raft::resources const& res,
  index<int64_t>* index,
  raft::device_matrix_view<const uint8_t, uint32_t, raft::row_major> new_codes,
  raft::device_vector_view<const int64_t, uint32_t, raft::row_major> new_indices,
  uint32_t label)
{
  detail::extend_list_with_contiguous_codes<int64_t>(res, index, new_codes, new_indices, label);
}

void extend_list(raft::resources const& res,
                 index<int64_t>* index,
                 raft::device_matrix_view<const float, uint32_t, raft::row_major> new_vectors,
                 raft::device_vector_view<const int64_t, uint32_t, raft::row_major> new_indices,
                 uint32_t label)
{
  detail::extend_list<float, int64_t>(res, index, new_vectors, new_indices, label);
}
void extend_list(raft::resources const& res,
                 index<int64_t>* index,
                 raft::device_matrix_view<const int8_t, uint32_t, raft::row_major> new_vectors,
                 raft::device_vector_view<const int64_t, uint32_t, raft::row_major> new_indices,
                 uint32_t label)
{
  detail::extend_list<int8_t, int64_t>(res, index, new_vectors, new_indices, label);
}
void extend_list(raft::resources const& res,
                 index<int64_t>* index,
                 raft::device_matrix_view<const uint8_t, uint32_t, raft::row_major> new_vectors,
                 raft::device_vector_view<const int64_t, uint32_t, raft::row_major> new_indices,
                 uint32_t label)
{
  detail::extend_list<uint8_t, int64_t>(res, index, new_vectors, new_indices, label);
}

};  // namespace codepacker

void erase_list(raft::resources const& res, index<int64_t>* index, uint32_t label)
{
  detail::erase_list<int64_t>(res, index, label);
}

void reset_index(const raft::resources& res, index<int64_t>* index)
{
  auto stream = raft::resource::get_cuda_stream(res);

  cuvs::spatial::knn::detail::utils::memzero(
    index->accum_sorted_sizes().data_handle(), index->accum_sorted_sizes().size(), stream);
  cuvs::spatial::knn::detail::utils::memzero(
    index->list_sizes().data_handle(), index->list_sizes().size(), stream);
  cuvs::spatial::knn::detail::utils::memzero(
    index->data_ptrs().data_handle(), index->data_ptrs().size(), stream);
  cuvs::spatial::knn::detail::utils::memzero(
    index->inds_ptrs().data_handle(), index->inds_ptrs().size(), stream);
}

void extract_centers(raft::resources const& res,
                     const cuvs::neighbors::ivf_pq::index<int64_t>& index,
                     raft::device_matrix_view<float, int64_t, raft::row_major> cluster_centers)
{
  detail::extract_centers(res, index, cluster_centers);
}

void extract_centers(raft::resources const& res,
                     const cuvs::neighbors::ivf_pq::index<int64_t>& index,
                     raft::host_matrix_view<float, int64_t, raft::row_major> cluster_centers)
{
  detail::extract_centers(res, index, cluster_centers);
}

void recompute_internal_state(const raft::resources& res, index<int64_t>* index)
{
  ivf::detail::recompute_internal_state(res, *index);
}

void make_rotation_matrix(
  raft::resources const& res,
  raft::device_matrix_view<float, uint32_t, raft::row_major> rotation_matrix,
  bool force_random_rotation)
{
  RAFT_EXPECTS(rotation_matrix.extent(0) > 0 && rotation_matrix.extent(1) > 0,
               "rotation_matrix must have non-zero extents");

  uint32_t rot_dim = rotation_matrix.extent(0);
  uint32_t dim     = rotation_matrix.extent(1);

  cuvs::preprocessing::detail::make_rotation_matrix(res,
                                                    force_random_rotation,
                                                    rot_dim,
                                                    dim,
                                                    rotation_matrix.data_handle(),
                                                    raft::random::RngState(7ULL));
}

void pad_centers_with_norms(
  raft::resources const& res,
  raft::device_matrix_view<const float, uint32_t, raft::row_major> centers,
  raft::device_matrix_view<float, uint32_t, raft::row_major> padded_centers)
{
  RAFT_EXPECTS(padded_centers.extent(1) == raft::round_up_safe(centers.extent(1) + 1, 8u),
               "padded_centers must have extent(1) == round_up(centers.extent(1) + 1, 8u). Got "
               "padded_centers.extent(1) = %u, expected %u",
               padded_centers.extent(1),
               raft::round_up_safe(centers.extent(1) + 1, 8u));
  detail::pad_centers_with_norms(res,
                                 centers.data_handle(),
                                 centers.extent(0),
                                 centers.extent(1),
                                 padded_centers.extent(1),
                                 padded_centers.data_handle());
}

void pad_centers_with_norms(
  raft::resources const& res,
  raft::host_matrix_view<const float, uint32_t, raft::row_major> centers,
  raft::device_matrix_view<float, uint32_t, raft::row_major> padded_centers)
{
  RAFT_EXPECTS(padded_centers.extent(1) == raft::round_up_safe(centers.extent(1) + 1, 8u),
               "padded_centers must have extent(1) == round_up(centers.extent(1) + 1, 8u). Got "
               "padded_centers.extent(1) = %u, expected %u",
               padded_centers.extent(1),
               raft::round_up_safe(centers.extent(1) + 1, 8u));
  detail::pad_centers_with_norms(res,
                                 centers.data_handle(),
                                 centers.extent(0),
                                 centers.extent(1),
                                 padded_centers.extent(1),
                                 padded_centers.data_handle());
}

void rotate_padded_centers(
  raft::resources const& res,
  raft::device_matrix_view<const float, uint32_t, raft::row_major> padded_centers,
  raft::device_matrix_view<const float, uint32_t, raft::row_major> rotation_matrix,
  raft::device_matrix_view<float, uint32_t, raft::row_major> rotated_centers)
{
  uint32_t n_lists     = padded_centers.extent(0);
  uint32_t centers_dim = padded_centers.extent(1);
  uint32_t rot_dim     = rotation_matrix.extent(0);
  uint32_t dim         = rotation_matrix.extent(1);

  RAFT_EXPECTS(rotated_centers.extent(0) == n_lists,
               "centers_rot must have extent(0) == n_lists. Got centers_rot.extent(0) = %u, "
               "expected %u",
               rotated_centers.extent(0),
               n_lists);
  RAFT_EXPECTS(rotated_centers.extent(1) == rot_dim,
               "centers_rot must have extent(1) == rot_dim. Got centers_rot.extent(1) = %u, "
               "expected %u",
               rotated_centers.extent(1),
               rot_dim);
  RAFT_EXPECTS(centers_dim >= dim,
               "centers must have at least dim columns. Got centers.extent(1) = %u, "
               "expected >= %u",
               centers_dim,
               dim);

  auto stream = raft::resource::get_cuda_stream(res);

  float alpha = 1.0f;
  float beta  = 0.0f;

  raft::linalg::gemm(res,
                     true,   // transpose rotation_matrix
                     false,  // don't transpose centers
                     rot_dim,
                     n_lists,
                     dim,
                     &alpha,
                     rotation_matrix.data_handle(),
                     dim,  // lda (leading dim of rotation_matrix)
                     padded_centers.data_handle(),
                     centers_dim,  // ldb (leading dim of centers, accounting for potential padding)
                     &beta,
                     rotated_centers.data_handle(),
                     rot_dim,  // ldc (leading dim of output)
                     stream.get());
}

void resize_list(raft::resources const& res,
                 std::shared_ptr<list_data_base<int64_t, uint32_t>>& orig_list,
                 const list_spec_flat<uint32_t, int64_t>& spec,
                 uint32_t new_used_size,
                 uint32_t old_used_size)
{
  auto typed_list = std::static_pointer_cast<list_data_flat<int64_t>>(orig_list);
  cuvs::neighbors::ivf::resize_list(res, typed_list, spec, new_used_size, old_used_size);
  orig_list = typed_list;
}

void resize_list(raft::resources const& res,
                 std::shared_ptr<list_data_base<int64_t, uint32_t>>& orig_list,
                 const list_spec_interleaved<uint32_t, int64_t>& spec,
                 uint32_t new_used_size,
                 uint32_t old_used_size)
{
  auto typed_list = std::static_pointer_cast<list_data_interleaved<int64_t>>(orig_list);
  cuvs::neighbors::ivf::resize_list(res, typed_list, spec, new_used_size, old_used_size);
  orig_list = typed_list;
}

}  // namespace helpers

}  // namespace cuvs::neighbors::ivf_pq
