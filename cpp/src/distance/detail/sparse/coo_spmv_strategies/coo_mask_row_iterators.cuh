/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../common.hpp"
#include "../utils.cuh"

#include <raft/util/cuda_dev_essentials.cuh>  // raft::ceildiv

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cub/device/device_scan.cuh>
#include <thrust/transform.h>

#include <cstddef>

namespace cuvs {
namespace distance {
namespace detail {
namespace sparse {

template <typename value_idx>
class mask_row_it {
 public:
  mask_row_it(const value_idx* full_indptr_,
              const value_idx& n_rows_,
              value_idx* mask_row_idx_ = NULL)
    : full_indptr(full_indptr_), mask_row_idx(mask_row_idx_), n_rows(n_rows_)
  {
  }

  __device__ inline value_idx get_row_idx(const int& n_blocks_nnz_b)
  {
    if (mask_row_idx != NULL) {
      return mask_row_idx[blockIdx.x / n_blocks_nnz_b];
    } else {
      return blockIdx.x / n_blocks_nnz_b;
    }
  }

  __device__ inline void get_row_offsets(const value_idx& row_idx,
                                         value_idx& start_offset,
                                         value_idx& stop_offset,
                                         const value_idx& n_blocks_nnz_b,
                                         bool& first_a_chunk,
                                         bool& last_a_chunk)
  {
    start_offset = full_indptr[row_idx];
    stop_offset  = full_indptr[row_idx + 1] - 1;
  }

  __device__ constexpr inline void get_indices_boundary(const value_idx* indices,
                                                        value_idx& indices_len,
                                                        value_idx& start_offset,
                                                        value_idx& stop_offset,
                                                        value_idx& start_index,
                                                        value_idx& stop_index,
                                                        bool& first_a_chunk,
                                                        bool& last_a_chunk)
  {
    // do nothing;
  }

  __device__ constexpr inline bool check_indices_bounds(value_idx& start_index_a,
                                                        value_idx& stop_index_a,
                                                        value_idx& index_b)
  {
    return true;
  }

  const value_idx *full_indptr, &n_rows;
  value_idx* mask_row_idx;
};

template <typename value_idx>
RAFT_KERNEL fill_chunk_indices_kernel(value_idx* n_chunks_per_row,
                                      value_idx* chunk_indices,
                                      value_idx n_rows)
{
  auto tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid < n_rows) {
    auto start = n_chunks_per_row[tid];
    auto end   = n_chunks_per_row[tid + 1];

#pragma unroll
    for (int i = start; i < end; i++) {
      chunk_indices[i] = tid;
    }
  }
}

// Unified iterator for hash_strategy handling both unchunked rows (chunk_indices == nullptr)
// and chunked rows (chunk_indices != nullptr) so both paths share one compiled SpMV kernel.
template <typename value_idx>
class chunked_mask_row_it {
 public:
  chunked_mask_row_it(const value_idx* full_indptr_,
                      value_idx* mask_row_idx_,
                      int row_chunk_size_                = 0,
                      const value_idx* n_chunks_per_row_ = nullptr,
                      const value_idx* chunk_indices_    = nullptr)
    : full_indptr(full_indptr_),
      mask_row_idx(mask_row_idx_),
      n_chunks_per_row(n_chunks_per_row_),
      chunk_indices(chunk_indices_),
      row_chunk_size(row_chunk_size_)
  {
  }

  static value_idx init(const value_idx* indptr,
                        const value_idx* mask_row_idx,
                        const value_idx& n_rows,
                        const int row_chunk_size,
                        rmm::device_uvector<value_idx>& n_chunks_per_row,
                        rmm::device_uvector<value_idx>& chunk_indices,
                        cudaStream_t stream)
  {
    n_chunks_per_row.set_element_to_zero_async(0, stream);
    if (n_rows > 0) {
      auto policy = rmm::exec_policy_nosync(stream);
      n_chunks_per_row_functor chunk_functor(indptr, row_chunk_size);
      thrust::transform(
        policy, mask_row_idx, mask_row_idx + n_rows, n_chunks_per_row.begin() + 1, chunk_functor);

      std::size_t temp_bytes = 0;
      RAFT_CUDA_TRY(cub::DeviceScan::InclusiveSum(nullptr,
                                                  temp_bytes,
                                                  n_chunks_per_row.data() + 1,
                                                  n_chunks_per_row.data() + 1,
                                                  n_rows,
                                                  stream));
      rmm::device_uvector<std::byte> temp_storage(temp_bytes, stream);
      RAFT_CUDA_TRY(cub::DeviceScan::InclusiveSum(temp_storage.data(),
                                                  temp_bytes,
                                                  n_chunks_per_row.data() + 1,
                                                  n_chunks_per_row.data() + 1,
                                                  n_rows,
                                                  stream));
    }

    value_idx total_blocks = 0;
    raft::update_host(&total_blocks, n_chunks_per_row.data() + n_rows, 1, stream);
    RAFT_CUDA_TRY(cudaStreamSynchronize(stream));

    fill_chunk_indices(n_rows, total_blocks, n_chunks_per_row, chunk_indices, stream);
    return total_blocks;
  }

  __device__ inline value_idx get_row_idx(const int& n_blocks_nnz_b) const
  {
    auto block_row = blockIdx.x / n_blocks_nnz_b;
    if (chunk_indices != nullptr) { return mask_row_idx[chunk_indices[block_row]]; }
    return mask_row_idx[block_row];
  }

  __device__ inline void get_row_offsets(const value_idx& row_idx,
                                         value_idx& start_offset,
                                         value_idx& stop_offset,
                                         const int& n_blocks_nnz_b,
                                         bool& first_a_chunk,
                                         bool& last_a_chunk) const
  {
    if (chunk_indices == nullptr) {
      start_offset  = full_indptr[row_idx];
      stop_offset   = full_indptr[row_idx + 1] - 1;
      first_a_chunk = true;
      last_a_chunk  = true;
      return;
    }

    auto chunk_index    = blockIdx.x / n_blocks_nnz_b;
    auto chunk_val      = chunk_indices[chunk_index];
    auto prev_n_chunks  = n_chunks_per_row[chunk_val];
    auto relative_chunk = chunk_index - prev_n_chunks;
    first_a_chunk       = relative_chunk == 0;

    start_offset = full_indptr[row_idx] + relative_chunk * row_chunk_size;
    stop_offset  = start_offset + row_chunk_size;

    auto final_stop_offset = full_indptr[row_idx + 1];

    last_a_chunk = stop_offset >= final_stop_offset;
    stop_offset  = last_a_chunk ? final_stop_offset - 1 : stop_offset - 1;
  }

  __device__ inline void get_indices_boundary(const value_idx* indices,
                                              value_idx& row_idx,
                                              value_idx& start_offset,
                                              value_idx& stop_offset,
                                              value_idx& start_index,
                                              value_idx& stop_index,
                                              bool& first_a_chunk,
                                              bool& last_a_chunk) const
  {
    if (chunk_indices == nullptr) { return; }
    start_index = first_a_chunk ? start_index : indices[start_offset - 1] + 1;
    stop_index  = last_a_chunk ? stop_index : indices[stop_offset];
  }

  __device__ inline bool check_indices_bounds(value_idx& start_index_a,
                                              value_idx& stop_index_a,
                                              value_idx& index_b) const
  {
    return (chunk_indices == nullptr) || (index_b >= start_index_a && index_b <= stop_index_a);
  }

  const value_idx* full_indptr;
  value_idx* mask_row_idx;
  const value_idx* n_chunks_per_row;
  const value_idx* chunk_indices;
  value_idx row_chunk_size;

  struct n_chunks_per_row_functor {
   public:
    n_chunks_per_row_functor(const value_idx* indptr_, value_idx row_chunk_size_)
      : indptr(indptr_), row_chunk_size(row_chunk_size_)
    {
    }

    __host__ __device__ value_idx operator()(const value_idx& i)
    {
      auto degree = indptr[i + 1] - indptr[i];
      return raft::ceildiv(degree, (value_idx)row_chunk_size);
    }

    const value_idx* indptr;
    value_idx row_chunk_size;
  };

 private:
  static void fill_chunk_indices(const value_idx& n_rows,
                                 value_idx total_row_blocks,
                                 rmm::device_uvector<value_idx>& n_chunks_per_row,
                                 rmm::device_uvector<value_idx>& chunk_indices,
                                 cudaStream_t stream)
  {
    auto n_threads = std::min(n_rows, 256);
    auto n_blocks  = raft::ceildiv(n_rows, (value_idx)n_threads);

    chunk_indices.resize(total_row_blocks, stream);

    fill_chunk_indices_kernel<value_idx>
      <<<n_blocks, n_threads, 0, stream>>>(n_chunks_per_row.data(), chunk_indices.data(), n_rows);
  }
};

}  // namespace sparse
}  // namespace detail
}  // namespace distance
}  // namespace cuvs
