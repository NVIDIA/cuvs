/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/detail/macros.hpp>
#include <raft/core/math.hpp>
#include <raft/core/operators.hpp>
#include <raft/util/cuda_dev_essentials.cuh>

#include <cub/warp/warp_reduce.cuh>

#include <cstdint>

namespace cuvs {
namespace distance {
namespace detail {
namespace sparse {

enum class sparse_algebraic_op_kind : uint8_t {
  mul,
  absdiff,
  sqdiff,
  notequal,
  canberra,
};

// Runtime-dispatched algebraic product ops share one SpMV kernel per (strategy, dtype)
// without pulling in transcendental libm tables or raising register pressure.
template <typename value_t>
struct sparse_algebraic_product_op {
  sparse_algebraic_op_kind kind;

  __host__ __device__ constexpr explicit sparse_algebraic_product_op(
    sparse_algebraic_op_kind k) noexcept
    : kind(k)
  {
  }

  __device__ __forceinline__ value_t operator()(value_t a, value_t b) const
  {
    switch (kind) {
      case sparse_algebraic_op_kind::mul: return a * b;
      case sparse_algebraic_op_kind::absdiff: return raft::abs(a - b);
      case sparse_algebraic_op_kind::sqdiff: {
        value_t diff = a - b;
        return diff * diff;
      }
      case sparse_algebraic_op_kind::notequal: return static_cast<value_t>(a != b);
      case sparse_algebraic_op_kind::canberra: {
        value_t d = fabs(a) + fabs(b);
        return ((d != 0) * fabs(a - b)) / (d + (d == 0));
      }
    }
    return value_t{0};
  }
};

enum class sparse_transcendental_op_kind : uint8_t {
  hellinger,
  lp,
  jensen_shannon,
  kl_divergence,
};

// Transcendental product ops share a separate SpMV kernel so their higher register
// usage stays isolated from the algebraic fast path.
template <typename value_t>
struct sparse_transcendental_product_op {
  sparse_transcendental_op_kind kind;
  value_t param;

  __host__ __device__ constexpr explicit sparse_transcendental_product_op(
    sparse_transcendental_op_kind k, value_t p = value_t{0}) noexcept
    : kind(k), param(p)
  {
  }

  __device__ __forceinline__ value_t operator()(value_t a, value_t b) const
  {
    switch (kind) {
      case sparse_transcendental_op_kind::hellinger: return raft::sqrt(a) * raft::sqrt(b);
      case sparse_transcendental_op_kind::lp: return raft::pow(a - b, param);
      case sparse_transcendental_op_kind::jensen_shannon: {
        value_t m   = value_t(0.5f) * (a + b);
        bool a_zero = a == 0;
        bool b_zero = b == 0;

        value_t x = (!a_zero * m) / (a_zero + a);
        value_t y = (!b_zero * m) / (b_zero + b);

        bool x_zero = x == 0;
        bool y_zero = y == 0;

        return (-a * (!x_zero * log(x + x_zero))) + (-b * (!y_zero * log(y + y_zero)));
      }
      case sparse_transcendental_op_kind::kl_divergence: return a * log(a / b);
    }
    return value_t{0};
  }
};

enum class sparse_postprocess_kind : uint8_t {
  l2_sqrt_expanded,
  l2_sqrt_unexpanded,
  hellinger,
  jensen_shannon,
  russelrao,
  scale,
  pow,
};

template <typename value_t>
RAFT_KERNEL sparse_postprocess_kernel(
  value_t* out, uint64_t n, sparse_postprocess_kind kind, value_t a, value_t b)
{
  uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) { return; }
  value_t input = out[i];
  value_t res   = input;
  switch (kind) {
    case sparse_postprocess_kind::l2_sqrt_expanded:
      res = input < value_t{0} ? value_t{0} : raft::sqrt(input);
      break;
    case sparse_postprocess_kind::l2_sqrt_unexpanded: {
      int neg = input < 0 ? -1 : 1;
      res     = raft::sqrt(abs(input) * neg);
      break;
    }
    case sparse_postprocess_kind::hellinger: {
      bool rectifier = (1 - input) > 0;
      res            = raft::sqrt(rectifier * (1 - input));
      break;
    }
    case sparse_postprocess_kind::jensen_shannon: res = raft::sqrt(value_t(0.5) * input); break;
    case sparse_postprocess_kind::russelrao: res = (a - input) * b; break;
    case sparse_postprocess_kind::scale: res = input * a; break;
    case sparse_postprocess_kind::pow: res = raft::pow(input, a); break;
  }
  out[i] = res;
}

template <typename value_t>
inline void launch_sparse_postprocess(value_t* out,
                                      uint64_t n,
                                      sparse_postprocess_kind kind,
                                      cudaStream_t stream,
                                      value_t a = value_t{0},
                                      value_t b = value_t{0})
{
  if (n == 0) { return; }
  constexpr uint64_t tpb = 256;
  uint64_t blocks        = (n + tpb - 1) / tpb;
  sparse_postprocess_kernel<value_t><<<blocks, tpb, 0, stream>>>(out, n, kind, a, b);
  RAFT_CUDA_TRY(cudaGetLastError());
}

template <typename value_idx, typename value_t>
RAFT_KERNEL zero_diagonal_kernel(value_t* out, value_idx a_nrows, value_idx b_nrows)
{
  value_idx i = static_cast<value_idx>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < a_nrows) { out[static_cast<size_t>(i) * b_nrows + i] = value_t{0}; }
}

__device__ __inline__ unsigned int get_lowest_peer(unsigned int peer_group)
{
  return __ffs(peer_group) - 1;
}

template <typename strategy_t,
          typename indptr_it,
          typename value_idx,
          typename value_t,
          int tpb,
          typename product_f,
          typename accum_f,
          typename write_f>
RAFT_KERNEL balanced_coo_generalized_spmv_kernel(strategy_t strategy,
                                                 indptr_it indptrA,
                                                 value_idx* indicesA,
                                                 value_t* dataA,
                                                 value_idx nnz_a,
                                                 value_idx* rowsB,
                                                 value_idx* indicesB,
                                                 value_t* dataB,
                                                 value_idx m,
                                                 value_idx n,
                                                 int dim,
                                                 value_idx nnz_b,
                                                 value_t* out,
                                                 int n_blocks_per_row,
                                                 int chunk_size,
                                                 value_idx b_ncols,
                                                 bool rev,
                                                 product_f product_func,
                                                 accum_f accum_func,
                                                 write_f write_func)
{
  typedef cub::WarpReduce<value_t> warp_reduce;

  value_idx cur_row_a        = indptrA.get_row_idx(n_blocks_per_row);
  value_idx cur_chunk_offset = blockIdx.x % n_blocks_per_row;

  // chunk starting offset
  value_idx ind_offset = cur_chunk_offset * chunk_size * tpb;
  // how many total cols will be processed by this block (should be <= chunk_size * n_threads)
  value_idx active_chunk_size = min(chunk_size * tpb, nnz_b - ind_offset);

  int tid     = threadIdx.x;
  int warp_id = tid / raft::warp_size();

  // compute id relative to current warp
  unsigned int lane_id = tid & (raft::warp_size() - 1);
  value_idx ind        = ind_offset + threadIdx.x;

  extern __shared__ char smem[];

  void* A = smem;
  typename warp_reduce::TempStorage* temp_storage =
    (typename warp_reduce::TempStorage*)((char*)A + dim);

  auto map_ref = strategy.init_map(A, dim);

  __syncthreads();

  value_idx start_offset_a, stop_offset_a;
  bool first_a_chunk, last_a_chunk;
  indptrA.get_row_offsets(
    cur_row_a, start_offset_a, stop_offset_a, n_blocks_per_row, first_a_chunk, last_a_chunk);

  // Convert current row vector in A to dense
  for (int i = tid; i <= (stop_offset_a - start_offset_a); i += blockDim.x) {
    strategy.insert(map_ref, indicesA[start_offset_a + i], dataA[start_offset_a + i]);
  }

  __syncthreads();

  if (cur_row_a > m || cur_chunk_offset > n_blocks_per_row) return;
  if (ind >= nnz_b) return;

  value_idx start_index_a = 0, stop_index_a = b_ncols - 1;
  indptrA.get_indices_boundary(indicesA,
                               cur_row_a,
                               start_offset_a,
                               stop_offset_a,
                               start_index_a,
                               stop_index_a,
                               first_a_chunk,
                               last_a_chunk);

  value_idx cur_row_b = -1;
  value_t c           = 0.0;

  auto warp_red = warp_reduce(*(temp_storage + warp_id));

  if (tid < active_chunk_size) {
    cur_row_b = rowsB[ind];

    auto index_b   = indicesB[ind];
    auto in_bounds = indptrA.check_indices_bounds(start_index_a, stop_index_a, index_b);

    if (in_bounds) {
      value_t a_col = strategy.find(map_ref, index_b);
      if (!rev || a_col == 0.0) { c = product_func(a_col, dataB[ind]); }
    }
  }

  // loop through chunks in parallel, reducing when a new row is
  // encountered by each thread
  for (int i = tid; i < active_chunk_size; i += blockDim.x) {
    value_idx ind_next   = ind + blockDim.x;
    value_idx next_row_b = -1;

    if (i + blockDim.x < active_chunk_size) next_row_b = rowsB[ind_next];

    bool diff_rows = next_row_b != cur_row_b;

    if (__any_sync(0xffffffff, diff_rows)) {
      // grab the threads currently participating in loops.
      // because any other threads should have returned already.
      unsigned int peer_group = __match_any_sync(0xffffffff, cur_row_b);
      bool is_leader          = get_lowest_peer(peer_group) == lane_id;
      value_t v               = warp_red.HeadSegmentedReduce(c, is_leader, accum_func);

      // thread with lowest lane id among peers writes out
      if (is_leader && v != 0.0) {
        // this conditional should be uniform, since rev is constant
        size_t idx = !rev ? (size_t)cur_row_a * n + cur_row_b : (size_t)cur_row_b * m + cur_row_a;
        write_func(out + idx, v);
      }

      c = 0.0;
    }

    if (next_row_b != -1) {
      ind = ind_next;

      auto index_b   = indicesB[ind];
      auto in_bounds = indptrA.check_indices_bounds(start_index_a, stop_index_a, index_b);
      if (in_bounds) {
        value_t a_col = strategy.find(map_ref, index_b);

        if (!rev || a_col == 0.0) { c = accum_func(c, product_func(a_col, dataB[ind])); }
      }

      cur_row_b = next_row_b;
    }
  }
}

}  // namespace sparse
}  // namespace detail
}  // namespace distance
}  // namespace cuvs
