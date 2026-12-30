/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/kvp.hpp>         // raft::KeyValuePair
#include <raft/util/cuda_utils.cuh>  // raft::ceildiv

#include <cstddef>  // size_t
#include <cstdint>  // int64_t, uint8_t
#include <limits>   // std::numeric_limits

namespace cuvs {
namespace distance {

namespace detail {

template <typename LabelT, typename DataT>
struct KVPMinReduceImpl {
  typedef raft::KeyValuePair<LabelT, DataT> KVP;
  // Use index as tiebreaker for consistent behavior when distances are equal
  DI KVP operator()(LabelT rit, const KVP& a, const KVP& b)
  {
    return (b.value < a.value || (b.value == a.value && b.key < a.key)) ? b : a;
  }
  DI KVP operator()(const KVP& a, const KVP& b)
  {
    return (b.value < a.value || (b.value == a.value && b.key < a.key)) ? b : a;
  }

};  // KVPMinReduce

template <typename LabelT, typename DataT>
struct MinAndDistanceReduceOpImpl {
  typedef typename raft::KeyValuePair<LabelT, DataT> KVP;

  DI void operator()(LabelT rid, KVP* out, const KVP& other) const
  {
    // Use index as tiebreaker for consistent behavior when distances are equal
    if (other.value < out->value || (other.value == out->value && other.key < out->key)) {
      out->key   = other.key;
      out->value = other.value;
    }
  }
  DI void operator()(LabelT rid, volatile KVP* out, const KVP& other) const
  {
    // Use index as tiebreaker for consistent behavior when distances are equal
    if (other.value < out->value || (other.value == out->value && other.key < out->key)) {
      out->key   = other.key;
      out->value = other.value;
    }
  }

  DI void operator()(LabelT rid, DataT* out, const KVP& other) const
  {
    if (other.value < *out) { *out = other.value; }
  }

  DI void operator()(LabelT rid, volatile DataT* out, const KVP& other) const
  {
    if (other.value < *out) { *out = other.value; }
  }

  DI void operator()(LabelT rid, DataT* out, const DataT& other) const
  {
    if (other < *out) { *out = other; }
  }

  DI void operator()(LabelT rid, volatile DataT* out, const DataT& other) const
  {
    if (other < *out) { *out = other; }
  }

  DI void init(DataT* out, DataT maxVal) const { *out = maxVal; }
  DI void init(KVP* out, DataT maxVal) const
  {
    out->value = maxVal;
    out->key   = std::numeric_limits<LabelT>::max();
  }

  DI void init_key(DataT& out, LabelT idx) const { return; }
  DI void init_key(KVP& out, LabelT idx) const { out.key = idx; }

  DI DataT get_value(KVP& out) const { return out.value; }
  DI DataT get_value(DataT& out) const { return out; }
};

template <typename LabelT, typename DataT>
struct MinReduceOpImpl {
  typedef typename raft::KeyValuePair<LabelT, DataT> KVP;
  DI void operator()(LabelT rid, DataT* out, const KVP& other)
  {
    if (other.value < *out) { *out = other.value; }
  }

  DI void init(DataT* out, DataT maxVal) { *out = maxVal; }
};

template <typename DataT, typename OutT, typename IdxT, typename ReduceOpT>
RAFT_KERNEL initKernel(OutT* min, IdxT m, DataT maxVal, ReduceOpT redOp)
{
  auto tid = IdxT(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < m) { redOp.init(min + tid, maxVal); }
}

template <typename DataT, typename OutT, typename IdxT, typename ReduceOpT>
void initialize(OutT* min, IdxT m, DataT maxVal, ReduceOpT redOp, cudaStream_t stream)
{
  auto blks = raft::ceildiv(m, 256);
  initKernel<DataT, OutT, IdxT><<<blks, 256, 0, stream>>>(min, m, maxVal, redOp);
}

// cg::reduce functor for FusedDistanceNN used in its cutlass version
// to output the min distance value & key(loc id).
// This is used in fused_distance_nn/predicated_tile_iterator_reduced_vec.h
// store_with_byte_offset() passed to cg::reduce() & select_reduce.
template <typename AccType, typename Index, typename OutType>
struct kvp_cg_min_reduce_op {
  typedef typename raft::KeyValuePair<Index, AccType> KVP;

  __host__ __device__ kvp_cg_min_reduce_op() noexcept {};

  using AccTypeT = AccType;
  using IndexT   = Index;
  // functor signature.
  __host__ __device__ KVP operator()(KVP a, KVP b) const { return a.value < b.value ? a : b; }

  __host__ __device__ AccType operator()(AccType a, AccType b) const { return min(a, b); }

  __host__ __device__ bool isAmin(AccType a, AccType b) const { return a < b ? true : false; }
};

enum class FusedNNOutputMode : uint8_t { kScalar = 0, kKvpInt32 = 1, kKvpInt64 = 2 };

// Unifies scalar, KVP<int>, and KVP<int64_t> global-memory writes so one compiled CUTLASS
// mainloop kernel serves all three output layouts per (DataT, VecLen).
template <typename DataT>
struct UnifiedFusedNNReduceOp {
  using KVP32 = raft::KeyValuePair<int, DataT>;
  using KVP64 = raft::KeyValuePair<int64_t, DataT>;

  FusedNNOutputMode mode{FusedNNOutputMode::kKvpInt32};

  __host__ __device__ constexpr UnifiedFusedNNReduceOp(
    FusedNNOutputMode m = FusedNNOutputMode::kKvpInt32) noexcept
    : mode(m)
  {
  }

  __host__ __device__ constexpr int output_element_bytes() const noexcept
  {
    switch (mode) {
      case FusedNNOutputMode::kScalar: return static_cast<int>(sizeof(DataT));
      case FusedNNOutputMode::kKvpInt32: return static_cast<int>(sizeof(KVP32));
      case FusedNNOutputMode::kKvpInt64: return static_cast<int>(sizeof(KVP64));
    }
    return static_cast<int>(sizeof(KVP32));
  }

  DI void operator()(int rid, KVP32* out, const KVP32& other) const
  {
    MinAndDistanceReduceOpImpl<int, DataT>{}(rid, out, other);
  }

  DI void init(KVP32* out, DataT maxVal) const
  {
    MinAndDistanceReduceOpImpl<int, DataT>{}.init(out, maxVal);
  }

  DI void init_key(KVP32& out, int idx) const
  {
    MinAndDistanceReduceOpImpl<int, DataT>{}.init_key(out, idx);
  }

  DI DataT get_value(KVP32& out) const
  {
    return MinAndDistanceReduceOpImpl<int, DataT>{}.get_value(out);
  }

  DI void reduce_gmem(int row_id,
                      volatile uint8_t* tile_base,
                      int row_in_tile,
                      const KVP32& other) const
  {
    switch (mode) {
      case FusedNNOutputMode::kScalar: {
        auto* out = reinterpret_cast<volatile DataT*>(tile_base) + row_in_tile;
        MinAndDistanceReduceOpImpl<int, DataT>{}(row_id, out, other.value);
        break;
      }
      case FusedNNOutputMode::kKvpInt32: {
        auto* out = reinterpret_cast<volatile KVP32*>(tile_base) + row_in_tile;
        MinAndDistanceReduceOpImpl<int, DataT>{}(row_id, out, other);
        break;
      }
      case FusedNNOutputMode::kKvpInt64: {
        auto* out = reinterpret_cast<volatile KVP64*>(tile_base) + row_in_tile;
        KVP64 other64{static_cast<int64_t>(other.key), other.value};
        MinAndDistanceReduceOpImpl<int64_t, DataT>{}(static_cast<int64_t>(row_id), out, other64);
        break;
      }
    }
  }
};

}  // namespace detail
}  // namespace distance
}  // namespace cuvs
