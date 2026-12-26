/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "select_k_detail.hpp"

#include <cuvs/selection/select_k.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/nvtx.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/custom_resource.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/linalg/map.cuh>
#include <raft/matrix/detail/select_k-inl.cuh>
#include <raft/matrix/detail/select_radix.cuh>
#include <raft/matrix/detail/select_warpsort.cuh>
#include <raft/util/bitonic_sort.cuh>
#include <raft/util/cache.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>
#include <raft/util/kernel_launch.hpp>
#include <raft/util/pow2_utils.cuh>

#include <cub/device/device_segmented_radix_sort.cuh>
#include <cub/util_type.cuh>
#include <cuda/std/variant>
#include <cuda_fp16.h>
#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <type_traits>

namespace cuvs::selection::detail {

namespace {

namespace ws = raft::matrix::detail::select::warpsort;

// Single-flush-site warp_sort_distributed_ext so merge_buf_() is inlined once per kernel rather
// than duplicated across add() and done().
template <int Capacity, bool Ascending, typename T, typename IdxT, bool TieBreak = false>
class fused_warp_sort_distributed_ext
  : public ws::warp_sort<Capacity, Ascending, T, IdxT, TieBreak> {
  using base_t = ws::warp_sort<Capacity, Ascending, T, IdxT, TieBreak>;

 public:
  using base_t::k;
  using base_t::kDummy;
  using base_t::kDummyIdx;
  using base_t::kWarpWidth;

  constexpr static auto mem_required(uint32_t block_size) -> size_t
  {
    return (sizeof(T) + sizeof(IdxT)) * block_size;
  }

  _RAFT_DEVICE fused_warp_sort_distributed_ext(int k, T* val_buf, IdxT* idx_buf, T limit = kDummy)
    : base_t(k), val_buf_(val_buf), idx_buf_(idx_buf), buf_len_(0), k_th_(limit)
  {
    val_buf_[raft::laneId()] = kDummy;
    if constexpr (TieBreak) {
      k_th_idx_                = kDummyIdx;
      idx_buf_[raft::laneId()] = kDummyIdx;
    }
  }

  _RAFT_DEVICE static auto init_blockwide(int k, uint8_t* shmem, T limit = kDummy)
  {
    T* val_buf    = nullptr;
    IdxT* idx_buf = nullptr;
    if constexpr (alignof(T) >= alignof(IdxT)) {
      val_buf = reinterpret_cast<T*>(shmem);
      idx_buf = reinterpret_cast<IdxT*>(val_buf + blockDim.x);
    } else {
      idx_buf = reinterpret_cast<IdxT*>(shmem);
      val_buf = reinterpret_cast<T*>(idx_buf + blockDim.x);
    }
    auto warp_offset = raft::Pow2<raft::WarpSize>::roundDown(threadIdx.x);
    val_buf += warp_offset;
    idx_buf += warp_offset;
    return fused_warp_sort_distributed_ext<Capacity, Ascending, T, IdxT, TieBreak>{
      k, val_buf, idx_buf, limit};
  }

  _RAFT_DEVICE _RAFT_FORCEINLINE void add_or_flush(T val, IdxT idx, bool is_last)
  {
    bool do_add;
    if constexpr (TieBreak) {
      if (val != k_th_) {
        do_add = Ascending ? (val < k_th_) : (val > k_th_);
      } else {
        do_add = Ascending ? (idx < k_th_idx_) : (idx > k_th_idx_);
      }
    } else {
      do_add = Ascending ? (val < k_th_) : (val > k_th_);
    }

    uint32_t mask = raft::ballot(do_add);
    if (mask == 0 && !is_last) { return; }

    int dst_ix = 0;
    if (mask != 0) {
      dst_ix = buf_len_ + __popc(mask & ((1u << raft::laneId()) - 1u));
      if (do_add && dst_ix < raft::WarpSize) {
        val_buf_[dst_ix] = val;
        idx_buf_[dst_ix] = idx;
        do_add           = false;
      }
      buf_len_ += __popc(mask);
    }

    while (buf_len_ >= raft::WarpSize || (is_last && buf_len_ != 0)) {
      merge_buf_();
      if (buf_len_ >= raft::WarpSize) {
        buf_len_ -= raft::WarpSize;
        if (do_add) {
          dst_ix -= raft::WarpSize;
          val_buf_[dst_ix] = val;
          idx_buf_[dst_ix] = idx;
          do_add           = false;
        }
      } else {
        buf_len_ = 0;
      }
    }
  }

  _RAFT_DEVICE void done() { __syncthreads(); }

 private:
  _RAFT_DEVICE _RAFT_FORCEINLINE void set_k_th_()
  {
    k_th_ = raft::shfl(val_arr_[kMaxArrLen - 1], k - 1, kWarpWidth);
    if constexpr (TieBreak) { k_th_idx_ = raft::shfl(idx_arr_[kMaxArrLen - 1], k - 1, kWarpWidth); }
  }

  _RAFT_DEVICE _RAFT_FORCEINLINE void merge_buf_()
  {
    __syncwarp();
    T buf_val                = val_buf_[raft::laneId()];
    IdxT buf_idx             = idx_buf_[raft::laneId()];
    val_buf_[raft::laneId()] = kDummy;
    if constexpr (TieBreak) { idx_buf_[raft::laneId()] = kDummyIdx; }
    raft::util::bitonic<1, TieBreak>(!Ascending, kWarpWidth).sort(buf_val, buf_idx);
    this->template merge_in<1>(&buf_val, &buf_idx);
    set_k_th_();
  }

  using base_t::idx_arr_;
  using base_t::kMaxArrLen;
  using base_t::val_arr_;

  T* val_buf_;
  IdxT* idx_buf_;
  uint32_t buf_len_;
  T k_th_;
  [[no_unique_address]] std::conditional_t<TieBreak, IdxT, cuda::std::monostate> k_th_idx_;
};

template <int Capacity, bool Ascending, typename T, typename IdxT>
class fused_warp_sort_distributed_ext_stable
  : public fused_warp_sort_distributed_ext<Capacity, Ascending, T, IdxT, true> {
  using base_t = fused_warp_sort_distributed_ext<Capacity, Ascending, T, IdxT, true>;

 public:
  using base_t::base_t;

  _RAFT_DEVICE static auto init_blockwide(int k, uint8_t* shmem, T limit = base_t::kDummy)
  {
    return fused_warp_sort_distributed_ext_stable{base_t::init_blockwide(k, shmem, limit)};
  }

 private:
  _RAFT_DEVICE explicit fused_warp_sort_distributed_ext_stable(const base_t& q) : base_t(q) {}
};

// Single-flush-site warp_sort_immediate so bitonic<kMaxArrLen>::sort + merge_in is inlined once.
template <int Capacity, bool Ascending, typename T, typename IdxT>
class fused_warp_sort_immediate : public ws::warp_sort<Capacity, Ascending, T, IdxT> {
  using base_t = ws::warp_sort<Capacity, Ascending, T, IdxT>;

 public:
  using base_t::k;
  using base_t::kDummy;
  using base_t::kWarpWidth;
  using base_t::mem_required;

  explicit _RAFT_DEVICE fused_warp_sort_immediate(int k) : base_t(k), buf_len_(0)
  {
#pragma unroll
    for (int i = 0; i < kMaxArrLen; i++) {
      val_buf_[i] = kDummy;
      idx_buf_[i] = IdxT{};
    }
  }

  _RAFT_DEVICE _RAFT_FORCEINLINE static auto init_blockwide(int k, uint8_t* = nullptr)
  {
    return fused_warp_sort_immediate<Capacity, Ascending, T, IdxT>{k};
  }

  _RAFT_DEVICE _RAFT_FORCEINLINE void add_or_flush(T val, IdxT idx, bool is_last)
  {
#pragma unroll
    for (int i = 0; i < kMaxArrLen; ++i) {
      if (i == buf_len_) {
        val_buf_[i] = val;
        idx_buf_[i] = idx;
      }
    }
    ++buf_len_;
    if (buf_len_ == kMaxArrLen || is_last) {
      raft::util::bitonic<kMaxArrLen>(!Ascending, kWarpWidth).sort(val_buf_, idx_buf_);
      this->template merge_in<kMaxArrLen>(val_buf_, idx_buf_);
      if (!is_last) {
#pragma unroll
        for (int i = 0; i < kMaxArrLen; i++) {
          val_buf_[i] = kDummy;
        }
        buf_len_ = 0;
      }
    }
  }

  _RAFT_DEVICE void done() {}

 private:
  using base_t::idx_arr_;
  using base_t::kMaxArrLen;
  using base_t::val_arr_;

  T val_buf_[kMaxArrLen];
  IdxT idx_buf_[kMaxArrLen];
  int buf_len_;
};

// Unified Ascending=true warpsort kernel for both select_min=true and select_min=false, and for
// both dense (in_indptr == nullptr) and CSR (in_indptr != nullptr) row layouts when AllowCsr=true.
// Bit-inverting cub::Traits<T>::TwiddleIn reverses IEEE-754 order exactly (including signed zero,
// inf, and NaN) while keeping kDummy = ~0 strictly worse than every valid key; for TieBreak,
// bit-inverting the payload reverses tie-break order with kDummyIdx = upper_bound<IdxT>() = ~lower.
template <template <int, bool, typename, typename> class FusedWarpSortClass,
          int Capacity,
          typename T,
          typename IdxT,
          bool AllowCsr>
__launch_bounds__(256) RAFT_KERNEL warpsort_block_kernel(const T* in,
                                                         const IdxT* in_idx,
                                                         const IdxT* in_indptr,
                                                         size_t offset,
                                                         IdxT len,
                                                         int k,
                                                         T* out,
                                                         IdxT* out_idx,
                                                         bool select_min)
{
  {
    const int block_id = blockIdx.x + gridDim.x * blockIdx.y;
    out += block_id * k;
    out_idx += block_id * k;
  }
  {
    const size_t batch_id = blockIdx.y;
    size_t l_offset;
    IdxT l_len;
    if constexpr (AllowCsr) {
      if (in_indptr != nullptr) {
        l_offset = static_cast<size_t>(in_indptr[batch_id]);
        l_len    = in_indptr[batch_id + 1] - in_indptr[batch_id];
      } else {
        l_offset = (offset + batch_id) * static_cast<size_t>(len);
        l_len    = len;
      }
    } else {
      l_offset = (offset + batch_id) * static_cast<size_t>(len);
      l_len    = len;
    }
    in += l_offset;
    if (in_idx != nullptr) { in_idx += l_offset; }
    len = l_len;
  }
  k = std::min<int>(k, static_cast<int>(len));

  extern __shared__ __align__(256) uint8_t smem_buf_bytes[];
  using bits_t       = typename cub::Traits<T>::UnsignedBits;
  using idx_bits_t   = std::make_unsigned_t<IdxT>;
  using warp_sort_t  = FusedWarpSortClass<Capacity, true, bits_t, IdxT>;
  uint8_t* warp_smem = warp_sort_t::mem_required(blockDim.x) > 0 ? smem_buf_bytes : nullptr;
  warp_sort_t queue  = warp_sort_t::init_blockwide(k, warp_smem);

  const IdxT stride = static_cast<IdxT>(gridDim.x) * blockDim.x;
  const IdxT warp_base =
    static_cast<IdxT>(blockIdx.x) * blockDim.x + raft::Pow2<raft::WarpSize>::roundDown(threadIdx.x);
  for (IdxT base = warp_base; base < len; base += stride) {
    const IdxT i       = base + raft::laneId();
    const bool is_last = (len - base <= stride);
    bits_t key         = warp_sort_t::kDummy;
    IdxT idx;
    if (i < len) {
      key = cub::Traits<T>::TwiddleIn(__ldcs(reinterpret_cast<const bits_t*>(in) + i));
      if (!select_min) { key = static_cast<bits_t>(~key); }
      idx = (in_idx != nullptr) ? __ldcs(in_idx + i) : i;
      if constexpr (warp_sort_t::kTieBreak) {
        if (!select_min) { idx = static_cast<IdxT>(~static_cast<idx_bits_t>(idx)); }
      }
    } else {
      idx = warp_sort_t::kTieBreak ? warp_sort_t::kDummyIdx : i;
    }
    queue.add_or_flush(key, idx, is_last);
  }

  queue.done();

  using subwarp_align = raft::Pow2<warp_sort_t::kWarpWidth>;
  int nwarps          = subwarp_align::div(blockDim.x);
  auto val_smem       = reinterpret_cast<bits_t*>(smem_buf_bytes);
  auto idx_smem       = reinterpret_cast<IdxT*>(
    smem_buf_bytes + raft::Pow2<256>::roundUp(raft::ceildiv(nwarps, 2) * sizeof(bits_t) * queue.k));
  const int warp_id = subwarp_align::div(threadIdx.x);
  for (int shift_mask = ~0, split = (nwarps + 1) >> 1; nwarps > 1;
       nwarps = split, split = (nwarps + 1) >> 1) {
    if (warp_id < nwarps && warp_id >= split) {
      int dst_warp_shift = (warp_id - (split & shift_mask)) * queue.k;
      queue.store(val_smem + dst_warp_shift, idx_smem + dst_warp_shift);
    }
    __syncthreads();
    shift_mask = ~shift_mask;
    {
      int src_warp_shift = (warp_id + (split & shift_mask)) * queue.k;
      queue.load_sorted(
        val_smem + src_warp_shift, idx_smem + src_warp_shift, warp_id < nwarps - split);
    }
  }

  if (threadIdx.x < subwarp_align::Value) {
    if constexpr (warp_sort_t::kTieBreak) {
      queue.store(
        reinterpret_cast<bits_t*>(out),
        out_idx,
        [select_min] __device__(bits_t key) {
          return cub::Traits<T>::TwiddleOut(select_min ? key : static_cast<bits_t>(~key));
        },
        [select_min] __device__(IdxT idx) {
          return select_min ? idx : static_cast<IdxT>(~static_cast<idx_bits_t>(idx));
        });
    } else {
      queue.store(reinterpret_cast<bits_t*>(out), out_idx, [select_min] __device__(bits_t key) {
        return cub::Traits<T>::TwiddleOut(select_min ? key : static_cast<bits_t>(~key));
      });
    }
  }
}

template <template <int, bool, typename, typename> class FusedWarpSortClass,
          typename T,
          typename IdxT,
          bool AllowCsr,
          int Capacity = ws::kMaxCapacity>
struct unified_launch_setup {
  static auto calc_optimal_params(int k, int block_size_limit) -> ws::launch_params
  {
    const int capacity = raft::bound_by_power_of_two(k);
    if constexpr (Capacity > 1) {
      if (capacity < Capacity) {
        return unified_launch_setup<FusedWarpSortClass, T, IdxT, AllowCsr, Capacity / 2>::
          calc_optimal_params(capacity, block_size_limit);
      }
    }
    ASSERT(capacity <= Capacity, "Requested k is too big (%d)", k);
    auto calc_smem = [k](int block_size) {
      int num_of_warp = block_size / std::min<int>(raft::WarpSize, Capacity);
      return ws::calc_smem_size_for_block_wide<T, IdxT>(num_of_warp, k);
    };
    ws::launch_params ps;
    RAFT_CUDA_TRY(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
      &ps.min_grid_size,
      &ps.block_size,
      warpsort_block_kernel<FusedWarpSortClass, Capacity, T, IdxT, AllowCsr>,
      calc_smem,
      block_size_limit));
    return ps;
  }

  static void kernel(int k,
                     bool select_min,
                     size_t batch_size,
                     size_t len,
                     int num_blocks,
                     int block_dim,
                     size_t smem_size,
                     const T* in_key,
                     const IdxT* in_idx,
                     const IdxT* in_indptr,
                     T* out_key,
                     IdxT* out_idx,
                     cuda::stream_ref stream)
  {
    const int capacity = raft::bound_by_power_of_two(k);
    if constexpr (Capacity > 1) {
      if (capacity < Capacity) {
        return unified_launch_setup<FusedWarpSortClass, T, IdxT, AllowCsr, Capacity / 2>::kernel(
          k,
          select_min,
          batch_size,
          len,
          num_blocks,
          block_dim,
          smem_size,
          in_key,
          in_idx,
          in_indptr,
          out_key,
          out_idx,
          stream);
      }
    }
    ASSERT(capacity <= Capacity, "Requested k is too big (%d)", k);

    constexpr size_t kMaxGridDimY = 32768;
    size_t g_offset               = 0;
    for (size_t offset = 0; offset < batch_size; offset += kMaxGridDimY) {
      size_t batch_chunk = std::min<size_t>(kMaxGridDimY, batch_size - offset);
      dim3 gs(num_blocks, batch_chunk, 1);
      raft::launch_kernel({stream, smem_size},
                          gs,
                          block_dim,
                          warpsort_block_kernel<FusedWarpSortClass, Capacity, T, IdxT, AllowCsr>,
                          in_key,
                          in_idx,
                          in_indptr,
                          g_offset,
                          IdxT(len),
                          k,
                          out_key,
                          out_idx,
                          select_min);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      out_key += batch_chunk * num_blocks * k;
      out_idx += batch_chunk * num_blocks * k;
      if constexpr (AllowCsr) {
        if (in_indptr != nullptr) { in_indptr += batch_chunk; }
      }
      g_offset += batch_chunk;
    }
  }
};

template <template <int, bool, typename, typename> class FusedWarpSortClass,
          typename T,
          typename IdxT>
struct unified_warpsort_params_cache {
  static constexpr size_t kDefaultSize = 100;
  raft::cache::lru<uint64_t, std::hash<uint64_t>, std::equal_to<>, ws::launch_params> value{
    kDefaultSize};
};

template <template <int, bool, typename, typename> class FusedWarpSortClass,
          typename T,
          typename IdxT,
          bool AllowCsr>
auto calc_unified_optimal_params(raft::resources const& res, int k, int block_size_limit = 0)
  -> ws::launch_params
{
  uint64_t key = (static_cast<uint64_t>(k) << 32) | static_cast<uint64_t>(block_size_limit);
  auto& cache =
    raft::resource::get_custom_resource<unified_warpsort_params_cache<FusedWarpSortClass, T, IdxT>>(
      res)
      ->value;
  ws::launch_params val;
  if (!cache.get(key, &val)) {
    val = unified_launch_setup<FusedWarpSortClass, T, IdxT, AllowCsr>::calc_optimal_params(
      k, block_size_limit);
    cache.set(key, val);
  }
  return val;
}

template <template <int, bool, typename, typename> class FusedWarpSortClass,
          template <int, bool, typename, typename> class BaseWarpSortClass,
          typename T,
          typename IdxT,
          bool AllowCsr>
void calc_unified_launch_parameter(raft::resources const& res,
                                   size_t batch_size,
                                   size_t len,
                                   int k,
                                   int* p_num_of_block,
                                   int* p_num_of_warp)
{
  const int capacity               = raft::bound_by_power_of_two(k);
  const int capacity_per_full_warp = std::max(capacity, raft::WarpSize);
  auto lps          = calc_unified_optimal_params<FusedWarpSortClass, T, IdxT, AllowCsr>(res, k);
  int block_size    = lps.block_size;
  int min_grid_size = lps.min_grid_size;
  block_size        = raft::Pow2<raft::WarpSize>::roundDown(block_size);

  int num_of_warp;
  int num_of_block;
  if (batch_size < size_t(min_grid_size)) {
    num_of_warp       = block_size / raft::WarpSize;
    num_of_block      = min_grid_size / int(batch_size);
    int len_per_block = int(raft::ceildiv<size_t>(len, num_of_block));
    int len_per_warp  = raft::ceildiv(len_per_block, num_of_warp);

    len_per_warp  = raft::Pow2<raft::WarpSize>::roundUp(len_per_warp);
    len_per_block = len_per_warp * num_of_warp;
    num_of_block  = int(raft::ceildiv<size_t>(len, len_per_block));

    constexpr int kLenFactor = ws::LaunchThreshold<BaseWarpSortClass>::len_factor_for_multi_block;
    if (len_per_warp < capacity_per_full_warp * kLenFactor) {
      len_per_warp  = capacity_per_full_warp * kLenFactor;
      len_per_block = num_of_warp * len_per_warp;
      if (size_t(len_per_block) > len) { len_per_block = len; }
      num_of_block = int(raft::ceildiv<size_t>(len, len_per_block));
      num_of_warp  = raft::ceildiv(len_per_block, len_per_warp);
    }
  } else {
    num_of_block = 1;

    auto adjust_block_size = [len, capacity_per_full_warp](int bs) {
      int warps_per_block = bs / raft::WarpSize;
      int len_per_warp    = int(raft::ceildiv<size_t>(len, warps_per_block));
      len_per_warp        = raft::Pow2<raft::WarpSize>::roundUp(len_per_warp);
      warps_per_block     = int(raft::ceildiv<size_t>(len, len_per_warp));

      constexpr int kLenFactor =
        ws::LaunchThreshold<BaseWarpSortClass>::len_factor_for_single_block;
      if (len_per_warp < capacity_per_full_warp * kLenFactor) {
        len_per_warp    = capacity_per_full_warp * kLenFactor;
        warps_per_block = int(raft::ceildiv<size_t>(len, len_per_warp));
      }

      return warps_per_block * raft::WarpSize;
    };

    block_size = adjust_block_size(block_size);
    do {
      num_of_warp = block_size / raft::WarpSize;
      auto another =
        calc_unified_optimal_params<FusedWarpSortClass, T, IdxT, AllowCsr>(res, k, block_size);
      another.block_size = adjust_block_size(another.block_size);
      if (batch_size >= size_t(another.min_grid_size) && another.block_size < block_size &&
          another.min_grid_size * another.block_size > min_grid_size * block_size) {
        block_size    = another.block_size;
        min_grid_size = another.min_grid_size;
      } else {
        break;
      }
    } while (block_size > raft::WarpSize);
    num_of_warp = std::max(1, num_of_warp);
  }

  *p_num_of_block = num_of_block;
  *p_num_of_warp  = num_of_warp * capacity_per_full_warp / capacity;
}

template <template <int, bool, typename, typename> class FusedWarpSortClass,
          template <int, bool, typename, typename> class BaseWarpSortClass,
          typename T,
          typename IdxT,
          bool AllowCsr>
void select_k_warpsort_impl(raft::resources const& handle,
                            const T* in,
                            const IdxT* in_idx,
                            const IdxT* in_indptr,
                            size_t batch_size,
                            size_t len,
                            int k,
                            T* out,
                            IdxT* out_idx,
                            bool select_min)
{
  if (k == 0 || batch_size == 0) { return; }
  ASSERT(k <= ws::kMaxCapacity, "Current max k is %d (requested %d)", ws::kMaxCapacity, k);
  ASSERT(len <= size_t(std::numeric_limits<IdxT>::max()),
         "The `len` (%zu) does not fit the indexing type",
         len);

  int num_of_block = 0;
  int num_of_warp  = 0;
  calc_unified_launch_parameter<FusedWarpSortClass, BaseWarpSortClass, T, IdxT, AllowCsr>(
    handle, batch_size, len, k, &num_of_block, &num_of_warp);

  auto stream = raft::resource::get_cuda_stream(handle);
  auto mr     = raft::resource::get_workspace_resource_ref(handle);
  rmm::device_uvector<T> tmp_val(
    num_of_block == 1 ? 0 : size_t(num_of_block) * k * batch_size, stream, mr);
  rmm::device_uvector<IdxT> tmp_idx(
    num_of_block == 1 ? 0 : size_t(num_of_block) * k * batch_size, stream, mr);

  if (raft::resource::get_dry_run_flag(handle)) { return; }

  int capacity     = raft::bound_by_power_of_two(k);
  int warp_width   = std::min(capacity, raft::WarpSize);
  T* result_val    = (num_of_block == 1) ? out : tmp_val.data();
  IdxT* result_idx = (num_of_block == 1) ? out_idx : tmp_idx.data();
  int block_dim    = num_of_warp * warp_width;
  int smem_size    = ws::calc_smem_size_for_block_wide<T, IdxT>(num_of_warp, k);
  smem_size =
    std::max<int>(smem_size, FusedWarpSortClass<1, true, T, IdxT>::mem_required(block_dim));

  unified_launch_setup<FusedWarpSortClass, T, IdxT, AllowCsr>::kernel(k,
                                                                      select_min,
                                                                      batch_size,
                                                                      len,
                                                                      num_of_block,
                                                                      block_dim,
                                                                      smem_size,
                                                                      in,
                                                                      in_idx,
                                                                      in_indptr,
                                                                      result_val,
                                                                      result_idx,
                                                                      stream);

  if (num_of_block > 1) {
    unified_launch_setup<FusedWarpSortClass, T, IdxT, AllowCsr>::kernel(
      k,
      select_min,
      batch_size,
      static_cast<size_t>(k) * num_of_block,
      1,
      block_dim,
      smem_size,
      tmp_val.data(),
      tmp_idx.data(),
      nullptr,
      out,
      out_idx,
      stream);
  }
}

}  // namespace

template <typename BitsT>
RAFT_KERNEL flip_sign_bit_kernel(const BitsT* in, BitsT* out, size_t n)
{
  constexpr BitsT kSignBit = static_cast<BitsT>(BitsT{1} << (sizeof(BitsT) * 8 - 1));
  size_t stride            = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    out[i] = static_cast<BitsT>(in[i] ^ kSignBit);
  }
}

template <typename BitsT>
void launch_flip_sign_bit(cudaStream_t stream, const BitsT* in, BitsT* out, size_t n)
{
  if (n == 0) { return; }
  constexpr int kBlockSize = 256;
  auto grid = static_cast<uint32_t>(std::min<size_t>(raft::ceildiv<size_t>(n, kBlockSize), 65535u));
  flip_sign_bit_kernel<BitsT><<<grid, kBlockSize, 0, stream>>>(in, out, n);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename T, typename IdxT>
void xor_sign_bit_u32(raft::resources const& handle, const uint32_t* in, uint32_t* out, size_t n)
{
  if constexpr (std::is_same_v<T, float> && std::is_same_v<IdxT, uint32_t>) {
    launch_flip_sign_bit<uint32_t>(raft::resource::get_cuda_stream(handle).get(), in, out, n);
  }
}

// Unified ascending-only segmented radix sort: for descending IEEE-754 float/half keys, flipping
// the sign bit is an exact order-reversing involution (TwiddleIn(bits ^ sign) == ~TwiddleIn(bits)),
// avoiding instantiation of CUB's duplicate SortPairsDescending kernels.
template <typename T, typename IdxT>
void segmented_sort_by_key(raft::resources const& handle,
                           raft::device_vector_view<const IdxT, IdxT> offsets,
                           raft::device_vector_view<T, IdxT> keys,
                           raft::device_vector_view<IdxT, IdxT> values,
                           bool asc)
{
  RAFT_EXPECTS(keys.size() == values.size(),
               "Keys and values must contain the same number of elements.");
  const auto n_elements = static_cast<size_t>(keys.size());
  const auto n_segments = static_cast<size_t>(offsets.size() - 1);
  if (n_elements == 0 || n_segments == 0) { return; }

  auto stream   = raft::resource::get_cuda_stream(handle).get();
  auto mr       = raft::resource::get_workspace_resource_ref(handle);
  auto out_inds = raft::make_device_mdarray<IdxT, IdxT>(
    handle, mr, raft::make_extents<IdxT>(static_cast<IdxT>(n_elements)));
  auto out_dists = raft::make_device_mdarray<T, IdxT>(
    handle, mr, raft::make_extents<IdxT>(static_cast<IdxT>(n_elements)));

  size_t temp_storage_bytes = 0;
  RAFT_CUDA_TRY(cub::DeviceSegmentedRadixSort::SortPairs(nullptr,
                                                         temp_storage_bytes,
                                                         keys.data_handle(),
                                                         out_dists.data_handle(),
                                                         values.data_handle(),
                                                         out_inds.data_handle(),
                                                         n_elements,
                                                         n_segments,
                                                         offsets.data_handle(),
                                                         offsets.data_handle() + 1,
                                                         0,
                                                         sizeof(T) * 8,
                                                         stream));

  auto d_temp_storage = raft::make_device_mdarray<char, size_t>(
    handle, mr, raft::make_extents<size_t>(temp_storage_bytes));

  if (raft::resource::get_dry_run_flag(handle)) { return; }

  if (asc) {
    RAFT_CUDA_TRY(cub::DeviceSegmentedRadixSort::SortPairs(d_temp_storage.data_handle(),
                                                           temp_storage_bytes,
                                                           keys.data_handle(),
                                                           out_dists.data_handle(),
                                                           values.data_handle(),
                                                           out_inds.data_handle(),
                                                           n_elements,
                                                           n_segments,
                                                           offsets.data_handle(),
                                                           offsets.data_handle() + 1,
                                                           0,
                                                           sizeof(T) * 8,
                                                           stream));
    raft::copy(keys.data_handle(), out_dists.data_handle(), n_elements, stream);
  } else {
    using bits_t = typename cub::Traits<T>::UnsignedBits;
    launch_flip_sign_bit<bits_t>(stream,
                                 reinterpret_cast<const bits_t*>(keys.data_handle()),
                                 reinterpret_cast<bits_t*>(out_dists.data_handle()),
                                 n_elements);
    RAFT_CUDA_TRY(cub::DeviceSegmentedRadixSort::SortPairs(d_temp_storage.data_handle(),
                                                           temp_storage_bytes,
                                                           out_dists.data_handle(),
                                                           keys.data_handle(),
                                                           values.data_handle(),
                                                           out_inds.data_handle(),
                                                           n_elements,
                                                           n_segments,
                                                           offsets.data_handle(),
                                                           offsets.data_handle() + 1,
                                                           0,
                                                           sizeof(T) * 8,
                                                           stream));
    launch_flip_sign_bit<bits_t>(stream,
                                 reinterpret_cast<const bits_t*>(keys.data_handle()),
                                 reinterpret_cast<bits_t*>(keys.data_handle()),
                                 n_elements);
  }
  raft::copy(values.data_handle(), out_inds.data_handle(), n_elements, stream);
}

template <typename T, typename IdxT>
void select_k_warpsort_csr(raft::resources const& handle,
                           const T* in_val,
                           const IdxT* in_idx,
                           const IdxT* in_indptr,
                           size_t batch_size,
                           size_t len,
                           int k,
                           T* out_val,
                           IdxT* out_idx,
                           bool select_min,
                           raft::matrix::SelectAlgo algo)
{
  if constexpr (std::is_same_v<T, float> && std::is_same_v<IdxT, int64_t>) {
    switch (algo) {
      case SelectAlgo::kWarpDistributedShm:
        select_k_warpsort_impl<fused_warp_sort_distributed_ext,
                               ws::warp_sort_distributed_ext,
                               T,
                               IdxT,
                               true>(
          handle, in_val, in_idx, in_indptr, batch_size, len, k, out_val, out_idx, select_min);
        return;
      case SelectAlgo::kWarpImmediate:
        select_k_warpsort_impl<fused_warp_sort_immediate, ws::warp_sort_immediate, T, IdxT, true>(
          handle, in_val, in_idx, in_indptr, batch_size, len, k, out_val, out_idx, select_min);
        return;
      default: RAFT_FAIL("Unsupported CSR warpsort algorithm.");
    }
  } else {
    RAFT_FAIL("select_k_warpsort_csr is only instantiated for (float, int64_t).");
  }
}

template <typename T, typename IdxT>
void select_k(raft::resources const& handle,
              raft::device_matrix_view<const T, int64_t, raft::row_major> in_val,
              std::optional<raft::device_matrix_view<const IdxT, int64_t, raft::row_major>> in_idx,
              raft::device_matrix_view<T, int64_t, raft::row_major> out_val,
              raft::device_matrix_view<IdxT, int64_t, raft::row_major> out_idx,
              bool select_min,
              bool sorted,
              SelectAlgo algo,
              std::optional<raft::device_vector_view<const IdxT, int64_t>> len_i)
{
  RAFT_EXPECTS(out_val.extent(1) <= int64_t(std::numeric_limits<int>::max()),
               "output k must fit the int type.");
  auto batch_size = in_val.extent(0);
  auto len        = in_val.extent(1);
  auto k          = int(out_val.extent(1));
  RAFT_EXPECTS(batch_size == out_val.extent(0), "batch sizes must be equal");
  RAFT_EXPECTS(batch_size == out_idx.extent(0), "batch sizes must be equal");
  if (in_idx.has_value()) {
    RAFT_EXPECTS(batch_size == in_idx->extent(0), "batch sizes must be equal");
    RAFT_EXPECTS(len == in_idx->extent(1), "value and index input lengths must be equal");
  }
  RAFT_EXPECTS(int64_t(k) == out_idx.extent(1), "value and index output lengths must be equal");

  raft::common::nvtx::range<raft::common::nvtx::domain::raft> fun_scope(
    "matrix::select_k(batch_size = %zu, len = %zu, k = %d)",
    static_cast<size_t>(batch_size),
    static_cast<size_t>(len),
    k);

  if (algo == SelectAlgo::kAuto) {
    algo = raft::matrix::detail::choose_select_k_algorithm(batch_size, len, k);
  }

  namespace select_ns      = raft::matrix::detail::select;
  using row_layout         = select_ns::dense_layout<IdxT>;
  const IdxT* in_idx_ptr   = in_idx.has_value() ? in_idx->data_handle() : nullptr;
  const IdxT* len_i_ptr    = len_i.has_value() ? len_i->data_handle() : nullptr;
  constexpr bool kAllowCsr = std::is_same_v<T, float> && std::is_same_v<IdxT, int64_t>;

  // Legacy variants (kRadix8bits, kWarpFiltered, kWarpDistributed, kWarpAuto) are routed to their
  // faster equivalents so their unused kernels are not instantiated per TU.
  switch (algo) {
    case SelectAlgo::kRadix8bits:
    case SelectAlgo::kRadix11bits:
    case SelectAlgo::kRadix11bitsExtraPass: {
      bool fused_last_filter = (algo != SelectAlgo::kRadix11bitsExtraPass);
      select_ns::radix::select_k<T, IdxT, 11, 512, row_layout>(handle,
                                                               in_val.data_handle(),
                                                               in_idx_ptr,
                                                               batch_size,
                                                               len,
                                                               k,
                                                               out_val.data_handle(),
                                                               out_idx.data_handle(),
                                                               select_min,
                                                               fused_last_filter,
                                                               len_i_ptr);
      if (sorted) {
        auto offsets =
          raft::make_device_mdarray<IdxT, IdxT>(handle,
                                                raft::resource::get_workspace_resource_ref(handle),
                                                raft::make_extents<IdxT>(batch_size + 1));
        raft::linalg::map_offset(handle, offsets.view(), raft::mul_const_op<IdxT>(k));

        auto keys = raft::make_device_vector_view<T, IdxT>(out_val.data_handle(),
                                                           static_cast<IdxT>(batch_size * k));
        auto vals = raft::make_device_vector_view<IdxT, IdxT>(out_idx.data_handle(),
                                                              static_cast<IdxT>(batch_size * k));

        cuvs::selection::detail::segmented_sort_by_key<T, IdxT>(
          handle, raft::make_const_mdspan(offsets.view()), keys, vals, select_min);
      }
      return;
    }
    case SelectAlgo::kWarpAuto:
    case SelectAlgo::kWarpFiltered:
    case SelectAlgo::kWarpDistributed:
    case SelectAlgo::kWarpDistributedShm:
      return select_k_warpsort_impl<fused_warp_sort_distributed_ext,
                                    ws::warp_sort_distributed_ext,
                                    T,
                                    IdxT,
                                    kAllowCsr>(handle,
                                               in_val.data_handle(),
                                               in_idx_ptr,
                                               nullptr,
                                               batch_size,
                                               len,
                                               k,
                                               out_val.data_handle(),
                                               out_idx.data_handle(),
                                               select_min);
    case SelectAlgo::kWarpDistributedShmStable:
      if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
        return select_k_warpsort_impl<fused_warp_sort_distributed_ext_stable,
                                      ws::warp_sort_distributed_ext_stable,
                                      T,
                                      IdxT,
                                      false>(handle,
                                             in_val.data_handle(),
                                             in_idx_ptr,
                                             nullptr,
                                             batch_size,
                                             len,
                                             k,
                                             out_val.data_handle(),
                                             out_idx.data_handle(),
                                             select_min);
      } else {
        RAFT_FAIL("kWarpDistributedShmStable supports float and half keys only");
      }
    case SelectAlgo::kWarpImmediate:
      return select_k_warpsort_impl<fused_warp_sort_immediate,
                                    ws::warp_sort_immediate,
                                    T,
                                    IdxT,
                                    kAllowCsr>(handle,
                                               in_val.data_handle(),
                                               in_idx_ptr,
                                               nullptr,
                                               batch_size,
                                               len,
                                               k,
                                               out_val.data_handle(),
                                               out_idx.data_handle(),
                                               select_min);
    default: RAFT_FAIL("K-selection Algorithm not supported.");
  }
}
}  // namespace cuvs::selection::detail

#define instantiate_cuvs_selection_select_k(T, IdxT)                                               \
  template void cuvs::selection::detail::xor_sign_bit_u32<T, IdxT>(                                \
    raft::resources const&, const uint32_t*, uint32_t*, size_t);                                   \
  template void cuvs::selection::detail::segmented_sort_by_key<T, IdxT>(                           \
    raft::resources const&,                                                                        \
    raft::device_vector_view<const IdxT, IdxT>,                                                    \
    raft::device_vector_view<T, IdxT>,                                                             \
    raft::device_vector_view<IdxT, IdxT>,                                                          \
    bool);                                                                                         \
  template void cuvs::selection::detail::select_k_warpsort_csr<T, IdxT>(raft::resources const&,    \
                                                                        const T*,                  \
                                                                        const IdxT*,               \
                                                                        const IdxT*,               \
                                                                        size_t,                    \
                                                                        size_t,                    \
                                                                        int,                       \
                                                                        T*,                        \
                                                                        IdxT*,                     \
                                                                        bool,                      \
                                                                        raft::matrix::SelectAlgo); \
  void cuvs::selection::select_k(                                                                  \
    raft::resources const& handle,                                                                 \
    raft::device_matrix_view<const T, int64_t, raft::row_major> in_val,                            \
    std::optional<raft::device_matrix_view<const IdxT, int64_t, raft::row_major>> in_idx,          \
    raft::device_matrix_view<T, int64_t, raft::row_major> out_val,                                 \
    raft::device_matrix_view<IdxT, int64_t, raft::row_major> out_idx,                              \
    bool select_min,                                                                               \
    bool sorted,                                                                                   \
    SelectAlgo algo,                                                                               \
    std::optional<raft::device_vector_view<const IdxT, int64_t>> len_i)                            \
  {                                                                                                \
    detail::select_k<T, IdxT>(                                                                     \
      handle, in_val, in_idx, out_val, out_idx, select_min, sorted, algo, len_i);                  \
  }
