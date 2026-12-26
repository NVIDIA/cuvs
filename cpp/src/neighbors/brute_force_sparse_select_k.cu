/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../selection/select_k_detail.hpp"
#include "./detail/brute_force_sparse_select_k.cuh"

#include <cuvs/selection/select_k.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/error.hpp>
#include <raft/core/nvtx.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/custom_resource.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/linalg/map.cuh>
#include <raft/matrix/detail/select_k-inl.cuh>
#include <raft/matrix/detail/select_k_layout.cuh>
#include <raft/matrix/select_k_types.hpp>
#include <raft/util/cache.hpp>
#include <raft/util/integer_utils.hpp>
#include <raft/util/kernel_launch.hpp>

#include <cub/util_type.cuh>
#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <limits>
#include <optional>

namespace cuvs::neighbors::detail {
namespace {

using raft::matrix::SelectAlgo;
namespace select_detail = raft::matrix::detail::select;
namespace ws            = raft::matrix::detail::select::warpsort;

// Single Ascending=true CSR warpsort kernel for both select_min=true and select_min=false:
// inverting the order-preserving cub::Traits<float>::TwiddleIn bits (~bits) reverses IEEE-754
// float ordering exactly while keeping kDummy = 0xFFFFFFFFu strictly worse than all finite/inf
// keys.
template <template <int, bool, typename, typename> class WarpSortClass, int Capacity>
RAFT_KERNEL csr_warpsort_block_kernel(const float* in,
                                      const int64_t* in_idx,
                                      const int64_t* in_indptr,
                                      size_t offset,
                                      int64_t len,
                                      int k,
                                      float* out,
                                      int64_t* out_idx,
                                      bool select_min)
{
  {
    const int block_id = blockIdx.x + gridDim.x * blockIdx.y;
    out += block_id * k;
    out_idx += block_id * k;
  }
  {
    const size_t batch_id = blockIdx.y;
    const auto [l_len, l_offset] =
      select_detail::csr_layout<int64_t>::compute(len, offset, batch_id, in_indptr);
    in += l_offset;
    if (in_idx != nullptr) { in_idx += l_offset; }
    len = l_len;
  }
  k = std::min<int>(k, static_cast<int>(len));

  extern __shared__ __align__(256) uint8_t smem_buf_bytes[];
  using bits_t       = typename cub::Traits<float>::UnsignedBits;
  using bq_t         = ws::block_sort<WarpSortClass, Capacity, true, bits_t, int64_t>;
  using warp_sort_t  = WarpSortClass<Capacity, true, bits_t, int64_t>;
  uint8_t* warp_smem = bq_t::queue_t::mem_required(blockDim.x) > 0 ? smem_buf_bytes : nullptr;
  bq_t queue(k, warp_smem);

  const int64_t stride         = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t per_thread_lim = len + raft::laneId();
  for (int64_t i = threadIdx.x + static_cast<int64_t>(blockIdx.x) * blockDim.x; i < per_thread_lim;
       i += stride) {
    bits_t key = warp_sort_t::kDummy;
    if (i < len) {
      key = cub::Traits<float>::TwiddleIn(__ldcs(reinterpret_cast<const bits_t*>(in) + i));
      if (!select_min) { key = ~key; }
    }
    queue.add(key, (i < len && in_idx != nullptr) ? __ldcs(in_idx + i) : i);
  }

  queue.done(smem_buf_bytes);
  queue.store(reinterpret_cast<bits_t*>(out), out_idx, [select_min] __device__(bits_t key) {
    return cub::Traits<float>::TwiddleOut(select_min ? key : ~key);
  });
}

template <template <int, bool, typename, typename> class WarpSortClass,
          int MinCapacity,
          int Capacity = ws::kMaxCapacity>
struct csr_launch_setup {
  static auto calc_optimal_params(int k, int block_size_limit) -> ws::launch_params
  {
    const int capacity = raft::bound_by_power_of_two(k);
    if constexpr (Capacity > MinCapacity) {
      if (capacity < Capacity) {
        return csr_launch_setup<WarpSortClass, MinCapacity, Capacity / 2>::calc_optimal_params(
          capacity, block_size_limit);
      }
    }
    ASSERT(capacity <= Capacity, "Requested k is too big (%d)", k);
    auto calc_smem = [k](int block_size) {
      int num_of_warp = block_size / std::min<int>(raft::WarpSize, Capacity);
      return ws::calc_smem_size_for_block_wide<float, int64_t>(num_of_warp, k);
    };
    ws::launch_params ps;
    RAFT_CUDA_TRY(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
      &ps.min_grid_size,
      &ps.block_size,
      csr_warpsort_block_kernel<WarpSortClass, Capacity>,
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
                     const float* in_key,
                     const int64_t* in_idx,
                     const int64_t* in_indptr,
                     float* out_key,
                     int64_t* out_idx,
                     cuda::stream_ref stream)
  {
    const int capacity = raft::bound_by_power_of_two(k);
    if constexpr (Capacity > MinCapacity) {
      if (capacity < Capacity) {
        return csr_launch_setup<WarpSortClass, MinCapacity, Capacity / 2>::kernel(k,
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
                          csr_warpsort_block_kernel<WarpSortClass, Capacity>,
                          in_key,
                          in_idx,
                          in_indptr,
                          g_offset,
                          int64_t(len),
                          k,
                          out_key,
                          out_idx,
                          select_min);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      out_key += batch_chunk * num_blocks * k;
      out_idx += batch_chunk * num_blocks * k;
      in_indptr += batch_chunk;
      g_offset += batch_chunk;
    }
  }
};

template <template <int, bool, typename, typename> class WarpSortClass, typename T, typename IdxT>
struct csr_warpsort_params_cache {
  static constexpr size_t kDefaultSize = 100;
  raft::cache::lru<uint64_t, std::hash<uint64_t>, std::equal_to<>, ws::launch_params> value{
    kDefaultSize};
};

// Queries occupancy on csr_layout and delegates multi-block dense merging to precompiled
// cuvs::selection::select_k instead of re-instantiating dense_layout<int64_t> warpsort kernels.
template <template <int, bool, typename, typename> class WarpSortClass, int MinCapacity>
auto calc_csr_optimal_params(raft::resources const& res, int k, int block_size_limit = 0)
  -> ws::launch_params
{
  uint64_t key = (static_cast<uint64_t>(k) << 32) | static_cast<uint64_t>(block_size_limit);
  auto& cache =
    raft::resource::get_custom_resource<csr_warpsort_params_cache<WarpSortClass, float, int64_t>>(
      res)
      ->value;
  ws::launch_params val;
  if (!cache.get(key, &val)) {
    val = csr_launch_setup<WarpSortClass, MinCapacity>::calc_optimal_params(k, block_size_limit);
    cache.set(key, val);
  }
  return val;
}

template <template <int, bool, typename, typename> class WarpSortClass, int MinCapacity>
void calc_csr_launch_parameter(raft::resources const& res,
                               size_t batch_size,
                               size_t len,
                               int k,
                               int* p_num_of_block,
                               int* p_num_of_warp)
{
  const int capacity               = raft::bound_by_power_of_two(k);
  const int capacity_per_full_warp = std::max(capacity, raft::WarpSize);
  auto lps                         = calc_csr_optimal_params<WarpSortClass, MinCapacity>(res, k);
  int block_size                   = lps.block_size;
  int min_grid_size                = lps.min_grid_size;
  block_size                       = raft::Pow2<raft::WarpSize>::roundDown(block_size);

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

    constexpr int kLenFactor = ws::LaunchThreshold<WarpSortClass>::len_factor_for_multi_block;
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

      constexpr int kLenFactor = ws::LaunchThreshold<WarpSortClass>::len_factor_for_single_block;
      if (len_per_warp < capacity_per_full_warp * kLenFactor) {
        len_per_warp    = capacity_per_full_warp * kLenFactor;
        warps_per_block = int(raft::ceildiv<size_t>(len, len_per_warp));
      }

      return warps_per_block * raft::WarpSize;
    };

    block_size = adjust_block_size(block_size);
    do {
      num_of_warp        = block_size / raft::WarpSize;
      auto another       = calc_csr_optimal_params<WarpSortClass, MinCapacity>(res, k, block_size);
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

template <template <int, bool, typename, typename> class WarpSortClass, int MinCapacity>
void select_k_csr_warpsort(raft::resources const& handle,
                           const float* in,
                           const int64_t* in_idx,
                           const int64_t* in_indptr,
                           size_t batch_size,
                           size_t len,
                           int k,
                           raft::device_matrix_view<float, int64_t, raft::row_major> out_val,
                           raft::device_matrix_view<int64_t, int64_t, raft::row_major> out_idx,
                           bool select_min,
                           SelectAlgo algo)
{
  int num_of_block = 0;
  int num_of_warp  = 0;
  calc_csr_launch_parameter<WarpSortClass, MinCapacity>(
    handle, batch_size, len, k, &num_of_block, &num_of_warp);

  auto stream = raft::resource::get_cuda_stream(handle);
  auto mr     = raft::resource::get_workspace_resource_ref(handle);
  rmm::device_uvector<float> tmp_val(
    num_of_block == 1 ? 0 : size_t(num_of_block) * k * batch_size, stream, mr);
  rmm::device_uvector<int64_t> tmp_idx(
    num_of_block == 1 ? 0 : size_t(num_of_block) * k * batch_size, stream, mr);

  if (raft::resource::get_dry_run_flag(handle)) { return; }

  int capacity        = raft::bound_by_power_of_two(k);
  int warp_width      = std::min(capacity, raft::WarpSize);
  float* result_val   = (num_of_block == 1) ? out_val.data_handle() : tmp_val.data();
  int64_t* result_idx = (num_of_block == 1) ? out_idx.data_handle() : tmp_idx.data();
  int block_dim       = num_of_warp * warp_width;
  int smem_size       = ws::calc_smem_size_for_block_wide<float, int64_t>(num_of_warp, k);
  smem_size =
    std::max<int>(smem_size, WarpSortClass<1, true, float, int64_t>::mem_required(block_dim));

  csr_launch_setup<WarpSortClass, MinCapacity>::kernel(k,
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
    auto merge_len = static_cast<int64_t>(k) * num_of_block;
    cuvs::selection::select_k(
      handle,
      raft::make_device_matrix_view<const float, int64_t, raft::row_major>(
        tmp_val.data(), static_cast<int64_t>(batch_size), merge_len),
      std::make_optional(raft::make_device_matrix_view<const int64_t, int64_t, raft::row_major>(
        tmp_idx.data(), static_cast<int64_t>(batch_size), merge_len)),
      out_val,
      out_idx,
      select_min,
      true,
      algo);
  }
}

}  // namespace

void brute_force_sparse_select_k(
  raft::resources const& handle,
  raft::device_csr_matrix_view<const float, int64_t, int64_t, int64_t> in_val,
  raft::device_matrix_view<float, int64_t, raft::row_major> out_val,
  raft::device_matrix_view<int64_t, int64_t, raft::row_major> out_idx,
  bool select_min,
  bool sorted)
{
  auto csr_view = in_val.structure_view();
  auto nnz      = csr_view.get_nnz();
  if (nnz == 0) { return; }

  auto batch_size = csr_view.get_n_rows();
  auto len        = csr_view.get_n_cols();
  auto k          = out_val.extent(1);

  raft::common::nvtx::range<raft::common::nvtx::domain::raft> fun_scope(
    "sparse::matrix::select_k(batch_size = %zu, len = %zu, k = %d)", batch_size, len, int(k));

  RAFT_EXPECTS(k <= int64_t(std::numeric_limits<int>::max()), "output k must fit the int type.");
  RAFT_EXPECTS(batch_size == out_val.extent(0), "batch sizes must be equal");
  RAFT_EXPECTS(batch_size == out_idx.extent(0), "batch sizes must be equal");
  RAFT_EXPECTS(k == out_idx.extent(1), "value and index output lengths must be equal");

  auto algo        = raft::matrix::detail::choose_select_k_algorithm(batch_size, len, int(k));
  auto indptr      = csr_view.get_indptr().data();
  auto in_indices  = csr_view.get_indices().data();
  using row_layout = select_detail::csr_layout<int64_t>;

  switch (algo) {
    case SelectAlgo::kRadix11bits:
    case SelectAlgo::kRadix11bitsExtraPass: {
      bool fused_last_filter = (algo == SelectAlgo::kRadix11bits);
      select_detail::radix::select_k<float, int64_t, 11, 512, row_layout>(
        handle,
        in_val.get_elements().data(),
        in_indices,
        batch_size,
        len,
        int(k),
        out_val.data_handle(),
        out_idx.data_handle(),
        select_min,
        fused_last_filter,
        indptr);

      if (sorted) {
        auto offsets = raft::make_device_mdarray<int64_t, int64_t>(
          handle,
          raft::resource::get_workspace_resource_ref(handle),
          raft::make_extents<int64_t>(batch_size + 1));
        raft::linalg::map_offset(handle, offsets.view(), raft::mul_const_op<int64_t>(k));

        auto keys =
          raft::make_device_vector_view<float, int64_t>(out_val.data_handle(), batch_size * k);
        auto vals =
          raft::make_device_vector_view<int64_t, int64_t>(out_idx.data_handle(), batch_size * k);

        cuvs::selection::detail::segmented_sort_by_key<float, int64_t>(
          handle, raft::make_const_mdspan(offsets.view()), keys, vals, select_min);
      }
      return;
    }
    case SelectAlgo::kWarpDistributedShm:
      // choose_select_k_algorithm only selects kWarpDistributedShm for k > 2 (capacity >= 4).
      select_k_csr_warpsort<ws::warp_sort_distributed_ext, 4>(handle,
                                                              in_val.get_elements().data(),
                                                              in_indices,
                                                              indptr,
                                                              batch_size,
                                                              len,
                                                              int(k),
                                                              out_val,
                                                              out_idx,
                                                              select_min,
                                                              algo);
      return;
    case SelectAlgo::kWarpImmediate:
      select_k_csr_warpsort<ws::warp_sort_immediate, 1>(handle,
                                                        in_val.get_elements().data(),
                                                        in_indices,
                                                        indptr,
                                                        batch_size,
                                                        len,
                                                        int(k),
                                                        out_val,
                                                        out_idx,
                                                        select_min,
                                                        algo);
      return;
    default: RAFT_FAIL("K-selection Algorithm not supported.");
  }
}

}  // namespace cuvs::neighbors::detail
