/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <selection/select_k_detail.hpp>

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/matrix/detail/select_warpsort.cuh>
#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <limits>

namespace cuvs::selection::detail {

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
  using row_layout = raft::matrix::detail::select::csr_layout<IdxT>;
  namespace ws     = raft::matrix::detail::select::warpsort;
  switch (algo) {
    case raft::matrix::SelectAlgo::kWarpDistributedShm: {
      ASSERT(k <= ws::kMaxCapacity, "Current max k is %d (requested %d)", ws::kMaxCapacity, k);
      ASSERT(len <= size_t(std::numeric_limits<IdxT>::max()),
             "The `len` (%zu) does not fit the indexing type",
             len);
      int num_of_block = 0;
      int num_of_warp  = 0;
      warpsort_dist_ext_calc_launch_params<T, IdxT>(
        handle, batch_size, len, k, &num_of_block, &num_of_warp);

      auto stream = raft::resource::get_cuda_stream(handle);
      auto mr     = raft::resource::get_workspace_resource_ref(handle);
      rmm::device_uvector<T> tmp_val(num_of_block * k * batch_size, stream, mr);
      rmm::device_uvector<IdxT> tmp_idx(num_of_block * k * batch_size, stream, mr);
      if (raft::resource::get_dry_run_flag(handle)) { return; }

      int capacity     = raft::bound_by_power_of_two(k);
      int warp_width   = std::min(capacity, raft::WarpSize);
      T* result_val    = (num_of_block == 1) ? out_val : tmp_val.data();
      IdxT* result_idx = (num_of_block == 1) ? out_idx : tmp_idx.data();
      int block_dim    = num_of_warp * warp_width;
      int smem_size    = ws::calc_smem_size_for_block_wide<T, IdxT>(num_of_warp, k);
      smem_size        = std::max<int>(
        smem_size, ws::warp_sort_distributed_ext<1, true, T, IdxT>::mem_required(block_dim));

      ws::launch_setup<ws::warp_sort_distributed_ext, T, IdxT, row_layout>::kernel(k,
                                                                                   select_min,
                                                                                   batch_size,
                                                                                   len,
                                                                                   num_of_block,
                                                                                   block_dim,
                                                                                   smem_size,
                                                                                   in_val,
                                                                                   in_idx,
                                                                                   in_indptr,
                                                                                   result_val,
                                                                                   result_idx,
                                                                                   stream);
      if (num_of_block > 1) {
        // Reuse the dense merge pass already instantiated in select_k_warpsort_dist_inst.
        warpsort_dist_ext_dense_launch<T, IdxT>(k,
                                                select_min,
                                                batch_size,
                                                k * num_of_block,
                                                1,
                                                block_dim,
                                                smem_size,
                                                tmp_val.data(),
                                                tmp_idx.data(),
                                                out_val,
                                                out_idx,
                                                stream);
      }
      return;
    }
    case raft::matrix::SelectAlgo::kWarpImmediate:
      select_k_warpsort_csr_imm<T, IdxT>(
        handle, in_val, in_idx, in_indptr, batch_size, len, k, out_val, out_idx, select_min);
      return;
    default: RAFT_FAIL("Unsupported CSR warpsort algorithm.");
  }
}

template void select_k_warpsort_csr<float, int64_t>(raft::resources const&,
                                                    const float*,
                                                    const int64_t*,
                                                    const int64_t*,
                                                    size_t,
                                                    size_t,
                                                    int,
                                                    float*,
                                                    int64_t*,
                                                    bool,
                                                    raft::matrix::SelectAlgo);

}  // namespace cuvs::selection::detail
