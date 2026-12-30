/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../src/distance/detail/top_1_nn_types.hpp"
#if CUVS_CUTILE_ENABLED
#include "../../src/distance/detail/fused_distance_nn/cutile/fused_1nn_tile.hpp"
#endif

#include <cuvs/distance/distance.hpp>

#include <raft/core/host_mdarray.hpp>
#include <raft/core/kvp.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <type_traits>

using cuvs::distance::DistanceType;

namespace cuvs::neighbors {

template <typename DataT, typename IdxT>
bool is_top_1_nn_backend_available_for_test(cuvs::distance::detail::Top1nnBackend backend,
                                            const DataT* x,
                                            const DataT* y,
                                            IdxT m,
                                            IdxT n,
                                            IdxT k,
                                            cuvs::distance::DistanceType metric)
{
  using cuvs::distance::detail::Top1nnBackend;
  if (backend == Top1nnBackend::Auto) { return false; }
  if (!cuvs::distance::detail::is_top_1_nn_metric_supported(backend, metric)) { return false; }
  if (x == nullptr || y == nullptr || m <= IdxT{0} || n <= IdxT{0} || k <= IdxT{0}) {
    return false;
  }
  if (backend == Top1nnBackend::Cutile) {
#if CUVS_CUTILE_ENABLED
    if constexpr (cuvs::distance::detail::is_fused_1nn_cutile_data_v<DataT>) {
      return cuvs::distance::detail::is_fused_1nn_tile_available(x, y, m, n, k, metric);
    }
#endif
    return false;
  }
  constexpr bool is_legacy_data_type =
    std::is_same_v<DataT, float> || std::is_same_v<DataT, double>;
  if (backend == Top1nnBackend::Unfused) { return is_legacy_data_type; }
  return backend == Top1nnBackend::Cutlass && is_legacy_data_type;
}

void fill_int8_test_data(int8_t* buff, int len, int seed_offset, cudaStream_t stream);

template <typename DataT, typename AccT, typename OutT, typename IdxT>
void ref_nn(raft::resources const& handle,
            OutT* out,
            const DataT* A,
            const DataT* B,
            IdxT m,
            IdxT n,
            IdxT k,
            bool sqrt,
            DistanceType metric);

template <typename DataT, typename AccT, typename IdxT>
void ref_nn_selected(raft::resources const& handle,
                     AccT* out,
                     const IdxT* selected_indices,
                     const DataT* A,
                     const DataT* B,
                     IdxT m,
                     IdxT n,
                     IdxT k,
                     bool sqrt,
                     DistanceType metric);

template <typename DataT, typename AccT, typename OutT, typename IdxT>
void run_unfused_distance_nn(raft::resources const& handle,
                             OutT* out,
                             const DataT* x,
                             const DataT* y,
                             const AccT* x_norm,
                             const AccT* y_norm,
                             IdxT m,
                             IdxT n,
                             IdxT k,
                             AccT* workspace,
                             bool sqrt,
                             bool init_out,
                             bool is_row_major,
                             DistanceType metric,
                             float metric_arg);

// Structure to track comparison failures
class ComparisonSummary {
 public:
  double max_diff;          // Maximum difference found
  uint64_t max_diff_index;  // where does the maximum difference occur
  double max_diff_a;        // What was the `a` value at max difference
  double max_diff_b;        // What was the `b` value at max difference
  double acc_diff;          // sum of all the diffs
  uint64_t n;               // How many items are compared
  uint64_t n_misses;        // How many were wrong
  int mutex;                // Simple mutex lock for thread synchronization

  void init()
  {
    max_diff       = 0.0;
    max_diff_index = 0;
    max_diff_a     = 0.0;
    max_diff_b     = 0.0;
    acc_diff       = 0.0;
    n              = 0;
    n_misses       = 0;
  }

  void update(double diff, uint64_t index, double a_val, double b_val, bool missed)
  {
    if (max_diff < diff) {
      max_diff       = diff;
      max_diff_index = index;
      max_diff_a     = a_val;
      max_diff_b     = b_val;
    }
    acc_diff += diff;
    n++;
    n_misses = missed ? n_misses + 1 : n_misses;
  }

  friend std::ostream& operator<<(std::ostream& os, const ComparisonSummary& summary)
  {
    if (summary.max_diff > 0.0) {
      os << "Total compared " << summary.n << std::endl;
      os << "Total missed " << summary.n_misses << std::endl;
      os << "Average diff: " << summary.acc_diff / summary.n << std::endl;
      os << "max_diff: " << summary.max_diff << " (" << summary.max_diff_a << " - "
         << summary.max_diff_b << ")" << std::endl;
      os << "max_diff_index: " << summary.max_diff_index << std::endl;
    }
    return os;
  }
};

template <typename OutT, typename IdxT>
void vector_compare(
  raft::resources const& handle, const OutT* a, const OutT* b, IdxT n, ComparisonSummary& summary)
{
  auto a_h = raft::make_host_vector<OutT, IdxT>(n);
  auto b_h = raft::make_host_vector<OutT, IdxT>(n);

  raft::update_host(a_h.data_handle(), a, n, raft::resource::get_cuda_stream(handle));
  raft::update_host(b_h.data_handle(), b, n, raft::resource::get_cuda_stream(handle));
  raft::resource::sync_stream(handle, raft::resource::get_cuda_stream(handle));

  summary.init();

  for (IdxT i = 0; i < n; i++) {
    double diff, a_val, b_val;
    bool missed = false;
    if constexpr (std::is_fundamental_v<OutT> || std::is_same_v<OutT, half>) {
      a_val = double(a_h(i));
      b_val = double(b_h(i));
    } else {
      a_val  = double(a_h(i).value);
      b_val  = double(b_h(i).value);
      missed = a_h(i).key != b_h(i).key;
    }

    diff = std::abs(a_val - b_val);
    summary.update(diff, i, a_val, b_val, missed);
  }
}

}  // namespace cuvs::neighbors
