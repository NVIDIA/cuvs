/*
 * SPDX-FileCopyrightText: Copyright (c) 2018-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../../../distance/masked_nn.cuh"
#include <cuvs/distance/distance.hpp>

#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/kvp.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/label/classlabels.cuh>
#include <raft/linalg/map.cuh>
#include <raft/linalg/norm.cuh>
#include <raft/matrix/gather.cuh>
#include <raft/matrix/scatter.cuh>
#include <raft/sparse/convert/csr.cuh>
#include <raft/sparse/coo.hpp>
#include <raft/sparse/linalg/symmetrize.cuh>
#include <raft/sparse/op/reduce.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/fast_int_div.cuh>

#include <rmm/device_uvector.hpp>

#include <cuda/iterator>
#include <cuda/std/tuple>
#include <thrust/copy.h>
#include <thrust/device_ptr.h>
#include <thrust/gather.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/scan.h>
#include <thrust/scatter.h>
#include <thrust/sort.h>
#include <thrust/transform.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <type_traits>
#include <vector>

namespace cuvs::sparse::neighbors::detail {

/**
 * Base functor with reduction ops for performing masked 1-nn
 * computation.
 * @tparam value_idx
 * @tparam value_t
 */
template <typename value_idx, typename value_t>
struct FixConnectivitiesRedOp {
  value_idx m;

  // default constructor for cutlass
  DI FixConnectivitiesRedOp() : m(0) {}

  FixConnectivitiesRedOp(value_idx m_) : m(m_) {};

  typedef typename raft::KeyValuePair<value_idx, value_t> KVP;
  DI void operator()(value_idx rit, KVP* out, const KVP& other) const
  {
    if (rit < m && other.value < out->value) {
      out->key   = other.key;
      out->value = other.value;
    }
  }

  DI KVP operator()(value_idx rit, const KVP& a, const KVP& b) const
  {
    if (rit < m && a.value < b.value) {
      return a;
    } else
      return b;
  }

  DI void init(value_t* out, value_t maxVal) const { *out = maxVal; }
  DI void init(KVP* out, value_t maxVal) const
  {
    out->key   = -1;
    out->value = maxVal;
  }

  DI void init_key(value_t& out, value_idx idx) const { return; }
  DI void init_key(KVP& out, value_idx idx) const { out.key = idx; }

  DI value_t get_value(KVP& out) const { return out.value; }

  DI value_t get_value(value_t& out) const { return out; }

  /** The gather and scatter ensure that operator() is still consistent after rearranging the data.
   * TODO (tarang-jain): refactor cross_component_nn API to separate out the gather and scatter
   * functions from the reduction op. Reference: https://github.com/NVIDIA/raft/issues/1614 */
  void gather(const raft::resources& handle, value_idx* map) {}

  void scatter(const raft::resources& handle, value_idx* map) {}
};

template <typename value_idx, typename value_t>
struct MutualReachabilityFixConnectivitiesRedOp {
  value_t* core_dists;
  value_idx m;

  DI MutualReachabilityFixConnectivitiesRedOp() : m(0), core_dists(nullptr) {}

  MutualReachabilityFixConnectivitiesRedOp(value_t* core_dists, value_idx m)
    : core_dists(core_dists), m(m) {};

  typedef typename raft::KeyValuePair<value_idx, value_t> KVP;
  DI void operator()(value_idx rit, KVP* out, const KVP& other) const
  {
    if (rit < m && other.value < std::numeric_limits<value_t>::max()) {
      value_t core_dist_rit   = core_dists[rit];
      value_t core_dist_other = max(core_dist_rit, max(core_dists[other.key], other.value));

      value_t core_dist_out;
      if (out->key > -1) {
        core_dist_out = max(core_dist_rit, max(core_dists[out->key], out->value));
      } else {
        core_dist_out = out->value;
      }

      bool smaller = core_dist_other < core_dist_out;
      out->key     = smaller ? other.key : out->key;
      out->value   = smaller ? core_dist_other : core_dist_out;
    }
  }

  DI KVP operator()(value_idx rit, const KVP& a, const KVP& b) const
  {
    if (rit < m && a.key > -1) {
      value_t core_dist_rit = core_dists[rit];
      value_t core_dist_a   = max(core_dist_rit, max(core_dists[a.key], a.value));

      value_t core_dist_b;
      if (b.key > -1) {
        core_dist_b = max(core_dist_rit, max(core_dists[b.key], b.value));
      } else {
        core_dist_b = b.value;
      }

      return core_dist_a < core_dist_b ? KVP(a.key, core_dist_a) : KVP(b.key, core_dist_b);
    }

    return b;
  }

  DI void init(value_t* out, value_t maxVal) const { *out = maxVal; }
  DI void init(KVP* out, value_t maxVal) const
  {
    out->key   = -1;
    out->value = maxVal;
  }

  DI void init_key(value_t& out, value_idx idx) const { return; }
  DI void init_key(KVP& out, value_idx idx) const { out.key = idx; }

  DI value_t get_value(KVP& out) const { return out.value; }
  DI value_t get_value(value_t& out) const { return out; }

  void gather(const raft::resources& handle, value_idx* map)
  {
    auto tmp_core_dists = raft::make_device_vector<value_t>(handle, m);
    thrust::gather(raft::resource::get_thrust_policy(handle),
                   map,
                   map + m,
                   core_dists,
                   tmp_core_dists.data_handle());
    raft::copy_async(
      core_dists, tmp_core_dists.data_handle(), m, raft::resource::get_cuda_stream(handle));
  }

  void scatter(const raft::resources& handle, value_idx* map)
  {
    auto tmp_core_dists = raft::make_device_vector<value_t>(handle, m);
    thrust::scatter(raft::resource::get_thrust_policy(handle),
                    core_dists,
                    core_dists + m,
                    map,
                    tmp_core_dists.data_handle());
    raft::copy_async(
      core_dists, tmp_core_dists.data_handle(), m, raft::resource::get_cuda_stream(handle));
  }
};

/**
 * Assumes 3-iterator tuple containing COO rows, cols, and
 * a cub keyvalue pair object. Sorts the 3 arrays in
 * ascending order: row->col->keyvaluepair
 */
struct TupleComp {
  template <typename one, typename two>
  __host__ __device__ bool operator()(const one& t1, const two& t2)
  {
    // sort first by each sample's color,
    if (cuda::std::get<0>(t1) < cuda::std::get<0>(t2)) return true;
    if (cuda::std::get<0>(t1) > cuda::std::get<0>(t2)) return false;

    // then by the color of each sample's closest neighbor,
    if (cuda::std::get<1>(t1) < cuda::std::get<1>(t2)) return true;
    if (cuda::std::get<1>(t1) > cuda::std::get<1>(t2)) return false;

    // then sort by value in descending order
    return cuda::std::get<2>(t1).value < cuda::std::get<2>(t2).value;
  }
};

template <typename LabelT, typename DataT>
struct CubKVPMinReduce {
  typedef raft::KeyValuePair<LabelT, DataT> KVP;

  DI KVP

  operator()(LabelT rit, const KVP& a, const KVP& b)
  {
    return b.value < a.value ? b : a;
  }

  DI KVP

  operator()(const KVP& a, const KVP& b)
  {
    return b.value < a.value ? b : a;
  }

};  // KVPMinReduce

/**
 * Gets the number of unique components from array of
 * colors or labels. This does not assume the components are
 * drawn from a monotonically increasing set.
 * @tparam value_idx
 * @param[in] colors array of components
 * @param[in] n_rows size of components array
 * @param[in] stream cuda stream for which to order cuda operations
 * @return total number of components
 */
template <typename value_idx>
value_idx get_n_components(value_idx* colors, size_t n_rows, cudaStream_t stream)
{
  rmm::device_uvector<value_idx> map_ids(0, stream);
  int num_clusters = raft::label::getUniquelabels(map_ids, colors, n_rows, stream);
  return num_clusters;
}

/**
 * Functor to look up a component for a vertex
 * @tparam value_idx
 * @tparam value_t
 */
template <typename value_idx, typename value_t>
struct LookupColorOp {
  value_idx* colors;

  LookupColorOp(value_idx* colors_) : colors(colors_) {}

  DI value_idx

  operator()(const raft::KeyValuePair<value_idx, value_t>& kvp)
  {
    return colors[kvp.key];
  }
};

/**
 * Compute the cross-component 1-nearest neighbors for each row in X using
 * the given array of components
 * @tparam value_idx
 * @tparam value_t
 * @param[in] handle raft handle
 * @param[out] kvp mapping of closest neighbor vertex and distance for each vertex in the given
 * array of components
 * @param[out] nn_colors components of nearest neighbors for each vertex
 * @param[in] colors components of each vertex
 * @param[in] X original dense data
 * @param[in] n_rows number of rows in original dense data
 * @param[in] n_cols number of columns in original dense data
 * @param[in] row_batch_size row batch size for computing nearest neighbors
 * @param[in] col_batch_size column batch size for sorting and 'unsorting'
 * @param[in] reduction_op reduction operation for computing nearest neighbors
 */
template <typename value_idx, typename value_t, typename red_op>
void perform_1nn(raft::resources const& handle,
                 raft::KeyValuePair<value_idx, value_t>* kvp,
                 value_idx* nn_colors,
                 value_idx* colors,
                 const value_t* X,
                 size_t n_rows,
                 size_t n_cols,
                 size_t row_batch_size,
                 size_t col_batch_size,
                 red_op reduction_op)
{
  auto stream      = raft::resource::get_cuda_stream(handle);
  auto exec_policy = raft::resource::get_thrust_policy(handle);

  auto sort_plan = raft::make_device_vector<value_idx>(handle, (value_idx)n_rows);
  raft::linalg::map_offset(handle, sort_plan.view(), [] __device__(value_idx idx) { return idx; });

  thrust::sort_by_key(
    raft::resource::get_thrust_policy(handle), colors, colors + n_rows, sort_plan.data_handle());

  // Modify the reduction operation based on the sort plan.
  reduction_op.gather(handle, sort_plan.data_handle());

  auto X_mutable_view =
    raft::make_device_matrix_view<value_t, value_idx>(const_cast<value_t*>(X), n_rows, n_cols);
  auto sort_plan_const_view =
    raft::make_device_vector_view<const value_idx, value_idx>(sort_plan.data_handle(), n_rows);
  raft::matrix::gather(handle, X_mutable_view, sort_plan_const_view, (value_idx)col_batch_size);

  // Get the number of unique components from the array of colors
  value_idx n_components = get_n_components(colors, n_rows, stream.get());

  // colors_group_idxs is an array containing the *end* indices of each color
  // component in colors. That is, the value of colors_group_idxs[j] indicates
  // the start of color j + 1, i.e., it is the inclusive scan of the sizes of
  // the color components.
  auto colors_group_idxs = raft::make_device_vector<value_idx, value_idx>(handle, n_components + 1);
  raft::sparse::convert::sorted_coo_to_csr(
    colors, n_rows, colors_group_idxs.data_handle(), n_components + 1, stream.get());

  auto group_idxs_view = raft::make_device_vector_view<const value_idx, value_idx>(
    colors_group_idxs.data_handle() + 1, n_components);

  auto x_norm = raft::make_device_vector<value_t, value_idx>(handle, (value_idx)n_rows);
  raft::linalg::norm<raft::linalg::L2Norm, raft::Apply::ALONG_ROWS>(
    handle,
    raft::make_device_matrix_view<const value_t, value_idx, raft::row_major>(X, n_rows, n_cols),
    x_norm.view());

  auto adj     = raft::make_device_matrix<bool, value_idx>(handle, row_batch_size, n_components);
  using OutT   = raft::KeyValuePair<value_idx, value_t>;
  using ParamT = cuvs::distance::masked_l2_nn_params<red_op, red_op>;

  bool apply_sqrt      = true;
  bool init_out_buffer = true;
  ParamT params{reduction_op, reduction_op, apply_sqrt, init_out_buffer};

  auto X_full_view = raft::make_device_matrix_view<const value_t, value_idx>(X, n_rows, n_cols);

  size_t n_batches = raft::ceildiv(n_rows, row_batch_size);

  for (size_t bid = 0; bid < n_batches; bid++) {
    size_t batch_offset   = bid * row_batch_size;
    size_t rows_per_batch = min(row_batch_size, n_rows - batch_offset);

    auto X_batch_view = raft::make_device_matrix_view<const value_t, value_idx>(
      X + batch_offset * n_cols, rows_per_batch, n_cols);

    auto x_norm_batch_view = raft::make_device_vector_view<const value_t, value_idx>(
      x_norm.data_handle() + batch_offset, rows_per_batch);

    auto mask_op = [colors,
                    n_components = raft::util::FastIntDiv(n_components),
                    batch_offset] __device__(value_idx idx) {
      value_idx row = idx / n_components;
      value_idx col = idx % n_components;
      return colors[batch_offset + row] != col;
    };

    auto adj_vector_view = raft::make_device_vector_view<bool, value_idx>(
      adj.data_handle(), rows_per_batch * n_components);

    raft::linalg::map_offset(handle, adj_vector_view, mask_op);

    auto adj_view = raft::make_device_matrix_view<const bool, value_idx>(
      adj.data_handle(), rows_per_batch, n_components);

    auto kvp_view =
      raft::make_device_vector_view<raft::KeyValuePair<value_idx, value_t>, value_idx>(
        kvp + batch_offset, rows_per_batch);

    cuvs::distance::masked_l2_nn<value_t, OutT, value_idx, red_op, red_op>(handle,
                                                                           params,
                                                                           X_batch_view,
                                                                           X_full_view,
                                                                           x_norm_batch_view,
                                                                           x_norm.view(),
                                                                           adj_view,
                                                                           group_idxs_view,
                                                                           kvp_view);
  }

  // Transform the keys so that they correctly point to the unpermuted indices.
  raft::linalg::map(
    handle,
    raft::make_device_vector_view<OutT, value_idx>(kvp, (value_idx)n_rows),
    [sort_plan = sort_plan.data_handle()] __device__(OutT KVP) {
      OutT res;
      res.value = KVP.value;
      res.key   = sort_plan[KVP.key];
      return res;
    },
    raft::make_const_mdspan(
      raft::make_device_vector_view<const OutT, value_idx>(kvp, (value_idx)n_rows)));

  // Undo permutation of the rows of X by scattering in place.
  raft::matrix::scatter(handle, X_mutable_view, sort_plan_const_view, (value_idx)col_batch_size);

  // Undo permutation of the key-value pair and color vectors. This is not done
  // inplace, so using two temporary vectors.
  auto tmp_colors = raft::make_device_vector<value_idx>(handle, n_rows);
  auto tmp_kvp    = raft::make_device_vector<OutT>(handle, n_rows);

  thrust::scatter(exec_policy, kvp, kvp + n_rows, sort_plan.data_handle(), tmp_kvp.data_handle());
  thrust::scatter(
    exec_policy, colors, colors + n_rows, sort_plan.data_handle(), tmp_colors.data_handle());
  reduction_op.scatter(handle, sort_plan.data_handle());

  raft::copy_async(colors, tmp_colors.data_handle(), n_rows, stream);
  raft::copy_async(kvp, tmp_kvp.data_handle(), n_rows, stream);

  LookupColorOp<value_idx, value_t> extract_colors_op(colors);
  raft::linalg::map(
    handle,
    raft::make_device_vector_view<value_idx, value_idx>(nn_colors, (value_idx)n_rows),
    extract_colors_op,
    raft::make_const_mdspan(
      raft::make_device_vector_view<const OutT, value_idx>(kvp, (value_idx)n_rows)));
}

/**
 * Whether candidate `a` is a closer cross-component neighbor than `b`. A key of -1 marks
 * "no candidate yet". Ties go to the smaller key, so the result does not depend on the order
 * in which candidates are visited.
 */
template <typename value_idx, typename value_t>
DI bool is_closer(const raft::KeyValuePair<value_idx, value_t>& a,
                  const raft::KeyValuePair<value_idx, value_t>& b)
{
  if (a.key == -1) return false;
  if (b.key == -1) return true;
  return a.value < b.value || (a.value == b.value && a.key < b.key);
}

/**
 * Merge one tile of pairwise distances into the running cross-component 1-nn of each of its
 * query rows. One warp handles one query.
 * @param[inout] kvp nearest neighbor (key) and distance (value) of every query so far
 * @param[in] dists distances between queries [query_offset, query_offset + n_tile_rows) and
 *            rows [col_offset, col_offset + n_tile_cols) of X, row-major
 * @param[in] query_ids row of X of every query
 * @param[in] colors component of every row of X
 * @param[in] reduction_op reduction operation, used for the core distances of mutual reachability
 */
template <typename value_idx, typename value_t, typename red_op>
RAFT_KERNEL masked_1nn_tile_kernel(raft::KeyValuePair<value_idx, value_t>* kvp,
                                   const value_t* dists,
                                   const value_idx* query_ids,
                                   const value_idx* colors,
                                   value_idx query_offset,
                                   value_idx n_tile_rows,
                                   value_idx col_offset,
                                   value_idx n_tile_cols,
                                   red_op reduction_op)
{
  using OutT    = raft::KeyValuePair<value_idx, value_t>;
  value_idx row = (static_cast<value_idx>(blockIdx.x) * blockDim.x + threadIdx.x) / raft::WarpSize;
  if (row >= n_tile_rows) return;
  int lane = threadIdx.x % raft::WarpSize;

  value_idx query          = query_offset + row;
  value_idx global_row     = query_ids[query];
  value_idx row_color      = colors[global_row];
  const value_t* row_dists = dists + static_cast<size_t>(row) * n_tile_cols;

  OutT best(-1, std::numeric_limits<value_t>::max());
  for (value_idx col = lane; col < n_tile_cols; col += raft::WarpSize) {
    value_idx global_col = col_offset + col;
    if (colors[global_col] == row_color) continue;
    value_t dist = row_dists[col];
    if constexpr (std::is_same_v<red_op,
                                 MutualReachabilityFixConnectivitiesRedOp<value_idx, value_t>>) {
      dist =
        max(dist, max(reduction_op.core_dists[global_row], reduction_op.core_dists[global_col]));
    }
    // Columns increase within a lane, so a strict comparison keeps the smaller key on ties.
    if (dist < best.value) { best = OutT(global_col, dist); }
  }

  for (int offset = raft::WarpSize / 2; offset > 0; offset /= 2) {
    OutT other = raft::shfl_xor(best, offset);
    if (is_closer(other, best)) { best = other; }
  }

  if (lane == 0 && is_closer(best, kvp[query])) { kvp[query] = best; }
}

/**
 * Compute the cross-component 1-nearest neighbor of some rows of X (the queries) when X is in
 * host memory.
 *
 * X does not have to fit in device memory: queries are copied to the device `row_batch_size`
 * rows at a time and compared against every row of X, `candidate_batch_size` rows at a time.
 * X is copied to the device ceil(n_queries / row_batch_size) times.
 * @tparam value_idx
 * @tparam value_t
 * @param[in] handle raft handle
 * @param[in] query_ids rows of X whose nearest neighbors are computed, on host
 * @param[in] colors components of each row of X, on device
 * @param[in] X original dense data, on host
 * @param[in] row_batch_size number of queries whose nearest neighbors are computed at once
 * @param[in] candidate_batch_size number of rows of X they are compared against at once
 * @param[in] reduction_op reduction operation for computing nearest neighbors
 * @param[in] metric distance metric
 * @return nearest neighbor (key, -1 if there is none) and distance (value) of every query, on host
 */
template <typename value_idx, typename value_t, typename red_op>
std::vector<raft::KeyValuePair<value_idx, value_t>> perform_1nn_host(
  raft::resources const& handle,
  const std::vector<value_idx>& query_ids,
  const value_idx* colors,
  raft::host_matrix_view<const value_t, value_idx> X,
  value_idx row_batch_size,
  value_idx candidate_batch_size,
  red_op reduction_op,
  cuvs::distance::DistanceType metric)
{
  using OutT          = raft::KeyValuePair<value_idx, value_t>;
  auto stream         = raft::resource::get_cuda_stream(handle);
  value_idx n_rows    = X.extent(0);
  value_idx n_cols    = X.extent(1);
  value_idx n_queries = query_ids.size();
  row_batch_size      = std::min(row_batch_size, n_queries);

  auto kvp = raft::make_device_vector<OutT, value_idx>(handle, n_queries);
  raft::linalg::map_offset(handle, kvp.view(), [] __device__(value_idx) {
    return OutT(-1, std::numeric_limits<value_t>::max());
  });
  auto d_query_ids = raft::make_device_vector<value_idx, value_idx>(handle, n_queries);
  raft::copy(d_query_ids.data_handle(), query_ids.data(), n_queries, stream);

  std::vector<value_t> x_staging(static_cast<size_t>(row_batch_size) * n_cols);
  auto x_tile = raft::make_device_matrix<value_t, value_idx>(handle, row_batch_size, n_cols);
  auto y_tile = raft::make_device_matrix<value_t, value_idx>(handle, candidate_batch_size, n_cols);
  auto dists =
    raft::make_device_matrix<value_t, value_idx>(handle, row_batch_size, candidate_batch_size);

  constexpr int block_size = 256;

  for (value_idx query_offset = 0; query_offset < n_queries; query_offset += row_batch_size) {
    value_idx n_tile_rows = std::min(row_batch_size, n_queries - query_offset);
    for (value_idx i = 0; i < n_tile_rows; ++i) {
      std::copy_n(X.data_handle() + static_cast<size_t>(query_ids[query_offset + i]) * n_cols,
                  n_cols,
                  x_staging.data() + static_cast<size_t>(i) * n_cols);
    }
    // Copying from pageable memory returns once the copy is staged, so x_staging can be reused.
    raft::copy(
      x_tile.data_handle(), x_staging.data(), static_cast<size_t>(n_tile_rows) * n_cols, stream);
    // pairwise_distance takes 64-bit extents whatever value_idx is.
    auto x_view = raft::make_device_matrix_view<const value_t, int64_t>(
      x_tile.data_handle(), n_tile_rows, n_cols);

    for (value_idx col_offset = 0; col_offset < n_rows; col_offset += candidate_batch_size) {
      value_idx n_tile_cols = std::min(candidate_batch_size, n_rows - col_offset);
      raft::copy(y_tile.data_handle(),
                 X.data_handle() + static_cast<size_t>(col_offset) * n_cols,
                 static_cast<size_t>(n_tile_cols) * n_cols,
                 stream);
      auto y_view = raft::make_device_matrix_view<const value_t, int64_t>(
        y_tile.data_handle(), n_tile_cols, n_cols);
      auto dists_view = raft::make_device_matrix_view<value_t, int64_t>(
        dists.data_handle(), n_tile_rows, n_tile_cols);

      cuvs::distance::pairwise_distance(handle, x_view, y_view, dists_view, metric);

      auto n_blocks =
        raft::ceildiv<size_t>(static_cast<size_t>(n_tile_rows) * raft::WarpSize, block_size);
      masked_1nn_tile_kernel<<<n_blocks, block_size, 0, stream.get()>>>(kvp.data_handle(),
                                                                        dists.data_handle(),
                                                                        d_query_ids.data_handle(),
                                                                        colors,
                                                                        query_offset,
                                                                        n_tile_rows,
                                                                        col_offset,
                                                                        n_tile_cols,
                                                                        reduction_op);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
  }

  std::vector<OutT> h_kvp(n_queries);
  raft::copy(h_kvp.data(), kvp.data_handle(), n_queries, stream);
  raft::resource::sync_stream(handle, stream);
  return h_kvp;
}

/**
 * Choose up to `samples_per_component` rows of each component, with a fixed seed so the choice
 * is the same on every run. 0 means all rows.
 * @param[in] colors component of each row, drawn from [0, n_components)
 * @return chosen rows, in increasing order
 */
template <typename value_idx>
std::vector<value_idx> sample_rows_per_component(const std::vector<value_idx>& colors,
                                                 value_idx n_components,
                                                 value_idx samples_per_component)
{
  value_idx n_rows = colors.size();
  std::vector<value_idx> rows;
  if (samples_per_component == 0) {
    rows.resize(n_rows);
    std::iota(rows.begin(), rows.end(), value_idx{0});
    return rows;
  }

  std::vector<std::vector<value_idx>> members(n_components);
  for (value_idx i = 0; i < n_rows; ++i) {
    members[colors[i]].push_back(i);
  }
  std::mt19937_64 gen(0);
  for (auto& m : members) {
    value_idx n_sampled = std::min<value_idx>(samples_per_component, m.size());
    // Partial Fisher-Yates shuffle: the first n_sampled members become a uniform sample.
    for (value_idx i = 0; i < n_sampled; ++i) {
      std::swap(m[i], m[i + gen() % (m.size() - i)]);
    }
    rows.insert(rows.end(), m.begin(), m.begin() + n_sampled);
  }
  std::sort(rows.begin(), rows.end());
  return rows;
}

/**
 * Sort nearest neighboring components wrt component of source vertices
 * @tparam value_idx
 * @tparam value_t
 * @param[inout] colors components array of source vertices
 * @param[inout] nn_colors nearest neighbors components array
 * @param[inout] kvp nearest neighbor source vertex / distance array
 * @param[inout] src_indices source vertex of each entry, sorted along with the other arrays
 * @param n_rows number of components in `colors`
 * @param stream stream for which to order CUDA operations
 */
template <typename value_idx, typename value_t>
void sort_by_color(raft::resources const& handle,
                   value_idx* colors,
                   value_idx* nn_colors,
                   raft::KeyValuePair<value_idx, value_t>* kvp,
                   value_idx* src_indices,
                   size_t n_rows)
{
  auto exec_policy = raft::resource::get_thrust_policy(handle);

  auto keys = thrust::make_zip_iterator(
    cuda::std::make_tuple(colors, nn_colors, (raft::KeyValuePair<value_idx, value_t>*)kvp));
  auto vals = thrust::make_zip_iterator(cuda::std::make_tuple(src_indices));
  // get all the colors in contiguous locations so we can map them to warps.
  thrust::sort_by_key(exec_policy, keys, keys + n_rows, vals, TupleComp());
}

template <typename value_idx, typename value_t>
RAFT_KERNEL min_components_by_color_kernel(value_idx* out_rows,
                                           value_idx* out_cols,
                                           value_t* out_vals,
                                           const value_idx* out_index,
                                           const value_idx* indices,
                                           const raft::KeyValuePair<value_idx, value_t>* kvp,
                                           size_t nnz)
{
  size_t tid = blockDim.x * blockIdx.x + threadIdx.x;

  if (tid >= nnz) return;

  int idx = out_index[tid];

  if ((tid == 0 || (out_index[tid - 1] != idx))) {
    out_rows[idx] = indices[tid];
    out_cols[idx] = kvp[tid].key;
    out_vals[idx] = kvp[tid].value;
  }
}

/**
 * Computes the min set of unique components that neighbor the
 * components of each source vertex.
 * @tparam value_idx
 * @tparam value_t
 * @param[out] coo output edge list
 * @param[in] out_index output indptr for ordering edge list
 * @param[in] indices indices of source vertices for each component
 * @param[in] kvp indices and distances of each destination vertex for each component
 * @param[in] n_colors number of components
 * @param[in] stream cuda stream for which to order cuda operations
 */
template <typename value_idx, typename value_t>
void min_components_by_color(raft::sparse::COO<value_t, value_idx>& coo,
                             const value_idx* out_index,
                             const value_idx* indices,
                             const raft::KeyValuePair<value_idx, value_t>* kvp,
                             size_t nnz,
                             cudaStream_t stream)
{
  /**
   * Arrays should be ordered by: colors_indptr->colors_n->kvp.value
   * so the last element of each column in the input CSR should be
   * the min.
   */
  min_components_by_color_kernel<<<raft::ceildiv(nnz, (size_t)256), 256, 0, stream>>>(
    coo.rows(), coo.cols(), coo.vals(), out_index, indices, kvp, nnz);
}

/**
 * Reduce the cross-component 1-nns of data points to the smallest edge from each
 * component to each component it neighbors, and symmetrize the result.
 * @tparam value_idx
 * @tparam value_t
 * @param[in] handle raft handle
 * @param[out] out output edge list containing nearest cross-component edges.
 * @param[inout] colors component of the data point of each entry, drawn from a monotonically
 *               increasing set. Sorted in place.
 * @param[inout] nn_colors component of the nearest neighbor of each entry. Sorted in place.
 * @param[inout] kvp nearest neighbor and distance of each entry. Sorted in place.
 * @param[inout] src_indices data point of each entry. Sorted in place.
 * @param[in] n_entries number of entries (data points with a computed 1-nn)
 * @param[in] n_rows number of data points
 */
template <typename value_idx, typename value_t, typename nnz_t>
void min_cross_component_edges(raft::resources const& handle,
                               raft::sparse::COO<value_t, value_idx, nnz_t>& out,
                               value_idx* colors,
                               value_idx* nn_colors,
                               raft::KeyValuePair<value_idx, value_t>* kvp,
                               value_idx* src_indices,
                               value_idx n_entries,
                               value_idx n_rows)
{
  auto stream = raft::resource::get_cuda_stream(handle);

  /**
   * Sort data points by color (neighbors are not sorted)
   */
  // max_color + 1 = number of connected components
  // sort nn_colors by key w/ original colors
  sort_by_color(handle, colors, nn_colors, kvp, src_indices, n_entries);

  /**
   * Take the min for any duplicate colors
   */
  // Compute mask of duplicates
  rmm::device_uvector<value_idx> out_index(n_entries + 1, stream);
  raft::sparse::op::compute_duplicates_mask(
    out_index.data(), colors, nn_colors, n_entries, stream.get());

  thrust::exclusive_scan(raft::resource::get_thrust_policy(handle),
                         out_index.data(),
                         out_index.data() + out_index.size(),
                         out_index.data());

  // compute final size
  value_idx size_int = 0;
  raft::copy(handle,
             raft::make_host_scalar_view(&size_int),
             raft::make_device_scalar_view(out_index.data() + (out_index.size() - 1)));
  raft::resource::sync_stream(handle, stream);
  nnz_t size = static_cast<nnz_t>(size_int);

  size++;

  raft::sparse::COO<value_t, value_idx, nnz_t> min_edges(stream.get());
  min_edges.allocate(size, n_rows, n_rows, true, stream.get());

  // out_index[i + 1] is the group (color, nn_color pair) of entry i: the exclusive scan of the
  // mask of group starts is one behind.
  min_components_by_color(
    min_edges, out_index.data() + 1, src_indices, kvp, n_entries, stream.get());

  /**
   * Symmetrize resulting edge list
   */
  raft::sparse::linalg::symmetrize(
    handle, min_edges.rows(), min_edges.cols(), min_edges.vals(), n_rows, n_rows, size, out);
}

/**
 * Connects the components of an otherwise unconnected knn graph
 * by computing a 1-nn to neighboring components of each data point
 * (e.g. component(nn) != component(self)) and reducing the results to
 * include the set of smallest destination components for each source
 * component. The result will not necessarily contain
 * n_components^2 - n_components number of elements because many components
 * will likely not be contained in the neighborhoods of 1-nns.
 * @tparam value_idx
 * @tparam value_t
 * @param[in] handle raft handle
 * @param[out] out output edge list containing nearest cross-component
 *             edges.
 * @param[in] X original (row-major) dense matrix for which knn graph should be constructed.
 * @param[in] orig_colors array containing component number for each row of X
 * @param[in] n_rows number of rows in X
 * @param[in] n_cols number of cols in X
 * @param[in] reduction_op reduction operation for computing nearest neighbors. The reduction
 * operation must have `gather` and `scatter` functions defined
 * @param[in] row_batch_size the batch size for computing nearest neighbors. This parameter controls
 * the number of samples for which the nearest neighbors are computed at once. Therefore, it affects
 * the memory consumption mainly by reducing the size of the adjacency matrix for masked nearest
 * neighbors computation. default 0 indicates that no batching is done
 * @param[in] col_batch_size the input data is sorted and 'unsorted' based on color. An additional
 * scratch space buffer of shape (n_rows, col_batch_size) is created for this. Usually, this
 * parameter affects the memory consumption more drastically than the col_batch_size with a marginal
 * increase in compute time as the col_batch_size is reduced. default 0 indicates that no batching
 * is done
 * @param[in] metric distance metric
 */
template <typename value_idx, typename value_t, typename red_op, typename nnz_t = size_t>
void cross_component_nn(
  raft::resources const& handle,
  raft::sparse::COO<value_t, value_idx, nnz_t>& out,
  const value_t* X,
  const value_idx* orig_colors,
  value_idx n_rows,
  value_idx n_cols,
  red_op reduction_op,
  value_idx row_batch_size,
  value_idx col_batch_size,
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2SqrtExpanded)
{
  auto stream = raft::resource::get_cuda_stream(handle);

  RAFT_EXPECTS(metric == cuvs::distance::DistanceType::L2SqrtExpanded,
               "Fixing connectivities for an unconnected k-NN graph only "
               "supports L2SqrtExpanded currently.");

  if (row_batch_size == 0 || row_batch_size > n_rows) { row_batch_size = n_rows; }

  if (col_batch_size == 0 || col_batch_size > n_cols) { col_batch_size = n_cols; }

  rmm::device_uvector<value_idx> colors(n_rows, stream);

  // Normalize colors so they are drawn from a monotonically increasing set
  constexpr bool zero_based = true;
  raft::label::make_monotonic(
    colors.data(), const_cast<value_idx*>(orig_colors), n_rows, stream.get(), zero_based);

  /**
   * First compute 1-nn for all colors where the color of each data point
   * is guaranteed to be != color of its nearest neighbor.
   */
  rmm::device_uvector<value_idx> nn_colors(n_rows, stream);
  rmm::device_uvector<raft::KeyValuePair<value_idx, value_t>> temp_inds_dists(n_rows, stream);

  perform_1nn(handle,
              temp_inds_dists.data(),
              nn_colors.data(),
              colors.data(),
              X,
              n_rows,
              n_cols,
              row_batch_size,
              col_batch_size,
              reduction_op);

  rmm::device_uvector<value_idx> src_indices(n_rows, stream);
  auto arg_sort_iter = cuda::make_counting_iterator<value_idx>(0);
  thrust::copy(raft::resource::get_thrust_policy(handle),
               arg_sort_iter,
               arg_sort_iter + n_rows,
               src_indices.data());

  min_cross_component_edges(handle,
                            out,
                            colors.data(),
                            nn_colors.data(),
                            temp_inds_dists.data(),
                            src_indices.data(),
                            n_rows,
                            n_rows);
}

/**
 * Connects the components of an otherwise unconnected knn graph, like the overload above, when
 * X is in host memory. X never has to fit in device memory: it is copied to the device in tiles
 * (see `perform_1nn_host`).
 *
 * With `samples_per_component` = 0, the 1-nn of every row is computed, which gives the same
 * edges as with X on device (up to ties) at a cost of O(n_rows^2) distances. Otherwise only the
 * 1-nn of up to `samples_per_component` rows of each component is computed, at a cost of
 * O(n_components * samples_per_component * n_rows) distances per round, which grows with the
 * number of components. The nearest neighbors found then become queries themselves,
 * for up to `n_refine_rounds` rounds: the neighbor found in B for a sampled point of A is a point
 * of B close to A, whose own 1-nn in A is at least as close, and so on. This walks each edge
 * towards a locally closest pair of points.
 * @tparam value_idx
 * @tparam value_t
 * @param[in] handle raft handle
 * @param[out] out output edge list containing nearest cross-component
 *             edges.
 * @param[in] X original (row-major) dense matrix on host for which knn graph was constructed.
 * @param[in] orig_colors array containing component number for each row of X, on device
 * @param[in] reduction_op reduction operation for computing nearest neighbors
 * @param[in] samples_per_component number of rows of each component whose 1-nn is computed.
 * 0 means all rows.
 * @param[in] n_refine_rounds number of rounds in which the nearest neighbors found become queries
 * @param[in] row_batch_size number of rows whose nearest neighbors are computed at once.
 * 0 or a value above the number of rows of X means all rows.
 * @param[in] candidate_batch_size number of rows of X they are compared against at once.
 * 0 or a value above the number of rows of X means all rows.
 * @param[in] metric distance metric
 */
template <typename value_idx, typename value_t, typename red_op, typename nnz_t = size_t>
void cross_component_nn(
  raft::resources const& handle,
  raft::sparse::COO<value_t, value_idx, nnz_t>& out,
  raft::host_matrix_view<const value_t, value_idx> X,
  const value_idx* orig_colors,
  red_op reduction_op,
  value_idx samples_per_component,
  int n_refine_rounds,
  value_idx row_batch_size,
  value_idx candidate_batch_size,
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2SqrtExpanded)
{
  using OutT       = raft::KeyValuePair<value_idx, value_t>;
  auto stream      = raft::resource::get_cuda_stream(handle);
  value_idx n_rows = X.extent(0);

  if (row_batch_size == 0 || row_batch_size > n_rows) { row_batch_size = n_rows; }

  if (candidate_batch_size == 0 || candidate_batch_size > n_rows) { candidate_batch_size = n_rows; }

  rmm::device_uvector<value_idx> colors(n_rows, stream);

  // Normalize colors so they are drawn from a monotonically increasing set
  constexpr bool zero_based = true;
  raft::label::make_monotonic(
    colors.data(), const_cast<value_idx*>(orig_colors), n_rows, stream.get(), zero_based);

  std::vector<value_idx> h_colors(n_rows);
  raft::copy(h_colors.data(), colors.data(), n_rows, stream);
  raft::resource::sync_stream(handle, stream);
  value_idx n_components = *std::max_element(h_colors.begin(), h_colors.end()) + 1;
  RAFT_EXPECTS(n_components > 1,
               "cross_component_nn needs at least two components to connect, got %d.",
               static_cast<int>(n_components));

  // Entries of the 1-nn: the row, its nearest neighbor in another component and their distance.
  std::vector<value_idx> entry_rows;
  std::vector<OutT> entry_kvp;
  std::vector<bool> queried(n_rows, false);

  auto queries = sample_rows_per_component(h_colors, n_components, samples_per_component);
  for (int round = 0; round <= n_refine_rounds && !queries.empty(); ++round) {
    for (auto q : queries) {
      queried[q] = true;
    }
    auto kvp = perform_1nn_host(handle,
                                queries,
                                colors.data(),
                                X,
                                row_batch_size,
                                candidate_batch_size,
                                reduction_op,
                                metric);

    std::vector<value_idx> next_queries;
    for (size_t i = 0; i < queries.size(); ++i) {
      if (kvp[i].key == -1) { continue; }  // only one component
      entry_rows.push_back(queries[i]);
      entry_kvp.push_back(kvp[i]);
      if (!queried[kvp[i].key]) {
        queried[kvp[i].key] = true;
        next_queries.push_back(kvp[i].key);
      }
    }
    std::sort(next_queries.begin(), next_queries.end());
    queries = std::move(next_queries);
  }

  value_idx n_entries = entry_rows.size();
  std::vector<value_idx> entry_colors(n_entries);
  std::vector<value_idx> entry_nn_colors(n_entries);
  for (value_idx i = 0; i < n_entries; ++i) {
    entry_colors[i]    = h_colors[entry_rows[i]];
    entry_nn_colors[i] = h_colors[entry_kvp[i].key];
  }

  rmm::device_uvector<value_idx> d_rows(n_entries, stream);
  rmm::device_uvector<value_idx> d_colors(n_entries, stream);
  rmm::device_uvector<value_idx> d_nn_colors(n_entries, stream);
  rmm::device_uvector<OutT> d_kvp(n_entries, stream);
  raft::copy(d_rows.data(), entry_rows.data(), n_entries, stream);
  raft::copy(d_colors.data(), entry_colors.data(), n_entries, stream);
  raft::copy(d_nn_colors.data(), entry_nn_colors.data(), n_entries, stream);
  raft::copy(d_kvp.data(), entry_kvp.data(), n_entries, stream);

  min_cross_component_edges(handle,
                            out,
                            d_colors.data(),
                            d_nn_colors.data(),
                            d_kvp.data(),
                            d_rows.data(),
                            n_entries,
                            n_rows);
}

};  // end namespace cuvs::sparse::neighbors::detail
