/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "reachability_test_helper.hpp"

#define CUVS_SINGLE_LINKAGE_USE_I64_HELPERS
#include "../../src/cluster/detail/mst.cuh"
#include "../../src/neighbors/detail/knn_brute_force.cuh"
#include "../../src/neighbors/detail/nn_descent_gnnd.hpp"
#include "../../src/neighbors/detail/reachability.cuh"

#include <raft/core/copy.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/sparse/convert/csr.cuh>
#include <raft/sparse/coo.hpp>
#include <raft/sparse/linalg/symmetrize.cuh>
#include <raft/sparse/solver/mst.cuh>

#include <rmm/device_uvector.hpp>

namespace cuvs::test_helpers {

template <typename DistanceT, typename DataT, typename IdxT>
void mutual_reachability_knn(raft::resources const& handle,
                             const DataT* database,
                             std::size_t n_rows,
                             std::size_t dim,
                             uint32_t k,
                             cuvs::distance::DistanceType metric,
                             DistanceT* distances_naive_dev,
                             IdxT* indices_naive_dev)
{
  auto stream = raft::resource::get_cuda_stream(handle);
  rmm::device_uvector<DistanceT> core_dists_dev(n_rows, stream);

  cuvs::neighbors::detail::reachability::core_distances<IdxT, DistanceT>(
    handle, distances_naive_dev, k, k, n_rows, core_dists_dev.data());

  auto epilogue = cuvs::neighbors::detail::reachability::ReachabilityPostProcess<IdxT, DistanceT>{
    core_dists_dev.data(), 1.0, n_rows};

  cuvs::neighbors::detail::tiled_brute_force_knn<
    DataT,
    IdxT,
    DistanceT,
    cuvs::neighbors::detail::reachability::ReachabilityPostProcess<IdxT, DistanceT>>(
    handle,
    database,
    database,
    n_rows,
    n_rows,
    dim,
    k,
    distances_naive_dev,
    indices_naive_dev,
    metric,
    2.0,
    0,
    0,
    nullptr,
    nullptr,
    nullptr,
    epilogue);
}

template void mutual_reachability_knn<float, float, int64_t>(raft::resources const&,
                                                             const float*,
                                                             std::size_t,
                                                             std::size_t,
                                                             uint32_t,
                                                             cuvs::distance::DistanceType,
                                                             float*,
                                                             int64_t*);

template void mutual_reachability_knn<float, float, uint32_t>(raft::resources const&,
                                                              const float*,
                                                              std::size_t,
                                                              std::size_t,
                                                              uint32_t,
                                                              cuvs::distance::DistanceType,
                                                              float*,
                                                              uint32_t*);

template <typename DistanceT, typename DataT, typename IdxT>
void nn_descent_mutual_reachability_build(
  raft::resources const& handle,
  cuvs::neighbors::nn_descent::index_params const& index_params,
  const DataT* database_host,
  DistanceT* initial_distances_dev,
  std::size_t n_rows,
  std::size_t dim,
  std::size_t graph_degree,
  cuvs::distance::DistanceType metric,
  IdxT* out_indices_host,
  DistanceT* out_distances_host)
{
  auto stream = raft::resource::get_cuda_stream(handle);
  rmm::device_uvector<DistanceT> core_dists_dev(n_rows, stream);
  cuvs::neighbors::detail::reachability::core_distances<IdxT, DistanceT>(
    handle,
    initial_distances_dev,
    static_cast<int>(graph_degree),
    static_cast<int>(graph_degree),
    n_rows,
    core_dists_dev.data());

  std::size_t extended_graph_degree, actual_graph_degree;
  auto build_config = cuvs::neighbors::nn_descent::detail::get_build_config(
    handle, index_params, n_rows, dim, metric, extended_graph_degree, actual_graph_degree);
  auto gnnd = cuvs::neighbors::nn_descent::detail::GNND<const DataT, int>(handle, build_config);
  auto int_graph = raft::make_host_matrix<int, IdxT, raft::row_major>(
    static_cast<IdxT>(n_rows), static_cast<IdxT>(extended_graph_degree));

  auto dist_epilogue = cuvs::neighbors::detail::reachability::ReachabilityPostProcess<int, DataT>{
    core_dists_dev.data(), 1.0, n_rows};
  rmm::device_uvector<DistanceT> distances_nnd_dev(n_rows * graph_degree, stream);
  gnnd.build(database_host,
             static_cast<int>(n_rows),
             int_graph.data_handle(),
             true,
             distances_nnd_dev.data(),
             dist_epilogue);

  for (std::size_t i = 0; i < n_rows; i++) {
    for (std::size_t j = 0; j < graph_degree; j++) {
      out_indices_host[i * graph_degree + j] = static_cast<IdxT>(int_graph(i, j));
    }
  }
  raft::update_host(out_distances_host, distances_nnd_dev.data(), n_rows * graph_degree, stream);
  raft::resource::sync_stream(handle);
}

template void nn_descent_mutual_reachability_build<float, float, uint32_t>(
  raft::resources const&,
  cuvs::neighbors::nn_descent::index_params const&,
  const float*,
  float*,
  std::size_t,
  std::size_t,
  std::size_t,
  cuvs::distance::DistanceType,
  uint32_t*,
  float*);

int connect_knn_host_graph_n_components(raft::resources const& handle,
                                        const float* database_dev,
                                        raft::host_matrix_view<const float, int64_t> database_host,
                                        float* dists_dev,
                                        int64_t* inds_dev,
                                        const int64_t* coo_rows_dev,
                                        int64_t n_rows,
                                        int64_t dim,
                                        int64_t k,
                                        cuvs::distance::DistanceType metric,
                                        bool mutual_reach)
{
  auto stream = raft::resource::get_cuda_stream(handle);
  rmm::device_uvector<float> core_dists(n_rows, stream);
  if (mutual_reach) {
    cuvs::neighbors::detail::reachability::core_distances<int64_t, float>(
      handle,
      dists_dev,
      static_cast<int>(k),
      static_cast<int>(k),
      static_cast<size_t>(n_rows),
      core_dists.data());

    auto epilogue = cuvs::neighbors::detail::reachability::ReachabilityPostProcess<int64_t, float>{
      core_dists.data(), 1.0};
    cuvs::neighbors::detail::tiled_brute_force_knn<
      float,
      int64_t,
      float,
      cuvs::neighbors::detail::reachability::ReachabilityPostProcess<int64_t, float>>(
      handle,
      database_dev,
      database_dev,
      static_cast<size_t>(n_rows),
      static_cast<size_t>(n_rows),
      static_cast<size_t>(dim),
      static_cast<size_t>(k),
      dists_dev,
      inds_dev,
      metric,
      2.0,
      0,
      0,
      nullptr,
      nullptr,
      nullptr,
      epilogue);
  }

  const size_t queries_size = static_cast<size_t>(n_rows) * static_cast<size_t>(k);
  raft::sparse::COO<float, int64_t> knn_coo(stream.get(), queries_size * 2);
  rmm::device_uvector<int64_t> indptr(n_rows + 1, stream);

  raft::sparse::linalg::symmetrize(handle,
                                   const_cast<int64_t*>(coo_rows_dev),
                                   inds_dev,
                                   dists_dev,
                                   n_rows,
                                   n_rows,
                                   queries_size,
                                   knn_coo);

  raft::sparse::convert::sorted_coo_to_csr(
    knn_coo.rows(), knn_coo.nnz, indptr.data(), n_rows + 1, stream.get());

  rmm::device_uvector<int64_t> color(n_rows, stream);
  auto mst_coo = raft::sparse::solver::mst<int64_t, int64_t, float, double>(handle,
                                                                            indptr.data(),
                                                                            knn_coo.cols(),
                                                                            knn_coo.vals(),
                                                                            n_rows,
                                                                            knn_coo.nnz,
                                                                            color.data(),
                                                                            stream.get(),
                                                                            false,
                                                                            true);

  if (mutual_reach) {
    cuvs::sparse::neighbors::MutualReachabilityFixConnectivitiesRedOp<int64_t, float> reduction_op(
      core_dists.data(), n_rows);
    cuvs::cluster::agglomerative::detail::connect_knn_graph<int64_t, float>(
      handle,
      database_host,
      mst_coo,
      static_cast<size_t>(n_rows),
      static_cast<size_t>(dim),
      color.data(),
      reduction_op,
      metric);
  } else {
    cuvs::cluster::agglomerative::detail::connect_knn_graph<int64_t, float>(
      handle,
      database_host,
      mst_coo,
      static_cast<size_t>(n_rows),
      static_cast<size_t>(dim),
      color.data(),
      raft::identity_op{},
      metric);
  }

  return static_cast<int>(cuvs::sparse::neighbors::get_n_components(
    color.data(), static_cast<size_t>(n_rows), stream.get()));
}

}  // namespace cuvs::test_helpers
