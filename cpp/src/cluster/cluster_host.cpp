/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// clang-format off
#define CUVS_KMEANS_COMMON_INST_FLOAT
#define CUVS_KMEANS_COMMON_INST_DOUBLE
// clang-format on

// clang-format off

#include "detail/kmeans.cuh"
#include "detail/kmeans_ann_assignment_core.cuh"
// clang-format on

namespace cuvs::cluster::kmeans::detail {

AnnCagraIndexHolder::AnnCagraIndexHolder()                                          = default;
AnnCagraIndexHolder::~AnnCagraIndexHolder()                                         = default;
AnnCagraIndexHolder::AnnCagraIndexHolder(AnnCagraIndexHolder&&) noexcept            = default;
AnnCagraIndexHolder& AnnCagraIndexHolder::operator=(AnnCagraIndexHolder&&) noexcept = default;

void AnnCagraIndexHolder::build(raft::resources const& handle,
                                cuvs::cluster::kmeans::params const& params,
                                const float* centroids,
                                int64_t n_clusters,
                                int64_t n_features)
{
  if (!impl) { impl = std::make_unique<cuvs::distance::detail::top_1_nn_cagra_index>(); }
  build_ann_index<float>(handle, params, *impl, centroids, n_clusters, n_features);
}

const cuvs::distance::detail::top_1_nn_cagra_index* AnnCagraIndexHolder::get() const
{
  return impl.get();
}

template <typename DataT>
void kmeans_uniform_random(raft::resources const& handle,
                           raft::random::RngState& rng,
                           DataT* out,
                           int64_t n,
                           DataT start,
                           DataT end)
{
  if constexpr (std::is_same_v<DataT, float>) {
    launch_uniform_random_f32(handle, rng, out, n, start, end);
  } else {
    launch_uniform_random_f64(handle, rng, out, n, start, end);
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template void kmeans_uniform_random<float>(
  raft::resources const&, raft::random::RngState&, float*, int64_t, float, float);

#define INSTANTIATE_KMEANS_COMMON(DataT, IndexT)                                                   \
  template CUVS_EXPORT void compute_row_l2_norms<DataT, IndexT>(                                   \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_vector_view<DataT, IndexT>);                                                      \
  template CUVS_EXPORT void                                                                        \
  weightSum<DataT, IndexT, typename raft::device_vector_view<const DataT, IndexT>::accessor_type>( \
    raft::resources const&,                                                                        \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    raft::device_scalar_view<DataT>,                                                               \
    bool);                                                                                         \
  template CUVS_EXPORT void                                                                        \
  computeClusterCost<DataT*, DataT, raft::identity_op, raft::add_op, IndexT>(                      \
    raft::resources const&,                                                                        \
    DataT*,                                                                                        \
    IndexT,                                                                                        \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_scalar_view<DataT>,                                                               \
    raft::identity_op,                                                                             \
    raft::add_op);                                                                                 \
  template CUVS_EXPORT void                                                                        \
  computeClusterCost<DataT, DataT, raft::identity_op, raft::add_op, IndexT>(                       \
    raft::resources const&,                                                                        \
    raft::device_vector_view<DataT, IndexT>,                                                       \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_scalar_view<DataT>,                                                               \
    raft::identity_op,                                                                             \
    raft::add_op);                                                                                 \
  template CUVS_EXPORT void weightAndComputeClusterCost<DataT, IndexT>(                            \
    raft::resources const&,                                                                        \
    const MinClusterAndDistanceResult<DataT, IndexT>&,                                             \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    cuvs::distance::DistanceType,                                                                  \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_scalar_view<DataT>);                                                              \
  template CUVS_EXPORT void sampleCentroids<DataT, IndexT>(                                        \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_vector_view<DataT, IndexT>,                                                       \
    raft::device_vector_view<uint8_t, IndexT>,                                                     \
    SamplingOp<DataT, IndexT>&,                                                                    \
    rmm::device_uvector<DataT>&,                                                                   \
    rmm::device_uvector<char>&);                                                                   \
  template CUVS_EXPORT void shuffleAndGather<DataT, IndexT>(                                       \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<DataT, IndexT>,                                                       \
    uint32_t,                                                                                      \
    uint64_t);                                                                                     \
  template CUVS_EXPORT void countSamplesInCluster<DataT, IndexT>(                                  \
    raft::resources const&,                                                                        \
    const cuvs::cluster::kmeans::params&,                                                          \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<DataT, IndexT>,                                                       \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_vector_view<DataT, IndexT>);                                                      \
  template CUVS_EXPORT void finalize_centroids<DataT, IndexT>(                                     \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<DataT, IndexT>);                                                      \
  template CUVS_EXPORT void compute_centroid_shift<DataT, IndexT>(                                 \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_scalar_view<DataT>);                                                              \
  template CUVS_EXPORT void process_batch<DataT, IndexT>(                                          \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    cuvs::distance::DistanceType,                                                                  \
    int,                                                                                           \
    int,                                                                                           \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    std::optional<raft::device_vector_view<const DataT, IndexT>>,                                  \
    rmm::device_uvector<DataT>&,                                                                   \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_matrix_view<DataT, IndexT>,                                                       \
    raft::device_vector_view<DataT, IndexT>,                                                       \
    raft::device_scalar_view<DataT>,                                                               \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_scalar_view<DataT>,                                                               \
    cuvs::distance::detail::Top1nnBackend,                                                         \
    const cuvs::distance::detail::top_1_nn_cagra_index*);                                          \
  template CUVS_EXPORT void cluster_cost<DataT, IndexT>(                                           \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_scalar_view<DataT>,                                                               \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    raft::device_vector_view<DataT, IndexT>,                                                       \
    rmm::device_uvector<DataT>&,                                                                   \
    rmm::device_uvector<char>&,                                                                    \
    int,                                                                                           \
    int,                                                                                           \
    std::optional<raft::device_vector_view<const DataT, IndexT>>,                                  \
    std::optional<raft::device_vector_view<const DataT, IndexT>>);                                 \
  template CUVS_EXPORT void kmeansPlusPlus<DataT, IndexT>(                                         \
    raft::resources const&,                                                                        \
    const cuvs::cluster::kmeans::params&,                                                          \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<DataT, IndexT>,                                                       \
    rmm::device_uvector<char>&,                                                                    \
    std::optional<raft::device_vector_view<const DataT, IndexT>>);                                 \
  template CUVS_EXPORT void initScalableKMeansPlusPlus<DataT, IndexT>(                             \
    raft::resources const&,                                                                        \
    const cuvs::cluster::kmeans::params&,                                                          \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<DataT, IndexT>,                                                       \
    rmm::device_uvector<char>&);

INSTANTIATE_KMEANS_COMMON(float, int)
INSTANTIATE_KMEANS_COMMON(float, int64_t)

#undef INSTANTIATE_KMEANS_COMMON

}  // namespace cuvs::cluster::kmeans::detail

namespace cuvs::cluster::kmeans::detail {

#define INSTANTIATE_KMEANS_COMMON(DataT, IndexT)                                                   \
  template CUVS_EXPORT void compute_row_l2_norms<DataT, IndexT>(                                   \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_vector_view<DataT, IndexT>);                                                      \
  template CUVS_EXPORT void                                                                        \
  weightSum<DataT, IndexT, typename raft::device_vector_view<const DataT, IndexT>::accessor_type>( \
    raft::resources const&,                                                                        \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    raft::device_scalar_view<DataT>,                                                               \
    bool);                                                                                         \
  template CUVS_EXPORT void                                                                        \
  computeClusterCost<DataT*, DataT, raft::identity_op, raft::add_op, IndexT>(                      \
    raft::resources const&,                                                                        \
    DataT*,                                                                                        \
    IndexT,                                                                                        \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_scalar_view<DataT>,                                                               \
    raft::identity_op,                                                                             \
    raft::add_op);                                                                                 \
  template CUVS_EXPORT void                                                                        \
  computeClusterCost<DataT, DataT, raft::identity_op, raft::add_op, IndexT>(                       \
    raft::resources const&,                                                                        \
    raft::device_vector_view<DataT, IndexT>,                                                       \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_scalar_view<DataT>,                                                               \
    raft::identity_op,                                                                             \
    raft::add_op);                                                                                 \
  template CUVS_EXPORT void weightAndComputeClusterCost<DataT, IndexT>(                            \
    raft::resources const&,                                                                        \
    const MinClusterAndDistanceResult<DataT, IndexT>&,                                             \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    cuvs::distance::DistanceType,                                                                  \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_scalar_view<DataT>);                                                              \
  template CUVS_EXPORT void sampleCentroids<DataT, IndexT>(                                        \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_vector_view<DataT, IndexT>,                                                       \
    raft::device_vector_view<uint8_t, IndexT>,                                                     \
    SamplingOp<DataT, IndexT>&,                                                                    \
    rmm::device_uvector<DataT>&,                                                                   \
    rmm::device_uvector<char>&);                                                                   \
  template CUVS_EXPORT void shuffleAndGather<DataT, IndexT>(                                       \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<DataT, IndexT>,                                                       \
    uint32_t,                                                                                      \
    uint64_t);                                                                                     \
  template CUVS_EXPORT void countSamplesInCluster<DataT, IndexT>(                                  \
    raft::resources const&,                                                                        \
    const cuvs::cluster::kmeans::params&,                                                          \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<DataT, IndexT>,                                                       \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_vector_view<DataT, IndexT>);                                                      \
  template CUVS_EXPORT void finalize_centroids<DataT, IndexT>(                                     \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<DataT, IndexT>);                                                      \
  template CUVS_EXPORT void compute_centroid_shift<DataT, IndexT>(                                 \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_scalar_view<DataT>);                                                              \
  template CUVS_EXPORT void process_batch<DataT, IndexT>(                                          \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    cuvs::distance::DistanceType,                                                                  \
    int,                                                                                           \
    int,                                                                                           \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    std::optional<raft::device_vector_view<const DataT, IndexT>>,                                  \
    rmm::device_uvector<DataT>&,                                                                   \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_matrix_view<DataT, IndexT>,                                                       \
    raft::device_vector_view<DataT, IndexT>,                                                       \
    raft::device_scalar_view<DataT>,                                                               \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_scalar_view<DataT>,                                                               \
    cuvs::distance::detail::Top1nnBackend,                                                         \
    const cuvs::distance::detail::top_1_nn_cagra_index*);                                          \
  template CUVS_EXPORT void cluster_cost<DataT, IndexT>(                                           \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_scalar_view<DataT>,                                                               \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    raft::device_vector_view<DataT, IndexT>,                                                       \
    rmm::device_uvector<DataT>&,                                                                   \
    rmm::device_uvector<char>&,                                                                    \
    int,                                                                                           \
    int,                                                                                           \
    std::optional<raft::device_vector_view<const DataT, IndexT>>,                                  \
    std::optional<raft::device_vector_view<const DataT, IndexT>>);                                 \
  template CUVS_EXPORT void kmeansPlusPlus<DataT, IndexT>(                                         \
    raft::resources const&,                                                                        \
    const cuvs::cluster::kmeans::params&,                                                          \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<DataT, IndexT>,                                                       \
    rmm::device_uvector<char>&,                                                                    \
    std::optional<raft::device_vector_view<const DataT, IndexT>>);                                 \
  template CUVS_EXPORT void initScalableKMeansPlusPlus<DataT, IndexT>(                             \
    raft::resources const&,                                                                        \
    const cuvs::cluster::kmeans::params&,                                                          \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<DataT, IndexT>,                                                       \
    rmm::device_uvector<char>&);

INSTANTIATE_KMEANS_COMMON(double, int)
INSTANTIATE_KMEANS_COMMON(double, int64_t)

#undef INSTANTIATE_KMEANS_COMMON

}  // namespace cuvs::cluster::kmeans::detail

namespace cuvs::cluster::kmeans::detail {

template void kmeans_uniform_random<double>(
  raft::resources const&, raft::random::RngState&, double*, int64_t, double, double);

}  // namespace cuvs::cluster::kmeans::detail

#include "../core/detail/shared_primitives.hpp"
#include "../distance/top_1_nn.cuh"
#include "detail/agglomerative_host.hpp"
#include "detail/kmeans_common.cuh"
#include "detail/kmeans_small_kernels.hpp"
#include "detail/single_linkage_i64_helpers.hpp"
#include "detail/single_linkage_mst.hpp"
#include "detail/single_linkage_ops.hpp"
#include "detail/spectral.cuh"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda_runtime_api.h>
#include <cuvs/cluster/agglomerative.hpp>
#include <cuvs/cluster/spectral.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/all_neighbors.hpp>
#include <functional>
#include <limits>
#include <optional>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/core/resources.hpp>
#include <raft/sparse/coo.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>
#include <random>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <variant>
#include <vector>

namespace cuvs::cluster::agglomerative::helpers {

#define CUVS_INST_AGGLOMERATIVE(IdxT, ValueT)                                           \
  void build_dendrogram(raft::resources const& handle,                                  \
                        raft::device_vector_view<const IdxT, IdxT> rows,                \
                        raft::device_vector_view<const IdxT, IdxT> cols,                \
                        raft::device_vector_view<const ValueT, IdxT> data,              \
                        raft::device_matrix_view<IdxT, IdxT, raft::row_major> children, \
                        raft::device_vector_view<ValueT, IdxT> out_delta,               \
                        raft::device_vector_view<IdxT, IdxT> out_size)                  \
  {                                                                                     \
    size_t nnz = rows.extent(0);                                                        \
    detail::build_dendrogram_host<IdxT, ValueT>(handle,                                 \
                                                rows.data_handle(),                     \
                                                cols.data_handle(),                     \
                                                data.data_handle(),                     \
                                                nnz,                                    \
                                                children.data_handle(),                 \
                                                out_delta.data_handle(),                \
                                                out_size.data_handle());                \
  }

CUVS_INST_AGGLOMERATIVE(int64_t, float);

#undef CUVS_INST_AGGLOMERATIVE

}  // namespace cuvs::cluster::agglomerative::helpers

namespace cuvs::cluster::agglomerative {

namespace {

void sorted_coo_to_csr_i32(
  const int* rows, size_t nnz, int* indptr, size_t n_rows_plus_1, cudaStream_t stream)
{
  detail::sorted_coo_to_csr_raft_i32(rows, nnz, indptr, n_rows_plus_1, stream);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void merge_msts_int(detail::MstEdges<int>& coo1, detail::MstEdges<int>& coo2, cudaStream_t stream)
{
  const size_t final_nnz = coo1.n_edges + coo2.n_edges;
  coo1.src.resize(final_nnz, stream);
  coo1.dst.resize(final_nnz, stream);
  coo1.weights.resize(final_nnz, stream);

  if (coo2.n_edges > 0) {
    RAFT_CUDA_TRY(cudaMemcpyAsync(coo1.src.data() + coo1.n_edges,
                                  coo2.src.data(),
                                  coo2.n_edges * sizeof(int),
                                  cudaMemcpyDeviceToDevice,
                                  stream));
    RAFT_CUDA_TRY(cudaMemcpyAsync(coo1.dst.data() + coo1.n_edges,
                                  coo2.dst.data(),
                                  coo2.n_edges * sizeof(int),
                                  cudaMemcpyDeviceToDevice,
                                  stream));
    RAFT_CUDA_TRY(cudaMemcpyAsync(coo1.weights.data() + coo1.n_edges,
                                  coo2.weights.data(),
                                  coo2.n_edges * sizeof(float),
                                  cudaMemcpyDeviceToDevice,
                                  stream));
  }
  coo1.n_edges = final_nnz;
}

void extract_flattened_clusters_i32(raft::resources const& handle,
                                    int* labels,
                                    const int* children,
                                    size_t n_clusters,
                                    size_t n_leaves)
{
  auto stream = raft::resource::get_cuda_stream(handle);

  if (n_clusters == 1) {
    RAFT_CUDA_TRY(cudaMemsetAsync(labels, 0, n_leaves * sizeof(int), stream.get()));
    return;
  }

  const size_t n_edges = (n_leaves - 1) * 2;
  const int init_min   = std::numeric_limits<int>::lowest();
  rmm::device_uvector<int> d_max(1, stream);
  raft::update_device(d_max.data(), &init_min, 1, stream);
  detail::max_element_i32(children, n_edges, d_max.data(), stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  int h_max = init_min;
  raft::update_host(&h_max, d_max.data(), 1, stream);
  raft::resource::sync_stream(handle, stream);
  const int n_vertices = h_max + 1;

  RAFT_EXPECTS(n_leaves > 0, "n_leaves must be positive");
  RAFT_EXPECTS(static_cast<std::size_t>(n_vertices) == static_cast<std::size_t>((n_leaves - 1) * 2),
               "Multiple components found in MST or MST is invalid. "
               "Cannot find single-linkage solution.");

  rmm::device_uvector<int> levels(n_vertices, stream);
  detail::write_levels_i32(children, levels.data(), n_vertices, stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  const int child_size         = static_cast<int>((n_clusters - 1) * 2);
  const int children_cpy_start = static_cast<int>(n_edges) - child_size;
  std::vector<int> h_label_roots(child_size);
  raft::update_host(h_label_roots.data(), children + children_cpy_start, child_size, stream);
  raft::resource::sync_stream(handle, stream);

  std::sort(h_label_roots.begin(), h_label_roots.end(), std::greater<int>{});

  rmm::device_uvector<int> d_label_roots(n_clusters, stream);
  raft::update_device(
    d_label_roots.data(), h_label_roots.data() + (child_size - n_clusters), n_clusters, stream);

  rmm::device_uvector<int> tmp_labels(n_vertices, stream);
  RAFT_CUDA_TRY(cudaMemsetAsync(tmp_labels.data(), 0xff, n_vertices * sizeof(int), stream.get()));

  detail::write_root_labels_i32(d_label_roots.data(), tmp_labels.data(), n_clusters, stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  const int cut_level = static_cast<int>((n_edges / 2) - (n_clusters - 1));
  detail::inherit_labels_i32(
    children, levels.data(), n_leaves, tmp_labels.data(), cut_level, n_vertices, stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  RAFT_CUDA_TRY(cudaMemcpyAsync(
    labels, tmp_labels.data(), n_leaves * sizeof(int), cudaMemcpyDeviceToDevice, stream.get()));
  // Keep h_label_roots alive until async H2D copy completes
  raft::resource::sync_stream(handle, stream);
}

void build_sorted_mst_int(raft::resources const& handle,
                          const float* X,
                          const int* indptr,
                          const int* indices,
                          const float* pw_dists,
                          size_t m,
                          size_t n,
                          int* mst_src,
                          int* mst_dst,
                          float* mst_weight,
                          size_t nnz,
                          int max_iter = 10)
{
  auto stream = raft::resource::get_cuda_stream(handle);

  rmm::device_uvector<int> color(m, stream);
  auto mst_coo = detail::mst_solve_i32(handle,
                                       indptr,
                                       indices,
                                       pw_dists,
                                       static_cast<int>(m),
                                       nnz,
                                       color.data(),
                                       stream.get(),
                                       false,
                                       true);

  rmm::device_uvector<int64_t> color64(m, stream);
  detail::cast_i32_to_i64(color64.data(), color.data(), m, stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  int iters        = 1;
  int n_components = detail::get_n_components_i64(color64.data(), m, stream.get());

  static constexpr size_t default_row_batch_size = 4096;
  static constexpr size_t default_col_batch_size = 16;

  while (n_components > 1 && iters < max_iter) {
    raft::sparse::COO<float, int64_t> connected_edges64(stream.get());
    detail::cross_component_nn_device_i64(
      handle,
      connected_edges64,
      X,
      color64.data(),
      static_cast<int64_t>(m),
      static_cast<int64_t>(n),
      static_cast<int64_t>(std::min(m, default_row_batch_size)),
      static_cast<int64_t>(std::min(n, default_col_batch_size)));

    rmm::device_uvector<int> conn_rows(connected_edges64.nnz, stream);
    rmm::device_uvector<int> conn_cols(connected_edges64.nnz, stream);
    detail::cast_i64_to_i32(
      conn_rows.data(), connected_edges64.rows(), connected_edges64.nnz, stream.get());
    detail::cast_i64_to_i32(
      conn_cols.data(), connected_edges64.cols(), connected_edges64.nnz, stream.get());
    RAFT_CUDA_TRY(cudaPeekAtLastError());

    rmm::device_uvector<int> indptr2(m + 1, stream);
    sorted_coo_to_csr_i32(
      conn_rows.data(), connected_edges64.nnz, indptr2.data(), m + 1, stream.get());

    auto new_mst = detail::mst_solve_i32(handle,
                                         indptr2.data(),
                                         conn_cols.data(),
                                         connected_edges64.vals(),
                                         static_cast<int>(m),
                                         connected_edges64.nnz,
                                         color.data(),
                                         stream.get(),
                                         false,
                                         false);

    merge_msts_int(mst_coo, new_mst, stream.get());

    iters++;
    detail::cast_i32_to_i64(color64.data(), color.data(), m, stream.get());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    n_components = detail::get_n_components_i64(color64.data(), m, stream.get());
  }

  RAFT_EXPECTS(n_components == 1,
               "KNN graph could not be connected in %d iterations. "
               "Please verify that the input knn graph is generated from X "
               "(and the same distance metric used),"
               " or increase 'max_iter'",
               max_iter);

  const size_t n_edges = mst_coo.n_edges;
  rmm::device_uvector<int64_t> src64(n_edges, stream);
  rmm::device_uvector<int64_t> dst64(n_edges, stream);
  detail::cast_i32_to_i64(src64.data(), mst_coo.src.data(), n_edges, stream.get());
  detail::cast_i32_to_i64(dst64.data(), mst_coo.dst.data(), n_edges, stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  detail::sort_mst_edges_i64(handle, src64.data(), dst64.data(), mst_coo.weights.data(), n_edges);

  detail::cast_i64_to_i32(mst_src, src64.data(), n_edges, stream.get());
  detail::cast_i64_to_i32(mst_dst, dst64.data(), n_edges, stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  if (n_edges > 0) {
    RAFT_CUDA_TRY(cudaMemcpyAsync(mst_weight,
                                  mst_coo.weights.data(),
                                  n_edges * sizeof(float),
                                  cudaMemcpyDeviceToDevice,
                                  stream.get()));
  }
}

}  // namespace

void single_linkage(raft::resources const& handle,
                    raft::device_matrix_view<const float, int, raft::row_major> X,
                    raft::device_matrix_view<int, int, raft::row_major> dendrogram,
                    raft::device_vector_view<int, int> labels,
                    cuvs::distance::DistanceType metric,
                    size_t n_clusters,
                    cuvs::cluster::agglomerative::Linkage linkage,
                    std::optional<int> c,
                    std::optional<raft::device_vector_view<float, int>> distances)
{
  size_t m    = X.extent(0);
  size_t n    = X.extent(1);
  auto stream = raft::resource::get_cuda_stream(handle);
  RAFT_EXPECTS(n_clusters <= m,
               "n_clusters must be less than or equal to the number of data points");

  int n_edges      = static_cast<int>(m - 1);
  auto mst_rows    = raft::make_device_vector<int, int>(handle, n_edges);
  auto mst_cols    = raft::make_device_vector<int, int>(handle, n_edges);
  auto mst_weights = raft::make_device_vector<float, int>(handle, n_edges);
  auto sizes       = raft::make_device_vector<int, int>(handle, n_edges);

  raft::device_vector_view<float, int> distances_view;
  auto distances_temp =
    raft::make_device_vector<float, int>(handle, distances.has_value() ? 0 : n_edges);
  if (distances.has_value()) {
    distances_view = distances.value();
  } else {
    distances_view = distances_temp.view();
  }

  int const_c = c.has_value() ? c.value() : DEFAULT_CONST_C;
  if (linkage == Linkage::KNN_GRAPH) {
    raft::sparse::COO<float, int64_t> knn_graph_coo(stream.get());
    detail::build_knn_graph_symmetrized_i64(handle,
                                            X.data_handle(),
                                            static_cast<int64_t>(m),
                                            static_cast<int64_t>(n),
                                            metric,
                                            knn_graph_coo,
                                            const_c);

    rmm::device_uvector<int> rows_i32(knn_graph_coo.nnz, stream);
    rmm::device_uvector<int> cols_i32(knn_graph_coo.nnz, stream);
    detail::cast_i64_to_i32(rows_i32.data(), knn_graph_coo.rows(), knn_graph_coo.nnz, stream.get());
    detail::cast_i64_to_i32(cols_i32.data(), knn_graph_coo.cols(), knn_graph_coo.nnz, stream.get());
    RAFT_CUDA_TRY(cudaPeekAtLastError());

    rmm::device_uvector<int> indptr(m + 1, stream);
    sorted_coo_to_csr_i32(rows_i32.data(), knn_graph_coo.nnz, indptr.data(), m + 1, stream.get());

    build_sorted_mst_int(handle,
                         X.data_handle(),
                         indptr.data(),
                         cols_i32.data(),
                         knn_graph_coo.vals(),
                         m,
                         n,
                         mst_rows.data_handle(),
                         mst_cols.data_handle(),
                         mst_weights.data_handle(),
                         knn_graph_coo.nnz);
  } else {
    size_t nnz = m * m;
    rmm::device_uvector<int> indptr(m + 1, stream);
    rmm::device_uvector<int> indices(nnz, stream);
    rmm::device_uvector<float> pw_dists(nnz, stream);

    detail::fill_pairwise_indices_i32(indices.data(), m, nnz, stream.get());
    RAFT_CUDA_TRY(cudaPeekAtLastError());

    auto pw_view = raft::make_device_matrix_view<float, int>(pw_dists.data(), m, m);
    cuvs::distance::pairwise_distance(handle, X, X, pw_view, metric);

    detail::set_pairwise_indptr_and_diag_i32(
      indptr.data(), pw_dists.data(), static_cast<int>(m), stream.get());
    RAFT_CUDA_TRY(cudaPeekAtLastError());

    build_sorted_mst_int(handle,
                         X.data_handle(),
                         indptr.data(),
                         indices.data(),
                         pw_dists.data(),
                         m,
                         n,
                         mst_rows.data_handle(),
                         mst_cols.data_handle(),
                         mst_weights.data_handle(),
                         nnz);
  }

  detail::build_dendrogram_host<int, float>(handle,
                                            mst_rows.data_handle(),
                                            mst_cols.data_handle(),
                                            mst_weights.data_handle(),
                                            static_cast<size_t>(n_edges),
                                            dendrogram.data_handle(),
                                            distances_view.data_handle(),
                                            sizes.data_handle());

  extract_flattened_clusters_i32(
    handle, labels.data_handle(), dendrogram.data_handle(), n_clusters, m);
}

}  // namespace cuvs::cluster::agglomerative

namespace cuvs::cluster::agglomerative::detail {

namespace {

void exclusive_sum_i64(const int64_t* d_in, int64_t* d_out, size_t n, cudaStream_t stream)
{
  if (n == 0) return;
  size_t temp_bytes = 0;
  RAFT_CUDA_TRY(cub_exclusive_sum_i64(nullptr, temp_bytes, d_in, d_out, n, stream));
  rmm::device_buffer temp_storage(temp_bytes, stream);
  RAFT_CUDA_TRY(cub_exclusive_sum_i64(temp_storage.data(), temp_bytes, d_in, d_out, n, stream));
}

void sorted_coo_to_csr_i64(
  const int64_t* rows, size_t nnz, int64_t* indptr, size_t n_rows_plus_1, cudaStream_t stream)
{
  sorted_coo_to_csr_raft_i64(rows, nnz, indptr, n_rows_plus_1, stream);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void merge_sort_edges_i64(SingleLinkageEdge* d_edges, size_t n, int mode, cudaStream_t stream)
{
  if (n <= 1) return;
  size_t temp_bytes = 0;
  RAFT_CUDA_TRY(cub_merge_sort_edges_i64(nullptr, temp_bytes, d_edges, n, mode, stream));
  rmm::device_buffer temp_storage(temp_bytes, stream);
  RAFT_CUDA_TRY(
    cub_merge_sort_edges_i64(temp_storage.data(), temp_bytes, d_edges, n, mode, stream));
}

int make_monotonic_i64(int64_t* out, const int64_t* in, size_t n_rows, cudaStream_t stream)
{
  if (n_rows == 0) return 0;
  if (n_rows == 1) {
    RAFT_CUDA_TRY(cudaMemsetAsync(out, 0, sizeof(int64_t), stream));
    return 1;
  }

  rmm::device_uvector<int64_t> orig_idx(n_rows, stream);
  rmm::device_uvector<int64_t> sorted_keys(n_rows, stream);
  rmm::device_uvector<int64_t> sorted_idx(n_rows, stream);
  iota_i64(orig_idx.data(), n_rows, stream);
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  size_t sort_bytes = 0;
  RAFT_CUDA_TRY(cub_radix_sort_pairs_i64(nullptr,
                                         sort_bytes,
                                         in,
                                         sorted_keys.data(),
                                         orig_idx.data(),
                                         sorted_idx.data(),
                                         n_rows,
                                         stream));
  rmm::device_buffer sort_ws(sort_bytes, stream);
  RAFT_CUDA_TRY(cub_radix_sort_pairs_i64(sort_ws.data(),
                                         sort_bytes,
                                         in,
                                         sorted_keys.data(),
                                         orig_idx.data(),
                                         sorted_idx.data(),
                                         n_rows,
                                         stream));

  rmm::device_uvector<int64_t> diff(n_rows + 1, stream);
  sorted_diff_mask_i64(sorted_keys.data(), diff.data(), n_rows, stream);
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  exclusive_sum_i64(diff.data(), diff.data(), n_rows + 1, stream);
  scatter_i64_i64(out, diff.data() + 1, sorted_idx.data(), n_rows, stream);
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  int64_t last_label = 0;
  raft::update_host(&last_label, diff.data() + n_rows, 1, stream);
  RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
  return static_cast<int>(last_label + 1);
}

void symmetrize_coo_i64(raft::resources const& handle,
                        const int64_t* rows,
                        const int64_t* cols,
                        const float* vals,
                        int64_t m,
                        int64_t n,
                        size_t nnz,
                        raft::sparse::COO<float, int64_t>& out)
{
  auto stream = raft::resource::get_cuda_stream(handle);
  if (nnz == 0) {
    out.allocate(0, m, n, true, stream.get());
    return;
  }

  const size_t sym_nnz = nnz * 2;
  rmm::device_uvector<SingleLinkageEdge> edges(sym_nnz, stream);
  pack_sym_edges_i64(rows, cols, vals, nnz, edges.data(), stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  merge_sort_edges_i64(edges.data(), sym_nnz, /*mode=*/0, stream.get());

  rmm::device_uvector<int64_t> diff(sym_nnz + 1, stream);
  edge_dup_mask_i64(edges.data(), diff.data(), sym_nnz, stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  exclusive_sum_i64(diff.data(), diff.data(), sym_nnz + 1, stream.get());

  int64_t last_group = 0;
  raft::update_host(&last_group, diff.data() + sym_nnz, 1, stream);
  raft::resource::sync_stream(handle, stream);
  const size_t out_nnz = static_cast<size_t>(last_group + 1);

  out.allocate(out_nnz, m, n, true, stream.get());
  extract_unique_edges_i64(
    edges.data(), diff.data() + 1, out.rows(), out.cols(), out.vals(), sym_nnz, stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void permute_matrix_rows_inplace(float* X,
                                 const int64_t* map,
                                 size_t n_rows,
                                 size_t n_cols,
                                 size_t col_batch_size,
                                 bool is_gather,
                                 cudaStream_t stream)
{
  if (n_rows == 0 || n_cols == 0) return;
  const size_t batch_cols = std::min(col_batch_size, n_cols);
  rmm::device_uvector<float> tmp(n_rows * batch_cols, stream);
  for (size_t col_offset = 0; col_offset < n_cols; col_offset += batch_cols) {
    const size_t cb = std::min(batch_cols, n_cols - col_offset);
    if (is_gather) {
      gather_col_batch_f32_i64(tmp.data(), X, map, n_rows, n_cols, col_offset, cb, stream);
    } else {
      scatter_col_batch_f32_i64(tmp.data(), X, map, n_rows, n_cols, col_offset, cb, stream);
    }
    copy_col_batch_back_f32_i64(X, tmp.data(), n_rows, n_cols, col_offset, cb, stream);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
}

void cross_component_nn_i64_impl(raft::resources const& handle,
                                 raft::sparse::COO<float, int64_t>& out,
                                 const float* X,
                                 const int64_t* orig_colors,
                                 int64_t n_rows,
                                 int64_t n_cols,
                                 float* core_dists,
                                 int64_t row_batch_size,
                                 int64_t col_batch_size)
{
  auto stream = raft::resource::get_cuda_stream(handle);

  if (row_batch_size == 0 || row_batch_size > n_rows) { row_batch_size = n_rows; }
  if (col_batch_size == 0 || col_batch_size > n_cols) { col_batch_size = n_cols; }

  const size_t u_rows = static_cast<size_t>(n_rows);
  const size_t u_cols = static_cast<size_t>(n_cols);

  rmm::device_uvector<int64_t> colors(u_rows, stream);
  const int64_t n_components =
    static_cast<int64_t>(make_monotonic_i64(colors.data(), orig_colors, u_rows, stream.get()));

  rmm::device_uvector<int64_t> orig_idx(u_rows, stream);
  rmm::device_uvector<int64_t> sorted_colors(u_rows, stream);
  rmm::device_uvector<int64_t> sort_plan(u_rows, stream);
  iota_i64(orig_idx.data(), u_rows, stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  {
    size_t sort_bytes = 0;
    RAFT_CUDA_TRY(cub_radix_sort_pairs_i64(nullptr,
                                           sort_bytes,
                                           colors.data(),
                                           sorted_colors.data(),
                                           orig_idx.data(),
                                           sort_plan.data(),
                                           u_rows,
                                           stream.get()));
    rmm::device_buffer sort_ws(sort_bytes, stream);
    RAFT_CUDA_TRY(cub_radix_sort_pairs_i64(sort_ws.data(),
                                           sort_bytes,
                                           colors.data(),
                                           sorted_colors.data(),
                                           orig_idx.data(),
                                           sort_plan.data(),
                                           u_rows,
                                           stream.get()));
  }
  colors = std::move(sorted_colors);

  if (core_dists != nullptr) {
    rmm::device_uvector<float> tmp_core(u_rows, stream);
    gather_f32_i64(tmp_core.data(), core_dists, sort_plan.data(), u_rows, stream.get());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    RAFT_CUDA_TRY(cudaMemcpyAsync(
      core_dists, tmp_core.data(), u_rows * sizeof(float), cudaMemcpyDeviceToDevice, stream.get()));
  }

  float* X_mut = const_cast<float*>(X);
  permute_matrix_rows_inplace(X_mut,
                              sort_plan.data(),
                              u_rows,
                              u_cols,
                              static_cast<size_t>(col_batch_size),
                              /*is_gather=*/true,
                              stream.get());

  rmm::device_uvector<int64_t> colors_group_idxs(static_cast<size_t>(n_components) + 1, stream);
  sorted_coo_to_csr_i64(colors.data(),
                        u_rows,
                        colors_group_idxs.data(),
                        static_cast<size_t>(n_components) + 1,
                        stream.get());

  rmm::device_uvector<float> x_norm(u_rows, stream);
  cuvs::core::detail::row_l2_norm(handle, X, x_norm.data(), n_rows, n_cols, false);

  rmm::device_uvector<bool> adj(
    static_cast<size_t>(row_batch_size) * static_cast<size_t>(n_components), stream);
  rmm::device_uvector<SingleLinkageKvp> kvp(u_rows, stream);

  const size_t u_row_batch = static_cast<size_t>(row_batch_size);
  const size_t n_batches   = raft::div_rounding_up_safe<size_t>(u_rows, u_row_batch);

  for (size_t bid = 0; bid < n_batches; ++bid) {
    const size_t batch_offset   = bid * u_row_batch;
    const size_t rows_per_batch = std::min(u_row_batch, u_rows - batch_offset);
    const size_t mask_total     = rows_per_batch * static_cast<size_t>(n_components);

    build_component_mask_i64(
      adj.data(), colors.data(), n_components, batch_offset, mask_total, stream.get());
    RAFT_CUDA_TRY(cudaPeekAtLastError());

    masked_l2_nn_connectivities_i64(handle,
                                    X + batch_offset * u_cols,
                                    X,
                                    x_norm.data() + batch_offset,
                                    x_norm.data(),
                                    adj.data(),
                                    colors_group_idxs.data() + 1,
                                    kvp.data() + batch_offset,
                                    static_cast<int64_t>(rows_per_batch),
                                    n_rows,
                                    n_cols,
                                    n_components,
                                    core_dists);
  }

  remap_kvp_keys_i64(kvp.data(), sort_plan.data(), u_rows, stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  permute_matrix_rows_inplace(X_mut,
                              sort_plan.data(),
                              u_rows,
                              u_cols,
                              static_cast<size_t>(col_batch_size),
                              /*is_gather=*/false,
                              stream.get());

  rmm::device_uvector<int64_t> tmp_colors(u_rows, stream);
  rmm::device_uvector<SingleLinkageKvp> tmp_kvp(u_rows, stream);
  scatter_kvp_i64(tmp_kvp.data(), kvp.data(), sort_plan.data(), u_rows, stream.get());
  scatter_i64_i64(tmp_colors.data(), colors.data(), sort_plan.data(), u_rows, stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  if (core_dists != nullptr) {
    rmm::device_uvector<float> tmp_core(u_rows, stream);
    scatter_f32_i64(tmp_core.data(), core_dists, sort_plan.data(), u_rows, stream.get());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    RAFT_CUDA_TRY(cudaMemcpyAsync(
      core_dists, tmp_core.data(), u_rows * sizeof(float), cudaMemcpyDeviceToDevice, stream.get()));
  }

  colors = std::move(tmp_colors);
  kvp    = std::move(tmp_kvp);

  rmm::device_uvector<int64_t> nn_colors(u_rows, stream);
  lookup_color_i64(nn_colors.data(), kvp.data(), colors.data(), u_rows, stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  rmm::device_uvector<SingleLinkageEdge> color_edges(u_rows, stream);
  pack_color_edges_i64(
    colors.data(), nn_colors.data(), kvp.data(), u_rows, color_edges.data(), stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  merge_sort_edges_i64(color_edges.data(), u_rows, /*mode=*/2, stream.get());

  rmm::device_uvector<int64_t> out_index(u_rows + 1, stream);
  edge_dup_mask_i64(color_edges.data(), out_index.data(), u_rows, stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  exclusive_sum_i64(out_index.data(), out_index.data(), u_rows + 1, stream.get());

  int64_t size_int = 0;
  raft::update_host(&size_int, out_index.data() + u_rows, 1, stream);
  raft::resource::sync_stream(handle, stream);
  const size_t min_nnz = static_cast<size_t>(size_int + 1);

  raft::sparse::COO<float, int64_t> min_edges(stream.get());
  min_edges.allocate(min_nnz, n_rows, n_rows, true, stream.get());

  extract_min_color_edges_i64(color_edges.data(),
                              kvp.data(),
                              out_index.data() + 1,
                              min_edges.rows(),
                              min_edges.cols(),
                              min_edges.vals(),
                              u_rows,
                              stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  symmetrize_coo_i64(
    handle, min_edges.rows(), min_edges.cols(), min_edges.vals(), n_rows, n_rows, min_nnz, out);
}

void merge_msts_i64(MstEdges<int64_t>& coo1, MstEdges<int64_t>& coo2, cudaStream_t stream)
{
  const size_t final_nnz = coo1.n_edges + coo2.n_edges;
  coo1.src.resize(final_nnz, stream);
  coo1.dst.resize(final_nnz, stream);
  coo1.weights.resize(final_nnz, stream);

  if (coo2.n_edges > 0) {
    RAFT_CUDA_TRY(cudaMemcpyAsync(coo1.src.data() + coo1.n_edges,
                                  coo2.src.data(),
                                  coo2.n_edges * sizeof(int64_t),
                                  cudaMemcpyDeviceToDevice,
                                  stream));
    RAFT_CUDA_TRY(cudaMemcpyAsync(coo1.dst.data() + coo1.n_edges,
                                  coo2.dst.data(),
                                  coo2.n_edges * sizeof(int64_t),
                                  cudaMemcpyDeviceToDevice,
                                  stream));
    RAFT_CUDA_TRY(cudaMemcpyAsync(coo1.weights.data() + coo1.n_edges,
                                  coo2.weights.data(),
                                  coo2.n_edges * sizeof(float),
                                  cudaMemcpyDeviceToDevice,
                                  stream));
  }
  coo1.n_edges = final_nnz;
}

void build_sorted_mst_i64(raft::resources const& handle,
                          const float* X,
                          bool data_on_device,
                          const int64_t* indptr,
                          const int64_t* indices,
                          const float* pw_dists,
                          size_t m,
                          size_t n,
                          int64_t* mst_src,
                          int64_t* mst_dst,
                          float* mst_weight,
                          int64_t* color,
                          size_t nnz,
                          const float* core_dists,
                          cuvs::distance::DistanceType metric,
                          int max_iter = 10)
{
  auto stream = raft::resource::get_cuda_stream(handle);

  auto mst_coo = mst_solve_i64(handle,
                               indptr,
                               indices,
                               pw_dists,
                               static_cast<int64_t>(m),
                               nnz,
                               color,
                               stream.get(),
                               false,
                               true);

  int iters        = 1;
  int n_components = get_n_components_i64(color, m, stream.get());

  while (n_components > 1 && iters < max_iter) {
    if (data_on_device) {
      raft::sparse::COO<float, int64_t> connected_edges(stream.get());
      cross_component_nn_device_i64_op(
        handle, connected_edges, X, color, m, n, core_dists, core_dists == nullptr);
      rmm::device_uvector<int64_t> indptr2(m + 1, stream);
      sorted_coo_to_csr_i64(
        connected_edges.rows(), connected_edges.nnz, indptr2.data(), m + 1, stream.get());
      auto new_mst = mst_solve_i64(handle,
                                   indptr2.data(),
                                   connected_edges.cols(),
                                   connected_edges.vals(),
                                   static_cast<int64_t>(m),
                                   connected_edges.nnz,
                                   color,
                                   stream.get(),
                                   false,
                                   false);
      merge_msts_i64(mst_coo, new_mst, stream.get());
    } else {
      rmm::device_uvector<int64_t> sym_rows(0, stream);
      rmm::device_uvector<int64_t> sym_cols(0, stream);
      rmm::device_uvector<float> sym_vals(0, stream);
      build_host_connecting_edges_i64(handle,
                                      raft::make_host_matrix_view<const float, int64_t>(
                                        X, static_cast<int64_t>(m), static_cast<int64_t>(n)),
                                      m,
                                      n,
                                      color,
                                      core_dists,
                                      metric,
                                      sym_rows,
                                      sym_cols,
                                      sym_vals);
      rmm::device_uvector<int64_t> indptr2(m + 1, stream);
      sorted_coo_to_csr_i64(sym_rows.data(), sym_rows.size(), indptr2.data(), m + 1, stream.get());
      auto new_mst = mst_solve_i64(handle,
                                   indptr2.data(),
                                   sym_cols.data(),
                                   sym_vals.data(),
                                   static_cast<int64_t>(m),
                                   sym_rows.size(),
                                   color,
                                   stream.get(),
                                   false,
                                   false);
      merge_msts_i64(mst_coo, new_mst, stream.get());
    }

    iters++;
    n_components = get_n_components_i64(color, m, stream.get());
  }

  RAFT_EXPECTS(
    n_components == 1,
    "KNN graph could not be connected in %d iterations. Please verify that the input data "
    "does not contain any NaN values or increase the value of c.",
    max_iter);

  sort_mst_edges_i64(
    handle, mst_coo.src.data(), mst_coo.dst.data(), mst_coo.weights.data(), mst_coo.n_edges);

  if (mst_coo.n_edges > 0) {
    RAFT_CUDA_TRY(cudaMemcpyAsync(mst_src,
                                  mst_coo.src.data(),
                                  mst_coo.n_edges * sizeof(int64_t),
                                  cudaMemcpyDeviceToDevice,
                                  stream.get()));
    RAFT_CUDA_TRY(cudaMemcpyAsync(mst_dst,
                                  mst_coo.dst.data(),
                                  mst_coo.n_edges * sizeof(int64_t),
                                  cudaMemcpyDeviceToDevice,
                                  stream.get()));
    RAFT_CUDA_TRY(cudaMemcpyAsync(mst_weight,
                                  mst_coo.weights.data(),
                                  mst_coo.n_edges * sizeof(float),
                                  cudaMemcpyDeviceToDevice,
                                  stream.get()));
  }
}

void build_mr_linkage_from_knn_i64(
  raft::resources const& handle,
  const float* X_ptr,
  size_t m,
  size_t n,
  bool data_on_device,
  int64_t min_samples,
  cuvs::distance::DistanceType metric,
  raft::device_matrix<int64_t, int64_t> inds,
  raft::device_matrix<float, int64_t> dists,
  raft::device_vector_view<float, int64_t> core_dists,
  raft::device_coo_matrix_view<float, int64_t, int64_t, size_t> out_mst,
  raft::device_matrix_view<int64_t, int64_t> out_dendrogram,
  raft::device_vector_view<float, int64_t> out_distances,
  raft::device_vector_view<int64_t, int64_t> out_sizes)
{
  auto stream = raft::resource::get_cuda_stream(handle);

  {
    raft::sparse::COO<float, int64_t, size_t> mr_coo(stream.get(),
                                                     static_cast<size_t>(min_samples) * m * 2);

    {
      auto inds_local      = std::move(inds);
      auto dists_local     = std::move(dists);
      const size_t knn_nnz = static_cast<size_t>(min_samples) * m;
      rmm::device_uvector<int64_t> coo_rows(knn_nnz, stream);
      fill_coo_rows_div_k_i64(
        coo_rows.data(), knn_nnz, static_cast<size_t>(min_samples), stream.get());
      RAFT_CUDA_TRY(cudaPeekAtLastError());

      symmetrize_coo_i64(handle,
                         coo_rows.data(),
                         inds_local.data_handle(),
                         dists_local.data_handle(),
                         static_cast<int64_t>(m),
                         static_cast<int64_t>(m),
                         knn_nnz,
                         mr_coo);
    }

    rmm::device_uvector<int64_t> mr_indptr(m + 1, stream);
    sorted_coo_to_csr_i64(mr_coo.rows(), mr_coo.nnz, mr_indptr.data(), m + 1, stream.get());

    self_loop_max_i64(mr_coo.rows(), mr_coo.cols(), mr_coo.vals(), mr_coo.nnz, stream.get());
    RAFT_CUDA_TRY(cudaPeekAtLastError());

    rmm::device_uvector<int64_t> color(m, stream);
    build_sorted_mst_i64(handle,
                         X_ptr,
                         data_on_device,
                         mr_indptr.data(),
                         mr_coo.cols(),
                         mr_coo.vals(),
                         m,
                         n,
                         out_mst.structure_view().get_rows().data(),
                         out_mst.structure_view().get_cols().data(),
                         out_mst.get_elements().data(),
                         color.data(),
                         mr_coo.nnz,
                         core_dists.data_handle(),
                         metric,
                         10);
  }

  const int64_t n_edges = static_cast<int64_t>(m - 1);
  auto mst_sv           = out_mst.structure_view();
  cuvs::cluster::agglomerative::helpers::build_dendrogram(
    handle,
    raft::make_device_vector_view<const int64_t, int64_t>(mst_sv.get_rows().data(), n_edges),
    raft::make_device_vector_view<const int64_t, int64_t>(mst_sv.get_cols().data(), n_edges),
    raft::make_device_vector_view<const float, int64_t>(out_mst.get_elements().data(), n_edges),
    out_dendrogram,
    out_distances,
    out_sizes);
}

void build_dist_mst_i64(raft::resources const& handle,
                        raft::device_matrix_view<const float, int64_t, raft::row_major> X,
                        Linkage dist_type,
                        int c,
                        cuvs::distance::DistanceType metric,
                        raft::device_coo_matrix_view<float, int64_t, int64_t, size_t> out_mst)
{
  const size_t m = static_cast<size_t>(X.extent(0));
  const size_t n = static_cast<size_t>(X.extent(1));
  auto stream    = raft::resource::get_cuda_stream(handle);

  rmm::device_uvector<int64_t> color(m, stream);
  if (dist_type == Linkage::KNN_GRAPH) {
    raft::sparse::COO<float, int64_t> knn_graph_coo(stream.get());
    build_knn_graph_symmetrized_i64(handle,
                                    X.data_handle(),
                                    static_cast<int64_t>(m),
                                    static_cast<int64_t>(n),
                                    metric,
                                    knn_graph_coo,
                                    c);

    rmm::device_uvector<int64_t> indptr(m + 1, stream);
    sorted_coo_to_csr_i64(
      knn_graph_coo.rows(), knn_graph_coo.nnz, indptr.data(), m + 1, stream.get());

    build_sorted_mst_i64(handle,
                         X.data_handle(),
                         /*data_on_device=*/true,
                         indptr.data(),
                         knn_graph_coo.cols(),
                         knn_graph_coo.vals(),
                         m,
                         n,
                         out_mst.structure_view().get_rows().data(),
                         out_mst.structure_view().get_cols().data(),
                         out_mst.get_elements().data(),
                         color.data(),
                         knn_graph_coo.nnz,
                         nullptr,
                         metric,
                         10);
  } else {
    const size_t nnz = m * m;
    rmm::device_uvector<int64_t> indptr(m + 1, stream);
    rmm::device_uvector<int64_t> indices(nnz, stream);
    rmm::device_uvector<float> pw_dists(nnz, stream);

    fill_pairwise_indices_i64(indices.data(), m, nnz, stream.get());
    RAFT_CUDA_TRY(cudaPeekAtLastError());

    auto pw_view = raft::make_device_matrix_view<float, int64_t>(
      pw_dists.data(), static_cast<int64_t>(m), static_cast<int64_t>(m));
    cuvs::distance::pairwise_distance(handle, X, X, pw_view, metric);

    set_pairwise_indptr_and_diag_i64(
      indptr.data(), pw_dists.data(), static_cast<int64_t>(m), stream.get());
    RAFT_CUDA_TRY(cudaPeekAtLastError());

    build_sorted_mst_i64(handle,
                         X.data_handle(),
                         /*data_on_device=*/true,
                         indptr.data(),
                         indices.data(),
                         pw_dists.data(),
                         m,
                         n,
                         out_mst.structure_view().get_rows().data(),
                         out_mst.structure_view().get_cols().data(),
                         out_mst.get_elements().data(),
                         color.data(),
                         nnz,
                         nullptr,
                         metric,
                         10);
  }
}

}  // namespace

int get_n_components_i64(int64_t* colors, size_t n_rows, cudaStream_t stream)
{
  if (n_rows == 0) return 0;
  if (n_rows == 1) return 1;

  rmm::device_uvector<int64_t> sorted(n_rows, stream);
  rmm::device_uvector<int64_t> dummy_vals(n_rows, stream);
  size_t sort_bytes = 0;
  RAFT_CUDA_TRY(cub_radix_sort_pairs_i64(
    nullptr, sort_bytes, colors, sorted.data(), colors, dummy_vals.data(), n_rows, stream));
  rmm::device_buffer sort_ws(sort_bytes, stream);
  RAFT_CUDA_TRY(cub_radix_sort_pairs_i64(
    sort_ws.data(), sort_bytes, colors, sorted.data(), colors, dummy_vals.data(), n_rows, stream));

  rmm::device_uvector<int64_t> d_transitions(1, stream);
  RAFT_CUDA_TRY(cudaMemsetAsync(d_transitions.data(), 0, sizeof(int64_t), stream));
  count_unique_sorted_i64(sorted.data(), n_rows, d_transitions.data(), stream);
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  int64_t h_transitions = 0;
  raft::update_host(&h_transitions, d_transitions.data(), 1, stream);
  RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
  return static_cast<int>(h_transitions + 1);
}

void cross_component_nn_device_i64(raft::resources const& handle,
                                   raft::sparse::COO<float, int64_t>& out,
                                   const float* X,
                                   const int64_t* orig_colors,
                                   int64_t n_rows,
                                   int64_t n_cols,
                                   int64_t row_batch_size,
                                   int64_t col_batch_size)
{
  cross_component_nn_i64_impl(
    handle, out, X, orig_colors, n_rows, n_cols, nullptr, row_batch_size, col_batch_size);
}

void cross_component_nn_device_i64_op(raft::resources const& handle,
                                      raft::sparse::COO<float, int64_t>& connected_edges,
                                      const float* X,
                                      int64_t* color,
                                      size_t m,
                                      size_t n,
                                      const float* core_dists,
                                      bool use_fix_connectivities)
{
  (void)use_fix_connectivities;
  static constexpr size_t default_row_batch_size = 4096;
  static constexpr size_t default_col_batch_size = 16;
  cross_component_nn_i64_impl(handle,
                              connected_edges,
                              X,
                              color,
                              static_cast<int64_t>(m),
                              static_cast<int64_t>(n),
                              const_cast<float*>(core_dists),
                              static_cast<int64_t>(std::min(m, default_row_batch_size)),
                              static_cast<int64_t>(std::min(n, default_col_batch_size)));
}

void build_host_connecting_edges_i64(raft::resources const& handle,
                                     raft::host_matrix_view<const float, int64_t> X,
                                     size_t m,
                                     size_t n,
                                     int64_t* color,
                                     const float* core_dists,
                                     cuvs::distance::DistanceType metric,
                                     rmm::device_uvector<int64_t>& sym_rows,
                                     rmm::device_uvector<int64_t>& sym_cols,
                                     rmm::device_uvector<float>& sym_vals)
{
  auto stream = raft::resource::get_cuda_stream(handle);

  rmm::device_uvector<int64_t> d_color_remapped(m, stream);
  const int n_components = make_monotonic_i64(d_color_remapped.data(), color, m, stream.get());

  if (n_components <= 1) {
    sym_rows.resize(0, stream);
    sym_cols.resize(0, stream);
    sym_vals.resize(0, stream);
    return;
  }

  std::vector<int64_t> h_color(m);
  raft::update_host(h_color.data(), d_color_remapped.data(), m, stream);
  raft::resource::sync_stream(handle, stream);

  std::unordered_map<int64_t, std::vector<int64_t>> component_map;
  for (int64_t i = 0; i < static_cast<int64_t>(m); ++i) {
    component_map[h_color[i]].push_back(i);
  }

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<> dis;

  const size_t new_nnz = static_cast<size_t>(n_components - 1);
  std::vector<int64_t> host_u_indices;
  std::vector<int64_t> host_v_indices;
  host_u_indices.reserve(new_nnz);
  host_v_indices.reserve(new_nnz);

  for (int i = 1; i < n_components; ++i) {
    const auto& nodes_a = component_map[i - 1];
    const auto& nodes_b = component_map[i];

    dis.param(std::uniform_int_distribution<>::param_type(0, static_cast<int>(nodes_a.size() - 1)));
    const int64_t u = nodes_a[dis(gen)];

    dis.param(std::uniform_int_distribution<>::param_type(0, static_cast<int>(nodes_b.size() - 1)));
    const int64_t v = nodes_b[dis(gen)];

    host_u_indices.push_back(u);
    host_v_indices.push_back(v);
  }

  std::vector<float> h_data_u(new_nnz * n);
  std::vector<float> h_data_v(new_nnz * n);
  const float* h_X = X.data_handle();
  for (size_t i = 0; i < new_nnz; ++i) {
    std::memcpy(
      h_data_u.data() + i * n, h_X + static_cast<size_t>(host_u_indices[i]) * n, n * sizeof(float));
    std::memcpy(
      h_data_v.data() + i * n, h_X + static_cast<size_t>(host_v_indices[i]) * n, n * sizeof(float));
  }

  auto data_u = raft::make_device_matrix<float, int64_t>(handle, new_nnz, n);
  auto data_v = raft::make_device_matrix<float, int64_t>(handle, new_nnz, n);
  raft::update_device(data_u.data_handle(), h_data_u.data(), new_nnz * n, stream);
  raft::update_device(data_v.data_handle(), h_data_v.data(), new_nnz * n, stream);

  auto pairwise_dist = raft::make_device_matrix<float, int64_t>(handle, new_nnz, new_nnz);
  cuvs::distance::pairwise_distance(handle,
                                    raft::make_const_mdspan(data_u.view()),
                                    raft::make_const_mdspan(data_v.view()),
                                    pairwise_dist.view(),
                                    metric);

  rmm::device_uvector<float> pairwise_dist_vec(new_nnz, stream);
  rmm::device_uvector<int64_t> device_u_indices(core_dists != nullptr ? new_nnz : 0, stream);
  rmm::device_uvector<int64_t> device_v_indices(core_dists != nullptr ? new_nnz : 0, stream);
  if (core_dists != nullptr) {
    raft::update_device(device_u_indices.data(), host_u_indices.data(), new_nnz, stream);
    raft::update_device(device_v_indices.data(), host_v_indices.data(), new_nnz, stream);
  }

  extract_diagonal_and_apply_mr_i64(pairwise_dist_vec.data(),
                                    pairwise_dist.data_handle(),
                                    new_nnz,
                                    core_dists,
                                    core_dists != nullptr ? device_u_indices.data() : nullptr,
                                    core_dists != nullptr ? device_v_indices.data() : nullptr,
                                    stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  std::vector<float> host_dists(new_nnz);
  raft::update_host(host_dists.data(), pairwise_dist_vec.data(), new_nnz, stream);
  raft::resource::sync_stream(handle, stream);

  const size_t sym_nnz = 2 * new_nnz;
  std::vector<std::tuple<int64_t, int64_t, float>> sym_edges;
  sym_edges.reserve(sym_nnz);
  for (size_t i = 0; i < new_nnz; ++i) {
    sym_edges.emplace_back(host_u_indices[i], host_v_indices[i], host_dists[i]);
    sym_edges.emplace_back(host_v_indices[i], host_u_indices[i], host_dists[i]);
  }
  std::sort(sym_edges.begin(), sym_edges.end(), [](auto const& a, auto const& b) {
    return std::get<0>(a) < std::get<0>(b);
  });

  std::vector<int64_t> h_sym_rows(sym_nnz);
  std::vector<int64_t> h_sym_cols(sym_nnz);
  std::vector<float> h_sym_vals(sym_nnz);
  for (size_t i = 0; i < sym_nnz; ++i) {
    h_sym_rows[i] = std::get<0>(sym_edges[i]);
    h_sym_cols[i] = std::get<1>(sym_edges[i]);
    h_sym_vals[i] = std::get<2>(sym_edges[i]);
  }

  sym_rows.resize(sym_nnz, stream);
  sym_cols.resize(sym_nnz, stream);
  sym_vals.resize(sym_nnz, stream);
  raft::update_device(sym_rows.data(), h_sym_rows.data(), sym_nnz, stream);
  raft::update_device(sym_cols.data(), h_sym_cols.data(), sym_nnz, stream);
  raft::update_device(sym_vals.data(), h_sym_vals.data(), sym_nnz, stream);
  raft::resource::sync_stream(handle, stream);
}

void sort_mst_edges_i64(
  raft::resources const& handle, int64_t* src, int64_t* dst, float* weights, size_t n_edges)
{
  if (n_edges <= 1) return;
  auto stream = raft::resource::get_cuda_stream(handle);
  rmm::device_uvector<SingleLinkageEdge> edges(n_edges, stream);
  pack_mst_edges_i64(src, dst, weights, n_edges, edges.data(), stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  merge_sort_edges_i64(edges.data(), n_edges, /*mode=*/1, stream.get());

  unpack_mst_edges_i64(edges.data(), src, dst, weights, n_edges, stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void build_knn_graph_symmetrized_i64(raft::resources const& handle,
                                     const float* X,
                                     int64_t m,
                                     int64_t n,
                                     cuvs::distance::DistanceType metric,
                                     raft::sparse::COO<float, int64_t>& out,
                                     int c)
{
  auto stream            = raft::resource::get_cuda_stream(handle);
  const int64_t k_signed = std::min<int64_t>(
    m,
    std::max<int64_t>(2, static_cast<int64_t>(std::floor(std::log2(static_cast<double>(m)))) + c));
  const size_t k   = static_cast<size_t>(k_signed);
  const size_t nnz = static_cast<size_t>(m) * k;

  rmm::device_uvector<int64_t> rows(nnz, stream);
  rmm::device_uvector<int64_t> indices(nnz, stream);
  rmm::device_uvector<float> data(nnz, stream);

  fill_coo_rows_div_k_i64(rows.data(), nnz, k, stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  cuvs::neighbors::all_neighbors::all_neighbors_params params;
  params.metric = metric;

  cuvs::neighbors::graph_build_params::brute_force_params bf_params;
  bf_params.build_params.metric = metric;
  params.graph_build_params     = bf_params;
  params.n_clusters             = 1;
  params.overlap_factor         = 1;

  auto indices_view   = raft::make_device_matrix_view<int64_t, int64_t>(indices.data(), m, k);
  auto distances_view = raft::make_device_matrix_view<float, int64_t>(data.data(), m, k);
  cuvs::neighbors::all_neighbors::build(
    handle,
    params,
    raft::make_device_matrix_view<const float, int64_t>(X, m, n),
    indices_view,
    distances_view);

  symmetrize_coo_i64(
    handle, rows.data(), indices.data(), data.data(), m, static_cast<int64_t>(k), nnz, out);

  self_loop_max_i64(out.rows(), out.cols(), out.vals(), out.nnz, stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

}  // namespace cuvs::cluster::agglomerative::detail

namespace cuvs::cluster::agglomerative::helpers {

void build_linkage(
  raft::resources const& handle,
  raft::device_matrix_view<const float, int64_t, raft::row_major> X,
  std::variant<linkage_graph_params::distance_params,
               linkage_graph_params::mutual_reachability_params> linkage_graph_params,
  cuvs::distance::DistanceType metric,
  raft::device_coo_matrix_view<float, int64_t, int64_t, size_t> out_mst,
  raft::device_matrix_view<int64_t, int64_t> out_dendrogram,
  raft::device_vector_view<float, int64_t> out_distances,
  raft::device_vector_view<int64_t, int64_t> out_sizes,
  std::optional<raft::device_vector_view<float, int64_t>> core_dists)
{
  if (std::holds_alternative<linkage_graph_params::mutual_reachability_params>(
        linkage_graph_params)) {
    RAFT_EXPECTS(core_dists.has_value(),
                 "core distances must be pre-allocated to build the linkage with mutual "
                 "reachability distances");
    auto core_dists_mdspan = core_dists.value();
    RAFT_EXPECTS(core_dists_mdspan.extent(0) == X.extent(0),
                 "core_dists doesn't have expected size");
    auto mr_params =
      std::get<linkage_graph_params::mutual_reachability_params>(linkage_graph_params);

    const size_t m = static_cast<size_t>(X.extent(0));
    const size_t n = static_cast<size_t>(X.extent(1));
    auto inds      = raft::make_device_matrix<int64_t, int64_t>(handle, m, mr_params.min_samples);
    auto dists     = raft::make_device_matrix<float, int64_t>(handle, m, mr_params.min_samples);

    auto all_neighbors_p = mr_params.all_neighbors_params;
    if (all_neighbors_p.metric != metric) {
      RAFT_LOG_WARN("Setting all neighbors metric to given metric for build_mr_linkage");
      all_neighbors_p.metric = metric;
    }
    cuvs::neighbors::all_neighbors::build(
      handle, all_neighbors_p, X, inds.view(), dists.view(), core_dists_mdspan, mr_params.alpha);

    detail::build_mr_linkage_from_knn_i64(handle,
                                          X.data_handle(),
                                          m,
                                          n,
                                          /*data_on_device=*/true,
                                          mr_params.min_samples,
                                          metric,
                                          std::move(inds),
                                          std::move(dists),
                                          core_dists_mdspan,
                                          out_mst,
                                          out_dendrogram,
                                          out_distances,
                                          out_sizes);
  } else {
    auto dist_params = std::get<linkage_graph_params::distance_params>(linkage_graph_params);
    detail::build_dist_mst_i64(handle, X, dist_params.dist_type, dist_params.c, metric, out_mst);

    int64_t n_edges = X.extent(0) - 1;
    auto mst_sv     = out_mst.structure_view();
    build_dendrogram(
      handle,
      raft::make_device_vector_view<const int64_t, int64_t>(mst_sv.get_rows().data(), n_edges),
      raft::make_device_vector_view<const int64_t, int64_t>(mst_sv.get_cols().data(), n_edges),
      raft::make_device_vector_view<const float, int64_t>(out_mst.get_elements().data(), n_edges),
      out_dendrogram,
      out_distances,
      out_sizes);
  }
}

void build_linkage(
  raft::resources const& handle,
  raft::host_matrix_view<const float, int64_t, raft::row_major> X,
  std::variant<linkage_graph_params::distance_params,
               linkage_graph_params::mutual_reachability_params> linkage_graph_params,
  cuvs::distance::DistanceType metric,
  raft::device_coo_matrix_view<float, int64_t, int64_t, size_t> out_mst,
  raft::device_matrix_view<int64_t, int64_t> out_dendrogram,
  raft::device_vector_view<float, int64_t> out_distances,
  raft::device_vector_view<int64_t, int64_t> out_sizes,
  std::optional<raft::device_vector_view<float, int64_t>> core_dists)
{
  if (std::holds_alternative<linkage_graph_params::mutual_reachability_params>(
        linkage_graph_params)) {
    RAFT_EXPECTS(core_dists.has_value(),
                 "core distances must be pre-allocated to build the linkage with mutual "
                 "reachability distances");
    auto core_dists_mdspan = core_dists.value();
    RAFT_EXPECTS(core_dists_mdspan.extent(0) == X.extent(0),
                 "core_dists doesn't have expected size");
    auto mr_params =
      std::get<linkage_graph_params::mutual_reachability_params>(linkage_graph_params);

    const size_t m = static_cast<size_t>(X.extent(0));
    const size_t n = static_cast<size_t>(X.extent(1));
    auto inds      = raft::make_device_matrix<int64_t, int64_t>(handle, m, mr_params.min_samples);
    auto dists     = raft::make_device_matrix<float, int64_t>(handle, m, mr_params.min_samples);

    auto all_neighbors_p = mr_params.all_neighbors_params;
    if (all_neighbors_p.metric != metric) {
      RAFT_LOG_WARN("Setting all neighbors metric to given metric for build_mr_linkage");
      all_neighbors_p.metric = metric;
    }
    cuvs::neighbors::all_neighbors::build(
      handle, all_neighbors_p, X, inds.view(), dists.view(), core_dists_mdspan, mr_params.alpha);

    detail::build_mr_linkage_from_knn_i64(handle,
                                          X.data_handle(),
                                          m,
                                          n,
                                          /*data_on_device=*/false,
                                          mr_params.min_samples,
                                          metric,
                                          std::move(inds),
                                          std::move(dists),
                                          core_dists_mdspan,
                                          out_mst,
                                          out_dendrogram,
                                          out_distances,
                                          out_sizes);
  } else {
    RAFT_FAIL("data must be on device memory to build linkage with distance params");
  }
}

}  // namespace cuvs::cluster::agglomerative::helpers

namespace cuvs::cluster::spectral {

#define CUVS_INST_SPECTRAL(DataT)                                                         \
  void fit_predict(raft::resources const& handle,                                         \
                   params config,                                                         \
                   raft::device_coo_matrix_view<DataT, int, int, int> connectivity_graph, \
                   raft::device_vector_view<int, int> labels)                             \
  {                                                                                       \
    detail::fit_predict<DataT>(handle, config, connectivity_graph, labels);               \
  }

CUVS_INST_SPECTRAL(float);
CUVS_INST_SPECTRAL(double);

#undef CUVS_INST_SPECTRAL

void fit_predict(raft::resources const& handle,
                 params config,
                 raft::device_matrix_view<float, int, raft::row_major> dataset,
                 raft::device_vector_view<int, int> labels)
{
  detail::fit_predict(handle, config, dataset, labels);
}

}  // namespace cuvs::cluster::spectral

namespace cuvs::cluster::kmeans::detail {

namespace {

void* reserve_aligned_workspace(rmm::device_uvector<char>& workspace,
                                std::size_t prefix_bytes,
                                std::size_t workspace_bytes,
                                std::size_t alignment,
                                cuda::stream_ref stream)
{
  RAFT_EXPECTS(alignment > 0, "top_1_nn workspace alignment must be positive");
  const auto required_bytes =
    prefix_bytes + (workspace_bytes == 0 ? std::size_t{0} : workspace_bytes + alignment - 1);
  if (workspace.size() < required_bytes) { workspace.resize(required_bytes, stream); }
  if (workspace_bytes == 0) { return nullptr; }
  const auto candidate = reinterpret_cast<std::uintptr_t>(workspace.data() + prefix_bytes);
  const auto aligned   = (candidate + alignment - 1) / alignment * alignment;
  return reinterpret_cast<void*>(aligned);
}

void compute_tf32_norms(raft::resources const& handle,
                        const float* matrix,
                        float* norms,
                        std::int64_t rows,
                        std::int64_t cols,
                        bool take_sqrt)
{
  if (raft::resource::get_dry_run_flag(handle) || rows <= 0) { return; }
  auto stream = raft::resource::get_cuda_stream(handle);
  launch_fp32_tf32_norms(matrix, nullptr, norms, rows, cols, take_sqrt, false, stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename DataT, typename IndexT>
MinClusterAndDistanceResult<DataT, IndexT> make_native_result(
  const cuvs::distance::detail::Top1nnPlan<IndexT>& plan,
  IndexT size,
  rmm::device_uvector<char>& output_storage,
  cuda::stream_ref stream)
{
  auto* storage =
    reserve_aligned_workspace(output_storage, 0, plan.output_bytes, plan.output_alignment, stream);
  return cuvs::distance::bind_top_1_nn_result_view<DataT>(plan, size, storage, plan.output_bytes);
}

template <typename DataT, typename IndexT>
void fill_kvp_initial(raft::KeyValuePair<IndexT, DataT>* dst, std::size_t n, cudaStream_t stream)
{
  using KVP = raft::KeyValuePair<IndexT, DataT>;
  struct ExpectedPod {
    IndexT key;
    DataT value;
  };
  static_assert(sizeof(KVP) == sizeof(ExpectedPod));
  static_assert(offsetof(KVP, key) == offsetof(ExpectedPod, key));
  static_assert(offsetof(KVP, value) == offsetof(ExpectedPod, value));

  const DataT max_val = std::numeric_limits<DataT>::max();
  if constexpr (std::is_same_v<DataT, float> && std::is_same_v<IndexT, int>) {
    fill_kvp_f32_i32(dst, 0, max_val, n, stream);
  } else if constexpr (std::is_same_v<DataT, float> && std::is_same_v<IndexT, int64_t>) {
    fill_kvp_f32_i64(dst, 0, max_val, n, stream);
  } else if constexpr (std::is_same_v<DataT, double> && std::is_same_v<IndexT, int>) {
    fill_kvp_f64_i32(dst, 0, max_val, n, stream);
  } else {
    fill_kvp_f64_i64(dst, 0, max_val, n, stream);
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename DataT, typename IndexT>
void rowwise_argmin_update(raft::KeyValuePair<IndexT, DataT>* kvp_out,
                           const DataT* dists,
                           IndexT ns,
                           IndexT nc,
                           IndexT c_offset,
                           cudaStream_t stream)
{
  if constexpr (std::is_same_v<DataT, float> && std::is_same_v<IndexT, int>) {
    rowwise_argmin_update_f32_i32(kvp_out, dists, ns, nc, c_offset, stream);
  } else if constexpr (std::is_same_v<DataT, float> && std::is_same_v<IndexT, int64_t>) {
    rowwise_argmin_update_f32_i64(kvp_out, dists, ns, nc, c_offset, stream);
  } else if constexpr (std::is_same_v<DataT, double> && std::is_same_v<IndexT, int>) {
    rowwise_argmin_update_f64_i32(kvp_out, dists, ns, nc, c_offset, stream);
  } else {
    rowwise_argmin_update_f64_i64(kvp_out, dists, ns, nc, c_offset, stream);
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

}  // namespace

template <typename IndexT>
void compute_fp32_tf32_norms(raft::resources const& handle,
                             raft::device_matrix_view<const float, IndexT> input,
                             raft::device_vector_view<float, IndexT> fp32_norms,
                             raft::device_vector_view<float, IndexT> tf32_norms,
                             bool take_sqrt)
{
  RAFT_EXPECTS(fp32_norms.extent(0) == input.extent(0),
               "FP32 norm output must have one element per input row");
  RAFT_EXPECTS(tf32_norms.extent(0) == input.extent(0),
               "TF32 norm output must have one element per input row");
  if (input.extent(0) == 0 || raft::resource::get_dry_run_flag(handle)) { return; }

  auto stream = raft::resource::get_cuda_stream(handle);
  launch_fp32_tf32_norms(input.data_handle(),
                         fp32_norms.data_handle(),
                         tf32_norms.data_handle(),
                         static_cast<int64_t>(input.extent(0)),
                         static_cast<int64_t>(input.extent(1)),
                         take_sqrt,
                         true,
                         stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template void compute_fp32_tf32_norms<int>(raft::resources const&,
                                           raft::device_matrix_view<const float, int>,
                                           raft::device_vector_view<float, int>,
                                           raft::device_vector_view<float, int>,
                                           bool);
template void compute_fp32_tf32_norms<int64_t>(raft::resources const&,
                                               raft::device_matrix_view<const float, int64_t>,
                                               raft::device_vector_view<float, int64_t>,
                                               raft::device_vector_view<float, int64_t>,
                                               bool);

// Calculates the nearest centroid and distance for every sample using the requested backend.
template <typename DataT, typename IndexT>
MinClusterAndDistanceResult<DataT, IndexT> minClusterAndDistanceCompute(
  raft::resources const& handle,
  raft::device_matrix_view<const DataT, IndexT> X,
  raft::device_matrix_view<const DataT, IndexT> centroids,
  rmm::device_uvector<char>& output_storage,
  raft::device_vector_view<const DataT, IndexT> L2NormX,
  rmm::device_uvector<DataT>& L2NormBuf_OR_DistBuf,
  cuvs::distance::DistanceType metric,
  int batch_samples,
  int batch_centroids,
  rmm::device_uvector<char>& workspace,
  std::optional<raft::device_vector_view<const DataT, IndexT>> Tf32NormX,
  cuvs::distance::detail::Top1nnBackend backend,
  const cuvs::distance::detail::top_1_nn_cagra_index* ann_index,
  bool need_compute_distance)
{
  auto stream       = raft::resource::get_cuda_stream(handle);
  auto n_samples    = X.extent(0);
  auto n_features   = X.extent(1);
  auto n_clusters   = centroids.extent(0);
  const bool is_1nn = metric == cuvs::distance::DistanceType::L2Expanded ||
                      metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
                      metric == cuvs::distance::DistanceType::CosineExpanded;
  cuvs::distance::detail::Top1nnPlan<IndexT> plan{};

  if (is_1nn) {
    cuvs::distance::detail::Top1nnTuning tuning{};
    tuning.unfused.row_tile = static_cast<std::size_t>(std::min(
      getDataBatchSize(batch_samples, n_samples), static_cast<IndexT>(tuning.unfused.row_tile)));
    tuning.unfused.candidate_tile =
      static_cast<std::size_t>(std::min(getCentroidsBatchSize(batch_centroids, n_clusters),
                                        static_cast<IndexT>(tuning.unfused.candidate_tile)));
    tuning.cagra.index = ann_index;
    plan               = cuvs::distance::probe_top_1_nn(handle,
                                          X.data_handle(),
                                          centroids.data_handle(),
                                          n_samples,
                                          n_clusters,
                                          n_features,
                                          tuning,
                                          metric,
                                          backend);
    RAFT_EXPECTS(plan.available, "Requested top_1_nn backend is unavailable for KMeans assignment");

    using cuvs::distance::detail::Top1nnNormPolicy;
    RAFT_EXPECTS(L2NormX.extent(0) == 0 || L2NormX.extent(0) == n_samples,
                 "FP32 norms must be empty or have one element per input row");
    const auto norm_policy          = plan.norm_policy;
    const bool take_sqrt            = metric == cuvs::distance::DistanceType::CosineExpanded;
    const bool need_compute_x_norms = norm_policy == Top1nnNormPolicy::Tf32 ? !Tf32NormX.has_value()
                                      : norm_policy == Top1nnNormPolicy::Native
                                        ? L2NormX.extent(0) == 0
                                        : false;
    const bool need_y_norms         = norm_policy != Top1nnNormPolicy::None;
    const auto alignment            = std::max<std::size_t>(
      {std::size_t{256}, plan.output_alignment, plan.workspace_alignment, plan.norm_alignment});
    const auto workspace_offset = raft::round_up_safe(plan.output_bytes, alignment);
    const auto x_norm_offset =
      raft::round_up_safe(workspace_offset + plan.workspace_bytes, alignment);
    const auto y_norm_offset = raft::round_up_safe(
      x_norm_offset +
        (need_compute_x_norms ? sizeof(DataT) * static_cast<std::size_t>(n_samples) : 0),
      alignment);
    const auto storage_bytes =
      y_norm_offset + (need_y_norms ? sizeof(DataT) * static_cast<std::size_t>(n_clusters) : 0);
    auto* storage = static_cast<char*>(
      reserve_aligned_workspace(output_storage, 0, storage_bytes, alignment, stream));
    void* backend_workspace = plan.workspace_bytes == 0 ? nullptr : storage + workspace_offset;

    auto* computed_x_norm = reinterpret_cast<DataT*>(storage + x_norm_offset);
    const DataT* x_norm   = need_compute_x_norms ? computed_x_norm : L2NormX.data_handle();
    DataT* y_norm = need_y_norms ? reinterpret_cast<DataT*>(storage + y_norm_offset) : nullptr;
    switch (norm_policy) {
      case Top1nnNormPolicy::Tf32:
        if constexpr (std::is_same_v<DataT, float>) {
          if (need_compute_x_norms && !need_compute_distance) {
            if (!raft::resource::get_dry_run_flag(handle) && n_samples > 0) {
              RAFT_CUDA_TRY(cudaMemsetAsync(computed_x_norm,
                                            0,
                                            static_cast<std::size_t>(n_samples) * sizeof(DataT),
                                            stream.get()));
            }
          } else if (need_compute_x_norms) {
            compute_tf32_norms(
              handle, X.data_handle(), computed_x_norm, n_samples, n_features, take_sqrt);
          } else {
            RAFT_EXPECTS(Tf32NormX->extent(0) == n_samples,
                         "Cached TF32 norms must have one element per input row");
            x_norm = Tf32NormX->data_handle();
          }
          compute_tf32_norms(
            handle, centroids.data_handle(), y_norm, n_clusters, n_features, take_sqrt);
        }
        break;
      case Top1nnNormPolicy::Native: {
        auto native_norms = [&](raft::device_matrix_view<const DataT, IndexT> matrix, DataT* out) {
          cuvs::core::detail::row_l2_norm(handle,
                                          matrix.data_handle(),
                                          out,
                                          static_cast<int64_t>(matrix.extent(0)),
                                          static_cast<int64_t>(matrix.extent(1)),
                                          take_sqrt);
        };
        if (need_compute_x_norms) { native_norms(X, computed_x_norm); }
        native_norms(centroids, y_norm);
        break;
      }
      case Top1nnNormPolicy::None: break;
    }

    auto result =
      cuvs::distance::bind_top_1_nn_result_view<DataT>(plan, n_samples, storage, plan.output_bytes);

    bool init_out_buffer = true;
    if (plan.output_layout == cuvs::distance::detail::Top1nnOutputLayout::KeyValuePair) {
      if (!raft::resource::get_dry_run_flag(handle)) {
        fill_kvp_initial<DataT, IndexT>(
          result.key_values(), static_cast<std::size_t>(n_samples), stream.get());
      }
      init_out_buffer = false;
    }

    auto launch = [&](auto output) {
      cuvs::distance::top_1_nn<DataT, IndexT>(handle,
                                              output,
                                              X.data_handle(),
                                              centroids.data_handle(),
                                              x_norm,
                                              y_norm,
                                              n_samples,
                                              n_clusters,
                                              n_features,
                                              tuning,
                                              backend_workspace,
                                              plan.workspace_bytes,
                                              metric != cuvs::distance::DistanceType::L2Expanded,
                                              init_out_buffer,
                                              true,
                                              metric,
                                              0.0f,
                                              plan);
    };
    if constexpr (std::is_same_v<DataT, float>) {
      result.visit_native(
        [&](IndexT* indices, DataT* distances) {
          launch(cuvs::distance::Top1nnOutput<IndexT, DataT>{indices, distances});
        },
        [&](raft::KeyValuePair<IndexT, DataT>* key_values) { launch(key_values); });
    } else {
      RAFT_EXPECTS(result.key_values() != nullptr, "KMeans assignment requires KVP output");
      launch(result.key_values());
    }
    return result;
  }

  using KeyValueT = raft::KeyValuePair<IndexT, DataT>;
  RAFT_EXPECTS(n_samples >= 0, "KMeans sample count must not be negative");
  const auto output_size = static_cast<std::size_t>(n_samples);
  RAFT_EXPECTS(output_size <= std::numeric_limits<std::size_t>::max() / sizeof(KeyValueT),
               "KMeans assignment output size overflows size_t");
  plan.m                = n_samples;
  plan.output_layout    = cuvs::distance::detail::Top1nnOutputLayout::KeyValuePair;
  plan.output_alignment = alignof(KeyValueT);
  plan.output_bytes     = output_size * sizeof(KeyValueT);
  auto result        = make_native_result<DataT, IndexT>(plan, n_samples, output_storage, stream);
  auto* kvp_output   = result.key_values();
  auto dataBatchSize = getDataBatchSize(batch_samples, n_samples);
  auto centroidsBatchSize = getCentroidsBatchSize(batch_centroids, n_clusters);
  L2NormBuf_OR_DistBuf.resize(dataBatchSize * centroidsBatchSize, stream);
  auto pairwiseDistance = raft::make_device_matrix_view<DataT, IndexT>(
    L2NormBuf_OR_DistBuf.data(), dataBatchSize, centroidsBatchSize);
  fill_kvp_initial<DataT, IndexT>(kvp_output, output_size, stream.get());

  for (IndexT dIdx = 0; dIdx < n_samples; dIdx += dataBatchSize) {
    auto ns          = std::min(static_cast<IndexT>(dataBatchSize), n_samples - dIdx);
    auto datasetView = raft::make_device_matrix_view<const DataT, IndexT>(
      X.data_handle() + static_cast<std::size_t>(dIdx) * n_features, ns, n_features);
    for (IndexT cIdx = 0; cIdx < n_clusters; cIdx += centroidsBatchSize) {
      auto nc            = std::min(static_cast<IndexT>(centroidsBatchSize), n_clusters - cIdx);
      auto centroidsView = raft::make_device_matrix_view<const DataT, IndexT>(
        centroids.data_handle() + static_cast<std::size_t>(cIdx) * n_features, nc, n_features);
      auto pairwiseDistanceView =
        raft::make_device_matrix_view<DataT, IndexT>(pairwiseDistance.data_handle(), ns, nc);
      pairwise_distance_kmeans<DataT, IndexT>(
        handle, datasetView, centroidsView, pairwiseDistanceView, metric);
      rowwise_argmin_update<DataT, IndexT>(
        kvp_output + dIdx, pairwiseDistanceView.data_handle(), ns, nc, cIdx, stream.get());
    }
  }
  return result;
}

#define INSTANTIATE_MIN_CLUSTER_AND_DISTANCE(DataT, IndexT)                                        \
  template MinClusterAndDistanceResult<DataT, IndexT> minClusterAndDistanceCompute<DataT, IndexT>( \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    rmm::device_uvector<DataT>&,                                                                   \
    cuvs::distance::DistanceType,                                                                  \
    int,                                                                                           \
    int,                                                                                           \
    rmm::device_uvector<char>&,                                                                    \
    std::optional<raft::device_vector_view<const DataT, IndexT>>,                                  \
    cuvs::distance::detail::Top1nnBackend,                                                         \
    const cuvs::distance::detail::top_1_nn_cagra_index*,                                           \
    bool);

INSTANTIATE_MIN_CLUSTER_AND_DISTANCE(float, int64_t)
INSTANTIATE_MIN_CLUSTER_AND_DISTANCE(double, int64_t)
INSTANTIATE_MIN_CLUSTER_AND_DISTANCE(float, int)
INSTANTIATE_MIN_CLUSTER_AND_DISTANCE(double, int)

#undef INSTANTIATE_MIN_CLUSTER_AND_DISTANCE

template <typename DataT, typename IndexT>
void minClusterDistanceCompute(
  raft::resources const& handle,
  raft::device_matrix_view<const DataT, IndexT> X,
  raft::device_matrix_view<DataT, IndexT> centroids,
  raft::device_vector_view<DataT, IndexT> minClusterDistance,
  raft::device_vector_view<const DataT, IndexT> L2NormX,
  rmm::device_uvector<DataT>& L2NormBuf_OR_DistBuf,
  cuvs::distance::DistanceType metric,
  int batch_samples,
  int batch_centroids,
  rmm::device_uvector<char>& workspace,
  std::optional<raft::device_vector_view<const DataT, IndexT>> Tf32NormX,
  bool accurate_distances)
{
  auto stream       = raft::resource::get_cuda_stream(handle);
  auto n_samples    = X.extent(0);
  auto n_features   = X.extent(1);
  auto n_clusters   = centroids.extent(0);
  const bool is_1nn = metric == cuvs::distance::DistanceType::L2Expanded ||
                      metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
                      metric == cuvs::distance::DistanceType::CosineExpanded;

  if (is_1nn) {
    cuvs::distance::detail::Top1nnTuning tuning{};
    tuning.unfused.row_tile = static_cast<std::size_t>(std::min(
      getDataBatchSize(batch_samples, n_samples), static_cast<IndexT>(tuning.unfused.row_tile)));
    tuning.unfused.candidate_tile =
      static_cast<std::size_t>(std::min(getCentroidsBatchSize(batch_centroids, n_clusters),
                                        static_cast<IndexT>(tuning.unfused.candidate_tile)));
    const auto centroids_const = raft::make_device_matrix_view<const DataT, IndexT>(
      centroids.data_handle(), n_clusters, n_features);
    const auto plan = cuvs::distance::probe_top_1_nn(handle,
                                                     X.data_handle(),
                                                     centroids.data_handle(),
                                                     n_samples,
                                                     n_clusters,
                                                     n_features,
                                                     tuning,
                                                     metric,
                                                     cuvs::distance::detail::Top1nnBackend::Auto,
                                                     false,
                                                     accurate_distances);
    RAFT_EXPECTS(plan.available,
                 "Requested top_1_nn backend is unavailable for KMeans distance reduction");

    const DataT* x_norm  = L2NormX.data_handle();
    const DataT* y_norm  = nullptr;
    const bool take_sqrt = metric == cuvs::distance::DistanceType::CosineExpanded;
    if constexpr (std::is_same_v<DataT, float>) {
      if (plan.norm_policy == cuvs::distance::detail::Top1nnNormPolicy::Tf32) {
        if (Tf32NormX.has_value()) {
          RAFT_EXPECTS(Tf32NormX->extent(0) == n_samples,
                       "Cached TF32 norms must have one element per input row");
          x_norm = Tf32NormX->data_handle();
          L2NormBuf_OR_DistBuf.resize(n_clusters, stream);
          auto* y_norm_output = L2NormBuf_OR_DistBuf.data();
          y_norm              = y_norm_output;
          compute_tf32_norms(
            handle, centroids.data_handle(), y_norm_output, n_clusters, n_features, take_sqrt);
        } else {
          const auto x_norm_bytes = sizeof(DataT) * static_cast<std::size_t>(n_samples);
          const auto y_norm_bytes_offset =
            (x_norm_bytes + plan.norm_alignment - 1) / plan.norm_alignment * plan.norm_alignment;
          const auto y_norm_offset = y_norm_bytes_offset / sizeof(DataT);
          L2NormBuf_OR_DistBuf.resize(y_norm_offset + static_cast<std::size_t>(n_clusters), stream);
          x_norm = L2NormBuf_OR_DistBuf.data();
          y_norm = x_norm + y_norm_offset;
          compute_tf32_norms(
            handle, X.data_handle(), L2NormBuf_OR_DistBuf.data(), n_samples, n_features, take_sqrt);
          compute_tf32_norms(handle,
                             centroids.data_handle(),
                             L2NormBuf_OR_DistBuf.data() + y_norm_offset,
                             n_clusters,
                             n_features,
                             take_sqrt);
        }
      }
    }
    if (y_norm == nullptr) {
      L2NormBuf_OR_DistBuf.resize(n_clusters, stream);
      cuvs::core::detail::row_l2_norm(handle,
                                      centroids_const.data_handle(),
                                      L2NormBuf_OR_DistBuf.data(),
                                      static_cast<int64_t>(centroids_const.extent(0)),
                                      static_cast<int64_t>(centroids_const.extent(1)),
                                      take_sqrt);
      y_norm = L2NormBuf_OR_DistBuf.data();
    }

    auto* backend_workspace = reserve_aligned_workspace(
      workspace, 0, plan.workspace_bytes, plan.workspace_alignment, stream);

    auto launch = [&](auto output) {
      cuvs::distance::top_1_nn<DataT, IndexT>(handle,
                                              output,
                                              X.data_handle(),
                                              centroids.data_handle(),
                                              x_norm,
                                              y_norm,
                                              n_samples,
                                              n_clusters,
                                              n_features,
                                              tuning,
                                              backend_workspace,
                                              plan.workspace_bytes,
                                              metric != cuvs::distance::DistanceType::L2Expanded,
                                              true,
                                              true,
                                              metric,
                                              0.0f,
                                              plan);
    };
    if constexpr (std::is_same_v<DataT, float>) {
      if (plan.output_layout == cuvs::distance::detail::Top1nnOutputLayout::Separate) {
        launch(
          cuvs::distance::Top1nnOutput<IndexT, DataT>{nullptr, minClusterDistance.data_handle()});
      } else {
        launch(minClusterDistance.data_handle());
      }
    } else {
      launch(minClusterDistance.data_handle());
    }
    return;
  }

  auto dataBatchSize      = getDataBatchSize(batch_samples, n_samples);
  auto centroidsBatchSize = getCentroidsBatchSize(batch_centroids, n_clusters);
  L2NormBuf_OR_DistBuf.resize(dataBatchSize * centroidsBatchSize, stream);
  auto pairwiseDistance = raft::make_device_matrix_view<DataT, IndexT>(
    L2NormBuf_OR_DistBuf.data(), dataBatchSize, centroidsBatchSize);
  if constexpr (std::is_same_v<DataT, float>) {
    fill_value_f32(minClusterDistance.data_handle(),
                   std::numeric_limits<float>::max(),
                   static_cast<std::size_t>(n_samples),
                   stream.get());
  } else {
    fill_value_f64(minClusterDistance.data_handle(),
                   std::numeric_limits<double>::max(),
                   static_cast<std::size_t>(n_samples),
                   stream.get());
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  for (IndexT dIdx = 0; dIdx < n_samples; dIdx += dataBatchSize) {
    auto ns          = std::min(static_cast<IndexT>(dataBatchSize), n_samples - dIdx);
    auto datasetView = raft::make_device_matrix_view<const DataT, IndexT>(
      X.data_handle() + static_cast<std::size_t>(dIdx) * n_features, ns, n_features);
    for (IndexT cIdx = 0; cIdx < n_clusters; cIdx += centroidsBatchSize) {
      auto nc            = std::min(static_cast<IndexT>(centroidsBatchSize), n_clusters - cIdx);
      auto centroidsView = raft::make_device_matrix_view<const DataT, IndexT>(
        centroids.data_handle() + static_cast<std::size_t>(cIdx) * n_features, nc, n_features);
      auto pairwiseDistanceView =
        raft::make_device_matrix_view<DataT, IndexT>(pairwiseDistance.data_handle(), ns, nc);
      pairwise_distance_kmeans<DataT, IndexT>(
        handle, datasetView, centroidsView, pairwiseDistanceView, metric);
      if constexpr (std::is_same_v<DataT, float>) {
        rowwise_min_update_f32(minClusterDistance.data_handle() + dIdx,
                               pairwiseDistanceView.data_handle(),
                               static_cast<int64_t>(ns),
                               static_cast<int64_t>(nc),
                               stream.get());
      } else {
        rowwise_min_update_f64(minClusterDistance.data_handle() + dIdx,
                               pairwiseDistanceView.data_handle(),
                               static_cast<int64_t>(ns),
                               static_cast<int64_t>(nc),
                               stream.get());
      }
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
  }
}

#define INSTANTIATE_MIN_CLUSTER_DISTANCE(DataT, IndexT)           \
  template void minClusterDistanceCompute<DataT, IndexT>(         \
    raft::resources const& handle,                                \
    raft::device_matrix_view<const DataT, IndexT> X,              \
    raft::device_matrix_view<DataT, IndexT> centroids,            \
    raft::device_vector_view<DataT, IndexT> minClusterDistance,   \
    raft::device_vector_view<const DataT, IndexT> L2NormX,        \
    rmm::device_uvector<DataT>& L2NormBuf_OR_DistBuf,             \
    cuvs::distance::DistanceType metric,                          \
    int batch_samples,                                            \
    int batch_centroids,                                          \
    rmm::device_uvector<char>& workspace,                         \
    std::optional<raft::device_vector_view<const DataT, IndexT>>, \
    bool accurate_distances);

INSTANTIATE_MIN_CLUSTER_DISTANCE(float, int64_t)
INSTANTIATE_MIN_CLUSTER_DISTANCE(double, int64_t)
INSTANTIATE_MIN_CLUSTER_DISTANCE(float, int)
INSTANTIATE_MIN_CLUSTER_DISTANCE(double, int)

#undef INSTANTIATE_MIN_CLUSTER_DISTANCE

}  // namespace cuvs::cluster::kmeans::detail

#include <cluster/gmm.cuh>
#include <cuvs/cluster/gmm.hpp>

namespace cuvs::cluster::gmm {

#define DEFINE_GMM_API(data_t)                                                                \
  void fit(raft::resources const& handle,                                                     \
           const params& params,                                                              \
           raft::device_matrix_view<const data_t, int64_t> X,                                 \
           raft::device_vector_view<data_t, int64_t> weights,                                 \
           raft::device_matrix_view<data_t, int64_t> means,                                   \
           raft::device_vector_view<data_t, int64_t> covariances,                             \
           raft::device_vector_view<data_t, int64_t> precisions_chol,                         \
           raft::device_vector_view<data_t, int64_t> precisions,                              \
           raft::device_vector_view<int, int64_t> labels,                                     \
           raft::host_scalar_view<data_t> lower_bound,                                        \
           raft::host_scalar_view<int> n_iter,                                                \
           raft::host_scalar_view<bool> converged,                                            \
           bool warm_start)                                                                   \
  {                                                                                           \
    fit<data_t>(handle,                                                                       \
                params,                                                                       \
                X,                                                                            \
                weights,                                                                      \
                means,                                                                        \
                covariances,                                                                  \
                precisions_chol,                                                              \
                precisions,                                                                   \
                labels,                                                                       \
                lower_bound,                                                                  \
                n_iter,                                                                       \
                converged,                                                                    \
                warm_start);                                                                  \
  }                                                                                           \
                                                                                              \
  void predict(raft::resources const& handle,                                                 \
               const params& params,                                                          \
               raft::device_matrix_view<const data_t, int64_t> X,                             \
               raft::device_vector_view<const data_t, int64_t> weights,                       \
               raft::device_matrix_view<const data_t, int64_t> means,                         \
               raft::device_vector_view<const data_t, int64_t> precisions_chol,               \
               raft::device_vector_view<int, int64_t> labels)                                 \
  {                                                                                           \
    predict<data_t>(handle, params, X, weights, means, precisions_chol, labels);              \
  }                                                                                           \
                                                                                              \
  void predict_proba(raft::resources const& handle,                                           \
                     const params& params,                                                    \
                     raft::device_matrix_view<const data_t, int64_t> X,                       \
                     raft::device_vector_view<const data_t, int64_t> weights,                 \
                     raft::device_matrix_view<const data_t, int64_t> means,                   \
                     raft::device_vector_view<const data_t, int64_t> precisions_chol,         \
                     raft::device_matrix_view<data_t, int64_t> resp)                          \
  {                                                                                           \
    predict_proba<data_t>(handle, params, X, weights, means, precisions_chol, resp);          \
  }                                                                                           \
                                                                                              \
  void score_samples(raft::resources const& handle,                                           \
                     const params& params,                                                    \
                     raft::device_matrix_view<const data_t, int64_t> X,                       \
                     raft::device_vector_view<const data_t, int64_t> weights,                 \
                     raft::device_matrix_view<const data_t, int64_t> means,                   \
                     raft::device_vector_view<const data_t, int64_t> precisions_chol,         \
                     raft::device_vector_view<data_t, int64_t> log_prob_norm)                 \
  {                                                                                           \
    score_samples<data_t>(handle, params, X, weights, means, precisions_chol, log_prob_norm); \
  }

DEFINE_GMM_API(float)
DEFINE_GMM_API(double)

#undef DEFINE_GMM_API

}  // namespace cuvs::cluster::gmm

#include "detail/single_linkage_mst.hpp"
#include "single_linkage_connect_kernels.hpp"

#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>
#include <rmm/device_uvector.hpp>

#include <cstddef>
#include <cstdint>

namespace cuvs::cluster::agglomerative::detail {

void masked_l2_nn_connectivities_i64(raft::resources const& handle,
                                     const float* X_batch,
                                     const float* X_full,
                                     const float* x_norm_batch,
                                     const float* x_norm_full,
                                     const bool* adj,
                                     const int64_t* group_idxs,
                                     SingleLinkageKvp* kvp_out,
                                     int64_t rows_per_batch,
                                     int64_t n_rows,
                                     int64_t n_cols,
                                     int64_t n_components,
                                     float* core_dists)
{
  if (rows_per_batch <= 0) { return; }
  launch_masked_l2_nn_connectivities_i64(handle,
                                         X_batch,
                                         X_full,
                                         x_norm_batch,
                                         x_norm_full,
                                         adj,
                                         group_idxs,
                                         kvp_out,
                                         rows_per_batch,
                                         n_rows,
                                         n_cols,
                                         n_components,
                                         core_dists);
}

}  // namespace cuvs::cluster::agglomerative::detail
