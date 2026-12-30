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
#include "detail/kmeans_common.cuh"
#include "detail/kmeans_small_kernels.hpp"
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
