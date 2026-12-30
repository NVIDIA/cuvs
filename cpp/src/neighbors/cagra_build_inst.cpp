/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/core/cuda_fp16.hpp>

#include <cuvs/neighbors/cagra.hpp>
#include <neighbors/detail/cagra/cagra_build.cuh>

#include <memory>
#include <optional>
#include <type_traits>
#include <utility>
#include <variant>

namespace {

template <typename T>
using inst_device_padded_view_t = cuvs::neighbors::device_padded_dataset_view<T, int64_t>;
template <typename T>
using inst_device_standard_view_t = cuvs::neighbors::device_standard_dataset_view<T, int64_t>;
template <typename T>
using inst_host_padded_view_t = cuvs::neighbors::host_padded_dataset_view<T, int64_t>;
template <typename T>
using inst_host_standard_view_t = cuvs::neighbors::host_standard_dataset_view<T, int64_t>;
using inst_vpq_view_t           = cuvs::neighbors::device_vpq_dataset_view<half, int64_t>;
template <typename T>
using inst_bbq_view_t = cuvs::neighbors::device_bbq_dataset_view<T, int64_t>;

template <typename DatasetViewT>
auto build_impl(raft::resources const& res,
                const cuvs::neighbors::cagra::index_params& params,
                DatasetViewT const& dataset) -> cuvs::neighbors::cagra::cagra_index_t<DatasetViewT>
{
  using namespace cuvs::neighbors::cagra;
  using index_type = cagra_index_t<DatasetViewT>;
  using T          = typename index_type::value_type;
  using IdxT       = uint32_t;

  if constexpr (cuvs::neighbors::is_device_bbq_dataset_view_v<DatasetViewT>) {
    return detail::build_from_bbq_dataset<T, IdxT, DatasetViewT>(res, params, dataset);
  } else if constexpr (cuvs::neighbors::is_device_vpq_dataset_view_v<DatasetViewT>) {
    auto effective_params = params;
    if (std::holds_alternative<std::monostate>(effective_params.graph_build_params)) {
      effective_params.graph_build_params = graph_build_params::iterative_search_params{};
    }

    RAFT_EXPECTS(std::holds_alternative<graph_build_params::iterative_search_params>(
                   effective_params.graph_build_params),
                 "cagra::build: a VPQ dataset requires iterative_search_params graph construction");
    RAFT_EXPECTS(effective_params.metric == cuvs::distance::DistanceType::L2Expanded,
                 "cagra::build: a VPQ dataset supports only L2Expanded distance");
    RAFT_EXPECTS(dataset.n_rows() > 0, "cagra::build: VPQ dataset must not be empty");
    RAFT_EXPECTS(dataset.manifest_view().pq_bits() == 8,
                 "cagra::build: VPQ dataset requires pq_bits == 8, got %u",
                 dataset.manifest_view().pq_bits());
    auto const pq_len = dataset.manifest_view().pq_len();
    RAFT_EXPECTS(pq_len == 2 || pq_len == 4 || pq_len == 8,
                 "cagra::build: VPQ dataset requires pq_len in {2, 4, 8}, got %u",
                 pq_len);

    detail::check_graph_degree<T, IdxT>(effective_params.intermediate_graph_degree,
                                        effective_params.graph_degree,
                                        static_cast<size_t>(dataset.n_rows()));
    auto cagra_graph = detail::iterative_build_graph<T, IdxT>(res, effective_params, dataset);

    index_type idx(res, effective_params.metric);
    idx.update_graph(res, std::move(cagra_graph));
    if (effective_params.attach_dataset_on_build) {
      idx = cuvs::neighbors::cagra::update_dataset(res, std::move(idx), dataset);
    }
    return idx;
  } else if constexpr (cuvs::neighbors::is_dense_row_major_device_dataset_view_v<DatasetViewT>) {
    auto idx = detail::build_from_device_matrix<T, IdxT, DatasetViewT>(res, params, dataset);
    if (params.attach_dataset_on_build) {
      idx = cuvs::neighbors::cagra::update_dataset(res, std::move(idx), dataset);
    }
    return idx;
  } else {
    if (std::holds_alternative<graph_build_params::ace_params>(params.graph_build_params)) {
      return detail::build_ace<T, IdxT, DatasetViewT>(res, params, dataset);
    }
    return detail::build_from_host_matrix<T, IdxT, DatasetViewT>(res, params, dataset);
  }
}

template <typename T,
          typename IdxT,
          cuvs::neighbors::ann_dataset_view SrcDatasetViewT,
          cuvs::neighbors::ann_dataset_view DstDatasetViewT>
auto update_dataset_impl(raft::resources const& res,
                         cuvs::neighbors::cagra::index<T, IdxT, SrcDatasetViewT>&& cagra_index,
                         DstDatasetViewT dataset)
  -> cuvs::neighbors::cagra::index<T, IdxT, DstDatasetViewT>
{
  auto const graph_rows = static_cast<int64_t>(cagra_index.graph_size());
  if (dataset.n_rows() != graph_rows) {
    RAFT_LOG_WARN("The new dataset row count (%ld) does not match the graph row count (%ld)",
                  static_cast<long>(dataset.n_rows()),
                  static_cast<long>(graph_rows));
  }
  if (dataset.dim() != cagra_index.dim()) {
    RAFT_LOG_WARN("The new dataset dimension (%u) does not match the index dimension (%u)",
                  static_cast<unsigned>(dataset.dim()),
                  static_cast<unsigned>(cagra_index.dim()));
  }

  return cuvs::neighbors::cagra::index<T, IdxT, DstDatasetViewT>(
    res, std::move(cagra_index), dataset);
}

}  // namespace

namespace cuvs::neighbors::cagra {

#define CUVS_INST_CAGRA_BUILD_VIEW(DatasetViewT)                  \
  auto build(raft::resources const& res,                          \
             const cuvs::neighbors::cagra::index_params& params,  \
             DatasetViewT dataset) -> cagra_index_t<DatasetViewT> \
  {                                                               \
    return build_impl<DatasetViewT>(res, params, dataset);        \
  }

#define CUVS_INST_CAGRA_BUILD_WITH_QUERY(DatasetViewT)                                        \
  auto build(raft::resources const& res,                                                      \
             const cuvs::neighbors::cagra::index_params& params,                              \
             DatasetViewT dataset,                                                            \
             std::optional<DatasetViewT> dataset_query) -> cagra_index_t<DatasetViewT>        \
  {                                                                                           \
    using index_type = cagra_index_t<DatasetViewT>;                                           \
    return detail::build_from_bbq_dataset<typename index_type::value_type,                    \
                                          uint32_t,                                           \
                                          DatasetViewT>(res, params, dataset, dataset_query); \
  }

#define CUVS_INST_CAGRA_UPDATE_DATASET(T, IdxT, SrcDatasetViewT, DstDatasetViewT) \
  auto update_dataset(raft::resources const& res,                                 \
                      index<T, IdxT, SrcDatasetViewT>&& cagra_index,              \
                      DstDatasetViewT dataset) -> index<T, IdxT, DstDatasetViewT> \
  {                                                                               \
    return update_dataset_impl<T, IdxT, SrcDatasetViewT, DstDatasetViewT>(        \
      res, std::move(cagra_index), dataset);                                      \
  }

#define CUVS_INST_CAGRA_BUILD_DTYPE(DataT, IdxT)                                                  \
  extern template void                                                                            \
  index<DataT, uint32_t, inst_device_padded_view_t<DataT>>::compute_dataset_norms_(               \
    raft::resources const&);                                                                      \
  extern template void                                                                            \
  index<DataT, uint32_t, inst_device_standard_view_t<DataT>>::compute_dataset_norms_(             \
    raft::resources const&);                                                                      \
  extern template void                                                                            \
  index<DataT, uint32_t, inst_host_padded_view_t<DataT>>::compute_dataset_norms_(                 \
    raft::resources const&);                                                                      \
  extern template void                                                                            \
  index<DataT, uint32_t, inst_host_standard_view_t<DataT>>::compute_dataset_norms_(               \
    raft::resources const&);                                                                      \
  extern template void index<DataT, uint32_t, inst_bbq_view_t<DataT>>::compute_dataset_norms_(    \
    raft::resources const&);                                                                      \
                                                                                                  \
  namespace detail {                                                                              \
  extern template void search_main<DataT,                                                         \
                                   IdxT,                                                          \
                                   cuvs::neighbors::filtering::none_sample_filter,                \
                                   IdxT,                                                          \
                                   float,                                                         \
                                   inst_device_padded_view_t<DataT>>(                             \
    raft::resources const&,                                                                       \
    search_params,                                                                                \
    const index<DataT, IdxT, inst_device_padded_view_t<DataT>>&,                                  \
    raft::device_matrix_view<const DataT, int64_t, raft::row_major>,                              \
    raft::device_matrix_view<IdxT, int64_t, raft::row_major>,                                     \
    raft::device_matrix_view<float, int64_t, raft::row_major>,                                    \
    cuvs::neighbors::filtering::none_sample_filter);                                              \
  extern template void search_main<DataT,                                                         \
                                   IdxT,                                                          \
                                   cuvs::neighbors::filtering::none_sample_filter,                \
                                   IdxT,                                                          \
                                   float,                                                         \
                                   inst_vpq_view_t>(                                              \
    raft::resources const&,                                                                       \
    search_params,                                                                                \
    const index<DataT, IdxT, inst_vpq_view_t>&,                                                   \
    raft::device_matrix_view<const DataT, int64_t, raft::row_major>,                              \
    raft::device_matrix_view<IdxT, int64_t, raft::row_major>,                                     \
    raft::device_matrix_view<float, int64_t, raft::row_major>,                                    \
    cuvs::neighbors::filtering::none_sample_filter);                                              \
                                                                                                  \
  template auto build_from_device_matrix<DataT, IdxT, inst_device_padded_view_t<DataT>>(          \
    raft::resources const&, const index_params&, inst_device_padded_view_t<DataT> const&)         \
    -> index<DataT, IdxT, inst_device_padded_view_t<DataT>>;                                      \
  } /* namespace detail */                                                                        \
                                                                                                  \
  void build_knn_graph(raft::resources const& handle,                                             \
                       raft::host_matrix_view<const DataT, int64_t, raft::row_major> dataset,     \
                       raft::host_matrix_view<IdxT, int64_t, raft::row_major> knn_graph,          \
                       cuvs::neighbors::cagra::graph_build_params::ivf_pq_params params)          \
  {                                                                                               \
    using internal_IdxT     = typename std::make_unsigned<IdxT>::type;                            \
    auto knn_graph_internal = raft::make_host_matrix_view<internal_IdxT, int64_t>(                \
      reinterpret_cast<internal_IdxT*>(knn_graph.data_handle()),                                  \
      knn_graph.extent(0),                                                                        \
      knn_graph.extent(1));                                                                       \
    detail::build_knn_graph(handle, dataset, knn_graph_internal, params);                         \
  }                                                                                               \
                                                                                                  \
  void build_knn_graph(raft::resources const& res,                                                \
                       raft::host_matrix_view<const DataT, int64_t, raft::row_major> dataset,     \
                       raft::host_matrix_view<IdxT, int64_t, raft::row_major> knn_graph,          \
                       graph_build_params::brute_force_params params)                             \
  {                                                                                               \
    detail::build_knn_graph(res, dataset, knn_graph, params);                                     \
  }                                                                                               \
                                                                                                  \
  void build_knn_graph(raft::resources const& res,                                                \
                       raft::device_matrix_view<const DataT, int64_t, raft::row_major> dataset,   \
                       raft::host_matrix_view<IdxT, int64_t, raft::row_major> knn_graph,          \
                       graph_build_params::brute_force_params params)                             \
  {                                                                                               \
    detail::build_knn_graph(res, dataset, knn_graph, params);                                     \
  }                                                                                               \
                                                                                                  \
  CUVS_INST_CAGRA_BUILD_VIEW(inst_device_padded_view_t<DataT>);                                   \
  CUVS_INST_CAGRA_BUILD_VIEW(inst_device_standard_view_t<DataT>);                                 \
  CUVS_INST_CAGRA_BUILD_VIEW(inst_host_padded_view_t<DataT>);                                     \
  CUVS_INST_CAGRA_BUILD_VIEW(inst_host_standard_view_t<DataT>);                                   \
  CUVS_INST_CAGRA_BUILD_WITH_QUERY(inst_bbq_view_t<DataT>);                                       \
                                                                                                  \
  CUVS_INST_CAGRA_UPDATE_DATASET(                                                                 \
    DataT, IdxT, inst_host_standard_view_t<DataT>, inst_device_padded_view_t<DataT>);             \
  CUVS_INST_CAGRA_UPDATE_DATASET(                                                                 \
    DataT, IdxT, inst_host_standard_view_t<DataT>, inst_device_standard_view_t<DataT>);           \
  CUVS_INST_CAGRA_UPDATE_DATASET(                                                                 \
    DataT, IdxT, inst_host_padded_view_t<DataT>, inst_device_padded_view_t<DataT>);               \
  CUVS_INST_CAGRA_UPDATE_DATASET(                                                                 \
    DataT, IdxT, inst_device_standard_view_t<DataT>, inst_device_padded_view_t<DataT>);           \
  CUVS_INST_CAGRA_UPDATE_DATASET(                                                                 \
    DataT, IdxT, inst_device_standard_view_t<DataT>, inst_device_standard_view_t<DataT>);         \
  CUVS_INST_CAGRA_UPDATE_DATASET(                                                                 \
    DataT, IdxT, inst_device_padded_view_t<DataT>, inst_device_padded_view_t<DataT>);             \
  CUVS_INST_CAGRA_UPDATE_DATASET(DataT, IdxT, inst_host_standard_view_t<DataT>, inst_vpq_view_t); \
  CUVS_INST_CAGRA_UPDATE_DATASET(DataT, IdxT, inst_host_padded_view_t<DataT>, inst_vpq_view_t);   \
  CUVS_INST_CAGRA_UPDATE_DATASET(                                                                 \
    DataT, IdxT, inst_device_standard_view_t<DataT>, inst_vpq_view_t);                            \
  CUVS_INST_CAGRA_UPDATE_DATASET(DataT, IdxT, inst_device_padded_view_t<DataT>, inst_vpq_view_t); \
  CUVS_INST_CAGRA_UPDATE_DATASET(DataT, IdxT, inst_vpq_view_t, inst_device_padded_view_t<DataT>); \
  CUVS_INST_CAGRA_UPDATE_DATASET(DataT, IdxT, inst_vpq_view_t, inst_vpq_view_t);                  \
  CUVS_INST_CAGRA_UPDATE_DATASET(                                                                 \
    DataT, IdxT, inst_bbq_view_t<DataT>, inst_device_padded_view_t<DataT>);                       \
  CUVS_INST_CAGRA_UPDATE_DATASET(DataT, IdxT, inst_bbq_view_t<DataT>, inst_vpq_view_t)

CUVS_INST_CAGRA_BUILD_DTYPE(float, uint32_t);
CUVS_INST_CAGRA_BUILD_VIEW(inst_vpq_view_t);
CUVS_INST_CAGRA_BUILD_DTYPE(half, uint32_t);
CUVS_INST_CAGRA_BUILD_DTYPE(int8_t, uint32_t);
CUVS_INST_CAGRA_BUILD_DTYPE(uint8_t, uint32_t);

#undef CUVS_INST_CAGRA_BUILD_DTYPE
#undef CUVS_INST_CAGRA_UPDATE_DATASET
#undef CUVS_INST_CAGRA_BUILD_WITH_QUERY
#undef CUVS_INST_CAGRA_BUILD_VIEW

}  // namespace cuvs::neighbors::cagra
