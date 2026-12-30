/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "all_neighbors/all_neighbors.cuh"

namespace cuvs::neighbors::all_neighbors {

#define CUVS_INST_ALL_NEIGHBORS(T, IdxT)                                                 \
  void build(const raft::resources& handle,                                              \
             const all_neighbors_params& params,                                         \
             raft::host_matrix_view<const T, IdxT, row_major> dataset,                   \
             raft::device_matrix_view<IdxT, IdxT, row_major> indices,                    \
             std::optional<raft::device_matrix_view<T, IdxT, row_major>> distances,      \
             std::optional<raft::device_vector_view<T, IdxT, row_major>> core_distances, \
             T alpha)                                                                    \
  {                                                                                      \
    return all_neighbors::detail::build<T, IdxT>(                                        \
      handle, params, dataset, indices, distances, core_distances, alpha);               \
  }                                                                                      \
                                                                                         \
  void build(const raft::resources& handle,                                              \
             const all_neighbors_params& params,                                         \
             raft::device_matrix_view<const T, IdxT, row_major> dataset,                 \
             raft::device_matrix_view<IdxT, IdxT, row_major> indices,                    \
             std::optional<raft::device_matrix_view<T, IdxT, row_major>> distances,      \
             std::optional<raft::device_vector_view<T, IdxT, row_major>> core_distances, \
             T alpha)                                                                    \
  {                                                                                      \
    return all_neighbors::detail::build<T, IdxT>(                                        \
      handle, params, dataset, indices, distances, core_distances, alpha);               \
  }                                                                                      \
                                                                                         \
  void build(const raft::resources& handle,                                              \
             const all_neighbors_params& params,                                         \
             raft::host_matrix_view<const T, IdxT, row_major> dataset,                   \
             raft::host_matrix_view<IdxT, IdxT, row_major> indices,                      \
             std::optional<raft::host_matrix_view<T, IdxT, row_major>> distances,        \
             std::optional<raft::host_vector_view<T, IdxT, row_major>> core_distances,   \
             T alpha)                                                                    \
  {                                                                                      \
    return all_neighbors::detail::build<T, IdxT>(                                        \
      handle, params, dataset, indices, distances, core_distances, alpha);               \
  }

CUVS_INST_ALL_NEIGHBORS(float, int64_t);

#undef CUVS_INST_ALL_NEIGHBORS

}  // namespace cuvs::neighbors::all_neighbors

#include "detail/dynamic_batching.cuh"

#include <cuvs/neighbors/brute_force.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/ivf_flat.hpp>
#include <cuvs/neighbors/ivf_pq.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/resources.hpp>

namespace cuvs::neighbors::cagra {

// Single-token names for CUVS_INST_DYNAMIC_BATCHING_INDEX (macro expands Namespace ::__VA_ARGS__).
using cagra_f32_u32_index = device_padded_index<float, uint32_t>;
using cagra_f16_u32_index = device_padded_index<half, uint32_t>;
using cagra_i8_u32_index  = device_padded_index<int8_t, uint32_t>;
using cagra_u8_u32_index  = device_padded_index<uint8_t, uint32_t>;

}  // namespace cuvs::neighbors::cagra

namespace cuvs::neighbors::dynamic_batching {

// NB: the (template) index parameter should be the last; it must be a single preprocessor token
//       into multiple preprocessor token. Then it is consumed as __VA_ARGS__
//
#define CUVS_INST_DYNAMIC_BATCHING_INDEX(T, IdxT, Namespace, ...)                         \
  template <>                                                                             \
  template <>                                                                             \
  CUVS_EXPORT index<T, IdxT>::index<Namespace ::__VA_ARGS__>(                             \
    const raft::resources& res,                                                           \
    const cuvs::neighbors::dynamic_batching::index_params& params,                        \
    const Namespace ::__VA_ARGS__& upstream_index,                                        \
    const typename Namespace ::__VA_ARGS__::search_params_type& upstream_params,          \
    const cuvs::neighbors::filtering::base_filter* sample_filter)                         \
    : runner{new detail::batch_runner<T, IdxT>(                                           \
        res, params, upstream_index, upstream_params, Namespace ::search, sample_filter)} \
  {                                                                                       \
  }

#define CUVS_INST_DYNAMIC_BATCHING_SEARCH(T, IdxT)                                 \
  void search(raft::resources const& res,                                          \
              cuvs::neighbors::dynamic_batching::search_params const& params,      \
              cuvs::neighbors::dynamic_batching::index<T, IdxT> const& index,      \
              raft::device_matrix_view<const T, int64_t, raft::row_major> queries, \
              raft::device_matrix_view<IdxT, int64_t, raft::row_major> neighbors,  \
              raft::device_matrix_view<float, int64_t, raft::row_major> distances) \
  {                                                                                \
    return index.runner->search(res, params, queries, neighbors, distances);       \
  }

// Brute-force search with 64-bit indices
CUVS_INST_DYNAMIC_BATCHING_INDEX(float, int64_t, cuvs::neighbors::brute_force, index<float, float>);

// CAGRA build and search with 32-bit indices
CUVS_INST_DYNAMIC_BATCHING_INDEX(float, uint32_t, cuvs::neighbors::cagra, cagra_f32_u32_index);
CUVS_INST_DYNAMIC_BATCHING_INDEX(half, uint32_t, cuvs::neighbors::cagra, cagra_f16_u32_index);
CUVS_INST_DYNAMIC_BATCHING_INDEX(int8_t, uint32_t, cuvs::neighbors::cagra, cagra_i8_u32_index);
CUVS_INST_DYNAMIC_BATCHING_INDEX(uint8_t, uint32_t, cuvs::neighbors::cagra, cagra_u8_u32_index);

// CAGRA build with 32-bit indices, search with 64-bit indices
CUVS_INST_DYNAMIC_BATCHING_INDEX(float, int64_t, cuvs::neighbors::cagra, cagra_f32_u32_index);
CUVS_INST_DYNAMIC_BATCHING_INDEX(half, int64_t, cuvs::neighbors::cagra, cagra_f16_u32_index);
CUVS_INST_DYNAMIC_BATCHING_INDEX(int8_t, int64_t, cuvs::neighbors::cagra, cagra_i8_u32_index);
CUVS_INST_DYNAMIC_BATCHING_INDEX(uint8_t, int64_t, cuvs::neighbors::cagra, cagra_u8_u32_index);

// IVF-PQ with 64-bit indices
CUVS_INST_DYNAMIC_BATCHING_INDEX(float, int64_t, cuvs::neighbors::ivf_pq, index<int64_t>);
CUVS_INST_DYNAMIC_BATCHING_INDEX(half, int64_t, cuvs::neighbors::ivf_pq, index<int64_t>);
CUVS_INST_DYNAMIC_BATCHING_INDEX(int8_t, int64_t, cuvs::neighbors::ivf_pq, index<int64_t>);
CUVS_INST_DYNAMIC_BATCHING_INDEX(uint8_t, int64_t, cuvs::neighbors::ivf_pq, index<int64_t>);

// IVF-Flat with 64-bit indices
CUVS_INST_DYNAMIC_BATCHING_INDEX(float, int64_t, cuvs::neighbors::ivf_flat, index<float, int64_t>);
CUVS_INST_DYNAMIC_BATCHING_INDEX(int8_t,
                                 int64_t,
                                 cuvs::neighbors::ivf_flat,
                                 index<int8_t, int64_t>);
CUVS_INST_DYNAMIC_BATCHING_INDEX(uint8_t,
                                 int64_t,
                                 cuvs::neighbors::ivf_flat,
                                 index<uint8_t, int64_t>);

CUVS_INST_DYNAMIC_BATCHING_SEARCH(float, int64_t);
CUVS_INST_DYNAMIC_BATCHING_SEARCH(half, int64_t);
CUVS_INST_DYNAMIC_BATCHING_SEARCH(int8_t, int64_t);
CUVS_INST_DYNAMIC_BATCHING_SEARCH(uint8_t, int64_t);
CUVS_INST_DYNAMIC_BATCHING_SEARCH(float, uint32_t);  // uint32_t index type is needed for CAGRA
CUVS_INST_DYNAMIC_BATCHING_SEARCH(half, uint32_t);
CUVS_INST_DYNAMIC_BATCHING_SEARCH(int8_t, uint32_t);
CUVS_INST_DYNAMIC_BATCHING_SEARCH(uint8_t, uint32_t);

#undef CUVS_INST_DYNAMIC_BATCHING_INDEX
#undef CUVS_INST_DYNAMIC_BATCHING_SEARCH

}  // namespace cuvs::neighbors::dynamic_batching

#include "detail/tiered_index.cuh"

#include <cuvs/neighbors/tiered_index.hpp>

namespace cuvs::neighbors::ivf_pq {
auto typed_build(raft::resources const& res,
                 const cuvs::neighbors::ivf_pq::index_params& index_params,
                 raft::device_matrix_view<const float, int64_t, raft::row_major> dataset)
  -> cuvs::neighbors::ivf_pq::typed_index<float, int64_t>
{
  return static_cast<typed_index<float, int64_t>&&>(ivf_pq::build(res, index_params, dataset));
}

void typed_search(raft::resources const& res,
                  const ivf_pq::search_params& search_params,
                  const ivf_pq::typed_index<float, int64_t>& index,
                  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                  raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
                  raft::device_matrix_view<float, int64_t, raft::row_major> distances,
                  const cuvs::neighbors::filtering::base_filter& sample_filter)
{
  ivf_pq::search(res, search_params, index, queries, neighbors, distances, sample_filter);
}
}  // namespace cuvs::neighbors::ivf_pq

namespace {
// Wrapper with the exact signature expected by upstream_build_function_type<device_standard_index>.
// cagra::build is now a template (no concrete device_matrix_view overload), so it cannot be
// passed as a plain function pointer; this wrapper bridges the gap.
cuvs::neighbors::cagra::device_standard_index<float, uint32_t> cagra_build_for_tiered_standard(
  raft::resources const& res,
  cuvs::neighbors::cagra::index_params const& params,
  raft::device_matrix_view<const float, int64_t, raft::row_major> dataset)
{
  auto view = cuvs::neighbors::make_device_standard_dataset_view(dataset);
  return cuvs::neighbors::cagra::build(res, params, view);
}

cuvs::neighbors::cagra::device_padded_index<float, uint32_t> cagra_build_for_tiered_padded(
  raft::resources const& res,
  cuvs::neighbors::cagra::index_params const& params,
  raft::device_matrix_view<const float, int64_t, raft::row_major> dataset)
{
  auto view = cuvs::neighbors::make_device_padded_dataset_view(res, dataset);
  return cuvs::neighbors::cagra::build(res, params, view);
}

}  // namespace

namespace cuvs::neighbors::tiered_index {
auto build(raft::resources const& res,
           const index_params<cagra::index_params>& params,
           cuvs::neighbors::device_padded_dataset_view<float, int64_t> dataset)
  -> tiered_index::index<cagra::device_padded_index<float, uint32_t>>
{
  auto state = detail::build<cagra::device_padded_index<float, uint32_t>>(
    res, params, cagra_build_for_tiered_padded, cuvs::neighbors::dense_row_major_view(dataset));
  return cuvs::neighbors::tiered_index::index<cagra::device_padded_index<float, uint32_t>>(state);
}

auto build(raft::resources const& res,
           const index_params<cagra::index_params>& params,
           raft::device_matrix_view<const float, int64_t, raft::row_major> dataset)
  -> tiered_index::index<cagra::device_standard_index<float, uint32_t>>
{
  auto state = detail::build<cagra::device_standard_index<float, uint32_t>>(
    res, params, cagra_build_for_tiered_standard, dataset);
  return cuvs::neighbors::tiered_index::index<cagra::device_standard_index<float, uint32_t>>(state);
}

auto convert_standard_to_padded_index(
  raft::resources const& res,
  const tiered_index::index<cagra::device_standard_index<float, uint32_t>>& idx,
  cuvs::neighbors::device_padded_dataset_view<float, int64_t> padded_dataset)
  -> tiered_index::index<cagra::device_padded_index<float, uint32_t>>
{
  RAFT_EXPECTS(padded_dataset.n_rows() == idx.size(),
               "padded_dataset row count must match tiered index size");
  RAFT_EXPECTS(padded_dataset.dim() == idx.dim(),
               "padded_dataset dimension must match tiered index dimension");

  auto next_state =
    std::make_shared<detail::index_state<cagra::device_padded_index<float, uint32_t>>>();
  next_state->storage      = idx.state->storage;
  next_state->build_params = idx.state->build_params;
  next_state->build_fn     = cagra_build_for_tiered_padded;
  next_state->ann_index.reset();

  if (idx.state->ann_index) {
    auto padded_mds      = padded_dataset.data_const_view();
    auto ann_padded_view = cuvs::neighbors::detail::make_dense_view<
      cuvs::neighbors::device_padded_dataset_view<float, int64_t>>(
      padded_mds.data_handle(),
      static_cast<int64_t>(idx.state->ann_rows()),
      padded_dataset.dim(),
      padded_mds.stride(0));
    auto ann_padded_idx = cuvs::neighbors::cagra::convert_standard_to_padded_index(
      res, *idx.state->ann_index, ann_padded_view);
    next_state->ann_index =
      std::make_shared<cuvs::neighbors::cagra::device_padded_index<float, uint32_t>>(
        std::move(ann_padded_idx));
  }

  return cuvs::neighbors::tiered_index::index<cagra::device_padded_index<float, uint32_t>>(
    next_state);
}

auto build(raft::resources const& res,
           const index_params<ivf_flat::index_params>& params,
           raft::device_matrix_view<const float, int64_t, raft::row_major> dataset)
  -> tiered_index::index<ivf_flat::index<float, int64_t>>
{
  auto state =
    detail::build<ivf_flat::index<float, int64_t>>(res, params, ivf_flat::build, dataset);
  return cuvs::neighbors::tiered_index::index<ivf_flat::index<float, int64_t>>(state);
}

auto build(raft::resources const& res,
           const index_params<ivf_pq::index_params>& params,
           raft::device_matrix_view<const float, int64_t, raft::row_major> dataset)
  -> tiered_index::index<ivf_pq::typed_index<float, int64_t>>
{
  auto state =
    detail::build<ivf_pq::typed_index<float, int64_t>>(res, params, ivf_pq::typed_build, dataset);
  return cuvs::neighbors::tiered_index::index<ivf_pq::typed_index<float, int64_t>>(state);
}

void extend(raft::resources const& res,
            raft::device_matrix_view<const float, int64_t, raft::row_major> new_vectors,
            tiered_index::index<cagra::device_padded_index<float, uint32_t>>* idx)
{
  std::scoped_lock lock(idx->write_mutex);
  auto next_state = detail::extend(res, *idx->state, new_vectors);
  idx->state      = next_state;
}

void extend(raft::resources const& res,
            raft::device_matrix_view<const float, int64_t, raft::row_major> new_vectors,
            tiered_index::index<cagra::device_standard_index<float, uint32_t>>* idx)
{
  std::scoped_lock lock(idx->write_mutex);
  auto next_state = detail::extend(res, *idx->state, new_vectors);

  auto storage = next_state->storage;
  if (storage->num_rows_allocated != idx->state->storage->num_rows_allocated) {
    // CAGRA could be holding on to a non-owning view of the previous dataset in the ann_index,
    // which is problematic since the underlying ownership of the dataset could be freed here
    // call cagra::update_dataset on it to update the ann_index to point to the new dataset
    if (next_state->ann_index) {
      auto dataset = raft::make_device_matrix_view<const float, int64_t>(
        storage->dataset.data(), next_state->ann_rows(), storage->dim);

      // Block 'search' calls during update_dataset to avoid issues in a multithreaded environment
      std::unique_lock<std::shared_mutex> lock(idx->ann_mutex);
      detail::update_cagra_ann_dataset_for_stride(res, *next_state->ann_index, dataset);
    }
  }

  idx->state = next_state;
}

void extend(raft::resources const& res,
            raft::device_matrix_view<const float, int64_t, raft::row_major> new_vectors,
            tiered_index::index<ivf_flat::index<float, int64_t>>* idx)
{
  std::scoped_lock lock(idx->write_mutex);
  auto next_state = detail::extend(res, *idx->state, new_vectors);
  idx->state      = next_state;
}

void extend(raft::resources const& res,
            raft::device_matrix_view<const float, int64_t, raft::row_major> new_vectors,
            tiered_index::index<ivf_pq::typed_index<float, int64_t>>* idx)
{
  std::scoped_lock lock(idx->write_mutex);
  auto next_state = detail::extend(res, *idx->state, new_vectors);
  idx->state      = next_state;
}

void compact(raft::resources const& res,
             tiered_index::index<cagra::device_padded_index<float, uint32_t>>* idx)
{
  std::scoped_lock lock(idx->write_mutex);
  auto next_state = detail::compact(res, *idx->state);
  idx->state      = next_state;
}

void compact(raft::resources const& res,
             tiered_index::index<cagra::device_standard_index<float, uint32_t>>* idx)
{
  std::scoped_lock lock(idx->write_mutex);
  auto next_state = detail::compact(res, *idx->state);
  idx->state      = next_state;
}

void compact(raft::resources const& res, tiered_index::index<ivf_flat::index<float, int64_t>>* idx)
{
  std::scoped_lock lock(idx->write_mutex);
  auto next_state = detail::compact(res, *idx->state);
  idx->state      = next_state;
}

void compact(raft::resources const& res,
             tiered_index::index<ivf_pq::typed_index<float, int64_t>>* idx)
{
  std::scoped_lock lock(idx->write_mutex);
  auto next_state = detail::compact(res, *idx->state);
  idx->state      = next_state;
}

void search(raft::resources const& res,
            const cagra::search_params& search_params,
            const tiered_index::index<cagra::device_padded_index<float, uint32_t>>& index,
            raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter)
{
  std::shared_lock<std::shared_mutex> lock(index.ann_mutex);
  index.state->search(
    res, search_params, cagra::search, queries, neighbors, distances, sample_filter);
}

void search(raft::resources const& res,
            const cagra::search_params& search_params,
            const tiered_index::index<cagra::device_standard_index<float, uint32_t>>& index,
            raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter)
{
  std::shared_lock<std::shared_mutex> lock(index.ann_mutex);
  if (!index.state->ann_index) {
    index.state->search(
      res, search_params, cagra::search, queries, neighbors, distances, sample_filter);
    return;
  }

  auto storage = index.state->storage;
  auto vectors = raft::make_device_matrix_view<const float, int64_t>(
    storage->dataset.data(), index.size(), static_cast<int64_t>(storage->dim));
  auto padded_dataset = cuvs::neighbors::make_device_padded_dataset(res, vectors);
  auto padded_index   = convert_standard_to_padded_index(res, index, padded_dataset->view());
  padded_index.state->search(
    res, search_params, cagra::search, queries, neighbors, distances, sample_filter);
}

void search(raft::resources const& res,
            const ivf_flat::search_params& search_params,
            const tiered_index::index<ivf_flat::index<float, int64_t>>& index,
            raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter)
{
  index.state->search(
    res, search_params, ivf_flat::search, queries, neighbors, distances, sample_filter);
}

void search(raft::resources const& res,
            const ivf_pq::search_params& search_params,
            const tiered_index::index<ivf_pq::typed_index<float, int64_t>>& index,
            raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter)
{
  index.state->search(
    res, search_params, ivf_pq::typed_search, queries, neighbors, distances, sample_filter);
}

auto merge(
  raft::resources const& res,
  const index_params<cagra::index_params>& index_params,
  const std::vector<tiered_index::index<cagra::device_padded_index<float, uint32_t>>*>& indices)
  -> tiered_index::index<cagra::device_padded_index<float, uint32_t>>
{
  auto state = detail::merge(res, index_params, indices);
  return cuvs::neighbors::tiered_index::index<cagra::device_padded_index<float, uint32_t>>(state);
}

auto merge(
  raft::resources const& res,
  const index_params<cagra::index_params>& index_params,
  const std::vector<tiered_index::index<cagra::device_standard_index<float, uint32_t>>*>& indices)
  -> tiered_index::index<cagra::device_standard_index<float, uint32_t>>
{
  auto state = detail::merge(res, index_params, indices);
  return cuvs::neighbors::tiered_index::index<cagra::device_standard_index<float, uint32_t>>(state);
}

auto merge(raft::resources const& res,
           const index_params<ivf_flat::index_params>& index_params,
           const std::vector<tiered_index::index<ivf_flat::index<float, int64_t>>*>& indices)
  -> tiered_index::index<ivf_flat::index<float, int64_t>>
{
  auto state = detail::merge(res, index_params, indices);
  return cuvs::neighbors::tiered_index::index<ivf_flat::index<float, int64_t>>(state);
}

auto merge(raft::resources const& res,
           const index_params<ivf_pq::index_params>& index_params,
           const std::vector<tiered_index::index<ivf_pq::typed_index<float, int64_t>>*>& indices)
  -> tiered_index::index<ivf_pq::typed_index<float, int64_t>>
{
  auto state = detail::merge(res, index_params, indices);
  return cuvs::neighbors::tiered_index::index<ivf_pq::typed_index<float, int64_t>>(state);
}

template <typename UpstreamT>
int64_t index<UpstreamT>::size() const noexcept
{
  return state->size();
}

template <typename UpstreamT>
int64_t index<UpstreamT>::dim() const noexcept
{
  return state->dim();
}

template CUVS_EXPORT int64_t
index<cagra::device_padded_index<float, uint32_t>>::size() const noexcept;
template CUVS_EXPORT int64_t
index<cagra::device_padded_index<float, uint32_t>>::dim() const noexcept;
template CUVS_EXPORT int64_t
index<cagra::device_standard_index<float, uint32_t>>::size() const noexcept;
template CUVS_EXPORT int64_t
index<cagra::device_standard_index<float, uint32_t>>::dim() const noexcept;

template struct index<ivf_flat::index<float, int64_t>>;
template struct index<ivf_pq::typed_index<float, int64_t>>;

}  // namespace cuvs::neighbors::tiered_index

#include "../core/detail/shared_primitives.hpp"
#include "gpipnn_build_kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_fp16.h>
#include <cuvs/core/export.hpp>
#include <cuvs/neighbors/gpipnn.hpp>
#include <numeric>
#include <optional>
#include <raft/core/detail/macros.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cublas_handle.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/detail/cublas_wrappers.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>
#include <random>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace cuvs::cluster::kmeans::detail {

CUVS_EXPORT void radix_sort_pairs_u32(void* d_temp_storage,
                                      size_t& temp_storage_bytes,
                                      cub::DoubleBuffer<uint32_t>& d_keys,
                                      cub::DoubleBuffer<uint32_t>& d_values,
                                      int num_items,
                                      int end_bit,
                                      cudaStream_t stream);

}  // namespace cuvs::cluster::kmeans::detail
namespace cuvs::neighbors::experimental::gpipnn::build_detail {

/** Largest finite magnitude in `[data, data + n)`, or 0 when there is none. */
inline auto finite_max_abs(raft::resources const& res, const float* data, int64_t n) -> float
{
  if (n <= 0) { return 0.0f; }
  auto stream = raft::resource::get_cuda_stream(res).get();
  rmm::device_uvector<uint32_t> out(1, stream);
  RAFT_CUDA_TRY(cudaMemsetAsync(out.data(), 0, sizeof(uint32_t), stream));
  constexpr int kThreads = 256;
  const int blocks =
    static_cast<int>(std::min<int64_t>((n + kThreads - 1) / kThreads, int64_t{1024}));
  RAFT_CUDA_TRY(launch_finite_max_abs(blocks, kThreads, 0, stream, data, n, out.data()));
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  uint32_t max_bits = 0;
  raft::copy(&max_bits, out.data(), 1, stream);
  raft::resource::sync_stream(res);
  float max_abs = 0.0f;
  std::memcpy(&max_abs, &max_bits, sizeof(float));
  return max_abs;
}

template <typename T>
inline auto count_equal(raft::resources const& res, const T* data, int64_t n, T target) -> int64_t
{
  if (n <= 0) { return 0; }
  auto stream = raft::resource::get_cuda_stream(res).get();
  rmm::device_uvector<unsigned long long> out(1, stream);
  RAFT_CUDA_TRY(cudaMemsetAsync(out.data(), 0, sizeof(unsigned long long), stream));
  constexpr int kThreads = 256;
  const int blocks =
    static_cast<int>(std::min<int64_t>((n + kThreads - 1) / kThreads, int64_t{1024}));
  RAFT_CUDA_TRY(launch_count_equal(blocks, kThreads, 0, stream, data, n, target, out.data()));
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  unsigned long long count = 0;
  raft::copy(&count, out.data(), 1, stream);
  raft::resource::sync_stream(res);
  return static_cast<int64_t>(count);
}

/**
 * Power-of-two factor that moves a dataset peaking at `max_abs` into half's useful range, or 1
 * when it is already there.
 *
 * Scaling every element by one positive constant multiplies every squared L2 distance by its
 * square, which leaves the neighbour ordering untouched, and DirectEdgePrune compares ratios of
 * distances, so the occlusion decisions are unaffected too. Restricting the factor to a power of
 * two makes the fp32 accumulation scale exactly, so data already inside the band is left
 * bit-for-bit as it was.
 */
inline auto half_cast_scale(float max_abs) -> float
{
  // Past the upper edge `__float2half` returns infinity rather than saturating, and the expanded
  // distance then evaluates to `inf - inf`. Below the lower edge the largest values sit close
  // enough to half's smallest normal (2^-14) that the rest of each row falls subnormal and loses
  // mantissa bits.
  constexpr float kHi = 32768.0f;       // 2^15
  constexpr float kLo = 0.0009765625f;  // 2^-10
  if (!(max_abs > 0.0f) || (max_abs >= kLo && max_abs <= kHi)) { return 1.0f; }

  int exp = 0;
  std::frexp(max_abs, &exp);  // max_abs lies in [2^(exp-1), 2^exp)
  // Puts max_abs in (2^14, 2^15]. The clamp keeps the factor itself representable when the whole
  // dataset sits near the bottom of fp32, where the unclamped exponent would overflow to inf.
  return std::ldexp(1.0f, std::min(15 - exp, 127));
}

template <typename T>
void cast_to_half(raft::resources const& res,
                  const T* src,
                  half* dst,
                  int64_t n,
                  float scale     = 1.0f,
                  int* overflowed = nullptr)
{
  if (n <= 0) { return; }
  auto stream = raft::resource::get_cuda_stream(res).get();
  if constexpr (std::is_same_v<T, half>) {
    if (scale == 1.0f && overflowed == nullptr) {
      RAFT_CUDA_TRY(cudaMemcpyAsync(
        dst, src, static_cast<size_t>(n) * sizeof(half), cudaMemcpyDeviceToDevice, stream));
      return;
    }
  }
  constexpr int kThreads = 256;
  const int64_t blocks   = (n + kThreads - 1) / kThreads;
  RAFT_CUDA_TRY(launch_cast_to_half(blocks, kThreads, 0, stream, src, dst, n, scale, overflowed));
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename T>
inline void fill_device_value(cudaStream_t stream, T* dst, int64_t n, T val)
{
  if (n <= 0) { return; }
  constexpr int kThreads = 256;
  RAFT_CUDA_TRY(launch_fill_value((n + kThreads - 1) / kThreads, kThreads, 0, stream, dst, n, val));
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

inline void iota_u32_device(cudaStream_t stream, id_t* dst, int64_t n)
{
  if (n <= 0) { return; }
  constexpr int kThreads = 256;
  RAFT_CUDA_TRY(launch_iota_u32((n + kThreads - 1) / kThreads, kThreads, 0, stream, dst, n));
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename KeyT>
inline void lower_bound_shifted_device(cudaStream_t stream,
                                       const KeyT* sorted_keys,
                                       int64_t n_valid,
                                       int64_t n_queries,
                                       int shift,
                                       int64_t* out_pos)
{
  if (n_queries <= 0) { return; }
  constexpr int kThreads = 256;
  RAFT_CUDA_TRY(launch_lower_bound_shifted((n_queries + kThreads - 1) / kThreads,
                                           kThreads,
                                           0,
                                           stream,
                                           sorted_keys,
                                           n_valid,
                                           n_queries,
                                           shift,
                                           out_pos));
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/**
 * Computes fp32 squared row norms of a half matrix.
 *
 * Taken from the half data rather than the caller's fp32 original so the expanded distance stays
 * self-consistent. `raft::sq_op` has a `half` overload that widens before squaring, so the
 * accumulation is fp32 throughout.
 */
inline void row_norms(const half* data, int64_t n_rows, int64_t dim, float* norms, cudaStream_t s)
{
  cuvs::core::detail::row_l2_norm(s, data, norms, n_rows, dim, false);
}

/**
 * Bits needed to represent every value in `[0, max_value]`, capped at 32.
 *
 * Used to narrow the radix-sort end bit: keys whose bits above this point are all zero need no
 * passes over them, which saves a pass or two over an unconditional width.
 */
inline auto key_bits(int64_t max_value) -> int
{
  int bits = 0;
  while (bits < 32 && (int64_t{1} << bits) <= max_value) {
    bits++;
  }
  return bits;
}

/**
 * The same sort in place, over CUB's ping-pong buffers.
 *
 * CUB picks which of the two buffers holds the result, so the alternates are moved back into
 * `keys`/`vals` whenever it finished on the far side.
 */
template <typename KeyT, typename ValueT>
void radix_sort_pairs_inplace(cudaStream_t stream,
                              rmm::device_uvector<KeyT>& keys,
                              rmm::device_uvector<ValueT>& vals,
                              int64_t n,
                              int end_bit)
{
  if constexpr (std::is_same_v<KeyT, uint32_t>) {
    RAFT_EXPECTS(n <= std::numeric_limits<int>::max(), "GPiPNN: oversized sort requires wide keys");
  }
  rmm::device_uvector<KeyT> keys_alt(n, stream);
  rmm::device_uvector<ValueT> vals_alt(n, stream);
  cub::DoubleBuffer<KeyT> d_keys(keys.data(), keys_alt.data());
  cub::DoubleBuffer<ValueT> d_vals(vals.data(), vals_alt.data());
  size_t bytes = 0;
  auto sort    = [&](void* temp) {
    if constexpr (std::is_same_v<KeyT, uint32_t>) {
      cuvs::cluster::kmeans::detail::radix_sort_pairs_u32(
        temp, bytes, d_keys, d_vals, static_cast<int>(n), end_bit, stream);
    } else {
      RAFT_CUDA_TRY(sort_pairs_large(temp, bytes, d_keys, d_vals, n, end_bit, stream));
    }
  };
  sort(nullptr);
  rmm::device_uvector<char> workspace(bytes, stream);
  sort(workspace.data());

  if (d_keys.Current() != keys.data()) { keys = std::move(keys_alt); }
  if (d_vals.Current() != vals.data()) { vals = std::move(vals_alt); }
}

/** Validates user-provided parameters against the dataset and output graph they describe. */
inline void check_params(const index_params& params,
                         int64_t n_rows,
                         int64_t dim,
                         raft::device_matrix_view<id_t, int64_t, raft::row_major> graph)
{
  RAFT_EXPECTS(n_rows > 0, "gpipnn: dataset must be non-empty");
  RAFT_EXPECTS(n_rows < static_cast<int64_t>(kInvalidId),
               "gpipnn: dataset is too large to address with 32-bit ids");
  RAFT_EXPECTS(dim > 0, "gpipnn: dataset dimension must be positive");
  // Cosine is served by normalizing on the way in; see `normalize_rows_to_half_kernel`.
  RAFT_EXPECTS(params.metric == cuvs::distance::DistanceType::L2Expanded ||
                 params.metric == cuvs::distance::DistanceType::CosineExpanded,
               "gpipnn: only L2Expanded and CosineExpanded are supported (got %d)",
               static_cast<int>(params.metric));
  // Odd dimensions bypass the CUTLASS half path for a scalar kernel, so reject rather than
  // quietly lose tensor cores.
  RAFT_EXPECTS(dim % 2 == 0,
               "gpipnn: dataset dimension must be even (got %zu); pad the dataset to an even "
               "dimension before building",
               static_cast<size_t>(dim));
  RAFT_EXPECTS(params.graph_degree > 0, "gpipnn: graph_degree must be positive");
  RAFT_EXPECTS(graph.extent(0) == n_rows,
               "gpipnn: graph must have the same number of rows as the dataset");
  RAFT_EXPECTS(graph.extent(1) == static_cast<int64_t>(params.graph_degree),
               "gpipnn: graph must have exactly params.graph_degree columns");
  RAFT_EXPECTS(n_rows > static_cast<int64_t>(params.graph_degree),
               "gpipnn: dataset must have more rows (%zu) than graph_degree (%u)",
               static_cast<size_t>(n_rows),
               params.graph_degree);
  RAFT_EXPECTS(params.max_candidates >= params.graph_degree,
               "gpipnn: max_candidates (%u) must be >= graph_degree (%u)",
               params.max_candidates,
               params.graph_degree);
  RAFT_EXPECTS(params.max_candidates <= kMaxCandidates,
               "gpipnn: max_candidates (%u) exceeds the supported maximum of %u",
               params.max_candidates,
               kMaxCandidates);
  // Legal but pathological: with as many slots as candidates, DirectEdgePrune's saturation pass
  // takes back everything the occlusion rule rejected and the stage becomes a sort by distance.
  if (params.max_candidates == params.graph_degree) {
    RAFT_LOG_WARN(
      "gpipnn: max_candidates == graph_degree (%u) leaves the alpha-occlusion prune with nothing "
      "to discard; use at least 2 * graph_degree to enable it",
      params.graph_degree);
  }
  RAFT_EXPECTS(params.leaf_degree > 0 && params.leaf_degree <= kMaxSelectK,
               "gpipnn: leaf_degree must be in [1, %zu] (got %u)",
               static_cast<size_t>(kMaxSelectK),
               params.leaf_degree);
  RAFT_EXPECTS(params.hash_bits > 0 && params.hash_bits <= 16,
               "gpipnn: hash_bits must be in [1, 16] (got %u)",
               params.hash_bits);
  // Whether it matches the data is checked during the conversion, which is where a value too
  // small for it becomes visible.
  RAFT_EXPECTS(params.dataset_max_abs >= 0.0f && std::isfinite(params.dataset_max_abs),
               "gpipnn: dataset_max_abs must be finite and non-negative (got %g)",
               static_cast<double>(params.dataset_max_abs));
  RAFT_EXPECTS(params.min_leaf_size <= params.max_leaf_size,
               "gpipnn: min_leaf_size (%u) must be <= max_leaf_size (%u)",
               params.min_leaf_size,
               params.max_leaf_size);
  RAFT_EXPECTS(params.max_leaf_size >= 2, "gpipnn: max_leaf_size must be at least 2");
  // Each round's fanout becomes the `k` of a `segmented_topk` call, so both are capped there.
  RAFT_EXPECTS(params.fanout_level0 > 0 && params.fanout_level0 <= kMaxSelectK &&
                 params.fanout_level1 > 0 && params.fanout_level1 <= kMaxSelectK,
               "gpipnn: fanout values must be in [1, %zu] (got %u, %u)",
               static_cast<size_t>(kMaxSelectK),
               params.fanout_level0,
               params.fanout_level1);
  // Each point is assigned to `fanout` of its bucket's leaders, so there must be that many.
  RAFT_EXPECTS(
    params.max_leaders >= params.fanout_level0 && params.max_leaders >= params.fanout_level1,
    "gpipnn: max_leaders (%u) must be >= both fanout values (%u, %u)",
    params.max_leaders,
    params.fanout_level0,
    params.fanout_level1);
  RAFT_EXPECTS(params.leader_fraction > 0.0f && params.leader_fraction <= 1.0f,
               "gpipnn: leader_fraction must be in (0, 1]");
  RAFT_EXPECTS(params.max_rounds >= 2, "gpipnn: max_rounds must be at least 2");
  // Infinity clears the lower bound, and DirectEdgePrune's alpha ramp then never exits: its
  // `cur_alpha <= alpha` guard stays true once `cur_alpha` saturates, so a row holding fewer
  // candidates than `graph_degree` spins forever. NaN already fails the comparison.
  RAFT_EXPECTS(std::isfinite(params.alpha) && params.alpha >= 1.0f,
               "gpipnn: alpha must be finite and >= 1 (got %f)",
               static_cast<double>(params.alpha));
}

/**
 * Query rows per tile for `dim`, or 0 if neither instantiation fits. Takes the tallest tile the
 * device will accept the shared-memory request for, since arithmetic intensity is `BlockM`.
 */
inline auto fused_leaf_tile_m(int64_t dim) -> int
{
  int device = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&device));
  int smem_max = 0;
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&smem_max, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  if (fused_smem_bytes<fused_tile_geometry<256>>(dim) <= static_cast<size_t>(smem_max)) {
    return 256;
  }
  if (fused_smem_bytes<fused_tile_geometry<128>>(dim) <= static_cast<size_t>(smem_max)) {
    return 128;
  }
  return 0;
}

/**
 * Whether this build of the library can run the leaf join on the current device.
 *
 * The runtime half of `GPIPNN_FUSED_LEAF_DEVICE`. Two independent ways to fail:
 *
 *  - the device predates sm_80, so `mma.sync.m16n8k16` does not exist on it;
 *  - the device is new enough but libcuvs carries no sm_80-or-newer image, so the driver JITs older
 *    PTX, which was generated with the mainloop compiled out.
 *
 * The second is why the kernel image is interrogated rather than just the hardware: checking the
 * device alone passes a library built only for older architectures, and the failure that follows is
 * an empty graph rather than an error.
 *
 * Returns why rather than throwing, so a caller with a fallback can ask without catching. Empty
 * means the fused leaf join can run.
 */
inline auto gpipnn_arch_problem() -> std::string
{
  const auto cc = raft::getComputeCapability();
  if (cc.first * 10 + cc.second < 80) {
    return "gpipnn: requires a GPU of compute capability 8.0 (Ampere) or newer; this device "
           "reports " +
           std::to_string(cc.first) + "." + std::to_string(cc.second) +
           ". The leaf join is built on mma.sync.m16n8k16, ldmatrix and cp.async, none of which "
           "exist before sm_80.";
  }
  cudaFuncAttributes attr{};
  RAFT_CUDA_TRY(fused_leaf_attributes(&attr));
  if (attr.ptxVersion < 80) {
    return "gpipnn: this build of libcuvs carries no sm_80-or-newer image for the leaf join "
           "kernel, so it was compiled out and would produce an empty graph. Rebuild with "
           "CMAKE_CUDA_ARCHITECTURES including 80 or later.";
  }
  return {};
}

/**
 * Divides a call's segments between the fused leaf kernel and the batched path.
 *
 * Anything outside the fused kernel's preconditions stays on the batched path, which handles
 * every shape this one does and more. Call-wide, all five must hold:
 *  - `same_ids`, since the kernel reads one id array as both operands. Only the pointers have to
 *    match call-wide; whether a given segment scores one range against itself is a per-segment
 *    question, asked below, so one chunked leaf does not cost its neighbours the fused path;
 *  - `k <= kFusedK`, since the kernel always selects `kFusedK` and can only drop from that;
 *  - `dim` a multiple of 16, since the mainloop steps the mma k-dimension by 16 and the chunk
 *    copy moves 8 halves at a time;
 *  - `dataset` 16-byte aligned, since the chunk copy reaches it through `cp.async` at a 16-byte
 *    width. With `dim` already a multiple of 16 halves every row starts at a multiple of 32
 *    bytes from the base, so the base's alignment is what the whole buffer's alignment rests on;
 *  - `dim` small enough that a Q tile stays resident.
 *
 * Then per segment: a non-empty candidate range that exactly coincides with the query range.
 * There is no width floor; a segment narrower than a tile wastes most of it but still runs here.
 *
 * The shared-memory query that picks `block_m` runs once here, not once per segment and not again
 * at launch.
 */
struct fused_plan {
  /** Segments the fused kernel will take. */
  std::vector<segment> fused;
  /** Indices of the remaining segments, for the batched path. */
  std::vector<int64_t> batched;
  /** Tile height the fused launch should use; 0 when `fused` is empty. */
  int block_m = 0;
};

inline auto plan_fused_segments(const half* dataset,
                                int64_t dim,
                                int64_t k,
                                bool same_ids,
                                const std::vector<segment>& segments) -> fused_plan
{
  fused_plan plan;
  plan.batched.reserve(segments.size());

  // The chunk copy reaches the dataset through `cp.async` at a 16-byte width, which the base
  // pointer has to be aligned for.
  constexpr auto kAlign = static_cast<uintptr_t>(sizeof(uint4));
  const bool usable =
    same_ids && k <= kFusedK && dim % 16 == 0 && reinterpret_cast<uintptr_t>(dataset) % kAlign == 0;
  plan.block_m = usable ? fused_leaf_tile_m(dim) : 0;

  for (size_t i = 0; i < segments.size(); i++) {
    const auto& s = segments[i];
    const bool eligible =
      s.cand_count > 0 && s.query_begin == s.cand_begin && s.query_count == s.cand_count;
    if (plan.block_m > 0 && eligible) {
      plan.fused.push_back(s);
    } else {
      plan.batched.push_back(static_cast<int64_t>(i));
    }
  }
  return plan;
}

/** Builds the tile list for `segs` and runs one fused launch over all of them. */
template <int BlockM>
inline void launch_fused_leaf_topk(const std::vector<segment>& segs,
                                   const half* dataset,
                                   const float* norms,
                                   const id_t* query_ids,
                                   const id_t* cand_ids,
                                   int64_t dim,
                                   int64_t k,
                                   bool exclude_self,
                                   id_t* out_ids,
                                   float* out_dists,
                                   id_t* out_cand_slots,
                                   cudaStream_t stream)
{
  using geom = fused_tile_geometry<BlockM>;
  if (segs.empty()) { return; }

  std::vector<segment_dev> h_segs(segs.size());
  std::vector<fused_tile> h_tiles;
  for (size_t i = 0; i < segs.size(); i++) {
    const auto& s = segs[i];
    h_segs[i]     = to_device(s);
    for (int64_t m = 0; m < s.query_count; m += geom::kBlockM) {
      h_tiles.push_back(fused_tile{static_cast<int32_t>(i), static_cast<int32_t>(m)});
    }
  }

  rmm::device_uvector<segment_dev> d_segs(h_segs.size(), stream);
  rmm::device_uvector<fused_tile> d_tiles(h_tiles.size(), stream);
  raft::update_device(d_segs.data(), h_segs.data(), h_segs.size(), stream);
  raft::update_device(d_tiles.data(), h_tiles.data(), h_tiles.size(), stream);

  const size_t smem = fused_smem_bytes<geom>(dim);
  RAFT_CUDA_TRY(launch_fused_leaf_topk(h_tiles.size(),
                                       kFusedThreads,
                                       smem,
                                       stream,
                                       BlockM,
                                       dataset,
                                       norms,
                                       query_ids,
                                       cand_ids,
                                       d_segs.data(),
                                       d_tiles.data(),
                                       dim,
                                       exclude_self,
                                       k,
                                       out_ids,
                                       out_dists,
                                       out_cand_slots));

  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/** Runs one fused launch at the tile height `plan_fused_segments` chose. */
inline void launch_fused_leaf_topk(int block_m,
                                   const std::vector<segment>& segs,
                                   const half* dataset,
                                   const float* norms,
                                   const id_t* query_ids,
                                   const id_t* cand_ids,
                                   int64_t dim,
                                   int64_t k,
                                   bool exclude_self,
                                   id_t* out_ids,
                                   float* out_dists,
                                   id_t* out_cand_slots,
                                   cudaStream_t stream)
{
  auto go = [&](auto tag) {
    launch_fused_leaf_topk<decltype(tag)::value>(segs,
                                                 dataset,
                                                 norms,
                                                 query_ids,
                                                 cand_ids,
                                                 dim,
                                                 k,
                                                 exclude_self,
                                                 out_ids,
                                                 out_dists,
                                                 out_cand_slots,
                                                 stream);
  };
  if (block_m == 256) {
    go(std::integral_constant<int, 256>{});
  } else if (block_m == 128) {
    go(std::integral_constant<int, 128>{});
  } else {
    RAFT_FAIL("gpipnn: no fused leaf tile fits dim %zu", static_cast<size_t>(dim));
  }
}

/** Gathers `n_slab_rows` padded rows, vectorized where the shapes allow it. */
inline void launch_gather_padded(const half* dataset,
                                 const id_t* ids,
                                 const segment_dev* segs,
                                 bool use_query_side,
                                 int64_t pad,
                                 int64_t dim,
                                 int64_t n_slab_rows,
                                 half* slab,
                                 cudaStream_t stream)
{
  if (n_slab_rows <= 0) { return; }
  // The 16-byte-per-thread gather needs both buffers aligned and a whole number of vectors a row.
  constexpr auto kAlign         = static_cast<uintptr_t>(sizeof(uint4));
  constexpr int64_t kHalfPerVec = static_cast<int64_t>(sizeof(uint4) / sizeof(half));
  if (dim % kHalfPerVec == 0 && reinterpret_cast<uintptr_t>(dataset) % kAlign == 0 &&
      reinterpret_cast<uintptr_t>(slab) % kAlign == 0) {
    const int64_t vecs_per_row = dim / kHalfPerVec;
    const int64_t total        = n_slab_rows * vecs_per_row;
    const int threads          = 256;
    // Four vectors per thread keeps several loads outstanding at every dimension; the cap stops
    // the grid growing with the slab.
    const int64_t blocks =
      std::clamp<int64_t>((total + threads * 4 - 1) / (threads * 4), 1, 262144);
    RAFT_CUDA_TRY(launch_gather_padded_vec(blocks,
                                           threads,
                                           0,
                                           stream,
                                           reinterpret_cast<const uint4*>(dataset),
                                           ids,
                                           segs,
                                           use_query_side,
                                           pad,
                                           vecs_per_row,
                                           n_slab_rows,
                                           reinterpret_cast<uint4*>(slab)));
  } else {
    const int threads = static_cast<int>(std::min<int64_t>(dim, 256));
    RAFT_CUDA_TRY(launch_gather_padded(
      n_slab_rows, threads, 0, stream, dataset, ids, segs, use_query_side, pad, dim, slab));
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/**
 * Determines if the error is caused by a decline of the L2 hint or an issue from another source.
 * If earlier asynchronous work causes a real failure, it can be missed or overwritten by the
 * error caused by a refusal of the L2 hint.
 */
inline auto is_l2_hint_refusal(cudaError_t err) -> bool
{
  return err == cudaErrorInvalidValue || err == cudaErrorUnsupportedLimit ||
         err == cudaErrorMemoryAllocation || err == cudaErrorNotSupported;
}

/**
 * Marks a buffer as persisting in L2 for as long as the guard lives.
 *
 * `dots` is the one buffer worth holding: the GEMM writes it and selection reads it straight back,
 * while the operand slabs are streamed once each.
 *
 * Purely a hint: it changes residency, never results. Every call that sets it up is therefore
 * best-effort, and a driver that declines one leaves the window inactive and that status cleared.
 */
class persisting_l2_window {
 public:
  persisting_l2_window(cudaStream_t stream, const void* ptr, int64_t bytes) : stream_(stream)
  {
    if (ptr == nullptr || bytes <= 0) { return; }
    int device = 0;
    RAFT_CUDA_TRY(cudaGetDevice(&device));
    int max_window = 0;
    RAFT_CUDA_TRY(cudaDeviceGetAttribute(&max_window, cudaDevAttrMaxPersistingL2CacheSize, device));
    if (max_window <= 0) { return; }

    // Names the first `max_window` bytes rather than spreading a hit ratio over the whole matrix,
    // which would let later rows evict earlier ones from the reserved lines.
    const int64_t window = std::min<int64_t>(bytes, max_window);

    // The carve-out is device-wide, so a concurrent build may already have raised it. Growing it
    // only when it is too small, and rolling back only a value this guard itself wrote, keeps two
    // builds from cutting each other's window short.
    size_t prior_limit  = 0;
    const auto read_err = cudaDeviceGetLimit(&prior_limit, cudaLimitPersistingL2CacheSize);
    if (read_err != cudaSuccess) {
      if (!is_l2_hint_refusal(read_err)) {
        raft::check_cuda_error(read_err, "cudaDeviceGetLimit(cudaLimitPersistingL2CacheSize)");
      }
      (void)cudaGetLastError();
      RAFT_LOG_DEBUG("gpipnn: L2 carve-out unreadable (%s); running without it",
                     cudaGetErrorString(read_err));
      return;
    }
    if (prior_limit < static_cast<size_t>(window)) {
      const auto limit_err =
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, static_cast<size_t>(window));
      if (limit_err != cudaSuccess) {
        if (!is_l2_hint_refusal(limit_err)) {
          raft::check_cuda_error(limit_err, "cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize)");
        }
        (void)cudaGetLastError();
        RAFT_LOG_DEBUG("gpipnn: L2 carve-out of %ld bytes refused (%s); running without it",
                       static_cast<long>(window),
                       cudaGetErrorString(limit_err));
        return;
      }
      prior_limit_ = prior_limit;
      set_limit_   = static_cast<size_t>(window);
      owns_limit_  = true;
    }

    // Saved so a window the caller set for its own reasons survives this guard.
    const auto prior_err =
      cudaStreamGetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &prior_attr_);
    if (prior_err != cudaSuccess) {
      // Ahead of the raise as well as the return: throwing here runs no destructor, so the
      // carve-out would stay raised for the rest of the process.
      restore_limit();
      if (!is_l2_hint_refusal(prior_err)) {
        raft::check_cuda_error(prior_err,
                               "cudaStreamGetAttribute(cudaStreamAttributeAccessPolicyWindow)");
      }
      (void)cudaGetLastError();
      RAFT_LOG_DEBUG("gpipnn: stream access policy unreadable (%s); running without it",
                     cudaGetErrorString(prior_err));
      return;
    }

    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr  = const_cast<void*>(ptr);
    attr.accessPolicyWindow.num_bytes = static_cast<size_t>(window);
    // Window and carve-out are the same size, so the ratio has nothing to ration.
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp  = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    const auto attr_err =
      cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    if (attr_err != cudaSuccess) {
      restore_limit();
      if (!is_l2_hint_refusal(attr_err)) {
        raft::check_cuda_error(attr_err,
                               "cudaStreamSetAttribute(cudaStreamAttributeAccessPolicyWindow)");
      }
      (void)cudaGetLastError();
      RAFT_LOG_DEBUG("gpipnn: L2 access-policy window refused (%s); running without it",
                     cudaGetErrorString(attr_err));
      return;
    }
    active_ = true;
  }

  ~persisting_l2_window()
  {
    // Reported rather than raised throughout: this can run while an exception from the batch loop
    // propagates, and losing that to report a failed cache hint would be a poor trade.
    if (active_) {
      RAFT_CUDA_TRY_NO_THROW(
        cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &prior_attr_));
    }
    restore_limit();
  }

  persisting_l2_window(const persisting_l2_window&)                    = delete;
  persisting_l2_window(persisting_l2_window&&)                         = delete;
  auto operator=(const persisting_l2_window&) -> persisting_l2_window& = delete;
  auto operator=(persisting_l2_window&&) -> persisting_l2_window&      = delete;

 private:
  /**
   * Puts the device-wide carve-out back, but only if it still holds this guard's value.
   *
   * Also reached from the destructor, so a failure is reported and left pending for whatever the
   * caller does next rather than raised or swallowed here. A failed read leaves `current` at 0,
   * which never matches the nonzero `set_limit_`, so the rollback is skipped on its own.
   */
  void restore_limit()
  {
    if (!owns_limit_) { return; }
    owns_limit_    = false;
    size_t current = 0;
    RAFT_CUDA_TRY_NO_THROW(cudaDeviceGetLimit(&current, cudaLimitPersistingL2CacheSize));
    // Anything else means a concurrent build raised it further and is still relying on it.
    if (current != set_limit_) { return; }
    RAFT_CUDA_TRY_NO_THROW(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, prior_limit_));
  }

  cudaStream_t stream_ = nullptr;
  cudaStreamAttrValue prior_attr_{};
  size_t prior_limit_ = 0;
  size_t set_limit_   = 0;
  bool owns_limit_    = false;
  bool active_        = false;
};

/** Returns the working-set budget in bytes, used to bound how many segments run at once. */
inline auto l2_cache_bytes() -> int64_t
{
  // Divisor applied to L2 before it becomes the budget. Operands and scores count against the same
  // budget, so at 1 the GEMM slabs and score matrix contend for the same cache.
  constexpr int64_t kL2BudgetDiv = 2;

  int device = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&device));
  int l2 = 0;
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device));
  // Fall back to a conservative 8 MiB if the driver reports nothing useful.
  const int64_t bytes = l2 > 0 ? static_cast<int64_t>(l2) : (8 << 20);
  return bytes / kL2BudgetDiv;
}

/**
 * Largest number of query rows one segment scoring against `cand_count` candidates can carry
 * with its own working set still inside `budget`.
 *
 * Inverts the batch planner's cost formula at one segment, where the candidate slab is fixed and
 * every other term is linear in the query count. Both slabs are counted even where only one will
 * be gathered: whether a call is a self-join depends on whether this bound leaves its queries in
 * a single chunk. Never returns less than 1.
 */
inline auto max_query_chunk(int64_t budget, int64_t cand_count, int64_t dim) -> int64_t
{
  const int64_t per_query =
    cand_count * static_cast<int64_t>(sizeof(float)) + dim * static_cast<int64_t>(sizeof(half));
  const int64_t cand_fixed = cand_count * dim * static_cast<int64_t>(sizeof(half));
  return std::max<int64_t>(1, (budget - cand_fixed) / per_query);
}

/** One batched launch: a window of the size-sorted order, and the extents every member pads to. */
struct batch {
  size_t begin;
  size_t end;
  int64_t query_pad;
  int64_t cand_pad;
};

/** A batched-path schedule, and the buffer sizes that cover every batch in it. */
struct batch_plan {
  std::vector<int64_t> order;  // Segment indices, in the order the batches walk them
  std::vector<batch> batches;
  int64_t query_slab = 0;  // Halves
  int64_t cand_slab  = 0;  // Halves; zero on a self-join, which reuses the query slab
  int64_t dots       = 0;  // Floats
};

/**
 * Groups `order`'s segments into batches that each fit the L2 working-set budget.
 *
 * Every batch is planned before any runs so the device buffers can be sized once for the largest.
 * Sizing them per batch would mean a fresh allocation and copy almost every time, since the
 * size-sorted order makes the widths only grow.
 */
inline auto plan_batches(const std::vector<segment>& segments,
                         std::vector<int64_t>&& order,
                         int64_t dim,
                         bool self_join) -> batch_plan
{
  batch_plan out;
  out.order = std::move(order);

  // Increasing size order keeps each batch's padded width close to its members' true sizes.
  // Padding waste is quadratic in the width.
  std::sort(out.order.begin(), out.order.end(), [&](int64_t a, int64_t b) {
    return segments[a].cand_count < segments[b].cand_count;
  });

  // Budget the in-flight operands and score matrices against L2 so the intermediate matrices
  // stay out of DRAM.
  const int64_t budget = l2_cache_bytes();

  // Batched extents round up to a multiple of this, which 16-byte-aligns the score matrix's
  // leading dimension and batch stride.
  constexpr int64_t kPadMultiple = 8;
  const auto pad_up              = [](int64_t n) {
    return (n + kPadMultiple - 1) / kPadMultiple * kPadMultiple;
  };

  for (size_t pos = 0; pos < out.order.size();) {
    // Grow the batch while the operands and score matrices still fit the budget, recomputing the
    // padded extents as we extend.
    int64_t query_pad = 0;
    int64_t cand_pad  = 0;
    size_t end        = pos;
    while (end < out.order.size()) {
      const auto& s    = segments[out.order[end]];
      const int64_t qp = pad_up(std::max(query_pad, s.query_count));
      const int64_t cp = pad_up(std::max(cand_pad, s.cand_count));
      const int64_t n  = static_cast<int64_t>(end - pos) + 1;
      // Operands and scores are both live across the GEMM, so they add rather than max, and
      // every term is linear in the batch size. A self-join gathers one slab and uses it twice.
      // The operand term is what keeps high-dimensional data inside the budget: it overtakes the
      // score term once `dim` exceeds roughly `1.5 * cp`.
      const int64_t cost =
        n * (qp * cp * static_cast<int64_t>(sizeof(float)) +
             (self_join ? qp : qp + cp) * dim * static_cast<int64_t>(sizeof(half)));
      if (end > pos && cost > budget) { break; }
      query_pad = qp;
      cand_pad  = cp;
      end++;
    }
    const int64_t nb   = static_cast<int64_t>(end - pos);
    const int64_t rows = nb * query_pad;
    out.query_slab     = std::max(out.query_slab, rows * dim);
    out.dots           = std::max(out.dots, rows * cand_pad);
    if (!self_join) { out.cand_slab = std::max(out.cand_slab, nb * cand_pad * dim); }
    out.batches.push_back(batch{pos, end, query_pad, cand_pad});
    pos = end;
  }
  return out;
}

/**
 * For every query row in every segment, finds the `k` nearest candidates within that row's own
 * segment.
 *
 * Output order follows `query_ids`, not the order segments happened to be processed in. Rows with
 * fewer than `k` usable candidates get `kInvalidId` in the surplus slots.
 *
 * @param[in] dataset half-precision scoring operand [n_rows, dim]
 * @param[in] norms fp32 squared row norms of `dataset` [n_rows]
 * @param[in] query_ids concatenated query row ids across all segments
 * @param[in] cand_ids concatenated candidate row ids across all segments
 * @param[in] segments host-side segment descriptors
 * @param[in] k neighbors per query row
 * @param[in] exclude_self drop candidates whose id equals the query's own id
 * @param[out] out_ids [total_queries, k] global candidate ids
 * @param[out] out_dists optional [total_queries, k] fp32 squared L2 distances, in the expanded
 *             form described on `fused_topk_kernel`. Not computed when omitted.
 * @param[out] out_cand_slots optional [total_queries, k] position of the selected candidate
 *             within `cand_ids`. Two segments can name the same point as a candidate, so this
 *             is what distinguishes "leader X of bucket A" from "leader X of bucket B".
 */
inline void segmented_topk(
  raft::resources const& res,
  raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
  raft::device_vector_view<const float, int64_t> norms,
  raft::device_vector_view<const id_t, int64_t> query_ids,
  raft::device_vector_view<const id_t, int64_t> cand_ids,
  const std::vector<segment>& segments,
  int64_t k,
  bool exclude_self,
  raft::device_matrix_view<id_t, int64_t, raft::row_major> out_ids,
  std::optional<raft::device_matrix_view<float, int64_t, raft::row_major>> out_dists,
  std::optional<raft::device_matrix_view<id_t, int64_t, raft::row_major>> out_cand_slots =
    std::nullopt)
{
  if (segments.empty()) { return; }
  const int64_t dim = dataset.extent(1);
  auto stream       = raft::resource::get_cuda_stream(res).get();
  RAFT_EXPECTS(cand_ids.extent(0) < static_cast<int64_t>(kInvalidId),
               "gpipnn: too many candidate slots to address with a 32-bit id");
  // `check_params` bounds the fanouts and `leaf_degree`, which are the only sources of `k`, so a
  // violation here means a caller inside the builder, not a user.
  RAFT_EXPECTS(k >= 1 && k <= kMaxSelectK,
               "gpipnn: segmented_topk supports k in [1, %zu] (got %zu)",
               static_cast<size_t>(kMaxSelectK),
               static_cast<size_t>(k));

  // Both paths need the two id arrays to be one array, which is what `leaf_pick_range` passes.
  // Detected here rather than asserted by the caller, so the equality stays a checked fact.
  const bool same_ids = query_ids.data_handle() == cand_ids.data_handle();

  // The batched path additionally needs *every* segment to score one range against itself, since
  // it gathers a single slab and hands it to the GEMM as both operands. The fused path does not:
  // it takes segments one at a time, so it tests the same ranges per segment and a leaf that had
  // to be chunked costs only itself.
  bool self_join = same_ids;
  for (const auto& s : segments) {
    self_join = self_join && s.query_begin == s.cand_begin && s.query_count == s.cand_count;
  }

  // Segments the fused leaf kernel can take leave the batched path entirely: it works from the
  // dataset itself and shares none of the buffers the batch planner budgets. Partitioning up
  // front keeps the two paths from having to agree about anything.
  auto fused  = plan_fused_segments(dataset.data_handle(), dim, k, same_ids, segments);
  auto& order = fused.batched;
  if (!fused.fused.empty()) {
    launch_fused_leaf_topk(fused.block_m,
                           fused.fused,
                           dataset.data_handle(),
                           norms.data_handle(),
                           query_ids.data_handle(),
                           cand_ids.data_handle(),
                           dim,
                           k,
                           exclude_self,
                           out_ids.data_handle(),
                           out_dists.has_value() ? out_dists->data_handle() : nullptr,
                           out_cand_slots.has_value() ? out_cand_slots->data_handle() : nullptr,
                           stream);
  }
  if (order.empty()) { return; }

  const batch_plan plan = plan_batches(segments, std::move(order), dim, self_join);

  // Every batch's descriptors are a contiguous window of the size-sorted order, so the whole array
  // goes up in one transfer and each batch is handed a pointer into it.
  std::vector<segment_dev> h_segs(plan.order.size());
  for (size_t i = 0; i < plan.order.size(); i++) {
    h_segs[i] = to_device(segments[plan.order[i]]);
  }
  rmm::device_uvector<segment_dev> d_segs(h_segs.size(), stream);
  raft::update_device(d_segs.data(), h_segs.data(), h_segs.size(), stream);

  rmm::device_uvector<half> query_slab(plan.query_slab, stream);
  rmm::device_uvector<half> cand_slab(plan.cand_slab, stream);
  rmm::device_uvector<float> dots(plan.dots, stream);

  // Every batch scores into the same allocation, so one window covers the whole loop.
  const persisting_l2_window dots_window(
    stream, dots.data(), plan.dots * static_cast<int64_t>(sizeof(float)));

  for (const auto& b : plan.batches) {
    const int64_t query_pad  = b.query_pad;
    const int64_t cand_pad   = b.cand_pad;
    const int64_t nb         = static_cast<int64_t>(b.end - b.begin);
    const int64_t rows       = nb * query_pad;
    const segment_dev* b_seg = d_segs.data() + b.begin;
    launch_gather_padded(dataset.data_handle(),
                         query_ids.data_handle(),
                         b_seg,
                         true,
                         query_pad,
                         dim,
                         rows,
                         query_slab.data(),
                         stream);
    // A self-join's two slabs are the same rows in the same padded layout, so the second gather
    // would write the bytes the first just wrote.
    const half* cand_operand = query_slab.data();
    if (!self_join) {
      launch_gather_padded(dataset.data_handle(),
                           cand_ids.data_handle(),
                           b_seg,
                           false,
                           cand_pad,
                           dim,
                           nb * cand_pad,
                           cand_slab.data(),
                           stream);
      cand_operand = cand_slab.data();
    }

    // Row-major out[q, c] = <query[q], cand[c]> expressed column-major, following the same
    // operand swap cuVS uses in unfused_distance_nn.
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    auto cublas_h     = raft::resource::get_cublas_handle(res);
    RAFT_CUBLAS_TRY(cublasSetStream(cublas_h, stream));
    RAFT_CUBLAS_TRY(cublasGemmStridedBatchedEx(cublas_h,
                                               CUBLAS_OP_T,
                                               CUBLAS_OP_N,
                                               static_cast<int>(cand_pad),
                                               static_cast<int>(query_pad),
                                               static_cast<int>(dim),
                                               &alpha,
                                               cand_operand,
                                               CUDA_R_16F,
                                               static_cast<int>(dim),
                                               (self_join ? query_pad : cand_pad) * dim,
                                               query_slab.data(),
                                               CUDA_R_16F,
                                               static_cast<int>(dim),
                                               query_pad * dim,
                                               &beta,
                                               dots.data(),
                                               CUDA_R_32F,
                                               static_cast<int>(cand_pad),
                                               query_pad * cand_pad,
                                               static_cast<int>(nb),
                                               CUBLAS_COMPUTE_32F,
                                               CUBLAS_GEMM_DEFAULT));

    // Select at the smallest instantiated list length that covers `k`; the per-lane register
    // lists make the length a template parameter. `check_params` bounds `k` at `kMaxSelectK`.
    constexpr int kWarpsPerBlock = 8;
    const int threads            = kWarpsPerBlock * 32;
    const int64_t blocks         = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
    auto select                  = [&](auto tag) {
      RAFT_CUDA_TRY(
        launch_fused_topk(blocks,
                          threads,
                          0,
                          raft::resource::get_cuda_stream(res).get(),
                          decltype(tag)::value,
                          dots.data(),
                          norms.data_handle(),
                          query_ids.data_handle(),
                          cand_ids.data_handle(),
                          b_seg,
                          rows,
                          query_pad,
                          cand_pad,
                          exclude_self,
                          k,
                          out_ids.data_handle(),
                          out_dists.has_value() ? out_dists->data_handle() : nullptr,
                          out_cand_slots.has_value() ? out_cand_slots->data_handle() : nullptr));
    };
    if (k <= 4) {
      select(std::integral_constant<int, 4>{});
    } else if (k <= 16) {
      select(std::integral_constant<int, 16>{});
    } else {
      select(std::integral_constant<int, 32>{});
    }
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
}

/**
 * A set of point runs: `members` holds point ids grouped by run, and run `r` occupies
 * `members[offsets[r] .. offsets[r+1])`. After ball carving finishes, each run is a leaf.
 *
 * Offsets are mirrored on the host because every round has to decide, per run, how many leaders
 * to sample and how to chunk its queries.
 */
struct runs {
  rmm::device_uvector<id_t> members;
  rmm::device_uvector<int64_t> offsets;
  std::vector<int64_t> h_offsets;
  /**
   * Top-level bucket each run descends from, one entry per run.
   *
   * Round 0's runs are the top-level buckets by definition; every later round copies a parent's
   * entry down to the runs it subdivides into, so a leaf's entry names the one bucket its points
   * were drawn from. Slots are allocated in input-run order, which keeps a bucket's runs
   * contiguous and these ids non-decreasing.
   *
   * Host-only: nothing on the device needs it. Two things read it, both to keep a bucket's
   * subtree reproducible on its own: `merge_undersized` stops at bucket boundaries, since a leaf
   * fused from two buckets could not be rebuilt from either one alone, and `run_sampling_seed`
   * names runs by it so that carving a bucket in isolation samples the same leaders.
   */
  std::vector<int64_t> h_bucket;

  explicit runs(cuda::stream_ref stream) : members(0, stream), offsets(0, stream) {}

  [[nodiscard]] auto count() const -> int64_t
  {
    return h_offsets.empty() ? 0 : static_cast<int64_t>(h_offsets.size()) - 1;
  }
  [[nodiscard]] auto size_of(int64_t r) const -> int64_t { return h_offsets[r + 1] - h_offsets[r]; }
  [[nodiscard]] auto total() const -> int64_t { return h_offsets.empty() ? 0 : h_offsets.back(); }
};

/** Statistics gathered while carving, surfaced for diagnostics and for tests to assert on. */
struct carve_stats {
  int64_t rounds_run     = 0;
  int64_t chopped_runs   = 0;
  int64_t merged_runs    = 0;
  int64_t oversized_left = 0;
};

/**
 * Replaces the host-side run layout and pushes the offsets to the device.
 *
 * Offsets and bucket ids travel together so a step that rewrites one cannot forget the other;
 * they are the two halves of the same description of where each run sits and where it came from.
 *
 * The sync is what lets the next call move a fresh vector into `h_offsets`: the copy reads
 * pageable host memory, so the old buffer has to survive until it completes. It costs one stream
 * sync per carve round against a round that is otherwise several GEMMs long.
 */
inline void set_layout(raft::resources const& res,
                       runs& r,
                       std::vector<int64_t>&& offsets,
                       std::vector<int64_t>&& bucket)
{
  RAFT_EXPECTS(bucket.size() + 1 == offsets.size(),
               "gpipnn: %zu run offsets do not describe %zu buckets",
               offsets.size(),
               bucket.size());
  auto stream = raft::resource::get_cuda_stream(res).get();
  r.h_offsets = std::move(offsets);
  r.h_bucket  = std::move(bucket);
  r.offsets.resize(r.h_offsets.size(), stream);
  raft::update_device(
    r.offsets.data(), r.h_offsets.data(), static_cast<int64_t>(r.h_offsets.size()), stream);
  raft::resource::sync_stream(res);
}

/**
 * The seed run `rank` of bucket `bucket` samples its leaders from, in a round seeded `round_seed`.
 *
 * Addressing the run by the bucket it descends from and its rank within that bucket, rather than
 * by its position in the round's flattened run array, is what lets a bucket be carved on its own
 * and reach the same partition it would have reached as part of the whole dataset. The array
 * position shifts when other buckets are absent; neither of these does, because slots are
 * allocated in input-run order and so a bucket's runs stay contiguous and in a stable order.
 * A build that splits buckets across workers has to keep naming them by their global ids for
 * that to hold, since relabelling a bucket reseeds its whole subtree.
 *
 * A splitmix64 finalizer over the two mixed in on distinct odd constants; sampling only needs
 * decorrelation across runs, not stream quality.
 */
inline auto run_sampling_seed(uint64_t round_seed, int64_t bucket, int64_t rank) -> uint64_t
{
  uint64_t h = round_seed ^ (static_cast<uint64_t>(bucket) * 0x9e3779b97f4a7c15ULL) ^
               (static_cast<uint64_t>(rank) * 0xc2b2ae3d27d4eb4fULL);
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ULL;
  h ^= h >> 27;
  return h;
}

/**
 * Sorts the first `n_total` (slot, point) pairs by slot, then derives run offsets from the
 * equal-slot runs among the first `n_valid` of them.
 *
 * `slot_bucket` names the top-level bucket behind each slot, one entry per slot, and the runs
 * that come out inherit it.
 *
 * CUB's radix sort is stable, so identical keys keep their emission order and the resulting
 * partition is reproducible across runs.
 */
inline void group_pairs_into_runs(raft::resources const& res,
                                  rmm::device_uvector<id_t>& keys,
                                  rmm::device_uvector<id_t>& vals,
                                  int64_t n_total,
                                  int64_t n_valid,
                                  const std::vector<int64_t>& slot_bucket,
                                  runs& out)
{
  auto stream           = raft::resource::get_cuda_stream(res).get();
  const int64_t n_slots = static_cast<int64_t>(slot_bucket.size());
  if (n_valid == 0) {
    out.members.resize(0, stream);
    set_layout(res, out, std::vector<int64_t>{0}, {});
    return;
  }

  // Real slots are below `n_slots`, so only those bits can separate two keys; `kInvalidId` keeps
  // its all-ones value and still sorts last.
  rmm::device_uvector<int64_t> slot_begin(n_slots + 1, stream);
  auto sort_slots = [&](auto& slot_keys) {
    radix_sort_pairs_inplace(stream, slot_keys, vals, n_total, std::max(1, key_bits(n_slots)));
    lower_bound_shifted_device(
      stream, slot_keys.data(), n_valid, n_slots + 1, 0, slot_begin.data());
  };
  if (n_total <= std::numeric_limits<int>::max()) {
    sort_slots(keys);
  } else {
    // The shared u32 sort takes an int count. Reuse the edge sorter for larger fanouts.
    rmm::device_uvector<uint64_t> wide(n_total, stream);
    RAFT_CUDA_TRY(widen_keys(keys.data(), wide.data(), n_total, stream));
    keys.resize(0, stream);
    keys.shrink_to_fit(stream);
    sort_slots(wide);
  }
  std::vector<int64_t> h_slot_begin(n_slots + 1);
  raft::update_host(h_slot_begin.data(), slot_begin.data(), n_slots + 1, stream);
  raft::resource::sync_stream(res);

  // Runs in increasing slot order, skipping empty slots. Empty slots are zero wide, so the
  // non-empty ones are adjacent and the boundaries are just their start offsets.
  std::vector<int64_t> h_offsets;
  std::vector<int64_t> h_bucket;
  for (int64_t s = 0; s < n_slots; s++) {
    if (h_slot_begin[s + 1] > h_slot_begin[s]) {
      h_offsets.push_back(h_slot_begin[s]);
      h_bucket.push_back(slot_bucket[s]);
    }
  }
  h_offsets.push_back(n_valid);

  vals.resize(n_valid, stream);
  out.members = std::move(vals);
  set_layout(res, out, std::move(h_offsets), std::move(h_bucket));
}

/** How one assign-then-sort round chooses its leader counts. */
struct round_config {
  /** Neighbours each member is assigned to. Values above 1 create the overlap the graph needs. */
  int64_t fanout;
  /** Runs at or below this size pass through untouched. */
  int64_t split_above;
  /** Desired size of the runs this round produces. */
  int64_t target_size;
  /** Hard cap on leaders per run; bounds the top-level round. */
  int64_t max_leaders;
};

/**
 * Runs one assign-then-sort round: subdivide every run larger than `cfg.split_above` by
 * sampling leaders inside it and assigning each member to its `cfg.fanout` nearest, then
 * regroup all assignments into new runs.
 *
 * This is the flattened form of the CPU algorithm's recursion (GPiPNN Sec 5.1): the whole
 * dataset advances one level per call instead of descending one subtree at a time. With
 * `fanout > 1` the round creates overlap; with `fanout == 1` it purely subdivides, which is how
 * the oversized tail is brought under the size bound.
 *
 * Slot ids are allocated in input-run order, so the sorted output keeps runs descending from
 * the same parent adjacent and leaves `runs::h_bucket` non-decreasing. Undersized-run merging
 * depends on both.
 */
inline void assign_then_sort_round(
  raft::resources const& res,
  raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
  raft::device_vector_view<const float, int64_t> norms,
  const runs& in,
  const round_config& cfg,
  uint64_t seed,
  runs& out)
{
  auto stream          = raft::resource::get_cuda_stream(res).get();
  const int64_t n_runs = in.count();
  const int64_t fanout = cfg.fanout;
  const int64_t n_rows = in.total();
  if (n_runs == 0) {
    set_layout(res, out, std::vector<int64_t>{0}, {});
    return;
  }

  // Reserve slots: one per pass-through run, `n_sub` per run being subdivided. A slot inherits
  // its run's bucket, which is how the top-level grouping survives a round.
  std::vector<run_plan> h_plan(n_runs);
  std::vector<int64_t> slot_bucket;
  slot_bucket.reserve(n_runs);
  int64_t total_slots = 0;
  // `h_bucket` is non-decreasing, so a run's rank within its bucket is a running count that
  // resets at each boundary.
  int64_t rank_in_bucket = 0;
  for (int64_t r = 0; r < n_runs; r++) {
    const int64_t bucket = in.h_bucket[r];
    if (r > 0 && bucket != in.h_bucket[r - 1]) { rank_in_bucket = 0; }
    const int64_t size = in.size_of(r);
    run_plan& p        = h_plan[r];
    p.member_begin     = in.h_offsets[r];
    p.member_count     = size;
    p.slot_begin       = total_slots;
    p.seed             = run_sampling_seed(seed, bucket, rank_in_bucket);
    rank_in_bucket++;
    // A run must offer at least `fanout` leaders, so
    // one too small to do that passes through even if it exceeds the size threshold.
    const int64_t max_sub = std::min(cfg.max_leaders, size);
    if (size <= cfg.split_above || max_sub < fanout) {
      p.is_split   = false;
      p.slot_count = 1;
      slot_bucket.push_back(bucket);
      total_slots += 1;
      continue;
    }
    // Overlap multiplies the member count by `fanout`
    int64_t n_sub = (size * fanout + cfg.target_size - 1) / cfg.target_size;
    n_sub         = std::clamp<int64_t>(n_sub, fanout, max_sub);
    p.is_split    = true;
    p.slot_count  = n_sub;
    slot_bucket.insert(slot_bucket.end(), static_cast<size_t>(n_sub), bucket);
    total_slots += n_sub;
  }
  RAFT_EXPECTS(total_slots < static_cast<int64_t>(kInvalidId),
               "gpipnn: partition produced too many buckets to address with a 32-bit id");

  rmm::device_uvector<run_plan> d_plan(n_runs, stream);
  raft::update_device(d_plan.data(), h_plan.data(), n_runs, stream);

  rmm::device_uvector<id_t> leaders(total_slots, stream);
  RAFT_CUDA_TRY(launch_sample_leaders(n_runs,
                                      128,
                                      0,
                                      raft::resource::get_cuda_stream(res).get(),
                                      in.members.data(),
                                      d_plan.data(),
                                      n_runs,
                                      leaders.data()));

  // Chunk each run's queries so no segment's working set overruns the L2 cache budget. All chunks
  // of a run share its leader range, which lets one dense call serve every run at once.
  const int64_t budget = l2_cache_bytes();
  const int64_t dim    = dataset.extent(1);
  std::vector<segment> segments;
  for (const auto& p : h_plan) {
    if (!p.is_split) { continue; }
    const int64_t max_chunk = std::min(max_query_chunk(budget, p.slot_count, dim), p.member_count);
    for (int64_t q = 0; q < p.member_count; q += max_chunk) {
      segments.push_back(segment{
        p.member_begin + q, std::min(max_chunk, p.member_count - q), p.slot_begin, p.slot_count});
    }
  }

  // Selection results are indexed by the query's position in `in.members`, so rows belonging to
  // pass-through runs are never written and never read. Only the assigned slot matters, so no
  // distances are needed.
  const int64_t n_total = n_rows * fanout;
  rmm::device_uvector<id_t> keys(n_total, stream);
  rmm::device_uvector<id_t> vals(n_total, stream);
  {
    rmm::device_uvector<id_t> sel_ids(n_total, stream);
    rmm::device_uvector<id_t> sel_slots(n_total, stream);

    segmented_topk(res,
                   dataset,
                   norms,
                   raft::make_device_vector_view<const id_t, int64_t>(in.members.data(), n_rows),
                   raft::make_device_vector_view<const id_t, int64_t>(leaders.data(), total_slots),
                   segments,
                   fanout,
                   false,
                   raft::make_device_matrix_view<id_t, int64_t>(sel_ids.data(), n_rows, fanout),
                   std::nullopt,
                   raft::make_device_matrix_view<id_t, int64_t>(sel_slots.data(), n_rows, fanout));

    // The id half is never consulted, so it is released before the sort to reduce peak memory
    // usage.
    sel_ids.resize(0, stream);
    sel_ids.shrink_to_fit(stream);

    // Slices per run, so a round with too few runs to fill the device still gets a full grid. The
    // 65535 cap on `gridDim.y` is why the kernel keeps a grid-stride loop.
    int device = 0;
    RAFT_CUDA_TRY(cudaGetDevice(&device));
    int sms = 0;
    RAFT_CUDA_TRY(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    const int64_t want_blocks = (sms > 0 ? static_cast<int64_t>(sms) : 64) * 32;
    const int64_t slices =
      std::clamp<int64_t>(want_blocks / std::max<int64_t>(1, n_runs), 1, 65535);
    const dim3 emit_grid(static_cast<unsigned>(n_runs), static_cast<unsigned>(slices));
    RAFT_CUDA_TRY(launch_emit_pairs(emit_grid,
                                    128,
                                    0,
                                    raft::resource::get_cuda_stream(res).get(),
                                    in.members.data(),
                                    d_plan.data(),
                                    sel_slots.data(),
                                    n_runs,
                                    fanout,
                                    keys.data(),
                                    vals.data()));
  }

  const int64_t n_invalid = count_equal(res, keys.data(), n_total, kInvalidId);
  group_pairs_into_runs(res, keys, vals, n_total, n_total - n_invalid, slot_bucket, out);
}

/** Slices runs still above `max_size` into fixed-size chunks. */
inline void chop_oversized(raft::resources const& res, runs& r, int64_t max_size, int64_t& chopped)
{
  std::vector<int64_t> fixed;
  std::vector<int64_t> bucket;
  fixed.reserve(r.h_offsets.size());
  bucket.reserve(r.h_bucket.size());
  fixed.push_back(0);
  for (int64_t i = 0; i < r.count(); i++) {
    const int64_t begin = r.h_offsets[i];
    const int64_t size  = r.size_of(i);
    if (size <= max_size) {
      fixed.push_back(begin + size);
      bucket.push_back(r.h_bucket[i]);
      continue;
    }
    chopped++;
    for (int64_t o = 0; o < size; o += max_size) {
      fixed.push_back(begin + std::min(o + max_size, size));
      // Chunks are subsets of the run they came from, so they stay in its bucket.
      bucket.push_back(r.h_bucket[i]);
    }
  }
  set_layout(res, r, std::move(fixed), std::move(bucket));
}

/**
 * Merges consecutive runs below `min_size` into their neighbours, up to `max_size`.
 *
 * A merge never reaches across a top-level bucket, so every leaf still draws its points from
 * exactly one of them. That is the property an out-of-core or multi-GPU build would rely on to
 * hand a bucket to one worker and have it produce the same leaves the single-GPU build does; a
 * leaf stitched from two buckets could not be rebuilt from either one. Each bucket's last run
 * may be left under `min_size` as a result, which is at most one undersized leaf per bucket
 * against the tens to hundreds of leaves a bucket holds.
 */
inline void merge_undersized(
  raft::resources const& res, runs& r, int64_t min_size, int64_t max_size, int64_t& merged)
{
  std::vector<int64_t> fixed;
  std::vector<int64_t> bucket;
  fixed.reserve(r.h_offsets.size());
  bucket.reserve(r.h_bucket.size());
  fixed.push_back(0);
  int64_t i = 0;
  while (i < r.count()) {
    const int64_t b = r.h_bucket[i];
    int64_t end     = i;
    int64_t size    = 0;
    while (end < r.count() && r.h_bucket[end] == b && size < min_size &&
           size + r.size_of(end) <= max_size) {
      size += r.size_of(end);
      end++;
    }
    if (end == i) {  // A single run already large enough to stand alone.
      end = i + 1;
    }
    if (end > i + 1) { merged += end - i; }
    fixed.push_back(r.h_offsets[end]);
    bucket.push_back(b);
    i = end;
  }
  set_layout(res, r, std::move(fixed), std::move(bucket));
}

/** Runs still above the size bound. */
inline auto count_oversized(const runs& r, int64_t max_size) -> int64_t
{
  int64_t n = 0;
  for (int64_t i = 0; i < r.count(); i++) {
    if (r.size_of(i) > max_size) { n++; }
  }
  return n;
}

/**
 * Partitions the dataset into small overlapping leaves by flattened randomized ball carving.
 *
 * Two overlap-creating rounds produce the leaves; further rounds, if the size bound is still
 * violated, subdivide with fanout 1 and touch only the shrinking oversized tail. Chopping is a
 * last-resort backstop because its chunks are arbitrary subsets rather than balls.
 */
inline auto ball_carve(raft::resources const& res,
                       raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
                       raft::device_vector_view<const float, int64_t> norms,
                       const index_params& params,
                       carve_stats& stats) -> runs
{
  auto stream            = raft::resource::get_cuda_stream(res).get();
  const int64_t n_rows   = dataset.extent(0);
  const int64_t max_leaf = params.max_leaf_size;
  const int64_t target =
    (static_cast<int64_t>(params.min_leaf_size) + static_cast<int64_t>(params.max_leaf_size)) / 2;

  // Seed with a single run holding every point in id order.
  runs cur(stream);
  cur.members.resize(n_rows, stream);
  iota_u32_device(stream, cur.members.data(), n_rows);
  set_layout(res, cur, std::vector<int64_t>{0, n_rows}, std::vector<int64_t>{0});

  // A dataset that already fits in one leaf needs no carving.
  if (n_rows <= max_leaf) { return cur; }

  // Round 0's leader count: sized by rate, floored at the fanout and capped by `max_leaders`.
  // The cap is what keeps the top level from widening, since round 0 scores every point against
  // every leader and so costs `n_rows * n_leaders * dim`.
  const int64_t n_leaders =
    std::clamp<int64_t>(static_cast<int64_t>(params.leader_fraction * static_cast<float>(n_rows)),
                        params.fanout_level0,
                        std::min<int64_t>(params.max_leaders, n_rows));

  auto config_for = [&](int64_t round) -> round_config {
    switch (round) {
      case 0:  // A global leader sample, carving the dataset into the top-level buckets.
        return round_config{
          static_cast<int64_t>(params.fanout_level0),
          /* split_above */ max_leaf,
          /* target_size */ std::max<int64_t>(1, n_rows * params.fanout_level0 / n_leaders),
          /* max_leaders */ n_leaders};
      case 1:  // Bucket-local sub-leaders, sized to land the resulting leaves near `target`.
        return round_config{static_cast<int64_t>(params.fanout_level1),
                            /* split_above */ target,
                            /* target_size */ target,
                            /* max_leaders */ params.max_leaders};
      default:  // Size-driven subdivision. Fanout 1, so it only subdivides and adds no overlap.
        return round_config{/* fanout */ 1,
                            /* split_above */ max_leaf,
                            /* target_size */ target,
                            /* max_leaders */ params.max_leaders};
    }
  };

  // Rounds 2 and up draw from `seed + 2 + <rounds already run>`, which was 2 by the time the
  // first of them ran, so the sequence is seed, seed+1, seed+4, seed+5 and so on. The gap is an
  // accident of how the counter was spelled, kept because closing it would reseed every build
  // that needs more than two rounds.
  auto seed_for = [&](int64_t round) -> uint64_t {
    return params.seed + static_cast<uint64_t>(round < 2 ? round : round + 2);
  };

  // The two overlap-creating rounds are unconditional; `max_rounds` bounds only the subdivision
  // rounds after them, and those stop as soon as nothing is oversized.
  const int64_t n_rounds = std::max<int64_t>(2, static_cast<int64_t>(params.max_rounds));
  for (int64_t round = 0; round < n_rounds; round++) {
    if (round >= 2 && count_oversized(cur, max_leaf) == 0) { break; }
    runs next(stream);
    assign_then_sort_round(res, dataset, norms, cur, config_for(round), seed_for(round), next);
    cur = std::move(next);
    if (round == 0) {
      // Round 0's runs are the top-level buckets, so each becomes its own; the rounds after this
      // one only carry these ids down. Host-side only, so there is nothing to push to the device.
      std::iota(cur.h_bucket.begin(), cur.h_bucket.end(), int64_t{0});
    }
    stats.rounds_run = round + 1;
  }

  stats.oversized_left = count_oversized(cur, max_leaf);
  chop_oversized(res, cur, max_leaf, stats.chopped_runs);
  merge_undersized(res, cur, params.min_leaf_size, max_leaf, stats.merged_runs);
  return cur;
}

/**
 * Candidate edges produced by the leaf phase, in the exact form HashPrune consumes.
 *
 * The hash is deliberately not carried here: it is a pure function of (owner, target) via the
 * LSH sketches, so recomputing it inside the merge kernel is cheaper than widening every record
 * and dragging the extra bytes through the sort.
 */
struct edge_records {
  /** make_sort_key(owner, dist), so sorting groups by owner and orders by distance. */
  rmm::device_uvector<uint64_t> keys;
  rmm::device_uvector<id_t> targets;
  /** Number of leading entries that are real; the rest are kInvalidKey padding. */
  int64_t n_valid;

  explicit edge_records(cuda::stream_ref stream) : keys(0, stream), targets(0, stream), n_valid(0)
  {
  }
};

/**
 * Computes the bi-directed 2-NN graph inside leaves `[leaf_begin, leaf_end)` using a dense GEMM.
 *
 * Each leaf is a self-join: its members are both the queries and the candidates, with the
 * diagonal masked. Leaves that were merged can list the same point twice, so the mask tests the
 * global id, not the position, which covers the duplicates as well as the diagonal.
 *
 * Restricting to a range of leaves bounds the build's peak memory. HashPrune's result does not
 * depend on the order its inputs arrive in, so the graph is unchanged.
 *
 * The leaves' members are contiguous in `leaves.members`, so the range needs no gather. Reverse
 * records do name owners outside the range, so the reservoir is global and merged into, not
 * built per range.
 */
inline auto leaf_pick_range(raft::resources const& res,
                            raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
                            raft::device_vector_view<const float, int64_t> norms,
                            const runs& leaves,
                            int64_t k,
                            int64_t leaf_begin,
                            int64_t leaf_end) -> edge_records
{
  auto stream = raft::resource::get_cuda_stream(res).get();
  edge_records out(stream);
  if (leaf_begin >= leaf_end) { return out; }

  const int64_t base      = leaves.h_offsets[leaf_begin];
  const int64_t n_members = leaves.h_offsets[leaf_end] - base;
  if (n_members == 0) { return out; }

  // Chunk each leaf's queries so a single segment's operands and score matrix cannot exceed the
  // L2 cache budget. Chunks of a leaf all score against the whole leaf, so the leaf size is both
  // the candidate count and the chunk ceiling.
  const int64_t budget = l2_cache_bytes();
  const int64_t dim    = dataset.extent(1);
  std::vector<segment> segments;
  for (int64_t i = leaf_begin; i < leaf_end; i++) {
    const int64_t begin = leaves.h_offsets[i] - base;
    const int64_t size  = leaves.size_of(i);
    if (size < 2) { continue; }
    const int64_t max_chunk = std::min(max_query_chunk(budget, size, dim), size);
    for (int64_t q = 0; q < size; q += max_chunk) {
      segments.push_back(segment{begin + q, std::min(max_chunk, size - q), begin, size});
    }
  }

  rmm::device_uvector<id_t> sel_ids(n_members * k, stream);
  rmm::device_uvector<float> sel_dists(n_members * k, stream);
  static_assert(kInvalidId == ~id_t{0});
  RAFT_CUDA_TRY(cudaMemsetAsync(sel_ids.data(), 0xff, sel_ids.size() * sizeof(id_t), stream));

  const id_t* members = leaves.members.data() + base;
  auto members_view   = raft::make_device_vector_view<const id_t, int64_t>(members, n_members);
  segmented_topk(res,
                 dataset,
                 norms,
                 members_view,
                 members_view,
                 segments,
                 k,
                 true,
                 raft::make_device_matrix_view<id_t, int64_t>(sel_ids.data(), n_members, k),
                 raft::make_device_matrix_view<float, int64_t>(sel_dists.data(), n_members, k));

  const int64_t n_slots = n_members * k * 2;
  out.keys.resize(n_slots, stream);
  out.targets.resize(n_slots, stream);
  const int64_t threads = 256;
  const int64_t blocks  = (n_members * k + threads - 1) / threads;
  RAFT_CUDA_TRY(launch_emit_edge_records(blocks,
                                         threads,
                                         0,
                                         raft::resource::get_cuda_stream(res).get(),
                                         members,
                                         sel_ids.data(),
                                         sel_dists.data(),
                                         n_members,
                                         k,
                                         out.keys.data(),
                                         out.targets.data()));

  const int64_t n_invalid = count_equal(res, out.keys.data(), n_slots, kInvalidKey);
  out.n_valid             = n_slots - n_invalid;
  return out;
}

/**
 * The bounded per-point candidate reservoir HashPrune fills.
 *
 * Every row is ascending by distance and free of duplicate targets, so DirectEdgePrune can read
 * it as an ordered candidate list.
 *
 * `hashes` carries the LSH bucket of each held entry, so a later batch can seed its bucket bitmap
 * without recomputing `h(p, t)`. `release_hashes` drops it before DirectEdgePrune runs.
 */
struct accumulator {
  rmm::device_uvector<id_t> ids;
  rmm::device_uvector<float> dists;
  rmm::device_uvector<uint16_t> hashes;
  rmm::device_uvector<uint32_t> counts;
  int64_t l_max;

  accumulator(cuda::stream_ref stream, int64_t n_rows, int64_t l)
    : ids(n_rows * l, stream),
      dists(n_rows * l, stream),
      hashes(n_rows * l, stream),
      counts(n_rows, stream),
      l_max(l)
  {
  }

  void release_hashes(cuda::stream_ref stream)
  {
    hashes.resize(0, stream);
    hashes.shrink_to_fit(stream);
  }
};

/** Allocates an accumulator in which no row holds anything and every slot reads as invalid. */
inline auto make_accumulator(raft::resources const& res, int64_t n_rows, int64_t l_max)
  -> accumulator
{
  auto stream = raft::resource::get_cuda_stream(res).get();
  accumulator acc(stream, n_rows, l_max);
  RAFT_CUDA_TRY(
    cudaMemsetAsync(acc.counts.data(), 0, static_cast<size_t>(n_rows) * sizeof(uint32_t), stream));
  static_assert(kInvalidId == ~id_t{0});
  RAFT_CUDA_TRY(cudaMemsetAsync(acc.ids.data(), 0xff, acc.ids.size() * sizeof(id_t), stream));
  return acc;
}

/**
 * Projects the dataset onto `hash_bits` random hyperplanes.
 *
 * HashPrune uses the sign pattern of the difference of two sketches as a locality-sensitive
 * hash of the direction from a point to a candidate, so that candidates clustered in the same
 * direction collapse to one entry and the reservoir spreads over the sphere.
 */
inline auto compute_sketches(raft::resources const& res,
                             raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
                             int32_t hash_bits,
                             uint64_t seed) -> rmm::device_uvector<float>
{
  auto stream          = raft::resource::get_cuda_stream(res).get();
  const int64_t n_rows = dataset.extent(0);
  const int64_t dim    = dataset.extent(1);

  const size_t n_plane_elems = static_cast<size_t>(hash_bits) * static_cast<size_t>(dim);
  std::vector<half> h_planes(n_plane_elems);
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  for (size_t i = 0; i < n_plane_elems; ++i) {
    h_planes[i] = __float2half(dist(rng));
  }
  rmm::device_uvector<half> planes(n_plane_elems, stream);
  RAFT_CUDA_TRY(cudaMemcpyAsync(
    planes.data(), h_planes.data(), n_plane_elems * sizeof(half), cudaMemcpyHostToDevice, stream));

  rmm::device_uvector<float> sketches(n_rows * hash_bits, stream);
  const float alpha = 1.0f;
  const float beta  = 0.0f;
  auto cublas       = raft::resource::get_cublas_handle(res);
  RAFT_CUBLAS_TRY(cublasSetStream(cublas, stream));
  RAFT_CUBLAS_TRY(cublasGemmEx(cublas,
                               CUBLAS_OP_T,
                               CUBLAS_OP_N,
                               hash_bits,
                               static_cast<int>(n_rows),
                               static_cast<int>(dim),
                               &alpha,
                               planes.data(),
                               CUDA_R_16F,
                               static_cast<int>(dim),
                               dataset.data_handle(),
                               CUDA_R_16F,
                               static_cast<int>(dim),
                               &beta,
                               sketches.data(),
                               CUDA_R_32F,
                               hash_bits,
                               CUBLAS_COMPUTE_32F,
                               CUBLAS_GEMM_DEFAULT));
  return sketches;
}

/**
 * Sorts one batch of candidate edge records by (owner, distance) and merges each owner's run
 * into its bounded, deduplicated, distance-ordered reservoir.
 *
 * The batch may be the whole record array or any contiguous slice of it; see
 * `hash_prune_merge_kernel` for why the answer is the same either way.
 *
 * `records` is sorted in place: the plain overload would hide a third copy of the largest array
 * the build allocates inside its temporary storage.
 *
 * `row_begin` is caller-owned scratch of `n_rows + 1` entries, so a batch loop allocates it once.
 */
inline void hash_prune_merge(raft::resources const& res,
                             raft::device_vector_view<const float, int64_t> sketches,
                             edge_records& records,
                             const index_params& params,
                             rmm::device_uvector<int64_t>& row_begin,
                             accumulator& acc)
{
  auto stream           = raft::resource::get_cuda_stream(res).get();
  const int64_t n_rows  = static_cast<int64_t>(row_begin.size()) - 1;
  const int64_t l_max   = acc.l_max;
  const auto hash_bits  = static_cast<int32_t>(params.hash_bits);
  const int64_t n_total = static_cast<int64_t>(records.keys.size());
  if (n_total == 0) { return; }

  // The distance occupies the low 32 bits and the owner the rest. Owners are below `n_rows`, so
  // the bits above the owner's width are zero -- except in `kInvalidKey`, whose owner field then
  // reads as the all-ones value no real owner can take, so padding still sorts last.
  radix_sort_pairs_inplace(stream, records.keys, records.targets, n_total, 32 + key_bits(n_rows));

  // Where each owner's run starts. A binary search rather than a run-length encode because owners
  // that received no records still need a row in the accumulator, and an RLE would omit them.
  lower_bound_shifted_device<uint64_t>(
    stream, records.keys.data(), records.n_valid, n_rows + 1, 32, row_begin.data());

  // One hash bitmap plus the staged reservoir, per block.
  const size_t smem =
    static_cast<size_t>(((1 << hash_bits) + 31) / 32) * sizeof(uint32_t) +
    static_cast<size_t>(l_max) * (sizeof(id_t) + sizeof(float) + sizeof(uint16_t));
  RAFT_CUDA_TRY(launch_hash_prune_merge(n_rows,
                                        32,
                                        smem,
                                        raft::resource::get_cuda_stream(res).get(),
                                        records.keys.data(),
                                        records.targets.data(),
                                        row_begin.data(),
                                        sketches.data_handle(),
                                        n_rows,
                                        hash_bits,
                                        l_max,
                                        acc.ids.data(),
                                        acc.dists.data(),
                                        acc.hashes.data(),
                                        acc.counts.data()));
}

/**
 * Order in which `direct_edge_prune`'s blocks should take rows, grouped by leaf.
 *
 * `direct_edge_prune` gathers `acc_ids[p_star * l_max + j]` for each accepted neighbour. In id
 * order the resident blocks touch rows spread over the whole array and almost nothing hits L2.
 * Points sharing a leaf are near each other, and a point's accepted neighbours are near it, so
 * under this order concurrent blocks gather from overlapping rows.
 *
 * A point belongs to `fanout_level0 * fanout_level1` leaves; the lowest-numbered one groups it
 * with its neighbours and needs no tie-breaking.
 *
 * Must be called while the partition is still alive, i.e. before `leaves.members` is released.
 */
inline auto build_prune_order(raft::resources const& res, const runs& leaves, int64_t n_rows)
  -> rmm::device_uvector<id_t>
{
  auto stream = raft::resource::get_cuda_stream(res).get();

  const int64_t n_leaves = leaves.count();
  if (n_leaves <= 0) { return rmm::device_uvector<id_t>(0, stream); }

  // Points with no leaf keep `n_leaves` and so sort last, which also caps the key width.
  const auto unlabelled = static_cast<uint32_t>(n_leaves);
  const int end_bit     = key_bits(n_leaves);

  rmm::device_uvector<uint32_t> label(n_rows, stream);
  rmm::device_uvector<id_t> ids(n_rows, stream);
  fill_device_value(stream, label.data(), n_rows, unlabelled);
  iota_u32_device(stream, ids.data(), n_rows);
  RAFT_CUDA_TRY(launch_first_leaf(n_leaves,
                                  256,
                                  0,
                                  raft::resource::get_cuda_stream(res).get(),
                                  leaves.members.data(),
                                  leaves.offsets.data(),
                                  n_leaves,
                                  label.data()));

  if (n_rows <= std::numeric_limits<int>::max()) {
    radix_sort_pairs_inplace(stream, label, ids, n_rows, end_bit);
  } else {
    rmm::device_uvector<uint64_t> wide(n_rows, stream);
    RAFT_CUDA_TRY(widen_keys(label.data(), wide.data(), n_rows, stream));
    label.resize(0, stream);
    label.shrink_to_fit(stream);
    radix_sort_pairs_inplace(stream, wide, ids, n_rows, end_bit);
  }
  return ids;
}

/**
 * Dispatches `direct_edge_prune_kernel`, sizing its candidate-position map on the way.
 *
 * The slot count affects only the probe chain length, not the result, but it must be a power of
 * two so the kernel can wrap with a mask instead of a division. A looser-loaded map is faster
 * until the extra shared memory costs occupancy, so the larger of the two candidate sizes is
 * taken only when the occupancy calculator agrees.
 */
inline void direct_edge_prune(raft::resources const& res,
                              const accumulator& acc,
                              const index_params& params,
                              raft::device_matrix_view<id_t, int64_t, raft::row_major> graph,
                              const id_t* row_order = nullptr)
{
  auto stream          = raft::resource::get_cuda_stream(res).get();
  const int64_t n_rows = graph.extent(0);
  const int64_t degree = graph.extent(1);
  const int64_t l_max  = acc.l_max;

  const auto smem_for = [l_max](int64_t slots) {
    const size_t per_candidate = sizeof(id_t) + 2 * sizeof(float) + sizeof(uint8_t);
    return static_cast<size_t>(l_max) * per_candidate +
           static_cast<size_t>(slots) * (sizeof(id_t) + sizeof(int32_t));
  };
  int64_t small = 1;
  while (small < 2 * l_max) {
    small <<= 1;
  }
  const int64_t large = 2 * small;
  int b_small = 0, b_large = 0;
  RAFT_CUDA_TRY(prune_occupancy(&b_small, smem_for(small)));
  RAFT_CUDA_TRY(prune_occupancy(&b_large, smem_for(large)));
  const int64_t slots = b_large >= b_small ? large : small;
  const size_t smem   = smem_for(slots);
  RAFT_CUDA_TRY(launch_direct_edge_prune(n_rows,
                                         128,
                                         smem,
                                         stream,
                                         acc.ids.data(),
                                         acc.dists.data(),
                                         acc.counts.data(),
                                         row_order,
                                         n_rows,
                                         l_max,
                                         static_cast<int32_t>(slots),
                                         degree,
                                         params.alpha,
                                         graph.data_handle()));
}

/**
 * Leaf members one range may carry so the candidate buffer stays inside its budget.
 *
 * A member emits `leaf_degree` selected neighbours, each becoming a forward and a reverse record
 * of `sizeof(key) + sizeof(target)` bytes, and the radix sort needs a second buffer of the same
 * size. Never returns less than 1, so a single oversized leaf still makes progress.
 */
inline auto leaf_batch_max_members(const index_params& params, int64_t n_rows, int64_t leaf_degree)
  -> int64_t
{
  // Candidate buffer budget per row when `index_params::leaf_batch_mib` is left on auto, with a
  // floor and ceiling on the result: one batch for small builds, a bounded reservation for large.
  constexpr int64_t kAutoLeafBatchBytesPerRow = 256;
  constexpr int64_t kMinLeafBatchBytes        = int64_t{512} << 20;
  constexpr int64_t kMaxLeafBatchBytes        = int64_t{6} << 30;

  const int64_t budget =
    params.leaf_batch_mib > 0
      ? static_cast<int64_t>(params.leaf_batch_mib) << 20
      : std::clamp(n_rows * kAutoLeafBatchBytesPerRow, kMinLeafBatchBytes, kMaxLeafBatchBytes);
  const int64_t per_member =
    leaf_degree * 2 * static_cast<int64_t>(sizeof(uint64_t) + sizeof(id_t)) * 2;
  return std::max<int64_t>(1, budget / per_member);
}

/**
 * Builds a GPiPNN proximity graph.
 *
 * The four phases are strictly sequential, but the third does not wait for the second to finish:
 * the candidates are transient and HashPrune folds them into a fixed-size reservoir and
 * nothing downstream reads them again. So, the leaf join runs a range of leaves at a time and
 * each range's records are merged and released before the next is built. Peak memory is the
 * HashPrune reservoirs plus the batch budget, and batches has no impact on the resulting graph.
 *
 * See cuvs::neighbors::experimental::gpipnn::build_graph.
 */
template <typename DataT>
void build_graph(raft::resources const& res,
                 const index_params& params,
                 raft::device_matrix_view<const DataT, int64_t, raft::row_major> dataset,
                 raft::device_matrix_view<id_t, int64_t, raft::row_major> graph)
{
  static_assert(std::is_same_v<DataT, float> || std::is_same_v<DataT, half> ||
                  std::is_same_v<DataT, int8_t> || std::is_same_v<DataT, uint8_t>,
                "gpipnn: only float, half, int8 and uint8 datasets are supported");

  const auto arch_problem = gpipnn_arch_problem();
  RAFT_EXPECTS(arch_problem.empty(), "%s", arch_problem.c_str());

  const int64_t n_rows = dataset.extent(0);
  const int64_t dim    = dataset.extent(1);
  check_params(params, n_rows, dim, graph);

  auto stream = raft::resource::get_cuda_stream(res).get();

  // All scoring runs on half operands with fp32 accumulation and every other type is converted
  // here. A dataset whose magnitudes do not fit half is rescaled by one shared power of two
  // first, which preserves the neighbour ordering; see `half_cast_scale`.
  //
  // Cosine is also handled entirely here by scaling each row to unit norm as it is converted (see
  // `normalize_rows_to_half_kernel`), which bounds every element by 1 and needs no rescaling.
  const bool normalize = params.metric == cuvs::distance::DistanceType::CosineExpanded;
  rmm::device_uvector<half> half_storage(0, stream);
  const half* scoring_data = nullptr;
  if constexpr (std::is_same_v<DataT, half>) {
    if (!normalize) { scoring_data = dataset.data_handle(); }
  }
  if (scoring_data == nullptr) {
    half_storage.resize(n_rows * dim, stream);
    // Non-empty only on the float path below, and only when the peak was asserted rather than
    // measured, which is the one case where it can be wrong. A measured peak cannot overflow by
    // construction, since `half_cast_scale` lands it just under the top of the range.
    rmm::device_uvector<int> overflowed(0, stream);
    if (normalize) {
      RAFT_CUDA_TRY(launch_normalize_rows_to_half(n_rows,
                                                  256,
                                                  0,
                                                  raft::resource::get_cuda_stream(res).get(),
                                                  dataset.data_handle(),
                                                  half_storage.data(),
                                                  n_rows,
                                                  dim));
    } else {
      // Only float can fall outside the range half represents: int8 and uint8 are bounded by
      // 255, and a half input is representable by definition.
      float scale = 1.0f;
      if constexpr (std::is_same_v<DataT, float>) {
        float max_abs = params.dataset_max_abs;
        if (max_abs > 0.0f) {
          overflowed.resize(1, stream);
          RAFT_CUDA_TRY(cudaMemsetAsync(overflowed.data(), 0, sizeof(int), stream));
        } else {
          max_abs = finite_max_abs(res, dataset.data_handle(), n_rows * dim);
        }
        scale = half_cast_scale(max_abs);
        if (scale != 1.0f) {
          RAFT_LOG_DEBUG(
            "gpipnn: dataset magnitudes peak at %g, outside the range half holds usefully; "
            "scaling by %g before conversion, which leaves the neighbour ordering unchanged",
            static_cast<double>(max_abs),
            static_cast<double>(scale));
        }
      }
      cast_to_half(res,
                   dataset.data_handle(),
                   half_storage.data(),
                   n_rows * dim,
                   scale,
                   overflowed.is_empty() ? nullptr : overflowed.data());
    }
    // Reading the flag back is skipped under dry run, where `overflowed` aliases the shared probe
    // buffer and holds nothing. It only decides whether to throw, never a size, so assuming no
    // overflow leaves the measured footprint exactly what it would have been.
    if (!overflowed.is_empty() && !raft::resource::get_dry_run_flag(res)) {
      // Costs a sync, but only on the path that skipped the one `finite_max_abs` does, so
      // asserting the peak still removes a pass over the dataset rather than trading for it.
      int flag = 0;
      raft::update_host(&flag, overflowed.data(), 1, stream);
      raft::resource::sync_stream(res);
      RAFT_EXPECTS(flag == 0,
                   "gpipnn: dataset_max_abs (%g) is below the dataset's actual peak, so the "
                   "conversion to half overflowed; every distance touching those elements would "
                   "be NaN. Raise it, or leave it at 0 to have the build measure it",
                   static_cast<double>(params.dataset_max_abs));
    }
    scoring_data = half_storage.data();
  }
  auto scoring_view =
    raft::make_device_matrix_view<const half, int64_t, raft::row_major>(scoring_data, n_rows, dim);

  rmm::device_uvector<float> norms(n_rows, stream);
  row_norms(scoring_data, n_rows, dim, norms.data(), stream);
  auto norms_view = raft::make_device_vector_view<const float, int64_t>(norms.data(), n_rows);

  carve_stats stats;
  auto leaves = ball_carve(res, scoring_view, norms_view, params, stats);
  RAFT_LOG_DEBUG(
    "gpipnn: %ld leaves over %ld memberships after %ld rounds (%ld chopped, %ld merged, %ld still "
    "oversized)",
    leaves.count(),
    leaves.total(),
    stats.rounds_run,
    stats.chopped_runs,
    stats.merged_runs,
    stats.oversized_left);

  // The paper picks top-2 while we use default of 4 which we found to be better empirically.
  const auto leaf_degree = static_cast<int64_t>(params.leaf_degree);
  const auto hash_bits   = static_cast<int32_t>(params.hash_bits);

  auto sketches = compute_sketches(res, scoring_view, hash_bits, params.seed + 7);
  auto sketches_view =
    raft::make_device_vector_view<const float, int64_t>(sketches.data(), n_rows * hash_bits);
  auto acc = make_accumulator(res, n_rows, params.max_candidates);
  rmm::device_uvector<int64_t> row_begin(n_rows + 1, stream);

  // Leaves are packed into ranges by member count, since that is what the record array is
  // proportional to. A single leaf always forms a range on its own if it has to, so the loop
  // makes progress whatever the budget.
  const int64_t max_members = leaf_batch_max_members(params, n_rows, leaf_degree);

  int64_t n_batches = 0;
  int64_t n_records = 0;
  for (int64_t lo = 0; lo < leaves.count();) {
    int64_t hi      = lo;
    int64_t members = 0;
    while (hi < leaves.count() && (hi == lo || members + leaves.size_of(hi) <= max_members)) {
      members += leaves.size_of(hi);
      hi++;
    }
    auto records = leaf_pick_range(res, scoring_view, norms_view, leaves, leaf_degree, lo, hi);
    n_records += records.n_valid;
    hash_prune_merge(res, sketches_view, records, params, row_begin, acc);
    lo = hi;
    n_batches++;
  }
  RAFT_LOG_DEBUG("gpipnn: %ld candidate edge records over %ld leaf batches (<= %ld members each)",
                 n_records,
                 n_batches,
                 max_members);

  // The prune's row order is the last thing the partition is needed for. See `build_prune_order`
  // for details.
  auto prune_order = build_prune_order(res, leaves, n_rows);

  // Nothing below reads the partition, the sketches, the owner bounds or the per-entry hashes.
  leaves.members.resize(0, stream);
  leaves.members.shrink_to_fit(stream);
  sketches.resize(0, stream);
  sketches.shrink_to_fit(stream);
  row_begin.resize(0, stream);
  row_begin.shrink_to_fit(stream);
  acc.release_hashes(stream);

  direct_edge_prune(
    res,
    acc,
    params,
    graph,
    static_cast<int64_t>(prune_order.size()) == n_rows ? prune_order.data() : nullptr);
}

}  // namespace cuvs::neighbors::experimental::gpipnn::build_detail
/*
 * Every supported input type is instantiated in this one translation unit, rather than one file
 * each as most of cuVS does. This is not needed for GPiPNN because the dataset is converted to
 * fp16 for scoring on all input datatypes. The binary size and build time do not increase
 * with each additional type.
 */

namespace cuvs::neighbors::experimental::gpipnn {

auto is_supported() -> bool { return build_detail::gpipnn_arch_problem().empty(); }

void build_graph(raft::resources const& res,
                 const index_params& params,
                 raft::device_matrix_view<const float, int64_t, raft::row_major> dataset,
                 raft::device_matrix_view<uint32_t, int64_t, raft::row_major> graph)
{
  build_detail::build_graph<float>(res, params, dataset, graph);
}

void build_graph(raft::resources const& res,
                 const index_params& params,
                 raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
                 raft::device_matrix_view<uint32_t, int64_t, raft::row_major> graph)
{
  build_detail::build_graph<half>(res, params, dataset, graph);
}

void build_graph(raft::resources const& res,
                 const index_params& params,
                 raft::device_matrix_view<const int8_t, int64_t, raft::row_major> dataset,
                 raft::device_matrix_view<uint32_t, int64_t, raft::row_major> graph)
{
  build_detail::build_graph<int8_t>(res, params, dataset, graph);
}

void build_graph(raft::resources const& res,
                 const index_params& params,
                 raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> dataset,
                 raft::device_matrix_view<uint32_t, int64_t, raft::row_major> graph)
{
  build_detail::build_graph<uint8_t>(res, params, dataset, graph);
}

}  // namespace cuvs::neighbors::experimental::gpipnn
