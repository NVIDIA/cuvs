/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "ivf_flat_range.cuh"

namespace cuvs::neighbors::ivf_flat {

namespace {

auto make_io(std::optional<raft::device_vector_view<const float, int64_t>> probe_margins,
             std::optional<raft::device_vector_view<float, int64_t>> distances,
             std::optional<raft::device_vector_view<cuvs::neighbors::range_status, int64_t>> status)
  -> detail::range::range_io
{
  detail::range::range_io io;
  if (probe_margins.has_value()) {
    io.margins   = probe_margins->data_handle();
    io.n_margins = probe_margins->extent(0);
  }
  io.distances = distances.has_value() ? distances->data_handle() : nullptr;
  io.status    = status.has_value() ? status->data_handle() : nullptr;
  return io;
}

void check_optional(
  raft::device_vector_view<int64_t, int64_t> indices,
  std::optional<raft::device_vector_view<float, int64_t>> distances,
  int64_t n_queries,
  std::optional<raft::device_vector_view<cuvs::neighbors::range_status, int64_t>> status)
{
  RAFT_EXPECTS(!distances.has_value() || distances->extent(0) == indices.extent(0),
               "indices and distances must have the same extent");
  RAFT_EXPECTS(!status.has_value() || status->extent(0) == n_queries,
               "query_status must have one element per query");
}

}  // namespace

void range_search(
  raft::resources const& handle,
  const range_search_params& params,
  const index<half, int64_t>& index,
  raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
  raft::device_vector_view<const float, int64_t> radii,
  std::optional<raft::device_vector_view<const float, int64_t>> probe_margins,
  raft::device_vector_view<int64_t, int64_t> row_offsets,
  raft::device_vector_view<int64_t, int64_t> indices,
  std::optional<raft::device_vector_view<float, int64_t>> distances,
  raft::device_scalar_view<int64_t> n_neighbors,
  std::optional<raft::device_vector_view<cuvs::neighbors::range_status, int64_t>> query_status,
  const cuvs::neighbors::filtering::base_filter& sample_filter)
{
  check_optional(indices, distances, queries.extent(0), query_status);
  detail::range::range_search(handle,
                              params,
                              index,
                              queries,
                              radii,
                              make_io(probe_margins, distances, query_status),
                              row_offsets,
                              indices,
                              n_neighbors,
                              sample_filter);
}

void range_search(
  raft::resources const& handle,
  const range_search_params& params,
  const index<half, int64_t>& index,
  raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
  float radius,
  std::optional<raft::device_vector_view<const float, int64_t>> probe_margins,
  raft::device_vector_view<int64_t, int64_t> row_offsets,
  raft::device_vector_view<int64_t, int64_t> indices,
  std::optional<raft::device_vector_view<float, int64_t>> distances,
  raft::device_scalar_view<int64_t> n_neighbors,
  std::optional<raft::device_vector_view<cuvs::neighbors::range_status, int64_t>> query_status,
  const cuvs::neighbors::filtering::base_filter& sample_filter)
{
  check_optional(indices, distances, queries.extent(0), query_status);
  auto r = detail::range::radius_vector(handle, radius);
  detail::range::range_search(handle,
                              params,
                              index,
                              queries,
                              raft::make_device_vector_view<const float, int64_t>(r.data(), 1),
                              make_io(probe_margins, distances, query_status),
                              row_offsets,
                              indices,
                              n_neighbors,
                              sample_filter);
}

void range_search(raft::resources const& handle,
                  const range_search_params& params,
                  const index<half, int64_t>& index,
                  raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
                  raft::device_vector_view<const float, int64_t> radii,
                  std::optional<raft::device_vector_view<const float, int64_t>> probe_margins,
                  raft::device_csr_matrix<float, int64_t, int64_t, int64_t>& result,
                  const cuvs::neighbors::filtering::base_filter& sample_filter)
{
  detail::range::range_search(handle,
                              params,
                              index,
                              queries,
                              radii,
                              probe_margins.has_value() ? probe_margins->data_handle() : nullptr,
                              probe_margins.has_value() ? probe_margins->extent(0) : 0,
                              result,
                              sample_filter);
}

void range_search(raft::resources const& handle,
                  const range_search_params& params,
                  const index<half, int64_t>& index,
                  raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
                  float radius,
                  std::optional<raft::device_vector_view<const float, int64_t>> probe_margins,
                  raft::device_csr_matrix<float, int64_t, int64_t, int64_t>& result,
                  const cuvs::neighbors::filtering::base_filter& sample_filter)
{
  auto r = detail::range::radius_vector(handle, radius);
  detail::range::range_search(handle,
                              params,
                              index,
                              queries,
                              raft::make_device_vector_view<const float, int64_t>(r.data(), 1),
                              probe_margins.has_value() ? probe_margins->data_handle() : nullptr,
                              probe_margins.has_value() ? probe_margins->extent(0) : 0,
                              result,
                              sample_filter);
}

void range_search(
  raft::resources const& handle,
  const range_search_params& params,
  const index<half, int64_t>& index,
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  raft::device_vector_view<const float, int64_t> radii,
  std::optional<raft::device_vector_view<const float, int64_t>> probe_margins,
  raft::device_vector_view<int64_t, int64_t> row_offsets,
  raft::device_vector_view<int64_t, int64_t> indices,
  std::optional<raft::device_vector_view<float, int64_t>> distances,
  raft::device_scalar_view<int64_t> n_neighbors,
  std::optional<raft::device_vector_view<cuvs::neighbors::range_status, int64_t>> query_status,
  const cuvs::neighbors::filtering::base_filter& sample_filter)
{
  check_optional(indices, distances, queries.extent(0), query_status);
  detail::range::range_search(handle,
                              params,
                              index,
                              queries,
                              radii,
                              make_io(probe_margins, distances, query_status),
                              row_offsets,
                              indices,
                              n_neighbors,
                              sample_filter);
}

void range_search(
  raft::resources const& handle,
  const range_search_params& params,
  const index<half, int64_t>& index,
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  float radius,
  std::optional<raft::device_vector_view<const float, int64_t>> probe_margins,
  raft::device_vector_view<int64_t, int64_t> row_offsets,
  raft::device_vector_view<int64_t, int64_t> indices,
  std::optional<raft::device_vector_view<float, int64_t>> distances,
  raft::device_scalar_view<int64_t> n_neighbors,
  std::optional<raft::device_vector_view<cuvs::neighbors::range_status, int64_t>> query_status,
  const cuvs::neighbors::filtering::base_filter& sample_filter)
{
  check_optional(indices, distances, queries.extent(0), query_status);
  auto r = detail::range::radius_vector(handle, radius);
  detail::range::range_search(handle,
                              params,
                              index,
                              queries,
                              raft::make_device_vector_view<const float, int64_t>(r.data(), 1),
                              make_io(probe_margins, distances, query_status),
                              row_offsets,
                              indices,
                              n_neighbors,
                              sample_filter);
}

void range_search(raft::resources const& handle,
                  const range_search_params& params,
                  const index<half, int64_t>& index,
                  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                  raft::device_vector_view<const float, int64_t> radii,
                  std::optional<raft::device_vector_view<const float, int64_t>> probe_margins,
                  raft::device_csr_matrix<float, int64_t, int64_t, int64_t>& result,
                  const cuvs::neighbors::filtering::base_filter& sample_filter)
{
  detail::range::range_search(handle,
                              params,
                              index,
                              queries,
                              radii,
                              probe_margins.has_value() ? probe_margins->data_handle() : nullptr,
                              probe_margins.has_value() ? probe_margins->extent(0) : 0,
                              result,
                              sample_filter);
}

void range_search(raft::resources const& handle,
                  const range_search_params& params,
                  const index<half, int64_t>& index,
                  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                  float radius,
                  std::optional<raft::device_vector_view<const float, int64_t>> probe_margins,
                  raft::device_csr_matrix<float, int64_t, int64_t, int64_t>& result,
                  const cuvs::neighbors::filtering::base_filter& sample_filter)
{
  auto r = detail::range::radius_vector(handle, radius);
  detail::range::range_search(handle,
                              params,
                              index,
                              queries,
                              raft::make_device_vector_view<const float, int64_t>(r.data(), 1),
                              probe_margins.has_value() ? probe_margins->data_handle() : nullptr,
                              probe_margins.has_value() ? probe_margins->extent(0) : 0,
                              result,
                              sample_filter);
}

}  // namespace cuvs::neighbors::ivf_flat
