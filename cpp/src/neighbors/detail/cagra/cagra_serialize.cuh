/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/export.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/util/file_io.hpp>
#include <raft/core/copy.cuh>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/mdarray.hpp>
#include <raft/core/mdspan_types.hpp>
#include <raft/core/numpy_serializer.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/serialize.hpp>
#include <raft/util/cudart_utils.hpp>

#include "../../../core/nvtx.hpp"
#include "../../../util/kvikio_serialize.hpp"
#include "../../../util/serialize_validation.hpp"
#include "../dataset_serialize.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <optional>
#include <string>
#include <type_traits>

#if defined(__GNUC__) || defined(__clang__)
#define CUVS_CAGRA_SERIALIZE_NOINLINE __attribute__((noinline))
#else
#define CUVS_CAGRA_SERIALIZE_NOINLINE
#endif

namespace cuvs::neighbors::cagra::detail {

template <typename T, typename IdxT, typename CagraIndexT>
inline constexpr bool is_cagra_hnsw_serialize_index_v =
  std::is_same_v<CagraIndexT, cuvs::neighbors::cagra::device_padded_index<T, IdxT>> ||
  std::is_same_v<CagraIndexT, cuvs::neighbors::cagra::device_standard_index<T, IdxT>> ||
  std::is_same_v<CagraIndexT, cuvs::neighbors::cagra::host_padded_index<T, IdxT>> ||
  std::is_same_v<CagraIndexT, cuvs::neighbors::cagra::host_standard_index<T, IdxT>>;

template <typename T, typename IdxT, typename CagraIndexT>
inline constexpr bool is_device_cagra_hnsw_serialize_index_v =
  std::is_same_v<CagraIndexT, cuvs::neighbors::cagra::device_padded_index<T, IdxT>> ||
  std::is_same_v<CagraIndexT, cuvs::neighbors::cagra::device_standard_index<T, IdxT>>;

template <typename T, typename IdxT, typename CagraIndexT>
inline constexpr bool is_host_cagra_hnsw_serialize_index_v =
  std::is_same_v<CagraIndexT, cuvs::neighbors::cagra::host_padded_index<T, IdxT>> ||
  std::is_same_v<CagraIndexT, cuvs::neighbors::cagra::host_standard_index<T, IdxT>>;

constexpr int serialization_version = cuvs::neighbors::cagra::cagra_serialization_version;

template <cuvs::neighbors::ann_dataset_view DatasetViewT>
constexpr auto serialized_dataset_kind_for_view() -> cuvs::neighbors::cagra::serialized_dataset_kind
{
  using kind = cuvs::neighbors::cagra::serialized_dataset_kind;
  if constexpr (cuvs::neighbors::is_device_padded_dataset_view_v<DatasetViewT>) {
    return kind::device_padded;
  } else if constexpr (cuvs::neighbors::is_device_standard_dataset_view_v<DatasetViewT>) {
    return kind::device_standard;
  } else if constexpr (cuvs::neighbors::is_host_padded_dataset_view_v<DatasetViewT>) {
    return kind::host_padded;
  } else if constexpr (cuvs::neighbors::is_host_standard_dataset_view_v<DatasetViewT>) {
    return kind::host_standard;
  } else {
    static_assert(sizeof(DatasetViewT) == 0,
                  "serialized_dataset_kind_for_view: unsupported dataset view type");
  }
}

constexpr bool is_valid_serialized_dataset_kind(std::uint32_t raw)
{
  using kind = cuvs::neighbors::cagra::serialized_dataset_kind;
  return raw <= static_cast<std::uint32_t>(kind::host_standard);
}

/**
 * Quantized datasets (PQ, BBQ) are owned outside the index and carry codebooks the index file has
 * no representation for, so such indexes serialize the graph alone.
 */
template <typename DatasetViewT>
inline constexpr bool is_graph_only_dataset_view_v =
  cuvs::neighbors::is_vpq_dataset_view_v<DatasetViewT> ||
  cuvs::neighbors::is_bbq_dataset_view_v<DatasetViewT>;

inline constexpr char const* kGraphOnlyDatasetMessage =
  "CAGRA indexes with a quantized dataset store only the graph; serialize the quantized dataset "
  "separately and reattach it with update_dataset()";

template <typename MdspanT>
void serialize_index_mdspan(raft::resources const& res, std::ostream& os, MdspanT const& mdspan)
{
  cuvs::util::detail::serialize_mdspan(res, os, mdspan);
}

CUVS_CAGRA_SERIALIZE_NOINLINE inline void serialize_cagra_header_and_graph(
  raft::resources const& res,
  std::ostream& os,
  std::string dtype_string,
  cuvs::neighbors::cagra::serialized_dataset_kind dataset_kind,
  std::uint32_t size,
  std::uint32_t dim,
  std::uint32_t graph_degree,
  cuvs::distance::DistanceType metric,
  raft::device_matrix_view<const uint32_t, int64_t, raft::row_major> graph,
  std::uint32_t content_map)
{
  RAFT_LOG_DEBUG("Saving CAGRA index, size %zu, dim %u", static_cast<size_t>(size), dim);

  dtype_string.resize(4);
  os << dtype_string;

  raft::serialize_scalar(res, os, serialization_version);
  raft::serialize_scalar(res, os, static_cast<std::uint32_t>(dataset_kind));
  raft::serialize_scalar(res, os, size);
  raft::serialize_scalar(res, os, dim);
  raft::serialize_scalar(res, os, graph_degree);
  raft::serialize_scalar(res, os, metric);

  serialize_index_mdspan(res, os, graph);
  raft::serialize_scalar(res, os, content_map);
}

CUVS_CAGRA_SERIALIZE_NOINLINE inline void serialize_cagra_source_indices(
  raft::resources const& res,
  std::ostream& os,
  raft::device_vector_view<const uint32_t, int64_t> source_indices)
{
  serialize_index_mdspan(res, os, source_indices);
}

template <typename T, typename DatasetViewT>
CUVS_CAGRA_SERIALIZE_NOINLINE void serialize_cagra_dense_dataset_noinline(
  raft::resources const& res, std::ostream& os, DatasetViewT const& dataset)
{
  neighbors::detail::serialize_cagra_dense_dataset<T, int64_t>(res, os, dataset);
}

/**
 * Save the index to file.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @param[in] res the raft resource handle
 * @param[in] filename the file name for saving the index
 * @param[in] index_ CAGRA index
 *
 */
template <typename T, typename IdxT, cuvs::neighbors::ann_dataset_view DatasetViewT>
void serialize(raft::resources const& res,
               std::ostream& os,
               const cuvs::neighbors::cagra::index<T, IdxT, DatasetViewT>& index_,
               bool include_dataset)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("cagra::serialize");

  RAFT_EXPECTS(!index_.dataset_fd().has_value(),
               "Cannot serialize a disk-backed CAGRA index. Convert it with "
               "cuvs::neighbors::hnsw::from_cagra() and load it into memory via "
               "cuvs::neighbors::hnsw::deserialize() before serialization.");

  include_dataset &= (index_.dataset().n_rows() > 0);
  auto dataset_kind = cuvs::neighbors::cagra::serialized_dataset_kind::none;
  if constexpr (is_graph_only_dataset_view_v<DatasetViewT>) {
    RAFT_EXPECTS(!include_dataset, kGraphOnlyDatasetMessage);
  } else {
    if (include_dataset) { dataset_kind = serialized_dataset_kind_for_view<DatasetViewT>(); }
  }

  bool has_source_indices = index_.source_indices().has_value();
  uint32_t content_map    = 0x1u * include_dataset + 0x2u * has_source_indices;

  if constexpr (std::is_same_v<IdxT, uint32_t> &&
                std::is_same_v<
                  typename cuvs::neighbors::cagra::index<T, IdxT, DatasetViewT>::graph_index_type,
                  uint32_t>) {
    serialize_cagra_header_and_graph(res,
                                     os,
                                     cuvs::util::detail::numpy_dtype_string<T>(),
                                     dataset_kind,
                                     index_.size(),
                                     index_.dim(),
                                     index_.graph_degree(),
                                     index_.metric(),
                                     index_.graph(),
                                     content_map);
  } else {
    std::string dtype_string = cuvs::util::detail::numpy_dtype_string<T>();
    dtype_string.resize(4);
    os << dtype_string;
    raft::serialize_scalar(res, os, serialization_version);
    raft::serialize_scalar(res, os, static_cast<std::uint32_t>(dataset_kind));
    raft::serialize_scalar(res, os, index_.size());
    raft::serialize_scalar(res, os, index_.dim());
    raft::serialize_scalar(res, os, index_.graph_degree());
    raft::serialize_scalar(res, os, index_.metric());
    serialize_index_mdspan(res, os, index_.graph());
    raft::serialize_scalar(res, os, content_map);
  }

  if (include_dataset) {
    RAFT_LOG_DEBUG("Saving CAGRA index with dataset");
    if constexpr (cuvs::neighbors::is_dense_row_major_dataset_view_v<DatasetViewT>) {
      serialize_cagra_dense_dataset_noinline<T>(res, os, index_.dataset());
    } else if constexpr (is_graph_only_dataset_view_v<DatasetViewT>) {
      RAFT_FAIL(kGraphOnlyDatasetMessage);
    } else {
      static_assert(
        sizeof(DatasetViewT) == 0,
        "serialize: dataset serialization is not yet implemented for this DatasetViewT");
    }
  } else {
    RAFT_LOG_DEBUG("Saving CAGRA index WITHOUT dataset");
  }

  if (has_source_indices) {
    if constexpr (std::is_same_v<IdxT, uint32_t>) {
      serialize_cagra_source_indices(res, os, index_.source_indices().value());
    } else {
      serialize_index_mdspan(res, os, index_.source_indices().value());
    }
  }
}

template <typename T, typename IdxT, cuvs::neighbors::ann_dataset_view DatasetViewT>
void serialize(raft::resources const& res,
               const std::string& filename,
               const cuvs::neighbors::cagra::index<T, IdxT, DatasetViewT>& index_,
               bool include_dataset)
{
  RAFT_EXPECTS(!index_.dataset_fd().has_value(),
               "Cannot serialize a disk-backed CAGRA index. Convert it with "
               "cuvs::neighbors::hnsw::from_cagra() and load it into memory via "
               "cuvs::neighbors::hnsw::deserialize() before serialization.");
  cuvs::util::kvikio_ofstream of(filename);

  detail::serialize(res, of, index_, include_dataset);

  of.close();
  if (!of) { RAFT_FAIL("Error writing output %s", filename.c_str()); }
}

CUVS_CAGRA_SERIALIZE_NOINLINE inline void write_hnswlib_header_raw(std::ostream& os,
                                                                   std::size_t index_size,
                                                                   std::uint32_t graph_degree,
                                                                   int dim,
                                                                   std::size_t elem_size,
                                                                   std::size_t idx_size)
{
  std::size_t offset_level_0 = 0;
  os.write(reinterpret_cast<char*>(&offset_level_0), sizeof(std::size_t));
  std::size_t max_element = index_size;
  os.write(reinterpret_cast<char*>(&max_element), sizeof(std::size_t));
  std::size_t curr_element_count = index_size;
  os.write(reinterpret_cast<char*>(&curr_element_count), sizeof(std::size_t));
  auto size_data_per_element =
    static_cast<std::size_t>(graph_degree * idx_size + 4 + dim * elem_size + 8);
  os.write(reinterpret_cast<char*>(&size_data_per_element), sizeof(std::size_t));
  std::size_t label_offset = size_data_per_element - 8;
  os.write(reinterpret_cast<char*>(&label_offset), sizeof(std::size_t));
  auto offset_data = static_cast<std::size_t>(graph_degree * idx_size + 4);
  os.write(reinterpret_cast<char*>(&offset_data), sizeof(std::size_t));
  int max_level = 1;
  os.write(reinterpret_cast<char*>(&max_level), sizeof(int));
  auto entrypoint_node = static_cast<int>(index_size / 2);
  os.write(reinterpret_cast<char*>(&entrypoint_node), sizeof(int));
  auto max_M = static_cast<std::size_t>(graph_degree / 2);
  os.write(reinterpret_cast<char*>(&max_M), sizeof(std::size_t));
  std::size_t max_M0 = graph_degree;
  os.write(reinterpret_cast<char*>(&max_M0), sizeof(std::size_t));
  auto M = static_cast<std::size_t>(graph_degree / 2);
  os.write(reinterpret_cast<char*>(&M), sizeof(std::size_t));
  double mult = 0.42424242;
  os.write(reinterpret_cast<char*>(&mult), sizeof(double));
  std::size_t efConstruction = 500;
  os.write(reinterpret_cast<char*>(&efConstruction), sizeof(std::size_t));
}

template <typename T, typename IdxT, typename CagraIndexT>
void write_hnswlib_header(std::ostream& os, CagraIndexT const& index_, int dim)
{
  write_hnswlib_header_raw(os,
                           static_cast<std::size_t>(index_.size()),
                           index_.graph_degree(),
                           dim,
                           sizeof(T),
                           sizeof(IdxT));
}

inline void log_hnswlib_progress(size_t completed_rows,
                                 size_t total_rows,
                                 size_t bytes_written,
                                 std::chrono::system_clock::time_point const& start_clock,
                                 size_t& next_report_offset)
{
  if (completed_rows < next_report_offset || completed_rows == 0) { return; }

  auto const elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                         std::chrono::system_clock::now() - start_clock)
                         .count() *
                       1e-6;
  if (elapsed <= 0) { return; }

  [[maybe_unused]] constexpr double gib         = double(size_t{1} << 30);
  [[maybe_unused]] double const throughput      = bytes_written / gib / elapsed;
  [[maybe_unused]] double const rows_throughput = completed_rows / elapsed;
  [[maybe_unused]] double const eta             = (total_rows - completed_rows) / rows_throughput;
  RAFT_LOG_DEBUG(
    "# Writing rows %12zu / %12zu (%3.2f %%), %3.2f GiB/sec, ETA %d:%3.1f, written %3.2f GiB\r",
    completed_rows,
    total_rows,
    completed_rows / static_cast<double>(total_rows) * 100,
    throughput,
    int(eta / 60),
    std::fmod(eta, 60.0),
    bytes_written / gib);

  next_report_offset += std::max<size_t>(1, total_rows / 10);
}

CUVS_CAGRA_SERIALIZE_NOINLINE inline void write_hnswlib_rows_host_raw(
  raft::resources const& res,
  std::ostream& os,
  size_t n_rows,
  int64_t dim,
  int64_t graph_degree,
  raft::device_matrix_view<const uint32_t, int64_t, raft::row_major> graph,
  void const* dataset_data,
  int64_t dataset_stride,
  bool dataset_is_device,
  size_t elem_size)
{
  auto const row_bytes = static_cast<size_t>(dim) * elem_size;
  auto const row_size =
    sizeof(int) + static_cast<size_t>(graph_degree) * sizeof(uint32_t) + row_bytes + sizeof(size_t);
  if (n_rows == 0) { return; }

  auto const batch_rows = std::min<size_t>(
    n_rows, std::max<size_t>(1, cuvs::util::detail::kDeviceSerializationBatchBytes / row_size));
  auto graph_buffer =
    raft::make_host_matrix<uint32_t, int64_t, raft::row_major>(batch_rows, graph_degree);
  auto dataset_buffer = raft::make_host_matrix<uint8_t, int64_t, raft::row_major>(
    dataset_is_device ? batch_rows : 0, static_cast<int64_t>(row_bytes));

  auto const stream           = raft::resource::get_cuda_stream(res);
  auto const graph_degree_int = static_cast<int>(graph_degree);
  auto const stride_bytes     = static_cast<size_t>(dataset_stride) * elem_size;
  auto const* src_bytes       = static_cast<uint8_t const*>(dataset_data);
  size_t bytes_written        = 0;
  size_t next_report          = std::max<size_t>(1, n_rows / 10);
  auto const start_clock      = std::chrono::system_clock::now();

  for (size_t first_row = 0; first_row < n_rows; first_row += batch_rows) {
    auto const rows = std::min(batch_rows, n_rows - first_row);
    raft::copy_matrix(graph_buffer.data_handle(),
                      graph_degree,
                      graph.data_handle() + first_row * graph.stride(0),
                      graph.stride(0),
                      graph_degree,
                      rows,
                      stream);
    if (dataset_is_device) {
      raft::copy_matrix(dataset_buffer.data_handle(),
                        row_bytes,
                        src_bytes + first_row * stride_bytes,
                        stride_bytes,
                        row_bytes,
                        rows,
                        stream);
    }
    raft::resource::sync_stream(res);

    for (size_t batch_row = 0; batch_row < rows; ++batch_row) {
      auto const row            = first_row + batch_row;
      uint32_t const* graph_row = &graph_buffer(batch_row, 0);
      int actual_degree         = graph_degree_int;
      for (int j = 0; j < graph_degree_int; j++) {
        if (graph_row[j] == kInvalidNeighbor<uint32_t>) {
          actual_degree = j;
          break;
        }
      }
      os.write(reinterpret_cast<char const*>(&actual_degree), sizeof(int));
      os.write(reinterpret_cast<char const*>(graph_row), graph_degree * sizeof(uint32_t));
      uint8_t const* data_row =
        dataset_is_device ? &dataset_buffer(batch_row, 0) : src_bytes + row * stride_bytes;
      os.write(reinterpret_cast<char const*>(data_row), row_bytes);
      os.write(reinterpret_cast<char const*>(&row), sizeof(size_t));
    }
    RAFT_EXPECTS(os.good(), "Error writing HNSW file at row %zu", first_row + rows - 1);
    bytes_written += rows * row_size;
    log_hnswlib_progress(first_row + rows, n_rows, bytes_written, start_clock, next_report);
  }
}

template <typename T, typename IdxT, typename CagraIndexT>
void write_hnswlib_rows_host(
  raft::resources const& res,
  std::ostream& os,
  CagraIndexT const& index_,
  std::optional<raft::host_matrix_view<const T, int64_t, raft::row_major>> dataset)
{
  static_assert(is_cagra_hnsw_serialize_index_v<T, IdxT, CagraIndexT>,
                "serialize_to_hnswlib requires a dense device or host padded CAGRA index");
  static_assert(std::is_same_v<IdxT, uint32_t>,
                "serialize_to_hnswlib requires uint32_t graph indices");

  auto const n_rows       = static_cast<size_t>(index_.size());
  auto const dim          = static_cast<int64_t>(dataset ? dataset->extent(1) : index_.dim());
  auto const graph_degree = static_cast<int64_t>(index_.graph_degree());
  if (n_rows == 0) { return; }

  auto const graph = index_.graph();
  RAFT_EXPECTS(static_cast<size_t>(graph.extent(0)) == n_rows,
               "CAGRA graph rows (%zu) do not match index size (%zu)",
               static_cast<size_t>(graph.extent(0)),
               n_rows);

  T const* dataset_data  = nullptr;
  int64_t dataset_stride = 0;
  bool dataset_is_device = false;
  if (dataset) {
    dataset_data   = dataset->data_handle();
    dataset_stride = dataset->stride(0);
    RAFT_EXPECTS(static_cast<size_t>(dataset->extent(0)) == n_rows,
                 "CAGRA dataset rows (%zu) do not match index size (%zu)",
                 static_cast<size_t>(dataset->extent(0)),
                 n_rows);
  } else {
    auto const dataset_view = index_.dataset();
    RAFT_EXPECTS(dataset_view.n_rows() > 0,
                 "Invalid CAGRA dataset of size 0 during serialization, shape %zux%zu",
                 static_cast<size_t>(dataset_view.n_rows()),
                 static_cast<size_t>(dataset_view.dim()));
    RAFT_EXPECTS(static_cast<size_t>(dataset_view.n_rows()) == n_rows,
                 "CAGRA dataset rows (%zu) do not match index size (%zu)",
                 static_cast<size_t>(dataset_view.n_rows()),
                 n_rows);
    dataset_data      = dataset_view.data_const_view().data_handle();
    dataset_stride    = dataset_view.data_const_view().stride(0);
    dataset_is_device = is_device_cagra_hnsw_serialize_index_v<T, IdxT, CagraIndexT>;
  }

  write_hnswlib_rows_host_raw(res,
                              os,
                              n_rows,
                              dim,
                              graph_degree,
                              graph,
                              dataset_data,
                              dataset_stride,
                              dataset_is_device,
                              sizeof(T));
}

template <typename T, typename IdxT, typename GraphT>
CUVS_EXPORT cudaError_t launch_pack_hnswlib_rows(cudaStream_t stream,
                                                 uint8_t* output,
                                                 size_t row_size,
                                                 GraphT const* graph,
                                                 T const* dataset,
                                                 size_t first_row,
                                                 size_t rows,
                                                 uint32_t graph_degree,
                                                 uint32_t dim,
                                                 int64_t dataset_stride);

template <typename T, typename IdxT>
CUVS_CAGRA_SERIALIZE_NOINLINE void write_hnswlib_rows_device_impl(
  raft::resources const& res,
  cuvs::util::kvikio_ofstream& os,
  size_t n_rows,
  uint32_t dim,
  uint32_t graph_degree,
  raft::device_matrix_view<const uint32_t, int64_t, raft::row_major> graph,
  T const* dataset_data,
  size_t dataset_n_rows,
  size_t dataset_dim,
  int64_t dataset_stride)
{
  auto const row_size =
    sizeof(int) + graph_degree * sizeof(IdxT) + dim * sizeof(T) + sizeof(size_t);
  if (n_rows == 0) { return; }

  RAFT_EXPECTS(dataset_n_rows > 0,
               "Invalid CAGRA dataset of size 0 during serialization, shape %zux%zu",
               dataset_n_rows,
               dataset_dim);
  RAFT_EXPECTS(static_cast<size_t>(graph.extent(0)) == n_rows && dataset_n_rows == n_rows,
               "CAGRA graph and dataset rows must match index size");

  auto const batch_rows = std::min<size_t>(
    n_rows, std::max<size_t>(1, cuvs::util::detail::kDeviceSerializationBatchBytes / row_size));
  auto output       = raft::make_device_vector<uint8_t, int64_t>(res, batch_rows * row_size);
  auto const stream = raft::resource::get_cuda_stream(res);

  size_t bytes_written   = 0;
  size_t next_report     = std::max<size_t>(1, n_rows / 10);
  auto const start_clock = std::chrono::system_clock::now();
  for (size_t first_row = 0; first_row < n_rows; first_row += batch_rows) {
    auto const rows = std::min(batch_rows, n_rows - first_row);
    RAFT_CUDA_TRY((launch_pack_hnswlib_rows<T, IdxT, uint32_t>(stream.get(),
                                                               output.data_handle(),
                                                               row_size,
                                                               graph.data_handle(),
                                                               dataset_data,
                                                               first_row,
                                                               rows,
                                                               graph_degree,
                                                               dim,
                                                               dataset_stride)));
    raft::resource::sync_stream(res);

    auto const bytes = rows * row_size;
    os.write_device(output.data_handle(), bytes);
    bytes_written += bytes;
    log_hnswlib_progress(first_row + rows, n_rows, bytes_written, start_clock, next_report);
  }
}

template <typename T, typename IdxT, typename CagraIndexT>
void write_hnswlib_rows_device(raft::resources const& res,
                               cuvs::util::kvikio_ofstream& os,
                               CagraIndexT const& index_)
{
  static_assert(is_device_cagra_hnsw_serialize_index_v<T, IdxT, CagraIndexT>,
                "write_hnswlib_rows_device requires a device-backed CAGRA index");
  auto const dataset = index_.dataset();
  write_hnswlib_rows_device_impl<T, IdxT>(res,
                                          os,
                                          static_cast<size_t>(index_.size()),
                                          index_.dim(),
                                          index_.graph_degree(),
                                          index_.graph(),
                                          dataset.data_const_view().data_handle(),
                                          static_cast<size_t>(dataset.n_rows()),
                                          static_cast<size_t>(dataset.dim()),
                                          dataset.data_const_view().stride(0));
}

CUVS_CAGRA_SERIALIZE_NOINLINE inline void write_hnswlib_empty_levels(std::ostream& os,
                                                                     size_t n_rows)
{
  constexpr size_t chunk_size = 16 * 1024;
  std::array<int, chunk_size> const zeros{};
  for (size_t first_row = 0; first_row < n_rows; first_row += chunk_size) {
    auto const rows = std::min(chunk_size, n_rows - first_row);
    os.write(reinterpret_cast<char const*>(zeros.data()), rows * sizeof(int));
  }
}

template <typename T, typename IdxT, typename CagraIndexT>
void serialize_to_hnswlib(
  raft::resources const& res,
  std::ostream& os,
  CagraIndexT const& index_,
  std::optional<raft::host_matrix_view<const T, int64_t, raft::row_major>> dataset)
{
  static_assert(is_cagra_hnsw_serialize_index_v<T, IdxT, CagraIndexT>,
                "serialize_to_hnswlib requires a dense device or host padded CAGRA index");

  int const dim = dataset ? dataset->extent(1) : index_.dim();
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("cagra::serialize");
  RAFT_LOG_DEBUG("Saving CAGRA index to hnswlib format, size %zu, dim %d",
                 static_cast<size_t>(index_.size()),
                 dim);

  write_hnswlib_header<T, IdxT>(os, index_, dim);
  write_hnswlib_rows_host<T, IdxT>(res, os, index_, dataset);
  write_hnswlib_empty_levels(os, static_cast<size_t>(index_.size()));
}

template <typename T, typename IdxT, typename CagraIndexT>
void serialize_to_hnswlib(
  raft::resources const& res,
  const std::string& filename,
  CagraIndexT const& index_,
  std::optional<raft::host_matrix_view<const T, int64_t, raft::row_major>> dataset)
{
  static_assert(is_cagra_hnsw_serialize_index_v<T, IdxT, CagraIndexT>,
                "serialize_to_hnswlib requires a dense device or host padded CAGRA index");

  int const dim = dataset ? dataset->extent(1) : index_.dim();
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("cagra::serialize");
  RAFT_LOG_DEBUG("Saving CAGRA index to hnswlib format, size %zu, dim %d",
                 static_cast<size_t>(index_.size()),
                 dim);

  cuvs::util::kvikio_ofstream of(filename);

  write_hnswlib_header<T, IdxT>(of, index_, dim);
  if constexpr (is_device_cagra_hnsw_serialize_index_v<T, IdxT, CagraIndexT>) {
    if (dataset) {
      write_hnswlib_rows_host<T, IdxT>(res, of, index_, dataset);
    } else {
      write_hnswlib_rows_device<T, IdxT>(res, of, index_);
    }
  } else {
    write_hnswlib_rows_host<T, IdxT>(res, of, index_, dataset);
  }
  write_hnswlib_empty_levels(of, static_cast<size_t>(index_.size()));

  of.close();
  if (!of) { RAFT_FAIL("Error writing output %s", filename.c_str()); }
}

struct cagra_serialized_header {
  cuvs::neighbors::cagra::serialized_dataset_kind dataset_kind;
  std::uint32_t dataset_kind_raw;
  std::uint32_t n_rows;
  std::uint32_t dim;
  std::uint32_t graph_degree;
  cuvs::distance::DistanceType metric;
};

CUVS_CAGRA_SERIALIZE_NOINLINE inline cagra_serialized_header deserialize_cagra_header_u32(
  raft::resources const& res,
  std::istream& is,
  bool (*validate_dtype)(char const*, std::size_t),
  std::size_t graph_elem_size)
{
  char dtype_string[4];
  RAFT_EXPECTS(is.read(dtype_string, 4), "cagra::deserialize: failed to read dtype prefix");
  RAFT_EXPECTS(validate_dtype(dtype_string, sizeof(dtype_string)),
               "cagra::deserialize: serialized dtype prefix does not match requested type");

  auto ver = raft::deserialize_scalar<int>(res, is);
  if (ver != serialization_version) {
    RAFT_FAIL("serialization version mismatch, expected %d, got %d ", serialization_version, ver);
  }
  auto const dataset_kind_raw = raft::deserialize_scalar<std::uint32_t>(res, is);
  RAFT_EXPECTS(is_valid_serialized_dataset_kind(dataset_kind_raw),
               "cagra::deserialize: invalid serialized dataset kind %u",
               dataset_kind_raw);
  auto const dataset_kind =
    static_cast<cuvs::neighbors::cagra::serialized_dataset_kind>(dataset_kind_raw);
  auto n_rows       = raft::deserialize_scalar<uint32_t>(res, is);
  auto dim          = raft::deserialize_scalar<std::uint32_t>(res, is);
  auto graph_degree = raft::deserialize_scalar<std::uint32_t>(res, is);
  auto metric       = raft::deserialize_scalar<cuvs::distance::DistanceType>(res, is);

  RAFT_EXPECTS(cuvs::util::is_valid_distance_type(metric),
               "cagra::deserialize: invalid metric value %d",
               static_cast<int>(metric));
  RAFT_EXPECTS(graph_degree <= cuvs::util::kMaxGraphDegree,
               "cagra::deserialize: graph_degree=%u exceeds maximum %u",
               graph_degree,
               cuvs::util::kMaxGraphDegree);
  RAFT_EXPECTS(
    cuvs::util::is_mul_no_overflow(
      static_cast<std::size_t>(n_rows), static_cast<std::size_t>(graph_degree), graph_elem_size),
    "cagra::deserialize: integer overflow in graph allocation "
    "(n_rows=%lld, graph_degree=%u, element_size=%zu)",
    static_cast<long long>(n_rows),
    graph_degree,
    graph_elem_size);
  return cagra_serialized_header{dataset_kind, dataset_kind_raw, n_rows, dim, graph_degree, metric};
}

CUVS_CAGRA_SERIALIZE_NOINLINE inline uint32_t deserialize_cagra_content_map(
  raft::resources const& res,
  std::istream& is,
  cuvs::neighbors::cagra::serialized_dataset_kind dataset_kind)
{
  auto content_map = raft::deserialize_scalar<uint32_t>(res, is);
  bool has_dataset = content_map & 0x1u;
  using kind       = cuvs::neighbors::cagra::serialized_dataset_kind;
  RAFT_EXPECTS(has_dataset == (dataset_kind != kind::none),
               "cagra::deserialize: dataset kind and content map disagree");
  return content_map;
}

CUVS_CAGRA_SERIALIZE_NOINLINE inline raft::device_matrix<uint32_t, int64_t>
deserialize_cagra_graph_to_device(raft::resources const& res,
                                  cuvs::util::kvikio_file_reader* reader,
                                  std::istream& is,
                                  uint32_t n_rows,
                                  uint32_t graph_degree)
{
  auto d_graph = raft::make_device_matrix<uint32_t, int64_t>(res, n_rows, graph_degree);
  if (reader != nullptr) {
    cuvs::util::detail::deserialize_mdspan(res, *reader, d_graph.view());
  } else {
    auto h_graph = raft::make_host_matrix<uint32_t, int64_t>(n_rows, graph_degree);
    raft::deserialize_mdspan(res, is, h_graph.view());
    raft::copy(d_graph.data_handle(),
               h_graph.data_handle(),
               h_graph.size(),
               raft::resource::get_cuda_stream(res));
    raft::resource::sync_stream(res);
  }
  return d_graph;
}

CUVS_CAGRA_SERIALIZE_NOINLINE inline raft::device_vector<uint32_t, int64_t>
deserialize_cagra_source_indices_to_device(raft::resources const& res,
                                           cuvs::util::kvikio_file_reader* reader,
                                           std::istream& is,
                                           uint32_t n_rows)
{
  auto d_source_indices = raft::make_device_vector<uint32_t, int64_t>(res, n_rows);
  if (reader != nullptr) {
    cuvs::util::detail::deserialize_mdspan(res, *reader, d_source_indices.view());
  } else {
    auto h_source_indices = raft::make_host_vector<uint32_t, int64_t>(n_rows);
    raft::deserialize_mdspan(res, is, h_source_indices.view());
    raft::copy(d_source_indices.data_handle(),
               h_source_indices.data_handle(),
               h_source_indices.size(),
               raft::resource::get_cuda_stream(res));
    raft::resource::sync_stream(res);
  }
  return d_source_indices;
}

template <typename T>
CUVS_CAGRA_SERIALIZE_NOINLINE void skip_dense_dataset_noinline(raft::resources const& res,
                                                               std::istream& is)
{
  cuvs::neighbors::detail::skip_dense_dataset<T, int64_t>(res, is);
}

template <typename T, cuvs::neighbors::ann_dataset_view DatasetViewT>
CUVS_CAGRA_SERIALIZE_NOINLINE auto deserialize_cagra_dataset_owner(
  raft::resources const& res,
  cuvs::util::kvikio_file_reader* reader,
  std::istream& is,
  cuvs::neighbors::cagra::serialized_dataset_kind dataset_kind,
  std::uint32_t dataset_kind_raw,
  bool has_dataset,
  bool has_out_dataset) -> std::unique_ptr<cuvs::neighbors::owning_dataset_for_view_t<DatasetViewT>>
{
  using owner_t = cuvs::neighbors::owning_dataset_for_view_t<DatasetViewT>;
  std::unique_ptr<owner_t> dataset_owner{};
  if (!has_dataset) { return dataset_owner; }

  if (!has_out_dataset) {
    if constexpr (is_graph_only_dataset_view_v<DatasetViewT>) {
      RAFT_FAIL("cagra::deserialize: quantized index files must contain only the graph");
    } else {
      skip_dense_dataset_noinline<T>(res, is);
    }
    return dataset_owner;
  }

  if constexpr (is_graph_only_dataset_view_v<DatasetViewT>) {
    RAFT_FAIL("cagra::deserialize: quantized index files must contain only the graph");
  } else {
    auto const expected_kind = serialized_dataset_kind_for_view<DatasetViewT>();
    RAFT_EXPECTS(dataset_kind == expected_kind,
                 "cagra::deserialize: serialized dataset kind %u does not match requested kind %u",
                 dataset_kind_raw,
                 static_cast<std::uint32_t>(expected_kind));
    if (reader != nullptr) {
      if constexpr (cuvs::neighbors::is_device_padded_dataset_view_v<DatasetViewT>) {
        dataset_owner =
          cuvs::neighbors::detail::deserialize_padded_dataset<T, int64_t>(res, *reader);
      } else if constexpr (cuvs::neighbors::is_device_standard_dataset_view_v<DatasetViewT>) {
        dataset_owner =
          cuvs::neighbors::detail::deserialize_standard_dataset<T, int64_t>(res, *reader);
      } else if constexpr (cuvs::neighbors::is_host_padded_dataset_view_v<DatasetViewT>) {
        dataset_owner =
          cuvs::neighbors::detail::deserialize_host_padded_dataset<T, int64_t>(res, *reader);
      } else if constexpr (cuvs::neighbors::is_host_standard_dataset_view_v<DatasetViewT>) {
        dataset_owner =
          cuvs::neighbors::detail::deserialize_host_standard_dataset<T, int64_t>(res, *reader);
      } else {
        static_assert(sizeof(DatasetViewT) == 0,
                      "deserialize: dataset deserialization is not implemented for this view");
      }
    } else {
      if constexpr (cuvs::neighbors::is_device_padded_dataset_view_v<DatasetViewT>) {
        dataset_owner = cuvs::neighbors::detail::deserialize_padded_dataset<T, int64_t>(res, is);
      } else if constexpr (cuvs::neighbors::is_device_standard_dataset_view_v<DatasetViewT>) {
        dataset_owner = cuvs::neighbors::detail::deserialize_standard_dataset<T, int64_t>(res, is);
      } else if constexpr (cuvs::neighbors::is_host_padded_dataset_view_v<DatasetViewT>) {
        dataset_owner =
          cuvs::neighbors::detail::deserialize_host_padded_dataset<T, int64_t>(res, is);
      } else if constexpr (cuvs::neighbors::is_host_standard_dataset_view_v<DatasetViewT>) {
        dataset_owner =
          cuvs::neighbors::detail::deserialize_host_standard_dataset<T, int64_t>(res, is);
      } else {
        static_assert(sizeof(DatasetViewT) == 0,
                      "deserialize: dataset deserialization is not implemented for this view");
      }
    }
  }
  return dataset_owner;
}

template <typename T, typename IdxT, cuvs::neighbors::ann_dataset_view DatasetViewT>
CUVS_CAGRA_SERIALIZE_NOINLINE void deserialize_dispatch(
  raft::resources const& res,
  cuvs::util::kvikio_file_reader* reader,
  std::istream& is,
  cuvs::neighbors::cagra::index<T, IdxT, DatasetViewT>* index_,
  std::unique_ptr<cuvs::neighbors::owning_dataset_for_view_t<DatasetViewT>>* out_dataset)
{
  static_assert(std::is_same_v<IdxT, uint32_t>, "cagra::deserialize requires uint32_t index type");
  using index_t      = cuvs::neighbors::cagra::index<T, IdxT, DatasetViewT>;
  using graph_type_t = typename index_t::graph_index_type;
  static_assert(std::is_same_v<graph_type_t, uint32_t>,
                "cagra::deserialize requires uint32_t graph index type");

  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("cagra::deserialize");

  auto const hdr = deserialize_cagra_header_u32(
    res, is, &cuvs::util::validate_serialized_dtype<T>, sizeof(graph_type_t));

  auto graph = deserialize_cagra_graph_to_device(res, reader, is, hdr.n_rows, hdr.graph_degree);
  auto content_map   = deserialize_cagra_content_map(res, is, hdr.dataset_kind);
  auto dataset_owner = deserialize_cagra_dataset_owner<T, DatasetViewT>(res,
                                                                        reader,
                                                                        is,
                                                                        hdr.dataset_kind,
                                                                        hdr.dataset_kind_raw,
                                                                        (content_map & 0x1u) != 0,
                                                                        out_dataset != nullptr);

  if (dataset_owner) {
    *index_ =
      index_t(res, hdr.metric, dataset_owner->view(), raft::make_const_mdspan(graph.view()));
  } else {
    *index_ = index_t(res, hdr.metric);
  }
  index_->update_graph(res, std::move(graph));
  if (content_map & 0x2u) {
    index_->update_source_indices(
      deserialize_cagra_source_indices_to_device(res, reader, is, hdr.n_rows));
  }
  if (dataset_owner) { *out_dataset = std::move(dataset_owner); }
}

template <typename T, typename IdxT, cuvs::neighbors::ann_dataset_view DatasetViewT>
void deserialize(
  raft::resources const& res,
  std::istream& is,
  cuvs::neighbors::cagra::index<T, IdxT, DatasetViewT>* index_,
  std::unique_ptr<cuvs::neighbors::owning_dataset_for_view_t<DatasetViewT>>* out_dataset = nullptr)
{
  deserialize_dispatch(res, nullptr, is, index_, out_dataset);
}

template <typename T, typename IdxT, cuvs::neighbors::ann_dataset_view DatasetViewT>
void deserialize(
  raft::resources const& res,
  const std::string& filename,
  cuvs::neighbors::cagra::index<T, IdxT, DatasetViewT>* index_,
  std::unique_ptr<cuvs::neighbors::owning_dataset_for_view_t<DatasetViewT>>* out_dataset = nullptr)
{
  cuvs::util::kvikio_file_reader reader(filename);
  deserialize_dispatch(res, &reader, reader.stream(), index_, out_dataset);
}
}  // namespace cuvs::neighbors::cagra::detail

#undef CUVS_CAGRA_SERIALIZE_NOINLINE
