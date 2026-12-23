/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/core/c_api.h>
#include <cuvs/neighbors/ivf_rabitq_bitplane.h>
#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>
#include <cuvs/neighbors/range_search.h>

#include "../core/exceptions.hpp"
#include "../core/interop.hpp"
#include "range_search.hpp"

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/numpy_serializer.hpp>
#include <raft/core/resources.hpp>

#include <dlpack/dlpack.h>

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <variant>

namespace bp = cuvs::neighbors::ivf_rabitq;

static_assert(static_cast<int>(bp::record_layout::aligned) ==
                  CUVS_IVF_RABITQ_BITPLANE_RECORD_ALIGNED &&
                static_cast<int>(bp::record_layout::packed) ==
                  CUVS_IVF_RABITQ_BITPLANE_RECORD_PACKED,
              "cuvsIvfRabitqBitplaneRecordLayout must match ivf_rabitq::record_layout");
static_assert(static_cast<int>(bp::io_mode::pinned) == CUVS_IVF_RABITQ_BITPLANE_IO_PINNED &&
                static_cast<int>(bp::io_mode::buffered) == CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED &&
                static_cast<int>(bp::io_mode::direct) == CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT,
              "cuvsIvfRabitqBitplaneIoMode must match ivf_rabitq::io_mode");
static_assert(static_cast<int>(bp::row_order::dataset) ==
                  CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_DATASET &&
                static_cast<int>(bp::row_order::index) == CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_INDEX,
              "cuvsIvfRabitqBitplaneRowOrder must match ivf_rabitq::row_order");
static_assert(static_cast<int>(bp::level_placement::device) ==
                  CUVS_IVF_RABITQ_BITPLANE_LEVEL_DEVICE &&
                static_cast<int>(bp::level_placement::host) ==
                  CUVS_IVF_RABITQ_BITPLANE_LEVEL_HOST &&
                static_cast<int>(bp::level_placement::file) == CUVS_IVF_RABITQ_BITPLANE_LEVEL_FILE,
              "cuvsIvfRabitqBitplaneLevelPlacement must match ivf_rabitq::level_placement");

/** A bit-plane index with float32 or float16 rows, or nothing before a build or a load. */
struct cuvsIvfRabitqBitplaneIndex {
  using f32_index = bp::bitplane_index<float, int64_t>;
  using f16_index = bp::bitplane_index<half, int64_t>;
  std::variant<std::monostate, f32_index, f16_index> index;
};

namespace {

auto convert_index_params(const cuvsIvfRabitqBitplaneIndexParams& p) -> bp::bitplane_index_params
{
  RAFT_EXPECTS(p.n_levels <= CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS,
               "n_levels must be at most %d",
               CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS);
  RAFT_EXPECTS(p.level0_factors == CUVS_IVF_RABITQ_BITPLANE_FACTOR_FLOAT32 ||
                 p.level0_factors == CUVS_IVF_RABITQ_BITPLANE_FACTOR_FLOAT16,
               "Unknown level0_factors value %d",
               static_cast<int>(p.level0_factors));
  RAFT_EXPECTS(p.rotation == CUVS_IVF_RABITQ_BITPLANE_ROTATION_HAAR ||
                 p.rotation == CUVS_IVF_RABITQ_BITPLANE_ROTATION_FHT_KAC,
               "Unknown rotation value %d",
               static_cast<int>(p.rotation));
  RAFT_EXPECTS(p.id_map == CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_DEVICE ||
                 p.id_map == CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_HOST,
               "Unknown id_map placement %d",
               static_cast<int>(p.id_map));
  RAFT_EXPECTS(
    p.kmeans_type == CUVS_KMEANS_TYPE_KMEANS || p.kmeans_type == CUVS_KMEANS_TYPE_KMEANS_BALANCED,
    "Unknown kmeans_type %d",
    static_cast<int>(p.kmeans_type));
  RAFT_EXPECTS(p.refine_records == CUVS_IVF_RABITQ_BITPLANE_RECORD_ALIGNED ||
                 p.refine_records == CUVS_IVF_RABITQ_BITPLANE_RECORD_PACKED,
               "Unknown refine_records layout %d",
               static_cast<int>(p.refine_records));
  bp::bitplane_index_params out;
  out.metric       = static_cast<cuvs::distance::DistanceType>(p.metric);
  out.n_lists      = p.n_lists;
  out.bits_per_dim = p.bits_per_dim;
  out.level_bits.assign(p.level_bits, p.level_bits + p.n_levels);
  out.level0_factors               = static_cast<bp::factor_dtype>(p.level0_factors);
  out.refine_records               = static_cast<bp::record_layout>(p.refine_records);
  out.kmeans_n_iters               = p.kmeans_n_iters;
  out.kmeans_type                  = static_cast<cuvs::cluster::kmeans::kmeans_type>(p.kmeans_type);
  out.max_train_points_per_cluster = p.max_train_points_per_cluster;
  out.rotation                     = static_cast<bp::rotation_kind>(p.rotation);
  out.fast_quantize                = p.fast_quantize;
  out.seed                         = p.seed;
  out.device_levels                = p.device_levels;
  out.id_map                       = static_cast<bp::memory_placement>(p.id_map);
  out.batch_size                   = p.batch_size;
  if (p.row_file_path != nullptr) { out.row_file_path = p.row_file_path; }
  return out;
}

auto io_mode_of(cuvsIvfRabitqBitplaneIoMode io_mode) -> bp::io_mode
{
  RAFT_EXPECTS(io_mode == CUVS_IVF_RABITQ_BITPLANE_IO_PINNED ||
                 io_mode == CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED ||
                 io_mode == CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT,
               "Unknown io mode %d",
               static_cast<int>(io_mode));
  return static_cast<bp::io_mode>(io_mode);
}

auto row_order_of(cuvsIvfRabitqBitplaneRowOrder order) -> bp::row_order
{
  RAFT_EXPECTS(order == CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_DATASET ||
                 order == CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_INDEX,
               "Unknown row order %d",
               static_cast<int>(order));
  return static_cast<bp::row_order>(order);
}

auto convert_search_params(const cuvsIvfRabitqBitplaneRangeSearchParams& p)
  -> bp::range_search_params
{
  RAFT_EXPECTS(p.kernel == CUVS_IVF_RABITQ_BITPLANE_SCAN_AUTO ||
                 p.kernel == CUVS_IVF_RABITQ_BITPLANE_SCAN_DP4A ||
                 p.kernel == CUVS_IVF_RABITQ_BITPLANE_SCAN_MMA,
               "Unknown scan kernel %d",
               static_cast<int>(p.kernel));
  bp::range_search_params out;
  out.failure_probability = p.failure_probability;
  out.exact               = p.exact;
  out.band_capacity       = p.band_capacity;
  out.max_batch           = p.max_batch;
  out.capacity_hint       = p.capacity_hint;
  out.kernel              = static_cast<bp::scan_kernel>(p.kernel);
  out.scan_group_size     = p.scan_group_size;
  out.max_k               = p.max_k;
  out.select              = cuvs::neighbors::range_c::range_select(p.select);
  out.exact_totals        = p.exact_totals;
  out.exact_regroup       = p.exact_regroup;
  return out;
}

/** Calls `fn(index)` with the built index, whatever its row type. */
template <typename Fn>
void with_index(cuvsIvfRabitqBitplaneIndex_t index, Fn&& fn)
{
  RAFT_EXPECTS(index != nullptr, "index must not be NULL");
  std::visit(
    [&](auto& idx) {
      if constexpr (std::is_same_v<std::decay_t<decltype(idx)>, std::monostate>) {
        RAFT_FAIL("The bit-plane index has not been built or deserialized");
      } else {
        fn(idx);
      }
    },
    index->index);
}

/** Calls `fn.template operator()<T>()` with the row type T of a float32 or float16 tensor. */
template <typename Fn>
void dispatch_row_type(const DLDataType& d, Fn&& fn)
{
  if (d.code == kDLFloat && d.bits == 32) {
    fn.template operator()<float>();
  } else if (d.code == kDLFloat && d.bits == 16) {
    fn.template operator()<half>();
  } else {
    RAFT_FAIL("Unsupported row dtype: %d and bits: %d (float32 or float16 rows)", d.code, d.bits);
  }
}

/** Whether a tensor is in device memory (kDLCUDA or managed). */
auto on_device(const DLTensor& t) -> bool
{
  return t.device.device_type == kDLCUDA || t.device.device_type == kDLCUDAManaged;
}

auto range_queries(DLManagedTensor* queries)
{
  RAFT_EXPECTS(queries != nullptr, "queries must not be NULL");
  RAFT_EXPECTS(cuvs::core::is_dlpack_device_compatible(queries->dl_tensor),
               "queries should have device compatible memory");
  const auto& d = queries->dl_tensor.dtype;
  RAFT_EXPECTS(d.code == kDLFloat && d.bits == 32,
               "Unsupported queries dtype: %d and bits: %d (the queries must be float32)",
               d.code,
               d.bits);
  return cuvs::core::from_dlpack<raft::device_matrix_view<const float, int64_t, raft::row_major>>(
    queries);
}

/** Reads the row type from the 4-byte numpy dtype prefix of a serialized index. */
auto serialized_row_dtype(const char* filename) -> DLDataType
{
  std::ifstream is(filename, std::ios::in | std::ios::binary);
  if (!is) { RAFT_FAIL("Cannot open file %s", filename); }
  char dtype_string[4]{};
  if (!is.read(dtype_string, sizeof(dtype_string))) {
    RAFT_FAIL("Invalid or truncated index header in file %s", filename);
  }
  const auto dtype =
    raft::numpy_serializer::parse_descr(std::string(dtype_string, sizeof(dtype_string)));
  if (dtype.kind == 'f' && dtype.itemsize == 4) { return DLDataType{kDLFloat, 32, 1}; }
  if ((dtype.kind == 'f' || dtype.kind == 'e') && dtype.itemsize == 2) {
    return DLDataType{kDLFloat, 16, 1};
  }
  RAFT_FAIL("Unsupported row dtype in file %s: itemsize %d kind %c",
            filename,
            static_cast<int>(dtype.itemsize),
            dtype.kind);
}

/** The C++ level file of a C one. */
auto level_file_of(const cuvsIvfRabitqBitplaneLevelFile& f) -> bp::level_file
{
  RAFT_EXPECTS(f.path != nullptr, "the level file's path must not be NULL");
  return bp::level_file{std::string(f.path), io_mode_of(f.io_mode), f.io_threads, f.host_levels};
}

/** Loads an index file into `index` with the file's row type and the given placement overrides. */
void deserialize_into(cuvsResources_t res,
                      const char* filename,
                      std::optional<uint32_t> device_levels,
                      std::optional<bp::memory_placement> id_map,
                      const cuvsIvfRabitqBitplaneLevelFile* levels,
                      cuvsIvfRabitqBitplaneIndex_t index)
{
  RAFT_EXPECTS(filename != nullptr && index != nullptr, "filename and index must not be NULL");
  auto res_ptr     = reinterpret_cast<raft::resources*>(res);
  const auto dtype = serialized_row_dtype(filename);
  std::optional<bp::level_file> level_file;
  if (levels != nullptr) { level_file = level_file_of(*levels); }
  index->index.emplace<std::monostate>();
  dispatch_row_type(dtype, [&]<typename T>() {
    bp::bitplane_index<T, int64_t> idx(*res_ptr);
    bp::deserialize(*res_ptr, std::string(filename), &idx, device_levels, id_map, level_file);
    index->index.template emplace<bp::bitplane_index<T, int64_t>>(std::move(idx));
  });
}

}  // namespace

extern "C" cuvsError_t cuvsIvfRabitqBitplaneIndexParamsCreate(
  cuvsIvfRabitqBitplaneIndexParams_t* params)
{
  return cuvs::core::translate_exceptions([=] {
    const bp::bitplane_index_params d;
    RAFT_EXPECTS(d.level_bits.size() <= CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS,
                 "Too many default code levels");
    auto p            = new cuvsIvfRabitqBitplaneIndexParams{};
    p->metric         = static_cast<cuvsDistanceType>(d.metric);
    p->n_lists        = d.n_lists;
    p->bits_per_dim   = d.bits_per_dim;
    p->n_levels       = static_cast<uint32_t>(d.level_bits.size());
    p->level0_factors = static_cast<cuvsIvfRabitqBitplaneFactorDtype>(d.level0_factors);
    p->refine_records = static_cast<cuvsIvfRabitqBitplaneRecordLayout>(d.refine_records);
    p->kmeans_n_iters = d.kmeans_n_iters;
    p->kmeans_type    = static_cast<cuvsKMeansType>(d.kmeans_type);
    p->max_train_points_per_cluster = d.max_train_points_per_cluster;
    p->rotation                     = static_cast<cuvsIvfRabitqBitplaneRotation>(d.rotation);
    p->fast_quantize                = d.fast_quantize;
    p->seed                         = d.seed;
    p->device_levels                = d.device_levels;
    p->id_map                       = static_cast<cuvsIvfRabitqBitplanePlacement>(d.id_map);
    p->batch_size                   = d.batch_size;
    p->row_file_path                = nullptr;  // d.row_file_path is empty: no file
    std::copy(d.level_bits.begin(), d.level_bits.end(), p->level_bits);
    *params = p;
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneIndexParamsDestroy(
  cuvsIvfRabitqBitplaneIndexParams_t params)
{
  return cuvs::core::translate_exceptions([=] { delete params; });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneRangeSearchParamsCreate(
  cuvsIvfRabitqBitplaneRangeSearchParams_t* params)
{
  return cuvs::core::translate_exceptions([=] {
    const bp::range_search_params d;
    *params = new cuvsIvfRabitqBitplaneRangeSearchParams{
      .failure_probability = d.failure_probability,
      .exact               = d.exact,
      .band_capacity       = d.band_capacity,
      .max_batch           = d.max_batch,
      .capacity_hint       = d.capacity_hint,
      .kernel              = static_cast<cuvsIvfRabitqBitplaneScanKernel>(d.kernel),
      .scan_group_size     = d.scan_group_size,
      .max_k               = d.max_k,
      .select              = static_cast<cuvsRangeSelect>(d.select),
      .exact_totals        = d.exact_totals,
      .exact_regroup       = d.exact_regroup};
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneRangeSearchParamsDestroy(
  cuvsIvfRabitqBitplaneRangeSearchParams_t params)
{
  return cuvs::core::translate_exceptions([=] { delete params; });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneIndexCreate(cuvsIvfRabitqBitplaneIndex_t* index)
{
  return cuvs::core::translate_exceptions([=] { *index = new cuvsIvfRabitqBitplaneIndex{}; });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneIndexDestroy(cuvsIvfRabitqBitplaneIndex_t index)
{
  return cuvs::core::translate_exceptions([=] { delete index; });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneIndexGetDtype(cuvsIvfRabitqBitplaneIndex_t index,
                                                          DLDataType* dtype)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(index != nullptr && dtype != nullptr, "index and dtype must not be NULL");
    *dtype = DLDataType{0, 0, 0};
    if (std::holds_alternative<bp::bitplane_index<float, int64_t>>(index->index)) {
      *dtype = DLDataType{kDLFloat, 32, 1};
    } else if (std::holds_alternative<bp::bitplane_index<half, int64_t>>(index->index)) {
      *dtype = DLDataType{kDLFloat, 16, 1};
    }
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneIndexGetMetric(cuvsIvfRabitqBitplaneIndex_t index,
                                                           cuvsDistanceType* metric)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(metric != nullptr, "metric must not be NULL");
    with_index(index,
               [&](const auto& idx) { *metric = static_cast<cuvsDistanceType>(idx.metric()); });
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneIndexGetSize(cuvsIvfRabitqBitplaneIndex_t index,
                                                         int64_t* size)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(size != nullptr, "size must not be NULL");
    with_index(index, [&](const auto& idx) { *size = idx.size(); });
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneIndexGetDim(cuvsIvfRabitqBitplaneIndex_t index,
                                                        int64_t* dim)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(dim != nullptr, "dim must not be NULL");
    with_index(index, [&](const auto& idx) { *dim = idx.dim(); });
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneIndexGetNLists(cuvsIvfRabitqBitplaneIndex_t index,
                                                           int64_t* n_lists)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(n_lists != nullptr, "n_lists must not be NULL");
    with_index(index, [&](const auto& idx) { *n_lists = idx.n_lists(); });
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneIndexGetLevelBits(cuvsIvfRabitqBitplaneIndex_t index,
                                                              uint32_t* n_levels,
                                                              uint32_t* level_bits)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(n_levels != nullptr, "n_levels must not be NULL");
    with_index(index, [&](const auto& idx) {
      const auto& bits = idx.level_bits();
      RAFT_EXPECTS(bits.size() <= CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS, "Too many code levels");
      *n_levels = static_cast<uint32_t>(bits.size());
      if (level_bits != nullptr) { std::copy(bits.begin(), bits.end(), level_bits); }
    });
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneIndexGetPlacement(
  cuvsIvfRabitqBitplaneIndex_t index,
  uint32_t* device_levels,
  uint32_t* host_levels,
  cuvsIvfRabitqBitplanePlacement* id_map)
{
  return cuvs::core::translate_exceptions([=] {
    with_index(index, [&](const auto& idx) {
      if (device_levels != nullptr) { *device_levels = idx.device_levels(); }
      if (host_levels != nullptr) { *host_levels = idx.host_levels(); }
      if (id_map != nullptr) {
        *id_map = static_cast<cuvsIvfRabitqBitplanePlacement>(idx.id_map_placement());
      }
    });
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneIndexGetRefineRecordLayout(
  cuvsIvfRabitqBitplaneIndex_t index, cuvsIvfRabitqBitplaneRecordLayout* refine_records)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(refine_records != nullptr, "refine_records must not be NULL");
    with_index(index, [&](const auto& idx) {
      *refine_records = static_cast<cuvsIvfRabitqBitplaneRecordLayout>(idx.refine_record_layout());
    });
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneIndexHasRows(cuvsIvfRabitqBitplaneIndex_t index,
                                                         bool* has_rows)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(has_rows != nullptr, "has_rows must not be NULL");
    with_index(index, [&](const auto& idx) {
      *has_rows = idx.rows().has_value() || idx.row_file_data() != nullptr;
    });
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneBuild(cuvsResources_t res,
                                                  cuvsIvfRabitqBitplaneIndexParams_t params,
                                                  DLManagedTensor* dataset_tensor,
                                                  cuvsIvfRabitqBitplaneIndex_t index)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(params != nullptr && dataset_tensor != nullptr && index != nullptr,
                 "params, dataset and index must not be NULL");
    auto res_ptr           = reinterpret_cast<raft::resources*>(res);
    const auto build_param = convert_index_params(*params);
    const auto& dataset    = dataset_tensor->dl_tensor;
    index->index.emplace<std::monostate>();
    dispatch_row_type(dataset.dtype, [&]<typename T>() {
      if (on_device(dataset)) {
        auto mds =
          cuvs::core::from_dlpack<raft::device_matrix_view<const T, int64_t, raft::row_major>>(
            dataset_tensor);
        index->index.template emplace<bp::bitplane_index<T, int64_t>>(
          bp::build(*res_ptr, build_param, mds));
      } else {
        auto mds =
          cuvs::core::from_dlpack<raft::host_matrix_view<const T, int64_t, raft::row_major>>(
            dataset_tensor);
        index->index.template emplace<bp::bitplane_index<T, int64_t>>(
          bp::build(*res_ptr, build_param, mds));
      }
    });
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneUpdateRows(cuvsResources_t res,
                                                       cuvsIvfRabitqBitplaneIndex_t index,
                                                       DLManagedTensor* rows_tensor,
                                                       cuvsIvfRabitqBitplaneRowOrder order)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(rows_tensor != nullptr, "rows must not be NULL");
    const auto row_order = row_order_of(order);
    auto res_ptr         = reinterpret_cast<raft::resources*>(res);
    const auto& rows     = rows_tensor->dl_tensor;
    with_index(index, [&](auto& idx) {
      using T = typename std::decay_t<decltype(idx)>::value_type;
      RAFT_EXPECTS(rows.dtype.code == kDLFloat && rows.dtype.bits == 8 * sizeof(T),
                   "The rows must have the dtype of the index (float%d)",
                   static_cast<int>(8 * sizeof(T)));
      if (on_device(rows)) {
        idx.update_rows(
          *res_ptr,
          cuvs::core::from_dlpack<raft::device_matrix_view<const T, int64_t, raft::row_major>>(
            rows_tensor),
          row_order);
      } else {
        idx.update_rows(
          *res_ptr,
          cuvs::core::from_dlpack<raft::host_matrix_view<const T, int64_t, raft::row_major>>(
            rows_tensor),
          row_order);
      }
    });
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneUpdateRowsFromFile(cuvsResources_t res,
                                                               cuvsIvfRabitqBitplaneIndex_t index,
                                                               const char* path,
                                                               uint64_t offset,
                                                               cuvsIvfRabitqBitplaneIoMode io_mode,
                                                               cuvsIvfRabitqBitplaneRowOrder order,
                                                               uint32_t io_threads)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(path != nullptr, "path must not be NULL");
    const bp::row_file file{
      std::string(path), offset, io_mode_of(io_mode), row_order_of(order), io_threads};
    auto res_ptr = reinterpret_cast<raft::resources*>(res);
    with_index(index, [&](auto& idx) { idx.update_rows(*res_ptr, file); });
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneIndexGetRowsOrder(cuvsIvfRabitqBitplaneIndex_t index,
                                                              cuvsIvfRabitqBitplaneRowOrder* order)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(order != nullptr, "order must not be NULL");
    with_index(index, [&](const auto& idx) {
      *order = static_cast<cuvsIvfRabitqBitplaneRowOrder>(idx.rows_order());
    });
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneReorderRows(cuvsResources_t res,
                                                        cuvsIvfRabitqBitplaneIndex_t index,
                                                        const char* path,
                                                        uint64_t offset,
                                                        cuvsIvfRabitqBitplaneIoMode io_mode,
                                                        uint32_t io_threads,
                                                        const char* out_path,
                                                        uint64_t buffer_bytes)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(path != nullptr && out_path != nullptr, "path and out_path must not be NULL");
    const bp::row_file in{
      std::string(path), offset, io_mode_of(io_mode), bp::row_order::dataset, io_threads};
    auto res_ptr = reinterpret_cast<raft::resources*>(res);
    with_index(index, [&](const auto& idx) {
      bp::reorder_rows(*res_ptr, idx, in, std::string(out_path), buffer_bytes);
    });
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneRowPositions(cuvsResources_t res,
                                                         cuvsIvfRabitqBitplaneIndex_t index,
                                                         DLManagedTensor* ids,
                                                         DLManagedTensor* positions)
{
  return cuvs::core::translate_exceptions([=] {
    namespace rc = cuvs::neighbors::range_c;
    auto ids_v   = rc::device_vector<const int64_t>(ids, "ids");
    auto pos_v   = rc::device_vector<int64_t>(positions, "positions");
    auto res_ptr = reinterpret_cast<raft::resources*>(res);
    with_index(index, [&](const auto& idx) { bp::row_positions(*res_ptr, idx, ids_v, pos_v); });
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneRangeSearch(
  cuvsResources_t res,
  cuvsIvfRabitqBitplaneRangeSearchParams_t params,
  cuvsIvfRabitqBitplaneIndex_t index,
  DLManagedTensor* queries_tensor,
  DLManagedTensor* radii_tensor,
  DLManagedTensor* probe_margins_tensor,
  DLManagedTensor* row_offsets_tensor,
  DLManagedTensor* indices_tensor,
  DLManagedTensor* distances_tensor,
  DLManagedTensor* n_neighbors_tensor,
  DLManagedTensor* status_tensor,
  DLManagedTensor* total_neighbors_tensor,
  cuvsFilter filter)
{
  return cuvs::core::translate_exceptions([=] {
    namespace rc = cuvs::neighbors::range_c;
    RAFT_EXPECTS(params != nullptr, "params must not be NULL");
    auto res_ptr       = reinterpret_cast<raft::resources*>(res);
    auto search_params = convert_search_params(*params);
    with_index(index, [&](const auto& idx) {
      auto queries     = range_queries(queries_tensor);
      auto radii       = rc::parse_radii(radii_tensor, queries.extent(0));
      auto margins     = rc::optional_vector<const float>(probe_margins_tensor);
      auto row_offsets = rc::device_vector<int64_t>(row_offsets_tensor, "row_offsets");
      auto indices     = rc::device_vector<int64_t>(indices_tensor, "indices");
      auto distances   = rc::optional_vector<float>(distances_tensor);
      auto n_neighbors = rc::n_neighbors_arg(n_neighbors_tensor);
      auto status      = rc::optional_status(status_tensor);
      search_params.total_neighbors =
        rc::optional_totals(total_neighbors_tensor, queries.extent(0));
      rc::with_filter(filter, idx.size(), [&](const auto& sample_filter) {
        if (radii.device.has_value()) {
          bp::range_search(*res_ptr,
                           search_params,
                           idx,
                           queries,
                           *radii.device,
                           margins,
                           row_offsets,
                           indices,
                           distances,
                           n_neighbors,
                           status,
                           sample_filter);
        } else {
          bp::range_search(*res_ptr,
                           search_params,
                           idx,
                           queries,
                           radii.host,
                           margins,
                           row_offsets,
                           indices,
                           distances,
                           n_neighbors,
                           status,
                           sample_filter);
        }
      });
    });
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneRangeSearchAlloc(
  cuvsResources_t res,
  cuvsIvfRabitqBitplaneRangeSearchParams_t params,
  cuvsIvfRabitqBitplaneIndex_t index,
  DLManagedTensor* queries_tensor,
  DLManagedTensor* radii_tensor,
  DLManagedTensor* probe_margins_tensor,
  cuvsRangeResult_t result,
  DLManagedTensor* status_tensor,
  DLManagedTensor* total_neighbors_tensor,
  cuvsFilter filter)
{
  return cuvs::core::translate_exceptions([=] {
    namespace rc = cuvs::neighbors::range_c;
    RAFT_EXPECTS(params != nullptr && result != nullptr, "params and result must not be NULL");
    auto res_ptr       = reinterpret_cast<raft::resources*>(res);
    auto search_params = convert_search_params(*params);
    result->csr.reset();
    with_index(index, [&](const auto& idx) {
      auto queries = range_queries(queries_tensor);
      auto radii   = rc::parse_radii(radii_tensor, queries.extent(0));
      auto margins = rc::optional_vector<const float>(probe_margins_tensor);
      search_params.total_neighbors =
        rc::optional_totals(total_neighbors_tensor, queries.extent(0));
      search_params.query_status = rc::optional_query_status(status_tensor, queries.extent(0));
      auto& csr                  = result->csr.emplace(
        *res_ptr, queries.extent(0), static_cast<int64_t>(idx.size()), int64_t{0});
      try {
        rc::with_filter(filter, idx.size(), [&](const auto& sample_filter) {
          if (radii.device.has_value()) {
            bp::range_search(
              *res_ptr, search_params, idx, queries, *radii.device, margins, csr, sample_filter);
          } else {
            bp::range_search(
              *res_ptr, search_params, idx, queries, radii.host, margins, csr, sample_filter);
          }
        });
      } catch (...) {
        result->csr.reset();
        throw;
      }
    });
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneCalibrateRange(cuvsResources_t res,
                                                           cuvsRangeCalibrationParams_t params,
                                                           cuvsIvfRabitqBitplaneIndex_t index,
                                                           DLManagedTensor* queries_tensor,
                                                           DLManagedTensor* gt_offsets_tensor,
                                                           DLManagedTensor* gt_indices_tensor,
                                                           DLManagedTensor* gt_distances_tensor,
                                                           cuvsRangeCalibration_t calibration)
{
  return cuvs::core::translate_exceptions([=] {
    namespace rc = cuvs::neighbors::range_c;
    RAFT_EXPECTS(params != nullptr && calibration != nullptr,
                 "params and calibration must not be NULL");
    RAFT_EXPECTS(gt_offsets_tensor != nullptr && gt_indices_tensor != nullptr &&
                   gt_distances_tensor != nullptr,
                 "The bit-plane index is calibrated with ground truth: gt_offsets, gt_indices and "
                 "gt_distances must not be NULL");
    auto res_ptr     = reinterpret_cast<raft::resources*>(res);
    const auto cal_p = rc::calibration_params(*params);
    with_index(index, [&](const auto& idx) {
      calibration->calibration =
        bp::calibrate_range(*res_ptr,
                            cal_p,
                            idx,
                            range_queries(queries_tensor),
                            rc::device_vector<const int64_t>(gt_offsets_tensor, "gt_offsets"),
                            rc::device_vector<const int64_t>(gt_indices_tensor, "gt_indices"),
                            rc::device_vector<const float>(gt_distances_tensor, "gt_distances"));
    });
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneIsCalibrationOf(cuvsResources_t res,
                                                            cuvsRangeCalibration_t calibration,
                                                            cuvsIvfRabitqBitplaneIndex_t index,
                                                            bool* is_calibration)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(calibration != nullptr && is_calibration != nullptr,
                 "calibration and is_calibration must not be NULL");
    auto res_ptr = reinterpret_cast<raft::resources*>(res);
    with_index(index, [&](const auto& idx) {
      *is_calibration = bp::is_calibration_of(*res_ptr, calibration->calibration, idx);
    });
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneSerialize(cuvsResources_t res,
                                                      const char* filename,
                                                      cuvsIvfRabitqBitplaneIndex_t index)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(filename != nullptr, "filename must not be NULL");
    auto res_ptr = reinterpret_cast<raft::resources*>(res);
    with_index(index,
               [&](const auto& idx) { bp::serialize(*res_ptr, std::string(filename), idx); });
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneDeserialize(cuvsResources_t res,
                                                        const char* filename,
                                                        cuvsIvfRabitqBitplaneIndex_t index)
{
  return cuvs::core::translate_exceptions(
    [=] { deserialize_into(res, filename, std::nullopt, std::nullopt, nullptr, index); });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneDeserializeWithPlacement(
  cuvsResources_t res,
  const char* filename,
  const uint32_t* device_levels,
  const cuvsIvfRabitqBitplanePlacement* id_map,
  const cuvsIvfRabitqBitplaneLevelFile* levels,
  cuvsIvfRabitqBitplaneIndex_t index)
{
  return cuvs::core::translate_exceptions([=] {
    std::optional<uint32_t> n_device_levels;
    std::optional<bp::memory_placement> ids;
    if (device_levels != nullptr) { n_device_levels = *device_levels; }
    if (id_map != nullptr) {
      RAFT_EXPECTS(*id_map == CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_DEVICE ||
                     *id_map == CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_HOST,
                   "Unknown id_map placement %d",
                   static_cast<int>(*id_map));
      ids = static_cast<bp::memory_placement>(*id_map);
    }
    deserialize_into(res, filename, n_device_levels, ids, levels, index);
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneUpdateLevels(cuvsResources_t res,
                                                         cuvsIvfRabitqBitplaneIndex_t index,
                                                         const cuvsIvfRabitqBitplaneLevelFile* file)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(file != nullptr, "file must not be NULL");
    const auto lf = level_file_of(*file);
    auto res_ptr  = reinterpret_cast<raft::resources*>(res);
    with_index(index, [&](auto& idx) { idx.update_levels(*res_ptr, lf); });
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneWriteLevelFile(cuvsResources_t res,
                                                           cuvsIvfRabitqBitplaneIndex_t index,
                                                           const char* path)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(path != nullptr, "path must not be NULL");
    auto res_ptr = reinterpret_cast<raft::resources*>(res);
    with_index(index,
               [&](const auto& idx) { bp::write_level_file(*res_ptr, idx, std::string(path)); });
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneIndexGetPinnedBytes(cuvsIvfRabitqBitplaneIndex_t index,
                                                                uint64_t* pinned_bytes)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(pinned_bytes != nullptr, "pinned_bytes must not be NULL");
    with_index(index, [&](const auto& idx) { *pinned_bytes = idx.pinned_bytes(); });
  });
}

extern "C" cuvsError_t cuvsIvfRabitqBitplaneEstimateMemory(
  cuvsIvfRabitqBitplaneIndexParams_t params,
  int64_t n_rows,
  int64_t dim,
  size_t row_size,
  const uint32_t* host_levels,
  cuvsIvfRabitqBitplaneRangeSearchParams_t search_params,
  int64_t n_queries,
  cuvsIvfRabitqBitplaneMemory* memory)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(params != nullptr && memory != nullptr, "params and memory must not be NULL");
    RAFT_EXPECTS(row_size == 2 || row_size == 4,
                 "row_size must be 2 (float16 rows) or 4 (float32 rows), not %zu",
                 row_size);
    RAFT_EXPECTS(n_rows >= 0, "n_rows must not be negative");
    RAFT_EXPECTS(dim > 0 && dim <= int64_t{std::numeric_limits<uint32_t>::max()},
                 "dim must be in [1, 2^32)");
    const auto build_param = convert_index_params(*params);
    const auto d32         = static_cast<uint32_t>(dim);
    std::optional<uint32_t> host;
    if (host_levels != nullptr) { host = *host_levels; }
    const auto est = search_params == nullptr
                       ? bp::bitplane_memory(n_rows, d32, build_param, row_size, host)
                       : bp::bitplane_memory(n_rows,
                                             d32,
                                             build_param,
                                             convert_search_params(*search_params),
                                             n_queries,
                                             row_size,
                                             host);
    RAFT_EXPECTS(est.levels.size() <= CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS, "Too many code levels");
    *memory          = cuvsIvfRabitqBitplaneMemory{};
    memory->n_levels = static_cast<uint32_t>(est.levels.size());
    for (size_t k = 0; k < est.levels.size(); k++) {
      memory->level_bits[k]          = est.levels[k].bits;
      memory->level_code_bytes[k]    = est.levels[k].code_bytes;
      memory->level_factor_bytes[k]  = est.levels[k].factor_bytes;
      memory->level_padding_bytes[k] = est.levels[k].padding_bytes;
      memory->level_record_bytes[k]  = est.levels[k].record_bytes;
      memory->level_placement[k] =
        static_cast<cuvsIvfRabitqBitplaneLevelPlacement>(est.levels[k].placement);
    }
    memory->device_bytes = est.device_bytes;
    memory->host_bytes   = est.host_bytes;
    memory->file_bytes   = est.file_bytes;
    memory->row_bytes    = est.row_bytes;
    memory->has_search   = est.search.has_value();
    if (est.search.has_value()) {
      memory->search.batch         = est.search->batch;
      memory->search.group         = est.search->group;
      memory->search.band_bytes    = est.search->band_bytes;
      memory->search.plan_bytes    = est.search->plan_bytes;
      memory->search.query_bytes   = est.search->query_bytes;
      memory->search.regroup_bytes = est.search->regroup_bytes;
      memory->search.total_bytes   = est.search->total_bytes;
      memory->search.owning_bytes  = est.search->owning_bytes;
    }
  });
}
