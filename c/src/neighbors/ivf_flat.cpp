
/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdint>
#include <dlpack/dlpack.h>

#include <raft/core/error.hpp>
#include <raft/core/mdspan_types.hpp>
#include <raft/core/numpy_serializer.hpp>
#include <raft/core/resources.hpp>
#include <raft/core/serialize.hpp>
#include <raft/util/cudart_utils.hpp>

#include <cuvs/core/c_api.h>
#include <cuvs/neighbors/ivf_flat.h>
#include <cuvs/neighbors/ivf_flat.hpp>

#include "../core/exceptions.hpp"
#include "../core/interop.hpp"
#include "range_search.hpp"

#include <fstream>

namespace cuvs::neighbors::ivf_flat {
void convert_c_index_params(cuvsIvfFlatIndexParams params,
                            cuvs::neighbors::ivf_flat::index_params* out)
{
  out->metric                   = static_cast<cuvs::distance::DistanceType>((int)params.metric),
  out->metric_arg               = params.metric_arg;
  out->add_data_on_build        = params.add_data_on_build;
  out->n_lists                  = params.n_lists;
  out->kmeans_n_iters           = params.kmeans_n_iters;
  out->kmeans_trainset_fraction = params.kmeans_trainset_fraction;
  out->adaptive_centers         = params.adaptive_centers;
  out->conservative_memory_allocation = params.conservative_memory_allocation;
}
void convert_c_search_params(cuvsIvfFlatSearchParams params,
                             cuvs::neighbors::ivf_flat::search_params* out)
{
  out->n_probes = params.n_probes;
}
void convert_c_range_search_params(cuvsIvfFlatRangeSearchParams params,
                                   cuvs::neighbors::ivf_flat::range_search_params* out)
{
  out->capacity_hint = params.capacity_hint;
  out->max_k         = params.max_k;
  out->select        = cuvs::neighbors::range_c::range_select(params.select);
}
}  // namespace cuvs::neighbors::ivf_flat

namespace {

template <typename T, typename IdxT>
void* _build(cuvsResources_t res, cuvsIvfFlatIndexParams params, DLManagedTensor* dataset_tensor)
{
  auto res_ptr = reinterpret_cast<raft::resources*>(res);

  auto build_params = cuvs::neighbors::ivf_flat::index_params();
  cuvs::neighbors::ivf_flat::convert_c_index_params(params, &build_params);

  auto dataset = dataset_tensor->dl_tensor;
  auto dim     = dataset.shape[1];

  auto index = new cuvs::neighbors::ivf_flat::index<T, IdxT>(*res_ptr, build_params, dim);

  using mdspan_type = raft::device_matrix_view<T const, IdxT, raft::row_major>;
  auto mds          = cuvs::core::from_dlpack<mdspan_type>(dataset_tensor);

  cuvs::neighbors::ivf_flat::build(*res_ptr, build_params, mds, *index);

  return index;
}

template <typename T, typename IdxT>
void _search(cuvsResources_t res,
             cuvsIvfFlatSearchParams params,
             cuvsIvfFlatIndex index,
             DLManagedTensor* queries_tensor,
             DLManagedTensor* neighbors_tensor,
             DLManagedTensor* distances_tensor,
             cuvsFilter filter)
{
  auto res_ptr   = reinterpret_cast<raft::resources*>(res);
  auto index_ptr = reinterpret_cast<cuvs::neighbors::ivf_flat::index<T, IdxT>*>(index.addr);

  auto search_params = cuvs::neighbors::ivf_flat::search_params();
  convert_c_search_params(params, &search_params);

  using queries_mdspan_type   = raft::device_matrix_view<T const, IdxT, raft::row_major>;
  using neighbors_mdspan_type = raft::device_matrix_view<IdxT, IdxT, raft::row_major>;
  using distances_mdspan_type = raft::device_matrix_view<float, IdxT, raft::row_major>;
  auto queries_mds            = cuvs::core::from_dlpack<queries_mdspan_type>(queries_tensor);
  auto neighbors_mds          = cuvs::core::from_dlpack<neighbors_mdspan_type>(neighbors_tensor);
  auto distances_mds          = cuvs::core::from_dlpack<distances_mdspan_type>(distances_tensor);

  if (filter.type == NO_FILTER) {
    cuvs::neighbors::ivf_flat::search(
      *res_ptr, search_params, *index_ptr, queries_mds, neighbors_mds, distances_mds);
  } else if (filter.type == BITSET) {
    using filter_mdspan_type    = raft::device_vector_view<std::uint32_t, int64_t, raft::row_major>;
    auto removed_indices_tensor = reinterpret_cast<DLManagedTensor*>(filter.addr);
    auto removed_indices = cuvs::core::from_dlpack<filter_mdspan_type>(removed_indices_tensor);
    cuvs::core::bitset_view<std::uint32_t, int64_t> removed_indices_bitset(removed_indices,
                                                                           index_ptr->size());
    auto bitset_filter_obj = cuvs::neighbors::filtering::bitset_filter(removed_indices_bitset);
    cuvs::neighbors::ivf_flat::search(*res_ptr,
                                      search_params,
                                      *index_ptr,
                                      queries_mds,
                                      neighbors_mds,
                                      distances_mds,
                                      bitset_filter_obj);

  } else {
    RAFT_FAIL("Unsupported filter type: BITMAP");
  }
}

template <typename T, typename IdxT>
void _serialize(cuvsResources_t res, const char* filename, cuvsIvfFlatIndex index)
{
  auto res_ptr   = reinterpret_cast<raft::resources*>(res);
  auto index_ptr = reinterpret_cast<cuvs::neighbors::ivf_flat::index<T, IdxT>*>(index.addr);
  cuvs::neighbors::ivf_flat::serialize(*res_ptr, std::string(filename), *index_ptr);
}

template <typename T, typename IdxT>
void* _deserialize(cuvsResources_t res, const char* filename)
{
  auto res_ptr = reinterpret_cast<raft::resources*>(res);
  auto index   = new cuvs::neighbors::ivf_flat::index<T, IdxT>(*res_ptr);
  cuvs::neighbors::ivf_flat::deserialize(*res_ptr, std::string(filename), index);
  return index;
}

template <typename T, typename IdxT>
void _extend(cuvsResources_t res,
             DLManagedTensor* new_vectors,
             DLManagedTensor* new_indices,
             cuvsIvfFlatIndex index)
{
  auto res_ptr   = reinterpret_cast<raft::resources*>(res);
  auto index_ptr = reinterpret_cast<cuvs::neighbors::ivf_flat::index<T, IdxT>*>(index.addr);
  using vectors_mdspan_type = raft::device_matrix_view<T const, IdxT, raft::row_major>;
  using indices_mdspan_type = raft::device_vector_view<IdxT, IdxT>;

  auto vectors_mds = cuvs::core::from_dlpack<vectors_mdspan_type>(new_vectors);
  auto indices_mds = cuvs::core::from_dlpack<indices_mdspan_type>(new_indices);

  cuvs::neighbors::ivf_flat::extend(*res_ptr, vectors_mds, indices_mds, index_ptr);
}

template <typename T, typename IdxT>
void get_centers(cuvsIvfFlatIndex index, DLManagedTensor* centers)
{
  auto index_ptr = reinterpret_cast<cuvs::neighbors::ivf_flat::index<T, IdxT>*>(index.addr);
  cuvs::core::to_dlpack(index_ptr->centers(), centers);
}

/** Calls `fn.template operator()<T>()` with the data type T of the index. */
template <typename Fn>
void dispatch_index_type(const cuvsIvfFlatIndex& index, Fn&& fn)
{
  const auto& d = index.dtype;
  if (d.code == kDLFloat && d.bits == 32) {
    fn.template operator()<float>();
  } else if (d.code == kDLFloat && d.bits == 16) {
    fn.template operator()<half>();
  } else if (d.code == kDLInt && d.bits == 8) {
    fn.template operator()<int8_t>();
  } else if (d.code == kDLUInt && d.bits == 8) {
    fn.template operator()<uint8_t>();
  } else {
    RAFT_FAIL("Unsupported index dtype: %d and bits: %d", d.code, d.bits);
  }
}

/**
 * Calls `fn.template operator()<T, Q>()` with the data type T of the index and the query type Q
 * of a range search: Q == T, or float queries for a half index.
 */
template <typename Fn>
void dispatch_range_types(const cuvsIvfFlatIndex& index, const DLDataType& q, Fn&& fn)
{
  const auto& d    = index.dtype;
  const bool q_f32 = q.code == kDLFloat && q.bits == 32;
  if (d.code == kDLFloat && d.bits == 32 && q_f32) {
    fn.template operator()<float, float>();
  } else if (d.code == kDLFloat && d.bits == 16 && q.code == kDLFloat && q.bits == 16) {
    fn.template operator()<half, half>();
  } else if (d.code == kDLFloat && d.bits == 16 && q_f32) {
    fn.template operator()<half, float>();
  } else if (d.code == kDLInt && d.bits == 8 && q.code == kDLInt && q.bits == 8) {
    fn.template operator()<int8_t, int8_t>();
  } else if (d.code == kDLUInt && d.bits == 8 && q.code == kDLUInt && q.bits == 8) {
    fn.template operator()<uint8_t, uint8_t>();
  } else {
    RAFT_FAIL(
      "Unsupported range search types: index dtype (%d, %d bits) with queries (%d, %d bits)",
      d.code,
      d.bits,
      q.code,
      q.bits);
  }
}

template <typename Q>
auto range_queries(DLManagedTensor* queries)
{
  RAFT_EXPECTS(queries != nullptr, "queries must not be NULL");
  RAFT_EXPECTS(cuvs::core::is_dlpack_device_compatible(queries->dl_tensor),
               "queries should have device compatible memory");
  return cuvs::core::from_dlpack<raft::device_matrix_view<const Q, int64_t, raft::row_major>>(
    queries);
}
}  // namespace

extern "C" cuvsError_t cuvsIvfFlatIndexCreate(cuvsIvfFlatIndex_t* index)
{
  return cuvs::core::translate_exceptions([=] { *index = new cuvsIvfFlatIndex{}; });
}

extern "C" cuvsError_t cuvsIvfFlatIndexDestroy(cuvsIvfFlatIndex_t index_c_ptr)
{
  return cuvs::core::translate_exceptions([=] {
    auto index = *index_c_ptr;

    if (index.dtype.code == kDLFloat && index.dtype.bits == 32) {
      auto index_ptr =
        reinterpret_cast<cuvs::neighbors::ivf_flat::index<float, int64_t>*>(index.addr);
      delete index_ptr;
    } else if (index.dtype.code == kDLFloat && index.dtype.bits == 16) {
      auto index_ptr =
        reinterpret_cast<cuvs::neighbors::ivf_flat::index<half, int64_t>*>(index.addr);
      delete index_ptr;
    } else if (index.dtype.code == kDLInt) {
      auto index_ptr =
        reinterpret_cast<cuvs::neighbors::ivf_flat::index<int8_t, int64_t>*>(index.addr);
      delete index_ptr;
    } else if (index.dtype.code == kDLUInt) {
      auto index_ptr =
        reinterpret_cast<cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>*>(index.addr);
      delete index_ptr;
    }
    delete index_c_ptr;
  });
}

extern "C" cuvsError_t cuvsIvfFlatBuild(cuvsResources_t res,
                                        cuvsIvfFlatIndexParams_t params,
                                        DLManagedTensor* dataset_tensor,
                                        cuvsIvfFlatIndex_t index)
{
  return cuvs::core::translate_exceptions([=] {
    auto dataset = dataset_tensor->dl_tensor;

    index->dtype = dataset.dtype;
    if (dataset.dtype.code == kDLFloat && dataset.dtype.bits == 32) {
      index->addr =
        reinterpret_cast<uintptr_t>(_build<float, int64_t>(res, *params, dataset_tensor));
    } else if (dataset.dtype.code == kDLFloat && dataset.dtype.bits == 16) {
      index->addr =
        reinterpret_cast<uintptr_t>(_build<half, int64_t>(res, *params, dataset_tensor));
    } else if (dataset.dtype.code == kDLInt && dataset.dtype.bits == 8) {
      index->addr =
        reinterpret_cast<uintptr_t>(_build<int8_t, int64_t>(res, *params, dataset_tensor));
    } else if (dataset.dtype.code == kDLUInt && dataset.dtype.bits == 8) {
      index->addr =
        reinterpret_cast<uintptr_t>(_build<uint8_t, int64_t>(res, *params, dataset_tensor));
    } else {
      RAFT_FAIL("Unsupported dataset DLtensor dtype: %d and bits: %d",
                dataset.dtype.code,
                dataset.dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsIvfFlatSearch(cuvsResources_t res,
                                         cuvsIvfFlatSearchParams_t params,
                                         cuvsIvfFlatIndex_t index_c_ptr,
                                         DLManagedTensor* queries_tensor,
                                         DLManagedTensor* neighbors_tensor,
                                         DLManagedTensor* distances_tensor,
                                         cuvsFilter filter)

{
  return cuvs::core::translate_exceptions([=] {
    auto queries   = queries_tensor->dl_tensor;
    auto neighbors = neighbors_tensor->dl_tensor;
    auto distances = distances_tensor->dl_tensor;

    RAFT_EXPECTS(cuvs::core::is_dlpack_device_compatible(queries),
                 "queries should have device compatible memory");
    RAFT_EXPECTS(cuvs::core::is_dlpack_device_compatible(neighbors),
                 "neighbors should have device compatible memory");
    RAFT_EXPECTS(cuvs::core::is_dlpack_device_compatible(distances),
                 "distances should have device compatible memory");

    RAFT_EXPECTS(neighbors.dtype.code == kDLInt && neighbors.dtype.bits == 64,
                 "neighbors should be of type int64_t");
    RAFT_EXPECTS(distances.dtype.code == kDLFloat && distances.dtype.bits == 32,
                 "distances should be of type float32");

    auto index = *index_c_ptr;
    RAFT_EXPECTS(queries.dtype.code == index.dtype.code, "type mismatch between index and queries");

    if (queries.dtype.code == kDLFloat && queries.dtype.bits == 32) {
      _search<float, int64_t>(
        res, *params, index, queries_tensor, neighbors_tensor, distances_tensor, filter);
    } else if (queries.dtype.code == kDLFloat && queries.dtype.bits == 16) {
      _search<half, int64_t>(
        res, *params, index, queries_tensor, neighbors_tensor, distances_tensor, filter);
    } else if (queries.dtype.code == kDLInt && queries.dtype.bits == 8) {
      _search<int8_t, int64_t>(
        res, *params, index, queries_tensor, neighbors_tensor, distances_tensor, filter);
    } else if (queries.dtype.code == kDLUInt && queries.dtype.bits == 8) {
      _search<uint8_t, int64_t>(
        res, *params, index, queries_tensor, neighbors_tensor, distances_tensor, filter);
    } else {
      RAFT_FAIL("Unsupported queries DLtensor dtype: %d and bits: %d",
                queries.dtype.code,
                queries.dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsIvfFlatIndexParamsCreate(cuvsIvfFlatIndexParams_t* params)
{
  return cuvs::core::translate_exceptions([=] {
    *params = new cuvsIvfFlatIndexParams{.metric                         = L2Expanded,
                                         .metric_arg                     = 2.0f,
                                         .add_data_on_build              = true,
                                         .n_lists                        = 1024,
                                         .kmeans_n_iters                 = 20,
                                         .kmeans_trainset_fraction       = 0.5,
                                         .adaptive_centers               = false,
                                         .conservative_memory_allocation = false};
  });
}

extern "C" cuvsError_t cuvsIvfFlatIndexParamsDestroy(cuvsIvfFlatIndexParams_t params)
{
  return cuvs::core::translate_exceptions([=] { delete params; });
}

extern "C" cuvsError_t cuvsIvfFlatSearchParamsCreate(cuvsIvfFlatSearchParams_t* params)
{
  return cuvs::core::translate_exceptions(
    [=] { *params = new cuvsIvfFlatSearchParams{.n_probes = 20}; });
}

extern "C" cuvsError_t cuvsIvfFlatSearchParamsDestroy(cuvsIvfFlatSearchParams_t params)
{
  return cuvs::core::translate_exceptions([=] { delete params; });
}

extern "C" cuvsError_t cuvsIvfFlatDeserialize(cuvsResources_t res,
                                              const char* filename,
                                              cuvsIvfFlatIndex_t index)
{
  return cuvs::core::translate_exceptions([=] {
    // read the numpy dtype from the beginning of the file
    std::ifstream is(filename, std::ios::in | std::ios::binary);
    if (!is) { RAFT_FAIL("Cannot open file %s", filename); }
    char dtype_string[4]{};
    if (!is.read(dtype_string, sizeof(dtype_string))) {
      RAFT_FAIL("Invalid or truncated index header in file %s", filename);
    }
    auto dtype =
      raft::numpy_serializer::parse_descr(std::string(dtype_string, sizeof(dtype_string)));
    is.close();

    index->dtype.bits = dtype.itemsize * 8;
    if (dtype.kind == 'f' && dtype.itemsize == 4) {
      index->addr = reinterpret_cast<uintptr_t>(
          _deserialize<float, int64_t>(res, filename));
      index->dtype.code = kDLFloat;
    } else if ((dtype.kind == 'f' || dtype.kind == 'e') &&
               dtype.itemsize == 2) {
      index->addr = reinterpret_cast<uintptr_t>(
          _deserialize<half, int64_t>(res, filename));
      index->dtype.code = kDLFloat;
      index->dtype.bits = 16;
    } else if (dtype.kind == 'i' && dtype.itemsize == 1) {
      index->addr       = reinterpret_cast<uintptr_t>(_deserialize<int8_t, int64_t>(res, filename));
      index->dtype.code = kDLInt;
    } else if (dtype.kind == 'u' && dtype.itemsize == 1) {
      index->addr = reinterpret_cast<uintptr_t>(_deserialize<uint8_t, int64_t>(res, filename));
      index->dtype.code = kDLUInt;
    } else {
      RAFT_FAIL(
        "Unsupported dtype in file %s itemsize %i kind %i", filename, dtype.itemsize, dtype.kind);
    }
  });
}

extern "C" cuvsError_t cuvsIvfFlatSerialize(cuvsResources_t res,
                                            const char* filename,
                                            cuvsIvfFlatIndex_t index)
{
  return cuvs::core::translate_exceptions([=] {
    if (index->dtype.code == kDLFloat && index->dtype.bits == 32) {
      _serialize<float, int64_t>(res, filename, *index);
    } else if (index->dtype.code == kDLFloat && index->dtype.bits == 16) {
      _serialize<half, int64_t>(res, filename, *index);
    } else if (index->dtype.code == kDLInt && index->dtype.bits == 8) {
      _serialize<int8_t, int64_t>(res, filename, *index);
    } else if (index->dtype.code == kDLUInt && index->dtype.bits == 8) {
      _serialize<uint8_t, int64_t>(res, filename, *index);
    } else {
      RAFT_FAIL("Unsupported index dtype: %d and bits: %d", index->dtype.code, index->dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsIvfFlatExtend(cuvsResources_t res,
                                         DLManagedTensor* new_vectors,
                                         DLManagedTensor* new_indices,
                                         cuvsIvfFlatIndex_t index)
{
  return cuvs::core::translate_exceptions([=] {
    if (index->dtype.code == kDLFloat && index->dtype.bits == 32) {
      _extend<float, int64_t>(res, new_vectors, new_indices, *index);
    } else if (index->dtype.code == kDLFloat && index->dtype.bits == 16) {
      _extend<half, int64_t>(res, new_vectors, new_indices, *index);
    } else if (index->dtype.code == kDLInt && index->dtype.bits == 8) {
      _extend<int8_t, int64_t>(res, new_vectors, new_indices, *index);
    } else if (index->dtype.code == kDLUInt && index->dtype.bits == 8) {
      _extend<uint8_t, int64_t>(res, new_vectors, new_indices, *index);
    } else {
      RAFT_FAIL("Unsupported index dtype: %d and bits: %d", index->dtype.code, index->dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsIvfFlatIndexGetNLists(cuvsIvfFlatIndex_t index, int64_t* n_lists)
{
  return cuvs::core::translate_exceptions([=] {
    if (index->dtype.code == kDLFloat && index->dtype.bits == 32) {
      auto index_ptr =
        reinterpret_cast<cuvs::neighbors::ivf_flat::index<float, int64_t>*>(index->addr);
      *n_lists = index_ptr->n_lists();
    } else if (index->dtype.code == kDLFloat && index->dtype.bits == 16) {
      auto index_ptr =
        reinterpret_cast<cuvs::neighbors::ivf_flat::index<half, int64_t>*>(index->addr);
      *n_lists = index_ptr->n_lists();
    } else if (index->dtype.code == kDLInt && index->dtype.bits == 8) {
      auto index_ptr =
        reinterpret_cast<cuvs::neighbors::ivf_flat::index<int8_t, int64_t>*>(index->addr);
      *n_lists = index_ptr->n_lists();
    } else if (index->dtype.code == kDLUInt && index->dtype.bits == 8) {
      auto index_ptr =
        reinterpret_cast<cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>*>(index->addr);
      *n_lists = index_ptr->n_lists();
    } else {
      RAFT_FAIL("Unsupported index dtype: %d and bits: %d", index->dtype.code, index->dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsIvfFlatIndexGetDim(cuvsIvfFlatIndex_t index, int64_t* dim)
{
  return cuvs::core::translate_exceptions([=] {
    if (index->dtype.code == kDLFloat && index->dtype.bits == 32) {
      auto index_ptr =
        reinterpret_cast<cuvs::neighbors::ivf_flat::index<float, int64_t>*>(index->addr);
      *dim = index_ptr->dim();
    } else if (index->dtype.code == kDLFloat && index->dtype.bits == 16) {
      auto index_ptr =
        reinterpret_cast<cuvs::neighbors::ivf_flat::index<half, int64_t>*>(index->addr);
      *dim = index_ptr->dim();
    } else if (index->dtype.code == kDLInt && index->dtype.bits == 8) {
      auto index_ptr =
        reinterpret_cast<cuvs::neighbors::ivf_flat::index<int8_t, int64_t>*>(index->addr);
      *dim = index_ptr->dim();
    } else if (index->dtype.code == kDLUInt && index->dtype.bits == 8) {
      auto index_ptr =
        reinterpret_cast<cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>*>(index->addr);
      *dim = index_ptr->dim();
    } else {
      RAFT_FAIL("Unsupported index dtype: %d and bits: %d", index->dtype.code, index->dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsIvfFlatIndexGetCenters(cuvsIvfFlatIndex_t index,
                                                  DLManagedTensor* centers)
{
  return cuvs::core::translate_exceptions([=] {
    if (index->dtype.code == kDLFloat && index->dtype.bits == 32) {
      get_centers<float, int64_t>(*index, centers);
    } else if (index->dtype.code == kDLFloat && index->dtype.bits == 16) {
      get_centers<half, int64_t>(*index, centers);
    } else if (index->dtype.code == kDLInt && index->dtype.bits == 8) {
      get_centers<int8_t, int64_t>(*index, centers);
    } else if (index->dtype.code == kDLUInt && index->dtype.bits == 8) {
      get_centers<uint8_t, int64_t>(*index, centers);
    } else {
      RAFT_FAIL("Unsupported index dtype: %d and bits: %d", index->dtype.code, index->dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsIvfFlatRangeSearchParamsCreate(cuvsIvfFlatRangeSearchParams_t* params)
{
  return cuvs::core::translate_exceptions([=] {
    const cuvs::neighbors::ivf_flat::range_search_params defaults;
    *params =
      new cuvsIvfFlatRangeSearchParams{.capacity_hint = defaults.capacity_hint,
                                       .max_k         = defaults.max_k,
                                       .select = static_cast<cuvsRangeSelect>(defaults.select)};
  });
}

extern "C" cuvsError_t cuvsIvfFlatRangeSearchParamsDestroy(cuvsIvfFlatRangeSearchParams_t params)
{
  return cuvs::core::translate_exceptions([=] { delete params; });
}

extern "C" cuvsError_t cuvsIvfFlatRangeSearch(cuvsResources_t res,
                                              cuvsIvfFlatRangeSearchParams_t params,
                                              cuvsIvfFlatIndex_t index_c_ptr,
                                              DLManagedTensor* queries_tensor,
                                              DLManagedTensor* radii_tensor,
                                              DLManagedTensor* probe_margins_tensor,
                                              DLManagedTensor* probe_list_spreads_tensor,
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
    RAFT_EXPECTS(params != nullptr && index_c_ptr != nullptr && queries_tensor != nullptr,
                 "params, index and queries must not be NULL");
    auto res_ptr = reinterpret_cast<raft::resources*>(res);
    cuvs::neighbors::ivf_flat::range_search_params search_params;
    cuvs::neighbors::ivf_flat::convert_c_range_search_params(*params, &search_params);
    if (auto spreads = rc::optional_vector<const float>(probe_list_spreads_tensor)) {
      search_params.probe_list_spreads = *spreads;
    }
    dispatch_range_types(
      *index_c_ptr, queries_tensor->dl_tensor.dtype, [&]<typename T, typename Q>() {
        const auto& idx =
          *reinterpret_cast<cuvs::neighbors::ivf_flat::index<T, int64_t>*>(index_c_ptr->addr);
        auto queries     = range_queries<Q>(queries_tensor);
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
            cuvs::neighbors::ivf_flat::range_search(*res_ptr,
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
            cuvs::neighbors::ivf_flat::range_search(*res_ptr,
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

extern "C" cuvsError_t cuvsIvfFlatRangeSearchAlloc(cuvsResources_t res,
                                                   cuvsIvfFlatRangeSearchParams_t params,
                                                   cuvsIvfFlatIndex_t index_c_ptr,
                                                   DLManagedTensor* queries_tensor,
                                                   DLManagedTensor* radii_tensor,
                                                   DLManagedTensor* probe_margins_tensor,
                                                   DLManagedTensor* probe_list_spreads_tensor,
                                                   cuvsRangeResult_t result,
                                                   DLManagedTensor* status_tensor,
                                                   DLManagedTensor* total_neighbors_tensor,
                                                   cuvsFilter filter)
{
  return cuvs::core::translate_exceptions([=] {
    namespace rc = cuvs::neighbors::range_c;
    RAFT_EXPECTS(params != nullptr && index_c_ptr != nullptr && queries_tensor != nullptr &&
                   result != nullptr,
                 "params, index, queries and result must not be NULL");
    auto res_ptr = reinterpret_cast<raft::resources*>(res);
    cuvs::neighbors::ivf_flat::range_search_params search_params;
    cuvs::neighbors::ivf_flat::convert_c_range_search_params(*params, &search_params);
    if (auto spreads = rc::optional_vector<const float>(probe_list_spreads_tensor)) {
      search_params.probe_list_spreads = *spreads;
    }
    result->csr.reset();
    dispatch_range_types(
      *index_c_ptr, queries_tensor->dl_tensor.dtype, [&]<typename T, typename Q>() {
        const auto& idx =
          *reinterpret_cast<cuvs::neighbors::ivf_flat::index<T, int64_t>*>(index_c_ptr->addr);
        auto queries = range_queries<Q>(queries_tensor);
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
              cuvs::neighbors::ivf_flat::range_search(
                *res_ptr, search_params, idx, queries, *radii.device, margins, csr, sample_filter);
            } else {
              cuvs::neighbors::ivf_flat::range_search(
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

extern "C" cuvsError_t cuvsIvfFlatCalibrateRange(cuvsResources_t res,
                                                 cuvsRangeCalibrationParams_t params,
                                                 cuvsIvfFlatIndex_t index_c_ptr,
                                                 DLManagedTensor* queries_tensor,
                                                 DLManagedTensor* gt_offsets_tensor,
                                                 DLManagedTensor* gt_indices_tensor,
                                                 DLManagedTensor* gt_distances_tensor,
                                                 cuvsRangeCalibration_t calibration)
{
  return cuvs::core::translate_exceptions([=] {
    namespace rc = cuvs::neighbors::range_c;
    RAFT_EXPECTS(params != nullptr && index_c_ptr != nullptr && queries_tensor != nullptr &&
                   calibration != nullptr,
                 "params, index, queries and calibration must not be NULL");
    const bool no_gt = gt_offsets_tensor == nullptr && gt_indices_tensor == nullptr &&
                       gt_distances_tensor == nullptr;
    RAFT_EXPECTS(
      no_gt || (gt_offsets_tensor != nullptr && gt_indices_tensor != nullptr &&
                gt_distances_tensor != nullptr),
      "gt_offsets, gt_indices and gt_distances must be all given or all NULL");
    auto res_ptr     = reinterpret_cast<raft::resources*>(res);
    const auto cal_p = rc::calibration_params(*params);
    dispatch_range_types(
      *index_c_ptr, queries_tensor->dl_tensor.dtype, [&]<typename T, typename Q>() {
        const auto& idx =
          *reinterpret_cast<cuvs::neighbors::ivf_flat::index<T, int64_t>*>(index_c_ptr->addr);
        auto queries = range_queries<Q>(queries_tensor);
        if (no_gt) {
          calibration->calibration =
            cuvs::neighbors::ivf_flat::calibrate_range(*res_ptr, cal_p, idx, queries);
        } else {
          calibration->calibration = cuvs::neighbors::ivf_flat::calibrate_range(
            *res_ptr,
            cal_p,
            idx,
            queries,
            rc::device_vector<const int64_t>(gt_offsets_tensor, "gt_offsets"),
            rc::device_vector<const int64_t>(gt_indices_tensor, "gt_indices"),
            rc::device_vector<const float>(gt_distances_tensor, "gt_distances"));
        }
      });
  });
}

extern "C" cuvsError_t cuvsIvfFlatIsCalibrationOf(cuvsResources_t res,
                                                  cuvsRangeCalibration_t calibration,
                                                  cuvsIvfFlatIndex_t index_c_ptr,
                                                  bool* is_calibration)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(calibration != nullptr && index_c_ptr != nullptr && is_calibration != nullptr,
                 "calibration, index and is_calibration must not be NULL");
    auto res_ptr = reinterpret_cast<raft::resources*>(res);
    dispatch_index_type(*index_c_ptr, [&]<typename T>() {
      const auto& idx =
        *reinterpret_cast<cuvs::neighbors::ivf_flat::index<T, int64_t>*>(index_c_ptr->addr);
      *is_calibration =
        cuvs::neighbors::ivf_flat::is_calibration_of(*res_ptr, calibration->calibration, idx);
    });
  });
}
