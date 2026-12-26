/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <dlpack/dlpack.h>
#include <memory>
#include <optional>
#include <type_traits>
#include <variant>
#include <vector>

#include <raft/core/copy.hpp>
#include <raft/core/error.hpp>
#include <raft/core/mdspan_types.hpp>
#include <raft/core/numpy_serializer.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/numpy_serializer.hpp>
#include <raft/core/resources.hpp>
#include <raft/core/serialize.hpp>
#include <raft/util/cudart_utils.hpp>

#include "../core/exceptions.hpp"
#include "../core/interop.hpp"
#include <cuvs/core/c_api.h>
#include <cuvs/core/dataset.h>
#include <cuvs/distance/distance.h>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/cagra.h>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/common.h>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/preprocessing/quantize/bbq.h>
#include <cuvs/preprocessing/quantize/pq.hpp>
#include "../core/exceptions.hpp"
#include "../core/interop.hpp"

#include "c_api_box.hpp"
#include "cagra.hpp"
#include "c_api_box.hpp"
#include <fstream>

namespace {

/**
 * Heap-allocated bundle for the C API: owns only `cagra::index`.
 * Lives behind `cuvsCagraIndex::addr` via `sg_cagra_c_api_index_box`.
 */
template <typename T, cuvs::neighbors::ann_dataset_view DatasetViewT>
struct cuvs_cagra_c_api_index_lifetime_holder {
  cuvs::neighbors::cagra::index<T, uint32_t, DatasetViewT> idx;
};

/** Owns how to delete co-located index storage; `cuvsCagraIndex::addr` points here. */
struct sg_cagra_c_api_index_box {
  void* index_ptr;
  using dataset_layout = cuvs::neighbors::cagra::c_api_dataset_layout;
  dataset_layout layout;
  cuvs::neighbors::c_api::detail::owner_record owner_rec;
};

template <cuvs::neighbors::ann_dataset_view DatasetViewT>
constexpr auto sg_cagra_index_layout_from_view()
{
  if constexpr (cuvs::neighbors::is_device_standard_dataset_view_v<DatasetViewT>) {
    return sg_cagra_c_api_index_box::dataset_layout::device_standard;
  } else if constexpr (cuvs::neighbors::is_device_padded_dataset_view_v<DatasetViewT>) {
    return sg_cagra_c_api_index_box::dataset_layout::device_padded;
  } else if constexpr (cuvs::neighbors::is_device_vpq_dataset_view_v<DatasetViewT>) {
    return sg_cagra_c_api_index_box::dataset_layout::device_vpq;
  } else if constexpr (cuvs::neighbors::is_device_bbq_dataset_view_v<DatasetViewT>) {
    return sg_cagra_c_api_index_box::dataset_layout::device_bbq;
  } else if constexpr (cuvs::neighbors::is_host_standard_dataset_view_v<DatasetViewT>) {
    return sg_cagra_c_api_index_box::dataset_layout::host_standard;
  } else {
    return sg_cagra_c_api_index_box::dataset_layout::host_padded;
  }
}

template <typename T,
          typename IdxT    = uint32_t,
          bool AllowHost   = false,
          bool AllowBbq    = true,
          typename Fn>
static void with_index_by_layout(sg_cagra_c_api_index_box* box,
                                 const char* null_handle_err,
                                 const char* host_not_allowed_err,
                                 Fn&& fn)
{
  RAFT_EXPECTS(box != nullptr, "%s", null_handle_err);
  switch (box->layout) {
    case sg_cagra_c_api_index_box::dataset_layout::device_padded: {
      auto* idx =
        reinterpret_cast<cuvs::neighbors::cagra::device_padded_index<T, IdxT>*>(box->index_ptr);
      fn(*idx);
      break;
    }
    case sg_cagra_c_api_index_box::dataset_layout::host_padded: {
      if constexpr (AllowHost) {
        auto* idx =
          reinterpret_cast<cuvs::neighbors::cagra::host_padded_index<T, IdxT>*>(box->index_ptr);
        fn(*idx);
      } else {
        RAFT_FAIL("%s", host_not_allowed_err);
      }
      break;
    }
    case sg_cagra_c_api_index_box::dataset_layout::device_standard: {
      auto* idx =
        reinterpret_cast<cuvs::neighbors::cagra::device_standard_index<T, IdxT>*>(box->index_ptr);
      fn(*idx);
      break;
    }
    case sg_cagra_c_api_index_box::dataset_layout::device_vpq: {
      using index_t = cuvs::neighbors::cagra::
        index<T, IdxT, cuvs::neighbors::device_vpq_dataset_view<half, int64_t>>;
      auto* idx = reinterpret_cast<index_t*>(box->index_ptr);
      fn(*idx);
      break;
    }
    case sg_cagra_c_api_index_box::dataset_layout::device_bbq: {
      if constexpr (AllowBbq) {
        using index_t = cuvs::neighbors::cagra::device_bbq_index<T, IdxT>;
        auto* idx     = reinterpret_cast<index_t*>(box->index_ptr);
        fn(*idx);
      } else {
        RAFT_FAIL("This operation does not support a BBQ-backed index");
      }
      break;
    }
    case sg_cagra_c_api_index_box::dataset_layout::host_standard: {
      if constexpr (AllowHost) {
        auto* idx =
          reinterpret_cast<cuvs::neighbors::cagra::host_standard_index<T, IdxT>*>(box->index_ptr);
        fn(*idx);
      } else {
        RAFT_FAIL("%s", host_not_allowed_err);
      }
      break;
    }
  }
}

template <typename T>
static void destroy_typed_addr(void* ptr);

template <typename OwnerT, typename ViewT, typename Fn>
static void with_dataset_view(cuvsDataset_t dataset, Fn&& fn);

/** Build a `cuvsFilter` into the matching `cuvs::neighbors::filtering` object and invoke `fn` with
 *  it. `merged_row_count` is only used to size the bitset view for `BITSET`. */
template <typename Fn>
static void with_row_filter(cuvsFilter filter, int64_t merged_row_count, Fn&& fn)
{
  if (filter.type == NO_FILTER) {
    fn(cuvs::neighbors::filtering::none_sample_filter{});
  } else if (filter.type == BITSET) {
    using filter_mdspan_type = raft::device_vector_view<std::uint32_t, int64_t, raft::row_major>;
    auto removed_indices_tensor = reinterpret_cast<DLManagedTensor*>(filter.addr);
    auto removed_indices = cuvs::core::from_dlpack<filter_mdspan_type>(removed_indices_tensor);
    cuvs::core::bitset_view<std::uint32_t, int64_t> removed_indices_bitset(
      removed_indices, merged_row_count);
    fn(cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t>(removed_indices_bitset));
  } else {
    RAFT_FAIL("Unsupported filter type: BITMAP");
  }
}

template <typename T, cuvs::neighbors::ann_dataset_view DatasetViewT>
static void merge_indices_for_layout(
  raft::resources* res_ptr,
  cuvs::neighbors::cagra::index_params const& params_cpp,
  std::vector<cuvs::neighbors::cagra::index<T, uint32_t, DatasetViewT>*>& index_ptrs,
  cuvs::neighbors::cagra::merge_params const& merge_params,
  cuvsDataset_t merged_dataset,
  cuvsCagraIndex_t output_index)
{
  RAFT_EXPECTS(merged_dataset != nullptr, "cuvsCagraMerge: null merged dataset handle");
  RAFT_EXPECTS(merged_dataset->addr != 0,
               "cuvsCagraMerge: merged_dataset must already contain the caller-concatenated "
               "dataset");

  constexpr auto expected_layout =
    cuvs::neighbors::is_padded_dataset_view_v<DatasetViewT> ? CUVS_DATASET_LAYOUT_PADDED
                                                            : CUVS_DATASET_LAYOUT_STANDARD;
  RAFT_EXPECTS(merged_dataset->mem_type == CUVS_DATASET_MEM_TYPE_DEVICE &&
                 merged_dataset->layout == expected_layout,
               "cuvsCagraMerge: merged_dataset must be a device dataset matching the input "
               "indices' layout");

  using owner_t = cuvs::neighbors::owning_dataset_for_view_t<DatasetViewT>;
  with_dataset_view<owner_t, DatasetViewT>(merged_dataset, [&](auto const& view) {
    auto merged_idx =
      cuvs::neighbors::cagra::merge(*res_ptr, params_cpp, index_ptrs, view, merge_params);
    auto* holder =
      new cuvs_cagra_c_api_index_lifetime_holder<T, DatasetViewT>{std::move(merged_idx)};
    bind_index_lifetime_holder_to_C_index<T, DatasetViewT>(
      output_index, output_index->dtype, holder);
  });
}

template <typename T, cuvs::neighbors::ann_dataset_view DatasetViewT>
static auto convert_opaque_indices_to_concrete_types(cuvsCagraIndex_t* indices, size_t num_indices)
  -> std::vector<cuvs::neighbors::cagra::index<T, uint32_t, DatasetViewT>*>
{
  std::vector<cuvs::neighbors::cagra::index<T, uint32_t, DatasetViewT>*> index_ptrs;
  index_ptrs.reserve(num_indices);
  for (size_t i = 0; i < num_indices; ++i) {
    auto* box = reinterpret_cast<sg_cagra_c_api_index_box*>(indices[i]->addr);
    RAFT_EXPECTS(box != nullptr, "cuvsCagraMerge: null index handle");
    index_ptrs.push_back(
      reinterpret_cast<cuvs::neighbors::cagra::index<T, uint32_t, DatasetViewT>*>(box->index_ptr));
  }
  return index_ptrs;
}

template <typename T, bool AllowHost = false, typename Fn>
static void with_dataset_view_for_layout(raft::resources* res_ptr,
                                         DLManagedTensor* dataset_tensor,
                                         sg_cagra_c_api_index_box::dataset_layout layout,
                                         const char* err_prefix,
                                         const char* host_not_allowed_err,
                                         Fn&& fn)
{
  auto dataset = dataset_tensor->dl_tensor;
  if (layout == sg_cagra_c_api_index_box::dataset_layout::device_padded) {
    if (cuvs::core::is_dlpack_device_compatible(dataset)) {
      using mdspan_type = raft::device_matrix_view<T const, int64_t, raft::row_major>;
      auto mds = cuvs::core::from_dlpack<mdspan_type>(dataset_tensor);
      auto ds_view = cuvs::neighbors::make_device_padded_dataset_view(*res_ptr, mds);
      fn(ds_view);
      return;
    } else if (cuvs::core::is_dlpack_host_compatible(dataset)) {
      if constexpr (!AllowHost) { RAFT_FAIL("%s", host_not_allowed_err); }
      using mdspan_type = raft::host_matrix_view<T const, int64_t, raft::row_major>;
      auto mds = cuvs::core::from_dlpack<mdspan_type>(dataset_tensor);
      auto ds_view = cuvs::neighbors::make_host_padded_dataset_view(mds);
      fn(ds_view);
      return;
    }
  } else if (layout == sg_cagra_c_api_index_box::dataset_layout::device_standard) {
    if (cuvs::core::is_dlpack_device_compatible(dataset)) {
      using mdspan_type = raft::device_matrix_view<T const, int64_t, raft::row_major>;
      auto mds = cuvs::core::from_dlpack<mdspan_type>(dataset_tensor);
      auto ds_view = cuvs::neighbors::make_device_standard_dataset_view(mds);
      fn(ds_view);
      return;
    } else if (cuvs::core::is_dlpack_host_compatible(dataset)) {
      if constexpr (!AllowHost) { RAFT_FAIL("%s", host_not_allowed_err); }
      using mdspan_type = raft::host_matrix_view<T const, int64_t, raft::row_major>;
      auto mds = cuvs::core::from_dlpack<mdspan_type>(dataset_tensor);
      auto ds_view = cuvs::neighbors::make_host_standard_dataset_view(mds);
      fn(ds_view);
      return;
    }
  } else {
    RAFT_FAIL("%s: unsupported index layout for dataset view dispatch", err_prefix);
  }
  RAFT_FAIL("%s: dataset must have host- or device-compatible memory", err_prefix);
}

template <typename T, cuvs::neighbors::ann_dataset_view DatasetViewT>
static void compute_ivfpq_shape_from_indices(cuvsCagraIndex_t* indices,
                                             size_t num_indices,
                                             int64_t* total_size,
                                             int64_t* dim)
{
  auto* first_box = reinterpret_cast<sg_cagra_c_api_index_box*>(indices[0]->addr);
  // Caller validates non-null boxes and uniform layout for all indices.
  auto* first_idx_ptr =
    reinterpret_cast<cuvs::neighbors::cagra::index<T, uint32_t, DatasetViewT>*>(first_box->index_ptr);
  *dim = first_idx_ptr->dim();
  *total_size = 0;
  for (size_t i = 0; i < num_indices; ++i) {
    auto* box = reinterpret_cast<sg_cagra_c_api_index_box*>(indices[i]->addr);
    auto* idx_ptr =
      reinterpret_cast<cuvs::neighbors::cagra::index<T, uint32_t, DatasetViewT>*>(box->index_ptr);
    *total_size += static_cast<int64_t>(idx_ptr->size());
  }
}

template <typename T, cuvs::neighbors::ann_dataset_view DatasetViewT>
static auto make_sg_cagra_c_api_index_box(
  cuvs_cagra_c_api_index_lifetime_holder<T, DatasetViewT>* holder)
  -> std::unique_ptr<sg_cagra_c_api_index_box>
{
  return std::make_unique<sg_cagra_c_api_index_box>(
    sg_cagra_c_api_index_box{&holder->idx,
                             sg_cagra_index_layout_from_view<DatasetViewT>(),
                             cuvs::neighbors::c_api::detail::make_owner_record(holder)});
}

template <typename T, cuvs::neighbors::ann_dataset_view DatasetViewT>
static void bind_index_lifetime_holder_to_C_index(
  cuvsCagraIndex_t out,
  DLDataType dtype,
  cuvs_cagra_c_api_index_lifetime_holder<T, DatasetViewT>* holder)
{
  auto box   = make_sg_cagra_c_api_index_box<T, DatasetViewT>(holder);
  out->addr  = reinterpret_cast<uintptr_t>(box.release());
  out->dtype = dtype;
}

template <typename T, cuvs::neighbors::ann_dataset_view DatasetViewT>
static void wrap_CPP_index_in_lifetime_holder_and_bind_to_C_index(
  cuvsCagraIndex_t out,
  DLDataType dtype,
  cuvs::neighbors::cagra::index<T, uint32_t, DatasetViewT>* raw)
{
  auto* holder = new cuvs_cagra_c_api_index_lifetime_holder<T, DatasetViewT>{std::move(*raw)};
  delete raw;
  bind_index_lifetime_holder_to_C_index<T, DatasetViewT>(out, dtype, holder);
}

static void destroy_sg_cagra_c_api_box(uintptr_t addr)
{
  if (addr == 0) { return; }
  auto* box = reinterpret_cast<sg_cagra_c_api_index_box*>(addr);
  cuvs::neighbors::c_api::detail::destroy_owner_record(box->owner_rec);
  delete box;
}

template <typename T>
static void destroy_typed_addr(void* ptr)
{
  delete reinterpret_cast<T*>(ptr);
}

template <typename OwnerT, typename ViewT, typename Fn>
static void with_dataset_view(cuvsDataset_t dataset, Fn&& fn)
{
  RAFT_EXPECTS(dataset != nullptr, "null dataset handle");
  RAFT_EXPECTS(dataset->addr != 0, "null dataset storage");
  if (dataset->is_owning) {
    auto* owner = reinterpret_cast<OwnerT*>(dataset->addr);
    auto view   = std::as_const(*owner).view();
    fn(view);
  } else {
    fn(*reinterpret_cast<ViewT*>(dataset->addr));
  }
}

/** Dispatch fn over a dense (padded or standard) device cuvsDataset_t.
 *  PQ and BBQ layouts are not yet supported and trigger RAFT_FAIL. */
template <typename T, typename Fn>
static void with_dataset_by_layout(cuvsDataset_t dataset, const char* caller, Fn&& fn)
{
  if (dataset->layout == CUVS_DATASET_LAYOUT_PADDED) {
    with_dataset_view<cuvs::neighbors::device_padded_dataset<T, int64_t>,
                      cuvs::neighbors::device_padded_dataset_view<T, int64_t>>(dataset, fn);
  } else if (dataset->layout == CUVS_DATASET_LAYOUT_STANDARD) {
    with_dataset_view<cuvs::neighbors::device_standard_dataset<T, int64_t>,
                      cuvs::neighbors::device_standard_dataset_view<T, int64_t>>(dataset, fn);
  } else {
    RAFT_FAIL("%s: PQ and BBQ dataset layouts are not yet supported", caller);
  }
}

template <typename T>
struct bbq_dataset_view_pair_t {
  cuvs::neighbors::device_bbq_dataset_view<T, int64_t> document;
  std::optional<cuvs::neighbors::device_bbq_dataset_view<T, int64_t>> query;
};

template <typename T>
void validate_bbq_layouts(bbq_dataset_view_pair_t<T> const& dataset)
{
  using layout_t      = cuvs::preprocessing::quantize::bbq::bbq_code_layout;
  const auto document = dataset.document.manifest_view().layout;
  if (!dataset.query.has_value()) {
    RAFT_EXPECTS(document == layout_t::packed_1b || document == layout_t::transposed_2b ||
                   document == layout_t::packed_4b || document == layout_t::packed_7b ||
                   document == layout_t::packed_8b,
                 "cuvsDatasetMakeBbqView: transposed_4b requires an asymmetric layout pair");
    return;
  }

  const auto query = dataset.query->manifest_view().layout;
  RAFT_EXPECTS((document == layout_t::packed_1b &&
                (query == layout_t::packed_4b || query == layout_t::transposed_2b ||
                 query == layout_t::transposed_4b)) ||
                 (document == layout_t::transposed_2b && query == layout_t::transposed_4b),
               "cuvsDatasetMakeBbqView: unsupported asymmetric BBQ layout pair");
}

template <typename T>
auto get_cpp_bbq_quantizer_view(cuvsBbqQuantizer_t quantizer)
  -> cuvs::neighbors::device_bbq_dataset_view<T, int64_t>
{
  RAFT_EXPECTS(quantizer != nullptr, "cuvsDatasetMakeBbqView: quantizer is null");
  RAFT_EXPECTS(quantizer->addr != 0, "cuvsDatasetMakeBbqView: null quantizer storage");
  RAFT_EXPECTS(!quantizer->is_owning,
               "cuvsDatasetMakeBbqView: a quantizer from cuvsBbqQuantizerBuild holds no encoded "
               "rows; encode a dataset with cuvsBbqQuantizerTransform instead");
  return *reinterpret_cast<cuvs::neighbors::device_bbq_dataset_view<T, int64_t>*>(quantizer->addr);
}

template <typename T>
auto make_bbq_dataset_view(raft::resources const& res,
                           cuvsBbqQuantizer_t* quantizers,
                           std::size_t num_quantizers)
  -> std::unique_ptr<bbq_dataset_view_pair_t<T>>
{
  using dataset_view_t = bbq_dataset_view_pair_t<T>;

  auto first = get_cpp_bbq_quantizer_view<T>(quantizers[0]);
  if (num_quantizers == 1) { return std::make_unique<dataset_view_t>(first, std::nullopt); }

  auto second = get_cpp_bbq_quantizer_view<T>(quantizers[1]);
  RAFT_EXPECTS(second.n_rows() == first.n_rows() && second.dim() == first.dim(),
               "cuvsDatasetMakeBbqView: all quantizers must have the same shape");
  RAFT_EXPECTS(second.manifest_view().metric == first.manifest_view().metric,
               "cuvsDatasetMakeBbqView: all quantizers must use the same metric");
  // Both sides of a distance share one centroid, so codes encoded against a different centroid
  // would be compared in the wrong space.
  float centroid_norms_sq[2];
  const auto stream = raft::resource::get_cuda_stream(res);
  raft::copy(&centroid_norms_sq[0], first.manifest_view().centroid_norm_sq.data_handle(), 1, stream);
  raft::copy(
    &centroid_norms_sq[1], second.manifest_view().centroid_norm_sq.data_handle(), 1, stream);
  raft::resource::sync_stream(res);
  RAFT_EXPECTS(centroid_norms_sq[0] == centroid_norms_sq[1],
               "cuvsDatasetMakeBbqView: all quantizers must be encoded against the same centroid");

  // The coarser encoding is read on the document side of a distance, whichever order the
  // quantizers come in.
  const bool first_is_document =
    cuvs::preprocessing::quantize::bbq::get_bit_width(first.manifest_view().layout) <=
    cuvs::preprocessing::quantize::bbq::get_bit_width(second.manifest_view().layout);
  return std::make_unique<dataset_view_t>(first_is_document ? first : second,
                                          first_is_document ? second : first);
}

template <typename T>
void make_and_bind_bbq_dataset(raft::resources const& res,
                               cuvsBbqQuantizer_t* quantizers,
                               std::size_t num_quantizers,
                               DLDataType dtype,
                               cuvsDataset_t* output)
{
  using dataset_view_t = bbq_dataset_view_pair_t<T>;
  auto view            = make_bbq_dataset_view<T>(res, quantizers, num_quantizers);
  validate_bbq_layouts<T>(*view);

  auto handle          = std::make_unique<cuvsDataset>();
  handle->addr         = reinterpret_cast<uintptr_t>(view.release());
  handle->destroy_addr = &destroy_typed_addr<dataset_view_t>;
  handle->dtype        = dtype;
  handle->mem_type     = CUVS_DATASET_MEM_TYPE_DEVICE;
  handle->layout       = CUVS_DATASET_LAYOUT_BBQ;
  handle->is_owning    = false;
  *output              = handle.release();
}

using device_vpq_owner_t = cuvs::neighbors::device_vpq_dataset<half, int64_t>;
using device_vpq_view_t  = cuvs::neighbors::device_vpq_dataset_view<half, int64_t>;

static void bind_vpq_owner_to_dataset(std::unique_ptr<device_vpq_owner_t> owner,
                                      cuvsDataset_t* output)
{
  RAFT_EXPECTS(output != nullptr, "VPQ output dataset pointer must not be null");
  auto* out         = new cuvsDataset{};
  out->addr         = reinterpret_cast<uintptr_t>(owner.release());
  out->destroy_addr = &destroy_typed_addr<device_vpq_owner_t>;
  out->dtype.code   = kDLFloat;
  out->dtype.bits   = 32;
  out->dtype.lanes  = 1;
  out->mem_type     = CUVS_DATASET_MEM_TYPE_DEVICE;
  out->layout       = CUVS_DATASET_LAYOUT_PQ;
  out->is_owning    = true;
  *output           = out;
}

static auto make_cpp_vpq_params(cuvsPqParams const& params)
  -> cuvs::neighbors::vpq_params
{
  auto out                            = cuvs::neighbors::vpq_params{};
  out.pq_bits                         = params.pq_bits;
  out.pq_dim                          = params.pq_dim;
  out.vq_n_centers                    = params.vq_n_centers;
  out.kmeans_n_iters                  = params.kmeans_n_iters;
  out.vq_kmeans_trainset_fraction     = params.vq_kmeans_trainset_fraction;
  out.pq_kmeans_trainset_fraction     = params.pq_kmeans_trainset_fraction;
  return out;
}

template <typename T>
static auto make_device_pq_dataset(raft::resources* res_ptr,
                                   cuvsPqParams const& params,
                                   cuvsDataset_t dataset)
  -> std::unique_ptr<device_vpq_owner_t>
{
  RAFT_EXPECTS(dataset->layout == CUVS_DATASET_LAYOUT_STANDARD ||
                 dataset->layout == CUVS_DATASET_LAYOUT_PADDED,
               "cuvsDatasetMakePQ: source dataset must have STANDARD or PADDED layout");
  auto cpp_params = make_cpp_vpq_params(params);
  std::unique_ptr<device_vpq_owner_t> owner;
  auto make = [&](auto const& view) {
    owner = std::make_unique<device_vpq_owner_t>(
      cuvs::preprocessing::quantize::pq::make_vpq_dataset(*res_ptr, cpp_params, view));
  };

  const bool padded = dataset->layout == CUVS_DATASET_LAYOUT_PADDED;
  if (dataset->mem_type == CUVS_DATASET_MEM_TYPE_DEVICE) {
    if (padded) {
      with_dataset_view<cuvs::neighbors::device_padded_dataset<T, int64_t>,
                        cuvs::neighbors::device_padded_dataset_view<T, int64_t>>(dataset, make);
    } else {
      with_dataset_view<cuvs::neighbors::device_standard_dataset<T, int64_t>,
                        cuvs::neighbors::device_standard_dataset_view<T, int64_t>>(dataset, make);
    }
  } else if (dataset->mem_type == CUVS_DATASET_MEM_TYPE_HOST) {
    if (padded) {
      with_dataset_view<cuvs::neighbors::host_padded_dataset<T, int64_t>,
                        cuvs::neighbors::host_padded_dataset_view<T, int64_t>>(dataset, make);
    } else {
      with_dataset_view<cuvs::neighbors::host_standard_dataset<T, int64_t>,
                        cuvs::neighbors::host_standard_dataset_view<T, int64_t>>(dataset, make);
    }
  } else {
    RAFT_FAIL("cuvsDatasetMakePQ: invalid source dataset memory type");
  }
  return owner;
}

template <typename T>
static void make_device_padded_dataset(raft::resources* res_ptr,
                                       DLManagedTensor* dataset_tensor,
                                       cuvsDataset_t* output_padded_dataset)
{
  auto dataset = dataset_tensor->dl_tensor;
  using owner_type = cuvs::neighbors::device_padded_dataset<T, int64_t>;
  std::unique_ptr<owner_type> owner;
  if (cuvs::core::is_dlpack_device_compatible(dataset)) {
    using mdspan_type = raft::device_matrix_view<T const, int64_t, raft::row_major>;
    auto mds          = cuvs::core::from_dlpack<mdspan_type>(dataset_tensor);
    owner             = cuvs::neighbors::make_device_padded_dataset(*res_ptr, mds);
  } else if (cuvs::core::is_dlpack_host_compatible(dataset)) {
    using mdspan_type = raft::host_matrix_view<T const, int64_t, raft::row_major>;
    auto mds          = cuvs::core::from_dlpack<mdspan_type>(dataset_tensor);
    owner             = cuvs::neighbors::make_device_padded_dataset(*res_ptr, mds);
  } else {
    RAFT_FAIL("cuvsDatasetMakePadded: unsupported source tensor memory type");
  }
  auto* out  = new cuvsDataset{};
  out->addr  = reinterpret_cast<uintptr_t>(owner.release());
  out->destroy_addr = &destroy_typed_addr<owner_type>;
  out->dtype    = dataset.dtype;
  out->mem_type = CUVS_DATASET_MEM_TYPE_DEVICE;
  out->layout   = CUVS_DATASET_LAYOUT_PADDED;
  out->is_owning = true;
  *output_padded_dataset = out;
}

template <typename T>
static void make_host_padded_dataset(raft::resources* res_ptr,
                                     DLManagedTensor* dataset_tensor,
                                     cuvsDataset_t* output_padded_dataset)
{
  auto dataset = dataset_tensor->dl_tensor;
  using owner_type = cuvs::neighbors::host_padded_dataset<T, int64_t>;
  std::unique_ptr<owner_type> owner;
  if (cuvs::core::is_dlpack_host_compatible(dataset)) {
    using mdspan_type = raft::host_matrix_view<T const, int64_t, raft::row_major>;
    auto mds          = cuvs::core::from_dlpack<mdspan_type>(dataset_tensor);
    owner             = cuvs::neighbors::make_host_padded_dataset(*res_ptr, mds);
  } else if (cuvs::core::is_dlpack_device_compatible(dataset)) {
    using mdspan_type = raft::device_matrix_view<T const, int64_t, raft::row_major>;
    auto mds          = cuvs::core::from_dlpack<mdspan_type>(dataset_tensor);
    owner             = cuvs::neighbors::make_host_padded_dataset(*res_ptr, mds);
  } else {
    RAFT_FAIL("cuvsDatasetMakePadded: unsupported source tensor memory type");
  }
  auto* out  = new cuvsDataset{};
  out->addr  = reinterpret_cast<uintptr_t>(owner.release());
  out->destroy_addr = &destroy_typed_addr<owner_type>;
  out->dtype    = dataset.dtype;
  out->mem_type = CUVS_DATASET_MEM_TYPE_HOST;
  out->layout   = CUVS_DATASET_LAYOUT_PADDED;
  out->is_owning = true;
  *output_padded_dataset = out;
}

template <typename T>
static void make_device_padded_dataset_view(raft::resources* res_ptr,
                                            DLManagedTensor* dataset_tensor,
                                            cuvsDataset_t* output_padded_dataset)
{
  auto dataset = dataset_tensor->dl_tensor;
  auto* out    = new cuvsDataset{};
  if (!cuvs::core::is_dlpack_device_compatible(dataset)) {
    delete out;
    RAFT_FAIL("cuvsDatasetMakePaddedView: dataset must have device-compatible memory");
  }
  using mdspan_type = raft::device_matrix_view<T const, int64_t, raft::row_major>;
  auto mds          = cuvs::core::from_dlpack<mdspan_type>(dataset_tensor);
  auto ds_view      = cuvs::neighbors::make_device_padded_dataset_view(*res_ptr, mds);
  auto* owned_view = new decltype(ds_view){ds_view};
  out->addr        = reinterpret_cast<uintptr_t>(owned_view);
  out->destroy_addr = &destroy_typed_addr<decltype(ds_view)>;
  out->dtype        = dataset.dtype;
  out->mem_type     = CUVS_DATASET_MEM_TYPE_DEVICE;
  out->layout       = CUVS_DATASET_LAYOUT_PADDED;
  out->is_owning    = false;
  *output_padded_dataset = out;
}

template <typename T>
static void make_host_padded_dataset_view(raft::resources*,
                                          DLManagedTensor* dataset_tensor,
                                          cuvsDataset_t* output_padded_dataset)
{
  auto dataset = dataset_tensor->dl_tensor;
  auto* out    = new cuvsDataset{};
  if (!cuvs::core::is_dlpack_host_compatible(dataset)) {
    delete out;
    RAFT_FAIL("cuvsDatasetMakePaddedView: dataset must have host-compatible memory");
  }
  using mdspan_type = raft::host_matrix_view<T const, int64_t, raft::row_major>;
  auto mds          = cuvs::core::from_dlpack<mdspan_type>(dataset_tensor);
  auto ds_view      = cuvs::neighbors::make_host_padded_dataset_view(mds);
  auto* owned_view = new decltype(ds_view){ds_view};
  out->addr        = reinterpret_cast<uintptr_t>(owned_view);
  out->destroy_addr = &destroy_typed_addr<decltype(ds_view)>;
  out->dtype        = dataset.dtype;
  out->mem_type     = CUVS_DATASET_MEM_TYPE_HOST;
  out->layout       = CUVS_DATASET_LAYOUT_PADDED;
  out->is_owning    = false;
  *output_padded_dataset = out;
}

template <typename T>
static void make_device_standard_dataset_view(raft::resources*,
                                              DLManagedTensor* dataset_tensor,
                                              cuvsDataset_t* output_standard_dataset)
{
  auto dataset = dataset_tensor->dl_tensor;
  auto* out    = new cuvsDataset{};
  if (!cuvs::core::is_dlpack_device_compatible(dataset)) {
    delete out;
    RAFT_FAIL("cuvsDatasetMakeStandardView: dataset must have device-compatible memory");
  }
  using mdspan_type = raft::device_matrix_view<T const, int64_t, raft::row_major>;
  auto mds          = cuvs::core::from_dlpack<mdspan_type>(dataset_tensor);
  auto ds_view      = cuvs::neighbors::make_device_standard_dataset_view(mds);
  auto* owned_view = new decltype(ds_view){ds_view};
  out->addr        = reinterpret_cast<uintptr_t>(owned_view);
  out->destroy_addr = &destroy_typed_addr<decltype(ds_view)>;
  out->dtype        = dataset.dtype;
  out->mem_type     = CUVS_DATASET_MEM_TYPE_DEVICE;
  out->layout       = CUVS_DATASET_LAYOUT_STANDARD;
  out->is_owning    = false;
  *output_standard_dataset = out;
}

template <typename T>
static void make_host_standard_dataset_view(raft::resources*,
                                            DLManagedTensor* dataset_tensor,
                                            cuvsDataset_t* output_standard_dataset)
{
  auto dataset = dataset_tensor->dl_tensor;
  auto* out    = new cuvsDataset{};
  if (!cuvs::core::is_dlpack_host_compatible(dataset)) {
    delete out;
    RAFT_FAIL("cuvsDatasetMakeStandardView: dataset must have host-compatible memory");
  }
  using mdspan_type = raft::host_matrix_view<T const, int64_t, raft::row_major>;
  auto mds          = cuvs::core::from_dlpack<mdspan_type>(dataset_tensor);
  auto ds_view      = cuvs::neighbors::make_host_standard_dataset_view(mds);
  auto* owned_view = new decltype(ds_view){ds_view};
  out->addr        = reinterpret_cast<uintptr_t>(owned_view);
  out->destroy_addr = &destroy_typed_addr<decltype(ds_view)>;
  out->dtype        = dataset.dtype;
  out->mem_type     = CUVS_DATASET_MEM_TYPE_HOST;
  out->layout       = CUVS_DATASET_LAYOUT_STANDARD;
  out->is_owning    = false;
  *output_standard_dataset = out;
}

template <typename T>
static void update_dataset(raft::resources* res_ptr,
                           cuvsDataset_t dataset,
                           cuvsCagraIndex_t index)
{
  RAFT_EXPECTS(dataset != nullptr, "cuvsCagraUpdateDataset: null dataset");
  RAFT_EXPECTS(index != nullptr, "cuvsCagraUpdateDataset: null index handle");
  RAFT_EXPECTS(index->addr != 0, "cuvsCagraUpdateDataset: null index storage");
  RAFT_EXPECTS(dataset->addr != 0, "cuvsCagraUpdateDataset: null dataset storage");
  RAFT_EXPECTS(dataset->mem_type == CUVS_DATASET_MEM_TYPE_DEVICE &&
                 (dataset->layout == CUVS_DATASET_LAYOUT_PADDED ||
                  dataset->layout == CUVS_DATASET_LAYOUT_PQ),
               "cuvsCagraUpdateDataset: dataset must be device padded or device PQ");

  auto* box = reinterpret_cast<sg_cagra_c_api_index_box*>(index->addr);
  auto rebind = [&](auto const& new_view) {
    using view_t = std::remove_cvref_t<decltype(new_view)>;
    with_index_by_layout<T, uint32_t, true>(
      box,
      "cuvsCagraUpdateDataset: null index handle",
      "cuvsCagraUpdateDataset: host index layout is allowed for this operation",
      [&](auto& idx) {
        auto updated =
          cuvs::neighbors::cagra::update_dataset(*res_ptr, std::move(idx), new_view);
        auto* holder =
          new cuvs_cagra_c_api_index_lifetime_holder<T, view_t>{std::move(updated)};
        destroy_sg_cagra_c_api_box(index->addr);
        index->addr = 0;
        bind_index_lifetime_holder_to_C_index<T, view_t>(index, index->dtype, holder);
      });
  };

  if (dataset->layout == CUVS_DATASET_LAYOUT_PQ) {
    with_dataset_view<device_vpq_owner_t, device_vpq_view_t>(dataset, rebind);
  } else {
    using owner_t = cuvs::neighbors::device_padded_dataset<T, int64_t>;
    using view_t  = cuvs::neighbors::device_padded_dataset_view<T, int64_t>;
    with_dataset_view<owner_t, view_t>(dataset, rebind);
  }
}

static void _set_graph_build_params(cuvs::neighbors::cagra::graph_build_params_t& out_params,
                                    cuvsCagraIndexParams& params,
                                    cuvsCagraGraphBuildAlgo algo,
                                    int64_t n_rows,
                                    int64_t dim)

{
  auto metric = static_cast<cuvs::distance::DistanceType>((int)params.metric);
  switch (algo) {
    case cuvsCagraGraphBuildAlgo::AUTO_SELECT: break;
    case cuvsCagraGraphBuildAlgo::IVF_PQ: {
      auto pq_params = cuvs::neighbors::cagra::graph_build_params::ivf_pq_params(
        raft::matrix_extent<int64_t>(n_rows, dim), metric);
      if (params.graph_build_params) {
        auto ivf_params = static_cast<cuvsIvfPqParams*>(params.graph_build_params);
        if (ivf_params->ivf_pq_build_params) {
          auto bp                                         = ivf_params->ivf_pq_build_params;
          pq_params.build_params.add_data_on_build        = bp->add_data_on_build;
          pq_params.build_params.n_lists                  = bp->n_lists;
          pq_params.build_params.kmeans_n_iters           = bp->kmeans_n_iters;
          pq_params.build_params.kmeans_trainset_fraction = bp->kmeans_trainset_fraction;
          pq_params.build_params.pq_bits                  = bp->pq_bits;
          pq_params.build_params.pq_dim                   = bp->pq_dim;
          pq_params.build_params.codebook_kind =
            static_cast<cuvs::neighbors::ivf_pq::codebook_gen>(bp->codebook_kind);
          pq_params.build_params.force_random_rotation = bp->force_random_rotation;
          pq_params.build_params.conservative_memory_allocation =
            bp->conservative_memory_allocation;
          pq_params.build_params.max_train_points_per_pq_code = bp->max_train_points_per_pq_code;
        }
        if (ivf_params->ivf_pq_search_params) {
          auto sp                                          = ivf_params->ivf_pq_search_params;
          pq_params.search_params.n_probes                 = sp->n_probes;
          pq_params.search_params.lut_dtype                = sp->lut_dtype;
          pq_params.search_params.internal_distance_dtype  = sp->internal_distance_dtype;
          pq_params.search_params.preferred_shmem_carveout = sp->preferred_shmem_carveout;
        }
        if (ivf_params->refinement_rate > 1.0f) {
          pq_params.refinement_rate = ivf_params->refinement_rate;
        }
      }
      out_params = pq_params;
      break;
    }
    case cuvsCagraGraphBuildAlgo::NN_DESCENT: {
      auto nn_params =
        cuvs::neighbors::nn_descent::index_params(params.intermediate_graph_degree, metric);
      nn_params.max_iterations = params.nn_descent_niter;
      out_params               = nn_params;
      break;
    }
    case cuvsCagraGraphBuildAlgo::ACE: {
      cuvs::neighbors::cagra::graph_build_params::ace_params ace_p;
      if (params.graph_build_params) {
        auto ace_params_c             = static_cast<cuvsAceParams*>(params.graph_build_params);
        ace_p.npartitions         = ace_params_c->npartitions;
        ace_p.ef_construction     = ace_params_c->ef_construction;
        ace_p.build_dir           = std::string(ace_params_c->build_dir);
        ace_p.use_disk            = ace_params_c->use_disk;
        ace_p.max_host_memory_gb  = ace_params_c->max_host_memory_gb;
        ace_p.max_gpu_memory_gb   = ace_params_c->max_gpu_memory_gb;
      }
      out_params = ace_p;
      break;
    }
    case cuvsCagraGraphBuildAlgo::ITERATIVE_CAGRA_SEARCH: {
      cuvs::neighbors::cagra::graph_build_params::iterative_search_params p;
      out_params = p;
      break;
    }
  }
}

template <typename T>
void _from_args(cuvsResources_t res,
                cuvsDistanceType _metric,
                DLManagedTensor* graph_tensor,
                DLManagedTensor* dataset_tensor,
                cuvsCagraIndex_t output_index)
{
  auto metric  = static_cast<cuvs::distance::DistanceType>((int)_metric);
  auto dataset = dataset_tensor->dl_tensor;
  auto res_ptr = reinterpret_cast<raft::resources*>(res);
  auto update_graph_from_dlpack = [&](auto* idx) {
    if (cuvs::core::is_dlpack_device_compatible(graph_tensor->dl_tensor)) {
      using graph_mdspan_type = raft::device_matrix_view<uint32_t const, int64_t, raft::row_major>;
      auto graph_mds = cuvs::core::from_dlpack<graph_mdspan_type>(graph_tensor);
      idx->update_graph(*res_ptr, graph_mds);
    } else {
      using graph_mdspan_type = raft::host_matrix_view<uint32_t const, int64_t, raft::row_major>;
      auto graph_mds = cuvs::core::from_dlpack<graph_mdspan_type>(graph_tensor);
      idx->update_graph(*res_ptr, graph_mds);
    }
  };

  if (cuvs::core::is_dlpack_device_compatible(dataset)) {
    using mdspan_type = raft::device_matrix_view<T const, int64_t, raft::row_major>;
    auto mds          = cuvs::core::from_dlpack<mdspan_type>(dataset_tensor);
    if (cuvs::neighbors::matrix_row_width_matches_cagra_required(mds)) {
      auto dataset_view = cuvs::neighbors::make_device_padded_dataset_view(*res_ptr, mds);
      auto* raw         = new cuvs::neighbors::cagra::device_padded_index<T, uint32_t>(
        *res_ptr, metric);
      *raw =
        cuvs::neighbors::cagra::update_dataset(*res_ptr, std::move(*raw), dataset_view);
      update_graph_from_dlpack(raw);
      wrap_CPP_index_in_lifetime_holder_and_bind_to_C_index<
        T,
        cuvs::neighbors::device_padded_dataset_view<T, int64_t>>(
        output_index, output_index->dtype, raw);
    } else {
      auto dataset_view = cuvs::neighbors::make_device_standard_dataset_view(mds);
      auto* raw         = new cuvs::neighbors::cagra::device_standard_index<T, uint32_t>(
        *res_ptr, metric);
      *raw =
        cuvs::neighbors::cagra::update_dataset(*res_ptr, std::move(*raw), dataset_view);
      update_graph_from_dlpack(raw);
      wrap_CPP_index_in_lifetime_holder_and_bind_to_C_index<
        T,
        cuvs::neighbors::device_standard_dataset_view<T, int64_t>>(
        output_index, output_index->dtype, raw);
    }
  } else if (cuvs::core::is_dlpack_host_compatible(dataset)) {
    RAFT_FAIL("cuvsCagraIndexFromArgs: host dataset is unsupported; use cuvsCagraBuild for host "
              "datasets, then attach a matching device dataset view via "
              "cuvsCagraUpdateDataset with a device padded dataset view.");
  }
}

template <typename T>
void _extend(cuvsResources_t res,
             cuvsCagraExtendParams params,
             cuvsCagraIndex index,
             cuvsDataset_t extended_dataset,
             int64_t new_start_row)
{
  auto* box      = reinterpret_cast<sg_cagra_c_api_index_box*>(index.addr);
  auto res_ptr   = reinterpret_cast<raft::resources*>(res);
  RAFT_EXPECTS(box != nullptr, "cuvsCagraExtend: null index handle");
  RAFT_EXPECTS(
    box->layout == sg_cagra_c_api_index_box::dataset_layout::device_padded,
    "cuvsCagraExtend: only device_padded indices are extendable. "
    "For standard indices, explicitly create/attach a padded dataset first.");
  RAFT_EXPECTS(extended_dataset != nullptr, "cuvsCagraExtend: null extended dataset view");
  RAFT_EXPECTS(extended_dataset->mem_type == CUVS_DATASET_MEM_TYPE_DEVICE &&
                 extended_dataset->layout == CUVS_DATASET_LAYOUT_PADDED,
               "cuvsCagraExtend: extended dataset must be a device-padded dataset view");
  RAFT_EXPECTS(extended_dataset->addr != 0,
               "cuvsCagraExtend: null extended dataset storage");
  // TODO: use C struct here (see issue #487)
  auto extend_params           = cuvs::neighbors::cagra::extend_params();
  extend_params.max_chunk_size = params.max_chunk_size;
  with_index_by_layout<T, uint32_t, false>(
    box,
    "cuvsCagraExtend: null index handle",
    "cuvsCagraExtend: host indices are not extendable; attach a device dataset to the host index "
    "first.",
    [&](auto& idx) {
      using index_t = std::decay_t<decltype(idx)>;
      constexpr bool idx_is_padded =
        std::is_same_v<index_t, cuvs::neighbors::cagra::device_padded_index<T, uint32_t>>;
      if constexpr (!idx_is_padded) {
        RAFT_FAIL("cuvsCagraExtend: only device_padded indices are extendable");
      } else {
        using out_owner_t = cuvs::neighbors::device_padded_dataset<T, int64_t>;
        using out_view_t  = cuvs::neighbors::device_padded_dataset_view<T, int64_t>;
        with_dataset_view<out_owner_t, out_view_t>(extended_dataset, [&](auto& out_dataset) {
          cuvs::neighbors::cagra::extend(
            *res_ptr, extend_params, out_dataset, new_start_row, idx);
        });
      }
    });
}

template <typename T, typename IdxT>
void _search(cuvsResources_t res,
             cuvsCagraSearchParams params,
             cuvsCagraIndex index,
             DLManagedTensor* queries_tensor,
             DLManagedTensor* neighbors_tensor,
             DLManagedTensor* distances_tensor,
             cuvsFilter filter)
{
  auto res_ptr = reinterpret_cast<raft::resources*>(res);
  auto* box    = reinterpret_cast<sg_cagra_c_api_index_box*>(index.addr);
  with_index_by_layout<T, uint32_t, false, false>(
    box,
    "cuvsCagraSearch: null index handle",
    "cuvsCagraSearch: host index must be converted to device first via "
    "cuvsCagraUpdateDataset with a device padded dataset view",
    [&](auto& idx) {
      auto search_params = cuvs::neighbors::cagra::search_params();
      convert_c_search_params(params, &search_params);

      using queries_mdspan_type   = raft::device_matrix_view<T const, int64_t, raft::row_major>;
      using neighbors_mdspan_type = raft::device_matrix_view<IdxT, int64_t, raft::row_major>;
      using distances_mdspan_type = raft::device_matrix_view<float, int64_t, raft::row_major>;
      auto queries_mds            = cuvs::core::from_dlpack<queries_mdspan_type>(queries_tensor);
      auto neighbors_mds          = cuvs::core::from_dlpack<neighbors_mdspan_type>(neighbors_tensor);
      auto distances_mds          = cuvs::core::from_dlpack<distances_mdspan_type>(distances_tensor);
      if (filter.type == NO_FILTER) {
        cuvs::neighbors::cagra::search(
          *res_ptr, search_params, idx, queries_mds, neighbors_mds, distances_mds);
      } else if (filter.type == BITSET) {
        using filter_mdspan_type = raft::device_vector_view<std::uint32_t, int64_t, raft::row_major>;
        auto removed_indices_tensor = reinterpret_cast<DLManagedTensor*>(filter.addr);
        auto removed_indices = cuvs::core::from_dlpack<filter_mdspan_type>(removed_indices_tensor);
        cuvs::core::bitset_view<std::uint32_t, int64_t> removed_indices_bitset(
          removed_indices, idx.dataset().n_rows());
        auto bitset_filter_obj = cuvs::neighbors::filtering::bitset_filter(removed_indices_bitset);
        cuvs::neighbors::cagra::search(*res_ptr,
                                       search_params,
                                       idx,
                                       queries_mds,
                                       neighbors_mds,
                                       distances_mds,
                                       bitset_filter_obj);
      } else {
        RAFT_FAIL("Unsupported filter type: BITMAP");
      }
    });
}

template <typename T>
void _search(cuvsResources_t res,
             cuvsCagraSearchParams params,
             cuvsCagraIndex index,
             DLManagedTensor* queries_tensor,
             DLManagedTensor* neighbors_tensor,
             DLManagedTensor* distances_tensor,
             cuvsFilter filter)
{
  if (neighbors_tensor->dl_tensor.dtype.code == kDLUInt &&
      neighbors_tensor->dl_tensor.dtype.bits == 32) {
    _search<T, uint32_t>(
      res, params, index, queries_tensor, neighbors_tensor, distances_tensor, filter);
  } else if (neighbors_tensor->dl_tensor.dtype.code == kDLInt &&
             neighbors_tensor->dl_tensor.dtype.bits == 64) {
    _search<T, int64_t>(
      res, params, index, queries_tensor, neighbors_tensor, distances_tensor, filter);
  } else {
    RAFT_FAIL("neighbors should be of type uint32_t or int64_t");
  }
}

template <typename T, typename OutIdxT>
void _search_multi_partition(cuvsResources_t res,
                             cuvsCagraSearchParams params,
                             uint32_t num_partitions,
                             cuvsCagraIndex_t* indices,
                             DLManagedTensor* queries,
                             DLManagedTensor* partition_ids,
                             DLManagedTensor* neighbors,
                             DLManagedTensor* distances,
                             cuvsFilter* filters)
{
  using IdxT      = uint32_t;
  using DistanceT = float;
  using IndexT    = cuvs::neighbors::cagra::index<T, IdxT>;

  auto res_ptr       = reinterpret_cast<raft::resources*>(res);
  auto search_params = cuvs::neighbors::cagra::search_params();
  convert_c_search_params(params, &search_params);

  std::vector<const IndexT*> idx_vec(num_partitions);
  for (uint32_t i = 0; i < num_partitions; i++) {
    RAFT_EXPECTS(indices[i] != nullptr && indices[i]->addr != 0,
                 "cuvsCagraSearchMultiPartition: null index handle (partition %u)",
                 i);
    auto* box = reinterpret_cast<sg_cagra_c_api_index_box*>(indices[i]->addr);
    RAFT_EXPECTS(box->layout == sg_cagra_c_api_index_box::dataset_layout::device_padded,
                 "cuvsCagraSearchMultiPartition: every partition must hold a device padded "
                 "dataset; attach one via cuvsCagraUpdateDataset (partition %u)",
                 i);
    idx_vec[i] = reinterpret_cast<const IndexT*>(box->index_ptr);
  }

  using queries_view_t = raft::device_matrix_view<const T, int64_t, raft::row_major>;
  using pid_view_t     = raft::device_matrix_view<uint32_t, int64_t, raft::row_major>;
  using nbrs_view_t    = raft::device_matrix_view<OutIdxT, int64_t, raft::row_major>;
  using dist_view_t    = raft::device_matrix_view<DistanceT, int64_t, raft::row_major>;

  auto queries_view       = cuvs::core::from_dlpack<queries_view_t>(queries);
  auto partition_ids_view = cuvs::core::from_dlpack<pid_view_t>(partition_ids);
  auto neighbors_view     = cuvs::core::from_dlpack<nbrs_view_t>(neighbors);
  auto distances_view     = cuvs::core::from_dlpack<dist_view_t>(distances);

  // One bitset view per partition; an empty view (null ptr) means "no filter for that partition".
  using bitset_view_t   = cuvs::core::bitset_view<std::uint32_t, int64_t>;
  using bitset_mdspan_t = raft::device_vector_view<std::uint32_t, int64_t, raft::row_major>;
  std::vector<bitset_view_t> partition_bitsets(
    num_partitions, bitset_view_t(static_cast<std::uint32_t*>(nullptr), static_cast<int64_t>(0)));
  if (filters != nullptr) {
    for (uint32_t i = 0; i < num_partitions; i++) {
      if (filters[i].type == NO_FILTER) {
        continue;  // leave the empty (accept-all) view for this partition
      } else if (filters[i].type == BITSET) {
        auto* bitset_tensor = reinterpret_cast<DLManagedTensor*>(filters[i].addr);
        RAFT_EXPECTS(
          bitset_tensor != nullptr, "BITSET filter addr must be non-null (partition %u)", i);
        auto bitset_mds = cuvs::core::from_dlpack<bitset_mdspan_t>(bitset_tensor);
        partition_bitsets[i] =
          bitset_view_t(bitset_mds, static_cast<int64_t>(bitset_mds.size()) * 32);
      } else {
        RAFT_FAIL("Unsupported filter type for multi-partition search (partition %u): %d",
                  i,
                  (int)filters[i].type);
      }
    }
  }

  cuvs::neighbors::cagra::search(*res_ptr,
                                 search_params,
                                 idx_vec,
                                 queries_view,
                                 partition_ids_view,
                                 neighbors_view,
                                 distances_view,
                                 partition_bitsets);
}

template <typename T>
void _search_multi_partition(cuvsResources_t res,
                             cuvsCagraSearchParams params,
                             uint32_t num_partitions,
                             cuvsCagraIndex_t* indices,
                             DLManagedTensor* queries,
                             DLManagedTensor* partition_ids,
                             DLManagedTensor* neighbors,
                             DLManagedTensor* distances,
                             cuvsFilter* filters)
{
  if (neighbors->dl_tensor.dtype.code == kDLUInt && neighbors->dl_tensor.dtype.bits == 32) {
    _search_multi_partition<T, uint32_t>(
      res, params, num_partitions, indices, queries, partition_ids, neighbors, distances, filters);
  } else if (neighbors->dl_tensor.dtype.code == kDLInt && neighbors->dl_tensor.dtype.bits == 64) {
    _search_multi_partition<T, int64_t>(
      res, params, num_partitions, indices, queries, partition_ids, neighbors, distances, filters);
  } else {
    RAFT_FAIL("neighbors should be of type uint32_t or int64_t");
  }
}

template <typename T>
void _serialize(cuvsResources_t res, const char *filename,
                cuvsCagraIndex_t index, bool include_dataset) {
  auto res_ptr = reinterpret_cast<raft::resources *>(res);
  auto *box = reinterpret_cast<sg_cagra_c_api_index_box *>(index->addr);
  auto const *null_handle_err =
      include_dataset ? "cuvsCagraSerializeGraphAndDataset: null index handle"
                      : "cuvsCagraSerializeGraph: null index handle";
  with_index_by_layout<T, uint32_t,
                       true>(box, null_handle_err, "", [&](auto &idx) {
    bool const tiered = idx.graph_storage() ==
                        cuvs::neighbors::cagra::graph_storage_kind::tiered;
    RAFT_EXPECTS(!tiered || include_dataset,
                 "Tiered serialization requires its dataset");
    using index_dataset_view_t = std::remove_cvref_t<decltype(idx.dataset())>;
    if constexpr (cuvs::neighbors::is_bbq_dataset_view_v<index_dataset_view_t>) {
      RAFT_EXPECTS(!include_dataset,
                   "cuvsCagraSerializeGraphAndDataset is not supported for BBQ indices");
      cuvs::neighbors::cagra::serialize(*res_ptr, std::string(filename), idx);
    } else if constexpr (cuvs::neighbors::is_vpq_dataset_view_v<index_dataset_view_t>) {
      RAFT_EXPECTS(
        !include_dataset || tiered,
        "cuvsCagraSerializeGraphAndDataset is not supported for PQ indices; serialize the PQ "
        "dataset separately");
      cuvs::neighbors::cagra::serialize(*res_ptr, std::string(filename), idx);
    } else {
      if (include_dataset) {
        RAFT_EXPECTS(
            idx.dataset().n_rows() > 0,
            "cuvsCagraSerializeGraphAndDataset: index has no attached dataset");
      }
      cuvs::neighbors::cagra::serialize(
        *res_ptr, std::string(filename), idx, include_dataset);
    }
  });
}

struct serialized_cagra_header {
  DLDataType dtype;
  cuvs::neighbors::cagra::serialized_dataset_kind dataset_kind;
  bool tiered_pq = false;
};

static auto read_serialized_header(cuvsResources_t res, const char *filename)
    -> serialized_cagra_header {
  auto res_ptr = reinterpret_cast<raft::resources *>(res);
  std::ifstream is(filename, std::ios::in | std::ios::binary);
  if (!is) {
    RAFT_FAIL("Cannot open file %s", filename);
  }

  char dtype_string[4]{};
  if (!is.read(dtype_string, sizeof(dtype_string))) {
    RAFT_FAIL("Invalid or truncated index header in file %s", filename);
  }

  bool const tiered = std::memcmp(dtype_string, "CTIR", 4) == 0;
  if (tiered) {
    auto version = raft::deserialize_scalar<uint32_t>(*res_ptr, is);
    RAFT_EXPECTS(version == 1, "Unsupported CAGRA tiered envelope version");
    RAFT_EXPECTS(is.read(dtype_string, 4),
                 "Truncated CAGRA tiered dtype header");
  }

  auto const dtype = raft::numpy_serializer::parse_descr(
      std::string(dtype_string, sizeof(dtype_string)));
  DLDataType output_dtype{
      .code = 0, .bits = static_cast<uint8_t>(dtype.itemsize * 8), .lanes = 1};
  if (dtype.kind == 'f' && dtype.itemsize == 4) {
    output_dtype.code = kDLFloat;
  } else if ((dtype.kind == 'f' || dtype.kind == 'e') && dtype.itemsize == 2) {
    output_dtype.code = kDLFloat;
  } else if (dtype.kind == 'i' && dtype.itemsize == 1) {
    output_dtype.code = kDLInt;
  } else if (dtype.kind == 'u' && dtype.itemsize == 1) {
    output_dtype.code = kDLUInt;
  } else {
    RAFT_FAIL("Unsupported dtype in file %s", filename);
  }

  auto const version = raft::deserialize_scalar<int>(*res_ptr, is);
  auto const dataset_kind_raw =
    raft::deserialize_scalar<std::uint32_t>(*res_ptr, is);
  if (tiered) {
    RAFT_EXPECTS(version == 2 &&
                     (dataset_kind_raw == 1 || dataset_kind_raw == 2),
                 "Unsupported tiered serialization header");
    return {output_dtype,
            cuvs::neighbors::cagra::serialized_dataset_kind::device_padded,
            dataset_kind_raw == 2};
  }
  RAFT_EXPECTS(
      version == cuvs::neighbors::cagra::cagra_serialization_version,
      "serialization version mismatch, expected %d, got %d",
      cuvs::neighbors::cagra::cagra_serialization_version, version);
  using kind = cuvs::neighbors::cagra::serialized_dataset_kind;
  RAFT_EXPECTS(dataset_kind_raw <= static_cast<std::uint32_t>(kind::host_standard),
               "Invalid serialized dataset kind %u in file %s",
               dataset_kind_raw, filename);
  return {output_dtype, static_cast<kind>(dataset_kind_raw)};
}

template <typename Fn>
void dispatch_serialized_dtype(DLDataType dtype, Fn &&fn) {
  if (dtype.code == kDLFloat && dtype.bits == 32) {
    fn.template operator()<float>();
  } else if (dtype.code == kDLFloat && dtype.bits == 16) {
    fn.template operator()<half>();
  } else if (dtype.code == kDLInt && dtype.bits == 8) {
    fn.template operator()<int8_t>();
  } else if (dtype.code == kDLUInt && dtype.bits == 8) {
    fn.template operator()<uint8_t>();
  } else {
    RAFT_FAIL("Unsupported index dtype: %d and bits: %d", dtype.code,
              dtype.bits);
  }
}

template <typename T, typename Fn>
void dispatch_serialized_dataset_kind(
    cuvs::neighbors::cagra::serialized_dataset_kind kind, Fn &&fn) {
  using serialized_kind = cuvs::neighbors::cagra::serialized_dataset_kind;
  switch (kind) {
    case serialized_kind::device_padded:
      fn.template operator()<
          cuvs::neighbors::device_padded_dataset_view<T, int64_t>>();
      break;
    case serialized_kind::device_standard:
      fn.template operator()<
          cuvs::neighbors::device_standard_dataset_view<T, int64_t>>();
      break;
    case serialized_kind::host_padded:
      fn.template operator()<
          cuvs::neighbors::host_padded_dataset_view<T, int64_t>>();
      break;
    case serialized_kind::host_standard:
      fn.template operator()<
          cuvs::neighbors::host_standard_dataset_view<T, int64_t>>();
      break;
    case serialized_kind::none:
      fn.template operator()<
          cuvs::neighbors::device_padded_dataset_view<T, int64_t>>();
      break;
  }
}

template <typename T, cuvs::neighbors::ann_dataset_view ViewT>
void _deserialize(cuvsResources_t res, const char *filename,
                  cuvsCagraIndex_t output_index, DLDataType dtype,
                  bool include_dataset, cuvsDataset_t *out_dataset) {
  auto res_ptr = reinterpret_cast<raft::resources *>(res);
  using view_t = ViewT;
  using owner_dataset_t = cuvs::neighbors::owning_dataset_for_view_t<view_t>;
  using holder_t = cuvs_cagra_c_api_index_lifetime_holder<T, view_t>;

  auto holder = std::make_unique<holder_t>(
      cuvs::neighbors::cagra::index<T, uint32_t, view_t>(*res_ptr));
  std::unique_ptr<owner_dataset_t> dataset_owner{};
  cuvs::neighbors::cagra::deserialize(*res_ptr, std::string(filename),
                                      &holder->idx,
                                      include_dataset ? &dataset_owner : nullptr);

  if (include_dataset) {
    RAFT_EXPECTS(
        dataset_owner != nullptr ||
            holder->idx.graph_storage() ==
                cuvs::neighbors::cagra::graph_storage_kind::tiered,
        "cuvsCagraDeserializeGraphAndDataset: serialized index has no dataset");
  }

  std::unique_ptr<cuvsDataset> dataset_handle{};
  if (include_dataset && dataset_owner) {
    dataset_handle = std::make_unique<cuvsDataset>();
    dataset_handle->addr = reinterpret_cast<uintptr_t>(dataset_owner.get());
    dataset_handle->destroy_addr = &destroy_typed_addr<owner_dataset_t>;
    dataset_handle->dtype = dtype;
    dataset_handle->mem_type =
        cuvs::neighbors::is_device_dataset_view_v<view_t>
            ? CUVS_DATASET_MEM_TYPE_DEVICE
            : CUVS_DATASET_MEM_TYPE_HOST;
    dataset_handle->layout =
        cuvs::neighbors::is_padded_dataset_view_v<view_t>
            ? CUVS_DATASET_LAYOUT_PADDED
            : CUVS_DATASET_LAYOUT_STANDARD;
    dataset_handle->is_owning = true;
  }

  auto box = make_sg_cagra_c_api_index_box<T, view_t>(holder.get());
  auto old_addr = output_index->addr;
  output_index->addr = reinterpret_cast<uintptr_t>(box.release());
  output_index->dtype = dtype;
  holder.release();

  if (include_dataset && dataset_owner) {
    dataset_handle->addr = reinterpret_cast<uintptr_t>(dataset_owner.release());
    *out_dataset = dataset_handle.release();
  }
  destroy_sg_cagra_c_api_box(old_addr);
}

template <typename T>
void deserialize_tiered_pq(cuvsResources_t res, char const *filename,
                           cuvsCagraIndex_t output, DLDataType dtype) {
  using view_t = cuvs::neighbors::device_vpq_dataset_view<half, int64_t>;
  using holder_t = cuvs_cagra_c_api_index_lifetime_holder<T, view_t>;
  auto &resources = *reinterpret_cast<raft::resources *>(res);
  auto holder = std::make_unique<holder_t>(
      cuvs::neighbors::cagra::device_pq_index<T>(resources));
  cuvs::neighbors::cagra::deserialize(resources, std::string(filename),
                                      &holder->idx);
  auto box = make_sg_cagra_c_api_index_box<T, view_t>(holder.get());
  auto old_addr = output->addr;
  output->addr = reinterpret_cast<uintptr_t>(box.release());
  output->dtype = dtype;
  holder.release();
  destroy_sg_cagra_c_api_box(old_addr);
}

template <typename T>
void _serialize_to_hnswlib(cuvsResources_t res, const char *filename,
                           cuvsCagraIndex_t index) {
  auto res_ptr = reinterpret_cast<raft::resources *>(res);
  auto *box = reinterpret_cast<sg_cagra_c_api_index_box *>(index->addr);
  with_index_by_layout<T, uint32_t, true>(
      box, "cuvsCagraSerializeToHnswlib: null index handle",
      "cuvsCagraSerializeToHnswlib: host indices are allowed",
      [&](auto &idx) {
        using index_dataset_view_t = std::remove_cvref_t<decltype(idx.dataset())>;
        if constexpr (cuvs::neighbors::is_vpq_dataset_view_v<index_dataset_view_t> ||
                      cuvs::neighbors::is_bbq_dataset_view_v<index_dataset_view_t>) {
          RAFT_FAIL("cuvsCagraSerializeToHnswlib is not supported for quantized dataset layouts");
        } else {
          cuvs::neighbors::cagra::serialize_to_hnswlib(
              *res_ptr, std::string(filename), idx);
        }
      });
}
template <typename T>
void _merge(cuvsResources_t res,
            cuvsCagraIndexParams params,
            cuvsCagraIndex_t* indices,
            size_t num_indices,
            const cuvs::neighbors::cagra::merge_params& merge_params,
            cuvsDataset_t merged_dataset,
            cuvsCagraIndex_t output_index)
{
  auto res_ptr = reinterpret_cast<raft::resources*>(res);
  auto* first_box = reinterpret_cast<sg_cagra_c_api_index_box*>(indices[0]->addr);
  RAFT_EXPECTS(first_box != nullptr, "cuvsCagraMerge: null index handle");
  auto layout = first_box->layout;
  RAFT_EXPECTS(layout == sg_cagra_c_api_index_box::dataset_layout::device_padded ||
                 layout == sg_cagra_c_api_index_box::dataset_layout::device_standard,
               "cuvsCagraMerge: host indices are not mergeable; attach a device dataset to each "
               "host index first.");
  cuvs::neighbors::cagra::index_params params_cpp;

  params_cpp.metric =
    static_cast<cuvs::distance::DistanceType>((int)params.metric);
  params_cpp.intermediate_graph_degree =
    params.intermediate_graph_degree;
  params_cpp.graph_degree = params.graph_degree;
  params_cpp.variable_graph_degree_fraction = params.variable_graph_degree_fraction;
  params_cpp.guarantee_connectivity         = params.guarantee_connectivity;

  int64_t total_size = 0;
  int64_t dim        = 0;
  for (size_t i = 0; i < num_indices; ++i) {
    auto* box = reinterpret_cast<sg_cagra_c_api_index_box*>(indices[i]->addr);
    RAFT_EXPECTS(box != nullptr, "cuvsCagraMerge: null index handle");
    RAFT_EXPECTS(box->layout == layout,
                 "cuvsCagraMerge: all input indices must share the same dataset layout");
  }
  if (params.build_algo == cuvsCagraGraphBuildAlgo::IVF_PQ) {
    if (layout == sg_cagra_c_api_index_box::dataset_layout::device_padded) {
      compute_ivfpq_shape_from_indices<T, cuvs::neighbors::device_padded_dataset_view<T, int64_t>>(
        indices, num_indices, &total_size, &dim);
    } else {
      compute_ivfpq_shape_from_indices<T, cuvs::neighbors::device_standard_dataset_view<T, int64_t>>(
        indices, num_indices, &total_size, &dim);
    }
  }

  _set_graph_build_params(params_cpp.graph_build_params,
                          params,
                          params.build_algo,
                          total_size,
                          dim);
  if (layout == sg_cagra_c_api_index_box::dataset_layout::device_padded) {
    auto index_ptrs =
      convert_opaque_indices_to_concrete_types<T, cuvs::neighbors::device_padded_dataset_view<T, int64_t>>(
        indices, num_indices);
    merge_indices_for_layout<T, cuvs::neighbors::device_padded_dataset_view<T, int64_t>>(
      res_ptr, params_cpp, index_ptrs, merge_params, merged_dataset, output_index);
  } else {
    auto index_ptrs =
      convert_opaque_indices_to_concrete_types<T, cuvs::neighbors::device_standard_dataset_view<T, int64_t>>(
        indices, num_indices);
    merge_indices_for_layout<T, cuvs::neighbors::device_standard_dataset_view<T, int64_t>>(
      res_ptr, params_cpp, index_ptrs, merge_params, merged_dataset, output_index);
  }
}

/** Validate that every dataset handle in `datasets` is non-null, device-resident, and shares the
 *  same layout, which must be padded or standard. Returns that shared layout. */
static auto validate_datasets_for_concat(cuvsDataset_t* datasets,
                                         size_t num_datasets,
                                         const char* err_prefix)
  -> cuvsDatasetLayout_t
{
  RAFT_EXPECTS(datasets != nullptr && num_datasets > 0,
               "%s: datasets array cannot be null or empty", err_prefix);
  auto layout = datasets[0]->layout;
  RAFT_EXPECTS(layout == CUVS_DATASET_LAYOUT_PADDED || layout == CUVS_DATASET_LAYOUT_STANDARD,
               "%s: only padded and standard device datasets are supported", err_prefix);
  for (size_t i = 0; i < num_datasets; ++i) {
    RAFT_EXPECTS(datasets[i] != nullptr && datasets[i]->addr != 0,
                 "%s: null dataset handle", err_prefix);
    RAFT_EXPECTS(datasets[i]->layout == layout,
                 "%s: all datasets must share the same layout", err_prefix);
    RAFT_EXPECTS(datasets[i]->mem_type == CUVS_DATASET_MEM_TYPE_DEVICE,
                 "%s: only device datasets are supported", err_prefix);
  }
  return layout;
}

/** Bind a freshly built owning dataset to a new `cuvsDataset_t` handle. `layout` must match the
 *  concrete type of `OwnerT` (PADDED for `device_padded_dataset`, STANDARD for
 *  `device_standard_dataset`). */
template <typename OwnerT>
static void bind_concatenated_dataset(
  std::unique_ptr<OwnerT> owner,
  DLDataType dtype,
  cuvsDatasetLayout_t layout,
  cuvsDataset_t* output)
{
  auto* out         = new cuvsDataset{};
  out->addr         = reinterpret_cast<uintptr_t>(owner.release());
  out->destroy_addr = &destroy_typed_addr<OwnerT>;
  out->dtype        = dtype;
  out->mem_type     = CUVS_DATASET_MEM_TYPE_DEVICE;
  out->layout       = layout;
  out->is_owning    = true;
  *output           = out;
}

template <typename T>
void _concatenate_datasets(cuvsResources_t res,
                           cuvsDataset_t* datasets,
                           size_t num_datasets,
                           DLDataType dtype,
                           cuvsFilter filter,
                           cuvsDataset_t* merged_dataset)
{
  auto res_ptr = reinterpret_cast<raft::resources*>(res);
  auto layout =
    validate_datasets_for_concat(datasets, num_datasets, "cuvsConcatenateDatasets");

  // Type-tag dispatch: the null pointer carries OutputDatasetT to the lambda at compile time.
  auto compute = [&](auto const& dataset_views, cuvsDatasetLayout_t layout_enum,
                     auto* output_type_tag) {
    using OutputDatasetT = std::remove_pointer_t<decltype(output_type_tag)>;
    if (filter.type == NO_FILTER) {
      bind_concatenated_dataset(
        cuvs::neighbors::concatenate_datasets<T, OutputDatasetT>(*res_ptr, dataset_views),
        dtype,
        layout_enum,
        merged_dataset);
    } else {
      int64_t total_rows = 0;
      for (auto const& v : dataset_views) { total_rows += static_cast<int64_t>(v.n_rows()); }
      using filter_mdspan_type = raft::device_vector_view<std::uint32_t, int64_t, raft::row_major>;
      auto removed_tensor      = reinterpret_cast<DLManagedTensor*>(filter.addr);
      auto removed_indices     = cuvs::core::from_dlpack<filter_mdspan_type>(removed_tensor);
      cuvs::core::bitset_view<std::uint32_t, int64_t> bitset_view_obj(removed_indices, total_rows);
      cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> row_filter(bitset_view_obj);
      bind_concatenated_dataset(
        cuvs::neighbors::concatenate_datasets<T, OutputDatasetT>(
          *res_ptr, dataset_views, row_filter),
        dtype,
        layout_enum,
        merged_dataset);
    }
  };

  if (layout == CUVS_DATASET_LAYOUT_PADDED) {
    using OwnerT  = cuvs::neighbors::device_padded_dataset<T, int64_t>;
    using ViewT   = cuvs::neighbors::device_padded_dataset_view<T, int64_t>;
    using OutputT = OwnerT;
    std::vector<ViewT> views;
    views.reserve(num_datasets);
    for (size_t i = 0; i < num_datasets; ++i) {
      with_dataset_view<OwnerT, ViewT>(datasets[i], [&](auto const& v) { views.push_back(v); });
    }
    compute(views, CUVS_DATASET_LAYOUT_PADDED, (OutputT*)nullptr);
  } else {
    using OwnerT  = cuvs::neighbors::device_standard_dataset<T, int64_t>;
    using ViewT   = cuvs::neighbors::device_standard_dataset_view<T, int64_t>;
    using OutputT = OwnerT;
    std::vector<ViewT> views;
    views.reserve(num_datasets);
    for (size_t i = 0; i < num_datasets; ++i) {
      with_dataset_view<OwnerT, ViewT>(datasets[i], [&](auto const& v) { views.push_back(v); });
    }
    compute(views, CUVS_DATASET_LAYOUT_STANDARD, (OutputT*)nullptr);
  }
}

template <typename T, typename IdxT>
void get_dataset_dl_tensor_from_index(cuvsCagraIndex_t index, DLManagedTensor* dataset)
{
  auto* box = reinterpret_cast<sg_cagra_c_api_index_box*>(index->addr);
  with_index_by_layout<T, IdxT, true>(
    box,
    "cuvsCagraIndexGetDatasetAsDLTensor: null index handle",
    "cuvsCagraIndexGetDatasetAsDLTensor: host indices are allowed",
    [&](auto& idx) {
      using index_dataset_view_t = std::remove_cvref_t<decltype(idx.dataset())>;
      if constexpr (cuvs::neighbors::is_vpq_dataset_view_v<index_dataset_view_t> ||
                    cuvs::neighbors::is_bbq_dataset_view_v<index_dataset_view_t>) {
        RAFT_FAIL(
          "cuvsCagraIndexGetDatasetAsDLTensor does not expose quantized datasets as dense DLPack "
          "tensors");
      } else {
        cuvs::core::to_dlpack(cuvs::neighbors::dense_row_major_view(idx.dataset()), dataset);
      }
    });
}

template <typename T>
static void get_dataset_handle_from_index(cuvsCagraIndex_t index, cuvsDataset_t* dataset_out)
{
  auto* box = reinterpret_cast<sg_cagra_c_api_index_box*>(index->addr);
  RAFT_EXPECTS(box != nullptr, "cuvsCagraIndexGetDatasetHandle: null index handle");
  bool is_padded = box->layout == sg_cagra_c_api_index_box::dataset_layout::device_padded;
  RAFT_EXPECTS(is_padded || box->layout == sg_cagra_c_api_index_box::dataset_layout::device_standard,
               "cuvsCagraIndexGetDatasetHandle: only padded and standard device layouts are "
               "supported; host, VPQ, and BBQ indices are not supported");
  if (is_padded) {
    using IndexT = cuvs::neighbors::cagra::device_padded_index<T, uint32_t>;
    using ViewT  = cuvs::neighbors::device_padded_dataset_view<T, int64_t>;
    auto* idx        = reinterpret_cast<IndexT*>(box->index_ptr);
    auto* view_copy  = new ViewT(idx->dataset());
    auto* out        = new cuvsDataset{};
    out->addr        = reinterpret_cast<uintptr_t>(view_copy);
    out->destroy_addr = &destroy_typed_addr<ViewT>;
    out->dtype       = index->dtype;
    out->mem_type    = CUVS_DATASET_MEM_TYPE_DEVICE;
    out->layout      = CUVS_DATASET_LAYOUT_PADDED;
    out->is_owning   = false;
    *dataset_out     = out;
  } else {
    using IndexT = cuvs::neighbors::cagra::device_standard_index<T, uint32_t>;
    using ViewT  = cuvs::neighbors::device_standard_dataset_view<T, int64_t>;
    auto* idx        = reinterpret_cast<IndexT*>(box->index_ptr);
    auto* view_copy  = new ViewT(idx->dataset());
    auto* out        = new cuvsDataset{};
    out->addr        = reinterpret_cast<uintptr_t>(view_copy);
    out->destroy_addr = &destroy_typed_addr<ViewT>;
    out->dtype       = index->dtype;
    out->mem_type    = CUVS_DATASET_MEM_TYPE_DEVICE;
    out->layout      = CUVS_DATASET_LAYOUT_STANDARD;
    out->is_owning   = false;
    *dataset_out     = out;
  }
}

template <typename T, typename IdxT>
void get_graph_view(cuvsCagraIndex_t index, DLManagedTensor* graph)
{
  auto* box = reinterpret_cast<sg_cagra_c_api_index_box*>(index->addr);
  with_index_by_layout<T, IdxT, true>(
    box,
    "cuvsCagraIndexGetGraph: null index handle",
    "cuvsCagraIndexGetGraph: host indices are allowed",
    [&](auto& idx) { cuvs::core::to_dlpack(idx.graph(), graph); });
}

// Helper function to populate C IVF-PQ params from C++ params
static void _populate_c_ivf_pq_params(cuvsIvfPqParams* c_ivf_pq,
                                    const cuvs::neighbors::cagra::graph_build_params::ivf_pq_params& cpp_ivf_pq)
{
  // Populate the IVF-PQ build params
  auto& bp = cpp_ivf_pq.build_params;
  c_ivf_pq->ivf_pq_build_params->metric = static_cast<cuvsDistanceType>(bp.metric);
  c_ivf_pq->ivf_pq_build_params->metric_arg = bp.metric_arg;
  c_ivf_pq->ivf_pq_build_params->add_data_on_build = bp.add_data_on_build;
  c_ivf_pq->ivf_pq_build_params->n_lists = bp.n_lists;
  c_ivf_pq->ivf_pq_build_params->kmeans_n_iters = bp.kmeans_n_iters;
  c_ivf_pq->ivf_pq_build_params->kmeans_trainset_fraction = bp.kmeans_trainset_fraction;
  c_ivf_pq->ivf_pq_build_params->pq_bits = bp.pq_bits;
  c_ivf_pq->ivf_pq_build_params->pq_dim = bp.pq_dim;
  c_ivf_pq->ivf_pq_build_params->codebook_kind = static_cast<cuvsIvfPqCodebookGen>(bp.codebook_kind);
  c_ivf_pq->ivf_pq_build_params->force_random_rotation = bp.force_random_rotation;
  c_ivf_pq->ivf_pq_build_params->conservative_memory_allocation = bp.conservative_memory_allocation;
  c_ivf_pq->ivf_pq_build_params->max_train_points_per_pq_code = bp.max_train_points_per_pq_code;

  // Populate the IVF-PQ search params
  auto& sp = cpp_ivf_pq.search_params;
  c_ivf_pq->ivf_pq_search_params->n_probes = sp.n_probes;
  c_ivf_pq->ivf_pq_search_params->lut_dtype = sp.lut_dtype;
  c_ivf_pq->ivf_pq_search_params->internal_distance_dtype = sp.internal_distance_dtype;
  c_ivf_pq->ivf_pq_search_params->preferred_shmem_carveout = sp.preferred_shmem_carveout;

  c_ivf_pq->refinement_rate = cpp_ivf_pq.refinement_rate;
}

// Helper function to populate C struct from C++ index_params
static void _populate_cagra_index_params_from_cpp(cuvsCagraIndexParams_t c_params,
                                                 const cuvs::neighbors::cagra::index_params& cpp_params)
{
  c_params->metric = static_cast<cuvsDistanceType>(cpp_params.metric);
  c_params->intermediate_graph_degree = cpp_params.intermediate_graph_degree;
  c_params->graph_degree = cpp_params.graph_degree;
  c_params->variable_graph_degree_fraction = cpp_params.variable_graph_degree_fraction;
  c_params->guarantee_connectivity         = cpp_params.guarantee_connectivity;

  // Set build algo and parameters based on the variant
  if (std::holds_alternative<cuvs::neighbors::cagra::graph_build_params::nn_descent_params>(
        cpp_params.graph_build_params)) {
    c_params->build_algo = NN_DESCENT;
    auto nn_params =
      std::get<cuvs::neighbors::cagra::graph_build_params::nn_descent_params>(
        cpp_params.graph_build_params);
    c_params->nn_descent_niter = nn_params.max_iterations;
  } else if (std::holds_alternative<cuvs::neighbors::cagra::graph_build_params::ivf_pq_params>(
               cpp_params.graph_build_params)) {
    c_params->build_algo = IVF_PQ;
    auto ivf_pq_params =
      std::get<cuvs::neighbors::cagra::graph_build_params::ivf_pq_params>(
        cpp_params.graph_build_params);

    _populate_c_ivf_pq_params(static_cast<cuvsIvfPqParams*>(c_params->graph_build_params), ivf_pq_params);
  } else if (std::holds_alternative<cuvs::neighbors::cagra::graph_build_params::ace_params>(
               cpp_params.graph_build_params)) {
    c_params->build_algo = ACE;
    auto ace_params =
      std::get<cuvs::neighbors::cagra::graph_build_params::ace_params>(
        cpp_params.graph_build_params);
    cuvsAceParams* c_ace_params = new cuvsAceParams;
    c_ace_params->npartitions = ace_params.npartitions;
    c_ace_params->ef_construction = ace_params.ef_construction;
    c_ace_params->build_dir = ace_params.build_dir.empty() ? nullptr : strdup(ace_params.build_dir.c_str());
    c_ace_params->use_disk = ace_params.use_disk;
    c_params->graph_build_params = c_ace_params;
  }
}

}  // namespace

namespace cuvs::neighbors::cagra {
void convert_c_index_params(cuvsCagraIndexParams params,
                            int64_t n_rows,
                            int64_t dim,
                            cuvs::neighbors::cagra::index_params* out)
{
  out->metric                    = static_cast<cuvs::distance::DistanceType>((int)params.metric);
  out->intermediate_graph_degree = params.intermediate_graph_degree;
  out->graph_degree              = params.graph_degree;
  out->variable_graph_degree_fraction = params.variable_graph_degree_fraction;
  out->guarantee_connectivity         = params.guarantee_connectivity;
  RAFT_EXPECTS(params.graph_storage == CUVS_CAGRA_GRAPH_DEVICE ||
                   params.graph_storage == CUVS_CAGRA_GRAPH_TIERED,
               "Invalid CAGRA graph storage mode");
  out->graph_storage = static_cast<graph_storage_kind>(params.graph_storage);
  out->tiered.reset();
  if (out->graph_storage == graph_storage_kind::tiered) {
    out->tiered.emplace();
    out->tiered->device_graph_budget_bytes =
        params.tiered.device_graph_budget_bytes;
    out->tiered->node_per_cacheline = params.tiered.node_per_cacheline;
    out->tiered->grouping_enabled = params.tiered.grouping_enabled;
    out->tiered->n_groups = params.tiered.n_groups;
    out->tiered->n_bits = params.tiered.n_bits;
    out->tiered->balance_tolerance = params.tiered.balance_tolerance;
    out->tiered->training_rows = params.tiered.training_rows;
    out->tiered->assignment_batch_rows = params.tiered.assignment_batch_rows;
    out->tiered->kmeans_n_iters = params.tiered.kmeans_n_iters;
    out->tiered->validate = params.tiered.validate;
    out->tiered->num_seeds = params.tiered.num_seeds;
    out->tiered->seed_training_rows = params.tiered.seed_training_rows;
    out->tiered->seed = params.tiered.seed;
  }

  _set_graph_build_params(out->graph_build_params, params, params.build_algo, n_rows, dim);

}
void convert_c_search_params(cuvsCagraSearchParams params,
                             cuvs::neighbors::cagra::search_params* out)
{
  out->max_queries           = params.max_queries;
  out->itopk_size            = params.itopk_size;
  out->max_iterations        = params.max_iterations;
  out->algo                  = static_cast<cuvs::neighbors::cagra::search_algo>(params.algo);
  out->team_size             = params.team_size;
  out->search_width          = params.search_width;
  out->min_iterations        = params.min_iterations;
  out->thread_block_size     = params.thread_block_size;
  out->hashmap_mode          = static_cast<cuvs::neighbors::cagra::hash_mode>(params.hashmap_mode);
  out->hashmap_min_bitlen    = params.hashmap_min_bitlen;
  out->hashmap_max_fill_rate = params.hashmap_max_fill_rate;
  out->num_random_samplings  = params.num_random_samplings;
  out->rand_xor_mask         = params.rand_xor_mask;
  out->persistent            = params.persistent;
  out->persistent_lifetime   = params.persistent_lifetime;
  out->persistent_device_usage = params.persistent_device_usage;
  out->tiered.reset();
  if (params.use_tiered_params) {
    out->tiered.emplace();
    out->tiered->num_seeds = params.tiered.num_seeds;
    out->tiered->sync_window_scale = params.tiered.sync_window_scale;
    out->tiered->sync_drop_threshold = params.tiered.sync_drop_threshold;
    out->tiered->num_queues = params.tiered.num_queues;
    out->tiered->empty_pause = params.tiered.empty_pause;
    out->tiered->collect_statistics = params.tiered.collect_statistics;
    out->tiered->keep_pollers_running = params.tiered.keep_pollers_running;
  }
}

void* cagra_c_api_index_ptr(cuvsCagraIndex const* idx)
{
  // Matches `sg_cagra_c_api_index_box::index_ptr` (first member); keep in sync with that layout.
  if (idx == nullptr || idx->addr == 0) { return nullptr; }
  return *reinterpret_cast<void**>(idx->addr);
}

c_api_dataset_layout cagra_c_api_index_layout(cuvsCagraIndex const* idx)
{
  RAFT_EXPECTS(idx != nullptr && idx->addr != 0, "the CAGRA index handle is empty");
  return reinterpret_cast<sg_cagra_c_api_index_box*>(idx->addr)->layout;
}
}  // namespace cuvs::neighbors::cagra

extern "C" cuvsError_t cuvsCagraIndexCreate(cuvsCagraIndex_t* index)
{
  return cuvs::core::translate_exceptions([=] {
    *index = new cuvsCagraIndex{0, {}};
  });
}

extern "C" cuvsError_t cuvsCagraIndexDestroy(cuvsCagraIndex_t index_c_ptr)
{
  return cuvs::core::translate_exceptions([=] {
    destroy_sg_cagra_c_api_box(index_c_ptr->addr);
    delete index_c_ptr;
  });
}

extern "C" cuvsError_t cuvsCagraIndexGetDims(cuvsCagraIndex_t index, int64_t* dim)
{
  return cuvs::core::translate_exceptions([=] {
    auto* box = reinterpret_cast<sg_cagra_c_api_index_box*>(index->addr);
    with_index_by_layout<float, uint32_t, true>(
      box,
      "cuvsCagraIndexGetDims: null index handle",
      "cuvsCagraIndexGetDims: host indices are allowed",
      [&](auto& idx) { *dim = idx.dim(); });
  });
}

extern "C" cuvsError_t cuvsCagraIndexGetSize(cuvsCagraIndex_t index, int64_t* size)
{
  return cuvs::core::translate_exceptions([=] {
    auto* box = reinterpret_cast<sg_cagra_c_api_index_box*>(index->addr);
    with_index_by_layout<float, uint32_t, true>(
      box,
      "cuvsCagraIndexGetSize: null index handle",
      "cuvsCagraIndexGetSize: host indices are allowed",
      [&](auto& idx) { *size = idx.size(); });
  });
}

extern "C" cuvsError_t
cuvsCagraIndexGetGraphStorage(cuvsCagraIndex_t index,
                              cuvsCagraGraphStorage *storage) {
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(index && index->addr && storage,
                 "cuvsCagraIndexGetGraphStorage: null argument");
    auto *box = reinterpret_cast<sg_cagra_c_api_index_box *>(index->addr);
    dispatch_serialized_dtype(index->dtype, [&]<typename T>() {
      with_index_by_layout<T, uint32_t, true>(
          box, "null index", "", [&](auto const &idx) {
            *storage = static_cast<cuvsCagraGraphStorage>(idx.graph_storage());
          });
    });
  });
}

extern "C" cuvsError_t cuvsCagraIndexGetGraphDegree(cuvsCagraIndex_t index, int64_t* graph_degree)
{
  return cuvs::core::translate_exceptions([=] {
    auto* box = reinterpret_cast<sg_cagra_c_api_index_box*>(index->addr);
    with_index_by_layout<float, uint32_t, true>(
      box,
      "cuvsCagraIndexGetGraphDegree: null index handle",
      "cuvsCagraIndexGetGraphDegree: host indices are allowed",
      [&](auto& idx) { *graph_degree = idx.graph_degree(); });
  });
}

extern "C" cuvsError_t cuvsCagraIndexGetDatasetAsDLTensor(cuvsCagraIndex_t index,
                                                          DLManagedTensor* dataset)
{
  return cuvs::core::translate_exceptions([=] {
    if (index->dtype.code == kDLFloat && index->dtype.bits == 32) {
      get_dataset_dl_tensor_from_index<float, uint32_t>(index, dataset);
    } else if (index->dtype.code == kDLFloat && index->dtype.bits == 16) {
      get_dataset_dl_tensor_from_index<half, uint32_t>(index, dataset);
    } else if (index->dtype.code == kDLInt && index->dtype.bits == 8) {
      get_dataset_dl_tensor_from_index<int8_t, uint32_t>(index, dataset);
    } else if (index->dtype.code == kDLUInt && index->dtype.bits == 8) {
      get_dataset_dl_tensor_from_index<uint8_t, uint32_t>(index, dataset);
    } else {
      RAFT_FAIL("Unsupported index dtype: %d and bits: %d", index->dtype.code, index->dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsCagraIndexGetDatasetHandle(cuvsCagraIndex_t index,
                                                      cuvsDataset_t* dataset_out)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(index != nullptr && index->addr != 0,
                 "cuvsCagraIndexGetDatasetHandle: index must be built (non-null)");
    RAFT_EXPECTS(dataset_out != nullptr, "dataset_out must not be null");
    auto dtype = index->dtype;
    if (dtype.code == kDLFloat && dtype.bits == 32) {
      get_dataset_handle_from_index<float>(index, dataset_out);
    } else if (dtype.code == kDLFloat && dtype.bits == 16) {
      get_dataset_handle_from_index<half>(index, dataset_out);
    } else if (dtype.code == kDLInt && dtype.bits == 8) {
      get_dataset_handle_from_index<int8_t>(index, dataset_out);
    } else if (dtype.code == kDLUInt && dtype.bits == 8) {
      get_dataset_handle_from_index<uint8_t>(index, dataset_out);
    } else {
      RAFT_FAIL("Unsupported index data type: code=%d, bits=%d", dtype.code, dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsCagraIndexGetGraph(cuvsCagraIndex_t index, DLManagedTensor* graph)
{
  return cuvs::core::translate_exceptions([=] {
    if (index->dtype.code == kDLFloat && index->dtype.bits == 32) {
      get_graph_view<float, uint32_t>(index, graph);
    } else if (index->dtype.code == kDLFloat && index->dtype.bits == 16) {
      get_graph_view<half, uint32_t>(index, graph);
    } else if (index->dtype.code == kDLInt && index->dtype.bits == 8) {
      get_graph_view<int8_t, uint32_t>(index, graph);
    } else if (index->dtype.code == kDLUInt && index->dtype.bits == 8) {
      get_graph_view<uint8_t, uint32_t>(index, graph);
    } else {
      RAFT_FAIL("Unsupported index dtype: %d and bits: %d", index->dtype.code, index->dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsDatasetCreate(cuvsDataset_t* dataset)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(dataset != nullptr, "cuvsDatasetCreate: output handle must not be null");
    *dataset = new cuvsDataset{0,
                               nullptr,
                               DLDataType{},
                               CUVS_DATASET_MEM_TYPE_DEVICE,
                               CUVS_DATASET_LAYOUT_STANDARD,
                               true};
  });
}

extern "C" cuvsError_t cuvsDatasetMakePadded(cuvsResources_t res,
                                             DLManagedTensor* dataset_tensor,
                                             cuvsDatasetMemType_t target_mem_type,
                                             cuvsDataset_t* padded_dataset)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(dataset_tensor != nullptr, "cuvsDatasetMakePadded: null input tensor");
    RAFT_EXPECTS(padded_dataset != nullptr, "cuvsDatasetMakePadded: null output dataset");
    *padded_dataset = nullptr;
    auto dataset  = dataset_tensor->dl_tensor;
    auto* res_ptr = reinterpret_cast<raft::resources*>(res);
    auto make_typed = [&]<typename T>() {
      switch (target_mem_type) {
        case CUVS_DATASET_MEM_TYPE_DEVICE:
          make_device_padded_dataset<T>(res_ptr, dataset_tensor, padded_dataset);
          break;
        case CUVS_DATASET_MEM_TYPE_HOST:
          make_host_padded_dataset<T>(res_ptr, dataset_tensor, padded_dataset);
          break;
        default: RAFT_FAIL("cuvsDatasetMakePadded: invalid target memory type");
      }
    };

    if (dataset.dtype.code == kDLFloat && dataset.dtype.bits == 32) {
      make_typed.template operator()<float>();
    } else if (dataset.dtype.code == kDLFloat && dataset.dtype.bits == 16) {
      make_typed.template operator()<half>();
    } else if (dataset.dtype.code == kDLInt && dataset.dtype.bits == 8) {
      make_typed.template operator()<int8_t>();
    } else if (dataset.dtype.code == kDLUInt && dataset.dtype.bits == 8) {
      make_typed.template operator()<uint8_t>();
    } else {
      RAFT_FAIL("Unsupported dataset DLtensor dtype: %d and bits: %d",
                dataset.dtype.code,
                dataset.dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsDatasetMakePaddedView(cuvsResources_t res,
                                                 DLManagedTensor* dataset_tensor,
                                                 cuvsDataset_t* padded_dataset)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(dataset_tensor != nullptr, "cuvsDatasetMakePaddedView: null input tensor");
    RAFT_EXPECTS(padded_dataset != nullptr, "cuvsDatasetMakePaddedView: null output view");
    *padded_dataset = nullptr;
    auto dataset  = dataset_tensor->dl_tensor;
    auto* res_ptr = reinterpret_cast<raft::resources*>(res);
    auto make_typed = [&]<typename T>() {
      if (cuvs::core::is_dlpack_device_compatible(dataset)) {
        make_device_padded_dataset_view<T>(res_ptr, dataset_tensor, padded_dataset);
      } else if (cuvs::core::is_dlpack_host_compatible(dataset)) {
        make_host_padded_dataset_view<T>(res_ptr, dataset_tensor, padded_dataset);
      } else {
        RAFT_FAIL("cuvsDatasetMakePaddedView: unsupported tensor memory type");
      }
    };

    if (dataset.dtype.code == kDLFloat && dataset.dtype.bits == 32) {
      make_typed.template operator()<float>();
    } else if (dataset.dtype.code == kDLFloat && dataset.dtype.bits == 16) {
      make_typed.template operator()<half>();
    } else if (dataset.dtype.code == kDLInt && dataset.dtype.bits == 8) {
      make_typed.template operator()<int8_t>();
    } else if (dataset.dtype.code == kDLUInt && dataset.dtype.bits == 8) {
      make_typed.template operator()<uint8_t>();
    } else {
      RAFT_FAIL("Unsupported dataset DLtensor dtype: %d and bits: %d",
                dataset.dtype.code,
                dataset.dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsDatasetDestroy(cuvsDataset_t dataset)
{
  return cuvs::core::translate_exceptions([=] {
    if (dataset == nullptr) { return; }
    if (dataset->destroy_addr != nullptr && dataset->addr != 0) {
      dataset->destroy_addr(reinterpret_cast<void*>(dataset->addr));
    }
    delete dataset;
  });
}

extern "C" cuvsError_t cuvsDatasetGetMemType(cuvsDataset_t dataset, cuvsDatasetMemType_t* mem_type)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(dataset != nullptr, "cuvsDatasetGetMemType: null dataset");
    RAFT_EXPECTS(mem_type != nullptr, "cuvsDatasetGetMemType: null output");
    *mem_type = dataset->mem_type;
  });
}

extern "C" cuvsError_t cuvsDatasetGetLayout(cuvsDataset_t dataset, cuvsDatasetLayout_t* layout)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(dataset != nullptr, "cuvsDatasetGetLayout: null dataset");
    RAFT_EXPECTS(layout != nullptr, "cuvsDatasetGetLayout: null output");
    *layout = dataset->layout;
  });
}

extern "C" cuvsError_t cuvsDatasetGetIsOwning(cuvsDataset_t dataset, bool* is_owning)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(dataset != nullptr, "cuvsDatasetGetIsOwning: null dataset");
    RAFT_EXPECTS(is_owning != nullptr, "cuvsDatasetGetIsOwning: null output");
    *is_owning = dataset->is_owning;
  });
}

extern "C" cuvsError_t cuvsDatasetGetDtype(cuvsDataset_t dataset, DLDataType* dtype)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(dataset != nullptr, "cuvsDatasetGetDtype: null dataset");
    RAFT_EXPECTS(dtype != nullptr, "cuvsDatasetGetDtype: null output");
    *dtype = dataset->dtype;
  });
}

extern "C" cuvsError_t cuvsDatasetMakeStandardView(cuvsResources_t res,
                                                   DLManagedTensor* dataset_tensor,
                                                   cuvsDataset_t* standard_dataset)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(dataset_tensor != nullptr, "cuvsDatasetMakeStandardView: null input tensor");
    RAFT_EXPECTS(standard_dataset != nullptr, "cuvsDatasetMakeStandardView: null output view");
    *standard_dataset = nullptr;
    auto dataset  = dataset_tensor->dl_tensor;
    auto* res_ptr = reinterpret_cast<raft::resources*>(res);
    auto make_typed = [&]<typename T>() {
      if (cuvs::core::is_dlpack_device_compatible(dataset)) {
        make_device_standard_dataset_view<T>(res_ptr, dataset_tensor, standard_dataset);
      } else if (cuvs::core::is_dlpack_host_compatible(dataset)) {
        make_host_standard_dataset_view<T>(res_ptr, dataset_tensor, standard_dataset);
      } else {
        RAFT_FAIL("cuvsDatasetMakeStandardView: unsupported tensor memory type");
      }
    };

    if (dataset.dtype.code == kDLFloat && dataset.dtype.bits == 32) {
      make_typed.template operator()<float>();
    } else if (dataset.dtype.code == kDLFloat && dataset.dtype.bits == 16) {
      make_typed.template operator()<half>();
    } else if (dataset.dtype.code == kDLInt && dataset.dtype.bits == 8) {
      make_typed.template operator()<int8_t>();
    } else if (dataset.dtype.code == kDLUInt && dataset.dtype.bits == 8) {
      make_typed.template operator()<uint8_t>();
    } else {
      RAFT_FAIL("Unsupported dataset DLtensor dtype: %d and bits: %d",
                dataset.dtype.code,
                dataset.dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsDatasetMakeBbqView(cuvsResources_t res,
                                              cuvsBbqQuantizer_t* quantizers,
                                              size_t num_quantizers,
                                              cuvsDataset_t* dataset)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(dataset != nullptr, "cuvsDatasetMakeBbqView: null output dataset");
    RAFT_EXPECTS(res != 0, "cuvsDatasetMakeBbqView: null resources handle");
    auto const& res_ref = *reinterpret_cast<raft::resources*>(res);
    *dataset = nullptr;
    RAFT_EXPECTS(quantizers != nullptr, "cuvsDatasetMakeBbqView: null quantizer array");
    RAFT_EXPECTS(num_quantizers == 1 || num_quantizers == 2,
                 "cuvsDatasetMakeBbqView: expected one or two quantizers");
    RAFT_EXPECTS(quantizers[0] != nullptr && quantizers[0]->addr != 0,
                 "cuvsDatasetMakeBbqView: first quantizer has null storage");

    auto dtype = quantizers[0]->dtype;
    for (size_t i = 1; i < num_quantizers; ++i) {
      RAFT_EXPECTS(quantizers[i] != nullptr && quantizers[i]->addr != 0,
                   "cuvsDatasetMakeBbqView: quantizer %zu has null storage",
                   i);
      RAFT_EXPECTS(quantizers[i]->dtype.code == dtype.code &&
                     quantizers[i]->dtype.bits == dtype.bits &&
                     quantizers[i]->dtype.lanes == dtype.lanes,
                   "cuvsDatasetMakeBbqView: all quantizers must use the same dtype");
    }
    if (dtype.code == kDLFloat && dtype.bits == 32) {
      make_and_bind_bbq_dataset<float>(res_ref, quantizers, num_quantizers, dtype, dataset);
    } else if (dtype.code == kDLFloat && dtype.bits == 16) {
      make_and_bind_bbq_dataset<half>(res_ref, quantizers, num_quantizers, dtype, dataset);
    } else if (dtype.code == kDLInt && dtype.bits == 8) {
      make_and_bind_bbq_dataset<int8_t>(res_ref, quantizers, num_quantizers, dtype, dataset);
    } else if (dtype.code == kDLUInt && dtype.bits == 8) {
      make_and_bind_bbq_dataset<uint8_t>(res_ref, quantizers, num_quantizers, dtype, dataset);
    } else {
      RAFT_FAIL("cuvsDatasetMakeBbqView: unsupported centroid dtype: code=%d, bits=%d",
                dtype.code,
                dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsDatasetMakePQ(cuvsResources_t res,
                                         cuvsPqParams_t params,
                                         cuvsDataset_t dataset,
                                         cuvsDatasetMemType_t target_mem_type,
                                         cuvsDataset_t* pq_dataset)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(params != nullptr, "cuvsDatasetMakePQ: null compression params");
    RAFT_EXPECTS(dataset != nullptr && dataset->addr != 0,
                 "cuvsDatasetMakePQ: null source dataset");
    RAFT_EXPECTS(pq_dataset != nullptr, "cuvsDatasetMakePQ: null output dataset");
    *pq_dataset = nullptr;
    RAFT_EXPECTS(target_mem_type == CUVS_DATASET_MEM_TYPE_DEVICE,
                 "cuvsDatasetMakePQ currently supports only device output");
    auto* res_ptr = reinterpret_cast<raft::resources*>(res);
    std::unique_ptr<device_vpq_owner_t> owner;
    if (dataset->dtype.code == kDLFloat && dataset->dtype.bits == 32) {
      owner = make_device_pq_dataset<float>(res_ptr, *params, dataset);
    } else if (dataset->dtype.code == kDLFloat && dataset->dtype.bits == 16) {
      owner = make_device_pq_dataset<half>(res_ptr, *params, dataset);
    } else if (dataset->dtype.code == kDLInt && dataset->dtype.bits == 8) {
      owner = make_device_pq_dataset<int8_t>(res_ptr, *params, dataset);
    } else if (dataset->dtype.code == kDLUInt && dataset->dtype.bits == 8) {
      owner = make_device_pq_dataset<uint8_t>(res_ptr, *params, dataset);
    } else {
      RAFT_FAIL("cuvsDatasetMakePQ: unsupported source dtype: code=%d, bits=%d",
                dataset->dtype.code,
                dataset->dtype.bits);
    }
    bind_vpq_owner_to_dataset(std::move(owner), pq_dataset);
  });
}

static cuvsError_t dispatch_update_dataset(cuvsResources_t res,
                                           cuvsDataset_t dataset,
                                           cuvsCagraIndex_t index)
{
  return cuvs::core::translate_exceptions([=] {
    auto* res_ptr = reinterpret_cast<raft::resources*>(res);
    RAFT_EXPECTS(index != nullptr, "cuvsCagraUpdateDataset: null index handle");
    RAFT_EXPECTS(dataset != nullptr, "cuvsCagraUpdateDataset: null dataset view");
    RAFT_EXPECTS(dataset->layout == CUVS_DATASET_LAYOUT_PADDED ||
                   dataset->layout == CUVS_DATASET_LAYOUT_PQ,
                 "cuvsCagraUpdateDataset: dataset layout must be PADDED or PQ");
    RAFT_EXPECTS(index->dtype.code == dataset->dtype.code &&
                   index->dtype.bits == dataset->dtype.bits,
                 "cuvsCagraUpdateDataset: dtype mismatch between index and dataset");
    if (index->dtype.code == kDLFloat && index->dtype.bits == 32) {
      update_dataset<float>(res_ptr, dataset, index);
    } else if (index->dtype.code == kDLFloat && index->dtype.bits == 16) {
      update_dataset<half>(res_ptr, dataset, index);
    } else if (index->dtype.code == kDLInt && index->dtype.bits == 8) {
      update_dataset<int8_t>(res_ptr, dataset, index);
    } else if (index->dtype.code == kDLUInt && index->dtype.bits == 8) {
      update_dataset<uint8_t>(res_ptr, dataset, index);
    } else {
      RAFT_FAIL("Unsupported index dtype: %d and bits: %d", index->dtype.code, index->dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsCagraUpdateDataset(cuvsResources_t res,
                                              cuvsDataset_t dataset,
                                              cuvsCagraIndex_t index)
{
  auto status = cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(index != nullptr, "cuvsCagraUpdateDataset: null index handle");
    RAFT_EXPECTS(index->addr != 0, "cuvsCagraUpdateDataset: null index storage");
    RAFT_EXPECTS(dataset != nullptr, "cuvsCagraUpdateDataset: null dataset view");
    RAFT_EXPECTS(dataset->addr != 0, "cuvsCagraUpdateDataset: null dataset view storage");
    RAFT_EXPECTS(dataset->mem_type == CUVS_DATASET_MEM_TYPE_DEVICE &&
                   (dataset->layout == CUVS_DATASET_LAYOUT_PADDED ||
                    dataset->layout == CUVS_DATASET_LAYOUT_PQ),
                 "cuvsCagraUpdateDataset: dataset must be device padded or device PQ");
    RAFT_EXPECTS(index->dtype.code == dataset->dtype.code &&
                   index->dtype.bits == dataset->dtype.bits,
                 "cuvsCagraUpdateDataset: dtype mismatch between index and dataset");
  });
  if (status != CUVS_SUCCESS) { return status; }
  return dispatch_update_dataset(res, dataset, index);
}

/**
 * Build from an already-constructed C++ dataset view. `DatasetViewT` selects the
 * `cuvs::neighbors::cagra::build` overload, and therefore the resulting index type.
 */
template <typename T, cuvs::neighbors::ann_dataset_view DatasetViewT>
static void build_index_from_dataset_view(raft::resources* res_ptr,
                                          cuvsCagraIndexParams_t params,
                                          DatasetViewT const& ds_view,
                                          cuvsCagraIndex_t index)
{
  auto index_params = cuvs::neighbors::cagra::index_params();
  convert_c_index_params(*params,
                         static_cast<int64_t>(ds_view.n_rows()),
                         static_cast<int64_t>(ds_view.dim()),
                         &index_params);
  auto cpp_index = cuvs::neighbors::cagra::build(*res_ptr, index_params, ds_view);
  auto* raw      = new decltype(cpp_index)(std::move(cpp_index));
  wrap_CPP_index_in_lifetime_holder_and_bind_to_C_index<T, DatasetViewT>(index, index->dtype, raw);
}

/** Build from the one or two BBQ datasets a `CUVS_DATASET_LAYOUT_BBQ` handle refers to. */
template <typename T>
static void build_index_from_bbq_datasets(raft::resources* res_ptr,
                                          cuvsCagraIndexParams_t params,
                                          bbq_dataset_view_pair_t<T> const& datasets,
                                          cuvsCagraIndex_t index)
{
  using dataset_view_t = cuvs::neighbors::device_bbq_dataset_view<T, int64_t>;
  auto index_params    = cuvs::neighbors::cagra::index_params();
  convert_c_index_params(*params,
                         static_cast<int64_t>(datasets.document.n_rows()),
                         static_cast<int64_t>(datasets.document.dim()),
                         &index_params);
  auto cpp_index =
    cuvs::neighbors::cagra::build(*res_ptr, index_params, datasets.document, datasets.query);
  auto* raw = new decltype(cpp_index)(std::move(cpp_index));
  wrap_CPP_index_in_lifetime_holder_and_bind_to_C_index<T, dataset_view_t>(
    index, index->dtype, raw);
}

/**
 * Build through the C++ overload matching the memory space and layout the caller's dataset view
 * handle was constructed with.
 */
template <typename T>
static void build_dispatch_on_mem_type_and_layout(raft::resources* res_ptr,
                                                  cuvsCagraIndexParams_t params,
                                                  cuvsDataset_t dataset,
                                                  cuvsCagraIndex_t index)
{
  if (dataset->layout == CUVS_DATASET_LAYOUT_BBQ) {
    RAFT_EXPECTS(dataset->mem_type == CUVS_DATASET_MEM_TYPE_DEVICE,
                 "cuvsCagraBuild: BBQ dataset must be device-resident");
    using owner_t = cuvs::neighbors::device_bbq_dataset<T, int64_t>;
    using view_t  = bbq_dataset_view_pair_t<T>;
    with_dataset_view<owner_t, view_t>(dataset, [&](auto const& view) {
      if constexpr (std::is_same_v<std::decay_t<decltype(view)>, view_t>) {
        build_index_from_bbq_datasets<T>(res_ptr, params, view, index);
      } else {
        build_index_from_dataset_view<T>(res_ptr, params, view, index);
      }
    });
    return;
  }

  auto const is_padded = dataset->layout == CUVS_DATASET_LAYOUT_PADDED;

  if (dataset->mem_type == CUVS_DATASET_MEM_TYPE_DEVICE) {
    if (is_padded) {
      using owner_t = cuvs::neighbors::device_padded_dataset<T, int64_t>;
      using view_t = cuvs::neighbors::device_padded_dataset_view<T, int64_t>;
      with_dataset_view<owner_t, view_t>(dataset, [&](auto const& view) {
        build_index_from_dataset_view<T>(res_ptr, params, view, index);
      });
    } else {
      using owner_t = cuvs::neighbors::device_standard_dataset<T, int64_t>;
      using view_t = cuvs::neighbors::device_standard_dataset_view<T, int64_t>;
      with_dataset_view<owner_t, view_t>(dataset, [&](auto const& view) {
        build_index_from_dataset_view<T>(res_ptr, params, view, index);
      });
    }
  } else if (dataset->mem_type == CUVS_DATASET_MEM_TYPE_HOST) {
    if (is_padded) {
      using owner_t = cuvs::neighbors::host_padded_dataset<T, int64_t>;
      using view_t = cuvs::neighbors::host_padded_dataset_view<T, int64_t>;
      with_dataset_view<owner_t, view_t>(dataset, [&](auto const& view) {
        build_index_from_dataset_view<T>(res_ptr, params, view, index);
      });
    } else {
      using owner_t = cuvs::neighbors::host_standard_dataset<T, int64_t>;
      using view_t = cuvs::neighbors::host_standard_dataset_view<T, int64_t>;
      with_dataset_view<owner_t, view_t>(dataset, [&](auto const& view) {
        build_index_from_dataset_view<T>(res_ptr, params, view, index);
      });
    }
  } else {
    RAFT_FAIL("cuvsCagraBuild: invalid dataset memory type");
  }
}

extern "C" cuvsError_t cuvsCagraBuild(cuvsResources_t res,
                                      cuvsCagraIndexParams_t params,
                                      cuvsDataset_t dataset,
                                      cuvsCagraIndex_t index)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(dataset != nullptr, "cuvsCagraBuild: null dataset view");
    RAFT_EXPECTS(dataset->addr != 0, "cuvsCagraBuild: null dataset view storage");
    RAFT_EXPECTS(params != nullptr, "cuvsCagraBuild: null index params");
    RAFT_EXPECTS(index != nullptr, "cuvsCagraBuild: null index handle");

    auto* res_ptr    = reinterpret_cast<raft::resources*>(res);
    auto const dtype = dataset->dtype;

    destroy_sg_cagra_c_api_box(index->addr);
    index->addr  = 0;
    index->dtype = dtype;

    if (dataset->layout == CUVS_DATASET_LAYOUT_PQ) {
      RAFT_EXPECTS(dataset->mem_type == CUVS_DATASET_MEM_TYPE_DEVICE,
                   "cuvsCagraBuild: VPQ dataset must be device-resident");
      RAFT_EXPECTS(dtype.code == kDLFloat && dtype.bits == 32,
                   "cuvsCagraBuild: VPQ dataset query dtype must be float32");
      with_dataset_view<device_vpq_owner_t, device_vpq_view_t>(dataset, [&](auto const& view) {
        build_index_from_dataset_view<float>(res_ptr, params, view, index);
      });
    } else if (dtype.code == kDLFloat && dtype.bits == 32) {
      build_dispatch_on_mem_type_and_layout<float>(res_ptr, params, dataset, index);
    } else if (dtype.code == kDLFloat && dtype.bits == 16) {
      build_dispatch_on_mem_type_and_layout<half>(res_ptr, params, dataset, index);
    } else if (dtype.code == kDLInt && dtype.bits == 8) {
      build_dispatch_on_mem_type_and_layout<int8_t>(res_ptr, params, dataset, index);
    } else if (dtype.code == kDLUInt && dtype.bits == 8) {
      build_dispatch_on_mem_type_and_layout<uint8_t>(res_ptr, params, dataset, index);
    } else {
      RAFT_FAIL(
        "cuvsCagraBuild: unsupported dataset dtype: code=%d, bits=%d", dtype.code, dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsCagraBuildCompressed(cuvsResources_t res,
                                                cuvsCagraIndexParams_t params,
                                                cuvsPqParams_t compression,
                                                cuvsDataset_t dataset,
                                                cuvsCagraIndex_t index) {
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(res && params && compression && dataset && dataset->addr &&
                     index,
                 "cuvsCagraBuildCompressed: null argument");
    RAFT_EXPECTS(dataset->mem_type == CUVS_DATASET_MEM_TYPE_HOST &&
                     dataset->layout == CUVS_DATASET_LAYOUT_STANDARD,
                 "Compressed tiered build requires host standard vectors");
#ifdef CUVS_ENABLE_FLOWANN_BUILD
    auto *resources = reinterpret_cast<raft::resources *>(res);
    dispatch_serialized_dtype(dataset->dtype, [&]<typename T>() {
      using view_t = cuvs::neighbors::host_standard_dataset_view<T, int64_t>;
      using owner_t = cuvs::neighbors::host_standard_dataset<T, int64_t>;
      using output_view_t =
          cuvs::neighbors::device_vpq_dataset_view<half, int64_t>;
      with_dataset_view<owner_t, view_t>(dataset, [&](auto const &view) {
        cuvs::neighbors::cagra::index_params cpp_params;
        convert_c_index_params(*params, view.n_rows(), view.dim(), &cpp_params);
        auto result = cuvs::neighbors::cagra::build(
            *resources, cpp_params, make_cpp_vpq_params(*compression), view);
        using holder_t =
            cuvs_cagra_c_api_index_lifetime_holder<T, output_view_t>;
        auto holder = std::make_unique<holder_t>(std::move(result));
        auto box =
            make_sg_cagra_c_api_index_box<T, output_view_t>(holder.get());
        auto old_addr = index->addr;
        index->addr = reinterpret_cast<uintptr_t>(box.release());
        index->dtype = dataset->dtype;
        holder.release();
        destroy_sg_cagra_c_api_box(old_addr);
      });
    });
#else
    RAFT_FAIL("Tiered building is disabled in this cuVS library");
#endif
  });
}

extern "C" cuvsError_t cuvsCagraIndexFromArgs(cuvsResources_t res,
                                              cuvsDistanceType metric,
                                              DLManagedTensor* graph_tensor,
                                              DLManagedTensor* dataset_tensor,
                                              cuvsCagraIndex_t index)
{
  return cuvs::core::translate_exceptions([=] {
    auto dataset = dataset_tensor->dl_tensor;
    destroy_sg_cagra_c_api_box(index->addr);
    index->addr         = 0;
    index->dtype        = dataset.dtype;
    if (dataset.dtype.code == kDLFloat && dataset.dtype.bits == 32) {
      _from_args<float>(res, metric, graph_tensor, dataset_tensor, index);
    } else if (dataset.dtype.code == kDLFloat && dataset.dtype.bits == 16) {
      _from_args<half>(res, metric, graph_tensor, dataset_tensor, index);
    } else if (dataset.dtype.code == kDLInt && dataset.dtype.bits == 8) {
      _from_args<int8_t>(res, metric, graph_tensor, dataset_tensor, index);
    } else if (dataset.dtype.code == kDLUInt && dataset.dtype.bits == 8) {
      _from_args<uint8_t>(res, metric, graph_tensor, dataset_tensor, index);
    } else {
      RAFT_FAIL("Unsupported dataset DLtensor dtype: %d and bits: %d",
                dataset.dtype.code,
                dataset.dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsCagraExtend(cuvsResources_t res,
                                       cuvsCagraExtendParams_t params,
                                       cuvsDataset_t extended_dataset,
                                       int64_t new_start_row,
                                       cuvsCagraIndex_t index_c_ptr)
{
  return cuvs::core::translate_exceptions([=] {
    auto index   = *index_c_ptr;
    RAFT_EXPECTS(extended_dataset != nullptr, "cuvsCagraExtend: null extended dataset view");
    RAFT_EXPECTS(extended_dataset->dtype.code == index.dtype.code &&
                   extended_dataset->dtype.bits == index.dtype.bits,
                 "cuvsCagraExtend: dtype mismatch between index and extended dataset");

    if ((index.dtype.code == kDLFloat) && (index.dtype.bits == 32)) {
      _extend<float>(res, *params, index, extended_dataset, new_start_row);
    } else if (index.dtype.code == kDLFloat && index.dtype.bits == 16) {
      _extend<half>(res, *params, index, extended_dataset, new_start_row);
    } else if (index.dtype.code == kDLInt && index.dtype.bits == 8) {
      _extend<int8_t>(res, *params, index, extended_dataset, new_start_row);
    } else if (index.dtype.code == kDLUInt && index.dtype.bits == 8) {
      _extend<uint8_t>(res, *params, index, extended_dataset, new_start_row);
    } else {
      RAFT_FAIL("Unsupported dataset DLtensor dtype: %d and bits: %d",
                index.dtype.code,
                index.dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsCagraSearch(cuvsResources_t res,
                                       cuvsCagraSearchParams_t params,
                                       cuvsCagraIndex_t index_c_ptr,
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

    // NB: the dtype of neighbors is checked later in _search function
    RAFT_EXPECTS(distances.dtype.code == kDLFloat && distances.dtype.bits == 32,
                 "distances should be of type float32");

    auto index = *index_c_ptr;
    auto* box  = reinterpret_cast<sg_cagra_c_api_index_box*>(index.addr);
    RAFT_EXPECTS(box != nullptr, "cuvsCagraSearch: null index handle");
    RAFT_EXPECTS(box->layout != sg_cagra_c_api_index_box::dataset_layout::device_bbq,
                 "cuvsCagraSearch: attach a device padded or PQ dataset to the BBQ-built index "
                 "with cuvsCagraUpdateDataset before searching");
    RAFT_EXPECTS(box->layout == sg_cagra_c_api_index_box::dataset_layout::device_padded ||
                   box->layout == sg_cagra_c_api_index_box::dataset_layout::device_vpq,
                 "cuvsCagraSearch: index must be device-padded or VPQ. For standard indices, call "
                 "cuvsCagraUpdateDataset first.");
    RAFT_EXPECTS(queries.dtype.code == index.dtype.code && queries.dtype.bits == index.dtype.bits,
                 "type mismatch between index and queries");

    if (queries.dtype.code == kDLFloat && queries.dtype.bits == 32) {
      _search<float>(
        res, *params, index, queries_tensor, neighbors_tensor, distances_tensor, filter);
    } else if (queries.dtype.code == kDLFloat && queries.dtype.bits == 16) {
      _search<half>(
        res, *params, index, queries_tensor, neighbors_tensor, distances_tensor, filter);
    } else if (queries.dtype.code == kDLInt && queries.dtype.bits == 8) {
      _search<int8_t>(
        res, *params, index, queries_tensor, neighbors_tensor, distances_tensor, filter);
    } else if (queries.dtype.code == kDLUInt && queries.dtype.bits == 8) {
      _search<uint8_t>(
        res, *params, index, queries_tensor, neighbors_tensor, distances_tensor, filter);
    } else {
      RAFT_FAIL("Unsupported queries DLtensor dtype: %d and bits: %d",
                queries.dtype.code,
                queries.dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsCagraSearchMultiPartition(cuvsResources_t res,
                                                     cuvsCagraSearchParams_t params,
                                                     uint32_t num_partitions,
                                                     cuvsCagraIndex_t* indices,
                                                     DLManagedTensor* queries,
                                                     DLManagedTensor* partition_ids,
                                                     DLManagedTensor* neighbors,
                                                     DLManagedTensor* distances,
                                                     cuvsFilter* filters)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(num_partitions > 0, "num_partitions must be > 0");
    RAFT_EXPECTS(indices != nullptr && queries != nullptr && partition_ids != nullptr &&
                   neighbors != nullptr && distances != nullptr,
                 "All pointer arguments must be non-null");

    // Every partition index must be present, built, and share one dtype; the search dispatches on
    // that common dtype. The queries dtype is validated against T inside from_dlpack.
    RAFT_EXPECTS(indices[0] != nullptr, "Index at position 0 is null");
    auto index_dtype = indices[0]->dtype;
    for (uint32_t i = 0; i < num_partitions; i++) {
      RAFT_EXPECTS(indices[i] != nullptr && indices[i]->addr != 0,
                   "Index at position %u is null or not built", i);
      RAFT_EXPECTS(
        indices[i]->dtype.code == index_dtype.code && indices[i]->dtype.bits == index_dtype.bits,
        "All partition indices must share the same dtype; position %u differs from position 0", i);
    }

    if (index_dtype.code == kDLFloat && index_dtype.bits == 32) {
      _search_multi_partition<float>(
        res, *params, num_partitions, indices, queries, partition_ids, neighbors, distances, filters);
    } else if (index_dtype.code == kDLFloat && index_dtype.bits == 16) {
      _search_multi_partition<half>(
        res, *params, num_partitions, indices, queries, partition_ids, neighbors, distances, filters);
    } else if (index_dtype.code == kDLInt && index_dtype.bits == 8) {
      _search_multi_partition<int8_t>(
        res, *params, num_partitions, indices, queries, partition_ids, neighbors, distances, filters);
    } else if (index_dtype.code == kDLUInt && index_dtype.bits == 8) {
      _search_multi_partition<uint8_t>(
        res, *params, num_partitions, indices, queries, partition_ids, neighbors, distances, filters);
    } else {
      RAFT_FAIL("Unsupported multi-partition index DLtensor dtype: %d and bits: %d",
                index_dtype.code,
                index_dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsCagraMerge(cuvsResources_t res,
                                         cuvsCagraIndexParams_t params,
                                         cuvsCagraIndex_t* indices,
                                         size_t num_indices,
                                         cuvsDataset_t merged_dataset,
                                         cuvsCagraIndex_t output_index)
{
  return cuvsCagraMergeWithParams(
    res, params, nullptr, indices, num_indices, merged_dataset, output_index);
}

extern "C" cuvsError_t cuvsCagraMergeWithParams(cuvsResources_t res,
                                                   cuvsCagraIndexParams_t params,
                                                   cuvsCagraMergeParams_t merge_params,
                                                   cuvsCagraIndex_t* indices,
                                                   size_t num_indices,
                                                   cuvsDataset_t merged_dataset,
                                                   cuvsCagraIndex_t output_index)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(indices != nullptr && num_indices > 0, "indices array cannot be null or empty");
    RAFT_EXPECTS(params != nullptr, "params cannot be null");
    RAFT_EXPECTS(indices[0] != nullptr && indices[0]->addr != 0,
                 "All input indices must be built (non-empty)");

    auto merge_params_cpp = cuvs::neighbors::cagra::merge_params{};
    if (merge_params != nullptr) {
      RAFT_EXPECTS(merge_params->algo >= CUVS_CAGRA_MERGE_AUTO &&
                     merge_params->algo <= CUVS_CAGRA_MERGE_REBUILD,
                   "Unsupported CAGRA merge algorithm");
      merge_params_cpp = {
        .algo = static_cast<cuvs::neighbors::cagra::merge_algo>(merge_params->algo),
        .levels = merge_params->levels,
        .root_fanout = merge_params->root_fanout,
        .lower_fanout = merge_params->lower_fanout,
        .leader_fraction = merge_params->leader_fraction,
        .max_leaders = merge_params->max_leaders,
        .leaf_size = merge_params->leaf_size,
        .leaf_degree = merge_params->leaf_degree};
    }
    auto dtype = (*indices[0]).dtype;
    for (size_t i = 1; i < num_indices; ++i) {
      RAFT_EXPECTS(indices[i] != nullptr && indices[i]->addr != 0,
                   "All input indices must be built (non-empty)");
      RAFT_EXPECTS((*indices[i]).dtype.code == dtype.code && (*indices[i]).dtype.bits == dtype.bits,
                   "All input indices must have the same data type");
    }
    RAFT_EXPECTS(output_index != nullptr, "Output index pointer must not be null");
    RAFT_EXPECTS(merged_dataset != nullptr, "Merged dataset handle must not be null");
    RAFT_EXPECTS(merged_dataset->addr != 0,
                 "merged_dataset must already contain the caller-concatenated dataset");
    RAFT_EXPECTS(merged_dataset->dtype.code == dtype.code &&
                   merged_dataset->dtype.bits == dtype.bits,
                 "cuvsCagraMerge: merged_dataset dtype (code=%d, bits=%d) does not match the "
                 "input indices dtype (code=%d, bits=%d)",
                 merged_dataset->dtype.code,
                 (int)merged_dataset->dtype.bits,
                 dtype.code,
                 (int)dtype.bits);
    output_index->dtype = dtype;  // output index type matches inputs
    destroy_sg_cagra_c_api_box(output_index->addr);
    output_index->addr = 0;
    // Dispatch based on data type
    if (dtype.code == kDLFloat && dtype.bits == 32) {
      _merge<float>(
        res, *params, indices, num_indices, merge_params_cpp, merged_dataset, output_index);
    } else if (dtype.code == kDLFloat && dtype.bits == 16) {
      _merge<half>(
        res, *params, indices, num_indices, merge_params_cpp, merged_dataset, output_index);
    } else if (dtype.code == kDLInt && dtype.bits == 8) {
      _merge<int8_t>(
        res, *params, indices, num_indices, merge_params_cpp, merged_dataset, output_index);
    } else if (dtype.code == kDLUInt && dtype.bits == 8) {
      _merge<uint8_t>(
        res, *params, indices, num_indices, merge_params_cpp, merged_dataset, output_index);
    } else {
      RAFT_FAIL("Unsupported index data type: code=%d, bits=%d", dtype.code, dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsConcatenateDatasets(cuvsResources_t res,
                                                    cuvsDataset_t* datasets,
                                                    size_t num_datasets,
                                                    cuvsFilter filter,
                                                    cuvsDataset_t* merged_dataset)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(datasets != nullptr && num_datasets > 0,
                 "datasets array cannot be null or empty");
    RAFT_EXPECTS(datasets[0] != nullptr && datasets[0]->addr != 0,
                 "All input datasets must be non-null");
    RAFT_EXPECTS(merged_dataset != nullptr, "merged_dataset output pointer must not be null");

    RAFT_EXPECTS(filter.type == NO_FILTER || filter.type == BITSET,
                 "cuvsConcatenateDatasets: only NO_FILTER and BITSET filters are supported");
    auto dtype = datasets[0]->dtype;
    for (size_t i = 1; i < num_datasets; ++i) {
      RAFT_EXPECTS(datasets[i] != nullptr && datasets[i]->addr != 0,
                   "All input datasets must be non-null");
      RAFT_EXPECTS(datasets[i]->dtype.code == dtype.code && datasets[i]->dtype.bits == dtype.bits,
                   "All input datasets must have the same data type");
    }
    if (dtype.code == kDLFloat && dtype.bits == 32) {
      _concatenate_datasets<float>(res, datasets, num_datasets, dtype, filter, merged_dataset);
    } else if (dtype.code == kDLFloat && dtype.bits == 16) {
      _concatenate_datasets<half>(res, datasets, num_datasets, dtype, filter, merged_dataset);
    } else if (dtype.code == kDLInt && dtype.bits == 8) {
      _concatenate_datasets<int8_t>(res, datasets, num_datasets, dtype, filter, merged_dataset);
    } else if (dtype.code == kDLUInt && dtype.bits == 8) {
      _concatenate_datasets<uint8_t>(res, datasets, num_datasets, dtype, filter, merged_dataset);
    } else {
      RAFT_FAIL("Unsupported dataset data type: code=%d, bits=%d", dtype.code, dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsCagraIndexParamsCreate(cuvsCagraIndexParams_t* params)
{
  return cuvs::core::translate_exceptions([=] {
    *params                       = new cuvsCagraIndexParams{.metric                    = L2Expanded,
                                                             .intermediate_graph_degree = 128,
                                                             .graph_degree              = 64,
                                                             .build_algo                = IVF_PQ,
                                                             .nn_descent_niter          = 20,
                                                             .graph_build_params        = nullptr,
                                                             .variable_graph_degree_fraction = 1.0,
                                                             .guarantee_connectivity         = false};
    (*params)->graph_build_params = new cuvsIvfPqParams{nullptr, nullptr, 1};
    auto const defaults = cuvs::neighbors::cagra::tiered_graph_params{};
    (*params)->tiered.device_graph_budget_bytes =
        defaults.device_graph_budget_bytes;
    (*params)->tiered.node_per_cacheline = defaults.node_per_cacheline;
    (*params)->tiered.grouping_enabled = defaults.grouping_enabled;
    (*params)->tiered.n_groups = defaults.n_groups;
    (*params)->tiered.n_bits = defaults.n_bits;
    (*params)->tiered.balance_tolerance = defaults.balance_tolerance;
    (*params)->tiered.training_rows = defaults.training_rows;
    (*params)->tiered.assignment_batch_rows = defaults.assignment_batch_rows;
    (*params)->tiered.kmeans_n_iters = defaults.kmeans_n_iters;
    (*params)->tiered.validate = defaults.validate;
    (*params)->tiered.num_seeds = defaults.num_seeds;
    (*params)->tiered.seed_training_rows = defaults.seed_training_rows;
    (*params)->tiered.seed = defaults.seed;

  });
}

extern "C" cuvsError_t cuvsCagraIndexParamsDestroy(cuvsCagraIndexParams_t params)
{
  return cuvs::core::translate_exceptions([=] {
    // Delete graph_build_params based on the build algorithm type
    if (params->graph_build_params != nullptr) {
      switch (params->build_algo) {
      case cuvsCagraGraphBuildAlgo::IVF_PQ:
        delete static_cast<cuvsIvfPqParams *>(params->graph_build_params);
        break;
      case cuvsCagraGraphBuildAlgo::ACE: {
        auto ace_params = static_cast<cuvsAceParams *>(params->graph_build_params);
        // Free the allocated build directory string
        if (ace_params->build_dir) { free(const_cast<char*>(ace_params->build_dir)); }
        delete ace_params;
        break;
      }
      case cuvsCagraGraphBuildAlgo::AUTO_SELECT:
      case cuvsCagraGraphBuildAlgo::NN_DESCENT:
      case cuvsCagraGraphBuildAlgo::ITERATIVE_CAGRA_SEARCH:
        // These algorithms don't have separate parameter structs
        break;
      }
    }
    delete params;
  });
}

extern "C" cuvsError_t cuvsCagraMergeParamsCreate(cuvsCagraMergeParams_t* params)
{
  return cuvs::core::translate_exceptions([=] {
    auto defaults = cuvs::neighbors::cagra::merge_params{};
    *params       = new cuvsCagraMergeParams{.algo            = CUVS_CAGRA_MERGE_AUTO,
                                             .levels          = defaults.levels,
                                             .root_fanout     = defaults.root_fanout,
                                             .lower_fanout    = defaults.lower_fanout,
                                             .leader_fraction = defaults.leader_fraction,
                                             .max_leaders     = defaults.max_leaders,
                                             .leaf_size       = defaults.leaf_size,
                                             .leaf_degree     = defaults.leaf_degree};
  });
}

extern "C" cuvsError_t cuvsCagraMergeParamsDestroy(cuvsCagraMergeParams_t params)
{
  return cuvs::core::translate_exceptions([=] { delete params; });
}

extern "C" cuvsError_t cuvsCagraCompressionParamsCreate(cuvsCagraCompressionParams_t* params)
{
  return cuvs::core::translate_exceptions([=] {
    auto ps = cuvs::neighbors::vpq_params();
    *params =
      new cuvsCagraCompressionParams{.pq_bits                     = ps.pq_bits,
                                     .pq_dim                      = ps.pq_dim,
                                     .vq_n_centers                = ps.vq_n_centers,
                                     .kmeans_n_iters              = ps.kmeans_n_iters,
                                     .vq_kmeans_trainset_fraction = ps.vq_kmeans_trainset_fraction,
                                     .pq_kmeans_trainset_fraction = ps.pq_kmeans_trainset_fraction};
  });
}

extern "C" cuvsError_t cuvsCagraCompressionParamsDestroy(cuvsCagraCompressionParams_t params)
{
  return cuvs::core::translate_exceptions([=] { delete params; });
}

extern "C" cuvsError_t cuvsPqParamsCreate(cuvsPqParams_t* params)
{
  return cuvsCagraCompressionParamsCreate(params);
}

extern "C" cuvsError_t cuvsPqParamsDestroy(cuvsPqParams_t params)
{
  return cuvsCagraCompressionParamsDestroy(params);
}

extern "C" cuvsError_t cuvsAceParamsCreate(cuvsAceParams_t* params)
{
  return cuvs::core::translate_exceptions([=] {
    auto ps = cuvs::neighbors::cagra::graph_build_params::ace_params();

    // Allocate and copy the build directory string
    const char* build_dir = strdup(ps.build_dir.c_str());

    *params = new cuvsAceParams{.npartitions         = ps.npartitions,
                                .ef_construction     = ps.ef_construction,
                                .build_dir           = build_dir,
                                .use_disk            = ps.use_disk,
                                .max_host_memory_gb  = ps.max_host_memory_gb,
                                .max_gpu_memory_gb   = ps.max_gpu_memory_gb};
  });
}

extern "C" cuvsError_t cuvsAceParamsDestroy(cuvsAceParams_t params)
{
  return cuvs::core::translate_exceptions([=] {
    if (params) {
      // Free the allocated build directory string
      if (params->build_dir) { free(const_cast<char*>(params->build_dir)); }
      delete params;
    }
  });
}

extern "C" cuvsError_t cuvsCagraIndexParamsFromHnswParams(cuvsCagraIndexParams_t params,
                                                           int64_t n_rows,
                                                           int64_t dim,
                                                           int M,
                                                           int ef_construction,
                                                           enum cuvsCagraHnswHeuristicType heuristic,
                                                           cuvsDistanceType metric)
{
  return cuvs::core::translate_exceptions([=] {
    auto cpp_metric = static_cast<cuvs::distance::DistanceType>((int)metric);
    auto cpp_heuristic = static_cast<cuvs::neighbors::cagra::hnsw_heuristic_type>((int)heuristic);
    auto cpp_params = cuvs::neighbors::cagra::index_params::from_hnsw_params(
      raft::matrix_extent<int64_t>(n_rows, dim), M, ef_construction, cpp_heuristic, cpp_metric);

    _populate_cagra_index_params_from_cpp(params, cpp_params);
  });
}

extern "C" cuvsError_t cuvsCagraIndexParamsFromDataset(cuvsCagraIndexParams_t params,
                                                       int64_t n_rows,
                                                       int64_t dim,
                                                       size_t graph_degree,
                                                       cuvsDistanceType metric,
                                                       size_t build_quality)
{
  return cuvs::core::translate_exceptions([=] {
    auto cpp_metric = static_cast<cuvs::distance::DistanceType>((int)metric);
    auto cpp_params = cuvs::neighbors::cagra::index_params::from_dataset(
      raft::matrix_extent<int64_t>(n_rows, dim), graph_degree, cpp_metric, build_quality);

    _populate_cagra_index_params_from_cpp(params, cpp_params);
  });
}

extern "C" cuvsError_t cuvsCagraExtendParamsCreate(cuvsCagraExtendParams_t* params)
{
  return cuvs::core::translate_exceptions(
    [=] { *params = new cuvsCagraExtendParams{.max_chunk_size = 0}; });
}

extern "C" cuvsError_t cuvsCagraExtendParamsDestroy(cuvsCagraExtendParams_t params)
{
  return cuvs::core::translate_exceptions([=] { delete params; });
}

extern "C" cuvsError_t cuvsCagraSearchParamsCreate(cuvsCagraSearchParams_t* params)
{
  return cuvs::core::translate_exceptions([=] {
    *params = new cuvsCagraSearchParams{
      .itopk_size              = 64,
      .search_width            = 1,
      .hashmap_max_fill_rate   = 0.5,
      .num_random_samplings    = 1,
      .rand_xor_mask           = 0x128394,
      .persistent              = false,
      .persistent_lifetime     = 2,
      .persistent_device_usage = 1.0,
    };
    auto const defaults = cuvs::neighbors::cagra::tiered_search_params{};
    (*params)->tiered.num_seeds = defaults.num_seeds;
    (*params)->tiered.sync_window_scale = defaults.sync_window_scale;
    (*params)->tiered.sync_drop_threshold = defaults.sync_drop_threshold;
    (*params)->tiered.num_queues = defaults.num_queues;
    (*params)->tiered.empty_pause = defaults.empty_pause;
    (*params)->tiered.collect_statistics = defaults.collect_statistics;
    (*params)->tiered.keep_pollers_running = defaults.keep_pollers_running;

  });
}

extern "C" cuvsError_t cuvsCagraSearchParamsDestroy(cuvsCagraSearchParams_t params)
{
  return cuvs::core::translate_exceptions([=] { delete params; });
}

extern "C" cuvsError_t cuvsCagraDeserializeGraph(cuvsResources_t res,
                                                 const char *filename,
                                                 cuvsCagraIndex_t index) {
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(res != 0, "cuvsCagraDeserializeGraph: null resources handle");
    RAFT_EXPECTS(filename != nullptr,
                 "cuvsCagraDeserializeGraph: null filename");
    RAFT_EXPECTS(index != nullptr,
                 "cuvsCagraDeserializeGraph: null index handle");
    auto const header = read_serialized_header(res, filename);
    dispatch_serialized_dtype(header.dtype, [&]<typename T>() {
      if (header.tiered_pq) {
        deserialize_tiered_pq<T>(res, filename, index, header.dtype);
        return;
      }
      using view_t = cuvs::neighbors::device_padded_dataset_view<T, int64_t>;
      _deserialize<T, view_t>(
          res, filename, index, header.dtype, false, nullptr);
    });
  });
}

extern "C" cuvsError_t
cuvsCagraDeserializeGraphAndDataset(cuvsResources_t res, const char *filename,
                                    cuvsCagraIndex_t index,
                                    cuvsDataset_t *out_dataset) {
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(res != 0,
                 "cuvsCagraDeserializeGraphAndDataset: null resources handle");
    RAFT_EXPECTS(filename != nullptr,
                 "cuvsCagraDeserializeGraphAndDataset: null filename");
    RAFT_EXPECTS(index != nullptr,
                 "cuvsCagraDeserializeGraphAndDataset: null index handle");
    RAFT_EXPECTS(
        out_dataset != nullptr,
        "cuvsCagraDeserializeGraphAndDataset: null output dataset pointer");
    RAFT_EXPECTS(*out_dataset == nullptr,
                 "cuvsCagraDeserializeGraphAndDataset: output dataset handle "
                 "must be null");
    auto const header = read_serialized_header(res, filename);
    dispatch_serialized_dtype(header.dtype, [&]<typename T>() {
      if (header.tiered_pq) {
        deserialize_tiered_pq<T>(res, filename, index, header.dtype);
        return;
      }
      dispatch_serialized_dataset_kind<T>(header.dataset_kind, [&]<typename ViewT>() {
        _deserialize<T, ViewT>(
            res, filename, index, header.dtype, true, out_dataset);
      });
    });
  });
}

extern "C" cuvsError_t cuvsCagraSerializeGraph(cuvsResources_t res,
                                               const char *filename,
                                               cuvsCagraIndex_t index) {
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(res != 0, "cuvsCagraSerializeGraph: null resources handle");
    RAFT_EXPECTS(filename != nullptr, "cuvsCagraSerializeGraph: null filename");
    RAFT_EXPECTS(index != nullptr,
                 "cuvsCagraSerializeGraph: null index handle");
    dispatch_serialized_dtype(index->dtype, [&]<typename T>() {
      _serialize<T>(res, filename, index, false);
    });
  });
}

extern "C" cuvsError_t
cuvsCagraSerializeGraphAndDataset(cuvsResources_t res, const char *filename,
                                  cuvsCagraIndex_t index) {
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(res != 0,
                 "cuvsCagraSerializeGraphAndDataset: null resources handle");
    RAFT_EXPECTS(filename != nullptr,
                 "cuvsCagraSerializeGraphAndDataset: null filename");
    RAFT_EXPECTS(index != nullptr,
                 "cuvsCagraSerializeGraphAndDataset: null index handle");
    dispatch_serialized_dtype(index->dtype, [&]<typename T>() {
      _serialize<T>(res, filename, index, true);
    });
  });
}

extern "C" cuvsError_t cuvsCagraSerializeToHnswlib(cuvsResources_t res,
                                                   const char* filename,
                                                   cuvsCagraIndex_t index)
{
  return cuvs::core::translate_exceptions([=] {
    if (index->dtype.code == kDLFloat && index->dtype.bits == 32) {
      _serialize_to_hnswlib<float>(res, filename, index);
    } else if (index->dtype.code == kDLFloat && index->dtype.bits == 16) {
      _serialize_to_hnswlib<half>(res, filename, index);
    } else if (index->dtype.code == kDLInt && index->dtype.bits == 8) {
      _serialize_to_hnswlib<int8_t>(res, filename, index);
    } else if (index->dtype.code == kDLUInt && index->dtype.bits == 8) {
      _serialize_to_hnswlib<uint8_t>(res, filename, index);
    } else {
      RAFT_FAIL("Unsupported index dtype: %d and bits: %d", index->dtype.code, index->dtype.bits);
    }
  });
}
