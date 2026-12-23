/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/preprocessing/quantize/bbq.h>
#include <cuvs/core/dataset/bbq.hpp>
#include <cuvs/preprocessing/quantize/bbq.hpp>

#include "../../core/dataset_handle.hpp"
#include "../../core/exceptions.hpp"
#include "../../core/interop.hpp"

#include <raft/core/copy.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/interruptible.hpp>
#include <raft/core/mdspan_types.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/cudart_utils.hpp>

#include <cuda/stream_ref>

#include <cuda_fp16.h>
#include <dlpack/dlpack.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

using cuvs::core::c_api::bbq_dataset_view_pair_t;
using cuvs::core::c_api::destroy_typed_addr;

namespace {

/**
 * What a quantizer view handle refers to: the caller's rows, encoded in one layout, read as a BBQ
 * dataset; `cuvsDatasetMakeBbqView` pairs two of them for an asymmetric distance.
 */
template <typename T>
using quantizer_view_handle_t = typename cuvs::device_bbq_dataset<T, int64_t>::const_view_type;

template <typename T>
void destroy_quantizer_view(void* ptr)
{
  std::unique_ptr<quantizer_view_handle_t<T>> view{
    reinterpret_cast<quantizer_view_handle_t<T>*>(ptr)};
  RAFT_CUDA_TRY_NO_THROW(
    cudaFree(const_cast<float*>(view->manifest_view().centroid_norm_sq.data_handle())));
}

auto to_cpp_layout(cuvsBbqCodeLayout_t layout)
  -> cuvs::preprocessing::quantize::bbq::bbq_code_layout
{
  using layout_t = cuvs::preprocessing::quantize::bbq::bbq_code_layout;
  switch (layout) {
    case CUVS_BBQ_CODE_LAYOUT_PACKED_1B: return layout_t::packed_1b;
    case CUVS_BBQ_CODE_LAYOUT_TRANSPOSED_2B: return layout_t::transposed_2b;
    case CUVS_BBQ_CODE_LAYOUT_TRANSPOSED_4B: return layout_t::transposed_4b;
    case CUVS_BBQ_CODE_LAYOUT_PACKED_4B: return layout_t::packed_4b;
    case CUVS_BBQ_CODE_LAYOUT_PACKED_7B: return layout_t::packed_7b;
    case CUVS_BBQ_CODE_LAYOUT_PACKED_8B: return layout_t::packed_8b;
  }
  RAFT_FAIL("Invalid BBQ code layout %d", static_cast<int>(layout));
}

template <typename T>
void destroy_owned(void* ptr)
{
  delete reinterpret_cast<T*>(ptr);
}

auto to_cpp_params(cuvsBbqQuantizerParams const& params)
  -> cuvs::preprocessing::quantize::bbq::params
{
  return cuvs::preprocessing::quantize::bbq::params{
    to_cpp_layout(params.layout),
    static_cast<cuvs::distance::DistanceType>(params.metric),
    params.lambda,
    params.iters};
}

auto float_dataset_from_dlpack(DLManagedTensor* dataset_tensor, const char* caller)
  -> raft::device_matrix_view<const float, int64_t, raft::row_major>
{
  RAFT_EXPECTS(dataset_tensor != nullptr, "%s: null dataset", caller);
  const auto& dataset = dataset_tensor->dl_tensor;
  RAFT_EXPECTS(dataset.dtype.code == kDLFloat && dataset.dtype.bits == 32,
               "%s: unsupported dataset dtype: code=%d, bits=%d",
               caller,
               dataset.dtype.code,
               dataset.dtype.bits);
  RAFT_EXPECTS(cuvs::core::is_dlpack_device_compatible(dataset),
               "%s: dataset must be accessible on device memory",
               caller);
  return cuvs::core::from_dlpack<raft::device_matrix_view<const float, int64_t, raft::row_major>>(
    dataset_tensor);
}

/** Centroid of a quantizer from cuvsBbqQuantizerBuild, or of a float32 quantizer view. */
auto get_cpp_centroid_view(cuvsBbqQuantizer_t quantizer)
  -> cuvs::preprocessing::quantize::bbq::quantizer_view<const float>
{
  RAFT_EXPECTS(quantizer != nullptr && quantizer->addr != 0,
               "cuvsBbqQuantizerTransform: null quantizer");
  RAFT_EXPECTS(quantizer->dtype.code == kDLFloat && quantizer->dtype.bits == 32,
               "cuvsBbqQuantizerTransform: unsupported centroid dtype: code=%d, bits=%d",
               quantizer->dtype.code,
               quantizer->dtype.bits);
  if (quantizer->is_owning) {
    return std::as_const(*reinterpret_cast<cuvs::preprocessing::quantize::bbq::quantizer<float>*>(
                           quantizer->addr))
      .view();
  }
  return reinterpret_cast<quantizer_view_handle_t<float>*>(quantizer->addr)->manifest_view();
}

template <typename T>
auto make_cpp_quantizer_view(
  DLManagedTensor* codes_tensor,
  DLManagedTensor* lower_intervals_tensor,
  DLManagedTensor* upper_intervals_tensor,
  DLManagedTensor* additional_corrections_tensor,
  DLManagedTensor* quantized_component_sums_tensor,
  DLManagedTensor* centroid_tensor,
  DLManagedTensor* dequant_delta_tensor,
  DLManagedTensor* dequant_sum_delta_tensor,
  DLManagedTensor* row_norm_tensor,
  cuvsBbqCodeLayout_t c_layout,
  cuvsDistanceType metric,
  raft::device_scalar_view<const float, int64_t> centroid_norm_sq)
  -> quantizer_view_handle_t<T>
{
  using view_t          = quantizer_view_handle_t<T>;
  using codes_view_t    = raft::device_matrix_view<const uint8_t, int64_t>;
  using float_view_t    = raft::device_vector_view<const float, int64_t>;
  using int_view_t      = raft::device_vector_view<const int32_t, int64_t>;
  using centroid_view_t = raft::device_vector_view<const T, int64_t>;

  auto codes       = cuvs::core::from_dlpack<codes_view_t>(codes_tensor);
  auto lower       = cuvs::core::from_dlpack<float_view_t>(lower_intervals_tensor);
  auto upper       = cuvs::core::from_dlpack<float_view_t>(upper_intervals_tensor);
  auto corrections = cuvs::core::from_dlpack<float_view_t>(additional_corrections_tensor);
  auto sums        = cuvs::core::from_dlpack<int_view_t>(quantized_component_sums_tensor);
  auto centroid    = cuvs::core::from_dlpack<centroid_view_t>(centroid_tensor);
  auto delta       = cuvs::core::from_dlpack<float_view_t>(dequant_delta_tensor);
  auto sum_delta   = cuvs::core::from_dlpack<float_view_t>(dequant_sum_delta_tensor);
  auto row_norm    = cuvs::core::from_dlpack<float_view_t>(row_norm_tensor);
  auto layout      = to_cpp_layout(c_layout);

  const auto n_rows = codes.extent(0);
  const auto dim    = static_cast<uint32_t>(centroid.extent(0));
  RAFT_EXPECTS(n_rows > 0 && dim > 0, "cuvsBbqQuantizerCreateView: quantizer must not be empty");
  RAFT_EXPECTS(
    codes.extent(1) ==
      static_cast<int64_t>(cuvs::preprocessing::quantize::bbq::get_encoded_row_length(dim, layout)),
    "cuvsBbqQuantizerCreateView: code row length does not match the dimension and layout");
  RAFT_EXPECTS(
    lower.extent(0) == n_rows && upper.extent(0) == n_rows && corrections.extent(0) == n_rows &&
      sums.extent(0) == n_rows && delta.extent(0) == n_rows && sum_delta.extent(0) == n_rows &&
      row_norm.extent(0) == n_rows,
    "cuvsBbqQuantizerCreateView: every correction vector must contain one value per row");

  return view_t{
    typename view_t::data_view_type{
      codes, lower, upper, corrections, sums, delta, sum_delta, row_norm},
    typename view_t::manifest_view_type{
      centroid, centroid_norm_sq, layout, static_cast<cuvs::distance::DistanceType>(metric)}};
}

template <typename T>
void make_and_bind_quantizer_view(
  cuvsBbqQuantizer_t* output,
  DLDataType dtype,
  DLManagedTensor* codes,
  DLManagedTensor* lower_intervals,
  DLManagedTensor* upper_intervals,
  DLManagedTensor* additional_corrections,
  DLManagedTensor* quantized_component_sums,
  DLManagedTensor* centroid,
  DLManagedTensor* dequant_delta,
  DLManagedTensor* dequant_sum_delta,
  DLManagedTensor* row_norm,
  cuvsBbqCodeLayout_t layout,
  cuvsDistanceType metric,
  float centroid_norm_sq)
{
  // The norm arrives by value, transfer it to device memory
  float* device_norm_sq = nullptr;
  RAFT_CUDA_TRY(cudaMalloc(&device_norm_sq, sizeof(float)));
  try {
    // The C API doesn't take a stream, so construct one to copy the norm to device memory
    // This is a temporary workaround until the C API takes a stream.
    const cuda::stream_ref stream{cudaStream_t{}};
    raft::copy(device_norm_sq, &centroid_norm_sq, 1, stream);
    raft::interruptible::synchronize(stream);

    auto view = std::make_unique<quantizer_view_handle_t<T>>(make_cpp_quantizer_view<T>(
      codes,
      lower_intervals,
      upper_intervals,
      additional_corrections,
      quantized_component_sums,
      centroid,
      dequant_delta,
      dequant_sum_delta,
      row_norm,
      layout,
      metric,
      raft::make_device_scalar_view<const float, int64_t>(device_norm_sq)));

    auto handle          = std::make_unique<cuvsBbqQuantizer>();
    handle->addr         = reinterpret_cast<uintptr_t>(view.release());
    handle->destroy_addr = &destroy_quantizer_view<T>;
    handle->dtype        = dtype;
    handle->is_owning    = false;
    *output              = handle.release();
  } catch (...) {
    RAFT_CUDA_TRY_NO_THROW(cudaFree(device_norm_sq));
    throw;
  }
}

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
  -> cuvs::device_bbq_dataset_view<T, int64_t>
{
  RAFT_EXPECTS(quantizer != nullptr, "cuvsDatasetMakeBbqView: quantizer is null");
  RAFT_EXPECTS(quantizer->addr != 0, "cuvsDatasetMakeBbqView: null quantizer storage");
  RAFT_EXPECTS(!quantizer->is_owning,
               "cuvsDatasetMakeBbqView: a quantizer from cuvsBbqQuantizerBuild holds no encoded "
               "rows; encode a dataset with cuvsBbqQuantizerTransform instead");
  return *reinterpret_cast<cuvs::device_bbq_dataset_view<T, int64_t>*>(quantizer->addr);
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

}  // namespace

extern "C" cuvsError_t cuvsBbqQuantizerCreateView(
  DLManagedTensor* codes,
  DLManagedTensor* lower_intervals,
  DLManagedTensor* upper_intervals,
  DLManagedTensor* additional_corrections,
  DLManagedTensor* quantized_component_sums,
  DLManagedTensor* centroid,
  DLManagedTensor* dequant_delta,
  DLManagedTensor* dequant_sum_delta,
  DLManagedTensor* row_norm,
  cuvsBbqCodeLayout_t layout,
  cuvsDistanceType metric,
  float centroid_norm_sq,
  cuvsBbqQuantizer_t* quantizer)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(quantizer != nullptr, "cuvsBbqQuantizerCreateView: null output");
    *quantizer = nullptr;
    RAFT_EXPECTS(codes != nullptr && lower_intervals != nullptr && upper_intervals != nullptr &&
                   additional_corrections != nullptr && quantized_component_sums != nullptr &&
                   centroid != nullptr && dequant_delta != nullptr &&
                   dequant_sum_delta != nullptr && row_norm != nullptr,
                 "cuvsBbqQuantizerCreateView: null tensor");
    auto dtype = centroid->dl_tensor.dtype;
    if (dtype.code == kDLFloat && dtype.bits == 32) {
      make_and_bind_quantizer_view<float>(quantizer,
                                          dtype,
                                          codes,
                                          lower_intervals,
                                          upper_intervals,
                                          additional_corrections,
                                          quantized_component_sums,
                                          centroid,
                                          dequant_delta,
                                          dequant_sum_delta,
                                          row_norm,
                                          layout,
                                          metric,
                                          centroid_norm_sq);
    } else if (dtype.code == kDLFloat && dtype.bits == 16) {
      make_and_bind_quantizer_view<half>(quantizer,
                                         dtype,
                                         codes,
                                         lower_intervals,
                                         upper_intervals,
                                         additional_corrections,
                                         quantized_component_sums,
                                         centroid,
                                         dequant_delta,
                                         dequant_sum_delta,
                                         row_norm,
                                         layout,
                                         metric,
                                         centroid_norm_sq);
    } else if (dtype.code == kDLInt && dtype.bits == 8) {
      make_and_bind_quantizer_view<int8_t>(quantizer,
                                           dtype,
                                           codes,
                                           lower_intervals,
                                           upper_intervals,
                                           additional_corrections,
                                           quantized_component_sums,
                                           centroid,
                                           dequant_delta,
                                           dequant_sum_delta,
                                           row_norm,
                                           layout,
                                           metric,
                                           centroid_norm_sq);
    } else if (dtype.code == kDLUInt && dtype.bits == 8) {
      make_and_bind_quantizer_view<uint8_t>(quantizer,
                                            dtype,
                                            codes,
                                            lower_intervals,
                                            upper_intervals,
                                            additional_corrections,
                                            quantized_component_sums,
                                            centroid,
                                            dequant_delta,
                                            dequant_sum_delta,
                                            row_norm,
                                            layout,
                                            metric,
                                            centroid_norm_sq);
    } else {
      RAFT_FAIL("cuvsBbqQuantizerCreateView: unsupported centroid dtype: code=%d, bits=%d",
                dtype.code,
                dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsBbqQuantizerParamsCreate(cuvsBbqQuantizerParams_t* params)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(params != nullptr, "cuvsBbqQuantizerParamsCreate: null output");
    *params = new cuvsBbqQuantizerParams{
      .layout = CUVS_BBQ_CODE_LAYOUT_PACKED_1B, .metric = L2Expanded, .lambda = 0.1f, .iters = 5};
  });
}

extern "C" cuvsError_t cuvsBbqQuantizerParamsDestroy(cuvsBbqQuantizerParams_t params)
{
  return cuvs::core::translate_exceptions([=] { delete params; });
}

extern "C" cuvsError_t cuvsBbqQuantizerBuild(cuvsResources_t res,
                                             DLManagedTensor* dataset,
                                             cuvsBbqQuantizer_t* quantizer)
{
  return cuvs::core::translate_exceptions([=] {
    using quantizer_t = cuvs::preprocessing::quantize::bbq::quantizer<float>;
    RAFT_EXPECTS(quantizer != nullptr, "cuvsBbqQuantizerBuild: null output");
    *quantizer = nullptr;
    RAFT_EXPECTS(res != 0, "cuvsBbqQuantizerBuild: null resources handle");
    auto* res_ptr          = reinterpret_cast<raft::resources*>(res);
    const auto cpp_dataset = float_dataset_from_dlpack(dataset, "cuvsBbqQuantizerBuild");
    auto built =
      std::make_unique<quantizer_t>(*res_ptr, static_cast<uint32_t>(cpp_dataset.extent(1)));
    cuvs::preprocessing::quantize::bbq::build(*res_ptr, cpp_dataset, built->view());

    auto handle          = std::make_unique<cuvsBbqQuantizer>();
    handle->addr         = reinterpret_cast<uintptr_t>(built.release());
    handle->destroy_addr = &destroy_owned<quantizer_t>;
    handle->dtype        = DLDataType{kDLFloat, 32, 1};
    handle->is_owning    = true;
    *quantizer           = handle.release();
  });
}

extern "C" cuvsError_t cuvsBbqQuantizerTransform(cuvsResources_t res,
                                                 cuvsBbqQuantizerParams_t params,
                                                 cuvsBbqQuantizer_t quantizer,
                                                 DLManagedTensor* dataset,
                                                 cuvsDataset_t* bbq_dataset)
{
  return cuvs::core::translate_exceptions([=] {
    using dataset_t = cuvs::device_bbq_dataset<float, int64_t>;
    RAFT_EXPECTS(bbq_dataset != nullptr, "cuvsBbqQuantizerTransform: null output");
    *bbq_dataset = nullptr;
    RAFT_EXPECTS(params != nullptr, "cuvsBbqQuantizerTransform: null params");
    RAFT_EXPECTS(res != 0, "cuvsBbqQuantizerTransform: null resources handle");
    auto* res_ptr            = reinterpret_cast<raft::resources*>(res);
    const auto cpp_params    = to_cpp_params(*params);
    const auto cpp_quantizer = get_cpp_centroid_view(quantizer);
    const auto cpp_dataset   = float_dataset_from_dlpack(dataset, "cuvsBbqQuantizerTransform");
    auto encoded =
      std::make_unique<dataset_t>(cuvs::preprocessing::quantize::bbq::make_device_bbq_dataset(
        *res_ptr, cpp_params, cpp_dataset.extent(0), cpp_quantizer.dim()));
    const auto manifest = encoded->manifest_view();
    const auto stream   = raft::resource::get_cuda_stream(*res_ptr);
    raft::copy(manifest.centroid.data_handle(),
               cpp_quantizer.centroid.data_handle(),
               cpp_quantizer.dim(),
               stream);
    raft::copy(manifest.centroid_norm_sq.data_handle(),
               cpp_quantizer.centroid_norm_sq.data_handle(),
               1,
               stream);
    cuvs::preprocessing::quantize::bbq::transform(
      *res_ptr, cpp_params, cpp_dataset, encoded->view());

    auto handle          = std::make_unique<cuvsDataset>();
    handle->addr         = reinterpret_cast<uintptr_t>(encoded.release());
    handle->destroy_addr = &destroy_owned<dataset_t>;
    handle->dtype        = DLDataType{kDLFloat, 32, 1};
    handle->mem_type     = CUVS_DATASET_MEM_TYPE_DEVICE;
    handle->layout       = CUVS_DATASET_LAYOUT_BBQ;
    handle->is_owning    = true;
    *bbq_dataset         = handle.release();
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

extern "C" cuvsError_t cuvsBbqQuantizerDestroy(cuvsBbqQuantizer_t quantizer)
{
  return cuvs::core::translate_exceptions([=] {
    if (quantizer == nullptr) { return; }
    if (quantizer->destroy_addr != nullptr && quantizer->addr != 0) {
      quantizer->destroy_addr(reinterpret_cast<void*>(quantizer->addr));
    }
    delete quantizer;
  });
}
