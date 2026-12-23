/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdint>
#include <dlpack/dlpack.h>
#include <memory>
#include <optional>
#include <utility>

#include <cuvs/core/c_api.h>
#include <cuvs/preprocessing/quantize/rabitq.h>
#include <cuvs/preprocessing/quantize/rabitq.hpp>

#include "../../core/exceptions.hpp"
#include "../../core/interop.hpp"
#include "../../../../cpp/src/preprocessing/quantize/detail/rabitq/pipeline.cuh"

#include <raft/core/host_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/cudart_utils.hpp>

namespace {

namespace rabitq = cuvs::preprocessing::quantize::rabitq;

/** Read-only `n_rows x dim` float input: `dataset`, `residuals`, `in`. */
using in_matrix_mdspan_type = raft::device_matrix_view<float const, int64_t, raft::row_major>;
/** `dataset` in host memory, which transform() copies to the device in batches. */
using host_in_matrix_mdspan_type = raft::host_matrix_view<float const, int64_t, raft::row_major>;
/** Read-only `dim` float vector: `centroid`, `rotated_centroid`. */
using centroid_mdspan_type = raft::device_vector_view<float const, int64_t>;
/** Writable float matrix output: `factors` (`n_rows x 3`) and `rotate`'s `out`. */
using out_matrix_mdspan_type = raft::device_matrix_view<float, int64_t, raft::row_major>;
/** Writable `n_rows` float vector output: `delta`, `vl`. */
using out_vector_mdspan_type = raft::device_vector_view<float, int64_t>;

template <typename CodeT>
using codes_mdspan_type = raft::device_matrix_view<CodeT, int64_t, raft::row_major>;

/** Translate the C params struct into its C++ peer. */
rabitq::params _convert_params(cuvsRabitqQuantizerParams_t params)
{
  if (params == nullptr) { RAFT_FAIL("params is not allocated"); }

  auto out    = rabitq::params();
  out.ex_bits = params->ex_bits;
  switch (params->rotator) {
    case CUVS_RABITQ_ROTATOR_KIND_MATMUL: out.rotator = rabitq::rotator_kind::matmul; break;
    case CUVS_RABITQ_ROTATOR_KIND_FHT_KAC: out.rotator = rabitq::rotator_kind::fht_kac; break;
    default: RAFT_FAIL("Unsupported rotator kind: %d", static_cast<int>(params->rotator));
  }
  out.seed = params->seed;
  switch (params->delta_mode) {
    case CUVS_RABITQ_DELTA_KIND_RECONSTRUCTION:
      out.delta_mode = rabitq::delta_kind::reconstruction;
      break;
    case CUVS_RABITQ_DELTA_KIND_UNBIASED: out.delta_mode = rabitq::delta_kind::unbiased; break;
    case CUVS_RABITQ_DELTA_KIND_PLAIN: out.delta_mode = rabitq::delta_kind::plain; break;
    default: RAFT_FAIL("Unsupported delta mode: %d", static_cast<int>(params->delta_mode));
  }
  out.use_fast       = params->use_fast;
  out.coarse_samples = params->coarse_samples;
  out.fine_samples   = params->fine_samples;
  return out;
}

rabitq::rotator<float>* _rotator_ptr(cuvsRabitqRotator_t rotator)
{
  if (rotator == nullptr || rotator->addr == 0) { RAFT_FAIL("rotator is not initialized"); }
  return reinterpret_cast<rabitq::rotator<float>*>(rotator->addr);
}

rabitq::encoder* _encoder_ptr(cuvsRabitqEncoder_t encoder)
{
  if (encoder == nullptr || encoder->addr == 0) { RAFT_FAIL("encoder is not initialized"); }
  return reinterpret_cast<rabitq::encoder*>(encoder->addr);
}

/** For tensors that must be device-accessible: a uniform diagnostic for host ones. */
void _expect_device(DLManagedTensor* tensor, char const* name)
{
  if (tensor == nullptr) { RAFT_FAIL("%s must not be NULL", name); }
  RAFT_EXPECTS(tensor->dl_tensor.byte_offset == 0, "RaBitQ tensors must have zero byte_offset");
  if (!cuvs::core::is_dlpack_device_compatible(tensor->dl_tensor)) {
    RAFT_FAIL("%s must be accessible on device memory", name);
  }
}

void _expect_float32_dtype(DLManagedTensor* tensor, char const* name)
{
  if (tensor == nullptr) { RAFT_FAIL("%s must not be NULL", name); }
  RAFT_EXPECTS(tensor->dl_tensor.byte_offset == 0, "RaBitQ tensors must have zero byte_offset");
  auto dtype = tensor->dl_tensor.dtype;
  if (dtype.code != kDLFloat || dtype.bits != 32) {
    RAFT_FAIL("Unsupported %s DLtensor dtype: %d and bits: %d", name, dtype.code, dtype.bits);
  }
}

void _expect_float32(DLManagedTensor* tensor, char const* name)
{
  _expect_device(tensor, name);
  _expect_float32_dtype(tensor, name);
}

/**
 * Calls `fn` with `dataset` as a device view when it is device-accessible
 * (pinned and managed memory included, read in place) and as a host view
 * otherwise, as cuvsProductQuantizerTransform does.
 */
template <typename Fn>
void _with_dataset(DLManagedTensor* dataset_tensor, Fn&& fn)
{
  _expect_float32_dtype(dataset_tensor, "dataset");
  if (cuvs::core::is_dlpack_device_compatible(dataset_tensor->dl_tensor)) {
    fn(cuvs::core::from_dlpack<in_matrix_mdspan_type>(dataset_tensor));
  } else if (cuvs::core::is_dlpack_host_compatible(dataset_tensor->dl_tensor)) {
    fn(cuvs::core::from_dlpack<host_in_matrix_mdspan_type>(dataset_tensor));
  } else {
    RAFT_FAIL("dataset must be accessible on host or device memory");
  }
}

/**
 * Saved rotator state, which may live in device or host memory: it is only read
 * to be copied. from_dlpack checks its dtype, rank and row-major layout.
 */
template <typename T, typename Extents>
auto _saved_state(DLManagedTensor* state) -> std::pair<T const*, Extents>
{
  if (state == nullptr) { RAFT_FAIL("state must not be NULL"); }
  RAFT_EXPECTS(state->dl_tensor.byte_offset == 0, "RaBitQ state must have zero byte_offset");
  if (cuvs::core::is_dlpack_device_compatible(state->dl_tensor)) {
    auto v = cuvs::core::from_dlpack<raft::device_mdspan<T const, Extents, raft::row_major>>(state);
    return {v.data_handle(), v.extents()};
  }
  auto v = cuvs::core::from_dlpack<raft::host_mdspan<T const, Extents, raft::row_major>>(state);
  return {v.data_handle(), v.extents()};
}

/** NULL maps to std::nullopt, which both transform() families treat as "no centroid". */
std::optional<centroid_mdspan_type> _optional_centroid(DLManagedTensor* centroid_tensor,
                                                       char const* name)
{
  if (centroid_tensor == nullptr) { return std::nullopt; }
  _expect_float32(centroid_tensor, name);
  return cuvs::core::from_dlpack<centroid_mdspan_type>(centroid_tensor);
}

template <typename CodeT>
void _transform(cuvsResources_t res,
                cuvsRabitqEncoder_t encoder,
                cuvsRabitqRotator_t rotator,
                DLManagedTensor* dataset_tensor,
                DLManagedTensor* centroid_tensor,
                DLManagedTensor* codes_tensor,
                DLManagedTensor* delta_tensor,
                DLManagedTensor* vl_tensor)
{
  auto res_ptr = reinterpret_cast<raft::resources*>(res);
  auto* q      = _encoder_ptr(encoder);
  auto* r      = _rotator_ptr(rotator);

  _expect_float32(delta_tensor, "delta");
  _expect_float32(vl_tensor, "vl");
  _expect_device(codes_tensor, "codes");

  _with_dataset(dataset_tensor, [&](auto dataset) {
    rabitq::detail::quantize_into<CodeT>(
      *res_ptr,
      {r->view(), *q, _optional_centroid(centroid_tensor, "centroid")},
      dataset,
      {cuvs::core::from_dlpack<codes_mdspan_type<CodeT>>(codes_tensor),
       std::nullopt,
       cuvs::core::from_dlpack<out_vector_mdspan_type>(delta_tensor),
       cuvs::core::from_dlpack<out_vector_mdspan_type>(vl_tensor)});
  });
}

template <typename CodeT>
void _transform_full(cuvsResources_t res,
                     cuvsRabitqEncoder_t encoder,
                     cuvsRabitqRotator_t rotator,
                     DLManagedTensor* dataset_tensor,
                     DLManagedTensor* centroid_tensor,
                     DLManagedTensor* codes_tensor,
                     DLManagedTensor* factors_tensor)
{
  auto res_ptr = reinterpret_cast<raft::resources*>(res);
  auto* q      = _encoder_ptr(encoder);
  auto* r      = _rotator_ptr(rotator);

  _expect_float32(factors_tensor, "factors");
  _expect_device(codes_tensor, "codes");

  _with_dataset(dataset_tensor, [&](auto dataset) {
    rabitq::detail::quantize_into<CodeT>(
      *res_ptr,
      {r->view(), *q, _optional_centroid(centroid_tensor, "centroid")},
      dataset,
      {cuvs::core::from_dlpack<codes_mdspan_type<CodeT>>(codes_tensor),
       cuvs::core::from_dlpack<out_matrix_mdspan_type>(factors_tensor)});
  });
}

template <typename CodeT>
void _transform_residuals(cuvsResources_t res,
                          cuvsRabitqEncoder_t encoder,
                          DLManagedTensor* residuals_tensor,
                          DLManagedTensor* codes_tensor,
                          DLManagedTensor* delta_tensor,
                          DLManagedTensor* vl_tensor)
{
  auto res_ptr = reinterpret_cast<raft::resources*>(res);
  auto* q      = _encoder_ptr(encoder);

  _expect_float32(residuals_tensor, "residuals");
  _expect_float32(delta_tensor, "delta");
  _expect_float32(vl_tensor, "vl");
  _expect_device(codes_tensor, "codes");

  rabitq::detail::quantize_into<CodeT>(
    *res_ptr,
    {{}, *q},
    cuvs::core::from_dlpack<in_matrix_mdspan_type>(residuals_tensor),
    {cuvs::core::from_dlpack<codes_mdspan_type<CodeT>>(codes_tensor),
     std::nullopt,
     cuvs::core::from_dlpack<out_vector_mdspan_type>(delta_tensor),
     cuvs::core::from_dlpack<out_vector_mdspan_type>(vl_tensor)},
    true);
}

template <typename CodeT>
void _transform_residuals_full(cuvsResources_t res,
                               cuvsRabitqEncoder_t encoder,
                               DLManagedTensor* residuals_tensor,
                               DLManagedTensor* rotated_centroid_tensor,
                               DLManagedTensor* codes_tensor,
                               DLManagedTensor* factors_tensor)
{
  auto res_ptr = reinterpret_cast<raft::resources*>(res);
  auto* q      = _encoder_ptr(encoder);

  _expect_float32(residuals_tensor, "residuals");
  _expect_float32(factors_tensor, "factors");
  _expect_device(codes_tensor, "codes");

  rabitq::detail::quantize_into<CodeT>(
    *res_ptr,
    {{}, *q},
    cuvs::core::from_dlpack<in_matrix_mdspan_type>(residuals_tensor),
    {cuvs::core::from_dlpack<codes_mdspan_type<CodeT>>(codes_tensor),
     cuvs::core::from_dlpack<out_matrix_mdspan_type>(factors_tensor)},
    true,
    _optional_centroid(rotated_centroid_tensor, "rotated_centroid"));
}

}  // namespace

extern "C" cuvsError_t cuvsRabitqQuantizerParamsCreate(cuvsRabitqQuantizerParams_t* params)
{
  return cuvs::core::translate_exceptions([=] {
    *params = new cuvsRabitqQuantizerParams{.ex_bits        = 3,
                                            .rotator        = CUVS_RABITQ_ROTATOR_KIND_FHT_KAC,
                                            .seed           = 12345ULL,
                                            .delta_mode     = CUVS_RABITQ_DELTA_KIND_RECONSTRUCTION,
                                            .use_fast       = true,
                                            .coarse_samples = 64,
                                            .fine_samples   = 64};
  });
}

extern "C" cuvsError_t cuvsRabitqQuantizerParamsDestroy(cuvsRabitqQuantizerParams_t params)
{
  return cuvs::core::translate_exceptions([=] { delete params; });
}

extern "C" cuvsError_t cuvsRabitqRotatorCreate(cuvsRabitqRotator_t* rotator)
{
  return cuvs::core::translate_exceptions([=] { *rotator = new cuvsRabitqRotator{}; });
}

extern "C" cuvsError_t cuvsRabitqRotatorDestroy(cuvsRabitqRotator_t rotator)
{
  return cuvs::core::translate_exceptions([=] {
    if (rotator == nullptr) { return; }
    delete reinterpret_cast<rabitq::rotator<float>*>(rotator->addr);
    delete rotator;
  });
}

extern "C" cuvsError_t cuvsRabitqEncoderCreate(cuvsRabitqEncoder_t* encoder)
{
  return cuvs::core::translate_exceptions([=] { *encoder = new cuvsRabitqEncoder{}; });
}

extern "C" cuvsError_t cuvsRabitqEncoderDestroy(cuvsRabitqEncoder_t encoder)
{
  return cuvs::core::translate_exceptions([=] {
    if (encoder == nullptr) { return; }
    delete reinterpret_cast<rabitq::encoder*>(encoder->addr);
    delete encoder;
  });
}

extern "C" cuvsError_t cuvsRabitqRotatorMake(cuvsResources_t res,
                                             cuvsRabitqQuantizerParams_t params,
                                             int64_t dim,
                                             cuvsRabitqRotator_t rotator)
{
  return cuvs::core::translate_exceptions([=] {
    if (rotator == nullptr) { RAFT_FAIL("rotator is not allocated"); }
    auto res_ptr          = reinterpret_cast<raft::resources*>(res);
    auto quantizer_params = _convert_params(params);
    auto* ret = new rabitq::rotator(cuvs::preprocessing::rotation::make_rotator(
        *res_ptr, dim, quantizer_params.rotator, quantizer_params.seed));
    delete reinterpret_cast<rabitq::rotator<float>*>(rotator->addr);
    rotator->addr = reinterpret_cast<uintptr_t>(ret);
  });
}

extern "C" cuvsError_t cuvsRabitqRotatorMakeFromState(cuvsResources_t res,
                                                      enum cuvsRabitqRotatorKind kind,
                                                      DLManagedTensor* state,
                                                      cuvsRabitqRotator_t rotator)
{
  return cuvs::core::translate_exceptions([=] {
    if (rotator == nullptr) { RAFT_FAIL("rotator is not allocated"); }
    auto res_ptr = reinterpret_cast<raft::resources*>(res);
    auto stream  = raft::resource::get_cuda_stream(*res_ptr);
    auto ret     = std::make_unique<rabitq::rotator<float>>(*res_ptr);
    switch (kind) {
      case CUVS_RABITQ_ROTATOR_KIND_MATMUL: {
        auto [src, ext] = _saved_state<float, raft::matrix_extent<int64_t>>(state);
        const int64_t D = ext.extent(0);
        RAFT_EXPECTS(D > 0 && D < 65536 && D % 32 == 0 && ext.extent(1) == D,
                     "matmul state must be a padded_dim x padded_dim matrix, padded_dim a "
                     "positive multiple of 32");
        ret->kind            = rabitq::rotator_kind::matmul;
        ret->padded_dim      = D;
        ret->rotation_matrix =
          raft::make_device_matrix<float, int64_t, raft::row_major>(*res_ptr, D, D);
        raft::copy(ret->rotation_matrix.data_handle(), src, D * D, stream);
        break;
      }
      case CUVS_RABITQ_ROTATOR_KIND_FHT_KAC: {
        auto [src, ext]     = _saved_state<uint8_t, raft::vector_extent<int64_t>>(state);
        const int64_t bytes = ext.extent(0);
        // flip_bits holds 4 * padded_dim / 8 bytes, so padded_dim = 2 * bytes.
        RAFT_EXPECTS(bytes > 0 && bytes < 32768 && (2 * bytes) % 32 == 0,
                     "fht_kac state must hold 4 * padded_dim / 8 bytes, padded_dim a positive "
                     "multiple of 32");
        ret->kind       = rabitq::rotator_kind::fht_kac;
        ret->padded_dim = 2 * bytes;
        ret->flip_bits  = raft::make_device_vector<uint8_t, int64_t>(*res_ptr, bytes);
        raft::copy(ret->flip_bits.data_handle(), src, bytes, stream);
        break;
      }
      default: RAFT_FAIL("Unsupported rotator kind: %d", static_cast<int>(kind));
    }
    // `state` may be freed as soon as this returns.
    raft::resource::sync_stream(*res_ptr);
    delete reinterpret_cast<rabitq::rotator<float>*>(rotator->addr);
    rotator->addr = reinterpret_cast<uintptr_t>(ret.release());
  });
}

extern "C" cuvsError_t cuvsRabitqEncoderMake(cuvsResources_t res,
                                             cuvsRabitqQuantizerParams_t params,
                                             int64_t dim,
                                             cuvsRabitqEncoder_t encoder)
{
  return cuvs::core::translate_exceptions([=] {
    if (encoder == nullptr) { RAFT_FAIL("encoder is not allocated"); }
    auto res_ptr          = reinterpret_cast<raft::resources*>(res);
    auto quantizer_params = _convert_params(params);
    auto* ret = new rabitq::encoder(rabitq::detail::make_encoder(*res_ptr, quantizer_params, dim));
    delete reinterpret_cast<rabitq::encoder*>(encoder->addr);
    encoder->addr = reinterpret_cast<uintptr_t>(ret);
  });
}

extern "C" cuvsError_t cuvsRabitqQuantizerMake(cuvsResources_t res,
                                               cuvsRabitqQuantizerParams_t params,
                                               int64_t dim,
                                               cuvsRabitqRotator_t rotator,
                                               cuvsRabitqEncoder_t encoder)
{
  return cuvs::core::translate_exceptions([=] {
    if (rotator == nullptr) { RAFT_FAIL("rotator is not allocated"); }
    if (encoder == nullptr) { RAFT_FAIL("encoder is not allocated"); }
    auto res_ptr          = reinterpret_cast<raft::resources*>(res);
    auto quantizer_params = _convert_params(params);
    auto new_rotator = std::make_unique<rabitq::rotator<float>>(
      cuvs::preprocessing::rotation::make_rotator(
        *res_ptr, dim, quantizer_params.rotator, quantizer_params.seed));
    auto new_encoder = std::make_unique<rabitq::encoder>(
      rabitq::detail::make_encoder(*res_ptr, quantizer_params, dim));

    delete reinterpret_cast<rabitq::rotator<float>*>(rotator->addr);
    delete reinterpret_cast<rabitq::encoder*>(encoder->addr);
    rotator->addr = reinterpret_cast<uintptr_t>(new_rotator.release());
    encoder->addr = reinterpret_cast<uintptr_t>(new_encoder.release());
  });
}

extern "C" cuvsError_t cuvsRabitqRotate(cuvsResources_t res,
                                        cuvsRabitqRotator_t rotator,
                                        DLManagedTensor* in_tensor,
                                        DLManagedTensor* out_tensor)
{
  return cuvs::core::translate_exceptions([=] {
    auto res_ptr = reinterpret_cast<raft::resources*>(res);
    auto* r      = _rotator_ptr(rotator);

    _expect_float32(in_tensor, "in");
    _expect_float32(out_tensor, "out");

    rabitq::rotate(*res_ptr,
                   r->view(),
                   cuvs::core::from_dlpack<in_matrix_mdspan_type>(in_tensor),
                   cuvs::core::from_dlpack<out_matrix_mdspan_type>(out_tensor));
  });
}

extern "C" cuvsError_t cuvsRabitqTransform(cuvsResources_t res,
                                           cuvsRabitqEncoder_t encoder,
                                           cuvsRabitqRotator_t rotator,
                                           DLManagedTensor* dataset_tensor,
                                           DLManagedTensor* centroid_tensor,
                                           DLManagedTensor* codes_tensor,
                                           DLManagedTensor* delta_tensor,
                                           DLManagedTensor* vl_tensor)
{
  return cuvs::core::translate_exceptions([=] {
    if (codes_tensor == nullptr) { RAFT_FAIL("codes must not be NULL"); }
    auto codes = codes_tensor->dl_tensor;
    if (codes.dtype.code == kDLUInt && codes.dtype.bits == 8) {
      _transform<uint8_t>(res,
                          encoder,
                          rotator,
                          dataset_tensor,
                          centroid_tensor,
                          codes_tensor,
                          delta_tensor,
                          vl_tensor);
    } else if (codes.dtype.code == kDLUInt && codes.dtype.bits == 16) {
      _transform<uint16_t>(res,
                           encoder,
                           rotator,
                           dataset_tensor,
                           centroid_tensor,
                           codes_tensor,
                           delta_tensor,
                           vl_tensor);
    } else {
      RAFT_FAIL(
        "Unsupported codes DLtensor dtype: %d and bits: %d", codes.dtype.code, codes.dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsRabitqTransformFull(cuvsResources_t res,
                                               cuvsRabitqEncoder_t encoder,
                                               cuvsRabitqRotator_t rotator,
                                               DLManagedTensor* dataset_tensor,
                                               DLManagedTensor* centroid_tensor,
                                               DLManagedTensor* codes_tensor,
                                               DLManagedTensor* factors_tensor)
{
  return cuvs::core::translate_exceptions([=] {
    if (codes_tensor == nullptr) { RAFT_FAIL("codes must not be NULL"); }
    auto codes = codes_tensor->dl_tensor;
    if (codes.dtype.code == kDLUInt && codes.dtype.bits == 8) {
      _transform_full<uint8_t>(
        res, encoder, rotator, dataset_tensor, centroid_tensor, codes_tensor, factors_tensor);
    } else if (codes.dtype.code == kDLUInt && codes.dtype.bits == 16) {
      _transform_full<uint16_t>(
        res, encoder, rotator, dataset_tensor, centroid_tensor, codes_tensor, factors_tensor);
    } else {
      RAFT_FAIL(
        "Unsupported codes DLtensor dtype: %d and bits: %d", codes.dtype.code, codes.dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsRabitqTransformResiduals(cuvsResources_t res,
                                                    cuvsRabitqEncoder_t encoder,
                                                    DLManagedTensor* residuals_tensor,
                                                    DLManagedTensor* codes_tensor,
                                                    DLManagedTensor* delta_tensor,
                                                    DLManagedTensor* vl_tensor)
{
  return cuvs::core::translate_exceptions([=] {
    if (codes_tensor == nullptr) { RAFT_FAIL("codes must not be NULL"); }
    auto codes = codes_tensor->dl_tensor;
    if (codes.dtype.code == kDLUInt && codes.dtype.bits == 8) {
      _transform_residuals<uint8_t>(
        res, encoder, residuals_tensor, codes_tensor, delta_tensor, vl_tensor);
    } else if (codes.dtype.code == kDLUInt && codes.dtype.bits == 16) {
      _transform_residuals<uint16_t>(
        res, encoder, residuals_tensor, codes_tensor, delta_tensor, vl_tensor);
    } else {
      RAFT_FAIL(
        "Unsupported codes DLtensor dtype: %d and bits: %d", codes.dtype.code, codes.dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsRabitqTransformResidualsFull(cuvsResources_t res,
                                                        cuvsRabitqEncoder_t encoder,
                                                        DLManagedTensor* residuals_tensor,
                                                        DLManagedTensor* rotated_centroid_tensor,
                                                        DLManagedTensor* codes_tensor,
                                                        DLManagedTensor* factors_tensor)
{
  return cuvs::core::translate_exceptions([=] {
    if (codes_tensor == nullptr) { RAFT_FAIL("codes must not be NULL"); }
    auto codes = codes_tensor->dl_tensor;
    if (codes.dtype.code == kDLUInt && codes.dtype.bits == 8) {
      _transform_residuals_full<uint8_t>(res,
                                         encoder,
                                         residuals_tensor,
                                         rotated_centroid_tensor,
                                         codes_tensor,
                                         factors_tensor);
    } else if (codes.dtype.code == kDLUInt && codes.dtype.bits == 16) {
      _transform_residuals_full<uint16_t>(res,
                                          encoder,
                                          residuals_tensor,
                                          rotated_centroid_tensor,
                                          codes_tensor,
                                          factors_tensor);
    } else {
      RAFT_FAIL(
        "Unsupported codes DLtensor dtype: %d and bits: %d", codes.dtype.code, codes.dtype.bits);
    }
  });
}

extern "C" cuvsError_t cuvsRabitqRotatorGetKind(cuvsRabitqRotator_t rotator,
                                                enum cuvsRabitqRotatorKind* kind)
{
  return cuvs::core::translate_exceptions([=] {
    auto* r = _rotator_ptr(rotator);
    switch (r->kind) {
      case rabitq::rotator_kind::matmul: *kind = CUVS_RABITQ_ROTATOR_KIND_MATMUL; break;
      case rabitq::rotator_kind::fht_kac: *kind = CUVS_RABITQ_ROTATOR_KIND_FHT_KAC; break;
      default: RAFT_FAIL("Unsupported rotator kind: %d", static_cast<int>(r->kind));
    }
  });
}

extern "C" cuvsError_t cuvsRabitqRotatorGetPaddedDim(cuvsRabitqRotator_t rotator,
                                                     int64_t* padded_dim)
{
  return cuvs::core::translate_exceptions([=] { *padded_dim = _rotator_ptr(rotator)->padded_dim; });
}

extern "C" cuvsError_t cuvsRabitqRotatorGetState(cuvsRabitqRotator_t rotator,
                                                 DLManagedTensor* state)
{
  return cuvs::core::translate_exceptions([=] {
    auto* r = _rotator_ptr(rotator);
    switch (r->kind) {
      case rabitq::rotator_kind::matmul:
        cuvs::core::to_dlpack(r->rotation_matrix.view(), state);
        break;
      case rabitq::rotator_kind::fht_kac: cuvs::core::to_dlpack(r->flip_bits.view(), state); break;
      default: RAFT_FAIL("Unsupported rotator kind: %d", static_cast<int>(r->kind));
    }
  });
}

extern "C" cuvsError_t cuvsRabitqEncoderGetDim(cuvsRabitqEncoder_t encoder, int64_t* dim)
{
  return cuvs::core::translate_exceptions([=] { *dim = _encoder_ptr(encoder)->dim; });
}

extern "C" cuvsError_t cuvsRabitqEncoderGetPaddedDim(cuvsRabitqEncoder_t encoder,
                                                     int64_t* padded_dim)
{
  return cuvs::core::translate_exceptions([=] { *padded_dim = _encoder_ptr(encoder)->padded_dim; });
}

extern "C" cuvsError_t cuvsRabitqEncoderGetConstScalingFactor(cuvsRabitqEncoder_t encoder,
                                                              float* const_scaling_factor)
{
  return cuvs::core::translate_exceptions(
    [=] { *const_scaling_factor = _encoder_ptr(encoder)->const_scaling_factor; });
}
