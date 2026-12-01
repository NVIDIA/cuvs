/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../neighbors/detail/ann_utils.cuh"
#include "./detail/rabitq/pipeline.cuh"
#include "./detail/rabitq/quantize.cuh"
#include "./detail/rabitq/rescale_search.cuh"
#include "./detail/rabitq/rotator.cuh"

#include <cuvs/preprocessing/quantize/rabitq.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/error.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/device_properties.hpp>
#include <raft/util/cuda_rt_essentials.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>

namespace cuvs::preprocessing::quantize::rabitq {

namespace {

/** Largest `ex_bits` the detail layer's tight-start table covers. */
constexpr uint32_t kMaxExBits = 8;

/** Number of per-vector distance factors. */
constexpr int64_t kNumFactors = 3;

void check_rotator(rotator_view<const float> rot)
{
  RAFT_EXPECTS(rot.kind == rotator_kind::matmul || rot.kind == rotator_kind::fht_kac,
               "rabitq: unsupported rotator kind");
  RAFT_EXPECTS(rot.padded_dim > 0,
               "rabitq: rotator is not initialized (padded_dim == 0); use quantize()");
  RAFT_EXPECTS(rot.padded_dim < 65536, "rabitq: padded rotation width must be below 65536");
  RAFT_EXPECTS(rot.padded_dim % 32 == 0, "rabitq: rotator.padded_dim must be a multiple of 32");
  if (rot.kind == rotator_kind::matmul) {
    RAFT_EXPECTS(rot.rotation_matrix.extent(0) == rot.padded_dim &&
                   rot.rotation_matrix.extent(1) == rot.padded_dim,
                 "rabitq: rotator.rotation_matrix must be padded_dim x padded_dim");
  } else {
    RAFT_EXPECTS(rot.flip_bits.extent(0) == detail::flip_bytes(rot.padded_dim),
                 "rabitq: rotator.flip_bits must hold flip_bytes(padded_dim) bytes");
  }
}

/**
 * Calculate the number of rows per internal quantize() batch.
 *
 * Rotation, centroid subtraction and quantization sweep the batch's
 * `batch x padded_dim` residual scratch. Keeping it within a fraction of L2
 * lets these stages reuse cached data. Small batches incur more launch overhead;
 * wider matmul rotations are GEMM-bound and benefit from larger batches.
 * As in IVF-PQ's extend, halve the batch until its scratch fits within half
 * the free workspace, leaving room for the rotated centroid and fragmentation.
 * Host input adds `staging_row_bytes` per row for the input staging buffers.
 */
[[nodiscard]] auto get_quantize_batch_size(raft::resources const& res,
                                           rabitq::encoder const& q,
                                           rabitq::rotator_view<const float> rot,
                                           int64_t n_rows,
                                           size_t staging_row_bytes) -> int64_t
{
  constexpr int64_t kMinL2Rows        = 2048;
  constexpr int64_t kMaxL2Rows        = 65536;
  constexpr int64_t kMaxL2RowsMatmul  = 32768;
  constexpr int64_t kGemmRows         = 131072;
  constexpr int64_t kMinWorkspaceRows = 128;

  const bool matmul       = rot.kind == rotator_kind::matmul;
  const size_t row_floats = static_cast<size_t>(q.padded_dim);
  int64_t batch           = kGemmRows;
  if (!matmul || q.padded_dim <= 256) {
    const size_t l2 = raft::resource::get_device_properties(res).l2CacheSize;
    const auto fit  = static_cast<int64_t>(l2 * 3 / 8 / (row_floats * sizeof(float)));
    const auto cap  = matmul ? kMaxL2RowsMatmul : kMaxL2Rows;
    batch           = kMinL2Rows;
    while (batch * 2 <= std::min(fit, cap)) {
      batch *= 2;
    }
  }
  const size_t row_bytes = row_floats * sizeof(float) + staging_row_bytes;
  const size_t budget    = raft::resource::get_workspace_free_bytes(res) / 2;
  while (batch > kMinWorkspaceRows && static_cast<size_t>(batch) * row_bytes > budget) {
    batch /= 2;
  }
  return std::min(batch, n_rows);
}

/** A row-major `n_rows x dim` input dataset, on device or on host. */
template <typename Accessor>
using dataset_view =
  raft::mdspan<const float, raft::matrix_extent<int64_t>, raft::row_major, Accessor>;

/** Bytes per row of the device buffers that host input is copied into (see for_each_batch). */
template <typename Accessor>
[[nodiscard]] auto staging_row_bytes(raft::resources const& res, int64_t dim) -> size_t
{
  if constexpr (Accessor::is_device_accessible) {
    return 0;
  } else {
    const bool prefetch = cuvs::spatial::knn::detail::utils::get_prefetch_stream(res).second;
    return (prefetch ? 2 : 1) * static_cast<size_t>(dim) * sizeof(float);
  }
}

/**
 * Calls `quantize_batch(rows, r0, n)` on consecutive `batch`-row slices of
 * `dataset`, `rows` pointing at the slice's `n` rows on device. Device input is
 * read in place. Host input is copied by batch_load_iterator into workspace
 * buffers, as in IVF-PQ's extend: on the main stream, or, when `res` has a
 * stream pool, on a pool stream into two buffers, so that the next batch is
 * copied while the current one is quantized. No host row is read after this
 * returns.
 */
template <typename Accessor, typename QuantizeBatch>
void for_each_batch(raft::resources const& res,
                    dataset_view<Accessor> dataset,
                    int64_t batch,
                    QuantizeBatch&& quantize_batch)
{
  const int64_t n_rows = dataset.extent(0);
  if constexpr (Accessor::is_device_accessible) {
    for (int64_t r0 = 0; r0 < n_rows; r0 += batch) {
      quantize_batch(
        dataset.data_handle() + r0 * dataset.extent(1), r0, std::min(batch, n_rows - r0));
    }
  } else {
    namespace utils              = cuvs::spatial::knn::detail::utils;
    auto [copy_stream, prefetch] = utils::get_prefetch_stream(res);
    // The pool stream is not ordered after the work already queued on res's
    // stream, which may still be writing the host rows (e.g. into pinned memory).
    if (prefetch) { raft::resource::sync_stream(res); }
    utils::batch_load_iterator<dataset_view<Accessor>> batches(
      res,
      dataset,
      static_cast<size_t>(batch),
      copy_stream,
      raft::resource::get_workspace_resource_ref(res),
      prefetch);
    batches.prefetch_next_batch();
    for (auto const& b : batches) {
      try {
        quantize_batch(b.data(), static_cast<int64_t>(b.offset()), static_cast<int64_t>(b.size()));
        batches.prefetch_next_batch();
      } catch (...) {
        // Staging buffers are freed on copy_stream. Finish outstanding readers
        // before unwinding, without replacing the original exception.
        if (prefetch) { (void)cudaStreamSynchronize(raft::resource::get_cuda_stream(res).get()); }
        throw;
      }
      // The last prefetch_next_batch() returns without waiting for res's stream,
      // and the buffers are freed on the pool stream: wait for the kernels still
      // reading them, as IVF-SQ's extend does.
      if (prefetch) { raft::resource::sync_stream(res); }
    }
  }
}

void check_params(params const& p)
{
  RAFT_EXPECTS(p.ex_bits <= kMaxExBits, "rabitq: ex_bits must be in [0, 8]");
  RAFT_EXPECTS(p.rotator == rotator_kind::matmul || p.rotator == rotator_kind::fht_kac,
               "rabitq: unsupported rotator kind");
  RAFT_EXPECTS(p.delta_mode == delta_kind::reconstruction || p.delta_mode == delta_kind::unbiased ||
                 p.delta_mode == delta_kind::plain,
               "rabitq: unsupported delta rule");
  RAFT_EXPECTS(p.coarse_samples >= 1 && p.fine_samples >= 1 &&
                 p.coarse_samples <= std::numeric_limits<int>::max() &&
                 p.fine_samples <= std::numeric_limits<int>::max(),
               "rabitq: rescale sample counts must be positive and fit in int");
}

void check_state(quantizer_view<const float> state)
{
  check_params(state.encoder.params_quantizer);
  check_rotator(state.rotator);
  RAFT_EXPECTS(state.encoder.dim > 0 && state.encoder.dim <= std::numeric_limits<int>::max() - 31,
               "rabitq: logical dimension must be positive and permit padding in int");
  RAFT_EXPECTS(state.encoder.padded_dim == detail::padded_dim(state.encoder.dim) &&
                 state.rotator.padded_dim == state.encoder.padded_dim,
               "rabitq: encoder and rotator dimensions must match");
  if (state.encoder.params_quantizer.use_fast) {
    RAFT_EXPECTS(
      std::isfinite(state.encoder.const_scaling_factor) && state.encoder.const_scaling_factor > 0,
      "rabitq: fast scaling factor must be positive and finite");
  }
  if (state.centroid) {
    RAFT_EXPECTS(state.centroid->extent(0) == state.encoder.dim,
                 "rabitq: centroid must have the original logical dimension");
  }
}

}  // namespace

namespace detail {

auto make_rotator(raft::resources const& res, params const& params, int64_t dim) -> rotator<float>
{
  RAFT_EXPECTS(dim > 0 && dim <= std::numeric_limits<int>::max() - 31,
               "rabitq::make_rotator: dim must be positive");
  check_params(params);

  rotator<float> rot{res};
  rot.kind       = params.rotator;
  rot.padded_dim = detail::padded_dim(dim);
  RAFT_EXPECTS(rot.padded_dim < 65536, "rabitq: padded rotation width must be below 65536");

  auto stream = raft::resource::get_cuda_stream(res);
  if (rot.kind == rotator_kind::matmul) {
    rot.rotation_matrix = raft::make_device_matrix<float, int64_t, raft::row_major>(
      res, rot.padded_dim, rot.padded_dim);
    detail::init_state_matmul(res, params.seed, rot.rotation_matrix.view());
  } else {
    rot.flip_bits =
      raft::make_device_vector<uint8_t, int64_t>(res, detail::flip_bytes(rot.padded_dim));
    detail::init_state_fht_kac(stream.get(), params.seed, rot.flip_bits.view());
  }
  return rot;
}

// RaBitQ needs no training data: `res` only supplies the stream, the workspace
// memory resource and the device properties used by the scaling-factor
// estimator below (and is unused when `params.use_fast` is false).
encoder make_encoder(raft::resources const& res, params const& params, int64_t dim)
{
  RAFT_EXPECTS(dim > 0 && dim <= std::numeric_limits<int>::max() - 31,
               "rabitq::make_encoder: dim must be positive");
  check_params(params);

  encoder q;
  q.params_quantizer = params;
  q.dim              = dim;
  q.padded_dim       = detail::padded_dim(dim);
  RAFT_EXPECTS(q.padded_dim < 65536, "rabitq: padded rotation width must be below 65536");
  // RaBitQ is data-oblivious: the only thing to "learn" is the shared scaling
  // factor of the fast path, and it is estimated from random probe vectors.
  if (params.use_fast) {
    q.const_scaling_factor =
      detail::get_const_scaling_factor(res,
                                       static_cast<size_t>(q.padded_dim),
                                       static_cast<size_t>(params.ex_bits),
                                       params.seed,
                                       static_cast<int>(params.coarse_samples),
                                       static_cast<int>(params.fine_samples));
  }
  return q;
}

}  // namespace detail

namespace {

auto make_quantizer(raft::resources const& res, params const& params, int64_t dim)
  -> quantizer<float>
{
  quantizer<float> q{res};
  q.rotator = detail::make_rotator(res, params, dim);
  q.encoder = detail::make_encoder(res, params, dim);
  return q;
}

// Copy supplied state rather than regenerating it: restored or modified state
// need not be reproducible from the recorded seed. Outputs own their manifest.
auto copy_quantizer(raft::resources const& res, quantizer_view<const float> source)
  -> quantizer<float>
{
  check_state(source);
  quantizer<float> result{res};
  result.encoder            = source.encoder;
  result.rotator.kind       = source.rotator.kind;
  result.rotator.padded_dim = source.rotator.padded_dim;
  auto stream               = raft::resource::get_cuda_stream(res);
  if (source.rotator.kind == rotator_kind::matmul) {
    auto const dim                 = source.rotator.padded_dim;
    result.rotator.rotation_matrix = raft::make_device_matrix<float, int64_t>(res, dim, dim);
    raft::copy(result.rotator.rotation_matrix.data_handle(),
               source.rotator.rotation_matrix.data_handle(),
               dim * dim,
               stream);
  } else {
    auto const size          = source.rotator.flip_bits.size();
    result.rotator.flip_bits = raft::make_device_vector<uint8_t, int64_t>(res, size);
    raft::copy(
      result.rotator.flip_bits.data_handle(), source.rotator.flip_bits.data_handle(), size, stream);
  }
  return result;
}

template <typename CodeT, typename Accessor>
void check_request(params const& p,
                   int64_t dim,
                   dataset_view<Accessor> input,
                   factor_mode mode,
                   std::optional<raft::device_vector_view<const float, int64_t>> centroid,
                   bool residual_input = false)
{
  check_params(p);
  RAFT_EXPECTS(dim > 0 && dim <= std::numeric_limits<int>::max() - 31,
               "rabitq: logical dimension must be positive and permit padding in int");
  const auto padded = detail::padded_dim(dim);
  RAFT_EXPECTS(padded < 65536, "rabitq: padded rotation width must be below 65536");
  RAFT_EXPECTS(mode == factor_mode::distance || mode == factor_mode::reconstruction ||
                 mode == factor_mode::distance_and_reconstruction,
               "rabitq::quantize: unsupported factor mode");
  RAFT_EXPECTS(p.ex_bits + 1 <= sizeof(CodeT) * 8,
               "rabitq::quantize: code element type is too narrow");
  const auto rows = input.extent(0);
  RAFT_EXPECTS(rows >= 0 && input.extent(1) == (residual_input ? padded : dim),
               "rabitq::quantize: input dimensions do not match the encoder");
  RAFT_EXPECTS(!centroid || centroid->extent(0) == dim,
               "rabitq: centroid must have the original logical dimension");
}

template <typename CodeT, typename Accessor>
auto quantize_impl(raft::resources const& res,
                   quantizer<float> state,
                   dataset_view<Accessor> input,
                   factor_mode mode,
                   std::optional<raft::device_vector_view<const float, int64_t>> centroid,
                   bool residual_input = false)
  -> cuvs::device_rabitq_dataset<float, int64_t, float, CodeT>
{
  static_assert(std::is_same_v<CodeT, uint8_t> || std::is_same_v<CodeT, uint16_t>);
  quantizer_view<const float> supplied = state.view();
  supplied.centroid                    = centroid;
  check_state(supplied);
  const auto rows = input.extent(0), dim = state.encoder.dim, padded = state.encoder.padded_dim;
  bool distance       = mode != factor_mode::reconstruction;
  bool reconstruction = mode != factor_mode::distance;
  auto codes          = raft::make_device_matrix<CodeT, int64_t>(res, rows, padded);
  std::optional<raft::device_matrix<float, int64_t>> factors;
  std::optional<raft::device_vector<float, int64_t>> delta, vl;
  if (distance) {
    factors.emplace(raft::make_device_matrix<float, int64_t>(res, rows, kNumFactors));
  }
  if (reconstruction) {
    delta.emplace(raft::make_device_vector<float, int64_t>(res, rows));
    vl.emplace(raft::make_device_vector<float, int64_t>(res, rows));
  }
  auto stream = raft::resource::get_cuda_stream(res);
  if (centroid) {
    state.centroid.emplace(raft::make_device_vector<float, int64_t>(res, dim));
    raft::copy(state.centroid->data_handle(), centroid->data_handle(), dim, stream);
  }
  detail::quantize_into<CodeT>(res,
                               state.view(),
                               input,
                               {codes.view(),
                                factors ? std::make_optional(factors->view()) : std::nullopt,
                                delta ? std::make_optional(delta->view()) : std::nullopt,
                                vl ? std::make_optional(vl->view()) : std::nullopt},
                               residual_input);
  return {{std::move(codes), std::move(factors), std::move(delta), std::move(vl)},
          std::move(state)};
}

}  // namespace

namespace detail {

template <typename CodeT, typename Accessor>
void quantize_into(
  raft::resources const& res,
  quantizer_view<const float> state,
  dataset_view<Accessor> input,
  typename cuvs::device_rabitq_dataset<float, int64_t, float, CodeT>::data_view_type output,
  bool residual_input,
  std::optional<raft::device_vector_view<const float, int64_t>> rotated_centroid)
{
  auto [codes, factors, delta, vl] = output;
  auto mode = factors ? (delta ? factor_mode::distance_and_reconstruction : factor_mode::distance)
                      : factor_mode::reconstruction;
  check_request<CodeT>(
    state.encoder.params_quantizer, state.encoder.dim, input, mode, state.centroid, residual_input);
  const auto rows = input.extent(0), dim = state.encoder.dim, padded = state.encoder.padded_dim;
  RAFT_EXPECTS(padded == detail::padded_dim(dim), "rabitq: encoder padded dimension is invalid");
  if (!residual_input || state.centroid) { check_state(state); }
  RAFT_EXPECTS(
    !state.encoder.params_quantizer.use_fast ||
      (std::isfinite(state.encoder.const_scaling_factor) && state.encoder.const_scaling_factor > 0),
    "rabitq: fast scaling factor must be positive and finite");
  RAFT_EXPECTS(codes.extent(0) == rows && codes.extent(1) == padded,
               "rabitq: codes must have shape n_rows x padded_dim");
  RAFT_EXPECTS(!factors || (factors->extent(0) == rows && factors->extent(1) == kNumFactors),
               "rabitq: factors must have shape n_rows x 3");
  RAFT_EXPECTS(delta.has_value() == vl.has_value() && (factors || delta),
               "rabitq: distance factors or both reconstruction factors are required");
  RAFT_EXPECTS(!delta || (delta->extent(0) == rows && vl->extent(0) == rows),
               "rabitq: reconstruction factors must have n_rows elements");
  RAFT_EXPECTS(!rotated_centroid || (residual_input && rotated_centroid->extent(0) == padded),
               "rabitq: rotated centroid must have padded_dim elements");
  auto stream = raft::resource::get_cuda_stream(res);
  if (rows != 0) {
    auto workspace = raft::resource::get_workspace_resource_ref(res);
    auto batch     = get_quantize_batch_size(
      res, state.encoder, state.rotator, rows, staging_row_bytes<Accessor>(res, input.extent(1)));
    auto scratch = raft::make_device_mdarray<float, int64_t>(
      res, workspace, raft::make_extents<int64_t>(residual_input ? 0 : batch, padded));
    auto rotated_c = raft::make_device_mdarray<float, int64_t>(
      res,
      workspace,
      raft::make_extents<int64_t>(
        factors.has_value() || (!residual_input && state.centroid) ? padded : 0));
    if (residual_input && factors) {
      if (rotated_centroid) {
        raft::copy(rotated_c.data_handle(), rotated_centroid->data_handle(), padded, stream);
      } else if (state.centroid) {
        rabitq::rotate(
          res,
          state.rotator,
          raft::make_device_matrix_view<const float, int64_t>(
            state.centroid->data_handle(), 1, dim),
          raft::make_device_matrix_view<float, int64_t>(rotated_c.data_handle(), 1, padded));
      } else {
        RAFT_CUDA_TRY(
          cudaMemsetAsync(rotated_c.data_handle(), 0, padded * sizeof(float), stream.get()));
      }
    }
    for_each_batch(res, input, batch, [&](const float* data, int64_t start, int64_t count) {
      auto out = raft::make_device_matrix_view<CodeT, int64_t>(
        codes.data_handle() + start * padded, count, padded);
      std::optional<raft::device_matrix_view<float, int64_t>> f;
      if (factors) {
        f = raft::make_device_matrix_view<float, int64_t>(
          factors->data_handle() + start * kNumFactors, count, kNumFactors);
      }
      float* d = delta ? delta->data_handle() + start : nullptr;
      float* v = vl ? vl->data_handle() + start : nullptr;
      if (residual_input) {
        detail::quantize_on_residuals(
          stream.get(),
          raft::make_device_matrix_view<const float, int64_t>(data, count, padded),
          raft::make_const_mdspan(rotated_c.view()),
          state.encoder,
          out,
          f,
          d,
          v);
      } else {
        detail::quantize_data(
          res,
          raft::make_device_matrix_view<const float, int64_t>(data, count, dim),
          state,
          out,
          f,
          raft::make_device_matrix_view<float, int64_t>(scratch.data_handle(), count, padded),
          rotated_c.view(),
          d,
          v);
      }
    });
  }
}

template CUVS_EXPORT void quantize_into<uint8_t>(
  raft::resources const&,
  quantizer_view<const float>,
  raft::device_matrix_view<const float, int64_t>,
  cuvs::device_rabitq_dataset<float, int64_t, float, uint8_t>::data_view_type,
  bool,
  std::optional<raft::device_vector_view<const float, int64_t>>);

template CUVS_EXPORT void quantize_into<uint8_t>(
  raft::resources const&,
  quantizer_view<const float>,
  raft::host_matrix_view<const float, int64_t>,
  cuvs::device_rabitq_dataset<float, int64_t, float, uint8_t>::data_view_type,
  bool,
  std::optional<raft::device_vector_view<const float, int64_t>>);

template CUVS_EXPORT void quantize_into<uint16_t>(
  raft::resources const&,
  quantizer_view<const float>,
  raft::device_matrix_view<const float, int64_t>,
  cuvs::device_rabitq_dataset<float, int64_t, float, uint16_t>::data_view_type,
  bool,
  std::optional<raft::device_vector_view<const float, int64_t>>);

template CUVS_EXPORT void quantize_into<uint16_t>(
  raft::resources const&,
  quantizer_view<const float>,
  raft::host_matrix_view<const float, int64_t>,
  cuvs::device_rabitq_dataset<float, int64_t, float, uint16_t>::data_view_type,
  bool,
  std::optional<raft::device_vector_view<const float, int64_t>>);

}  // namespace detail

template <typename CodeT>
auto quantize(raft::resources const& res,
              params const& p,
              raft::device_matrix_view<const float, int64_t> input,
              factor_mode mode,
              std::optional<raft::device_vector_view<const float, int64_t>> centroid)
  -> cuvs::device_rabitq_dataset<float, int64_t, float, CodeT>
{
  check_request<CodeT>(p, input.extent(1), input, mode, centroid);
  return quantize_impl<CodeT>(res, make_quantizer(res, p, input.extent(1)), input, mode, centroid);
}

template CUVS_EXPORT auto quantize<uint8_t>(
  raft::resources const&,
  params const&,
  raft::device_matrix_view<const float, int64_t>,
  factor_mode,
  std::optional<raft::device_vector_view<const float, int64_t>>)
  -> cuvs::device_rabitq_dataset<float, int64_t, float, uint8_t>;

template CUVS_EXPORT auto quantize<uint16_t>(
  raft::resources const&,
  params const&,
  raft::device_matrix_view<const float, int64_t>,
  factor_mode,
  std::optional<raft::device_vector_view<const float, int64_t>>)
  -> cuvs::device_rabitq_dataset<float, int64_t, float, uint16_t>;

template <typename CodeT>
auto quantize(raft::resources const& res,
              quantizer_view<const float> state,
              raft::device_matrix_view<const float, int64_t> input,
              factor_mode mode) -> cuvs::device_rabitq_dataset<float, int64_t, float, CodeT>
{
  check_state(state);
  check_request<CodeT>(
    state.encoder.params_quantizer, state.encoder.dim, input, mode, state.centroid);
  return quantize_impl<CodeT>(res, copy_quantizer(res, state), input, mode, state.centroid);
}

template CUVS_EXPORT auto quantize<uint8_t>(raft::resources const&,
                                            quantizer_view<const float>,
                                            raft::device_matrix_view<const float, int64_t>,
                                            factor_mode)
  -> cuvs::device_rabitq_dataset<float, int64_t, float, uint8_t>;

template CUVS_EXPORT auto quantize<uint16_t>(raft::resources const&,
                                             quantizer_view<const float>,
                                             raft::device_matrix_view<const float, int64_t>,
                                             factor_mode)
  -> cuvs::device_rabitq_dataset<float, int64_t, float, uint16_t>;

template <typename CodeT>
auto quantize(raft::resources const& res,
              params const& p,
              raft::host_matrix_view<const float, int64_t> input,
              factor_mode mode,
              std::optional<raft::device_vector_view<const float, int64_t>> centroid)
  -> cuvs::device_rabitq_dataset<float, int64_t, float, CodeT>
{
  check_request<CodeT>(p, input.extent(1), input, mode, centroid);
  return quantize_impl<CodeT>(res, make_quantizer(res, p, input.extent(1)), input, mode, centroid);
}

template CUVS_EXPORT auto quantize<uint8_t>(
  raft::resources const&,
  params const&,
  raft::host_matrix_view<const float, int64_t>,
  factor_mode,
  std::optional<raft::device_vector_view<const float, int64_t>>)
  -> cuvs::device_rabitq_dataset<float, int64_t, float, uint8_t>;

template CUVS_EXPORT auto quantize<uint16_t>(
  raft::resources const&,
  params const&,
  raft::host_matrix_view<const float, int64_t>,
  factor_mode,
  std::optional<raft::device_vector_view<const float, int64_t>>)
  -> cuvs::device_rabitq_dataset<float, int64_t, float, uint16_t>;

template <typename CodeT>
auto quantize(raft::resources const& res,
              quantizer_view<const float> state,
              raft::host_matrix_view<const float, int64_t> input,
              factor_mode mode) -> cuvs::device_rabitq_dataset<float, int64_t, float, CodeT>
{
  check_state(state);
  check_request<CodeT>(
    state.encoder.params_quantizer, state.encoder.dim, input, mode, state.centroid);
  return quantize_impl<CodeT>(res, copy_quantizer(res, state), input, mode, state.centroid);
}

template CUVS_EXPORT auto quantize<uint8_t>(raft::resources const&,
                                            quantizer_view<const float>,
                                            raft::host_matrix_view<const float, int64_t>,
                                            factor_mode)
  -> cuvs::device_rabitq_dataset<float, int64_t, float, uint8_t>;

template CUVS_EXPORT auto quantize<uint16_t>(raft::resources const&,
                                             quantizer_view<const float>,
                                             raft::host_matrix_view<const float, int64_t>,
                                             factor_mode)
  -> cuvs::device_rabitq_dataset<float, int64_t, float, uint16_t>;

template <typename CodeT>
auto quantize_residuals(raft::resources const& res,
                        quantizer_view<const float> state,
                        raft::device_matrix_view<const float, int64_t> residuals,
                        factor_mode mode)
  -> cuvs::device_rabitq_dataset<float, int64_t, float, CodeT>
{
  check_state(state);
  check_request<CodeT>(
    state.encoder.params_quantizer, state.encoder.dim, residuals, mode, state.centroid, true);
  return quantize_impl<CodeT>(
    res, copy_quantizer(res, state), residuals, mode, state.centroid, true);
}

template CUVS_EXPORT auto quantize_residuals<uint8_t>(
  raft::resources const&,
  quantizer_view<const float>,
  raft::device_matrix_view<const float, int64_t>,
  factor_mode) -> cuvs::device_rabitq_dataset<float, int64_t, float, uint8_t>;

template CUVS_EXPORT auto quantize_residuals<uint16_t>(
  raft::resources const&,
  quantizer_view<const float>,
  raft::device_matrix_view<const float, int64_t>,
  factor_mode) -> cuvs::device_rabitq_dataset<float, int64_t, float, uint16_t>;

void rotate(raft::resources const& res,
            rotator_view<const float> rotator,
            raft::device_matrix_view<const float, int64_t, raft::row_major> in,
            raft::device_matrix_view<float, int64_t, raft::row_major> out)
{
  check_rotator(rotator);
  const int64_t n_rows = in.extent(0);
  RAFT_EXPECTS(n_rows >= 0 && n_rows <= std::numeric_limits<int>::max(),
               "rabitq::rotate: row count must fit in int");
  RAFT_EXPECTS(out.extent(0) == n_rows, "rabitq::rotate: in and out must have the same row count");
  RAFT_EXPECTS(in.extent(1) > 0 && in.extent(1) <= rotator.padded_dim,
               "rabitq::rotate: input width must be in [1, rotator.padded_dim]");
  RAFT_EXPECTS(out.extent(1) == rotator.padded_dim,
               "rabitq::rotate: output width must equal rotator.padded_dim");
  if (n_rows == 0) { return; }
  const auto input_begin  = reinterpret_cast<uintptr_t>(in.data_handle());
  const auto output_begin = reinterpret_cast<uintptr_t>(out.data_handle());
  const auto input_bytes  = static_cast<uint64_t>(in.size()) * sizeof(float);
  const auto output_bytes = static_cast<uint64_t>(out.size()) * sizeof(float);
  const bool disjoint     = input_begin <= output_begin ? output_begin - input_begin >= input_bytes
                                                        : input_begin - output_begin >= output_bytes;
  RAFT_EXPECTS(disjoint || (input_begin == output_begin && in.extent(1) == rotator.padded_dim &&
                            detail::supports_inplace_rotate(rotator)),
               "rabitq::rotate: overlapping views require exact in-place, already-padded input and "
               "rotator_kind::fht_kac");
  detail::rotate(res, rotator, in, out);
}

}  // namespace cuvs::preprocessing::quantize::rabitq
