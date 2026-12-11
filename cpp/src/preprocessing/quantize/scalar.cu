/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/core/cuda_fp16.hpp>
#include <cuvs/core/dataset/sq.hpp>

#include "./detail/scalar.cuh"

#include <cuvs/preprocessing/quantize/scalar.hpp>

namespace cuvs::preprocessing::quantize::scalar {

quantizer::quantizer(double min, double max) : value{global_type{min, max}}
{
  detail::validate_global_bounds(min, max);
}

quantizer::quantizer(raft::resources const& res,
                     raft::device_vector_view<const double, int64_t> mins,
                     raft::device_vector_view<const double, int64_t> maxs)
{
  RAFT_EXPECTS(mins.extent(0) > 0 && mins.extent(0) == maxs.extent(0),
               "Bounds must be nonempty and have equal lengths");
  auto minima = raft::make_device_vector<double, int64_t>(res, mins.extent(0));
  auto maxima = raft::make_device_vector<double, int64_t>(res, maxs.extent(0));
  raft::copy(res, minima.view(), mins);
  raft::copy(res, maxima.view(), maxs);
  value = detail::checked_bounds(res, std::move(minima), std::move(maxima));
}

quantizer::quantizer(raft::resources const& res,
                     raft::device_vector_view<const double, int64_t> mins,
                     double width)
{
  RAFT_EXPECTS(mins.extent(0) > 0, "Bounds must be nonempty");
  auto minima = raft::make_device_vector<double, int64_t>(res, mins.extent(0));
  raft::copy(res, minima.view(), mins);
  value = detail::checked_bounds(res, std::move(minima), width);
}

template <typename T>
device_sq_dataset<T, int64_t, T> make_sq_dataset(raft::resources const& res,
                                                 params params,
                                                 raft::device_matrix_view<const T, int64_t> dataset,
                                                 bool compute_max_error)
{
  using result_type = device_sq_dataset<T, int64_t, T>;
  auto quantizer    = train(res, params, dataset);
  auto codes = raft::make_device_matrix<int8_t, int64_t>(res, dataset.extent(0), dataset.extent(1));
  auto error = std::numeric_limits<reconstruction_error_t<T>>::infinity();
  if (compute_max_error) {
    error = detail::max_error<T, int8_t>(res, quantizer.view(), dataset, 0, true, codes.view());
  } else {
    transform(res, quantizer.view(), dataset, codes.view());
  }
  return result_type{std::move(codes),
                     typename result_type::manifest_type{std::move(quantizer), error}};
}

#define CUVS_INST_QUANTIZATION(T, QuantI)                                                         \
  template CUVS_EXPORT device_sq_dataset<T, int64_t, T> make_sq_dataset<T>(                       \
    raft::resources const&, params, raft::device_matrix_view<const T, int64_t>, bool);            \
  auto train(raft::resources const& res,                                                          \
             const params params,                                                                 \
             raft::device_matrix_view<const T, int64_t> dataset) -> quantizer                     \
  {                                                                                               \
    return detail::train<T>(res, params, dataset);                                                \
  }                                                                                               \
  auto train(raft::resources const& res,                                                          \
             const params params,                                                                 \
             raft::host_matrix_view<const T, int64_t> dataset) -> quantizer                       \
  {                                                                                               \
    return detail::train<T>(res, params, dataset);                                                \
  }                                                                                               \
  reconstruction_error_t<T> compute_max_error(raft::resources const& res,                         \
                                              quantizer_view<const double> quantizer,             \
                                              raft::device_matrix_view<const T, int64_t> dataset) \
  {                                                                                               \
    return detail::max_error<T, QuantI>(res, quantizer, dataset, 0);                              \
  }                                                                                               \
  reconstruction_error_t<T> compute_max_error(raft::resources const& res,                         \
                                              quantizer_view<const double> quantizer,             \
                                              raft::host_matrix_view<const T, int64_t> dataset,   \
                                              int64_t device_buffer_samples)                      \
  {                                                                                               \
    return detail::max_error<T, QuantI>(res, quantizer, dataset, device_buffer_samples);          \
  }                                                                                               \
  void transform(raft::resources const& res,                                                      \
                 quantizer_view<const double> quantizer,                                          \
                 raft::device_matrix_view<const T, int64_t> dataset,                              \
                 raft::device_matrix_view<QuantI, int64_t> out)                                   \
  {                                                                                               \
    detail::apply_quantizer<T, QuantI>(res, quantizer, dataset, out);                             \
  }                                                                                               \
  void transform(raft::resources const& res,                                                      \
                 quantizer_view<const double> quantizer,                                          \
                 raft::device_matrix_view<const T, int64_t> dataset,                              \
                 raft::device_matrix_view<QuantI, int64_t> out,                                   \
                 raft::device_vector_view<reconstruction_error_t<T>, int64_t> row_errors)         \
  {                                                                                               \
    detail::transform_with_errors<T, QuantI>(res, quantizer, dataset, out, row_errors);           \
  }                                                                                               \
  void transform(raft::resources const& res,                                                      \
                 quantizer_view<const double> quantizer,                                          \
                 raft::host_matrix_view<const T, int64_t> dataset,                                \
                 raft::host_matrix_view<QuantI, int64_t> out)                                     \
  {                                                                                               \
    detail::apply_quantizer<T, QuantI>(res, quantizer, dataset, out);                             \
  }                                                                                               \
  void inverse_transform(raft::resources const& res,                                              \
                         quantizer_view<const double> quantizer,                                  \
                         raft::device_matrix_view<const QuantI, int64_t> dataset,                 \
                         raft::device_matrix_view<T, int64_t> out)                                \
  {                                                                                               \
    detail::apply_quantizer<T, QuantI>(res, quantizer, dataset, out);                             \
  }                                                                                               \
  void inverse_transform(raft::resources const& res,                                              \
                         quantizer_view<const double> quantizer,                                  \
                         raft::host_matrix_view<const QuantI, int64_t> dataset,                   \
                         raft::host_matrix_view<T, int64_t> out)                                  \
  {                                                                                               \
    detail::apply_quantizer<T, QuantI>(res, quantizer, dataset, out);                             \
  }                                                                                               \
  auto make_sq_dataset(raft::resources const& res,                                                \
                       params params,                                                             \
                       raft::host_matrix_view<const T, int64_t> dataset,                          \
                       bool compute_max_error) -> device_sq_dataset<T, int64_t, T>                \
  {                                                                                               \
    using result_type = device_sq_dataset<T, int64_t, T>;                                         \
    auto codes =                                                                                  \
      raft::make_device_matrix<int8_t, int64_t>(res, dataset.extent(0), dataset.extent(1));       \
    auto quantizer = detail::train<T>(res, params, dataset);                                      \
    /* The encoding pass also measures the error when requested. */                               \
    auto error = detail::max_error<T, QuantI>(res,                                                \
                                              quantizer.view(),                                   \
                                              dataset,                                            \
                                              params.device_buffer_samples,                       \
                                              compute_max_error,                                  \
                                              codes.view());                                      \
    return result_type{std::move(codes),                                                          \
                       typename result_type::manifest_type{std::move(quantizer), error}};         \
  }

CUVS_INST_QUANTIZATION(double, int8_t);
CUVS_INST_QUANTIZATION(float, int8_t);
CUVS_INST_QUANTIZATION(half, int8_t);

#undef CUVS_INST_QUANTIZATION

}  // namespace cuvs::preprocessing::quantize::scalar
