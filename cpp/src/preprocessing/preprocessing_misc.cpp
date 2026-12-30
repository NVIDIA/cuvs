/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../core/detail/shared_primitives.hpp"
#include "../neighbors/detail/ann_utils.cuh"
#include "pca/detail/pca_kernels.hpp"
#include "quantize/bbq_kernels.hpp"
#include "quantize/detail/rabitq/pipeline.cuh"
#include "quantize/detail/rabitq/quantize.cuh"
#include "quantize/detail/rabitq/rescale_search.cuh"
#include "quantize/detail/rabitq/rotator.cuh"
#include "spectral/detail/spectral_embedding_kernels.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <cusolverDn.h>
#include <cusparse.h>
#include <cuvs/core/dataset/bbq.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/all_neighbors.hpp>
#include <cuvs/preprocessing/pca.hpp>
#include <cuvs/preprocessing/quantize/rabitq.hpp>
#include <cuvs/preprocessing/spectral_embedding.hpp>
#include <limits>
#include <numeric>
#include <optional>
#include <raft/core/cublas_macros.hpp>
#include <raft/core/cusolver_macros.hpp>
#include <raft/core/cusparse_macros.hpp>
#include <raft/core/device_coo_matrix.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resource/cublas_handle.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/cusolver_dn_handle.hpp>
#include <raft/core/resource/cusparse_handle.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/device_properties.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/detail/cusolver_wrappers.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>
#include <random>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>
#include <type_traits>
#include <utility>
#include <vector>

namespace cuvs::preprocessing::pca {

#define CUVS_INST_PCA(LayoutT)                                                          \
  void fit(raft::resources const& handle,                                               \
           const params& config,                                                        \
           raft::device_matrix_view<float, int64_t, LayoutT> input,                     \
           raft::device_matrix_view<float, int64_t, LayoutT> components,                \
           raft::device_vector_view<float, int64_t> explained_var,                      \
           raft::device_vector_view<float, int64_t> explained_var_ratio,                \
           raft::device_vector_view<float, int64_t> singular_vals,                      \
           raft::device_vector_view<float, int64_t> mu,                                 \
           raft::device_scalar_view<float, int64_t> noise_vars,                         \
           bool flip_signs_based_on_U)                                                  \
  {                                                                                     \
    detail::pca_fit_dispatch<LayoutT>(handle,                                           \
                                      config,                                           \
                                      input,                                            \
                                      components,                                       \
                                      explained_var,                                    \
                                      explained_var_ratio,                              \
                                      singular_vals,                                    \
                                      mu,                                               \
                                      noise_vars,                                       \
                                      flip_signs_based_on_U);                           \
  }                                                                                     \
  void fit_transform(raft::resources const& handle,                                     \
                     const params& config,                                              \
                     raft::device_matrix_view<float, int64_t, LayoutT> input,           \
                     raft::device_matrix_view<float, int64_t, LayoutT> trans_input,     \
                     raft::device_matrix_view<float, int64_t, LayoutT> components,      \
                     raft::device_vector_view<float, int64_t> explained_var,            \
                     raft::device_vector_view<float, int64_t> explained_var_ratio,      \
                     raft::device_vector_view<float, int64_t> singular_vals,            \
                     raft::device_vector_view<float, int64_t> mu,                       \
                     raft::device_scalar_view<float, int64_t> noise_vars,               \
                     bool flip_signs_based_on_U)                                        \
  {                                                                                     \
    detail::pca_fit_transform_dispatch<LayoutT>(handle,                                 \
                                                config,                                 \
                                                input,                                  \
                                                trans_input,                            \
                                                components,                             \
                                                explained_var,                          \
                                                explained_var_ratio,                    \
                                                singular_vals,                          \
                                                mu,                                     \
                                                noise_vars,                             \
                                                flip_signs_based_on_U);                 \
  }                                                                                     \
  void transform(raft::resources const& handle,                                         \
                 const params& config,                                                  \
                 raft::device_matrix_view<float, int64_t, LayoutT> input,               \
                 raft::device_matrix_view<float, int64_t, LayoutT> components,          \
                 raft::device_vector_view<float, int64_t> singular_vals,                \
                 raft::device_vector_view<float, int64_t> mu,                           \
                 raft::device_matrix_view<float, int64_t, LayoutT> trans_input)         \
  {                                                                                     \
    detail::pca_transform_dispatch<LayoutT>(                                            \
      handle, config, input, components, singular_vals, mu, trans_input);               \
  }                                                                                     \
  void inverse_transform(raft::resources const& handle,                                 \
                         const params& config,                                          \
                         raft::device_matrix_view<float, int64_t, LayoutT> trans_input, \
                         raft::device_matrix_view<float, int64_t, LayoutT> components,  \
                         raft::device_vector_view<float, int64_t> singular_vals,        \
                         raft::device_vector_view<float, int64_t> mu,                   \
                         raft::device_matrix_view<float, int64_t, LayoutT> output)      \
  {                                                                                     \
    detail::pca_inverse_transform_dispatch<LayoutT>(                                    \
      handle, config, trans_input, components, singular_vals, mu, output);              \
  }

CUVS_INST_PCA(raft::col_major)
CUVS_INST_PCA(raft::row_major)

#undef CUVS_INST_PCA

}  // namespace cuvs::preprocessing::pca

namespace cuvs::preprocessing::spectral_embedding {
namespace detail {
namespace {

template <typename NNZType>
void create_connectivity_graph_impl(
  raft::resources const& handle,
  params spectral_embedding_config,
  raft::device_matrix_view<float, int, raft::row_major> dataset,
  raft::device_coo_matrix<float, int, int, NNZType>& connectivity_graph)
{
  const int n_samples = dataset.extent(0);
  const int k_search  = spectral_embedding_config.n_neighbors;

  auto d_indices   = raft::make_device_matrix<int64_t, int64_t>(handle, n_samples, k_search);
  auto d_distances = raft::make_device_matrix<float, int64_t>(handle, n_samples, k_search);

  cuvs::neighbors::all_neighbors::all_neighbors_params all_neighbors_params{
    .graph_build_params =
      cuvs::neighbors::graph_build_params::brute_force_params{
        .build_params = {{.metric = cuvs::distance::DistanceType::L2SqrtExpanded}}},
    .metric = cuvs::distance::DistanceType::L2SqrtExpanded};
  cuvs::neighbors::all_neighbors::build(handle,
                                        all_neighbors_params,
                                        raft::make_const_mdspan(dataset),
                                        d_indices.view(),
                                        d_distances.view());

  symmetrize_knn_to_coo<NNZType>(handle,
                                 raft::make_const_mdspan(d_indices.view()),
                                 d_distances.view(),
                                 n_samples,
                                 k_search,
                                 connectivity_graph);
}

}  // namespace
}  // namespace detail

void transform(raft::resources const& handle,
               params config,
               raft::device_matrix_view<float, int, raft::row_major> dataset,
               raft::device_matrix_view<float, int, raft::col_major> embedding)
{
  const int n_samples = dataset.extent(0);
  auto sym_coo_matrix =
    raft::make_device_coo_matrix<float, int, int, int64_t>(handle, n_samples, n_samples);
  detail::create_connectivity_graph_impl<int64_t>(handle, config, dataset, sym_coo_matrix);
  detail::transform_coo_raft<float, int64_t>(handle, config, sym_coo_matrix.view(), embedding);
}

void transform(raft::resources const& handle,
               params config,
               raft::device_coo_matrix_view<float, int, int, int64_t> connectivity_graph,
               raft::device_matrix_view<float, int, raft::col_major> embedding)
{
  detail::transform_coo_raft<float, int64_t>(handle, config, connectivity_graph, embedding);
}

void transform(raft::resources const& handle,
               params config,
               raft::device_coo_matrix_view<float, int, int, int> connectivity_graph,
               raft::device_matrix_view<float, int, raft::col_major> embedding)
{
  detail::transform_coo_raft<float, int>(handle, config, connectivity_graph, embedding);
}

void transform(raft::resources const& handle,
               params config,
               raft::device_coo_matrix_view<double, int, int, int64_t> connectivity_graph,
               raft::device_matrix_view<double, int, raft::col_major> embedding)
{
  detail::transform_coo_raft<double, int64_t>(handle, config, connectivity_graph, embedding);
}

void transform(raft::resources const& handle,
               params config,
               raft::device_coo_matrix_view<double, int, int, int> connectivity_graph,
               raft::device_matrix_view<double, int, raft::col_major> embedding)
{
  detail::transform_coo_raft<double, int>(handle, config, connectivity_graph, embedding);
}

namespace helpers {

void create_connectivity_graph(raft::resources const& handle,
                               params spectral_embedding_config,
                               raft::device_matrix_view<float, int, raft::row_major> dataset,
                               raft::device_coo_matrix<float, int, int, int>& connectivity_graph)
{
  detail::create_connectivity_graph_impl<int>(
    handle, spectral_embedding_config, dataset, connectivity_graph);
}

}  // namespace helpers
}  // namespace cuvs::preprocessing::spectral_embedding

namespace cuvs::preprocessing::quantize::bbq::detail {
/** Lucene stores ||x - c||^2 as the correction for euclidean metrics and x.c for the rest. */
constexpr bool is_euclidean(cuvs::distance::DistanceType metric)
{
  return metric == cuvs::distance::DistanceType::L2Expanded ||
         metric == cuvs::distance::DistanceType::L2SqrtExpanded;
}

inline void quantize_rows(raft::resources const& res,
                          const cuvs::preprocessing::quantize::bbq::params& params,
                          bbq_code_layout layout,
                          raft::device_matrix_view<const float, int64_t, raft::row_major> dataset,
                          const float* centroid,
                          quantizer_output out)
{
  const bool stage_centroid = dataset.extent(1) * sizeof(float) <=
                              raft::resource::get_device_properties(res).sharedMemPerBlock;
  auto launch = [&]<uint32_t bits, bool packed = false>() {
    launch_quantize_kernel<bits, packed>(dataset.data_handle(),
                                         dataset.extent(0),
                                         dataset.extent(1),
                                         centroid,
                                         stage_centroid,
                                         is_euclidean(params.metric),
                                         params.lambda,
                                         params.iters,
                                         out,
                                         raft::resource::get_cuda_stream(res).get());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  };
  switch (layout) {
    case bbq_code_layout::packed_1b: return launch.operator()<1>();
    case bbq_code_layout::transposed_2b: return launch.operator()<2>();
    case bbq_code_layout::transposed_4b: return launch.operator()<4>();
    case bbq_code_layout::packed_4b: return launch.operator()<4, true>();
    case bbq_code_layout::packed_7b: return launch.operator()<7>();
    case bbq_code_layout::packed_8b: return launch.operator()<8>();
  }
  RAFT_FAIL("Unknown BBQ code layout %d", static_cast<int>(layout));
}
/**
 * Computes into @p quant the single centroid shared by every row, as Lucene and Elasticsearch do.
 */
inline void build(raft::resources const& res,
                  raft::device_matrix_view<const float, int64_t, raft::row_major> dataset,
                  quantizer_view<float> quant)
{
  const auto n_rows = dataset.extent(0);
  const auto dim    = dataset.extent(1);
  RAFT_EXPECTS(n_rows > 0 && dim > 0, "BBQ build needs a non-empty dataset");
  RAFT_EXPECTS(dim == static_cast<int64_t>(quant.dim()),
               "BBQ build: the dataset has %lld dimensions, the quantizer has room for %u",
               static_cast<long long>(dim),
               quant.dim());

  cuvs::core::detail::column_mean(res, dataset, quant.centroid.data_handle());
  cuvs::core::detail::row_l2_norm(
    res, quant.centroid.data_handle(), quant.centroid_norm_sq.data_handle(), 1, dim, false);
}

/**
 * Allocates an uninitialized BBQ dataset of @p n_rows rows of @p dim components, encoded in
 * the layout of @p params for its metric.
 */
inline auto make_dataset(raft::resources const& res,
                         const cuvs::preprocessing::quantize::bbq::params& params,
                         int64_t n_rows,
                         uint32_t dim) -> cuvs::device_bbq_dataset<float, int64_t>
{
  RAFT_EXPECTS(n_rows >= 0 && dim > 0, "a BBQ dataset needs a non-negative row count and a dim");
  using data_type = typename cuvs::device_bbq_dataset<float, int64_t>::data_type;
  data_type data{raft::make_device_matrix<uint8_t, int64_t>(
                   res, n_rows, get_encoded_row_length(dim, params.layout)),
                 raft::make_device_vector<float, int64_t>(res, n_rows),
                 raft::make_device_vector<float, int64_t>(res, n_rows),
                 raft::make_device_vector<float, int64_t>(res, n_rows),
                 raft::make_device_vector<int32_t, int64_t>(res, n_rows),
                 raft::make_device_vector<float, int64_t>(res, n_rows),
                 raft::make_device_vector<float, int64_t>(res, n_rows),
                 raft::make_device_vector<float, int64_t>(res, n_rows)};
  return cuvs::device_bbq_dataset<float, int64_t>{
    std::move(data), quantizer<float>{res, dim, params.layout, params.metric}};
}

/** Checks that @p encoding holds @p n_rows rows of @p dim components encoded in @p layout. */
template <typename EncodingT>
void check_encoding_shape(const EncodingT& encoding,
                          bbq_code_layout layout,
                          int64_t n_rows,
                          uint32_t dim)
{
  RAFT_EXPECTS(encoding.codes.extent(0) == n_rows &&
                 encoding.codes.extent(1) == get_encoded_row_length(dim, layout),
               "BBQ transform: the codes of the output are not [%lld, %u]",
               static_cast<long long>(n_rows),
               get_encoded_row_length(dim, layout));
  RAFT_EXPECTS(
    encoding.lower_intervals.extent(0) == n_rows && encoding.upper_intervals.extent(0) == n_rows &&
      encoding.additional_corrections.extent(0) == n_rows &&
      encoding.quantized_component_sums.extent(0) == n_rows &&
      encoding.dequant_delta.extent(0) == n_rows &&
      encoding.dequant_sum_delta.extent(0) == n_rows && encoding.row_norm.extent(0) == n_rows,
    "BBQ transform: the per-row vectors of the output do not have %lld rows",
    static_cast<long long>(n_rows));
}

/**
 * Quantizes @p dataset into @p out, against the centroid and in the layout of the quantizer in
 * the manifest of @p out. Writes the codes together with the per-row corrections search needs.
 */
inline void transform(raft::resources const& res,
                      const cuvs::preprocessing::quantize::bbq::params& params,
                      raft::device_matrix_view<const float, int64_t, raft::row_major> dataset,
                      cuvs::device_bbq_dataset<float, int64_t>::view_type out)
{
  constexpr int64_t kMaxQuantizeRows =
    kQuantizeRowsPerBlock * int64_t{std::numeric_limits<int32_t>::max()};
  const auto n_rows = dataset.extent(0);
  const auto dim    = dataset.extent(1);
  RAFT_EXPECTS(n_rows > 0 && dim > 0, "BBQ transform needs a non-empty dataset");
  RAFT_EXPECTS(n_rows <= kMaxQuantizeRows,
               "BBQ transform: at most %lld rows are supported, got %lld",
               static_cast<long long>(kMaxQuantizeRows),
               static_cast<long long>(n_rows));
  const auto* rows = dataset.data_handle();
  const bool is_aligned =
    dim % 4 == 0 ? reinterpret_cast<uintptr_t>(rows) % alignof(float4) == 0
                 : (dim % 2 == 0 ? reinterpret_cast<uintptr_t>(rows) % alignof(float2) == 0 : true);
  RAFT_EXPECTS(is_aligned, "BBQ transform: the dataset is not aligned");

  const auto data     = out.data_view();
  const auto manifest = out.manifest_view();
  RAFT_EXPECTS(dim == static_cast<int64_t>(manifest.dim()),
               "BBQ transform: the dataset has %lld dimensions, the quantizer of the output %u",
               static_cast<long long>(dim),
               manifest.dim());
  RAFT_EXPECTS(manifest.metric == params.metric,
               "BBQ transform: the output was made for a different metric than params ask for");
  RAFT_EXPECTS(manifest.layout == params.layout,
               "BBQ transform: the output has layout %d, params ask for %d",
               static_cast<int>(manifest.layout),
               static_cast<int>(params.layout));
  check_encoding_shape(data, manifest.layout, n_rows, manifest.dim());

  RAFT_CUDA_TRY(cudaMemsetAsync(
    data.codes.data_handle(), 0, data.codes.size(), raft::resource::get_cuda_stream(res).get()));
  quantize_rows(res,
                params,
                manifest.layout,
                dataset,
                manifest.centroid.data_handle(),
                quantizer_output{data.codes.data_handle(),
                                 static_cast<uint32_t>(data.codes.extent(1)),
                                 data.lower_intervals.data_handle(),
                                 data.upper_intervals.data_handle(),
                                 data.additional_corrections.data_handle(),
                                 data.quantized_component_sums.data_handle(),
                                 data.row_norm.data_handle()});
  helpers::resolve_dequant_factors(res,
                                   data.dequant_delta,
                                   data.dequant_sum_delta,
                                   raft::make_const_mdspan(data.lower_intervals),
                                   raft::make_const_mdspan(data.upper_intervals),
                                   raft::make_const_mdspan(data.quantized_component_sums),
                                   manifest.layout);
}
}  // namespace cuvs::preprocessing::quantize::bbq::detail
namespace cuvs::preprocessing::quantize::bbq {
namespace helpers {
void resolve_dequant_factors(
  raft::resources const& res,
  raft::device_vector_view<float, int64_t> dequant_delta,
  raft::device_vector_view<float, int64_t> dequant_sum_delta,
  raft::device_vector_view<const float, int64_t> lower_intervals,
  raft::device_vector_view<const float, int64_t> upper_intervals,
  raft::device_vector_view<const int32_t, int64_t> quantized_component_sums,
  bbq_code_layout layout)
{
  const auto n_rows = dequant_delta.extent(0);
  RAFT_EXPECTS(dequant_sum_delta.extent(0) == n_rows && lower_intervals.extent(0) == n_rows &&
                 upper_intervals.extent(0) == n_rows &&
                 quantized_component_sums.extent(0) == n_rows,
               "resolve_dequant_factors: all vectors must have the same length");
  const float scale = 1.0f / static_cast<float>((uint32_t{1} << get_bit_width(layout)) - 1);
  auto* sum_delta   = dequant_sum_delta.data_handle();
  detail::launch_dequant_factors(dequant_delta.data_handle(),
                                 sum_delta,
                                 lower_intervals.data_handle(),
                                 upper_intervals.data_handle(),
                                 quantized_component_sums.data_handle(),
                                 n_rows,
                                 scale,
                                 raft::resource::get_cuda_stream(res).get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}
}  // namespace helpers

void build(raft::resources const& res,
           raft::device_matrix_view<const float, int64_t> dense_dataset,
           quantizer_view<float> quantizer)
{
  detail::build(res, dense_dataset, quantizer);
}

cuvs::device_bbq_dataset<float, int64_t> make_device_bbq_dataset(raft::resources const& res,
                                                                 const params params,
                                                                 int64_t n_rows,
                                                                 uint32_t dim)
{
  return detail::make_dataset(res, params, n_rows, dim);
}

void transform(raft::resources const& res,
               const params params,
               raft::device_matrix_view<const float, int64_t> dense_dataset,
               cuvs::device_bbq_dataset<float, int64_t>::view_type out)
{
  detail::transform(res, params, dense_dataset, out);
}
}  // namespace cuvs::preprocessing::quantize::bbq

namespace cuvs::preprocessing::quantize::rabitq {

namespace {

/** Largest `ex_bits` the detail layer's tight-start table covers. */
constexpr uint32_t kMaxExBits = 8;

/** Number of per-vector factors in the full-factor output mode. */
constexpr int64_t kNumFactors = 3;

void check_params(params const& p)
{
  RAFT_EXPECTS(p.ex_bits <= kMaxExBits, "rabitq: params.ex_bits must be in [0, 8]");
  RAFT_EXPECTS(p.coarse_samples >= 1 && p.fine_samples >= 1,
               "rabitq: params.coarse_samples and params.fine_samples must be >= 1");
}

void check_rotator(rabitq::rotator<float> const& rot)
{
  RAFT_EXPECTS(rot.padded_dim > 0,
               "rabitq: rotator is not initialized (padded_dim == 0); use make_rotator()");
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

void check_encoder(rabitq::encoder const& q)
{
  RAFT_EXPECTS(q.dim > 0, "rabitq: encoder is not initialized (dim == 0); use make_encoder()");
  RAFT_EXPECTS(q.padded_dim == detail::padded_dim(q.dim),
               "rabitq: encoder.padded_dim is inconsistent with encoder.dim");
  check_params(q.params_quantizer);
}

/** The encoder and the rotator must agree on the padded working dimension. */
void check_peers(rabitq::encoder const& q, rabitq::rotator<float> const& rot)
{
  check_encoder(q);
  check_rotator(rot);
  RAFT_EXPECTS(rot.padded_dim == q.padded_dim,
               "rabitq: rotator.padded_dim must match encoder.padded_dim");
}

/** One code element per padded dimension, each holding an `ex_bits + 1` bit value. */
template <typename CodeT>
void check_codes(rabitq::encoder const& q,
                 int64_t n_rows,
                 raft::device_matrix_view<CodeT, int64_t, raft::row_major> codes)
{
  constexpr uint32_t kCodeBits = sizeof(CodeT) * 8;
  RAFT_EXPECTS(q.params_quantizer.ex_bits + 1 <= kCodeBits,
               "rabitq: the code element type is too narrow for ex_bits + 1 bits");
  RAFT_EXPECTS(codes.extent(0) == n_rows, "rabitq: codes.extent(0) must match the row count");
  RAFT_EXPECTS(codes.extent(1) == q.padded_dim,
               "rabitq: codes.extent(1) must equal encoder.padded_dim");
}

void check_rows(int64_t n_rows)
{
  RAFT_EXPECTS(n_rows >= 0 && n_rows <= static_cast<int64_t>(std::numeric_limits<int>::max()),
               "rabitq: the number of rows passed in a single call must fit in a 32-bit int; "
               "process larger datasets in batches");
}

void check_delta_vl(int64_t n_rows,
                    raft::device_vector_view<float, int64_t> delta,
                    raft::device_vector_view<float, int64_t> vl)
{
  RAFT_EXPECTS(delta.extent(0) == n_rows && vl.extent(0) == n_rows,
               "rabitq: delta and vl must hold one element per row");
}

void check_factors(int64_t n_rows,
                   raft::device_matrix_view<float, int64_t, raft::row_major> factors)
{
  RAFT_EXPECTS(factors.extent(0) == n_rows && factors.extent(1) == kNumFactors,
               "rabitq: factors must be a n_rows x 3 matrix");
}

/**
 * Calculate the number of rows per internal transform() batch.
 *
 * Every stage after the input read (pad, rotate, centroid subtraction, quantize)
 * sweeps the batch's `batch x padded_dim` residual scratch, so a batch whose
 * scratch fits in ~3/8 of the L2 cache keeps those passes in L2 instead of DRAM:
 * 1.1-1.7x faster than one unbatched call for fht_kac on an RTX PRO 6000 (128 MB
 * L2). Below 2K rows the fixed per-batch cost outweighs that, and beyond 64K rows
 * (32K for a narrow matmul) nothing more is gained. A matmul rotator wider than
 * 256 is GEMM-bound instead and runs best on large batches. As in
 * IVF-PQ's extend, the batch is then halved until its scratch fits the free
 * workspace, here half of it: the rest covers the smaller temporaries (rotated
 * centroid, padding) and fragmentation. Host input adds `staging_row_bytes` per
 * row for the buffers its rows are copied into.
 */
[[nodiscard]] auto get_transform_batch_size(raft::resources const& res,
                                            rabitq::encoder const& q,
                                            rabitq::rotator<float> const& rot,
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
  // matmul pads into a second batch x padded_dim temporary (pad_and_rotate).
  const size_t row_bytes =
    row_floats * sizeof(float) * (matmul && q.dim != q.padded_dim ? 2 : 1) + staging_row_bytes;
  const size_t budget = raft::resource::get_workspace_free_bytes(res) / 2;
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
      quantize_batch(b.data(), static_cast<int64_t>(b.offset()), static_cast<int64_t>(b.size()));
      batches.prefetch_next_batch();
      // The last prefetch_next_batch() returns without waiting for res's stream,
      // and the buffers are freed on the pool stream: wait for the kernels still
      // reading them, as IVF-SQ's extend does.
      if (prefetch) { raft::resource::sync_stream(res); }
    }
  }
}

template <typename CodeT, typename Accessor>
void transform_impl(raft::resources const& res,
                    rabitq::encoder const& q,
                    rabitq::rotator<float> const& rot,
                    dataset_view<Accessor> dataset,
                    std::optional<raft::device_vector_view<const float, int64_t>> centroid,
                    raft::device_matrix_view<CodeT, int64_t, raft::row_major> codes,
                    raft::device_vector_view<float, int64_t> delta,
                    raft::device_vector_view<float, int64_t> vl)
{
  const int64_t n_rows = dataset.extent(0);
  check_peers(q, rot);
  RAFT_EXPECTS(dataset.extent(1) == q.dim,
               "rabitq::transform: dataset.extent(1) must equal encoder.dim");
  check_codes(q, n_rows, codes);
  check_delta_vl(n_rows, delta, vl);
  if (centroid.has_value()) {
    RAFT_EXPECTS(centroid->extent(0) == q.dim,
                 "rabitq::transform: centroid must hold encoder.dim elements");
  }
  if (n_rows == 0) { return; }

  auto stream    = raft::resource::get_cuda_stream(res);
  auto workspace = raft::resource::get_workspace_resource_ref(res);
  const int64_t batch =
    get_transform_batch_size(res, q, rot, n_rows, staging_row_bytes<Accessor>(res, q.dim));
  rmm::device_uvector<float> residuals(
    static_cast<size_t>(batch) * static_cast<size_t>(q.padded_dim), stream, workspace);
  rmm::device_uvector<float> rotated_centroid(
    centroid.has_value() ? static_cast<size_t>(q.padded_dim) : 0, stream, workspace);

  // Rows are quantized independently, so batching only bounds the scratch.
  for_each_batch(res, dataset, batch, [&](const float* rows, int64_t r0, int64_t n) {
    detail::quantize_data(
      res,
      raft::make_device_matrix_view<const float, int64_t>(rows, n, q.dim),
      rot.view(),
      centroid,
      raft::make_device_vector_view<float, int64_t>(rotated_centroid.data(),
                                                    static_cast<int64_t>(rotated_centroid.size())),
      static_cast<size_t>(q.params_quantizer.ex_bits),
      q.const_scaling_factor,
      q.params_quantizer.use_fast,
      raft::make_device_matrix_view<CodeT, int64_t>(
        codes.data_handle() + r0 * q.padded_dim, n, q.padded_dim),
      raft::make_device_vector_view<float, int64_t>(delta.data_handle() + r0, n),
      raft::make_device_vector_view<float, int64_t>(vl.data_handle() + r0, n),
      raft::make_device_matrix_view<float, int64_t>(residuals.data(), n, q.padded_dim),
      static_cast<int>(q.params_quantizer.delta_mode),
      static_cast<int>(q.params_quantizer.coarse_samples),
      static_cast<int>(q.params_quantizer.fine_samples));
  });
}

template <typename CodeT, typename Accessor>
void transform_full_impl(raft::resources const& res,
                         rabitq::encoder const& q,
                         rabitq::rotator<float> const& rot,
                         dataset_view<Accessor> dataset,
                         std::optional<raft::device_vector_view<const float, int64_t>> centroid,
                         raft::device_matrix_view<CodeT, int64_t, raft::row_major> codes,
                         raft::device_matrix_view<float, int64_t, raft::row_major> factors)
{
  const int64_t n_rows = dataset.extent(0);
  check_peers(q, rot);
  RAFT_EXPECTS(dataset.extent(1) == q.dim,
               "rabitq::transform: dataset.extent(1) must equal encoder.dim");
  check_codes(q, n_rows, codes);
  check_factors(n_rows, factors);
  if (centroid.has_value()) {
    RAFT_EXPECTS(centroid->extent(0) == q.dim,
                 "rabitq::transform: centroid must hold encoder.dim elements");
  }
  if (n_rows == 0) { return; }

  auto stream    = raft::resource::get_cuda_stream(res);
  auto workspace = raft::resource::get_workspace_resource_ref(res);
  const int64_t batch =
    get_transform_batch_size(res, q, rot, n_rows, staging_row_bytes<Accessor>(res, q.dim));
  rmm::device_uvector<float> residuals(
    static_cast<size_t>(batch) * static_cast<size_t>(q.padded_dim), stream, workspace);
  // The full-factor formula always reads the rotated centroid; the detail layer
  // zero-fills this buffer when no centroid is given.
  rmm::device_uvector<float> rotated_centroid(static_cast<size_t>(q.padded_dim), stream, workspace);

  // Rows are quantized independently, so batching only bounds the scratch.
  for_each_batch(res, dataset, batch, [&](const float* rows, int64_t r0, int64_t n) {
    detail::quantize_data_full(
      res,
      raft::make_device_matrix_view<const float, int64_t>(rows, n, q.dim),
      rot.view(),
      centroid,
      raft::make_device_vector_view<float, int64_t>(rotated_centroid.data(), q.padded_dim),
      static_cast<size_t>(q.params_quantizer.ex_bits),
      q.const_scaling_factor,
      q.params_quantizer.use_fast,
      raft::make_device_matrix_view<CodeT, int64_t>(
        codes.data_handle() + r0 * q.padded_dim, n, q.padded_dim),
      raft::make_device_matrix_view<float, int64_t>(
        factors.data_handle() + r0 * kNumFactors, n, kNumFactors),
      raft::make_device_matrix_view<float, int64_t>(residuals.data(), n, q.padded_dim),
      static_cast<int>(q.params_quantizer.coarse_samples),
      static_cast<int>(q.params_quantizer.fine_samples));
  });
}

template <typename CodeT>
void transform_residuals_impl(
  raft::resources const& res,
  rabitq::encoder const& q,
  raft::device_matrix_view<const float, int64_t, raft::row_major> residuals,
  raft::device_matrix_view<CodeT, int64_t, raft::row_major> codes,
  raft::device_vector_view<float, int64_t> delta,
  raft::device_vector_view<float, int64_t> vl)
{
  const int64_t n_rows = residuals.extent(0);
  check_encoder(q);
  check_rows(n_rows);
  RAFT_EXPECTS(residuals.extent(1) == q.padded_dim,
               "rabitq::transform_residuals: residuals.extent(1) must equal encoder.padded_dim");
  check_codes(q, n_rows, codes);
  check_delta_vl(n_rows, delta, vl);
  if (n_rows == 0) { return; }

  detail::quantize_fused_on_residuals(raft::resource::get_cuda_stream(res).get(),
                                      residuals,
                                      static_cast<size_t>(q.params_quantizer.ex_bits),
                                      q.const_scaling_factor,
                                      q.params_quantizer.use_fast,
                                      codes,
                                      delta,
                                      vl,
                                      static_cast<int>(q.params_quantizer.delta_mode),
                                      static_cast<int>(q.params_quantizer.coarse_samples),
                                      static_cast<int>(q.params_quantizer.fine_samples));
}

template <typename CodeT>
void transform_residuals_full_impl(
  raft::resources const& res,
  rabitq::encoder const& q,
  raft::device_matrix_view<const float, int64_t, raft::row_major> residuals,
  std::optional<raft::device_vector_view<const float, int64_t>> rotated_centroid,
  raft::device_matrix_view<CodeT, int64_t, raft::row_major> codes,
  raft::device_matrix_view<float, int64_t, raft::row_major> factors)
{
  const int64_t n_rows = residuals.extent(0);
  check_encoder(q);
  check_rows(n_rows);
  RAFT_EXPECTS(residuals.extent(1) == q.padded_dim,
               "rabitq::transform_residuals: residuals.extent(1) must equal encoder.padded_dim");
  check_codes(q, n_rows, codes);
  check_factors(n_rows, factors);
  if (rotated_centroid.has_value()) {
    RAFT_EXPECTS(
      rotated_centroid->extent(0) == q.padded_dim,
      "rabitq::transform_residuals: rotated_centroid must hold encoder.padded_dim elements");
  }
  if (n_rows == 0) { return; }

  auto stream    = raft::resource::get_cuda_stream(res);
  auto workspace = raft::resource::get_workspace_resource_ref(res);
  // The kernel always reads a centroid; stand in with zeros when there is none.
  rmm::device_uvector<float> zero_centroid(
    rotated_centroid.has_value() ? 0 : static_cast<size_t>(q.padded_dim), stream, workspace);
  const float* d_centroid = nullptr;
  if (rotated_centroid.has_value()) {
    d_centroid = rotated_centroid->data_handle();
  } else {
    RAFT_CUDA_TRY(cudaMemsetAsync(
      zero_centroid.data(), 0, static_cast<size_t>(q.padded_dim) * sizeof(float), stream.get()));
    d_centroid = zero_centroid.data();
  }

  detail::quantize_full_on_residuals(
    stream.get(),
    residuals,
    raft::make_device_vector_view<const float, int64_t>(d_centroid, q.padded_dim),
    static_cast<size_t>(q.params_quantizer.ex_bits),
    q.const_scaling_factor,
    q.params_quantizer.use_fast,
    codes,
    factors,
    static_cast<int>(q.params_quantizer.coarse_samples),
    static_cast<int>(q.params_quantizer.fine_samples));
}

}  // namespace

template <typename T>
auto make_rotator(raft::resources const& res, params const& params, int64_t dim) -> rotator<T>
{
  RAFT_EXPECTS(dim > 0, "rabitq::make_rotator: dim must be positive");
  check_params(params);

  rotator<T> rot{res};
  rot.kind       = params.rotator;
  rot.padded_dim = detail::padded_dim(dim);

  auto stream = raft::resource::get_cuda_stream(res);
  if (rot.kind == rotator_kind::matmul) {
    rot.rotation_matrix =
      raft::make_device_matrix<T, int64_t, raft::row_major>(res, rot.padded_dim, rot.padded_dim);
    detail::init_state_matmul(res, params.seed, rot.rotation_matrix.view());
  } else {
    rot.flip_bits =
      raft::make_device_vector<uint8_t, int64_t>(res, detail::flip_bytes(rot.padded_dim));
    detail::init_state_fht_kac(stream.get(), params.seed, rot.flip_bits.view());
  }
  return rot;
}

template CUVS_EXPORT auto make_rotator<float>(raft::resources const&, params const&, int64_t)
  -> rotator<float>;

// RaBitQ needs no training data: `res` only supplies the stream, the workspace
// memory resource and the device properties used by the scaling-factor
// estimator below (and is unused when `params.use_fast` is false).
encoder make_encoder(raft::resources const& res, params const& params, int64_t dim)
{
  RAFT_EXPECTS(dim > 0, "rabitq::make_encoder: dim must be positive");
  check_params(params);

  encoder q;
  q.params_quantizer = params;
  q.dim              = dim;
  q.padded_dim       = detail::padded_dim(dim);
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

template <typename T>
auto make_quantizer(raft::resources const& res, params const& params, int64_t dim) -> quantizer<T>
{
  quantizer<T> q{res};
  q.rotator = make_rotator<T>(res, params, dim);
  q.encoder = make_encoder(res, params, dim);
  return q;
}

template CUVS_EXPORT auto make_quantizer<float>(raft::resources const&, params const&, int64_t)
  -> quantizer<float>;

void rotate(raft::resources const& res,
            rotator<float> const& rotator,
            raft::device_matrix_view<const float, int64_t, raft::row_major> in,
            raft::device_matrix_view<float, int64_t, raft::row_major> out)
{
  check_rotator(rotator);
  const int64_t n_rows = in.extent(0);
  check_rows(n_rows);
  RAFT_EXPECTS(out.extent(0) == n_rows, "rabitq::rotate: in and out must have the same row count");
  RAFT_EXPECTS(in.extent(1) == rotator.padded_dim && out.extent(1) == rotator.padded_dim,
               "rabitq::rotate: in and out must be n_rows x rotator.padded_dim (pad the rows "
               "yourself; rotate() does not pad)");
  auto view = rotator.view();
  RAFT_EXPECTS(in.data_handle() != out.data_handle() || detail::supports_inplace_rotate(view),
               "rabitq::rotate: in-place rotation is only supported by rotator_kind::fht_kac");
  if (n_rows == 0) { return; }
  detail::rotate(res, view, in, out);
}

void transform(raft::resources const& res,
               encoder const& encoder,
               rotator<float> const& rotator,
               raft::device_matrix_view<const float, int64_t, raft::row_major> dataset,
               std::optional<raft::device_vector_view<const float, int64_t>> centroid,
               raft::device_matrix_view<uint8_t, int64_t, raft::row_major> codes,
               raft::device_vector_view<float, int64_t> delta,
               raft::device_vector_view<float, int64_t> vl)
{
  transform_impl(res, encoder, rotator, dataset, centroid, codes, delta, vl);
}

void transform(raft::resources const& res,
               encoder const& encoder,
               rotator<float> const& rotator,
               raft::device_matrix_view<const float, int64_t, raft::row_major> dataset,
               std::optional<raft::device_vector_view<const float, int64_t>> centroid,
               raft::device_matrix_view<uint16_t, int64_t, raft::row_major> codes,
               raft::device_vector_view<float, int64_t> delta,
               raft::device_vector_view<float, int64_t> vl)
{
  transform_impl(res, encoder, rotator, dataset, centroid, codes, delta, vl);
}

void transform(raft::resources const& res,
               encoder const& encoder,
               rotator<float> const& rotator,
               raft::host_matrix_view<const float, int64_t, raft::row_major> dataset,
               std::optional<raft::device_vector_view<const float, int64_t>> centroid,
               raft::device_matrix_view<uint8_t, int64_t, raft::row_major> codes,
               raft::device_vector_view<float, int64_t> delta,
               raft::device_vector_view<float, int64_t> vl)
{
  transform_impl(res, encoder, rotator, dataset, centroid, codes, delta, vl);
}

void transform(raft::resources const& res,
               encoder const& encoder,
               rotator<float> const& rotator,
               raft::host_matrix_view<const float, int64_t, raft::row_major> dataset,
               std::optional<raft::device_vector_view<const float, int64_t>> centroid,
               raft::device_matrix_view<uint16_t, int64_t, raft::row_major> codes,
               raft::device_vector_view<float, int64_t> delta,
               raft::device_vector_view<float, int64_t> vl)
{
  transform_impl(res, encoder, rotator, dataset, centroid, codes, delta, vl);
}

void transform(raft::resources const& res,
               encoder const& encoder,
               rotator<float> const& rotator,
               raft::device_matrix_view<const float, int64_t, raft::row_major> dataset,
               std::optional<raft::device_vector_view<const float, int64_t>> centroid,
               raft::device_matrix_view<uint8_t, int64_t, raft::row_major> codes,
               raft::device_matrix_view<float, int64_t, raft::row_major> factors)
{
  transform_full_impl(res, encoder, rotator, dataset, centroid, codes, factors);
}

void transform(raft::resources const& res,
               encoder const& encoder,
               rotator<float> const& rotator,
               raft::device_matrix_view<const float, int64_t, raft::row_major> dataset,
               std::optional<raft::device_vector_view<const float, int64_t>> centroid,
               raft::device_matrix_view<uint16_t, int64_t, raft::row_major> codes,
               raft::device_matrix_view<float, int64_t, raft::row_major> factors)
{
  transform_full_impl(res, encoder, rotator, dataset, centroid, codes, factors);
}

void transform(raft::resources const& res,
               encoder const& encoder,
               rotator<float> const& rotator,
               raft::host_matrix_view<const float, int64_t, raft::row_major> dataset,
               std::optional<raft::device_vector_view<const float, int64_t>> centroid,
               raft::device_matrix_view<uint8_t, int64_t, raft::row_major> codes,
               raft::device_matrix_view<float, int64_t, raft::row_major> factors)
{
  transform_full_impl(res, encoder, rotator, dataset, centroid, codes, factors);
}

void transform(raft::resources const& res,
               encoder const& encoder,
               rotator<float> const& rotator,
               raft::host_matrix_view<const float, int64_t, raft::row_major> dataset,
               std::optional<raft::device_vector_view<const float, int64_t>> centroid,
               raft::device_matrix_view<uint16_t, int64_t, raft::row_major> codes,
               raft::device_matrix_view<float, int64_t, raft::row_major> factors)
{
  transform_full_impl(res, encoder, rotator, dataset, centroid, codes, factors);
}

void transform_residuals(raft::resources const& res,
                         encoder const& encoder,
                         raft::device_matrix_view<const float, int64_t, raft::row_major> residuals,
                         raft::device_matrix_view<uint8_t, int64_t, raft::row_major> codes,
                         raft::device_vector_view<float, int64_t> delta,
                         raft::device_vector_view<float, int64_t> vl)
{
  transform_residuals_impl(res, encoder, residuals, codes, delta, vl);
}

void transform_residuals(raft::resources const& res,
                         encoder const& encoder,
                         raft::device_matrix_view<const float, int64_t, raft::row_major> residuals,
                         raft::device_matrix_view<uint16_t, int64_t, raft::row_major> codes,
                         raft::device_vector_view<float, int64_t> delta,
                         raft::device_vector_view<float, int64_t> vl)
{
  transform_residuals_impl(res, encoder, residuals, codes, delta, vl);
}

void transform_residuals(
  raft::resources const& res,
  encoder const& encoder,
  raft::device_matrix_view<const float, int64_t, raft::row_major> residuals,
  std::optional<raft::device_vector_view<const float, int64_t>> rotated_centroid,
  raft::device_matrix_view<uint8_t, int64_t, raft::row_major> codes,
  raft::device_matrix_view<float, int64_t, raft::row_major> factors)
{
  transform_residuals_full_impl(res, encoder, residuals, rotated_centroid, codes, factors);
}

void transform_residuals(
  raft::resources const& res,
  encoder const& encoder,
  raft::device_matrix_view<const float, int64_t, raft::row_major> residuals,
  std::optional<raft::device_vector_view<const float, int64_t>> rotated_centroid,
  raft::device_matrix_view<uint16_t, int64_t, raft::row_major> codes,
  raft::device_matrix_view<float, int64_t, raft::row_major> factors)
{
  transform_residuals_full_impl(res, encoder, residuals, rotated_centroid, codes, factors);
}

}  // namespace cuvs::preprocessing::quantize::rabitq

namespace cuvs::preprocessing::quantize::rabitq::detail {

void launch_make_rotation_matrix_raw(raft::resources const& res,
                                     uint64_t seed,
                                     uint32_t dim,
                                     float* P_out);
cudaError_t launch_pipeline_pad_rows_raw(
  cudaStream_t stream, const float* d_src, float* d_dst, size_t N, size_t dim, size_t D);
cudaError_t launch_pipeline_subtract_row_raw(
  cudaStream_t stream, float* d_residuals, const float* d_centroid, size_t N, size_t D);
cudaError_t launch_pipeline_rescale_sample_raw(cudaStream_t stream,
                                               int block_size,
                                               size_t shared_mem_size,
                                               float* d_factors,
                                               int rows,
                                               int dim,
                                               int ex_bits,
                                               uint64_t seed,
                                               int coarse_samples,
                                               int fine_samples);

void init_state_matmul(raft::resources const& res,
                       uint64_t seed,
                       raft::device_matrix_view<float, int64_t, raft::row_major> P_out)
{
  const int64_t D = P_out.extent(0);
  RAFT_EXPECTS(D > 0 && D <= std::numeric_limits<uint16_t>::max(),
               "rotator: matmul padded dimension must be in [1, 65535]");
  launch_make_rotation_matrix_raw(res, seed, static_cast<uint32_t>(D), P_out.data_handle());
}

float get_const_scaling_factor(raft::resources const& res,
                               size_t dim,
                               size_t ex_bits,
                               uint64_t seed,
                               int coarse_samples,
                               int fine_samples)
{
  constexpr long kConstNum = 100;

  auto stream    = raft::resource::get_cuda_stream(res);
  auto workspace = raft::resource::get_workspace_resource_ref(res);

  rmm::device_uvector<float> d_factors(static_cast<size_t>(kConstNum), stream, workspace);

  int block_size = 256;
  if (dim <= 512) block_size = 128;
  if (dim >= 1536) block_size = 512;

  size_t shared_mem_size = (dim + 3 * block_size) * sizeof(float);

  cudaDeviceProp const& prop = raft::resource::get_device_properties(res);
  if (shared_mem_size > prop.sharedMemPerBlock) {
    block_size      = 128;
    shared_mem_size = (dim + 3 * block_size) * sizeof(float);
  }

  RAFT_CUDA_TRY(launch_pipeline_rescale_sample_raw(stream.get(),
                                                   block_size,
                                                   shared_mem_size,
                                                   d_factors.data(),
                                                   kConstNum,
                                                   static_cast<int>(dim),
                                                   static_cast<int>(ex_bits),
                                                   seed,
                                                   coarse_samples,
                                                   fine_samples));

  std::array<float, kConstNum> h_factors{};
  RAFT_CUDA_TRY(cudaMemcpyAsync(h_factors.data(),
                                d_factors.data(),
                                sizeof(float) * kConstNum,
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  raft::resource::sync_stream(res);

  const float sum = std::accumulate(h_factors.begin(), h_factors.end(), 0.0f);
  return sum / kConstNum;
}

namespace {

void pad_rows(
  raft::resources const& res, const float* d_src, float* d_dst, size_t N, size_t dim, size_t D)
{
  RAFT_CUDA_TRY(launch_pipeline_pad_rows_raw(
    raft::resource::get_cuda_stream(res).get(), d_src, d_dst, N, dim, D));
}

void pad_and_rotate(raft::resources const& res,
                    raft::device_matrix_view<const float, int64_t, raft::row_major> src,
                    rotator_view<const float> rotator,
                    raft::device_matrix_view<float, int64_t, raft::row_major> dst)
{
  if (src.extent(1) == rotator.padded_dim) {
    rotate(res, rotator, src, dst);
    return;
  }
  auto stream      = raft::resource::get_cuda_stream(res);
  const size_t N   = static_cast<size_t>(src.extent(0));
  const size_t dim = static_cast<size_t>(src.extent(1));
  const size_t D   = static_cast<size_t>(dst.extent(1));
  if (supports_inplace_rotate(rotator)) {
    pad_rows(res, src.data_handle(), dst.data_handle(), N, dim, D);
    rotate(res, rotator, raft::make_const_mdspan(dst), dst);
  } else {
    rmm::device_uvector<float> d_tmp(
      static_cast<size_t>(dst.size()), stream, raft::resource::get_workspace_resource_ref(res));
    auto tmp =
      raft::make_device_matrix_view<float, int64_t>(d_tmp.data(), dst.extent(0), dst.extent(1));
    pad_rows(res, src.data_handle(), tmp.data_handle(), N, dim, D);
    rotate(res, rotator, raft::make_const_mdspan(tmp), dst);
  }
}

void prepare_residuals(raft::resources const& res,
                       raft::device_matrix_view<const float, int64_t, raft::row_major> data,
                       rotator_view<const float> rotator,
                       std::optional<raft::device_vector_view<const float, int64_t>> centroid,
                       raft::device_vector_view<float, int64_t> rotated_centroid,
                       raft::device_matrix_view<float, int64_t, raft::row_major> residuals,
                       bool require_rotated_c)
{
  const int64_t D = rotator.padded_dim;
  auto stream     = raft::resource::get_cuda_stream(res);
  pad_and_rotate(res, data, rotator, residuals);
  if (centroid.has_value()) {
    pad_and_rotate(
      res,
      raft::make_device_matrix_view<const float, int64_t>(
        centroid->data_handle(), 1, data.extent(1)),
      rotator,
      raft::make_device_matrix_view<float, int64_t>(rotated_centroid.data_handle(), 1, D));
    RAFT_CUDA_TRY(launch_pipeline_subtract_row_raw(stream.get(),
                                                   residuals.data_handle(),
                                                   rotated_centroid.data_handle(),
                                                   static_cast<size_t>(residuals.extent(0)),
                                                   static_cast<size_t>(D)));
  } else if (require_rotated_c) {
    RAFT_CUDA_TRY(cudaMemsetAsync(
      rotated_centroid.data_handle(), 0, static_cast<size_t>(D) * sizeof(float), stream.get()));
  }
}

template <typename CodeT>
void quantize_data_impl(raft::resources const& res,
                        raft::device_matrix_view<const float, int64_t, raft::row_major> data,
                        rotator_view<const float> rotator,
                        std::optional<raft::device_vector_view<const float, int64_t>> centroid,
                        raft::device_vector_view<float, int64_t> rotated_centroid,
                        size_t ex_bits,
                        float const_scaling_factor,
                        bool use_fast,
                        raft::device_matrix_view<CodeT, int64_t, raft::row_major> codes,
                        raft::device_vector_view<float, int64_t> delta,
                        raft::device_vector_view<float, int64_t> vl,
                        raft::device_matrix_view<float, int64_t, raft::row_major> residuals,
                        int delta_mode,
                        int coarse_samples,
                        int fine_samples)
{
  prepare_residuals(res, data, rotator, centroid, rotated_centroid, residuals, false);
  quantize_fused_on_residuals(raft::resource::get_cuda_stream(res).get(),
                              raft::make_const_mdspan(residuals),
                              ex_bits,
                              const_scaling_factor,
                              use_fast,
                              codes,
                              delta,
                              vl,
                              delta_mode,
                              coarse_samples,
                              fine_samples);
}

template <typename CodeT>
void quantize_data_full_impl(raft::resources const& res,
                             raft::device_matrix_view<const float, int64_t, raft::row_major> data,
                             rotator_view<const float> rotator,
                             std::optional<raft::device_vector_view<const float, int64_t>> centroid,
                             raft::device_vector_view<float, int64_t> rotated_centroid,
                             size_t ex_bits,
                             float const_scaling_factor,
                             bool use_fast,
                             raft::device_matrix_view<CodeT, int64_t, raft::row_major> codes,
                             raft::device_matrix_view<float, int64_t, raft::row_major> factors,
                             raft::device_matrix_view<float, int64_t, raft::row_major> residuals,
                             int coarse_samples,
                             int fine_samples)
{
  prepare_residuals(res, data, rotator, centroid, rotated_centroid, residuals, true);
  quantize_full_on_residuals(raft::resource::get_cuda_stream(res).get(),
                             raft::make_const_mdspan(residuals),
                             raft::make_const_mdspan(rotated_centroid),
                             ex_bits,
                             const_scaling_factor,
                             use_fast,
                             codes,
                             factors,
                             coarse_samples,
                             fine_samples);
}

}  // namespace

void quantize_data(raft::resources const& res,
                   raft::device_matrix_view<const float, int64_t, raft::row_major> data,
                   rotator_view<const float> rotator,
                   std::optional<raft::device_vector_view<const float, int64_t>> centroid,
                   raft::device_vector_view<float, int64_t> rotated_centroid,
                   size_t ex_bits,
                   float const_scaling_factor,
                   bool use_fast,
                   raft::device_matrix_view<uint16_t, int64_t, raft::row_major> codes,
                   raft::device_vector_view<float, int64_t> delta,
                   raft::device_vector_view<float, int64_t> vl,
                   raft::device_matrix_view<float, int64_t, raft::row_major> residuals,
                   int delta_mode,
                   int coarse_samples,
                   int fine_samples)
{
  quantize_data_impl(res,
                     data,
                     rotator,
                     centroid,
                     rotated_centroid,
                     ex_bits,
                     const_scaling_factor,
                     use_fast,
                     codes,
                     delta,
                     vl,
                     residuals,
                     delta_mode,
                     coarse_samples,
                     fine_samples);
}

void quantize_data(raft::resources const& res,
                   raft::device_matrix_view<const float, int64_t, raft::row_major> data,
                   rotator_view<const float> rotator,
                   std::optional<raft::device_vector_view<const float, int64_t>> centroid,
                   raft::device_vector_view<float, int64_t> rotated_centroid,
                   size_t ex_bits,
                   float const_scaling_factor,
                   bool use_fast,
                   raft::device_matrix_view<uint8_t, int64_t, raft::row_major> codes,
                   raft::device_vector_view<float, int64_t> delta,
                   raft::device_vector_view<float, int64_t> vl,
                   raft::device_matrix_view<float, int64_t, raft::row_major> residuals,
                   int delta_mode,
                   int coarse_samples,
                   int fine_samples)
{
  quantize_data_impl(res,
                     data,
                     rotator,
                     centroid,
                     rotated_centroid,
                     ex_bits,
                     const_scaling_factor,
                     use_fast,
                     codes,
                     delta,
                     vl,
                     residuals,
                     delta_mode,
                     coarse_samples,
                     fine_samples);
}

void quantize_data_full(raft::resources const& res,
                        raft::device_matrix_view<const float, int64_t, raft::row_major> data,
                        rotator_view<const float> rotator,
                        std::optional<raft::device_vector_view<const float, int64_t>> centroid,
                        raft::device_vector_view<float, int64_t> rotated_centroid,
                        size_t ex_bits,
                        float const_scaling_factor,
                        bool use_fast,
                        raft::device_matrix_view<uint16_t, int64_t, raft::row_major> codes,
                        raft::device_matrix_view<float, int64_t, raft::row_major> factors,
                        raft::device_matrix_view<float, int64_t, raft::row_major> residuals,
                        int coarse_samples,
                        int fine_samples)
{
  quantize_data_full_impl(res,
                          data,
                          rotator,
                          centroid,
                          rotated_centroid,
                          ex_bits,
                          const_scaling_factor,
                          use_fast,
                          codes,
                          factors,
                          residuals,
                          coarse_samples,
                          fine_samples);
}

void quantize_data_full(raft::resources const& res,
                        raft::device_matrix_view<const float, int64_t, raft::row_major> data,
                        rotator_view<const float> rotator,
                        std::optional<raft::device_vector_view<const float, int64_t>> centroid,
                        raft::device_vector_view<float, int64_t> rotated_centroid,
                        size_t ex_bits,
                        float const_scaling_factor,
                        bool use_fast,
                        raft::device_matrix_view<uint8_t, int64_t, raft::row_major> codes,
                        raft::device_matrix_view<float, int64_t, raft::row_major> factors,
                        raft::device_matrix_view<float, int64_t, raft::row_major> residuals,
                        int coarse_samples,
                        int fine_samples)
{
  quantize_data_full_impl(res,
                          data,
                          rotator,
                          centroid,
                          rotated_centroid,
                          ex_bits,
                          const_scaling_factor,
                          use_fast,
                          codes,
                          factors,
                          residuals,
                          coarse_samples,
                          fine_samples);
}

}  // namespace cuvs::preprocessing::quantize::rabitq::detail
