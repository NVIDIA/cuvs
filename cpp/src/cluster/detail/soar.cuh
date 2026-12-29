/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/cluster/soar.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cublas_handle.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/linalg/gemm.cuh>
#include <raft/linalg/map.cuh>
#include <raft/linalg/matrix_vector_op.cuh>
#include <raft/linalg/normalize.cuh>
#include <raft/linalg/reduce.cuh>
#include <raft/linalg/transpose.cuh>
#include <raft/matrix/argmin.cuh>
#include <raft/util/cuda_utils.cuh>

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

namespace cuvs::cluster::soar::detail {

/**
 * @brief Subtract cluster center coordinates from each dataset vector.
 *
 * residual[i, k] = dataset[i ,k] - centers[l, k],
 * where l = labels[i], the cluster label corresponding to vector i. Rows whose label is not in
 * [0, n_clusters) get a zero residual.
 *
 * Shared with ScaNN for SOAR assignments and PQ training and encoding.
 *
 * @tparam T
 * @tparam LabelT
 * @param res raft resources
 * @param dataset dataset vectors, size [n_rows, dim]
 * @param centers cluster center coordinates, size [n_clusters, dim]
 * @param labels cluster labels, size [n_rows]
 * @return device matrix with the residuals, size [n_rows, dim]
 */
template <typename T, typename LabelT>
auto compute_residuals(raft::resources const& res,
                       raft::device_matrix_view<const T, int64_t> dataset,
                       raft::device_matrix_view<const T, int64_t> centers,
                       raft::device_vector_view<const LabelT, int64_t> labels)
  -> raft::device_matrix<T, int64_t, raft::row_major>
{
  auto dim        = dataset.extent(1);
  auto n_clusters = centers.extent(0);
  auto residuals  = raft::make_device_matrix<T, int64_t>(res, labels.extent(0), dim);

  raft::linalg::map_offset(
    res, residuals.view(), [dataset, centers, labels, dim, n_clusters] __device__(size_t i) {
      int64_t row_idx = i / dim;
      int64_t el_idx  = i % dim;
      auto label      = labels(row_idx);
      if (static_cast<uint64_t>(label) >= static_cast<uint64_t>(n_clusters)) { return T{0}; }
      return dataset(row_idx, el_idx) - centers(label, el_idx);
    });

  return residuals;
}

/** @brief Normalize residuals in place, writing zeros for norms at most 1e-8. */
template <typename T>
void normalize_residuals(raft::resources const& res, raft::device_matrix_view<T, int64_t> residuals)
{
  // Divide tiny rows by infinity to write zeros instead of leaving them unnormalized.
  auto norm_op = [] __device__(T squared_norm) -> T {
    T norm = raft::sqrt_op{}(squared_norm);
    return norm <= T(1e-8) ? raft::myInf<T>() : norm;
  };
  raft::linalg::row_normalize(res,
                              raft::make_const_mdspan(residuals),
                              residuals,
                              T(0),
                              raft::sq_op(),
                              raft::add_op(),
                              norm_op);
}

/**
 * @brief Compute primary residuals and normalize the returned buffer in place.
 *
 * Rows with residual norm at most 1e-8, or whose primary label is not in [0, n_clusters), are
 * written as zeros. Inputs must have matching shapes.
 */
template <typename T, typename LabelT>
auto compute_residuals_normalized(raft::resources const& res,
                                  raft::device_matrix_view<const T, int64_t> dataset,
                                  raft::device_matrix_view<const T, int64_t> centers,
                                  raft::device_vector_view<const LabelT, int64_t> labels)
  -> raft::device_matrix<T, int64_t, raft::row_major>
{
  auto residuals = compute_residuals<T, LabelT>(res, dataset, centers, labels);

  normalize_residuals(res, residuals.view());
  return residuals;
}

/**
 * @brief Compute SOAR labels for each dataset vector
 *
 * Compute a second, spilled cluster for each dataset vector by minimizing
 * the loss function in Theorem 3.1 of https://arxiv.org/abs/2404.00774
 *
 * Primary residuals are supplied already normalized. Zero-length residuals must be zero rows.
 *
 * The scratch score matrix is [n_rows, n_clusters] floats and is not tiled, so callers are
 * responsible for batching rows.
 *
 * @tparam T
 * @tparam LabelT
 * @param dev_resources raft resources
 * @param dataset the dataset, size [n_rows, dim]
 * @param normalized_residuals normalized primary residuals, size [n_rows, dim]
 * @param centers the cluster centers, size [n_clusters, dim]
 * @param soar_labels the computed soar labels, size [n_rows]
 * @param lambda the weight for the projection of a residual r' onto r in the SOAR loss
 */
template <typename T, typename LabelT>
void compute_soar_labels(raft::resources const& dev_resources,
                         raft::device_matrix_view<const T, int64_t> dataset,
                         raft::device_matrix_view<const T, int64_t> normalized_residuals,
                         raft::device_matrix_view<const T, int64_t> centers,
                         raft::device_vector_view<LabelT, int64_t> soar_labels,
                         float lambda)
{
  auto dim = dataset.extent(1);

  // compute SOAR metric for each center
  auto soar_scores =
    raft::make_device_matrix<float, int64_t>(dev_resources, dataset.extent(0), centers.extent(0));

  int64_t n_rows = dataset.extent(0);

  auto cublas_handle = raft::resource::get_cublas_handle(dev_resources);

  auto alpha = raft::make_host_scalar<float>(1.0);
  auto beta  = raft::make_host_scalar<float>(0.0);

  auto dataset_dot_residual = raft::make_device_vector<float, int64_t>(dev_resources, n_rows);

  RAFT_CUBLAS_TRY(cublasSgemvStridedBatched(cublas_handle,
                                            CUBLAS_OP_N,
                                            1,
                                            dim,
                                            alpha.data_handle(),
                                            dataset.data_handle(),
                                            1,
                                            dim,
                                            normalized_residuals.data_handle(),
                                            1,
                                            dim,
                                            beta.data_handle(),
                                            dataset_dot_residual.data_handle(),
                                            1,
                                            1,
                                            n_rows));

  auto centers_norm = raft::make_device_vector<float, int64_t>(dev_resources, centers.extent(0));
  auto centers_transpose =
    raft::make_device_matrix<T, int64_t>(dev_resources, centers.extent(1), centers.extent(0));

  raft::linalg::reduce<raft::Apply::ALONG_ROWS>(
    dev_resources, centers, centers_norm.view(), 0.0f, false, raft::sq_op(), raft::add_op());

  raft::linalg::transpose(dev_resources, centers, centers_transpose.view());

  raft::linalg::gemm(dev_resources,
                     normalized_residuals,
                     raft::make_const_mdspan(centers_transpose.view()),
                     soar_scores.view());

  raft::linalg::matrix_vector_op<raft::Apply::ALONG_COLUMNS>(
    dev_resources,
    raft::make_const_mdspan(soar_scores.view()),
    raft::make_const_mdspan(dataset_dot_residual.view()),
    soar_scores.view(),
    raft::sub_op());

  raft::linalg::map(
    dev_resources, soar_scores.view(), raft::sq_op{}, raft::make_const_mdspan(soar_scores.view()));

  raft::linalg::map(dev_resources,
                    soar_scores.view(),
                    raft::mul_const_op<float>(lambda),
                    raft::make_const_mdspan(soar_scores.view()));

  alpha(0) = -2.0;
  beta(0)  = 1.0;

  raft::linalg::gemm(dev_resources,
                     dataset,
                     raft::make_const_mdspan(centers_transpose.view()),
                     soar_scores.view(),
                     std::make_optional(alpha.view()),
                     std::make_optional(beta.view()));

  raft::linalg::matrix_vector_op<raft::Apply::ALONG_ROWS>(
    dev_resources,
    raft::make_const_mdspan(soar_scores.view()),
    raft::make_const_mdspan(centers_norm.view()),
    soar_scores.view(),
    raft::add_op());

  raft::matrix::argmin(dev_resources, raft::make_const_mdspan(soar_scores.view()), soar_labels);
}

/**
 * @brief Compute normalized primary residuals and assign SOAR labels.
 *
 * Callers with normalized residuals can use compute_soar_labels directly.
 */
template <typename T, typename LabelT>
void predict(raft::resources const& handle,
             const soar::params& params,
             raft::device_matrix_view<const T, int64_t> dataset,
             raft::device_matrix_view<const T, int64_t> centroids,
             raft::device_vector_view<const LabelT, int64_t> labels,
             raft::device_vector_view<LabelT, int64_t> soar_labels)
{
  int64_t n_rows     = dataset.extent(0);
  int64_t dim        = dataset.extent(1);
  int64_t n_clusters = centroids.extent(0);

  RAFT_EXPECTS(std::isfinite(params.lambda), "SOAR lambda must be finite.");
  RAFT_EXPECTS(centroids.extent(1) == dim,
               "Number of features in the dataset (%zd) and in the centroids (%zd) must match.",
               dim,
               centroids.extent(1));
  RAFT_EXPECTS(n_rows > 0, "The number of rows must be positive.");
  RAFT_EXPECTS(n_clusters > 0, "The number of centroids must be positive.");
  RAFT_EXPECTS(dim > 0, "The number of features must be positive.");
  // The cuBLAS calls in compute_soar_labels take 32-bit sizes, and the C API passes int32 labels
  // through as uint32, which is only lossless for ids up to 2^31-1.
  constexpr int64_t kMaxSize = std::numeric_limits<int>::max();
  RAFT_EXPECTS(n_rows <= kMaxSize,
               "SOAR supports up to 2^31-1 rows per call; process larger datasets in row batches.");
  RAFT_EXPECTS(dim <= kMaxSize && n_clusters <= kMaxSize,
               "SOAR supports up to 2^31-1 features and centroids.");
  RAFT_EXPECTS(labels.extent(0) == n_rows,
               "The number of labels (%zd) must match the number of rows in the dataset (%zd).",
               labels.extent(0),
               n_rows);
  RAFT_EXPECTS(
    soar_labels.extent(0) == n_rows,
    "The number of soar labels (%zd) must match the number of rows in the dataset (%zd).",
    soar_labels.extent(0),
    n_rows);
  auto labels_begin      = reinterpret_cast<uintptr_t>(labels.data_handle());
  auto soar_labels_begin = reinterpret_cast<uintptr_t>(soar_labels.data_handle());
  auto labels_bytes      = static_cast<uintptr_t>(n_rows) * sizeof(LabelT);
  RAFT_EXPECTS(labels_begin + labels_bytes <= soar_labels_begin ||
                 soar_labels_begin + labels_bytes <= labels_begin,
               "Primary labels and SOAR output labels must not overlap.");

  auto residuals = compute_residuals_normalized<T, LabelT>(handle, dataset, centroids, labels);

  compute_soar_labels<T, LabelT>(handle,
                                 dataset,
                                 raft::make_const_mdspan(residuals.view()),
                                 centroids,
                                 soar_labels,
                                 params.lambda);

  raft::linalg::map(
    handle,
    soar_labels,
    [n_clusters] __device__(LabelT primary, LabelT soar) {
      return static_cast<uint64_t>(primary) < static_cast<uint64_t>(n_clusters)
               ? soar
               : static_cast<LabelT>(kInvalidLabel);
    },
    labels,
    raft::make_const_mdspan(soar_labels));
}

}  // namespace cuvs::cluster::soar::detail
