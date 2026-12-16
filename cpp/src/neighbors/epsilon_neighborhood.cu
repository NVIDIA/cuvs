/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "detail/epsilon_neighborhood.cuh"
#if CUVS_CUTILE_ENABLED
#include "detail/bounded_gemm/cutile/bounded_gemm_tile.hpp"
#endif

#include <cuvs/core/export.hpp>
#include <cuvs/neighbors/epsilon_neighborhood.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/linalg/map.cuh>
#include <raft/matrix/init.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <thrust/sort.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>

namespace cuvs::neighbors::epsilon_neighborhood {

template <typename value_t, typename idx_t>
void epsUnexpL2SqNeighborhood(bool* adj,
                              idx_t* vd,
                              const value_t* x,
                              const value_t* y,
                              idx_t m,
                              idx_t n,
                              idx_t k,
                              value_t eps,
                              cudaStream_t stream)
{
  detail::epsUnexpL2SqNeighborhood<value_t, idx_t>(adj, vd, x, y, m, n, k, eps, stream);
}

template <typename value_t, typename idx_t, typename matrix_idx_t>
void compute(raft::resources const& handle,
             raft::device_matrix_view<const value_t, matrix_idx_t, raft::row_major> x,
             raft::device_matrix_view<const value_t, matrix_idx_t, raft::row_major> y,
             raft::device_matrix_view<bool, matrix_idx_t, raft::row_major> adj,
             raft::device_vector_view<idx_t, matrix_idx_t> vd,
             value_t eps,
             cuvs::distance::DistanceType metric)
{
  // Currently only L2Unexpanded metric is supported
  RAFT_EXPECTS(metric == cuvs::distance::DistanceType::L2Unexpanded,
               "Currently only L2Unexpanded distance metric is supported. "
               "Other metrics will be supported in future versions.");

  epsUnexpL2SqNeighborhood<value_t, idx_t>(adj.data_handle(),
                                           vd.data_handle(),
                                           x.data_handle(),
                                           y.data_handle(),
                                           x.extent(0),
                                           y.extent(0),
                                           x.extent(1),
                                           eps,
                                           raft::resource::get_cuda_stream(handle).get());
}

namespace {

#if CUVS_CUTILE_ENABLED
/**
 * Return `rows` if the cuTile kernel can read them in place: 16-byte aligned and as wide as
 * `padded`. Otherwise copy them into `padded`, with zeros appended to each row.
 */
template <typename value_t>
const value_t* aligned_rows(raft::resources const& handle,
                            raft::device_matrix_view<const value_t, int64_t, raft::row_major> rows,
                            raft::device_matrix<value_t, int64_t>& padded)
{
  const int64_t dim = padded.extent(1);
  if (rows.extent(1) == dim && reinterpret_cast<std::uintptr_t>(rows.data_handle()) % 16 == 0) {
    return rows.data_handle();
  }
  padded = raft::make_device_matrix<value_t, int64_t>(handle, rows.extent(0), dim);
  raft::linalg::map_offset(
    handle,
    padded.view(),
    [src = rows.data_handle(), src_dim = rows.extent(1), dim] __device__(int64_t i) -> value_t {
      return i % dim < src_dim ? src[i / dim * src_dim + i % dim] : value_t{};
    });
  return padded.data_handle();
}

/** Squared L2 norm of each row, in the type the cuTile kernel computes distances in. */
template <typename value_t,
          typename distance_t = cuvs::neighbors::detail::bounded_gemm_cutile_distance_t<value_t>>
raft::device_vector<distance_t, int64_t> squared_norms(raft::resources const& handle,
                                                       const value_t* rows,
                                                       int64_t n_rows,
                                                       int64_t dim)
{
  auto norms = raft::make_device_vector<distance_t, int64_t>(handle, n_rows);
  raft::linalg::map_offset(handle, norms.view(), [rows, dim] __device__(int64_t i) -> distance_t {
    distance_t norm = 0;
    for (int64_t j = 0; j < dim; ++j) {
      const auto v = static_cast<distance_t>(rows[i * dim + j]);
      norm += v * v;
    }
    return norm;
  });
  return norms;
}

/**
 * The squared norms the cuTile kernel reads for `n_rows` rows: `given` where the caller passed
 * them 16-byte aligned, a copy of them otherwise, and the rows' own norms when none were passed.
 * `own` holds whatever had to be allocated.
 */
template <typename value_t,
          typename distance_t = cuvs::neighbors::detail::bounded_gemm_cutile_distance_t<value_t>>
const distance_t* row_norms(
  raft::resources const& handle,
  const value_t* rows,
  int64_t n_rows,
  int64_t dim,
  std::optional<raft::device_vector_view<const distance_t, int64_t>> given,
  raft::device_vector<distance_t, int64_t>& own)
{
  if (!given.has_value()) {
    own = squared_norms<value_t>(handle, rows, n_rows, dim);
    return own.data_handle();
  }
  RAFT_EXPECTS(given->extent(0) == n_rows, "norms must have one value per row.");
  if (reinterpret_cast<std::uintptr_t>(given->data_handle()) % 16 == 0) {
    return given->data_handle();
  }
  own = raft::make_device_vector<distance_t, int64_t>(handle, n_rows);
  raft::copy(
    own.data_handle(), given->data_handle(), n_rows, raft::resource::get_cuda_stream(handle));
  return own.data_handle();
}

/** What the cuTile kernel reads: both matrices, their squared norms and each row's limit. */
template <typename value_t>
struct bounded_inputs {
  using distance_t = cuvs::neighbors::detail::bounded_gemm_cutile_distance_t<value_t>;
  int64_t dim;
  const value_t* x;
  const value_t* y;
  const distance_t* x_norms;
  const distance_t* y_norms;
  // Storage for the inputs that had to be copied or computed.
  raft::device_matrix<value_t, int64_t> padded_x;
  raft::device_matrix<value_t, int64_t> padded_y;
  raft::device_vector<distance_t, int64_t> own_x_norms;
  raft::device_vector<distance_t, int64_t> own_y_norms;
  raft::device_vector<distance_t, int64_t> limits;
};

template <typename value_t>
bounded_inputs<value_t> prepare_bounded_inputs(
  raft::resources const& handle,
  raft::device_matrix_view<const value_t, int64_t, raft::row_major> x,
  raft::device_matrix_view<const value_t, int64_t, raft::row_major> y,
  raft::device_vector_view<const float, int64_t> eps,
  std::optional<
    raft::device_vector_view<const typename bounded_inputs<value_t>::distance_t, int64_t>> x_norms,
  std::optional<
    raft::device_vector_view<const typename bounded_inputs<value_t>::distance_t, int64_t>> y_norms)
{
  using distance_t = typename bounded_inputs<value_t>::distance_t;
  const int64_t m  = x.extent(0);
  const int64_t n  = y.extent(0);

  // The kernel reads 16-byte-aligned rows spanning a multiple of 16 bytes. Other inputs are copied
  // with zeros appended to each row, which changes no distance or norm.
  const int64_t dim = raft::round_up_safe<int64_t>(x.extent(1), 16 / sizeof(value_t));
  bounded_inputs<value_t> in{dim,
                             nullptr,
                             nullptr,
                             nullptr,
                             nullptr,
                             raft::make_device_matrix<value_t, int64_t>(handle, 0, dim),
                             raft::make_device_matrix<value_t, int64_t>(handle, 0, dim),
                             raft::make_device_vector<distance_t, int64_t>(handle, 0),
                             raft::make_device_vector<distance_t, int64_t>(handle, 0),
                             raft::make_device_vector<distance_t, int64_t>(handle, m)};
  in.x = aligned_rows(handle, x, in.padded_x);
  in.y = aligned_rows(handle, y, in.padded_y);
  RAFT_EXPECTS(cuvs::neighbors::detail::is_bounded_gemm_tile_available(in.y, in.x, dim),
               "The sparse epsilon neighborhood has no cuTile kernel for this input and device.");
  in.x_norms = row_norms(handle, in.x, m, dim, x_norms, in.own_x_norms);
  in.y_norms = row_norms(handle, in.y, n, dim, y_norms, in.own_y_norms);

  // int8 distances are integers, so the largest one within a radius is its floor. A NaN radius
  // keeps nothing.
  raft::linalg::map(
    handle,
    in.limits.view(),
    [] __device__(float radius) -> distance_t {
      if constexpr (std::is_same_v<value_t, int8_t>) {
        constexpr float max_limit = static_cast<float>(std::numeric_limits<int32_t>::max() - 127);
        return radius >= 0.0f ? static_cast<distance_t>(floorf(fminf(radius, max_limit))) : -1;
      } else {
        return radius;
      }
    },
    eps);
  return in;
}
#endif

/** The checks every sparse epsilon neighborhood makes of its inputs. */
template <typename value_t>
void expect_sparse_inputs(raft::device_matrix_view<const value_t, int64_t, raft::row_major> x,
                          raft::device_matrix_view<const value_t, int64_t, raft::row_major> y,
                          raft::device_vector_view<const float, int64_t> eps,
                          cuvs::distance::DistanceType metric)
{
  RAFT_EXPECTS(metric == cuvs::distance::DistanceType::L2Expanded ||
                 metric == cuvs::distance::DistanceType::L2Unexpanded,
               "The sparse epsilon neighborhood supports only squared L2 distance.");
  RAFT_EXPECTS(x.extent(1) == y.extent(1), "x and y must have the same number of columns.");
  RAFT_EXPECTS(eps.extent(0) == x.extent(0), "eps must have one radius per row of x.");
}

/**
 * Sparse epsilon neighborhood on the cuTile fused GEMM + threshold kernel: find the pairs within
 * each row's radius, then sort them into row-major order.
 */
template <typename value_t>
int64_t compute_sparse(raft::resources const& handle,
                       raft::device_matrix_view<const value_t, int64_t, raft::row_major> x,
                       raft::device_matrix_view<const value_t, int64_t, raft::row_major> y,
                       raft::device_coo_matrix<bool, int64_t, int64_t, int64_t>& adj,
                       raft::device_vector_view<const float, int64_t> eps,
                       cuvs::distance::DistanceType metric,
                       int64_t max_neighbors)
{
  expect_sparse_inputs(x, y, eps, metric);
  RAFT_EXPECTS(max_neighbors >= 0, "max_neighbors must not be negative.");
#if CUVS_CUTILE_ENABLED
  const int64_t m = x.extent(0);
  const int64_t n = y.extent(0);
  auto in         = prepare_bounded_inputs<value_t>(handle, x, y, eps, std::nullopt, std::nullopt);

  constexpr auto kMaskBytes = cuvs::neighbors::detail::kBoundedGemmCutileMaskBytes;
  int64_t n_found           = 0;
  auto pairs                = cuvs::neighbors::detail::launch_bounded_gemm_tile(handle,
                                                                 in.y,
                                                                 in.y_norms,
                                                                 n,
                                                                 in.x,
                                                                 in.x_norms,
                                                                 in.limits.data_handle(),
                                                                 m,
                                                                 in.dim,
                                                                 kMaskBytes,
                                                                 max_neighbors,
                                                                 &n_found);

  // A pair is `row of x * n + row of y`, so sorted pairs are ordered by row and then by column.
  thrust::sort(raft::resource::get_thrust_policy(handle), pairs.begin(), pairs.end());
  adj.initialize_sparsity(static_cast<int64_t>(pairs.size()));
  // raft gives a matrix's shape only through its structure view, and warns when asked for the
  // view of an empty matrix; a search that finds nothing is not worth a warning.
  if (pairs.is_empty()) { return n_found; }
  auto structure = adj.structure_view();
  RAFT_EXPECTS(structure.get_n_rows() == m && structure.get_n_cols() == n,
               "adj must have one row per row of x and one column per row of y.");
  auto pairs_view =
    raft::make_device_vector_view<const int64_t, int64_t>(pairs.data(), pairs.size());
  raft::linalg::map(
    handle,
    raft::make_device_vector_view<int64_t, int64_t>(structure.get_rows().data(), pairs.size()),
    [n] __device__(int64_t pair) -> int64_t { return pair / n; },
    pairs_view);
  raft::linalg::map(
    handle,
    raft::make_device_vector_view<int64_t, int64_t>(structure.get_cols().data(), pairs.size()),
    [n] __device__(int64_t pair) -> int64_t { return pair % n; },
    pairs_view);
  raft::matrix::fill(
    handle,
    raft::make_device_vector_view<bool, int64_t>(adj.get_elements().data(), pairs.size()),
    true);
  return n_found;
#else
  RAFT_FAIL("The sparse epsilon neighborhood requires cuVS to be built with cuTile support.");
#endif
}

/**
 * Sparse epsilon neighborhood into buffers the caller owns: the pairs within each row's radius are
 * appended to `rows` and `cols`, and nothing here waits for the GPU.
 */
template <typename value_t,
          typename distance_t = cuvs::neighbors::detail::bounded_gemm_cutile_distance_t<value_t>>
void compute_sparse_into(raft::resources const& handle,
                         raft::device_matrix_view<const value_t, int64_t, raft::row_major> x,
                         raft::device_matrix_view<const value_t, int64_t, raft::row_major> y,
                         raft::device_vector_view<int64_t, int64_t> rows,
                         raft::device_vector_view<int64_t, int64_t> cols,
                         raft::device_scalar_view<int64_t> n_neighbors,
                         raft::device_vector_view<const float, int64_t> eps,
                         std::optional<raft::device_vector_view<const distance_t, int64_t>> x_norms,
                         std::optional<raft::device_vector_view<const distance_t, int64_t>> y_norms,
                         cuvs::distance::DistanceType metric)
{
  expect_sparse_inputs(x, y, eps, metric);
  RAFT_EXPECTS(rows.extent(0) == cols.extent(0), "rows and cols must have the same size.");
#if CUVS_CUTILE_ENABLED
  auto in = prepare_bounded_inputs<value_t>(handle, x, y, eps, x_norms, y_norms);
  cuvs::neighbors::detail::append_bounded_gemm_tile(handle,
                                                    in.y,
                                                    in.y_norms,
                                                    y.extent(0),
                                                    in.x,
                                                    in.x_norms,
                                                    in.limits.data_handle(),
                                                    x.extent(0),
                                                    in.dim,
                                                    rows.data_handle(),
                                                    cols.data_handle(),
                                                    rows.extent(0),
                                                    n_neighbors.data_handle());
#else
  RAFT_FAIL("The sparse epsilon neighborhood requires cuVS to be built with cuTile support.");
#endif
}

/** compute_sparse with the same radius for every row of x. */
template <typename value_t>
int64_t compute_sparse(raft::resources const& handle,
                       raft::device_matrix_view<const value_t, int64_t, raft::row_major> x,
                       raft::device_matrix_view<const value_t, int64_t, raft::row_major> y,
                       raft::device_coo_matrix<bool, int64_t, int64_t, int64_t>& adj,
                       float eps,
                       cuvs::distance::DistanceType metric,
                       int64_t max_neighbors)
{
  RAFT_EXPECTS(!std::isnan(eps), "eps must be a number.");
  auto radii = raft::make_device_vector<float, int64_t>(handle, x.extent(0));
  raft::matrix::fill(handle, radii.view(), eps);
  return compute_sparse(
    handle, x, y, adj, raft::make_const_mdspan(radii.view()), metric, max_neighbors);
}

}  // namespace

int64_t compute(raft::resources const& handle,
                raft::device_matrix_view<const int8_t, int64_t, raft::row_major> x,
                raft::device_matrix_view<const int8_t, int64_t, raft::row_major> y,
                raft::device_coo_matrix<bool, int64_t, int64_t, int64_t>& adj,
                float eps,
                cuvs::distance::DistanceType metric,
                int64_t max_neighbors)
{
  return compute_sparse(handle, x, y, adj, eps, metric, max_neighbors);
}

int64_t compute(raft::resources const& handle,
                raft::device_matrix_view<const int8_t, int64_t, raft::row_major> x,
                raft::device_matrix_view<const int8_t, int64_t, raft::row_major> y,
                raft::device_coo_matrix<bool, int64_t, int64_t, int64_t>& adj,
                raft::device_vector_view<const float, int64_t> eps,
                cuvs::distance::DistanceType metric,
                int64_t max_neighbors)
{
  return compute_sparse(handle, x, y, adj, eps, metric, max_neighbors);
}

int64_t compute(raft::resources const& handle,
                raft::device_matrix_view<const half, int64_t, raft::row_major> x,
                raft::device_matrix_view<const half, int64_t, raft::row_major> y,
                raft::device_coo_matrix<bool, int64_t, int64_t, int64_t>& adj,
                float eps,
                cuvs::distance::DistanceType metric,
                int64_t max_neighbors)
{
  return compute_sparse(handle, x, y, adj, eps, metric, max_neighbors);
}

int64_t compute(raft::resources const& handle,
                raft::device_matrix_view<const half, int64_t, raft::row_major> x,
                raft::device_matrix_view<const half, int64_t, raft::row_major> y,
                raft::device_coo_matrix<bool, int64_t, int64_t, int64_t>& adj,
                raft::device_vector_view<const float, int64_t> eps,
                cuvs::distance::DistanceType metric,
                int64_t max_neighbors)
{
  return compute_sparse(handle, x, y, adj, eps, metric, max_neighbors);
}

void compute(raft::resources const& handle,
             raft::device_matrix_view<const int8_t, int64_t, raft::row_major> x,
             raft::device_matrix_view<const int8_t, int64_t, raft::row_major> y,
             raft::device_vector_view<int64_t, int64_t> rows,
             raft::device_vector_view<int64_t, int64_t> cols,
             raft::device_scalar_view<int64_t> n_neighbors,
             raft::device_vector_view<const float, int64_t> eps,
             std::optional<raft::device_vector_view<const int32_t, int64_t>> x_norms,
             std::optional<raft::device_vector_view<const int32_t, int64_t>> y_norms,
             cuvs::distance::DistanceType metric)
{
  compute_sparse_into(handle, x, y, rows, cols, n_neighbors, eps, x_norms, y_norms, metric);
}

void compute(raft::resources const& handle,
             raft::device_matrix_view<const half, int64_t, raft::row_major> x,
             raft::device_matrix_view<const half, int64_t, raft::row_major> y,
             raft::device_vector_view<int64_t, int64_t> rows,
             raft::device_vector_view<int64_t, int64_t> cols,
             raft::device_scalar_view<int64_t> n_neighbors,
             raft::device_vector_view<const float, int64_t> eps,
             std::optional<raft::device_vector_view<const float, int64_t>> x_norms,
             std::optional<raft::device_vector_view<const float, int64_t>> y_norms,
             cuvs::distance::DistanceType metric)
{
  compute_sparse_into(handle, x, y, rows, cols, n_neighbors, eps, x_norms, y_norms, metric);
}

// Explicit template instantiations
template CUVS_EXPORT void compute<float, int64_t, int64_t>(
  raft::resources const& handle,
  raft::device_matrix_view<const float, int64_t, raft::row_major> x,
  raft::device_matrix_view<const float, int64_t, raft::row_major> y,
  raft::device_matrix_view<bool, int64_t, raft::row_major> adj,
  raft::device_vector_view<int64_t, int64_t> vd,
  float eps,
  cuvs::distance::DistanceType metric);

template CUVS_EXPORT void compute<float, int, int64_t>(
  raft::resources const& handle,
  raft::device_matrix_view<const float, int64_t, raft::row_major> x,
  raft::device_matrix_view<const float, int64_t, raft::row_major> y,
  raft::device_matrix_view<bool, int64_t, raft::row_major> adj,
  raft::device_vector_view<int, int64_t> vd,
  float eps,
  cuvs::distance::DistanceType metric);

template CUVS_EXPORT void compute<double, int, int64_t>(
  raft::resources const& handle,
  raft::device_matrix_view<const double, int64_t, raft::row_major> x,
  raft::device_matrix_view<const double, int64_t, raft::row_major> y,
  raft::device_matrix_view<bool, int64_t, raft::row_major> adj,
  raft::device_vector_view<int, int64_t> vd,
  double eps,
  cuvs::distance::DistanceType metric);

template CUVS_EXPORT void compute<double, int64_t, int64_t>(
  raft::resources const& handle,
  raft::device_matrix_view<const double, int64_t, raft::row_major> x,
  raft::device_matrix_view<const double, int64_t, raft::row_major> y,
  raft::device_matrix_view<bool, int64_t, raft::row_major> adj,
  raft::device_vector_view<int64_t, int64_t> vd,
  double eps,
  cuvs::distance::DistanceType metric);

}  // namespace cuvs::neighbors::epsilon_neighborhood
