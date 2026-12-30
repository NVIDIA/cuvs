/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/core/cuda_fp16.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resources.hpp>
// Enable RAFT's half numpy dtype overload in host C++ serialization TUs.
#if !defined(_RAFT_HAS_CUDA)
#define _RAFT_HAS_CUDA           1
#define CUVS_UNDEF_RAFT_HAS_CUDA 1
#endif
#include <raft/core/numpy_serializer.hpp>
#if defined(CUVS_UNDEF_RAFT_HAS_CUDA)
#undef _RAFT_HAS_CUDA
#undef CUVS_UNDEF_RAFT_HAS_CUDA
#endif

#include "../core/detail/shared_primitives.hpp"
#include "../selection/select_k_detail.hpp"
#include "../util/kvikio_serialize.hpp"
#include "../util/serialize_validation.hpp"
#include "detail/brute_force_kernels.hpp"
#include "detail/brute_force_sparse_select_k.cuh"
#include "detail/faiss_distance_utils.h"
#include "detail/roaring_bitmap_filter_data.cuh"
#include "detail/sparse_knn.cuh"
#include "sample_filter.cuh"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuvs/core/roaring_allowlist.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/brute_force.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/composite/index.hpp>
#include <cuvs/selection/select_k.hpp>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <raft/core/copy.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/error.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/numpy_serializer.hpp>
#include <raft/core/nvtx.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/cuda_stream_pool.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/serialize.hpp>
#include <raft/matrix/select_k_types.hpp>
#include <raft/util/cudart_utils.hpp>
#include <rmm/device_uvector.hpp>
#include <span>
#include <vector>

namespace cuvs::neighbors::brute_force {

int constexpr serialization_version = 0;

template <typename T, typename DistT, typename Output>
void serialize(raft::resources const& handle,
               Output& os,
               const index<T, DistT>& index,
               bool include_dataset = true)
{
  RAFT_LOG_DEBUG(
    "Saving brute force index, size %zu, dim %u", static_cast<size_t>(index.size()), index.dim());

  auto dtype_string = cuvs::util::detail::numpy_dtype_string<T>();
  dtype_string.resize(4);
  os << dtype_string;

  raft::serialize_scalar(handle, os, serialization_version);
  raft::serialize_scalar(handle, os, index.size());
  raft::serialize_scalar(handle, os, index.dim());
  raft::serialize_scalar(handle, os, index.metric());
  raft::serialize_scalar(handle, os, index.metric_arg());
  raft::serialize_scalar(handle, os, include_dataset);
  if (include_dataset) { cuvs::util::detail::serialize_mdspan(handle, os, index.dataset()); }
  auto has_norms = index.has_norms();
  raft::serialize_scalar(handle, os, has_norms);
  if (has_norms) { cuvs::util::detail::serialize_mdspan(handle, os, index.norms()); }
  raft::resource::sync_stream(handle);
}

void serialize(raft::resources const& handle,
               const std::string& filename,
               const index<half, float>& index,
               bool include_dataset)
{
  cuvs::util::kvikio_ofstream os(filename);
  serialize<half, float>(handle, os, index, include_dataset);
  os.close();
  RAFT_EXPECTS(os, "Error writing output %s", filename.c_str());
}

void serialize(raft::resources const& handle,
               const std::string& filename,
               const index<float, float>& index,
               bool include_dataset)
{
  cuvs::util::kvikio_ofstream os(filename);
  serialize<float, float>(handle, os, index, include_dataset);
  os.close();
  RAFT_EXPECTS(os, "Error writing output %s", filename.c_str());
}

void serialize(raft::resources const& handle,
               std::ostream& os,
               const index<half, float>& index,
               bool include_dataset)
{
  serialize<half, float>(handle, os, index, include_dataset);
}

void serialize(raft::resources const& handle,
               std::ostream& os,
               const index<float, float>& index,
               bool include_dataset)
{
  serialize<float, float>(handle, os, index, include_dataset);
}

template <typename T, typename DistT, typename Input>
auto deserialize(raft::resources const& handle, Input& input)
{
  auto& is = cuvs::util::detail::input_stream(input);

  char dtype_string[4];
  RAFT_EXPECTS(is.read(dtype_string, 4), "brute_force::deserialize: failed to read dtype prefix");
  RAFT_EXPECTS(cuvs::util::validate_serialized_dtype<T>(dtype_string, sizeof(dtype_string)),
               "brute_force::deserialize: serialized dtype prefix does not match requested type");

  auto ver = raft::deserialize_scalar<int>(handle, is);
  if (ver != serialization_version) {
    RAFT_FAIL("serialization version mismatch, expected %d, got %d ", serialization_version, ver);
  }
  constexpr std::size_t kMax = static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max());
  auto rows_raw              = raft::deserialize_scalar<size_t>(handle, is);
  auto dim_raw               = raft::deserialize_scalar<size_t>(handle, is);
  RAFT_EXPECTS(
    rows_raw <= kMax, "brute_force::deserialize: rows=%zu does not fit in int64_t", rows_raw);
  RAFT_EXPECTS(
    dim_raw <= kMax, "brute_force::deserialize: dim=%zu does not fit in int64_t", dim_raw);
  auto rows   = static_cast<std::int64_t>(rows_raw);
  auto dim    = static_cast<std::int64_t>(dim_raw);
  auto metric = raft::deserialize_scalar<cuvs::distance::DistanceType>(handle, is);
  RAFT_EXPECTS(cuvs::util::is_valid_distance_type(metric),
               "brute_force::deserialize: invalid metric value %d",
               static_cast<int>(metric));
  auto metric_arg = raft::deserialize_scalar<DistT>(handle, is);

  auto dataset_storage = raft::make_device_matrix<T>(handle, std::int64_t{}, std::int64_t{});
  auto include_dataset = raft::deserialize_scalar<bool>(handle, is);
  if (include_dataset) {
    RAFT_EXPECTS(cuvs::util::is_mul_no_overflow(
                   static_cast<std::size_t>(rows), static_cast<std::size_t>(dim), sizeof(T)),
                 "brute_force::deserialize: integer overflow in rows*dim*sizeof(T) "
                 "(rows=%lld, dim=%lld, sizeof(T)=%zu)",
                 static_cast<long long>(rows),
                 static_cast<long long>(dim),
                 sizeof(T));
    dataset_storage = raft::make_device_matrix<T>(handle, rows, dim);
    cuvs::util::detail::deserialize_mdspan(handle, input, dataset_storage.view());
  }

  auto has_norms = raft::deserialize_scalar<bool>(handle, is);
  auto norms_storage =
    has_norms ? std::optional{raft::make_device_vector<DistT, std::int64_t>(handle, rows)}
              : std::optional<raft::device_vector<DistT, std::int64_t>>{};
  if (has_norms) { cuvs::util::detail::deserialize_mdspan(handle, input, norms_storage->view()); }

  auto result = index<T, DistT>(
    handle, std::move(dataset_storage), std::move(norms_storage), metric, metric_arg);
  raft::resource::sync_stream(handle);

  return result;
}

void deserialize(raft::resources const& handle,
                 const std::string& filename,
                 cuvs::neighbors::brute_force::index<half, float>* index)
{
  cuvs::util::kvikio_file_reader reader(filename);
  *index = deserialize<half, float>(handle, reader);
}

void deserialize(raft::resources const& handle,
                 const std::string& filename,
                 cuvs::neighbors::brute_force::index<float, float>* index)
{
  cuvs::util::kvikio_file_reader reader(filename);
  *index = deserialize<float, float>(handle, reader);
}

void deserialize(raft::resources const& handle,
                 std::istream& is,
                 cuvs::neighbors::brute_force::index<half, float>* index)
{
  *index = deserialize<half, float>(handle, is);
}

void deserialize(raft::resources const& handle,
                 std::istream& is,
                 cuvs::neighbors::brute_force::index<float, float>* index)
{
  *index = deserialize<float, float>(handle, is);
}

}  // namespace cuvs::neighbors::brute_force

namespace cuvs::neighbors::detail {

namespace {

inline raft::matrix::SelectAlgo choose_sparse_select_k_algorithm(size_t rows, size_t cols, int k)
{
  using raft::matrix::SelectAlgo;
  if (k > 256) {
    if (cols > 16862) {
      return (rows > 1020) ? SelectAlgo::kRadix11bitsExtraPass : SelectAlgo::kRadix11bits;
    }
    return SelectAlgo::kRadix11bitsExtraPass;
  }
  if (k > 2) {
    if (cols > 22061 || rows > 198) { return SelectAlgo::kWarpDistributedShm; }
  }
  return SelectAlgo::kWarpImmediate;
}

}  // namespace

void brute_force_sparse_select_k(
  raft::resources const& handle,
  raft::device_csr_matrix_view<const float, int64_t, int64_t, int64_t> in_val,
  raft::device_matrix_view<float, int64_t, raft::row_major> out_val,
  raft::device_matrix_view<int64_t, int64_t, raft::row_major> out_idx,
  bool select_min,
  bool sorted)
{
  auto csr_view = in_val.structure_view();
  auto nnz      = csr_view.get_nnz();
  if (nnz == 0) { return; }

  auto batch_size = csr_view.get_n_rows();
  auto len        = csr_view.get_n_cols();
  auto k          = out_val.extent(1);

  raft::common::nvtx::range<raft::common::nvtx::domain::raft> fun_scope(
    "sparse::matrix::select_k(batch_size = %zu, len = %zu, k = %d)", batch_size, len, int(k));

  RAFT_EXPECTS(k <= int64_t(std::numeric_limits<int>::max()), "output k must fit the int type.");
  RAFT_EXPECTS(batch_size == out_val.extent(0), "batch sizes must be equal");
  RAFT_EXPECTS(batch_size == out_idx.extent(0), "batch sizes must be equal");
  RAFT_EXPECTS(k == out_idx.extent(1), "value and index output lengths must be equal");

  using raft::matrix::SelectAlgo;

  auto algo       = choose_sparse_select_k_algorithm(batch_size, len, int(k));
  auto indptr     = csr_view.get_indptr().data();
  auto in_indices = csr_view.get_indices().data();

  switch (algo) {
    case SelectAlgo::kRadix11bits:
    case SelectAlgo::kRadix11bitsExtraPass: {
      bool fused_last_filter = (algo == SelectAlgo::kRadix11bits);
      cuvs::selection::detail::select_k_radix_csr<float, int64_t>(handle,
                                                                  in_val.get_elements().data(),
                                                                  in_indices,
                                                                  indptr,
                                                                  batch_size,
                                                                  len,
                                                                  int(k),
                                                                  out_val.data_handle(),
                                                                  out_idx.data_handle(),
                                                                  select_min,
                                                                  fused_last_filter);

      if (sorted) {
        auto offsets = raft::make_device_mdarray<int64_t, int64_t>(
          handle,
          raft::resource::get_workspace_resource_ref(handle),
          raft::make_extents<int64_t>(batch_size + 1));
        cuvs::selection::detail::fill_strided_offsets<float, int64_t>(
          handle, offsets.data_handle(), static_cast<size_t>(batch_size + 1), k);

        auto keys =
          raft::make_device_vector_view<float, int64_t>(out_val.data_handle(), batch_size * k);
        auto vals =
          raft::make_device_vector_view<int64_t, int64_t>(out_idx.data_handle(), batch_size * k);

        cuvs::selection::detail::segmented_sort_by_key<float, int64_t>(
          handle, raft::make_const_mdspan(offsets.view()), keys, vals, select_min);
      }
      return;
    }
    case SelectAlgo::kWarpDistributedShm:
    case SelectAlgo::kWarpImmediate:
      cuvs::selection::detail::select_k_warpsort_csr<float, int64_t>(handle,
                                                                     in_val.get_elements().data(),
                                                                     in_indices,
                                                                     indptr,
                                                                     batch_size,
                                                                     len,
                                                                     int(k),
                                                                     out_val.data_handle(),
                                                                     out_idx.data_handle(),
                                                                     select_min,
                                                                     algo);
      return;
    default: RAFT_FAIL("K-selection Algorithm not supported.");
  }
}

}  // namespace cuvs::neighbors::detail

namespace cuvs::neighbors::brute_force {
template <typename T, typename IdxT>
sparse_index<T, IdxT>::sparse_index(raft::resources const& res,
                                    raft::device_csr_matrix_view<const T, IdxT, IdxT, IdxT> dataset,
                                    cuvs::distance::DistanceType metric,
                                    T metric_arg)
  : dataset_(dataset), metric_(metric), metric_arg_(metric_arg)
{
}

auto build(raft::resources const& handle,
           raft::device_csr_matrix_view<const float, int, int, int> dataset,
           cuvs::distance::DistanceType metric,
           float metric_arg) -> cuvs::neighbors::brute_force::sparse_index<float, int>
{
  return sparse_index<float, int>(handle, dataset, metric, metric_arg);
}

void search(raft::resources const& handle,
            const sparse_search_params& params,
            const sparse_index<float, int>& index,
            raft::device_csr_matrix_view<const float, int, int, int> query,
            raft::device_matrix_view<int, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances)
{
  auto idx_structure   = index.dataset().structure_view();
  auto query_structure = query.structure_view();
  int k                = neighbors.extent(1);

  detail::sparse_knn_t<int, float>(idx_structure.get_indptr().data(),
                                   idx_structure.get_indices().data(),
                                   index.dataset().get_elements().data(),
                                   idx_structure.get_nnz(),
                                   idx_structure.get_n_rows(),
                                   idx_structure.get_n_cols(),
                                   query_structure.get_indptr().data(),
                                   query_structure.get_indices().data(),
                                   query.get_elements().data(),
                                   query_structure.get_nnz(),
                                   query_structure.get_n_rows(),
                                   query_structure.get_n_cols(),
                                   neighbors.data_handle(),
                                   distances.data_handle(),
                                   k,
                                   handle,
                                   params.batch_size_index,
                                   params.batch_size_query,
                                   index.metric(),
                                   index.metric_arg())
    .run();
}
}  // namespace cuvs::neighbors::brute_force

#include "detail/brute_force_inst.cuh"

namespace cuvs::neighbors::detail {

void launch_fused_l2_knn(size_t D,
                         int64_t* out_inds,
                         float* out_dists,
                         const float* index,
                         const float* query,
                         size_t n_index_rows,
                         size_t n_query_rows,
                         int k,
                         bool rowMajorIndex,
                         bool rowMajorQuery,
                         cudaStream_t stream,
                         cuvs::distance::DistanceType metric,
                         const float* index_norms,
                         const float* query_norms)
{
  // Validate the input data
  ASSERT(k > 0, "l2_knn: k must be > 0");
  ASSERT(D > 0, "l2_knn: D must be > 0");
  ASSERT(n_index_rows > 0, "l2_knn: n_index_rows must be > 0");
  ASSERT(n_query_rows > 0, "l2_knn: n_query_rows must be > 0");
  ASSERT(index, "l2_knn: index must be provided (passed null)");
  ASSERT(query, "l2_knn: query must be provided (passed null)");
  ASSERT(out_dists, "l2_knn: out_dists must be provided (passed null)");
  ASSERT(out_inds, "l2_knn: out_inds must be provided (passed null)");
  ASSERT(rowMajorIndex && rowMajorQuery, "l2_knn: rowMajor inputs only");

  const int64_t m   = static_cast<int64_t>(n_query_rows);
  const int64_t n   = static_cast<int64_t>(n_index_rows);
  const int64_t d   = static_cast<int64_t>(D);
  const int64_t lda = d;
  const int64_t ldb = d;
  const int64_t ldd = n;

  size_t worksize = 0;
  rmm::device_uvector<char> workspace(0, stream);

  if (metric == cuvs::distance::DistanceType::L2Expanded ||
      metric == cuvs::distance::DistanceType::L2SqrtExpanded) {
    constexpr bool take_sqrt = false;
    const size_t norms_bytes = (query != index) ? static_cast<size_t>(m + n) * sizeof(float)
                                                : static_cast<size_t>(n) * sizeof(float);
    worksize                 = norms_bytes;
    workspace.resize(worksize, stream);

    const float* xn = query_norms;
    const float* yn = index_norms;
    float* norm_ws  = reinterpret_cast<float*>(workspace.data());
    if (!xn) {
      cuvs::core::detail::row_l2_norm(stream, query, norm_ws, m, d, false);
      xn = norm_ws;
      norm_ws += m;
    }
    if (!yn) {
      if (query == index) {
        yn = xn;
      } else {
        cuvs::core::detail::row_l2_norm(stream, index, norm_ws, n, d, false);
        yn = norm_ws;
      }
    }

    size_t req_ws = worksize;
    fused_l2_exp_knn_f32_raw(m,
                             n,
                             d,
                             lda,
                             ldb,
                             ldd,
                             query,
                             index,
                             xn,
                             yn,
                             take_sqrt,
                             out_dists,
                             out_inds,
                             k,
                             stream,
                             workspace.data(),
                             req_ws);
    if (req_ws > worksize) {
      rmm::device_uvector<char> big_ws(req_ws, stream);
      // Preserve computed norms if they lived in workspace
      if (!query_norms || !index_norms) {
        RAFT_CUDA_TRY(cudaMemcpyAsync(
          big_ws.data(), workspace.data(), norms_bytes, cudaMemcpyDeviceToDevice, stream));
        const float* base = reinterpret_cast<const float*>(big_ws.data());
        if (!query_norms) {
          xn = base;
          base += m;
        }
        if (!index_norms) { yn = (query == index) ? xn : base; }
      }
      fused_l2_exp_knn_f32_raw(m,
                               n,
                               d,
                               lda,
                               ldb,
                               ldd,
                               query,
                               index,
                               xn,
                               yn,
                               take_sqrt,
                               out_dists,
                               out_inds,
                               k,
                               stream,
                               big_ws.data(),
                               req_ws);
    }
  } else if (metric == cuvs::distance::DistanceType::L2Unexpanded ||
             metric == cuvs::distance::DistanceType::L2SqrtUnexpanded) {
    constexpr bool take_sqrt = false;
    size_t req_ws            = 0;
    fused_l2_unexp_knn_f32_raw(m,
                               n,
                               d,
                               lda,
                               ldb,
                               ldd,
                               query,
                               index,
                               take_sqrt,
                               out_dists,
                               out_inds,
                               k,
                               stream,
                               nullptr,
                               req_ws);
    if (req_ws > 0) {
      workspace.resize(req_ws, stream);
      fused_l2_unexp_knn_f32_raw(m,
                                 n,
                                 d,
                                 lda,
                                 ldb,
                                 ldd,
                                 query,
                                 index,
                                 take_sqrt,
                                 out_dists,
                                 out_inds,
                                 k,
                                 stream,
                                 workspace.data(),
                                 req_ws);
    }
  } else {
    RAFT_FAIL("Unsupported metric for fusedL2Knn");
  }
}

void launch_fused_l2_knn(size_t D,
                         int64_t* out_inds,
                         float* out_dists,
                         const half* index,
                         const half* query,
                         size_t n_index_rows,
                         size_t n_query_rows,
                         int k,
                         bool rowMajorIndex,
                         bool rowMajorQuery,
                         cudaStream_t stream,
                         cuvs::distance::DistanceType metric,
                         const float* index_norms,
                         const float* query_norms)
{
  ASSERT(k > 0, "l2_knn: k must be > 0");
  ASSERT(D > 0, "l2_knn: D must be > 0");
  ASSERT(n_index_rows > 0, "l2_knn: n_index_rows must be > 0");
  ASSERT(n_query_rows > 0, "l2_knn: n_query_rows must be > 0");
  ASSERT(index, "l2_knn: index must be provided (passed null)");
  ASSERT(query, "l2_knn: query must be provided (passed null)");
  ASSERT(out_dists, "l2_knn: out_dists must be provided (passed null)");
  ASSERT(out_inds, "l2_knn: out_inds must be provided (passed null)");
  ASSERT(rowMajorIndex && rowMajorQuery, "l2_knn: rowMajor inputs only");
  ASSERT(metric == cuvs::distance::DistanceType::L2Unexpanded ||
           metric == cuvs::distance::DistanceType::L2SqrtUnexpanded,
         "half fusedL2Knn only supports L2Unexpanded/L2SqrtUnexpanded");

  const int64_t m          = static_cast<int64_t>(n_query_rows);
  const int64_t n          = static_cast<int64_t>(n_index_rows);
  const int64_t d          = static_cast<int64_t>(D);
  constexpr bool take_sqrt = false;
  size_t req_ws            = 0;
  fused_l2_unexp_knn_f16_raw(
    m, n, d, d, d, n, query, index, take_sqrt, out_dists, out_inds, k, stream, nullptr, req_ws);
  if (req_ws > 0) {
    rmm::device_uvector<char> workspace(req_ws, stream);
    fused_l2_unexp_knn_f16_raw(m,
                               n,
                               d,
                               d,
                               d,
                               n,
                               query,
                               index,
                               take_sqrt,
                               out_dists,
                               out_inds,
                               k,
                               stream,
                               workspace.data(),
                               req_ws);
  }
}

}  // namespace cuvs::neighbors::detail

namespace CUVS_EXPORT cuvs {
namespace neighbors {
namespace brute_force {

CUVS_INST_BFKNN(float, float);
CUVS_INST_BFKNN(half, float);

template class cuvs::neighbors::brute_force::index<float, float>;
template class cuvs::neighbors::brute_force::index<half, float>;

}  // namespace brute_force
}  // namespace neighbors
}  // namespace CUVS_EXPORT cuvs

#include <raft/core/error.hpp>
#include <raft/util/cudart_utils.hpp>

#include <cuda_runtime_api.h>

namespace cuvs::neighbors::detail {

void fused_l2_check_cuda(cudaError_t err) { RAFT_CUDA_TRY(err); }

[[noreturn]] void fused_l2_fail(const char* msg) { RAFT_FAIL("%s", msg); }

}  // namespace cuvs::neighbors::detail

#include <raft/core/error.hpp>
#include <raft/util/cudart_utils.hpp>

#include <cuda_runtime_api.h>

namespace cuvs::neighbors::detail {

void knn_merge_parts_check_cuda(cudaError_t err) { RAFT_CUDA_TRY(err); }

[[noreturn]] void knn_merge_parts_unsupported_k(int k)
{
  THROW("Unimplemented for k=%d, knn_merge_parts works for k<=1024", k);
}

}  // namespace cuvs::neighbors::detail

#include "epsilon_neighborhood_kernels.hpp"

#include <cuvs/neighbors/epsilon_neighborhood.hpp>

#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::neighbors::epsilon_neighborhood {

#define CUVS_INST_EPSILON_NEIGHBORHOOD(ValueT, IdxT)                                         \
  void compute(raft::resources const& handle,                                                \
               raft::device_matrix_view<const ValueT, int64_t, raft::row_major> x,           \
               raft::device_matrix_view<const ValueT, int64_t, raft::row_major> y,           \
               raft::device_matrix_view<bool, int64_t, raft::row_major> adj,                 \
               raft::device_vector_view<IdxT, int64_t> vd,                                   \
               ValueT eps,                                                                   \
               cuvs::distance::DistanceType metric)                                          \
  {                                                                                          \
    RAFT_EXPECTS(metric == cuvs::distance::DistanceType::L2Unexpanded,                       \
                 "Currently only L2Unexpanded distance metric is supported. "                \
                 "Other metrics will be supported in future versions.");                     \
    auto const stream = raft::resource::get_cuda_stream(handle).get();                       \
    auto* vd_ptr      = vd.data_handle();                                                    \
    auto const m      = x.extent(0);                                                         \
    if (vd_ptr != nullptr) {                                                                 \
      RAFT_CUDA_TRY(                                                                         \
        cudaMemsetAsync(vd_ptr, 0, static_cast<std::size_t>(m + 1) * sizeof(IdxT), stream)); \
    }                                                                                        \
    RAFT_CUDA_TRY(detail::launch_eps_unexp_l2_sq_neighborhood<ValueT>(adj.data_handle(),     \
                                                                      vd_ptr,                \
                                                                      sizeof(IdxT) == 8,     \
                                                                      x.data_handle(),       \
                                                                      y.data_handle(),       \
                                                                      m,                     \
                                                                      y.extent(0),           \
                                                                      x.extent(1),           \
                                                                      eps,                   \
                                                                      stream));              \
  }

CUVS_INST_EPSILON_NEIGHBORHOOD(float, int)
CUVS_INST_EPSILON_NEIGHBORHOOD(float, int64_t)
CUVS_INST_EPSILON_NEIGHBORHOOD(double, int)
CUVS_INST_EPSILON_NEIGHBORHOOD(double, int64_t)

#undef CUVS_INST_EPSILON_NEIGHBORHOOD

}  // namespace cuvs::neighbors::epsilon_neighborhood

#include "ball_cover.cuh"
#include "ball_cover/registers.cuh"
#include <cstdint>  // int64_t
#include <cuvs/neighbors/ball_cover.hpp>

namespace cuvs::neighbors::ball_cover {

void build(raft::resources const& handle, cuvs::neighbors::ball_cover::index<int64_t, float>& index)
{
  detail::build_index<int64_t, float>(handle, index);
}

void all_knn_query(raft::resources const& handle,
                   cuvs::neighbors::ball_cover::index<int64_t, float>& index,
                   raft::device_matrix_view<int64_t, int64_t, raft::row_major> inds,
                   raft::device_matrix_view<float, int64_t, raft::row_major> dists,
                   bool perform_post_filtering,
                   float weight)
{
  detail::all_knn_query<int64_t, float>(handle, index, inds, dists, perform_post_filtering, weight);
}

void eps_nn(raft::resources const& handle,
            const cuvs::neighbors::ball_cover::index<int64_t, float>& index,
            raft::device_matrix_view<bool, int64_t, raft::row_major> adj,
            raft::device_vector_view<int64_t, int64_t> vd,
            raft::device_matrix_view<const float, int64_t, raft::row_major> query,
            float eps)
{
  detail::eps_nn<int64_t, float>(handle, index, adj, vd, query, eps);
}

void eps_nn(raft::resources const& handle,
            const cuvs::neighbors::ball_cover::index<int64_t, float>& index,
            raft::device_vector_view<int64_t, int64_t> adj_ia,
            raft::device_vector_view<int64_t, int64_t> adj_ja,
            raft::device_vector_view<int64_t, int64_t> vd,
            raft::device_matrix_view<const float, int64_t, raft::row_major> query,
            float eps,
            std::optional<raft::host_scalar_view<int64_t, int64_t>> max_k)
{
  detail::eps_nn<int64_t, float>(handle, index, adj_ia, adj_ja, vd, query, eps, max_k);
}

void knn_query(raft::resources const& handle,
               const cuvs::neighbors::ball_cover::index<int64_t, float>& index,
               raft::device_matrix_view<const float, int64_t, raft::row_major> query,
               raft::device_matrix_view<int64_t, int64_t, raft::row_major> inds,
               raft::device_matrix_view<float, int64_t, raft::row_major> dists,
               bool perform_post_filtering,
               float weight)
{
  detail::knn_query<int64_t, float>(
    handle, index, query, inds, dists, perform_post_filtering, weight);
}

}  // namespace cuvs::neighbors::ball_cover

#define instantiate_cuvs_neighbors_detail_rbc_low_dim_passes(Mvalue_idx, Mvalue_t)               \
  template void cuvs::neighbors::ball_cover::detail::rbc_low_dim_pass_one<Mvalue_idx, Mvalue_t>( \
    raft::resources const& handle,                                                               \
    const cuvs::neighbors::ball_cover::index<Mvalue_idx, Mvalue_t>& index,                       \
    const Mvalue_t* query,                                                                       \
    const int64_t n_query_rows,                                                                  \
    const int64_t k,                                                                             \
    const Mvalue_idx* R_knn_inds,                                                                \
    const Mvalue_t* R_knn_dists,                                                                 \
    Mvalue_idx* inds,                                                                            \
    Mvalue_t* dists,                                                                             \
    float weight,                                                                                \
    int dims);                                                                                   \
  template void cuvs::neighbors::ball_cover::detail::rbc_low_dim_pass_two<Mvalue_idx, Mvalue_t>( \
    raft::resources const& handle,                                                               \
    const cuvs::neighbors::ball_cover::index<Mvalue_idx, Mvalue_t>& index,                       \
    const Mvalue_t* query,                                                                       \
    const int64_t n_query_rows,                                                                  \
    const int64_t k,                                                                             \
    const Mvalue_idx* R_knn_inds,                                                                \
    const Mvalue_t* R_knn_dists,                                                                 \
    Mvalue_idx* inds,                                                                            \
    Mvalue_t* dists,                                                                             \
    float weight,                                                                                \
    int dims);

instantiate_cuvs_neighbors_detail_rbc_low_dim_passes(std::int64_t, float);
#undef instantiate_cuvs_neighbors_detail_rbc_low_dim_passes

/*
 * NOTE: this file is generated by registers_00_generate.py
 *
 * Make changes there and run in this directory:
 *
 * > python registers_00_generate.py
 *
 */

#include "ball_cover/registers_eps.cuh"
#include <cstdint>  // int64_t
#include <cuvs/neighbors/ball_cover.hpp>

#define instantiate_cuvs_neighbors_detail_rbc_eps_pass(Mvalue_idx, Mvalue_t, Mdist_func) \
  template void cuvs::neighbors::ball_cover::detail::rbc_eps_pass<Mvalue_idx, Mvalue_t>( \
    raft::resources const& handle,                                                       \
    const cuvs::neighbors::ball_cover::index<Mvalue_idx, Mvalue_t>& index,               \
    const Mvalue_t* query,                                                               \
    const int64_t n_query_rows,                                                          \
    Mvalue_t eps,                                                                        \
    const Mvalue_t* R_dists,                                                             \
    Mdist_func<Mvalue_t, int64_t>& dfunc,                                                \
    bool* adj,                                                                           \
    Mvalue_idx* vd);                                                                     \
                                                                                         \
  template void cuvs::neighbors::ball_cover::detail::rbc_eps_pass<Mvalue_idx, Mvalue_t>( \
    raft::resources const& handle,                                                       \
    const cuvs::neighbors::ball_cover::index<Mvalue_idx, Mvalue_t>& index,               \
    const Mvalue_t* query,                                                               \
    const int64_t n_query_rows,                                                          \
    Mvalue_t eps,                                                                        \
    int64_t* max_k,                                                                      \
    const Mvalue_t* R_dists,                                                             \
    Mdist_func<Mvalue_t, int64_t>& dfunc,                                                \
    Mvalue_idx* adj_ia,                                                                  \
    Mvalue_idx* adj_ja,                                                                  \
    Mvalue_idx* vd)

instantiate_cuvs_neighbors_detail_rbc_eps_pass(
  std::int64_t, float, cuvs::neighbors::ball_cover::detail::EuclideanSqFunc);
#undef instantiate_cuvs_neighbors_detail_rbc_eps_pass
