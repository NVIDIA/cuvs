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
#include "all_neighbors/all_neighbors_kernels.hpp"
#include "all_neighbors/all_neighbors_launch.hpp"
#include "composite/index_kernels.hpp"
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

namespace cuvs::neighbors::filtering {

template struct bitmap_filter<uint32_t, uint32_t>;
template struct bitmap_filter<const uint32_t, int64_t>;
template struct bitmap_filter<uint32_t, int64_t>;
template struct bitmap_filter<uint64_t, int64_t>;

template struct bitset_filter<uint8_t, uint32_t>;
template struct bitset_filter<uint16_t, uint32_t>;
template struct bitset_filter<uint32_t, uint32_t>;
template struct bitset_filter<uint32_t, int64_t>;
template struct bitset_filter<uint64_t, int64_t>;
}  // namespace cuvs::neighbors::filtering

namespace cuvs::neighbors::filtering {
namespace {

using data_type = cuvs::neighbors::detail::roaring_bitmap_filter_data_t<std::uint32_t>;
using ref_type  = data_type::ref_type;

std::size_t validate_views(std::span<const cuvs::core::roaring_allowlist_view> allowlists)
{
  RAFT_EXPECTS(!allowlists.empty(), "roaring_bitmap_filter requires at least one query allowlist.");
  RAFT_EXPECTS(allowlists.front().valid(), "roaring_bitmap_filter requires valid allowlist views.");
  auto const dataset_rows = allowlists.front().dataset_rows();
  for (auto const& allowlist : allowlists) {
    RAFT_EXPECTS(allowlist.valid(), "roaring_bitmap_filter requires valid allowlist views.");
    RAFT_EXPECTS(allowlist.dataset_rows() == dataset_rows,
                 "Every roaring_bitmap_filter allowlist must have the same dataset_rows.");
    RAFT_EXPECTS(allowlist.empty() || allowlist.device_reference() != nullptr,
                 "A nonempty Roaring allowlist must carry a device reference.");
  }
  RAFT_EXPECTS(allowlists.size() <= std::numeric_limits<std::uint32_t>::max(),
               "roaring_bitmap_filter has too many query allowlists.");
  return dataset_rows;
}

float estimate_filtering_rate(std::span<const cuvs::core::roaring_allowlist_view> allowlists,
                              std::size_t dataset_rows)
{
  // CAGRA accepts one filtering-rate hint for the entire batch. Use the sparsest allowlist so no
  // query is under-provisioned; callers can override the hint when throughput is more important.
  auto minimum_cardinality = dataset_rows;
  for (auto const& allowlist : allowlists) {
    minimum_cardinality = std::min(minimum_cardinality, allowlist.cardinality());
  }
  auto const rejected =
    1.0 - static_cast<double>(minimum_cardinality) / static_cast<double>(dataset_rows);
  return std::clamp(static_cast<float>(rejected), 0.0f, 0.999f);
}

}  // namespace

struct roaring_bitmap_filter::impl {
  std::vector<cuvs::core::roaring_allowlist_view> allowlists;
  rmm::device_uvector<ref_type const*> refs;
  rmm::device_uvector<std::uint8_t> empty_rows;
  rmm::device_uvector<data_type> payload;
  std::size_t dataset_rows_{};
  float filtering_rate_{};

  impl(raft::resources const& res,
       std::span<const cuvs::core::roaring_allowlist_view> input_allowlists)
    : allowlists(input_allowlists.begin(), input_allowlists.end()),
      refs(input_allowlists.size(), raft::resource::get_cuda_stream(res)),
      empty_rows(input_allowlists.size(), raft::resource::get_cuda_stream(res)),
      payload(1, raft::resource::get_cuda_stream(res)),
      dataset_rows_(validate_views(input_allowlists)),
      filtering_rate_(estimate_filtering_rate(input_allowlists, dataset_rows_))
  {
    auto stream = raft::resource::get_cuda_stream(res);
    std::vector<ref_type const*> host_refs;
    std::vector<std::uint8_t> host_empty;
    host_refs.reserve(allowlists.size());
    host_empty.reserve(allowlists.size());
    for (auto const& allowlist : allowlists) {
      host_refs.push_back(static_cast<ref_type const*>(allowlist.device_reference()));
      host_empty.push_back(allowlist.empty() ? 1 : 0);
    }

    raft::copy(refs.data(), host_refs.data(), host_refs.size(), stream);
    raft::copy(empty_rows.data(), host_empty.data(), host_empty.size(), stream);
    auto const host_payload = data_type{refs.data(),
                                        empty_rows.data(),
                                        static_cast<std::uint32_t>(allowlists.size()),
                                        static_cast<std::uint64_t>(dataset_rows_)};
    raft::copy(payload.data(), &host_payload, 1, stream);

    // Construction establishes a stream-independent ready object. Search only reads these stable
    // allocations and therefore needs no event, copy, initialization kernel, or synchronization.
    raft::resource::sync_stream(res);
  }

  void recompute_filtering_rate()
  {
    filtering_rate_ = estimate_filtering_rate(allowlists, dataset_rows_);
  }
};

roaring_bitmap_filter::roaring_bitmap_filter(
  raft::resources const& res, std::span<const cuvs::core::roaring_allowlist_view> allowlists)
  : impl_(std::make_shared<impl>(res, allowlists))
{
}

bool roaring_bitmap_filter::valid() const noexcept { return impl_ != nullptr; }

std::size_t roaring_bitmap_filter::num_queries() const noexcept
{
  return valid() ? impl_->allowlists.size() : 0;
}

std::size_t roaring_bitmap_filter::dataset_rows() const noexcept
{
  return valid() ? impl_->dataset_rows_ : 0;
}

std::size_t roaring_bitmap_filter::cardinality(std::size_t query_id) const
{
  RAFT_EXPECTS(valid(), "roaring_bitmap_filter is not initialized.");
  RAFT_EXPECTS(query_id < num_queries(), "roaring_bitmap_filter query_id is out of range.");
  return impl_->allowlists[query_id].cardinality();
}

bool roaring_bitmap_filter::empty(std::size_t query_id) const { return cardinality(query_id) == 0; }

float roaring_bitmap_filter::filtering_rate() const noexcept
{
  return valid() ? impl_->filtering_rate_ : 0.0f;
}

std::size_t roaring_bitmap_filter::size_bytes() const noexcept
{
  if (!valid()) { return 0; }
  return impl_->refs.size() * sizeof(ref_type const*) +
         impl_->empty_rows.size() * sizeof(std::uint8_t) +
         impl_->payload.size() * sizeof(data_type);
}

void roaring_bitmap_filter::set_allowlist(raft::resources const& res,
                                          std::size_t query_id,
                                          cuvs::core::roaring_allowlist_view replacement)
{
  RAFT_EXPECTS(valid(), "roaring_bitmap_filter is not initialized.");
  RAFT_EXPECTS(query_id < num_queries(), "roaring_bitmap_filter query_id is out of range.");
  RAFT_EXPECTS(replacement.valid(),
               "roaring_bitmap_filter requires a valid replacement allowlist view.");
  RAFT_EXPECTS(replacement.dataset_rows() == dataset_rows(),
               "Replacement Roaring allowlist must have the filter's dataset_rows.");
  RAFT_EXPECTS(replacement.empty() || replacement.device_reference() != nullptr,
               "A nonempty replacement Roaring allowlist must carry a device reference.");

  auto stream       = raft::resource::get_cuda_stream(res);
  auto const ref    = static_cast<ref_type const*>(replacement.device_reference());
  auto const empty_ = static_cast<std::uint8_t>(replacement.empty() ? 1 : 0);
  raft::copy(impl_->refs.data() + query_id, &ref, 1, stream);
  raft::copy(impl_->empty_rows.data() + query_id, &empty_, 1, stream);
  raft::resource::sync_stream(res);

  impl_->allowlists[query_id] = replacement;
  impl_->recompute_filtering_rate();
}

void* roaring_bitmap_filter::device_payload() const noexcept
{
  return valid() ? const_cast<data_type*>(impl_->payload.data()) : nullptr;
}

}  // namespace cuvs::neighbors::filtering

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

namespace cuvs::neighbors::composite {

template <typename T, typename IdxT, typename OutputIdxT>
void composite_index<T, IdxT, OutputIdxT>::search(
  const raft::resources& handle,
  const cuvs::neighbors::cagra::search_params& params,
  raft::device_matrix_view<const value_type, matrix_index_type, raft::row_major> queries,
  raft::device_matrix_view<out_index_type, matrix_index_type, raft::row_major> neighbors,
  raft::device_matrix_view<float, matrix_index_type, raft::row_major> distances,
  const cuvs::neighbors::filtering::base_filter& filter) const
{
  if (children_.empty()) {
    RAFT_FAIL("The composite index is empty!");
    return;
  }

  if (children_.size() == 1) {
    cuvs::neighbors::cagra::search(
      handle, params, *children_.front(), queries, neighbors, distances, filter);
    return;
  }

  size_t num_queries = queries.extent(0);
  size_t K           = neighbors.extent(1);
  size_t num_indices = children_.size();
  size_t buffer_size = num_queries * K * num_indices;

  auto main_stream = raft::resource::get_cuda_stream(handle);
  auto tmp_res     = raft::resource::get_workspace_resource_ref(handle);

  rmm::device_uvector<out_index_type> neighbors_buffer(buffer_size, main_stream, tmp_res);
  rmm::device_uvector<float> distances_buffer(buffer_size, main_stream, tmp_res);

  std::vector<rmm::device_uvector<out_index_type>> temp_neighbors;
  std::vector<rmm::device_uvector<float>> temp_distances;

  for (size_t i = 0; i < num_indices; i++) {
    temp_neighbors.emplace_back(num_queries * K, main_stream, tmp_res);
    temp_distances.emplace_back(num_queries * K, main_stream, tmp_res);
  }

  raft::resource::wait_stream_pool_on_stream(handle);

  out_index_type offset = 0;
  out_index_type stride = K * num_indices;

  for (size_t i = 0; i < num_indices; i++) {
    auto stream = raft::resource::get_next_usable_stream(handle, i);

    raft::resources stream_pool_handle(handle);
    raft::resource::set_cuda_stream(stream_pool_handle, stream);

    auto temp_neighbors_view =
      raft::make_device_matrix_view<out_index_type, matrix_index_type, raft::row_major>(
        temp_neighbors[i].data(), num_queries, K);
    auto temp_distances_view =
      raft::make_device_matrix_view<float, matrix_index_type, raft::row_major>(
        temp_distances[i].data(), num_queries, K);

    cuvs::neighbors::cagra::search(stream_pool_handle,
                                   params,
                                   *children_[i],
                                   queries,
                                   temp_neighbors_view,
                                   temp_distances_view,
                                   filter);

    if (offset != 0) {
      RAFT_CUDA_TRY(detail::add_scalar_inplace(
        temp_neighbors[i].data(), offset, temp_neighbors[i].size(), stream.get()));
    }

    raft::copy_matrix(
      neighbors_buffer.data() + i * K, stride, temp_neighbors[i].data(), K, K, num_queries, stream);
    raft::copy_matrix(
      distances_buffer.data() + i * K, stride, temp_distances[i].data(), K, K, num_queries, stream);

    offset += children_[i]->size();
  }
  raft::resource::sync_stream_pool(handle);

  auto distances_view = raft::make_device_matrix_view<const float, matrix_index_type>(
    distances_buffer.data(), num_queries, K * num_indices);
  auto neighbors_view = raft::make_device_matrix_view<const out_index_type, matrix_index_type>(
    neighbors_buffer.data(), num_queries, K * num_indices);

  cuvs::selection::select_k(handle,
                            distances_view,
                            neighbors_view,
                            distances,
                            neighbors,
                            cuvs::distance::is_min_close(metric()),
                            true,
                            cuvs::selection::SelectAlgo::kAuto);
}

template class CUVS_EXPORT composite_index<float, uint32_t, uint32_t>;
template class CUVS_EXPORT composite_index<float, uint32_t, int64_t>;
template class CUVS_EXPORT composite_index<half, uint32_t, uint32_t>;
template class CUVS_EXPORT composite_index<half, uint32_t, int64_t>;
template class CUVS_EXPORT composite_index<int8_t, uint32_t, uint32_t>;
template class CUVS_EXPORT composite_index<int8_t, uint32_t, int64_t>;
template class CUVS_EXPORT composite_index<uint8_t, uint32_t, uint32_t>;
template class CUVS_EXPORT composite_index<uint8_t, uint32_t, int64_t>;

}  // namespace cuvs::neighbors::composite

namespace cuvs::neighbors::detail::reachability {
using std::max;
//  Functor to post-process distances into reachability space
template <typename value_idx, typename value_t>
struct ReachabilityPostProcess {
  __device__ __forceinline__ value_t operator()(value_t value, value_idx row, value_idx col) const
  {
    return max(core_dists[col], max(core_dists[row], alpha * value));
  }

  const value_t* core_dists;
  value_t alpha;
  size_t n;  // size of core_dists array
};

}  // namespace cuvs::neighbors::detail::reachability

namespace cuvs::neighbors::all_neighbors::detail {

void launch_merge_subgraphs(raft::resources const& res,
                            size_t k,
                            size_t num_data_in_cluster,
                            int64_t* inverted_indices_d,
                            float* global_distances,
                            float* batch_distances_d,
                            int64_t* global_neighbors,
                            int64_t* batch_neighbors_d,
                            bool select_min,
                            bool sweep_all)
{
  RAFT_EXPECTS(k <= 1024, "The degree of knn is too large (%lu). It must be smaller than 1024", k);
  auto stream = raft::resource::get_cuda_stream(res).get();

#pragma omp critical  // for omp-using multi-gpu purposes
  {
    launch_merge_subgraphs(stream,
                           k,
                           num_data_in_cluster,
                           inverted_indices_d,
                           global_distances,
                           batch_distances_d,
                           global_neighbors,
                           batch_neighbors_d,
                           select_min,
                           sweep_all);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    raft::resource::sync_stream(res);
  }
}

void launch_shift_right_one_indices(
  raft::resources const& res, raft::device_matrix_view<int64_t, int64_t, raft::row_major> indices)
{
  const int64_t n_rows = indices.extent(0);
  const int64_t n_cols = indices.extent(1);
  if (n_rows <= 0 || n_cols <= 0) { return; }
  shift_indices(res, indices.data_handle(), n_rows, n_cols);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void launch_shift_right_one_distances(
  raft::resources const& res,
  raft::device_matrix_view<float, int64_t, raft::row_major> distances,
  const float* col0_ptr,
  float fill_val)
{
  const int64_t n_rows = distances.extent(0);
  const int64_t n_cols = distances.extent(1);
  if (n_rows <= 0 || n_cols <= 0) { return; }
  shift_distances(res, distances.data_handle(), n_rows, n_cols, col0_ptr, fill_val);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void launch_fill_device(raft::resources const& res, int64_t* dst, size_t n, int64_t val)
{
  if (n == 0) { return; }
  fill(dst, n, val, raft::resource::get_cuda_stream(res).get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void launch_fill_device(raft::resources const& res, float* dst, size_t n, float val)
{
  if (n == 0) { return; }
  fill(dst, n, val, raft::resource::get_cuda_stream(res).get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void launch_core_distances(
  raft::resources const& res, float* distances, size_t k, size_t num_rows, float* core_dists)
{
  core_distances(distances, k, num_rows, core_dists, raft::resource::get_cuda_stream(res).get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void launch_brute_force_reachability(
  raft::resources const& handle,
  raft::device_matrix_view<const float, int64_t, raft::row_major> dataset,
  size_t k,
  float* distances,
  int64_t* indices,
  cuvs::distance::DistanceType metric,
  const float* core_dists,
  float alpha,
  size_t n_core)
{
  using namespace cuvs::neighbors::detail;
  size_t n = dataset.extent(0), d = dataset.extent(1);
  size_t tile_rows = 0, tile_cols = 0;
  auto stream = raft::resource::get_cuda_stream(handle);
  faiss_select::chooseTileSize(n, std::max(n, k), d, sizeof(float), true, tile_rows, tile_cols);
  if (tile_rows < n) {
    size_t alignment = 256 / std::gcd<size_t>(256, d * sizeof(float));
    tile_rows        = tile_rows / alignment * alignment;
  }
  tile_cols = std::max(tile_cols, k);
  rmm::device_uvector<float> temp_distances(tile_rows * tile_cols, stream);
  rmm::device_uvector<float> norms(n, stream);
  const bool cosine    = metric == cuvs::distance::DistanceType::CosineExpanded;
  const bool take_sqrt = metric == cuvs::distance::DistanceType::L2SqrtExpanded;
  cuvs::core::detail::row_l2_norm(handle, dataset.data_handle(), norms.data(), n, d, cosine);
  // distances/indices
  size_t num_col_tiles = raft::div_rounding_up_safe(n, tile_cols);
  size_t temp_out_cols = k * num_col_tiles;

  // the final column tile could have less than 'k' items in it
  // in which case the number of columns here is too high in the temp output.
  // adjust if necessary
  auto last_col_tile_size = n % tile_cols;
  if (last_col_tile_size && (last_col_tile_size < k)) { temp_out_cols -= k - last_col_tile_size; }

  // Only used when the index is split into column tiles, to merge each tile's top-k.
  size_t temp_out_size = tile_cols != n ? tile_rows * temp_out_cols : 0;
  rmm::device_uvector<float> temp_out_distances(temp_out_size, stream);
  rmm::device_uvector<int64_t> temp_out_indices(temp_out_size, stream);

  bool select_min = cuvs::distance::is_min_close(metric);

  for (size_t i = 0; i < n; i += tile_rows) {
    size_t current_query_size = std::min(tile_rows, n - i);

    for (size_t j = 0; j < n; j += tile_cols) {
      size_t current_centroid_size = std::min(tile_cols, n - j);
      size_t current_k             = std::min(current_centroid_size, k);

      cuvs::distance::pairwise_distance(
        handle,
        raft::make_device_matrix_view<const float, int64_t>(
          dataset.data_handle() + i * d, current_query_size, d),
        raft::make_device_matrix_view<const float, int64_t>(
          dataset.data_handle() + j * d, current_centroid_size, d),
        raft::make_device_matrix_view<float, int64_t>(
          temp_distances.data(), current_query_size, current_centroid_size),
        cuvs::distance::DistanceType::InnerProduct);
      // Reachability changes which neighbors win, so apply it before each tile's selection.
      apply_reachability(temp_distances.data(),
                         norms.data(),
                         core_dists,
                         i,
                         j,
                         current_query_size,
                         current_centroid_size,
                         alpha,
                         cosine,
                         take_sqrt,
                         stream.get());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      std::optional<raft::device_matrix_view<const int64_t, int64_t, raft::row_major>>
        null_optional = std::nullopt;
      cuvs::selection::select_k(
        handle,
        raft::make_device_matrix_view<const float, int64_t, raft::row_major>(
          temp_distances.data(), current_query_size, current_centroid_size),
        null_optional,
        raft::make_device_matrix_view<float, int64_t, raft::row_major>(
          distances + i * k, current_query_size, current_k),
        raft::make_device_matrix_view<int64_t, int64_t, raft::row_major>(
          indices + i * k, current_query_size, current_k),
        select_min,
        true);
      if (tile_cols != n) {
        RAFT_CUDA_TRY(bf_scatter_tile_topk(distances + i * k,
                                           indices + i * k,
                                           temp_out_distances.data(),
                                           temp_out_indices.data(),
                                           static_cast<int64_t>(current_query_size),
                                           static_cast<int64_t>(current_k),
                                           static_cast<int64_t>(temp_out_cols),
                                           static_cast<int64_t>(j * k / tile_cols),
                                           static_cast<int64_t>(j),
                                           stream.get()));
      }
    }

    if (n < k) {
      // if we have less than k items in the index, the single column tile already holds all n
      // neighbors in sorted order. Copy them to the front of each k-wide output row and fill out
      // the rest to indicate that we are missing items
      const float* in_distances = temp_out_distances.data();
      const int64_t* in_indices = temp_out_indices.data();
      float missing_distance =
        select_min ? std::numeric_limits<float>::max() : std::numeric_limits<float>::lowest();

      RAFT_CUDA_TRY(bf_fill_missing_neighbors(in_distances,
                                              in_indices,
                                              distances + i * k,
                                              indices + i * k,
                                              static_cast<int64_t>(current_query_size),
                                              static_cast<int64_t>(n),
                                              static_cast<int64_t>(k),
                                              missing_distance,
                                              stream.get()));
    } else if (tile_cols != n) {
      // select the actual top-k items here from the temporary output
      cuvs::selection::select_k(
        handle,
        raft::make_device_matrix_view<const float, int64_t, raft::row_major>(
          temp_out_distances.data(), current_query_size, temp_out_cols),
        raft::make_device_matrix_view<const int64_t, int64_t, raft::row_major>(
          temp_out_indices.data(), current_query_size, temp_out_cols),
        raft::make_device_matrix_view<float, int64_t, raft::row_major>(
          distances + i * k, current_query_size, k),
        raft::make_device_matrix_view<int64_t, int64_t, raft::row_major>(
          indices + i * k, current_query_size, k),
        select_min,
        true);
    }
  }
}
void launch_nn_descent_reachability(nn_descent::detail::GNND<const float, int>& nnd_builder,
                                    const float* data,
                                    int nrow,
                                    int* output_graph,
                                    bool return_distances,
                                    float* output_distances,
                                    const float* core_dists,
                                    float alpha,
                                    size_t n_core)
{
  using ReachabilityPP = cuvs::neighbors::detail::reachability::ReachabilityPostProcess<int, float>;
  nnd_builder.build(data,
                    nrow,
                    output_graph,
                    return_distances,
                    output_distances,
                    ReachabilityPP{core_dists, alpha, n_core});
}

}  // namespace cuvs::neighbors::all_neighbors::detail

#include <cuvs/core/cuda_fp16.hpp>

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

#include <cuda_fp16.h>
#include <cuvs/neighbors/refine.hpp>
#include <neighbors/refine/refine_device.cuh>
#include <neighbors/refine/refine_host.hpp>

#define CUVS_INST_REFINE_DEVICE(DataT, IdxT, DistT, MatrixIdxT)                            \
  void cuvs::neighbors::refine(                                                            \
    raft::resources const& handle,                                                         \
    raft::device_matrix_view<const DataT, MatrixIdxT, raft::row_major> dataset,            \
    raft::device_matrix_view<const DataT, MatrixIdxT, raft::row_major> queries,            \
    raft::device_matrix_view<const IdxT, MatrixIdxT, raft::row_major> neighbor_candidates, \
    raft::device_matrix_view<IdxT, MatrixIdxT, raft::row_major> indices,                   \
    raft::device_matrix_view<DistT, MatrixIdxT, raft::row_major> distances,                \
    cuvs::distance::DistanceType metric)                                                   \
  {                                                                                        \
    refine_impl<IdxT, DataT, DistT, MatrixIdxT>(                                           \
      handle, dataset, queries, neighbor_candidates, indices, distances, metric);          \
  }

CUVS_INST_REFINE_DEVICE(float, int64_t, float, int64_t);
CUVS_INST_REFINE_DEVICE(half, int64_t, float, int64_t);
CUVS_INST_REFINE_DEVICE(int8_t, int64_t, float, int64_t);
CUVS_INST_REFINE_DEVICE(uint8_t, int64_t, float, int64_t);
CUVS_INST_REFINE_DEVICE(float, uint32_t, float, int64_t);

#undef CUVS_INST_REFINE_DEVICE

#define CUVS_INST_REFINE_HOST(DataT, IdxT, DistT, MatrixIdxT)                            \
  void cuvs::neighbors::refine(                                                          \
    raft::resources const& handle,                                                       \
    raft::host_matrix_view<const DataT, MatrixIdxT, raft::row_major> dataset,            \
    raft::host_matrix_view<const DataT, MatrixIdxT, raft::row_major> queries,            \
    raft::host_matrix_view<const IdxT, MatrixIdxT, raft::row_major> neighbor_candidates, \
    raft::host_matrix_view<IdxT, MatrixIdxT, raft::row_major> indices,                   \
    raft::host_matrix_view<DistT, MatrixIdxT, raft::row_major> distances,                \
    cuvs::distance::DistanceType metric)                                                 \
  {                                                                                      \
    refine_impl<IdxT, DataT, DistT, MatrixIdxT>(                                         \
      handle, dataset, queries, neighbor_candidates, indices, distances, metric);        \
  }

CUVS_INST_REFINE_HOST(float, int64_t, float, int64_t);
CUVS_INST_REFINE_HOST(half, int64_t, float, int64_t);
CUVS_INST_REFINE_HOST(int8_t, int64_t, float, int64_t);
CUVS_INST_REFINE_HOST(uint8_t, int64_t, float, int64_t);
CUVS_INST_REFINE_HOST(float, uint32_t, float, int64_t);

#undef CUVS_INST_REFINE_HOST

#include "detail/vamana/macros.cuh"
#include "detail/vamana/vamana_build.cuh"
#include "detail/vamana/vamana_codebooks.cuh"
#include "detail/vamana/vamana_structs.cuh"
#include <cstdint>
#include <cuvs/core/cuda_fp16.hpp>
#include <cuvs/neighbors/vamana.hpp>
#include <limits>
#include <neighbors/detail/vamana/vamana_serialize.cuh>
#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>
#include <utility>

namespace cuvs::neighbors::vamana::detail {

// Internal zero-RAFT kernel/CUB launchers defined in vamana_build_kernels.cu and
// vamana_build_cub.cu.
cudaError_t launch_fill_upper_bound_u32_raw(uint32_t* ptr, size_t n, cudaStream_t stream);
cudaError_t launch_init_query_candidate_list_raw(QueryCandidates<uint32_t, float>* query_list,
                                                 uint32_t* visited_ids,
                                                 float* visited_dists,
                                                 int num_queries,
                                                 int max_size,
                                                 int extra_queries_in_list,
                                                 cudaStream_t stream);
cudaError_t launch_set_query_ids_raw(void* query_list_ptr,
                                     const uint32_t* d_query_ids,
                                     int num_blocks,
                                     int step_size,
                                     cudaStream_t stream);
cudaError_t launch_write_graph_edges_raw(uint32_t* graph_ptr,
                                         int64_t degree,
                                         void* query_list_ptr,
                                         int num_blocks,
                                         int num_queries,
                                         cudaStream_t stream);
cudaError_t launch_extract_edge_counts_raw(const QueryCandidates<uint32_t, float>* query_list,
                                           int* edge_counts,
                                           int count,
                                           cudaStream_t stream);
cudaError_t launch_scatter_prefix_offsets_raw(QueryCandidates<uint32_t, float>* query_list,
                                              const int* edge_offsets,
                                              int count,
                                              int num_blocks,
                                              cudaStream_t stream);
cudaError_t launch_create_reverse_edge_list_raw(void* query_list_ptr,
                                                int step_size,
                                                int num_blocks,
                                                uint32_t* edge_src,
                                                DistPair<uint32_t, float>* edge_dist_pair,
                                                cudaStream_t stream);
cudaError_t launch_extract_edge_dests_raw(const DistPair<uint32_t, float>* edge_dist_pair,
                                          uint32_t* edge_dest,
                                          int total_edges,
                                          cudaStream_t stream);
cudaError_t launch_populate_reverse_list_raw(QueryCandidates<uint32_t, float>* reverse_list,
                                             const uint32_t* edge_src,
                                             const uint32_t* edge_dest,
                                             const int* unique_indices,
                                             int unique_dests,
                                             int total_edges,
                                             int rev_start,
                                             int reverse_batch,
                                             int num_blocks,
                                             cudaStream_t stream);
cudaError_t launch_transpose_pq_encoding_table_raw(const float* in,
                                                   float* out,
                                                   int pq_dim,
                                                   int pq_codebook_size,
                                                   int dim_per_subspace,
                                                   size_t total,
                                                   cudaStream_t stream);

int get_sort_smem_size_raw(int degree, int visited_size);
cudaError_t launch_sort_pairs_raw(void* query_list_ptr,
                                  int num_blocks,
                                  int sort_smem_size,
                                  int num_queries,
                                  int topk,
                                  cudaStream_t stream);
cudaError_t cub_reverse_edge_temp_storage_bytes_raw(DistPair<uint32_t, float>* edge_dist_pair,
                                                    uint32_t* edge_dest,
                                                    uint32_t* edge_src,
                                                    int* edge_counts,
                                                    int* edge_offsets,
                                                    int max_edges_i32,
                                                    int max_batchsize,
                                                    size_t& temp_storage_bytes,
                                                    size_t& scan_temp_bytes,
                                                    cudaStream_t stream);
cudaError_t cub_exclusive_sum_i32_raw(void* temp_storage,
                                      size_t& temp_storage_bytes,
                                      const int* d_in,
                                      int* d_out,
                                      int num_items,
                                      cudaStream_t stream);
cudaError_t cub_merge_sort_dist_pairs_raw(void* temp_storage,
                                          size_t& temp_storage_bytes,
                                          DistPair<uint32_t, float>* d_keys,
                                          uint32_t* d_values,
                                          int num_items,
                                          cudaStream_t stream);
cudaError_t cub_merge_sort_edge_pairs_raw(void* temp_storage,
                                          size_t& temp_storage_bytes,
                                          uint32_t* d_keys,
                                          uint32_t* d_values,
                                          int num_items,
                                          cudaStream_t stream);
cudaError_t cub_unique_by_key_dests_raw(void* temp_storage,
                                        size_t& temp_storage_bytes,
                                        const uint32_t* d_keys_in,
                                        uint32_t* d_keys_out,
                                        int* d_values_out,
                                        int* d_num_selected_out,
                                        int num_items,
                                        cudaStream_t stream);

template <typename IdxT>
CUVS_EXPORT void init_graph_upper_bound(raft::resources const& res,
                                        raft::device_matrix_view<IdxT, int64_t> d_graph)
{
  RAFT_CUDA_TRY(launch_fill_upper_bound_u32_raw(
    d_graph.data_handle(), d_graph.size(), raft::resource::get_cuda_stream(res).get()));
}

template <typename accT, typename IdxT>
CUVS_EXPORT int get_sort_smem_size(int degree, int visited_size)
{
  return get_sort_smem_size_raw(degree, visited_size);
}

template <typename IdxT, typename accT>
CUVS_EXPORT void launch_init_query_candidate_list(QueryCandidates<IdxT, accT>* query_list,
                                                  IdxT* visited_ids,
                                                  accT* visited_dists,
                                                  int num_queries,
                                                  int max_size,
                                                  int extra_queries_in_list,
                                                  cudaStream_t stream)
{
  RAFT_CUDA_TRY(launch_init_query_candidate_list_raw(
    query_list, visited_ids, visited_dists, num_queries, max_size, extra_queries_in_list, stream));
}

template <typename IdxT, typename accT>
CUVS_EXPORT void launch_set_query_ids(
  void* query_list_ptr, IdxT* d_query_ids, int num_blocks, int step_size, cudaStream_t stream)
{
  RAFT_CUDA_TRY(
    launch_set_query_ids_raw(query_list_ptr, d_query_ids, num_blocks, step_size, stream));
}

template <typename accT, typename IdxT>
CUVS_EXPORT void launch_sort_pairs(void* query_list_ptr,
                                   int num_blocks,
                                   int sort_smem_size,
                                   int num_queries,
                                   int topk,
                                   cudaStream_t stream)
{
  RAFT_CUDA_TRY(
    launch_sort_pairs_raw(query_list_ptr, num_blocks, sort_smem_size, num_queries, topk, stream));
}

template <typename accT, typename IdxT>
CUVS_EXPORT void launch_write_graph_edges(raft::device_matrix_view<IdxT, int64_t> d_graph,
                                          void* query_list_ptr,
                                          int num_blocks,
                                          int degree,
                                          int num_queries,
                                          cudaStream_t stream)
{
  (void)degree;
  RAFT_CUDA_TRY(launch_write_graph_edges_raw(
    d_graph.data_handle(), d_graph.extent(1), query_list_ptr, num_blocks, num_queries, stream));
}

template <typename accT, typename IdxT>
CUVS_EXPORT std::pair<size_t, size_t> get_reverse_edge_temp_storage_bytes(
  DistPair<IdxT, accT>* edge_dist_pair,
  IdxT* edge_dest,
  IdxT* edge_src,
  int* edge_counts,
  int* edge_offsets,
  int64_t max_total_edges,
  int max_batchsize,
  cudaStream_t stream)
{
  RAFT_EXPECTS(max_total_edges <= std::numeric_limits<int>::max(),
               "max_total_edges (%ld) exceeds INT_MAX",
               static_cast<long>(max_total_edges));
  size_t temp_storage_bytes = 0;
  size_t scan_temp_bytes    = 0;
  RAFT_CUDA_TRY(cub_reverse_edge_temp_storage_bytes_raw(edge_dist_pair,
                                                        edge_dest,
                                                        edge_src,
                                                        edge_counts,
                                                        edge_offsets,
                                                        static_cast<int>(max_total_edges),
                                                        max_batchsize,
                                                        temp_storage_bytes,
                                                        scan_temp_bytes,
                                                        stream));
  return {temp_storage_bytes, scan_temp_bytes};
}

template <typename accT, typename IdxT>
CUVS_EXPORT ReverseEdgesResult<IdxT> prepare_reverse_edges(raft::resources const& res,
                                                           QueryCandidates<IdxT, accT>* query_list,
                                                           int step_size,
                                                           int degree,
                                                           int num_blocks,
                                                           int* edge_counts,
                                                           int* edge_offsets,
                                                           uint8_t* scan_temp_storage,
                                                           size_t scan_temp_bytes,
                                                           IdxT* edge_src,
                                                           DistPair<IdxT, accT>* edge_dist_pair,
                                                           IdxT* edge_dest,
                                                           IdxT* edge_dest_vec,
                                                           uint8_t* temp_sort_storage,
                                                           size_t temp_storage_bytes)
{
  (void)degree;
  auto stream     = raft::resource::get_cuda_stream(res);
  cudaStream_t cs = stream.get();
  auto large_ws   = raft::resource::get_large_workspace_resource_ref(res);

  const int prefix_count = step_size + 1;
  RAFT_CUDA_TRY(launch_extract_edge_counts_raw(query_list, edge_counts, prefix_count, cs));
  RAFT_CUDA_TRY(cub_exclusive_sum_i32_raw(
    scan_temp_storage, scan_temp_bytes, edge_counts, edge_offsets, prefix_count, cs));
  RAFT_CUDA_TRY(
    launch_scatter_prefix_offsets_raw(query_list, edge_offsets, prefix_count, num_blocks, cs));

  int total_edges = 0;
  raft::copy(&total_edges, edge_offsets + step_size, 1, stream);
  raft::resource::sync_stream(res);

  RAFT_CUDA_TRY(launch_create_reverse_edge_list_raw(
    query_list, step_size, num_blocks, edge_src, edge_dist_pair, cs));
  RAFT_CUDA_TRY(cub_merge_sort_dist_pairs_raw(
    temp_sort_storage, temp_storage_bytes, edge_dist_pair, edge_src, total_edges, cs));
  RAFT_CUDA_TRY(launch_extract_edge_dests_raw(edge_dist_pair, edge_dest, total_edges, cs));
  RAFT_CUDA_TRY(cub_merge_sort_edge_pairs_raw(
    temp_sort_storage, temp_storage_bytes, edge_dest, edge_src, total_edges, cs));

  auto unique_indices = raft::make_device_vector<int>(res, total_edges);
  rmm::device_scalar<int> d_num_unique(stream, large_ws);
  size_t unique_temp_bytes = 0;
  RAFT_CUDA_TRY(cub_unique_by_key_dests_raw(nullptr,
                                            unique_temp_bytes,
                                            edge_dest,
                                            edge_dest_vec,
                                            unique_indices.data_handle(),
                                            d_num_unique.data(),
                                            total_edges,
                                            cs));
  rmm::device_uvector<uint8_t> unique_temp(unique_temp_bytes, stream, large_ws);
  RAFT_CUDA_TRY(cub_unique_by_key_dests_raw(unique_temp.data(),
                                            unique_temp_bytes,
                                            edge_dest,
                                            edge_dest_vec,
                                            unique_indices.data_handle(),
                                            d_num_unique.data(),
                                            total_edges,
                                            cs));
  uint32_t unique_dests = static_cast<uint32_t>(d_num_unique.value(stream));

  return ReverseEdgesResult<uint32_t>{total_edges, unique_dests, std::move(unique_indices)};
}

template <typename accT, typename IdxT>
CUVS_EXPORT void launch_populate_reverse_list(QueryCandidates<IdxT, accT>* reverse_list,
                                              IdxT* edge_src,
                                              IdxT* edge_dest,
                                              int* unique_indices,
                                              int unique_dests,
                                              int total_edges,
                                              int N,
                                              int rev_start,
                                              int reverse_batch,
                                              int num_blocks,
                                              cudaStream_t stream)
{
  (void)N;
  RAFT_CUDA_TRY(launch_populate_reverse_list_raw(reverse_list,
                                                 edge_src,
                                                 edge_dest,
                                                 unique_indices,
                                                 unique_dests,
                                                 total_edges,
                                                 rev_start,
                                                 reverse_batch,
                                                 num_blocks,
                                                 stream));
}

CUVS_EXPORT void transpose_pq_encoding_table(
  raft::resources const& res,
  raft::device_vector_view<float, uint32_t> pq_encoding_table_device_vec_view,
  raft::device_matrix_view<float, uint32_t> pq_codebook_view,
  int pq_dim,
  int pq_codebook_size,
  int dim_per_subspace)
{
  RAFT_CUDA_TRY(
    launch_transpose_pq_encoding_table_raw(pq_encoding_table_device_vec_view.data_handle(),
                                           pq_codebook_view.data_handle(),
                                           pq_dim,
                                           pq_codebook_size,
                                           dim_per_subspace,
                                           pq_codebook_view.size(),
                                           raft::resource::get_cuda_stream(res).get()));
}

template CUVS_EXPORT void init_graph_upper_bound<uint32_t>(
  raft::resources const& res, raft::device_matrix_view<uint32_t, int64_t> d_graph);
template CUVS_EXPORT int get_sort_smem_size<float, uint32_t>(int degree, int visited_size);
template CUVS_EXPORT void launch_init_query_candidate_list<uint32_t, float>(
  QueryCandidates<uint32_t, float>* query_list,
  uint32_t* visited_ids,
  float* visited_dists,
  int num_queries,
  int max_size,
  int extra_queries_in_list,
  cudaStream_t stream);
template CUVS_EXPORT void launch_set_query_ids<uint32_t, float>(
  void* query_list_ptr, uint32_t* d_query_ids, int num_blocks, int step_size, cudaStream_t stream);
template CUVS_EXPORT void launch_sort_pairs<float, uint32_t>(void* query_list_ptr,
                                                             int num_blocks,
                                                             int sort_smem_size,
                                                             int num_queries,
                                                             int topk,
                                                             cudaStream_t stream);
template CUVS_EXPORT void launch_write_graph_edges<float, uint32_t>(
  raft::device_matrix_view<uint32_t, int64_t> d_graph,
  void* query_list_ptr,
  int num_blocks,
  int degree,
  int num_queries,
  cudaStream_t stream);
template CUVS_EXPORT std::pair<size_t, size_t> get_reverse_edge_temp_storage_bytes<float, uint32_t>(
  DistPair<uint32_t, float>* edge_dist_pair,
  uint32_t* edge_dest,
  uint32_t* edge_src,
  int* edge_counts,
  int* edge_offsets,
  int64_t max_total_edges,
  int max_batchsize,
  cudaStream_t stream);
template CUVS_EXPORT ReverseEdgesResult<uint32_t> prepare_reverse_edges<float, uint32_t>(
  raft::resources const& res,
  QueryCandidates<uint32_t, float>* query_list,
  int step_size,
  int degree,
  int num_blocks,
  int* edge_counts,
  int* edge_offsets,
  uint8_t* scan_temp_storage,
  size_t scan_temp_bytes,
  uint32_t* edge_src,
  DistPair<uint32_t, float>* edge_dist_pair,
  uint32_t* edge_dest,
  uint32_t* edge_dest_vec,
  uint8_t* temp_sort_storage,
  size_t temp_storage_bytes);
template CUVS_EXPORT void launch_populate_reverse_list<float, uint32_t>(
  QueryCandidates<uint32_t, float>* reverse_list,
  uint32_t* edge_src,
  uint32_t* edge_dest,
  int* unique_indices,
  int unique_dests,
  int total_edges,
  int N,
  int rev_start,
  int reverse_batch,
  int num_blocks,
  cudaStream_t stream);

}  // namespace cuvs::neighbors::vamana::detail

namespace cuvs::neighbors::vamana {

#define CUVS_INST_VAMANA_SERIALIZE(DataT, IdxT)                      \
  void serialize(raft::resources const& handle,                      \
                 const std::string& file_prefix,                     \
                 const index<DataT, IdxT>& index_,                   \
                 bool include_dataset,                               \
                 bool sector_aligned)                                \
  {                                                                  \
    cuvs::neighbors::vamana::detail::serialize<DataT, IdxT>(         \
      handle, file_prefix, index_, include_dataset, sector_aligned); \
  }

CUVS_INST_VAMANA_SERIALIZE(float, uint32_t);
CUVS_INST_VAMANA_SERIALIZE(half, uint32_t);
CUVS_INST_VAMANA_SERIALIZE(int8_t, uint32_t);
CUVS_INST_VAMANA_SERIALIZE(uint8_t, uint32_t);

#undef CUVS_INST_VAMANA_SERIALIZE

}  // namespace cuvs::neighbors::vamana

namespace cuvs::neighbors::vamana {

#define CUVS_INST_VAMANA_CODEBOOKS(T)                                                       \
  auto deserialize_codebooks(const std::string& codebook_prefix, const int dim)             \
    -> cuvs::neighbors::vamana::codebook_params<T>                                          \
  {                                                                                         \
    return cuvs::neighbors::vamana::detail::deserialize_codebooks<T>(codebook_prefix, dim); \
  }

CUVS_INST_VAMANA_CODEBOOKS(float);

#undef CUVS_INST_VAMANA_CODEBOOKS

}  // namespace cuvs::neighbors::vamana
