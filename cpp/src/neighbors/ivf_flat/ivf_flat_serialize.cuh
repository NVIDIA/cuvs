/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../util/kvikio_serialize.hpp"
#include "../../util/serialize_validation.hpp"
#include "../ivf_common.cuh"
#include "../ivf_list.cuh"
#include "ivf_flat_helpers.cuh"
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/ivf_flat.hpp>

#include <raft/core/copy.cuh>
#include <raft/core/mdarray.hpp>
#include <raft/core/numpy_serializer.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/serialize.hpp>

#include <fstream>

namespace cuvs::neighbors::ivf_flat::detail {

// Serialization version
// No backward compatibility yet; that is, can't add additional fields without breaking
// backward compatibility.
// TODO(hcho3) Implement next-gen serializer for IVF that allows for expansion in a backward
//             compatible fashion.
constexpr int serialization_version = 5;

/**
 * Save the index to file.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @param[in] handle the raft handle
 * @param[in] filename the file name for saving the index
 * @param[in] index_ IVF-Flat index
 *
 */
template <typename T, typename IdxT, typename Output>
void serialize(raft::resources const& handle, Output& os, const index<T, IdxT>& index_)
{
  RAFT_LOG_DEBUG(
    "Saving IVF-Flat index, size %zu, dim %u", static_cast<size_t>(index_.size()), index_.dim());

  std::string dtype_string = cuvs::util::detail::numpy_dtype_string<T>();
  dtype_string.resize(4);
  os << dtype_string;

  serialize_scalar(handle, os, serialization_version);
  serialize_scalar(handle, os, index_.size());
  serialize_scalar(handle, os, index_.dim());
  serialize_scalar(handle, os, index_.n_lists());
  serialize_scalar(handle, os, index_.metric());
  serialize_scalar(handle, os, index_.adaptive_centers());
  serialize_scalar(handle, os, index_.conservative_memory_allocation());
  cuvs::util::detail::serialize_mdspan(handle, os, index_.centers());
  if (index_.center_norms()) {
    bool has_norms = true;
    serialize_scalar(handle, os, has_norms);
    cuvs::util::detail::serialize_mdspan(handle, os, *index_.center_norms());
  } else {
    bool has_norms = false;
    serialize_scalar(handle, os, has_norms);
  }
  auto sizes_host = raft::make_host_vector<uint32_t, uint32_t>(index_.list_sizes().extent(0));
  raft::copy(handle, sizes_host.view(), index_.list_sizes());
  raft::resource::sync_stream(handle);
  cuvs::util::detail::serialize_mdspan(handle, os, sizes_host.view());

  list_spec<uint32_t, T, IdxT> list_store_spec{index_.dim(), true};
  ivf::detail::serialize_lists<list_data<T, IdxT>>(
    handle,
    os,
    list_store_spec,
    raft::make_const_mdspan(sizes_host.view()),
    [&index_](uint32_t label) { return index_.lists()[label].get(); });
  raft::resource::sync_stream(handle);
}

template <typename T, typename IdxT>
void serialize(raft::resources const& handle,
               const std::string& filename,
               const index<T, IdxT>& index_)
{
  cuvs::util::kvikio_ofstream of(filename);

  detail::serialize(handle, of, index_);

  of.close();
  if (!of) { RAFT_FAIL("Error writing output %s", filename.c_str()); }
}

/** Load an index from file.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @param[in] handle the raft handle
 * @param[in] filename the name of the file that stores the index
 * @param[in] index_ IVF-Flat index
 *
 */
template <typename T, typename IdxT, typename Input>
auto deserialize_impl(raft::resources const& handle, Input& input) -> index<T, IdxT>
{
  auto& is = cuvs::util::detail::input_stream(input);

  char dtype_string[4];
  RAFT_EXPECTS(is.read(dtype_string, 4), "ivf_flat::deserialize: failed to read dtype prefix");
  RAFT_EXPECTS(cuvs::util::validate_serialized_dtype<T>(dtype_string, sizeof(dtype_string)),
               "ivf_flat::deserialize: serialized dtype prefix does not match requested type");

  auto ver = raft::deserialize_scalar<int>(handle, is);
  if (ver != serialization_version) {
    RAFT_FAIL("serialization version mismatch, expected %d, got %d ", serialization_version, ver);
  }
  [[maybe_unused]] auto n_rows = raft::deserialize_scalar<IdxT>(handle, is);
  auto dim                     = raft::deserialize_scalar<std::uint32_t>(handle, is);
  auto n_lists                 = raft::deserialize_scalar<std::uint32_t>(handle, is);
  auto metric                  = raft::deserialize_scalar<cuvs::distance::DistanceType>(handle, is);
  bool adaptive_centers        = raft::deserialize_scalar<bool>(handle, is);
  bool cma                     = raft::deserialize_scalar<bool>(handle, is);

  RAFT_EXPECTS(cuvs::util::is_valid_distance_type(metric),
               "ivf_flat::deserialize: invalid metric value %d",
               static_cast<int>(metric));
  RAFT_EXPECTS(n_lists <= cuvs::util::kMaxIvfNLists,
               "ivf_flat::deserialize: n_lists=%u exceeds maximum %u",
               n_lists,
               cuvs::util::kMaxIvfNLists);
  RAFT_EXPECTS(cuvs::util::is_mul_no_overflow(
                 static_cast<std::size_t>(n_lists), static_cast<std::size_t>(dim), sizeof(T)),
               "ivf_flat::deserialize: integer overflow in n_lists*dim*sizeof(T) "
               "(n_lists=%u, dim=%u)",
               n_lists,
               dim);

  index<T, IdxT> index_ = index<T, IdxT>(handle, metric, n_lists, adaptive_centers, cma, dim);

  cuvs::util::detail::deserialize_mdspan(handle, input, index_.centers());
  bool has_norms = raft::deserialize_scalar<bool>(handle, is);
  if (has_norms) {
    index_.allocate_center_norms(handle);
    if (!index_.center_norms()) {
      RAFT_FAIL("Error inconsistent center norms");
    } else {
      auto center_norms = index_.center_norms().value();
      cuvs::util::detail::deserialize_mdspan(handle, input, center_norms);
    }
  }
  cuvs::util::detail::deserialize_mdspan(handle, input, index_.list_sizes());

  list_spec<uint32_t, T, IdxT> list_device_spec{index_.dim(), cma};
  list_spec<uint32_t, T, IdxT> list_store_spec{index_.dim(), true};
  ivf::detail::deserialize_lists<list_data<T, IdxT>>(
    handle,
    input,
    list_store_spec,
    list_device_spec,
    raft::make_const_mdspan(index_.list_sizes()),
    [&index_](uint32_t label, std::shared_ptr<list_data<T, IdxT>> list) {
      index_.lists()[label] = std::move(list);
    });
  raft::resource::sync_stream(handle);

  if constexpr (std::is_same_v<IdxT, int64_t>) {
    cuvs::neighbors::ivf_flat::helpers::recompute_internal_state(handle, &index_);
  } else {
    RAFT_FAIL("Unsupported index type for ivf_flat::deserialize in host-only TU");
  }

  return index_;
}

template <typename T, typename IdxT>
auto deserialize(raft::resources const& handle, std::istream& is) -> index<T, IdxT>
{
  return deserialize_impl<T, IdxT>(handle, is);
}

template <typename T, typename IdxT>
auto deserialize(raft::resources const& handle, const std::string& filename) -> index<T, IdxT>
{
  cuvs::util::kvikio_file_reader reader(filename);
  return deserialize_impl<T, IdxT>(handle, reader);
}
}  // namespace cuvs::neighbors::ivf_flat::detail

#define CUVS_INST_IVF_FLAT_SERIALIZE(T, IdxT)                                           \
  void serialize(raft::resources const& handle,                                         \
                 const std::string& filename,                                           \
                 const cuvs::neighbors::ivf_flat::index<T, IdxT>& index)                \
  {                                                                                     \
    cuvs::neighbors::ivf_flat::detail::serialize(handle, filename, index);              \
  }                                                                                     \
                                                                                        \
  void serialize(raft::resources const& handle,                                         \
                 std::ostream& os,                                                      \
                 const cuvs::neighbors::ivf_flat::index<T, IdxT>& index)                \
  {                                                                                     \
    cuvs::neighbors::ivf_flat::detail::serialize(handle, os, index);                    \
  }                                                                                     \
                                                                                        \
  void deserialize(raft::resources const& handle,                                       \
                   const std::string& filename,                                         \
                   cuvs::neighbors::ivf_flat::index<T, IdxT>* index)                    \
  {                                                                                     \
    *index = cuvs::neighbors::ivf_flat::detail::deserialize<T, IdxT>(handle, filename); \
  }                                                                                     \
  void deserialize(raft::resources const& handle,                                       \
                   std::istream& is,                                                    \
                   cuvs::neighbors::ivf_flat::index<T, IdxT>* index)                    \
  {                                                                                     \
    *index = cuvs::neighbors::ivf_flat::detail::deserialize<T, IdxT>(handle, is);       \
  }
