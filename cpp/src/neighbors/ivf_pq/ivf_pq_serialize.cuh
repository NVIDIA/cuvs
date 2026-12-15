/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../util/kvikio_serialize.hpp"
#include "../../util/serialize_validation.hpp"
#include "../ivf_common.cuh"
#include "../ivf_list.cuh"
#include "../ivf_pq_impl.hpp"
#include "ivf_pq_assignment.cuh"
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/ivf_pq.hpp>
#include <raft/core/copy.cuh>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/core/serialize.hpp>

#include <fstream>
#include <memory>
#include <optional>
#include <variant>

namespace cuvs::neighbors::ivf_pq::detail {

// Serialization version
// Version 4 adds codes_layout field
// Version 5 adds the approximate assignment setting (index_params::assignment)
constexpr int kSerializationVersion = 5;

// Kinds of approximate assignment in a serialized index. These numbers are part of the file format:
// never renumber them, only add new ones.
constexpr std::uint8_t kAssignmentKindNone = 0;
constexpr std::uint8_t kAssignmentKindIvf  = 1;

/**
 * Write the index to an output stream
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @param[in] handle the raft handle
 * @param[in] os output stream
 * @param[in] index IVF-PQ index
 *
 */
template <typename IdxT, typename Output>
void serialize(raft::resources const& handle_, Output& os, const index<IdxT>& index)
{
  RAFT_LOG_DEBUG("Size %zu, dim %d, pq_dim %d, pq_bits %d",
                 static_cast<size_t>(index.size()),
                 static_cast<int>(index.dim()),
                 static_cast<int>(index.pq_dim()),
                 static_cast<int>(index.pq_bits()));

  raft::serialize_scalar(handle_, os, kSerializationVersion);
  raft::serialize_scalar(handle_, os, index.size());
  raft::serialize_scalar(handle_, os, index.dim());
  raft::serialize_scalar(handle_, os, index.pq_bits());
  raft::serialize_scalar(handle_, os, index.pq_dim());
  raft::serialize_scalar(handle_, os, index.conservative_memory_allocation());

  raft::serialize_scalar(handle_, os, index.metric());
  raft::serialize_scalar(handle_, os, index.codebook_kind());
  raft::serialize_scalar(handle_, os, index.codes_layout());
  raft::serialize_scalar(handle_, os, index.n_lists());
  {
    const auto& state = assignment_access::get(index);
    // The kind is a stable number, not the position in the variant of index_params::assignment.
    raft::serialize_scalar(handle_, os, state ? kAssignmentKindIvf : kAssignmentKindNone);
    if (state) {
      raft::serialize_scalar(handle_, os, state->params.n_lists);
      raft::serialize_scalar(handle_, os, state->params.n_probes);
      raft::serialize_scalar(handle_, os, state->params.kmeans_n_iters);
    }
  }

  cuvs::util::detail::serialize_mdspan(handle_, os, index.pq_centers());
  cuvs::util::detail::serialize_mdspan(handle_, os, index.centers());
  cuvs::util::detail::serialize_mdspan(handle_, os, index.centers_rot());
  cuvs::util::detail::serialize_mdspan(handle_, os, index.rotation_matrix());

  auto sizes_host =
    raft::make_host_mdarray<uint32_t, uint32_t, raft::row_major>(index.list_sizes().extents());
  raft::copy(handle_, sizes_host.view(), index.list_sizes());
  raft::resource::sync_stream(handle_);
  cuvs::util::detail::serialize_mdspan(handle_, os, sizes_host.view());
  // NOTE: We use static_cast here because serialize_list requires the concrete list type
  // to access the spec_type for determining the serialized data layout.
  if (index.codes_layout() == list_layout::FLAT) {
    auto list_store_spec = list_spec_flat<uint32_t, IdxT>{index.pq_bits(), index.pq_dim(), true};
    for (uint32_t label = 0; label < index.n_lists(); label++) {
      auto& typed_list = static_cast<const list_data_flat<IdxT>&>(*index.lists()[label]);
      ivf::serialize_list(handle_, os, typed_list, list_store_spec, sizes_host(label));
    }
  } else {
    auto list_store_spec =
      list_spec_interleaved<uint32_t, IdxT>{index.pq_bits(), index.pq_dim(), true};
    for (uint32_t label = 0; label < index.n_lists(); label++) {
      auto& typed_list = static_cast<const list_data_interleaved<IdxT>&>(*index.lists()[label]);
      ivf::serialize_list(handle_, os, typed_list, list_store_spec, sizes_host(label));
    }
  }
}

/**
 * Save the index to file.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @param[in] handle the raft handle
 * @param[in] filename the file name for saving the index
 * @param[in] index IVF-PQ index
 *
 */
template <typename IdxT>
void serialize(raft::resources const& handle_,
               const std::string& filename,
               const index<IdxT>& index)
{
  cuvs::util::kvikio_ofstream of(filename);

  detail::serialize(handle_, of, index);

  of.close();
  if (!of) { RAFT_FAIL("Error writing output %s", filename.c_str()); }
  return;
}

/**
 * Load index from input stream
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @param[in] handle the raft handle
 * @param[in] is input stream
 *
 */
template <typename IdxT, typename Input>
auto deserialize_impl(raft::resources const& handle_, Input& input) -> index<IdxT>
{
  auto& is = cuvs::util::detail::input_stream(input);

  auto ver = raft::deserialize_scalar<int>(handle_, is);
  // Version 4 has no assignment setting: the approximate assignment is off.
  if (ver != 4 && ver != kSerializationVersion) {
    RAFT_FAIL("serialization version mismatch %d vs. %d", ver, kSerializationVersion);
  }
  auto n_rows  = raft::deserialize_scalar<IdxT>(handle_, is);
  auto dim     = raft::deserialize_scalar<std::uint32_t>(handle_, is);
  auto pq_bits = raft::deserialize_scalar<std::uint32_t>(handle_, is);
  auto pq_dim  = raft::deserialize_scalar<std::uint32_t>(handle_, is);
  auto cma     = raft::deserialize_scalar<bool>(handle_, is);

  auto metric        = raft::deserialize_scalar<cuvs::distance::DistanceType>(handle_, is);
  auto codebook_kind = raft::deserialize_scalar<cuvs::neighbors::ivf_pq::codebook_gen>(handle_, is);
  auto codes_layout  = raft::deserialize_scalar<cuvs::neighbors::ivf_pq::list_layout>(handle_, is);
  auto n_lists       = raft::deserialize_scalar<std::uint32_t>(handle_, is);
  std::optional<std::variant<ivf_assignment_params>> assignment;
  if (ver >= 5) {
    auto kind = raft::deserialize_scalar<std::uint8_t>(handle_, is);
    RAFT_EXPECTS(kind == kAssignmentKindNone || kind == kAssignmentKindIvf,
                 "Unknown approximate assignment kind %u in the serialized index",
                 static_cast<unsigned>(kind));
    if (kind == kAssignmentKindIvf) {
      ivf_assignment_params ivf;
      ivf.n_lists        = raft::deserialize_scalar<std::uint32_t>(handle_, is);
      ivf.n_probes       = raft::deserialize_scalar<std::uint32_t>(handle_, is);
      ivf.kmeans_n_iters = raft::deserialize_scalar<std::uint32_t>(handle_, is);
      assignment         = ivf;
    }
  }

  RAFT_LOG_DEBUG("n_rows %zu, dim %d, pq_dim %d, pq_bits %d, n_lists %d",
                 static_cast<std::size_t>(n_rows),
                 static_cast<int>(dim),
                 static_cast<int>(pq_dim),
                 static_cast<int>(pq_bits),
                 static_cast<int>(n_lists));

  RAFT_EXPECTS(cuvs::util::is_valid_distance_type(metric),
               "ivf_pq::deserialize: invalid metric value %d",
               static_cast<int>(metric));
  RAFT_EXPECTS(cuvs::util::is_valid_codebook_gen(codebook_kind),
               "ivf_pq::deserialize: invalid codebook_gen value %d",
               static_cast<int>(codebook_kind));
  RAFT_EXPECTS(cuvs::util::is_valid_list_layout(codes_layout),
               "ivf_pq::deserialize: invalid list_layout value %d",
               static_cast<int>(codes_layout));
  if (assignment) { check_assignment_supported(dim, coarse_clustering_metric(metric)); }
  RAFT_EXPECTS(n_lists <= cuvs::util::kMaxIvfNLists,
               "ivf_pq::deserialize: n_lists=%u exceeds maximum %u",
               n_lists,
               cuvs::util::kMaxIvfNLists);
  RAFT_EXPECTS(cuvs::util::is_mul_no_overflow(static_cast<std::size_t>(n_lists),
                                              static_cast<std::size_t>(dim)),
               "ivf_pq::deserialize: integer overflow in n_lists*dim "
               "(n_lists=%u, dim=%u)",
               n_lists,
               dim);
  RAFT_EXPECTS(cuvs::util::is_mul_no_overflow(static_cast<std::size_t>(n_lists),
                                              static_cast<std::size_t>(pq_dim),
                                              static_cast<std::size_t>(pq_bits)),
               "ivf_pq::deserialize: integer overflow in n_lists*pq_dim*pq_bits "
               "(n_lists=%u, pq_dim=%u, pq_bits=%u)",
               n_lists,
               pq_dim,
               pq_bits);

  // Create owning_impl directly to get mutable access for deserialization
  auto impl = std::make_unique<owning_impl<IdxT>>(
    handle_, metric, codebook_kind, n_lists, dim, pq_bits, pq_dim, cma, codes_layout);

  // Deserialize center/matrix data using mutable accessors
  cuvs::util::detail::deserialize_mdspan(handle_, input, impl->pq_centers());
  cuvs::util::detail::deserialize_mdspan(handle_, input, impl->centers());
  cuvs::util::detail::deserialize_mdspan(handle_, input, impl->centers_rot());
  cuvs::util::detail::deserialize_mdspan(handle_, input, impl->rotation_matrix());
  cuvs::util::detail::deserialize_mdspan(handle_, input, impl->list_sizes());
  if (codes_layout == list_layout::FLAT) {
    auto list_device_spec = list_spec_flat<uint32_t, IdxT>{pq_bits, pq_dim, cma};
    auto list_store_spec  = list_spec_flat<uint32_t, IdxT>{pq_bits, pq_dim, true};
    for (auto& list_data_base_ptr : impl->lists()) {
      std::shared_ptr<list_data_flat<IdxT>> typed_list;
      ivf::deserialize_list(handle_, input, typed_list, list_store_spec, list_device_spec);
      list_data_base_ptr = typed_list;
    }
  } else {
    auto list_device_spec = list_spec_interleaved<uint32_t, IdxT>{pq_bits, pq_dim, cma};
    auto list_store_spec  = list_spec_interleaved<uint32_t, IdxT>{pq_bits, pq_dim, true};
    for (auto& list_data_base_ptr : impl->lists()) {
      std::shared_ptr<list_data_interleaved<IdxT>> typed_list;
      ivf::deserialize_list(handle_, input, typed_list, list_store_spec, list_device_spec);
      list_data_base_ptr = typed_list;
    }
  }

  index<IdxT> idx(std::move(impl));
  assignment_access::set(idx, assignment);

  raft::resource::sync_stream(handle_);

  ivf::detail::recompute_internal_state(handle_, idx);

  return idx;
}

template <typename IdxT>
auto deserialize(raft::resources const& handle_, std::istream& is) -> index<IdxT>
{
  return deserialize_impl<IdxT>(handle_, is);
}

/**
 * Load index from file.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @param[in] handle the raft handle
 * @param[in] filename the name of the file that stores the index
 *
 */
template <typename IdxT>
auto deserialize(raft::resources const& handle_, const std::string& filename) -> index<IdxT>
{
  cuvs::util::kvikio_file_reader reader(filename);
  return deserialize_impl<IdxT>(handle_, reader);
}

}  // namespace cuvs::neighbors::ivf_pq::detail
