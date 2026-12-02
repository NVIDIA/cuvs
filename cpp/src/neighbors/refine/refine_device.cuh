/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../core/nvtx.hpp"
#include "../detail/ann_utils.cuh"
#include "../ivf_flat/ivf_flat_build.cuh"
#include "../ivf_flat/ivf_flat_interleaved_scan_ext.cuh"
#include "refine_common.hpp"
#include "refine_direct.cuh"
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/ivf_flat.hpp>
#include <limits>
#include <optional>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/map.cuh>
#include <raft/matrix/detail/select_warpsort.cuh>
#include <raft/matrix/init.cuh>
#include <rmm/error.hpp>
#include <type_traits>

namespace cuvs::neighbors {

namespace detail {
/**
 * See cuvs::neighbors::refine for docs.
 */
template <typename idx_t, typename data_t, typename distance_t, typename matrix_idx>
void refine_device(
  raft::resources const& handle,
  raft::device_matrix_view<const data_t, matrix_idx, raft::row_major> dataset,
  raft::device_matrix_view<const data_t, matrix_idx, raft::row_major> queries,
  raft::device_matrix_view<const idx_t, matrix_idx, raft::row_major> neighbor_candidates,
  raft::device_matrix_view<idx_t, matrix_idx, raft::row_major> indices,
  raft::device_matrix_view<distance_t, matrix_idx, raft::row_major> distances,
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Unexpanded)
{
  matrix_idx n_candidates = neighbor_candidates.extent(1);
  matrix_idx n_queries    = queries.extent(0);
  matrix_idx dim          = dataset.extent(1);
  uint32_t k              = static_cast<uint32_t>(indices.extent(1));

  cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "neighbors::refine(%zu, %u)", size_t(n_queries), uint32_t(n_candidates));

  refine_check_input(dataset.extents(),
                     queries.extents(),
                     neighbor_candidates.extents(),
                     indices.extents(),
                     distances.extents(),
                     metric);

  if constexpr (std::is_same_v<data_t, float> && std::is_same_v<distance_t, float>) {
    using Metric = cuvs::distance::DistanceType;
    if ((metric == Metric::L2Unexpanded || metric == Metric::InnerProduct) && k > 0 &&
        static_cast<uint64_t>(n_candidates) <= std::numeric_limits<uint32_t>::max() &&
        n_queries > 0 && n_queries <= std::numeric_limits<int>::max() && dim > 0 &&
        dim <= std::numeric_limits<int>::max() - 4) {
      // The direct kernel reads candidate IDs while writing results. Preserve the staged path
      // when the input and output ID buffers overlap.
      const auto input_begin  = reinterpret_cast<uintptr_t>(neighbor_candidates.data_handle());
      const auto output_begin = reinterpret_cast<uintptr_t>(indices.data_handle());
      const auto input_size   = static_cast<uint64_t>(n_queries) * n_candidates;
      const auto output_size  = static_cast<uint64_t>(n_queries) * k;
      const bool disjoint     = input_begin <= output_begin
                                  ? (output_begin - input_begin) / sizeof(idx_t) >= input_size
                                  : (input_begin - output_begin) / sizeof(idx_t) >= output_size;
      if (disjoint) {
        const auto stream             = raft::resource::get_cuda_stream(handle);
        const auto workspace          = raft::resource::get_workspace_resource_ref(handle);
        auto* output_distances        = distances.data_handle();
        const auto overlaps_distances = [&](const float* input, uint64_t size) {
          if (size == 0) { return false; }
          const auto input_address  = reinterpret_cast<uintptr_t>(input);
          const auto output_address = reinterpret_cast<uintptr_t>(output_distances);
          return input_address <= output_address
                   ? (output_address - input_address) / sizeof(float) < size
                   : (input_address - output_address) / sizeof(float) < output_size;
        };
        const bool queries_overlap =
          overlaps_distances(queries.data_handle(), static_cast<uint64_t>(n_queries) * dim);
        const auto model  = get_refine_device_model<idx_t>();
        const auto config = choose_refine_config(model, n_queries, dim, n_candidates, k);
        try {
          // Defer writes to aliased inputs until all blocks have finished reading them.
          std::optional<rmm::device_uvector<float>> staged_distances;
          if (queries_overlap ||
              overlaps_distances(dataset.data_handle(),
                                 static_cast<uint64_t>(dataset.extent(0)) * dim)) {
            staged_distances.emplace(output_size, stream, workspace);
            output_distances = staged_distances->data();
          }
          direct_refine(config,
                        model.grid_limit,
                        dataset.data_handle(),
                        queries.data_handle(),
                        neighbor_candidates.data_handle(),
                        static_cast<uint32_t>(n_queries),
                        static_cast<int>(dim),
                        static_cast<uint32_t>(n_candidates),
                        k,
                        metric == Metric::InnerProduct,
                        indices.data_handle(),
                        output_distances,
                        stream,
                        workspace);
          if (staged_distances) {
            RAFT_CUDA_TRY(cudaMemcpyAsync(distances.data_handle(),
                                          output_distances,
                                          output_size * sizeof(float),
                                          cudaMemcpyDeviceToDevice,
                                          stream.get()));
          }
          return;
        } catch (const rmm::bad_alloc&) {
          // Direct refinement reserves scratch before launching kernels. IVF-Flat stages
          // candidates, but still reads queries while writing distances.
          if (queries_overlap || k > raft::matrix::detail::select::warpsort::kMaxCapacity) {
            throw;
          }
        }
      }
    }
  }

  // The IVF-Flat fallback uses warp-sort, which has a smaller output capacity.
  RAFT_EXPECTS(k <= raft::matrix::detail::select::warpsort::kMaxCapacity,
               "k must be less than topk::kMaxCapacity (%d).",
               raft::matrix::detail::select::warpsort::kMaxCapacity);

  // The refinement search can be mapped to an IVF flat search:
  // - We consider that the candidate vectors form a cluster, separately for each query.
  // - In other words, the n_queries * n_candidates vectors form n_queries clusters, each with
  //   n_candidates elements.
  // - We consider that the coarse level search is already performed and assigned a single cluster
  //   to search for each query (the cluster formed from the corresponding candidates).
  // - We run IVF flat search with n_probes=1 to select the best k elements of the candidates.
  rmm::device_uvector<uint32_t> fake_coarse_idx(n_queries, raft::resource::get_cuda_stream(handle));

  raft::linalg::map_offset(handle,
                           raft::make_device_vector_view(fake_coarse_idx.data(), n_queries),
                           raft::cast_op<uint32_t>{});

  cuvs::neighbors::ivf_flat::index<data_t, int64_t> refinement_index(
    handle, metric, n_queries, false, true, dim);

  cuvs::neighbors::ivf_flat::detail::fill_refinement_index<data_t, int64_t>(
    handle,
    &refinement_index,
    dataset.data_handle(),
    neighbor_candidates.data_handle(),
    static_cast<int64_t>(n_queries),
    static_cast<uint32_t>(n_candidates));
  uint32_t grid_dim_x = 1;

  // the neighbor ids will be computed in uint32_t as offset
  rmm::device_uvector<uint32_t> neighbors_uint32_buf(0, raft::resource::get_cuda_stream(handle));
  // Offsets per probe for each query [n_queries] as n_probes = 1
  rmm::device_uvector<uint32_t> chunk_index(n_queries, raft::resource::get_cuda_stream(handle));

  // we know that each cluster has exactly n_candidates entries
  raft::matrix::fill(
    handle, raft::make_device_vector_view(chunk_index.data(), n_queries), uint32_t(n_candidates));

  uint32_t* neighbors_uint32 = nullptr;
  if constexpr (sizeof(idx_t) == sizeof(uint32_t)) {
    neighbors_uint32 = reinterpret_cast<uint32_t*>(indices.data_handle());
  } else {
    neighbors_uint32_buf.resize(std::size_t(n_queries) * std::size_t(k),
                                raft::resource::get_cuda_stream(handle));
    neighbors_uint32 = neighbors_uint32_buf.data();
  }

  using acc_t = typename cuvs::spatial::knn::detail::utils::config<data_t>::value_t;

  cuvs::neighbors::ivf_flat::detail::ivfflat_interleaved_scan<data_t, acc_t, int64_t>(
    refinement_index,
    queries.data_handle(),
    fake_coarse_idx.data(),
    static_cast<uint32_t>(n_queries),
    0,
    metric,
    1,
    k,
    0,
    chunk_index.data(),
    cuvs::distance::is_min_close(metric),
    cuvs::neighbors::filtering::none_sample_filter(),
    neighbors_uint32,
    distances.data_handle(),
    grid_dim_x,
    raft::resource::get_cuda_stream(handle),
    std::nullopt);

  // postprocessing -- neighbors from position to actual id
  cuvs::neighbors::ivf::detail::postprocess_neighbors(indices.data_handle(),
                                                      neighbors_uint32,
                                                      refinement_index.inds_ptrs().data_handle(),
                                                      fake_coarse_idx.data(),
                                                      chunk_index.data(),
                                                      n_queries,
                                                      1,
                                                      k,
                                                      raft::resource::get_cuda_stream(handle));
}

}  // namespace detail

template <typename idx_t, typename data_t, typename distance_t, typename matrix_idx>
void refine_impl(
  raft::resources const& handle,
  raft::device_matrix_view<const data_t, matrix_idx, raft::row_major> dataset,
  raft::device_matrix_view<const data_t, matrix_idx, raft::row_major> queries,
  raft::device_matrix_view<const idx_t, matrix_idx, raft::row_major> neighbor_candidates,
  raft::device_matrix_view<idx_t, matrix_idx, raft::row_major> indices,
  raft::device_matrix_view<distance_t, matrix_idx, raft::row_major> distances,
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Unexpanded)
{
  detail::refine_device(handle, dataset, queries, neighbor_candidates, indices, distances, metric);
}
}  // namespace cuvs::neighbors
