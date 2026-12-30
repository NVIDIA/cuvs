/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "search_multi_kernel_launcher_jit.cuh"

#include "search_multi_kernel_helpers.cuh"

#include "hashmap.hpp"
#include "search_plan.cuh"
#include "topk_for_cagra/topk.h"  //todo replace with raft kernel
#include "utils.hpp"
#include <neighbors/detail/cagra/compute_distance-ext.cuh>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>

#include <cuvs/distance/distance.hpp>

#include <cuvs/neighbors/common.hpp>
#include <cuvs/selection/select_k.hpp>

#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>  // RAFT_CUDA_TRY_NOT_THROW is used TODO(tfeher): consider moving this to cuda_rt_essentials.hpp

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cassert>
#include <iostream>
#include <memory>
#include <numeric>
#include <vector>

namespace cuvs::neighbors::cagra::detail {
namespace multi_kernel_search {

// result_buffer (work buffer) for "multi-kernel"
// +--------------------+------------------------------+-------------------+
// | internal_top_k (A) | neighbors of internal_top_k  | internal_topk (B) |
// | <itopk_size>       | <search_width * graph_degree> | <itopk_size>      |
// +--------------------+------------------------------+-------------------+
// |<---                 result_buffer_allocation_size                 --->|
// |<---                       result_buffer_size  --->|                     // Double buffer (A)
//                      |<---  result_buffer_size                      --->| // Double buffer (B)
struct multi_kernel_plan_state {
  size_t itopk_size;
  size_t search_width;
  size_t max_queries;
  size_t min_iterations;
  size_t max_iterations;
  size_t num_random_samplings;
  uint64_t rand_xor_mask;
  int64_t graph_degree;
  int64_t hash_bitlen;
  size_t small_hash_bitlen;
  size_t small_hash_reset_interval;
  size_t hashmap_size;
  uint32_t result_buffer_size;
  uint32_t num_seeds;
};

template <typename DataT, typename IndexT, typename DistanceT, typename SourceIndexT = IndexT>
struct search_core {
  using DATA_T     = DataT;
  using INDEX_T    = IndexT;
  using DISTANCE_T = DistanceT;

  static_assert(std::is_same_v<DISTANCE_T, float>, "Only float is supported as resulting distance");

  size_t result_buffer_allocation_size;
  rmm::device_uvector<INDEX_T> result_indices;
  rmm::device_uvector<DISTANCE_T> result_distances;
  rmm::device_uvector<INDEX_T> parent_node_list;
  rmm::device_uvector<uint32_t> topk_hint;
  rmm::device_uvector<uint32_t> terminate_flag;
  rmm::device_uvector<uint32_t> topk_workspace;

  rmm::device_uvector<float> input_keys_storage;
  rmm::device_uvector<float> output_keys_storage;
  rmm::device_uvector<INDEX_T> input_values_storage;
  rmm::device_uvector<INDEX_T> output_values_storage;

  explicit search_core(raft::resources const& res)
    : result_indices(0, raft::resource::get_cuda_stream(res)),
      result_distances(0, raft::resource::get_cuda_stream(res)),
      parent_node_list(0, raft::resource::get_cuda_stream(res)),
      topk_hint(0, raft::resource::get_cuda_stream(res)),
      terminate_flag(1, raft::resource::get_cuda_stream(res)),
      topk_workspace(0, raft::resource::get_cuda_stream(res)),
      input_keys_storage(0, raft::resource::get_cuda_stream(res)),
      output_keys_storage(0, raft::resource::get_cuda_stream(res)),
      input_values_storage(0, raft::resource::get_cuda_stream(res)),
      output_values_storage(0, raft::resource::get_cuda_stream(res))
  {
  }

  uint32_t set_params(raft::resources const& res,
                      const multi_kernel_plan_state& st,
                      lightweight_uvector<INDEX_T>& hashmap)
  {
    const uint32_t rbuf_size =
      static_cast<uint32_t>(st.itopk_size + st.search_width * st.graph_degree);
    result_buffer_allocation_size = raft::round_up_safe<size_t>(rbuf_size + st.itopk_size, 32u);
    auto stream                   = raft::resource::get_cuda_stream(res);
    result_indices.resize(result_buffer_allocation_size * st.max_queries, stream);
    result_distances.resize(result_buffer_allocation_size * st.max_queries, stream);
    parent_node_list.resize(st.max_queries * st.search_width, stream);
    topk_hint.resize(st.max_queries, stream);
    hashmap.resize(st.hashmap_size / sizeof(INDEX_T), stream);

    const size_t topk_workspace_size = _cuann_find_topk_bufferSize(
      st.itopk_size, st.max_queries, rbuf_size, utils::get_cuda_data_type<DATA_T>());
    topk_workspace.resize(topk_workspace_size, stream);
    return rbuf_size;
  }

  void _find_topk(raft::resources const& handle,
                  uint32_t topK,
                  uint32_t sizeBatch,
                  uint32_t numElements,
                  const float* inputKeys,
                  uint32_t ldIK,
                  const INDEX_T* inputVals,
                  uint32_t ldIV,
                  float* outputKeys,
                  uint32_t ldOK,
                  INDEX_T* outputVals,
                  uint32_t ldOV,
                  void* workspace,
                  bool sort,
                  uint32_t* hints)
  {
    auto stream = raft::resource::get_cuda_stream(handle);
    if (topK <= 1024 && !(topK > 256 && numElements > 1024)) {
      _cuann_find_topk(topK,
                       sizeBatch,
                       numElements,
                       inputKeys,
                       ldIK,
                       inputVals,
                       ldIV,
                       outputKeys,
                       ldOK,
                       outputVals,
                       ldOV,
                       workspace,
                       sort,
                       hints,
                       stream.get());
      return;
    }
    input_keys_storage.resize(sizeBatch * numElements, stream);
    output_keys_storage.resize(sizeBatch * topK, stream);
    input_values_storage.resize(sizeBatch * numElements, stream);
    output_values_storage.resize(sizeBatch * topK, stream);

    batched_memcpy(input_keys_storage.data(),
                   numElements,
                   inputKeys,
                   ldIK,
                   numElements,
                   sizeBatch,
                   stream.get());
    batched_memcpy(input_values_storage.data(),
                   numElements,
                   inputVals,
                   ldIV,
                   numElements,
                   sizeBatch,
                   stream.get());

    cuvs::selection::select_k(
      handle,
      raft::make_device_matrix_view<const float, int64_t, raft::row_major>(
        input_keys_storage.data(), sizeBatch, numElements),
      std::make_optional(raft::make_device_matrix_view<const INDEX_T, int64_t, raft::row_major>(
        input_values_storage.data(), sizeBatch, numElements)),
      raft::make_device_matrix_view<float, int64_t, raft::row_major>(
        output_keys_storage.data(), sizeBatch, topK),
      raft::make_device_matrix_view<INDEX_T, int64_t, raft::row_major>(
        output_values_storage.data(), sizeBatch, topK),
      true,
      sort);

    batched_memcpy(
      outputKeys, ldOK, output_keys_storage.data(), topK, topK, sizeBatch, stream.get());
    batched_memcpy(
      outputVals, ldOV, output_values_storage.data(), topK, topK, sizeBatch, stream.get());
  }

  void run(
    raft::resources const& res,
    const multi_kernel_plan_state& st,
    const dataset_descriptor_host<DataT, IndexT, DistanceT>& dataset_desc,
    lightweight_uvector<INDEX_T>& hashmap,
    raft::device_matrix_view<const INDEX_T, int64_t, raft::row_major> graph,
    std::optional<raft::device_vector_view<const SourceIndexT, int64_t>> source_indices,
    output_indices_ptr_t topk_indices_ptr,
    DISTANCE_T* const topk_distances_ptr,
    const DATA_T* const queries_ptr,
    const uint32_t num_queries,
    const INDEX_T* dev_seed_ptr,
    uint32_t* const num_executed_iterations,
    uint32_t topk,
    bool is_unfiltered,
    cagra_sample_filter<SourceIndexT> filter_payload,
    std::shared_ptr<rtcx::algorithm_launcher> const& compute_distance_to_child_nodes_launcher,
    std::shared_ptr<rtcx::algorithm_launcher> const& apply_filter_launcher)
  {
    cudaStream_t stream      = raft::resource::get_cuda_stream(res).get();
    const uint32_t hash_size = hashmap::get_size(st.hash_bitlen);
    set_value_batch(
      hashmap.data(), hash_size, utils::get_max_value<INDEX_T>(), hash_size, num_queries, stream);

    auto source_indices_ptr = source_indices.has_value() ? source_indices->data_handle() : nullptr;

    uint32_t* const top_hint_ptr = is_unfiltered ? topk_hint.data() : nullptr;
    if (top_hint_ptr != nullptr && topk_hint.size() > 0) {
      set_value(top_hint_ptr, 0xffffffffu, num_queries, stream);
    }

    random_pickup_jit(dataset_desc,
                      queries_ptr,
                      num_queries,
                      st.result_buffer_size,
                      st.num_random_samplings,
                      st.rand_xor_mask,
                      dev_seed_ptr,
                      st.num_seeds,
                      result_indices.data(),
                      result_distances.data(),
                      result_buffer_allocation_size,
                      hashmap.data(),
                      st.hash_bitlen,
                      stream,
                      static_cast<IndexT>(graph.extent(0)));

    // Without a caller requesting exact iteration counts, checking `terminate_flag` every
    // iteration forces a host-device stream sync per step and stalls concurrent GPU streams
    // (including dynamic batching). An unfiltered query with `itopk_size` valid candidates cannot
    // mark all of them visited in fewer than `itopk_size / search_width` steps; polling every
    // `kTerminationCheckInterval` steps past that bound preserves early stopping for large
    // explicit `max_iterations` while keeping default searches stream-ordered and asynchronous.
    constexpr uint32_t kTerminationCheckInterval = 16;
    const bool batch_termination_checks = is_unfiltered && (num_executed_iterations == nullptr);
    const size_t min_termination_iter =
      std::max<size_t>(st.min_iterations, st.itopk_size / st.search_width);

    unsigned iter = 0;
    while (1) {
      _find_topk(res,
                 st.itopk_size,
                 num_queries,
                 st.result_buffer_size,
                 result_distances.data() + (iter & 0x1) * st.itopk_size,
                 result_buffer_allocation_size,
                 result_indices.data() + (iter & 0x1) * st.itopk_size,
                 result_buffer_allocation_size,
                 result_distances.data() + (1 - (iter & 0x1)) * st.result_buffer_size,
                 result_buffer_allocation_size,
                 result_indices.data() + (1 - (iter & 0x1)) * st.result_buffer_size,
                 result_buffer_allocation_size,
                 topk_workspace.data(),
                 true,
                 top_hint_ptr);

      if ((iter + 1 == st.max_iterations)) {
        iter++;
        break;
      }

      const bool check_termination =
        batch_termination_checks
          ? (iter + 1 >= min_termination_iter + kTerminationCheckInterval &&
             ((iter + 1 - min_termination_iter) % kTerminationCheckInterval == 0))
          : (iter + 1 >= st.min_iterations);

      if (check_termination) { set_value<uint32_t>(terminate_flag.data(), 1, stream); }

      uint32_t _small_hash_bitlen = 0;
      if ((iter + 1) % st.small_hash_reset_interval == 0) {
        _small_hash_bitlen = st.small_hash_bitlen;
      }

      const std::size_t neighbor_size = st.search_width * st.graph_degree;
      pickup_next_parents(
        result_indices.data() + (1 - (iter & 0x1)) * st.result_buffer_size,
        result_buffer_allocation_size,
        st.itopk_size,
        num_queries,
        hashmap.data(),
        st.hash_bitlen,
        _small_hash_bitlen,
        parent_node_list.data(),
        st.search_width,
        st.search_width,
        check_termination ? terminate_flag.data() : nullptr,
        batch_termination_checks ? (result_indices.data() + st.itopk_size) : nullptr,
        batch_termination_checks ? (result_distances.data() + st.itopk_size) : nullptr,
        neighbor_size,
        stream);

      // termination (2)
      if (check_termination) {
        if (get_value(terminate_flag.data(), stream)) {
          iter++;
          break;
        }
      }

      compute_distance_to_child_nodes_jit_payload(
        parent_node_list.data(),
        result_indices.data() + (1 - (iter & 0x1)) * st.result_buffer_size,
        result_distances.data() + (1 - (iter & 0x1)) * st.result_buffer_size,
        result_buffer_allocation_size,
        st.search_width,
        dataset_desc,
        graph.data_handle(),
        graph.extent(1),
        source_indices_ptr,
        queries_ptr,
        num_queries,
        hashmap.data(),
        st.hash_bitlen,
        result_indices.data() + st.itopk_size,
        result_distances.data() + st.itopk_size,
        result_buffer_allocation_size,
        filter_payload,
        stream,
        compute_distance_to_child_nodes_launcher);

      iter++;
    }
    auto result_indices_ptr   = result_indices.data() + (iter & 0x1) * st.result_buffer_size;
    auto result_distances_ptr = result_distances.data() + (iter & 0x1) * st.result_buffer_size;

    if (!is_unfiltered) {
      remove_parent_bit(num_queries,
                        st.result_buffer_size,
                        result_indices.data() + (iter & 0x1) * st.itopk_size,
                        result_buffer_allocation_size,
                        stream);

      apply_filter_jit_payload<INDEX_T, DISTANCE_T, SourceIndexT>(
        source_indices_ptr,
        result_indices.data() + (iter & 0x1) * st.itopk_size,
        result_distances.data() + (iter & 0x1) * st.itopk_size,
        result_buffer_allocation_size,
        st.result_buffer_size,
        num_queries,
        0,
        filter_payload,
        stream,
        apply_filter_launcher);

      result_indices_ptr   = result_indices.data() + (1 - (iter & 0x1)) * st.result_buffer_size;
      result_distances_ptr = result_distances.data() + (1 - (iter & 0x1)) * st.result_buffer_size;
      _find_topk(res,
                 st.itopk_size,
                 num_queries,
                 st.result_buffer_size,
                 result_distances.data() + (iter & 0x1) * st.itopk_size,
                 result_buffer_allocation_size,
                 result_indices.data() + (iter & 0x1) * st.itopk_size,
                 result_buffer_allocation_size,
                 result_distances_ptr,
                 result_buffer_allocation_size,
                 result_indices_ptr,
                 result_buffer_allocation_size,
                 topk_workspace.data(),
                 true,
                 top_hint_ptr);
    } else {
      remove_parent_bit(
        num_queries, st.itopk_size, result_indices_ptr, result_buffer_allocation_size, stream);
    }

    if (source_indices_ptr != nullptr) {
      if (topk_indices_ptr.is_i64()) {
        gather_source_indices(res,
                              topk_indices_ptr.i64,
                              source_indices_ptr,
                              result_indices_ptr,
                              result_buffer_allocation_size,
                              num_queries,
                              topk);
      } else {
        gather_source_indices(res,
                              topk_indices_ptr.u32,
                              source_indices_ptr,
                              result_indices_ptr,
                              result_buffer_allocation_size,
                              num_queries,
                              topk);
      }
    } else {
      if (topk_indices_ptr.is_i64()) {
        batched_memcpy(topk_indices_ptr.i64,
                       topk,
                       result_indices_ptr,
                       result_buffer_allocation_size,
                       topk,
                       num_queries,
                       stream);
      } else {
        batched_memcpy(topk_indices_ptr.u32,
                       topk,
                       result_indices_ptr,
                       result_buffer_allocation_size,
                       topk,
                       num_queries,
                       stream);
      }
    }
    if (topk_distances_ptr) {
      batched_memcpy(topk_distances_ptr,
                     topk,
                     result_distances_ptr,
                     result_buffer_allocation_size,
                     topk,
                     num_queries,
                     stream);
    }

    if (num_executed_iterations) {
      for (std::uint32_t i = 0; i < num_queries; i++) {
        num_executed_iterations[i] = iter;
      }
    }
  }
};

template <typename DataT, typename IndexT, typename DistanceT, typename SourceIndexT = IndexT>
struct search : search_plan_impl<DataT, IndexT, DistanceT, SourceIndexT> {
  using base_type  = search_plan_impl<DataT, IndexT, DistanceT, SourceIndexT>;
  using DATA_T     = typename base_type::DATA_T;
  using INDEX_T    = typename base_type::INDEX_T;
  using DISTANCE_T = typename base_type::DISTANCE_T;

  using base_type::dataset_desc;
  using base_type::hashmap;
  using base_type::num_seeds;

  search_core<DataT, IndexT, DistanceT, SourceIndexT> core;

  [[nodiscard]] multi_kernel_plan_state make_state() const
  {
    return multi_kernel_plan_state{this->itopk_size,
                                   this->search_width,
                                   this->max_queries,
                                   this->min_iterations,
                                   this->max_iterations,
                                   this->num_random_samplings,
                                   this->rand_xor_mask,
                                   this->graph_degree,
                                   this->hash_bitlen,
                                   this->small_hash_bitlen,
                                   this->small_hash_reset_interval,
                                   this->hashmap_size,
                                   this->result_buffer_size,
                                   this->num_seeds};
  }

  search(raft::resources const& res,
         search_params params,
         const dataset_descriptor_host<DataT, IndexT, DistanceT>& dataset_desc,
         int64_t dim,
         int64_t dataset_size,
         int64_t graph_degree,
         uint32_t topk,
         bool has_filter_arg = false)
    : base_type(res, params, dataset_desc, dim, dataset_size, graph_degree, topk, has_filter_arg),
      core(res)
  {
    this->result_buffer_size = core.set_params(res, make_state(), hashmap);
  }

  ~search() {}

  void check(const uint32_t topk) override
  {
    RAFT_EXPECTS(topk <= this->itopk_size,
                 "topk = %u must be smaller than itopk_size = %lu",
                 topk,
                 this->itopk_size);
  }

  void operator()(
    raft::resources const& res,
    raft::device_matrix_view<const INDEX_T, int64_t, raft::row_major> graph,
    std::optional<raft::device_vector_view<const SourceIndexT, int64_t>> source_indices,
    output_indices_ptr_t topk_indices_ptr,
    DISTANCE_T* const topk_distances_ptr,
    const DATA_T* const queries_ptr,
    const uint32_t num_queries,
    const INDEX_T* dev_seed_ptr,
    uint32_t* const num_executed_iterations,
    uint32_t topk,
    cagra_filter_ref sample_filter) override
  {
    cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
    bool is_unfiltered  = (sample_filter.kind == cagra_filter_kind::NONE);
    cagra_sample_filter<SourceIndexT> filter_payload{};
    std::shared_ptr<rtcx::algorithm_launcher> compute_distance_to_child_nodes_launcher;
    std::shared_ptr<rtcx::algorithm_launcher> apply_filter_launcher;

    sample_filter.visit([&](auto sf) {
      using FilterT  = decltype(sf);
      filter_payload = extract_cagra_sample_filter<SourceIndexT>(sf, stream);
      compute_distance_to_child_nodes_launcher =
        make_cagra_multi_kernel_jit_launcher<DATA_T,
                                             INDEX_T,
                                             DISTANCE_T,
                                             SourceIndexT,
                                             sample_filter_jit_tag_t<FilterT>>(
          this->dataset_desc,
          "compute_distance_to_child_nodes",
          make_cagra_sample_filter_udf_fragment<SourceIndexT>(sf));
      if constexpr (!std::is_same_v<FilterT, cuvs::neighbors::filtering::none_sample_filter>) {
        apply_filter_launcher =
          make_cagra_apply_filter_jit_launcher<DATA_T,
                                               INDEX_T,
                                               DISTANCE_T,
                                               SourceIndexT,
                                               sample_filter_jit_tag_t<FilterT>>(
            this->dataset_desc, make_cagra_sample_filter_udf_fragment<SourceIndexT>(sf));
      }
    });

    core.run(res,
             make_state(),
             dataset_desc,
             hashmap,
             graph,
             source_indices,
             topk_indices_ptr,
             topk_distances_ptr,
             queries_ptr,
             num_queries,
             dev_seed_ptr,
             num_executed_iterations,
             topk,
             is_unfiltered,
             filter_payload,
             compute_distance_to_child_nodes_launcher,
             apply_filter_launcher);
  }
};

}  // namespace multi_kernel_search
}  // namespace cuvs::neighbors::cagra::detail
