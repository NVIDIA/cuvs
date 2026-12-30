/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "ann_utils.cuh"
#include "neighbors_device_intrinsics.cuh"
#include "nn_descent_gnnd.hpp"

#include "../../core/nvtx.hpp"
#include "../../core/omp_wrapper.hpp"
#include <cuvs/core/dataset/bbq.hpp>
#include <cuvs/core/export.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/nn_descent.hpp>

#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/mdspan.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/pinned_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <optional>
#include <queue>
#include <random>
#include <type_traits>
#include <utility>

namespace cuvs::neighbors::nn_descent::detail {

using cuvs::preprocessing::quantize::bbq::bbq_code_layout;
using bbq_encoding_view_t =
  typename cuvs::neighbors::device_bbq_dataset_view<float, int64_t>::data_view_type;

CUVS_EXPORT void launch_nn_descent_fill_int(cudaStream_t stream, int* dst, size_t n, int val);
CUVS_EXPORT void launch_nn_descent_fill_float(cudaStream_t stream, float* dst, size_t n, float val);
CUVS_EXPORT void launch_nn_descent_postprocess_dist(cudaStream_t stream,
                                                    DistData_t* dists,
                                                    size_t n,
                                                    bool do_sqrt);
CUVS_EXPORT void launch_add_rev_edges_int(cudaStream_t stream,
                                          size_t nrow,
                                          const int* graph,
                                          int* rev_graph,
                                          int num_samples,
                                          int2* list_sizes);
CUVS_EXPORT void launch_convert_copy_f32_to_f16(cudaStream_t stream,
                                                const float* src,
                                                half* dst,
                                                size_t n);
CUVS_EXPORT void check_nn_descent_wmma_arch();
CUVS_EXPORT void validate_bbq_local_join_layouts(bbq_code_layout d_layout,
                                                 bbq_code_layout q_layout,
                                                 bbq_encoding_view_t d_view,
                                                 bbq_encoding_view_t q_view,
                                                 int64_t dim);

template <typename Data_t>
CUVS_EXPORT void launch_compute_l2_norms(
  cudaStream_t stream, size_t nrow, const Data_t* data, int dim, DistData_t* l2_norms);

template <typename DataT>
CUVS_EXPORT void check_bbq_asymmetric_pair(
  raft::resources const& res,
  cuvs::neighbors::device_bbq_dataset_view<DataT, int64_t> document,
  cuvs::neighbors::device_bbq_dataset_view<DataT, int64_t> query);

template <typename T>
inline void fill_device_buffer_dispatch(cudaStream_t stream, T* dst, size_t n, T val)
{
  if constexpr (std::is_same_v<T, int>) {
    launch_nn_descent_fill_int(stream, dst, n, val);
  } else if constexpr (std::is_same_v<T, float>) {
    launch_nn_descent_fill_float(stream, dst, n, val);
  } else {
    static_assert(std::is_same_v<T, int> || std::is_same_v<T, float>,
                  "Unsupported fill_device_buffer type in host C++ TU");
  }
}

CUVS_EXPORT void launch_local_join_int8_identity(cudaStream_t stream,
                                                 size_t nrow,
                                                 bool use_simt,
                                                 const int* graph_new,
                                                 const int* rev_graph_new,
                                                 const int2* sizes_new,
                                                 const int* graph_old,
                                                 const int* rev_graph_old,
                                                 const int2* sizes_old,
                                                 const int8_t* data,
                                                 size_t ndim,
                                                 InternalID_t<int>* graph_buffer,
                                                 DistData_t* dists_buffer,
                                                 int* locks,
                                                 DistData_t* l2_norms,
                                                 cuvs::distance::DistanceType metric);

CUVS_EXPORT void launch_local_join_uint8_identity(cudaStream_t stream,
                                                  size_t nrow,
                                                  bool use_simt,
                                                  const int* graph_new,
                                                  const int* rev_graph_new,
                                                  const int2* sizes_new,
                                                  const int* graph_old,
                                                  const int* rev_graph_old,
                                                  const int2* sizes_old,
                                                  const uint8_t* data,
                                                  size_t ndim,
                                                  InternalID_t<int>* graph_buffer,
                                                  DistData_t* dists_buffer,
                                                  int* locks,
                                                  DistData_t* l2_norms,
                                                  cuvs::distance::DistanceType metric);

namespace {
template <typename Index_t>
int insert_to_ordered_list(InternalID_t<Index_t>* list,
                           DistData_t* dist_list,
                           const int width,
                           const InternalID_t<Index_t> neighb_id,
                           const DistData_t dist)
{
  if (dist > dist_list[width - 1]) { return width; }

  int idx_insert      = width;
  bool position_found = false;
  for (int i = 0; i < width; i++) {
    if (list[i].id() == neighb_id.id()) { return width; }
    if (!position_found && dist_list[i] > dist) {
      idx_insert     = i;
      position_found = true;
    }
  }
  if (idx_insert == width) return idx_insert;

  memmove(list + idx_insert + 1, list + idx_insert, sizeof(*list) * (width - idx_insert - 1));
  memmove(dist_list + idx_insert + 1,
          dist_list + idx_insert,
          sizeof(*dist_list) * (width - idx_insert - 1));

  list[idx_insert]      = neighb_id;
  dist_list[idx_insert] = dist;
  return idx_insert;
};

inline int omp_threads_for_rows(size_t nrow)
{
#if defined(_OPENMP)
  const int max_threads = std::max(1, omp_get_max_threads());
#else
  const int max_threads = 1;
#endif
  if (nrow < 1024 || max_threads <= 1) { return 1; }
  // Bucket to coarse powers of 2 (~256-512 rows/thread) so libgomp reuses its cached worker team
  // across similar-sized calls while avoiding 36+ thread barrier thrashing on small graphs.
  int target = 4;
  if (nrow >= 16384) {
    target = max_threads;
  } else if (nrow >= 8192) {
    target = 16;
  } else if (nrow >= 2048) {
    target = 8;
  }
  return std::min(max_threads, target);
}

// Copies `h_graph` (stride `in_degree`) into `out` (stride `out_degree`), dropping self-edges and
// repeated ids, then pads each short list with distinct random ids.
//
// The device-side lists can hold the same id twice: insert_to_global_graph only rejects an
// incoming element when it compares equal to its immediate sorted neighbours, which misses a
// second copy that arrived with a different distance.
template <typename Index_t>
void shrink_graph_removing_duplicates(Index_t* out,
                                      const InternalID_t<Index_t>* h_graph,
                                      const size_t nrow,
                                      const size_t in_degree,
                                      const size_t out_degree)
{
  // Copy the output graph while removing duplicates. Each thread keeps a bit-packed "seen"
  // array, one bit per dataset row, to test and mark ids in O(1) as it scans a row's
  // candidates. Only the ids actually placed for a row are ever set, and they're cleared again
  // immediately after that row is done, so beyond the one-time zero-initialization when each
  // thread starts, no reset across the full array is ever needed.
  const size_t num_dedup_words = (nrow + 63) / 64;
  const int nt                 = omp_threads_for_rows(nrow);
#pragma omp parallel if (nt > 1) num_threads(nt)
  {
    std::vector<uint64_t> seen_bits(num_dedup_words, 0);

    auto test_and_set = [&](size_t idx) -> bool {
      uint64_t mask = uint64_t{1} << (idx & 63);
      if (seen_bits[idx >> 6] & mask) { return false; }
      seen_bits[idx >> 6] |= mask;
      return true;
    };

#pragma omp for
    for (size_t i = 0; i < nrow; i++) {
      auto* output_neighbor_list_ptr = out + i * out_degree;

      size_t out_j = 0;
      // Copy neighbor list while removing duplicates.
      for (size_t in_j = 0; in_j < out_degree; in_j++) {
        size_t idx = h_graph[i * in_degree + in_j].id();
        // Unfilled slots carry a sentinel id; leave them to the random fill below.
        if (idx >= nrow || idx == i || !test_and_set(idx)) { continue; }
        output_neighbor_list_ptr[out_j] = static_cast<Index_t>(idx);
        out_j++;
      }

      // Fill with random nodes if the length of the filled neighbor list is less than the degree.
      for (size_t j = out_j; j < out_degree; j++) {
        uint64_t rnd = static_cast<uint64_t>(i * out_degree + j + 1);
        uint64_t idx = 0;
        bool placed  = false;
        for (size_t attempts = 0; !placed && attempts < out_degree; attempts++) {
          rnd    = cuvs::neighbors::detail::device::xorshift64(rnd);
          idx    = rnd % nrow;
          placed = (idx != i) && test_and_set(idx);
        }
        output_neighbor_list_ptr[j] = static_cast<Index_t>(idx);
      }

      // Unset every bit this row touched so the array is back to all-zero for the next row this
      // thread processes. Since seen_bits is all-zero on entry to this row and thread-local, the
      // only bits set anywhere are ones this row's own entries set, so the whole word covering
      // idx can be zeroed outright rather than masking off just its one bit.
      for (size_t k = 0; k < out_degree; k++) {
        size_t idx          = static_cast<size_t>(output_neighbor_list_ptr[k]);
        seen_bits[idx >> 6] = 0;
      }
    }
  }
}

}  // namespace

template <typename Index_t>
GnndGraph<Index_t>::GnndGraph(raft::resources const& res,
                              const size_t nrow,
                              const size_t node_degree,
                              const size_t internal_node_degree,
                              const size_t num_samples)
  : res(res),
    nrow(nrow),
    node_degree(node_degree),
    num_samples(num_samples),
    bloom_filter(nrow, internal_node_degree / segment_size, 3),
    h_dists{raft::make_host_matrix<DistData_t, size_t, raft::row_major>(nrow, node_degree)},
    h_graph_new{raft::make_pinned_matrix<Index_t, size_t, raft::row_major>(res, nrow, num_samples)},
    h_list_sizes_new{raft::make_pinned_vector<int2, size_t>(res, nrow)},
    h_graph_old{raft::make_pinned_matrix<Index_t, size_t, raft::row_major>(res, nrow, num_samples)},
    h_list_sizes_old{raft::make_pinned_vector<int2, size_t>(res, nrow)}
{
  // node_degree must be a multiple of segment_size;
  RAFT_EXPECTS(node_degree % segment_size == 0,
               "node_degree (%u) %% segment_size (%u) == 0",
               static_cast<uint32_t>(node_degree),
               static_cast<uint32_t>(segment_size));
  RAFT_EXPECTS(internal_node_degree % segment_size == 0,
               "internal_node_degree (%u) %% segment_size (%u) == 0",
               static_cast<uint32_t>(internal_node_degree),
               static_cast<uint32_t>(segment_size));

  num_segments = node_degree / segment_size;
  // To save the CPU memory, graph should be allocated by external function
  h_graph = nullptr;
}

// This is the only operation on the CPU that cannot be overlapped.
// So it should be as fast as possible.
template <typename Index_t>
void GnndGraph<Index_t>::sample_graph_new(InternalID_t<Index_t>* new_neighbors, const size_t width)
{
  const int nt             = omp_threads_for_rows(nrow);
  const auto max_idx       = std::numeric_limits<Index_t>::max();
  auto* graph_new_ptr      = h_graph_new.data_handle();
  auto* list_sizes_new_ptr = h_list_sizes_new.data_handle();
#pragma omp parallel for if (nt > 1) num_threads(nt)
  for (size_t i = 0; i < nrow; i++) {
    auto* list_new = graph_new_ptr + i * num_samples;
    int count_new  = 0;

    for (size_t j = 0; j < width; j++) {
      auto new_neighb_id = new_neighbors[i * width + j].id();
      if ((size_t)new_neighb_id >= nrow) break;
      if (bloom_filter.check(i, new_neighb_id)) { continue; }
      bloom_filter.add(i, new_neighb_id);
      new_neighbors[i * width + j].mark_old();
      list_new[count_new++] = new_neighb_id;
      if (count_new == num_samples) break;
    }
    for (int k = count_new; k < num_samples; k++) {
      list_new[k] = max_idx;
    }
    list_sizes_new_ptr[i].x = count_new;
    list_sizes_new_ptr[i].y = 0;
  }
}

// Initialize the graph with random neighbors and apply the segmentation rule. Split the neighbor
// list into num_segments segments. A neighbor with index v is placed into segment (v %
// num_segments). The details are in Sec 4.3 in H Wang et.al. "Fast k-NN Graph Construction by GPU
// based NN-Descent".
template <typename Index_t>
void GnndGraph<Index_t>::init_random_graph()
{
  const auto extended_nrows =
    raft::round_up_safe(static_cast<uint32_t>(nrow), static_cast<uint32_t>(num_segments));
  std::vector<uint64_t> actual_seg_sizes(num_segments);
  std::vector<uint64_t> strides(num_segments);
  for (uint32_t seg_id = 0; seg_id < static_cast<uint32_t>(num_segments); seg_id++) {
    actual_seg_sizes[seg_id] =
      std::min(static_cast<uint64_t>(segment_size), node_degree - seg_id * segment_size);
    uint64_t stride = nrow / segment_size;
    while (std::gcd(extended_nrows, stride) != 1 ||
           std::gcd(actual_seg_sizes[seg_id], stride) != 1) {
      stride++;
    }
    strides[seg_id] = stride;
  }

  const int nt = omp_threads_for_rows(nrow);
#pragma omp parallel for if (nt > 1) num_threads(nt)
  for (uint64_t i = 0; i < nrow; i++) {
    for (uint32_t seg_id = 0; seg_id < static_cast<uint32_t>(num_segments); seg_id++) {
      const auto actual_segment_size = actual_seg_sizes[seg_id];
      const auto stride              = strides[seg_id];
      // Generate a starting index. The node ((i + 1) % nrow) will be included in the neighbor list
      // of node i. This rule guarantees the connectivity of the graph.
      uint64_t id;
      if ((i + 1) % num_segments == seg_id) {
        id = i + 1;
        if (id >= nrow) { id = seg_id; }
      } else {
        id = (i + 1) * num_segments + seg_id;
      }

      for (uint32_t j = 0; j < actual_segment_size; j++) {
        for (uint32_t steps = 0; (id >= nrow || id == i) && steps < extended_nrows; steps++) {
          id = (id + stride * num_segments) % extended_nrows;
        }

        const auto store_index = i * node_degree + seg_id * segment_size + j;
        h_graph[store_index].id_with_flag() =
          (id >= nrow || id == i) ? std::numeric_limits<Index_t>::max() : id;
        h_dists.data_handle()[store_index] = std::numeric_limits<DistData_t>::max();

        id = (id + num_segments * stride) % nrow;
      }
    }
  }
}

template <typename Index_t>
void GnndGraph<Index_t>::sample_graph(bool sample_new)
{
  const int nt             = omp_threads_for_rows(nrow);
  const auto max_idx       = std::numeric_limits<Index_t>::max();
  auto* graph_old_ptr      = h_graph_old.data_handle();
  auto* graph_new_ptr      = h_graph_new.data_handle();
  auto* list_sizes_old_ptr = h_list_sizes_old.data_handle();
  auto* list_sizes_new_ptr = h_list_sizes_new.data_handle();

#pragma omp parallel for if (nt > 1) num_threads(nt)
  for (size_t i = 0; i < nrow; i++) {
    int count_old = 0;
    int count_new = 0;

    auto* list     = h_graph + i * node_degree;
    auto* list_old = graph_old_ptr + i * num_samples;
    auto* list_new = graph_new_ptr + i * num_samples;
    for (int j = 0; j < segment_size; j++) {
      for (int k = 0; k < num_segments; k++) {
        auto neighbor = list[k * segment_size + j];
        if ((size_t)neighbor.id() >= nrow) continue;
        if (!neighbor.is_new()) {
          if (count_old < num_samples) { list_old[count_old++] = neighbor.id(); }
        } else if (sample_new) {
          if (count_new < num_samples) {
            list[k * segment_size + j].mark_old();
            list_new[count_new++] = neighbor.id();
          }
        }
        if (count_old == num_samples && (!sample_new || count_new == num_samples)) { break; }
      }
      if (count_old == num_samples && (!sample_new || count_new == num_samples)) { break; }
    }
    for (int k = count_old; k < num_samples; k++) {
      list_old[k] = max_idx;
    }
    list_sizes_old_ptr[i].x = count_old;
    list_sizes_old_ptr[i].y = 0;
    if (sample_new) {
      for (int k = count_new; k < num_samples; k++) {
        list_new[k] = max_idx;
      }
    }
    list_sizes_new_ptr[i].x = count_new;
    list_sizes_new_ptr[i].y = 0;
  }
}

template <typename Index_t>
void GnndGraph<Index_t>::update_graph(const InternalID_t<Index_t>* new_neighbors,
                                      const DistData_t* new_dists,
                                      const size_t width,
                                      size_t& update_counter)
{
  size_t n_updates = 0;
  const int nt     = omp_threads_for_rows(nrow);
#pragma omp parallel for if (nt > 1) num_threads(nt) reduction(+ : n_updates)
  for (size_t i = 0; i < nrow; i++) {
    for (size_t j = 0; j < width; j++) {
      auto new_neighb_id = new_neighbors[i * width + j];
      auto new_dist      = new_dists[i * width + j];
      if (new_dist == std::numeric_limits<DistData_t>::max()) break;
      if ((size_t)new_neighb_id.id() == i) continue;
      int seg_idx    = new_neighb_id.id() % num_segments;
      auto list      = h_graph + i * node_degree + seg_idx * segment_size;
      auto dist_list = h_dists.data_handle() + i * node_degree + seg_idx * segment_size;
      int insert_pos =
        insert_to_ordered_list(list, dist_list, segment_size, new_neighb_id, new_dist);
      if (insert_pos != segment_size) { n_updates++; }
    }
  }
  update_counter = n_updates;
}

template <typename Index_t>
void GnndGraph<Index_t>::update_and_sample_old(const InternalID_t<Index_t>* new_neighbors,
                                               const DistData_t* new_dists,
                                               const size_t width,
                                               size_t& update_counter)
{
  size_t n_updates         = 0;
  const int nt             = omp_threads_for_rows(nrow);
  const auto max_idx       = std::numeric_limits<Index_t>::max();
  auto* graph_old_ptr      = h_graph_old.data_handle();
  auto* list_sizes_old_ptr = h_list_sizes_old.data_handle();
  auto* list_sizes_new_ptr = h_list_sizes_new.data_handle();
#pragma omp parallel for if (nt > 1) num_threads(nt) reduction(+ : n_updates)
  for (size_t i = 0; i < nrow; i++) {
    auto* row_graph = h_graph + i * node_degree;
    auto* row_dists = h_dists.data_handle() + i * node_degree;
    for (size_t j = 0; j < width; j++) {
      auto new_neighb_id = new_neighbors[i * width + j];
      auto new_dist      = new_dists[i * width + j];
      if (new_dist == std::numeric_limits<DistData_t>::max()) break;
      if ((size_t)new_neighb_id.id() == i) continue;
      int seg_idx    = new_neighb_id.id() % num_segments;
      auto list      = row_graph + seg_idx * segment_size;
      auto dist_list = row_dists + seg_idx * segment_size;
      int insert_pos =
        insert_to_ordered_list(list, dist_list, segment_size, new_neighb_id, new_dist);
      if (insert_pos != segment_size) { n_updates++; }
    }

    int count_old  = 0;
    auto* list_old = graph_old_ptr + i * num_samples;
    for (int j = 0; j < segment_size; j++) {
      for (int k = 0; k < num_segments; k++) {
        auto neighbor = row_graph[k * segment_size + j];
        if ((size_t)neighbor.id() >= nrow) continue;
        if (!neighbor.is_new()) {
          list_old[count_old++] = neighbor.id();
          if (count_old == num_samples) { break; }
        }
      }
      if (count_old == num_samples) { break; }
    }
    for (int k = count_old; k < num_samples; k++) {
      list_old[k] = max_idx;
    }
    list_sizes_old_ptr[i].x = count_old;
    list_sizes_old_ptr[i].y = 0;
    list_sizes_new_ptr[i].x = 0;
    list_sizes_new_ptr[i].y = 0;
  }
  update_counter = n_updates;
}

template <typename Index_t>
void GnndGraph<Index_t>::sort_lists()
{
  const int nt = omp_threads_for_rows(nrow);
#pragma omp parallel if (nt > 1) num_threads(nt)
  {
    std::vector<std::pair<DistData_t, Index_t>> new_list(node_degree);
#pragma omp for
    for (size_t i = 0; i < nrow; i++) {
      for (size_t j = 0; j < node_degree; j++) {
        new_list[j] = {h_dists.data_handle()[i * node_degree + j],
                       h_graph[i * node_degree + j].id()};
      }
      std::sort(new_list.begin(), new_list.end());
      for (size_t j = 0; j < node_degree; j++) {
        h_graph[i * node_degree + j].id_with_flag() = new_list[j].second;
        h_dists.data_handle()[i * node_degree + j]  = new_list[j].first;
      }
    }
  }
}

template <typename Index_t>
void GnndGraph<Index_t>::clear()
{
  bloom_filter.clear(omp_threads_for_rows(nrow));
}

template <typename Index_t>
GnndGraph<Index_t>::~GnndGraph()
{
}

template <typename Data_t, typename Index_t>
GNND<Data_t, Index_t>::GNND(raft::resources const& res, const BuildConfig& build_config)
  : res(res),
    build_config_(build_config),
    graph_(res,
           build_config.max_dataset_size,
           roundUp32(build_config.node_degree),
           roundUp32(build_config.internal_node_degree ? build_config.internal_node_degree
                                                       : build_config.node_degree),
           NUM_SAMPLES),
    nrow_(build_config.max_dataset_size),
    ndim_(build_config.dataset_dim),
    l2_norms_{raft::make_device_vector<DistData_t, size_t>(res, 0)},
    graph_buffer_{
      raft::make_device_matrix<ID_t, size_t, raft::row_major>(res, nrow_, DEGREE_ON_DEVICE)},
    dists_buffer_{
      raft::make_device_matrix<DistData_t, size_t, raft::row_major>(res, nrow_, DEGREE_ON_DEVICE)},
    graph_host_buffer_{
      raft::make_pinned_matrix<ID_t, size_t, raft::row_major>(res, nrow_, DEGREE_ON_DEVICE)},
    dists_host_buffer_{
      raft::make_pinned_matrix<DistData_t, size_t, raft::row_major>(res, nrow_, DEGREE_ON_DEVICE)},
    d_locks_{raft::make_device_vector<int, size_t>(res, nrow_)},
    h_rev_graph_new_{
      raft::make_pinned_matrix<Index_t, size_t, raft::row_major>(res, nrow_, NUM_SAMPLES)},
    h_graph_old_(
      raft::make_pinned_matrix<Index_t, size_t, raft::row_major>(res, nrow_, NUM_SAMPLES)),
    h_rev_graph_old_{
      raft::make_pinned_matrix<Index_t, size_t, raft::row_major>(res, nrow_, NUM_SAMPLES)},
    h_list_sizes_new_{raft::make_pinned_vector<int2, size_t>(res, nrow_)},
    h_list_sizes_old_{raft::make_pinned_vector<int2, size_t>(res, nrow_)},
    d_list_sizes_new_{raft::make_device_vector<int2, size_t>(res, nrow_)},
    d_list_sizes_old_{raft::make_device_vector<int2, size_t>(res, nrow_)}
{
  static_assert(NUM_SAMPLES <= 32);

  auto fill_stream = raft::resource::get_cuda_stream(res).get();
  fill_device_buffer_dispatch(fill_stream,
                              dists_buffer_.data_handle(),
                              dists_buffer_.size(),
                              std::numeric_limits<float>::max());
  fill_device_buffer_dispatch(fill_stream,
                              reinterpret_cast<Index_t*>(graph_buffer_.data_handle()),
                              nrow_ * DEGREE_ON_DEVICE,
                              std::numeric_limits<Index_t>::max());
  RAFT_CUDA_TRY(
    cudaMemsetAsync(d_locks_.data_handle(), 0, d_locks_.size() * sizeof(int), fill_stream));

  if (build_config.metric == cuvs::distance::DistanceType::L2Expanded ||
      build_config.metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
      build_config.metric == cuvs::distance::DistanceType::CosineExpanded) {
    // for device memory efficiency, we do not allocate a separate array for the data
    // to normalize the data when using CosineExpanded metric. Instead, we use the l2_norms_ vector
    // and compute inside the calculate_metric kernel.
    l2_norms_ = raft::make_device_vector<DistData_t, size_t>(res, nrow_);
  }
};

template <typename Data_t, typename Index_t>
void GNND<Data_t, Index_t>::reset(raft::resources const& res)
{
  auto fill_stream = raft::resource::get_cuda_stream(res).get();
  fill_device_buffer_dispatch(fill_stream,
                              dists_buffer_.data_handle(),
                              dists_buffer_.size(),
                              std::numeric_limits<float>::max());
  fill_device_buffer_dispatch(fill_stream,
                              reinterpret_cast<Index_t*>(graph_buffer_.data_handle()),
                              nrow_ * DEGREE_ON_DEVICE,
                              std::numeric_limits<Index_t>::max());
  RAFT_CUDA_TRY(
    cudaMemsetAsync(d_locks_.data_handle(), 0, d_locks_.size() * sizeof(int), fill_stream));
}

template <typename Data_t, typename Index_t>
void GNND<Data_t, Index_t>::add_reverse_edges(Index_t* graph_ptr,
                                              Index_t* h_rev_graph_ptr,
                                              Index_t* d_rev_graph_ptr,
                                              int2* list_sizes,
                                              cudaStream_t stream)
{
  fill_device_buffer_dispatch(
    stream, d_rev_graph_ptr, nrow_ * DEGREE_ON_DEVICE, std::numeric_limits<Index_t>::max());
  if constexpr (std::is_same_v<Index_t, int>) {
    launch_add_rev_edges_int(stream, nrow_, graph_ptr, d_rev_graph_ptr, NUM_SAMPLES, list_sizes);
  } else {
    static_assert(std::is_same_v<Index_t, int>, "Non-int add_rev_edges requires CUDA TU");
  }
  raft::copy(res,
             raft::make_host_vector_view(h_rev_graph_ptr, nrow_ * NUM_SAMPLES),
             raft::make_device_vector_view(d_rev_graph_ptr, nrow_ * NUM_SAMPLES));
}

CUVS_EXPORT void launch_local_join_half_identity(cudaStream_t stream,
                                                 size_t nrow,
                                                 bool use_simt,
                                                 const int* graph_new,
                                                 const int* rev_graph_new,
                                                 const int2* sizes_new,
                                                 const int* graph_old,
                                                 const int* rev_graph_old,
                                                 const int2* sizes_old,
                                                 const half* data,
                                                 size_t ndim,
                                                 InternalID_t<int>* graph_buffer,
                                                 DistData_t* dists_buffer,
                                                 int* locks,
                                                 DistData_t* l2_norms,
                                                 cuvs::distance::DistanceType metric);

template <typename Data_t, typename Index_t>
template <typename DistEpilogue_t>
void GNND<Data_t, Index_t>::local_join(cudaStream_t stream, DistEpilogue_t dist_epilogue)
{
  fill_device_buffer_dispatch(
    stream, dists_buffer_.data_handle(), dists_buffer_.size(), std::numeric_limits<float>::max());

  // Kernel dispatch logic, based on the effective distance-computation dtype (which depends on
  // the input dtype and dist_comp_dtype):
  //   fp32 dist (only fp32 input, dist_comp_dtype == FP32 or AUTO with dim <= 16) -> SIMT: scalar
  //     element-wise distance computation in fp32.
  //   fp16 dist (everything else: fp16/int8/uint8 input, or fp32 input with dist_comp_dtype ==
  //     FP16 or AUTO with dim > 16) -> WMMA (tensor-core accelerated dot product). Non-fp16
  //     dtypes are converted to fp16 on-the-fly while loading into shared memory; for fp32 host
  //     input this conversion happens earlier at copy-in time (see d_data_half_).
  //   L1 distance for any input -> SIMT (L1 needs element-wise ops, can't use tensor cores).
  using DCT = cuvs::neighbors::nn_descent::DIST_COMP_DTYPE;
  bool use_fp16_dist =
    std::is_same_v<input_t, float> && (build_config_.dist_comp_dtype == DCT::FP16 ||
                                       (build_config_.dist_comp_dtype == DCT::AUTO && ndim_ > 16));
  bool use_simt = (std::is_same_v<input_t, float> && !use_fp16_dist) ||
                  build_config_.metric == cuvs::distance::DistanceType::L1;

  auto launch_kernel = [&](auto* typed_ptr) {
    using typed_t = std::remove_const_t<std::remove_pointer_t<decltype(typed_ptr)>>;
    if constexpr (std::is_same_v<typed_t, half> && std::is_same_v<Index_t, int> &&
                  std::is_same_v<DistEpilogue_t, raft::identity_op>) {
      launch_local_join_half_identity(stream,
                                      nrow_,
                                      use_simt,
                                      graph_.h_graph_new.data_handle(),
                                      h_rev_graph_new_.data_handle(),
                                      d_list_sizes_new_.data_handle(),
                                      h_graph_old_.data_handle(),
                                      h_rev_graph_old_.data_handle(),
                                      d_list_sizes_old_.data_handle(),
                                      typed_ptr,
                                      ndim_,
                                      graph_buffer_.data_handle(),
                                      dists_buffer_.data_handle(),
                                      d_locks_.data_handle(),
                                      l2_norms_.data_handle(),
                                      build_config_.metric);
    } else if constexpr (std::is_same_v<typed_t, int8_t> && std::is_same_v<Index_t, int> &&
                         std::is_same_v<DistEpilogue_t, raft::identity_op>) {
      launch_local_join_int8_identity(stream,
                                      nrow_,
                                      use_simt,
                                      graph_.h_graph_new.data_handle(),
                                      h_rev_graph_new_.data_handle(),
                                      d_list_sizes_new_.data_handle(),
                                      h_graph_old_.data_handle(),
                                      h_rev_graph_old_.data_handle(),
                                      d_list_sizes_old_.data_handle(),
                                      typed_ptr,
                                      ndim_,
                                      graph_buffer_.data_handle(),
                                      dists_buffer_.data_handle(),
                                      d_locks_.data_handle(),
                                      l2_norms_.data_handle(),
                                      build_config_.metric);
    } else if constexpr (std::is_same_v<typed_t, uint8_t> && std::is_same_v<Index_t, int> &&
                         std::is_same_v<DistEpilogue_t, raft::identity_op>) {
      launch_local_join_uint8_identity(stream,
                                       nrow_,
                                       use_simt,
                                       graph_.h_graph_new.data_handle(),
                                       h_rev_graph_new_.data_handle(),
                                       d_list_sizes_new_.data_handle(),
                                       h_graph_old_.data_handle(),
                                       h_rev_graph_old_.data_handle(),
                                       d_list_sizes_old_.data_handle(),
                                       typed_ptr,
                                       ndim_,
                                       graph_buffer_.data_handle(),
                                       dists_buffer_.data_handle(),
                                       d_locks_.data_handle(),
                                       l2_norms_.data_handle(),
                                       build_config_.metric);
    } else {
      static_assert(std::is_same_v<DistEpilogue_t, raft::identity_op> &&
                      std::is_same_v<Index_t, int> &&
                      (std::is_same_v<typed_t, half> || std::is_same_v<typed_t, int8_t> ||
                       std::is_same_v<typed_t, uint8_t>),
                    "This local_join specialization requires a CUDA TU");
    }
  };

  if constexpr (std::is_same_v<input_t, float>) {
    if (d_data_half_.has_value()) {
      // Host fp32 input was downcast to a device-side fp16 buffer because distances are computed in
      // fp16 (dist_comp_dtype == FP16, or AUTO with dim > 16).
      launch_kernel(static_cast<const half*>(d_data_ptr_));
      return;
    }
  }
  // Data stored as input_t: device data used directly, or host data copied as-is.
  launch_kernel(static_cast<const input_t*>(d_data_ptr_));
}

CUVS_EXPORT void check_bbq_wmma_arch();

template <typename Index_t, typename DistEpilogue_t>
void launch_local_join_bbq(cudaStream_t stream,
                           size_t nrow,
                           const Index_t* graph_new,
                           const Index_t* rev_graph_new,
                           const int2* sizes_new,
                           const Index_t* graph_old,
                           const Index_t* rev_graph_old,
                           const int2* sizes_old,
                           bbq_encoding_view_t dataset_document,
                           bbq_encoding_view_t dataset_query,
                           bbq_code_layout d_layout,
                           bbq_code_layout q_layout,
                           uint32_t quantizer_dim,
                           raft::device_scalar_view<const float, int64_t> centroid_norm_sq,
                           InternalID_t<Index_t>* graph,
                           DistData_t* dists,
                           int* locks,
                           cuvs::distance::DistanceType metric,
                           DistEpilogue_t dist_epilogue);
#ifndef CUVS_NN_DESCENT_BBQ_INST
extern template CUVS_EXPORT void launch_local_join_bbq<int, raft::identity_op>(
  cudaStream_t stream,
  size_t nrow,
  const int* graph_new,
  const int* rev_graph_new,
  const int2* sizes_new,
  const int* graph_old,
  const int* rev_graph_old,
  const int2* sizes_old,
  bbq_encoding_view_t dataset_document,
  bbq_encoding_view_t dataset_query,
  bbq_code_layout d_layout,
  bbq_code_layout q_layout,
  uint32_t quantizer_dim,
  raft::device_scalar_view<const float, int64_t> centroid_norm_sq,
  InternalID_t<int>* graph,
  DistData_t* dists,
  int* locks,
  cuvs::distance::DistanceType metric,
  raft::identity_op dist_epilogue);
#endif

template <typename Data_t, typename Index_t>
template <typename DistEpilogue_t>
void GNND<Data_t, Index_t>::local_join(
  cudaStream_t stream,
  cuvs::neighbors::device_bbq_dataset_view<std::remove_const_t<Data_t>, int64_t> document,
  std::optional<cuvs::neighbors::device_bbq_dataset_view<std::remove_const_t<Data_t>, int64_t>>
    dataset_query,
  DistEpilogue_t dist_epilogue)
{
  fill_device_buffer_dispatch(
    stream, dists_buffer_.data_handle(), dists_buffer_.size(), std::numeric_limits<float>::max());

  // Both kernels take the same (document, query) pair, so there is no symmetric/asymmetric split
  // here: a symmetric build reads its one dataset on both operands, which is exactly what
  // SelfJoin encodes.
  const auto query     = dataset_query.value_or(document);
  const auto quantizer = document.manifest_view();
  const auto d_layout  = document.manifest_view().layout;
  const auto q_layout  = query.manifest_view().layout;
  validate_bbq_local_join_layouts(
    d_layout, q_layout, document.data_view(), query.data_view(), document.dim());

  launch_local_join_bbq<Index_t, DistEpilogue_t>(stream,
                                                 nrow_,
                                                 graph_.h_graph_new.data_handle(),
                                                 h_rev_graph_new_.data_handle(),
                                                 d_list_sizes_new_.data_handle(),
                                                 h_graph_old_.data_handle(),
                                                 h_rev_graph_old_.data_handle(),
                                                 d_list_sizes_old_.data_handle(),
                                                 document.data_view(),
                                                 query.data_view(),
                                                 d_layout,
                                                 q_layout,
                                                 quantizer.dim(),
                                                 quantizer.centroid_norm_sq,
                                                 graph_buffer_.data_handle(),
                                                 dists_buffer_.data_handle(),
                                                 d_locks_.data_handle(),
                                                 build_config_.metric,
                                                 dist_epilogue);
}

template <typename Data_t, typename Index_t>
template <typename DistEpilogue_t>
void GNND<Data_t, Index_t>::build(Data_t* data,
                                  const Index_t nrow,
                                  Index_t* output_graph,
                                  bool return_distances,
                                  DistData_t* output_distances,
                                  DistEpilogue_t dist_epilogue)
{
  using input_t = typename std::remove_const<Data_t>::type;

  if (build_config_.metric == distance::DistanceType::BitwiseHamming &&
      !(std::is_same_v<input_t, uint8_t> || std::is_same_v<input_t, int8_t>)) {
    RAFT_FAIL(
      "Data type needs to be int8 or uint8 for NN Descent to run with BitwiseHamming distance.");
  }
  if (build_config_.metric == distance::DistanceType::BitwiseJaccard &&
      !std::is_same_v<input_t, uint8_t>) {
    RAFT_FAIL("Data type needs to be uint8 for NN Descent to run with BitwiseJaccard distance.");
  }

  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
  nrow_               = nrow;
  graph_.nrow         = nrow;
  graph_.bloom_filter.set_nrow(nrow);
  update_counter_ = 0;
  num_iterations_ = 0;
  graph_.h_graph  = (InternalID_t<Index_t>*)output_graph;

  d_data_ptr_ = nullptr;

  cudaPointerAttributes data_ptr_attr;
  RAFT_CUDA_TRY(cudaPointerGetAttributes(&data_ptr_attr, data));
  bool data_on_device = (data_ptr_attr.type == cudaMemoryTypeDevice);

  bool needs_l2_norms = build_config_.metric == cuvs::distance::DistanceType::L2Expanded ||
                        build_config_.metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
                        build_config_.metric == cuvs::distance::DistanceType::CosineExpanded;

  // For fp32 host input, downcast to a device-side fp16 buffer when distance computation will be
  // done in fp16 anyway: dispatch matches the SIMT/WMMA decision in local_join() (FP16 explicit, or
  // AUTO with dim > 16).
  using DCT = cuvs::neighbors::nn_descent::DIST_COMP_DTYPE;
  bool fp32_input_uses_fp16_dist =
    std::is_same_v<input_t, float> &&
    (build_config_.dist_comp_dtype == DCT::FP16 ||
     (build_config_.dist_comp_dtype == DCT::AUTO && build_config_.dataset_dim > 16));
  bool downcast_host_data = !data_on_device && fp32_input_uses_fp16_dist;

  if (data_on_device) {
    // When user-given data is on device, we use it directly. This can be any type (fp32, fp16,
    // int8, uint8)
    d_data_ptr_ = data;
  } else if (downcast_host_data) {
    // When user-given data is fp32 host data and distances will be computed in fp16, we allocate
    // an fp16 device buffer and downcast at copy-in time. Storing the dataset on device in fp16
    // (instead of fp32) for this path halves both the device memory footprint and the per-
    // iteration read bandwidth of the WMMA kernel.
    if (!d_data_half_.has_value()) {
      d_data_half_.emplace(raft::make_device_matrix<half, size_t, raft::row_major>(
        res, build_config_.max_dataset_size, build_config_.dataset_dim));
    }
    size_t batch_size = 100000;
    auto vec_batches  = cuvs::spatial::knn::detail::utils::make_batch_load_iterator<Data_t>(
      res,
      data,
      static_cast<int64_t>(nrow_),
      static_cast<int64_t>(build_config_.dataset_dim),
      batch_size,
      stream);
    if constexpr (std::is_same_v<input_t, float>) {
      for (auto const& batch : vec_batches) {
        size_t n_elems    = batch.size() * build_config_.dataset_dim;
        size_t dst_offset = batch.offset() * build_config_.dataset_dim;
        if (needs_l2_norms) {
          // Compute l2 norms on the fp32 batches before they're downcast to fp16.
          launch_compute_l2_norms<float>(stream,
                                         batch.size(),
                                         batch.data(),
                                         static_cast<int>(build_config_.dataset_dim),
                                         l2_norms_.data_handle() + batch.offset());
        }
        launch_convert_copy_f32_to_f16(
          stream, batch.data(), d_data_half_.value().data_handle() + dst_offset, n_elems);
      }
    }
    d_data_ptr_ = d_data_half_.value().data_handle();
  } else {
    // Other cases: user-given data is not device-accessible, but we don't need a precision
    // conversion. Allocate a device buffer in input_t and copy as-is.
    if (!d_data_direct_.has_value()) {
      d_data_direct_.emplace(raft::make_device_matrix<input_t, size_t, raft::row_major>(
        res, build_config_.max_dataset_size, build_config_.dataset_dim));
    }
    raft::copy(d_data_direct_.value().data_handle(),
               data,
               static_cast<size_t>(nrow_) * build_config_.dataset_dim,
               stream);
    d_data_ptr_ = d_data_direct_.value().data_handle();
  }

  if (needs_l2_norms && !downcast_host_data) {
    launch_compute_l2_norms<input_t>(stream,
                                     nrow_,
                                     static_cast<const input_t*>(d_data_ptr_),
                                     static_cast<int>(build_config_.dataset_dim),
                                     l2_norms_.data_handle());
  }

  graph_.clear();
  graph_.init_random_graph();
  graph_.sample_graph(true);

  bool converged         = false;
  auto update_and_sample = [&](bool update_graph) {
    if (update_graph) {
      update_counter_ = 0;
      graph_.update_and_sample_old(graph_host_buffer_.data_handle(),
                                   dists_host_buffer_.data_handle(),
                                   DEGREE_ON_DEVICE,
                                   update_counter_);
      converged =
        update_counter_ < build_config_.termination_threshold * nrow_ * build_config_.node_degree;
    } else {
      graph_.sample_graph(false);
    }
  };

  check_nn_descent_wmma_arch();

  for (size_t it = 0; it < build_config_.max_iterations; it++) {
    num_iterations_ = it + 1;
    // Double-buffer pinned host inputs by O(1) swap so async H2D copies and GPU kernels read
    // disjoint storage while update_and_sample() writes into graph_'s buffers on CPU.
    std::swap(h_graph_old_, graph_.h_graph_old);
    std::swap(h_list_sizes_new_, graph_.h_list_sizes_new);
    std::swap(h_list_sizes_old_, graph_.h_list_sizes_old);
    raft::copy(res, d_list_sizes_new_.view(), h_list_sizes_new_.view());
    raft::copy(res, d_list_sizes_old_.view(), h_list_sizes_old_.view());

    RAFT_LOG_DEBUG("# GNND iteration: %lu / %lu", it + 1, build_config_.max_iterations);

    // Reuse dists_buffer_ to save GPU memory. graph_buffer_ cannot be reused, because it
    // contains some information for local_join.
    static_assert(DEGREE_ON_DEVICE * sizeof(*(dists_buffer_.data_handle())) >=
                  NUM_SAMPLES * sizeof(*(graph_buffer_.data_handle())));
    add_reverse_edges(graph_.h_graph_new.data_handle(),
                      h_rev_graph_new_.data_handle(),
                      (Index_t*)dists_buffer_.data_handle(),
                      d_list_sizes_new_.data_handle(),
                      stream);
    add_reverse_edges(h_graph_old_.data_handle(),
                      h_rev_graph_old_.data_handle(),
                      (Index_t*)dists_buffer_.data_handle(),
                      d_list_sizes_old_.data_handle(),
                      stream);

    local_join(stream, dist_epilogue);

    // Overlaps with the asynchronous device work enqueued above (disjoint buffers)
    // while reusing the calling thread's single OpenMP team.
    update_and_sample(it > 0);

    if (converged) { break; }
    raft::copy(res, graph_host_buffer_.view(), graph_buffer_.view());
    raft::copy(res, dists_host_buffer_.view(), dists_buffer_.view());
    raft::resource::sync_stream(res);

    graph_.sample_graph_new(graph_host_buffer_.data_handle(), DEGREE_ON_DEVICE);
  }

  graph_.update_graph(graph_host_buffer_.data_handle(),
                      dists_host_buffer_.data_handle(),
                      DEGREE_ON_DEVICE,
                      update_counter_);
  raft::resource::sync_stream(res);
  graph_.sort_lists();

  // Reuse graph_.h_dists as the buffer for shrink the lists in graph
  static_assert(sizeof(decltype(*(graph_.h_dists.data_handle()))) >= sizeof(Index_t));

  if (return_distances) {
    auto graph_h_dists = raft::make_host_matrix<DistData_t, int64_t, raft::row_major>(
      nrow_, build_config_.output_graph_degree);

    // slice on host
    const int nt = omp_threads_for_rows(nrow_);
#pragma omp parallel for if (nt > 1) num_threads(nt)
    for (size_t i = 0; i < (size_t)nrow_; i++) {
      for (size_t j = 0; j < build_config_.output_graph_degree; j++) {
        graph_h_dists(i, j) = graph_.h_dists(i, j);
      }
    }
    raft::copy(
      res,
      raft::make_device_vector_view(output_distances, nrow_ * build_config_.output_graph_degree),
      raft::make_host_vector_view(graph_h_dists.data_handle(),
                                  nrow_ * build_config_.output_graph_degree));

    // distance post-processing
    bool can_postprocess_dist = std::is_same_v<DistEpilogue_t, raft::identity_op>;
    if (can_postprocess_dist &&
        (build_config_.metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
         !cuvs::distance::is_min_close(build_config_.metric))) {
      const size_t n_out = nrow_ * build_config_.output_graph_degree;
      const bool do_sqrt = (build_config_.metric == cuvs::distance::DistanceType::L2SqrtExpanded);
      launch_nn_descent_postprocess_dist(stream, output_distances, n_out, do_sqrt);
    }
    raft::resource::sync_stream(res);
  }

  Index_t* graph_shrink_buffer = (Index_t*)graph_.h_dists.data_handle();

  shrink_graph_removing_duplicates(
    graph_shrink_buffer, graph_.h_graph, nrow_, graph_.node_degree, build_config_.node_degree);
  graph_.h_graph = nullptr;

  const int nt = omp_threads_for_rows(nrow_);
#pragma omp parallel for if (nt > 1) num_threads(nt)
  for (size_t i = 0; i < (size_t)nrow_; i++) {
    for (size_t j = 0; j < build_config_.node_degree; j++) {
      output_graph[i * build_config_.node_degree + j] =
        graph_shrink_buffer[i * build_config_.node_degree + j];
    }
  }
}

template <typename Data_t, typename Index_t>
template <typename DistEpilogue_t>
void GNND<Data_t, Index_t>::build(
  cuvs::neighbors::device_bbq_dataset_view<std::remove_const_t<Data_t>, int64_t> document,
  std::optional<cuvs::neighbors::device_bbq_dataset_view<std::remove_const_t<Data_t>, int64_t>>
    query,
  Index_t* output_graph,
  bool return_distances,
  DistData_t* output_distances,
  DistEpilogue_t dist_epilogue)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
  nrow_               = static_cast<size_t>(document.n_rows());
  graph_.nrow         = nrow_;
  graph_.bloom_filter.set_nrow(nrow_);
  update_counter_ = 0;
  num_iterations_ = 0;
  graph_.h_graph  = reinterpret_cast<InternalID_t<Index_t>*>(output_graph);

  graph_.clear();
  graph_.init_random_graph();
  graph_.sample_graph(true);

  bool converged         = false;
  auto update_and_sample = [&](bool update_graph) {
    if (update_graph) {
      update_counter_ = 0;
      graph_.update_and_sample_old(graph_host_buffer_.data_handle(),
                                   dists_host_buffer_.data_handle(),
                                   DEGREE_ON_DEVICE,
                                   update_counter_);
      converged =
        update_counter_ < build_config_.termination_threshold * nrow_ * build_config_.node_degree;
    } else {
      graph_.sample_graph(false);
    }
  };

  for (size_t it = 0; it < build_config_.max_iterations; ++it) {
    num_iterations_ = it + 1;
    // Double-buffer pinned host inputs by O(1) swap so async H2D copies and GPU kernels read
    // disjoint storage while update_and_sample() writes into graph_'s buffers on CPU.
    std::swap(h_graph_old_, graph_.h_graph_old);
    std::swap(h_list_sizes_new_, graph_.h_list_sizes_new);
    std::swap(h_list_sizes_old_, graph_.h_list_sizes_old);
    raft::copy(res, d_list_sizes_new_.view(), h_list_sizes_new_.view());
    raft::copy(res, d_list_sizes_old_.view(), h_list_sizes_old_.view());

    RAFT_LOG_DEBUG("# GNND iteration: %lu / %lu", it + 1, build_config_.max_iterations);

    static_assert(DEGREE_ON_DEVICE * sizeof(*(dists_buffer_.data_handle())) >=
                  NUM_SAMPLES * sizeof(*(graph_buffer_.data_handle())));
    add_reverse_edges(graph_.h_graph_new.data_handle(),
                      h_rev_graph_new_.data_handle(),
                      reinterpret_cast<Index_t*>(dists_buffer_.data_handle()),
                      d_list_sizes_new_.data_handle(),
                      stream);
    add_reverse_edges(h_graph_old_.data_handle(),
                      h_rev_graph_old_.data_handle(),
                      reinterpret_cast<Index_t*>(dists_buffer_.data_handle()),
                      d_list_sizes_old_.data_handle(),
                      stream);

    local_join(stream, document, query, dist_epilogue);
    // Overlaps with the asynchronous device work enqueued above (disjoint buffers)
    // while reusing the calling thread's single OpenMP team.
    update_and_sample(it > 0);
    if (converged) { break; }
    raft::copy(res, graph_host_buffer_.view(), graph_buffer_.view());
    raft::copy(res, dists_host_buffer_.view(), dists_buffer_.view());
    raft::resource::sync_stream(res);
    graph_.sample_graph_new(graph_host_buffer_.data_handle(), DEGREE_ON_DEVICE);
  }

  graph_.update_graph(graph_host_buffer_.data_handle(),
                      dists_host_buffer_.data_handle(),
                      DEGREE_ON_DEVICE,
                      update_counter_);
  raft::resource::sync_stream(res);
  graph_.sort_lists();

  static_assert(sizeof(decltype(*(graph_.h_dists.data_handle()))) >= sizeof(Index_t));
  if (return_distances) {
    auto graph_h_dists = raft::make_host_matrix<DistData_t, int64_t, raft::row_major>(
      nrow_, build_config_.output_graph_degree);
    const int nt = omp_threads_for_rows(nrow_);
#pragma omp parallel for if (nt > 1) num_threads(nt)
    for (size_t i = 0; i < nrow_; ++i) {
      for (size_t j = 0; j < build_config_.output_graph_degree; ++j) {
        graph_h_dists(i, j) = graph_.h_dists(i, j);
      }
    }
    raft::copy(
      res,
      raft::make_device_vector_view(output_distances, nrow_ * build_config_.output_graph_degree),
      raft::make_host_vector_view(graph_h_dists.data_handle(),
                                  nrow_ * build_config_.output_graph_degree));

    const bool can_postprocess_dist = std::is_same_v<DistEpilogue_t, raft::identity_op>;
    if (can_postprocess_dist &&
        (build_config_.metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
         !cuvs::distance::is_min_close(build_config_.metric))) {
      const size_t n_out = nrow_ * build_config_.output_graph_degree;
      const bool do_sqrt = (build_config_.metric == cuvs::distance::DistanceType::L2SqrtExpanded);
      launch_nn_descent_postprocess_dist(stream, output_distances, n_out, do_sqrt);
    }
    raft::resource::sync_stream(res);
  }

  auto* graph_shrink_buffer = reinterpret_cast<Index_t*>(graph_.h_dists.data_handle());

  shrink_graph_removing_duplicates(
    graph_shrink_buffer, graph_.h_graph, nrow_, graph_.node_degree, build_config_.node_degree);
  graph_.h_graph = nullptr;

  const int nt = omp_threads_for_rows(nrow_);
#pragma omp parallel for if (nt > 1) num_threads(nt)
  for (size_t i = 0; i < nrow_; ++i) {
    for (size_t j = 0; j < build_config_.node_degree; ++j) {
      output_graph[i * build_config_.node_degree + j] =
        graph_shrink_buffer[i * build_config_.node_degree + j];
    }
  }
}

#ifndef CUVS_NN_DESCENT_GNND_INST
extern template class CUVS_EXPORT GNND<const float, int>;
extern template void GNND<const float, int>::build<raft::identity_op>(
  const float* data,
  const int nrow,
  int* output_graph,
  bool return_distances,
  float* output_distances,
  raft::identity_op dist_epilogue);
extern template void GNND<const float, int>::build<raft::identity_op>(
  cuvs::neighbors::device_bbq_dataset_view<float, int64_t> document,
  std::optional<cuvs::neighbors::device_bbq_dataset_view<float, int64_t>> query,
  int* output_graph,
  bool return_distances,
  float* output_distances,
  raft::identity_op dist_epilogue);
extern template void GNND<const float, int>::local_join<raft::identity_op>(
  cudaStream_t stream, raft::identity_op dist_epilogue);
#endif

/**
 * Builds the graph of the rows of @p document from the distances between their @p document codes
 * and their @p query codes; a symmetric build passes no @p query.
 */
template <typename DataT, typename IdxT = uint32_t>
void build_bbq(raft::resources const& res,
               const index_params& params,
               cuvs::neighbors::device_bbq_dataset_view<DataT, int64_t> document,
               std::optional<cuvs::neighbors::device_bbq_dataset_view<DataT, int64_t>> query,
               index<IdxT>& idx)
{
  RAFT_EXPECTS(document.n_rows() > 0, "BBQ dataset must not be empty.");
  const auto document_layout = document.manifest_view().layout;
  const auto query_layout    = query.value_or(document).manifest_view().layout;
  cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "neighbors::nn_descent::detail::build-bbq(%zu, %zu, %zu, %zu, %zu)",
    size_t(document.n_rows()),
    size_t(document.dim()),
    size_t(idx.graph().extent(1)),
    size_t(idx.metric()),
    size_t(cuvs::preprocessing::quantize::bbq::get_bit_width(document_layout)));
  RAFT_EXPECTS(idx.metric() == cuvs::distance::DistanceType::L2Expanded ||
                 idx.metric() == cuvs::distance::DistanceType::L2SqrtExpanded ||
                 idx.metric() == cuvs::distance::DistanceType::CosineExpanded ||
                 idx.metric() == cuvs::distance::DistanceType::InnerProduct,
               "BBQ NN-Descent supports L2Expanded, L2SqrtExpanded, CosineExpanded, and "
               "InnerProduct.");
  RAFT_EXPECTS(idx.metric() == document.manifest_view().metric,
               "BBQ dataset metric does not match the NN-Descent metric.");
  // packed_4b is the only layout dispatched to local_join_kernel_bbq_wmma, and the int4 MMA that
  // kernel is built around only exists from sm_75 on.
  if (document_layout == bbq_code_layout::packed_4b || query_layout == bbq_code_layout::packed_4b) {
    check_bbq_wmma_arch();
  }

  size_t extended_graph_degree;
  size_t graph_degree;
  auto build_config = get_build_config(res,
                                       params,
                                       document.n_rows(),
                                       document.dim(),
                                       idx.metric(),
                                       extended_graph_degree,
                                       graph_degree);
  RAFT_EXPECTS(
    static_cast<size_t>(idx.graph().extent(0)) == static_cast<size_t>(document.n_rows()) &&
      static_cast<size_t>(idx.graph().extent(1)) == graph_degree,
    "The output graph shape must match the dataset size and effective graph degree.");
  if (idx.distances().has_value()) {
    RAFT_EXPECTS(
      static_cast<size_t>(idx.distances()->extent(0)) == static_cast<size_t>(document.n_rows()) &&
        static_cast<size_t>(idx.distances()->extent(1)) == graph_degree,
      "The output distances shape must match the output graph shape.");
  }
  auto int_graph =
    raft::make_host_matrix<int, int64_t, raft::row_major>(document.n_rows(), extended_graph_degree);
  GNND<const DataT, int> nnd(res, build_config);

  if (idx.distances().has_value() || !params.return_distances) {
    nnd.build(document,
              query,
              int_graph.data_handle(),
              params.return_distances,
              idx.distances()
                .value_or(raft::make_device_matrix<float, int64_t>(res, 0, 0).view())
                .data_handle());
  } else {
    RAFT_FAIL(
      "Distance view not allocated. Using return_distances set to true requires "
      "distance view to be allocated.");
  }

  const int nt = omp_threads_for_rows(static_cast<size_t>(document.n_rows()));
#pragma omp parallel for if (nt > 1) num_threads(nt)
  for (size_t i = 0; i < static_cast<size_t>(document.n_rows()); ++i) {
    for (size_t j = 0; j < graph_degree; ++j) {
      idx.graph()(i, j) = int_graph(i, j);
    }
  }
}

template <typename DataT, typename IdxT = uint32_t>
void build(raft::resources const& res,
           const index_params& params,
           cuvs::neighbors::device_bbq_dataset_view<DataT, int64_t> dataset,
           std::optional<cuvs::neighbors::device_bbq_dataset_view<DataT, int64_t>> dataset_query,
           index<IdxT>& idx)
{
  if (dataset_query.has_value()) { check_bbq_asymmetric_pair<DataT>(res, dataset, *dataset_query); }
  build_bbq<DataT, IdxT>(res, params, dataset, dataset_query, idx);
}

template <typename T,
          typename IdxT = uint32_t,
          typename Accessor =
            raft::host_device_accessor<cuda::std::default_accessor<T>, raft::memory_type::host>>
void build(raft::resources const& res,
           const index_params& params,
           raft::mdspan<const T, raft::matrix_extent<int64_t>, raft::row_major, Accessor> dataset,
           index<IdxT>& idx)
{
  size_t extended_graph_degree, graph_degree;
  auto build_config = get_build_config(res,
                                       params,
                                       static_cast<size_t>(dataset.extent(0)),
                                       static_cast<size_t>(dataset.extent(1)),
                                       idx.metric(),
                                       extended_graph_degree,
                                       graph_degree);
  RAFT_EXPECTS(
    static_cast<size_t>(idx.graph().extent(0)) == static_cast<size_t>(dataset.extent(0)) &&
      static_cast<size_t>(idx.graph().extent(1)) == graph_degree,
    "The output graph shape must match the dataset size and effective graph degree.");
  if (idx.distances().has_value()) {
    RAFT_EXPECTS(
      static_cast<size_t>(idx.distances()->extent(0)) == static_cast<size_t>(dataset.extent(0)) &&
        static_cast<size_t>(idx.distances()->extent(1)) == graph_degree,
      "The output distances shape must match the output graph shape.");
  }

  auto int_graph =
    raft::make_host_matrix<int, int64_t, raft::row_major>(dataset.extent(0), extended_graph_degree);

  // When the graph will be a complete graph, output it without NND process for better performance.
  if (static_cast<size_t>(dataset.extent(0) - 1) == graph_degree && (!params.return_distances)) {
    auto graph   = idx.graph().data_handle();
    const int nt = omp_threads_for_rows(static_cast<size_t>(dataset.extent(0)));
#pragma omp parallel for if (nt > 1) num_threads(nt)
    for (size_t i = 0; i < static_cast<size_t>(dataset.extent(0)); i++) {
      for (size_t j = 0; j < graph_degree; j++) {
        graph[i * graph_degree + j] = (i + j + 1) % dataset.extent(0);
      }
    }
    return;
  }

  GNND<const T, int> nnd(res, build_config);

  if (idx.distances().has_value() || !params.return_distances) {
    nnd.build(dataset.data_handle(),
              dataset.extent(0),
              int_graph.data_handle(),
              params.return_distances,
              idx.distances()
                .value_or(raft::make_device_matrix<float, int64_t>(res, 0, 0).view())
                .data_handle());
  } else {
    RAFT_EXPECTS(!params.return_distances,
                 "Distance view not allocated. Using return_distances set to true requires "
                 "distance view to be allocated.");
  }

  const int nt = omp_threads_for_rows(static_cast<size_t>(dataset.extent(0)));
#pragma omp parallel for if (nt > 1) num_threads(nt)
  for (size_t i = 0; i < static_cast<size_t>(dataset.extent(0)); i++) {
    for (size_t j = 0; j < graph_degree; j++) {
      auto graph                  = idx.graph().data_handle();
      graph[i * graph_degree + j] = int_graph.data_handle()[i * extended_graph_degree + j];
    }
  }
}

template <typename DataT, typename IdxT = uint32_t>
index<IdxT> build(
  raft::resources const& res,
  const index_params& params,
  cuvs::neighbors::device_bbq_dataset_view<DataT, int64_t> dataset,
  std::optional<cuvs::neighbors::device_bbq_dataset_view<DataT, int64_t>> dataset_query)
{
  auto effective_params = get_effective_index_params(params, dataset.n_rows());

  index<IdxT> idx{res,
                  static_cast<int64_t>(dataset.n_rows()),
                  static_cast<int64_t>(effective_params.graph_degree),
                  effective_params.return_distances,
                  effective_params.metric};
  detail::build<DataT, IdxT>(res, effective_params, dataset, dataset_query, idx);
  return idx;
}

template <typename T,
          typename IdxT = uint32_t,
          typename Accessor =
            raft::host_device_accessor<cuda::std::default_accessor<T>, raft::memory_type::host>>
index<IdxT> build(
  raft::resources const& res,
  const index_params& params,
  raft::mdspan<const T, raft::matrix_extent<int64_t>, raft::row_major, Accessor> dataset)
{
  auto effective_params =
    get_effective_index_params(params, static_cast<size_t>(dataset.extent(0)));

  index<IdxT> idx{res,
                  dataset.extent(0),
                  static_cast<int64_t>(effective_params.graph_degree),
                  effective_params.return_distances,
                  effective_params.metric};
  detail::build<T, IdxT>(res, effective_params, dataset, idx);
  return idx;
}

}  // namespace cuvs::neighbors::nn_descent::detail
