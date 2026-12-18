/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// Batched versions of the balanced k-means building blocks of kmeans_balanced.cuh: they train many
// INDEPENDENT small k-means problems at once (for example one per PQ subspace), with the problems
// stacked along a leading batch dimension:
//   centers [n_batches, n_clusters, dim], dataset [n_batches, n_rows, dim], labels [n_batches, n_rows]
// This is not the batching of kmeans_batch_loader.cuh / kmeans_mg_batched_init.cuh, which streams the
// samples of ONE problem through the GPU.
//
// Float data, L2Expanded, not packed binary, Random donor selection: what the IVF-PQ codebook training
// uses. Every function says which function of kmeans_balanced.cuh it is derived from.

#include "../../core/nvtx.hpp"
#include "../../distance/top_1_nn_unfused_batched.cuh"  // top_1_nn_unfused_batched
#if defined(CUVS_CUTILE_ENABLED) && CUVS_CUTILE_ENABLED && CUDART_VERSION >= 13000
#include "../../distance/top_1_nn_fused_batched.cuh"  // top_1_nn_cutile_batched
#endif
#include "kmeans_common.cuh"  // countLabels

#include <cuvs/cluster/kmeans.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/add.cuh>
#include <raft/linalg/map.cuh>
#include <raft/linalg/matrix_vector_op.cuh>
#include <raft/linalg/reduce_rows_by_key.cuh>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/integer_utils.hpp>

#include <cuda/memory_resource>
#include <rmm/device_uvector.hpp>
#include <thrust/iterator/transform_iterator.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <type_traits>

namespace cuvs::cluster::kmeans::detail {

/**
 * Batched version of cuvs::cluster::kmeans::detail::calc_centers_and_sizes (origin:
 * kmeans_balanced.cuh; compare with the library function). It computes the centers and sizes of `n_batches` independent
 * clustering problems at once. Same arguments as the library function plus `n_batches`; everything
 * is stacked, problem b after problem b-1:
 *   centers       [n_batches, n_clusters, dim]      (output; input too if !reset_counters)
 *   cluster_sizes [n_batches, n_clusters]           (output; input too if !reset_counters)
 *   dataset       [n_batches, n_rows, dim]
 *   labels        [n_batches, n_rows]               each label in 0 .. n_clusters-1 (per problem)
 *
 * The trick: give every row a COMBINED KEY  b * n_clusters + label. Rows of different problems then
 * never share a key, so the library's "sum the rows with the same key", the histogram and the
 * division can run once, as if it were one problem with n_batches * n_clusters clusters.
 * Not supported yet: is_packed_binary (fails with an error).
 *
 * TODO(test reset_counters = false): PQ always passes reset_counters = true, so the paths that only
 * run for false (multiply the old centers by the old sizes, and add the old sizes to the new ones)
 * are written but not tested. Test them later in the calc_centers_and_sizes correctness test.
 */
template <typename T,
          typename MathT,
          typename IdxT,
          typename LabelT,
          typename CounterT,
          typename MappingOpT>
void calc_centers_and_sizes_batched(const raft::resources& handle,
                                    MathT* centers,
                                    CounterT* cluster_sizes,
                                    IdxT n_batches,
                                    IdxT n_clusters,
                                    IdxT dim,
                                    const T* dataset,
                                    IdxT n_rows,
                                    const LabelT* labels,
                                    bool reset_counters,
                                    bool is_packed_binary,
                                    MappingOpT mapping_op,
                                    cuda::mr::device_resource_ref mr)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "calc_centers_and_sizes_batched(%zu, %zu, %zu)",
    static_cast<size_t>(n_batches),
    static_cast<size_t>(n_rows),
    static_cast<size_t>(n_clusters));
  auto stream = raft::resource::get_cuda_stream(handle);

  RAFT_EXPECTS(!is_packed_binary, "packed binary mode is not supported in the batched version yet");
  const IdxT n_total_rows     = n_batches * n_rows;
  const IdxT n_total_clusters = n_batches * n_clusters;

  // From here on it is the library's calc_centers_and_sizes with n_rows -> n_total_rows and
  // n_clusters -> n_total_clusters. The steps that look at the labels (the sums and the histogram)
  // use the combined keys instead, built in STEP A below.
  auto centersView      = raft::make_device_matrix_view<MathT, IdxT>(centers, n_total_clusters, dim);
  auto clusterSizesView = raft::make_device_vector_view<const CounterT, IdxT>(cluster_sizes, n_total_clusters);

  if (!reset_counters) {
    raft::linalg::matrix_vector_op<raft::Apply::ALONG_COLUMNS>(
      handle, raft::make_const_mdspan(centersView), clusterSizesView, centersView, raft::mul_op{});
  }

  rmm::device_uvector<char> workspace(0, stream, mr);

  // If we reset the counters, we can compute directly the new sizes in cluster_sizes.
  // If we don't reset, we compute in a temporary buffer and add in a separate step.
  rmm::device_uvector<CounterT> temp_cluster_sizes(0, stream, mr);
  CounterT* temp_sizes = cluster_sizes;
  if (!reset_counters) {
    temp_cluster_sizes.resize(n_total_clusters, stream);
    temp_sizes = temp_cluster_sizes.data();
  }

  // STEP A (new): combined keys, keys[i] = (i / n_rows) * n_clusters + labels[i].
  // Needed only by the two steps below that look at the labels: the sums and the histogram.
  RAFT_EXPECTS(static_cast<uint64_t>(n_total_clusters) <=
                 static_cast<uint64_t>(std::numeric_limits<LabelT>::max()),
               "the combined keys do not fit in the label type");
  rmm::device_uvector<LabelT> keys(n_total_rows, stream, mr);
  auto keys_view   = raft::make_device_vector_view<LabelT, IdxT>(keys.data(), n_total_rows);
  auto labels_view = raft::make_device_vector_view<const LabelT, IdxT>(labels, n_total_rows);
  raft::linalg::map_offset(
    handle,
    keys_view,
    [n_rows, n_clusters] __device__(IdxT i, LabelT label) {
      return static_cast<LabelT>((i / n_rows) * n_clusters + label);
    },
    labels_view);

  // Sums of the rows that share a key (apply the mapping only when the types differ).
  if constexpr (std::is_same_v<T, MathT>) {
    raft::linalg::reduce_rows_by_key(dataset,
                                     dim,
                                     keys.data(),
                                     nullptr,
                                     n_total_rows,
                                     dim,
                                     n_total_clusters,
                                     centers,
                                     stream.get(),
                                     reset_counters);
  } else {
    thrust::transform_iterator<MappingOpT, const T*> mapping_itr(dataset, mapping_op);
    raft::linalg::reduce_rows_by_key(mapping_itr,
                                     dim,
                                     keys.data(),
                                     nullptr,
                                     n_total_rows,
                                     dim,
                                     n_total_clusters,
                                     centers,
                                     stream.get(),
                                     reset_counters);
  }

  // Compute weight of each cluster
  cuvs::cluster::kmeans::detail::countLabels(
    handle, keys.data(), temp_sizes, n_total_rows, n_total_clusters, workspace);

  // Add previous sizes if necessary
  if (!reset_counters) {
    raft::linalg::add(
      handle,
      raft::make_device_vector_view<const CounterT, IdxT>(cluster_sizes, n_total_clusters),
      raft::make_device_vector_view<const CounterT, IdxT>(temp_sizes, n_total_clusters),
      raft::make_device_vector_view<CounterT, IdxT>(cluster_sizes, n_total_clusters));
  }

  raft::linalg::matrix_vector_op<raft::Apply::ALONG_COLUMNS>(handle,
                                                             raft::make_const_mdspan(centersView),
                                                             clusterSizesView,
                                                             centersView,
                                                             raft::div_checkzero_op{});
}

/**
 * Batched version of adjust_centers_random_donor_kernel (origin: adjust_centers_random_donor_kernel in kmeans_balanced.cuh) for all
 * `n_batches` problems at once. One warp per (problem, cluster) pair. What changed:
 *   - every array has a leading batch dimension: the pair number of the warp is split into the
 *     problem (batch) and the cluster, and the pointers are moved to that problem;
 *   - no mapping_op (the data is read as it is);
 *   - the mask of the EM loop: a problem b with iter >= n_iters_vec[b] has finished its iterations
 *     and is skipped;
 *   - instead of the library's update_count (read on the host, after which the HOST applies the rule
 *     `if (balancing_counter++ >= balancing_pullback) { balancing_counter -= balancing_pullback;
 *     n_iters++; }`), the rule is applied here, on the GPU, once per problem per iteration: the first
 *     warp of a problem that moves a center claims `most_recent_adjustment[b]` (atomicMax with iter + 1) and
 *     applies the rule to balancing_counter_vec[b] and n_iters_vec[b]. When a limit grows,
 *     `max_iters` is raised with atomicMax, so it is exact when the kernel ends.
 * The rest is the library's: a cluster smaller than lower_threshold takes a pseudo-random row of
 * its problem as a donor, from a cluster of at least the average size, and its center moves
 * towards that row.
 */
template <uint32_t BlockDimY,
          typename T,
          typename MathT,
          typename IdxT,
          typename LabelT,
          typename CounterT>
__launch_bounds__((raft::WarpSize * BlockDimY)) RAFT_KERNEL
  adjust_centers_random_donor_batched_kernel(MathT* centers,  // [n_batches, n_clusters, dim]
                                             IdxT n_batches,
                                             IdxT n_clusters,
                                             IdxT dim,
                                             const T* dataset,  // [n_batches, n_rows, dim]
                                             IdxT n_rows,
                                             const LabelT* labels,           // [n_batches, n_rows]
                                             const CounterT* cluster_sizes,  // [n_batches, n_clusters]
                                             MathT lower_threshold,
                                             IdxT average,
                                             MathT centroid_offset,
                                             IdxT seed,
                                             IdxT stride,
                                             uint32_t iter,                    // the EM iteration (> 0)
                                             uint32_t balancing_pullback,      // the library's: 2
                                             uint32_t* n_iters_vec,            // [n_batches] the limits
                                             uint32_t* balancing_counter_vec,  // [n_batches]
                                             uint32_t* most_recent_adjustment,           // [n_batches], starts at 0
                                             uint32_t* max_iters)              // one value: max of n_iters_vec
{
  // The (problem, cluster) pair of this warp: grid.y is the problem, and in x each block covers
  // BlockDimY clusters (one per warp).
  IdxT batch            = blockIdx.y;
  IdxT receiver_cluster = threadIdx.y + BlockDimY * static_cast<IdxT>(blockIdx.x);
  if (receiver_cluster >= n_clusters) return;
  // This problem has finished its iterations. (A limit only ever grows, and only for a problem that
  // passes this check, so the check gives the same answer before and after a warp raises it.)
  if (iter >= n_iters_vec[batch]) return;

  // Move the pointers to this problem.
  centers += static_cast<int64_t>(batch) * n_clusters * dim;
  dataset += static_cast<int64_t>(batch) * n_rows * dim;
  labels += static_cast<int64_t>(batch) * n_rows;
  cluster_sizes += static_cast<int64_t>(batch) * n_clusters;

  // From here on it is the library's kernel.
  auto receiver_size = static_cast<IdxT>(cluster_sizes[receiver_cluster]);
  if (static_cast<MathT>(receiver_size) >= lower_threshold) return;

  IdxT i = n_rows;
  IdxT j = raft::laneId();
  if (j == 0) {
    // The candidate rows of a receiver depend only on its cluster index, the seed and the stride,
    // not on the order in which the warps run (see the library's kernel).
    IdxT attempt = 0;
    do {
      auto counter = static_cast<int64_t>(attempt) * static_cast<int64_t>(stride) +
                     static_cast<int64_t>(receiver_cluster);
      auto candidate = static_cast<IdxT>((static_cast<int64_t>(seed) * (counter + 1)) %
                                         static_cast<int64_t>(n_rows));
      // `average` is rounded down, so a cluster can reach it and still be below `lower_threshold`.
      // Such a cluster is a receiver whose center another warp is overwriting; never read it.
      auto donor_size = cluster_sizes[labels[candidate]];
      if (static_cast<IdxT>(donor_size) >= average &&
          static_cast<MathT>(donor_size) >= lower_threshold) {
        i = candidate;
      }
      ++attempt;
    } while (i >= n_rows && attempt < n_rows);
  }
  i = raft::shfl(i, 0);
  if (i >= n_rows) return;

  auto donor_cluster = static_cast<IdxT>(labels[i]);
  // A center of this problem moves (the library does atomicAdd(update_count, 1) here, and the host
  // later applies the rule once per iteration). Only the first warp of this problem in this iteration
  // applies the rule: atomicMax returns the old stamp, which is below iter + 1 only for that warp.
  // The stamp is never reset, because every iteration uses a larger value.
  if (j == 0) {
    if (atomicMax(&most_recent_adjustment[batch], iter + 1) < iter + 1) {
      const uint32_t old_counter = balancing_counter_vec[batch];  // only this warp touches it now
      uint32_t new_counter       = old_counter + 1;               // balancing_counter++
      if (old_counter >= balancing_pullback) {
        new_counter -= balancing_pullback;
        const uint32_t new_limit = n_iters_vec[batch] + 1;  // n_iters++
        n_iters_vec[batch]       = new_limit;
        atomicMax(max_iters, new_limit);
      }
      balancing_counter_vec[batch] = new_counter;
    }
  }
  for (; j < dim; j += raft::WarpSize) {
    auto donor_center = centers[j + dim * donor_cluster];
    auto donor_point  = static_cast<MathT>(dataset[j + dim * i]);
    centers[j + dim * receiver_cluster] =
      donor_center + centroid_offset * (donor_point - donor_center);
  }
}

/**
 * Batched version of adjust_centers (origin: adjust_centers in kmeans_balanced.cuh) for `n_batches` independent
 * problems with the same n_clusters, dim and n_rows. Only the Random donor selection is kept
 * (IVF-PQ uses it); the library's host code that sorts the clusters by size and pairs them is only
 * needed by the other mode and is not copied. What changed:
 *   centers        [n_batches, n_clusters, dim]   (in/out)
 *   dataset        [n_batches, n_rows, dim]
 *   labels         [n_batches, n_rows]
 *   cluster_sizes  [n_batches, n_clusters]
 * No upper tolerance, donor_selection, mapping_op or device_memory. Nothing is returned and nothing
 * waits for the GPU (the library returns whether any center moved, after waiting for the GPU, and
 * the host then updates n_iters and balancing_counter). Here that bookkeeping is done by the kernel,
 * per problem, on the GPU; the state is passed in (all on the device):
 *   n_iters_vec            [n_batches]  the number of iterations of each problem (starts at n_iters)
 *   balancing_counter_vec  [n_batches]  starts at balancing_pullback
 *   most_recent_adjustment           [n_batches]  starts at 0 (never reset)
 *   max_iters              one value    max of n_iters_vec (starts at n_iters)
 * A problem b with balancing_step >= n_iters_vec[b] is skipped. After the call, the loop decides
 * whether to go on with: balancing_step + 1 < max_iters (read max_iters back once per iteration).
 * Not for the first iteration: like the library, the loop does not adjust on iteration 0.
 * `balancing_step` is the number of the iteration of the EM loop (it selects the pseudo-random
 * offset, so that the donor rows change from iteration to iteration, and it is the `iter` above).
 */
template <typename T, typename MathT, typename IdxT, typename LabelT, typename CounterT>
void adjust_centers_batched(const raft::resources& handle,
                            MathT* centers,
                            IdxT n_batches,
                            IdxT n_clusters,
                            IdxT dim,
                            const T* dataset,
                            IdxT n_rows,
                            const LabelT* labels,
                            const CounterT* cluster_sizes,
                            MathT balance_lower_tolerance,
                            MathT centroid_offset,
                            uint32_t balancing_step,
                            uint32_t balancing_pullback,
                            uint32_t* n_iters_vec,
                            uint32_t* balancing_counter_vec,
                            uint32_t* most_recent_adjustment,
                            uint32_t* max_iters)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "adjust_centers_batched(%zu, %zu, %zu)",
    static_cast<size_t>(n_batches),
    static_cast<size_t>(n_rows),
    static_cast<size_t>(n_clusters));
  if (n_batches == 0 || n_clusters == 0) { return; }
  auto stream = raft::resource::get_cuda_stream(handle);

  constexpr static std::array kPrimes{29,   71,   113,  173,  229,  281,  349,  409,  463,  541,
                                      601,  659,  733,  809,  863,  941,  1013, 1069, 1151, 1223,
                                      1291, 1373, 1451, 1511, 1583, 1657, 1733, 1811, 1889, 1987,
                                      2053, 2129, 2213, 2287, 2357, 2423, 2531, 2617, 2687, 2741};

  auto average         = static_cast<MathT>(n_rows) / static_cast<MathT>(n_clusters);
  auto lower_threshold = average * balance_lower_tolerance;

  // Rotate the pseudo-random offset with the balancing step (as the library does).
  IdxT ofst;
  size_t i_primes = balancing_step;
  do {
    ofst = kPrimes[i_primes++ % kPrimes.size()];
  } while (n_rows % ofst == 0);

  // The smallest stride >= n_clusters that is coprime with n_rows (see the kernel).
  auto stride = std::max<IdxT>(n_clusters, 1);
  while (std::gcd(static_cast<uint64_t>(stride), static_cast<uint64_t>(n_rows)) != 1) {
    ++stride;
  }

  constexpr uint32_t kBlockDimY = 4;
  const dim3 block_dim(raft::WarpSize, kBlockDimY, 1);
  // grid.x: the clusters, kBlockDimY per block (one warp each); grid.y: the problems. The y extent of
  // a grid is limited to 65535, so no more problems than that can be passed in one call.
  RAFT_EXPECTS(n_batches <= 65535, "adjust_centers_batched: n_batches is limited by the grid y extent");
  const dim3 grid_dim(raft::ceildiv(n_clusters, static_cast<IdxT>(kBlockDimY)),
                      static_cast<unsigned int>(n_batches),
                      1);
  adjust_centers_random_donor_batched_kernel<kBlockDimY>
    <<<grid_dim, block_dim, 0, stream.get()>>>(centers,
                                               n_batches,
                                               n_clusters,
                                               dim,
                                               dataset,
                                               n_rows,
                                               labels,
                                               cluster_sizes,
                                               lower_threshold,
                                               static_cast<IdxT>(n_rows / n_clusters),
                                               centroid_offset,
                                               ofst,
                                               stride,
                                               balancing_step,
                                               balancing_pullback,
                                               n_iters_vec,
                                               balancing_counter_vec,
                                               most_recent_adjustment,
                                               max_iters);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/**
 * Batched version of cuvs::cluster::kmeans::detail::predict: the nearest center of every row of every
 * problem. Float data, L2Expanded, not packed binary (so it is not a template and has no mapping_op).
 * Every array has a leading batch dimension:
 *   centers [n_batches, n_clusters, dim], dataset [n_batches, n_rows, dim], labels [n_batches, n_rows]
 *
 * The backend: the fused cuTile kernel (top_1_nn_cutile_batched) when the library is built with cuTile and
 * the planner has a kernel for this GPU (plan_cutile_predict), otherwise the unfused one (a GEMM and a
 * reduction).
 */
inline void predict_batched(const raft::resources& handle,
                            const cuvs::cluster::kmeans::balanced_params& params,
                            int64_t n_batches,
                            const float* centers,
                            int64_t n_clusters,
                            int64_t dim,
                            const float* dataset,
                            int64_t n_rows,
                            uint32_t* labels,
                            std::optional<cuda::mr::device_resource_ref> mr = std::nullopt)
{
  RAFT_EXPECTS(params.metric == cuvs::distance::DistanceType::L2Expanded,
               "predict_batched only supports L2Expanded");
  RAFT_EXPECTS(!params.is_packed_binary, "predict_batched does not support packed binary data");

  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "predict_batched(%zu, %zu, %zu)",
    static_cast<size_t>(n_batches),
    static_cast<size_t>(n_rows),
    static_cast<size_t>(n_clusters));
  auto mem_res = mr.value_or(raft::resource::get_workspace_resource_ref(handle));
  if (n_batches == 0 || n_rows == 0) { return; }

  // The points' norms are not needed: the norm of a point is the same for every center, so it does not
  // change which center is the nearest.

#if defined(CUVS_CUTILE_ENABLED) && CUVS_CUTILE_ENABLED && CUDART_VERSION >= 13000
  // cuTile when the planner has a kernel for this GPU (pq_len of the predict is dim), otherwise unfused.
  int device = 0, cc_major = 0, cc_minor = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&device));
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device));
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, device));
  const auto plan = cuvs::neighbors::ivf_pq::detail::plan_cutile_predict(
    dim,
    n_clusters,
    cc_major,
    cc_minor,
    cuvs::neighbors::ivf_pq::detail::kCutilePredictKernelConfigs);
  if (plan.use_cutile) {
    cuvs::neighbors::ivf_pq::detail::top_1_nn_cutile_batched(
      handle, plan, n_batches, centers, n_clusters, dim, dataset, n_rows, labels, mem_res);
    return;
  }
#endif

  cuvs::distance::top_1_nn_unfused_batched(
    handle, n_batches, centers, n_clusters, dim, dataset, n_rows, labels, mem_res);
}

/**
 * Batched version of balancing_em_iters (the library function in kmeans_balanced.cuh) for `n_batches` independent problems at once. Every iteration is:
 *   rebalance (adjust_centers_batched, not on iteration 0), E step (predict_batched) and
 *   M step (calc_centers_and_sizes_batched), as in the library.
 * Every array has a leading batch dimension (dataset [n_batches, n_rows, dim], centers
 * [n_batches, n_clusters, dim], labels [n_batches, n_rows], cluster_sizes [n_batches, n_clusters]).
 *
 * The number of iterations of each problem is extended by the library's rule (one more iteration
 * for the first rebalancing and then for every `balancing_pullback`-th one). The state of that rule
 * lives on the GPU, one entry per problem (n_iters_vec, balancing_counter_vec,
 * most_recent_adjustment) plus max_iters, the largest limit; adjust_centers_batched updates it (see
 * there). The host reads max_iters once per iteration, into pinned memory: the copy and an event are
 * enqueued right behind the adjust kernel, then predict and update are enqueued, and the host waits
 * for the event only at the top of the next iteration, so the GPU does not wait for the read.
 *
 * KNOWN LIMITATION (to decide): the loop runs until the slowest problem is done. adjust_centers_batched
 * skips a problem that has reached its own limit, but predict_batched and calc_centers_and_sizes_batched
 * still run for it (a plain k-means iteration, which can only lower its cost), so the result is not
 * identical to the library's for the problems that finish early.
 *
 * Only for PQ: float data, L2Expanded, not packed, Random donor selection.
 */
template <typename T,
          typename MathT,
          typename IdxT,
          typename LabelT,
          typename CounterT,
          typename MappingOpT>
void balancing_em_iters_batched(const raft::resources& handle,
                                const cuvs::cluster::kmeans::balanced_params& params,
                                uint32_t n_iters,
                                IdxT n_batches,
                                IdxT n_rows,
                                IdxT n_clusters,
                                IdxT dim,
                                const T* dataset,
                                MathT* centers,
                                LabelT* labels,
                                CounterT* cluster_sizes,
                                uint32_t balancing_pullback,
                                MappingOpT mapping_op,
                                cuda::mr::device_resource_ref device_memory)
{
  RAFT_EXPECTS(params.metric == cuvs::distance::DistanceType::L2Expanded,
               "balancing_em_iters_batched only supports L2Expanded");
  RAFT_EXPECTS(!params.is_packed_binary,
               "balancing_em_iters_batched does not support packed binary data");
  RAFT_EXPECTS(params.donor_selection == cuvs::cluster::kmeans::balanced_donor_selection::Random,
               "balancing_em_iters_batched only supports the Random donor selection");
  RAFT_EXPECTS(params.balance_lower_tolerance > 0.0f && params.balance_lower_tolerance < 1.0f,
               "Balanced k-means lower balance tolerance must be in the range (0, 1)");
  RAFT_EXPECTS(params.centroid_offset > 0.0f && params.centroid_offset <= 1.0f,
               "Balanced k-means centroid offset must be in the range (0, 1]");
  auto stream = raft::resource::get_cuda_stream(handle);

  // The state of the iteration limits, on the GPU: [n_batches] each, and max_iters (one value).
  rmm::device_uvector<uint32_t> n_iters_vec(n_batches, stream, device_memory);
  rmm::device_uvector<uint32_t> balancing_counter_vec(n_batches, stream, device_memory);
  rmm::device_uvector<uint32_t> most_recent_adjustment(n_batches, stream, device_memory);
  rmm::device_uvector<uint32_t> max_iters(1, stream, device_memory);
  // n_iters_vec[b] = n_iters, balancing_counter_vec[b] = balancing_pullback (the library: the counter
  // starts at the pullback), most_recent_adjustment[b] = 0, max_iters = n_iters.
  raft::linalg::map_offset(
    handle,
    raft::make_device_vector_view<uint32_t, IdxT>(n_iters_vec.data(), n_batches),
    raft::const_op<uint32_t>(n_iters));
  raft::linalg::map_offset(
    handle,
    raft::make_device_vector_view<uint32_t, IdxT>(balancing_counter_vec.data(), n_batches),
    raft::const_op<uint32_t>(balancing_pullback));
  RAFT_CUDA_TRY(cudaMemsetAsync(
    most_recent_adjustment.data(), 0, size_t(n_batches) * sizeof(uint32_t), stream.get()));
  raft::linalg::map_offset(handle,
                           raft::make_device_vector_view<uint32_t, IdxT>(max_iters.data(), 1),
                           raft::const_op<uint32_t>(n_iters));

  // The host side: the pinned copy of max_iters and the event of the copy (freed on exit).
  struct host_state {
    uint32_t* max_iters_host = nullptr;
    cudaEvent_t copy_done    = nullptr;
    host_state()
    {
      RAFT_CUDA_TRY(cudaMallocHost(reinterpret_cast<void**>(&max_iters_host), sizeof(uint32_t)));
      RAFT_CUDA_TRY(cudaEventCreateWithFlags(&copy_done, cudaEventDisableTiming));
    }
    ~host_state()
    {
      if (copy_done != nullptr) {
        cudaEventSynchronize(copy_done);  // an event that was never recorded completes at once
        cudaEventDestroy(copy_done);
      }
      if (max_iters_host != nullptr) { cudaFreeHost(max_iters_host); }
    }
  } host;
  *host.max_iters_host = n_iters;  // the host's copy of max_iters, refreshed after every adjust

  for (uint32_t iter = 0;; iter++) {
    // Another iteration only if iter < the largest limit. The value was read back after the adjust of
    // the previous iteration (the library checks iter < n_iters here, after n_iters was extended).
    if (iter > 0) { RAFT_CUDA_TRY(cudaEventSynchronize(host.copy_done)); }
    if (iter >= *host.max_iters_host) { break; }

    // Balancing step (but not on the first iteration)
    if (iter > 0) {
      adjust_centers_batched(handle,
                             centers,
                             n_batches,
                             n_clusters,
                             dim,
                             dataset,
                             n_rows,
                             labels,
                             cluster_sizes,
                             static_cast<MathT>(params.balance_lower_tolerance),
                             static_cast<MathT>(params.centroid_offset),
                             iter,
                             balancing_pullback,
                             n_iters_vec.data(),
                             balancing_counter_vec.data(),
                             most_recent_adjustment.data(),
                             max_iters.data());
      // The read of max_iters, right behind the adjust kernel: the host waits for this event only at
      // the top of the next iteration, after predict and update are enqueued.
      RAFT_CUDA_TRY(cudaMemcpyAsync(host.max_iters_host,
                                    max_iters.data(),
                                    sizeof(uint32_t),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      RAFT_CUDA_TRY(cudaEventRecord(host.copy_done, stream.get()));
    }

    // E: Expectation step - predict labels
    predict_batched(handle,
                    params,
                    n_batches,
                    centers,
                    n_clusters,
                    dim,
                    dataset,
                    n_rows,
                    labels,
                    device_memory);
    // M: Maximization step - calculate optimal cluster centers
    calc_centers_and_sizes_batched(handle,
                                   centers,
                                   cluster_sizes,
                                   n_batches,
                                   n_clusters,
                                   dim,
                                   dataset,
                                   n_rows,
                                   labels,
                                   true,
                                   params.is_packed_binary,
                                   mapping_op,
                                   device_memory);
  }
}

/**
 * Batched version of cuvs::cluster::kmeans::detail::build_clusters (kmeans_balanced.cuh): it clusters
 * `n_batches` independent problems at once, where n_batches is the first extent of every argument.
 * The library function takes one problem; here every argument gets a leading batch dimension:
 *   X             [n_batches, n_rows, dim]
 *   centroids     [n_batches, n_clusters, dim]      (output)
 *   labels        [n_batches, n_rows]               (output)
 *   cluster_sizes [n_batches, n_clusters]           (output)
 * Problem b is X[b], centroids[b], labels[b], cluster_sizes[b], all contiguous.
 *
 * Like the library function: initialize the labels, compute the centers and sizes that match them,
 * then run the EM loop (balancing_em_iters_batched). Only for PQ: float data, L2Expanded, not packed,
 * Random donor selection.
 */
template <typename T,
          typename MathT,
          typename IdxT,
          typename LabelT,
          typename CounterT,
          typename MappingOpT>
void build_clusters_batched(
  const raft::resources& handle,
  const cuvs::cluster::kmeans::balanced_params& params,
  raft::device_mdspan<const T, raft::extent_3d<IdxT>, raft::row_major> X,
  raft::device_mdspan<MathT, raft::extent_3d<IdxT>, raft::row_major> centroids,
  raft::device_matrix_view<LabelT, IdxT> labels,
  raft::device_matrix_view<CounterT, IdxT> cluster_sizes,
  MappingOpT mapping_op)
{
  // STEP 0: unpack the views and check shapes
  IdxT n_batches  = X.extent(0);
  IdxT n_rows     = X.extent(1);
  IdxT dim        = X.extent(2);
  IdxT n_clusters = centroids.extent(1);
  RAFT_EXPECTS(n_clusters > IdxT{0} && n_clusters <= n_rows,
               "The number of centroids must be strictly positive and cannot exceed the number of "
               "training samples");
  RAFT_EXPECTS(n_batches == centroids.extent(0) && n_batches == labels.extent(0) &&
                 n_batches == cluster_sizes.extent(0),
               "Number of batches in dataset, centroids, labels and cluster_sizes are different");
  RAFT_EXPECTS(n_rows == labels.extent(1), "Number of rows in dataset and labels are different");
  RAFT_EXPECTS(dim == centroids.extent(2),
               "Number of features in dataset and centroids are different");
  RAFT_EXPECTS(n_clusters == cluster_sizes.extent(1),
               "Number of rows in centroids and cluster_sizes are different");

  // STEP 1: "randomly" initialize labels: labels[b][i] = i % n_clusters for every problem b.
  // `labels` is [n_batches, n_rows] contiguous, so view it as one flat vector; position i of that
  // vector is row i % n_rows of problem i / n_rows. The ops are applied right to left:
  // label = cast<LabelT>((i % n_rows) % n_clusters).
  auto labels_view =
    raft::make_device_vector_view<LabelT, IdxT>(labels.data_handle(), n_batches * n_rows);
  raft::linalg::map_offset(
    handle,
    labels_view,
    raft::compose_op(raft::cast_op<LabelT>(),
                     raft::mod_const_op<IdxT>(n_clusters),
                     raft::mod_const_op<IdxT>(n_rows)));

  // STEP 2: update centers to match the initialized labels
  cuda::mr::device_resource_ref device_memory = raft::resource::get_workspace_resource_ref(handle);
  calc_centers_and_sizes_batched(handle,
                                 centroids.data_handle(),
                                 cluster_sizes.data_handle(),
                                 n_batches,
                                 n_clusters,
                                 dim,
                                 X.data_handle(),
                                 n_rows,
                                 labels.data_handle(),
                                 true,
                                 params.is_packed_binary,
                                 mapping_op,
                                 device_memory);

  // STEP 3: run EM
  balancing_em_iters_batched(handle,
                             params,
                             params.n_iters,
                             n_batches,
                             n_rows,
                             n_clusters,
                             dim,
                             X.data_handle(),
                             centroids.data_handle(),
                             labels.data_handle(),
                             cluster_sizes.data_handle(),
                             2,
                             mapping_op,
                             device_memory);
}

// How many problems build_clusters_batched can take in one call. The callers that have many problems
// split them into chunks; the size of a chunk is limited by:
//
// - a hard limit: adjust_centers_batched puts the problem on the y dimension of the grid, so at most
//   65535 problems;
// - the workspace memory that one problem needs in the call, build_clusters_batched_workspace_bytes
//   (the caller adds the memory of its own arrays and compares the sum with the free workspace).
//
// Both numbers are specific to the current implementation (the histogram of countLabels, used by
// calc_centers_and_sizes_batched), so they live here, next to the functions they describe.
constexpr int64_t build_clusters_batched_max_batches = 65535;

/**
 * The workspace bytes that build_clusters_batched needs for ONE problem of `n_rows` rows and
 * `n_clusters` clusters, on top of the arrays of the caller: the keys of calc_centers_and_sizes_batched
 * (one label per row) and the temporary storage of the cub histogram in countLabels, which was
 * measured at about 1600 bytes per (problem, cluster) bin when there are many problems. The predict
 * step is not counted: it sizes its own groups from the free workspace.
 */
constexpr size_t build_clusters_batched_workspace_bytes(int64_t n_rows, int64_t n_clusters)
{
  return sizeof(uint32_t) * static_cast<size_t>(n_rows) +
         static_cast<size_t>(1600) * static_cast<size_t>(n_clusters);
}

}  // namespace cuvs::cluster::kmeans::detail
