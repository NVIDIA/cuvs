// Experiment harness, part 3: NEW batched versions.
// Not part of the library. Included by pq_exp_ivf_pq_build.cuh (and pq_exp_main.cu).
#pragma once

#include "ivf_pq_build.cuh"
#include "pq_exp_old.cuh"
#include "pq_exp_predict.cuh"  // predict_batched
#include "pq_exp_util.cuh"     // gpu_timer, compare_device, print_compare

#include <raft/core/resource/cublas_handle.hpp>
#include <raft/linalg/detail/cublas_wrappers.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>  // std::gcd
#include <optional>
#include <string>
#include <vector>

namespace cuvs::neighbors::ivf_pq::detail {

// ---------------------------------------------------------------------------------------------
// The functions below are derived from train_per_subset() in ivf_pq_build.cuh (approx. lines
// 319-408; re-check line numbers against the current tree).
//
// STAGE 1 (this file now): the `for j in pq_dim` loop is gone. The residuals of ALL subspaces are
// computed at once:
//     residual[r, subspace j] = rotation_block_j * trainset[r]  -  centers_rot[labels[r]]_j
// The tests are in pq_exp_main.cu, not here.
//
// The k-means (STAGE 2+) and transpose_pq_centers are not run yet, so the codebooks stay unset.
// See train_per_subset_old for the per-subspace k-means code that will be batched next.
//
// Planned call tree for the later stages (copy a function only when it is changed, and copy
// upward from the change; each copy gets a comment with its origin and what changed):
//  train_per_subset_batched_*
//   `- build_clusters_batched                 (origin: kmeans_balanced.cuh, build_clusters)
//       |- calc_centers_and_sizes_batched    (origin: calc_centers_and_sizes)
//       `- balancing_em_iters_batched        (origin: balancing_em_iters)
//           |- adjust_centers_batched        (origin: adjust_centers)
//           `- predict_batched               (origin: predict)
// ---------------------------------------------------------------------------------------------

/**
 * Batched version of cuvs::cluster::kmeans::detail::calc_centers_and_sizes (origin:
 * kmeans_balanced.cuh, approx. lines 379-479; re-check line numbers; compare with the library
 * function). It computes the centers and sizes of `n_batches` independent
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
                                    rmm::device_async_resource_ref mr)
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
 * Batched version of adjust_centers_random_donor_kernel (origin: kmeans_balanced.cuh:805) for all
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

// ---------------------------------------------------------------------------------------------
// EXPERIMENT (pq_exp_test_adjust_centers.cuh): two more launch layouts of the adjust kernel, so that
// their speed can be compared with the one above. Two of the three will be deleted.
//   cluster_x     (A) the kernel above: grid (cluster tiles, batches). At most 65535 batches.
//   batch_x       (B) grid (batches, cluster tiles): the batch is on x, whose limit is 2^31 - 1.
//   batch_stride  (C) grid (cluster tiles, min(batches, 65535)): each block loops over the batches
//                     blockIdx.y, blockIdx.y + gridDim.y, ...
// B and C share the body below, which is the body of the kernel above (the warp of one receiver
// cluster of one batch) as a function; its early `return`s are what the stride loop `continue`s on.
// All lanes of a warp have the same batch, so the control flow is uniform in the warp.
// ---------------------------------------------------------------------------------------------
enum class adjust_layout { cluster_x, batch_x, batch_stride };

template <typename T, typename MathT, typename IdxT, typename LabelT, typename CounterT>
__device__ __forceinline__ void adjust_centers_receiver_warp(IdxT batch,
                                                             IdxT receiver_cluster,
                                                             MathT* centers,
                                                             IdxT n_clusters,
                                                             IdxT dim,
                                                             const T* dataset,
                                                             IdxT n_rows,
                                                             const LabelT* labels,
                                                             const CounterT* cluster_sizes,
                                                             MathT lower_threshold,
                                                             IdxT average,
                                                             MathT centroid_offset,
                                                             IdxT seed,
                                                             IdxT stride,
                                                             uint32_t iter,
                                                             uint32_t balancing_pullback,
                                                             uint32_t* n_iters_vec,
                                                             uint32_t* balancing_counter_vec,
                                                             uint32_t* most_recent_adjustment,
                                                             uint32_t* max_iters)
{
  if (receiver_cluster >= n_clusters) return;
  if (iter >= n_iters_vec[batch]) return;

  // Move the pointers to this problem (the arguments are copies, so a loop can call this again).
  centers += static_cast<int64_t>(batch) * n_clusters * dim;
  dataset += static_cast<int64_t>(batch) * n_rows * dim;
  labels += static_cast<int64_t>(batch) * n_rows;
  cluster_sizes += static_cast<int64_t>(batch) * n_clusters;

  auto receiver_size = static_cast<IdxT>(cluster_sizes[receiver_cluster]);
  if (static_cast<MathT>(receiver_size) >= lower_threshold) return;

  IdxT i = n_rows;
  IdxT j = raft::laneId();
  if (j == 0) {
    IdxT attempt = 0;
    do {
      auto counter = static_cast<int64_t>(attempt) * static_cast<int64_t>(stride) +
                     static_cast<int64_t>(receiver_cluster);
      auto candidate = static_cast<IdxT>((static_cast<int64_t>(seed) * (counter + 1)) %
                                         static_cast<int64_t>(n_rows));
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
  if (j == 0) {
    if (atomicMax(&most_recent_adjustment[batch], iter + 1) < iter + 1) {
      const uint32_t old_counter = balancing_counter_vec[batch];
      uint32_t new_counter       = old_counter + 1;
      if (old_counter >= balancing_pullback) {
        new_counter -= balancing_pullback;
        const uint32_t new_limit = n_iters_vec[batch] + 1;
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

// Layout B: the batch is blockIdx.x, the cluster tile is blockIdx.y.
template <uint32_t BlockDimY,
          typename T,
          typename MathT,
          typename IdxT,
          typename LabelT,
          typename CounterT>
__launch_bounds__((raft::WarpSize * BlockDimY)) RAFT_KERNEL
  adjust_centers_random_donor_batched_batch_x_kernel(MathT* centers,
                                                     IdxT n_batches,
                                                     IdxT n_clusters,
                                                     IdxT dim,
                                                     const T* dataset,
                                                     IdxT n_rows,
                                                     const LabelT* labels,
                                                     const CounterT* cluster_sizes,
                                                     MathT lower_threshold,
                                                     IdxT average,
                                                     MathT centroid_offset,
                                                     IdxT seed,
                                                     IdxT stride,
                                                     uint32_t iter,
                                                     uint32_t balancing_pullback,
                                                     uint32_t* n_iters_vec,
                                                     uint32_t* balancing_counter_vec,
                                                     uint32_t* most_recent_adjustment,
                                                     uint32_t* max_iters)
{
  IdxT batch            = blockIdx.x;
  IdxT receiver_cluster = threadIdx.y + BlockDimY * static_cast<IdxT>(blockIdx.y);
  adjust_centers_receiver_warp(batch,
                               receiver_cluster,
                               centers,
                               n_clusters,
                               dim,
                               dataset,
                               n_rows,
                               labels,
                               cluster_sizes,
                               lower_threshold,
                               average,
                               centroid_offset,
                               seed,
                               stride,
                               iter,
                               balancing_pullback,
                               n_iters_vec,
                               balancing_counter_vec,
                               most_recent_adjustment,
                               max_iters);
}

// Layout C: the cluster tile is blockIdx.x; the batches are blockIdx.y, blockIdx.y + gridDim.y, ...
template <uint32_t BlockDimY,
          typename T,
          typename MathT,
          typename IdxT,
          typename LabelT,
          typename CounterT>
__launch_bounds__((raft::WarpSize * BlockDimY)) RAFT_KERNEL
  adjust_centers_random_donor_batched_stride_kernel(MathT* centers,
                                                    IdxT n_batches,
                                                    IdxT n_clusters,
                                                    IdxT dim,
                                                    const T* dataset,
                                                    IdxT n_rows,
                                                    const LabelT* labels,
                                                    const CounterT* cluster_sizes,
                                                    MathT lower_threshold,
                                                    IdxT average,
                                                    MathT centroid_offset,
                                                    IdxT seed,
                                                    IdxT stride,
                                                    uint32_t iter,
                                                    uint32_t balancing_pullback,
                                                    uint32_t* n_iters_vec,
                                                    uint32_t* balancing_counter_vec,
                                                    uint32_t* most_recent_adjustment,
                                                    uint32_t* max_iters)
{
  IdxT receiver_cluster = threadIdx.y + BlockDimY * static_cast<IdxT>(blockIdx.x);
  for (IdxT batch = blockIdx.y; batch < n_batches; batch += gridDim.y) {
    adjust_centers_receiver_warp(batch,
                                 receiver_cluster,
                                 centers,
                                 n_clusters,
                                 dim,
                                 dataset,
                                 n_rows,
                                 labels,
                                 cluster_sizes,
                                 lower_threshold,
                                 average,
                                 centroid_offset,
                                 seed,
                                 stride,
                                 iter,
                                 balancing_pullback,
                                 n_iters_vec,
                                 balancing_counter_vec,
                                 most_recent_adjustment,
                                 max_iters);
  }
}

/**
 * Batched version of adjust_centers (origin: kmeans_balanced.cuh:968) for `n_batches` independent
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
                            uint32_t* max_iters,
                            adjust_layout layout = adjust_layout::cluster_x)  // EXPERIMENT, see above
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
  // a grid is limited to 65535, so a group of problems (see top_1_nn_unfused_batched) must not be larger.
  const auto n_tiles = static_cast<unsigned int>(
    raft::ceildiv(n_clusters, static_cast<IdxT>(kBlockDimY)));  // blocks over the clusters
  // The same arguments for every layout; only the kernel and the grid differ.
  auto launch = [&](auto kernel, dim3 grid_dim) {
    kernel<<<grid_dim, block_dim, 0, stream.get()>>>(centers,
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
  };
  switch (layout) {
    case adjust_layout::cluster_x:
      RAFT_EXPECTS(n_batches <= 65535,
                   "adjust_centers_batched: n_batches is limited by the grid y extent");
      launch(adjust_centers_random_donor_batched_kernel<kBlockDimY, T, MathT, IdxT, LabelT, CounterT>,
             dim3(n_tiles, static_cast<unsigned int>(n_batches), 1));
      break;
    case adjust_layout::batch_x:
      RAFT_EXPECTS(n_batches <= 2147483647, "adjust_centers_batched: n_batches is limited by grid x");
      launch(
        adjust_centers_random_donor_batched_batch_x_kernel<kBlockDimY, T, MathT, IdxT, LabelT, CounterT>,
        dim3(static_cast<unsigned int>(n_batches), n_tiles, 1));
      break;
    case adjust_layout::batch_stride:
      launch(
        adjust_centers_random_donor_batched_stride_kernel<kBlockDimY, T, MathT, IdxT, LabelT, CounterT>,
        dim3(n_tiles, static_cast<unsigned int>(std::min<IdxT>(n_batches, 65535)), 1));
      break;
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/**
 * Batched version of balancing_em_iters (origin: kmeans_balanced.cuh:1133; the single-problem copy
 * is balancing_em_iters_old) for `n_batches` independent problems at once. Every iteration is:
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
                                const MathT* dataset_norm,
                                MathT* centers,
                                LabelT* labels,
                                CounterT* cluster_sizes,
                                uint32_t balancing_pullback,
                                MappingOpT mapping_op,
                                rmm::device_async_resource_ref device_memory,
                                bool adjust_enabled = true)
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
    if (iter > 0 && adjust_enabled) { RAFT_CUDA_TRY(cudaEventSynchronize(host.copy_done)); }
    if (iter >= *host.max_iters_host) { break; }

    // Balancing step (but not on the first iteration)
    if (iter > 0 && adjust_enabled) {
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
                    dataset_norm,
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
  em_iteration_counts.push_back(*host.max_iters_host);  // the loop stopped at the largest limit
}

/**
 * Batched version of cuvs::cluster::kmeans_balanced::helpers::build_clusters (origin:
 * kmeans_balanced_build_clusters_impl.cuh:44, which calls detail::build_clusters in
 * kmeans_balanced.cuh; re-check line numbers). It clusters `n_batches` independent problems at
 * once, where n_batches is the first extent of every argument. The library function takes one
 * problem; here every argument gets a leading batch dimension:
 *   X             [n_batches, n_rows, dim]
 *   centroids     [n_batches, n_clusters, dim]      (output)
 *   labels        [n_batches, n_rows]               (output)
 *   cluster_sizes [n_batches, n_clusters]           (output)
 *   X_norm        [n_batches, n_rows]               (optional)
 * Problem b is X[b], centroids[b], labels[b], cluster_sizes[b], all contiguous.
 *
 * STEPS 0 (unpack and check shapes), 1 (initialize the labels), 2 (centers and sizes matching those
 * labels) and 2b (one predict) match STEPS 0 to 2b of build_clusters_old. STEP 3 (the EM loop,
 * balancing_em_iters_batched) runs only with PQ_EXP_RUN_EM=1, like in build_clusters_old, and then
 * STEP 2b is skipped (the first iteration of the loop starts with the same predict);
 * PQ_EXP_BALANCE=off skips the rebalancing there too.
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
  MappingOpT mapping_op,
  std::optional<raft::device_matrix_view<const MathT, IdxT>> X_norm = std::nullopt)
{
  // STEP 0: unpack the views and check shapes (compare with STEP 0 of build_clusters_old)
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
  RAFT_EXPECTS(!X_norm.has_value() ||
                 (X_norm->extent(0) == n_batches && X_norm->extent(1) == n_rows),
               "Number of rows in dataset and norms are different");
  RAFT_EXPECTS(n_clusters == cluster_sizes.extent(1),
               "Number of rows in centroids and cluster_sizes are different");

  // STEP 1: "randomly" initialize labels: labels[b][i] = i % n_clusters for every problem b.
  // `labels` is [n_batches, n_rows] contiguous, so view it as one flat vector; position i of that
  // vector is row i % n_rows of problem i / n_rows. The ops are applied right to left:
  // label = cast<LabelT>((i % n_rows) % n_clusters). Compare with build_clusters_old, which has
  // the same chain without the first `% n_rows` (a single problem, so i is already the row).
  auto labels_view =
    raft::make_device_vector_view<LabelT, IdxT>(labels.data_handle(), n_batches * n_rows);
  raft::linalg::map_offset(
    handle,
    labels_view,
    raft::compose_op(raft::cast_op<LabelT>(),
                     raft::mod_const_op<IdxT>(n_clusters),
                     raft::mod_const_op<IdxT>(n_rows)));

  // STEP 2: update centers to match the initialized labels (compare with STEP 2 of build_clusters_old)
  rmm::device_async_resource_ref device_memory = raft::resource::get_workspace_resource_ref(handle);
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

  // STEP 2a: the squared norms of the points, [n_batches, n_rows]. The points do not change between
  // EM iterations, so they are computed once, here, and passed to predict_batched (the library's
  // predict recomputes them on every call, in cur_dataset_norm, unless the caller supplies them).
  // This will move together with the EM loop. The rows of all problems are contiguous, so one call
  // on [n_batches * n_rows, dim] covers all of them. It is compute_norm (kmeans_balanced.cuh:482)
  // for float data with the identity fin_op. PQ passes no X_norm, so it is always computed.
  auto stream = raft::resource::get_cuda_stream(handle);
  rmm::device_uvector<MathT> dataset_norm(size_t(n_batches) * size_t(n_rows), stream, device_memory);
  raft::linalg::norm<raft::linalg::L2Norm, raft::Apply::ALONG_ROWS>(
    handle,
    raft::make_device_matrix_view<const MathT, IdxT, raft::row_major>(
      X.data_handle(), n_batches * n_rows, dim),
    raft::make_device_vector_view<MathT, IdxT>(dataset_norm.data(), n_batches * n_rows),
    raft::identity_op{});

  // PQ_EXP_RUN_EM=1 runs the EM loop (STEP 3), as in build_clusters_old; by default it is off, so the
  // step-by-step comparison against build_clusters_old (the BuildClusters test) keeps working.
  const char* run_em = std::getenv("PQ_EXP_RUN_EM");
  const bool em_on   = run_em != nullptr && std::string(run_em) == "1";

  // STEP 2b: predict (compare with STEP 2b of build_clusters_old): relabel every row with its
  // nearest center. It overwrites `labels`; the centers and sizes are not touched. Skipped when the
  // EM loop runs (its first iteration starts with the same predict).
  if (!em_on) {
    predict_batched(handle,
                    params,
                    n_batches,
                    centroids.data_handle(),
                    n_clusters,
                    dim,
                    X.data_handle(),
                    dataset_norm.data(),
                    n_rows,
                    labels.data_handle(),
                    device_memory);
  }

  // STEP 3: run EM (detail::build_clusters). With PQ_EXP_BALANCE=off the rebalancing step is skipped
  // completely, as in build_clusters_old.
  if (em_on) {
    const char* balance_env   = std::getenv("PQ_EXP_BALANCE");
    const bool adjust_enabled = !(balance_env != nullptr && std::string(balance_env) == "off");
    balancing_em_iters_batched(handle,
                               params,
                               params.n_iters,
                               n_batches,
                               n_rows,
                               n_clusters,
                               dim,
                               X.data_handle(),
                               dataset_norm.data(),
                               centroids.data_handle(),
                               labels.data_handle(),
                               cluster_sizes.data_handle(),
                               2,
                               mapping_op,
                               device_memory,
                               adjust_enabled);
  }
}

/**
 * The residuals of all the subspaces at once: the batched version of the first half of the loop body
 * of train_per_subset (ivf_pq_build.cuh:346-375). For subspace j, training row r and position pos:
 *   sub_trainset[j][r][pos] = (rotation_matrix * trainset[r])[j * pq_len + pos]
 *                             - centers_rot[labels[r]][j * pq_len + pos]
 * with pq_len = rot_dim / pq_dim. Layout: sub_trainset is [pq_dim, pq_n_rows, pq_len], row-major,
 * so subspace j is the contiguous block [pq_n_rows, pq_len] (what the k-means of subspace j reads).
 *   trainset         [pq_n_rows, dim]   only the first pq_n_rows rows are read
 *   labels           [pq_n_rows]        the coarse cluster of each row
 *   rotation_matrix  [rot_dim, dim]
 *   centers_rot      [n_lists, rot_dim]
 *   sub_trainset     [pq_dim, pq_n_rows, pq_len]   (output)
 */
inline void residuals_batched(const raft::resources& handle,
                              const float* trainset,
                              const uint32_t* labels,
                              const float* rotation_matrix,
                              const float* centers_rot,
                              int64_t pq_n_rows,
                              int64_t dim,
                              int64_t rot_dim,
                              int64_t pq_dim,
                              float* sub_trainset)
{
  auto stream          = raft::resource::get_cuda_stream(handle);
  const int64_t pq_len = rot_dim / pq_dim;

  // Fill: sub_trainset[subspace, row, pos] = centers_rot[labels[row], subspace * pq_len + pos].
  // One launch over the whole array; the flat index i is split into (subspace, row, pos).
  const size_t rot_dim_sz   = rot_dim;
  const size_t pq_len_sz    = pq_len;
  const size_t pq_n_rows_sz = pq_n_rows;
  auto sub_trainset_flat =
    raft::make_device_vector_view<float, int64_t>(sub_trainset, pq_dim * pq_n_rows * pq_len);
  raft::linalg::map_offset(
    handle,
    sub_trainset_flat,
    [centers_rot, labels, rot_dim_sz, pq_len_sz, pq_n_rows_sz] __device__(size_t i) {
      size_t pos      = i % pq_len_sz;                    // number inside the subspace (0..pq_len)
      size_t row      = (i / pq_len_sz) % pq_n_rows_sz;   // training row
      size_t subspace = i / (pq_len_sz * pq_n_rows_sz);   // which subspace (0..pq_dim)
      return centers_rot[size_t(labels[row]) * rot_dim_sz + subspace * pq_len_sz + pos];
    });

  // sub_trainset[j] = rotation_block_j * trainset^T - (what the fill put there), as one batched
  // gemm with batch = pq_dim. Block j of the rotation matrix starts dim * pq_len floats after
  // block j-1; every batch reads the same trainset (stride 0); output blocks are
  // pq_n_rows * pq_len floats apart.
  float alpha           = 1.0;
  float beta            = -1.0;
  cublasStatus_t status = raft::linalg::detail::cublasgemmStridedBatched<float>(
    raft::resource::get_cublas_handle(handle),
    CUBLAS_OP_T,
    CUBLAS_OP_N,
    int(pq_len),
    int(pq_n_rows),
    int(dim),
    &alpha,
    rotation_matrix,
    int(dim),
    dim * pq_len,
    trainset,
    int(dim),
    int64_t(0),
    &beta,
    sub_trainset,
    int(pq_len),
    pq_n_rows * pq_len,
    int(pq_dim),
    stream.get());
  RAFT_EXPECTS(status == CUBLAS_STATUS_SUCCESS, "strided batched gemm failed");
}

/**
 * 3D layout: sub_trainset is [pq_dim, pq_n_rows, pq_len], row-major. Subspace j is the contiguous
 * block [pq_n_rows, pq_len] starting at sub_trainset[j * pq_n_rows * pq_len].
 */
template <typename IdxT>
void train_per_subset_batched_3d(raft::resources const& handle,
                                 owning_impl<IdxT>* impl,
                                 size_t n_rows,
                                 const float* trainset,   // [n_rows, dim]
                                 const uint32_t* labels,  // [n_rows]
                                 uint32_t kmeans_n_iters,
                                 uint32_t max_train_points_per_pq_code)
{
  auto stream        = raft::resource::get_cuda_stream(handle);
  auto device_memory = raft::resource::get_workspace_resource_ref(handle);

  rmm::device_uvector<float> pq_centers_tmp(impl->pq_centers().size(), stream, device_memory);
  // Subsampling the train set for codebook generation based on max_train_points_per_pq_code.
  size_t big_enough = max_train_points_per_pq_code * size_t(impl->pq_book_size());
  auto pq_n_rows    = uint32_t(std::min(big_enough, n_rows));
  // The residuals of all subspaces at once: [pq_dim, pq_n_rows, pq_len]. Same number of floats as
  // [pq_n_rows, rot_dim] because rot_dim == pq_dim * pq_len.
  rmm::device_uvector<float> sub_trainset(
    pq_n_rows * size_t(impl->rot_dim()), stream, device_memory);
  // One codeword label per (subspace, training row): [pq_dim, pq_n_rows] (was [pq_n_rows]).
  rmm::device_uvector<uint32_t> sub_labels(
    size_t(impl->pq_dim()) * pq_n_rows, stream, device_memory);

  // One size per (subspace, codeword): [pq_dim, pq_book_size] (was [pq_book_size]).
  rmm::device_uvector<uint32_t> pq_cluster_sizes(
    size_t(impl->pq_dim()) * impl->pq_book_size(), stream, device_memory);

  {
    raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> residuals_scope(
      "ivf_pq::build::batched");
    gpu_timer timer;
    timer.start(stream.get());
    residuals_batched(handle,
                      trainset,
                      labels,
                      impl->rotation_matrix().data_handle(),
                      impl->centers_rot().data_handle(),
                      pq_n_rows,
                      impl->dim(),
                      impl->rot_dim(),
                      impl->pq_dim(),
                      sub_trainset.data());
    float ms = timer.stop(stream.get());
    std::printf("[timing] residuals 3d: %.3f ms\n", ms);
  }

  // All the subspaces are trained in one go. The one buffer that does not fit when there are many
  // subspaces, the table of dot products of the predict step, is handled inside predict_batched
  // (top_1_nn_unfused_batched works on groups of subspaces); the other stages take all of them.
  // Ask a colleague why calc_minibatch_size caps one predict call at 512 MiB.
  //
  // Train the PQ codebooks of ALL subspaces at once. Every buffer holds the subspaces one after
  // the other, so each view has the subspace as its first dimension (the old loop made one 2D/1D
  // view per subspace j; compare with the views in train_per_subset_old).
  const int64_t n_batches = impl->pq_dim();
  auto sub_trainset_view =
    raft::make_mdspan<const float, internal_extents_t, raft::row_major, false, true>(
      sub_trainset.data(), raft::make_extents<internal_extents_t>(n_batches, pq_n_rows, impl->pq_len()));
  auto centers_tmp_view =
    raft::make_mdspan<float, internal_extents_t, raft::row_major, false, true>(
      pq_centers_tmp.data(),
      raft::make_extents<internal_extents_t>(n_batches, impl->pq_book_size(), impl->pq_len()));
  auto sub_labels_view = raft::make_device_matrix_view<uint32_t, internal_extents_t>(
    sub_labels.data(), n_batches, pq_n_rows);
  auto cluster_sizes_view = raft::make_device_matrix_view<uint32_t, internal_extents_t>(
    pq_cluster_sizes.data(), n_batches, impl->pq_book_size());
  cuvs::cluster::kmeans::balanced_params kmeans_params;
  kmeans_params.n_iters = kmeans_n_iters;
  kmeans_params.metric  = cuvs::distance::DistanceType::L2Expanded;
  // Preserve the historical donor selection behavior for IVF-PQ recall stability.
  kmeans_params.donor_selection         = cuvs::cluster::kmeans::balanced_donor_selection::Random;
  kmeans_params.balance_lower_tolerance = 0.25f;
  kmeans_params.balance_upper_tolerance = 4.0f;
  kmeans_params.centroid_offset         = 0.05f;
  RAFT_LOG_DEBUG("tolerance: %f, %f, centroid_offset: %f",
                 kmeans_params.balance_lower_tolerance,
                 kmeans_params.balance_upper_tolerance,
                 kmeans_params.centroid_offset);
  build_clusters_batched(handle,
                         kmeans_params,
                         sub_trainset_view,
                         centers_tmp_view,
                         sub_labels_view,
                         cluster_sizes_view,
                         utils::mapping<float>{});

  // Hand the trained codebooks to the index (the same last step as the library's train_per_subset
  // and as train_per_subset_old), so that the index can be searched. pq_centers_tmp is
  // [pq_dim, book_size, pq_len], the layout that function expects (what the old loop produced,
  // subspace by subspace). The codebooks are only trained when the EM loop runs (PQ_EXP_RUN_EM=1):
  // without it build_clusters_batched stops after the first predict.
  transpose_pq_centers(handle, impl, pq_centers_tmp.data());
}

}  // namespace cuvs::neighbors::ivf_pq::detail
