/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/distance/distance.hpp>

#include "../silhouette_score_kernels.hpp"
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/cudart_utils.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include "../../core/detail/histogram_helpers.hpp"
#include <rmm/mr/per_device_resource.hpp>

namespace cuvs {
namespace stats {
namespace detail {

/**
 * @brief function to calculate the bincounts of number of samples in every label
 * @tparam DataT: type of the data samples
 * @tparam LabelT: type of the labels
 * @param labels: the pointer to the array containing labels for every data sample (1 x nRows)
 * @param binCountArray: pointer to the 1D array that contains the count of samples per cluster (1 x
 * nLabels)
 * @param nRows: number of data samples
 * @param nUniqueLabels: number of Labels
 * @param workspace: device buffer containing workspace memory
 * @param stream: the cuda stream where to launch this kernel
 */
template <typename DataT, typename LabelT>
void countLabels(const LabelT* labels,
                 DataT* binCountArray,
                 int nRows,
                 int nUniqueLabels,
                 rmm::device_uvector<char>& workspace,
                 cudaStream_t stream)
{
  cuvs::core::detail::histogram_even(stream,
                                     rmm::mr::get_current_device_resource_ref(),
                                     labels,
                                     binCountArray,
                                     nUniqueLabels,
                                     static_cast<int64_t>(nRows),
                                     &workspace);
}
/**
 * @brief main function that returns the average silhouette score for a given set of data and its
 * clusterings
 * @tparam DataT: type of the data samples
 * @tparam LabelT: type of the labels
 * @param X_in: pointer to the input Data samples array (nRows x nCols)
 * @param nRows: number of data samples
 * @param nCols: number of features
 * @param labels: the pointer to the array containing labels for every data sample (1 x nRows)
 * @param nLabels: number of Labels
 * @param silhouette_scorePerSample: pointer to the array that is optionally taken in as input and
 * is populated with the silhouette score for every sample (1 x nRows)
 * @param stream: the cuda stream where to launch this kernel
 * @param metric: the numerical value that maps to the type of distance metric to be used in the
 * calculations
 */
template <typename DataT, typename LabelT>
DataT silhouette_score(
  raft::resources const& handle,
  const DataT* X_in,
  int nRows,
  int nCols,
  const LabelT* labels,
  int nLabels,
  DataT* silhouette_scorePerSample,
  cudaStream_t stream,
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Unexpanded)
{
  RAFT_EXPECTS(nLabels >= 2 && nLabels <= (nRows - 1),
               "silhouette Score not defined for the given number of labels!");

  // compute the distance matrix
  rmm::device_uvector<DataT> distanceMatrix(static_cast<size_t>(nRows) * nRows, stream);
  rmm::device_uvector<char> workspace(1, stream);

  auto X_in_view = raft::make_device_matrix_view<const DataT, int64_t>(X_in, nRows, nCols);

  cuvs::distance::pairwise_distance(
    handle,
    X_in_view,
    X_in_view,
    raft::make_device_matrix_view<DataT, int64_t>(distanceMatrix.data(), nRows, nRows),
    metric);

  // deciding on the array of silhouette scores for each dataPoint
  rmm::device_uvector<DataT> silhouette_scoreSamples(0, stream);
  DataT* perSampleSilScore = nullptr;
  if (silhouette_scorePerSample == nullptr) {
    silhouette_scoreSamples.resize(nRows, stream);
    perSampleSilScore = silhouette_scoreSamples.data();
  } else {
    perSampleSilScore = silhouette_scorePerSample;
  }

  // getting the sample count per cluster
  rmm::device_uvector<DataT> binCountArray(nLabels, stream);
  countLabels(labels, binCountArray.data(), nRows, nLabels, workspace, stream);

  // calculating the sample-cluster-distance-sum-array
  rmm::device_uvector<DataT> sampleToClusterSumOfDistances(static_cast<size_t>(nRows) * nLabels,
                                                           stream);
  rmm::device_scalar<DataT> sum(stream);
  RAFT_CUDA_TRY(cudaMemsetAsync(sampleToClusterSumOfDistances.data(),
                                0,
                                sampleToClusterSumOfDistances.size() * sizeof(DataT),
                                stream));
  RAFT_CUDA_TRY(launch_cluster_sums(
    distanceMatrix.data(), labels, sampleToClusterSumOfDistances.data(), nRows, nLabels, stream));
  RAFT_CUDA_TRY(launch_scores(perSampleSilScore,
                              sampleToClusterSumOfDistances.data(),
                              labels,
                              binCountArray.data(),
                              nRows,
                              nLabels,
                              sum.data(),
                              stream));
  return sum.value(stream) / nRows;
}

};  // namespace detail
};  // namespace stats
};  // namespace cuvs
