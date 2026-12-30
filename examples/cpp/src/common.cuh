/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/copy.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/util/cudart_utils.hpp>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

inline void generate_uniform(raft::device_resources const& dev_resources,
                             float* data_ptr,
                             size_t n_elements,
                             float low,
                             float high,
                             uint64_t seed = 1234ULL)
{
  std::mt19937_64 gen(seed);
  std::uniform_real_distribution<float> dist(low, high);
  std::vector<float> host_data(n_elements);
  for (size_t i = 0; i < n_elements; ++i) {
    host_data[i] = dist(gen);
  }
  raft::update_device(
    data_ptr, host_data.data(), n_elements, raft::resource::get_cuda_stream(dev_resources));
  raft::resource::sync_stream(dev_resources);
}

// Fill dataset and queries with synthetic data.
inline void generate_dataset(raft::device_resources const& dev_resources,
                             raft::device_matrix_view<float, int64_t> dataset,
                             raft::device_matrix_view<float, int64_t> queries)
{
  std::mt19937_64 gen(1234ULL);
  constexpr int64_t n_clusters = 5;
  int64_t n_rows               = dataset.extent(0);
  int64_t n_cols               = dataset.extent(1);

  std::uniform_real_distribution<float> center_dist(-10.0f, 10.0f);
  std::normal_distribution<float> noise_dist(0.0f, 1.0f);
  std::vector<float> centers(static_cast<size_t>(n_clusters * n_cols));
  for (auto& v : centers) {
    v = center_dist(gen);
  }

  std::vector<float> host_dataset(static_cast<size_t>(dataset.size()));
  for (int64_t i = 0; i < n_rows; ++i) {
    int64_t c = i % n_clusters;
    for (int64_t j = 0; j < n_cols; ++j) {
      host_dataset[static_cast<size_t>(i * n_cols + j)] =
        centers[static_cast<size_t>(c * n_cols + j)] + noise_dist(gen);
    }
  }

  std::uniform_real_distribution<float> query_dist(-1.0f, 1.0f);
  std::vector<float> host_queries(static_cast<size_t>(queries.size()));
  for (auto& v : host_queries) {
    v = query_dist(gen);
  }

  auto stream = raft::resource::get_cuda_stream(dev_resources);
  raft::update_device(dataset.data_handle(), host_dataset.data(), host_dataset.size(), stream);
  raft::update_device(queries.data_handle(), host_queries.data(), host_queries.size(), stream);
  raft::resource::sync_stream(dev_resources, stream);
}

// Copy the results to host and print a few samples
template <typename IdxT>
void print_results(raft::device_resources const& dev_resources,
                   raft::device_matrix_view<IdxT, int64_t> neighbors,
                   raft::device_matrix_view<float, int64_t> distances)
{
  int64_t topk        = neighbors.extent(1);
  auto neighbors_host = raft::make_host_matrix<IdxT, int64_t>(neighbors.extent(0), topk);
  auto distances_host = raft::make_host_matrix<float, int64_t>(distances.extent(0), topk);

  cudaStream_t stream = raft::resource::get_cuda_stream(dev_resources).get();

  raft::update_host(
    neighbors_host.data_handle(), neighbors.data_handle(), neighbors.size(), stream);
  raft::update_host(
    distances_host.data_handle(), distances.data_handle(), distances.size(), stream);

  // The calls to RAFT algorithms and raft::update_host are asynchronous.
  // We need to sync the stream before accessing the data.
  raft::resource::sync_stream(dev_resources, stream);

  for (int query_id = 0; query_id < 2; query_id++) {
    std::cout << "Query " << query_id << " neighbor indices: ";
    raft::print_host_vector("", &neighbors_host(query_id, 0), topk, std::cout);
    std::cout << "Query " << query_id << " neighbor distances: ";
    raft::print_host_vector("", &distances_host(query_id, 0), topk, std::cout);
  }
}

/** Subsample the dataset to create a training set*/
inline raft::device_matrix<float, int64_t> subsample(
  raft::device_resources const& dev_resources,
  raft::device_matrix_view<const float, int64_t> dataset,
  raft::device_vector_view<const int64_t, int64_t> data_indices,
  float fraction)
{
  int64_t n_samples = dataset.extent(0);
  int64_t n_dim     = dataset.extent(1);
  int64_t n_train   = n_samples * fraction;
  auto trainset     = raft::make_device_matrix<float, int64_t>(dev_resources, n_train, n_dim);

  auto stream = raft::resource::get_cuda_stream(dev_resources);
  std::vector<int64_t> host_indices(static_cast<size_t>(data_indices.size()));
  std::vector<float> host_dataset(static_cast<size_t>(dataset.size()));
  raft::update_host(host_indices.data(), data_indices.data_handle(), host_indices.size(), stream);
  raft::update_host(host_dataset.data(), dataset.data_handle(), host_dataset.size(), stream);
  raft::resource::sync_stream(dev_resources, stream);

  std::mt19937_64 rng(137ULL);
  std::shuffle(host_indices.begin(), host_indices.end(), rng);

  std::vector<float> host_trainset(static_cast<size_t>(n_train * n_dim));
  for (int64_t i = 0; i < n_train; ++i) {
    int64_t src_row = host_indices[static_cast<size_t>(i)];
    std::copy_n(host_dataset.data() + static_cast<size_t>(src_row * n_dim),
                static_cast<size_t>(n_dim),
                host_trainset.data() + static_cast<size_t>(i * n_dim));
  }

  raft::update_device(trainset.data_handle(), host_trainset.data(), host_trainset.size(), stream);
  raft::resource::sync_stream(dev_resources, stream);

  return trainset;
}

template <typename T, typename idxT>
raft::device_matrix<T, idxT> read_bin_dataset(raft::device_resources const& dev_resources,
                                              std::string fname,
                                              int max_N = INT_MAX)
{
  // Read datafile in
  std::ifstream datafile(fname, std::ifstream::binary);
  uint32_t N;
  uint32_t dim;
  datafile.read((char*)&N, sizeof(uint32_t));
  datafile.read((char*)&dim, sizeof(uint32_t));

  if (N > static_cast<uint32_t>(max_N)) N = static_cast<uint32_t>(max_N);
  printf("Read in file - N:%u, dim:%u\n", N, dim);
  std::vector<T> data;
  data.resize((size_t)N * (size_t)dim);
  datafile.read(reinterpret_cast<char*>(data.data()), (size_t)N * (size_t)dim * sizeof(T));
  datafile.close();

  auto dataset = raft::make_device_matrix<T, idxT>(dev_resources, N, dim);
  raft::update_device(dataset.data_handle(),
                      data.data(),
                      data.size(),
                      raft::resource::get_cuda_stream(dev_resources));
  raft::resource::sync_stream(dev_resources);

  return dataset;
}
