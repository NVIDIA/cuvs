/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuda.h>
#include <vector>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/handle.hpp>
#include <raft/random/rng.cuh>

#include "neighbors/ann_utils.cuh"
#include <cuvs/neighbors/ivf_pq.h>

extern "C" void run_ivf_pq(int64_t n_rows,
                           int64_t n_queries,
                           int64_t n_dim,
                           uint32_t n_neighbors,
                           float* index_data,
                           float* query_data,
                           float* distances_data,
                           int64_t* neighbors_data,
                           cuvsDistanceType metric,
                           size_t n_probes,
                           size_t n_lists);

extern "C" cuvsError_t run_ivf_pq_transform(int64_t n_rows,
                                            int64_t n_dim,
                                            int64_t pq_dim,
                                            uint32_t pq_bits,
                                            float* index_data,
                                            uint32_t* labels_data,
                                            uint8_t* codes_data,
                                            enum cuvsIvfPqEncodeBackend encode_backend);

template <typename T>
void generate_random_data(T* devPtr, size_t size)
{
  raft::handle_t handle;
  raft::random::RngState r(1234ULL);
  raft::random::uniform(handle, r, devPtr, size, T(0.1), T(2.0));
};

template <typename T, typename IdxT>
void recall_eval(T* query_data,
                 T* index_data,
                 IdxT* neighbors,
                 T* distances,
                 size_t n_queries,
                 size_t n_rows,
                 size_t n_dim,
                 size_t n_neighbors,
                 cuvsDistanceType metric,
                 size_t n_probes,
                 size_t n_lists)
{
  raft::handle_t handle;
  auto distances_ref = raft::make_device_matrix<T, IdxT>(handle, n_queries, n_neighbors);
  auto neighbors_ref = raft::make_device_matrix<IdxT, IdxT>(handle, n_queries, n_neighbors);
  cuvs::neighbors::naive_knn<T, T, IdxT>(
    handle,
    distances_ref.data_handle(),
    neighbors_ref.data_handle(),
    query_data,
    index_data,
    n_queries,
    n_rows,
    n_dim,
    n_neighbors,
    static_cast<cuvs::distance::DistanceType>((uint16_t)metric));

  size_t size = n_queries * n_neighbors;
  std::vector<IdxT> neighbors_h(size);
  std::vector<T> distances_h(size);
  std::vector<IdxT> neighbors_ref_h(size);
  std::vector<T> distances_ref_h(size);

  auto stream = raft::resource::get_cuda_stream(handle);
  raft::copy(neighbors_h.data(), neighbors, size, stream);
  raft::copy(distances_h.data(), distances, size, stream);
  raft::copy(neighbors_ref_h.data(), neighbors_ref.data_handle(), size, stream);
  raft::copy(distances_ref_h.data(), distances_ref.data_handle(), size, stream);

  // verify output
  double min_recall = static_cast<double>(n_probes) / static_cast<double>(n_lists);
  ASSERT_TRUE(cuvs::neighbors::eval_neighbours(neighbors_ref_h,
                                               neighbors_h,
                                               distances_ref_h,
                                               distances_h,
                                               n_queries,
                                               n_neighbors,
                                               0.001,
                                               min_recall));
};

TEST(IvfPqC, BuildSearch)
{
  int64_t n_rows       = 8096;
  int64_t n_queries    = 128;
  int64_t n_dim        = 32;
  uint32_t n_neighbors = 8;

  raft::handle_t handle;
  auto stream = raft::resource::get_cuda_stream(handle);

  cuvsDistanceType metric = L2Expanded;
  size_t n_probes         = 20;
  size_t n_lists          = 1024;

  rmm::device_uvector<float> index_data(n_rows * n_dim, stream);
  rmm::device_uvector<float> query_data(n_queries * n_dim, stream);
  rmm::device_uvector<int64_t> neighbors_data(n_queries * n_neighbors, stream);
  rmm::device_uvector<float> distances_data(n_queries * n_neighbors, stream);

  generate_random_data(index_data.data(), n_rows * n_dim);
  generate_random_data(query_data.data(), n_queries * n_dim);

  run_ivf_pq(n_rows,
             n_queries,
             n_dim,
             n_neighbors,
             index_data.data(),
             query_data.data(),
             distances_data.data(),
             neighbors_data.data(),
             metric,
             n_probes,
             n_lists);

  recall_eval(query_data.data(),
              index_data.data(),
              neighbors_data.data(),
              distances_data.data(),
              n_queries,
              n_rows,
              n_dim,
              n_neighbors,
              metric,
              n_probes,
              n_lists);
}

// Transforming with each PQ-encode backend gives the codes of the default one (all but a small
// fraction for the tensor core backends), and a backend the index cannot use fails the build.
TEST(IvfPqC, TransformEncodeBackend)
{
  int64_t n_rows  = 4096;
  int64_t n_dim   = 64;
  int64_t pq_dim  = 8;  // pq_len == 8, which every backend supports
  int64_t n_bytes = pq_dim;

  raft::handle_t handle;
  auto stream = raft::resource::get_cuda_stream(handle);
  int cc_major;
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0));

  rmm::device_uvector<float> index_data(n_rows * n_dim, stream);
  generate_random_data(index_data.data(), n_rows * n_dim);

  rmm::device_uvector<uint32_t> ref_labels(n_rows, stream);
  rmm::device_uvector<uint8_t> ref_codes(n_rows * n_bytes, stream);
  ASSERT_EQ(CUVS_SUCCESS,
            run_ivf_pq_transform(n_rows,
                                 n_dim,
                                 pq_dim,
                                 8,
                                 index_data.data(),
                                 ref_labels.data(),
                                 ref_codes.data(),
                                 CUVS_IVF_PQ_ENCODE_BACKEND_BASELINE));
  std::vector<uint8_t> h_ref_codes(n_rows * n_bytes);
  raft::copy(h_ref_codes.data(), ref_codes.data(), n_rows * n_bytes, stream);
  raft::resource::sync_stream(handle);

  if (cc_major >= 8) {
    for (auto backend : {CUVS_IVF_PQ_ENCODE_BACKEND_SIMT,
                         CUVS_IVF_PQ_ENCODE_BACKEND_TENSOR,
                         CUVS_IVF_PQ_ENCODE_BACKEND_TENSOR3}) {
      rmm::device_uvector<uint32_t> labels(n_rows, stream);
      rmm::device_uvector<uint8_t> codes(n_rows * n_bytes, stream);
      ASSERT_EQ(CUVS_SUCCESS,
                run_ivf_pq_transform(n_rows,
                                     n_dim,
                                     pq_dim,
                                     8,
                                     index_data.data(),
                                     labels.data(),
                                     codes.data(),
                                     backend));
      std::vector<uint8_t> h_codes(n_rows * n_bytes);
      raft::copy(h_codes.data(), codes.data(), n_rows * n_bytes, stream);
      raft::resource::sync_stream(handle);
      int64_t n_diff = 0;
      for (int64_t i = 0; i < n_rows * n_bytes; i++) {
        n_diff += h_codes[i] != h_ref_codes[i];
      }
      ASSERT_LE(n_diff, n_rows * n_bytes / 100) << "backend " << backend;
    }
  }

  // pq_bits != 8 is not supported by the alternative backends
  rmm::device_uvector<uint32_t> labels(n_rows, stream);
  rmm::device_uvector<uint8_t> codes(n_rows * n_bytes, stream);
  ASSERT_EQ(CUVS_ERROR,
            run_ivf_pq_transform(n_rows,
                                 n_dim,
                                 pq_dim,
                                 4,
                                 index_data.data(),
                                 labels.data(),
                                 codes.data(),
                                 CUVS_IVF_PQ_ENCODE_BACKEND_SIMT));
}
