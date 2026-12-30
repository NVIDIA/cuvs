/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../cuvs_test_helpers.hpp"
#include "../neighbors/reachability_test_helper.hpp"

#include <cuvs/distance/distance.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/handle.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/itertools.hpp>
#include <rmm/device_uvector.hpp>

#include <gtest/gtest.h>
#include <test_utils.h>

#include <cstdint>
#include <vector>

namespace cuvs {

struct ConnectKNNInputs {
  int n_rows;
  int dim;
  int n_clusters;
  int k;
  cuvs::distance::DistanceType metric;
  bool mutual_reach;
};

template <typename T>
class ConnectKNNTest : public ::testing::TestWithParam<ConnectKNNInputs> {
 public:
  ConnectKNNTest()
    : stream(handle.get_stream().get()),
      ps(::testing::TestWithParam<ConnectKNNInputs>::GetParam()),
      database(0, stream)
  {
  }

  void basicTest()
  {
    int queries_size = ps.n_rows * ps.k;
    rmm::device_uvector<T> dists(queries_size, stream);
    rmm::device_uvector<int64_t> inds(queries_size, stream);
    cuvs::test_helpers::naive_knn<T, T, int64_t>(handle,
                                                 dists.data(),
                                                 inds.data(),
                                                 database.data(),
                                                 database.data(),
                                                 ps.n_rows,
                                                 ps.n_rows,
                                                 ps.dim,
                                                 ps.k,
                                                 ps.metric);

    rmm::device_uvector<int64_t> coo_rows(queries_size, stream);
    cuvs::test_helpers::fill_div_sequence<int64_t>(
      coo_rows.data(), static_cast<std::size_t>(queries_size), static_cast<int64_t>(ps.k), stream);

    auto database_h = raft::make_host_matrix<T, int64_t>(ps.n_rows, ps.dim);
    raft::update_host(database_h.data_handle(), database.data(), ps.n_rows * ps.dim, stream);
    raft::resource::sync_stream(handle);

    int n_components = cuvs::test_helpers::connect_knn_host_graph_n_components(
      handle,
      database.data(),
      raft::make_const_mdspan(database_h.view()),
      dists.data(),
      inds.data(),
      coo_rows.data(),
      static_cast<int64_t>(ps.n_rows),
      static_cast<int64_t>(ps.dim),
      static_cast<int64_t>(ps.k),
      ps.metric,
      ps.mutual_reach);

    ASSERT_TRUE(n_components == 1);
  }

  void SetUp() override
  {
    database.resize(((size_t)ps.n_rows) * ps.dim, stream);
    auto labels = raft::make_device_vector<int64_t, int64_t>(handle, ps.n_rows);
    cuvs::test_helpers::make_blobs<T, int64_t>(handle,
                                               database.data(),
                                               labels.data_handle(),
                                               static_cast<int64_t>(ps.n_rows),
                                               static_cast<int64_t>(ps.dim),
                                               static_cast<int64_t>(ps.n_clusters),
                                               T(1.0),
                                               true,
                                               T(-10.0),
                                               T(10.0),
                                               0ULL);
    raft::resource::sync_stream(handle);
  }

 protected:
  raft::handle_t handle;
  cudaStream_t stream;
  ConnectKNNInputs ps;
  rmm::device_uvector<T> database;
};

const std::vector<ConnectKNNInputs> inputs = raft::util::itertools::product<ConnectKNNInputs>(
  {5000, 7151},                                    // n_rows
  {64, 137},                                       // dim
  {5, 10},                                         // n_clusters of make_blobs data
  {16},                                            // k
  {cuvs::distance::DistanceType::L2SqrtExpanded},  // metric
  {true, false});                                  // mutual_reach

typedef ConnectKNNTest<float> ConnectKNNTestF;
TEST_P(ConnectKNNTestF, ConnectKNN) { this->basicTest(); }

INSTANTIATE_TEST_CASE_P(ConnectKNNTests, ConnectKNNTestF, ::testing::ValuesIn(inputs));

}  // end namespace cuvs
