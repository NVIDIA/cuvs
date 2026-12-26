/*
 * SPDX-FileCopyrightText: Copyright (c) 2018-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../test_utils.cuh"

#include <cuvs/distance/distance.hpp>   // cuvs::distance::DistanceType
#include <raft/core/device_mdspan.hpp>  //raft::make_device_matrix_view
#include <raft/core/nvtx.hpp>           // raft::core::nvtx::range
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>  // raft::resources

#include <rmm/device_uvector.hpp>  // rmm::device_uvector

#include <gtest/gtest.h>

#include <array>
#include <cstdint>

namespace cuvs {
namespace distance {

template <typename DataType, typename OutputType = DataType>
void naiveDistance(OutputType* dist,
                   const DataType* x,
                   const DataType* y,
                   std::int64_t m,
                   std::int64_t n,
                   std::int64_t k,
                   cuvs::distance::DistanceType type,
                   bool isRowMajor,
                   OutputType metric_arg = 2.0f,
                   cudaStream_t stream   = 0);

template <typename DataType>
void fillDistanceInputs(raft::resources const& handle,
                        unsigned long long int seed,
                        cuvs::distance::DistanceType distanceType,
                        DataType* x,
                        std::int64_t x_len,
                        DataType* y        = nullptr,
                        std::int64_t y_len = 0);

template <typename DataType, typename OutputType = DataType>
struct DistanceInputs {
  OutputType tolerance;
  std::int64_t m, n, k;
  bool isRowMajor;
  unsigned long long int seed;
  OutputType metric_arg = 2.0f;
};

template <typename DataType>
::std::ostream& operator<<(::std::ostream& os, const DistanceInputs<DataType>& dims)
{
  return os;
}

// TODO: Remove when mdspan-based raft::runtime::distance::pairwise_distance is
// implemented.
//
// Context:
// https://github.com/NVIDIA/raft/issues/1338
template <typename layout>
constexpr bool layout_to_row_major();

template <>
constexpr bool layout_to_row_major<raft::layout_c_contiguous>()
{
  return true;
}
template <>
constexpr bool layout_to_row_major<raft::layout_f_contiguous>()
{
  return false;
}

template <cuvs::distance::DistanceType distanceType,
          typename DataType,
          typename Layout,
          typename OutputType = float>
void distanceLauncher(raft::resources const& handle,
                      DataType* x,
                      DataType* y,
                      OutputType* dist,
                      OutputType* dist2,
                      std::int64_t m,
                      std::int64_t n,
                      std::int64_t k,
                      DistanceInputs<OutputType>& params,
                      OutputType threshold,
                      OutputType metric_arg = 2.0f)
{
  // Create device matrix views for the input and output data
  auto x_v    = raft::make_device_matrix_view<DataType, std::int64_t, Layout>(x, m, k);
  auto y_v    = raft::make_device_matrix_view<DataType, std::int64_t, Layout>(y, n, k);
  auto dist_v = raft::make_device_matrix_view<OutputType, std::int64_t, Layout>(dist, m, n);

  // Explicitly instantiate the template function
  cuvs::distance::pairwise_distance(handle, x_v, y_v, dist_v, distanceType, metric_arg);
}

template <cuvs::distance::DistanceType distanceType,
          typename DataType,
          typename OutputType = DataType>
class DistanceTest : public ::testing::TestWithParam<DistanceInputs<DataType, OutputType>> {
 public:
  DistanceTest()
    : params(::testing::TestWithParam<DistanceInputs<OutputType>>::GetParam()),
      stream(raft::resource::get_cuda_stream(handle).get()),
      x(params.m * params.k, stream),
      y(params.n * params.k, stream),
      dist_ref(params.m * params.n, stream),
      dist(params.m * params.n, stream),
      dist2(params.m * params.n, stream)
  {
  }

  void SetUp() override
  {
    auto testInfo = testing::UnitTest::GetInstance()->current_test_info();
    raft::common::nvtx::range fun_scope(
      "test::%s/%s", testInfo->test_suite_name(), testInfo->name());

    std::int64_t m        = params.m;
    std::int64_t n        = params.n;
    std::int64_t k        = params.k;
    OutputType metric_arg = params.metric_arg;
    bool isRowMajor       = params.isRowMajor;
    fillDistanceInputs(handle, params.seed, distanceType, x.data(), m * k, y.data(), n * k);
    naiveDistance(
      dist_ref.data(), x.data(), y.data(), m, n, k, distanceType, isRowMajor, metric_arg, stream);

    OutputType threshold = -10000.f;

    if (isRowMajor) {
      distanceLauncher<distanceType, DataType, raft::layout_c_contiguous, OutputType>(handle,
                                                                                      x.data(),
                                                                                      y.data(),
                                                                                      dist.data(),
                                                                                      dist2.data(),
                                                                                      m,
                                                                                      n,
                                                                                      k,
                                                                                      params,
                                                                                      threshold,
                                                                                      metric_arg);

    } else {
      distanceLauncher<distanceType, DataType, raft::layout_f_contiguous, OutputType>(handle,
                                                                                      x.data(),
                                                                                      y.data(),
                                                                                      dist.data(),
                                                                                      dist2.data(),
                                                                                      m,
                                                                                      n,
                                                                                      k,
                                                                                      params,
                                                                                      threshold,
                                                                                      metric_arg);
    }
    raft::resource::sync_stream(handle, stream);
  }

 protected:
  raft::resources handle;
  cudaStream_t stream;

  DistanceInputs<OutputType> params;
  rmm::device_uvector<DataType> x, y;
  rmm::device_uvector<OutputType> dist_ref, dist, dist2;
};

/*
 * This test suite verifies the path when X and Y are same buffer,
 * distance metrics which requires norms like L2 expanded/cosine/correlation
 * takes a more optimal path in such case to skip norm calculation for Y buffer.
 * It may happen that though both X and Y are same buffer but user passes
 * different dimensions for them like in case of tiled_brute_force_knn.
 */
template <cuvs::distance::DistanceType distanceType,
          typename DataType,
          typename OutputType = DataType>
class DistanceTestSameBuffer
  : public ::testing::TestWithParam<DistanceInputs<DataType, OutputType>> {
 public:
  using dev_vector = rmm::device_uvector<OutputType>;
  DistanceTestSameBuffer()
    : params(::testing::TestWithParam<DistanceInputs<OutputType>>::GetParam()),
      stream(raft::resource::get_cuda_stream(handle).get()),
      x(params.m * params.k, stream),
      dist_ref({dev_vector(params.m * params.m, stream), dev_vector(params.m * params.m, stream)}),
      dist({dev_vector(params.m * params.m, stream), dev_vector(params.m * params.m, stream)}),
      dist2({dev_vector(params.m * params.m, stream), dev_vector(params.m * params.m, stream)})
  {
  }

  void SetUp() override
  {
    auto testInfo = testing::UnitTest::GetInstance()->current_test_info();
    raft::common::nvtx::range fun_scope(
      "test::%s/%s", testInfo->test_suite_name(), testInfo->name());

    std::int64_t m        = params.m;
    std::int64_t n        = params.m;
    std::int64_t k        = params.k;
    OutputType metric_arg = params.metric_arg;
    bool isRowMajor       = params.isRowMajor;
    fillDistanceInputs(handle, params.seed, distanceType, x.data(), m * k);

    for (std::int64_t i = 0; i < 2; i++) {
      // both X and Y are same buffer but when i = 1
      // different dimensions for x & y is passed.
      m = m / (i + 1);
      naiveDistance(dist_ref[i].data(),
                    x.data(),
                    x.data(),
                    m,
                    n,
                    k,
                    distanceType,
                    isRowMajor,
                    metric_arg,
                    stream);

      OutputType threshold = -10000.f;

      if (isRowMajor) {
        distanceLauncher<distanceType, DataType, raft::layout_c_contiguous, OutputType>(
          handle,
          x.data(),
          x.data(),
          dist[i].data(),
          dist2[i].data(),
          m,
          n,
          k,
          params,
          threshold,
          metric_arg);

      } else {
        distanceLauncher<distanceType, DataType, raft::layout_f_contiguous, OutputType>(
          handle,
          x.data(),
          x.data(),
          dist[i].data(),
          dist2[i].data(),
          m,
          n,
          k,
          params,
          threshold,
          metric_arg);
      }
    }
    raft::resource::sync_stream(handle, stream);
  }

 protected:
  raft::resources handle;
  cudaStream_t stream;

  DistanceInputs<OutputType> params;
  rmm::device_uvector<DataType> x;
  static const std::int64_t N = 2;
  std::array<dev_vector, N> dist_ref, dist, dist2;
};

template <cuvs::distance::DistanceType distanceType>
class BigMatrixDistanceTest : public ::testing::Test {
 public:
  BigMatrixDistanceTest()
    : x(m * k, raft::resource::get_cuda_stream(handle)),
      dist(std::size_t(m) * m, raft::resource::get_cuda_stream(handle)) {};
  void SetUp() override
  {
    auto testInfo = testing::UnitTest::GetInstance()->current_test_info();
    raft::common::nvtx::range fun_scope(
      "test::%s/%s", testInfo->test_suite_name(), testInfo->name());

    constexpr float metric_arg = 0.0f;
    auto x_v =
      raft::make_device_matrix_view<float, std::int64_t, raft::layout_c_contiguous>(x.data(), m, k);
    auto dist_v = raft::make_device_matrix_view<float, std::int64_t, raft::layout_c_contiguous>(
      dist.data(), m, n);

    cuvs::distance::pairwise_distance(handle, x_v, x_v, dist_v, distanceType, metric_arg);
    raft::resource::sync_stream(handle);
  }

 protected:
  raft::resources handle;
  std::int64_t m = 48000;
  std::int64_t n = 48000;
  std::int64_t k = 1;
  rmm::device_uvector<float> x, dist;
};
}  // end namespace distance
}  // namespace cuvs
