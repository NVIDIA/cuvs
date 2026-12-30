/*
 * SPDX-FileCopyrightText: Copyright (c) 2018-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "test_utils.h"

#include <cuda_fp16.h>
#include <gtest/gtest.h>
#include <iostream>
#include <memory>
#include <raft/core/dry_run_resources.hpp>
#include <raft/core/memory_stats_resources.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>
#if defined(CUVS_TEST_HAS_DEVICE_OPS)
#include "cuvs_test_device_ops.hpp"
#include <rmm/device_scalar.hpp>
#elif defined(__CUDACC__)
#include <rmm/device_scalar.hpp>
#endif
#ifdef __CUDACC__
#include <cuda/iterator>
#include <raft/random/rng.cuh>
#include <raft/util/cuda_utils.cuh>
#include <rmm/exec_policy.hpp>
#include <thrust/for_each.h>
#endif

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace cuvs {

namespace detail {

#if !defined(CUVS_TEST_HAS_DEVICE_OPS) && defined(__CUDACC__)
template <typename T>
RAFT_KERNEL find_first_mismatch_approx_kernel(
  const T* expected, const T* actual, size_t size, T eps, unsigned long long* first_mismatch)
{
  const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + threadIdx.x;
       idx < size;
       idx += stride) {
    const T a     = expected[idx];
    const T b     = actual[idx];
    const T diff  = raft::abs(a - b);
    const T abs_a = raft::abs(a);
    const T abs_b = raft::abs(b);
    const T m     = abs_a < abs_b ? abs_b : abs_a;
    const T ratio = diff > eps ? diff / m : diff;
    if (!(ratio <= eps)) { atomicMin(first_mismatch, static_cast<unsigned long long>(idx)); }
  }
}
#endif

inline bool is_device_accessible_ptr(const void* ptr)
{
  cudaPointerAttributes attrs{};
  const cudaError_t err = cudaPointerGetAttributes(&attrs, ptr);
  if (err != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return attrs.type == cudaMemoryTypeDevice || attrs.type == cudaMemoryTypeManaged;
}

template <typename T>
bool try_find_first_mismatch_approx_gpu(const T* expected,
                                        const T* actual,
                                        size_t size,
                                        T eps,
                                        cudaStream_t stream,
                                        size_t& mismatch_idx,
                                        T& exp_val,
                                        T& act_val)
{
#if defined(CUVS_TEST_HAS_DEVICE_OPS) || defined(__CUDACC__)
  constexpr size_t kMinGpuElements = size_t{1} << 20;
  if (size < kMinGpuElements || !is_device_accessible_ptr(expected) ||
      !is_device_accessible_ptr(actual)) {
    return false;
  }

  static_assert(sizeof(unsigned long long) >= sizeof(size_t));
  const unsigned long long init_first = static_cast<unsigned long long>(size);
  rmm::device_scalar<unsigned long long> d_first(init_first, stream);
#if defined(CUVS_TEST_HAS_DEVICE_OPS)
  cuvs::test_helpers::find_first_mismatch_approx<T>(
    expected, actual, size, eps, d_first.data(), stream);
#else
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks =
    static_cast<unsigned int>(std::min<size_t>(raft::ceildiv<size_t>(size, kThreads), 65535));
  find_first_mismatch_approx_kernel<T>
    <<<blocks, kThreads, 0, stream>>>(expected, actual, size, eps, d_first.data());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
#endif

  unsigned long long h_first = 0;
  raft::update_host(&h_first, d_first.data(), 1, stream);
  RAFT_CUDA_TRY(cudaStreamSynchronize(stream));

  mismatch_idx = static_cast<size_t>(h_first);
  if (mismatch_idx < size) {
    raft::update_host(&exp_val, expected + mismatch_idx, 1, stream);
    raft::update_host(&act_val, actual + mismatch_idx, 1, stream);
    RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
  }
  return true;
#else
  (void)expected;
  (void)actual;
  (void)size;
  (void)eps;
  (void)stream;
  (void)mismatch_idx;
  (void)exp_val;
  (void)act_val;
  return false;
#endif
}

}  // namespace detail

/*
 * @brief Helper function to compare 2 device n-D arrays with custom comparison
 * @tparam T the data type of the arrays
 * @tparam L the comparator lambda or object function
 * @param expected expected value(s)
 * @param actual actual values
 * @param eq_compare the comparator
 * @param stream cuda stream
 * @return the testing assertion to be later used by ASSERT_TRUE/EXPECT_TRUE
 * @{
 */
template <typename T, typename L>
testing::AssertionResult devArrMatch(
  const T* expected, const T* actual, size_t size, L eq_compare, cudaStream_t stream = 0)
{
  if constexpr ((std::is_same_v<T, float> || std::is_same_v<T, double>) &&
                std::is_same_v<L, CompareApprox<T>>) {
    size_t mismatch_idx = size;
    T exp{};
    T act{};
    if (detail::try_find_first_mismatch_approx_gpu(
          expected, actual, size, eq_compare.tolerance(), stream, mismatch_idx, exp, act)) {
      if (mismatch_idx == size) { return testing::AssertionSuccess(); }
      return testing::AssertionFailure()
             << "actual=" << act << " != expected=" << exp << " @" << mismatch_idx;
    }
  }
  std::unique_ptr<T[]> exp_h(new T[size]);
  std::unique_ptr<T[]> act_h(new T[size]);
  raft::update_host<T>(exp_h.get(), expected, size, stream);
  raft::update_host<T>(act_h.get(), actual, size, stream);
  RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
  for (size_t i(0); i < size; ++i) {
    auto exp = exp_h.get()[i];
    auto act = act_h.get()[i];
    if (!eq_compare(exp, act)) {
      if constexpr (std::is_same_v<T, half>) {
        return testing::AssertionFailure()
               << "actual=" << float{act} << " != expected=" << float{exp} << " @" << i;
      } else {
        return testing::AssertionFailure()
               << "actual=" << act << " != expected=" << exp << " @" << i;
      }
    }
  }
  return testing::AssertionSuccess();
}

template <typename T, typename L>
testing::AssertionResult devArrMatch(
  T expected, const T* actual, size_t size, L eq_compare, cudaStream_t stream = 0)
{
  std::unique_ptr<T[]> act_h(new T[size]);
  raft::update_host<T>(act_h.get(), actual, size, stream);
  RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
  for (size_t i(0); i < size; ++i) {
    auto act = act_h.get()[i];
    if (!eq_compare(expected, act)) {
      return testing::AssertionFailure()
             << "actual=" << act << " != expected=" << expected << " @" << i;
    }
  }
  return testing::AssertionSuccess();
}

template <typename T, typename L>
testing::AssertionResult devArrMatch(const T* expected,
                                     const T* actual,
                                     size_t rows,
                                     size_t cols,
                                     L eq_compare,
                                     cudaStream_t stream = 0)
{
  size_t size = rows * cols;
  if constexpr ((std::is_same_v<T, float> || std::is_same_v<T, double>) &&
                std::is_same_v<L, CompareApprox<T>>) {
    size_t mismatch_idx = size;
    T exp{};
    T act{};
    if (detail::try_find_first_mismatch_approx_gpu(
          expected, actual, size, eq_compare.tolerance(), stream, mismatch_idx, exp, act)) {
      if (mismatch_idx == size) { return testing::AssertionSuccess(); }
      const size_t i = mismatch_idx / cols;
      const size_t j = mismatch_idx % cols;
      return testing::AssertionFailure()
             << "actual=" << act << " != expected=" << exp << " @" << i << "," << j;
    }
  }
  std::unique_ptr<T[]> exp_h(new T[size]);
  std::unique_ptr<T[]> act_h(new T[size]);
  raft::update_host<T>(exp_h.get(), expected, size, stream);
  raft::update_host<T>(act_h.get(), actual, size, stream);
  RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
  for (size_t i(0); i < rows; ++i) {
    for (size_t j(0); j < cols; ++j) {
      auto idx = i * cols + j;  // row major assumption!
      auto exp = exp_h.get()[idx];
      auto act = act_h.get()[idx];
      if (!eq_compare(exp, act)) {
        return testing::AssertionFailure()
               << "actual=" << act << " != expected=" << exp << " @" << i << "," << j;
      }
    }
  }
  return testing::AssertionSuccess();
}

template <typename T, typename L>
testing::AssertionResult devArrMatch(
  T expected, const T* actual, size_t rows, size_t cols, L eq_compare, cudaStream_t stream = 0)
{
  size_t size = rows * cols;
  std::unique_ptr<T[]> act_h(new T[size]);
  raft::update_host<T>(act_h.get(), actual, size, stream);
  RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
  for (size_t i(0); i < rows; ++i) {
    for (size_t j(0); j < cols; ++j) {
      auto idx = i * cols + j;  // row major assumption!
      auto act = act_h.get()[idx];
      if (!eq_compare(expected, act)) {
        return testing::AssertionFailure()
               << "actual=" << act << " != expected=" << expected << " @" << i << "," << j;
      }
    }
  }
  return testing::AssertionSuccess();
}

/*
 * @brief Helper function to compare a device n-D arrays with an expected array
 * on the host, using a custom comparison
 * @tparam T the data type of the arrays
 * @tparam L the comparator lambda or object function
 * @param expected_h host array of expected value(s)
 * @param actual_d device array actual values
 * @param eq_compare the comparator
 * @param stream cuda stream
 * @return the testing assertion to be later used by ASSERT_TRUE/EXPECT_TRUE
 */
template <typename T, typename L>
testing::AssertionResult devArrMatchHost(
  const T* expected_h, const T* actual_d, size_t size, L eq_compare, cudaStream_t stream = 0)
{
  std::unique_ptr<T[]> act_h(new T[size]);
  raft::update_host<T>(act_h.get(), actual_d, size, stream);
  RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
  bool ok   = true;
  auto fail = testing::AssertionFailure();
  for (size_t i(0); i < size; ++i) {
    auto exp = expected_h[i];
    auto act = act_h.get()[i];
    if (!eq_compare(exp, act)) {
      ok = false;
      fail << "actual=" << act << " != expected=" << exp << " @" << i << "; ";
    }
  }
  if (!ok) return fail;
  return testing::AssertionSuccess();
}

/**
 * @brief Helper function to compare host vectors using a custom comparison
 * @tparam T the element type
 * @tparam L the comparator lambda or object function
 * @param expected_h host vector of expected value(s)
 * @param actual_h host vector actual values
 * @param eq_compare the comparator
 * @return the testing assertion to be later used by ASSERT_TRUE/EXPECT_TRUE
 */
template <typename T, typename L>
testing::AssertionResult hostVecMatch(const std::vector<T>& expected_h,
                                      const std::vector<T>& actual_h,
                                      L eq_compare)
{
  auto n = actual_h.size();
  if (n != expected_h.size())
    return testing::AssertionFailure()
           << "vector sizez mismatch: "
           << "actual=" << n << " != expected=" << expected_h.size() << "; ";
  for (size_t i = 0; i < n; ++i) {
    auto exp = expected_h[i];
    auto act = actual_h[i];
    if (!eq_compare(exp, act)) {
      return testing::AssertionFailure()
             << "actual=" << act << " != expected=" << exp << " @" << i << "; ";
    }
  }
  return testing::AssertionSuccess();
}

/** Like devArrMatchHost, but passes when at least `min_fraction` of the elements match. */
template <typename T, typename L>
testing::AssertionResult devArrMatchHostFraction(const T* expected_h,
                                                 const T* actual_d,
                                                 size_t size,
                                                 L eq_compare,
                                                 float min_fraction,
                                                 cudaStream_t stream)
{
  std::vector<T> actual_h(size);
  raft::update_host(actual_h.data(), actual_d, size, stream);
  RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
  size_t matches = 0;
  for (size_t i = 0; i < size; ++i) {
    if (eq_compare(expected_h[i], actual_h[i])) { ++matches; }
  }
  if (static_cast<float>(matches) >= min_fraction * static_cast<float>(size)) {
    return testing::AssertionSuccess();
  }
  return testing::AssertionFailure()
         << matches << " of " << size << " values match, fewer than " << min_fraction * 100 << "%";
}

/*
 * @brief Helper function to compare diagonal values of a 2D matrix
 * @tparam T the data type of the arrays
 * @tparam L the comparator lambda or object function
 * @param expected expected value along diagonal
 * @param actual actual matrix
 * @param eq_compare the comparator
 * @param stream cuda stream
 * @return the testing assertion to be later used by ASSERT_TRUE/EXPECT_TRUE
 */
template <typename T, typename L>
testing::AssertionResult diagonalMatch(
  T expected, const T* actual, size_t rows, size_t cols, L eq_compare, cudaStream_t stream = 0)
{
  size_t size = rows * cols;
  std::unique_ptr<T[]> act_h(new T[size]);
  raft::update_host<T>(act_h.get(), actual, size, stream);
  RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
  for (size_t i(0); i < rows; ++i) {
    for (size_t j(0); j < cols; ++j) {
      if (i != j) continue;
      auto idx = i * cols + j;  // row major assumption!
      auto act = act_h.get()[idx];
      if (!eq_compare(expected, act)) {
        return testing::AssertionFailure()
               << "actual=" << act << " != expected=" << expected << " @" << i << "," << j;
      }
    }
  }
  return testing::AssertionSuccess();
}

#ifdef __CUDACC__
template <typename T, typename IdxT>
typename std::enable_if_t<std::is_floating_point_v<T>> gen_uniform(const raft::resources& handle,
                                                                   T* out,
                                                                   raft::random::RngState& rng,
                                                                   IdxT len,
                                                                   T range_min = T(-1),
                                                                   T range_max = T(1))
{
  raft::random::uniform(handle, rng, out, len, range_min, range_max);
}

template <typename T, typename IdxT>
typename std::enable_if_t<std::is_integral_v<T>> gen_uniform(const raft::resources& handle,
                                                             T* out,
                                                             raft::random::RngState& rng,
                                                             IdxT len,
                                                             T range_min = T(0),
                                                             T range_max = T(100))
{
  raft::random::uniformInt(handle, rng, out, len, range_min, range_max);
}

template <typename T1, typename T2, typename IdxT>
void gen_uniform(const raft::resources& handle,
                 raft::KeyValuePair<T1, T2>* out,
                 raft::random::RngState& rng,
                 IdxT len)
{
  auto stream = raft::resource::get_cuda_stream(handle);
  rmm::device_uvector<T1> keys(len, stream);
  rmm::device_uvector<T2> values(len, stream);

  gen_uniform(handle, keys.data(), rng, len);
  gen_uniform(handle, values.data(), rng, len);

  const T1* d_keys   = keys.data();
  const T2* d_values = values.data();
  auto counting      = cuda::make_counting_iterator<IdxT>(0);
  thrust::for_each(rmm::exec_policy(stream),
                   counting,
                   counting + len,
                   [out, d_keys, d_values] __device__(int idx) {
                     out[idx].key   = d_keys[idx];
                     out[idx].value = d_values[idx];
                   });
}
#endif

/** @} */

/** time the function call 'func' using cuda events */
#define TIMEIT_LOOP(ms, count, func)                       \
  do {                                                     \
    cudaEvent_t start, stop;                               \
    RAFT_CUDA_TRY(cudaEventCreate(&start));                \
    RAFT_CUDA_TRY(cudaEventCreate(&stop));                 \
    RAFT_CUDA_TRY(cudaEventRecord(start));                 \
    for (int i = 0; i < count; ++i) {                      \
      func;                                                \
    }                                                      \
    RAFT_CUDA_TRY(cudaEventRecord(stop));                  \
    RAFT_CUDA_TRY(cudaEventSynchronize(stop));             \
    ms = 0.f;                                              \
    RAFT_CUDA_TRY(cudaEventElapsedTime(&ms, start, stop)); \
    ms /= args.runs;                                       \
  } while (0)

inline std::vector<float> read_csv(std::string filename, bool skip_first_n_columns = 1)
{
  std::vector<float> result;
  std::ifstream myFile(filename);
  if (!myFile.is_open()) throw std::runtime_error("Could not open file");

  std::string line, colname;
  int val;

  if (myFile.good()) {
    std::getline(myFile, line);
    std::stringstream ss(line);
    while (std::getline(ss, colname, ',')) {}
  }

  int n_lines = 0;
  while (std::getline(myFile, line)) {
    std::stringstream ss(line);
    int colIdx = 0;
    while (ss >> val) {
      if (colIdx >= skip_first_n_columns) {
        result.push_back(val);
        if (ss.peek() == ',') ss.ignore();
      }
      colIdx++;
    }
    n_lines++;
  }

  printf("lines read: %d\n", n_lines);
  myFile.close();
  return result;
}

enum class alloc_behavior {
  NO_ALLOCATIONS,
  ARGUMENT_DRIVEN,
  DATA_DRIVEN,
};

/**
 * @brief Execute an action and check dry-run protocol compliance.
 *
 * Runs @p action once in dry-run mode (via dry_run_execute) to record predicted
 * allocations, then runs it for real with all six memory resources wrapped in
 * statistics adaptors to record actual peak usage. Compares the predicted and
 * actual peaks according to the specified @p behavior.
 *
 * @tparam Action callable with signature void(raft::resources const&)
 */
template <typename Action>
void execute_with_dry_run_check(raft::resources const& res,
                                Action&& action,
                                alloc_behavior behavior,
                                std::size_t min_alloc = 0)
{
  auto dry = raft::util::dry_run_execute(res, action);

  raft::memory_stats_resources stat_res(res);
  std::forward<Action>(action)(static_cast<const raft::resources&>(stat_res));
  raft::resource::sync_stream(stat_res);
  auto actual = stat_res.get_bytes_peak();

  auto total_dry    = dry.total();
  auto total_actual = actual.total();

  if (dry.device_workspace != actual.device_workspace ||
      dry.device_large_workspace != actual.device_large_workspace ||
      dry.device_global != actual.device_global || dry.device_managed != actual.device_managed ||
      dry.host != actual.host || dry.host_pinned != actual.host_pinned) {
    printf(
      "  dry-run: ws=%zu large_ws=%zu global=%zu managed=%zu host=%zu pinned=%zu (total=%zu)\n"
      "  actual:  ws=%zu large_ws=%zu global=%zu managed=%zu host=%zu pinned=%zu (total=%zu)\n",
      dry.device_workspace,
      dry.device_large_workspace,
      dry.device_global,
      dry.device_managed,
      dry.host,
      dry.host_pinned,
      total_dry,
      actual.device_workspace,
      actual.device_large_workspace,
      actual.device_global,
      actual.device_managed,
      actual.host,
      actual.host_pinned,
      total_actual);
  }

  EXPECT_GE(total_actual, min_alloc);
  EXPECT_GE(total_dry, min_alloc);

  switch (behavior) {
    case alloc_behavior::NO_ALLOCATIONS:
      EXPECT_EQ(dry.device_workspace, std::size_t{0});
      EXPECT_EQ(dry.device_large_workspace, std::size_t{0});
      EXPECT_EQ(dry.device_global, std::size_t{0});
      EXPECT_EQ(dry.device_managed, std::size_t{0});
      EXPECT_EQ(dry.host, std::size_t{0});
      EXPECT_EQ(dry.host_pinned, std::size_t{0});
      EXPECT_EQ(actual.device_workspace, std::size_t{0});
      EXPECT_EQ(actual.device_large_workspace, std::size_t{0});
      EXPECT_EQ(actual.device_global, std::size_t{0});
      EXPECT_EQ(actual.device_managed, std::size_t{0});
      EXPECT_EQ(actual.host, std::size_t{0});
      EXPECT_EQ(actual.host_pinned, std::size_t{0});
      break;
    case alloc_behavior::ARGUMENT_DRIVEN:
      EXPECT_EQ(dry.device_workspace, actual.device_workspace);
      EXPECT_EQ(dry.device_large_workspace, actual.device_large_workspace);
      EXPECT_EQ(dry.device_global, actual.device_global);
      EXPECT_EQ(dry.device_managed, actual.device_managed);
      EXPECT_EQ(dry.host, actual.host);
      EXPECT_EQ(dry.host_pinned, actual.host_pinned);
      break;
    case alloc_behavior::DATA_DRIVEN:
      EXPECT_GE(dry.device_workspace, actual.device_workspace);
      EXPECT_GE(dry.device_large_workspace, actual.device_large_workspace);
      EXPECT_GE(dry.device_global, actual.device_global);
      EXPECT_GE(dry.device_managed, actual.device_managed);
      EXPECT_GE(dry.host, actual.host);
      EXPECT_GE(dry.host_pinned, actual.host_pinned);
      break;
  }
}

};  // end namespace cuvs
