/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// the library's level limit, which CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS must match (path from the
// cpp/tests include directory)
#include "../src/neighbors/ivf_rabitq/bitplane/common.cuh"
#include "neighbors/ann_ivf_rabitq_bitplane/bitplane_test_data.cuh"
#include "neighbors/ann_ivf_rabitq_bitplane/row_file_test_utils.cuh"
#include "neighbors/range_test_utils.cuh"

#include <cuvs/core/c_api.h>
#include <cuvs/neighbors/ivf_rabitq_bitplane.h>
#include <cuvs/neighbors/range_search.h>

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

extern "C" cuvsError_t run_ivf_rabitq_bitplane_range(int64_t n_rows,
                                                     int64_t n_queries,
                                                     int64_t dim,
                                                     float* dataset,
                                                     float* queries,
                                                     cuvsDistanceType metric,
                                                     uint32_t n_lists,
                                                     bool exact,
                                                     float radius,
                                                     int64_t max_pairs,
                                                     int64_t* count_offsets,
                                                     uint8_t* count_status,
                                                     int64_t* count_total,
                                                     int64_t* offsets,
                                                     int64_t* indices,
                                                     float* distances,
                                                     uint8_t* status,
                                                     int64_t* total,
                                                     int64_t* owning_offsets,
                                                     int64_t* owning_indices,
                                                     float* owning_distances,
                                                     int64_t* owning_nnz);

extern "C" cuvsError_t run_ivf_rabitq_bitplane_file_rows(int64_t n_rows,
                                                         int64_t n_queries,
                                                         int64_t dim,
                                                         float* host_dataset,
                                                         float* queries,
                                                         cuvsDistanceType metric,
                                                         uint32_t n_lists,
                                                         const char* index_file,
                                                         const char* ordered_file,
                                                         const char* level_file,
                                                         const char* row_file,
                                                         uint64_t row_offset,
                                                         cuvsIvfRabitqBitplaneIoMode io_mode,
                                                         cuvsIvfRabitqBitplaneRowOrder order,
                                                         float radius,
                                                         int64_t max_pairs,
                                                         bool* has_rows,
                                                         uint32_t* device_levels,
                                                         int64_t* offsets,
                                                         int64_t* indices,
                                                         float* distances,
                                                         int64_t* nnz);

static_assert(CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS ==
                cuvs::neighbors::ivf_rabitq::detail::bitplane::kMaxLevels,
              "CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS must equal the library's level limit");

namespace {

namespace rt = cuvs::neighbors::range_test;
namespace bt = cuvs::neighbors::ivf_rabitq::test;
using cuvs::distance::DistanceType;

/** A non-owning DLPack tensor over existing memory (rank 1 or 2). */
struct tensor {
  DLManagedTensor t{};
  int64_t shape[2]{};

  tensor(void* data,
         std::initializer_list<int64_t> dims,
         DLDataType dtype,
         DLDeviceType dev = kDLCUDA)
  {
    t.dl_tensor.data               = data;
    t.dl_tensor.device.device_type = dev;
    t.dl_tensor.ndim               = static_cast<int32_t>(dims.size());
    t.dl_tensor.dtype              = dtype;
    int i                          = 0;
    for (auto d : dims) {
      shape[i++] = d;
    }
    t.dl_tensor.shape = shape;
  }
  tensor(const tensor&)            = delete;
  tensor& operator=(const tensor&) = delete;
  DLManagedTensor* get() { return &t; }
};

constexpr DLDataType kF32{kDLFloat, 32, 1};
constexpr DLDataType kF16{kDLFloat, 16, 1};
constexpr DLDataType kI64{kDLInt, 64, 1};
constexpr DLDataType kI8{kDLInt, 8, 1};
constexpr DLDataType kU8{kDLUInt, 8, 1};
constexpr DLDataType kU32{kDLUInt, 32, 1};
constexpr cuvsFilter kNoFilter{0, NO_FILTER};
constexpr auto kDatasetOrder = CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_DATASET;
constexpr auto kIndexOrder   = CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_INDEX;

auto last_error() -> std::string { return cuvsGetLastErrorText(); }

/** Dataset rows and query rows drawn from the same Gaussian clusters. */
struct test_data {
  std::vector<float> rows, queries;
};

auto make_data(int64_t n, int64_t nq, uint32_t dim, uint64_t seed) -> test_data
{
  auto all = bt::clustered_data(n + nq, dim, 12, seed);
  test_data d;
  d.rows.assign(all.begin(), all.begin() + n * dim);
  d.queries.assign(all.begin() + n * dim, all.end());
  return d;
}

auto median(std::vector<float> v) -> float
{
  std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
  return v[v.size() / 2];
}

/** fp64 distances [nq, n] of host rows and queries, with the per-pair fp32 error bounds. */
auto distances(raft::resources const& res,
               const std::vector<float>& rows,
               const std::vector<float>& queries,
               uint32_t dim,
               DistanceType metric,
               std::vector<double>* bounds) -> std::vector<double>
{
  const int64_t n = rows.size() / dim, nq = queries.size() / dim;
  auto d_rows    = bt::to_device(res, rows, n, dim);
  auto d_queries = bt::to_device(res, queries, nq, dim);
  return rt::brute_force_distances<float>(
    res, d_rows.data_handle(), n, d_queries.data_handle(), nq, dim, metric, bounds);
}

/** Host CSR of an owning result. */
auto result_to_host(cuvsResources_t res, cuvsRangeResult_t result) -> rt::host_csr
{
  int64_t nq = 0, nnz = 0;
  EXPECT_EQ(cuvsRangeResultGetNQueries(result, &nq), CUVS_SUCCESS);
  EXPECT_EQ(cuvsRangeResultGetNnz(result, &nnz), CUVS_SUCCESS);
  rt::host_csr h;
  h.offsets.resize(nq + 1);
  h.indices.resize(nnz);
  h.distances.resize(nnz);
  auto copy = [&](auto getter, void* dst) {
    DLManagedTensor v{};
    ASSERT_EQ(getter(result, &v), CUVS_SUCCESS) << last_error();
    DLManagedTensor hv              = v;
    hv.dl_tensor.data               = dst;
    hv.dl_tensor.device.device_type = kDLCPU;
    hv.deleter                      = nullptr;
    EXPECT_EQ(cuvsMatrixCopy(res, &v, &hv), CUVS_SUCCESS) << last_error();
    v.deleter(&v);
  };
  copy(cuvsRangeResultGetRowOffsets, h.offsets.data());
  copy(cuvsRangeResultGetIndices, h.indices.data());
  copy(cuvsRangeResultGetDistances, h.distances.data());
  EXPECT_EQ(cuvsStreamSync(res), CUVS_SUCCESS);
  return h;
}

/** A bit-plane index built through the C API from a float32 or float16 tensor. */
struct c_index {
  cuvsIvfRabitqBitplaneIndex_t index = nullptr;

  c_index(cuvsResources_t res,
          void* data,
          int64_t n,
          int64_t dim,
          cuvsDistanceType m,
          uint32_t n_lists,
          DLDataType dtype = kF32,
          DLDeviceType dev = kDLCUDA)
  {
    cuvsIvfRabitqBitplaneIndexParams_t p;
    EXPECT_EQ(cuvsIvfRabitqBitplaneIndexParamsCreate(&p), CUVS_SUCCESS);
    p->metric  = m;
    p->n_lists = n_lists;
    EXPECT_EQ(cuvsIvfRabitqBitplaneIndexCreate(&index), CUVS_SUCCESS);
    tensor d(data, {n, dim}, dtype, dev);
    EXPECT_EQ(cuvsIvfRabitqBitplaneBuild(res, p, d.get(), index), CUVS_SUCCESS) << last_error();
    EXPECT_EQ(cuvsIvfRabitqBitplaneIndexParamsDestroy(p), CUVS_SUCCESS);
  }
  /** Built with the given params from float32 device rows. */
  c_index(
    cuvsResources_t res, cuvsIvfRabitqBitplaneIndexParams_t p, float* data, int64_t n, int64_t dim)
  {
    EXPECT_EQ(cuvsIvfRabitqBitplaneIndexCreate(&index), CUVS_SUCCESS);
    tensor d(data, {n, dim}, kF32);
    EXPECT_EQ(cuvsIvfRabitqBitplaneBuild(res, p, d.get(), index), CUVS_SUCCESS) << last_error();
  }
  c_index() { EXPECT_EQ(cuvsIvfRabitqBitplaneIndexCreate(&index), CUVS_SUCCESS); }
  c_index(const c_index&)            = delete;
  c_index& operator=(const c_index&) = delete;
  ~c_index() { cuvsIvfRabitqBitplaneIndexDestroy(index); }
};

/** Owning range search through the C API; returns the status of the call. */
auto try_owning_search(cuvsResources_t res,
                       cuvsIvfRabitqBitplaneIndex_t index,
                       float* queries,
                       int64_t nq,
                       int64_t dim,
                       float radius,
                       bool exact,
                       rt::host_csr* out,
                       float* margins    = nullptr,
                       cuvsFilter filter = kNoFilter) -> cuvsError_t
{
  cuvsIvfRabitqBitplaneRangeSearchParams_t p;
  EXPECT_EQ(cuvsIvfRabitqBitplaneRangeSearchParamsCreate(&p), CUVS_SUCCESS);
  p->exact = exact;
  cuvsRangeResult_t result;
  EXPECT_EQ(cuvsRangeResultCreate(&result), CUVS_SUCCESS);
  tensor q(queries, {nq, dim}, kF32);
  tensor r(&radius, {1}, kF32, kDLCPU);
  tensor m(margins, {nq}, kF32);
  const auto err = cuvsIvfRabitqBitplaneRangeSearchAlloc(res,
                                                         p,
                                                         index,
                                                         q.get(),
                                                         r.get(),
                                                         margins == nullptr ? nullptr : m.get(),
                                                         result,
                                                         nullptr,
                                                         nullptr,
                                                         filter);
  if (err == CUVS_SUCCESS && out != nullptr) { *out = result_to_host(res, result); }
  EXPECT_EQ(cuvsRangeResultDestroy(result), CUVS_SUCCESS);
  EXPECT_EQ(cuvsIvfRabitqBitplaneRangeSearchParamsDestroy(p), CUVS_SUCCESS);
  return err;
}

auto owning_search(cuvsResources_t res,
                   cuvsIvfRabitqBitplaneIndex_t index,
                   float* queries,
                   int64_t nq,
                   int64_t dim,
                   float radius,
                   bool exact,
                   float* margins    = nullptr,
                   cuvsFilter filter = kNoFilter) -> rt::host_csr
{
  rt::host_csr h;
  EXPECT_EQ(try_owning_search(res, index, queries, nq, dim, radius, exact, &h, margins, filter),
            CUVS_SUCCESS)
    << last_error();
  return h;
}

/** Share of the pairs of `ref` found in `got` (both sorted within rows). */
auto pair_recall(const rt::host_csr& got, const rt::host_csr& ref) -> double
{
  int64_t found = 0, total = 0;
  for (int64_t q = 0; q < ref.n_rows(); q++) {
    std::vector<int64_t> a(got.indices.begin() + got.offsets[q],
                           got.indices.begin() + got.offsets[q + 1]);
    for (int64_t i = ref.offsets[q]; i < ref.offsets[q + 1]; i++) {
      total++;
      found += std::binary_search(a.begin(), a.end(), ref.indices[i]);
    }
  }
  return total == 0 ? 1.0 : double(found) / double(total);
}

/** Expects an exact-mode answer: no pair outside the radius, every sure pair but a few found. */
void expect_exact_answer(const rt::host_csr& got, const rt::reference& ref)
{
  auto q = rt::check_answer(got, ref, {}, 1e-5);
  EXPECT_EQ(q.false_pairs, 0) << "exact mode returned a pair outside the radius";
  EXPECT_GE(q.pair_recall, 0.999);
  EXPECT_GT(q.sure_pairs, 0);
}

struct RangeCInputs {
  cuvsDistanceType metric;
  int64_t n_rows, n_queries;
  uint32_t dim, n_lists;
  int64_t k;
  bool exact;
};

class IvfRabitqBitplaneRangeC : public ::testing::TestWithParam<RangeCInputs> {};

/**
 * From C code, a count-only call gives the exact row offsets, a call with exactly that capacity
 * writes every row, and the owning form returns the same CSR bit for bit (every metric, exact and
 * code-estimate distances).
 */
TEST_P(IvfRabitqBitplaneRangeC, CountFillAndOwning)
{
  const auto p = GetParam();
  raft::resources res;
  const auto metric = static_cast<DistanceType>(p.metric);
  auto data         = make_data(p.n_rows, p.n_queries, p.dim, 1234 + p.dim);
  std::vector<double> bounds;
  auto dist          = distances(res, data.rows, data.queries, p.dim, metric, &bounds);
  const float radius = median(rt::kth_radii(dist, p.n_rows, p.n_queries, metric, p.k));
  auto d_rows        = bt::to_device(res, data.rows, p.n_rows, p.dim);
  auto d_queries     = bt::to_device(res, data.queries, p.n_queries, p.dim);

  const int64_t nq = p.n_queries, max_pairs = p.n_rows * p.n_queries;
  std::vector<int64_t> count_offsets(nq + 1), offsets(nq + 1), owning_offsets(nq + 1);
  std::vector<uint8_t> count_status(nq), status(nq);
  std::vector<int64_t> indices(max_pairs), owning_indices(max_pairs);
  std::vector<float> dists(max_pairs), owning_dists(max_pairs);
  int64_t count_total = -1, total = -1, owning_nnz = -1;
  ASSERT_EQ(run_ivf_rabitq_bitplane_range(p.n_rows,
                                          nq,
                                          p.dim,
                                          d_rows.data_handle(),
                                          d_queries.data_handle(),
                                          p.metric,
                                          p.n_lists,
                                          p.exact,
                                          radius,
                                          max_pairs,
                                          count_offsets.data(),
                                          count_status.data(),
                                          &count_total,
                                          offsets.data(),
                                          indices.data(),
                                          dists.data(),
                                          status.data(),
                                          &total,
                                          owning_offsets.data(),
                                          owning_indices.data(),
                                          owning_dists.data(),
                                          &owning_nnz),
            CUVS_SUCCESS)
    << last_error();

  // 1. the count-only pass gives the exact offsets; every non-empty row overflowed
  EXPECT_EQ(count_total, total);
  EXPECT_EQ(count_offsets, offsets);
  EXPECT_EQ(count_offsets[0], 0);
  for (int64_t q = 0; q < nq; q++) {
    const bool empty = count_offsets[q + 1] == count_offsets[q];
    EXPECT_EQ(count_status[q], empty ? CUVS_RANGE_COMPLETE : CUVS_RANGE_OVERFLOW) << "query " << q;
  }

  // 2. with exactly that space every row is written
  ASSERT_GT(total, 0);
  for (int64_t q = 0; q < nq; q++) {
    EXPECT_EQ(status[q], CUVS_RANGE_COMPLETE) << "query " << q;
  }
  rt::host_csr got{offsets,
                   std::vector<int64_t>(indices.begin(), indices.begin() + total),
                   std::vector<float>(dists.begin(), dists.begin() + total)};
  if (p.exact) {
    expect_exact_answer(
      got, rt::make_reference(dist, p.n_rows, nq, metric, {radius}, 0, nullptr, &bounds));
  } else {
    // code estimates: a few pairs may fall on the wrong side (failure probability), none far
    auto ref = rt::make_reference(dist, p.n_rows, nq, metric, {radius}, 1e-9);
    auto q   = rt::check_answer(got, ref, {}, std::numeric_limits<double>::infinity());
    EXPECT_LE(q.false_pairs, std::max<int64_t>(2, q.sure_pairs / 1000));
    EXPECT_GE(q.pair_recall, 0.999);
  }

  // 3. the owning form returns the same CSR, bit for bit
  rt::host_csr own{
    owning_offsets,
    std::vector<int64_t>(owning_indices.begin(), owning_indices.begin() + owning_nnz),
    std::vector<float>(owning_dists.begin(), owning_dists.begin() + owning_nnz)};
  rt::expect_identical(got, own);
}

INSTANTIATE_TEST_SUITE_P(
  IvfRabitqBitplaneRangeC,
  IvfRabitqBitplaneRangeC,
  ::testing::Values(RangeCInputs{L2Expanded, 4000, 40, 64, 32, 30, true},
                    RangeCInputs{InnerProduct, 4000, 40, 96, 32, 30, true},
                    RangeCInputs{CosineExpanded, 3000, 17, 100, 16, 50, true},
                    RangeCInputs{L2Expanded, 3000, 25, 128, 16, 20, false},
                    RangeCInputs{InnerProduct, 3000, 25, 64, 16, 20, false}));

/**
 * From C code, a host-built index reloaded with a placement override gives the same exact answer
 * from row files in either order and every io mode (the index-ordered file is the build's, with
 * the refine level read from a level file).
 */
TEST(IvfRabitqBitplaneRangeC, HostBuildSerializeAndFileRows)
{
  raft::resources res;
  const int64_t n = 3000, nq = 30;
  const uint32_t dim = 64;
  auto data          = make_data(n, nq, dim, 77);
  std::vector<double> bounds;
  auto dist = distances(res, data.rows, data.queries, dim, DistanceType::L2Expanded, &bounds);
  const float radius = median(rt::kth_radii(dist, n, nq, DistanceType::L2Expanded, 25));
  auto d_queries     = bt::to_device(res, data.queries, nq, dim);

  bt::temp_file index_file("ivf_rabitq_bitplane_c_index");
  bt::temp_file row_file("ivf_rabitq_bitplane_c_rows");
  bt::temp_file ordered_file("ivf_rabitq_bitplane_c_ordered_rows");
  bt::temp_file level_file("ivf_rabitq_bitplane_c_levels");
  bt::write_bin_file(row_file.path, data.rows.data(), n, dim, sizeof(float), 8);

  const int64_t max_pairs = n * nq;
  const auto ref =
    rt::make_reference(dist, n, nq, DistanceType::L2Expanded, {radius}, 0, nullptr, &bounds);
  // every io mode, with the dataset-order file, and with the index-ordered file of the same run's
  // build plus its refine level from a level file in that io mode (with pinned rows, the refine
  // level kept in pinned host memory): the same answer
  std::optional<rt::host_csr> first;
  for (auto [io_mode, order] : {std::pair{CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED, kDatasetOrder},
                                std::pair{CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT, kDatasetOrder},
                                std::pair{CUVS_IVF_RABITQ_BITPLANE_IO_PINNED, kDatasetOrder},
                                std::pair{CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED, kIndexOrder},
                                std::pair{CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT, kIndexOrder},
                                std::pair{CUVS_IVF_RABITQ_BITPLANE_IO_PINNED, kIndexOrder}}) {
    SCOPED_TRACE(testing::Message() << "io mode " << int(io_mode) << ", order " << int(order));
    std::vector<int64_t> offsets(nq + 1), indices(max_pairs);
    std::vector<float> dists(max_pairs);
    bool has_rows[3]       = {true, true, false};
    uint32_t device_levels = 0;
    int64_t nnz            = -1;
    ASSERT_EQ(run_ivf_rabitq_bitplane_file_rows(
                n,
                nq,
                dim,
                data.rows.data(),
                d_queries.data_handle(),
                L2Expanded,
                16,
                index_file.path.c_str(),
                ordered_file.path.c_str(),
                order == kIndexOrder ? level_file.path.c_str() : nullptr,
                order == kIndexOrder ? ordered_file.path.c_str() : row_file.path.c_str(),
                8,
                io_mode,
                order,
                radius,
                max_pairs,
                has_rows,
                &device_levels,
                offsets.data(),
                indices.data(),
                dists.data(),
                &nnz),
              CUVS_SUCCESS)
      << last_error();
    EXPECT_FALSE(has_rows[0]) << "a host build attaches no rows";
    EXPECT_FALSE(has_rows[1]) << "a loaded index has no rows";
    EXPECT_TRUE(has_rows[2]);
    EXPECT_EQ(device_levels, 1u);
    rt::host_csr got{offsets,
                     std::vector<int64_t>(indices.begin(), indices.begin() + nnz),
                     std::vector<float>(dists.begin(), dists.begin() + nnz)};
    expect_exact_answer(got, ref);
    if (first.has_value()) {
      rt::expect_identical(got, *first);
    } else {
      first = got;
    }
  }
}

/**
 * An index of float16 rows reports its shape and schedule, gives the same answer from every row
 * source (device, pinned, a file in every io mode, after a reload) and rejects rows of the wrong
 * dtype, shape or file offset (and pageable rows, unless the device uses the host's page tables).
 */
TEST(IvfRabitqBitplaneC, HalfRowsSourcesAndSerialization)
{
  raft::resources rr;
  auto stream     = raft::resource::get_cuda_stream(rr);
  const int64_t n = 3000, nq = 25;
  const uint32_t dim = 96;
  auto data          = make_data(n, nq, dim, 5);
  std::vector<half> rows_h(data.rows.size());
  for (size_t i = 0; i < rows_h.size(); i++) {
    rows_h[i]    = __float2half(data.rows[i]);
    data.rows[i] = __half2float(rows_h[i]);  // the reference uses the stored (rounded) rows
  }
  std::vector<double> bounds;
  auto dist = distances(rr, data.rows, data.queries, dim, DistanceType::InnerProduct, &bounds);
  const float radius = median(rt::kth_radii(dist, n, nq, DistanceType::InnerProduct, 30));
  const auto ref =
    rt::make_reference(dist, n, nq, DistanceType::InnerProduct, {radius}, 0, nullptr, &bounds);
  auto d_rows    = bt::to_device(rr, rows_h, n, dim);
  auto d_queries = bt::to_device(rr, data.queries, nq, dim);
  float* q       = d_queries.data_handle();

  cuvsResources_t res;
  ASSERT_EQ(cuvsResourcesCreate(&res), CUVS_SUCCESS);
  {
    c_index idx(res, d_rows.data_handle(), n, dim, InnerProduct, 16, kF16);
    DLDataType dtype{};
    ASSERT_EQ(cuvsIvfRabitqBitplaneIndexGetDtype(idx.index, &dtype), CUVS_SUCCESS);
    EXPECT_EQ(dtype.code, kDLFloat);
    EXPECT_EQ(dtype.bits, 16);
    int64_t value = 0;
    ASSERT_EQ(cuvsIvfRabitqBitplaneIndexGetSize(idx.index, &value), CUVS_SUCCESS);
    EXPECT_EQ(value, n);
    ASSERT_EQ(cuvsIvfRabitqBitplaneIndexGetDim(idx.index, &value), CUVS_SUCCESS);
    EXPECT_EQ(value, dim);
    ASSERT_EQ(cuvsIvfRabitqBitplaneIndexGetNLists(idx.index, &value), CUVS_SUCCESS);
    EXPECT_EQ(value, 16);
    cuvsDistanceType metric;
    ASSERT_EQ(cuvsIvfRabitqBitplaneIndexGetMetric(idx.index, &metric), CUVS_SUCCESS);
    EXPECT_EQ(metric, InnerProduct);
    uint32_t n_levels = 0, level_bits[CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS]{};
    ASSERT_EQ(cuvsIvfRabitqBitplaneIndexGetLevelBits(idx.index, &n_levels, level_bits),
              CUVS_SUCCESS);
    EXPECT_EQ(n_levels, 3u);  // default: 6 bits in 2-bit levels
    EXPECT_EQ(std::vector<uint32_t>(level_bits, level_bits + n_levels),
              (std::vector<uint32_t>{2, 2, 2}));
    uint32_t device_levels                = 99;
    uint32_t host_levels                  = 99;
    cuvsIvfRabitqBitplanePlacement id_map = CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_HOST;
    ASSERT_EQ(
      cuvsIvfRabitqBitplaneIndexGetPlacement(idx.index, &device_levels, &host_levels, &id_map),
      CUVS_SUCCESS);
    EXPECT_EQ(device_levels, n_levels);  // device_levels = 0 in the params: every level
    EXPECT_EQ(host_levels, 0u);
    EXPECT_EQ(id_map, CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_DEVICE);
    bool has_rows = false;
    ASSERT_EQ(cuvsIvfRabitqBitplaneIndexHasRows(idx.index, &has_rows), CUVS_SUCCESS);
    EXPECT_TRUE(has_rows);

    // device rows (attached by the build)
    const auto first = owning_search(res, idx.index, q, nq, dim, radius, true);
    expect_exact_answer(first, ref);

    // pinned host rows
    half* pinned = nullptr;
    RAFT_CUDA_TRY(cudaMallocHost(&pinned, rows_h.size() * sizeof(half)));
    std::copy(rows_h.begin(), rows_h.end(), pinned);
    tensor pinned_t(pinned, {n, int64_t{dim}}, kF16, kDLCUDAHost);
    ASSERT_EQ(cuvsIvfRabitqBitplaneUpdateRows(res, idx.index, pinned_t.get(), kDatasetOrder),
              CUVS_SUCCESS)
      << last_error();
    rt::expect_identical(first, owning_search(res, idx.index, q, nq, dim, radius, true));

    // pageable host rows are not accessible from the device (unless it uses the host's page
    // tables); float32 rows are not the dtype; rows must have the index's shape
    int dev = 0, host_page_tables = 0;
    RAFT_CUDA_TRY(cudaGetDevice(&dev));
    RAFT_CUDA_TRY(cudaDeviceGetAttribute(
      &host_page_tables, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev));
    tensor pageable_t(rows_h.data(), {n, int64_t{dim}}, kF16, kDLCPU);
    EXPECT_EQ(cuvsIvfRabitqBitplaneUpdateRows(res, idx.index, pageable_t.get(), kDatasetOrder),
              host_page_tables ? CUVS_SUCCESS : CUVS_ERROR);
    rmm::device_uvector<float> f32_rows(n * dim, stream);
    tensor f32_t(f32_rows.data(), {n, int64_t{dim}}, kF32);
    EXPECT_EQ(cuvsIvfRabitqBitplaneUpdateRows(res, idx.index, f32_t.get(), kDatasetOrder),
              CUVS_ERROR);
    tensor short_t(d_rows.data_handle(), {n - 1, int64_t{dim}}, kF16);
    EXPECT_EQ(cuvsIvfRabitqBitplaneUpdateRows(res, idx.index, short_t.get(), kDatasetOrder),
              CUVS_ERROR);

    // rows from a file with a 16-byte header, every io mode: the same answer as device rows
    bt::temp_file row_file("ivf_rabitq_bitplane_c_half_rows");
    bt::write_bin_file(row_file.path, rows_h.data(), n, dim, sizeof(half), 16);
    for (auto io_mode : {CUVS_IVF_RABITQ_BITPLANE_IO_PINNED,
                         CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED,
                         CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT}) {
      SCOPED_TRACE(testing::Message() << "io mode " << int(io_mode));
      ASSERT_EQ(cuvsIvfRabitqBitplaneUpdateRowsFromFile(
                  res,
                  idx.index,
                  row_file.path.c_str(),
                  16,
                  io_mode,
                  kDatasetOrder,
                  io_mode == CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED ? 2 : 0),
                CUVS_SUCCESS)
        << last_error();
      ASSERT_EQ(cuvsIvfRabitqBitplaneIndexHasRows(idx.index, &has_rows), CUVS_SUCCESS);
      EXPECT_TRUE(has_rows);
      rt::expect_identical(first, owning_search(res, idx.index, q, nq, dim, radius, true));
      // a wrong offset (the file is large enough: caught by the row fingerprint), a missing file
      EXPECT_EQ(cuvsIvfRabitqBitplaneUpdateRowsFromFile(
                  res, idx.index, row_file.path.c_str(), 8, io_mode, kDatasetOrder, 0),
                CUVS_ERROR);
      EXPECT_EQ(
        cuvsIvfRabitqBitplaneUpdateRowsFromFile(
          res, idx.index, (row_file.path + ".missing").c_str(), 16, io_mode, kDatasetOrder, 0),
        CUVS_ERROR);
    }
    // an unknown io mode
    EXPECT_EQ(cuvsIvfRabitqBitplaneUpdateRowsFromFile(res,
                                                      idx.index,
                                                      row_file.path.c_str(),
                                                      16,
                                                      static_cast<cuvsIvfRabitqBitplaneIoMode>(7),
                                                      kDatasetOrder,
                                                      0),
              CUVS_ERROR);

    // serialization: the rows (and the file path) are not saved
    bt::temp_file index_file("ivf_rabitq_bitplane_c_half_index");
    ASSERT_EQ(cuvsIvfRabitqBitplaneSerialize(res, index_file.path.c_str(), idx.index), CUVS_SUCCESS)
      << last_error();
    {
      c_index loaded;
      ASSERT_EQ(cuvsIvfRabitqBitplaneDeserialize(res, index_file.path.c_str(), loaded.index),
                CUVS_SUCCESS)
        << last_error();
      ASSERT_EQ(cuvsIvfRabitqBitplaneIndexGetDtype(loaded.index, &dtype), CUVS_SUCCESS);
      EXPECT_EQ(dtype.bits, 16);
      ASSERT_EQ(cuvsIvfRabitqBitplaneIndexHasRows(loaded.index, &has_rows), CUVS_SUCCESS);
      EXPECT_FALSE(has_rows);
      EXPECT_EQ(try_owning_search(res, loaded.index, q, nq, dim, radius, true, nullptr),
                CUVS_ERROR);  // no rows attached
      tensor rows_t(d_rows.data_handle(), {n, int64_t{dim}}, kF16);
      ASSERT_EQ(cuvsIvfRabitqBitplaneUpdateRows(res, loaded.index, rows_t.get(), kDatasetOrder),
                CUVS_SUCCESS);
      rt::expect_identical(first, owning_search(res, loaded.index, q, nq, dim, radius, true));
    }
    {
      // the id map in host memory, the levels as serialized
      c_index loaded;
      const cuvsIvfRabitqBitplanePlacement host = CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_HOST;
      ASSERT_EQ(cuvsIvfRabitqBitplaneDeserializeWithPlacement(
                  res, index_file.path.c_str(), nullptr, &host, nullptr, loaded.index),
                CUVS_SUCCESS)
        << last_error();
      ASSERT_EQ(
        cuvsIvfRabitqBitplaneIndexGetPlacement(loaded.index, &device_levels, nullptr, &id_map),
        CUVS_SUCCESS);
      EXPECT_EQ(device_levels, n_levels);  // as serialized
      EXPECT_EQ(id_map, CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_HOST);
      ASSERT_EQ(cuvsIvfRabitqBitplaneUpdateRowsFromFile(res,
                                                        loaded.index,
                                                        row_file.path.c_str(),
                                                        16,
                                                        CUVS_IVF_RABITQ_BITPLANE_IO_PINNED,
                                                        kDatasetOrder,
                                                        0),
                CUVS_SUCCESS)
        << last_error();
      rt::expect_identical(first, owning_search(res, loaded.index, q, nq, dim, radius, true));
    }
    EXPECT_EQ(
      cuvsIvfRabitqBitplaneDeserialize(res, (index_file.path + ".missing").c_str(), idx.index),
      CUVS_ERROR);
    RAFT_CUDA_TRY(cudaFreeHost(pinned));
  }
  EXPECT_EQ(cuvsResourcesDestroy(res), CUVS_SUCCESS);
}

/**
 * Aligned and packed refine records, in device or host memory, give the same answers; the index
 * reports its layout, serialization keeps it, and an unknown layout is rejected.
 */
TEST(IvfRabitqBitplaneC, RefineRecordLayouts)
{
  raft::resources rr;
  const int64_t n = 3000, nq = 25;
  const uint32_t dim = 96;  // 128 padded dimensions: 64-byte aligned and 48-byte packed records
  auto data          = make_data(n, nq, dim, 17);
  // integer-valued rows: the k-means sums are exact in any order of their atomic additions, so the
  // builds below differ only in their record layout and their device levels
  for (auto& x : data.rows) {
    x = std::round(16 * x);
  }
  for (auto& x : data.queries) {
    x *= 16;
  }
  auto dist = distances(rr, data.rows, data.queries, dim, DistanceType::L2Expanded, nullptr);
  const float radius = median(rt::kth_radii(dist, n, nq, DistanceType::L2Expanded, 30));
  auto d_rows        = bt::to_device(rr, data.rows, n, dim);
  auto d_queries     = bt::to_device(rr, data.queries, nq, dim);
  float* q           = d_queries.data_handle();

  cuvsResources_t res;
  ASSERT_EQ(cuvsResourcesCreate(&res), CUVS_SUCCESS);
  {
    cuvsIvfRabitqBitplaneIndexParams_t p;
    ASSERT_EQ(cuvsIvfRabitqBitplaneIndexParamsCreate(&p), CUVS_SUCCESS);
    p->metric  = L2Expanded;
    p->n_lists = 16;
    c_index aligned(res, p, d_rows.data_handle(), n, dim);
    p->refine_records = CUVS_IVF_RABITQ_BITPLANE_RECORD_PACKED;
    c_index packed(res, p, d_rows.data_handle(), n, dim);
    p->device_levels = 1;  // levels 1 and 2 in pinned host memory
    c_index packed_host(res, p, d_rows.data_handle(), n, dim);
    p->refine_records = CUVS_IVF_RABITQ_BITPLANE_RECORD_ALIGNED;
    c_index aligned_host(res, p, d_rows.data_handle(), n, dim);
    auto layout_of = [&](cuvsIvfRabitqBitplaneIndex_t index) {
      auto layout = static_cast<cuvsIvfRabitqBitplaneRecordLayout>(7);
      EXPECT_EQ(cuvsIvfRabitqBitplaneIndexGetRefineRecordLayout(index, &layout), CUVS_SUCCESS)
        << last_error();
      return layout;
    };
    EXPECT_EQ(layout_of(aligned.index), CUVS_IVF_RABITQ_BITPLANE_RECORD_ALIGNED);
    EXPECT_EQ(layout_of(packed.index), CUVS_IVF_RABITQ_BITPLANE_RECORD_PACKED);
    EXPECT_EQ(layout_of(packed_host.index), CUVS_IVF_RABITQ_BITPLANE_RECORD_PACKED);
    EXPECT_EQ(layout_of(aligned_host.index), CUVS_IVF_RABITQ_BITPLANE_RECORD_ALIGNED);
    EXPECT_EQ(cuvsIvfRabitqBitplaneIndexGetRefineRecordLayout(packed.index, nullptr), CUVS_ERROR);

    // code-estimate and exact distances
    for (bool exact : {false, true}) {
      SCOPED_TRACE(testing::Message() << "exact " << exact);
      const auto want = owning_search(res, aligned.index, q, nq, dim, radius, exact);
      EXPECT_GT(want.indices.size(), 0u);
      for (const c_index* other : {&packed, &aligned_host, &packed_host}) {
        rt::expect_identical(owning_search(res, other->index, q, nq, dim, radius, exact), want);
      }
    }

    // the file keeps the layout
    bt::temp_file index_file("ivf_rabitq_bitplane_c_packed_index");
    ASSERT_EQ(cuvsIvfRabitqBitplaneSerialize(res, index_file.path.c_str(), packed_host.index),
              CUVS_SUCCESS)
      << last_error();
    {
      c_index loaded;
      ASSERT_EQ(cuvsIvfRabitqBitplaneDeserialize(res, index_file.path.c_str(), loaded.index),
                CUVS_SUCCESS)
        << last_error();
      EXPECT_EQ(layout_of(loaded.index), CUVS_IVF_RABITQ_BITPLANE_RECORD_PACKED);
      tensor rows_t(d_rows.data_handle(), {n, int64_t{dim}}, kF32);
      ASSERT_EQ(cuvsIvfRabitqBitplaneUpdateRows(res, loaded.index, rows_t.get(), kDatasetOrder),
                CUVS_SUCCESS)
        << last_error();
      rt::expect_identical(owning_search(res, loaded.index, q, nq, dim, radius, true),
                           owning_search(res, aligned.index, q, nq, dim, radius, true));
    }

    // an unknown layout
    p->refine_records = static_cast<cuvsIvfRabitqBitplaneRecordLayout>(7);
    {
      c_index bad;
      tensor dt(d_rows.data_handle(), {n, int64_t{dim}}, kF32);
      EXPECT_EQ(cuvsIvfRabitqBitplaneBuild(res, p, dt.get(), bad.index), CUVS_ERROR);
    }
    EXPECT_EQ(cuvsIvfRabitqBitplaneIndexParamsDestroy(p), CUVS_SUCCESS);
  }
  EXPECT_EQ(cuvsResourcesDestroy(res), CUVS_SUCCESS);
}

/**
 * Rows in the index's order (the build's file in every io mode, or device rows) give the answer of
 * the dataset-order rows and rows in the other order are rejected;
 * cuvsIvfRabitqBitplaneRowPositions inverts the id map; cuvsIvfRabitqBitplaneReorderRows writes the
 * build's file byte for byte.
 */
TEST(IvfRabitqBitplaneC, RowOrders)
{
  raft::resources rr;
  auto stream     = raft::resource::get_cuda_stream(rr);
  const int64_t n = 3000, nq = 25;
  const uint32_t dim = 64;
  auto data          = make_data(n, nq, dim, 29);
  auto dist = distances(rr, data.rows, data.queries, dim, DistanceType::L2Expanded, nullptr);
  const float radius = median(rt::kth_radii(dist, n, nq, DistanceType::L2Expanded, 30));
  auto d_rows        = bt::to_device(rr, data.rows, n, dim);
  auto d_queries     = bt::to_device(rr, data.queries, nq, dim);
  float* q           = d_queries.data_handle();
  const size_t row_b = dim * sizeof(float);
  bt::temp_file dataset_file("ivf_rabitq_bitplane_c_dataset_rows");
  bt::temp_file ordered_file("ivf_rabitq_bitplane_c_index_rows");
  bt::temp_file reordered_file("ivf_rabitq_bitplane_c_reordered_rows");
  bt::write_bin_file(dataset_file.path, data.rows.data(), n, dim, sizeof(float), 8);
  auto file_bytes = [](const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    EXPECT_TRUE(f.good()) << "cannot read " << path;
    return std::vector<char>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  };
  auto order_of = [](cuvsIvfRabitqBitplaneIndex_t index) {
    auto order = static_cast<cuvsIvfRabitqBitplaneRowOrder>(7);
    EXPECT_EQ(cuvsIvfRabitqBitplaneIndexGetRowsOrder(index, &order), CUVS_SUCCESS) << last_error();
    return order;
  };

  cuvsResources_t res;
  ASSERT_EQ(cuvsResourcesCreate(&res), CUVS_SUCCESS);
  {
    cuvsIvfRabitqBitplaneIndexParams_t p;
    ASSERT_EQ(cuvsIvfRabitqBitplaneIndexParamsCreate(&p), CUVS_SUCCESS);
    EXPECT_EQ(p->row_file_path, nullptr);
    p->metric        = L2Expanded;
    p->n_lists       = 16;
    p->row_file_path = ordered_file.path.c_str();
    c_index idx(res, p, d_rows.data_handle(), n, dim);
    EXPECT_EQ(cuvsIvfRabitqBitplaneIndexParamsDestroy(p), CUVS_SUCCESS);
    EXPECT_EQ(order_of(idx.index), kDatasetOrder);  // the build attaches its device dataset
    const auto want = owning_search(res, idx.index, q, nq, dim, radius, true);
    EXPECT_GT(want.indices.size(), 0u);

    // the build's file: a header (rows, dim), then the rows by position
    const auto ordered = file_bytes(ordered_file.path);
    ASSERT_EQ(ordered.size(), 8 + n * row_b);
    uint32_t header[2];
    std::memcpy(header, ordered.data(), sizeof(header));
    EXPECT_EQ(header[0], uint32_t(n));
    EXPECT_EQ(header[1], dim);

    // the positions of every dataset id, and of ids not in the index
    std::vector<int64_t> ids(n + 3);
    std::iota(ids.begin(), ids.begin() + n, int64_t{0});
    ids[n]           = n;
    ids[n + 1]       = n + 1000;
    ids[n + 2]       = -1;
    const auto n_ids = static_cast<int64_t>(ids.size());
    rmm::device_uvector<int64_t> d_ids(n_ids, stream), d_pos(n_ids, stream);
    raft::update_device(d_ids.data(), ids.data(), n_ids, stream);
    raft::resource::sync_stream(rr);
    tensor ids_t(d_ids.data(), {n_ids}, kI64), pos_t(d_pos.data(), {n_ids}, kI64);
    ASSERT_EQ(cuvsIvfRabitqBitplaneRowPositions(res, idx.index, ids_t.get(), pos_t.get()),
              CUVS_SUCCESS)
      << last_error();
    ASSERT_EQ(cuvsStreamSync(res), CUVS_SUCCESS);
    std::vector<int64_t> pos(n_ids);
    raft::update_host(pos.data(), d_pos.data(), n_ids, stream);
    raft::resource::sync_stream(rr);
    std::vector<int64_t> seen(n, 0);
    for (int64_t i = 0; i < n; i++) {
      ASSERT_GE(pos[i], 0) << "id " << i;
      ASSERT_LT(pos[i], n) << "id " << i;
      seen[pos[i]]++;
      // record pos[i] of the build's file is dataset row i
      ASSERT_EQ(std::memcmp(ordered.data() + 8 + pos[i] * row_b, data.rows.data() + i * dim, row_b),
                0)
        << "id " << i;
    }
    EXPECT_EQ(std::count(seen.begin(), seen.end(), 1), n) << "the positions are a permutation";
    EXPECT_EQ(pos[n], -1);
    EXPECT_EQ(pos[n + 1], -1);
    EXPECT_EQ(pos[n + 2], -1);
    tensor short_t(d_pos.data(), {n}, kI64);
    EXPECT_EQ(cuvsIvfRabitqBitplaneRowPositions(res, idx.index, ids_t.get(), short_t.get()),
              CUVS_ERROR);  // one position per id

    // the build's file in the index's order, every io mode, and device rows in that order: the
    // answer of the device rows
    for (auto io_mode : {CUVS_IVF_RABITQ_BITPLANE_IO_PINNED,
                         CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED,
                         CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT}) {
      SCOPED_TRACE(testing::Message() << "io mode " << int(io_mode));
      ASSERT_EQ(cuvsIvfRabitqBitplaneUpdateRowsFromFile(
                  res, idx.index, ordered_file.path.c_str(), 8, io_mode, kIndexOrder, 0),
                CUVS_SUCCESS)
        << last_error();
      EXPECT_EQ(order_of(idx.index), kIndexOrder);
      rt::expect_identical(owning_search(res, idx.index, q, nq, dim, radius, true), want);
    }
    std::vector<float> by_position(n * dim);
    std::memcpy(by_position.data(), ordered.data() + 8, n * row_b);
    auto d_by_position = bt::to_device(rr, by_position, n, dim);
    tensor by_position_t(d_by_position.data_handle(), {n, int64_t{dim}}, kF32);
    ASSERT_EQ(cuvsIvfRabitqBitplaneUpdateRows(res, idx.index, by_position_t.get(), kIndexOrder),
              CUVS_SUCCESS)
      << last_error();
    EXPECT_EQ(order_of(idx.index), kIndexOrder);
    rt::expect_identical(owning_search(res, idx.index, q, nq, dim, radius, true), want);

    // rows in the other order (a file, or device rows) fail at an order witness; an unknown order
    // is rejected
    tensor dataset_rows_t(d_rows.data_handle(), {n, int64_t{dim}}, kF32);
    EXPECT_EQ(cuvsIvfRabitqBitplaneUpdateRows(res, idx.index, dataset_rows_t.get(), kIndexOrder),
              CUVS_ERROR);
    EXPECT_EQ(cuvsIvfRabitqBitplaneUpdateRows(res, idx.index, by_position_t.get(), kDatasetOrder),
              CUVS_ERROR);
    EXPECT_EQ(cuvsIvfRabitqBitplaneUpdateRowsFromFile(res,
                                                      idx.index,
                                                      dataset_file.path.c_str(),
                                                      8,
                                                      CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED,
                                                      kIndexOrder,
                                                      0),
              CUVS_ERROR);
    EXPECT_EQ(cuvsIvfRabitqBitplaneUpdateRowsFromFile(res,
                                                      idx.index,
                                                      ordered_file.path.c_str(),
                                                      8,
                                                      CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED,
                                                      kDatasetOrder,
                                                      0),
              CUVS_ERROR);
    const auto bad_order = static_cast<cuvsIvfRabitqBitplaneRowOrder>(7);
    EXPECT_EQ(cuvsIvfRabitqBitplaneUpdateRowsFromFile(res,
                                                      idx.index,
                                                      dataset_file.path.c_str(),
                                                      8,
                                                      CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED,
                                                      bad_order,
                                                      0),
              CUVS_ERROR);
    EXPECT_EQ(cuvsIvfRabitqBitplaneUpdateRows(res, idx.index, by_position_t.get(), bad_order),
              CUVS_ERROR);
    ASSERT_EQ(cuvsIvfRabitqBitplaneUpdateRowsFromFile(res,
                                                      idx.index,
                                                      dataset_file.path.c_str(),
                                                      8,
                                                      CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED,
                                                      kDatasetOrder,
                                                      0),
              CUVS_SUCCESS)
      << last_error();
    EXPECT_EQ(order_of(idx.index), kDatasetOrder);
    rt::expect_identical(owning_search(res, idx.index, q, nq, dim, radius, true), want);

    // the dataset-order file reordered: the build's file byte for byte, with the whole output in
    // one buffer or 64 rows at a time, in every io mode
    for (auto [io_mode, buffer_bytes] :
         {std::pair{CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED, uint64_t{0}},
          std::pair{CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT, uint64_t{64 * row_b}},
          std::pair{CUVS_IVF_RABITQ_BITPLANE_IO_PINNED, uint64_t{64 * row_b}}}) {
      SCOPED_TRACE(testing::Message() << "io mode " << int(io_mode) << ", buffer " << buffer_bytes);
      ASSERT_EQ(cuvsIvfRabitqBitplaneReorderRows(res,
                                                 idx.index,
                                                 dataset_file.path.c_str(),
                                                 8,
                                                 io_mode,
                                                 0,
                                                 reordered_file.path.c_str(),
                                                 buffer_bytes),
                CUVS_SUCCESS)
        << last_error();
      EXPECT_TRUE(file_bytes(reordered_file.path) == ordered);
    }
    // an output that is the input (also through its .tmp name) is refused, the input unchanged
    const auto dataset_bytes = file_bytes(dataset_file.path);
    EXPECT_EQ(cuvsIvfRabitqBitplaneReorderRows(res,
                                               idx.index,
                                               dataset_file.path.c_str(),
                                               8,
                                               CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED,
                                               0,
                                               dataset_file.path.c_str(),
                                               0),
              CUVS_ERROR);
    EXPECT_TRUE(file_bytes(dataset_file.path) == dataset_bytes);
    // the input must be in dataset order (the index-ordered file fails at a witness); an unknown
    // io mode
    EXPECT_EQ(cuvsIvfRabitqBitplaneReorderRows(res,
                                               idx.index,
                                               ordered_file.path.c_str(),
                                               8,
                                               CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED,
                                               0,
                                               reordered_file.path.c_str(),
                                               0),
              CUVS_ERROR);
    EXPECT_EQ(cuvsIvfRabitqBitplaneReorderRows(res,
                                               idx.index,
                                               dataset_file.path.c_str(),
                                               8,
                                               static_cast<cuvsIvfRabitqBitplaneIoMode>(7),
                                               0,
                                               reordered_file.path.c_str(),
                                               0),
              CUVS_ERROR);
  }
  EXPECT_EQ(cuvsResourcesDestroy(res), CUVS_SUCCESS);
}

/**
 * Refine levels from a level file (loaded with the index in every io mode, or attached to a built
 * index) give the answers of pinned levels and take no pinned memory unless pinned; a level file
 * of another index or with no level to serve is rejected, and a refused serialize of an index
 * whose levels are on the file leaves the existing index file unchanged.
 */
TEST(IvfRabitqBitplaneC, LevelFiles)
{
  raft::resources rr;
  const int64_t n = 3000, nq = 25;
  const uint32_t dim = 96;
  auto data          = make_data(n, nq, dim, 41);
  auto dist = distances(rr, data.rows, data.queries, dim, DistanceType::L2Expanded, nullptr);
  const float radius = median(rt::kth_radii(dist, n, nq, DistanceType::L2Expanded, 30));
  auto d_rows        = bt::to_device(rr, data.rows, n, dim);
  auto d_queries     = bt::to_device(rr, data.queries, nq, dim);
  float* q           = d_queries.data_handle();
  bt::temp_file index_file("ivf_rabitq_bitplane_c_level_index");
  bt::temp_file level_file("ivf_rabitq_bitplane_c_level_file");
  bt::temp_file other_level_file("ivf_rabitq_bitplane_c_other_level_file");
  auto file_bytes = [](const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    EXPECT_TRUE(f.good()) << "cannot read " << path;
    return std::vector<char>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  };
  auto pinned_bytes = [](cuvsIvfRabitqBitplaneIndex_t index) {
    uint64_t bytes = ~uint64_t{0};
    EXPECT_EQ(cuvsIvfRabitqBitplaneIndexGetPinnedBytes(index, &bytes), CUVS_SUCCESS)
      << last_error();
    return bytes;
  };
  tensor rows_t(d_rows.data_handle(), {n, int64_t{dim}}, kF32);

  cuvsResources_t res;
  ASSERT_EQ(cuvsResourcesCreate(&res), CUVS_SUCCESS);
  {
    // levels {2, 2, 2}, levels 1 and 2 in pinned host memory
    cuvsIvfRabitqBitplaneIndexParams_t p;
    ASSERT_EQ(cuvsIvfRabitqBitplaneIndexParamsCreate(&p), CUVS_SUCCESS);
    p->metric        = L2Expanded;
    p->n_lists       = 16;
    p->device_levels = 1;
    c_index idx(res, p, d_rows.data_handle(), n, dim);
    cuvsIvfRabitqBitplaneMemory m;
    ASSERT_EQ(
      cuvsIvfRabitqBitplaneEstimateMemory(p, n, dim, sizeof(float), nullptr, nullptr, 0, &m),
      CUVS_SUCCESS)
      << last_error();
    const uint64_t host_levels = m.host_bytes;  // levels 1 and 2 (the id map is on the device)
    EXPECT_GE(pinned_bytes(idx.index), host_levels);
    const uint32_t one = 1;
    cuvsIvfRabitqBitplaneMemory m1;
    ASSERT_EQ(cuvsIvfRabitqBitplaneEstimateMemory(p, n, dim, sizeof(float), &one, nullptr, 0, &m1),
              CUVS_SUCCESS)
      << last_error();
    const uint64_t level1 = m1.host_bytes;  // level 1 in pinned host memory, level 2 on the file
    EXPECT_LT(level1, host_levels);
    EXPECT_EQ(m1.file_bytes, host_levels - level1);
    std::vector<rt::host_csr> want;
    for (bool exact : {false, true}) {
      want.push_back(owning_search(res, idx.index, q, nq, dim, radius, exact));
    }
    EXPECT_GT(want[1].indices.size(), 0u);
    auto expect_same_answers = [&](cuvsIvfRabitqBitplaneIndex_t index) {
      for (bool exact : {false, true}) {
        rt::expect_identical(owning_search(res, index, q, nq, dim, radius, exact), want[exact]);
      }
    };

    ASSERT_EQ(cuvsIvfRabitqBitplaneWriteLevelFile(res, idx.index, level_file.path.c_str()),
              CUVS_SUCCESS)
      << last_error();
    ASSERT_EQ(cuvsIvfRabitqBitplaneSerialize(res, index_file.path.c_str(), idx.index), CUVS_SUCCESS)
      << last_error();
    const auto saved = file_bytes(index_file.path);

    // loaded with the level file, every placement: both refine levels on the file (buffered,
    // direct), level 1 pinned and level 2 on the file, both pinned
    struct placement_case {
      cuvsIvfRabitqBitplaneIoMode io_mode;
      uint32_t host;
    };
    for (const auto& c : {placement_case{CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED, 0},
                          placement_case{CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT, 0},
                          placement_case{CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED, 1},
                          placement_case{CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED, 2}}) {
      SCOPED_TRACE(testing::Message()
                   << "io mode " << int(c.io_mode) << ", host_levels " << c.host);
      const cuvsIvfRabitqBitplaneLevelFile lf{level_file.path.c_str(), c.io_mode, 0, c.host};
      c_index loaded;
      ASSERT_EQ(cuvsIvfRabitqBitplaneDeserializeWithPlacement(
                  res, index_file.path.c_str(), nullptr, nullptr, &lf, loaded.index),
                CUVS_SUCCESS)
        << last_error();
      uint32_t host = 99;
      ASSERT_EQ(cuvsIvfRabitqBitplaneIndexGetPlacement(loaded.index, nullptr, &host, nullptr),
                CUVS_SUCCESS);
      EXPECT_EQ(host, c.host);
      const uint64_t pinned = c.host == 0 ? 0 : c.host == 1 ? level1 : host_levels;
      if (pinned > 0) {
        EXPECT_GE(pinned_bytes(loaded.index), pinned);
        EXPECT_LE(pinned_bytes(loaded.index), pinned + 4096);
      } else {
        EXPECT_EQ(pinned_bytes(loaded.index), 0u) << "no pinned memory for levels on the file";
      }
      ASSERT_EQ(cuvsIvfRabitqBitplaneUpdateRows(res, loaded.index, rows_t.get(), kDatasetOrder),
                CUVS_SUCCESS)
        << last_error();
      expect_same_answers(loaded.index);
      if (c.host < 2) {
        // levels on the file cannot be saved: refused before the file is opened
        EXPECT_EQ(cuvsIvfRabitqBitplaneSerialize(res, index_file.path.c_str(), loaded.index),
                  CUVS_ERROR);
        EXPECT_TRUE(file_bytes(index_file.path) == saved);
      }
    }

    // attached to the built index: its pinned levels are freed (both on the file), level 1 is read
    // back, then both are
    for (uint32_t host : {0u, 1u, 2u}) {
      SCOPED_TRACE(testing::Message() << "attach, host_levels " << host);
      const cuvsIvfRabitqBitplaneLevelFile lf{
        level_file.path.c_str(), CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED, 2, host};
      ASSERT_EQ(cuvsIvfRabitqBitplaneUpdateLevels(res, idx.index, &lf), CUVS_SUCCESS)
        << last_error();
      const uint64_t pinned = host == 0 ? 0 : host == 1 ? level1 : host_levels;
      EXPECT_GE(pinned_bytes(idx.index), pinned);
      EXPECT_LE(pinned_bytes(idx.index), pinned + (host > 0 ? 4096 : 0));
      expect_same_answers(idx.index);
    }

    // another index's level file; a level file with nothing to serve (every level on the device);
    // unknown io modes, missing files and paths
    p->n_lists = 32;
    {
      c_index other(res, p, d_rows.data_handle(), n, dim);
      ASSERT_EQ(
        cuvsIvfRabitqBitplaneWriteLevelFile(res, other.index, other_level_file.path.c_str()),
        CUVS_SUCCESS)
        << last_error();
    }
    const cuvsIvfRabitqBitplaneLevelFile other_lf{
      other_level_file.path.c_str(), CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED, 0};
    EXPECT_EQ(cuvsIvfRabitqBitplaneUpdateLevels(res, idx.index, &other_lf), CUVS_ERROR);
    {
      c_index loaded;
      EXPECT_EQ(cuvsIvfRabitqBitplaneDeserializeWithPlacement(
                  res, index_file.path.c_str(), nullptr, nullptr, &other_lf, loaded.index),
                CUVS_ERROR);
      const uint32_t every_level = 3;
      const cuvsIvfRabitqBitplaneLevelFile lf{
        level_file.path.c_str(), CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED, 0};
      EXPECT_EQ(cuvsIvfRabitqBitplaneDeserializeWithPlacement(
                  res, index_file.path.c_str(), &every_level, nullptr, &lf, loaded.index),
                CUVS_ERROR);
    }
    const cuvsIvfRabitqBitplaneLevelFile bad_mode{
      level_file.path.c_str(), static_cast<cuvsIvfRabitqBitplaneIoMode>(7), 0};
    EXPECT_EQ(cuvsIvfRabitqBitplaneUpdateLevels(res, idx.index, &bad_mode), CUVS_ERROR);
    // pinned levels are given by host_levels, not by an io mode; at most the refine levels
    const cuvsIvfRabitqBitplaneLevelFile pinned_mode{
      level_file.path.c_str(), CUVS_IVF_RABITQ_BITPLANE_IO_PINNED, 0};
    EXPECT_EQ(cuvsIvfRabitqBitplaneUpdateLevels(res, idx.index, &pinned_mode), CUVS_ERROR);
    const cuvsIvfRabitqBitplaneLevelFile too_many{
      level_file.path.c_str(), CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED, 0, 3};
    EXPECT_EQ(cuvsIvfRabitqBitplaneUpdateLevels(res, idx.index, &too_many), CUVS_ERROR);
    EXPECT_NE(last_error().find("host_levels"), std::string::npos) << last_error();
    const auto missing = level_file.path + ".missing";
    const cuvsIvfRabitqBitplaneLevelFile missing_lf{
      missing.c_str(), CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED, 0};
    EXPECT_EQ(cuvsIvfRabitqBitplaneUpdateLevels(res, idx.index, &missing_lf), CUVS_ERROR);
    const cuvsIvfRabitqBitplaneLevelFile no_path{nullptr, CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED, 0};
    EXPECT_EQ(cuvsIvfRabitqBitplaneUpdateLevels(res, idx.index, &no_path), CUVS_ERROR);
    EXPECT_EQ(cuvsIvfRabitqBitplaneUpdateLevels(res, idx.index, nullptr), CUVS_ERROR);
    EXPECT_EQ(cuvsIvfRabitqBitplaneWriteLevelFile(res, idx.index, nullptr), CUVS_ERROR);
    EXPECT_EQ(cuvsIvfRabitqBitplaneIndexGetPinnedBytes(idx.index, nullptr), CUVS_ERROR);
    expect_same_answers(idx.index);  // the failed attaches left the levels as they were
    EXPECT_EQ(cuvsIvfRabitqBitplaneIndexParamsDestroy(p), CUVS_SUCCESS);
  }
  EXPECT_EQ(cuvsResourcesDestroy(res), CUVS_SUCCESS);
}

/**
 * A gap-rule calibration through the C API survives serialization, applies only to its index (or,
 * uniform, to its metric), and its margins keep at least 98% of the certified rule's pairs; the cap
 * rule, missing ground truth and no radii are errors.
 */
TEST(IvfRabitqBitplaneRangeCCalibration, CalibrateSerializeAndSearch)
{
  raft::resources rr;
  auto stream     = raft::resource::get_cuda_stream(rr);
  const int64_t n = 8000, n_tune = 300, n_test = 100;
  const uint32_t dim = 64;
  const auto metric  = DistanceType::L2Expanded;
  auto all           = make_data(n, n_tune + n_test, dim, 11);
  std::vector<float> tune(all.queries.begin(), all.queries.begin() + n_tune * dim);
  std::vector<float> test(all.queries.begin() + n_tune * dim, all.queries.end());
  auto dist           = distances(rr, all.rows, tune, dim, metric, nullptr);
  const float r_small = median(rt::kth_radii(dist, n, n_tune, metric, 10));
  const float r_large = median(rt::kth_radii(dist, n, n_tune, metric, 40));
  auto d_rows         = bt::to_device(rr, all.rows, n, dim);
  auto d_tune         = bt::to_device(rr, tune, n_tune, dim);
  auto d_test         = bt::to_device(rr, test, n_test, dim);

  // ground truth at the loosest radius from the fp64 distances
  std::vector<int64_t> gt_offsets{0}, gt_indices;
  std::vector<float> gt_distances;
  for (int64_t qi = 0; qi < n_tune; qi++) {
    for (int64_t x = 0; x < n; x++) {
      if (dist[qi * n + x] <= r_large) {
        gt_indices.push_back(x);
        gt_distances.push_back(static_cast<float>(dist[qi * n + x]));
      }
    }
    gt_offsets.push_back(gt_indices.size());
  }
  auto d_go = bt::to_device(rr, gt_offsets);
  auto d_gi = bt::to_device(rr, gt_indices);
  auto d_gd = bt::to_device(rr, gt_distances);

  cuvsResources_t res;
  ASSERT_EQ(cuvsResourcesCreate(&res), CUVS_SUCCESS);
  {
    c_index idx(res, d_rows.data_handle(), n, dim, L2Expanded, 64);
    tensor tq(d_tune.data_handle(), {n_tune, int64_t{dim}}, kF32);
    tensor go(d_go.data_handle(), {n_tune + 1}, kI64);
    tensor gi(d_gi.data_handle(), {int64_t(gt_indices.size())}, kI64);
    tensor gd(d_gd.data_handle(), {int64_t(gt_distances.size())}, kF32);

    float radii[2] = {r_large, r_small};
    cuvsRangeCalibrationParams_t cp;
    ASSERT_EQ(cuvsRangeCalibrationParamsCreate(&cp), CUVS_SUCCESS);
    cp->radii   = radii;
    cp->n_radii = 2;
    cuvsRangeCalibration_t cal;
    ASSERT_EQ(cuvsRangeCalibrationCreate(&cal), CUVS_SUCCESS);
    ASSERT_EQ(cuvsIvfRabitqBitplaneCalibrateRange(
                res, cp, idx.index, tq.get(), go.get(), gi.get(), gd.get(), cal),
              CUVS_SUCCESS)
      << last_error();
    uint32_t n_points = 0;
    ASSERT_EQ(cuvsRangeCalibrationGetNPoints(cal, &n_points), CUVS_SUCCESS);
    ASSERT_EQ(n_points, 2u);
    std::vector<float> cr(2), cm(2);
    std::vector<int64_t> cn(2);
    ASSERT_EQ(cuvsRangeCalibrationGetPoints(cal, cr.data(), cm.data(), cn.data()), CUVS_SUCCESS);
    EXPECT_EQ(cr[0], r_small);  // the most selective radius first
    EXPECT_EQ(cr[1], r_large);
    EXPECT_GT(cn[0], 0);
    EXPECT_GT(cn[1], 0);
    cuvsDistanceType m;
    cuvsRangeProbeRule rule = CUVS_RANGE_PROBE_RULE_CAP;
    ASSERT_EQ(cuvsRangeCalibrationGetInfo(cal, &m, nullptr, nullptr, &rule), CUVS_SUCCESS);
    EXPECT_EQ(m, L2Expanded);
    EXPECT_EQ(rule, CUVS_RANGE_PROBE_RULE_GAP);  // the bit-plane index calibrates the gap rule
    uint32_t n_spreads = 99;
    ASSERT_EQ(cuvsRangeCalibrationGetListSpreads(cal, &n_spreads, nullptr), CUVS_SUCCESS);
    EXPECT_EQ(n_spreads, 0u);
    bool is_cal = false;
    ASSERT_EQ(cuvsIvfRabitqBitplaneIsCalibrationOf(res, cal, idx.index, &is_cal), CUVS_SUCCESS);
    EXPECT_TRUE(is_cal);

    // the cap rule is not available for the bit-plane index
    cp->rule = CUVS_RANGE_PROBE_RULE_CAP;
    EXPECT_EQ(cuvsIvfRabitqBitplaneCalibrateRange(
                res, cp, idx.index, tq.get(), go.get(), gi.get(), gd.get(), cal),
              CUVS_ERROR);
    cp->rule = CUVS_RANGE_PROBE_RULE_AUTO;

    // the bit-plane index needs ground truth
    EXPECT_EQ(cuvsIvfRabitqBitplaneCalibrateRange(
                res, cp, idx.index, tq.get(), nullptr, nullptr, nullptr, cal),
              CUVS_ERROR);
    EXPECT_EQ(cuvsIvfRabitqBitplaneCalibrateRange(
                res, cp, idx.index, tq.get(), go.get(), nullptr, gd.get(), cal),
              CUVS_ERROR);

    // serialization round trip
    const std::string file = ::testing::TempDir() + "/ivf_rabitq_bitplane_calibration_c_" +
                             std::to_string(getpid()) + ".bin";
    ASSERT_EQ(cuvsRangeCalibrationSerialize(res, file.c_str(), cal), CUVS_SUCCESS) << last_error();
    cuvsRangeCalibration_t loaded;
    ASSERT_EQ(cuvsRangeCalibrationCreate(&loaded), CUVS_SUCCESS);
    ASSERT_EQ(cuvsRangeCalibrationDeserialize(res, file.c_str(), loaded), CUVS_SUCCESS)
      << last_error();
    std::remove(file.c_str());
    std::vector<float> lr(2), lm(2);
    ASSERT_EQ(cuvsRangeCalibrationGetPoints(loaded, lr.data(), lm.data(), nullptr), CUVS_SUCCESS);
    EXPECT_EQ(lr, cr);
    EXPECT_EQ(lm, cm);
    is_cal = false;
    ASSERT_EQ(cuvsIvfRabitqBitplaneIsCalibrationOf(res, loaded, idx.index, &is_cal), CUVS_SUCCESS);
    EXPECT_TRUE(is_cal);

    // margins on the device, then a calibrated search of held-out queries
    rmm::device_uvector<float> d_radii(n_test, stream);
    rmm::device_uvector<float> d_margins(n_test, stream);
    std::vector<float> h_radii(n_test, r_large);
    raft::update_device(d_radii.data(), h_radii.data(), n_test, stream);
    raft::resource::sync_stream(rr);
    tensor tr(d_radii.data(), {n_test}, kF32), tm(d_margins.data(), {n_test}, kF32);
    ASSERT_EQ(cuvsComputeProbeMargins(res, loaded, tr.get(), tm.get(), nullptr), CUVS_SUCCESS)
      << last_error();
    ASSERT_EQ(cuvsStreamSync(res), CUVS_SUCCESS);
    std::vector<float> h_margins(n_test);
    raft::update_host(h_margins.data(), d_margins.data(), n_test, stream);
    raft::resource::sync_stream(rr);
    for (float x : h_margins) {
      EXPECT_EQ(x, cm[1]);
    }
    auto certified =
      owning_search(res, idx.index, d_test.data_handle(), n_test, dim, r_large, true);
    auto calibrated = owning_search(
      res, idx.index, d_test.data_handle(), n_test, dim, r_large, true, d_margins.data());
    EXPECT_GE(pair_recall(calibrated, certified), 0.98);
    EXPECT_LE(calibrated.indices.size(), certified.indices.size());
    EXPECT_GT(certified.indices.size(), 0u);

    // a uniform calibration applies to any index of its metric
    cuvsRangeCalibration_t uniform;
    ASSERT_EQ(cuvsRangeCalibrationCreate(&uniform), CUVS_SUCCESS);
    ASSERT_EQ(cuvsRangeCalibrationSetUniform(uniform, L2Expanded, INFINITY), CUVS_SUCCESS);
    ASSERT_EQ(cuvsIvfRabitqBitplaneIsCalibrationOf(res, uniform, idx.index, &is_cal), CUVS_SUCCESS);
    EXPECT_TRUE(is_cal);
    ASSERT_EQ(cuvsRangeCalibrationSetUniform(uniform, InnerProduct, 0.5f), CUVS_SUCCESS);
    ASSERT_EQ(cuvsIvfRabitqBitplaneIsCalibrationOf(res, uniform, idx.index, &is_cal), CUVS_SUCCESS);
    EXPECT_FALSE(is_cal);  // another metric

    // a calibration of another index does not apply
    {
      c_index other(res, d_rows.data_handle(), n, dim, L2Expanded, 32);
      ASSERT_EQ(cuvsIvfRabitqBitplaneIsCalibrationOf(res, cal, other.index, &is_cal), CUVS_SUCCESS);
      EXPECT_FALSE(is_cal);
    }

    // no radii is an error
    cp->n_radii = 0;
    EXPECT_EQ(cuvsIvfRabitqBitplaneCalibrateRange(
                res, cp, idx.index, tq.get(), go.get(), gi.get(), gd.get(), cal),
              CUVS_ERROR);

    EXPECT_EQ(cuvsRangeCalibrationDestroy(uniform), CUVS_SUCCESS);
    EXPECT_EQ(cuvsRangeCalibrationDestroy(loaded), CUVS_SUCCESS);
    EXPECT_EQ(cuvsRangeCalibrationDestroy(cal), CUVS_SUCCESS);
    EXPECT_EQ(cuvsRangeCalibrationParamsDestroy(cp), CUVS_SUCCESS);
  }
  EXPECT_EQ(cuvsResourcesDestroy(res), CUVS_SUCCESS);
}

/**
 * A bitset filter with per-query device radii and NULL optional outputs gives the exact filtered
 * answer; invalid arguments and an empty index return CUVS_ERROR, invalid build parameters leave
 * the index empty, and a valid schedule then builds.
 */
TEST(IvfRabitqBitplaneRangeCArguments, FilterRadiiAndErrors)
{
  raft::resources rr;
  auto stream     = raft::resource::get_cuda_stream(rr);
  const int64_t n = 3000, nq = 25;
  const uint32_t dim = 64;
  auto data          = make_data(n, nq, dim, 3);
  std::vector<double> bounds;
  auto dist        = distances(rr, data.rows, data.queries, dim, DistanceType::L2Expanded, &bounds);
  const auto radii = rt::kth_radii(dist, n, nq, DistanceType::L2Expanded, 20);
  const int64_t cap = n * nq;
  auto d_rows       = bt::to_device(rr, data.rows, n, dim);
  auto d_queries    = bt::to_device(rr, data.queries, nq, dim);
  auto d_radii      = bt::to_device(rr, radii);
  rmm::device_uvector<int64_t> d_offsets(nq + 1, stream), d_indices(cap, stream), d_nn(2, stream);
  // the slots no row is written to (overflow, incomplete, no distances) hold defined values
  RAFT_CUDA_TRY(
    cudaMemsetAsync(d_indices.data(), 0xff, d_indices.size() * sizeof(int64_t), stream.get()));
  rmm::device_uvector<uint32_t> d_bits((n + 31) / 32, stream);
  std::vector<uint32_t> bits((n + 31) / 32, 0);
  std::vector<bool> keep(n);
  for (int64_t i = 0; i < n; i++) {
    keep[i] = i % 3 != 0;
    if (keep[i]) { bits[i / 32] |= 1u << (i % 32); }
  }
  raft::update_device(d_bits.data(), bits.data(), bits.size(), stream);
  RAFT_CUDA_TRY(cudaMemsetAsync(d_nn.data(), 0, 2 * sizeof(int64_t), stream.get()));
  raft::resource::sync_stream(rr);

  cuvsResources_t res;
  ASSERT_EQ(cuvsResourcesCreate(&res), CUVS_SUCCESS);
  {
    c_index idx(res, d_rows.data_handle(), n, dim, L2Expanded, 16);
    cuvsIvfRabitqBitplaneRangeSearchParams_t sp;
    ASSERT_EQ(cuvsIvfRabitqBitplaneRangeSearchParamsCreate(&sp), CUVS_SUCCESS);
    sp->exact = true;
    tensor q(d_queries.data_handle(), {nq, int64_t{dim}}, kF32),
      r(d_radii.data_handle(), {nq}, kF32);
    tensor offs(d_offsets.data(), {nq + 1}, kI64), inds(d_indices.data(), {cap}, kI64);
    tensor nn(d_nn.data(), {1}, kI64), bitset(d_bits.data(), {int64_t(bits.size())}, kU32);
    cuvsFilter filter{reinterpret_cast<uintptr_t>(bitset.get()), BITSET};

    // per-query device radii, a bitset filter, no distances and no status
    ASSERT_EQ(cuvsIvfRabitqBitplaneRangeSearch(res,
                                               sp,
                                               idx.index,
                                               q.get(),
                                               r.get(),
                                               nullptr,
                                               offs.get(),
                                               inds.get(),
                                               nullptr,
                                               nn.get(),
                                               nullptr,
                                               nullptr,
                                               filter),
              CUVS_SUCCESS)
      << last_error();
    ASSERT_EQ(cuvsStreamSync(res), CUVS_SUCCESS);
    auto got = rt::to_host_csr(rr, d_offsets.data(), nq, d_indices.data(), nullptr);
    got.distances.clear();
    auto ref = rt::make_reference(dist, n, nq, DistanceType::L2Expanded, radii, 0, &keep, &bounds);
    auto qy  = rt::check_answer(got, ref, {}, 1e-5);
    EXPECT_EQ(qy.false_pairs, 0);
    EXPECT_GE(qy.pair_recall, 0.999);
    for (auto x : got.indices) {
      EXPECT_TRUE(keep[x]) << "filtered index " << x << " returned";
    }

    // a BITSET filter without a tensor, or with fewer words than the index's rows need
    auto filtered_search = [&](cuvsFilter f) {
      return cuvsIvfRabitqBitplaneRangeSearch(res,
                                              sp,
                                              idx.index,
                                              q.get(),
                                              r.get(),
                                              nullptr,
                                              offs.get(),
                                              inds.get(),
                                              nullptr,
                                              nn.get(),
                                              nullptr,
                                              nullptr,
                                              f);
    };
    EXPECT_EQ(filtered_search(cuvsFilter{0, BITSET}), CUVS_ERROR);
    tensor short_bitset(d_bits.data(), {int64_t(bits.size()) - 1}, kU32);
    EXPECT_EQ(filtered_search(cuvsFilter{reinterpret_cast<uintptr_t>(short_bitset.get()), BITSET}),
              CUVS_ERROR);

    // argument errors are reported, not thrown
    auto search = [&](DLManagedTensor* queries, DLManagedTensor* radii_t, DLManagedTensor* n_nb) {
      return cuvsIvfRabitqBitplaneRangeSearch(res,
                                              sp,
                                              idx.index,
                                              queries,
                                              radii_t,
                                              nullptr,
                                              offs.get(),
                                              inds.get(),
                                              nullptr,
                                              n_nb,
                                              nullptr,
                                              nullptr,
                                              kNoFilter);
    };
    tensor nn2(d_nn.data(), {2}, kI64);
    EXPECT_EQ(search(q.get(), r.get(), nn2.get()), CUVS_ERROR);  // n_neighbors has 2 elements
    std::vector<float> host_radii(nq, 1.f);
    tensor hr(host_radii.data(), {nq}, kF32, kDLCPU);
    EXPECT_EQ(search(q.get(), hr.get(), nn.get()), CUVS_ERROR);  // host radii: a single radius
    tensor q16(d_queries.data_handle(), {nq, int64_t{dim}}, kF16);
    EXPECT_EQ(search(q16.get(), r.get(), nn.get()), CUVS_ERROR);  // queries must be float32
    tensor q8(d_queries.data_handle(), {nq, int64_t{dim}}, kI8);
    EXPECT_EQ(search(q8.get(), r.get(), nn.get()), CUVS_ERROR);
    tensor q_dim(d_queries.data_handle(), {nq, int64_t{dim} - 1}, kF32);
    EXPECT_EQ(search(q_dim.get(), r.get(), nn.get()), CUVS_ERROR);  // dimension mismatch

    // an empty index
    {
      c_index empty;
      DLDataType dtype{kDLFloat, 32, 1};
      ASSERT_EQ(cuvsIvfRabitqBitplaneIndexGetDtype(empty.index, &dtype), CUVS_SUCCESS);
      EXPECT_EQ(dtype.bits, 0);
      int64_t size = 0;
      EXPECT_EQ(cuvsIvfRabitqBitplaneIndexGetSize(empty.index, &size), CUVS_ERROR);
      EXPECT_EQ(
        try_owning_search(res, empty.index, d_queries.data_handle(), nq, dim, 1.f, true, nullptr),
        CUVS_ERROR);
      bool is_cal = true;
      cuvsRangeCalibration_t uniform;
      ASSERT_EQ(cuvsRangeCalibrationCreate(&uniform), CUVS_SUCCESS);
      EXPECT_EQ(cuvsIvfRabitqBitplaneIsCalibrationOf(res, uniform, empty.index, &is_cal),
                CUVS_ERROR);
      EXPECT_EQ(cuvsRangeCalibrationDestroy(uniform), CUVS_SUCCESS);
      bt::temp_file f("ivf_rabitq_bitplane_c_empty");
      EXPECT_EQ(cuvsIvfRabitqBitplaneSerialize(res, f.path.c_str(), empty.index), CUVS_ERROR);
    }

    // invalid build parameters leave the index empty
    {
      c_index bad;
      cuvsIvfRabitqBitplaneIndexParams_t p;
      ASSERT_EQ(cuvsIvfRabitqBitplaneIndexParamsCreate(&p), CUVS_SUCCESS);
      p->n_lists = 16;
      tensor d(d_rows.data_handle(), {n, int64_t{dim}}, kF32);
      p->n_levels      = 2;
      p->level_bits[0] = 3;  // level 0 has 1, 2 or 4 bits
      p->level_bits[1] = 3;
      EXPECT_EQ(cuvsIvfRabitqBitplaneBuild(res, p, d.get(), bad.index), CUVS_ERROR);
      p->n_levels = CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS + 1;
      EXPECT_EQ(cuvsIvfRabitqBitplaneBuild(res, p, d.get(), bad.index), CUVS_ERROR);
      p->n_levels = 0;
      p->rotation = static_cast<cuvsIvfRabitqBitplaneRotation>(7);
      EXPECT_EQ(cuvsIvfRabitqBitplaneBuild(res, p, d.get(), bad.index), CUVS_ERROR);
      p->rotation = CUVS_IVF_RABITQ_BITPLANE_ROTATION_HAAR;
      tensor d8(d_rows.data_handle(), {n, int64_t{dim}}, kI8);
      EXPECT_EQ(cuvsIvfRabitqBitplaneBuild(res, p, d8.get(), bad.index), CUVS_ERROR);
      DLDataType dtype{kDLFloat, 32, 1};
      ASSERT_EQ(cuvsIvfRabitqBitplaneIndexGetDtype(bad.index, &dtype), CUVS_SUCCESS);
      EXPECT_EQ(dtype.bits, 0);
      // a valid schedule after the failures
      p->n_levels       = 3;
      p->bits_per_dim   = 5;
      p->level_bits[0]  = 1;
      p->level_bits[1]  = 2;
      p->level_bits[2]  = 2;
      p->level0_factors = CUVS_IVF_RABITQ_BITPLANE_FACTOR_FLOAT16;
      p->rotation       = CUVS_IVF_RABITQ_BITPLANE_ROTATION_FHT_KAC;
      ASSERT_EQ(cuvsIvfRabitqBitplaneBuild(res, p, d.get(), bad.index), CUVS_SUCCESS)
        << last_error();
      uint32_t n_levels = 0, level_bits[CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS]{};
      ASSERT_EQ(cuvsIvfRabitqBitplaneIndexGetLevelBits(bad.index, &n_levels, level_bits),
                CUVS_SUCCESS);
      EXPECT_EQ(std::vector<uint32_t>(level_bits, level_bits + n_levels),
                (std::vector<uint32_t>{1, 2, 2}));
      auto h = owning_search(res, bad.index, d_queries.data_handle(), nq, dim, radii[0], true);
      expect_exact_answer(
        h,
        rt::make_reference(dist, n, nq, DistanceType::L2Expanded, {radii[0]}, 0, nullptr, &bounds));
      EXPECT_EQ(cuvsIvfRabitqBitplaneIndexParamsDestroy(p), CUVS_SUCCESS);
    }

    // an unknown scan kernel
    sp->kernel = static_cast<cuvsIvfRabitqBitplaneScanKernel>(9);
    EXPECT_EQ(search(q.get(), r.get(), nn.get()), CUVS_ERROR);
    EXPECT_EQ(cuvsIvfRabitqBitplaneRangeSearchParamsDestroy(sp), CUVS_SUCCESS);
  }
  EXPECT_EQ(cuvsResourcesDestroy(res), CUVS_SUCCESS);
}

/**
 * The caller-owned form appends at the first free slot without touching earlier slots, handles no
 * queries, and reports incomplete queries whose rows the owning form completes; indexes built with
 * host placements, the rescale search or Lloyd's k-means give exact answers.
 */
TEST(IvfRabitqBitplaneRangeC, ProtocolEdgesAndBuildOptions)
{
  raft::resources rr;
  auto stream     = raft::resource::get_cuda_stream(rr);
  const int64_t n = 3000, nq = 30;
  const uint32_t dim = 64;
  auto data          = make_data(n, nq, dim, 31);
  std::vector<double> bounds;
  auto dist    = distances(rr, data.rows, data.queries, dim, DistanceType::L2Expanded, &bounds);
  float radius = median(rt::kth_radii(dist, n, nq, DistanceType::L2Expanded, 40));
  const auto ref =
    rt::make_reference(dist, n, nq, DistanceType::L2Expanded, {radius}, 0, nullptr, &bounds);
  auto d_rows    = bt::to_device(rr, data.rows, n, dim);
  auto d_queries = bt::to_device(rr, data.queries, nq, dim);
  float* q       = d_queries.data_handle();

  cuvsResources_t res;
  ASSERT_EQ(cuvsResourcesCreate(&res), CUVS_SUCCESS);
  {
    c_index idx(res, d_rows.data_handle(), n, dim, L2Expanded, 16);
    const auto full = owning_search(res, idx.index, q, nq, dim, radius, true);
    expect_exact_answer(full, ref);
    const int64_t total = int64_t(full.indices.size());

    cuvsIvfRabitqBitplaneRangeSearchParams_t sp;
    ASSERT_EQ(cuvsIvfRabitqBitplaneRangeSearchParamsCreate(&sp), CUVS_SUCCESS);
    sp->exact           = true;
    const int64_t first = 5, cap = first + total;
    rmm::device_uvector<int64_t> d_offsets(nq + 1, stream), d_indices(cap, stream), d_nn(1, stream);
    rmm::device_uvector<float> d_dist(cap, stream);
    // the slots no row is written to (overflow, incomplete, no distances) hold defined values
    RAFT_CUDA_TRY(
      cudaMemsetAsync(d_indices.data(), 0xff, d_indices.size() * sizeof(int64_t), stream.get()));
    RAFT_CUDA_TRY(cudaMemsetAsync(d_dist.data(), 0, d_dist.size() * sizeof(float), stream.get()));
    rmm::device_uvector<uint8_t> d_status(nq, stream);
    tensor r(&radius, {1}, kF32, kDLCPU), nn(d_nn.data(), {1}, kI64);
    tensor offs(d_offsets.data(), {nq + 1}, kI64), inds(d_indices.data(), {cap}, kI64);
    tensor dists(d_dist.data(), {cap}, kF32), status(d_status.data(), {nq}, kU8);
    auto set_nn = [&](int64_t v) {
      raft::update_device(d_nn.data(), &v, 1, stream);
      raft::resource::sync_stream(rr);
    };
    auto get_nn = [&]() {
      int64_t v = -1;
      raft::update_host(&v, d_nn.data(), 1, stream);
      raft::resource::sync_stream(rr);
      return v;
    };

    // appending: the rows start at the first free slot, the slots before it are not touched
    {
      std::vector<int64_t> sentinel(cap, -7);
      raft::update_device(d_indices.data(), sentinel.data(), cap, stream);
      set_nn(first);
      tensor qt(q, {nq, int64_t{dim}}, kF32);
      ASSERT_EQ(cuvsIvfRabitqBitplaneRangeSearch(res,
                                                 sp,
                                                 idx.index,
                                                 qt.get(),
                                                 r.get(),
                                                 nullptr,
                                                 offs.get(),
                                                 inds.get(),
                                                 dists.get(),
                                                 nn.get(),
                                                 status.get(),
                                                 nullptr,
                                                 kNoFilter),
                CUVS_SUCCESS)
        << last_error();
      EXPECT_EQ(get_nn(), cap);
      std::vector<int64_t> offsets(nq + 1), indices(cap);
      std::vector<float> dvals(cap);
      std::vector<uint8_t> st(nq);
      raft::update_host(offsets.data(), d_offsets.data(), nq + 1, stream);
      raft::update_host(indices.data(), d_indices.data(), cap, stream);
      raft::update_host(dvals.data(), d_dist.data(), cap, stream);
      raft::update_host(st.data(), d_status.data(), nq, stream);
      raft::resource::sync_stream(rr);
      for (int64_t i = 0; i < first; i++) {
        EXPECT_EQ(indices[i], -7) << "slot " << i << " before the first free slot was written";
      }
      for (int64_t qi = 0; qi < nq; qi++) {
        EXPECT_EQ(st[qi], CUVS_RANGE_COMPLETE);
      }
      for (auto& o : offsets) {
        o -= first;
      }
      rt::host_csr appended{offsets,
                            std::vector<int64_t>(indices.begin() + first, indices.end()),
                            std::vector<float>(dvals.begin() + first, dvals.end())};
      rt::expect_identical(full, appended);
    }

    // no queries: the caller-owned form writes the one offset, the owning form an empty result
    {
      set_nn(3);
      tensor q0(q, {0, int64_t{dim}}, kF32), offs0(d_offsets.data(), {1}, kI64);
      ASSERT_EQ(cuvsIvfRabitqBitplaneRangeSearch(res,
                                                 sp,
                                                 idx.index,
                                                 q0.get(),
                                                 r.get(),
                                                 nullptr,
                                                 offs0.get(),
                                                 inds.get(),
                                                 nullptr,
                                                 nn.get(),
                                                 nullptr,
                                                 nullptr,
                                                 kNoFilter),
                CUVS_SUCCESS)
        << last_error();
      EXPECT_EQ(get_nn(), 3);
      int64_t o0 = -1;
      raft::update_host(&o0, d_offsets.data(), 1, stream);
      raft::resource::sync_stream(rr);
      EXPECT_EQ(o0, 3);
      rt::host_csr none;
      ASSERT_EQ(try_owning_search(res, idx.index, q, 0, dim, radius, true, &none), CUVS_SUCCESS)
        << last_error();
      EXPECT_EQ(none.offsets, std::vector<int64_t>{0});
      EXPECT_TRUE(none.indices.empty());
    }

    // one undecided pair per query and buffer: queries are reported incomplete, their lengths are
    // lower bounds, the complete rows are exact, and the owning form finds every pair
    {
      sp->band_capacity = 1;
      set_nn(0);
      tensor qt(q, {nq, int64_t{dim}}, kF32);
      ASSERT_EQ(cuvsIvfRabitqBitplaneRangeSearch(res,
                                                 sp,
                                                 idx.index,
                                                 qt.get(),
                                                 r.get(),
                                                 nullptr,
                                                 offs.get(),
                                                 inds.get(),
                                                 dists.get(),
                                                 nn.get(),
                                                 status.get(),
                                                 nullptr,
                                                 kNoFilter),
                CUVS_SUCCESS)
        << last_error();
      auto got = rt::to_host_csr(rr, d_offsets.data(), nq, d_indices.data(), d_dist.data());
      std::vector<uint8_t> st(nq);
      raft::update_host(st.data(), d_status.data(), nq, stream);
      raft::resource::sync_stream(rr);
      int64_t incomplete = 0;
      for (int64_t qi = 0; qi < nq; qi++) {
        const int64_t len  = got.offsets[qi + 1] - got.offsets[qi];
        const int64_t want = full.offsets[qi + 1] - full.offsets[qi];
        if (st[qi] == CUVS_RANGE_INCOMPLETE) {
          incomplete++;
          EXPECT_LE(len, want) << "query " << qi;
        } else {
          EXPECT_EQ(st[qi], CUVS_RANGE_COMPLETE) << "query " << qi;
          EXPECT_EQ(len, want) << "query " << qi;
          EXPECT_TRUE(std::equal(got.indices.begin() + got.offsets[qi],
                                 got.indices.begin() + got.offsets[qi + 1],
                                 full.indices.begin() + full.offsets[qi]))
            << "query " << qi;
        }
      }
      EXPECT_GT(incomplete, 0) << "band_capacity = 1 leaves no query incomplete";
      cuvsRangeResult_t result;
      ASSERT_EQ(cuvsRangeResultCreate(&result), CUVS_SUCCESS);
      ASSERT_EQ(
        cuvsIvfRabitqBitplaneRangeSearchAlloc(
          res, sp, idx.index, qt.get(), r.get(), nullptr, result, nullptr, nullptr, kNoFilter),
        CUVS_SUCCESS)
        << last_error();
      rt::expect_identical(full, result_to_host(res, result));
      EXPECT_EQ(cuvsRangeResultDestroy(result), CUVS_SUCCESS);
    }
    EXPECT_EQ(cuvsIvfRabitqBitplaneRangeSearchParamsDestroy(sp), CUVS_SUCCESS);

    // levels 1 and 2 and the id map placed in host memory at build time; the rescale search
    cuvsIvfRabitqBitplaneIndexParams_t p;
    ASSERT_EQ(cuvsIvfRabitqBitplaneIndexParamsCreate(&p), CUVS_SUCCESS);
    p->metric        = L2Expanded;
    p->n_lists       = 16;
    p->device_levels = 1;
    p->id_map        = CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_HOST;
    {
      c_index placed(res, p, d_rows.data_handle(), n, dim);
      uint32_t device_levels                = 0;
      uint32_t host_levels                  = 0;
      cuvsIvfRabitqBitplanePlacement id_map = CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_DEVICE;
      ASSERT_EQ(
        cuvsIvfRabitqBitplaneIndexGetPlacement(placed.index, &device_levels, &host_levels, &id_map),
        CUVS_SUCCESS);
      EXPECT_EQ(device_levels, 1u);
      EXPECT_EQ(host_levels, 2u);  // as built: every refine level in pinned host memory
      EXPECT_EQ(id_map, CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_HOST);
      expect_exact_answer(owning_search(res, placed.index, q, nq, dim, radius, true), ref);
    }
    p->device_levels = 0;
    p->id_map        = CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_DEVICE;
    p->fast_quantize = false;
    p->kmeans_type   = CUVS_KMEANS_TYPE_KMEANS;
    {
      c_index rescaled(res, p, d_rows.data_handle(), n, dim);
      expect_exact_answer(owning_search(res, rescaled.index, q, nq, dim, radius, true), ref);
    }
    p->kmeans_type = static_cast<cuvsKMeansType>(5);
    {
      c_index bad;
      tensor dt(d_rows.data_handle(), {n, int64_t{dim}}, kF32);
      EXPECT_EQ(cuvsIvfRabitqBitplaneBuild(res, p, dt.get(), bad.index), CUVS_ERROR);
    }
    EXPECT_EQ(cuvsIvfRabitqBitplaneIndexParamsDestroy(p), CUVS_SUCCESS);
  }
  EXPECT_EQ(cuvsResourcesDestroy(res), CUVS_SUCCESS);
}

/**
 * The C parameter defaults are the C++ defaults; the C memory estimate matches its formulas
 * (levels, host id map, search workspace, regroup) and the C++ owning bytes, and rejects invalid
 * shapes.
 */
TEST(IvfRabitqBitplaneCParams, DefaultsAndMemoryEstimate)
{
  namespace bp = cuvs::neighbors::ivf_rabitq;
  const bp::bitplane_index_params d;
  cuvsIvfRabitqBitplaneIndexParams_t p;
  ASSERT_EQ(cuvsIvfRabitqBitplaneIndexParamsCreate(&p), CUVS_SUCCESS);
  EXPECT_EQ(p->metric, static_cast<cuvsDistanceType>(d.metric));
  EXPECT_EQ(p->n_lists, d.n_lists);
  EXPECT_EQ(p->bits_per_dim, d.bits_per_dim);
  EXPECT_EQ(p->n_levels, d.level_bits.size());
  EXPECT_EQ(int(p->level0_factors), int(d.level0_factors));
  EXPECT_EQ(int(p->refine_records), int(d.refine_records));
  EXPECT_EQ(p->refine_records, CUVS_IVF_RABITQ_BITPLANE_RECORD_ALIGNED);
  EXPECT_EQ(p->kmeans_n_iters, d.kmeans_n_iters);
  EXPECT_EQ(int(p->kmeans_type), int(d.kmeans_type));
  EXPECT_EQ(p->kmeans_type, CUVS_KMEANS_TYPE_KMEANS_BALANCED);
  EXPECT_EQ(p->max_train_points_per_cluster, d.max_train_points_per_cluster);
  EXPECT_EQ(int(p->rotation), int(d.rotation));
  EXPECT_EQ(p->fast_quantize, d.fast_quantize);
  EXPECT_EQ(p->seed, d.seed);
  EXPECT_EQ(p->device_levels, d.device_levels);
  EXPECT_EQ(int(p->id_map), int(d.id_map));
  EXPECT_EQ(p->batch_size, d.batch_size);
  const bp::range_search_params ds;
  cuvsIvfRabitqBitplaneRangeSearchParams_t sp;
  ASSERT_EQ(cuvsIvfRabitqBitplaneRangeSearchParamsCreate(&sp), CUVS_SUCCESS);
  EXPECT_EQ(sp->failure_probability, ds.failure_probability);
  EXPECT_EQ(sp->exact, ds.exact);
  EXPECT_EQ(sp->band_capacity, ds.band_capacity);
  EXPECT_EQ(sp->max_batch, ds.max_batch);
  EXPECT_EQ(sp->capacity_hint, ds.capacity_hint);
  EXPECT_EQ(int(sp->kernel), int(ds.kernel));
  EXPECT_EQ(sp->scan_group_size, ds.scan_group_size);
  EXPECT_EQ(sp->max_k, ds.max_k);
  EXPECT_EQ(sp->exact_totals, ds.exact_totals);
  EXPECT_EQ(sp->exact_regroup, ds.exact_regroup);
  EXPECT_EQ(sp->max_k, 0);
  EXPECT_FALSE(sp->exact_totals);
  EXPECT_FALSE(sp->exact_regroup);

  // 10^6 fp16 rows of D = 96 (padded 128): 2-bit levels, fp16 level-0 factors, levels 1-2 (in
  // 64-byte aligned records) and the id map in host memory
  const int64_t n    = 1000000;
  const uint32_t dim = 96;
  p->n_lists         = 1024;
  p->level0_factors  = CUVS_IVF_RABITQ_BITPLANE_FACTOR_FLOAT16;
  p->device_levels   = 1;
  p->id_map          = CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_HOST;
  cuvsIvfRabitqBitplaneMemory m;
  ASSERT_EQ(cuvsIvfRabitqBitplaneEstimateMemory(p, n, dim, sizeof(half), nullptr, nullptr, 0, &m),
            CUVS_SUCCESS)
    << last_error();
  ASSERT_EQ(m.n_levels, 3u);
  uint64_t host = 0;
  for (uint32_t k = 0; k < 3; k++) {
    EXPECT_EQ(m.level_bits[k], 2u);
    EXPECT_EQ(m.level_code_bytes[k], uint64_t(n) * 128 * 2 / 8);
    EXPECT_EQ(m.level_factor_bytes[k], uint64_t(n) * (k == 0 ? 8 : 16));
    EXPECT_EQ(m.level_padding_bytes[k], k == 0 ? 0 : uint64_t(n) * 16);
    EXPECT_EQ(m.level_record_bytes[k], k == 0 ? 32u : 64u);
    EXPECT_EQ(m.level_placement[k],
              k == 0 ? CUVS_IVF_RABITQ_BITPLANE_LEVEL_DEVICE : CUVS_IVF_RABITQ_BITPLANE_LEVEL_HOST);
    if (k > 0) {
      host += m.level_code_bytes[k] + m.level_factor_bytes[k] + m.level_padding_bytes[k];
    }
  }
  EXPECT_EQ(m.host_bytes, host + uint64_t(n) * 4);  // the id map: 4 bytes per row
  EXPECT_EQ(m.file_bytes, 0u);
  EXPECT_GT(m.device_bytes, m.level_code_bytes[0] + m.level_factor_bytes[0]);
  {
    // level 1 in pinned host memory, level 2 on a level file; more host_levels than refine levels
    const uint32_t one = 1, three = 3;
    cuvsIvfRabitqBitplaneMemory split;
    ASSERT_EQ(
      cuvsIvfRabitqBitplaneEstimateMemory(p, n, dim, sizeof(half), &one, nullptr, 0, &split),
      CUVS_SUCCESS)
      << last_error();
    EXPECT_EQ(split.level_placement[1], CUVS_IVF_RABITQ_BITPLANE_LEVEL_HOST);
    EXPECT_EQ(split.level_placement[2], CUVS_IVF_RABITQ_BITPLANE_LEVEL_FILE);
    const uint64_t level2 =
      split.level_code_bytes[2] + split.level_factor_bytes[2] + split.level_padding_bytes[2];
    EXPECT_EQ(split.file_bytes, level2);
    EXPECT_EQ(split.host_bytes, m.host_bytes - level2);
    EXPECT_EQ(split.device_bytes, m.device_bytes);
    EXPECT_EQ(
      cuvsIvfRabitqBitplaneEstimateMemory(p, n, dim, sizeof(half), &three, nullptr, 0, &split),
      CUVS_ERROR);
  }
  EXPECT_EQ(m.row_bytes, uint64_t(n) * dim * 2);
  EXPECT_FALSE(m.has_search);

  ASSERT_EQ(cuvsIvfRabitqBitplaneEstimateMemory(p, n, dim, sizeof(half), nullptr, sp, 1024, &m),
            CUVS_SUCCESS)
    << last_error();
  ASSERT_TRUE(m.has_search);
  EXPECT_GT(m.search.batch, 0);
  EXPECT_LE(m.search.batch, 1024);
  EXPECT_GT(m.search.group, 0u);
  EXPECT_GT(m.search.band_bytes, 0u);
  EXPECT_GT(m.search.plan_bytes, 0u);
  EXPECT_GT(m.search.query_bytes, 0u);
  EXPECT_EQ(m.search.regroup_bytes, 0u);  // no regroup without exact_regroup (the default)
  EXPECT_EQ(m.search.total_bytes, m.search.band_bytes + m.search.plan_bytes + m.search.query_bytes);
  {  // the owning form's outputs (outside total_bytes) are the C++ estimate's
    bp::bitplane_index_params cpp;
    cpp.n_lists        = 1024;
    cpp.level0_factors = bp::factor_dtype::float16;
    cpp.device_levels  = 1;
    cpp.id_map         = bp::memory_placement::host;
    const auto want    = bp::bitplane_memory(n, dim, cpp, ds, 1024, sizeof(half));
    ASSERT_TRUE(want.search.has_value());
    EXPECT_GT(m.search.owning_bytes, 0u);
    EXPECT_EQ(m.search.owning_bytes, want.search->owning_bytes);
  }
  sp->exact_regroup = true;
  ASSERT_EQ(cuvsIvfRabitqBitplaneEstimateMemory(p, n, dim, sizeof(half), nullptr, sp, 1024, &m),
            CUVS_SUCCESS)
    << last_error();
  // refine levels: the regroup's pairs take a consumed buffer, only the bucket counters are added
  EXPECT_EQ(m.search.regroup_bytes, 2 * ((8 * uint64_t(n / 512 + 1) + 255) / 256 * 256));
  EXPECT_EQ(
    m.search.total_bytes,
    m.search.band_bytes + m.search.plan_bytes + m.search.query_bytes + m.search.regroup_bytes);
  sp->max_batch        = 128;
  const auto big_batch = m.search.total_bytes;
  ASSERT_EQ(cuvsIvfRabitqBitplaneEstimateMemory(p, n, dim, sizeof(half), nullptr, sp, 1024, &m),
            CUVS_SUCCESS);
  EXPECT_LE(m.search.batch, 128);
  EXPECT_LT(m.search.total_bytes, big_batch);

  // errors: no queries with search params, rows that are not float16 or float32, no dimension, a
  // negative or too large row count, an invalid schedule
  EXPECT_EQ(cuvsIvfRabitqBitplaneEstimateMemory(p, n, dim, sizeof(half), nullptr, sp, 0, &m),
            CUVS_ERROR);
  EXPECT_EQ(cuvsIvfRabitqBitplaneEstimateMemory(p, n, dim, sizeof(double), nullptr, nullptr, 0, &m),
            CUVS_ERROR);
  EXPECT_EQ(cuvsIvfRabitqBitplaneEstimateMemory(p, n, 0, sizeof(half), nullptr, nullptr, 0, &m),
            CUVS_ERROR);
  EXPECT_EQ(cuvsIvfRabitqBitplaneEstimateMemory(p, -1, dim, sizeof(half), nullptr, nullptr, 0, &m),
            CUVS_ERROR);
  EXPECT_EQ(  // more rows than a build takes
    cuvsIvfRabitqBitplaneEstimateMemory(
      p, int64_t{1} << 31, dim, sizeof(half), nullptr, nullptr, 0, &m),
    CUVS_ERROR);
  p->bits_per_dim = 5;  // odd: no default 2-bit levels
  EXPECT_EQ(cuvsIvfRabitqBitplaneEstimateMemory(p, n, dim, sizeof(half), nullptr, nullptr, 0, &m),
            CUVS_ERROR);
  EXPECT_EQ(cuvsIvfRabitqBitplaneRangeSearchParamsDestroy(sp), CUVS_SUCCESS);
  EXPECT_EQ(cuvsIvfRabitqBitplaneIndexParamsDestroy(p), CUVS_SUCCESS);
}

/**
 * The C memory estimate of both record layouts is the C++ estimate (10^6 rows of D = 128 in levels
 * {2, 2, 2}, levels 1 and 2 in host memory), and an unknown layout is rejected.
 */
TEST(IvfRabitqBitplaneCParams, RecordLayoutMemoryEstimate)
{
  namespace bp       = cuvs::neighbors::ivf_rabitq;
  const int64_t n    = 1000000;
  const uint32_t dim = 128;
  cuvsIvfRabitqBitplaneIndexParams_t p;
  ASSERT_EQ(cuvsIvfRabitqBitplaneIndexParamsCreate(&p), CUVS_SUCCESS);
  p->n_lists       = 1024;
  p->device_levels = 1;
  bp::bitplane_index_params cpp;
  cpp.n_lists       = 1024;
  cpp.device_levels = 1;
  // 32 bytes of codes and 16 of factors per row of a refine level: aligned records of 64 bytes (64
  // to a 4 KiB block: 15625 blocks, n * 16 bytes of padding), packed records of 48 bytes (85 to a
  // block: 11765 blocks, the last one partly filled)
  struct layout_case {
    cuvsIvfRabitqBitplaneRecordLayout c;
    bp::record_layout cpp;
    uint32_t record_bytes;
    uint64_t padding_bytes;
  };
  for (const auto& e :
       {layout_case{
          CUVS_IVF_RABITQ_BITPLANE_RECORD_ALIGNED, bp::record_layout::aligned, 64, 16000000},
        layout_case{CUVS_IVF_RABITQ_BITPLANE_RECORD_PACKED,
                    bp::record_layout::packed,
                    48,
                    11765ULL * 4096 - 48000000}}) {
    SCOPED_TRACE(testing::Message() << "layout " << int(e.c));
    p->refine_records  = e.c;
    cpp.refine_records = e.cpp;
    cuvsIvfRabitqBitplaneMemory m;
    ASSERT_EQ(cuvsIvfRabitqBitplaneEstimateMemory(p, n, dim, sizeof(half), nullptr, nullptr, 0, &m),
              CUVS_SUCCESS)
      << last_error();
    const auto want = bp::bitplane_memory(n, dim, cpp, sizeof(half));
    ASSERT_EQ(want.levels.size(), 3u);
    ASSERT_EQ(m.n_levels, 3u);
    for (uint32_t k = 0; k < 3; k++) {
      EXPECT_EQ(m.level_bits[k], want.levels[k].bits);
      EXPECT_EQ(m.level_code_bytes[k], want.levels[k].code_bytes);
      EXPECT_EQ(m.level_factor_bytes[k], want.levels[k].factor_bytes);
      EXPECT_EQ(m.level_padding_bytes[k], want.levels[k].padding_bytes);
      EXPECT_EQ(m.level_record_bytes[k], want.levels[k].record_bytes);
      EXPECT_EQ(int(m.level_placement[k]), int(want.levels[k].placement));
      EXPECT_EQ(m.level_record_bytes[k], k == 0 ? 32u : e.record_bytes);
      EXPECT_EQ(m.level_padding_bytes[k], k == 0 ? 0u : e.padding_bytes);
    }
    EXPECT_EQ(m.device_bytes, want.device_bytes);
    EXPECT_EQ(m.host_bytes, want.host_bytes);
    EXPECT_EQ(m.host_bytes, 2 * (uint64_t(n) * (32 + 16) + e.padding_bytes));
    EXPECT_EQ(m.row_bytes, want.row_bytes);
  }
  p->refine_records = static_cast<cuvsIvfRabitqBitplaneRecordLayout>(7);
  cuvsIvfRabitqBitplaneMemory m;
  EXPECT_EQ(cuvsIvfRabitqBitplaneEstimateMemory(p, n, dim, sizeof(half), nullptr, nullptr, 0, &m),
            CUVS_ERROR);
  EXPECT_EQ(cuvsIvfRabitqBitplaneIndexParamsDestroy(p), CUVS_SUCCESS);
}

/**
 * A capped answer `got` (max_k = k) against the uncapped answer `full` of the same search: a query
 * with at most k pairs gets its full row, one with more gets k of its pairs (sorted, with their
 * distances); the statuses say which, and the totals are the uncapped counts (with lower-bound
 * totals: at least k and at most the uncapped count). Returns the number of truncated queries.
 */
auto expect_capped(const rt::host_csr& got,
                   const rt::host_csr& full,
                   int64_t k,
                   const std::vector<uint8_t>* status,
                   const std::vector<int64_t>* totals,
                   bool exact_totals) -> int64_t
{
  EXPECT_EQ(got.n_rows(), full.n_rows());
  int64_t truncated = 0;
  for (int64_t q = 0; q < full.n_rows() && q < got.n_rows(); q++) {
    const int64_t len  = got.offsets[q + 1] - got.offsets[q];
    const int64_t want = full.offsets[q + 1] - full.offsets[q];
    const auto f0      = full.indices.begin() + full.offsets[q];
    const auto f1      = full.indices.begin() + full.offsets[q + 1];
    EXPECT_EQ(len, std::min(want, k)) << "query " << q;
    for (int64_t i = got.offsets[q]; i < got.offsets[q + 1]; i++) {
      if (i > got.offsets[q]) { EXPECT_LT(got.indices[i - 1], got.indices[i]) << "query " << q; }
      const auto it = std::lower_bound(f0, f1, got.indices[i]);
      if (it == f1 || *it != got.indices[i]) {
        ADD_FAILURE() << "query " << q << ": " << got.indices[i] << " is not in the uncapped row";
        continue;
      }
      EXPECT_FLOAT_EQ(got.distances[i], full.distances[full.offsets[q] + (it - f0)]);
    }
    truncated += want > k;
    if (status != nullptr) {
      const auto st = (*status)[q];
      if (want > k) {
        EXPECT_EQ(st, CUVS_RANGE_TRUNCATED) << "query " << q;
      } else if (want < k || exact_totals) {
        EXPECT_EQ(st, CUVS_RANGE_COMPLETE) << "query " << q;
      } else {
        EXPECT_TRUE(st == CUVS_RANGE_COMPLETE || st == CUVS_RANGE_TRUNCATED) << "query " << q;
      }
    }
    if (totals != nullptr) {
      const auto t = (*totals)[q];
      if (exact_totals || want <= k) {
        EXPECT_EQ(t, want) << "query " << q;
      } else {
        EXPECT_GE(t, k) << "query " << q;
        EXPECT_LE(t, want) << "query " << q;
      }
    }
  }
  return truncated;
}

/**
 * Under max_k both forms return min(count, max_k) pairs of each uncapped row, a truncated status
 * for each cut row and exact (exact_totals) or lower-bound totals; a cap no query reaches returns
 * the uncapped answer; a negative cap and totals or statuses of the wrong shape, type or place are
 * errors.
 */
TEST(IvfRabitqBitplaneRangeCMaxK, CappedRowsStatusesAndTotals)
{
  raft::resources rr;
  auto stream     = raft::resource::get_cuda_stream(rr);
  const int64_t n = 3000, nq = 30;
  const uint32_t dim = 64;
  auto data          = make_data(n, nq, dim, 47);
  auto dist = distances(rr, data.rows, data.queries, dim, DistanceType::L2Expanded, nullptr);
  // about 10 pairs for the even queries, about 60 for the odd ones
  const auto r10 = rt::kth_radii(dist, n, nq, DistanceType::L2Expanded, 10);
  const auto r60 = rt::kth_radii(dist, n, nq, DistanceType::L2Expanded, 60);
  std::vector<float> radii(nq);
  for (int64_t qi = 0; qi < nq; qi++) {
    radii[qi] = qi % 2 == 0 ? r10[qi] : r60[qi];
  }
  auto d_rows    = bt::to_device(rr, data.rows, n, dim);
  auto d_queries = bt::to_device(rr, data.queries, nq, dim);
  rmm::device_uvector<float> d_radii(nq, stream);
  rmm::device_uvector<int64_t> d_totals(nq, stream);
  raft::update_device(d_radii.data(), radii.data(), nq, stream);
  raft::resource::sync_stream(rr);

  cuvsResources_t res;
  ASSERT_EQ(cuvsResourcesCreate(&res), CUVS_SUCCESS);
  {
    c_index idx(res, d_rows.data_handle(), n, dim, L2Expanded, 16);
    cuvsIvfRabitqBitplaneRangeSearchParams_t sp;
    ASSERT_EQ(cuvsIvfRabitqBitplaneRangeSearchParamsCreate(&sp), CUVS_SUCCESS);
    sp->exact = true;
    tensor q(d_queries.data_handle(), {nq, int64_t{dim}}, kF32), r(d_radii.data(), {nq}, kF32);
    tensor totals(d_totals.data(), {nq}, kI64);
    auto host_totals = [&] {
      std::vector<int64_t> t(nq);
      raft::update_host(t.data(), d_totals.data(), nq, stream);
      raft::resource::sync_stream(rr);
      return t;
    };
    auto reset_totals = [&] {
      RAFT_CUDA_TRY(cudaMemsetAsync(d_totals.data(), 0xff, nq * sizeof(int64_t), stream.get()));
    };
    // the owning form, with its final statuses in `st` (when given)
    rmm::device_uvector<uint8_t> d_own_status(nq, stream);
    tensor own_status(d_own_status.data(), {nq}, kU8);
    auto owning = [&](int64_t max_k, bool exact_totals, std::vector<uint8_t>* st = nullptr) {
      sp->max_k        = max_k;
      sp->exact_totals = exact_totals;
      reset_totals();
      RAFT_CUDA_TRY(cudaMemsetAsync(d_own_status.data(), 0xff, nq, stream.get()));
      cuvsRangeResult_t result;
      EXPECT_EQ(cuvsRangeResultCreate(&result), CUVS_SUCCESS);
      EXPECT_EQ(cuvsIvfRabitqBitplaneRangeSearchAlloc(res,
                                                      sp,
                                                      idx.index,
                                                      q.get(),
                                                      r.get(),
                                                      nullptr,
                                                      result,
                                                      st == nullptr ? nullptr : own_status.get(),
                                                      totals.get(),
                                                      kNoFilter),
                CUVS_SUCCESS)
        << last_error();
      auto h = result_to_host(res, result);
      EXPECT_EQ(cuvsRangeResultDestroy(result), CUVS_SUCCESS);
      if (st != nullptr) {
        st->resize(nq);
        raft::update_host(st->data(), d_own_status.data(), nq, stream);
        raft::resource::sync_stream(rr);
      }
      return h;
    };
    // caller-owned, with the capacity the cap guarantees to suffice (n_queries * max_k)
    auto caller_owned = [&](int64_t max_k,
                            bool exact_totals,
                            int64_t capacity,
                            std::vector<uint8_t>* st) {
      sp->max_k        = max_k;
      sp->exact_totals = exact_totals;
      reset_totals();
      rmm::device_uvector<int64_t> d_offsets(nq + 1, stream), d_indices(capacity, stream);
      rmm::device_uvector<int64_t> d_nn(1, stream);
      rmm::device_uvector<float> d_dist(capacity, stream);
      // the slots no row is written to (overflow, incomplete, no distances) hold defined values
      RAFT_CUDA_TRY(
        cudaMemsetAsync(d_indices.data(), 0xff, d_indices.size() * sizeof(int64_t), stream.get()));
      RAFT_CUDA_TRY(cudaMemsetAsync(d_dist.data(), 0, d_dist.size() * sizeof(float), stream.get()));
      rmm::device_uvector<uint8_t> d_status(nq, stream);
      RAFT_CUDA_TRY(cudaMemsetAsync(d_nn.data(), 0, sizeof(int64_t), stream.get()));
      tensor offs(d_offsets.data(), {nq + 1}, kI64), inds(d_indices.data(), {capacity}, kI64);
      tensor dists(d_dist.data(), {capacity}, kF32), nn(d_nn.data(), {1}, kI64);
      tensor status(d_status.data(), {nq}, kU8);
      EXPECT_EQ(cuvsIvfRabitqBitplaneRangeSearch(res,
                                                 sp,
                                                 idx.index,
                                                 q.get(),
                                                 r.get(),
                                                 nullptr,
                                                 offs.get(),
                                                 inds.get(),
                                                 dists.get(),
                                                 nn.get(),
                                                 status.get(),
                                                 totals.get(),
                                                 kNoFilter),
                CUVS_SUCCESS)
        << last_error();
      auto h          = rt::to_host_csr(rr, d_offsets.data(), nq, d_indices.data(), d_dist.data());
      int64_t nn_host = -1;
      st->resize(nq);
      raft::update_host(st->data(), d_status.data(), nq, stream);
      raft::update_host(&nn_host, d_nn.data(), 1, stream);
      raft::resource::sync_stream(rr);
      EXPECT_EQ(nn_host, h.offsets.back());
      return h;
    };

    // the uncapped answer and its (exact) totals
    const auto full = owning(0, false);
    auto t          = host_totals();
    int64_t most    = 0;
    for (int64_t qi = 0; qi < nq; qi++) {
      EXPECT_EQ(t[qi], full.offsets[qi + 1] - full.offsets[qi]) << "query " << qi;
      most = std::max(most, t[qi]);
    }
    ASSERT_GT(most, 30);

    for (bool exact_totals : {true, false}) {
      for (int64_t k : {int64_t{30}, int64_t{1}}) {
        SCOPED_TRACE(testing::Message() << "k " << k << ", exact_totals " << exact_totals);
        std::vector<uint8_t> st;
        auto got             = caller_owned(k, exact_totals, nq * k, &st);
        t                    = host_totals();
        const auto truncated = expect_capped(got, full, k, &st, &t, exact_totals);
        EXPECT_GT(truncated, 0);
        if (k == 30) { EXPECT_LT(truncated, nq); }
        std::vector<uint8_t> own_st;
        auto own = owning(k, exact_totals, &own_st);
        t        = host_totals();
        expect_capped(own, full, k, &own_st, &t, exact_totals);
      }
      // a cap no query reaches: the uncapped answer, complete, with exact totals
      std::vector<uint8_t> st;
      auto got = caller_owned(most + 1, exact_totals, full.offsets.back(), &st);
      rt::expect_identical(got, full);
      for (int64_t qi = 0; qi < nq; qi++) {
        EXPECT_EQ(st[qi], CUVS_RANGE_COMPLETE) << "query " << qi;
      }
      std::vector<uint8_t> own_st;
      rt::expect_identical(owning(n, exact_totals, &own_st), full);
      t = host_totals();
      for (int64_t qi = 0; qi < nq; qi++) {
        EXPECT_EQ(t[qi], full.offsets[qi + 1] - full.offsets[qi]) << "query " << qi;
        EXPECT_EQ(own_st[qi], CUVS_RANGE_COMPLETE) << "query " << qi;
      }
    }

    // argument errors: a negative cap; totals of the wrong length, type or place
    sp->max_k = -1;
    cuvsRangeResult_t result;
    ASSERT_EQ(cuvsRangeResultCreate(&result), CUVS_SUCCESS);
    auto alloc = [&](DLManagedTensor* tot, DLManagedTensor* st = nullptr) {
      return cuvsIvfRabitqBitplaneRangeSearchAlloc(
        res, sp, idx.index, q.get(), r.get(), nullptr, result, st, tot, kNoFilter);
    };
    EXPECT_EQ(alloc(nullptr), CUVS_ERROR);
    sp->max_k = 10;
    tensor short_totals(d_totals.data(), {nq - 1}, kI64);
    EXPECT_EQ(alloc(short_totals.get()), CUVS_ERROR);
    tensor f32_totals(d_totals.data(), {nq}, kF32);
    EXPECT_EQ(alloc(f32_totals.get()), CUVS_ERROR);
    std::vector<int64_t> host_t(nq);
    tensor cpu_totals(host_t.data(), {nq}, kI64, kDLCPU);
    EXPECT_EQ(alloc(cpu_totals.get()), CUVS_ERROR);
    // statuses of the wrong length or type
    tensor short_status(d_own_status.data(), {nq - 1}, kU8);
    EXPECT_EQ(alloc(nullptr, short_status.get()), CUVS_ERROR);
    tensor i64_status(d_totals.data(), {nq}, kI64);
    EXPECT_EQ(alloc(nullptr, i64_status.get()), CUVS_ERROR);
    EXPECT_EQ(alloc(totals.get(), own_status.get()), CUVS_SUCCESS) << last_error();
    EXPECT_EQ(cuvsRangeResultDestroy(result), CUVS_SUCCESS);
    EXPECT_EQ(cuvsIvfRabitqBitplaneRangeSearchParamsDestroy(sp), CUVS_SUCCESS);
  }
  EXPECT_EQ(cuvsResourcesDestroy(res), CUVS_SUCCESS);
}

/**
 * The owning form's status tells a query that stopped at exactly max_k decided pairs (truncated,
 * lower-bound total) from a complete row of max_k pairs. Query j = 3 e_j has m_j rows next to it
 * and rows just outside the radius that no code level decides, in a Gaussian cloud far from the
 * radius: with max_k = m_1 and lower-bound totals query 1 stops before the exact level and is
 * truncated with a total of max_k; with exact totals it is complete. Code estimates only (exact =
 * false), the mode in which code-level decisions stop a query.
 */
TEST(IvfRabitqBitplaneRangeCMaxK, OwningStatusOfAStoppedQuery)
{
  raft::resources rr;
  auto stream        = raft::resource::get_cuda_stream(rr);
  const uint32_t dim = 64;
  const int64_t k = 8, n_cloud = 2000, n_edge = 16, nq = 3;
  const int64_t m[nq]    = {k - 2, k, 2 * k};
  const float radius     = 4.f;  // squared: distance 2
  const float edge_dist2 = radius * 1.001f;
  std::mt19937_64 gen(7);
  std::normal_distribution<float> normal(0.f, 1.f);
  std::vector<float> rows, queries(nq * dim, 0.f);
  for (int64_t i = 0; i < n_cloud * dim; i++) {
    rows.push_back(normal(gen));
  }
  std::vector<std::vector<int64_t>> near(nq);
  for (int64_t j = 0; j < nq; j++) {
    queries[j * dim + j] = 3.f;
    for (int64_t i = 0; i < m[j]; i++) {
      near[j].push_back(int64_t(rows.size() / dim));
      for (uint32_t d = 0; d < dim; d++) {
        rows.push_back(queries[j * dim + d] + 1e-3f * normal(gen));
      }
    }
    for (int64_t i = 0; i < n_edge; i++) {
      std::vector<float> u(dim);
      float norm2 = 0;
      for (auto& x : u) {
        x = normal(gen);
        norm2 += x * x;
      }
      const float scale = std::sqrt(edge_dist2 / norm2);
      for (uint32_t d = 0; d < dim; d++) {
        rows.push_back(queries[j * dim + d] + scale * u[d]);
      }
    }
  }
  const int64_t n = rows.size() / dim;
  auto d_rows     = bt::to_device(rr, rows, n, dim);
  auto d_queries  = bt::to_device(rr, queries, nq, dim);
  rmm::device_uvector<int64_t> d_totals(nq, stream);
  rmm::device_uvector<uint8_t> d_status(nq, stream);

  cuvsResources_t res;
  ASSERT_EQ(cuvsResourcesCreate(&res), CUVS_SUCCESS);
  {
    c_index idx(res, d_rows.data_handle(), n, dim, L2Expanded, 4);
    cuvsIvfRabitqBitplaneRangeSearchParams_t sp;
    ASSERT_EQ(cuvsIvfRabitqBitplaneRangeSearchParamsCreate(&sp), CUVS_SUCCESS);
    sp->exact = false;
    sp->max_k = k;
    float r   = radius;
    tensor q(d_queries.data_handle(), {nq, int64_t{dim}}, kF32), rt_(&r, {1}, kF32, kDLCPU);
    tensor totals(d_totals.data(), {nq}, kI64), status(d_status.data(), {nq}, kU8);
    for (bool exact_totals : {false, true}) {
      SCOPED_TRACE(testing::Message() << "exact_totals " << exact_totals);
      sp->exact_totals = exact_totals;
      cuvsRangeResult_t result;
      ASSERT_EQ(cuvsRangeResultCreate(&result), CUVS_SUCCESS);
      ASSERT_EQ(cuvsIvfRabitqBitplaneRangeSearchAlloc(res,
                                                      sp,
                                                      idx.index,
                                                      q.get(),
                                                      rt_.get(),
                                                      nullptr,
                                                      result,
                                                      status.get(),
                                                      totals.get(),
                                                      kNoFilter),
                CUVS_SUCCESS)
        << last_error();
      auto h = result_to_host(res, result);
      EXPECT_EQ(cuvsRangeResultDestroy(result), CUVS_SUCCESS);
      std::vector<int64_t> t(nq);
      std::vector<uint8_t> st(nq);
      raft::update_host(t.data(), d_totals.data(), nq, stream);
      raft::update_host(st.data(), d_status.data(), nq, stream);
      raft::resource::sync_stream(rr);
      for (int64_t j = 0; j < nq; j++) {
        std::vector<int64_t> row(h.indices.begin() + h.offsets[j],
                                 h.indices.begin() + h.offsets[j + 1]);
        // the rows next to the query, and nothing else (all of them when they fit)
        EXPECT_EQ(int64_t(row.size()), std::min(m[j], k)) << "query " << j;
        for (auto x : row) {
          EXPECT_TRUE(std::find(near[j].begin(), near[j].end(), x) != near[j].end())
            << "query " << j << ": " << x;
        }
      }
      // fewer than max_k pairs: complete, exact count
      EXPECT_EQ(st[0], CUVS_RANGE_COMPLETE);
      EXPECT_EQ(t[0], m[0]);
      // exactly max_k pairs: a count of max_k either way; the status tells which it is
      EXPECT_EQ(t[1], k);
      EXPECT_EQ(st[1], exact_totals ? CUVS_RANGE_COMPLETE : CUVS_RANGE_TRUNCATED);
      // more pairs: truncated (an exact count, or a lower bound of at least max_k)
      EXPECT_EQ(st[2], CUVS_RANGE_TRUNCATED);
      if (exact_totals) {
        EXPECT_EQ(t[2], m[2]);
      } else {
        EXPECT_GE(t[2], k);
        EXPECT_LE(t[2], m[2]);
      }
    }
    EXPECT_EQ(cuvsIvfRabitqBitplaneRangeSearchParamsDestroy(sp), CUVS_SUCCESS);
  }
  EXPECT_EQ(cuvsResourcesDestroy(res), CUVS_SUCCESS);
}

/** Pairs of every row of `h` ordered from the best (smaller distance, then smaller index). */
auto best_first(const rt::host_csr& h) -> rt::host_csr
{
  rt::host_csr out = h;
  for (int64_t q = 0; q < h.n_rows(); q++) {
    std::vector<std::pair<float, int64_t>> row;
    for (int64_t i = h.offsets[q]; i < h.offsets[q + 1]; i++) {
      row.emplace_back(h.distances[i], h.indices[i]);
    }
    std::sort(row.begin(), row.end());
    for (int64_t i = 0; i < int64_t(row.size()); i++) {
      out.distances[h.offsets[q] + i] = row[i].first;
      out.indices[h.offsets[q] + i]   = row[i].second;
    }
  }
  return out;
}

/**
 * With CUVS_RANGE_SELECT_BEST both forms return the best min(k, count) pairs of the exact answer,
 * sorted from the best with ties (duplicated rows) broken by the smaller index, also for a cut
 * inside a tie, k above every count and no cap, with exact or code-estimate decisions, either kind
 * of totals and without the distances output; an unknown select is rejected.
 */
TEST(IvfRabitqBitplaneRangeCSelect, BestRowsAreTheTopK)
{
  raft::resources rr;
  auto stream      = raft::resource::get_cuda_stream(rr);
  const int64_t n0 = 3000, n_dup = 600, nq = 30;
  const uint32_t dim = 64;
  auto data          = make_data(n0, nq, dim, 53);
  const std::vector<float> dup(data.rows.begin(), data.rows.begin() + n_dup * dim);
  data.rows.insert(data.rows.end(), dup.begin(), dup.end());
  const int64_t n = n0 + n_dup;
  auto dist       = distances(rr, data.rows, data.queries, dim, DistanceType::L2Expanded, nullptr);
  const auto r60  = rt::kth_radii(dist, n, nq, DistanceType::L2Expanded, 60);
  const auto r61  = rt::kth_radii(dist, n, nq, DistanceType::L2Expanded, 61);
  std::vector<float> radii(nq);
  for (int64_t qi = 0; qi < nq; qi++) {
    radii[qi] = 0.5f * (r60[qi] + r61[qi]);
  }
  auto d_rows    = bt::to_device(rr, data.rows, n, dim);
  auto d_queries = bt::to_device(rr, data.queries, nq, dim);
  rmm::device_uvector<float> d_radii(nq, stream);
  rmm::device_uvector<int64_t> d_totals(nq, stream);
  rmm::device_uvector<uint8_t> d_status(nq, stream);
  raft::update_device(d_radii.data(), radii.data(), nq, stream);
  raft::resource::sync_stream(rr);

  cuvsResources_t res;
  ASSERT_EQ(cuvsResourcesCreate(&res), CUVS_SUCCESS);
  {
    c_index idx(res, d_rows.data_handle(), n, dim, L2Expanded, 16);
    cuvsIvfRabitqBitplaneRangeSearchParams_t sp;
    ASSERT_EQ(cuvsIvfRabitqBitplaneRangeSearchParamsCreate(&sp), CUVS_SUCCESS);
    EXPECT_EQ(sp->select, CUVS_RANGE_SELECT_ANY);
    tensor q(d_queries.data_handle(), {nq, int64_t{dim}}, kF32), r(d_radii.data(), {nq}, kF32);
    tensor totals(d_totals.data(), {nq}, kI64), status(d_status.data(), {nq}, kU8);
    auto owning = [&](std::vector<uint8_t>* st, std::vector<int64_t>* t) {
      cuvsRangeResult_t result;
      EXPECT_EQ(cuvsRangeResultCreate(&result), CUVS_SUCCESS);
      EXPECT_EQ(cuvsIvfRabitqBitplaneRangeSearchAlloc(res,
                                                      sp,
                                                      idx.index,
                                                      q.get(),
                                                      r.get(),
                                                      nullptr,
                                                      result,
                                                      status.get(),
                                                      totals.get(),
                                                      kNoFilter),
                CUVS_SUCCESS)
        << last_error();
      auto h = result_to_host(res, result);
      EXPECT_EQ(cuvsRangeResultDestroy(result), CUVS_SUCCESS);
      st->resize(nq);
      t->resize(nq);
      raft::update_host(st->data(), d_status.data(), nq, stream);
      raft::update_host(t->data(), d_totals.data(), nq, stream);
      raft::resource::sync_stream(rr);
      return h;
    };
    auto caller_owned = [&](int64_t capacity, bool with_distances, cuvsError_t* err) {
      rmm::device_uvector<int64_t> d_offsets(nq + 1, stream), d_indices(capacity, stream);
      rmm::device_uvector<int64_t> d_nn(1, stream);
      rmm::device_uvector<float> d_dist(capacity, stream);
      // the slots no row is written to (overflow, incomplete, no distances) hold defined values
      RAFT_CUDA_TRY(
        cudaMemsetAsync(d_indices.data(), 0xff, d_indices.size() * sizeof(int64_t), stream.get()));
      RAFT_CUDA_TRY(cudaMemsetAsync(d_dist.data(), 0, d_dist.size() * sizeof(float), stream.get()));
      RAFT_CUDA_TRY(cudaMemsetAsync(d_nn.data(), 0, sizeof(int64_t), stream.get()));
      tensor offs(d_offsets.data(), {nq + 1}, kI64), inds(d_indices.data(), {capacity}, kI64);
      tensor dists(d_dist.data(), {capacity}, kF32), nn(d_nn.data(), {1}, kI64);
      *err = cuvsIvfRabitqBitplaneRangeSearch(res,
                                              sp,
                                              idx.index,
                                              q.get(),
                                              r.get(),
                                              nullptr,
                                              offs.get(),
                                              inds.get(),
                                              with_distances ? dists.get() : nullptr,
                                              nn.get(),
                                              nullptr,
                                              nullptr,
                                              kNoFilter);
      if (*err != CUVS_SUCCESS) { return rt::host_csr{}; }
      return rt::to_host_csr(rr, d_offsets.data(), nq, d_indices.data(), d_dist.data());
    };
    // best rows: the first min(k, count) pairs of the sorted exact answer
    auto expect_best = [&](const rt::host_csr& got, const rt::host_csr& best, int64_t k) {
      ASSERT_EQ(got.n_rows(), nq);
      for (int64_t qi = 0; qi < nq; qi++) {
        const int64_t want = best.offsets[qi + 1] - best.offsets[qi];
        const int64_t len  = got.offsets[qi + 1] - got.offsets[qi];
        ASSERT_EQ(len, k == 0 ? want : std::min(want, k)) << "query " << qi;
        for (int64_t i = 0; i < len; i++) {
          ASSERT_EQ(got.indices[got.offsets[qi] + i], best.indices[best.offsets[qi] + i])
            << "query " << qi << ", pair " << i;
          EXPECT_FLOAT_EQ(got.distances[got.offsets[qi] + i], best.distances[best.offsets[qi] + i]);
        }
      }
    };

    sp->exact = true;
    std::vector<uint8_t> st;
    std::vector<int64_t> t;
    const auto full = owning(&st, &t);
    const auto best = best_first(full);
    int64_t most    = 0;
    for (int64_t qi = 0; qi < nq; qi++) {
      most = std::max(most, full.offsets[qi + 1] - full.offsets[qi]);
    }
    ASSERT_GT(most, 30);
    int64_t k_tie = 0;
    for (int64_t qi = 0; qi < nq && k_tie == 0; qi++) {
      for (int64_t i = best.offsets[qi]; i + 1 < best.offsets[qi + 1] && i - best.offsets[qi] < 50;
           i++) {
        if (best.distances[i] == best.distances[i + 1]) {
          k_tie = i - best.offsets[qi] + 1;
          break;
        }
      }
    }
    ASSERT_GT(k_tie, 0) << "no tie among the duplicated rows";

    sp->select = CUVS_RANGE_SELECT_BEST;
    for (bool exact : {true, false}) {
      for (bool exact_totals : {true, false}) {
        for (int64_t k : {int64_t{1}, int64_t{30}, k_tie, most + 1, int64_t{0}}) {
          SCOPED_TRACE(testing::Message()
                       << "exact " << exact << ", exact_totals " << exact_totals << ", k " << k);
          sp->exact        = exact;
          sp->exact_totals = exact_totals;
          sp->max_k        = k;
          auto got         = owning(&st, &t);
          expect_best(got, best, k);
          for (int64_t qi = 0; qi < nq; qi++) {
            const int64_t want = full.offsets[qi + 1] - full.offsets[qi];
            if (k == 0 || want < k) {
              EXPECT_EQ(st[qi], CUVS_RANGE_COMPLETE) << "query " << qi;
              EXPECT_EQ(t[qi], want) << "query " << qi;
            } else if (want > k) {
              EXPECT_EQ(st[qi], CUVS_RANGE_TRUNCATED) << "query " << qi;
              if (exact_totals) {
                EXPECT_EQ(t[qi], want) << "query " << qi;
              } else {
                EXPECT_GE(t[qi], k) << "query " << qi;
                EXPECT_LE(t[qi], want) << "query " << qi;
              }
            }
          }
          if (k > 0) {
            cuvsError_t err;
            auto co = caller_owned(nq * k, true, &err);
            ASSERT_EQ(err, CUVS_SUCCESS) << last_error();
            expect_best(co, best, k);
          }
        }
      }
    }
    // without the distances output, the same rows; an unknown select is rejected
    sp->max_k = 10;
    cuvsError_t err;
    auto no_dist = caller_owned(nq * 10, false, &err);
    ASSERT_EQ(err, CUVS_SUCCESS) << last_error();
    ASSERT_EQ(no_dist.n_rows(), nq);
    for (int64_t qi = 0; qi < nq; qi++) {
      const int64_t want = std::min<int64_t>(best.offsets[qi + 1] - best.offsets[qi], 10);
      ASSERT_EQ(no_dist.offsets[qi + 1] - no_dist.offsets[qi], want) << "query " << qi;
      EXPECT_TRUE(std::equal(no_dist.indices.begin() + no_dist.offsets[qi],
                             no_dist.indices.begin() + no_dist.offsets[qi] + want,
                             best.indices.begin() + best.offsets[qi]))
        << "query " << qi;
    }
    sp->select = static_cast<cuvsRangeSelect>(7);
    caller_owned(nq * 10, true, &err);
    EXPECT_EQ(err, CUVS_ERROR);
    EXPECT_EQ(cuvsIvfRabitqBitplaneRangeSearchParamsDestroy(sp), CUVS_SUCCESS);
  }
  EXPECT_EQ(cuvsResourcesDestroy(res), CUVS_SUCCESS);
}

}  // namespace
