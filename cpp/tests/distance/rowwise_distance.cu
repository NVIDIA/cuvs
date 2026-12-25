/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/distance/distance.hpp>

#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/cuda_stream_pool.hpp>
#include <rmm/device_uvector.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cuvs::distance {
namespace {

using index_type = std::int64_t;
using mask_word  = std::uint32_t;

class RowwiseDistance : public testing::Test {
 protected:
  rmm::cuda_stream_pool stream_pool{1};
  raft::resources handle;
  cuda::stream_ref stream = stream_pool.get_stream();

  void SetUp() override { raft::resource::set_cuda_stream(handle, stream); }

  template <typename T>
  rmm::device_uvector<T> upload(std::vector<T> const& host)
  {
    rmm::device_uvector<T> device(host.size(), stream);
    raft::update_device(device.data(), host.data(), host.size(), stream);
    // Some test inputs are temporary host vectors.
    raft::resource::sync_stream(handle);
    return device;
  }

  auto matrix(rmm::device_uvector<float> const& device, index_type rows, index_type width)
  {
    return raft::make_device_matrix_view<const float, index_type>(device.data(), rows, width);
  }

  template <typename T>
  auto view(rmm::device_uvector<T>& device)
  {
    return raft::make_device_vector_view<T, index_type>(device.data(), device.size());
  }

  BitmaskView mask(rmm::device_uvector<mask_word> const& device, index_type offset = 0)
  {
    return {
      raft::make_device_vector_view<const mask_word, index_type>(device.data(), device.size()),
      offset};
  }

  template <typename T>
  std::vector<T> download(rmm::device_uvector<T> const& device)
  {
    std::vector<T> host(device.size());
    raft::update_host(host.data(), device.data(), host.size(), stream);
    raft::resource::sync_stream(handle);
    return host;
  }
};

double reference(DistanceType metric, float const* x, float const* y, index_type width)
{
  double dot = 0, xx = 0, yy = 0, l2 = 0;
  for (index_type i = 0; i < width; ++i) {
    double const a = x[i];
    double const b = y[i];
    dot += a * b;
    xx += a * a;
    yy += b * b;
    l2 += (a - b) * (a - b);
  }
  switch (metric) {
    case DistanceType::InnerProduct: return dot;
    case DistanceType::L2Unexpanded: return l2;
    case DistanceType::CosineExpanded: return 1.0 - dot / (std::sqrt(xx) * std::sqrt(yy));
    default: throw std::invalid_argument("Unsupported reference metric");
  }
}

std::vector<float> make_values(index_type size, unsigned seed)
{
  std::vector<float> values(size);
  for (index_type i = 0; i < size; ++i) {
    auto const value = ((i + seed) * (i + seed + 3) / 2) % 31;
    values[i]        = static_cast<float>(value - 15) / 8;
  }
  return values;
}

std::vector<mask_word> make_mask(index_type bits,
                                 index_type offset,
                                 std::initializer_list<index_type> invalid)
{
  std::vector<mask_word> words((bits + offset + 31) / 32, ~mask_word{0});
  for (auto i : invalid) {
    i += offset;
    words[i / 32] &= ~(mask_word{1} << (i % 32));
  }
  return words;
}

class RowwiseDistanceMetric : public RowwiseDistance,
                              public testing::WithParamInterface<DistanceType> {};

TEST_P(RowwiseDistanceMetric, MatchingAndBroadcastRows)
{
  constexpr index_type rows  = 73;
  constexpr index_type width = 37;
  auto const x               = make_values(rows * width, 2);
  auto const y               = make_values(rows * width, 7);
  auto dx                    = upload(x);
  auto dy                    = upload(y);

  constexpr std::array<std::pair<index_type, index_type>, 4> shapes{
    {{rows, rows}, {rows, 1}, {1, rows}, {1, 1}}};
  for (auto [x_rows, y_rows] : shapes) {
    SCOPED_TRACE(::testing::Message() << x_rows << " x " << y_rows);
    auto const count = std::max(x_rows, y_rows);
    rmm::device_uvector<float> scores(count, stream);
    rowwise_distance(
      handle, matrix(dx, x_rows, width), matrix(dy, y_rows, width), view(scores), GetParam());
    auto const actual = download(scores);
    for (index_type row = 0; row < count; ++row) {
      auto const expected = reference(GetParam(),
                                      x.data() + (x_rows == 1 ? 0 : row * width),
                                      y.data() + (y_rows == 1 ? 0 : row * width),
                                      width);
      EXPECT_NEAR(actual[row], expected, 1e-5 * std::max(1.0, std::abs(expected))) << row;
    }
  }
}

TEST_P(RowwiseDistanceMetric, ValidityOffsetsAndPackedOutput)
{
  constexpr index_type rows  = 73;
  constexpr index_type width = 37;
  auto x                     = make_values(rows * width, 2);
  auto const y               = make_values(rows * width, 7);
  x[23 * width + 7]          = std::numeric_limits<float>::quiet_NaN();
  auto dx                    = upload(x);
  auto dy                    = upload(y);
  auto const x_rows          = make_mask(rows, 35, {1, 32});
  auto const y_rows          = make_mask(rows, 31, {17});
  auto const x_elements      = make_mask(rows * width, 7, {31 * width + 36, 67 * width + 5});
  auto const y_elements      = make_mask(rows * width, 39, {72 * width});
  auto mx_rows               = upload(x_rows);
  auto my_rows               = upload(y_rows);
  auto mx_elements           = upload(x_elements);
  auto my_elements           = upload(y_elements);
  auto const initial         = std::vector<float>(rows, 4321.0f);
  auto scores                = upload(initial);
  rmm::device_uvector<mask_word> validity(3, stream);
  rowwise_distance(handle,
                   matrix(dx, rows, width),
                   matrix(dy, rows, width),
                   view(scores),
                   GetParam(),
                   {mask(mx_rows, 35), mask(mx_elements, 7)},
                   {mask(my_rows, 31), mask(my_elements, 39)},
                   view(validity));

  auto const actual_mask = download(validity);
  auto const actual      = download(scores);
  constexpr std::array<index_type, 6> invalid{1, 17, 31, 32, 67, 72};
  for (index_type row = 0; row < rows; ++row) {
    auto const valid = std::find(invalid.begin(), invalid.end(), row) == invalid.end();
    EXPECT_EQ(bool(actual_mask[row / 32] & (mask_word{1} << (row % 32))), valid) << row;
    if (!valid) {
      EXPECT_EQ(actual[row], initial[row]) << row;
    } else if (row == 23) {
      EXPECT_TRUE(std::isnan(actual[row])) << row;
    } else {
      auto const expected =
        reference(GetParam(), x.data() + row * width, y.data() + row * width, width);
      EXPECT_NEAR(actual[row], expected, 1e-5 * std::max(1.0, std::abs(expected))) << row;
    }
  }
  EXPECT_EQ(actual_mask.back() >> (rows % 32), 0u);
}

TEST_P(RowwiseDistanceMetric, BroadcastValidity)
{
  constexpr index_type rows  = 37;
  constexpr index_type width = 3;
  auto const x               = make_values(rows * width, 2);
  auto const y               = make_values(width, 7);
  auto dx                    = upload(x);
  auto dy                    = upload(y);
  auto const absent_row      = make_mask(1, 5, {0});
  auto const absent_element  = make_mask(width, 28, {2});
  auto const column_rows     = make_mask(rows, 0, {4});
  auto mrow                  = upload(absent_row);
  auto melement              = upload(absent_element);
  auto mcolumn               = upload(column_rows);
  rmm::device_uvector<float> scores(rows, stream);
  rmm::device_uvector<mask_word> validity(2, stream);
  auto const column  = matrix(dx, rows, width);
  auto const literal = matrix(dy, 1, width);

  rowwise_distance(
    handle, column, literal, view(scores), GetParam(), {mask(mcolumn), {}}, {}, view(validity));
  EXPECT_EQ(download(validity), (std::vector<mask_word>{0xffffffefu, 0x1fu}));

  rowwise_distance(
    handle, literal, column, view(scores), GetParam(), {mask(mrow, 5), {}}, {}, view(validity));
  EXPECT_EQ(download(validity), (std::vector<mask_word>{0, 0}));

  rowwise_distance(handle,
                   column,
                   literal,
                   view(scores),
                   GetParam(),
                   {},
                   {{}, mask(melement, 28)},
                   view(validity));
  EXPECT_EQ(download(validity), (std::vector<mask_word>{0, 0}));
}

TEST_P(RowwiseDistanceMetric, EmptyVectorsAndZeroRows)
{
  rmm::device_uvector<float> empty(0, stream);
  rmm::device_uvector<float> scores(3, stream);
  rmm::device_uvector<mask_word> validity(1, stream);
  rowwise_distance(handle,
                   matrix(empty, 3, 0),
                   matrix(empty, 1, 0),
                   view(scores),
                   GetParam(),
                   {},
                   {},
                   view(validity));
  EXPECT_EQ(download(validity), (std::vector<mask_word>{7}));
  for (auto score : download(scores)) {
    EXPECT_TRUE(std::isnan(score));
  }
  rowwise_distance(handle, matrix(empty, 1, 0), matrix(empty, 0, 0), view(empty), GetParam());
  rowwise_distance(handle, matrix(empty, 0, 0), matrix(empty, 1, 0), view(empty), GetParam());
}

TEST_F(RowwiseDistance, ValidityAcrossGridStride)
{
  constexpr index_type first_tail_row = 32 * 65536;
  constexpr index_type rows           = first_tail_row + 11;
  auto const x                        = std::vector<float>(rows, 1.0f);
  auto const y                        = std::vector<float>{2.0f};
  auto const initial                  = std::vector<float>(rows, -1.0f);
  auto const input_mask               = make_mask(rows, 0, {3, first_tail_row, first_tail_row + 3});
  auto dx                             = upload(x);
  auto dy                             = upload(y);
  auto packed                         = upload(input_mask);
  auto scores                         = upload(initial);
  rmm::device_uvector<mask_word> validity(input_mask.size(), stream);

  rowwise_distance(handle,
                   matrix(dx, rows, 1),
                   matrix(dy, 1, 1),
                   view(scores),
                   DistanceType::InnerProduct,
                   {mask(packed), {}},
                   {},
                   view(validity));

  auto const actual_mask = download(validity);
  EXPECT_EQ(actual_mask.front(), 0xfffffff7u);
  EXPECT_EQ(actual_mask[actual_mask.size() - 2], 0xffffffffu);
  EXPECT_EQ(actual_mask.back(), 0x7f6u);
  auto const actual = download(scores);
  EXPECT_EQ(actual[0], 2.0f);
  EXPECT_EQ(actual[first_tail_row], -1.0f);
  EXPECT_EQ(actual[first_tail_row + 1], 2.0f);
  EXPECT_EQ(actual.back(), 2.0f);
}

TEST_F(RowwiseDistance, CosineDistanceNearOrthogonalAndZeroNorm)
{
  auto const x = std::vector<float>{0x1p-26f, 1, 0, 0};
  auto const y = std::vector<float>{1, 0};
  auto dx      = upload(x);
  auto dy      = upload(y);
  rmm::device_uvector<float> scores(2, stream);
  rowwise_distance(
    handle, matrix(dx, 2, 2), matrix(dy, 1, 2), view(scores), DistanceType::CosineExpanded);
  auto const actual = download(scores);
  EXPECT_FLOAT_EQ(actual[0], 1.0f);
  EXPECT_TRUE(std::isnan(actual[1]));
}

TEST_F(RowwiseDistance, CosineExtremeMagnitudes)
{
  constexpr float large = std::numeric_limits<float>::max();
  constexpr float tiny  = std::numeric_limits<float>::denorm_min();
  auto dx      = upload(std::vector<float>{large, large, tiny, 0, large, large, 0x1p-100f, 0});
  auto dy      = upload(std::vector<float>{large, large, -tiny, 0, tiny, tiny, 0, 0x1p-100f});
  auto const x = matrix(dx, 4, 2);
  auto const y = matrix(dy, 4, 2);
  rmm::device_uvector<float> scores(4, stream);

  rowwise_distance(handle, x, y, view(scores), DistanceType::CosineExpanded);
  auto const distances = download(scores);
  EXPECT_NEAR(distances[0], 0.0f, 1e-7f);
  EXPECT_FLOAT_EQ(distances[1], 2.0f);
  EXPECT_NEAR(distances[2], 0.0f, 1e-7f);
  EXPECT_FLOAT_EQ(distances[3], 1.0f);

  auto input_mask    = upload(std::vector<mask_word>{0b0111});
  auto masked_scores = upload(std::vector<float>(4, -1.0f));
  rmm::device_uvector<mask_word> valid(1, stream);
  rowwise_distance(handle,
                   x,
                   y,
                   view(masked_scores),
                   DistanceType::CosineExpanded,
                   {mask(input_mask), {}},
                   {},
                   view(valid));
  EXPECT_EQ(download(valid), std::vector<mask_word>{0b0111});
  auto const masked_distances = download(masked_scores);
  EXPECT_FLOAT_EQ(masked_distances[0], distances[0]);
  EXPECT_FLOAT_EQ(masked_distances[1], distances[1]);
  EXPECT_FLOAT_EQ(masked_distances[2], distances[2]);
  EXPECT_FLOAT_EQ(masked_distances[3], -1.0f);
}

TEST_F(RowwiseDistance, RejectsIncompatibleShapesAndShortMasks)
{
  rmm::device_uvector<float> data(16, stream);
  rmm::device_uvector<float> scores(4, stream);
  rmm::device_uvector<mask_word> has_word(1, stream);
  rmm::device_uvector<mask_word> no_words(0, stream);
  auto const x      = matrix(data, 4, 4);
  auto const metric = DistanceType::InnerProduct;
  EXPECT_THROW(rowwise_distance(handle, x, x, view(scores), DistanceType::L1), raft::logic_error);
  EXPECT_THROW(rowwise_distance(handle, x, matrix(data, 4, 3), view(scores), metric),
               raft::logic_error);
  EXPECT_THROW(rowwise_distance(handle, x, matrix(data, 3, 4), view(scores), metric),
               raft::logic_error);
  EXPECT_THROW(rowwise_distance(handle, x, x, view(data), metric), raft::logic_error);
  EXPECT_THROW(rowwise_distance(handle, x, x, view(scores), metric, {}, {}, view(no_words)),
               raft::logic_error);
  EXPECT_THROW(rowwise_distance(
                 handle, x, x, view(scores), metric, {{}, mask(has_word, 20)}, {}, view(has_word)),
               raft::logic_error);
}

INSTANTIATE_TEST_SUITE_P(Metrics,
                         RowwiseDistanceMetric,
                         testing::Values(DistanceType::InnerProduct,
                                         DistanceType::L2Unexpanded,
                                         DistanceType::CosineExpanded));

}  // namespace
}  // namespace cuvs::distance
