/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../ann_ivf_pq.cuh"

#include <raft/core/copy.hpp>
#include <raft/random/rng.cuh>

#include <cmath>

namespace cuvs::neighbors::ivf_pq {

using f32_f32_i64             = ivf_pq_test<float, float, int64_t>;
using f32_f32_i64_flat_layout = ivf_pq_flat_layout_test<float, float, int64_t>;
using f32_f32_i64_filter      = ivf_pq_filter_test<float, float, int64_t>;

TEST_BUILD_HOST_INPUT_SEARCH(f32_f32_i64)
TEST_BUILD_HOST_INPUT_OVERLAP_SEARCH(f32_f32_i64)
TEST_BUILD_EXTEND_SEARCH(f32_f32_i64)
TEST_BUILD_SERIALIZE_SEARCH(f32_f32_i64)
TEST_BUILD_PRECOMPUTED(f32_f32_i64)
INSTANTIATE(f32_f32_i64,
            defaults() + small_dims() + big_dims_moderate_lut() + enum_variety_l2() +
              enum_variety_l2sqrt() + enum_variety_ip() + enum_variety_cosine());

TEST_FLAT_LAYOUT_CODES(f32_f32_i64_flat_layout)
INSTANTIATE(f32_f32_i64_flat_layout, flat_layout_tests());

TEST_BUILD_SEARCH(f32_f32_i64_filter)
INSTANTIATE(f32_f32_i64_filter,
            defaults() + small_dims() + big_dims_moderate_lut() + enum_variety_l2() +
              enum_variety_l2sqrt() + enum_variety_ip() + enum_variety_cosine());

// With an identity rotation matrix, transform skips the rotation GEMM. Build a second index whose
// rotation matrix is the identity with one element set to `value` (at flat position `elem`), so
// the matrix is no longer the identity and the GEMM must be applied, and compare the transform
// output of both indices.
//  - `same_codes`: the edit is negligible (one ulp), so the codes must match up to rare
//    rounding-induced flips.
//  - otherwise: the edit is large, so the codes of the last subspace must differ for many rows,
//    i.e. the edit was not skipped.
static void check_identity_rotation_skips_gemm(
  int64_t n_rows, uint32_t dim, uint32_t pq_dim, size_t elem, float value, bool same_codes)
{
  raft::resources handle;
  auto stream = raft::resource::get_cuda_stream(handle);

  // Build on enough rows to train the codebooks; transform only the first n_rows of them.
  const int64_t n_build = std::max<int64_t>(n_rows, 5000);
  auto dataset          = raft::make_device_matrix<float, int64_t>(handle, n_build, dim);
  raft::random::RngState rng(1234ULL);
  raft::random::uniform(handle, rng, dataset.data_handle(), n_build * dim, 0.1f, 2.0f);

  index_params ip;
  ip.n_lists               = 16;
  ip.pq_bits               = 8;
  ip.pq_dim                = pq_dim;
  ip.force_random_rotation = false;
  auto identity_index      = build(handle, ip, raft::make_const_mdspan(dataset.view()));
  ASSERT_EQ(identity_index.rot_dim(), dim);

  auto rotation = raft::make_device_matrix<float, uint32_t>(handle, dim, dim);
  raft::copy(handle, rotation.view(), identity_index.rotation_matrix());
  raft::update_device(rotation.data_handle() + elem, &value, 1, stream);

  index<int64_t> gemm_index(handle);
  build(handle,
        ip,
        dim,
        identity_index.pq_centers(),
        identity_index.centers(),
        identity_index.centers_rot(),
        raft::make_const_mdspan(rotation.view()),
        &gemm_index);

  auto code_size = raft::ceildiv<uint32_t>(ip.pq_dim * ip.pq_bits, 8);
  auto run       = [&](const index<int64_t>& idx) {
    auto labels = raft::make_device_vector<uint32_t, int64_t>(handle, n_rows);
    auto codes  = raft::make_device_matrix<uint8_t, int64_t>(handle, n_rows, code_size);
    auto to_transform =
      raft::make_device_matrix_view<const float, int64_t>(dataset.data_handle(), n_rows, dim);
    transform(handle, idx, to_transform, labels.view(), codes.view());
    std::vector<uint32_t> h_labels(n_rows);
    std::vector<uint8_t> h_codes(n_rows * code_size);
    raft::copy(h_labels.data(), labels.data_handle(), n_rows, stream);
    raft::copy(h_codes.data(), codes.data_handle(), n_rows * code_size, stream);
    raft::resource::sync_stream(handle);
    return std::make_pair(h_labels, h_codes);
  };

  auto [labels_skip, codes_skip] = run(identity_index);
  auto [labels_gemm, codes_gemm] = run(gemm_index);

  ASSERT_EQ(labels_skip, labels_gemm);
  if (same_codes) {
    size_t n_diff = 0;
    for (size_t i = 0; i < codes_skip.size(); i++) {
      n_diff += codes_skip[i] != codes_gemm[i];
    }
    ASSERT_LE(n_diff, codes_skip.size() / 1000) << n_diff << " of " << codes_skip.size();
  } else {
    // pq_bits == 8: the last byte of each row is the code of the last subspace.
    size_t n_diff = 0;
    for (int64_t row = 0; row < n_rows; row++) {
      n_diff += codes_skip[(row + 1) * code_size - 1] != codes_gemm[(row + 1) * code_size - 1];
    }
    ASSERT_GT(n_diff, size_t(n_rows) / 10) << n_diff << " of " << n_rows;
  }
}

// Small matrix: the identity check is a single full scan.
TEST(IvfPqTransform, identity_rotation_skips_gemm_small_dim)  // NOLINT
{
  check_identity_rotation_skips_gemm(5000, 64, 16, 0, std::nextafter(1.0f, 2.0f), true);
}

// Large matrix, few rows: the check first scans the first row, then the whole matrix.
TEST(IvfPqTransform, identity_rotation_skips_gemm_large_dim_few_rows)  // NOLINT
{
  check_identity_rotation_skips_gemm(500, 1024, 128, 0, std::nextafter(1.0f, 2.0f), true);
}

// Large matrix, many rows: the check is a single full scan.
TEST(IvfPqTransform, identity_rotation_skips_gemm_large_dim_many_rows)  // NOLINT
{
  check_identity_rotation_skips_gemm(20000, 1024, 128, 0, std::nextafter(1.0f, 2.0f), true);
}

// The first row is that of the identity, but an off-diagonal element in the last row is not: the
// first-row pre-check passes and only the full scan can tell that the matrix is not the identity.
TEST(IvfPqTransform, partial_identity_rotation_not_skipped)  // NOLINT
{
  constexpr uint32_t dim = 1024;
  check_identity_rotation_skips_gemm(500, dim, 128, size_t{dim - 1} * dim, 0.5f, false);
}

// dim is not a multiple of 4: the identity check cannot use vectorized loads.
TEST(IvfPqTransform, identity_rotation_skips_gemm_unvectorized_dim)  // NOLINT
{
  check_identity_rotation_skips_gemm(5000, 90, 18, 0, std::nextafter(1.0f, 2.0f), true);
}

TEST(IvfPqTransform, partial_identity_rotation_not_skipped_unvectorized_dim)  // NOLINT
{
  constexpr uint32_t dim = 90;
  check_identity_rotation_skips_gemm(5000, dim, 18, size_t{dim - 1} * dim, 0.5f, false);
}

}  // namespace cuvs::neighbors::ivf_pq
