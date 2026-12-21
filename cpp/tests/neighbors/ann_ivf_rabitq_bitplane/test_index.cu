/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../../src/neighbors/ivf_rabitq/bitplane/rotation.cuh"
#include "bitplane_test_data.cuh"

#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>
#include <cuvs/preprocessing/quantize/rabitq.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/memory_type.hpp>
#include <raft/core/pinned_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/core/serialize.hpp>
#include <raft/random/rng.cuh>

#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>
#include <type_traits>
#include <vector>

namespace cuvs::neighbors::ivf_rabitq {

namespace rabitq = cuvs::preprocessing::quantize::rabitq;

struct bitplane_index_inputs {
  int64_t n_rows;
  uint32_t dim;
  uint32_t n_lists;
  uint32_t bits;
  std::vector<uint32_t> level_bits;
  factor_dtype level0_factors;
  cuvs::distance::DistanceType metric;
  rotation_kind rotation;
  cuvs::cluster::kmeans::kmeans_type kmeans = cuvs::cluster::kmeans::kmeans_type::KMeansBalanced;
};

inline auto operator<<(std::ostream& os, const bitplane_index_inputs& p) -> std::ostream&
{
  os << "{n_rows=" << p.n_rows << ", dim=" << p.dim << ", n_lists=" << p.n_lists
     << ", bits=" << p.bits << ", levels={";
  for (size_t k = 0; k < p.level_bits.size(); k++) {
    os << (k ? "," : "") << p.level_bits[k];
  }
  return os << "}, f16=" << (p.level0_factors == factor_dtype::float16)
            << ", metric=" << static_cast<int>(p.metric)
            << ", rotation=" << static_cast<int>(p.rotation)
            << ", kmeans=" << static_cast<int>(p.kmeans) << "}";
}

namespace {

auto make_params(const bitplane_index_inputs& p) -> bitplane_index_params
{
  bitplane_index_params ip;
  ip.metric         = p.metric;
  ip.n_lists        = p.n_lists;
  ip.bits_per_dim   = p.bits;
  ip.level_bits     = p.level_bits;
  ip.level0_factors = p.level0_factors;
  ip.rotation       = p.rotation;
  ip.kmeans_type    = p.kmeans;
  return ip;
}

/**
 * Reference packing on the host: level `k` holds bits [B - P_k, B - P_k + b_k) of every B-bit
 * code (P_k the bits of levels 0..k), dimension d at bits [d b_k, d b_k + b_k) of the row's
 * little-endian bit stream.
 */
auto pack_reference(const std::vector<uint8_t>& codes,
                    int64_t n,
                    uint32_t pd,
                    const std::vector<uint32_t>& level_bits,
                    uint32_t k) -> std::vector<uint8_t>
{
  uint32_t total = 0, prefix = 0;
  for (size_t j = 0; j < level_bits.size(); j++) {
    total += level_bits[j];
    if (j <= k) { prefix += level_bits[j]; }
  }
  const uint32_t b = level_bits[k];
  const int64_t rb = int64_t{pd} * b / 8;
  std::vector<uint8_t> out(n * rb, 0);
  for (int64_t r = 0; r < n; r++) {
    for (uint32_t d = 0; d < pd; d++) {
      const uint32_t v = (codes[r * pd + d] >> (total - prefix)) & ((1u << b) - 1u);
      for (uint32_t i = 0; i < b; i++) {
        const uint64_t bit = uint64_t{d} * b + i;
        if ((v >> i) & 1u) { out[r * rb + bit / 8] |= uint8_t(1u << (bit % 8)); }
      }
    }
  }
  return out;
}

/**
 * Reference factors (fp64, from their definition) of the prefix code of levels 0..k: with the
 * residual r, the list's rotated centroid c and the centered prefix code y,
 * f_rescale = |r|^2 / <y, r>, f_error = |r| sqrt(1 - cos^2) / cos / sqrt(D - 1) (cos the cosine of
 * y and r), f_w = f_rescale |y|; L2: (2 f_rescale, -|r|^2 - 2 f_rescale <y, c>, 2 f_error, 2 f_w),
 * inner product: (f_rescale, <r, c> - f_rescale <y, c>, f_error, f_w).
 */
auto factor_reference(const float* r,
                      const float* c,
                      const uint8_t* code,
                      uint32_t pd,
                      uint32_t total_bits,
                      uint32_t prefix_bits,
                      bool l2) -> std::array<double, 4>
{
  double nr2 = 0, rc = 0, yo = 0, yy = 0, yc = 0;
  const double half_range = 0.5 * double((1u << prefix_bits) - 1u);
  for (uint32_t d = 0; d < pd; d++) {
    const double y = double(code[d] >> (total_bits - prefix_bits)) - half_range;
    nr2 += double(r[d]) * r[d];
    rc += double(r[d]) * c[d];
    yo += y * r[d];
    yy += y * y;
    yc += y * c[d];
  }
  const double cosv = yo / std::sqrt(nr2 * yy);
  double fr         = nr2 / yo;
  double fe =
    std::sqrt(nr2) * std::sqrt(std::max(1.0 - cosv * cosv, 0.0)) / cosv / std::sqrt(double(pd - 1));
  double fw = fr * std::sqrt(yy);
  if (l2) { return {2 * fr, -nr2 - 2 * fr * yc, 2 * fe, 2 * fw}; }
  return {fr, rc - fr * yc, fe, fw};
}

}  // namespace

class IvfRabitqBitplaneIndexTest : public ::testing::TestWithParam<bitplane_index_inputs> {
 protected:
  raft::resources res_;
};

/**
 * The code levels of a built index are the quantizer's codes: re-encode every row (rotated with
 * the index's own rotation, which is batch-invariant) with transform_residuals and compare with a
 * reference packing; the code packer round-trips them, the factors of every prefix level match
 * their fp64 definition, and the memory estimate matches the index's arrays.
 */
TEST_P(IvfRabitqBitplaneIndexTest, LevelsAreQuantizerCodes)
{
  const auto p  = GetParam();
  auto data     = test::clustered_data(p.n_rows, p.dim, 16, 42);
  auto d_data   = test::to_device(res_, data, p.n_rows, p.dim);
  auto ip       = make_params(p);
  ip.batch_size = 1000;  // several encode batches
  auto index    = build(res_, ip, raft::make_const_mdspan(d_data.view()));
  ASSERT_EQ(index.size(), p.n_rows);
  ASSERT_EQ(index.padded_dim() % 64, 0u);
  ASSERT_TRUE(index.rows().has_value());
  ASSERT_EQ(index.bits_per_dim(), p.bits);
  const auto lb = p.level_bits.empty() ? std::vector<uint32_t>(p.bits / 2, 2u) : p.level_bits;
  ASSERT_EQ(index.level_bits(), lb);
  ASSERT_EQ(index.level0_factor_dtype(), p.level0_factors);
  const uint32_t pd = index.padded_dim();
  const bool cosine = p.metric == cuvs::distance::DistanceType::CosineExpanded;
  const bool l2     = p.metric == cuvs::distance::DistanceType::L2Expanded;
  const int64_t n   = p.n_rows;
  const uint32_t nl = index.n_levels();

  auto offsets = test::to_host(res_, index.list_offsets());
  auto ids     = test::to_host(res_, index.indices());
  std::vector<float> x_pad(n * pd, 0.0f);
  for (int64_t pos = 0; pos < n; pos++) {
    const int64_t id = ids[pos];
    double s         = 0;
    for (uint32_t d = 0; d < p.dim; d++) {
      s += double(data[id * p.dim + d]) * data[id * p.dim + d];
    }
    const float scale = cosine ? static_cast<float>(1.0 / std::sqrt(s)) : 1.0f;
    for (uint32_t d = 0; d < p.dim; d++) {
      x_pad[pos * pd + d] = data[id * p.dim + d] * scale;
    }
  }
  auto d_x = test::to_device(res_, x_pad, n, pd);
  auto d_r = raft::make_device_matrix<float, int64_t>(res_, n, pd);
  detail::bitplane::rotate_rows(res_, index, d_x.data_handle(), d_r.data_handle(), n);
  auto r  = test::to_host(res_, d_r.view());
  auto rc = test::to_host(res_, index.rotated_centers());
  for (uint32_t l = 0; l < p.n_lists; l++) {
    for (int64_t pos = offsets[l]; pos < offsets[l + 1]; pos++) {
      for (uint32_t d = 0; d < pd; d++) {
        r[pos * pd + d] -= rc[int64_t{l} * pd + d];
      }
    }
  }
  auto d_res   = test::to_device(res_, r, n, pd);
  auto d_codes = raft::make_device_matrix<uint8_t, int64_t>(res_, n, pd);
  auto d_fac   = raft::make_device_matrix<float, int64_t>(res_, n, 3);
  rabitq::transform_residuals(res_,
                              index.encoder(),
                              raft::make_const_mdspan(d_res.view()),
                              std::nullopt,
                              d_codes.view(),
                              d_fac.view());
  const auto codes = test::to_host(res_, d_codes.view());

  // every level against the reference packing
  for (uint32_t k = 0; k < nl; k++) {
    const auto want    = pack_reference(codes, n, pd, lb, k);
    const auto got     = test::level_to_host(res_, index, k);
    int64_t mismatches = 0;
    ASSERT_EQ(want.size(), got.size());
    for (size_t i = 0; i < want.size(); i++) {
      mismatches += want[i] != got[i];
    }
    EXPECT_EQ(mismatches, 0) << "level " << k << " differs from the quantizer's codes";
  }
  // the code packer writes the concatenated levels
  const auto index_levels = test::packed_levels(res_, index);
  auto index_codes        = test::to_device(res_, index_levels);
  const auto codes_view   = raft::make_const_mdspan(index_codes.view());
  auto packed             = raft::make_device_vector<uint8_t, int64_t>(res_, codes_view.extent(0));
  helpers::bitplane_codepacker::pack(
    res_, raft::make_const_mdspan(d_codes.view()), lb, packed.view());
  EXPECT_EQ(test::to_host(res_, packed.view()), index_levels);
  // unpacking every level gives the per-dimension codes back, a prefix of levels the top bits
  auto back = raft::make_device_matrix<uint8_t, int64_t>(res_, n, pd);
  helpers::bitplane_codepacker::unpack(res_, codes_view, lb, nl, back.view());
  EXPECT_EQ(codes, test::to_host(res_, back.view()));
  for (uint32_t m = 1; m < nl; m++) {
    helpers::bitplane_codepacker::unpack(res_, codes_view, lb, m, back.view());
    uint32_t prefix = 0;
    for (uint32_t k = 0; k < m; k++) {
      prefix += lb[k];
    }
    const auto c = test::to_host(res_, back.view());
    for (size_t i = 0; i < c.size(); i++) {
      ASSERT_EQ(c[i], codes[i] >> (p.bits - prefix)) << "prefix of " << m << " levels";
    }
  }

  // the factors of every prefix level against their definition (fp16 level-0 factors within
  // their rounding, f_error and f_w rounded up)
  uint32_t prefix = 0;
  for (uint32_t k = 0; k < nl; k++) {
    prefix += lb[k];
    const auto f         = test::factors_to_host(res_, index, k);
    const bool f16_level = k == 0 && p.level0_factors == factor_dtype::float16;
    const auto sc =
      f16_level ? test::to_host(res_, index.level0_factor_scales()) : std::vector<float>{};
    int64_t bad = 0;
    for (uint32_t l = 0; l < p.n_lists; l++) {
      for (int64_t pos = offsets[l]; pos < offsets[l + 1]; pos++) {
        const auto want  = factor_reference(r.data() + pos * pd,
                                           rc.data() + int64_t{l} * pd,
                                           codes.data() + pos * pd,
                                           pd,
                                           p.bits,
                                           prefix,
                                           l2);
        const float* got = f.data() + pos * 4;
        for (int j = 0; j < 4; j++) {
          // fp16: relative rounding 2^-10 of the list scale, fp32: of the value; f_error is in
          // fp64 here but in the kernel too, so it only differs by the final rounding up
          const double tol  = f16_level ? std::ldexp(1.0, -10) * sc[l * 4 + j] * 1.01 + 1e-7
                                        : 1e-5 * std::fabs(want[j]) + 1e-6;
          const double diff = double(got[j]) - want[j];
          if (j >= 2) {
            bad += !(diff >= -1e-6 * std::fabs(want[j]) && diff <= tol + 2e-6 * std::fabs(want[j]));
          } else {
            bad += !(std::fabs(diff) <= tol);
          }
        }
      }
    }
    EXPECT_EQ(bad, 0) << "factors of level " << k << " differ from their definition";
  }

  // For L2, the factors of the full code are the quantizer's own triplet (with the list's
  // centroid) in score form: (-f_rescale, -f_add, f_error / 1.9).
  if (l2 && !(nl == 1 && p.level0_factors == factor_dtype::float16)) {
    const uint32_t l = 0;
    const int64_t m  = offsets[l + 1] - offsets[l];
    ASSERT_GT(m, 0);
    auto fac3 = raft::make_device_matrix<float, int64_t>(res_, m, 3);
    auto c8   = raft::make_device_matrix<uint8_t, int64_t>(res_, m, pd);
    rabitq::transform_residuals(
      res_,
      index.encoder(),
      raft::make_device_matrix_view<const float, int64_t>(
        d_res.data_handle() + offsets[l] * pd, m, pd),
      std::make_optional(raft::make_device_vector_view<const float, int64_t>(
        index.rotated_centers().data_handle() + int64_t{l} * pd, pd)),
      c8.view(),
      fac3.view());
    auto f3       = test::to_host(res_, fac3.view());
    const auto lf = test::factors_to_host(res_, index, nl - 1);
    for (int64_t i = 0; i < m; i++) {
      const float* f = lf.data() + (offsets[l] + i) * 4;
      EXPECT_NEAR(f[0], -f3[i * 3 + 1], 1e-4 * std::fabs(f3[i * 3 + 1]) + 1e-6);
      EXPECT_NEAR(f[1], -f3[i * 3 + 0], 1e-4 * std::fabs(f3[i * 3 + 0]) + 1e-6);
      // the quantizer forms 1 - cos^2 in fp32, which loses digits as cos -> 1 (8-bit codes); ours
      // is computed in fp64
      const double tol = p.bits >= 8 ? 1e-2 : 1e-3;
      EXPECT_NEAR(f[2], f3[i * 3 + 2] / 1.9f, tol * f3[i * 3 + 2] + 1e-6);
    }
  }
  EXPECT_GT(index.rotation_error(), 0.0f);
  EXPECT_LT(index.rotation_error(), 1e-4f);

  // the memory estimate matches the arrays of the index
  const auto est = bitplane_memory(n, p.dim, ip, sizeof(float));
  ASSERT_EQ(est.levels.size(), nl);
  uint64_t code_bytes = 0, factor_bytes = 0;
  for (uint32_t k = 0; k < nl; k++) {
    EXPECT_EQ(est.levels[k].bits, lb[k]);
    EXPECT_EQ(est.levels[k].placement, level_placement::device);
    code_bytes += est.levels[k].code_bytes;
    factor_bytes += est.levels[k].factor_bytes;
    // the arrays of the levels: level 0's codes, the records of the others
    EXPECT_EQ(est.levels[k].code_bytes + (k > 0 ? est.levels[k].factor_bytes : 0) +
                est.levels[k].padding_bytes,
              uint64_t(index.level_bytes(k)))
      << "level " << k;
  }
  uint64_t padding_bytes = 0;
  for (uint32_t k = 0; k < nl; k++) {
    padding_bytes += est.levels[k].padding_bytes;
  }
  EXPECT_EQ(code_bytes + factor_bytes + padding_bytes,
            uint64_t(index.codes().size() + index.factors().size() * sizeof(float) +
                     index.level0_factors_half().size() * sizeof(half)));
  EXPECT_GE(est.device_bytes, code_bytes + factor_bytes);
  EXPECT_EQ(est.host_bytes, 0u);
  EXPECT_EQ(est.row_bytes, uint64_t(n) * p.dim * sizeof(float));
}

/**
 * A build from host rows is the build from device rows (up to the k-means centers' last bits) but
 * without attached rows; pinned rows attach, pageable ones are rejected; serialization round-trips
 * every array but the rows, and a truncated stream is rejected.
 */
TEST_P(IvfRabitqBitplaneIndexTest, HostBuildEqualsDeviceBuildAndSerializes)
{
  const auto p  = GetParam();
  auto data     = test::clustered_data(p.n_rows, p.dim, 16, 7);
  auto d_data   = test::to_device(res_, data, p.n_rows, p.dim);
  auto ip       = make_params(p);
  ip.batch_size = 777;
  auto a        = build(res_, ip, raft::make_const_mdspan(d_data.view()));
  auto b        = build(
    res_, ip, raft::make_host_matrix_view<const float, int64_t>(data.data(), p.n_rows, p.dim));
  EXPECT_TRUE(a.rows().has_value());
  EXPECT_FALSE(b.rows().has_value());
  // The encoding is deterministic, but the balanced k-means accumulates its centers with atomics,
  // so two builds can differ in the last bits of the centers. Equal centers must give equal codes;
  // otherwise the codes may differ only where a residual coordinate sits on a quantization
  // boundary.
  const auto ca = test::to_host(res_, a.centers());
  const auto cb = test::to_host(res_, b.centers());
  ASSERT_EQ(ca.size(), cb.size());
  for (size_t i = 0; i < ca.size(); i++) {
    ASSERT_NEAR(ca[i], cb[i], 1e-5f * (1.0f + std::fabs(ca[i])));
  }
  const uint32_t nl = a.n_levels();
  if (ca == cb) {
    EXPECT_EQ(test::to_host(res_, a.indices()), test::to_host(res_, b.indices()));
    EXPECT_EQ(test::to_host(res_, a.codes()), test::to_host(res_, b.codes()));
    EXPECT_EQ(test::to_host(res_, a.factors()), test::to_host(res_, b.factors()));
    EXPECT_EQ(test::half_bits(test::to_host(res_, a.level0_factors_half())),
              test::half_bits(test::to_host(res_, b.level0_factors_half())));
  } else {
    // Rows (matched by dataset index: a row may change lists) whose lists and codes agree on every
    // level must have (nearly) the same factors; few rows differ.
    const int64_t n = a.size();
    std::vector<std::vector<uint8_t>> la(nl), lbv(nl);
    std::vector<std::vector<float>> fa(nl), fb(nl);
    for (uint32_t k = 0; k < nl; k++) {
      la[k]  = test::level_to_host(res_, a, k);
      lbv[k] = test::level_to_host(res_, b, k);
      fa[k]  = test::factors_to_host(res_, a, k);
      fb[k]  = test::factors_to_host(res_, b, k);
    }
    auto where = [&](const bitplane_index<float, int64_t>& x) {
      const auto ids = test::to_host(res_, x.indices());
      const auto off = test::to_host(res_, x.list_offsets());
      std::vector<std::pair<int64_t, uint32_t>> w(n);  // (position, list) of every dataset index
      for (uint32_t l = 0; l < x.n_lists(); l++) {
        for (int64_t pos = off[l]; pos < off[l + 1]; pos++) {
          w[ids[pos]] = {pos, l};
        }
      }
      return w;
    };
    const auto wa  = where(a);
    const auto wb  = where(b);
    int64_t differ = 0;
    for (int64_t id = 0; id < n; id++) {
      const auto [pa, list_a] = wa[id];
      const auto [pb, list_b] = wb[id];
      bool same               = list_a == list_b;
      for (uint32_t k = 0; k < nl && same; k++) {
        const int64_t rb = a.level_row_bytes(k);
        same             = std::equal(
          la[k].begin() + pa * rb, la[k].begin() + (pa + 1) * rb, lbv[k].begin() + pb * rb);
      }
      if (!same) {
        differ++;
        continue;
      }
      for (uint32_t k = 0; k < nl; k++) {
        // fp16 level-0 factors depend on their list's scale, i.e. on the other rows of the list
        const float tol = (k == 0 && p.level0_factors == factor_dtype::float16) ? 2e-3f : 1e-4f;
        for (int j = 0; j < 4; j++) {
          const float x = fa[k][pa * 4 + j], y = fb[k][pb * 4 + j];
          EXPECT_NEAR(x, y, tol * (std::fabs(x) + 1.0f)) << "row " << id << " level " << k;
        }
      }
    }
    EXPECT_LE(differ, n / 20) << "rows whose lists or codes differ between the two builds";
  }

  // rows: pageable host memory is rejected, pinned host memory is attached through its device
  // pointer
  EXPECT_THROW(
    b.update_rows(res_,
                  raft::make_host_matrix_view<const float, int64_t>(data.data(), p.n_rows, p.dim)),
    raft::logic_error);
  auto pinned = raft::make_pinned_matrix<float, int64_t>(res_, p.n_rows, p.dim);
  std::copy(data.begin(), data.end(), pinned.data_handle());
  b.update_rows(
    res_, raft::make_host_matrix_view<const float, int64_t>(pinned.data_handle(), p.n_rows, p.dim));
  EXPECT_TRUE(b.rows().has_value());

  std::stringstream ss;
  serialize(res_, ss, a);
  bitplane_index<float, int64_t> c(res_);
  deserialize(res_, ss, &c);
  EXPECT_FALSE(c.rows().has_value()) << "rows are never serialized";
  EXPECT_EQ(c.size(), a.size());
  EXPECT_EQ(c.dim(), a.dim());
  EXPECT_EQ(c.metric(), a.metric());
  EXPECT_EQ(c.rotation(), a.rotation());
  EXPECT_EQ(c.bits_per_dim(), a.bits_per_dim());
  EXPECT_EQ(c.level_bits(), a.level_bits());
  EXPECT_EQ(c.level0_factor_dtype(), a.level0_factor_dtype());
  EXPECT_EQ(c.device_levels(), a.device_levels());
  EXPECT_EQ(c.rotation_error(), a.rotation_error());
  EXPECT_EQ(c.encoder().const_scaling_factor, a.encoder().const_scaling_factor);
  EXPECT_EQ(test::to_host(res_, a.centers()), test::to_host(res_, c.centers()));
  EXPECT_EQ(test::to_host(res_, a.center_norms()), test::to_host(res_, c.center_norms()));
  EXPECT_EQ(test::to_host(res_, a.rotated_centers()), test::to_host(res_, c.rotated_centers()));
  EXPECT_EQ(test::to_host(res_, a.list_offsets()), test::to_host(res_, c.list_offsets()));
  EXPECT_EQ(test::to_host(res_, a.list_sizes()), test::to_host(res_, c.list_sizes()));
  EXPECT_EQ(test::to_host(res_, a.max_residual_norms()),
            test::to_host(res_, c.max_residual_norms()));
  EXPECT_EQ(test::to_host(res_, a.indices()), test::to_host(res_, c.indices()));
  EXPECT_EQ(test::to_host(res_, a.codes()), test::to_host(res_, c.codes()));
  EXPECT_EQ(test::to_host(res_, a.factors()), test::to_host(res_, c.factors()));
  EXPECT_EQ(test::half_bits(test::to_host(res_, a.level0_factors_half())),
            test::half_bits(test::to_host(res_, c.level0_factors_half())));
  EXPECT_EQ(test::to_host(res_, a.level0_factor_scales()),
            test::to_host(res_, c.level0_factor_scales()));
  if (a.rotation() == rotation_kind::haar) {
    EXPECT_EQ(test::to_host(res_, a.rotation_matrix()), test::to_host(res_, c.rotation_matrix()));
  } else {
    EXPECT_EQ(test::to_host(res_, a.fht_rotator().flip_bits.view()),
              test::to_host(res_, c.fht_rotator().flip_bits.view()));
  }
  // a truncated stream is rejected
  const auto bytes = ss.str();
  std::stringstream cut(bytes.substr(0, bytes.size() / 2));
  bitplane_index<float, int64_t> d(res_);
  EXPECT_ANY_THROW(deserialize(res_, cut, &d));
}

/**
 * Levels and the id map in pinned host memory hold the same data: a device index re-read with
 * host placements, and an index built from host rows straight into host placements.
 */
TEST_P(IvfRabitqBitplaneIndexTest, HostPlacementsHoldTheSameIndex)
{
  const auto p      = GetParam();
  auto data         = test::clustered_data(p.n_rows, p.dim, 16, 9);
  auto d_data       = test::to_device(res_, data, p.n_rows, p.dim);
  auto ip           = make_params(p);
  ip.batch_size     = 700;
  auto a            = build(res_, ip, raft::make_const_mdspan(d_data.view()));
  const uint32_t nl = a.n_levels();
  auto same         = [&](const bitplane_index<float, int64_t>& x,
                  const bitplane_index<float, int64_t>& y) {
    ASSERT_EQ(x.n_levels(), y.n_levels());
    for (uint32_t k = 0; k < x.n_levels(); k++) {
      EXPECT_EQ(test::level_to_host(res_, x, k), test::level_to_host(res_, y, k)) << "level " << k;
      EXPECT_EQ(test::factors_to_host(res_, x, k), test::factors_to_host(res_, y, k))
        << "factors of level " << k;
    }
    EXPECT_EQ(test::to_host(res_, x.indices()), test::to_host(res_, y.indices()));
    EXPECT_EQ(test::to_host(res_, x.list_offsets()), test::to_host(res_, y.list_offsets()));
    EXPECT_EQ(test::to_host(res_, x.max_residual_norms()),
              test::to_host(res_, y.max_residual_norms()));
  };
  std::stringstream ss;
  serialize(res_, ss, a);
  for (uint32_t dl = 1; dl <= nl; dl++) {
    for (auto id_map : {memory_placement::device, memory_placement::host}) {
      std::stringstream in(ss.str());
      bitplane_index<float, int64_t> h(res_);
      deserialize(res_, in, &h, dl, id_map);
      EXPECT_EQ(h.device_levels(), dl);
      EXPECT_EQ(h.id_map_placement(), id_map);
      uint64_t device_code_bytes = 0;
      for (uint32_t k = 0; k < dl; k++) {
        device_code_bytes += uint64_t(h.level_bytes(k));
      }
      EXPECT_EQ(uint64_t(h.codes().size()), device_code_bytes);
      // the device arrays of the levels are what the estimate says, the id map is where it should
      // be
      auto ipp          = ip;
      ipp.device_levels = dl;
      ipp.id_map        = id_map;
      const auto est    = bitplane_memory(p.n_rows, p.dim, ipp, sizeof(float));
      uint64_t est_dev = 0, est_host = 0;
      for (const auto& l : est.levels) {
        (l.placement == level_placement::device ? est_dev : est_host) +=
          l.code_bytes + l.factor_bytes + l.padding_bytes;
      }
      EXPECT_EQ(est.file_bytes, 0u);  // as built: the refine levels in pinned host memory
      EXPECT_EQ(est_dev,
                uint64_t(h.codes().size() + h.factors().size() * sizeof(float) +
                         h.level0_factors_half().size() * sizeof(half)));
      EXPECT_EQ(est.host_bytes,
                est_host + (id_map == memory_placement::host ? uint64_t(p.n_rows) * 4 : 0));
      const auto ids_info = raft::get_pointer_memory_info(h.indices().data_handle());
      EXPECT_EQ(ids_info.type == raft::memory_type::device, id_map == memory_placement::device);
      for (uint32_t k = 0; k < nl; k++) {
        const auto info = raft::get_pointer_memory_info(h.level_data(k));
        EXPECT_EQ(info.type == raft::memory_type::device, k < dl) << "level " << k;
        if (k == 0 && h.level0_factor_data() != nullptr) {
          const auto fi = raft::get_pointer_memory_info(h.level0_factor_data());
          EXPECT_EQ(fi.type == raft::memory_type::device, k < dl) << "factors of level " << k;
        }
      }
      same(a, h);
      // and it serializes like the device index (the placements are written as they are)
      std::stringstream again;
      serialize(res_, again, h);
      bitplane_index<float, int64_t> back(res_);
      deserialize(res_, again, &back, nl, memory_placement::device);
      same(a, back);
    }
  }
  // a build from host rows straight into host placements
  auto ih          = ip;
  ih.device_levels = 1;
  ih.id_map        = memory_placement::host;
  auto b           = build(
    res_, ih, raft::make_host_matrix_view<const float, int64_t>(data.data(), p.n_rows, p.dim));
  EXPECT_EQ(b.device_levels(), 1u);
  EXPECT_EQ(b.id_map_placement(), memory_placement::host);
  // whatever its lists: the shape, a permutation as id map, every array where it should be, and
  // the device arrays the estimate gives
  const auto est_d = bitplane_memory(p.n_rows, p.dim, ip, sizeof(float));
  const auto est_h = bitplane_memory(p.n_rows, p.dim, ih, sizeof(float));
  EXPECT_EQ(b.size(), a.size());
  EXPECT_EQ(b.level_bits(), a.level_bits());
  EXPECT_EQ(test::to_host(res_, b.list_offsets()).back(), b.size());
  auto ids = test::to_host(res_, b.indices());
  std::sort(ids.begin(), ids.end());
  for (int64_t i = 0; i < b.size(); i++) {
    ASSERT_EQ(ids[i], i);
  }
  EXPECT_NE(raft::get_pointer_memory_info(b.indices().data_handle()).type,
            raft::memory_type::device);
  for (uint32_t k = 0; k < nl; k++) {
    const auto info = raft::get_pointer_memory_info(b.level_data(k));
    EXPECT_EQ(info.type == raft::memory_type::device, k == 0) << "level " << k;
  }
  EXPECT_EQ(est_h.levels[0].code_bytes + est_h.levels[0].factor_bytes,
            uint64_t(b.codes().size() + b.factors().size() * sizeof(float) +
                     b.level0_factors_half().size() * sizeof(half)));
  // the same index when the k-means centers are the same. The balanced k-means accumulates its
  // centers with atomics, so two builds may differ in their last bits: then only the shape,
  // placement and memory checks here apply (the NOTE says so), and the codes and factors of a host
  // build against a device build with other centers are checked by
  // HostBuildEqualsDeviceBuildAndSerializes. On these seeds the centers have come out equal.
  if (test::to_host(res_, a.centers()) == test::to_host(res_, b.centers())) {
    same(a, b);
  } else {
    std::printf(
      "[   NOTE   ] the device and host builds have different k-means centers: the host build was "
      "compared by shape, placement and memory only\n");
  }
  // the estimate counts the id map and the levels where they are
  uint64_t moved = uint64_t(p.n_rows) * 4;  // the id map: 4 bytes per row
  for (uint32_t k = 1; k < nl; k++) {
    moved +=
      est_d.levels[k].code_bytes + est_d.levels[k].factor_bytes + est_d.levels[k].padding_bytes;
  }
  EXPECT_EQ(est_h.host_bytes, moved);
  EXPECT_EQ(est_h.device_bytes + moved, est_d.device_bytes);
}

/**
 * The refine levels are records: the level's codes, then its factors at the next multiple of 16
 * bytes, zero-padded to a multiple of 32 bytes (`record_layout::aligned`) or 16 bytes
 * (`record_layout::packed`), packed whole into 4 KiB blocks in position order, the tail of every
 * block zero. The same in device memory and in pinned host memory (loaded, or built there from
 * host rows), and the layout is serialized.
 */
TEST_P(IvfRabitqBitplaneIndexTest, RefineLevelsAreBlockedRecords)
{
  const auto p = GetParam();
  auto data    = test::clustered_data(p.n_rows, p.dim, 16, 11);
  auto d_data  = test::to_device(res_, data, p.n_rows, p.dim);
  for (auto layout : {record_layout::aligned, record_layout::packed}) {
    const uint64_t align = layout == record_layout::aligned ? 32 : 16;
    auto ip              = make_params(p);
    ip.refine_records    = layout;
    auto a               = build(res_, ip, raft::make_const_mdspan(d_data.view()));
    const auto n         = a.size();
    const auto nl        = a.n_levels();
    EXPECT_EQ(a.refine_record_layout(), layout);
    EXPECT_EQ(a.level_record_bytes(0), a.level_row_bytes(0));
    EXPECT_EQ(a.level_bytes(0), n * int64_t(a.level_row_bytes(0)));
    for (int64_t pos : {int64_t{0}, int64_t{1}, n - 1}) {
      EXPECT_EQ(a.level_row_offset(0, pos), pos * int64_t(a.level_row_bytes(0)));
    }
    std::stringstream ss;
    serialize(res_, ss, a);
    bitplane_index<float, int64_t> h(res_);
    deserialize(res_, ss, &h, 1);  // the refine levels in pinned host memory
    EXPECT_EQ(h.refine_record_layout(), layout);
    auto ih          = ip;
    ih.device_levels = 1;
    auto hb          = build(
      res_, ih, raft::make_host_matrix_view<const float, int64_t>(data.data(), p.n_rows, p.dim));
    const auto est = bitplane_memory(p.n_rows, p.dim, ip, sizeof(float));
    for (const auto* x : {&a, &h, &hb}) {
      for (uint32_t k = 1; k < nl; k++) {
        const uint64_t rb  = x->level_row_bytes(k);
        const uint32_t rec = x->level_record_bytes(k);
        const uint64_t fo  = (rb + 15) / 16 * 16;
        EXPECT_EQ(rec, (fo + 16 + align - 1) / align * align) << "level " << k;
        EXPECT_EQ(est.levels[k].record_bytes, rec) << "level " << k;
        const int64_t per_block = 4096 / rec;
        EXPECT_EQ(x->level_bytes(k), (n + per_block - 1) / per_block * 4096) << "level " << k;
        EXPECT_EQ(reinterpret_cast<uintptr_t>(x->level_data(k)) % 256, 0u) << "level " << k;
        const auto bytes = test::level_array_to_host(res_, *x, k);
        // the codes and factors of `a`, or of the host build (whose k-means centers may differ)
        const auto codes = test::level_to_host(res_, x == &hb ? hb : a, k);
        const auto f     = test::factors_to_host(res_, x == &hb ? hb : a, k);
        std::vector<uint8_t> want(bytes.size(), 0);
        int64_t last = -1;
        for (int64_t pos = 0; pos < n; pos++) {
          const int64_t off = x->level_row_offset(k, pos);
          ASSERT_GT(off, last) << "level " << k << " position " << pos;
          ASSERT_EQ(off % int64_t(align), 0) << "level " << k << " position " << pos;
          ASSERT_EQ(off / 4096, (off + rec - 1) / 4096) << "a record straddles a block";
          ASSERT_LE(off + rec, int64_t(bytes.size()));
          EXPECT_EQ(off, pos / per_block * 4096 + pos % per_block * rec);
          std::memcpy(want.data() + off, codes.data() + pos * rb, rb);
          std::memcpy(want.data() + off + fo, f.data() + pos * 4, 16);
          last = off;
        }
        int64_t mismatches = 0;
        for (size_t i = 0; i < bytes.size(); i++) {
          mismatches += bytes[i] != want[i];
        }
        EXPECT_EQ(mismatches, 0) << "level " << k << (x == &a ? " (device)" : " (host)")
                                 << ": codes, factors, then zeros";
        if (x == &hb) {
          EXPECT_NE(raft::get_pointer_memory_info(x->level_data(k)).type,
                    raft::memory_type::device);
        }
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
  IvfRabitqBitplane,
  IvfRabitqBitplaneIndexTest,
  ::testing::Values(bitplane_index_inputs{3000,
                                          64,
                                          16,
                                          6,
                                          {},
                                          factor_dtype::float32,
                                          cuvs::distance::DistanceType::L2Expanded,
                                          rotation_kind::haar},
                    bitplane_index_inputs{3000,
                                          96,
                                          16,
                                          4,
                                          {},
                                          factor_dtype::float32,
                                          cuvs::distance::DistanceType::InnerProduct,
                                          rotation_kind::haar},
                    bitplane_index_inputs{3000,
                                          100,
                                          8,
                                          2,
                                          {},
                                          factor_dtype::float16,
                                          cuvs::distance::DistanceType::CosineExpanded,
                                          rotation_kind::fht_kac},
                    bitplane_index_inputs{3000,
                                          128,
                                          32,
                                          8,
                                          {4, 4},
                                          factor_dtype::float32,
                                          cuvs::distance::DistanceType::L2Expanded,
                                          rotation_kind::fht_kac},
                    bitplane_index_inputs{3000,
                                          192,
                                          16,
                                          6,
                                          {1, 2, 3},
                                          factor_dtype::float16,
                                          cuvs::distance::DistanceType::InnerProduct,
                                          rotation_kind::haar},
                    bitplane_index_inputs{3000,
                                          64,
                                          16,
                                          6,
                                          {1, 2, 3},
                                          factor_dtype::float32,
                                          cuvs::distance::DistanceType::L2Expanded,
                                          rotation_kind::haar},
                    bitplane_index_inputs{3000,
                                          320,
                                          16,
                                          6,
                                          {2, 4},
                                          factor_dtype::float16,
                                          cuvs::distance::DistanceType::L2Expanded,
                                          rotation_kind::haar},
                    bitplane_index_inputs{3000,
                                          64,
                                          16,
                                          4,
                                          {4},
                                          factor_dtype::float32,
                                          cuvs::distance::DistanceType::CosineExpanded,
                                          rotation_kind::haar},
                    bitplane_index_inputs{2000,
                                          768,
                                          8,
                                          6,
                                          {1, 1, 2, 2},
                                          factor_dtype::float32,
                                          cuvs::distance::DistanceType::CosineExpanded,
                                          rotation_kind::haar},
                    // Lloyd's k-means lists
                    bitplane_index_inputs{3000,
                                          128,
                                          32,
                                          6,
                                          {1, 2, 3},
                                          factor_dtype::float16,
                                          cuvs::distance::DistanceType::L2Expanded,
                                          rotation_kind::haar,
                                          cuvs::cluster::kmeans::kmeans_type::KMeans},
                    bitplane_index_inputs{3000,
                                          96,
                                          16,
                                          4,
                                          {},
                                          factor_dtype::float32,
                                          cuvs::distance::DistanceType::InnerProduct,
                                          rotation_kind::fht_kac,
                                          cuvs::cluster::kmeans::kmeans_type::KMeans}));

/** Invalid build parameters are rejected before any work. */
TEST(IvfRabitqBitplaneParams, InvalidParamsThrow)
{
  raft::resources res;
  const int64_t n    = 600;
  const uint32_t dim = 64;
  auto data          = test::clustered_data(n, dim, 4, 3);
  auto d_data        = test::to_device(res, data, n, dim);
  auto view          = raft::make_const_mdspan(d_data.view());
  auto bad           = [&](auto edit) {
    bitplane_index_params ip;
    ip.n_lists = 8;
    edit(ip);
    EXPECT_THROW(build(res, ip, view), raft::logic_error);
  };
  bad([](auto& ip) { ip.n_lists = (1u << 24) + 1; });
  bad([](auto& ip) { ip.n_lists = 0; });
  bad([](auto& ip) { ip.max_train_points_per_cluster = 0; });
  bad([](auto& ip) { ip.batch_size = 0; });
  bad([](auto& ip) { ip.bits_per_dim = 9; });
  bad([](auto& ip) { ip.bits_per_dim = 5; });     // odd without level_bits
  bad([](auto& ip) { ip.level_bits = {3, 3}; });  // level 0 must have 1, 2 or 4 bits
  bad([](auto& ip) { ip.level_bits = {1, 5}; });  // refine levels have at most 4 bits
  bad([](auto& ip) { ip.level_bits = {2, 2}; });  // does not sum to bits_per_dim
  bad([](auto& ip) { ip.device_levels = 4; });    // more than the (three) levels
  bad([](auto& ip) { ip.metric = cuvs::distance::DistanceType::L1; });
  bitplane_index_params ok;
  ok.n_lists      = 8;
  ok.bits_per_dim = 5;
  ok.level_bits   = {1, 4};
  auto index      = build(res, ok, view);
  EXPECT_EQ(index.n_levels(), 2u);
}

/**
 * The dimension is bounded at build, at construction and at load (before anything is allocated),
 * and a loaded index must have finite, non-negative centroid and residual norms.
 */
TEST(IvfRabitqBitplaneParams, InvalidShapesAndNormsAreRejected)
{
  raft::resources res;
  auto stream        = raft::resource::get_cuda_stream(res);
  const int64_t n    = 600;
  const uint32_t dim = 64;
  auto data          = test::clustered_data(n, dim, 4, 5);
  auto d_data        = test::to_device(res, data, n, dim);
  bitplane_index_params ip;
  ip.n_lists = 8;
  auto index = build(res, ip, raft::make_const_mdspan(d_data.view()));
  std::stringstream ss;
  serialize(res, ss, index);
  const std::string bytes = ss.str();
  auto load               = [&](const std::string& b) {
    std::stringstream in(b);
    bitplane_index<float, int64_t> out(res);
    deserialize(res, in, &out);
  };
  EXPECT_NO_THROW(load(bytes));

  // the shape scalars (rows, dimension) as written, with the dimension past the maximum
  auto shape = [&](uint32_t d) {
    std::stringstream s;
    raft::serialize_scalar(res, s, int64_t{n});
    raft::serialize_scalar(res, s, d);
    return s.str();
  };
  const uint32_t wide = detail::bitplane::kMaxDim + 1;
  const auto at       = bytes.find(shape(dim));
  ASSERT_NE(at, std::string::npos);
  ASSERT_EQ(at, bytes.rfind(shape(dim)));
  auto too_wide = bytes;
  too_wide.replace(at, shape(dim).size(), shape(wide));
  EXPECT_THROW(load(too_wide), raft::logic_error);

  // norms that would void the bounds
  auto corrupt = [&](raft::device_vector_view<float, int64_t> v, int64_t i, float x) {
    float old = 0;
    raft::copy(&old, v.data_handle() + i, 1, stream);
    raft::resource::sync_stream(res);
    raft::copy(v.data_handle() + i, &x, 1, stream);
    std::stringstream s;
    serialize(res, s, index);
    raft::copy(v.data_handle() + i, &old, 1, stream);
    raft::resource::sync_stream(res);
    EXPECT_THROW(load(s.str()), raft::logic_error) << "value " << x;
  };
  corrupt(index.center_norms(), 0, std::nanf(""));
  corrupt(index.center_norms(), 1, -1.0f);
  corrupt(index.max_residual_norms(), 2, INFINITY);
  corrupt(index.max_residual_norms(), 3, -0.5f);
  EXPECT_NO_THROW(load(bytes));

  // build and construction
  auto wide_data = raft::make_device_matrix<float, int64_t>(res, 16, wide);
  ip.n_lists     = 1;
  EXPECT_THROW(build(res, ip, raft::make_const_mdspan(wide_data.view())), raft::logic_error);
  const std::vector<uint32_t> levels{2, 2, 2};
  const auto l2 = cuvs::distance::DistanceType::L2Expanded;
  EXPECT_THROW((bitplane_index<float, int64_t>(res, l2, 16, wide, 1, levels, rotation_kind::haar)),
               raft::logic_error);
  // rows: at most 2^31 - 1, as the build and the loader check (every dataset index fits the id map)
  EXPECT_THROW((bitplane_index<float, int64_t>(
                 res, l2, int64_t{1} << 31, dim, 1, levels, rotation_kind::haar)),
               raft::logic_error);
  EXPECT_THROW((bitplane_index<float, int64_t>(
                 res, l2, int64_t{1} << 48, dim, 1, levels, rotation_kind::haar)),
               raft::logic_error);
  EXPECT_THROW((bitplane_index<float, int64_t>(res, l2, -1, dim, 1, levels, rotation_kind::haar)),
               raft::logic_error);
}

/** The memory estimate gives the documented example's numbers (10^9 rows, D = 768). */
TEST(IvfRabitqBitplaneParams, MemoryEstimateExample)
{
  bitplane_index_params ip;
  ip.n_lists        = 1 << 16;
  ip.bits_per_dim   = 6;
  ip.level_bits     = {1, 2, 3};
  ip.level0_factors = factor_dtype::float16;
  ip.device_levels  = 1;
  const auto est    = bitplane_memory(1'000'000'000, 768, ip);
  ASSERT_EQ(est.levels.size(), 3u);
  EXPECT_EQ(est.levels[0].code_bytes, 96'000'000'000ULL);
  EXPECT_EQ(est.levels[0].factor_bytes, 8'000'000'000ULL);
  EXPECT_EQ(est.levels[0].placement, level_placement::device);
  EXPECT_EQ(est.levels[1].code_bytes, 192'000'000'000ULL);
  EXPECT_EQ(est.levels[1].factor_bytes, 16'000'000'000ULL);
  EXPECT_EQ(est.levels[1].placement, level_placement::host);
  EXPECT_EQ(est.levels[2].code_bytes, 288'000'000'000ULL);
  EXPECT_EQ(est.levels[2].placement, level_placement::host);
  // records of 224 and 320 bytes, 18 and 12 to a 4 KiB block
  EXPECT_EQ(est.levels[0].padding_bytes, 0u);
  EXPECT_EQ(est.levels[1].padding_bytes, 55'555'556ULL * 4096 - 208'000'000'000ULL);
  EXPECT_EQ(est.levels[2].padding_bytes, 83'333'334ULL * 4096 - 304'000'000'000ULL);
  EXPECT_EQ(est.host_bytes, (55'555'556ULL + 83'333'334ULL) * 4096);
  // packed: records of 208 and 304 bytes, 19 and 13 to a block
  auto ipp           = ip;
  ipp.refine_records = record_layout::packed;
  const auto est_p   = bitplane_memory(1'000'000'000, 768, ipp);
  EXPECT_EQ(est_p.levels[1].record_bytes, 208u);
  EXPECT_EQ(est_p.levels[2].record_bytes, 304u);
  EXPECT_EQ(est_p.host_bytes, (52'631'579ULL + 76'923'077ULL) * 4096);
  EXPECT_EQ(est.row_bytes, 1'536'000'000'000ULL);
  ip.id_map        = memory_placement::host;
  const auto est_h = bitplane_memory(1'000'000'000, 768, ip);
  EXPECT_EQ(est_h.host_bytes, est.host_bytes + 4'000'000'000ULL);
  EXPECT_EQ(est_h.device_bytes, est.device_bytes - 4'000'000'000ULL);
  // level 0 (104 GB), ids (4 GB), centroids (0.4 GB)
  EXPECT_GT(est.device_bytes, 108'000'000'000ULL);
  EXPECT_LT(est.device_bytes, 109'000'000'000ULL);
}

/** The memory estimate checks the shape as the index does (dimensions and rows). */
TEST(IvfRabitqBitplaneParams, MemoryEstimateRejectsInvalidShapes)
{
  bitplane_index_params ip;
  ip.bits_per_dim = 8;
  ip.level_bits   = {4, 4};
  EXPECT_NO_THROW(bitplane_memory(1000, detail::bitplane::kMaxDim, ip));
  EXPECT_THROW(bitplane_memory(1000, detail::bitplane::kMaxDim + 1, ip), raft::logic_error);
  EXPECT_THROW(bitplane_memory(1000, 8192, ip), raft::logic_error);
  EXPECT_THROW(bitplane_memory(-1, 128, ip), raft::logic_error);
  EXPECT_THROW(bitplane_memory(int64_t{1} << 48, 128, ip), raft::logic_error);
  // the build's limit: at most 2^31 - 1 rows
  EXPECT_NO_THROW(bitplane_memory((int64_t{1} << 31) - 1, 128, ip));
  EXPECT_THROW(bitplane_memory(int64_t{1} << 31, 128, ip), raft::logic_error);
  range_search_params sp;
  EXPECT_THROW(bitplane_memory(1000, 8192, ip, sp, 16), raft::logic_error);
}

/**
 * The id map stores a dataset index in 4 bytes (an index holds at most 2^31 - 1 rows): in device
 * memory and in pinned host memory it is a permutation of the rows, as built and as loaded, and a
 * host map takes 4 bytes per row of the index's pinned memory, which the estimate counts.
 */
TEST(IvfRabitqBitplaneIdMap, FourBytesPerRow)
{
  using id_map_type = bitplane_index<float, int64_t>::id_map_type;
  static_assert(sizeof(id_map_type) == 4 && std::is_unsigned_v<id_map_type>);
  raft::resources res;
  const int64_t n    = 5003;
  const uint32_t dim = 64;
  const auto data    = test::clustered_data(n, dim, 16, 5);
  auto d_data        = test::to_device(res, data, n, dim);
  bitplane_index_params ip;
  ip.n_lists       = 32;
  ip.bits_per_dim  = 4;
  ip.device_levels = 1;
  std::vector<id_map_type> iota(n);
  std::iota(iota.begin(), iota.end(), 0);
  auto sorted_ids = [&](const bitplane_index<float, int64_t>& x) {
    auto ids = test::to_host(res, x.indices());
    std::sort(ids.begin(), ids.end());
    return ids;
  };
  std::vector<uint64_t> host_bytes;
  for (auto id_map : {memory_placement::device, memory_placement::host}) {
    SCOPED_TRACE(static_cast<int>(id_map));
    ip.id_map      = id_map;
    auto index     = build(res, ip, raft::make_const_mdspan(d_data.view()));
    const auto est = bitplane_memory(n, dim, ip, sizeof(float));
    EXPECT_EQ(sorted_ids(index), iota);
    // the refine level's records (from a 4 KiB boundary, 4 KiB more allocated) and a host id map
    EXPECT_GE(index.pinned_bytes(), est.host_bytes);
    EXPECT_LE(index.pinned_bytes(), est.host_bytes + 4096);
    host_bytes.push_back(est.host_bytes);
    std::stringstream ss;
    serialize(res, ss, index);
    bitplane_index<float, int64_t> back(res);
    deserialize(res, ss, &back);
    EXPECT_EQ(test::to_host(res, back.indices()), test::to_host(res, index.indices()));
  }
  EXPECT_EQ(host_bytes[1], host_bytes[0] + uint64_t(n) * sizeof(id_map_type));
}

/**
 * The Haar rotation is Q of the QR decomposition of a Gaussian matrix with the signs of diag(R)
 * folded in, which makes the factorization unique: it must equal the Q of Gram-Schmidt (whose R
 * has a positive diagonal) on the same Gaussian matrix, computed independently here.
 */
TEST(IvfRabitqBitplaneHaar, SignCorrectedQrIsGramSchmidt)
{
  raft::resources res;
  for (int64_t n : {64, 128}) {
    for (uint64_t seed : {1ULL, 12345ULL}) {
      auto m = raft::make_device_matrix<float, int64_t>(res, n, n);
      detail::bitplane::make_haar_rotation(res, seed, m.view());
      // the same Gaussian draw as the generator
      auto g = raft::make_device_vector<double, int64_t>(res, n * n);
      raft::random::RngState rng(seed);
      raft::random::normal(res, rng, g.data_handle(), n * n, 0.0, 1.0);
      auto gh = test::to_host(res, g.view());  // column-major n x n: column j at gh[j * n]
      // modified Gram-Schmidt on the columns
      std::vector<double> q(gh);
      for (int64_t j = 0; j < n; j++) {
        for (int64_t k = 0; k < j; k++) {
          double dot = 0;
          for (int64_t i = 0; i < n; i++) {
            dot += q[k * n + i] * q[j * n + i];
          }
          for (int64_t i = 0; i < n; i++) {
            q[j * n + i] -= dot * q[k * n + i];
          }
        }
        double nrm = 0;
        for (int64_t i = 0; i < n; i++) {
          nrm += q[j * n + i] * q[j * n + i];
        }
        nrm = std::sqrt(nrm);
        for (int64_t i = 0; i < n; i++) {
          q[j * n + i] /= nrm;
        }
      }
      // the row-major buffer of the index holds the column-major Q, i.e. m[r][c] = Q(c, r)
      auto mh      = test::to_host(res, m.view());
      double worst = 0;
      for (int64_t e = 0; e < n * n; e++) {
        worst = std::max(worst, std::fabs(mh[e] - q[e]));
      }
      EXPECT_LT(worst, 1e-5) << "n=" << n << " seed=" << seed;
    }
  }
}

// The skinny fixed-order product (small batches of queries) equals the tiled one bit for bit, for
// any number of rows: a query's rotation does not depend on the batch it is in.
TEST(IvfRabitqBitplaneFixedOrderGemm, SkinnyEqualsTiled)
{
  raft::resources res;
  auto stream = raft::resource::get_cuda_stream(res);
  struct shape {
    int64_t m, n, k;
  };
  for (auto sh : {shape{1, 128, 128},
                  shape{2, 64, 64},
                  shape{3, 128, 128},
                  shape{7, 192, 192},
                  shape{16, 768, 768},
                  shape{33, 320, 320},
                  shape{130, 128, 128},
                  shape{5, 100, 36}}) {
    std::vector<float> x(sh.m * sh.k), w(sh.n * sh.k);
    std::mt19937 gen(uint32_t(sh.m * 7919 + sh.k));
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> ex(-20, 20);
    // wide magnitudes, so that the rounding of every step matters
    for (auto& v : x) {
      v = std::ldexp(nd(gen), ex(gen));
    }
    for (auto& v : w) {
      v = nd(gen);
    }
    auto dx = raft::make_device_matrix<float, int64_t>(res, sh.m, sh.k);
    auto dw = raft::make_device_matrix<float, int64_t>(res, sh.n, sh.k);
    auto o1 = raft::make_device_matrix<float, int64_t>(res, sh.m, sh.n);
    auto o2 = raft::make_device_matrix<float, int64_t>(res, sh.m, sh.n);
    raft::copy(dx.data_handle(), x.data(), x.size(), stream);
    raft::copy(dw.data_handle(), w.data(), w.size(), stream);
    for (bool compensated : {true, false}) {
      const float* px = dx.data_handle();
      const float* pw = dw.data_handle();
      if (compensated) {
        detail::bitplane::fixed_order_xwt_tiled<true>(
          res, px, sh.k, pw, sh.k, o1.data_handle(), sh.n, sh.m, sh.n, sh.k);
        detail::bitplane::fixed_order_xwt_skinny<true>(
          res, px, sh.k, pw, sh.k, o2.data_handle(), sh.n, sh.m, sh.n, sh.k);
      } else {
        detail::bitplane::fixed_order_xwt_tiled<false>(
          res, px, sh.k, pw, sh.k, o1.data_handle(), sh.n, sh.m, sh.n, sh.k);
        detail::bitplane::fixed_order_xwt_skinny<false>(
          res, px, sh.k, pw, sh.k, o2.data_handle(), sh.n, sh.m, sh.n, sh.k);
      }
      const auto a = test::to_host(res, o1.view());
      const auto b = test::to_host(res, o2.view());
      ASSERT_EQ(a.size(), b.size());
      EXPECT_EQ(0, std::memcmp(a.data(), b.data(), a.size() * sizeof(float)))
        << "m=" << sh.m << " n=" << sh.n << " k=" << sh.k << " compensated=" << compensated;
    }
  }
}

// A one-row product (a single query, a build chunk or a list of one row) is bit for bit its row of
// the batched product: through the tiled, skinny and one-row kernels and the dispatchers that the
// rotation calls (fixed_order_xwt, fixed_order_xwt_rows), as one row of a strided batch, for k of
// several stages, a partial last stage and beyond the skinny kernel's shared-memory limit, with
// wide magnitudes, exact zeros, subnormals and cancellations.
TEST(IvfRabitqBitplaneFixedOrderGemm, OneRowEqualsSkinnyAndTiled)
{
  raft::resources res;
  auto stream  = raft::resource::get_cuda_stream(res);
  namespace bp = detail::bitplane;
  struct shape {
    int64_t n, k;
  };
  auto bits_equal = [](const std::vector<float>& a, const float* b, size_t count) {
    return std::memcmp(a.data(), b, count * sizeof(float)) == 0;
  };
  for (auto sh : {shape{64, 64},
                  shape{128, 128},
                  shape{192, 192},
                  shape{320, 320},
                  shape{768, 768},
                  shape{1024, 1024},
                  shape{1536, 1536},
                  shape{2048, 2048},
                  shape{100, 36},
                  shape{128, 17},
                  shape{64, 1},
                  shape{33, 129},
                  shape{1, 300},
                  shape{31, 256}}) {
    for (int kind = 0; kind < 3; kind++) {
      constexpr int64_t m = 5;  // rows of the strided batch
      const int64_t ldx = sh.k + 3, ldw = sh.k + 5, ldo = sh.n + 2;
      std::vector<float> x(m * ldx, 0.f), w(sh.n * ldw, 0.f);
      std::mt19937 gen(uint32_t(sh.n * 7919 + sh.k * 31 + kind));
      std::normal_distribution<float> nd(0.f, 1.f);
      std::uniform_int_distribution<int> ex(-20, 20);
      for (int64_t i = 0; i < m; i++) {
        for (int64_t kk = 0; kk < sh.k; kk++) {
          float v = std::ldexp(nd(gen), ex(gen));  // kind 0: wide magnitudes
          if (kind == 1) {                         // exact zeros of both signs and subnormals
            const int c = int(gen() % 4);
            v           = c == 0 ? 0.f : (c == 1 ? -0.f : (c == 2 ? nd(gen) * 1e-40f : nd(gen)));
          } else if (kind == 2) {  // pairs that cancel, then a small remainder
            v = (kk % 2 == 0) ? std::ldexp(nd(gen), 10) : -x[i * ldx + kk - 1];
            if (kk + 1 == sh.k) { v = nd(gen) * 1e-3f; }
          }
          x[i * ldx + kk] = v;
        }
      }
      for (int64_t j = 0; j < sh.n; j++) {
        for (int64_t kk = 0; kk < sh.k; kk++) {
          w[j * ldw + kk] = nd(gen);
        }
      }
      if (kind == 2) {  // the cancelling pairs meet equal weights
        for (int64_t j = 0; j < sh.n; j++) {
          for (int64_t kk = 1; kk < sh.k; kk += 2) {
            w[j * ldw + kk] = w[j * ldw + kk - 1];
          }
        }
      }
      auto dx = raft::make_device_vector<float, int64_t>(res, m * ldx);
      auto dw = raft::make_device_vector<float, int64_t>(res, sh.n * ldw);
      auto ob = raft::make_device_vector<float, int64_t>(res, m * ldo);
      auto o1 = raft::make_device_vector<float, int64_t>(res, sh.n);
      raft::copy(dx.data_handle(), x.data(), x.size(), stream);
      raft::copy(dw.data_handle(), w.data(), w.size(), stream);
      for (bool compensated : {true, false}) {
        SCOPED_TRACE(::testing::Message() << "n=" << sh.n << " k=" << sh.k << " kind=" << kind
                                          << " compensated=" << compensated);
        const float* px = dx.data_handle();
        const float* pw = dw.data_handle();
        const bool skinny_fits =
          sh.k * bp::kSkinnyRows * int64_t{sizeof(float)} <= 48 * 1024;  // its x staging
        auto run = [&](int which, const float* xr, int64_t rows, float* out, int64_t lo) {
          // 0 tiled, 1 skinny, 2 one-row kernel, 3 fixed_order_xwt, 4 fixed_order_xwt_rows
          if (compensated) {
            if (which == 0)
              bp::fixed_order_xwt_tiled<true>(res, xr, ldx, pw, ldw, out, lo, rows, sh.n, sh.k);
            if (which == 1)
              bp::fixed_order_xwt_skinny<true>(res, xr, ldx, pw, ldw, out, lo, rows, sh.n, sh.k);
            if (which == 2) bp::fixed_order_xwt_row<true>(res, xr, pw, ldw, out, sh.n, sh.k);
            if (which == 3)
              bp::fixed_order_xwt<true>(res, xr, ldx, pw, ldw, out, lo, rows, sh.n, sh.k);
            if (which == 4)
              bp::fixed_order_xwt_rows<true>(res, xr, ldx, pw, ldw, out, lo, rows, sh.n, sh.k);
          } else {
            if (which == 0)
              bp::fixed_order_xwt_tiled<false>(res, xr, ldx, pw, ldw, out, lo, rows, sh.n, sh.k);
            if (which == 1)
              bp::fixed_order_xwt_skinny<false>(res, xr, ldx, pw, ldw, out, lo, rows, sh.n, sh.k);
            if (which == 2) bp::fixed_order_xwt_row<false>(res, xr, pw, ldw, out, sh.n, sh.k);
            if (which == 3)
              bp::fixed_order_xwt<false>(res, xr, ldx, pw, ldw, out, lo, rows, sh.n, sh.k);
            if (which == 4)
              bp::fixed_order_xwt_rows<false>(res, xr, ldx, pw, ldw, out, lo, rows, sh.n, sh.k);
          }
        };
        // the reference: the tiled kernel over the whole strided batch (the row padding past n is
        // never written: set, so that the copy to the host reads only initialized memory)
        RAFT_CUDA_TRY(
          cudaMemsetAsync(ob.data_handle(), 0xff, ob.size() * sizeof(float), stream.get()));
        run(0, px, m, ob.data_handle(), ldo);
        const auto ref = test::to_host(res, ob.view());
        if (skinny_fits) {  // the skinny kernel over the batch agrees (as SkinnyEqualsTiled checks)
          RAFT_CUDA_TRY(
            cudaMemsetAsync(ob.data_handle(), 0xff, ob.size() * sizeof(float), stream.get()));
          run(1, px, m, ob.data_handle(), ldo);
          const auto sk = test::to_host(res, ob.view());
          for (int64_t i = 0; i < m; i++) {
            ASSERT_TRUE(
              bits_equal(std::vector<float>(ref.begin() + i * ldo, ref.begin() + i * ldo + sh.n),
                         sk.data() + i * ldo,
                         sh.n))
              << "skinny batch row " << i;
          }
        }
        for (int64_t i = 0; i < m; i++) {
          const std::vector<float> want(ref.begin() + i * ldo, ref.begin() + i * ldo + sh.n);
          for (int which = 0; which <= 4; which++) {
            if (which == 1 && !skinny_fits) { continue; }
            RAFT_CUDA_TRY(
              cudaMemsetAsync(o1.data_handle(), 0xff, o1.size() * sizeof(float), stream.get()));
            run(which, px + i * ldx, 1, o1.data_handle(), sh.n);
            const auto got = test::to_host(res, o1.view());
            EXPECT_TRUE(bits_equal(want, got.data(), sh.n))
              << "row " << i << " alone, path " << which;
          }
        }
      }
    }
  }
}

// rotate_rows at one row (a query searched alone, a build chunk of one row, a list of one row)
// gives the bits of the same row rotated in a batch, with the index's Haar rotation.
TEST(IvfRabitqBitplaneFixedOrderGemm, RotateOneRowEqualsBatch)
{
  raft::resources res;
  auto stream = raft::resource::get_cuda_stream(res);
  for (uint32_t dim : {96u, 100u, 768u}) {
    const int64_t n = 2000, m = 37;
    auto data   = test::clustered_data(n, dim, 8, 11 + dim);
    auto d_data = test::to_device(res, data, n, dim);
    bitplane_index_params ip;
    ip.n_lists       = 8;
    ip.rotation      = rotation_kind::haar;
    ip.level_bits    = {2};
    ip.bits_per_dim  = 2;
    auto index       = build(res, ip, raft::make_const_mdspan(d_data.view()));
    const int64_t pd = index.padded_dim();
    std::vector<float> q(m * pd, 0.f);
    std::mt19937 gen(dim);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int64_t i = 0; i < m; i++) {
      for (uint32_t t = 0; t < dim; t++) {
        q[i * pd + t] = nd(gen);
      }
    }
    auto dq = raft::make_device_vector<float, int64_t>(res, m * pd);
    auto ub = raft::make_device_vector<float, int64_t>(res, m * pd);
    auto u1 = raft::make_device_vector<float, int64_t>(res, pd);
    raft::copy(dq.data_handle(), q.data(), q.size(), stream);
    detail::bitplane::rotate_rows(res, index, dq.data_handle(), ub.data_handle(), m);
    const auto batch = test::to_host(res, ub.view());
    for (int64_t i = 0; i < m; i++) {
      detail::bitplane::rotate_rows(res, index, dq.data_handle() + i * pd, u1.data_handle(), 1);
      const auto one = test::to_host(res, u1.view());
      EXPECT_EQ(0, std::memcmp(one.data(), batch.data() + i * pd, pd * sizeof(float)))
        << "dim " << dim << " row " << i;
    }
  }
}

}  // namespace cuvs::neighbors::ivf_rabitq
