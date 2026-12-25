/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <typeinfo>

namespace cuvs::detail::jit_lto {

/** cuTile GEMM-style block geometry embedded in generated static fragment specializations. */
struct CutileTileConfig {
  int tile_m;
  int tile_n;
  int tile_k;
};

/** Embedded CUDA binary module (cubin), loaded directly via cudaLibraryLoadData. */
struct CubinFragmentEntry {
  virtual ~CubinFragmentEntry() = default;

  virtual const uint8_t* get_data() const = 0;

  virtual size_t get_length() const = 0;

  virtual size_t get_compressed_length() const { return get_length(); }

  virtual size_t get_bundle_offset() const { return 0; }

  virtual size_t get_bundle_uncompressed_size() const { return get_length(); }

  virtual const char* get_compression() const { return "none"; }

  virtual const char* get_key() const = 0;

  virtual int get_cc_major() const = 0;

  virtual int get_cc_minor() const = 0;

  virtual int get_tile_m() const { return 0; }

  virtual int get_tile_n() const { return 0; }

  virtual int get_tile_k() const { return 0; }
};

template <typename FragmentTag>
struct StaticCubinFragmentEntry final : CubinFragmentEntry {
  const uint8_t* get_data() const override { return StaticCubinFragmentEntry<FragmentTag>::data; }

  size_t get_length() const override { return StaticCubinFragmentEntry<FragmentTag>::length; }

  size_t get_compressed_length() const override
  {
    return StaticCubinFragmentEntry<FragmentTag>::compressed_length;
  }

  size_t get_bundle_offset() const override
  {
    return StaticCubinFragmentEntry<FragmentTag>::bundle_offset;
  }

  size_t get_bundle_uncompressed_size() const override
  {
    return StaticCubinFragmentEntry<FragmentTag>::bundle_uncompressed_size;
  }

  const char* get_compression() const override
  {
    return StaticCubinFragmentEntry<FragmentTag>::compression;
  }

  const char* get_key() const override
  {
    return typeid(StaticCubinFragmentEntry<FragmentTag>).name();
  }

  int get_cc_major() const override { return FragmentTag::cc_major; }

  int get_cc_minor() const override { return FragmentTag::cc_minor; }

  int get_tile_m() const override { return tile_m; }

  int get_tile_n() const override { return tile_n; }

  int get_tile_k() const override { return tile_k; }

  static const int tile_m;
  static const int tile_n;
  static const int tile_k;

  static const uint8_t* const data;
  static const size_t length;
  static const size_t compressed_length;
  static const size_t bundle_offset;
  static const size_t bundle_uncompressed_size;
  static const char* const compression;
};

}  // namespace cuvs::detail::jit_lto
