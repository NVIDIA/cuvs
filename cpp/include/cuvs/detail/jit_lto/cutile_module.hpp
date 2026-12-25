/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <cuda_runtime.h>

#include <cuvs/detail/jit_lto/CutileFragmentEntry.hpp>
#include <cuvs/detail/jit_lto/cutile_compat.hpp>

#include <raft/util/cuda_rt_essentials.hpp>
#include <rtcx/algorithm_launcher.hpp>
#include <rtcx/rtcx.hpp>

namespace cuvs::detail::jit_lto {

struct CutileModuleImage {
  const uint8_t* data;
  size_t size;
  size_t compressed_size{0};
  size_t bundle_offset{0};
  size_t bundle_uncompressed_size{0};
  const char* compression{"none"};
};

/** Selects an exact architecture-specific cubin, with SM86 accepted only for SM89. */
inline const CubinFragmentEntry* find_compatible_cubin_fragment(
  int cc_major,
  int cc_minor,
  const std::vector<std::unique_ptr<CubinFragmentEntry>>& cubin_fragments)
{
  const CubinFragmentEntry* sm86_fallback = nullptr;
  for (const auto& fragment : cubin_fragments) {
    if (fragment->get_cc_major() == cc_major && fragment->get_cc_minor() == cc_minor) {
      return fragment.get();
    }
    if (fragment->get_cc_major() == 8 && fragment->get_cc_minor() == 6) {
      sm86_fallback = fragment.get();
    }
  }
  return can_use_sm86_compat_cubin(cc_major, cc_minor) ? sm86_fallback : nullptr;
}

/** Selects compatible prebuilt SASS for the device. */
inline std::optional<CutileModuleImage> resolve_cutile_module_image(
  const CutileRuntimeCapabilities& capabilities,
  const std::vector<std::unique_ptr<CubinFragmentEntry>>& cubin_fragments)
{
  if (const auto* fragment = find_compatible_cubin_fragment(
        capabilities.cc_major, capabilities.cc_minor, cubin_fragments)) {
    return CutileModuleImage{fragment->get_data(),
                             fragment->get_length(),
                             fragment->get_compressed_length(),
                             fragment->get_bundle_offset(),
                             fragment->get_bundle_uncompressed_size(),
                             fragment->get_compression()};
  }
  return std::nullopt;
}

inline bool is_expected_cutile_unavailable(cudaError_t status)
{
  switch (status) {
    case cudaErrorInvalidDeviceFunction:
    case cudaErrorInvalidPtx:
    case cudaErrorNoKernelImageForDevice:
    case cudaErrorSymbolNotFound:
    case cudaErrorUnsupportedPtxVersion:
    case cudaErrorCallRequiresNewerDriver:
    case cudaErrorSharedObjectSymbolNotFound:
    case cudaErrorSharedObjectInitFailed:
    case cudaErrorJitCompilerNotFound: return true;
    default: return false;
  }
}

/**
 * Loads a cuTile launcher, returning null for an expected module/JIT compatibility rejection.
 * Unexpected CUDA failures retain the normal RAFT exception behavior.
 */
inline std::shared_ptr<rtcx::algorithm_launcher> try_load_cutile_launcher(
  const CutileModuleImage& image, const std::string& kernel_symbol)
{
  std::optional<rtcx::byte_buffer> decompressed_bundle;
  const void* cubin_data = image.data;
  if (image.compression != nullptr && std::string_view{image.compression} != "none") {
    decompressed_bundle =
      rtcx::decompress_blob(std::span<const uint8_t>{image.data, image.compressed_size},
                            image.bundle_uncompressed_size,
                            image.compression);
    cubin_data = decompressed_bundle->data() + image.bundle_offset;
  }

  cudaLibrary_t library{};
  auto load_status =
    cudaLibraryLoadData(&library, cubin_data, nullptr, nullptr, 0, nullptr, nullptr, 0);
  if (load_status != cudaSuccess) {
    if (is_expected_cutile_unavailable(load_status)) { return nullptr; }
    RAFT_CUDA_TRY(load_status);
  }

  cudaKernel_t kernel{};
  load_status = cudaLibraryGetKernel(&kernel, library, kernel_symbol.c_str());
  if (load_status != cudaSuccess) {
    RAFT_CUDA_TRY(cudaLibraryUnload(library));
    if (is_expected_cutile_unavailable(load_status)) { return nullptr; }
    RAFT_CUDA_TRY(load_status);
  }

  return std::make_shared<rtcx::algorithm_launcher>(kernel, library);
}

}  // namespace cuvs::detail::jit_lto
