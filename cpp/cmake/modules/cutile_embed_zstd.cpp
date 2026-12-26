/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <zstd.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

std::vector<uint8_t> read_file(const std::filesystem::path& path)
{
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) { throw std::runtime_error("Failed to open input cubin: " + path.string()); }
  const auto sz = in.tellg();
  if (sz < 0) { throw std::runtime_error("Failed to stat input cubin: " + path.string()); }
  in.seekg(0, std::ios::beg);
  std::vector<uint8_t> buf(static_cast<size_t>(sz));
  if (sz > 0 && !in.read(reinterpret_cast<char*>(buf.data()), sz)) {
    throw std::runtime_error("Failed to read input cubin: " + path.string());
  }
  return buf;
}

}  // namespace

int main(int argc, char** argv)
{
  try {
    if (argc < 4) {
      std::cerr << "Usage: " << argv[0] << " <bundle_id> <out_dir> <cubin_0> [cubin_1 ...]\n";
      return 1;
    }
    const std::string bundle_id = argv[1];
    const std::filesystem::path out_dir(argv[2]);
    std::filesystem::create_directories(out_dir);

    std::vector<uint8_t> merged;
    std::vector<std::pair<size_t, size_t>> ranges;
    ranges.reserve(static_cast<size_t>(argc - 3));
    for (int i = 3; i < argc; ++i) {
      auto bytes = read_file(argv[i]);
      ranges.emplace_back(merged.size(), bytes.size());
      merged.insert(merged.end(), bytes.begin(), bytes.end());
    }

    const size_t max_compressed = ZSTD_compressBound(merged.size());
    std::vector<uint8_t> compressed(max_compressed);
    const size_t compressed_size =
      ZSTD_compress(compressed.data(), compressed.size(), merged.data(), merged.size(), 22);
    if (ZSTD_isError(compressed_size)) {
      throw std::runtime_error(std::string("ZSTD_compress failed: ") +
                               ZSTD_getErrorName(compressed_size));
    }
    compressed.resize(compressed_size);

    const auto bin_path = std::filesystem::absolute(out_dir / (bundle_id + ".bin"));
    {
      std::ofstream out(bin_path, std::ios::binary);
      if (!out.write(reinterpret_cast<const char*>(compressed.data()),
                     static_cast<std::streamsize>(compressed.size()))) {
        throw std::runtime_error("Failed to write " + bin_path.string());
      }
    }

    const auto asm_path = out_dir / (bundle_id + ".s");
    {
      std::ofstream out(asm_path);
      out << ".section .rodata\n"
          << ".balign 16\n"
          << ".globl " << bundle_id << "_data\n"
          << ".hidden " << bundle_id << "_data\n"
          << bundle_id << "_data:\n"
          << ".incbin \"" << bin_path.string() << "\"\n"
          << ".section .note.GNU-stack,\"\",@progbits\n";
      if (!out) { throw std::runtime_error("Failed to write " + asm_path.string()); }
    }

    const auto hpp_path = out_dir / (bundle_id + ".hpp");
    {
      std::ofstream out(hpp_path);
      out << "// Auto-generated compressed cuTile cubin bundle\n"
          << "#pragma once\n\n"
          << "#include <cstddef>\n"
          << "#include <cstdint>\n\n"
          << "extern \"C\" const uint8_t " << bundle_id << "_data[];\n\n"
          << "namespace cuvs::detail::jit_lto::cutile_bundle_" << bundle_id << " {\n"
          << "inline constexpr size_t compressed_size   = " << compressed.size() << "ULL;\n"
          << "inline constexpr size_t uncompressed_size = " << merged.size() << "ULL;\n"
          << "inline constexpr size_t file_ranges[" << ranges.size() << "][2] = {\n";
      for (size_t i = 0; i < ranges.size(); ++i) {
        out << "  {" << ranges[i].first << "ULL, " << ranges[i].second << "ULL}"
            << (i + 1 < ranges.size() ? ",\n" : "\n");
      }
      out << "};\n"
          << "}  // namespace cuvs::detail::jit_lto::cutile_bundle_" << bundle_id << "\n";
      if (!out) { throw std::runtime_error("Failed to write " + hpp_path.string()); }
    }

    return 0;
  } catch (const std::exception& e) {
    std::cerr << "cutile_embed_zstd error: " << e.what() << "\n";
    return 1;
  }
}
