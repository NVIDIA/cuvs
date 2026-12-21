/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cerrno>
#include <cstring>

#include <unistd.h>

namespace cuvs::neighbors::hnsw::detail {

// Fallback for filesystems without preallocation. Rewrite the original bytes in place
// to allocate holes, then zero only the growth. Keep the stream offset at zero.
inline int reserve_checkpoint_by_write(int fd, off_t previous_size, off_t size)
{
  char buffer[64 * 1024];
  for (off_t offset = 0; offset < size;) {
    auto length = std::min<off_t>(sizeof(buffer), size - offset);
    if (offset < previous_size) {
      const auto n = ::pread(fd, buffer, std::min(length, previous_size - offset), offset);
      if (n < 0 && errno == EINTR) { continue; }
      if (n <= 0) { return n < 0 ? errno : EIO; }
      length = n;
    } else {
      std::memset(buffer, 0, length);
    }
    const auto written = ::pwrite(fd, buffer, length, offset);
    if (written < 0 && errno == EINTR) { continue; }
    if (written <= 0) { return written < 0 ? errno : EIO; }
    offset += written;
  }
  return 0;
}

}  // namespace cuvs::neighbors::hnsw::detail
