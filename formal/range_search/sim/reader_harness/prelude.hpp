/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Host-only stand-ins for the RAFT macros file_io uses (error -> std::runtime_error).
#pragma once
#include <cstdio>
#include <stdexcept>
#include <string>
#define CUVS_EXPORT
#define RAFT_EXPECTS(cond, fmt, ...)                                     \
  do {                                                                   \
    if (!(cond)) {                                                       \
      char raft_msg_[4096];                                              \
      std::snprintf(raft_msg_, sizeof raft_msg_, fmt, ##__VA_ARGS__);    \
      throw std::runtime_error(raft_msg_);                               \
    }                                                                    \
  } while (0)
#define RAFT_FAIL(fmt, ...)                                              \
  do {                                                                   \
    char raft_msg_[4096];                                                \
    std::snprintf(raft_msg_, sizeof raft_msg_, fmt, ##__VA_ARGS__);      \
    throw std::runtime_error(raft_msg_);                                 \
  } while (0)
#define RAFT_LOG_WARN(fmt, ...) std::fprintf(stderr, "[warn] " fmt "\n", ##__VA_ARGS__)
#define RAFT_LOG_INFO(fmt, ...) std::fprintf(stderr, "[info] " fmt "\n", ##__VA_ARGS__)
#define RAFT_LOG_DEBUG(fmt, ...) ((void)0)
#define RAFT_LOG_TRACE(fmt, ...) ((void)0)
