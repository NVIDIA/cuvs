/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <atomic>
#include <cstdint>
#include <string>

namespace wrap {
struct counters {
  std::atomic<uint64_t> open_calls{0}, opens{0}, closes{0}, noatime_opens{0}, direct_opens{0},
    eperm_injected{0}, fail_injected{0}, dups{0}, fadv_random{0}, preads{0}, direct_preads{0},
    buffered_preads{0}, buffered_without_fadv{0}, concurrent_same_fd{0}, pread_after_close{0},
    close_while_reading{0}, double_close{0}, max_open{0}, proc_opens{0}, noproc_injected{0};
  void reset()
  {
    for (auto* a : {&open_calls, &opens, &closes, &noatime_opens, &direct_opens, &eperm_injected,
                    &fail_injected, &dups, &fadv_random, &preads, &direct_preads, &buffered_preads,
                    &buffered_without_fadv, &concurrent_same_fd, &pread_after_close,
                    &close_while_reading, &double_close, &max_open, &proc_opens, &noproc_injected}) {
      a->store(0);
    }
  }
};
extern std::string tracked_path;
extern std::atomic<int> fail_open_at;
extern std::atomic<bool> eperm_noatime;
extern std::atomic<bool> no_proc;
extern std::atomic<bool> proc_eperm;
extern counters c;
void reset();
uint64_t open_now();
}  // namespace wrap
