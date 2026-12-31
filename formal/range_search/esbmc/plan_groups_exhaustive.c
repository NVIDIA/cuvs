/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exhaustive check of the structural facts behind plan_batch's int32 bound (target 6), for the
 * per-list level-0 choice in three buckets (scan_planner.hpp plan_scan_kernel and plan_params,
 * probe_plan.cuh max_list_groups and checked_unit_capacity): dp4a in the batch's dp4a group for
 * the lists probed by at most 4 queries, 16-query tensor-core groups up to 16, 32-query groups
 * above when the batch has more than 16 queries and the 32-query block fits. Over every planner
 * configuration: padded_dim 64..4096 (step 64), kernel {automatic, dp4a, mma}, scan_group_size
 * {0, 1, 2, 4, 8, 16, 32, 64} (valid combinations), compute capability {75, 80} and shared-memory
 * limits at every fit threshold of the tensor-core groups.
 *
 * With G(n) = max_list_groups(n) the most query groups of one list, and g(n) the last bucket's
 * group (`last_queries_per_unit`, the group plan_batch's loop shrinks with):
 *   E1  G(n) = ceil(n / g(n)) for every n (the lists of an earlier bucket have one group), so
 *       plan_batch's test `max_list_groups(m) <= F` is the test `m <= g(m) F` of Lean
 *       HostArith.loop, and c(n) = ceil(n / g(n)) of HostArith is G(n);
 *   F1  for every m in [1, 524280] (plan_batch's cap 65535 * 8) and b <= m: c(b) <= max(16, c(m));
 *   F2  g(n) is the same for every n >= 129 (G_inf), and G_inf >= g(n) for every n;
 *   F3  for every n0 in [1, 524280]: g(n) >= g(n0) for every n >= 63 g(n0);
 *   F1m c(n) is non-decreasing;
 *   D1  the buckets form a chain checked_unit_capacity accepts: groups that do not decrease and
 *       thresholds that increase.
 * With F = floor(INT32_MAX / per_grp) >= 63, Lean HostArith.plan_bound then gives
 * G(b) * per_grp <= INT32_MAX for every batch b <= m, and Lean HostArith.units_le_capacity_groups
 * gives units <= capacity for every plan.
 *
 * Build and run: cc -O2 -o plan_groups_exhaustive plan_groups_exhaustive.c && ./plan_groups_exhaustive
 */
#include <stdint.h>
#include <stdio.h>

enum { K_AUTO = 0, K_DP4A = 1, K_MMA = 2 };

static uint64_t mma_scan_smem(uint32_t g, uint32_t pd) { return (uint64_t)g * (pd + 16); }
static int fits(uint32_t g, uint32_t pd, uint64_t smem) { return mma_scan_smem(g, pd) + (uint64_t)g * 64u <= smem; }
static uint32_t fitting(uint32_t g, uint32_t pd, uint64_t smem)
{
  while (g > 16 && !fits(g, pd, smem)) { g /= 2; }
  return fits(g, pd, smem) ? g : 0u;
}

typedef struct { uint32_t group, bucket_group[2]; int32_t bucket_above[2]; } choice_t;

/* plan_scan_kernel of the three-bucket choice; group 0 = a rejected combination */
static choice_t choose(int kernel, uint32_t group, int64_t n, uint32_t pd, int cc, uint64_t smem)
{
  choice_t c = {0, {0, 0}, {0, 0}};
  const int mma_ok = cc >= 80;
  const uint32_t dp4a_group = n <= 1 ? 1 : n <= 2 ? 2 : n <= 4 ? 4 : 8;
  if (kernel == K_AUTO && group == 0) {
    c.group = dp4a_group;
    if (mma_ok && n > 4 && fitting(16, pd, smem) == 16) {
      c.bucket_group[0] = 16;
      c.bucket_above[0] = 4;
      if (n > 16 && fitting(32, pd, smem) == 32) {
        c.bucket_group[1] = 32;
        c.bucket_above[1] = 16;
      }
    }
    return c;
  }
  if (kernel == K_AUTO) { kernel = group <= 8 ? K_DP4A : K_MMA; }
  if (kernel == K_MMA && !mma_ok) {
    kernel = K_DP4A;
    if (group > 8) { group = 8; }
  }
  if (kernel == K_DP4A) {
    if (group != 0) {
      if (!(group == 1 || group == 2 || group == 4 || group == 8)) { return c; }
      c.group = group;
    } else {
      c.group = dp4a_group;
    }
    return c;
  }
  if (group != 0) {
    if (!(group == 16 || group == 32 || group == 64)) { return c; }
  } else {
    group = (pd >= 512 && n > 32) ? 32 : 16;
  }
  c.group = fitting(group, pd, smem);
  if (c.group == 0) { c.group = 8; }
  return c;
}
/* probe_plan_params::n_buckets, last_queries_per_unit and max_list_groups of plan_params(c) */
static int n_buckets(choice_t c)
{
  int nb = 1;
  while (nb < 3 && c.bucket_group[nb - 1] > 0) { nb++; }
  return nb;
}
static uint32_t last_group(choice_t c)
{
  const int nb = n_buckets(c);
  return nb == 1 ? c.group : c.bucket_group[nb - 2];
}
static int64_t max_list_groups(choice_t c, int64_t n)
{
  const int nb = n_buckets(c);
  int64_t groups = 0;
  for (int k = 0; k < nb; k++) {
    const uint32_t qpu = k == 0 ? c.group : c.bucket_group[k - 1];
    const int64_t most = k + 1 < nb ? (n < c.bucket_above[k] ? n : c.bucket_above[k]) : n;
    const int64_t gk = (most + qpu - 1) / qpu;
    if (gk > groups) { groups = gk; }
  }
  return groups;
}
static uint32_t group_of(int kernel, uint32_t group, int64_t n, uint32_t pd, int cc, uint64_t smem)
{
  return last_group(choose(kernel, group, n, pd, cc, smem));
}

#define NMAX 524280

int main(void)
{
  static uint32_t g[NMAX + 1];
  long configs = 0, bad = 0, bucket_cfgs = 0;
  const int kernels[3] = {K_AUTO, K_DP4A, K_MMA};
  const uint32_t groups[8] = {0, 1, 2, 4, 8, 16, 32, 64};
  const int ccs[2] = {75, 80};
  for (uint32_t pd = 64; pd <= 4096; pd += 64) {
    /* smem limits: 0, and each fit threshold of groups 16, 32, 64 (and one byte below) */
    uint64_t smems[8];
    int ns = 0;
    smems[ns++] = 0;
    for (uint32_t gg = 16; gg <= 64; gg *= 2) {
      const uint64_t t = mma_scan_smem(gg, pd) + (uint64_t)gg * 64u;
      smems[ns++] = t - 1;
      smems[ns++] = t;
    }
    smems[ns++] = (uint64_t)1 << 20;
    for (int ki = 0; ki < 3; ki++)
      for (int gi = 0; gi < 8; gi++)
        for (int ci = 0; ci < 2; ci++)
          for (int si = 0; si < ns; si++) {
            const int kernel = kernels[ki];
            const uint32_t grp = groups[gi];
            if (kernel == K_DP4A && grp > 8) { continue; }
            if (kernel == K_MMA && grp != 0 && grp < 16) { continue; }
            if (choose(kernel, grp, 1, pd, ccs[ci], smems[si]).group == 0) { continue; }
            configs++;
            uint32_t gmax = 0;
            for (int64_t n = 1; n <= NMAX; n++) {
              g[n] = group_of(kernel, grp, n, pd, ccs[ci], smems[si]);
              if (g[n] > gmax) { gmax = g[n]; }
            }
            /* F2 */
            for (int64_t n = 130; n <= NMAX; n++) {
              if (g[n] != g[129]) { bad++; printf("F2 const fails pd=%u k=%d g=%u cc=%d smem=%llu n=%lld\n", pd, kernel, grp, ccs[ci], (unsigned long long)smems[si], (long long)n); break; }
            }
            if (g[129] < gmax) { bad++; printf("F2 max fails pd=%u k=%d g=%u\n", pd, kernel, grp); }
            /* F3: suffix minima of g (beyond NMAX, g = g[129] by F2) */
            {
              static uint32_t sufmin[NMAX + 2];
              sufmin[NMAX + 1] = g[129];
              for (int64_t n = NMAX; n >= 1; n--) { sufmin[n] = g[n] < sufmin[n + 1] ? g[n] : sufmin[n + 1]; }
              for (int64_t n0 = 1; n0 <= NMAX; n0++) {
                const int64_t from = 63 * (int64_t)g[n0];
                const uint32_t mn = from > NMAX ? g[129] : sufmin[from];
                if (mn < g[n0]) { bad++; printf("F3 fails pd=%u k=%d g=%u n0=%lld\n", pd, kernel, grp, (long long)n0); break; }
              }
            }
            /* F1m and D1 */
            {
              int64_t prevc = 0;
              for (int64_t n = 1; n <= NMAX; n++) {
                const int64_t cn = (n + g[n] - 1) / g[n];
                if (cn < prevc) { bad++; printf("F1m fails pd=%u k=%d g=%u n=%lld\n", pd, kernel, grp, (long long)n); break; }
                prevc = cn;
                const choice_t ch = choose(kernel, grp, n, pd, ccs[ci], smems[si]);
                /* E1 */
                if (max_list_groups(ch, n) != cn) {
                  bad++; printf("E1 fails pd=%u k=%d g=%u n=%lld\n", pd, kernel, grp, (long long)n); break;
                }
                /* D1: the chain checked_unit_capacity requires */
                {
                  uint32_t prev_q = ch.group;
                  int32_t prev_a = -1;
                  int ok = 1;
                  for (int k = 0; k + 1 < n_buckets(ch); k++) {
                    if (ch.bucket_group[k] < prev_q || ch.bucket_above[k] <= prev_a) { ok = 0; }
                    prev_q = ch.bucket_group[k];
                    prev_a = ch.bucket_above[k];
                  }
                  if (!ok) { bad++; printf("D1 fails pd=%u k=%d g=%u n=%lld\n", pd, kernel, grp, (long long)n); break; }
                }
                if (n_buckets(ch) > 1) { bucket_cfgs++; }
              }
            }
            /* F1: running max of c over [1, m] <= max(16, c(m)) */
            int64_t runmax = 0;
            for (int64_t m = 1; m <= NMAX; m++) {
              const int64_t c = (m + g[m] - 1) / g[m];
              if (c > runmax) { runmax = c; }
              const int64_t lim = c > 16 ? c : 16;
              if (runmax > lim) { bad++; printf("F1 fails pd=%u k=%d g=%u cc=%d m=%lld\n", pd, kernel, grp, ccs[ci], (long long)m); break; }
            }
          }
  }
  printf("configurations: %ld, n in [1, %d]; (configuration, n) with buckets: %ld; failures: %ld\n", configs, NMAX, bucket_cfgs, bad);
  return bad != 0;
}
