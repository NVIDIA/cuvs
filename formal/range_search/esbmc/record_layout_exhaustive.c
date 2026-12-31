/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Exhaustive check of the refine-level records. A record: the level's codes at offset 0, the
 * float4 factors at round16(codes), zero padding to ALIGN (32: record_layout::aligned, 16: packed).
 *   common.cuh   record_bytes, records_per_block, row_offset, record_level_bytes
 *   bitplane_build.cu  bitplane_memory padding_bytes
 *   search_kernels.cuh set_refine_slots, refine_smem_bytes, refine_lanes, and the
 *                      refine_kernel record copy (step 1) and reads (step 2)
 * ALIGN is record_alignment(layout): build with -DALIGN=32 (aligned) and -DALIGN=16 (packed).
 * Staged (host levels): the record copy into shared memory; unstaged: direct reads.
 *
 * L1-L7: layout of every (padded_dim, bits) of a valid index, for every n up to
 *        3 blocks + 3 and every position: aligned, inside one block, inside the
 *        level array, disjoint and increasing, the plain form equal to the block
 *        form, padding >= 0, the last block needed.
 * R1-R5: for every padded_dim, level schedule, refine level and S in 1..32: the
 *        copy writes every slot vector once, inside the slot, from inside the
 *        record; every code word and the factors step 2 reads hold the bytes of
 *        the record at the same offsets as the layout's definition; level-0 words fit w0s.
 * M1:    dynamic shared memory of a refine launch (256 threads, S = refine_lanes)
 *        is at most 48 KiB.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef ALIGN
#define ALIGN 16
#endif
#define FACTOR 16u
#define BLOCK 4096u
#define MAXLEV 8
#define KROWS 8
#ifndef MAXREFINE
#define MAXREFINE 7 /* the constructor's domain (make_level_layout); build params allow 4 */
#endif

static long fails;
#define CHECK(c, ...)                         \
  do {                                        \
    if (!(c)) {                               \
      if (fails++ < 10) {                     \
        printf("FAIL %s: ", #c);              \
        printf(__VA_ARGS__);                  \
        printf("\n");                         \
      }                                       \
    }                                         \
  } while (0)

static uint32_t factor_offset(uint32_t row_bytes) { return (row_bytes + 15) / 16 * 16; }
static uint32_t record_bytes(uint32_t pd, uint32_t bits)
{
  const uint32_t used = factor_offset(pd * bits / 8) + FACTOR;
  return (used + ALIGN - 1) / ALIGN * ALIGN;
}
static uint32_t records_per_block(uint32_t stride)
{
  return BLOCK % stride == 0 ? 0 : BLOCK / stride;
}
static int64_t row_offset(int64_t pos, uint32_t stride, uint32_t per_block)
{
  if (per_block == 0) { return pos * stride; }
  const uint32_t p   = (uint32_t)pos;
  const uint32_t blk = p / per_block;
  return (int64_t)blk * BLOCK + (int64_t)(p - blk * per_block) * stride;
}
static int64_t record_level_bytes(int64_t n, uint32_t stride)
{
  const int64_t per_block = BLOCK / stride;
  return (n + per_block - 1) / per_block * (int64_t)BLOCK;
}
static int refine_lanes(uint32_t pd)
{
  int s = 1;
  while (s < 32 && (uint32_t)s * 32 < pd) { s *= 2; }
  return s;
}

static void check_layout(uint32_t pd, uint32_t b)
{
  const uint32_t s  = record_bytes(pd, b);
  const uint32_t pb = BLOCK / s;
  CHECK(s >= factor_offset(pd * b / 8) + FACTOR && s % ALIGN == 0 && pb >= 1, "pd %u b %u s %u", pd,
        b, s);
  const uint32_t rpb = records_per_block(s);
  for (int64_t n = 0; n <= 3 * (int64_t)pb + 3; n++) {
    const int64_t bytes = record_level_bytes(n, s);
    CHECK(bytes >= n * (int64_t)s && bytes % BLOCK == 0, "L5 pd %u b %u n %ld", pd, b, (long)n);
    /* bitplane_memory: padding = level bytes - codes - factors */
    const int64_t pad = bytes - n * (int64_t)(pd * b / 8) - n * (int64_t)FACTOR;
    CHECK(pad >= 0, "L6 pd %u b %u n %ld", pd, b, (long)n);
    int64_t prev_end = 0;
    for (int64_t p = 0; p < n; p++) {
      const int64_t off = row_offset(p, s, rpb);
      CHECK(off % 16 == 0, "L1 pd %u b %u p %ld", pd, b, (long)p);
      CHECK(off % BLOCK + s <= BLOCK, "L2 straddle pd %u b %u p %ld", pd, b, (long)p);
      CHECK(off + s <= bytes, "L3 pd %u b %u n %ld p %ld", pd, b, (long)n, (long)p);
      CHECK(off >= prev_end, "L4 overlap pd %u b %u p %ld", pd, b, (long)p);
      CHECK(off == p / pb * BLOCK + p % pb * s, "L4' block form pd %u b %u p %ld", pd, b, (long)p);
      prev_end = off + s;
      if (p == n - 1) {
        CHECK(bytes - prev_end < BLOCK, "L7 spare block pd %u b %u n %ld", pd, b, (long)n);
      }
    }
  }
}

/* slot byte labels: level * 65536 + byte offset in the record; -1 unwritten */
static int32_t slot_lab[1 << 16];

static uint32_t sched_n;
static uint32_t sched[MAXLEV];
static long n_refine_checks, n_sched;
static uint32_t max_smem, max_smem_pd, max_smem_level;
static uint32_t max_smem_bits[MAXLEV], max_smem_nl;

static void check_refine(uint32_t pd, uint32_t level, int S)
{
  uint32_t lv[MAXLEV + 1], so[MAXLEV + 1], slot_bytes = 0;
  /* set_refine_slots */
  for (uint32_t j = 1; j <= level; j++) {
    const uint32_t rb  = pd * sched[j] / 8;
    const uint32_t vec = (factor_offset(rb) + FACTOR) / 16;
    so[j]              = slot_bytes;
    lv[j]              = j < level ? (rb + 15) / 16 : vec;
    slot_bytes += 16 * vec;
  }
  const uint32_t fo = factor_offset(pd * sched[level] / 8);
  CHECK(slot_bytes <= sizeof(slot_lab) / sizeof(slot_lab[0]), "slot size");
  for (uint32_t x = 0; x < slot_bytes; x++) { slot_lab[x] = -1; }
  /* refine_kernel step 1 (Staged), every lane sl of the pair */
  uint32_t n_rows = 0;
  for (uint32_t j = 1; j <= level; j++) { n_rows += (lv[j] + S - 1) / S; }
  CHECK(n_rows >= 1, "R0 the level-0 loads need one row");
  for (int sl = 0; sl < S; sl++) {
    for (uint32_t r0 = 0; r0 < n_rows; r0 += KROWS) {
      for (int u = 0; u < KROWS; u++) {
        const uint32_t r = r0 + u;
        if (r >= n_rows) { continue; }
        uint32_t j = 1, rr = r;
        for (;;) {
          const uint32_t rows_j = (lv[j] + S - 1) / S;
          if (rr < rows_j) { break; }
          rr -= rows_j;
          j++;
          CHECK(j <= level, "R1 row search past the level");
          if (j > level) { return; }
        }
        const uint32_t i = rr * S + sl;
        if (i >= lv[j]) { continue; }
        const uint32_t rec = record_bytes(pd, sched[j]);
        CHECK(16 * i + 16 <= rec, "R2 read past the record pd %u j %u i %u", pd, j, i);
        const uint32_t dst = so[j] + 16 * i;
        CHECK(dst + 16 <= slot_bytes, "R2' write past the slot");
        for (uint32_t t = 0; t < 16; t++) {
          CHECK(slot_lab[dst + t] == -1, "R3 vector written twice pd %u j %u i %u", pd, j, i);
          slot_lab[dst + t] = (int32_t)(j * 65536 + 16 * i + t);
        }
      }
    }
  }
  /* step 2: the code words of levels 1..level (staged: from the slot; unstaged: the record) */
  for (int sl = 0; sl < S; sl++) {
    for (uint32_t d0 = sl * 32; d0 < pd; d0 += S * 32) {
      for (uint32_t j = 1; j <= level; j++) {
        const uint32_t b = sched[j];
        for (uint32_t i = 0; i < b; i++) {
          const uint32_t w   = d0 / 32 * b + i; /* word in the level's code row */
          const uint32_t old = 4 * w;           /* the writer's byte (pack_levels: row + 4 w) */
          const uint32_t x   = so[j] + old;     /* the staged read */
          CHECK(old + 4 <= pd * b / 8, "R4 code word past the codes");
          CHECK(old + 4 <= record_bytes(pd, b), "R4u unstaged read past the record");
          for (uint32_t t = 0; t < 4; t++) {
            CHECK(x + t < slot_bytes && slot_lab[x + t] == (int32_t)(j * 65536 + old + t),
                  "R4 pd %u level %u j %u S %d d0 %u word %u", pd, level, j, S, d0, i);
          }
        }
      }
    }
  }
  /* the factors of this level (lane 0): the writer puts them at record + fo */
  for (uint32_t t = 0; t < 16; t++) {
    CHECK(slot_lab[so[level] + fo + t] == (int32_t)(level * 65536 + fo + t), "R5 factors pd %u level %u",
          pd, level);
  }
  CHECK(fo + 16 <= record_bytes(pd, sched[level]), "R5u factors past the record");
  CHECK(fo % 16 == 0 && fo >= pd * sched[level] / 8, "R5' factors aligned and after the codes");
  CHECK(sched[0] <= 4, "R6 w0s holds 4 level-0 words");
  n_refine_checks++;
  if (S == refine_lanes(pd)) {
    const uint32_t smem = (256 / 32) * (32 / S) * slot_bytes;
    if (smem > max_smem) {
      max_smem       = smem;
      max_smem_pd    = pd;
      max_smem_level = level;
      max_smem_nl    = sched_n;
      memcpy(max_smem_bits, sched, sizeof(sched));
    }
    CHECK(smem <= 48 * 1024, "M1 smem %u pd %u level %u", smem, pd, level);
  }
}

static void each_schedule(uint32_t k, uint32_t sum)
{
  if (k >= 2) {
    sched_n = k;
    n_sched++;
    for (uint32_t pd = 64; pd <= 4096; pd += 64) {
      for (uint32_t level = 1; level < k; level++) {
        for (int S = 1; S <= 32; S *= 2) { check_refine(pd, level, S); }
      }
    }
  }
  if (k == MAXLEV) { return; }
  for (uint32_t b = 1; b <= (k == 0 ? 4u : MAXREFINE); b++) {
    if (k == 0 && b == 3) { continue; }
    if (sum + b > 8) { break; }
    sched[k] = b;
    each_schedule(k + 1, sum + b);
  }
}

int main(void)
{
  long n_layout = 0;
  for (uint32_t pd = 64; pd <= 4096; pd += 64) {
    for (uint32_t b = 1; b <= MAXREFINE; b++) {
      check_layout(pd, b);
      n_layout++;
    }
  }
  each_schedule(0, 0);
  printf("ALIGN %d: layouts %ld, schedules %ld, refine checks %ld\n", ALIGN, n_layout, n_sched,
         n_refine_checks);
  printf("max refine smem %u bytes (pd %u, refine level %u, levels", max_smem, max_smem_pd,
         max_smem_level);
  for (uint32_t k = 0; k < max_smem_nl; k++) { printf(" %u", max_smem_bits[k]); }
  printf(")\n");
  /* HA-2: past the dimension limit (which bitplane_memory checks), a stride past one block */
  const uint32_t pd = 8192, s = record_bytes(pd, 4);
  printf("estimator, dim 8192 (rejected by checked_padded_dim, HA-2): stride %u, BLOCK / stride = %u%s\n", s,
         BLOCK / s, BLOCK / s == 0 ? " (record_level_bytes divides by zero)" : "");
  printf("failures: %ld\n", fails);
  return fails != 0;
}
