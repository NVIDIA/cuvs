/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "scan_planner.hpp"
#include "search_kernels.cuh"

#include <raft/core/detail/macros.hpp>

#include <cstdint>

namespace cuvs::neighbors::ivf_rabitq::detail::bitplane {

/**
 * m16n8k32 int8 tensor-core MMA (sm_80 and newer).
 *
 * Raw `mma.sync` instead of WMMA (or the WMMA helper of promoted_i4_warp_mma.cuh): the A fragments
 * are unpacked from the packed level-0 codes straight into the registers the instruction reads,
 * and WMMA fragments have no defined register layout to unpack into. The A fragment of thread
 * (group g = lane / 4, t = lane % 4) holds rows g (a0, a2) and g + 8 (a1, a3) at K positions
 * 4 t .. 4 t + 3 (a0, a1) and 16 + 4 t .. (a2, a3). K position 4 p' + j of a 32-dimension block is
 * the int8 query's position (dim_perm order), i.e. word p' NB / 8 of the block's NB words, field
 * p' mod (8 / NB) of unpack_level0: exactly the 4 dimensions that unpack gives.
 */
__device__ __forceinline__ void mma_s8_16832(
  int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
    "{%0,%1,%2,%3};\n"
    : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  __trap();
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
  uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
#else
  __trap();
#endif
}

/** The A-fragment register of K positions 4 p .. 4 p + 3 of a 32-dimension block of NB words. */
template <int NB>
__device__ __forceinline__ auto a_fragment(const uint32_t* block_words, int p) -> uint32_t
{
  return unpack_level0<NB>(block_words[p * NB / 8], p % (8 / NB));
}

/** Threads per block of the level-0 scans (kScanWarps warps). */
constexpr int kScanThreads = 256;

/**
 * Blocks per SM of the tensor-core scan's launch bounds (they set its register budget): 3 for
 * 16-query groups and for the specialized 32-query instances at D = 128, 2 for the others. At 3
 * blocks per SM (80 registers, sm_120) the specialized 32-query kernels ran 1.10x (`exact`) and
 * 1.11x (`any`) faster at deep-10M r1k (D = 128), and 2-5% slower at wiki_all-10M (D = 768).
 */
constexpr auto mma_scan_min_blocks(int nt, uint32_t pd, scan_epilogue e) -> int
{
  if (nt == 4 && pd == 128 && e != scan_epilogue::general) { return 3; }
  return nt >= 4 ? 2 : 3;
}

/**
 * Level-0 scan for query groups of G = 8 NT (16, 32 or 64) on integer tensor cores: per warp, 16
 * rows of a unit against the group; per 64-dimension chunk, 2 NB words per row, the A fragments
 * unpacked in registers, the query block (staged once per (list, group) with a padded row stride,
 * conflict-free for ldmatrix) loaded as B fragments with ldmatrix. Integer dot products are exact,
 * so the decisions equal the dp4a kernel's (same epilogue). The epilogue flushes one 8-query tile
 * at a time, so its pair arrays stay small (4 per lane). `Refusing`: a.accept.refusing() (see
 * warp_accept).
 *
 * `PD` (0: a.padded_dim at run time) and `E` select an instance of plan_mma_epilogue's dispatch
 * table: PD = a.padded_dim and E = scan_epilogue::any or ::exact for the searches the table gives
 * them (the launcher checks; the kernel does not), with fp32 factors, one chunk of codes in flight
 * instead of two, and two outputs (`exact` writes nothing to the sink).
 */
template <int NT, int NB, bool Refusing, uint32_t PD = 0, scan_epilogue E = scan_epilogue::general>
RAFT_KERNEL __launch_bounds__(kScanThreads, mma_scan_min_blocks(NT, PD, E))
  scan_mma_kernel(scan_args a)
{
  constexpr int G      = 8 * NT;
  constexpr int kWords = 2 * NB;
  // the specialized instances read fp32 factors and keep one chunk of codes in flight: fewer
  // registers (114-115 instead of 124 at D = 768 in 32-query groups, sm_120), within 1.5% at
  // D = 128 and up to 3.5% faster at D = 768 than with two; the general ones keep two
  constexpr bool kSpecialized = E != scan_epilogue::general;
  constexpr int kAhead        = kSpecialized ? 1 : 2;
  extern __shared__ __align__(16) unsigned char qs_smem[];  // [G][padded_dim + 16] int8
  __shared__ int sq[G];
  __shared__ query_params sqp[G];
  __shared__ pair_terms spt[G];
  __shared__ float s_scales[4];
  const int64_t u0 = first_unit(a);
  const int64_t nu = max(int64_t{0}, min(int64_t{a.n_units[a.unit_bucket]}, a.unit_capacity - u0));
  const int warp   = threadIdx.x >> 5;
  const int lane   = threadIdx.x & 31;
  const int gid    = lane >> 2;
  const int tig    = lane & 3;
  // the padded dimension is PD > 0 ? PD : a.padded_dim at each use (a local copy changes the code
  // generated for the general instances)
  const int qstride      = static_cast<int>(PD > 0 ? PD : a.padded_dim) + 16;
  const int n_chunks     = static_cast<int>((PD > 0 ? PD : a.padded_dim) / kChunkDim);
  const int64_t per      = (nu + gridDim.x - 1) / gridDim.x;
  const int64_t ubeg     = u0 + blockIdx.x * per;
  const int64_t uend     = min(u0 + nu, ubeg + per);
  const int64_t rb       = int64_t{PD > 0 ? PD : a.padded_dim} * NB / 8;
  const uint32_t qs_lane = static_cast<uint32_t>(__cvta_generic_to_shared(qs_smem)) +
                           static_cast<uint32_t>((lane & 7) * qstride + (lane >> 3) * 16);
  int prev_l = -1, prev_g0 = -1, lend = 0, gq = 0;
  int64_t lbeg = 0;
  // the next unit's description, loaded one unit ahead
  int next_l = 0, next_g0 = 0, next_r0 = 0;
  if (ubeg < uend) {
    next_l  = a.unit_list[ubeg];
    next_g0 = a.unit_q0[ubeg];
    next_r0 = a.unit_row0[ubeg];
  }
  for (int64_t u = ubeg; u < uend; u++) {
    const int L       = next_l;
    const int g0      = next_g0;
    const int unit_r0 = next_r0;
    if (u + 1 < uend) {
      next_l  = a.unit_list[u + 1];
      next_g0 = a.unit_q0[u + 1];
      next_r0 = a.unit_row0[u + 1];
    }
    if (L != prev_l || g0 != prev_g0) {
      __syncthreads();
      prev_l  = L;
      prev_g0 = g0;
      lbeg    = a.list_offsets[L];
      lend    = static_cast<int>(a.list_sizes[L]);
      gq      = min(G, a.list_query_offsets[L + 1] - g0);
      stage_group<G>(a, L, g0, gq, sq, sqp, spt);
      if (!kSpecialized && threadIdx.x < 4 && a.factor_scales != nullptr) {
        s_scales[threadIdx.x] = a.factor_scales[int64_t{L} * 4 + threadIdx.x];
      }
      __syncthreads();
      for (int i = threadIdx.x; i < G * static_cast<int>((PD > 0 ? PD : a.padded_dim) / 16);
           i += blockDim.x) {
        const int qi = i / static_cast<int>((PD > 0 ? PD : a.padded_dim) / 16);
        const int v  = i % static_cast<int>((PD > 0 ? PD : a.padded_dim) / 16);
        const int q  = sq[qi];
        uint4 val    = make_uint4(0, 0, 0, 0);
        if (q >= 0) {
          val = *reinterpret_cast<const uint4*>(
            a.q8 + static_cast<int64_t>(q) * (PD > 0 ? PD : a.padded_dim) + v * 16);
        }
        *reinterpret_cast<uint4*>(qs_smem + qi * qstride + v * 16) = val;
      }
      __syncthreads();
    }
    const int r0      = unit_r0 + warp * 16;
    const int ra      = r0 + gid;
    const int rbw     = r0 + gid + 8;
    const bool ok_a   = ra < lend;
    const bool ok_b   = rbw < lend;
    const int64_t pa  = lbeg + ra;
    const int64_t pb  = lbeg + rbw;
    const auto* row_a = reinterpret_cast<const uint2*>(a.level0 + (ok_a ? pa : lbeg) * rb);
    const auto* row_b = reinterpret_cast<const uint2*>(a.level0 + (ok_b ? pb : lbeg) * rb);
    int acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) {
#pragma unroll
      for (int e = 0; e < 4; e++) {
        acc[j][e] = 0;
      }
    }
    auto load_chunk = [&](const uint2* row, bool ok, int kc, uint32_t (&w)[kWords]) {
#pragma unroll
      for (int i = 0; i < NB; i++) {
        const uint2 v = ok ? row[kc * NB + i] : make_uint2(0, 0);
        w[2 * i]      = v.x;
        w[2 * i + 1]  = v.y;
      }
    };
    // the codes kAhead chunks ahead: chunk kc in (ca, cb), (two ahead) kc + 1 in (pa1, pb1), and
    // kc + kAhead loading
    uint32_t ca[kWords], cb[kWords];
    [[maybe_unused]] uint32_t pa1[kWords], pb1[kWords];
    load_chunk(row_a, ok_a, 0, ca);
    load_chunk(row_b, ok_b, 0, cb);
    if constexpr (kAhead == 2) {
      load_chunk(row_a, ok_a && n_chunks > 1, 1, pa1);
      load_chunk(row_b, ok_b && n_chunks > 1, 1, pb1);
    }
    // the rows' factors, loaded with the codes (they are needed only after the products); the
    // specialized instances read fp32 factors (e_fr = e_fa = 0)
    float e_fra = 0.f, e_faa = 0.f, e_frb = 0.f, e_fab = 0.f;
    auto row_factors = [&](bool ok,
                           int64_t pos,
                           [[maybe_unused]] float& e_fr,
                           [[maybe_unused]] float& e_fa) -> float4 {
      if constexpr (kSpecialized) {
        return ok ? a.factors[pos] : make_float4(0.f, 0.f, 0.f, 0.f);
      } else {
        return ok ? load_factors0(a, pos, s_scales, e_fr, e_fa) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
    };
    const float4 fa = row_factors(ok_a, pa, e_fra, e_faa);
    const float4 fb = row_factors(ok_b, pb, e_frb, e_fab);
#pragma unroll 1
    for (int kc = 0; kc < n_chunks; kc++) {
      uint32_t na[kWords], nb[kWords];
      load_chunk(row_a, ok_a && kc + kAhead < n_chunks, kc + kAhead, na);
      load_chunk(row_b, ok_b && kc + kAhead < n_chunks, kc + kAhead, nb);
      // n-tiles of 8 queries holding a query of the group (gq is uniform over the block: a list
      // often has fewer than G of the batch's queries)
      uint32_t bq[NT][4];
#pragma unroll
      for (int j = 0; j < NT; j++) {
        if (8 * j < gq) {
          ldmatrix_x4(
            bq[j][0],
            bq[j][1],
            bq[j][2],
            bq[j][3],
            qs_lane + static_cast<uint32_t>(j * 8 * qstride + kc * static_cast<int>(kChunkDim)));
        }
      }
#pragma unroll
      for (int h = 0; h < 2; h++) {
        // the 32-dimension block h of the chunk: NB words per row
        const uint32_t x0 = a_fragment<NB>(ca + h * NB, tig);
        const uint32_t x1 = a_fragment<NB>(cb + h * NB, tig);
        const uint32_t x2 = a_fragment<NB>(ca + h * NB, 4 + tig);
        const uint32_t x3 = a_fragment<NB>(cb + h * NB, 4 + tig);
#pragma unroll
        for (int j = 0; j < NT; j++) {
          if (8 * j < gq) { mma_s8_16832(acc[j], x0, x1, x2, x3, bq[j][2 * h], bq[j][2 * h + 1]); }
        }
      }
#pragma unroll
      for (int i = 0; i < kWords; i++) {
        if constexpr (kAhead == 2) {
          ca[i]  = pa1[i];
          cb[i]  = pb1[i];
          pa1[i] = na[i];
          pb1[i] = nb[i];
        } else {
          ca[i] = na[i];
          cb[i] = nb[i];
        }
      }
    }
#pragma unroll
    for (int j = 0; j < NT; j++) {
      if (8 * j >= gq) { break; }  // uniform over the block
      key_t kin[4], kun[4], kch[4];
      float din[4];
      int nin = 0, nun = 0, nch = 0;
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int qi  = 8 * j + 2 * tig + (e & 1);
        const bool hi = e >= 2;
        const bool ok = hi ? ok_b : ok_a;
        const int q   = (qi < gq) ? sq[qi] : -1;
        if (!ok || q < 0) { continue; }
        scan_epilogue_one<4, E>(a,
                                acc[j][e],
                                hi ? fb : fa,
                                hi ? e_frb : e_fra,
                                hi ? e_fab : e_faa,
                                sqp[qi],
                                spt[qi],
                                q,
                                hi ? pb : pa,
                                kin,
                                din,
                                nin,
                                kun,
                                nun,
                                kch,
                                nch);
      }
      // `exact` leaves kin empty and `any` kch (see scan_epilogue_one)
      if constexpr (E != scan_epilogue::exact) {
        warp_accept<4, Refusing>(kin, din, nin, a.ids, a.accept);
      }
      warp_append<4>(kun, nun, static_cast<uint32_t>(L), a.undecided, a.accept);
      if constexpr (E != scan_epilogue::any) {
        warp_append<4>(kch, nch, static_cast<uint32_t>(L), a.check, a.accept);
      }
    }
  }
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail::bitplane
