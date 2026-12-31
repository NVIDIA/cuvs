# Machine-checked proofs and models for range search: results

**Scope.** The code that range search adds:
- the IVF probe planner, pair staging, the CSR finalize and the owning form
  (`cpp/src/neighbors/detail/range/`);
- IVF-Flat range search;
- the bit-plane IVF-RaBitQ index's range search (`cpp/src/neighbors/ivf_rabitq/bitplane/`), including
  its refine-level records, row files, level files and the file-row gathers
  (`cpp/src/util/file_io.cpp`).

Existing cuVS, RAFT, CUB and KvikIO code is trusted.

**Verified code:** the source files listed in `verified-code.txt`, by the SHA-256 of their code.
`reverify.sh` compares a checkout with them, so a later version of the code is re-checked file by
file, whatever its commit ids.

**Code checked by reading.** Each part below of the modeled files was checked against the proofs
and models by reading, and where named with a simulation of its own; none changes a result:
- `pair_sink.cu` / `.cuh`: a search of one query whose sink holds at most 2,048 pairs is finalized by
  one CTA. The per-row rules (statuses, totals, fills, ranking) and the best-row writer are functions
  shared with the general kernels, not copies, and the sorts are the general path's own bucket sorts
  (the keys are a total order on distinct pairs), so the output equals the general path's bit for bit.
  The general kernels return at once on the same read-only predicate, or are not launched when the
  sink cannot hold more pairs (a staging of at most 2,048, or without `best` a cap of at most 2,048:
  every capped push stages at most max_k pairs of a query). Targets 1 (BK-1's writer), 3 and 7.
- `probe_plan.cu` / `.cuh`: the plan of one query is scanned by one CTA per tile of 2,048 lists,
  chained by a decoupled look-back (tiles taken by an atomic ticket, so a tile waits only for tiles
  held by running CTAs; aggregates published, then a fence, then a status word; the status words
  zeroed before every launch). Every output is an integer sum, with the same int32 store and n_units
  clamp, so the plan is identical. Target 6.
- `fixed_order_gemm.cuh`: one row of the rotation (one query) runs in a kernel of its own, each output
  through the same `fixed_order_step` chain in increasing k and the same final rounding, so the rotated
  query, and every input of the decisions, is identical. Targets 1 and 2; assumption 4 below.
- `search.cuh`: a statistics counter of the planned batches capped at one deferred window (the batch
  size it returns is unchanged). Target 10.
- `serialize.cuh`, `build.cuh`, `row_order.cuh`, `bitplane_build.cu`: `reorder_rows` from a serialized
  index reads its shape, fingerprint and id map by the layout `serialize` writes (a test checks the
  layout), and refuses an output over the index file (SZ-3); the build writes `row_file_path` before
  the index's arrays are allocated, from the positions pass 2 gives the rows (the same stable
  positioner); the writers take an id map and check it is a permutation. Target 9.
- `scan_mma.cuh`, `scan_planner.hpp`, `search_kernels.cuh`, `bitplane_scan.cu`: the tensor-core
  level-0 scan has instances specialized by padded dimension (128, 256, 768) and by epilogue
  (`plan_mma_epilogue`: `any` and `exact` for a 2-bit level 0, groups of 16 or 32 queries, fp32
  factors, no filter and no `refine_accepted`; every other shape takes the general epilogue), and the
  32-query instance at D = 128 runs with 3 blocks per SM. The decisions are the same `decide` calls on
  the same inputs. `sim/epilogue_dispatch_check.py` checks exhaustively, for every shape and decision
  outcome, that the specialized epilogue sends each pair to the same output as the general one, and
  that no shape is dispatched to an instance that does not exist. Target 2.
- `pair_sink.cu` / `.cuh` (`finalize_range_output`): without `best`, a call of at least
  `kRadixMinQueries` (64) queries (of more than one when `radix_min_pairs` is 0, as the unit tests
  pass it) whose key, `query << id_bits | index`, fits 32 bits, with a sink of at least
  `kRadixMinPairs` slots, sorts its kept pairs by a stable LSD radix sort instead of the per-row
  buckets; a kept index outside `[0, 2^id_bits)` sends the call back to the buckets on the device. The
  row rules (`row_sizes_of` / `row_rule_of`) are the buckets' functions, not copies.
  `sim/radix_finalize_check.py` transcribes the radix kernels' order logic and checks it against the
  buckets' order on random sinks, that every admitted shape's key fits 32 bits, and the gate's
  64-query boundary; mutations of the tile rank, the skipped passes, the tie-break and the gate's key
  width are caught. Targets 3 and 4.
- `owning.cuh`, `pair_sink.cuh` (`owning_staging_capacity`), `search.cuh` and `ivf_flat_range.cuh`
  (`default_capacity`, a subset's gathered bytes): the owning form keeps its temporaries in the
  workspace. A call is packed to the free workspace as well as to the staging budget (52 bytes per
  pair, 76 with `best`, and per-query and fixed bytes), the queries that lost candidates are searched
  again first, and while one waits the rows already complete are held (the first call's in its slots,
  a later call's compacted when they fill less than half of its slots). A chunk packed to both bounds
  is within the budget `sim/owning_staged_check.py` simulates, so O1 and O2 carry over; the passes of
  `tla/BestRerun.tla` group the pending queries into any calls within the budget, so the order of the
  calls inside a pass is not part of its state. The workspace accounting itself (the estimate's
  `owning_bytes`) is not modeled. Targets 3 and 7.
- `search.cuh`, `search_kernels.cuh`, `scan_planner.hpp`, `bitplane_scan.cu`: with
  `range_search_params::exact_regroup` (off by default: no launch, no workspace, a zero estimate), a
  batch of at least 64 queries with rows in device memory, an uncapped `any` and a stream that is not
  being captured regroups its exact-level pairs by row in one cooperative launch, and the device
  decides whether to use them (`regroup_taken`, from the pairs' row bytes); otherwise the per-query
  exact level reads the same pairs. A pair's decision and distance depend only on its query and row.
  `sim/exact_regroup_check.py` checks that the regroup is a permutation ordered by bucket for every
  grid (the virtual blocks of the cooperative launch included), that the regrouped and per-query
  levels stage the same pairs whenever the staging holds them, that the batch loop's allocations and
  retries are the same with the regroup on, off or failing, that exactly one exact kernel decides, and
  that the estimate equals the allocation; ten mutations are caught. Targets 2 and 10.
- `file_io.cpp` / `file_io.hpp`: the file-record gathers of a call run on a persistent pool of reader
  threads (jobs handed over under a mutex and condition variable, with a generation count). The
  descriptor protocol of target 12 (when a descriptor is opened, leased and closed) is checked by
  reading, and `sim/reader_harness/` runs this code, the pool included: 21 runs with no sanitizer
  report, 4 of 4 mutants caught, and every descriptor-budget probe passes. Target 12.
- `search.cuh` (`best_staging_slots`) and `ivf_flat_range.cuh`, with comments in `pair_sink.cuh` and
  `ivf_rabitq_bitplane.hpp`: with `best`, the bit-plane index sizes a call's staging to the smaller
  of `best_staging_capacity` and n_queries x `band_per_query` at the free workspace before the sink,
  and a call without a query stages none (IVF-Flat's too). With `best` every staged pair comes from
  the exact level, which reads only the check buffers (`append_one` keeps `band_per_query` pairs per
  query and marks the rest incomplete), and the per-query capacity the call's batches get, computed
  after the sink and only halved after a failed allocation, is at most the one the bound used: a
  call never pushes more pairs than its staging. `sim/best_staging_check.py` checks this on every
  shape of a grid of 169,344, and that an empty call stages none; four mutations are caught. A
  smaller staging is within the stagings `tla/BestRerunRetry.tla` already ranges over (a first
  staging below the floor included). The product stays below 2^62 (n_queries < 2^32, a capacity of
  at most 2^30). The unit tests' staging control (`best_staging_test_control`) is not modeled.
  Targets 3 and 6.
- `bitplane_index.cu`, `level_file.cuh`, `serialize.cuh`, `bitplane_build.cu`, `bitplane_scan.cu`
  and `ivf_rabitq_bitplane.hpp`: the refine levels past `device_levels` are placed in level order,
  the next `level_file::host_levels` in pinned host memory and the rest read from the level file
  while searching (`host_levels = n_levels - device_levels` keeps every refine level pinned; a level
  file is read with `io_mode::buffered` or `io_mode::direct` only). Before the index changes,
  `update_levels` checks the header, the sampled records of every level past `device_levels` (the
  levels it pins included, through a reader of its own) and that the pinned levels' bytes equal
  their extent in the file; it then drops the levels it held (an attached file and the pinned
  array), allocates an array of exactly those bytes, reads the pinned levels into it, and opens the
  file's source with `first_level = device_levels + host_levels`. A failed allocation or read leaves
  no level past `device_levels` attached. `set_pointers` gives an array pointer to the pinned levels
  only. The search reads level `l` from the file iff `l >= first_level`, and the refine kernel takes
  each level's pointer, block layout and slots on its own, so pinned and gathered levels mix in one
  launch. `sim/level_gather_check.py` draws `first_level` independently of `device_levels`.
  `serialize` refuses an index with a level on a file or a level past `device_levels` not in
  memory. The pinned array, a prefix of the levels, stays within `HostArith.pinned_alloc_sizes`; the
  estimate places each level on the device, in host memory or on the file, at its per-level bytes
  (target 8). Targets 6 and 9.
- `common.cuh` (`kMaxIndexRows`, `id_map_t`), `bitplane_index.cu`, `ivf_rabitq_bitplane.hpp`,
  `build.cuh`, `bitplane_build.cu`, `serialize.cuh`, `row_order.cuh`, `search.cuh` and
  `search_kernels.cuh`: the id map is stored as uint32 (`bitplane_index::id_map_type`), 4 bytes per
  row, in device or pinned host memory and in the serialized index. A static_assert ties the type
  to `kMaxIndexRows` (2^31 - 1), which the index's constructor (before any allocation), the build,
  the estimate and both loaders check: the host arithmetic's documented bound n_rows < 2^31
  (target 6). The build stores `first + i` < n_rows. Every read widens the entry to int64 before any
  arithmetic or output: the sink's indices, the sample filter, the exact level's dataset row
  (`id * dim`), the gathered pair rows, the order witnesses, `row_positions`, the index-ordered
  writers and `reorder_rows`, whose inverse (8 bytes per row) checks that the map is a permutation.
  The deserializer checks every entry is below n_rows (an unsigned entry cannot be negative). The
  best-first keys hold positions and the sink holds int64 indices, so the keys, the finalization and
  the radix gate do not depend on the map's type; `sim/row_order_check.py` and
  `sim/warp_aggregate_check.py` pass. The estimate counts 4 bytes per row for the id map
  (`HostArith.pinned_alloc_sizes` covers the codes and factors only).
  Targets 6 and 9.
- `prep_kernels.cuh`, `search_kernels.cuh`, `search.cuh` and `ivf_rabitq_bitplane.hpp`: the decision
  band `range_search_params::eta` (target 13).
  - `query_params` holds two more thresholds, `t_strict` and `t_reject`, so it is 32 bytes (8
    floats):
    - the deferred window counts `4 · padded_dim + 32` bytes per query (`sim/deferred_window_check.py`
      updated and re-run);
    - the scan kernels' static shared memory is 4 + 32 + 16 = 52 bytes per query, within
      `kMmaScanStaticSmemPerQuery` (64, `scan_planner.hpp`);
    - the estimate's 64 bytes of per-query constants (`bitplane_scan.cu`) cover the 8 of `qn2` and
      the 32 of `query_params`.
  - `prune_kernel` takes `t_strict`, bit for bit the threshold without eta, so `Prune.lean`'s `tin` is
    `t_strict`. With eta > 0, a pair a level accepted between `t_in` and `t_strict` is not a witness
    there (the witnesses have `tin ≤ lo`), so target 1 carries over.
  - The list probe keeps `t_out = down(t)`; `fp/bitplane_certified_check.py` now transcribes it the
    same way for every metric.
  - `decide` returns the same three outcomes, so `sim/epilogue_dispatch_check.py` and the decided-in
    counts of `tla/StatusAny.tla` carry over; `exact_decide` and the exact stage are unchanged.
  - `check_search_inputs` refuses a negative or non-finite eta (`fp/eta_threshold_check.py`, E5).
  - Targets 1, 2, 10, 11 and 13.

**Findings:** [FINDINGS.md](FINDINGS.md) lists nineteen:
- BK-1 (critical), SZ-1 (major), CA-1 (major) and ET-1 (major, at most 2^-52 (|t| + eta) below
  t − eta), all fixed and re-verified;
- HA-1, theoretical and not a bug;
- ET-2 (minor), open: the cosine radii `-2^-53 <= r < 0`, `r <= -2^53` and `r > 2^53` only, all
  outside the cosine distance's range; the thresholds at `eta = 0` are kept bit for bit;
- the rest minor or documentation, all fixed and re-verified.

**What was used:**
- Lean 4 + Mathlib proofs: 102 theorems in 11 modules, no `sorry`. Their axioms are a subset of propext,
  Classical.choice and Quot.sound, plus the per-theorem `bv_decide` axioms of the eight bit-level proofs
  (see the caveats).
- Exact-rational floating-point certificates.
- TLC model checks.
- Exhaustive enumerations (in C and Python).
- Simulations of host control flow (`sim/`): transcriptions of the code's loops over sizes and orders,
  checked on random and adversarial inputs; most also run mutations or alternative forms of the
  code, which must fail.
- Host tests of the file reader's descriptors (`sim/reader_harness/`): the reader's code, extracted
  unmodified from the checkout, under ThreadSanitizer, AddressSanitizer and UBSan, with its system calls
  wrapped and checked, plus mutations that must fail.
- Bounded model checking (ESBMC). `staging_quick.c` is verified. `staging_harness.c`, with 64-bit
  symbolic division, was stopped unsolved, and the Lean proofs cover the same properties.

## Caveats (they bound what "proved" means here)

- The probabilistic RaBitQ / extended-RaBitQ per-pair bound (one-sided failure probability δ(ε0, D) per
  level under a Haar rotation) is a hypothesis of the proofs, not proved. The decision and pruning
  results hold whenever it holds; its failure rate is what `failure_probability` budgets (measured
  empirically by the range-search tests).
- The eight bit-level proofs in `Keys.lean` use `bv_decide`, so they trust Lean's compiled LRAT
  certificate checker (`..._native.bv_decide.ax_*` axioms); the same properties are also checked
  exhaustively over all 2^32 patterns.
- One ESBMC harness (`staging_harness.c`, 64-bit symbolic division) did not finish; Lean covers its
  properties.
- Kernel races and barriers are tested with compute-sanitizer racecheck and synccheck, not proved.
- The eta band's proofs use the rounding directions of the thresholds and t_dn ≤ t ≤ t_up
  (target 13). The `eta = 0` thresholds, rounded to nearest, are checked for every float radius by
  enumeration, not proved in Lean.
- The `sim/` checks are randomized (some parts exhaustive over small sizes), not proofs. Each states the
  functions it transcribes. They model sizes, orders and control flow, not the bytes the kernels compute.
- `sim/reader_harness/` runs the reader's own code, but it is a test: it checks the interleavings and
  failures its runs reach (with injected open failures), not all of them. `tla/ReaderFds.tla` covers the
  interleavings for small bounds.

## Summary

| target | method | property | assumptions | result |
|---|---|---|---|---|
| best-k pruning | Lean 4 + Mathlib proof; fp error analysis certified in exact rational arithmetic for every dim 1..4096; bit-exact CPU replica | a pruned pair is never among a query's true best `max_k`, so best-k rows equal the unpruned search's; the fp32 margin bounds the exact level's rounding | the per-pair RaBitQ bound holds for the query's candidates; IEEE rounding, nvcc defaults | proved; margin slack ≥ 1.88 (8–60× at D ≥ 64); one critical bug found under bound failure (BK-1), fixed and re-verified |
| decision band `eta` | Lean proof; exhaustive check of the eta = 0 thresholds over all 2^32 float radii, and of the eta check over all 2^32 eta patterns; exact-rational checks of the thresholds and a bit-exact replica of `decide` | a level's in implies s ≥ t − eta and its out s < t + eta, in every branch; the exact stage stays strict at t; a pair with s ≥ t + eta is returned and one with s < t − eta is not, each except with probability ≤ `failure_probability` (union over levels); a bracket with hi − lo ≤ 2 eta − σ always decides (proved), with the rounding slack σ ≤ (2^-22 + 2^-49)(\|t\| + eta) + 2^-148 (derived, and checked in exact arithmetic); at eta = 0 the thresholds are bit-identical to the code before the fix, and every decision is the rule without eta; the probe at t covers the band | the per-level probabilistic bound (H); IEEE rounding of the intrinsics | proved; one contract defect (ET-1) fixed and re-verified; ET-2 (pre-existing; cosine radii −2^-53 ≤ r < 0, r ≤ −2^53, r > 2^53 only) open |
| three-way decisions, levels, failure budget | Lean proof; exact-arithmetic margin check; independent integration of δ | decided pairs are correct; the fp32 exact-level decision equals the fp64 reference; misclassification ≤ `failure_probability` (union over levels) | the per-level probabilistic bound (RaBitQ / extended RaBitQ) is a hypothesis | proved; δ numerics match to 1e-9 |
| best-k staging bound and re-runs | Lean proof; TLC model checks (2 queries, 3 keys, ≤ 2 copies, max_k 1–2, budget 2–4), also with calls that get less staging and fewer output slots | packed-key gate never drops a best pair; re-runs make progress and terminate; residual cases throw; a halved staging or round never duplicates or corrupts a row; packing to what a call got removes the stall | batch invariance | proved and model-checked; one doc gap (RR-1), fixed |
| owning form's packing (any) | simulation of the pending loop with a halving sink, 100,000 random calls | errors only when a row cannot fit the device on its own; no chunk of several queries past the budgets | the sink keeps pairs in any interleaving | one defect found (RR-2), fixed and re-checked |
| best-first key order | Lean `bv_decide` (bit-level); exhaustive over all 2^32 floats | the 96-bit key orders by distance, then index; −0 before +0; dropping buckets is safe; Σ min(count, k) slots suffice | IEEE binary32 encoding | proved |
| split-conformal margin | Lean proof | coverage ≥ k/(n+1) ≥ 1 − α, with the code's index formula | exchangeability of tuning and test queries | proved; no off-by-one (1e-12 / 1e-9 noise tolerances quantified) |
| host arithmetic (planner int32 units, staging, owning sizes) | Lean proof + exhaustive check of the planner's three-bucket choice (17,408 configurations, every batch size) + simulation of the bucketed plan | no int32 / int64 overflow; every batch's probe plan below 2^31; every unit in the capacity, scanned once | documented input bounds (n_rows < 2^31, n_lists ≤ 2^24, n_queries < 2^32) | proved |
| refine-level records | Lean proof + exhaustive check of every layout and refine schedule | records aligned, inside one 4 KiB block, disjoint; the kernels' copies and reads stay in the record; shared memory ≤ 48 KiB | the constructor's domain (dim ≤ 4096, levels ≤ 8 bits) | proved; one estimator defect (HA-2), fixed |
| row files, level files, file gathers | Lean (allocation sizes); TLC (`update_rows` with io_mode, order, failed attaches); simulations (order witnesses, level-file gathers and query ranges, chunked reads) | no use-after-free across attachments; a file in the wrong order is rejected; every gathered pair reads its own record, once per level; ranges within the budget | `update_rows` / `update_levels` not concurrent with a search (documented) | proved / model-checked; doc gaps (HA-3) and serialize defects (SZ-1, SZ-2), fixed |
| deferred exact level's memory | simulation of `deferred_exact` over 50,000 random calls, three versions | window and pending pairs, and the buffers' capacities, within a quarter of the free workspace plus the current batch's own pairs | sizes only | four doc or bound gaps found (DW-1, DW-2, DW-3, DW-4), fixed |
| probe planner's fp details | exact-rounding simulations | the bit-plane certified probe rule is an upper bound; integer indexes' center scaling equals the calibration's bit for bit; the gap's explicit fma | IEEE rounding | checked; one units mismatch (CA-1), fixed |
| statuses, totals, row-file leases, index-owned pinned arrays | TLC model checks | status precedence and `total_neighbors` semantics; no use-after-free with two searches in flight; the index's pinned arrays outlive the resources it was built with | `update_rows` not concurrent with a search (documented) | model-checked; one doc gap (ST-1), fixed |
| file reader's descriptors | TLC (`ReaderFds`: concurrent reads × team threads × the open of every descriptor × the destructor); host tests of the reader's code under sanitizers and wrapped system calls; descriptor-budget probes | no leak, no read through a closed descriptor, every descriptor closed with the reader, at most `io_threads` per reader; a replaced or unlinked path still reads the reader's file; every buffered descriptor advised `POSIX_FADV_RANDOM`; `O_NOATIME` dropped after EPERM; team descriptors within the process budget, also for readers opening at once | Linux `/proc/self/fd`, `O_NOATIME` and `RLIMIT_NOFILE` semantics; a reader not destroyed during a read | model-checked and tested; two budget defects (FD-1, FD-2), fixed |
| level-0 scan epilogue dispatch | exhaustive enumeration of every scan shape and decision outcome | a specialized epilogue sends each pair to the general epilogue's output; no shape is dispatched to a missing instance | the decisions themselves are target 2 | checked |
| radix finalization | simulation of the radix kernels' order logic on 2,000 random sinks, and of the gate on every shape at the powers of two | the same rows as the per-row buckets for every call the gate admits; every admitted key fits 32 bits | the row rules, shared with the buckets, are not transcribed | checked; four mutations caught |
| exact-level regroup | simulation of the regroup kernels (grids, virtual blocks, warp steps), the device gate and the batch loop | a permutation ordered by bucket; the same staged pairs as the per-query level when the staging holds them; the same allocations and retries with the regroup on, off or failing; the estimate equals the allocation | a workspace whose allocations succeed iff the live bytes fit (a growing pool that keeps its chunks can differ, stated) | checked; ten mutations caught |
| bit-plane best-k staging size | exhaustive enumeration of 169,344 shapes (queries, band capacity, batch size, free workspace, sink share, halvings, output slots) | the per-query capacity of a call's batches is at most the one its staging bound used, so the bound never makes the sink smaller than what the call can push; a call without a query stages none | every staged pair comes from the exact level's check buffers (by reading) | checked; four mutations caught |
| kernel races / barriers | compute-sanitizer racecheck and synccheck | no data races or barrier errors in the tested runs | test coverage | tested, not formally verified |

The planner keeps every batch's materialized work units below 2^31 under the documented bounds,
including the last, smaller batch. This is Lean `HostArith.plan_bound`, with the group of the plan's
last bucket, together with the exhaustive planner check of its hypotheses.

## Per target

### 1. Best-k pruning and its fp32 margin

**Models:** `prune_kernel` in `search.cuh`; `decide`, `refine_kernel`, `exact_kernel` and
`exact_decide` in `search_kernels.cuh`; `fp32_gamma` in `common.cuh`.

**Claim.** If the code-level bounds hold for a query's candidates at the exact level, a pair the kernel
drops is never among the true best `max_k` in-range pairs. Best-k rows then equal those of the search
without pruning.

**Lean** (`lean/RangeVerify/Prune.lean`):
- `pruned_has_k_better`, `pruned_not_topk`;
- `topk_preserved`: the equivalence with the unpruned search;
- `pushed_cover`: the finalize's precondition;
- `tau_margin`: the kernel's `tau`;
- `pruning_failure_needs_bound_failure`: what a wrong prune requires.

**Lean** (`lean/RangeVerify/FPSum.lean`):
- `tree_error`: the rounding-tree summation bound;
- `warp_fma_sum_error` and `warp_mul_add_sum_error`: the exact level's lane chains plus a 5-level
  butterfly, with `γ_{K+5}` for FMA and `γ_{K+6}` without it;
- `l2_sum_error`: `γ_{K+7}` for squared L2.

**Margin** (`fp/MARGIN.md`, `fp/margin_check.py`):
- exact rational arithmetic, every dimension 1..4096, both evaluations of the binary64 subtraction;
- worst slack 1.88 (L2), 2.49 (IP), 3.51 (cosine), at D = 1; 8–60× from D = 64.

**Cross-checks:**
- the bit-exact CPU replica (`fp/exact_level_check.py`, 3,400 adversarial vectors × 3 metrics) saw
  errors of at most 0.17 of the code's margin and 0.42 of the proved bound;
- `fp/radix_select_check.py`: the kernel's radix selection matches sorting.

### 2. Three-way decisions, levels and the failure budget

**Models:** `make_pair_terms`, `decide` and `exact_decide` in `search_kernels.cuh`; the thresholds in
`prep_kernels.cuh`; the per-level ε0 in `search.cuh`; `failure_budget.hpp`.

**Lean** (`lean/RangeVerify/Decide.lean`):
- `interval_sound`, `decision_sound`;
- `final_correct` and `exact_mode_only_out_errors`: the level pipeline;
- `misclassified_needs_failure`;
- `failure_budget`: the union bound, in Mathlib measure theory.

**Margins.** The exact level's fp32 decision agrees with the fp64 reference for every dimension (slack
≥ 1.17).

**Numerics.** `fp/failure_prob_check.py`: the code's continued fraction matches an independent
integration to 1e-9, and `error_multiplier` returns the smallest ε0 on its 1e-3 grid.

### 3. The best-k staging bound and re-runs

**Models:** `gate_key`, `bound_key` and `passes` in `pair_sink.cuh`; `finalize_best_rows` in
`pair_sink.cu`; `range_search_owning` in `owning.cuh`.

**Lean** (`lean/RangeVerify/Rerun.lean`):
- `gate_le_bound`, `gate_sound`, `topk_passes`, `topk_of_superset`;
- `rerun_lowers_bound` and `kth_rank_ok`: progress;
- `no_progress_with_ties`: the residual case;
- `passes_bounded`: termination.

**TLC** (`tla/BestRerun.tla`, 8 configurations): the owning form's re-runs, statuses, bounds, bands and
the re-run without pruning.

**TLC** (`tla/BestRerunRetry.tla`): BestRerun with memory retries.
- `make_pair_sink` halves a call's staging, down to max_k + 1, and the owning round halves its output
  slots, down to 1. Rows are written only if they end within the call's slots.
- Every call's sizes are chosen nondeterministically: any staging in a range, any slots.
  - Correct, BoundSound, NoDoubleAppend and Termination hold (`k1b3`, `k2b3`, `k2b4`). They also hold
    with a first staging already below the floor (`k1b3_lo1`) and with the driver packing its next
    calls to what a call got (`k1b3_any_learn`, `k2b3_any_learn`).
- With one device size for every call (`_stable`), the packing (`_learn`) has an error only for what
  the device cannot hold. Without it (`_nolearn`), the driver can stall where every query fits alone.
- Retries off reproduce BestRerun's state graph. A mutation that writes a row past the slots is
  caught.

**Simulation** (`sim/owning_staged_check.py`): the owning form's packing for `range_select::any`, see
RR-2.

**Simulation** (`sim/best_staging_check.py`): the bit-plane index's staging size with `best`
(`best_staging_slots` in `search.cuh`), see the changes re-checked above.

### 4. The best-first key order

**Models:** `float_order`, `float_of_order`, `id_key`, `best_key`, `best_item`, `best_pair`,
`item_less` and the dropped buckets in `pair_sink.cu`; `best_rank` in `pair_sink.cuh`.

**Lean** (`lean/RangeVerify/Keys.lean`, with `bv_decide`): the order maps, the 96-bit item order, the
decode, dropped-bucket safety, the bucket index range and slot sizing.

**Exhaustive.** `fp/float_order_exhaustive.py` checks all 2^32 binary32 patterns.

### 5. The split-conformal margin

**Models:** `margin_rank`, `pick_margins` and the conformal order statistic in `calibration.cu`.

**Lean** (`lean/RangeVerify/Conformal.lean`):
- `count_covered`: in every realization, at least k of the n + 1 points are covered;
- `le_kth_iff`;
- `k_ge` and `k_exact`: the index formula, with its tolerance;
- `k_gt_n_iff`: k > n iff (n + 1) α < 1.

**Assumption (stated).** Exchangeability: the test point is a uniform one of the n + 1. The resulting
averaging step is not formalized.

### 6. Host arithmetic

**Models:**
- `plan_scan_kernel` and `plan_batch` in `scan_planner.hpp`;
- `checked_unit_capacity` in `probe_plan.cuh`;
- `staging_capacity`, `best_staging_capacity` and `stage_count` in `pair_sink.cuh`;
- the owning form's sizes in `owning.cuh`;
- the row ends in `pair_sink.cu`;
- the index-owned pinned allocations in `bitplane_index.cu`.

**Lean** (`lean/RangeVerify/HostArith.lean`):
- `F_ge_63`, `plan_bound` (with `g` the group of the plan's last bucket);
- `units_le_capacity_groups` and `bucket_groups_le`: the bucketed plan's units fit
  `max_list_groups(n) · (ceil(rows / rpu) + n_lists)`; `units_le_capacity`, the looser bucket-0
  sizing;
- `staging_cap`, `stage_count_le`, `first_call_fits`, `rerun_sizes`;
- `row_end_fits` (see HA-1);
- `pinned_alloc_sizes`.

**Exhaustive.** `esbmc/plan_groups_exhaustive.c` checks the planner facts over 17,408 configurations
and every batch size up to plan_batch's cap:
- E1: `max_list_groups(n) = ceil(n / g(n))`;
- F1–F3: facts about the last bucket's group (F1 and F3 are the hypotheses of `plan_bound`);
- D1: the buckets form the chain `checked_unit_capacity` accepts.

**Simulation** (`sim/scan_bucket_check.py`): the bucketed plan (`plan_scan`, the placement after the
earlier buckets, the per-bucket launches, `first_unit`). Every unit is scanned exactly once, every
(list, query, row tile) is covered once, and the units fit the capacity.

**ESBMC.** `esbmc/staging_quick.c` is verified.

### 7. TLA+ models

**Models:** the owning form (`owning.cuh`), the status rule (`pair_sink.cu`), the band stop
(`search.cuh`), the row-file lease (`row_file.hpp`, `bitplane_index.cu`), the index-owned pinned
arrays (`bitplane_index.cu`) and the file reader's descriptors (`file_io.cpp`).

| model | bounds | result |
|---|---|---|
| `tla/BestRerun.tla` | 2 queries, 3 keys, up to 2 copies of a key, max_k 1–2, budget 2–4, first band 2–4 | all 8 configurations pass (correct rows and statuses, sound bounds, errors only in the documented cases, termination) |
| `tla/StatusAny.tla` | max_k 0..3, band 2, up to 4 decided-in and 4 undecided candidates (2160 states) | the status contract holds with the amended totals wording; the wording without the amendment fails (ST-1) |
| `tla/BestRerunRetry.tla` | BestRerun's bounds, with any staging and output slots per call, or one device size for every call | 10 configurations pass (correct rows and statuses, sound bounds, nothing appended twice, termination; errors only for what the device cannot hold with one size); the 2 `_stable_nolearn` configurations (no packing to what a call got) stall where every query fits, which the packing fixes; the mutation `_mut` is caught |
| `tla/RowIoMode.tla` | 2 threads, 3 `update_rows` calls over 2 readers and 2 pinned attachments, failed pinned loads, index destruction with kernels in flight, both row orders | no use-after-free, no free while kernels read; every attachment searched with its own order (a file in the wrong order rejected); the documented misuse and an unsynchronized free fail |
| `tla/ReaderFds.tla` | 2–3 concurrent reads × 2–3 team threads, the open of every descriptor stopping at any thread, the destructor | the code's design (`once`, 5 configurations, up to 565,146 states) passes: no leak, no read through a closed descriptor, all closed after the destructor, at most `io_threads` open, slots written only by the one open; the lazy per-slot open (`naive`) leaks on a collision of two reads, and the mutations (no close of a rejected or losing descriptor, a destructor during a read) are caught |
| `tla/RowLease.tla` | 2 threads, 3 row sources, 2 `update_rows` calls, 1 index move | no use-after-free of row sources or pinned arrays, no free through a destroyed memory resource, no leak, every search ends; `update_rows` during a search (forbidden by the docs) reproduces a use-after-free, and so does a design that takes the pinned arrays from the build resources |

### 8. Refine-level records

**Models:** `record_bytes`, `records_per_block`, `row_offset` and `record_level_bytes` in
`common.cuh`; `bitplane_memory` in `bitplane_build.cu`; the refine kernels' record copy and reads in
`search_kernels.cuh`.

**Lean** (`lean/RangeVerify/Records.lean`):
- `rec_in_block`, `rec_no_straddle`, `rec_fits`, `blk_disjoint`, `rec_disjoint`, `rowOff_plain`:
  records in 4 KiB blocks, none straddling one, disjoint;
- `rec_pad`, `rec_no_spare`, `rec_aligned`, `recBytes_bounds`, `slot_within_record`,
  `levels_total_lt`: padding, alignment and sizes;
- `recBytes2_bounds`, `recBytes2_le_block7`, `recBytes2_max`: the code's record (codes first, factors
  at a 16-byte boundary) fits a block over the constructor's domain;
- `estimator_stride_past_block`, `estimator_first_bad_dim`: HA-2.

**Exhaustive** (`esbmc/record_layout_exhaustive.c`, both layouts):
- every (padded dimension, bits) layout, every schedule and refine level;
- the copy writes every slot vector once, inside the slot, from inside the record;
- the reads are the record's bytes;
- dynamic shared memory ≤ 48 KiB (29,568 bytes at most).

### 9. Row files, level files and the file gathers

**Models:** `update_rows`, `update_levels` and `row_fingerprint` in `bitplane_index.cu` and
`row_order.cuh`; the level file in `level_file.cuh`; the gathers in `search.cuh`;
`file_record_reader` in `file_io.cpp` (its descriptors: target 12).

**Lean** (`lean/RangeVerify/RowFileArith.lean`): `alloc_lt`, `extent_covers` and
`doc_bound_exceeded`, the pinned allocation (HA-3).

**TLC** (`tla/RowIoMode.tla`): see target 7.

**Simulations:**
- `sim/row_order_check.py`: the fingerprint's order witnesses.
  - A file in the wrong order is rejected unless both orders are the same bytes; one in the declared
    order is accepted.
  - Exhaustive over 6 rows, every id map and every 2-letter dataset; random up to 64 rows.
  - The index-ordered scatter for every range and block size.
  - The same samples check caller rows.
- `sim/level_gather_check.py`: the level-file gather of a refine level, 200,000 random batches.
  - Every pair is refined once per level and reads its own record.
  - A later level's reuse of an earlier gather finds every pair.
  - Query ranges stay within a quarter of the free workspace, except a single query, as documented.
  - The chunked page reads land every record in order and fit the compact buffer.
- `sim/warp_aggregate_check.py`: the warp-aggregated appends equal the per-pair ones.

### 10. The deferred exact level's memory

**Models:** `deferred_exact` (`begin_batch`, `reserve`, `append`, `decide`) and range_search's batch
loop in `search.cuh`.

**Simulation** (`sim/deferred_window_check.py`): see DW-1, DW-2, DW-3 and DW-4.

### 11. The probe planner's floating-point details

**Exact-rounding simulations** (`fp/fp32.py`'s exact binary32 operations):
- `fp/bitplane_certified_check.py`: the bit-plane certified probe rule is an upper bound. It uses an
  additive bound, so no division, tested on tight constructions (negative ⟨q, c⟩, nearly antipodal
  centers). No list with an in-range row is skipped in 9,000 trials.
- `fp/center_scale_check.py`: for int8 / uint8 IVF-Flat indexes, the planner's post-scaled scores and
  norms give bit for bit the gaps of the calibration's pre-scaled centers (CA-1).
- `fp/probe_gap_fma_check.py`: the gap's explicit fused multiply-adds are bit-identical to every
  evaluation of the plain expression `qsq + cn * cn - 2 * cs` that contracts `cn * cn`.

### 12. The file reader's descriptors

**Models:** `file_record_reader::impl` in `file_io.cpp`: `read`, `open_thread_fds`, `reopen`,
`thread_fd_budget` and the destructor. With buffered reads every thread of the reader's team reads
through a descriptor of its own (a new open file on the reader's inode, through `/proc/self/fd`, or by
path with an inode check), opened once, on the first buffered read, under `call_once` and one
process-wide mutex, and closed with the reader.

**TLC** (`tla/ReaderFds.tla`): see target 7. The code's design is `once` with `Partial`: the opens may
stop at any team thread (a failed open, a descriptor on another inode, the budget), and the later
threads read through the reader's own descriptor.

**Host tests** (`sim/reader_harness/`; the code is extracted from the checkout by `extract.py`, and
`prelude.hpp` replaces the RAFT macros):
- `run.sh`: 16 ThreadSanitizer runs (the `std::thread` team) and 5 AddressSanitizer + UBSan runs with
  OpenMP (the OpenMP team, and the `std::thread` fallback inside an OpenMP region). Up to 4 host threads
  read 150 random gathers each; every byte is checked. `syscall_wrap.cpp` wraps `open`, `openat`,
  `close`, `pread`, `posix_fadvise` and `dup` at link time and fails a run on a read through a closed
  descriptor, a close during a read, a double close, or a buffered read without `POSIX_FADV_RANDOM`;
  the descriptor count must return to its baseline after the reader is destroyed.
  - Modes: concurrent searches, one host thread (no two reads share a descriptor), a team of one,
    injected and real `O_NOATIME` EPERM, failed opens, `O_DIRECT` (no team descriptors), the path
    replaced or unlinked after the reader opened it (the reads stay on the reader's file), and `/proc`
    missing or refused (the by-path open with its inode check).
- `mutants.sh`: four mutations (no `POSIX_FADV_RANDOM`; a rejected descriptor not closed; the team's
  descriptors closed after each read; no inode check) must each fail.
- `fdbudget.sh`: one reader under soft `RLIMIT_NOFILE` limits 32, 297 and 2000 above the descriptors in
  use, `io_threads` 64, 16 and 1, holds exactly min(`io_threads`, soft − open − max(256, soft / 4)) team
  descriptors (none for one thread), and a new reader and `open("/dev/null")` succeed (FD-1). Readers
  whose first reads start together (16 and 32 readers) together hold exactly that sequential cap, and
  the reserve stays free (FD-2).

### 13. The decision band eta

**Models:** `quantize_queries_kernel`'s thresholds in `prep_kernels.cuh`; `decide` in
`search_kernels.cuh`; `check_search_inputs` and the per-level ε0 in `search.cuh`;
`range_search_params::eta` in `ivf_rabitq_bitplane.hpp`.

**Claim.** Let s be a pair's true score and t the threshold (score form, larger = closer). Then, in
the probed lists:
- every pair a code level decides in has s ≥ t − eta, and every pair it decides out has s < t + eta
  (for eta = 0, except the cosine radii of ET-2). This holds in every branch: a pair in both bands is
  decided by the level's estimate against t;
- so a pair with s ≥ t + eta is never decided out, and one with s < t − eta never in, by any level
  or by the exact stage, which stays strict at t (with `max_k`, the selection then keeps some of
  the pairs decided in: targets 1 and 3). Each guarantee fails only if a level's bound fails
  on that side, so with probability at most `failure_probability` per pair (union over the levels);
- the estimate's errors (an in below t, an out at or above t) are of pairs with t − eta ≤ s < t + eta;
- a bracket narrower than 2 eta is always decided, in exact reals. With the code's rounded
  thresholds, every bracket with hi − lo ≤ 2 eta − σ is decided, with σ ≤ (2^-22 + 2^-49)(|t| + eta)
  + 2^-148 where |t| + eta does not exceed the float range;
- at eta = 0 the four thresholds are bit-identical to those of the code before the fix (equal, as
  values, to those without eta), no pair is in both bands, and every decision is the rule without eta;
- the probe stays at t, so it covers every pair with s ≥ t + eta whenever it covers every pair with
  s ≥ t.

**Lean** (`lean/RangeVerify/Eta.lean`, 19 theorems):
- `thresholds_inward`: for eta > 0, t − eta ≤ t_in and t_reject ≤ t + eta, from the rounding
  directions and t_dn ≤ t ≤ t_up (`1 - r` rounded down and up for cosine, the exact −r or r
  otherwise);
- (a) `level_sound`, and `level_sound_code` for the code's thresholds with eta > 0, with no other
  hypothesis on the thresholds (the eta = 0 thresholds: E3 below);
- (b) `errors_within_band`, `both_band_estimate`;
- (c) `never_out_above`, `never_in_below`, `exact_stage_strict`, `final_returns_above`,
  `final_excludes_below`;
- (d) `decides_when_narrow`, `decides_within_rounded_band`;
- (e) `zero_no_band`, `zero_same_rule`;
- (f) `lower_failure_needs_bound_failure`, `upper_failure_needs_bound_failure`,
  `guarantees_failure_budget` (Mathlib measure theory, with `Decide.failure_budget`),
  `holds_with_prob`;
- (g) `probe_covers_band`.

**Exhaustive** (`fp/eta_threshold_check.py`, part 1, numpy, every comparison with the real
threshold exact):
- over all 2^32 float radii, the three metrics and eta = +0 and −0:
  - E1: the thresholds are bit-identical to the previous code's (at eta = 0 the code keeps the
    previous expressions, so this confirms the replica);
  - E2: they equal those without eta as values (bits differ only in a zero's sign);
  - E3: the rule is sound for every float lo and hi, except exactly the cosine radii
    −2^-53 ≤ r < 0, r ≤ −2^53 and r > 2^53 (ET-2, outside the cosine distance's range [0, 2]);
  - E4: a finite radius gives finite thresholds;
- over all 2^32 eta patterns, E5: the check accepts exactly +0, −0 and the positive finite floats.

**Exact arithmetic** (`fp/eta_threshold_check.py`, part 2, 62,435 adversarial and random (metric,
radius, eta > 0) cases):
- F1: the code's thresholds are inward in every case, and the slack is within the bound, at most
  0.9995 of it;
- F2: the previous code had t_in < t − eta in 8,758 of the cases (ET-1), by at most 2^-52 (|t| + eta),
  reached by a cosine case (2^-53 (|t| + eta), half a binary64 ulp of t − eta, for squared L2 and
  the inner product);
- F3: a threshold is infinite only at the float range's edge, on the sound side.

**Replica** (`fp/eta_decide_check.py`): `decide`'s fp32 operations exactly, with inf, NaN and signed
zeros, on 20,000 inputs (half outside the code's domain):
- at eta = 0 every decision equals the rule without eta;
- for eta > 0, an in has lo ≥ t_in and an out has !(hi ≥ t_reject);
- in the both-band branch, lo, hi and the estimate are never NaN, and the estimate lies in [lo, hi]
  (inputs in the code's domain).

**Assumptions:** the per-level probabilistic bound H (target 2); the exact stage's correctness
(target 2); IEEE rounding of `__dsub_ru`, `__dsub_rd`, `__dadd_rd`, `__double2float_ru` / `_rd` and
the binary64 operations, as in the replicas.

**Not covered:** the pipeline theorems use target 2's `Decide.final` (the first level that decides,
else the exact stage); `refine_accepted` and the capped selections choose among the pairs the levels
decide (targets 1 and 3), so the per-level guarantees above apply to them. The slack bound σ is
derived by hand and checked in exact arithmetic, not proved in Lean.

## Modeling assumptions, in one place

1. The RaBitQ / extended-RaBitQ per-pair bound, with failure probability δ(ε0, D) per level and side
   under a Haar rotation. It is a hypothesis.
2. IEEE binary32 / binary64 rounding to nearest; `fmaf` rounds once; the directed intrinsics are
   directed; no overflow; sums in the normal range; nvcc's default flags (`--fmad=true`, no FTZ).
3. The stored rows are the build data; `qn` and `xmax` bound `|q|` and `|x|` up to tiny binary64
   errors and the fp32 rotation error.
4. Batch invariance of a query's answer, for the re-runs. The code keeps it by construction: a query
   searched alone takes the one-query rotation, plan scan and finalization, which compute the same
   bits as the batched kernels; the range-search tests compare every query alone with its row of
   batches of 2, 16 and 128.
5. Exchangeability of tuning and test queries, for the calibration.
6. The documented input bounds, for the host arithmetic.
7. The finite bounds of the TLC models (above), and the configuration space of the exhaustive planner
   check.
8. For the simulations:
   - the transcribed control flow is the code's (each script names its functions);
   - CUB's sorts and scans are correct;
   - rmm frees are stream-ordered;
   - a sink keeps pairs in any interleaving;
   - memory is counted at the code's per-pair and per-query sizes.
9. For the file reader's descriptors:
   - Linux semantics: an open of `/proc/self/fd/N` is a new open file on the descriptor's inode, also
     after its path is replaced or unlinked; `O_NOATIME` fails with EPERM without the file's owner or
     `CAP_FOWNER`; `RLIMIT_NOFILE`'s soft limit bounds the open descriptors;
   - the reader is not destroyed while one of its reads is in flight (a search holds it);
   - the RAFT macros' stand-ins (errors as exceptions, warnings to stderr) behave as RAFT's.
