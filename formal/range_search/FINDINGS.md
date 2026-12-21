# Findings of the formal verification

Every defect the proofs, model checks and cross-checks found in the range-search code, how it was
fixed in this series, and how the fix was re-checked. A finding that turned out not to be a bug is
kept, with the reason.

IDs are local to this file: BK best-k pruning and finalize, RR the owning form's re-runs, ST statuses,
HA host arithmetic, DW the deferred exact level's memory, SZ serialization, CA calibration, PR a probe
rule that is not part of this code, FD the file reader's descriptors.

**Severity:**
- critical: wrong results reported as correct, or a memory-safety problem;
- major: wrong results that are reported, or a contract violation;
- minor: a doc or bound mismatch with no wrong output.

| ID | Method | Target | Finding | Severity | Status |
|---|---|---|---|---|---|
| BK-1 | Lean | best-k pruning | When a code lower bound fails (a probabilistic event), a written `range_select::best` row could hold another query's pairs or uninitialized slots and still be reported complete. | critical | fixed, re-verified |
| RR-1 | TLC | best-k re-runs | An undocumented error case: many copies of one pair key can stall the owning form's best-k re-runs, which then throw. | minor (doc) | fixed, re-verified |
| RR-2 | simulation | owning form | After a halved staging, a query the device could hold alone was refused with "more pairs than one call can stage". | minor | fixed, re-verified |
| ST-1 | TLC | statuses and totals | Doc: an `overflow` row can carry a lower-bound `total_neighbors` under lower-bound counts. | minor (doc) | fixed, re-verified |
| HA-1 | Lean | host arithmetic | The int64 row ends would overflow only if one call decided about 9.2e18 pairs. | minor | not a bug |
| HA-2 | Lean | refine-level records | The memory estimator `bitplane_memory` lacked the constructor's dimension check: past it, a record stride above 4 KiB made `record_level_bytes` divide by zero. | minor | fixed, re-verified |
| HA-3 | Lean | pinned row files | Doc: the pinned row allocation's excess over the rows reaches almost 12 KiB, not "up to 8 KiB". | minor (doc) | fixed, re-verified |
| DW-1 | code reading | deferred exact level | With file rows, the call's prepared queries were allocated up front, outside the batch's out-of-memory retry and outside the documented memory bound. | minor | fixed, re-verified |
| DW-2 | code reading | deferred exact level | Doc: the window and the pending pairs could take about twice the documented quarter of the free workspace. | minor (doc) | fixed, re-verified |
| DW-3 | code reading | deferred exact level | Doc: a window of one batch was not tested against the bound, and could pass it with a small explicit `band_capacity`. | minor (doc) | fixed, re-verified |
| DW-4 | simulation | deferred exact level | Doc: the buffers' capacities, kept for the whole call, reached about twice the documented bound. | minor (doc) | fixed, re-verified |
| SZ-1 | code reading | level files: serialize | Serializing an index whose refine levels are on a level file refused only after truncating the output file. | major | fixed, re-verified |
| SZ-2 | code reading | level files: serialize | SZ-1's truncation through the states with neither host levels nor a level file. | minor | fixed, re-verified |
| SZ-3 | code reading | row files: reorder from a serialized index | `reorder_rows(res, index_path, in, out_path)` did not refuse an `out_path` naming the index file, so the finished row file replaced the serialized index. | minor | fixed, re-verified |
| CA-1 | code reading | calibration identity | The calibration of int8 / uint8 IVF-Flat indexes worked in other units than the planner. | major | fixed, re-verified |
| PR-1 | exact rounding | a per-list radius probe rule | For cosine distance, an upper bound divided by a lower bound whatever the numerator's sign, so a list holding an in-range row could be skipped. | critical | fixed; the rule is not part of this code |
| PR-2 | fp error analysis | a per-list radius probe rule | The fp64 margins of the list radii hold only up to about 1.8e5 dimensions, with no check. | minor | fixed; the rule is not part of this code |
| FD-1 | host test | file reader descriptors | With per-thread descriptors and no cap, a reader opened `io_threads` descriptors until an open failed, so near `RLIMIT_NOFILE` it took every free one, and other opens in the process then failed with EMFILE. | minor | fixed, re-verified |
| FD-2 | host test | file reader descriptors | With FD-1's cap computed by each reader on its own, readers whose first reads start together counted the same free descriptors and together took the reserve, then every descriptor. | minor | fixed, re-verified |

## BK-1: a written best row could read past its ranked pairs

- **Found by:** the Lean model of best-k pruning (`lean/RangeVerify/Prune.lean`).
  - The finalize assumes `passed >= min(found, max_k)`.
  - Pruning counts the accepted pairs it drops in `found`.
  - The lemma `pushed_cover` shows the precondition holds when the code bounds hold, and only then.
  - `finalize_rows` did not check it.
- **Trace** (inner product, radius 0, `select = best`, `max_k = 2`, one query, an index with one refine
  level):
  - the last level's intervals:
    - a1 = [10, 12], true score 11;
    - a2 = [10, 12], true score -1 (its lower bound failed);
    - p = [0.5, 1], true score 0.7.
  - `prune_kernel` (cpp/src/neighbors/ivf_rabitq/bitplane/search.cuh): B = 10 and tau ≈ 10 - 2e. So p
    is dropped and, being accepted, counted.
  - The exact level keeps a1 and rejects a2. So found = 2, passed = 1, cnt = 2, need = 1 and kept = 1,
    and the row was written.
  - `finalize_best_rows` (cpp/src/neighbors/detail/range/pair_sink.cu) then read 2 entries from a
    1-pair region: the next row's first pair, or uninitialized workspace. The status was complete.
  - The unpruned search returns [a1, p].
- **Reachability:** it needs a lower-bound failure of a witness pair. That is rare at the default
  `failure_probability` (1e-5), but frequent at legal settings such as 0.2.
- **Fix** (in this series):
  - `finalize_rows` writes no best row with `passed < min(found, max_k)`, and reports it `incomplete`
    with no candidate need.
  - `finalize_best_rows` never reads past a row's ranked pairs.
  - The owning form searches such a query again without pruning; a second report is an error.
  - The tests (`FinalizeBestUnranked`, `OwningDriverBestUnranked`, `SelectBestUnderBoundFailures`)
    run under compute-sanitizer memcheck and initcheck.
  - The docs state both failure modes.
- **Re-verified:**
  - `lean/RangeVerify/FinalizeFix.lean`: a written row reads exactly its `cnt` entries, all in its own
    ranked region and initialized by the scatter. The rule without the check writes the trace's row,
    and the code's rule rejects it.
  - The model `tla/BestRerun.tla` includes the re-run without pruning.
- **Residual, documented:** best-k misses when a code bound fails are probabilistic, like the decided
  pairs of the uncapped search.
  - With pruning, one pair's lower-bound failure can displace a different pair
    (`Prune.pruning_failure_needs_bound_failure`).
  - So the per-query miss probability scales with the number of candidates at the exact level.

## RR-1: copies of one pair key could stall the best-k re-runs

- **Found by:** TLC on `tla/BestRerun.tla`. The invariant listing only the documented error cases
  failed on BestRerun_k1b2.cfg.
- **Trace:**
  - The answer has keys {2: one copy, 3: two copies}. The first call is incomplete and lowers the bound
    to 3.
  - The re-run overflows (3 passing pairs, budget 2), and the sink keeps the two copies of key 3, so
    the max_k-th kept key is 3, the bound it ran with.
  - Two passes stall, and the owning form throws.
- **Cause:**
  - With distinct keys, every re-run lowers the bound (`Rerun.rerun_lowers_bound`, `kth_rank_ok`).
  - With more than `budget - max_k` copies of the bound key (`Rerun.no_progress_with_ties`), it may
    not. That needs an identical distance and index, which only IVF-Flat `extend` with duplicate
    indices produces.
  - The error is reported; no row is wrong.
- **Fix:** documented next to the other residual error cases in owning.cuh and range_search.hpp.
- **Re-verified:** TLC passes all 8 BestRerun configurations with the documented cases. With distinct
  keys, the only error is `max_k >= budget`.

## ST-1: overflow rows can carry lower-bound totals

- **Found by:** TLC on `tla/StatusAny.tla`. The invariant "a total differs from the true count only for
  `incomplete` or `truncated` rows" fails.
- **Counterexample:**
  - max_k = 1, `exact_totals = false`;
  - 3 undecided candidates in a band of 2, 2 of them in range, 1 kept;
  - the row does not fit the capacity.
  - The status is `overflow` with total 1 (true count 2).
- **Unaffected:**
  - row offsets: min(count, max_k) is exact, so size-then-fill works;
  - the owning form, which never reports `overflow`;
  - IVF-Flat, whose totals are exact.
- **Fix:** the docs of `range_status::overflow`, the result cap's `total_neighbors`, the bit-plane
  `exact_totals`, and their C and Python mirrors.
- **Re-verified:** the amended invariant (`TotalsAsAmended`) passes on all 2160 states, together with
  the rest of the status contract.

## HA-1: theoretical int64 overflow of the row ends (not a bug)

- **Found by:** Lean `HostArith.row_end_fits`.
  - It proves the row ends `n_in + Σ min(count, max_k)` fit int64 when
    `n_in + n_queries · min(n_rows, max_k) < 2^63`.
  - Without that precondition, the documented bounds (n_queries < 2^32, n_rows < 2^31) allow about
    2^63.
- **Why not a bug:**
  - Reaching it needs one call to decide about 9.2e18 pairs: more than 29 years at 1e10 pairs/s, with
    output offsets past any device's memory.
  - The bounds follow the int64 conventions used across cuVS.
  - No change.

## HA-2: the memory estimator divided by zero past the dimension limit

- **Found by:** Lean `Records` (`estimator_stride_past_block`, `estimator_first_bad_dim`).
  - The index constructor limits the dimension to 4096, so a record stride is at most 2064 bytes
    (`recBytes_bounds`) and a 4 KiB block holds at least one record.
  - `bitplane_memory` had no such check. With a refine level of `b` bits and `padded_dim · b` above
    32,640 (e.g. dimension 8192 with a 4-bit level), the stride passes 4096 and `record_level_bytes`
    divides by `4096 / stride = 0`.
- **Fix:** `bitplane_memory` applies the constructor's checks (rows and padded dimension) before any
  record arithmetic.
- **Re-verified:** `esbmc/record_layout_exhaustive.c` reports the rejected case, and the Lean bounds
  cover every accepted one.
- **The Lean witness:** `estimator_stride_past_block` shows the 16-byte record (the code's packed
  layout) and a 64-byte one, which no code layout uses; the aligned layout (32 bytes) has a stride of
  4,128 bytes at the same shape, so it divides by zero too.

## HA-3: the pinned row allocation's documented excess

- **Found by:** Lean `RowFileArith` (`alloc_lt`, `doc_bound_exceeded`).
  - `update_rows` with `io_mode::pinned` allocates the aligned extent of the rows plus 4 KiB.
  - The excess over the rows reaches 3 · 4096 − 2 · sizeof(T) bytes. For example, one 1026-dimension
    float row at offset 4092 gets 16,384 bytes.
- **Fix:** the docs say "plus less than 12 KiB", which is `alloc_lt`.

## PR-1 and PR-2: a per-list radius probe rule (not part of this code)

- A rule that probes IVF-Flat lists by a certified per-list radius was checked; it is not part of
  this code.
- **PR-1, found by** an exact-rounding simulation: for cosine distance the rule divided by the lower
  bound of the denominator whatever the numerator's sign. With a centroid more than 90° from the
  query, the quotient was pushed down, so the rule could skip a list holding an in-range row and still
  report the row complete. Fix: the denominator's bound chosen by the numerator's sign, with a test.
- **PR-2:** the list radii's fp64 margins hold only up to about 1.8e5 dimensions. Fix: a dimension
  cap.
- The bit-plane certified probe rule has no such division (`fp/bitplane_certified_check.py`).

## DW-1, DW-2, DW-3 and DW-4: the deferred exact level's memory

With file rows, the exact level gathers the rows of several batches at once.

- **DW-1 (code reading):**
  - The call's prepared queries were allocated up front, outside the batch's out-of-memory retry. That
    is about 4 · padded_dim + 24 bytes per query: 4.1 GB at 10^6 queries of 1024 dimensions.
  - The documented bound covered only the pending pairs.
  - **Fix:** a window of consecutive batches. It is decided and restarted before it would pass a
    quarter of the free workspace, and it grows inside the batch's retry.
- **DW-2 (code reading):**
  - The pairs' flush test ignored the window's bytes, so window and pairs could reach about twice the
    quarter.
  - **Fix:** the test counts the window, the budget is fixed at the call's start, and the docs say
    that one batch's own pairs come on top.
- **DW-3 (code reading):**
  - A window of one batch was never tested against the bound. Its prepared queries could pass it with
    an explicit `band_capacity` below (4 · padded_dim + 24) / 24 pairs and a large `max_batch`.
  - **Fix:** a deferred call's batches hold at most `budget / query_bytes()` queries.
- **DW-4 (simulation, `sim/deferred_window_check.py`):**
  - The bound counted the buffers' contents, but their capacities were kept for the whole call and
    grew geometrically. Allocated memory reached 2.13 times the quarter.
  - **Fix:** each buffer's growth is capped at what the budget leaves next to the other's capacity;
    the other buffer first shrinks to its contents when needed; a new window releases the old
    window's buffers.
  - The docs name the copy transient and the batch's own pairs.
- **Re-verified** (`sim/deferred_window_check.py`, 50,000 random calls):
  - the logical bound holds;
  - the capacities and the allocated bytes stay within the quarter plus the current batch's own pairs
    after every allocation and at every decide;
  - without those own pairs the peak is exactly the quarter.

## CA-1: calibration units of integer IVF-Flat indexes

- **Found by:** code reading.
  - The planner scales the centroid scores and norms of int8 / uint8 IVF-Flat indexes back to row
    units.
  - The calibration computed its gaps on the stored centers without that scaling, so its margins
    were in other units than the planner applied.
- **Fix:** the calibration scales the centers to row units, with a test that the int8 / uint8
  margins equal the float index's.
- **Re-verified:**
  - the calibration's only gap evaluation scales as the planner does;
  - `fp/center_scale_check.py` checks the scaled and the pre-scaled forms bit for bit.

## SZ-1 and SZ-2: serializing an index whose refine levels are not in memory

- **SZ-1 (code reading):**
  - `serialize(res, filename, index)` opened the output, which truncates it, and wrote 8 bytes before
    refusing an index whose refine levels are read from a level file.
  - Re-saving such an index to the path it was loaded from destroyed the saved index.
  - **Fix:** the check runs before the file is opened and before the stream's first byte, and the docs
    state the refusal. A test checks that an existing file is left byte for byte.
- **SZ-2 (code reading):** the same truncation through two other states with no refine levels in
  memory:
  - an index constructed with `host_levels = false`;
  - an index whose `io_mode::pinned` attach failed and dropped its levels.

  **Fix:** the check also refuses every level past `device_levels` that is not in memory, with tests.

## SZ-3: a reorder could replace the index file it read

- **Found by:** code reading of `reorder_rows(res, index_path, in, out_path)`, which reorders the rows
  for a serialized index from its file (its shape, row fingerprint and id map), without loading it.
  - It refused an `out_path` that would replace the input row file, but not one that would replace the
    index file: the row file, written as `out_path + ".tmp"` and renamed when complete, then took the
    index's place.
- **Fix:**
  - the index file is refused as the output (the file itself, or the file as the output's staging
    name), before anything is written;
  - the writers also check that the id map is a permutation (no dataset id at two positions), since
    this form reads it from a file;
  - tests for both.

## RR-2: a halved staging could refuse a query the device holds

- **Found by:** `sim/owning_staged_check.py`, a transcription of the owning form's packing with a sink
  that halves until it fits.
  - When a call's staging is halved for lack of memory, the owning form packs its next calls to the
    staging it got.
  - A halving can fall up to 2 times below what the device holds. The lowered budget was also the
    per-query limit, so a query between the two was refused, though a call holding it alone would
    complete.
  - Example: queries of 4, 2 and 1 pairs, a workspace staging of 17, a device holding 4. The first call
    halves to 3, and the 4-pair query is then refused.
- **Fix:**
  - the per-query check is against the workspace's staging;
  - a chunk's first query is always admitted, so a query above the lowered budget runs alone;
  - a test reproduces the example.
- **Re-verified** (100,000 random calls):
  - every error is a case where some row cannot fit the device on its own;
  - no chunk of two or more queries passes the latest budget or the slot budget.
- **The same check on other forms of this packing:**
  - without packing to the reported staging, the driver stalls on such devices;
  - `tla/BestRerunRetry.tla` shows that stall for best-k (`_stable_nolearn`), and the packing removes
    it (`_stable_learn`).

## FD-1 and FD-2: the file reader's descriptors near the process limit

- **Context:** with buffered reads, every thread of a `file_record_reader`'s team reads through a
  descriptor of its own, opened on the first buffered read, so that the threads do not contend on one
  open file. Each attached file then holds up to `io_threads + 1` descriptors.
- **FD-1, found by:** `sim/reader_harness/fdbudget.cpp`, one reader under a low soft `RLIMIT_NOFILE`.
  - The reader opened descriptors until an open failed. It then read correctly (the rest of its
    threads share its own descriptor), but no descriptor was left: a second reader's constructor
    and `open("/dev/null")` failed with EMFILE.
  - At the default `io_threads` (64 on hosts with 16 or more hardware threads) and a soft limit of
    1024, about 15 attached files reach the limit.
- **FD-1, fix:** a reader opens at most min(`io_threads`, soft limit − open descriptors − reserve)
  team descriptors, with reserve = max(256, soft limit / 4), and none for a team of one.
- **FD-2, found by:** `sim/reader_harness/fdrace.cpp`, readers whose first reads start together
  (the shards of an index, say).
  - Each reader counted the open descriptors before the others opened theirs, so each took its whole
    budget. Example: 16 readers, 400 descriptors free above the reserve's base, a sequential cap of
    144: they held 400 and none was free, with the same EMFILE failures as FD-1.
- **FD-2, fix:** one process-wide mutex is held while a reader counts and opens (once per reader).
- **Re-verified:**
  - `fdbudget.sh`: under every soft limit tried, a reader holds exactly the capped count, a new
    reader constructs and `open("/dev/null")` succeeds;
  - readers starting together hold exactly the sequential cap, and the reserve stays free;
  - the stress tests and their mutants (`sim/reader_harness/run.sh`, `mutants.sh`) pass, and
    `tla/ReaderFds.tla` models the team's descriptors (REPORT.md, target 12).
