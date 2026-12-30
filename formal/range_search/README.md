# Machine-checked proofs and models for range search

These are proofs, model checks and exhaustive checks of the code that range search adds to cuVS:
- the IVF probe planner, pair staging, the CSR finalize and the owning form, in
  `cpp/src/neighbors/detail/range/`;
- the bit-plane IVF-RaBitQ index's range search, in `cpp/src/neighbors/ivf_rabitq/bitplane/`,
  with its refine-level records, row files and level files, and the file reader's descriptors
  (`cpp/src/util/file_io.cpp`).

The claims, their assumptions and each target's status are in [REPORT.md](REPORT.md). The defects
the checks found, and the fix of each, are in [FINDINGS.md](FINDINGS.md).

**Not run by CI.** None of this is part of the cuVS build or tests. Run it with the commands below; it
needs no GPU.

## Layout

| path | content | tool |
|---|---|---|
| `lean/` | Lake project `RangeVerify`: the proofs, 102 theorems in 11 modules | Lean 4 + Mathlib |
| `lean/check_axioms.lean` | `#print axioms` for each of the 102 theorems (and so for every lemma they use) | Lean |
| `tla/` | TLA+ specifications and TLC configurations (`BestRerun`, `BestRerunRetry`, `StatusAny`, `RowLease`, `RowIoMode`, `ReaderFds`) | TLC |
| `esbmc/` | C harnesses of the host arithmetic (ESBMC) and the exhaustive planner and record-layout checks (C) | ESBMC, a C compiler |
| `fp/` | the floating-point margin derivation (`MARGIN.md`) and its exact-arithmetic and replica checks, and those of the decision band `eta`'s thresholds and decision | Python 3 + numpy |
| `sim/` | simulations of host control flow: deferred-window memory, level-file gathers, scan buckets, the owning form's packing, row order, warp appends, the scan epilogue dispatch, the radix finalization, the exact level's regroup, the best-k staging size | Python 3 |
| `sim/reader_harness/` | host tests of the file reader's descriptors: its code extracted from the checkout, under sanitizers, with wrapped system calls, mutations and descriptor-budget probes | clang++, Python 3 |
| `verified-code.txt` | the SHA-256 of the code and bytes of every source file the results were checked against | none |
| `reverify.sh`, `reverify.py` | compares every modeled source file with `verified-code.txt` | Python 3 (and git for a commit) |

Each Lean module, TLA+ specification, C harness and script names, in its header comment, the source
files and functions it models. REPORT.md lists them per target.

## Pinned toolchains

- **Lean.**
  - `lean/lean-toolchain`: `leanprover/lean4:v4.37.1`, installed by elan (v4.5.0 used; the release
    asset `elan-aarch64-unknown-linux-gnu.tar.gz` has sha256
    `bcbd317af7c5b6a14c55cbaa601045f4bd2513ec36ae38cc0764bd894e270695`).
  - `lean/lakefile.toml` requires Mathlib `v4.37.1`, pinned by `lean/lake-manifest.json` to commit
    `58f6e1abecd1dd1ec62c854c5c1d0aa266502bcf`. Use Mathlib's prebuilt cache (`lake exe cache get`);
    there is no need to build Mathlib.
- **TLA+.** TLA+ tools v1.8.0 (`tla2tools.jar` from the tlaplus GitHub release, sha256
  `b6cd3c359d6b9f5ee8af6699fb8e0e87606cbbff644954fbe79fd8f4b68da6f7`), with Java 11 or newer (21 used).
- **ESBMC.**
  - ESBMC 8.9, the official release binary (`esbmc-linux-armv8.zip`, sha256
    `283c1b18052b7771de9361d01cc3855e46a4797681cf1e3e830e85dd6ae20c9f`; `esbmc-linux.zip` for
    x86_64), with its built-in Bitwuzla and Boolector solvers.
  - **CBMC note:** the harnesses target ESBMC because CBMC 6.11's Linux packages need glibc 2.38 or
    newer. They are plain C and should also run under CBMC.
- **clang.** clang 15 (15.0.7 used) with its ThreadSanitizer, AddressSanitizer and UBSan runtimes and
  LLVM's OpenMP runtime, on Linux, for `sim/reader_harness/`.
- **Python.** Python 3.12 with numpy 2.x. The exact arithmetic uses the standard `fractions` module;
  the `sim/` scripts use only the standard library. Run the scripts with `python3 -I`.

## Reproduce

Run from the repository root. Times were measured on a 64-core aarch64 Linux machine with 247 GB of
memory.

| part | command | runtime, memory |
|---|---|---|
| Lean proofs | `cd formal/range_search/lean && lake exe cache get && lake build && lake env lean check_axioms.lean` | about 25 s to build, plus the one-time Mathlib cache download (about 5 GB); a few GB of memory |
| TLC models | `sh formal/range_search/tla/run.sh /path/to/tla2tools.jar` | about 46 minutes with 8 workers (`RUN_SLOW=1` adds the five larger BestRerunRetry configurations, about 1 hour more); up to a 12 GB Java heap |
| fp checks | `sh formal/range_search/fp/run_all.sh python3` | about 25 minutes (the 2^32 exhaustive checks: `float_order_exhaustive.py` 4 to 15 minutes and 2 to 9 GB, depending on numpy; `eta_threshold_check.py` about 3 minutes with 8 processes) |
| host arithmetic | `sh formal/range_search/esbmc/run.sh /path/to/esbmc` | about 3 minutes (`RUN_SLOW=1` adds one harness that did not finish within 30 minutes) |
| simulations | `sh formal/range_search/sim/run_all.sh python3` | about 4 minutes, one core |
| file reader | `sh formal/range_search/sim/reader_harness/run.sh <dir>`, then `mutants.sh <dir>` and `fdbudget.sh <dir>` in the same folder; `<dir>` is a scratch directory, on a file system with `O_DIRECT` for the direct mode | about 3, 4 and 1 minutes (a mutant that hangs is stopped after 5 minutes) |
| carry-over | `sh formal/range_search/reverify.sh [commit]` | seconds |

**Expected results:**
- **Lean:** "Build completed successfully". `check_axioms.lean` lists, for each of the 102 theorems, at most
  `propext`, `Classical.choice` and `Quot.sound` (three theorems need none), plus the
  `..._native.bv_decide.ax_*` axioms of the eight `bv_decide` proofs in `Keys.lean`. No `sorryAx`.
- **TLC:** "No error has been found" for every configuration except these, which demonstrate
  documented conditions, alternative designs or mutations, and report the violation:
  - `StatusAny_totals` (the totals wording without the ST-1 amendment);
  - `RowLease_concurrent` and `RowIoMode_concurrent` (`update_rows` during a search, which the docs
    forbid);
  - `RowLease_before_fix` (pinned arrays taken from the build resources, not the code's design);
  - `RowIoMode_nosync` (a free of pinned rows that does not wait for the kernels in flight);
  - `BestRerunRetry_k1b3_stable_nolearn` and `BestRerunRetry_k2b3_stable_nolearn` (the owning form
    without packing its calls to what a call got: it stalls);
  - `BestRerunRetry_k2b3_mut` (a row written past the output slots);
  - `ReaderFds_naive` (a lazy per-slot open, the design not chosen: a leak), `ReaderFds_cas_noclose`
    and `ReaderFds_once_keep` (a descriptor not closed: a leak), `ReaderFds_cas_nolease` and
    `ReaderFds_once_nolease` (a destructor during a read).
- **fp:** every script reports 0 failures, `margin_check.py` "all code-path conditions hold", and
  `eta_threshold_check.py` and `eta_decide_check.py` "RESULT: PASS".
- **host arithmetic:** the exhaustive planner and record-layout checks report 0 failures, and
  `staging_quick.c` "VERIFICATION SUCCESSFUL".
- **simulations:** every script reports 0 failures for the code: the last line is "RESULT: PASS" (the
  scripts with mutations or alternative forms also require those to fail), or a count of 0 failures.
- **file reader:** `run.sh` prints PASS for all 21 runs with 0 sanitizer reports (`realeperm` prints
  SKIP when run as root); `mutants.sh` "4 of 4 mutants caught"; `fdbudget.sh` PASS on every line. Each
  exits 0.

Outputs go to a temporary directory (the scripts' second argument); nothing is written into this
folder.

## Keeping the folder in step with the code

`reverify.sh` compares every source file the proofs and models transcribe, in the working tree or in
a commit (`reverify.sh <commit>`), with the hashes in `verified-code.txt`. It compares contents, not
commit ids, so it works on any checkout of the code, whatever its history:
- `unchanged` or `comments only` (the code, without comments and blank lines, is the same): the
  results carry over;
- `CODE CHANGED` names a file whose models must be re-checked; after re-checking it,
  `reverify.sh --record` writes the new hashes.
