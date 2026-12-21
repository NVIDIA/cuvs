\* SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
\* SPDX-License-Identifier: Apache-2.0
---------------------------- MODULE StatusAny ----------------------------
(***************************************************************************)
(* Target 7b: per-query statuses and total_neighbors under the result cap *)
(* with range_select::any (mode 1), for one query of a caller-owned call. *)
(*                                                                         *)
(* Code (see ../verified-code.txt): pair_sink.cu finalize_rows (status   *)
(* rule,                                                                  *)
(* totals), search.cuh stop_full_kernel (a query with >= max_k decided   *)
(* pairs leaves the band when lower_bound_totals), search_kernels.cuh    *)
(* append_one (a full band marks the query incomplete).                  *)
(*                                                                         *)
(* A query has `cert` pairs decided in by the code levels and `und`      *)
(* undecided candidates, `undIn` of them in range. The band holds `Band` *)
(* candidates (more: the query is flagged and loses some). `fits`: the   *)
(* row fits below the call's capacity (false for a count-only call).     *)
(***************************************************************************)
EXTENDS Naturals

CONSTANTS MaxK, Band, MaxCert, MaxUnd

VARIABLES K, exactTotals, cert, und, undIn, keptUnd, fits

vars == <<K, exactTotals, cert, und, undIn, keptUnd, fits>>

Min(a, b) == IF a <= b THEN a ELSE b

Init == /\ K \in 0..MaxK
        /\ exactTotals \in BOOLEAN
        /\ cert \in 0..MaxCert
        /\ und \in 0..MaxUnd
        /\ undIn \in 0..und
        \* of the in-range undecided candidates, those the full band kept (all if it did not overflow)
        /\ keptUnd \in IF und > Band THEN 0..Min(undIn, Band) ELSE {undIn}
        /\ fits \in BOOLEAN

Next == UNCHANGED vars
Spec == Init /\ [][Next]_vars

lbt == K > 0 /\ ~exactTotals                     \* sink.lower_bound_totals
flagged == und > Band                            \* append_one past per_query
stopped == lbt /\ cert >= K /\ und > 0           \* stop_full_kernel before the next level
found == cert + (IF stopped THEN 0 ELSE keptUnd) \* query_counts
full == K > 0 /\ found >= K
cnt == IF K > 0 /\ found > K THEN K ELSE found
lost == flagged /\ ~(lbt /\ full)
write == ~lost /\ (cnt = 0 \/ fits)
trunc == full /\ (found > K \/ (lbt /\ (flagged \/ stopped)))
status == IF lost THEN "incomplete" ELSE IF ~write THEN "overflow"
          ELSE IF trunc THEN "truncated" ELSE "complete"
trueTotal == cert + undIn

(* The contract (range_search.hpp, "Result cap" and range_status) *)
CompleteExact == status = "complete" => found = trueTotal /\ (K = 0 \/ trueTotal <= K)
TruncatedOK == status = "truncated" =>
                 /\ found >= K /\ found <= trueTotal
                 /\ (exactTotals => found = trueTotal /\ trueTotal > K)
TruncatedIffMore == (exactTotals /\ status \in {"complete", "truncated"}) =>
                      (status = "truncated" <=> trueTotal > K /\ K > 0)
IncompleteLowerBound == status = "incomplete" => found <= trueTotal
OverflowRowExact == status = "overflow" => Min(found, IF K > 0 THEN K ELSE found) =
                                           Min(trueTotal, IF K > 0 THEN K ELSE trueTotal)
\* total_neighbors without the ST-1 amendment (FINDINGS.md): exact except incomplete rows and
\* (lower bound) truncated rows
TotalsAsDocumented == found # trueTotal => status \in {"incomplete", "truncated"}
\* total_neighbors as documented, with the ST-1 amendment (FINDINGS.md): a lower bound of at least
\* max_k also for the overflow rows of such queries (lower-bound counts only)
TotalsAsAmended == found # trueTotal =>
                     \/ status = "incomplete"
                     \/ (status \in {"truncated", "overflow"} /\ ~exactTotals /\ K > 0 /\ found >= K
                         /\ found <= trueTotal)
=============================================================================
