\* SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
\* SPDX-License-Identifier: Apache-2.0
------------------------- MODULE BestRerunRetry -------------------------
(***************************************************************************)
(* Target 7a: the owning form's re-run protocol for range_select::best    *)
(* under a cap (with the BK-1 rule of FINDINGS.md), and the status rule;  *)
(* this copy of BestRerun.tla adds the memory retries: a call            *)
(* may get less memory than the driver plans with. make_pair_sink halves  *)
(* the staging (Budget) down to max_k + 1, below which it rethrows; the   *)
(* owning round halves its output slots down to 1, below which it        *)
(* rethrows (owning.cuh run). The driver still plans with Budget. Rows    *)
(* are placed at the running sum of their row sizes (finalize_rows: end = *)
(* s_start + inclusive scan of cnt), and a row is written only if it ends *)
(* within the call's output slots. Each call's two sizes are chosen      *)
(* nondeterministically: staging in StageLo..Budget, output slots in      *)
(* 1..planned (supersets of the halvings; StageLo = max_k + 1 is the      *)
(* floor, StageLo = 1 also covers a first size already below it). Retry  *)
(* = FALSE: always the full sizes. Mut = "no_out_check" (a mutation): a   *)
(* row past the call's output slots is written anyway, and is garbage.    *)
(* Stable = TRUE: the device gives every call the same staging and the    *)
(* same most output slots (chosen once).                                 *)
(* Learn = TRUE: the driver lowers its                                    *)
(* budget to the staging a call reports and its slot budget to the slots  *)
(* a call got, counts either as progress, clamps a bounded query's pairs  *)
(* to the budget and packs chunks to both (a chunk of one query may pass  *)
(* the slot budget).                                                      *)
(*                                                                         *)
(* Code (see ../verified-code.txt):                                        *)
(*   owning.cuh range_search_owning: budget; RAFT_EXPECTS(max_k < budget);*)
(*     overflow re-runs (planned at min(found, budget) pairs) with the    *)
(*     lowered bound; incomplete re-runs with the reported need; a need-0 *)
(*     incomplete (BK-1) re-runs with exact_rank, a second one throws;     *)
(*     calls grouped by (band class, exact_rank), chunks of <= budget     *)
(*     planned pairs; `grew`; `stalled` reaching 2 throws.                *)
(*   pair_sink.cu finalize_rows: cnt = min(found, K), need = passed,      *)
(*     unranked = need < cnt (lost); write = !lost && kept >= need;       *)
(*     status incomplete > overflow > truncated > complete; rows with     *)
(*     >= K kept pairs lower the bound to their K-th kept key.            *)
(*   pair_sink.cuh: a pair is staged only if its key <= the bound.        *)
(*                                                                         *)
(* Abstraction: a pair is its best-first key 1..NK (equal keys: copies of *)
(* one pair, or indices outside [0, 2^32) sharing a packed key). A        *)
(* query's answer is a bag of keys. A call stages, over its queries, the  *)
(* pairs that pass their bounds, Budget pairs at most, in any order. A    *)
(* query whose candidates exceed the call's band capacity is incomplete   *)
(* with need = its candidate count. A pruned call (not exact_rank) may    *)
(* drop counted pairs of a query (a code-bound failure of pruning); the model *)
(* includes the failures the finalize detects (passed < cnt). Failures    *)
(* that leave a written row of wrong pairs are the documented             *)
(* probabilistic misses and are not modeled.                              *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets, TLC

CONSTANTS NQ,       \* queries 1..NQ
          NK,       \* keys 1..NK (smaller = better)
          MaxMult,  \* most copies of one key in an answer
          K,        \* max_k (> 0)
          Budget,   \* pairs one call can stage (the same workspace for every call)
          Band0,    \* the first calls' band capacity (the index default)
          Retry,    \* whether a call may get less staging and fewer output slots (the retries)
          StageLo,  \* the least staging a call gets (make_pair_sink's floor: K + 1)
          Mut,      \* "none", or the mutation "no_out_check"
          Stable,   \* every call gets the same staging and output-slot limit
          Learn     \* the driver packs its next calls to what a call got

ASSUME K > 0 /\ Budget > 0 /\ NK > 0 /\ NQ > 0

Qs == 1..NQ
Keys == 1..NK
NoBound == NK + 1
Bags == [Keys -> 0..MaxMult]
Size(b) == LET F[i \in 0..NK] == IF i = 0 THEN 0 ELSE b[i] + F[i - 1] IN F[NK]
SumOver(S, f(_)) == LET F[i \in 0..NQ] == IF i = 0 THEN 0
                                         ELSE (IF i \in S THEN f(i) ELSE 0) + F[i - 1]
                    IN F[NQ]
SubBag(b, c) == \A x \in Keys : c[x] <= b[x]
Below(b, t) == [x \in Keys |-> IF x <= t THEN b[x] ELSE 0]
Kth(b, n) == IF Size(b) < n THEN NoBound
             ELSE CHOOSE x \in Keys : Size(Below(b, x)) >= n /\ (x = 1 \/ Size(Below(b, x - 1)) < n)
TopK(b) == [x \in Keys |-> LET before == Size(Below(b, x)) - b[x]
                           IN IF before >= K THEN 0
                              ELSE IF before + b[x] <= K THEN b[x] ELSE K - before]
Min(a, b) == IF a <= b THEN a ELSE b
Max(a, b) == IF a >= b THEN a ELSE b
BandClass(b) == CHOOSE c \in 0..8 : 2^c >= b /\ (c = 0 \/ 2^(c - 1) < b)

\* the sizes a call may get (the halvings make_pair_sink and the owning round retry try are among them)
Stages == IF Retry THEN StageLo..Budget ELSE {Budget}
OutCaps(planned) == IF Retry THEN 1..planned ELSE {planned}
\* Stable: the owning round halves the planned slots until they fit the device's limit L
RECURSIVE HalveTo(_, _)
HalveTo(p, L) == IF p <= L \/ p <= 1 THEN p ELSE HalveTo(p \div 2, L)

VARIABLES dbud,     \* the driver's staging budget (lowered to a call's staging)
          sbud,     \* the driver's output-slot budget (lowered to a call's slots)
          sstage,   \* Stable: the staging every call gets
          sslots,   \* Stable: the most output slots a call gets
          ans,      \* [Qs -> Bags]: each query's true answer
          bound,    \* [Qs -> 1..NoBound]
          pending,  \* set of [q, pairs, band, xr] (xr: exact_rank)
          stalled,
          result,   \* [Qs -> Bags]: rows taken from completing calls (empty until then)
          status,   \* [Qs -> {"none", "complete", "truncated"}]
          pc        \* "run", "done", "error"

vars == <<dbud, sbud, sstage, sslots, ans, bound, pending, stalled, result, status, pc>>
NoSlotLimit == NQ * K + 1

Found(q) == Size(ans[q])
Cnt(q) == IF Size(ans[q]) > K THEN K ELSE Size(ans[q])

Init == /\ dbud = Budget
        /\ sbud = NoSlotLimit
        /\ sstage \in (IF Stable THEN StageLo..Budget ELSE {0})
        /\ sslots \in (IF Stable THEN 1..NoSlotLimit ELSE {0})
        /\ ans \in [Qs -> Bags]
        /\ bound = [q \in Qs |-> NoBound]
        /\ stalled = 0
        /\ result = [q \in Qs |-> [x \in Keys |-> 0]]
        /\ status = [q \in Qs |-> "none"]
        /\ IF K >= Budget THEN pending = {} /\ pc = "error"   \* RAFT_EXPECTS(max_k < budget)
           ELSE pending = {[q |-> q, pairs |-> Min(K, Budget), slots |-> Min(K, Budget), band |-> Band0,
                            xr |-> FALSE] : q \in Qs}
                /\ pc = "run"

\* one call over the records C: per query an outcome [kept, fail]
Outcomes(C, stage) ==
  LET qs == {r.q : r \in C}
      xr == \E r \in C : r.xr
      band == CHOOSE b \in {r.band : r \in C} : \A r \in C : r.band <= b
      passing(q) == Below(ans[q], bound[q])
  IN {o \in [qs -> [kept : Bags, fail : BOOLEAN]] :
        /\ \A q \in qs : SubBag(passing(q), o[q].kept)
        \* a detected pruning failure: fewer pairs passed than the row (only in pruned calls)
        /\ \A q \in qs : o[q].fail => (~xr /\ Size(o[q].kept) < Min(Found(q), K))
        \* the sink keeps every passing pair until it is full (failed queries pushed fewer)
        /\ SumOver(qs, LAMBDA q : Size(o[q].kept)) =
             Min(SumOver(qs, LAMBDA q : IF o[q].fail THEN Size(o[q].kept) ELSE Size(passing(q))), stage)
        /\ \A q \in qs : ~o[q].fail \/ Size(passing(q)) >= Min(Found(q), K)}

CallBand(C) == CHOOSE b \in {r.band : r \in C} : \A r \in C : r.band <= b

RowEnd(q, C) == SumOver({r.q : r \in C} \cap 1..q, Cnt)
Stat(q, C, o, oc) ==
  LET flagged == Found(q) > CallBand(C)
      unranked == o[q].fail
      write == ~flagged /\ ~unranked /\
               (Min(Found(q), K) = 0 \/ ((Mut = "no_out_check" \/ RowEnd(q, C) <= oc) /\ Size(o[q].kept) >= Size(Below(ans[q], bound[q]))))
  IN IF flagged \/ unranked THEN "incomplete"
     ELSE IF ~write THEN "overflow"
     ELSE IF Found(q) > K THEN "truncated" ELSE "complete"
NeedOf(q, C, o) == IF o[q].fail /\ ~(Found(q) > CallBand(C)) THEN 0 ELSE Found(q)
NewBound(q, o) == IF Size(o[q].kept) >= K /\ Kth(o[q].kept, K) < bound[q]
                  THEN Kth(o[q].kept, K) ELSE bound[q]

PlannedSlots(c) == SumOver({r.q : r \in c}, LAMBDA q : (CHOOSE r \in c : r.q = q).slots)
Chunkings(P) == {S \in SUBSET SUBSET P :
                   /\ \A c \in S : c # {}
                   /\ \A c1, c2 \in S : c1 # c2 => c1 \cap c2 = {}
                   /\ UNION S = P
                   /\ \A c \in S : \A r1, r2 \in c : BandClass(r1.band) = BandClass(r2.band) /\ r1.xr = r2.xr
                   /\ \A c \in S : SumOver({r.q : r \in c}, LAMBDA q : (CHOOSE r \in c : r.q = q).pairs) <= dbud
                   \* rows within the slot budget, except a chunk of one query
                   /\ \A c \in S : Cardinality(c) = 1 \/ PlannedSlots(c) <= sbud}

Pass ==
  /\ pc = "run"
  \* a bounded query's planned pairs are clamped to the budget when its chunk is packed
  /\ LET P == {[r EXCEPT !.pairs = Min(r.pairs, dbud)] : r \in pending} IN
     \E S \in Chunkings(P) :
     \E stage \in [S -> IF Stable THEN {sstage} ELSE Stages] :
     \E oc \in [S -> UNION {IF Stable THEN {HalveTo(Max(PlannedSlots(c), 1), sslots)} ELSE OutCaps(Max(PlannedSlots(c), 1)) : c \in S}] :
     \E outs \in [S -> UNION {Outcomes(c, stage[c]) : c \in S}] :
       /\ \A c \in S : oc[c] \in (IF Stable THEN {HalveTo(Max(PlannedSlots(c), 1), sslots)} ELSE OutCaps(Max(PlannedSlots(c), 1)))
       /\ \A c \in S : outs[c] \in Outcomes(c, stage[c])
       /\ LET ch(q) == CHOOSE c \in S : \E r \in c : r.q = q
              rec(q) == CHOOSE r \in P : r.q = q
              \* the least staging and the fewest slots a call of this pass got
              lowst == LET v == {stage[c] : c \in S} IN CHOOSE x \in v : \A y \in v : x <= y
              newdbud == IF Learn /\ lowst < dbud THEN lowst ELSE dbud
              cut == {c \in S : oc[c] < Max(PlannedSlots(c), 1)}
              lowoc == IF cut = {} THEN sbud ELSE LET v == {oc[c] : c \in cut} IN CHOOSE x \in v : \A y \in v : x <= y
              newsbud == IF Learn /\ lowoc < sbud THEN lowoc ELSE sbud
              st(q) == Stat(q, ch(q), outs[ch(q)], oc[ch(q)])
              nd(q) == NeedOf(q, ch(q), outs[ch(q)])
              nb(q) == NewBound(q, outs[ch(q)])
              qs == {r.q : r \in P}
              done == {q \in qs : st(q) \in {"complete", "truncated"}}
              \* the second need-0 report of an exact_rank query throws
              throws == \E q \in qs : st(q) = "incomplete" /\ nd(q) = 0 /\ rec(q).xr
              \* an incomplete query must report more than its capacity (RAFT_EXPECTS)
              badneed == \E q \in qs : st(q) = "incomplete" /\ nd(q) > 0 /\ ~(nd(q) > CallBand(ch(q)))
              grew == \/ \E q \in qs : \/ (st(q) = "overflow" /\ nb(q) < bound[q])
                                       \/ st(q) = "incomplete"
                      \/ newdbud < dbud \/ newsbud < sbud
              \* planned with the budget as lowered by this call (owning.cuh: budget is lowered
              \* right after the search, before the statuses are read)
              npairs(q) == IF st(q) = "overflow" THEN Min(Found(q), newdbud)
                           ELSE IF nd(q) = 0 THEN Min(Found(q), newdbud)
                           ELSE Min(Max(Found(q), Min(2 * Found(q) + 64, newdbud)), newdbud)
              next == {[q |-> q,
                        pairs |-> npairs(q),
                        \* slots_of: min(found, max_k) for overflow and need-0, min(pairs, max_k) else
                        slots |-> IF st(q) = "overflow" \/ nd(q) = 0 THEN Min(Found(q), K)
                                  ELSE Min(npairs(q), K),
                        band |-> IF st(q) = "incomplete" /\ nd(q) > 0 THEN nd(q) ELSE CallBand(ch(q)),
                        xr |-> rec(q).xr \/ (st(q) = "incomplete" /\ nd(q) = 0)]
                       : q \in qs \ done}
              stall == Cardinality(next) = Cardinality(pending) /\ ~grew
          IN /\ dbud' = newdbud
             /\ sbud' = newsbud
             /\ UNCHANGED <<sstage, sslots>>
             /\ bound' = [q \in Qs |-> IF q \in qs THEN nb(q) ELSE bound[q]]
             \* a row past the call's output slots would hold garbage (only the mutation writes one)
             /\ result' = [q \in Qs |-> IF q \in done
                                        THEN IF Min(Found(q), K) > 0 /\ RowEnd(q, ch(q)) > oc[ch(q)]
                                             THEN [x \in Keys |-> 0]
                                             ELSE TopK(outs[ch(q)][q].kept)
                                        ELSE result[q]]
             /\ status' = [q \in Qs |-> IF q \in done THEN st(q) ELSE status[q]]
             /\ pending' = next
             /\ stalled' = IF stall THEN stalled + 1 ELSE 0
             /\ pc' = IF throws \/ badneed \/ (stall /\ stalled + 1 >= 2) THEN "error"
                      ELSE IF next = {} THEN "done" ELSE "run"
  /\ UNCHANGED ans

Fin == pc \in {"done", "error"} /\ UNCHANGED vars

Next == Pass \/ Fin

Spec == Init /\ [][Next]_vars /\ WF_vars(Pass)

(***************************************************************************)
(* Properties                                                              *)
(***************************************************************************)
\* the documented residual: more pairs at or below the K-th key than one call stages
Residual(q) == Size(Below(ans[q], Kth(ans[q], K))) > Budget

\* copies of one key (duplicate (distance, index), or indices outside [0, 2^32) at one rank) that
\* can fill a call's staging at the bound: the bound cannot drop below that key (Lean
\* Rerun.no_progress_with_ties), so the driver's stall check throws
ResidualDup(q) == \E x \in Keys : /\ x >= Kth(ans[q], K)
                                  /\ ans[q][x] > Budget - K
                                  /\ Size(Below(ans[q], x)) > Budget

Correct == pc = "done" =>
             \A q \in Qs : /\ result[q] = TopK(ans[q])
                           /\ status[q] = IF Found(q) > K THEN "truncated" ELSE "complete"
ErrorOnlyResidual == pc = "error" => (K >= Budget \/ \E q \in Qs : Residual(q) \/ ResidualDup(q))
\* with distinct keys (MaxMult = 1) only max_k >= budget fails
ErrorDistinct == (MaxMult = 1 /\ pc = "error") => K >= Budget
\* Stable: an error only for what the device cannot hold: max_k not below its staging, the residual
\* at its staging, or a row longer than its output slots
ResidualAt(q, s) == Size(Below(ans[q], Kth(ans[q], K))) > s
ResidualDupAt(q, s) == \E x \in Keys : /\ x >= Kth(ans[q], K)
                                       /\ ans[q][x] > s - K
                                       /\ Size(Below(ans[q], x)) > s
ErrorOnlyStable == (Stable /\ pc = "error") =>
                     (K >= Budget \/ K >= sstage \/
                      \E q \in Qs : ResidualAt(q, sstage) \/ ResidualDupAt(q, sstage) \/ Cnt(q) > sslots)
\* nothing is appended twice: a query is pending at most once, and never after its row was taken
NoDoubleAppend == /\ \A r1, r2 \in pending : r1.q = r2.q => r1 = r2
                  /\ \A r \in pending : status[r.q] = "none"
BoundSound == \A q \in Qs : Kth(ans[q], K) <= bound[q]
TypeOK == /\ pc \in {"run", "done", "error"}
          /\ stalled \in 0..2
          /\ bound \in [Qs -> 1..NoBound]
Termination == <>(pc \in {"done", "error"})
=============================================================================
