\* SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
\* SPDX-License-Identifier: Apache-2.0
----------------------------- MODULE ReaderFds -----------------------------
(***************************************************************************)
(* Per-thread buffered descriptors of file_record_reader (file_io.cpp:    *)
(* read, open_thread_fds): in buffered mode the reader's team threads read *)
(* through descriptors kept in Slots (at most io_threads of them), opened  *)
(* on the first buffered read and closed by the reader's destructor.       *)
(* Several read() calls may run at once on one reader (several host        *)
(* threads searching one index), so two team threads of different calls   *)
(* map to the same slot. Design "once" is the code's; "naive" and "cas"    *)
(* are the lazy per-slot opens it was chosen over.                         *)
(*                                                                         *)
(* Design = "naive": a thread that finds its slot empty opens a descriptor *)
(*   and stores it (check, open, store: three steps).                      *)
(* Design = "cas":   the same, but the store is a compare-and-swap from    *)
(*   empty; the loser closes its own descriptor and uses the winner's.     *)
(* Design = "once":  the first buffered read opens every slot under        *)
(*   call_once (one atomic step); later reads only use them. With Partial, *)
(*   the opens may stop at any slot k (an open fails, or the descriptor is *)
(*   not on the reader's inode and is closed again): slots k+1.. keep the  *)
(*   reader's own descriptor Base (the code's fallback to the shared fd).  *)
(*   Design "once_keep" (mutation) leaks the rejected descriptor.          *)
(*                                                                         *)
(* A call holds the reader (the search's shared_ptr lease), so the         *)
(* destructor runs only when no call is in flight; it closes every         *)
(* descriptor in a slot and Base. pread is positional, so threads sharing  *)
(* a descriptor do not interfere. Slots = 1..io_threads; team thread t     *)
(* uses slot t+1 (the code's thread_fds_[t % io_threads], t < io_threads). *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets

CONSTANTS Calls,   \* concurrent read() calls (host threads)
          Slots,   \* descriptor slots (io_threads)
          Design,  \* "naive", "cas", "once", or the mutations "cas_noclose", "once_keep"
          Lease,   \* TRUE: a call holds the reader, so the destructor waits (FALSE: mutation)
          Partial  \* once: the opens may stop at any slot

Threads == Calls \X Slots   \* team thread s of call c uses slot s
None == 0
Base == 1   \* the reader's own descriptor (fd_), open from construction to the destructor
N == Cardinality(Slots)

VARIABLES slot,     \* [Slots -> fd id or None]
          next,     \* the next fd id the OS gives
          isopen,   \* set of open fd ids (all ever opened, minus closed)
          pc,       \* [Threads -> "idle", "check", "opened", "using", "done"]
          mine,     \* [Threads -> fd id this thread opened (naive / cas) or None]
          used,     \* [Threads -> fd id the thread reads through or None]
          once,     \* call_once done
          active,   \* calls in flight (holding the reader)
          started,  \* calls that have started (each runs once)
          destroyed

vars == <<slot, next, isopen, pc, mine, used, once, active, started, destroyed>>

Init == /\ slot = [s \in Slots |-> None]
        /\ next = 2
        /\ isopen = {Base}
        /\ pc = [t \in Threads |-> "idle"]
        /\ mine = [t \in Threads |-> None]
        /\ used = [t \in Threads |-> None]
        /\ once = FALSE
        /\ active = {}
        /\ started = {}
        /\ destroyed = FALSE

Start(c) == /\ ~destroyed /\ ~(c \in started)
            /\ active' = active \cup {c} /\ started' = started \cup {c}
            /\ pc' = [t \in Threads |-> IF t[1] = c THEN "check" ELSE pc[t]]
            /\ UNCHANGED <<slot, next, isopen, mine, used, once, destroyed>>

\* a thread finds its descriptor, or opens one
Check(t) ==
  /\ pc[t] = "check"
  /\ LET s == t[2] IN
     IF Design \in {"once", "once_keep"} THEN
       IF once THEN /\ used' = [used EXCEPT ![t] = slot[s]] /\ pc' = [pc EXCEPT ![t] = "using"]
                    /\ UNCHANGED <<slot, next, isopen, mine, once>>
       ELSE \* call_once: open slots 1..k (k = N unless Partial), the rest keep Base;
            \* a rejected descriptor (slot k+1) is closed again, or leaked by the mutation
            \E k \in (IF Partial THEN 0..N ELSE {N}) :
              LET fd(j) == IF j <= k THEN next + j - 1 ELSE Base
                  leak == IF Design = "once_keep" /\ k < N THEN {next + k} ELSE {}
              IN /\ slot' = [j \in Slots |-> fd(j)]
                 /\ isopen' = isopen \cup {next + j - 1 : j \in 1..k} \cup leak
                 /\ next' = next + k + 1
                 /\ once' = TRUE
                 /\ used' = [used EXCEPT ![t] = fd(s)]
                 /\ pc' = [pc EXCEPT ![t] = "using"]
                 /\ UNCHANGED mine
     ELSE IF slot[s] # None THEN
       /\ used' = [used EXCEPT ![t] = slot[s]] /\ pc' = [pc EXCEPT ![t] = "using"]
       /\ UNCHANGED <<slot, next, isopen, mine, once>>
     ELSE \* open a descriptor of its own
       /\ mine' = [mine EXCEPT ![t] = next] /\ isopen' = isopen \cup {next} /\ next' = next + 1
       /\ pc' = [pc EXCEPT ![t] = "opened"]
       /\ UNCHANGED <<slot, used, once>>
  /\ UNCHANGED <<active, started, destroyed>>

\* store the opened descriptor (naive: overwrite; cas: only if still empty, else close it)
Store(t) ==
  /\ pc[t] = "opened"
  /\ LET s == t[2] IN
     IF Design = "naive" THEN
       /\ slot' = [slot EXCEPT ![s] = mine[t]] /\ used' = [used EXCEPT ![t] = mine[t]]
       /\ UNCHANGED isopen
     ELSE IF slot[s] = None THEN
       /\ slot' = [slot EXCEPT ![s] = mine[t]] /\ used' = [used EXCEPT ![t] = mine[t]]
       /\ UNCHANGED isopen
     ELSE \* lost the race: close its own (the mutation forgets), use the winner's
       /\ isopen' = IF Design = "cas_noclose" THEN isopen ELSE isopen \ {mine[t]}
       /\ used' = [used EXCEPT ![t] = slot[s]]
       /\ UNCHANGED slot
  /\ pc' = [pc EXCEPT ![t] = "using"]
  /\ mine' = [mine EXCEPT ![t] = None]
  /\ UNCHANGED <<next, once, active, started, destroyed>>

Finish(t) == /\ pc[t] = "using"
             /\ pc' = [pc EXCEPT ![t] = "done"] /\ used' = [used EXCEPT ![t] = None]
             /\ UNCHANGED <<slot, next, isopen, mine, once, active, started, destroyed>>

\* a call returns once all its team threads are done (the team joins)
End(c) == /\ c \in active
          /\ \A s \in Slots : pc[<<c, s>>] = "done"
          /\ active' = active \ {c}
          /\ UNCHANGED <<slot, next, isopen, pc, mine, used, once, started, destroyed>>

\* the reader's destructor: only with no call holding it; closes every slot's descriptor
Destroy == /\ ~destroyed /\ (Lease => active = {})
           /\ isopen' = isopen \ ({slot[s] : s \in Slots} \cup {Base})
           /\ slot' = [s \in Slots |-> None]
           /\ destroyed' = TRUE
           /\ UNCHANGED <<next, pc, mine, used, once, active, started>>

Next == \/ \E c \in Calls : Start(c) \/ End(c)
        \/ \E t \in Threads : Check(t) \/ Store(t) \/ Finish(t)
        \/ Destroy

Spec == Init /\ [][Next]_vars

\* every open descriptor is Base, in a slot, or being stored by its opener: no orphan (leak)
NoLeak == \A f \in isopen : f = Base \/ (\E s \in Slots : slot[s] = f) \/ (\E t \in Threads : mine[t] = f)
\* a thread reads only through an open descriptor
NoUseAfterClose == \A t \in Threads : used[t] # None => used[t] \in isopen
\* every descriptor is closed after the destructor
Closed == destroyed => isopen = {}
\* with no thread between open and store, at most one open descriptor per slot
AtMostSlots == (\A t \in Threads : pc[t] # "opened") => Cardinality(isopen \ {Base}) <= N
\* once: the slots are written only by the call_once (a thread's descriptor never changes under it)
SlotsStable == [][once => slot' = slot \/ destroyed']_slot
TypeOK == slot \in [Slots -> 0..20] /\ next \in 2..22
=============================================================================
