\* SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
\* SPDX-License-Identifier: Apache-2.0
---------------------------- MODULE RowIoMode ----------------------------
(***************************************************************************)
(* Target 7c: update_rows with the row file's io_mode.                   *)
(*                                                                         *)
(* Code (see ../verified-code.txt; bitplane_index.cu update_rows):         *)
(*  - row_file, io_mode::pinned: a local pinned_arrays (its own pinned     *)
(*    memory resource) gets the whole range from a local reader (closed   *)
(*    when the block ends), the fingerprint is checked, then rows_ points *)
(*    into it, row_file_.reset(), pinned_rows_ = the new arrays (the old  *)
(*    ones are freed); a failure throws before any member changes.        *)
(*  - row_file, buffered / direct: a new row_file_source (the reader),    *)
(*    then rows_.reset(), row_file_ = it, pinned_rows_.reset().           *)
(*  - device / host rows: rows_ = them, row_file_.reset(),                *)
(*    pinned_rows_.reset().                                                *)
(* A search of a reader attachment holds a shared_ptr copy for the call   *)
(* (RowLease.tla models its non-atomic copy and the staging lease) and    *)
(* synchronizes its stream; a search of pinned rows reads rows_ (a raw     *)
(* view) and may return with kernels still reading them. pinned_arrays    *)
(* frees with deallocate_sync (cudaFreeHost); FreeSyncs: that free waits  *)
(* for the device work in flight.                                         *)
(*                                                                         *)
(* Row order: every attachment has the order of its                       *)
(* data (trueOrd); update_rows declares an order and sets rows_order_ with *)
(* the attachment. A row file is checked against the fingerprint: by the   *)
(* witness lemma (sim/row_order_check.py, W1) the check passes iff the     *)
(* declared order is the file's or both orders are the same bytes          *)
(* (SameFiles); a failed check throws before any member changes. Caller   *)
(* rows (None here) are checked the same way in the code (the same        *)
(* samples, so W1 applies); the model leaves them out of OrderOK. A       *)
(* search reads rows_order_ at its start.                                 *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets

CONSTANTS Threads,    \* search threads
          Readers,    \* reader attachments update_rows can create (fresh identities)
          Pinned,     \* pinned-row attachments update_rows can create (fresh identities)
          Concurrent, \* TRUE: allow update_rows while a search call runs (documented misuse)
          FreeSyncs,  \* TRUE: freeing pinned memory waits for the device work in flight
          SameFiles   \* TRUE: the dataset-order and index-order files are the same bytes

None == "none"
Orders == {"dataset", "index"}

VARIABLES att,      \* the index's rows: None (rows attached by the caller), a reader, pinned rows
          rc,       \* reference counts of the readers (the index's shared_ptr and the copies)
          rfreed,   \* readers destroyed (their file descriptors closed)
          pfreed,   \* pinned rows freed
          used,     \* attachments created so far
          spc,      \* per thread: "idle", "reader" (holds a copy), "pinned" (reads rows_)
          local,    \* per thread: the attachment its call reads
          inflight, \* per thread: the pinned rows its returned call's kernels still read
          updates,  \* update_rows calls left
          alive,    \* the index object exists
          ord,      \* the index's rows_order_
          trueOrd,  \* the order of each attachment's data (chosen when it is created)
          localOrd  \* per thread: the order its call reads with

vars == <<att, rc, rfreed, pfreed, used, spc, local, inflight, updates, alive, ord, trueOrd, localOrd>>
ordVars == <<ord, trueOrd, localOrd>>

Init == /\ att = None
        /\ rc = [r \in Readers |-> 0]
        /\ rfreed = {}
        /\ pfreed = {}
        /\ used = {}
        /\ spc = [t \in Threads |-> "idle"]
        /\ local = [t \in Threads |-> None]
        /\ inflight = [t \in Threads |-> None]
        /\ updates = 3
        /\ alive = TRUE
        /\ ord = "dataset"
        /\ trueOrd \in [Readers \cup Pinned -> Orders]
        /\ localOrd = [t \in Threads |-> "dataset"]

Searching == \E t \in Threads : spc[t] # "idle"
\* the pinned rows `p` are not read by any kernel in flight
Quiet(p) == \A t \in Threads : inflight[t] # p

\* releasing the index's current attachment (shared_ptr reset or reassignment)
ReleaseReader(r, c) == IF r \in Readers THEN [c EXCEPT ![r] = @ - 1] ELSE c
FreedReaders(r, c, f) == IF r \in Readers /\ c[r] = 0 THEN f \cup {r} ELSE f
FreedPinned(p, f) == IF p \in Pinned THEN f \cup {p} ELSE f
\* freeing pinned rows: with FreeSyncs, cudaFreeHost returns once the device work is done
CanFree(p) == ~(p \in Pinned) \/ ~FreeSyncs \/ Quiet(p)

\* a search call starts on a live index
StartReader(t) == /\ alive /\ spc[t] = "idle" /\ att \in Readers
                  /\ rc' = [rc EXCEPT ![att] = @ + 1]
                  /\ spc' = [spc EXCEPT ![t] = "reader"] /\ local' = [local EXCEPT ![t] = att]
                  /\ localOrd' = [localOrd EXCEPT ![t] = ord]
                  /\ UNCHANGED <<att, rfreed, pfreed, used, inflight, updates, alive, ord, trueOrd>>
StartPinned(t) == /\ alive /\ spc[t] = "idle" /\ att \in Pinned /\ inflight[t] = None
                  /\ spc' = [spc EXCEPT ![t] = "pinned"] /\ local' = [local EXCEPT ![t] = att]
                  /\ localOrd' = [localOrd EXCEPT ![t] = ord]
                  /\ UNCHANGED <<att, rc, rfreed, pfreed, used, inflight, updates, alive, ord, trueOrd>>
\* the call returns: a reader copy is dropped (the stream was synchronized); pinned-row kernels
\* may still run
EndReader(t) == /\ spc[t] = "reader"
                /\ LET c == [rc EXCEPT ![local[t]] = @ - 1]
                   IN /\ rc' = c
                      /\ rfreed' = IF c[local[t]] = 0 /\ att # local[t]
                                     THEN rfreed \cup {local[t]} ELSE rfreed
                /\ spc' = [spc EXCEPT ![t] = "idle"] /\ local' = [local EXCEPT ![t] = None]
                /\ UNCHANGED <<att, pfreed, used, inflight, updates, alive>> /\ UNCHANGED ordVars
EndPinned(t) == /\ spc[t] = "pinned"
                /\ inflight' = [inflight EXCEPT ![t] = local[t]]
                /\ spc' = [spc EXCEPT ![t] = "idle"] /\ local' = [local EXCEPT ![t] = None]
                /\ UNCHANGED <<att, rc, rfreed, pfreed, used, updates, alive>> /\ UNCHANGED ordVars
KernelsDone(t) == /\ inflight[t] # None
                  /\ inflight' = [inflight EXCEPT ![t] = None]
                  /\ UNCHANGED <<att, rc, rfreed, pfreed, used, spc, local, updates, alive>>
                  /\ UNCHANGED ordVars

\* update_rows attaches `new` (a fresh reader, fresh pinned rows, or caller rows)
Update == /\ alive /\ updates > 0 /\ (Concurrent \/ ~Searching)
          /\ \E new \in ((Readers \cup Pinned) \ used) \cup {None}, declared \in Orders :
               /\ new # att
               \* a row file passes the fingerprint check only in its order (or with the same bytes)
               /\ IF new = None THEN TRUE ELSE (declared = trueOrd[new] \/ SameFiles)
               /\ ord' = declared
               /\ CanFree(att)
               /\ LET c1 == IF new \in Readers THEN [rc EXCEPT ![new] = 1] ELSE rc
                      c2 == ReleaseReader(att, c1)
                  IN /\ rc' = c2
                     /\ rfreed' = FreedReaders(att, c2, rfreed)
               /\ pfreed' = FreedPinned(att, pfreed)
               /\ att' = new
               /\ used' = IF new = None THEN used ELSE used \cup {new}
          /\ updates' = updates - 1
          /\ UNCHANGED <<spc, local, inflight, alive, trueOrd, localOrd>>
\* a failed update_rows(row_file pinned) (a read error, or the fingerprint in the declared order):
\* the new arrays are freed (never read), nothing changes
FailPinned == /\ alive /\ updates > 0 /\ (Concurrent \/ ~Searching)
              /\ \E new \in Pinned \ used :
                   /\ used' = used \cup {new} /\ pfreed' = pfreed \cup {new}
              /\ updates' = updates - 1
              /\ UNCHANGED <<att, rc, rfreed, spc, local, inflight, alive>> /\ UNCHANGED ordVars
\* a failed update_rows(row_file buffered / direct): the new reader is destroyed, nothing changes
FailReader == /\ alive /\ updates > 0 /\ (Concurrent \/ ~Searching)
              /\ \E new \in Readers \ used :
                   /\ used' = used \cup {new} /\ rfreed' = rfreed \cup {new}
              /\ updates' = updates - 1
              /\ UNCHANGED <<att, rc, pfreed, spc, local, inflight, alive>> /\ UNCHANGED ordVars
\* the index is destroyed (only while no search call uses it; kernels may still run)
Destroy == /\ alive /\ ~Searching /\ CanFree(att)
           /\ LET c == ReleaseReader(att, rc)
              IN /\ rc' = c /\ rfreed' = FreedReaders(att, c, rfreed)
           /\ pfreed' = FreedPinned(att, pfreed)
           /\ alive' = FALSE
           /\ UNCHANGED <<att, used, spc, local, inflight, updates>> /\ UNCHANGED ordVars

Next == \/ \E t \in Threads : StartReader(t) \/ StartPinned(t) \/ EndReader(t) \/ EndPinned(t)
                              \/ KernelsDone(t)
        \/ Update \/ FailPinned \/ FailReader \/ Destroy

Spec == /\ Init /\ [][Next]_vars
        /\ \A t \in Threads : WF_vars(EndReader(t) \/ EndPinned(t) \/ KernelsDone(t))

(* Properties *)
\* no call or kernel reads freed pinned rows; no call reads a destroyed reader
NoPinnedUseAfterFree == \A t \in Threads :
                          /\ (spc[t] = "pinned" => ~(local[t] \in pfreed))
                          /\ (inflight[t] # None => ~(inflight[t] \in pfreed))
NoReaderUseAfterFree == \A t \in Threads : spc[t] = "reader" => ~(local[t] \in rfreed)
\* the attachment is live; a reader is destroyed only when nothing refers to it
AttachedLive == alive => (~(att \in pfreed) /\ ~(att \in rfreed))
CountsOK == \A r \in Readers : rc[r] >= 0
ReaderFreedUnreferenced == \A r \in rfreed : rc[r] = 0
\* replaced pinned rows are freed at once; replaced readers once their last copy is dropped
PinnedReleased == \A p \in used \cap Pinned : (p # att \/ ~alive) => p \in pfreed
ReaderReleased == \A r \in used \cap Readers : ((r # att \/ ~alive) /\ rc[r] = 0) => r \in rfreed
\* a file attachment is read in its own order (or the orders are the same bytes)
OrderOK == /\ (att \in Readers \cup Pinned => (ord = trueOrd[att] \/ SameFiles))
           /\ \A t \in Threads : spc[t] \in {"reader", "pinned"} =>
                                   (localOrd[t] = trueOrd[local[t]] \/ SameFiles)
\* every call ends, and its kernels finish
CallsEnd == \A t \in Threads : spc[t] # "idle" ~> spc[t] = "idle"
=============================================================================
