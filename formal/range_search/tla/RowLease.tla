\* SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
\* SPDX-License-Identifier: Apache-2.0
---------------------------- MODULE RowLease ----------------------------
(***************************************************************************)
(* Target 7c: two searches in flight and update_rows, with the row file's *)
(* shared_ptr lease and the index-owned pinned host arrays.             *)
(*                                                                         *)
(* Code (see ../verified-code.txt): bitplane_index::row_file_data()      *)
(* returns a                                                              *)
(* copy of the index's shared_ptr<row_file_source>; range_search keeps it  *)
(* for the call (search.cuh, "the row file of the whole call"); staging    *)
(* leases hold shared_from_this() (row_file.hpp); update_rows assigns or   *)
(* resets the index's shared_ptr (bitplane_index.cu); the docs forbid     *)
(* update_rows while a search runs. The pinned arrays: an index owns them *)
(* through a shared_ptr together with their memory resource, so          *)
(* destroying the raft::resources the index was built with frees nothing.  *)
(*                                                                         *)
(* A shared_ptr copy is not atomic: reading the pointer and incrementing   *)
(* the count are separate steps (std::shared_ptr is not safe for one      *)
(* object read and written concurrently).                                  *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets

CONSTANTS Threads,   \* search threads (each with its own raft::resources)
          Sources,   \* row sources update_rows can attach (plus the first one)
          Concurrent, \* TRUE: allow update_rows while a search runs (the documented misuse)
          OwnMR       \* TRUE: the index's pinned arrays come from a resource it owns ;
                      \* FALSE: from the build resources' pinned resource (not the code's design)

VARIABLES ptr,       \* the index's shared_ptr target ("none" or a source)
          rc,        \* reference counts of the sources
          freed,     \* freed sources
          spc,       \* per thread: "idle", "read", "held", "leased", "done"
          local,     \* per thread: the source it read / holds
          updates,   \* update_rows calls left
          resAlive,  \* the build resources (and, without OwnMR, their pinned resource) are alive
          arraysFreed,
          idxA,      \* the index object built: "own" (holds the pinned arrays), "movedfrom", "dead"
          idxB,      \* an index object moved into from idxA: "none", "own", "dead"
          badFree    \* the arrays were freed through a destroyed memory resource

vars == <<ptr, rc, freed, spc, local, updates, resAlive, arraysFreed, idxA, idxB, badFree>>
idxVars == <<arraysFreed, idxA, idxB, badFree>>
None == "none"
First == CHOOSE s \in Sources : TRUE

Init == /\ ptr = First
        /\ rc = [s \in Sources |-> IF s = First THEN 1 ELSE 0]
        /\ freed = {}
        /\ spc = [t \in Threads |-> "idle"]
        /\ local = [t \in Threads |-> None]
        /\ updates = 2
        /\ resAlive = TRUE
        /\ arraysFreed = FALSE
        /\ idxA = "own"
        /\ idxB = "none"
        /\ badFree = FALSE

Release(s, r) == IF s = None THEN r ELSE [r EXCEPT ![s] = @ - 1]
\* a search starts only on a live index that owns the arrays (the index outlives its searches)
Owner == idxA = "own" \/ idxB = "own"
FreeIfZero(s, r, f) == IF s # None /\ r[s] = 0 THEN f \cup {s} ELSE f

\* a search starts: row_file_data() copies the shared_ptr (read the pointer, then increment)
Read(t) == /\ spc[t] = "idle" /\ ptr # None /\ Owner
           /\ spc' = [spc EXCEPT ![t] = "read"] /\ local' = [local EXCEPT ![t] = ptr]
           /\ UNCHANGED <<ptr, rc, freed, updates, resAlive>> /\ UNCHANGED idxVars
Incr(t) == /\ spc[t] = "read"
           /\ rc' = [rc EXCEPT ![local[t]] = @ + 1]
           /\ spc' = [spc EXCEPT ![t] = "held"]
           /\ UNCHANGED <<ptr, freed, local, updates, resAlive>> /\ UNCHANGED idxVars
\* the gather: a staging lease (shared_from_this: another reference), the reads, the release
Lease(t) == /\ spc[t] = "held"
            /\ rc' = [rc EXCEPT ![local[t]] = @ + 1]
            /\ spc' = [spc EXCEPT ![t] = "leased"]
            /\ UNCHANGED <<ptr, freed, local, updates, resAlive>> /\ UNCHANGED idxVars
Unlease(t) == /\ spc[t] = "leased"
              /\ LET r == [rc EXCEPT ![local[t]] = @ - 1]
                 IN /\ rc' = r /\ freed' = FreeIfZero(local[t], r, freed)
              /\ spc' = [spc EXCEPT ![t] = "held2"]
              /\ UNCHANGED <<ptr, local, updates, resAlive>> /\ UNCHANGED idxVars
\* the call ends: its copy is destroyed
Finish(t) == /\ spc[t] = "held2"
             /\ LET r == [rc EXCEPT ![local[t]] = @ - 1]
                IN /\ rc' = r /\ freed' = FreeIfZero(local[t], r, freed)
             /\ spc' = [spc EXCEPT ![t] = "idle"] /\ local' = [local EXCEPT ![t] = None]
             /\ UNCHANGED <<ptr, updates, resAlive>> /\ UNCHANGED idxVars

Searching == \E t \in Threads : spc[t] # "idle"

\* update_rows: the index's shared_ptr is replaced (device rows: reset) and the old count dropped
Update == /\ updates > 0
          /\ Concurrent \/ ~Searching
          /\ \E new \in (Sources \cup {None}) \ freed :
               /\ new # ptr
               /\ LET r1 == IF new = None THEN rc ELSE [rc EXCEPT ![new] = @ + 1]
                      r2 == Release(ptr, r1)
                  IN /\ rc' = r2 /\ freed' = FreeIfZero(ptr, r2, freed)
               /\ ptr' = new
          /\ updates' = updates - 1
          /\ UNCHANGED <<spc, local, resAlive>> /\ UNCHANGED idxVars

\* the build's raft::resources are destroyed (the index outlives them)
DropRes == resAlive /\ resAlive' = FALSE /\ UNCHANGED <<ptr, rc, freed, spc, local, updates>>
           /\ UNCHANGED idxVars

\* the index is moved (bitplane_index(bitplane_index&&) = default: the shared_ptr moves with it)
Move == /\ idxA = "own" /\ idxB = "none"
        /\ idxA' = "movedfrom" /\ idxB' = "own"
        /\ UNCHANGED <<ptr, rc, freed, spc, local, updates, resAlive, arraysFreed, badFree>>
\* an index object is destroyed (only while no search uses it); the last owner frees the arrays
\* through the resource they came from
FreeArrays == /\ arraysFreed' = TRUE
              /\ badFree' = (badFree \/ (~OwnMR /\ ~resAlive))
DestroyA == /\ idxA \in {"own", "movedfrom"} /\ ~Searching
            /\ idxA' = "dead"
            /\ IF idxA = "own" THEN FreeArrays ELSE UNCHANGED <<arraysFreed, badFree>>
            /\ UNCHANGED <<ptr, rc, freed, spc, local, updates, resAlive, idxB>>
DestroyB == /\ idxB = "own" /\ ~Searching
            /\ idxB' = "dead" /\ FreeArrays
            /\ UNCHANGED <<ptr, rc, freed, spc, local, updates, resAlive, idxA>>

Next == \/ \E t \in Threads : Read(t) \/ Incr(t) \/ Lease(t) \/ Unlease(t) \/ Finish(t)
        \/ Update \/ DropRes \/ Move \/ DestroyA \/ DestroyB

Spec == Init /\ [][Next]_vars /\ \A t \in Threads : WF_vars(Incr(t) \/ Lease(t) \/ Unlease(t) \/ Finish(t))

(* Properties *)
\* no search reads a freed row source (through its copy or its lease)
NoUseAfterFree == \A t \in Threads : spc[t] \in {"read", "held", "leased", "held2"} => ~(local[t] \in freed)
\* a source is freed only when nothing refers to it, and never twice (counts stay >= 0)
CountsOK == \A s \in Sources : rc[s] >= 0
FreedOnlyUnreferenced == \A s \in freed : rc[s] = 0 /\ ptr # s
\* the index's pinned arrays live as long as an index object owns them, whatever happens to the
\* resources, and a search never reads them freed
ArraysAlive == Owner => ~arraysFreed
NoArrayUseAfterFree == (\E t \in Threads : spc[t] # "idle") => ~arraysFreed
\* the arrays are never freed through a destroyed memory resource
NoFreeThroughDeadResource == ~badFree
\* once no index object owns them, they are freed (no leak)
NoLeak == (idxA # "own" /\ idxB # "own") => arraysFreed
\* every search ends
SearchesEnd == \A t \in Threads : spc[t] # "idle" ~> spc[t] = "idle"
=============================================================================
