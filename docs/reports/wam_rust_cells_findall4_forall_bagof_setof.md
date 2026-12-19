<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
<!-- Copyright (c) 2026 John William Creighton (s243a) -->

# Rust WAM cells: findall/4, forall/2, bagof/3, setof/3 called as goals (D158)

**Date:** 2026-12-19. **Ledger:** D158 in
`docs/proposals/JS_TARGETS_PARITY_PUNCHLIST.md`. **Builds on:** R6b (D157,
`docs/reports/wam_rust_r6b_meta_dynamic_on_cells.md`), whose `solve` it
extends.

**What:** an explicit **capability change** on the heap-cell machine. On
the builtin route (meta-called, a disjunction arm, a findall goal, a
dynamic rule body: every position the shared compiler does not inline)
`findall/4`, `forall/2`, `bagof/3` and `setof/3` have no builtin on the
`Value` runtime, so both machines raised
`existence_error(procedure, Name/Arity)`. The cell machine now answers
them as SWI-Prolog does. The `Value` machine is unchanged and still raises
existence_error, so the two machines **differ on purpose** for these
calls. The `Value` machine is the harness drivers' default engine until
cells become the default (R6c); the change is not added to it.

It was first written as the third part of R6b and moved to its own PR on
review, so that R6b stays a pure parity migration.

## 1. Semantics (on top of `CellWam::solve`)

`solve(goal, template, first)` is R6b's `solve_all` with an optional
first-solution stop: reaching `COLLECT_PC` with `first` set halts the run
(`pc = 0`). It returns `None` on a thrown ball or at the step limit (R6b
§4), so none of these publish a partial result.

* `findall/4`: the answers end in the fourth argument (`meta_findall` with
  `tail`).
* `forall(C, A)`: `\+ (C, \+ A)`, a first-solution solve of
  `(C, \+ A)`: it stops at the first counterexample (`meta_forall_stop`
  prints `12no`, as SWI); no bindings are kept.
* `bagof/3`, `setof/3` (library(bags)): the witness is the goal's free
  variables, those not in the template and not bound by a leading `V^`
  (stripped). Without a witness: the answers as findall gives them
  (setof: sorted, duplicates removed); no answers fail. With one: the
  `Witness-Template` answers are key-sorted, stable (setof: sorted as
  pairs, duplicates removed), and each run of variant witnesses is one
  solution, in order: the witness is unified with each key of the run (so
  variant keys share their variables, as SWI's `bind_bagof_keys`), the
  result with the run's templates (setof: sorted). Later runs are a cell
  choice point (`Redo::Bag`).

The cell machine reports these four as known procedures
(`cell_only_builtin`, only with native builtins on), so a bagof with no
answers fails instead of raising existence_error. With
`UW_WAM_CELLS_BRIDGE_ALL=1` (native off) the cell machine keeps the
`Value` behaviour.

## 2. Limits

* A clause-body `bagof`/`setof` with a free witness is inlined by the
  shared compiler and refused at generation
  (`bagof_setof_witness_grouping`); only the builtin route reaches the
  grouped version.
* The free-variable set strips only a leading `^` (ISO's iterated goal);
  SWI's handling of `^` elsewhere in the goal is not reproduced.
* The order of groups whose witnesses contain variables follows the
  standard order of the first copy and was not compared with SWI.

## 3. Checks

`tests/test_wam_rust_r6b_meta_on_cells.pl`, `value_differs` programs
(cells pinned to SWI-Prolog's answer, the `Value` machine's
existence_error pinned), both emit modes, 16 programs: `findall/4` (body
and meta-called); `bagof/3` and `setof/3` grouped by one and two
witnesses, with `^`, empty, sorted and deduplicated, variant witnesses, in
a disjunction backtracked into for every group, after a cut, over a
dynamic predicate, throwing; meta-called `forall/2` true, false, stopping
at the first counterexample, throwing. The harness's no-bridge check
covers them under `UW_WAM_CELLS_STATS`.

Lib test `forall_and_bagof_stopped_by_the_step_limit_publish_nothing`:
`forall/2`, `bagof/3` and `setof/3` in a dynamic rule body, at every step
limit from 1 to 200, fail or give the whole answer.

Gates and harness results are in the PR description.
