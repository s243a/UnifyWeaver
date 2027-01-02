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

## 2. Review fixes (both reproduced against SWI-Prolog first)

* **Exact integer order.** setof/3 deduplicates on the standard order, and
  the cell machine's comparator (`compare_std`) compares integers as `f64`
  (today's comparator, which sort/2, msort/2 and the rest keep for byte
  identity): a meta-called `setof(X, member(X, [2^53+1, 2^53, 2^53+1]), L)`
  gave `[9007199254740993]` where SWI gives both. setof/3 and bagof/3 now
  sort and deduplicate with `CellMachine::compare_exact`, the same
  comparator with exact integer order (`compare_order::<true>`; a const
  generic, so `compare_std` is unchanged). Harness: `meta_setof_bigint`.
* **Variant witness keys bound before the sort.** With keys holding
  variables, in proof order `f(_,a)`, `f(_,b)`, `f(_,a)` with answers 1, 2,
  3, the cells sorted fresh copies and then merged adjacent variants: the
  variables' order decided the answer order, and the `a` group came out as
  `[3,1]` (SWI: `[1,3]`), and in general a group could split. meta_bagof now
  does SWI's `bind_bagof_keys` first: each witness key that is a variant of
  an earlier one is unified with it (the answers are fresh copies, so only
  their own variables are bound), so a group's keys are identical, sort
  together and keep proof order (a stable sort). Harness:
  `bagof_var_witness`.

Second review round:

* **An integer against a float, exactly.** `compare_exact` still compared
  a mixed integer/float pair as `f64`. SWI-Prolog 9.1.4 and later compare
  them by exact value (`cmpr/2`), the float first on a tie: a meta-called
  setof over `[-2^53.0, -2^53-1, -2^53]` is
  `[-9007199254740993, -9007199254740992.0, -9007199254740992]`. (SWI 9.0.4,
  the version installed where these checks ran, still compares mixed pairs
  as floats and puts the float first, as the cells did.) `compare_exact`
  now compares an integer with a non-NaN float without rounding the
  integer (`cmp_int_float`, lib test `cmp_int_float_is_exact`); a tie puts
  the float first; `compare_std`, and so sort/2, is unchanged. Harness:
  `meta_setof_mixed`, its expected answer written in the harness
  (`pinned`, SWI 9.1.4 on; the installed SWI differs) and failing without
  the change; `meta_setof_mixed_small` (the same order in every SWI
  version), oracled by the installed SWI.
* **Scaling of the key binding.** The variant scan compared every key with
  every earlier distinct key. A ground key is a variant only of an
  identical key, which the sort groups anyway, so ground keys now skip the
  scan: it runs over the keys holding variables only, still quadratic in
  their number. SWI's canonicalisation of variable slots would remove that
  too; not done here.

Third review round:

* **NaN, signed zero, a total order.** `compare_exact` left a NaN to
  `partial_cmp(...).unwrap_or(Equal)`, so a NaN compared equal to every
  float: not a total order. A meta-called setof over
  `[1.0, nan, 0.0, -0.0, 0, nan, -inf, 0.0]` gave five answers (SWI: six),
  and `bagof` grouped by NaN, -0.0 and 0.0 witnesses gave
  `[[1],[2,3],[4]]` (SWI: `[[1,4],[3],[2]]`). `compare_exact` now orders a
  NaN before every other number (also -inf), all NaNs equal, and -0.0
  before 0.0, as SWI-Prolog (9.0.4 and later); `compare_std` is unchanged.
  The variant check for witness keys compares numbers with
  `compare_exact` (SWI's `=@=`: NaN is a variant of NaN, -0.0 is not one of
  0.0), and a group's witness is unified with its first key only, as SWI's
  `pick/3` (the keys are identical by then; float unification never
  equates two NaNs). Lib test
  `compare_exact_orders_nan_signed_zero_and_infinities` (NaN, -NaN, ±inf,
  ±0.0, floats, integers, 2^53 and 2^53+1, every pair; `compare_std`
  unchanged); harness `meta_setof_nan_zero` and `bagof_nan_zero_witness`
  (NaN from `X is nan` and the literal `-0.0` reach the generated runtime),
  both failing without the change.

After merging main, a differential check of random setof/bagof programs
against SWI-Prolog:

* **A proper list against another compound of arity 2.** `compare_exact`
  shared `list_vs_str` with `compare_std`, which calls a proper list Equal
  to every non-list compound of arity 2 (today's order, kept for byte
  identity). A meta-called setof over `[h(b,1), [a], h(a,2)]` therefore
  dropped `[a]`, and bagof split a group whose keys mixed lists with such
  compounds. `compare_exact` now orders a list as the compound
  `'[|]'(Head, Tail)`, as SWI-Prolog does; `compare_std` was unchanged here. No
  constructor makes a structure cell with a cons functor (`mk_str`,
  put/get_structure and the bridge import all give a list cell); if one
  appeared, its arguments would be compared. Lib test
  `compare_orders_lists_among_compounds`; harness
  `meta_setof_list_compound` and `bagof_list_compound_witness`, both failing
  without the change, and `meta_setof_list_built` (the same list built by a
  clause body, `=..`, `functor/3`, `copy_term/2` and a bound tail).
  sort/2, msort/2 and compare/3 had the same fault on both machines
  (`sort([[a], h(a,2)], L)` dropped an element); D159 fixes them
  (`docs/reports/wam_rust_list_standard_order.md`).
* **`[]` among atoms.** `compare_exact` puts `[]` before every other atom, as
  SWI-Prolog does; by text it came after `'Z'`, which bagof's group order
  shows. Lib test `compare_exact_orders_empty_list_before_atoms`; harness
  `setof_bagof_empty_list_order`.

Found on the way, not changed (both machines, older gaps): `-0.0 == 0.0`
succeeds (SWI: not identical); `X is -(0.0)` loses the sign; `0.0/0.0`
fails instead of raising `evaluation_error(undefined)`; with `X is nan`,
`X =\= X` fails; `write/1` prints NaN as `NaN` and -0.0 as `-0`.

A finding on the way, **not changed here, on both machines**: a
`call(G)` with `G` bound at run time, inside a findall goal, gives only its
first solution (`G = member(X, [1,2,3]), findall(X, call(G), L)` gives
`[1]`; SWI `[1,2,3]`; the same over a fact predicate). The cell machine
reproduces the `Value` machine's `call_goal_key` there. It is a parity bug
of both machines, for its own fix; `bagof_var_witness` calls bagof directly
in the findall goal so that it tests the grouping. Fixed since (D181):
`wam_rust_call_catch_answers.md`.

## 3. Limits

* A clause-body `bagof`/`setof` with a free witness is inlined by the
  shared compiler and refused at generation
  (`bagof_setof_witness_grouping`); only the builtin route reaches the
  grouped version.
* The free-variable set strips only a leading `^` (ISO's iterated goal);
  SWI's handling of `^` elsewhere in the goal is not reproduced.
* This runtime has one term for `[]` and the quoted atom `'[]'`, one for the
  string `"a"` and the atom `a`, and one for `'.'(A,B)` and `'[|]'(A,B)`, on
  both machines. SWI-Prolog keeps each pair apart, so a setof over both
  members of a pair gives one answer here and two there. That is the term
  representation, not the comparator.
* The order of groups whose witnesses contain variables follows the
  standard order of the first copy and was not compared with SWI.

## 4. Checks

`tests/test_wam_rust_r6b_meta_on_cells.pl`, `value_differs` programs
(cells pinned to SWI-Prolog's answer, the `Value` machine's
existence_error pinned), both emit modes, 25 programs and one `pinned`
program: `findall/4` (body
and meta-called); `bagof/3` and `setof/3` grouped by one and two
witnesses, with `^`, empty, sorted and deduplicated, variant witnesses
(also with variables in the keys, and NaN, -0.0 and 0.0 keys), integers
beyond float precision, integers against floats, NaN and signed zero,
lists against other compounds, in
a disjunction backtracked into for every group, after a cut, over a
dynamic predicate, throwing; meta-called `forall/2` true, false, stopping
at the first counterexample, throwing. The harness's no-bridge check
covers them under `UW_WAM_CELLS_STATS`.

Lib test `forall_and_bagof_stopped_by_the_step_limit_publish_nothing`:
`forall/2`, `bagof/3` and `setof/3` in a dynamic rule body, at every step
limit from 1 to 200, fail or give the whole answer.

Gates and harness results are in the PR description.
