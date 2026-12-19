<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
<!-- Copyright (c) 2026 John William Creighton (s243a) -->

# Rust WAM: user code off the coprocessor (R6b, D157)

**Date:** 2026-12-19. **Ledger:** D157 in
`docs/proposals/JS_TARGETS_PARITY_PUNCHLIST.md`. **Design:**
`docs/proposals/wam_rust_heap_cell_rewrite_design.md` (§12, R6 row).
**Builds on:** R6a (D156, `docs/reports/wam_rust_r6a_value_engine_retirement.md`,
§6 "Builtins still bridged", recommendation B).

**What:** the parts of the heap-cell machine's bridge that ran user code on
the `Value` coprocessor (`WamState`), or kept a user call's execution state
there, now run on the cell machine (`CellWam`), so that the bridge only
handles leaf builtins. In the owner's order: (1) dynamic-predicate calls,
meta-call dispatch and the unknown-procedure policy; (2) the aggregates
called as goals (`findall/3`, `findall/4`, `aggregate_all/3`, `bagof/3`,
`setof/3`, `forall/2`). Not in this slice: `between/3`'s bridged redo, the
output and stream builtins, `write/1`'s operator printing, deleting the
`Value` machine.

**Result:** under `UW_WAM_CELLS=1`, over the 27 harnesses and the
conformance smoke, no program predicate, dynamic predicate, unknown
procedure or aggregate is bridged any more, and the coprocessor runs no
nested `Value` execution (`WamState::run` inside a bridged call: 174 → 1,
the one left being the term parser of a bridged `read_term_from_atom/3`,
§6). The pkg_resolver gates are `cmp`-identical to the frozen `Value`
reference, every harness count is unchanged, and the new harness
(270 tests) checks each ported path against SWI-Prolog and both machines.

## 1. Commits

| commit | what |
| --- | --- |
| `dea5a66` | part 1: no bridge for a name no builtin family implements; `current_predicate/1`, `clause/2`'s errors, `retract/1` of an unwritten A1 and the unknown-procedure policy on cells; new harness `tests/test_wam_rust_r6b_meta_on_cells.pl` |
| `0a0bb18` | part 2: `findall/3` and `aggregate_all/3` called as goals run their goal on cells (`solve_all`) |
| `ceef6e7` | part 2: `findall/4`, `forall/2`, `bagof/3`, `setof/3` called as goals, on cells (SWI-Prolog semantics; the `Value` runtime has none of them) |
| (docs) | this report, ledger row D157, a stale comment |

## 2. What ran user code on the coprocessor (findings)

Before porting anything, each item the owner listed was traced through the
cell machine (`cell_wam.rs.mustache`) and measured with a temporary probe
(§7). The findings differ from the expectation in three places, so they
are listed in full.

| item | what the cell machine did at `700a736` | user code or `Value` execution state on the coprocessor? | R6b |
| --- | --- | --- | --- |
| dynamic call (`call_named`'s `dynamic_db.contains_key(p)` route, `dyn_call`, `Redo::DynCall`, rule bodies) | already native since R3: clauses imported from the shared store, bodies run in the cell machine (`enter_body`/`body_step`), redo as a cell CP | **no**. But after a dynamic call whose clauses all failed, and for every by-name meta-call of a program or dynamic predicate (`call_goal_key` tries the builtin table first), the name went to `exec_builtin`, which bridged it to `WamState::execute_builtin`, which returned false without touching its machine: a no-op bridge, counted under the predicate's name (`dyn_seen/1`, `up_dyn/1`, ...) | not bridged: a name `WamState::is_runtime_builtin` does not list fails at once (that table is generated from the families' own `"Name/Arity"` literals and over-includes, the same principle as R4's `label_not_builtin`) |
| unknown procedure (`unresolved_goal`, `raise_unknown_procedure`, D147/D154) | first the same no-op bridge (`up_nodef_*`), then the coprocessor built the ball (or printed the warning) | **no**: a leaf (builds a term, prints a warning) | the no-op bridge removed; the policy is applied on cells (`unknown_procedure_policy`, the warning text, the `_UP<n>` ball and its caller context unchanged) |
| `retract/1` bridged route (`dynamic_retract_call`) | only for an unwritten A1 | no (returns false) | answered on cells |
| `clause/2` bridged route (`dynamic_clause_call`) | only the error cases (unbound or non-callable head) | no: raises an ISO error | answered on cells; an unwritten A2 with a callable head (compiled code never produces it) still bridges |
| `current_predicate/1` (`current_predicate_call`) | every call bridged | **execution state**: its later answers were a coprocessor CP (`builtin_state` "current_predicate"), resumed as a bridged redo | on cells, its redo a cell CP (`Redo::CurPred`) |
| meta-call dispatch (`call/N`, `\+`, `->`, `;`, `catch/3`, `ignore/1`, `maplist`, `include`, ...) | native since R2b/R3 | only through the builtins it dispatches to | covered by the rows above and below |
| `findall/3`, `aggregate_all/3` called as goals (meta-called, or in a goal position the compiler does not inline: inside a findall goal, a disjunction arm, an if-then-else condition) | bridged to `builtin_findall` / `builtin_aggregate_all` | **yes**: `solve_all_copies` ran the goal on a clone of the coprocessor (`BodyGen`), with nested `Value` runs of compiled predicates, its lowered twins and its hot builtins (the R6a probe's `rr_w/5` and `agg_e/2`) | the goal runs on cells (§3) |
| `findall/4`, `forall/2`, `bagof/3`, `setof/3` called as goals | bridged, then existence_error | **no**: the `Value` runtime has no builtin of these names (not in `is_runtime_builtin`), so the bridged call was the no-op above and both machines raised `existence_error(procedure, ...)` | implemented on cells with SWI-Prolog's semantics (§4). New behaviour on cells; the `Value` machine is unchanged |

The last row is the main difference from the slice's premise: these four
did not run user goals on the coprocessor; they did not run at all. Porting
them meant implementing them, on the cell machine only. That is kept in a
commit of its own (`ceef6e7`) so it can be reviewed or dropped separately.

## 3. The goal of an aggregate called as a goal, on cells

`CellWam::solve(goal, template, first)` (`cell_wam.rs.mustache`, section
"R6b: aggregates on the builtin route") is today's `solve_all_copies` on
the cell machine:

* a `SOLVE_ALL` scope (new `ScopePolicy`: floor and B0 at the entry,
  registers, E, CP, PC and the pending barriers restored, the name counter
  kept) opens; a one-slot frame holds the template;
* the goal is entered as a dynamic rule body (`enter_body`), so it gets the
  control constructs of `BodyGen` (`,` `;` `->` `\+` `call/N` `once/1`
  `ignore/1` `!` `M:G`), full backtracking, a cut local to the goal, and an
  unknown procedure inside it names the predicate holding the call (D147);
* its continuation is a new sentinel, `COLLECT_PC`: reaching it exports the
  template (one `Detached` per solution) and backtracks, so the run returns
  when the goal is exhausted (`first`: the first solution halts the run);
* the scope is rewound: the goal's bindings are undone and the machine is
  as it was, except the name counter, as on the `Value` machine (whose
  generators run on clones and keep the highest counter).

The answers are then copied with fresh variables, one import session per
answer (`ImportPolicy::Fresh(VarKind::C)`), which numbers them `_C<n>` from
the counter in first-occurrence order, exactly as `copy_term_walk` did
after the goal was exhausted.

**Variable names: `_C<n>`, not `_FA<n>`.** The slice asked to keep the
compiled path's `_FA<n>` naming so that outputs stay byte-identical. The
meta-called path never used it: `builtin_findall` copies its answers with
`copy_term_walk`, so a meta-called findall's unbound answer variables print
as `_C<n>`, and that is what the cell machine printed through the bridge
too (`[f(_C9,a,_C9),f(_C10,b,_C10)]` on both machines at `700a736`). Using
`_FA<n>` would have changed that output. The port keeps `_C<n>` and the
counter's evolution; the harness pins both, including fresh variables made
after the findall, by dynamic clauses inside the goal, by nested findalls
and an `aggregate_all(bag)` (`meta_findall_vars`, `meta_findall_counter`,
`meta_agg_counter`, `meta_findall_ball_vars`: identical on both machines).
The compiled path (`BeginAggregate`/`EndAggregate`, `_FA<n>` from
`FINDALL_VAR_SEQ`) is unchanged.

`aggregate_all/3` follows `builtin_aggregate_all` template by template:
`count`, `sum(E)`, `max(E)`, `min(E)` (E evaluated as `is/2` does, a whole
result an integer, the `f64` comparisons), `max(X, W)`, `min(X, W)` (X a
number, not evaluated), `bag(T)`, `set(T)` (standard order, duplicates
removed); max/min of no answers fail, count/sum give 0, bag/set give `[]`.
One quirk is kept by delegation: today's evaluator reads an atom spelled
like a register name (`'A1'`, `'X3'`, `'Y2'`) as that register; for that
case only, the evaluation goes to the coprocessor's `eval_arith` with this
call's argument registers, as the bridged call had them (a leaf
evaluation, not user code).

`UW_WAM_CELLS_BRIDGE_ALL=1` (native off) keeps the bridged paths as the
reference, as for the R4 builtins.

## 4. findall/4, forall/2, bagof/3, setof/3 on cells

Built on `solve`, following SWI-Prolog:

* `findall/4`: the answers end in the fourth argument;
* `forall(C, A)`: `\+ (C, \+ A)`, first-solution, so it stops at the first
  counterexample (`meta_forall_stop` prints `12no`, as SWI);
* `bagof/3`, `setof/3` (library(bags)): the witness is the goal's free
  variables, those not in the template and not bound by a leading `V^`
  (stripped). Without a witness: the answers as findall gives them (setof:
  sorted, duplicates removed); no answers fail. With one: the
  `Witness-Template` answers are key-sorted, stable (setof: sorted as pairs,
  duplicates removed), and each run of variant witnesses is one solution,
  in order: the witness is unified with each key of the run (so variant
  keys share their variables, as SWI's `bind_bagof_keys`), the result with
  the run's templates (setof: sorted). Later runs are a cell choice point
  (`Redo::Bag`).

The cell machine reports these four as known procedures
(`cell_only_builtin`), so a bagof with no answers fails instead of raising
existence_error.

Limits, unchanged by R6b: a clause-body `bagof`/`setof` with a free witness
is inlined by the shared compiler and refused at generation
(`bagof_setof_witness_grouping`); only the builtin route (meta-called, a
disjunction arm, a findall goal, a dynamic rule body) reaches the grouped
version. The free-variable set strips only leading `^` (ISO's iterated
goal); SWI's handling of `^` elsewhere in the goal is not reproduced. The
order of groups whose witnesses contain variables follows the standard
order of the first copy and was not compared with SWI.

## 5. A bug found on the way: a stale heap cell taken for an anchor

The first version of the cell-side unknown-procedure ball built it bottom
up (its variables first). `test_wam_rust_unknown_procedure` then crashed on
cells with a stack overflow for `include/3` and `maplist/2` over an unknown
goal: catch/3 re-imports the ball with `ImportPolicy::Anchored`; the anchor
of the ball's `_UP<n>` variable pointed into heap that catch/3 had rewound
and the import was reusing for the ball's own `error/2` block, whose not
yet written argument slot still held the stale `VAR` cell with that very
name. The anchor check (same machine, below H, an unbound variable with
that name) accepted it, the context's tail became a reference to the
ball's own argument, and copying the registers out at the end of the run
looped. Building the ball as the coprocessor did (the `Value` term,
detached through the same import, so the cells are laid out as before)
removes the trigger; the ISO errors of `current_predicate/1` and `clause/2`
are detached inside a rewound scope, as the bridged call did. The harness
pins the case (`unknown_meta_list`). The anchor check itself is unchanged
and can still accept a stale cell in an unwritten slot of a block the
import is filling (§9).

## 6. What stays bridged, and why

Measured on the gates (§7); all are leaves (they build terms, read or write
streams, or enumerate data; none runs a program predicate):

| bridged | why it stays |
| --- | --- |
| output: `write/1`, `nl/0`, `format/2`, `put_char/1` | not in this slice (operator printing on hold) |
| `between/3` and its bridged redo | a separate PR |
| streams and text: `read_line/2`, `stream_open/2`, `stream_close/1`, `number_codes/2`, `upcase_atom/2`, `sub_atom/5` | leaves, not in this slice |
| other leaves: `predicate_property/2`, `\=/2`, `pairs_values/2`, `pairs_keys_values/3` | leaves |
| the read family when its native path declines (`read_term_from_atom/3` once in the gates) | leaf; its term parser is a program the coprocessor runs (the one `WamState::run` left inside a bridged call) |
| `clause/2` with an unwritten A2 and a callable head | never produced by compiled code |
| `aggregate_all` evaluating an atom spelled like a register | today's quirk, a leaf evaluation (§3) |
| foreign predicates and kernels | 0 in these gates; R4 item 7 |
| `CallIndexedAtomFact2` | 0 in these gates; a fact lookup |
| everything with `UW_WAM_CELLS_BRIDGE_ALL=1` | the native-off reference |

The coprocessor's tables are still read (`dynamic_db`, `dynamic_known`,
`labels`, `foreign_predicates` in `procedure_known` and the dynamic
database): that is the program's shared state, not execution.

## 7. Bridge counts before and after

Method as R6a §4: a temporary probe (not committed; `UW_R6B_PROBE=<file>`)
in `count_bridge` (by name), `bridge_with` (every bridge entry), and on
the `Value` side `WamState::run`, `execute_builtin` and `lowered_call`,
each tagged with its context (`cop`: inside a cell machine). Run with
`UW_WAM_CELLS=1` over the 27 harnesses and the conformance smoke, at
`700a736` (before) and `ceef6e7` (after); counts summed over processes.

| family (bridged calls by name) | before | after |
| --- | ---: | ---: |
| program, dynamic and unknown-procedure names (the no-op bridge: `up_nodef_*`, `dyn_*`, `up_dyn*`, `up_dr*`, `nb_getval/2`, ...) | 178 | 0 |
| aggregates called as goals: `aggregate_all/3` 98, `findall/3` 16, `bagof/3` 1 (a no-op: no such builtin) | 115 | 0 |
| `current_predicate/1` (bridge entries of its route, and its bridged redo) | 3 + 1 | 0 |
| output: `write/1`, `nl/0`, `format/2`, `put_char/1` | 2,294 | 2,294 |
| `between/3` and bridged redos (less `current_predicate/1`'s) | 2,919 | 2,919 |
| streams and text | 22 | 22 |
| other leaves (`predicate_property/2`, `\=/2`, `pairs_*`) | 13 | 13 |
| **bridge entries (all routes)** | 5,551 | 5,249 |

| on the coprocessor (`cop`) | before | after |
| --- | ---: | ---: |
| `WamState::run` (nested and fresh) | 174 | 1 |
| `lowered_call` (`Value` lowered twins) | 2 | 0 |
| `execute_builtin` (program predicates among them: `agg_e/2` 68, `up_nodef_*`, `dyn_*`, ... before; none after) | 2,998 | 2,355 |

The new harness on its own (cells, both emit modes): before, 188
aggregate, 40 no-op and 4 bridged-redo calls besides the output; after,
output only (416). The pkg_resolver gates (both lanes, differentials,
corpora, `--bench`) bridged nothing before and after (no probe line).

## 8. SWI-Prolog checks

`tests/test_wam_rust_r6b_meta_on_cells.pl`, modelled on
`test_wam_rust_unknown_procedure.pl` (same driver, machines pinned with
`env -u UW_WAM_CELLS` / `UW_WAM_CELLS=1`, the driver's `engine=` line
checked), compiles the programs in two emit modes (interpreter, functions)
and runs each on SWI-Prolog, the `Value` machine and cells:

* `all3` (SWI = `Value` = cells, 23 programs): dynamic rules over compiled
  predicates; a cut in a rule body; `call/1` opaque to cut in a body;
  bindings; exceptions from a body, also reached on a redo, caught by
  catch/3; dynamic predicates through `call/N` and `maplist`; an unknown
  procedure in a body, and meta-called by `include/3`/`maplist/2`;
  `current_predicate/1` enumerating; `clause/2`'s errors; meta-called
  findall with disjunction, cut (`!` and `call(!)`), a ball, outer
  variables left unbound, nested findalls, an unknown goal, a dynamic goal;
  `aggregate_all/3` in a findall goal; every `aggregate_all` template
  meta-called, also on no answers;
* `value_differs` (SWI = cells, the `Value` machine's existence_error
  pinned, 16 programs): `findall/4` (body and meta-called); `bagof/3` and
  `setof/3` grouped by one and two witnesses, with `^`, empty, sorted and
  deduplicated, variant witnesses, in a disjunction backtracked into for
  every group, after a cut, over a dynamic predicate, throwing; meta-called
  `forall/2` true, false, stopping at the first counterexample, throwing;
* `machines` (`Value` = cells, not oracled, 7 programs): variable names of
  meta-called answers and the counter after them; the caller context of an
  unknown goal in a meta-called findall, also inside a dynamic rule body
  (SWI names a system predicate); `current_predicate/1`'s errors (SWI
  differs);
* the unknown policy overridden (`UW_WAM_UNKNOWN=warning|fail`): the
  warning text and the failure on both machines;
* `no_user_code_bridged`: with `UW_WAM_CELLS_STATS=1` the cell run's
  bridged names include no ported operation and no program predicate.

Result: 270 / 270 on both machines.

## 9. Gates

"Before" is main `700a736`, "after" each commit; all on this machine.

| gate | before (`700a736`) | `dea5a66` | `0a0bb18` | `ceef6e7` |
| --- | --- | --- | --- | --- |
| `build.sh` | builds, 5 warnings | same | same | same |
| term differential | 2600 / 0 / 0 | 2600 / 0 / 0 | 2600 / 0 / 0 | 2600 / 0 / 0 |
| term corpus | 51/51 | 51/51 | 51/51 | 51/51 |
| `check_value_reference.sh` (term differential, corpus, `--bench` N=40 and N=5000, store differential, store corpus) | all 6 identical | all 6 identical | all 6 identical | all 6 identical |
| store differential (indexed) | 503 / 0 / 0 | 503 / 0 / 0 | 503 / 0 / 0 | 503 / 0 / 0 |
| store corpus | 51/51, identical to term | same | same | same |
| lib tests (`cargo test --release --lib`) | 281 | 281 | 281 | 281 |
| lib tests `--features paranoid` | 285 | 285 | 285 | 285 |
| conformance smoke (`CONFORMANCE_TARGETS=rust`, 23 programs) on `Value` / on cells | 29/29 / 29/29 | 29/29 / 29/29 | 29/29 / 29/29 | 29/29 / 29/29 |
| `test_wam_rust_r6b_meta_on_cells` on `Value` / on cells | (new) | 78 / 78 | 168 / 168 | 270 / 270 |

Harnesses (`swipl -g "run_tests,halt" -t "halt(1)" tests/<f>`), passed /
failed, on the `Value` machine (`env -u UW_WAM_CELLS`) and on cells
(`UW_WAM_CELLS=1`): the same counts before and at each commit, on both
machines:

| harness | passed / failed |
| --- | --- |
| test_wam_rust_unknown_procedure | 290 / 0 |
| test_wam_rust_r4_native_builtins | 64 / 0 |
| test_wam_rust_r5_lowered_cells | 3 / 0 |
| test_wam_rust_bugfix_batch_1 | 328 / 0 |
| test_wam_rust_baseline_fixes | 92 / 0 |
| test_wam_rust_r0a_clause_cps | 90 / 0 |
| test_wam_rust_register_restore | 118 / 0 |
| test_wam_rust_first_arg_dispatch | 217 / 0 |
| test_wam_rust_stream_swi_parity | 9 / 0 |
| test_wam_rust_dynamic_builtins, par_aggregate_exec, builtin_probes, fact_table_callsite_exec, lowered_ite_exec | 1 / 0 each |
| test_wam_rust_cut_semantics | 4 / 0 |
| test_wam_rust_maplist_predsort, lowered_t4, lowered_t5, lowered_dispatch | 2 / 0 each |
| test_wam_rust_lowered_t6 | 3 / 0 |
| test_wam_rust_f11_tail_loop | 6 / 0 |
| test_wam_rust_r1_encoding | 13 / 0 |
| tests/test_wam_target.pl | 34 / 0 |
| test_wam_rust_target | 83 / 5 (pre-existing) |
| test_wam_rust_fact_table_emit | 4 / 2 (pre-existing) |
| test_wam_rust_parallel_aggregate_gate | 6 / 1 (pre-existing) |
| test_wam_rust_boundary_lowering | 4 / 2 (pre-existing) |

The pre-existing failures are the same tests before and after, on both
machines (the lines that name them were compared): the five of
`test_wam_rust_target` (lmdb_mode(none) deps, lmdb_mode(cursor) + heed,
Cargo.toml lmdb crates, the compiled runtime parser bridge, quoted WAM
constant tokens), `value_literals` and `value_literals_compound`,
`project_mode_shared_path_annotated`, `boundary_wrapper_matches_production`
and `wrapper_shortest_distance_matches_closure`, as R6a lists them.

The first version of `dea5a66` failed four `test_wam_rust_unknown_procedure`
tests on cells (§5); the commits above are the fixed ones, and every gate in
this table was run on them.

## 10. Performance

`uw_resolve --bench`, `resolve_ms` (stderr), median of 7, before and after
interleaved on an otherwise idle container:

| N | before (`700a736`) | after (`ceef6e7`) | load_ms before / after |
| ---: | ---: | ---: | ---: |
| 40 | 0.947 ms | 0.833 ms | 0.172 / 0.184 |
| 5000 | 11.763 ms | 10.577 ms | 20.637 / 19.785 |

No regression (the spread: N=5000 before 10.26 to 14.38 ms, after 10.20 to
11.60 ms; the pkg_resolver reaches none of the changed paths). Release
binary 3,910,992 to 3,995,352 bytes.

## 11. For review

* `bagof/3`, `setof/3`, `findall/4`, `forall/2` on the builtin route now
  answer on cells and still raise existence_error on the `Value` machine
  (the harness drivers' default engine): the two machines differ there by
  design. Commit `ceef6e7` holds only that.
* `_C<n>` naming of meta-called answers (§3): kept because it is today's
  output on both machines; the compiled path keeps `_FA<n>`.
* `ImportPolicy::Anchored` can take a stale `VAR` cell in an unwritten slot
  of a block being imported for the anchor's variable (§5). R6b removes the
  trigger it hit; the check (`cell_bridge.rs.mustache`, `var_for`) is
  unchanged. A fix would initialise a block's slots before filling them or
  check the anchor against the session's own allocations.
* `solve` runs the goal in a nested `CellWam::run` (Rust recursion per
  nested aggregate, as the `Value` generators did) and stops a
  first-solution solve by setting `pc = 0` at `COLLECT_PC`.
