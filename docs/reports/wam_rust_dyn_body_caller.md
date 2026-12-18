<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
<!-- Copyright (c) 2026 John William Creighton (s243a) -->

# Rust WAM: the caller named by an unknown goal in a dynamic rule body (D154)

**Date:** 2026-12-18. **Ledger:** D154 of
`docs/proposals/JS_TARGETS_PARITY_PUNCHLIST.md`.
**What:** a follow-up to D147 on the heap-cell machine (commit 2b7871c).
Both machines raise `error(existence_error(procedure, Name/Arity),
context(Caller, _))` for a call to an undefined procedure. When that call is
a goal of a **dynamic rule body** (a clause added with `assert*/1`, run by
name), the cell machine named the wrong `Caller`.

## 1. The problem

```prolog
up_ctx_dyn_body :-
    assertz((up_drc(X) :- up_nodef_r(X))),
    catch(up_drc_caller, error(existence_error(procedure, _), context(C, _)),
          ( C = CN/CA -> write(ctx(CN, CA)) ; write(ctx_other) )),
    nl.
up_drc_caller :- up_drc(1), true.
```

| machine | output |
|---|---|
| `Value` (`WamState`) | `ctx(up_drc_caller,0)` |
| cells (`UW_WAM_CELLS=1`, `CellWam`), before | `ctx(up_nested_b,1)` |

The same on a redo that reaches a rule clause (`up_drd(1)` and then
`up_drd(X) :- up_nodef_s(X)`, called as `up_drd(Y), Y > 1`).

On the `Value` machine a rule body is solved by a body generator on a copy of
the calling machine, whose pc stays at the call of the dynamic predicate (at
its continuation on a redo of a later clause), so `predicate_at_pc` names the
predicate holding that call. On cells a rule body runs at the body sentinel
pc (`BODY_PC`, near `u32::MAX`), which belongs to no predicate;
`CellWam::unresolved_goal` looked the caller up with
`WamState::predicate_at_pc_in(&self.labels, self.m.pc)`, so it got whichever
label sorts last before the sentinel (in the test program, `up_nested_b/1`).

## 2. The fix (`templates/targets/rust_wam/cell_wam.rs.mustache` only)

The idea is the one of an earlier, unmerged port of D147 to cells, applied to
main's code:

- **The body frame has a second slot.** `enter_body(body, cut_gen, cont,
  site)` allocates two permanent variables: Y0 is the body continuation as
  before, Y1 holds `site` as an integer, the pc whose predicate is the body's
  caller.
- **`dyn_call` takes `site` and `redo_site`.** The first clause's body gets
  `site`; the `Redo::DynCall` choice point keeps `redo_site`, and a redo
  passes it as both (later clauses of that redo, and their redos, keep it).
- **The sites.** `call_named` passes the pc of the call as `site` and its
  continuation `cont` as `redo_site` (the `Value` machine's body generator
  runs at the call's pc, its redo at the continuation). The meta-call path
  (`call_goal_key`: `call/N`, `\+`, `ignore/1`, ...) passes the meta-call's
  pc for both.
- **`caller_pc_at(pc)`.** At a body sentinel pc it returns the current body
  frame's Y1; elsewhere `pc` itself. `unresolved_goal` names
  `predicate_at_pc_in(&self.labels, self.caller_pc_at(self.m.pc))`.
- **Nested bodies.** Both sites go through `caller_pc_at` too, so a rule body
  that calls another dynamic rule passes its own caller down (its pc and its
  continuation are sentinels): the inner body names the predicate holding the
  outer call, as on the `Value` machine, where the inner body generator runs
  on a copy of the outer one's machine. Pinned by `ctx_dyn_body_nested`.

No other behaviour changes: Y1 is read only when an unknown procedure raises
under the `error` policy. `wam_rust_target.pl` and `wam_target.pl` are
unchanged.

## 3. Tests (`tests/test_wam_rust_unknown_procedure.pl`)

Every check now runs on both machines: `up_machine(value, [])` and
`up_machine(cells, ['UW_WAM_CELLS'='1'])` (the variable makes
`WamState::run` delegate to `CellWam`). All of main's checks are kept. New
programs:

- **SWI-compared** (8; interpreter and functions modes, and the
  `unknown(fail)` opt-out builds): an unknown element goal in `maplist/2`,
  `include/3`, `foldl/4`, `ignore/1`; a meta-called `aggregate_all/3`; a rule
  body calling an unknown goal (`dyn_body`), reached on a redo
  (`dyn_body_redo`), and `( C -> T ; \+ C )` in a rule body
  (`dyn_body_ite`).
- **Machine-vs-machine** (5 from the earlier port plus 1 new; SWI names a
  different frame or lacks the builtin, so the machines are compared with
  each other in `machines_agree`, and the caller is pinned in
  `machines_name_caller`): `ctx_dyn_body`, `ctx_dyn_body_redo`,
  `ctx_dyn_body_nested` (new), `ctx_meta` (`call/1`), `ctx_lowered` (a
  lowered predicate), `ctx_builtin_unimpl` (`nb_getval/2`).

**Before the fix** (new harness, old template): 281 passed, 6 failed, all on
cells and all the rule-body caller:

```
MACHINE DIVERGENCE [interpreter] ctx_dyn_body
  value: 'ctx(up_drc_caller,0)' true
  cells: 'ctx(up_nested_b,1)' true
MACHINE DIVERGENCE [interpreter] ctx_dyn_body_redo
  value: 'ctx(up_drd_caller,0)' true
  cells: 'ctx(up_nested_b,1)' true
(the same two in functions mode)
test machines_name_caller [interpreter, cells]: failed
test machines_name_caller [functions, cells]: failed
```

With the final harness (`ctx_dyn_body_nested` included) on the old template:
282 passed, 8 failed (the two above plus `ctx_dyn_body_nested`, cells
`ctx(up_nested_b,1)` against `ctx(up_dno_caller,0)`, in both modes). With the
sites taken as the raw call pc and continuation (no `caller_pc_at` on them),
only `ctx_dyn_body_nested` still fails (4 checks: 286/290).

**After:** 290/290, also with `UW_WAM_CELLS=1` set for the whole harness
(the `value` runs are then cells too).

## 4. Gates

Harness rows give the run on Value and the run with `UW_WAM_CELLS=1`; the
pkg_resolver gates were run on this change only.

| gate | origin/main | this change |
|---|---|---|
| term differential (`run_differential_rust.sh`, cells default) | — | 2600 cases, 0 divergences, 0 crashes |
| same with `UW_WAM_VALUE=1`, `cmp` of `rust.jsonl` | — | identical |
| `run_corpus_rust.sh` | — | 51/51 |
| store differential | — | 503 cases, 0 divergences, 0 crashes |
| store corpus | — | 51/51, identical to the term corpus |
| crate `cargo test --release --lib` | — | 366 passed |
| same, `--features paranoid` | — | 370 passed |
| `test_wam_rust_unknown_procedure.pl`, Value / `UW_WAM_CELLS=1` | 102 / 102 | 290 / 290 |
| `test_wam_rust_r4_native_builtins.pl` | 64 / 64 | 64 / 64 |
| `test_wam_rust_r5_lowered_cells.pl` | 3 / 3 | 3 / 3 |
| `test_wam_rust_bugfix_batch_1.pl` | 328 / 328 | 328 / 328 |
| `test_wam_rust_baseline_fixes.pl` | 92 / 92 | 92 / 92 |
| `test_wam_rust_r0a_clause_cps.pl` | 90 / 90 | 90 / 90 |
| `test_wam_rust_register_restore.pl` | 118 / 118 | 118 / 118 |
| `test_wam_rust_first_arg_dispatch.pl` | 217 / 217 | 217 / 217 |
| `test_wam_rust_stream_swi_parity.pl` | 9 passed, 12 blocked (both) | 9 passed, 12 blocked (both) |
| `test_wam_rust_builtin_probes.pl` | 1 / 1 | 1 / 1 |
| `test_wam_rust_maplist_predsort.pl` | 2 / 2 | 2 / 2 |
| `tests/test_wam_target.pl` | all pass (34 `[PASS]`, both) | all pass (34 `[PASS]`, both) |
| rust conformance smoke (5 programs), Value / cells | 29 (Value) | 29 / 29 |

The generated pkg_resolver crates were rebuilt for the gates and not
committed.
