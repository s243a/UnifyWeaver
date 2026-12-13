<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
<!-- Copyright (c) 2026 John William Creighton (s243a) -->

# Rust WAM: the machine on heap cells, builtins bridged (R2b, D149)

**Date:** 2026-12-13. **Ledger:** D149 in
`docs/proposals/JS_TARGETS_PARITY_PUNCHLIST.md`. **Design:**
`docs/proposals/wam_rust_heap_cell_rewrite_design.md` (§4–§7, §9, §12).
**Builds on:** R2a (D148, `docs/reports/wam_rust_r2a_cell_core.md`), R1
(D139). **Branch:** the long-lived rewrite branch (`wam-rust-heap-cells`).

**What:** the second milestone of phase R2. The WAM machine now runs on the
R2a cell core: every step arm, the choice and cut instructions, backtracking
with floors, aggregates and the meta-call layer execute on cells with their
rollback sites on scopes. Every other builtin (and the dynamic database,
foreign predicates, fact tables, Stage-2 regions and lowered functions)
runs through a bridge on a `WamState` coprocessor. The cell machine is a
separate type, `CellWam`; `WamState` stays the default machine and is the
coprocessor. An environment switch (`UW_WAM_CELLS=1`) sends every top-level
query of an unchanged shim, harness or driver to the cell machine.

**Result:** on cells, the term differential is 2600 / 0 / 0 and its JSONL is
`cmp`-identical to the `Value` machine's; the corpus is 51/51 and
`cmp`-identical; the store differential is 503 / 0 / 0 and `cmp`-identical,
the store corpus 51/51; the paranoid build's differential is
`cmp`-identical too, with no assertion and zero `CutTo` not-found and
boundary-crossing events. The harnesses pass unchanged on cells (table in
§5).
Generated-crate lib tests: 338 default, 342 `--features paranoid`.

## 1. Files and shape

| file (generated crate) | template | lines | what |
| --- | --- | ---: | --- |
| `src/cell_wam.rs` | `cell_wam.rs.mustache` | 2.8 K | `CellWam`: constant table, step arms, run/backtrack, meta-call layer, bridge, the top-level switch |
| `src/cell_wam_tests.rs` | `cell_wam_tests.rs.mustache` | 1.6 K | `#[cfg(test)]` child: sixty queries compiled by `write_wam_rust_project/3`, run on both machines |
| `src/cell_machine.rs` | (R2a) | +100 | write-mode helpers (`alloc_fun`, `alloc_cons`, `put_arg`, `init_var_at`, `next_var_name`), checked Y access (`y_opt`, `set_y_opt`), small accessors |
| `src/state.rs` | `state.rs.mustache`, generator | +30 | `WamState::bridge_reset`; `run()` delegates a fresh top-level query when `UW_WAM_CELLS` is set |

`cell_wam` is a child module of `state` (declared through `#[path]` next to
R2a's `cell_ref_tests`, emitted with the runtime), so the bridge reaches the
coprocessor's private fields and methods (`resume_builtin`, `bindings`,
`trail`, `choice_points`, the dynamic-DB routes) without widening
`WamState`'s public API.

**Why a separate type, not fields inside `WamState`** (design §12 R2 puts
the core into `WamState`). `WamState`'s 150 builtin arms, the dynamic
database, the regions and the lowered tier are written against its `Value`
fields. Replacing those fields would have meant porting all of them in this
milestone. Instead the cell machine is complete for control and terms, and
uses an unmodified `WamState` as the bridge coprocessor. The task allowed
keeping the old machine compiled during the transition; this keeps it whole
and keeps every existing test meaningful. R6 renames `CellWam` to `WamState`
when the `Value` machine is retired.

## 2. What moved (native on cells)

### 2.1 Registers, constants, read/write mode (design §4, §6.5)

- Registers are the core's `[Cell; 200]`; R1 `Reg` operands keep today's two
  accessor families exactly: *flat* (`get_reg_raw_r`/`set_reg_r`: a Y operand
  is out of range) and *routed* (`get_reg_r`/`put_reg_r`: Y in the current
  frame, `ABSENT` reads as none, a stored `UNINIT` is returned).
- **`CodeCells`**, built once per program at load (cached by the program's
  `Arc`): instruction constants pre-encoded as cells (atoms and small
  integers immediate; Float, BigInt and Bool in the program's constant-box
  arena, arena bit 1); compound constants (rare) imported at use;
  `get/put_structure` functors as `FunctorId` by each instruction's arity
  rule, with the cons case marked; per-`allocate` frame size (the largest Y
  operand before the next `allocate`: `Allocate` has no operand); per
  `begin_aggregate` the continuation PC and result register; ITE level ids;
  switch tables keyed by cells and by `FunctorId` with labels resolved.
- The **S register** and a mode flag replace `UnifyCtx`/`WriteCtx`. Write
  mode allocates the block (`alloc_fun`/`alloc_cons`) and fills it in place
  (`put_arg`, `init_var_at` for `_H<n>` variables). The shared compiler
  emits a nested `get_structure`/`put_structure` *in place*, before the
  outer structure's remaining arguments (`f(X, g(X,Y), [Y|Z], Z)`), which
  today's context *stack* supports; the cell machine keeps a small stack of
  suspended `(S, end, mode)` for it (deviation 3).

### 2.2 Step arms

All of them: `get_constant/variable/value`, `get_structure`, `get_list`,
`unify_variable/value/constant`, `put_constant/variable/value`,
`put_structure` (with the M139/M140 bind-through for X/Y placeholders),
`put_list`, `set_variable/value/constant`, `load_register_constant`, the
fused `Arg`, `Cons`, `NotMember`, `ListLengthLt`, the category-ancestor
kernels (`BaseCategoryAncestor[Bind]`, `RecurseCategoryAncestor[Pc]`,
`ReturnAdd1`), `allocate`/`deallocate` (B0 saved in the frame, R−1d),
`call`/`execute` by PC and by name (today's route order: lowered/region,
label, dynamic routes, foreign, fact table, dynamic call, builtin),
`proceed`, `jump`, `get_level`/`cut_to`/`cut_ite` (levels by generation,
both shapes), the core builtins (`true`, `fail`, `!`, `=`) inline, every
choice instruction (`TryMeElse[Pc][Args]`, `TryMeElseItePc`,
`RetryMeElse[Pc]`, `TrustMe`, `Try`/`Retry`/`Trust[Pc]`) with
`RegSave::Args(n)` for R0a clause CPs (`Dirty` while
`clause_cp_full_save`) and `Dirty` otherwise, `pending_b0` by generation,
the four `switch_on_constant*` forms, `switch_on_structure[Pc]`, and
`enter_indexed_clause`.

### 2.3 Backtracking (§5.5, §5.6)

`CellWam::backtrack` resumes the top CP at or above the floor (L3). Clause
and guard CPs stay (`retry`/`trust` manage them); every redo kind (bridged
builtin, aggregate frame) is popped before its redo runs
(`backtrack_pop`, pop-before-resume), and an exhausted redo falls through to
the next CP. Redo records are kept by CP generation and dropped lazily when
a cut removed their CP. `var_counter` is never restored by a CP.

### 2.4 Aggregates (§9.2, R−1b)

`begin_aggregate` pushes an `Aggregate` CP (dirty save), parks the
enclosing frame's accumulator in its redo record and raises B0 above the
frame. `end_aggregate` exports the value to a `Detached` and backtracks.
Finalisation imports all solutions through one `Anchored` session (outer
variables come back as themselves), builds the list, sorts and dedups with
`compare_std` (setof/set), or reduces (count, sum, max, min with today's
mixed Integer/Float rules), then binds the result register's variable
(the slot is left alone, §6.2 item 2).

### 2.5 The meta-call layer (§6.3)

`call_goal_value`, `call_goal_once`, `call_goal_key` and the meta builtins
`call/1..8`, `ignore/1`, `\+/1`, `throw/1`, `catch/3`, `maplist/2..5`,
`include/3`, `exclude/3`, `partition/4`, `foldl/4,5` and `predsort/3` run
natively; their sites are in the table in §3. `throw/1` exports the ball to
a `Detached` immediately; `catch/3` rewinds, imports it `Anchored`, unifies
the catcher in a trial scope, and rethrows the same `Detached` on mismatch.

### 2.6 The lowered emitter's rollback sites in the scope protocol

`wam_rust_lowered_emitter.pl` now emits its three rollback sites in the
protocol of design §5.3 / §8 instead of free snapshots: a T4 predicate
opens one clause scope (`lo_scope_open`), rewinds it before each later
clause (`lo_scope_rewind`), closes it when a clause succeeds
(`lo_scope_close`) and rewinds-and-closes it after the last failure
(`lo_scope_rewind_close`); an F11 loop does the same per iteration (the
recursive clause closes it before `continue`); a lowered if-then-else
condition runs inside `lo_ite_open` and is closed when it succeeds or
rewound-and-closed (`lowered_ite_rollback`) before the else branch. On
`WamState` the tokens (`LoClauseScope`, `LoIteScope`, `#[must_use]`) hold
today's snapshots, so the emitted code behaves exactly as before (the
lowered harnesses pass unchanged, §5). The cell implementation is R5's.

## 3. Rollback sites and their `ScopePolicy`

"Native" sites run on the cell core. "Bridged" sites run inside the
coprocessor; on the cell side each bridged call is one `ATTEMPT` scope
opened **before** the call (scope before candidate, §5.6): failure
`rewind_close`s it; success imports the bindings and then either `close`s
it or converts it into the coprocessor's CPs, the older ones with
`push_cp_keep` and the youngest with `push_cp_from`, all from the pre-call
snapshot. A coprocessor builtin that pushes its redo CP and then fails on
its first candidate (`member/2` on a non-matching head) is converted the
same way and fails into it.

| today's site | R2b | policy / mechanism |
| --- | --- | --- |
| clause `try_me_else`/`retry`/`trust`, `Try`/`Retry`/`Trust`, `enter_indexed_clause` | native | CP `Clause`, `RegSave::Args(n)` (R0a) or `Dirty`; `pending_b0` = the CP's generation |
| ITE guard (`TryMeElseItePc`, `L_ite_else_*`), `get_level`/`cut_to`/`cut_ite` | native | CP `IteGuard`, `Dirty`; levels `(LevelId, gen)` on the guard, nearest-match cut |
| `backtrack` (clause, guard) | native | `CellMachine::backtrack`; floor (L3) |
| builtin redo CPs (`member`, `between`, `select`, `nth0/1`, `atom_concat`, `indexed_atom_fact2`, `clause`, `retract`, `current_predicate`) | bridged | `ATTEMPT` + `push_cp_from`; redo pops before resume and re-enters the coprocessor's `resume_builtin` with the call's session map |
| `fact_table_attempt`, `apply_first_compatible_foreign_result` | bridged | `ATTEMPT` + `push_cp_from` |
| `dynamic_call_attempt` (later-clause CP + rule-body CP from one snapshot), `dynamic_rule_body_attempt` | bridged | `ATTEMPT` + `push_cp_keep` (older) + `push_cp_from` (younger) |
| `dynamic_clause_attempt`, `dynamic_retract_attempt`, `current_predicate_attempt` | bridged | `ATTEMPT` + `push_cp_from` |
| dynamic body solver (`BodyGen` with the suspended generator), `meta_call_methods` (`solve_all_copies`: `findall/3`, `aggregate_all/3` called as goals) | bridged | the solver runs on coprocessor clones inside the bridged call's `ATTEMPT` scope; a suspended body is resumed through the bridged redo |
| builtin trial unifications (`builtin_unify_member`, `copy_term/2`, `sort/4`, ...), `unifiable/3` | bridged | inside the coprocessor; the cell side is one `ATTEMPT` call |
| aggregate frame (`begin_aggregate`) | native | CP `Aggregate`, `Dirty`; accumulators `Vec<Detached>` per frame |
| `ParAggregate` | bridged | the coprocessor's `par_collect_labels`; result imported |
| `call_goal_once` | native | `CALL_GOAL_ONCE` (B0 and floor = entry generation; close removes the goal's CPs, prunes env-slot entries of dropped frames, restores E) |
| `call_goal_once_full_save` | native | same, with `clause_cp_full_save` |
| `call_goal_value` `(C -> T ; E)` | native | `TRIAL` around `call_goal_once(C)` |
| `call_goal_value` structural `;` | native | `SEMI_FALLBACK` (rewind restores E) |
| `call_goal_value` `\+` | native | `TRIAL` around `call_goal_once` |
| `call_goal_key` nested run | native | halt sentinel cp = 0, pc/cp restored; runs inside the caller's scope |
| `call/N` | native | `call_goal_once` |
| `ignore/1` | native | `TRIAL` around `call_goal_once` |
| `\+/1` as a builtin (`naf_succeed`) | native | `TRIAL` around `call_goal_once` (member/2 fast path kept) |
| `catch/3` goal / ball / recovery | native | `CATCH`; catcher unify in `TRIAL`; recovery in `FLOOR_ONLY` (new: `TRIAL` + `set_floor`) |
| `thrown_ball` | native | `Detached`, exported at `throw/1` (and from a coprocessor ball) |
| `maplist/2..5` | native | `call_goal_once` per element |
| `include/3`, `exclude/3`, `partition/4` | native | `TRIAL` per element around `call_goal_once_full_save` |
| `foldl/4,5` | native | `call_goal_once_full_save` per element |
| `predsort/3` comparator | native | `PREDSORT_ORDER` (registers restored on both paths) |
| `lo_clause_snapshot`/`lo_restore_clause` (T4, F11), `lowered_dispatch`, lowered ITE | bridged; emitted in the scope protocol | the emitter now emits `lo_scope_open` once, `lo_scope_rewind` before each later clause, `lo_scope_close` on success, `lo_scope_rewind_close` after the last failure (T4 and each F11 iteration), and `lo_ite_open` / `lo_ite_close` / `lo_ite_rewind_close` around an ITE condition (§2.6); on `WamState` these are today's snapshots exactly. Lowered functions run on the coprocessor (`lowered_call`): one `ATTEMPT` per lowered call, a decline `rewind_close`s it |
| region P2 snapshot / `region_decline` (9 dispatchers) | bridged | as lowered calls; the coprocessor's own decline restores its `var_counter`, which the bridge copies back |
| `Arg` trial unify | native | no scope: a failure backtracks |
| `reset_query` | native | `CellMachine::reset_query` |
| `read_term` parser machine | bridged | the coprocessor's separate parser machine |

`ScopePolicy` rows used natively in R2b: `TRIAL`, `SEMI_FALLBACK`,
`CALL_GOAL_ONCE`, `CATCH`, `PREDSORT_ORDER`, `ATTEMPT` (every bridged
call) and the new `FLOOR_ONLY`. `CLAUSE`, `LOWERED_DISPATCH`, `REGION`,
`LOWERED_ITE` and `LOWERED_ITE_EMULATION` are not used yet: their sites run
on the coprocessor until R5.

## 4. The bridge and the `Value::Var(LiveVar)` decision (R2a §5 item 3)

A bridged call copies A1..A<n> out with `to_value` and records every
unbound variable's name and `REF` in a session map; the coprocessor runs
the builtin unchanged; the bindings it made to those names are imported in
its trail order through one `ByName` import session preloaded with the map
(so the names resolve to the same cells, and a name the builtin minted
from the shared counter becomes a cell carrying exactly that name); the
fresh-name counter is copied back. A redo record keeps the session map; its
`REF`s were below the scope's `h`, so they are valid after the rollback to
that CP (§5.6).

**Decision: no `Value::Var(LiveVar)` variant.** Inside one bridged call a
name is the variable's identity, as it is today, and the session map turns
names back into the same cells; nothing that outlives a call keeps a live
`Value`: aggregate accumulators and `thrown_ball` are `Detached`, a bridged
redo keeps its session map (cells, under §5.6), and a `Value` ball from the
coprocessor is imported and detached at once. So no bridged path needs a
live handle in a `Value`, and adding the variant would touch every
exhaustive `Value` match for no gain. `LiveVar` and `check_live` stay for
R3's holders. The one residual: two distinct live variables carrying the
same name (possible only after a `PreserveName`/`ByName` import of an
equal name) are one variable inside a bridged call, as they are today.

The bridge is a deviation in mechanism from §7.3 (deviation 2): the
builtins are not edited to `reg_value`/`unify_values` one by one; the
unchanged implementations run on a coprocessor machine. The boundary
semantics are the same (copy out by name, import through one session,
unify), and the 150 arms keep working with zero edits until R4 ports the
hot ones natively.

## 5. Tests and gates

| check | result |
| --- | --- |
| generated crate `cargo test --release --lib` | 338 passed (334 + 4) |
| `--features paranoid` | 342 passed |
| `--no-default-features --features decorate_sort` | builds and passes |
| `bash examples/pkg_resolver/rust/build.sh` (bins) | builds |
| term differential on cells (`UW_WAM_CELLS=1`, unchanged shim) | 2600 cases, **0 divergences**, 0 crashes; `rust.jsonl` `cmp`-identical to the `Value` machine's |
| corpus on cells | 51/51; `cmp`-identical |
| store differential on cells (`rust_store`, indexed backend, unchanged shim) | 503 cases, 0 divergences, 0 crashes; `cmp`-identical to the `Value` machine's |
| store corpus on cells | 51/51 |
| counters on cells, paranoid build (`UW_WAM_CELLS_STATS`) | term differential and term corpus: `cut_to_not_found` 0, `boundary_crossed` 0; bridged CPs: 0 dead, 0 late; store differential: the same |
| term differential on cells, `--features paranoid` | `cmp`-identical; no L1/L3/I2, retained-cell, poison or env-owner assertion |
| `tests/test_wam_rust_baseline_fixes.pl` | 92/92 on `Value`, 92/92 on cells |
| `tests/test_wam_rust_r0a_clause_cps.pl` | 90/90, 90/90 |
| `tests/test_wam_rust_register_restore.pl` | 118/118, 118/118 |
| `tests/test_wam_rust_first_arg_dispatch.pl` | 217/217, 217/217 |
| `tests/test_wam_rust_r1_encoding.pl` | 13/13, 13/13 (generator checks; no query run) |
| `tests/test_wam_rust_bugfix_batch_1.pl` | 254/254, 254/254 |
| `tests/test_wam_rust_unknown_procedure.pl` | not on this branch (D147 is in flight on main) |
| lowered harnesses after the emitter change (§2.6): `lowered_t4` 2, `f11_tail_loop` 6, `lowered_ite_exec` 1, `lowered_dispatch` 2, `lowered_t5` 2, `lowered_t6` 3, `cut_semantics` 4 | all pass on `Value` and on cells |

The harness drivers build in debug, so every `pcheck` (L1 scope order,
I2, heap reads above H, Y bounds) is on for them.

**`cell_wam_tests.rs`**: sixty queries (lists, `nrev`, member/between/
atom_concat redo inside and outside `findall`, a builtin's first candidate
failing, nested and failing aggregates, bagof/setof, ITE in and out of
aggregates, cut in an aggregate, `\+`, `catch`/`throw` from a nested call
and from a conjunction, `predsort`, `maplist`, include/exclude/partition,
`foldl`, `call/N`, `copy_term`, `length` with fresh variables, `=..`,
`sort/4`, `keysort`, `nth0/1`, `sum_list`, `atomic_list_concat`, ...)
compiled by `write_wam_rust_project/3` in interpreter mode (so the
production encodings: PC-resolved control, R0a argument saves, builtin
routes, levels, aggregates, switch tables) run on a `WamState` and a
`CellWam` with equal printed answers, variable names included, and no
scope left open. One query pins a `Value`-machine defect with SWI-Prolog's
answer (deviation 7).

**How the differential runs on cells.** `WamState::run` (generated)
delegates a *fresh* top-level query (no frame, CP or trail entry yet) to
`cell_wam::run_on_cells` when `UW_WAM_CELLS` is set and no cell machine is
running in the process: the registers are imported into the base segment
through one `ByName` session, the cell machine runs from the same pc and
cp, and the answer comes back as bindings of the imported variables'
names, the registers copied out, pc, cp, the counter and a thrown ball.
The shims, harness drivers and the bench driver are unchanged. Off by
default, so every program behaves as before. This is a preview of R3's
boundary, not its design (no base-segment reuse, no `vm.call` API); it is
what made the numbers above possible in R2b.

## 6. Design deviations and findings

1. **`CellWam` is a separate type** (§1), and the `Value` machine is its
   bridge coprocessor. The cell machine is opt-in (`CellWam::new`,
   `UW_WAM_CELLS`).
2. **Bridge by coprocessor**, not per-builtin edits (§4).
3. **A stack of suspended structure contexts** next to the S register: the
   shared compiler emits nested `get_structure`/`put_structure` in place.
   Removing it needs a compiler change (emit nested arguments after the
   outer structure, as the standard WAM does).
4. **Frame size from the code**: `Allocate` carries no size, so the
   constant table records, per `allocate`, the largest Y operand before the
   next `allocate`. R1's check (a Y operand implies an `Allocate`) makes
   that sufficient; a Y access outside the frame reads as absent.
5. **`switch_on_structure` dispatches on any `STR`** in A1. Today it
   dispatched only when the register held a `Value::Str` directly (a
   boundary term), not a heap `Ref` (a term built by `put_structure`). The
   dispatch is equivalent to the try chain by the compiler's table
   contract; the difference shows only in an instruction trace.
6. **`\+/1` called as a builtin** solves its goal with `call_goal_once`
   inside a trial scope, with the floor. Today's general path ran an
   unfloored nested run (a failing goal could resume the caller's CPs from
   inside it) and passed a conjunction to the builtin table, so
   `\+ (A, B)` through that path always succeeded. An atom goal still
   fails, as today. The compiler inlines `\+`, so the path is reached only
   by `call(\+ G)`-like meta-calls of the builtin.
7. **A `Value`-machine defect** the cell machine does not have:
   `put_list` parks `Integer(heap.len())` in its target register and
   `set_heap_or_list` finds the register again by scanning all of them for
   that integer; when another register holds the same constant (A1 = 0 for
   `sort(0, @>=, [1,3,2,3], R)` at heap length 0) the scan writes the list
   into the wrong register and `sort/4` fails. Cells write the list cell
   directly (§6.5); `cell_wam_tests` pins SWI's answer.
8. **Level ids**: `get_level Yn` / `cut_to Yn` use `n`; any other name gets
   an id from 0x8000 up (none are emitted).
9. **Bridged CP conversion assumes pre-call snapshots.** Every coprocessor
   CP push site today snapshots the state before its candidate (counter
   `late_cps`, 0 on every run).

## 7. Open issues

- **Dynamic-body cut on a redo.** A cut found in a dynamic rule body on a
  *later* body solution prunes the later-clause CP on the coprocessor's
  stack today; bridged, that CP is a cell CP the coprocessor cannot see.
  The first solution's cut is unaffected (the coprocessor then pushes no
  later-clause CP). Native dynamic calls (R3/R4) remove the gap.
- **Delegated top-level runs leave no CPs in the `WamState`.** A driver
  that calls `vm.backtrack(); vm.run()` for more answers after a delegated
  run gets none. Failure-driven drivers, the shims and the harnesses are
  unaffected. R3's `vm.call` replaces the switch.
- **The lowered tier and the regions run on the coprocessor.** Their
  snapshot sites are inside one bridged call each (correct, and the
  differential exercises the nine regions). The emitter already emits the
  scope protocol (§2.6), so R5's port of the lowered tier is an
  implementation of `lo_scope_*`/`lo_ite_*` on `CellWam` as `CLAUSE` and
  `LOWERED_ITE` scopes plus the data accessors (`get_reg`, `put_reg`,
  `head_constant`, `match_reg_atom`, `unify`, `step`, `run`, the floor and
  fresh variables) on cells, with the emitted functions generic over the
  two machines; `lowered_dispatch` becomes a `LOWERED_DISPATCH` scope and
  the region P2 snapshot a `REGION` scope (or the regions stay on a tested
  compatibility path).
- **Bridge cost.** A bridged builtin copies its arguments out and the
  bindings back: catalog-sized lists for the sort family. The cell machine
  is not yet a performance claim; R4 ports the hot builtins.
- **ParAggregate** workers are coprocessor clones (`WamState`), not cell
  forks (§9.4); R3.
- **The bridge is heavy.** On the term differential the cell machine
  makes 530 K bridged calls for 8.6 M steps (every non-core builtin,
  including `==`, `is/2` and the comparisons, crosses it), and 271 K
  bridged redo CPs (`member/2`, `between/3`). R4's native ports remove most
  of them.

## 8. What remains for R3

- The boundary proper: `vm.call` copy-in into a base segment kept across
  resolves when the catalog is unchanged, copy-out to `Detached`, both
  shims on it (replacing the `UW_WAM_CELLS` switch), the bench driver and
  benchmark read-backs (`_N`, `Hops`), and `tests/fixtures/
  wam_rust_dynamic_builtins.rs`.
- Fact sources and kernels delivering cells (`mk_*`, a `ByName` import on
  delivery inside an attempt scope), foreign results, the six hybrid
  wrappers in `rust_target.pl` (temporaries as cells, ground accumulators,
  a floored scope).
- `par_aggregate` workers as `CellMachine::fork`s with `Detached` results.
- Detached holders not yet native: the dynamic database (`Detached` clauses,
  `Fresh(C)` retrieval, the rule-body template `R` exported before binding,
  `PreserveName` re-application), `read_term` through one export/import
  session, the parser's operator table across `reset_query`.
- Then the gates on the cell machine as the default: term and store
  differentials, corpora, byte identity of all four JSONLs and the scale
  bench against the frozen build, plunit, CI conformance; the tracked crate
  under `examples/pkg_resolver/` regenerated.
- Carried from here: native dynamic calls (the redo-cut gap above), the
  lowered tier and regions on scopes (R5), the bridge's cost (R4).
