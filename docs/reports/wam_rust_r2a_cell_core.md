<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
<!-- Copyright (c) 2026 John William Creighton (s243a) -->

# Rust WAM: the heap-cell core, built alongside the `Value` runtime (R2a, D148)

**Date:** 2026-12-13. **Ledger:** D148 in
`docs/proposals/JS_TARGETS_PARITY_PUNCHLIST.md`. **Design:**
`docs/proposals/wam_rust_heap_cell_rewrite_design.md` (§3, §5, §6, §7, §9,
§11, Appendix A). **Branch:** the long-lived rewrite branch
(`wam-rust-heap-cells`), cut from main `aa0cd30`, after R−1a–R−1e (D130–D134),
R0a/R0b (D135/D136), G0 (D137) and R1 (D139).

**What:** the first milestone of phase R2. The heap-cell machine core is
emitted into every generated Rust WAM crate as new modules, next to today's
runtime. Nothing in the runtime calls it: the step arms, builtins, regions
and shims still run on `Value`. Only tests use it. So every program prints
exactly what it printed before, and the core is model-tested against
today's algorithms before R2b moves the step arms onto it.

**Result:** generated-crate `cargo test --release --lib` passes 334 tests
(273 existing + 61 new) in the default build and 338 (4 more,
paranoid-only) with `--features paranoid`; the cell tests also pass with
`--no-default-features` (the pre-intern `String` names). The term
differential (2600 / 0 / 0) and the corpus (51/51) are green, and their
JSONL outputs are `cmp`-identical to the pre-change build.

## 1. Files

| file (generated crate) | template | lines | what |
| --- | --- | ---: | --- |
| `src/cell.rs` | `cell.rs.mustache` | 743 | `Cell`, tags, `UNINIT`/`ABSENT`/`POISON`, atom interning, `FunctorId`, `Boxed`, `ConstArena`, `VarKind`/`VarName`, today's `functor_of`/`is_cons_functor` |
| `src/cell_machine.rs` | `cell_machine.rs.mustache` | 2283 | `CellMachine`: heap, boxes, trail, CPs and scopes with generations, HB/EB, environments, ITE levels, term operations, cursors, views, builders, snapshot/adopt/fork |
| `src/cell_bridge.rs` | `cell_bridge.rs.mustache` | 420 | child module `cell_machine::bridge`: `to_value`, import sessions, `Detached`, export, the four import policies |
| `src/cell_machine_tests.rs` | `cell_machine_tests.rs.mustache` | 1281 | `#[cfg(test)]` child of `cell_machine`: obligation model, environments, ITE, redo retention, attempt sites, detached terms, paranoid |
| `src/cell_ref_tests.rs` | `cell_ref_tests.rs.mustache` | 695 | `#[cfg(test)]` child of `state`: reference-model tests against today's `Value` algorithms |

`write_wam_rust_project/3` writes them (`write_rust_cell_core_files/3` in
`src/unifyweaver/targets/wam_rust_target.pl`), `lib.rs` declares
`pub mod cell; pub mod cell_machine;`, and the `paranoid` Cargo feature is
declared in every crate's `[features]` table. The two test files are child
modules through `#[path]`, so they see private items: the machine tests
reach `cell_machine`'s private fields, and the reference tests call
`state`'s private reference algorithms (`terms_identical`,
`variant_terms`, `copy_term_walk`, `variables_from_term`). The reference-test
module is declared only when the runtime is emitted (`include_runtime`).
Generators that assemble their own `lib.rs` (the effective-distance
benchmark) are unaffected.

## 2. What is implemented

### 2.1 Cells (§3.1, §3.3, §3.4)

- `Cell(u64)`, low 3 bits the tag: `REF`, `VAR`, `ATOM`, `INT` (61-bit,
  canonical), `STR`, `LIS`, `FUN`, `BOX`. `BOX` payload `(index << 1) |
  arena`: arena 1 is the program's immutable `ConstArena` (`Arc<[Boxed]>`,
  shared by every machine built with it), arena 0 the machine's boxes,
  truncated on rollback.
- `VAR` payload `(n << 4) | kind`: kinds 0–9 are `_V _H _L _F _C _RP _M _MB
  _EC _SE`, kind 15 any other text with `n` the atom id. `VarName::parse`
  accepts a generated name only in canonical form (prefix, digits, no
  leading zero); `text()` renders into a stack buffer. `fresh_var(kind)`
  keeps each kind's pre/post-increment convention.
- Atoms: under `intern` the atom id **is** today's `Sym` id
  (`crate::value::intern`), so ids follow the same first-sight rule and one
  id means one atom on every machine; without `intern` a private interner
  with the same rule.
- `UNINIT` and `ABSENT` are `REF`s to two reserved addresses (register and
  Y-slot sentinels); `POISON` is a `FUN` cell no functor can have.

### 2.2 Heap, trail and rollback obligations (§5, Appendix A)

- `heap: Vec<Cell>` with an explicit top `h` (the `Vec` is a high-water
  mark), a base segment (`seal_base`, `reset_query` sets `H = base`), boxes
  likewise (`boxes_base`).
- Trail entries `{ loc: u32, old: Cell }`; `loc` is a heap address or an
  env-slot index with bit 31. A heap bind trails only below HB, a Y write
  only below EB. Undo restores heap entries below H, and an env entry only
  if its slot is below the target obligation's `e_top` (otherwise counted
  as a dead skip).
- Two stacks: `cps` (each CP has `gen`, `alt`, `h`, `tr`, `boxes`, `e`,
  `e_top`, `cp`, `b0`, a saved-register range, a retained-cell range,
  `levels`, `kind`) and `scopes` (`h`, `tr`, `boxes`, `e_top`, `cp_gen`,
  `ExecSnap`, `serial`, `policy`). `next_gen` numbers CPs; every boundary
  (scope `cp_gen`, B0, `pending_b0`, ITE levels, the floor) is a generation.
- `derive()` after every transition: HB = max of the two stacks' top `h`,
  EB = max of the top `e_top`s (I1 makes that O(1)).
- Transitions: `push_cp`, `push_cp_retained`, `retry_me_else`, `trust`,
  `backtrack` (undo, truncate H/boxes/env, restore registers, E, CP, B0,
  clear pending state, `pc = alt`; `var_counter` untouched; refuses a CP
  below the floor), `backtrack_pop` (builtin redo: rewind, pop, derive),
  `cut_to(g)`/`cut` (remove `gen >= g`, never a scope), `open_scope`,
  `rewind` (reusable; removes `gen >= cp_gen`; I2 asserted), `close`,
  `rewind_close`, `push_cp_keep`, `push_cp_from`.
- `Scope` is a non-`Clone` token; `rewind`/`close` check L1 (`assert!`,
  also in release); a token dropped without `close` panics in debug and
  paranoid builds.
- `ScopePolicy`: which registers are captured (`RegSave`), which parts of
  the snapshot `rewind` and `close` restore (`R_REGS`, `R_ENV`, `R_CP`,
  `R_PC`, `R_B0`, `R_PENDING`, `R_FLOOR`, `R_VARCTR`, `R_COMMIT`), and
  `set_floor`, `set_b0`, `keep_heap`, `trail_all`, `check_outer_env`.
  Predefined: `TRIAL`, `CLAUSE`, `LOWERED_DISPATCH`, `CALL_GOAL_ONCE`,
  `CATCH`, `PREDSORT_ORDER`, `SEMI_FALLBACK`, `REGION`, `LOWERED_ITE`,
  `LOWERED_ITE_EMULATION`, `ATTEMPT`, one per row of the §6.3 table (with
  R−1a's floors and R−1e's cut opacity, which have landed).
- Registers: 200 A/X cells, a dirty mask, `RegSave::{None, Args(n), Dirty,
  Live(mask)}`; restore clears the dirty slots to `UNINIT` and writes the
  saved ones (today's `restore_ax_regs`).
- ITE levels: `get_level(id, before_try)` (shape 1 parks
  `(id, next_gen)` for the guard push, shape 2 attaches it to the top CP),
  `cut_to_level(id)` (nearest CP from the top, latest entry first; not found
  is a counted no-op), `cut_ite`.

### 2.3 Environments (§6)

- `estack: Vec<Cell>`, frame `[prev_e, cp, b0, n_y, y0 ..]` (R−1d's B0 in
  the frame). `allocate` places a frame at `max(end of frame E, EB)`;
  `deallocate` restores E, CP and B0; slots start `ABSENT`.
- `set_y` trails a write into a protected frame (`slot < EB`) with the
  slot's exact old content; `set_y_untrailed` exists for the `LoweredIte`
  emulation and is counted.
- A scope whose policy restores E on close first removes its CPs, then
  prunes env-slot entries above its trail top for slots at or above its
  `e_top` (counted), then restores E and truncates the stack.

### 2.4 Term operations (§7.1, §7.2, §7.5)

- `deref` (an unbound variable gives the `REF` of its `VAR`), `read(addr)`
  (an unbound argument reads as a `REF` to its slot), `bind` (conditional
  trail; bind-event capture for `unify_capture`).
- `unify`: iterative, left-to-right depth-first, first-to-second binding,
  absolute float epsilon, Integer vs Float fails, Bool only with Bool.
- `compare_std`: the compatibility comparator: classes var < number <
  atom/Bool < compound; numbers as `f64` with NaN Equal and Float before
  Integer on a tie; atoms and Bools by text; `STR` by arity, name text,
  arguments; `LIS` vs `STR` of arity n≠2 by `2.cmp(n)`, arity 2 Equal for a
  proper list and `"[|]"` vs the name for a partial one.
- `identical`, `variant` (bijection, exact floats), `copy_fresh` (`_C<n>`
  pre-increment, first-occurrence order), `term_vars`, `unify_capture`.
- `StrRef`, `ListCursor` (with an optional `stop` count) and
  `list_next -> Elem | End | Tail`, `View` with an `ArgView` bulk borrow,
  `mk_int`, `mk_float`, `mk_bool`, `mk_atom`, `mk_str` (a cons functor
  builds a `LIS`), `mk_cons`, `mk_list`, `fresh_var`, `new_var_named`.

### 2.5 Boundary (§7.3, §9)

- `to_value(c)` gives exactly what today's `deref_heap` gives: bare
  functor names, proper lists as `Value::List`, a partial list as nested
  `"[|]/2"` structures (today's `rebuild_partial`), variables as
  `Value::Unbound(name)`.
- `import(policy) -> ImportSession`: one name→cell map for everything
  imported through the session. `cell(&Value)` normalises functor names
  with today's `functor_of` and turns every cons spelling into `LIS`;
  `detached(&Detached)` imports all roots. Policies `Anchored` (anchor
  honoured only on the same machine, below H, on an unbound `VAR` with
  exactly that name), `PreserveName`, `Fresh(kind)`, `ByName`.
  `unify_value` and `unify_values` go through one session.
- `export(&[Cell]) -> Detached`: shared variable indices across roots,
  names, anchors. `Detached::root_value` is the `vm.call` copy-out.
- `LiveVar { machine, addr, epoch }`, `live_var`, `begin_bridge_call`,
  `check_live`. The epoch moves whenever H is lowered.
- `snapshot`/`adopt` (same id, scope records and serials kept; `adopt`
  checks the scope stacks match) and `fork` (fresh id, no CPs or scopes,
  B0 = floor = `next_gen`, no pending state, HB = EB = 0).

### 2.6 The `paranoid` feature (§11.3)

Trail every bind and slot write (HB and EB thresholds pinned to
`u32::MAX`; placement still uses the derived EB); check every retained cell
of a builtin CP against §5.6 at resume; assert L1, L3 and I2; tag env-slot
entries with the owning frame's allocation serial and check it on undo;
copy `estack[..e_top]` when a `check_outer_env` scope opens and assert it
unchanged at close; count boundary-crossing cuts; write `POISON` over
truncated heap cells and assert on reading one or reading above H.

## 3. Tests

All in-template, run by `cargo test --release --lib` on the generated
pkg_resolver crate.

| group | tests | what |
| --- | ---: | --- |
| `cell::cell_unit_tests` | 4 | tags, INT range, sentinels, name parse/render for all ten kinds and non-canonical text, functor normalisation |
| obligation model (`cell_machine::tests`) | 6 | Appendix A counterexamples 1–3 and the three-clause fallback; a depth-boundary model that must break I2 on counterexample 3; conditional trailing skips young bindings; **random walks**: 60 × 1500 steps of alloc, bind, push CP, trust, cut, backtrack, open, rewind, close, `rewind_close`, `push_cp_from`, allocate, deallocate, Y writes, register writes, on the production machine and a trail-everything machine, comparing heap, env stack, registers, CPs, HB, EB and control after every step, plus a snapshot oracle (every backtrack and rewind restores the obligation's exact heap and live env stack), I1 and "no CP above H" (7.5 K rollbacks, 14 K binds) |
| environments and snapshots | 9 | §6.2's Y first written in a failed condition reads `ABSENT` again; allocate never overwrites a protected frame; deallocate restores CP/B0; abandoned environments (predsort comparator with an ITE, second call reusing the frame, outer rewind; pruned count = nested Y writes); abandoned frame skipped on undo; T4 clause snapshot restores E, CP, B0, `var_counter`, clears temporaries; CP backtrack and trial rewind keep the counter, region decline restores it; `call_goal_once` restores E on success and commits; the floor |
| ITE levels, registers | 5 | both shapes, nested and recursive activations, not-found count, pending state cleared; arity-only clause CP and dirty/live guard saves |
| redo and attempts | 5 | redo data with boxed float and BigInt across a backtrack (paranoid retention check); pop-before-resume HB; scope-before-candidate fact attempt; the capture–bind–push hazard shown; two CPs from one snapshot (order and tops) |
| snapshot/fork, detached | 10 | adopt keeps the scope token valid; fork identity and control; findall over outer unbound variables; findall creating fresh variables (stale anchors rejected); catch/throw with inner and outer variables; rethrow through two catch frames; assert then call with shared variables; the dynamic-rule template exported before binding (and the wrong order losing `b`); par fork results by name; `vm.call` output with unbound variables |
| identity, cursors, views, misc | 9 | `unifiable(f(X),f(Y),S)` capture; `term_variables` and `numbervars` bind the input's own variables; cursor reads elements at step time, survives a nested scope rewind, partial tails and bounded spines; views; live-handle validation; base segment and constant boxes across resets and a fork; L1 panic; trail-all scope |
| paranoid only | 4 | poisoned read, unclosed scope, invalid retained cell, boundary-crossing count |
| **reference model** (`state::cell_ref_tests`) | 13 | random terms (tricky atoms, ints around 2^53/2^60/i64 limits, NaN/±inf/−0.0, Bools, nested structures, `"f/N"` and `str(...)` spellings, cons spellings, partial lists) over a pool of variables with random acyclic bindings on both machines: copy-out = `deref_heap` (1.5 K); `compare_std` = `term_compare` = `term_compare_derefed` = `sort_cmp`, `identical` = `terms_identical`, `variant` = `variant_terms` (4 K pairs); `unify` = `unify` incl. every variable's binding afterwards, i.e. bind direction and names, and the state after the trial rewind (4 K); sort and msort with dedup (600 lists, element by element); `copy_fresh` = `copy_term_walk` incl. the counter (2 K); `term_vars` = `variables_from_term` (1.5 K); `Fresh(C)` import = `copy_term_walk`, `PreserveName` and `Anchored` imports (1 K); 27 fixed quirk pairs both ways; float epsilon; msort stability; fresh-name conventions; variable order by text; import sessions |

Counts: default 334 (273 + 61), paranoid 338 (273 + 65), and the 61 cell
tests pass with `--no-default-features`. Mutation checks during development
(HB or EB ignoring scopes, no dead-slot skip, no pruning, reversed bind
direction, the proper-list rule removed, the Float/Integer tie reversed,
exact float unify, each functor-alias rule below removed) each made at
least one test fail.

## 4. Gates

| gate | result |
| --- | --- |
| generated crate `cargo test --release --lib` | 334 passed (default), 338 passed (`--features paranoid`) |
| `bash examples/pkg_resolver/rust/build.sh` | builds |
| `run_differential_rust.sh` | 2600 cases, 0 divergences, 0 crashes; `rust.jsonl` `cmp`-identical to the pre-change build |
| `run_corpus_rust.sh` | 51/51; `rust.jsonl` `cmp`-identical |
| `tests/test_wam_rust_baseline_fixes.pl` | all 92 tests pass |

The regenerated tracked crate under `examples/pkg_resolver/` is not
committed (R3 regenerates it).

## 5. Design deviations and findings

Each choice below takes the safe option; none changes behaviour of the
running runtime.

1. **`FunctorId` is the packed pair** `(name << 29) | arity`, not an index
   into a functor table. It is global, canonical and identical on every
   machine by construction, with no table and no lock; arity is limited to
   2^29 − 1.
2. **`DTerm::List(items, tail)`** instead of `Cons(Box<(DTerm, DTerm)>)`:
   a long list then neither recurses on drop nor on import.
3. **No `Value::Var(LiveVar)` variant yet.** Adding a variant to `Value`
   now would touch every exhaustive match in the live runtime, which this
   milestone must not change. `LiveVar` and its validation exist; a bridge
   session that copies a live term out by name (`value_of`, `alias`)
   resolves those names back to the same cells on import. R2b decides
   whether bridged builtins need the variant.
4. **Two EB values.** The design's single EB is both the protection extent
   (where `allocate` may place a frame, what a new obligation records as
   `e_top`) and the slot-trail threshold. Under always-trail (paranoid, the
   naive model machine, `trail_all` scopes) these differ: the threshold is
   `u32::MAX`, the extent must stay derived. The machine keeps `eb`
   (extent) and `eb_trail`/`hb_trail` (thresholds).
5. **Close always undoes `set_floor`/`set_b0`**, and so does
   `push_cp_from`: a scope that raised the floor or B0 for its goal
   restores them when it ends, whatever its restore bits say.
6. **`push_cp_keep` then `push_cp_from`**: the conversion check ("no CP
   pushed inside the scope survives") counts the CPs `push_cp_keep` made
   from the same scope; a rewind resets that count.
7. **Paranoid "no env entry below `e_top` at prune"** is not asserted in
   general (a scope may legitimately write its own frame); the
   `check_outer_env` copy check of `CALL_GOAL_ONCE` covers the nested-run
   case the design cares about.
8. **Today's comparisons have more functor-name quirks than §7.2 lists**,
   found by the reference tests and reproduced exactly:
   - `unify` and `terms_identical` treat two structures as the same functor
     when both names are cons spellings (`is_cons_functor`: `[|]`, `.`, with
     any `/N`) at **any** equal arity: `'.'(a) = '[|]'(a)` succeeds and is
     `==`; `compare/3` and `=@=` still see two names.
   - `term_compare` and `terms_identical` compare `display_functor_name` of
     the already-normalised name, which strips a second `str(...)`/`/N`
     layer: `'f/2/2'(a,b)` (normalised once to `'f/2'(a,b)`) compares Equal
     to and is `==` to `f(a,b)`, but does not unify with it and is not a
     variant of it. The cell import normalises once and the comparator and
     identity apply `functor_of` again on a name mismatch.
   - **Residual:** for such names (a `/N` or `str(...)` layer left after one
     normalisation) today's printed name is path dependent: a binding made
     by `unify` stores a `deref_shallow`-normalised value that `deref_heap`
     normalises again. The cell representation normalises once at import.
     The random generator leaves these names out; the direct-path answers
     are pinned by fixed cases. No resolver functor has such a name.
   - A float that is NaN **or infinite** never unifies with itself
     (`(inf - inf).abs() < EPSILON` is false), and `X == X` is false when
     `X` contains a NaN. So "the same compound unifies with / is identical
     to itself" is only a valid shortcut while no such float exists; the
     machine keeps a flag (`nan_seen`, set when such a float is boxed or is
     a program constant) and takes the shortcut only without it. `variant`
     never shortcuts (its bijection state makes it unsound).
   - Today's list/list `unify` compares lengths before binding anything;
     the cell `unify` binds element by element and fails at the end. Only
     partial bindings after a failure differ, and every failure path rolls
     them back (a trial scope or a backtrack).
9. **`to_value` of `[]` is the atom `[]`**, where today some paths return
   an empty `Value::List`. Both print `[]` (as G0 found); the reference
   tests compare with that aliasing.
10. **Copy-in is recursive per compound** (iterative over list spines),
    not G0's block-reserving work-stack import. R3 replaces it with the
    measured iterative form when the shims move.
11. The `Scope` drop check runs in debug and paranoid builds only (the
    lib tests run `--release`).

Open questions carried to R2b/R2 measurement (§16), unchanged: trail
entries keep the old cell (8 bytes more than address-only); CP generations
are `u64`; constant boxes use the arena bit.

## 6. What remains for R2b (wiring the step arms onto the core)

- Put a `CellMachine` (or its fields) inside `WamState` and move the step
  arms: `get_*`/`put_*`/`unify_*`/`set_*` with the S register and a mode
  flag (no `UnifyCtx`/`WriteCtx`), `allocate`/`deallocate`/`call`/
  `execute`/`proceed`, the choice instructions (`TryMeElsePc*` with
  `RegSave::Args`, `TryMeElseItePc` with the dirty or live set, `Retry*`,
  `Trust*`), `GetLevel`/`CutTo`/`CutIte`, B0 and `pending_b0`, `backtrack`
  and `run`, switch tables keyed by cells/`FunctorId`.
- Pre-encoded constants through a `ConstArena` built at load (R1 left
  `Value` constants in `Instruction`).
- Every builtin through the bridge (`reg_value`, an import session per
  call, `unify_values`), a `BuiltinResult` with redo data under §5.6, and
  each of today's rollback sites mapped onto its `ScopePolicy` (the §6.3
  table): `call_goal_once`, `catch/3`, `\+`, `predsort_order`, trial
  unifications, fact/dynamic/foreign attempts (scope before candidate,
  `push_cp_from`, `push_cp_keep` for `dynamic_call_attempt`), aggregates
  with `Detached` accumulators, `thrown_ball` as a `Detached`.
- The lowered emitter's ~12 `WamState` calls and the region P2 snapshots
  on scopes (`CLAUSE`, `LOWERED_DISPATCH`, `LOWERED_ITE`, `REGION`).
- Then R3: `vm.call` copy-in/out, shims, fact sources, `par_aggregate`
  forks, the parser machine, the hybrid wrappers, and the regenerated
  tracked crate; the differential can run on the cell machine only after
  R2b + R3.
