<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
<!-- Copyright (c) 2026 John William Creighton (s243a) -->

# Rust WAM: unknown procedures raise `existence_error` (D147)

**Date:** 2026-12-13. **Ledger:** D147 in
`docs/proposals/JS_TARGETS_PARITY_PUNCHLIST.md`. **Context:** gap G6 and
phase D-S1 of `docs/proposals/wam_rust_streams_lazy_lists_review.md`; the
owner chose SWI-Prolog's behaviour (`unknown` flag = `error`) as the default.

## 1. Problem

In the Rust WAM target a call to a predicate that nothing defines failed
silently. `( at_end_of_stream -> write(eof) ; write(more) )` printed `more`
(G6), `\+ undefined` succeeded, and `catch/3` never saw an error. SWI-Prolog
raises `error(existence_error(procedure, Name/Arity), context(Caller, _))`.
The only diagnostic was a warning behind `UW_WAM_WARN_UNKNOWN`, because the
runtime could not tell an undefined name from a builtin that merely failed.

## 2. Every silent-failure path and how it is handled

All paths now end in `WamState::unresolved_goal` (or
`unresolved_lowered_call` for lowered code). It fails as before when the
procedure is **known**, and applies the `unknown` policy when it is not.

| path | where (after the change) | before | now |
| --- | --- | --- | --- |
| `Call` by name, no label (after lowered_call, label, retract/clause/current_predicate/assert/read_term, foreign, fact table, dynamic, builtin) | `wam_rust_target.pl` Call arm | `warn_unresolved_goal`, false | `unresolved_goal("call", p)` |
| `Execute` by name, no label (same chain) | Execute arm | warn, false | `unresolved_goal("execute", p)` |
| `BuiltinCall` of a name no builtin family implements (registered in `wam_target.pl:is_builtin_pred/2` with no Rust arm) | BuiltinCall arm | false | `unresolved_goal("builtin_call", op)` when `!is_runtime_builtin(op)` |
| R1 `BuiltinCallR` route FULL (no family names the op) | BuiltinCallR arm | false | as BuiltinCall; routes ARITH..META skip the check (a family names the op, so false is a real failure) |
| meta-call: `call/N`, `catch/3` goal and recovery, `ignore/1`, `maplist`/`include`/`foldl`... element goals (`call_goal_key`, final fallthrough) | `call_goal_key` | false | `unresolved_goal("call", key)` |
| meta-call on a generator machine: `findall/3`, `aggregate_all/3` as builtins, dynamic rule bodies (`meta_call_first`) | `meta_call_methods.rs.mustache` | warn, false | `unresolved_goal`; the ball reaches the generator as `GenStep::Thrown` |
| control constructs inside a meta-called goal: `(C -> T ; E)`, `(A ; B)`, `\+ G`, `(A, B)` | `call_goal_value` | a ball from `C`, `A` or `G` was read as failure: the else branch / right disjunct ran, `\+` succeeded | the ball propagates (checked before the else branch, the right disjunct, the negation) |
| `\+/1` as a builtin (`inline_not(false)`, or reached through builtin dispatch) | meta family `\\+/1` arm | builtin/label tried, else `\+` succeeded; a ball from the goal was ignored | ball propagates; no label and unknown: `existence_error` |
| lowered `call`/`execute` with no label | `wam_rust_lowered_emitter.pl` `emit_one(call/execute)` | `return false` | `return vm.unresolved_lowered_call(Key, Caller)` |
| inline `\+`, `->`, `findall` (compiled by `wam_target.pl`) | no change needed | the inner `Call` failed | the inner `Call` raises; the run loop aborts on a ball |

`wam_target.pl` is unchanged.

### What counts as known

`WamState::procedure_is_known(key)` is true for any of:

- `is_runtime_builtin(key)`: generated at build time from the builtin
  families' own code (every Rust string literal of the form `"Name/Arity"`,
  228 names today) plus `true/0`, `fail/0`, `!/0`, `=/2` and the names the
  Call/Execute arms intercept (`retract/1`, `clause/2`,
  `current_predicate/1`, `assert/1`, `read_term/2`). Over-inclusion can only
  keep a silent failure, never raise a spurious error.
- a WAM label;
- `crate::program_predicate_known(key)`: every predicate the generator was
  given, whatever its class (lowered, native, fact table, ffi kernel, failed
  stub), so a compiled predicate with no WAM label never counts as unknown;
  every `:- dynamic` predicate of the source modules
  (`predicate_property(M:H, dynamic)`, not imported); and the option
  `dynamic_predicates(PIs)`;
- a dynamic predicate touched at run time: a key of `dynamic_db`, or of the
  new `dynamic_known` set, which `assert*`, `retractall/1` and the last
  successful `retract/1` fill (SWI: an emptied dynamic predicate fails, and
  `retractall/1` of an unknown predicate makes it dynamic). `dynamic_known`
  travels with `dynamic_db` in `SideState`;
- a registered foreign predicate (fact sources included).

So a known procedure that fails (a builtin, an empty dynamic predicate, a
predicate with no matching clause) still just fails.

### The error term

`error(existence_error(procedure, Name/Arity), context(Caller, _))`, built
with the runtime's term constructors as `raise_iso_error` does. `Caller` is
the predicate whose code holds the failing call (the entry label with the
largest pc not above it), or the lowered predicate for a lowered call. SWI
uses the same shape; its `Caller` can differ: it names the frame left after
last-call optimisation (`p :- foo.` called from `catch/3` reports
`context(system:catch/3, _)`) and `system:call/N`, `system:catch/3`,
`'$bags':findall_loop/4` for meta-calls, while the Rust runtime always names
the predicate holding the call. Uncaught, the driver's ball is shaped the same;
SWI's message for it is `Unknown procedure: Name/Arity`, which
`WamState::unknown_procedure_message()` reproduces for drivers that report
an uncaught ball (the runtime has no top level that prints uncaught errors;
`run()` returns false with the ball in `thrown_ball`).

## 3. Opt-out (SWI's `unknown` flag)

- Generator option `unknown(error | warning | fail)`; default `error`. Without
  the option, the generating process's `unknown` flag is used when it is
  `fail` or `warning` (`set_prolog_flag(unknown, fail)` in `user`; SWI keeps a
  module-local flag where `M:current_prolog_flag/2` does not show it, so a
  module-local setting is not seen).
- Emitted as `crate::UNKNOWN_PROCEDURE_FLAG`; `UW_WAM_UNKNOWN=error|warning|fail`
  overrides it at run time.
- `fail`: the old silent failure (`UW_WAM_WARN_UNKNOWN` still prints its
  diagnostic). `warning`: prints SWI's text `Warning: Unknown procedure:
  Name/Arity` to stderr and fails.
- `:- dynamic` declarations in the source are honoured (see above), as is
  `dynamic_predicates(PIs)` for predicates created only at run time.

## 4. Behaviour changes to note

- A builtin that `wam_target.pl` registers but this runtime does not
  implement now raises `existence_error(procedure, PI)` instead of failing:
  `at_end_of_stream/0,1`, `b_getval/2`, `b_setval/2`, `close/1`,
  `get_char/1,2`, `get_code/1,2`, `nb_getval/2`, `nb_setval/2`,
  `nl_to_stream/1`, `open/3`, `peek_char/1,2`, `put_char/2`, `put_code/2`,
  `random_member/2`, `random_permutation/2`, `read_line_to_string/2`,
  `read_string/5`, `with_output_to/2`, `write_to_stream/2`. G6 is no longer a
  wrong answer; it stays blocked in `tests/test_wam_rust_stream_swi_parity.pl`
  (the reason text now says it raises).
- A predicate defined in the source module but not passed to the generator is
  unknown to the Rust program and raises.
- Not changed: `call(1)` (SWI `type_error(callable, 1)`) and `call(_)` (SWI
  `instantiation_error`) still fail; a lowered call of a known label-less
  builtin or dynamic predicate still returns false (pre-existing lowered-tier
  defect); the `\+/1` builtin arm does not consult the dynamic database
  (pre-existing).

## 5. Tests

New `tests/test_wam_rust_unknown_procedure.pl` (pattern of
`tests/test_wam_rust_baseline_fixes.pl`): 22 programs compiled once per mode
and compared with SWI-Prolog running the same clauses (stdout, success, and
the uncaught ball's formal term): direct call and tail call (uncaught),
`catch/3` with the ISO term, the context names the caller, `call/1`,
`call/3`, `\+ unknown` (uncaught, caught, meta-called), `(unknown -> a ; b)`
(uncaught, caught, meta-called), `findall/3` over an unknown goal (inline,
in a conjunction, meta-called), an error through a callee chain, a callee that
is lowered in functions mode, a `:- dynamic` predicate with no clauses (direct
and meta-called), a dynamic predicate emptied by `retract/1` and one created
by `retractall/1`, and known predicates that fail (builtin, `call/3` of a
builtin, a compiled predicate, a meta-called compiled predicate).

| check | modes | before (base `aa0cd30`) | after |
| --- | --- | --- | --- |
| `matches_swi` (22 programs) | interpreter, functions | 17 of 22 diverge per mode (the 5 dynamic/known-fail programs match) | 22/22 per mode |
| `optout_matches_swi_unknown_fail` (22, built with `unknown(fail)`, SWI with `unknown=fail`) | interpreter, functions | 22/22 (the old behaviour) | 22/22 |
| `uncaught_ball_shape` (4 uncaught programs) | interpreter, functions | 4/4 fail (no ball) | 4/4 |
| `context_names_caller` | interpreter, functions | fail | pass |
| `env_override_fail` (`UW_WAM_UNKNOWN=fail`) | interpreter, functions | pass (silent) | pass |
| `env_override_warning` | interpreter, functions | fail | pass |
| total | | 56 pass / 46 fail | 102/102 |

## 6. Gates

Base = `aa0cd30` (origin/main at branch time), built and run the same way in
a separate worktree.

- `rust/build.sh` ok; `run_differential_rust.sh` **2600 / 0 / 0**;
  `run_corpus_rust.sh` **51/51**; `rust_store/build.sh` ok;
  `run_differential_rust_store.sh` **503 / 0 / 0**; `run_corpus_rust_store.sh`
  **51/51**, IDENTICAL to the term corpus.
- **Byte identity:** the four output JSONLs (term differential, term corpus,
  store differential, store corpus) are `cmp`-identical to base.
- The resolvers never reach the new path: running both binaries with
  `UW_WAM_UNKNOWN=warning UW_WAM_WARN_UNKNOWN=1` over the differential cases
  and the corpus prints no warning at all (no unknown procedure, and no known
  goal failing by name either). `resolver.pl` / `resolver_store.pl`
  unmodified; regenerated crates not committed.
- Generated term-lane crate `cargo test --release --lib`: 273/273.
- Harnesses (base → after): baseline-fixes 92/92 → 92/92, R0a 90/90 → 90/90,
  register-restore 118/118 → 118/118, first-arg 217/217 → 217/217, R1 13/13 →
  13/13, bug-fix batch 1 254/254 → 254/254, stream parity 9 pass / 12 blocked
  → the same (G6's blocked reason updated), new unknown-procedure harness
  102/102.
- Rust WAM plunit sweep (`tests/test_wam_rust_*.pl`, one process per file):
  the same per-file exit codes and failing tests as base, except
  - `test_wam_rust_par_aggregate.pl`: base failed its timing test
    `expensive_parallel_is_faster` under load, it passed here (nothing it runs
    is changed);
  - two tests that relied on silent failure, fixed with the opt-out (the
    error is not weakened):
    `test_wam_rust_maplist_predsort.pl` `warn_unknown_builtin` checks the
    `UW_WAM_WARN_UNKNOWN` diagnostic for `totally_missing_pred/1`, which now
    raises by default; it runs with `UW_WAM_UNKNOWN=fail`.
    `test_wam_rust_builtin_probes.pl` probe `b07`:
    `b07_e(none) :- \+ bagof(X, (bd(X), X > 9), X)` reaches the runtime as
    `call bagof/3` (bagof/setof are inlined only as clause-body goals; no
    runtime builtin, see D142), which used to fail silently and so happened to
    match SWI (empty bag); it now raises `existence_error(procedure,
    bagof/3)`, so that probe runs with `UW_WAM_UNKNOWN=fail` until bagof/3 is a
    runtime builtin.
  The pre-existing base failures (crates that do not compile in
  `bidirectional_e2e`, `builtin_parity`, `runtime`, `target`, lmdb and
  foreign-dispatch projects, ...) are unchanged.
- CI rust conformance smoke (`CONFORMANCE_TARGETS=rust
  CONFORMANCE_PROGRAMS=member,builtins`): rc=0, output identical to base.
