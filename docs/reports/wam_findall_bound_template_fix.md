<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
<!-- Copyright (c) 2026 John William Creighton (s243a) -->

# Shared WAM compiler: aggregate templates keep bindings made outside (D146)

**Date:** 2026-12-13. **Ledger:** D146 in
`docs/proposals/JS_TARGETS_PARITY_PUNCHLIST.md`.
**What:** the "Found, not fixed" item of `wam_rust_bugfix_batch_1.md` §B6.
The shared compiler `src/unifyweaver/targets/wam_target.pl` reinitialised
every variable of an aggregate template before `begin_aggregate`, including
one already bound outside the aggregate. The change is in the shared compiler,
so it changes the WAM text, and the generated code, of every WAM target for
the programs that have this shape. The reference is SWI-Prolog 9.

## Bug

```prolog
xt_bound_var(L) :- X = a, findall(X, member(X, [a, b]), L).
% SWI: L = [a]          WAM targets: L = [a, b]
xt_arg_live(A, L) :- findall(f(g(X), A), member(X, [1, 2]), L).
% SWI (A = z): [f(g(1),z), f(g(2),z)]       WAM targets: [f(g(1),_), f(g(2),_)]
```

WAM text of `xt_bound_var/1` on base (`compile_predicate_to_wam/3`):

```
    put_variable Y2, A1        % X = a: X's first occurrence
    put_constant a, A2
    builtin_call =/2, 2
    put_variable Y2, Y2        % <- X reinitialised: the binding to `a` is lost
    begin_aggregate collect, Y2, Y1
```

The same `put_variable R, R` appeared for a head argument in a compound
template (`xt_arg_live`: `put_variable X2, X2` on the register that
`get_variable X2, A1` had just loaded), for an earlier aggregate's result
used in a template (`xt_count`), and for every `aggregate_all/3` form with a
template (`sum`, `max`, `min`, `bag`, `set`), `bagof/3` and `setof/3` when
inlined (`inline_bagof_setof(true)`, which the Rust, C++, Go, JavaScript,
LLVM and Clojure targets pass by default), and nested
aggregates (an inner template reading a variable bound before the outer
aggregate). `aggregate_all(count, ...)` has no template variable.

**Root cause** (base `aa0cd30`): `compile_aggregate_all/6`, the `var(ValueVar)`
branch (`wam_target.pl:2038`, the `put_variable` at `:2054`), and
`init_template_leaf_vars/4` (`:2233`, the `put_variable` at `:2236`) called
`allocate_var/4` and emitted `put_variable R, R` unconditionally;
`allocate_var/4` returns the existing register of a variable already seen, so
the self-initialisation overwrote it.

**Resolver.** `examples/pkg_resolver/resolver.pl`'s
`virtual_provider_ceilings/4` has this shape (`findall(blocked(P, needs(C),
base_has(BV)), (..., \+ provide_satisfies(VVer, C)), Reasons)` with `C` a head
argument), and `resolver_store.pl`'s `virtual_provider_ceilings_store/4` the
same: on base the generated code reset `C` (`put_variable Y7, Y7`), so
`provide_satisfies/2` saw an unbound constraint and the ceiling list came out
empty. The gate data never reach a non-empty ceiling (no `providers` field in
any SWI or Rust output), so the resolver outputs are byte-identical before and
after; the generated resolver crate differs by that one instruction (and the
label offsets after it). The harness program `ft_ceiling` reproduces the shape:
base gives `[]`, SWI and the fix give two `blocked/3` terms.

## Fix

A template variable is initialised only if it is not already live at the
aggregate's position (`template_var_live/3`): it has a register (`b/2` in the
varmap: a head argument, an earlier goal, an enclosing aggregate's goal, an
earlier leaf of the same template) and its first occurrence was not in a scope
that has been undone since. Both template sites use it
(`compile_aggregate_all/6` and `init_template_leaf_vars/4`).

The undone-scope part is needed: the first version (skip every seen variable)
broke the batch-1 program `agg_assert`, where `X` is first seen inside an
earlier `findall/3` goal (`set_variable Y3` while building the inner
`aggregate_all/3` goal) and then is the template of a second `findall/3`. That
register points into heap that the first aggregate's backtracking has
released, so the second aggregate must still initialise it (SWI: `X` is
unbound there). The compiler now records, per clause
(`b_setval(wam_undone_scope_vars, ...)`, reset in `compile_clauses_to_wam/5`),
the variables first seen in:

- an aggregate's goal, except its result and, for `bagof/3`/`setof/3`, its
  free witnesses (which it binds);
- the condition of `(G -> fail ; true)` (the inlined `\+ G` on
  `ite_use_y_level` targets, and `forall/2`);
- the left arm of `((G, !, fail) ; true)` (the inlined `\+ G` elsewhere).

Such a variable still gets `put_variable R, R` in a later template, as on
base. A template variable of an earlier aggregate is initialised at the outer
level (before `begin_aggregate`), so it stays live; it is unbound after the
aggregate (each iteration's bindings are undone, the property the aggregate
itself needs to collect a second solution), and a later goal can bind it
(`ft_seq_bound`). Nothing else in the emitted code changes: other goals still
treat these variables as before (see "Not changed").

After the fix `xt_bound_var/1` has no `put_variable Y2, Y2`; `xt_arg_live/2`
initialises only `X`; a template whose variables are all new is unchanged.

## Which targets' generated code changes

**WAM text corpus.** Every clause with `findall/3`, `findall/4`, `bagof/3`,
`setof/3` or `aggregate_all/3,4` in its body found in `tests/*wam*.pl`,
`tests/{core,integration,...}/*wam*.pl` (top-level clauses and clauses inside
terms or strings), `examples/benchmark/*wam*.pl` and the two resolvers: 480
predicates, each compiled with default options and with
`inline_bagof_setof(true)` (960 compilations), base vs fix. 87 differ. The
program fixtures among them: the resolvers' `virtual_provider_ceilings/4` and
`virtual_provider_ceilings_store/4`; batch 1's `xt_arg_live`, `xt_bound_var`,
`xt_count`, `xt_bag`, `agg_inline_empty` (and `xt_setof` with inlined
`setof`); R0a's `ra_agg`. The rest are test-harness predicates (`test/1`
bodies and helpers that collect clauses) that no test compiles to WAM. The
extractor skips module-qualified heads; the instrumented run below caught
those (`findall_share_ok/1` of the conformance fixtures: a repeated template
leaf, `V-V`, whose second `put_variable` is now dropped).

**Generated code per target.** `xt_bound_var`, `xt_arg_live`, `xt_count`,
`xt_bag`, `ra_agg`, `virtual_provider_ceilings` and a control program
(`findall(X, member(X, [1,2]), L)`, WAM text unchanged) written through each
target's project writer (JVM: `compile_wam_predicate_to_jvm/5`; Elixir: its
writer with `Pred/Arity-WamText` pairs), base vs fix, ignoring date stamps.
The control program is identical everywhere; the others are in the second
column of the per-target table below.

**Which test suites can see it.** All the `tests/*wam*.pl`,
`tests/core/*wam*.pl` and `tests/integration/*wam*.pl` files of the targets
whose toolchain is here (plus the shared ones) were run with an instrumented
copy of the fix that logs each time `template_var_live/3` succeeds, which is
exactly when the WAM text differs from base. A file that logs nothing compiled
only WAM identical to base, so its result cannot change. The files that logged
something were run on base too and compared (output normalised for paths):

| file | what changes | base | fix |
| --- | --- | --- | --- |
| `test_wam_rust_bugfix_batch_1.pl` (as on base) | xt programs | rc 0 (3 programs pinned as known divergences) | rc 1: `known_divergences_still_present` fails, all 3 now match SWI (better; the updated file removes the pins) |
| `test_wam_rust_r0a_clause_cps.pl` | `ra_agg` | rc 0 | rc 0 |
| `test_wam_c_target.pl` | repeated leaves `pair(X,[X])`, `[X,X]` | rc 0 | rc 0, same output |
| `test_wam_cpp_generator.pl` | `wam_cpp_test_findall_doubled/0`, `..._findall_nested_simple/0`, `..._rule_backtrack_in_body/0` | rc 0 | rc 0, same output (all tests pass; 17 min each, run with a 1 h cap) |
| `test_wam_javascript_builtins.pl` | `findall_share_ok/1` | rc 1 (`findall_share_distinct`, a recorded JS xfail) | rc 1, same output |
| `core/test_wam_llvm_builtin_execution.pl` | SWI's `setof/3` library clause | rc 2 (setof/3 cannot be compiled) | rc 2, same output |
| `core/test_wam_llvm_effective_distance_smoke.pl` | same | rc 1 | rc 1, same output |
| `test_wam_cross_target_conformance.pl`, targets python, javascript, go, rust, c, cpp, all 22 programs, no sampling | `findall_share_ok/1` | rc 0 | rc 0, same messages |

Per target:

| target | generated code changes (corpus programs) | toolchain here | tests before → after |
| --- | --- | --- | --- |
| rust | yes, all 6 | cargo | batch 1 (updated): 28 checks wrong (14 programs × 2 modes) → all pass; R0a, baseline, register-restore, first-arg, R1, stream parity: same (pass); resolver gates pass, outputs byte-identical; other 52 Rust files: code identical (31 pass, 21 fail; 3 of the failing ones re-run on base: same) |
| c | yes, all 6 | gcc | `test_wam_c_target` same (pass); other 17 files code identical (all pass); conformance same |
| cpp | yes, all 6 | g++ | `test_wam_cpp_generator` same (pass); other 27 files code identical (26 pass, `test_wam_cpp_frameless_ite_level.pl` fails); conformance same |
| javascript | yes, all 6 | node | `test_wam_javascript_builtins` same (fails as on base); other 3 files code identical (pass); conformance same |
| python | yes, all 6 | python3 | 8 files code identical (6 pass, 2 fail); conformance same |
| go | yes for `xt_count`, `xt_bag`, `ra_agg`, `virtual_provider_ceilings`; `xt_bound_var`, `xt_arg_live` are lowered natively (not from WAM text), unchanged | go | 28 files code identical (25 pass, 3 fail); conformance same |
| llvm | yes for the 5 it compiles (`ra_agg` needs `setof/3`, which it cannot compile, before and after) | clang, llc | 2 files compile changed WAM, same results as base; other 52 code identical (47 pass, 5 fail) |
| shared (`test_wam_target`, e2e, dict, contract parity, ...) | — | swipl | `test_wam_target` (updated) passes; 32 files code identical (27 pass; 4 `core/` lowering files fail at load, `test_wam_rule_index.pl` hit the 25 min cap) |
| kotlin | yes, all 6 | gradle | 1 file, code identical (fails) |
| jvm | no: the JVM writer fails on aggregates (before and after) | java | 1 file, code identical (pass) |
| circuit | no: `begin_aggregate` is unsupported (`wam_circuit_unsupported`, before and after) | swipl | 3 files code identical (pass); 7 not run (slow SWI-side suites; the target cannot compile an aggregate) |
| elixir | yes, all 6 | missing | not run (CI will run it) |
| fsharp | yes, all 6 | missing (dotnet) | 18 SWI-side files ran, code identical; the rest not run (CI) |
| haskell | yes for the 2 it generates (`xt_bound_var`, `ra_agg`; the other 4 fail on `_XT<N>` before and after) | missing | 3 SWI-side files code identical; the rest not run (CI) |
| scala | as haskell | missing | not run (CI) |
| wat | yes for the 2 it generates (`xt_bound_var`, `ra_agg`; the other 4 fail to generate before and after) | missing (wat2wasm) | not run (CI) |
| ilasm | yes, all 6 | missing | 1 file code identical; 2 not run (CI) |
| r | yes, all 6 | missing (Rscript) | 1 file code identical; 11 not run (CI) |
| lua | yes, all 6 | missing | not run (CI) |
| clojure | yes, all 6 | missing (nbb) | not run (CI) |

## Tests

- `tests/test_wam_rust_bugfix_batch_1.pl`: the three known divergences
  (`xt_arg_live`, `xt_bound_var`, `xt_count`) are now SWI-compared and the
  pins removed (`bb_known_divergence/3` has no clauses). New item `FT`, 20
  programs: a head argument as template (bound and unbound call), a head
  argument in a compound template after a user-predicate call, the resolver's
  ceiling shape, `aggregate_all` `sum`/`max`/`min`/`bag`/`set` and `count`
  with a bound variable, `bagof/3` and `setof/3`, a nested aggregate reading
  an outer-bound and a pre-bound variable, a variable reused by sequential
  aggregates with and without a binding in between, variables first seen in
  an earlier aggregate's goal, a `\+` and a `forall/2`, a binding made in an
  if-then-else or a disjunction, a repeated leaf. Base: 11 of the 20 wrong in
  both modes (plus the 3 xt programs); the other 9 are guards that base
  already gets right. Fix: all 80 programs × 2 modes match SWI, lowered
  entries as before (aggregates are dropped by the lowered emitter, so FT
  lowered entries are not checked).
- `tests/test_wam_target.pl`: `test_wam_aggregate_bound_template_not_reinitialised`
  checks the WAM text: no self-`put_variable` before `begin_aggregate` for a
  variable bound by `X = a`; for a head argument in a compound template, one
  initialisation (the new variable), not on the head argument's register; two
  for a template of two new variables. Base: FAIL; fix: PASS.

## Gates (fix)

Term differential 2600/0/0; term corpus 51/51; store differential 503/0/0;
store corpus 51/51 + IDENTICAL to term. **Byte identity:** the four JSONLs
(`rust/.diff_out/rust.jsonl`, `rust/.corpus_out/rust.jsonl`,
`rust_store/.diff_out/rust.jsonl`, `rust_store/.corpus_out/rust_store.jsonl`)
are `cmp`-identical to base. Harnesses: baseline fixes, R0a clause CPs,
register restore, first-arg dispatch, R1 encoding, bug-fix batch 1: pass. Core
suite of `AGENTS.md`: pass. resolver.pl/resolver_store.pl UNMODIFIED;
regenerated crates not committed.

## Not changed

- A variable first seen in an undone scope (an aggregate's goal, a negation,
  a failed if-then-else condition) and used by a later ordinary goal is still
  compiled as `put_value` of its stale register. This is the compiler's
  general model of first occurrences; only aggregate templates relied on the
  old reinitialisation, and they still get it.
- If-then-else and disjunction keep their varmap rule (`Vf` = the first
  branch's); a variable bound in one branch only is not treated specially.
- Go's native (non-WAM) lowering of `xt_bound_var`/`xt_arg_live` is not
  touched; whether it has the same defect was not checked.
