# Aggregates: a template or result variable overwritten by a call in the goal

Shared WAM compiler (`wam_target.pl`), all targets. 2026-12-26.

## The fault

An X register does not outlive a call. `findall/3`, `aggregate_all/3` and,
where they are inlined, `bagof/3` and `setof/3` read their template after the
goal, once per solution, and write the result variable after the last one.
Both must be in Y registers when the goal calls a predicate.

`expand_aggregate_goals_for_perm_vars/2` lists the aggregate and then its inner
goals; a variable gets a Y register when it occurs in any goal but the first.
So when the aggregate was the clause's first goal, a variable that was not in
the inner goals kept an X register:

```prolog
p(L)    :- findall(f(X, _), q(X), L).       % the fresh variable
p(H, L) :- findall(f(X, H), q(X), L).       % a head variable
p(H, S) :- aggregate_all(sum(H), q(_), S).
p(L)    :- findall(X, q(X), L).             % L itself, on C
```

The answer then held whatever `q/1` left in that register. Nothing failed.

## The change

The expansion ends with a marker goal that holds the template and the result,
so both count as used after the inner goals. No instruction is new. Code
changes for clauses whose first goal is an aggregate: such a variable is now in
a Y register, and the numbers of later registers shift.

Two runtimes did not expect a Y register there. That was already wrong for an
aggregate in a later goal:

* **Scala**: `EndAggregate` and the final unification used the flat register
  array. A Y register there can hold a callee's value. They now use `getReg`.
* **Elixir**: a result in a Y register was written to the X/A map and so was
  lost, and the caller's Y registers were not restored when the aggregate
  ended. The end of an aggregate now restores the whole snapshot and unifies the
  result with `unify/3`. Before, it overwrote the register: a variable that
  shared with it did not follow, and a bound term that did not match was
  accepted. The groups of `bagof/3` and `setof/3` go the same way, witnesses
  included, and the choice point for the next group holds the state from before
  any group is bound. An aggregate that fails (`bagof` or `max` of nothing)
  takes its frame off the stack, so the next clause is tried. `unify/3` now takes
  the lists and `{:struct, _, _}` values that an aggregate returns.

## Measured

Every query, on main and on this change. `live` is a bare fresh template, a
head variable in a compound and a bare template; `new` a fresh variable in a
compound; `sum` a head variable under `sum/1`. `findall_result` and
`sum_result` ask where the result goes: shared with another variable (alias,
share), no answers (empty), a bound term that matches (bound) or not
(mismatch).

| Target | live, new, sum on main | now | results: wrong on main | wrong now |
|---|---|---|---|---|
| C++, JavaScript | all wrong | right | none | none |
| Rust (both machines) | all wrong | right | findall: bound | the same |
| R (both modes) | all wrong | right but `new` | none | none |
| Go | all wrong | right | sum: bound | the same |
| Python | all wrong | right | sum: empty | the same |
| F# (both modes), Haskell | all wrong | right | findall: bound, mismatch; sum: mismatch | the same |
| Scala | all wrong | right but `sum` | findall: alias, share, bound; sum: all but mismatch | sum: the same |
| C | all wrong | right but `sum` | findall: alias, bound, empty; sum: all but mismatch | sum: the same |
| Elixir | all wrong | `bare` and `sum` right | findall: all; sum: empty, mismatch, share | findall: all but mismatch; sum: empty |
| WAT | wrong or by chance | `sum` right | findall: all but alias; sum: empty, mismatch | the same |

`tests/test_wam_target.pl` checks the compiled code of twelve shapes in both
if-then-else modes: `begin_aggregate` names no X register, and none set before
a call is used after it.

Elixir's grouped results are in `tests/test_wam_elixir_classic_programs.pl`
(`aggregate_groups_all_shapes`): the exact witness and bag of three groups, their
order, both shared with other variables or bound beforehand, and aggregates
without answers. On main all ten shapes that must succeed fail, and one of the
five that must fail succeeds. Each shape is a query of its own; they share one
Elixir process (`tests/elixir_e2e/run_classic_each.exs`).

`tests/test_wam_rust_register_limits.pl`: its template examples relied on the
template's variables being in X registers. Their X registers now come from the
goal.

## Not changed

Older faults, entered in the conformance suite as expected failures of the
queries that they make wrong (`ct_xfail(Target, Program, wrong(Queries))`); the
other queries of the same program must be right:

* C has no `sum`; Scala collects a list for every kind of aggregate.
* R: a variable left unbound inside a compound answer cannot be bound later.
* Go: `sum` into a bound result fails. Python: `sum` of nothing fails.
* F# and Haskell overwrite a bound result. Rust compares it with `==` instead of
  unifying, so `findall(X, G, [Y, 2])` fails.
* Elixir: `findall` over a predicate with several clauses runs the clauses in
  parallel, every one but the first twice (its `_branch` and its `Body_branch`
  function), so it answers `[2, 2, 1]` for `[1, 2]`. With
  `intra_query_parallel(false)` every shape above is right but `empty`: an
  aggregate whose goal has no answer skips the rest of its clause.
  `findall_meta` in `tests/test_wam_elixir_classic_programs.pl` had passed because
  the wrong list overwrote the expected one; it now runs without the fan-out.
* WAT: `findall/3` is not implemented, its result is 0. On main the 0 went to an
  overwritten register, the result stayed unbound, and a check such as `L = [Z]`
  succeeded by chance.
* Kotlin's runtime has no `begin_aggregate`. Clojure, Lua and LLVM have no
  conformance adapter. On Clojure the `sum` shape, run by hand, was wrong and is
  right now; for Lua and LLVM only their own suites were run.
