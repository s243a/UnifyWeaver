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

Two runtimes read or wrote those registers without looking whether they are Y
registers. That was already wrong for an aggregate in a later goal:

* **Scala**: `EndAggregate` and the final unification used the flat register
  array. A Y register there can hold a callee's value. They now use `getReg`.
* **Elixir**: a result in a Y register was written to the X/A map and so was
  lost, and the caller's Y registers were not restored when the aggregate
  ended. `bind_aggregate_result/4` now does both, also for the later groups of
  `bagof/3` and `setof/3`.

## Measured

Conformance programs `findall_live` (a bare fresh template, a head variable in
a compound and a bare template), `findall_live_new` (a fresh variable in a
compound template) and `findall_live_sum`:

| Target | before | after |
|---|---|---|
| Rust, Go, Python, JavaScript, C++, F# (both modes), Haskell | all wrong | all right |
| Scala | all wrong | all right but `sum` (older gap) |
| C | all wrong | all right but `sum` (older gap) |
| R (both modes) | all wrong | all right but `new` (older gap) |
| Elixir | all wrong | `sum` right (older gap in the others) |
| WAT | `head` answers `wrong` | older gap in `findall_live` |

`tests/test_wam_target.pl` checks the compiled code of twelve shapes in both
if-then-else modes: `begin_aggregate` names no X register, and none set before
a call is used after it.

## Not changed

* C has no `sum`; Scala collects a list for every kind of aggregate.
* R: a variable left unbound inside a compound answer cannot be bound later.
* Elixir and WAT: a `findall/3` answer list does not unify with a written list.
  On WAT the conjunction of the shapes answers true although each one alone
  answers false, so a `true` there proves nothing.
* Kotlin's runtime has no `begin_aggregate`. Clojure, Lua and LLVM have no
  conformance adapter. On Clojure the `sum` shape, run by hand, was wrong and is
  right now; for Lua and LLVM only their own suites were run.
