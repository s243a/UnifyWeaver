# The result of an aggregate on the Rust WAM target

    p(1). p(2). p(3).
    q(L) :- findall(X, p(X), L).

    ?- q([1|Rest]).          % Rest = [2, 3]

This failed on Rust. So did `q([X, Y, Z])`, and the same goals with `bagof/3`, `setof/3`
and the `bag`, `set` and other forms of `aggregate_all/3`. A result that was an unbound
variable was right.

## The fault

When an aggregate closes, its result goes to the result register. An unbound variable was
bound to it, and anything else was compared with it. A list with variables in it is not
equal to the list of answers, so the goal failed instead of giving those variables their
values. The comparison stood in four places: where an aggregate closes and in
`ParAggregate`, on the Value machine and on the heap-cell machine.

## The fix

All four unify. When the result does not match, the aggregate fails and the machine
backtracks, which undoes what the unification had bound by then.

`findall/3` and `aggregate_all/3` that are called as goals unified their result already.

## Checks

- `tests/test_wam_rust_aggregate_result.pl` (new, in CI): 43 queries, compiled plain and
  with `parallel_aggregates(true)`, on both machines. What each query writes and whether it
  succeeds are compared with SWI-Prolog. On the commit before, 98 of the 172 runs were
  wrong.
- Conformance program `findall_partly` (new, all 12 queries in CI) on every target. The
  `bound` query of `findall_result`, an expected failure on Rust, is right.

## Left as they are

- With `parallel_aggregates(true)`, which is off by default, a predicate that is nothing
  but a parallel aggregate becomes a native function, and compiled code cannot call it.
  Two answers of a `ParAggregate` share their variables. Neither depends on the result.
  Both are pinned in the test.
- `findall_partly` shows the same kind of fault on F# and Haskell, where the result
  overwrites a term that is there already, and on C++, where a result that does not match
  ends the query instead of trying the next clause. They are expected failures there.
- Kotlin has no aggregates and is not in the CI lists.
