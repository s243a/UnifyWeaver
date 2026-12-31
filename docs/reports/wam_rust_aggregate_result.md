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

All four unify, with `unify_result` on each machine. It differs from `unify` in two ways:

- Two floats must be the same float, as in SWI-Prolog. `unify` takes floats that are less
  than 2.2e-16 apart for equal, so `[1.0e-17]` would match `[0.0]`. The comparison did not.
- When the result does not match, what was bound by then is undone at once. The machine
  backtracks after it, but a query with no choice point left to go back to would keep a part
  of the result in the caller's variables.

`findall/3` and `aggregate_all/3` that are called as goals unified their result already.

## Checks

- `tests/test_wam_rust_aggregate_result.pl` (new, in CI): 65 queries, compiled plain and
  with `parallel_aggregates(true)`, on both machines. What each query writes and whether it
  succeeds are compared with SWI-Prolog. A mismatch is also tried under `\+`, `ignore/1`,
  `once/1` and `findall/3` and with an alternative after it, and by calling a predicate by its
  label, to see that its argument stays unbound. On main, 126 of the 265 checks
  failed.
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
- `unify` itself, so `X = 1.0e-17, X = 0.0` still succeeds on Rust, and so does the same
  mismatch with a `findall/3` or `aggregate_all/3` that is called as a goal.
- The heap-cell machine stops with `heap read above H` when `ignore/1` calls a goal that
  binds a part of its argument in vain after another goal left a choice point, as in
  `c(L) :- k(_), L = [_, 8|_].` with `L = [_, 7|_], ignore(c(L))`. No aggregate is needed.
