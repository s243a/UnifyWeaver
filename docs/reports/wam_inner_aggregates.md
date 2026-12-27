# Aggregates inside a branch or another aggregate

`( aggregate_all(count, G, N), N > 0 -> ... ; ... )` took the else branch
whatever the count was, on every WAM target but Rust.

## The faults

**1. A call instead of code.** `aggregate_all/3`, `bagof/3` and `setof/3` are
compiled in line, but only as goals of the clause body itself. In a condition, a
branch, a disjunction, `\+`, `once/1`, `forall/2` or the goal of another
aggregate they became a call to a predicate of that name. Few runtimes have one,
so the call failed (or crashed on Elixir) and the program took the wrong branch.
`findall/3` was compiled in line there already.

**2. Expressions.** `aggregate_all(sum(X * 2), G, S)` collected the term `X * 2`
and added it up as if it were a number: no target gave the right sum, also as a
goal of the clause body. The same holds for `max/1` and `min/1`.

## The fix

In `wam_target.pl`:

- `inline_inner_aggregate/1`: the three are now compiled in line in those
  places too.
- `evaluated_aggregate/2`: a compound expression is evaluated for each answer,
  as the last goal of the aggregate:

      aggregate_all(sum(X * 2), G, S)
      becomes  aggregate_all(sum(V), (G, V is X * 2), S)

Some goals keep the call, because the code in line would not do the same:

| Goal | Why |
|---|---|
| `aggregate_all(max(X, W), G, M)`, `min(X, W)` and other templates | the instructions have no such kind |
| a cut in `G` | it is local to `G`; in line it would cut the clause |
| `G`, or a goal in it, is a variable | known only at run time |
| `bagof/3` and `setof/3` with free variables, on Rust | the code in line has no groups there, the called one has (`inline_inner_groups(false)`) |

In the runtimes, for `aggregate_all/3` in any place, found by the same tests:

| Target | What was wrong |
|---|---|
| C++, JavaScript | `max/1` and `min/1` of no answers gave `[]`; they fail now |
| F#, Haskell | `max/1` and `min/1` gave the list of all answers; F# `set/1` was not sorted |
| Go | a sum, max or min of integers was a float, so it did not equal the integer |
| Python | `bag/1` and `set/1` failed, and so did `sum/1` of no answers |

A clause without such an aggregate compiles to the same code as before: checked
for the 284 other predicates of the conformance fixtures, with three sets of
options each.

## Checks

- `tests/test_wam_target.pl`: the code of 15 shapes that are in line and of 7
  that keep the call; the evaluation goal.
- Conformance programs `agg_inner` (28 queries), `agg_expr` (8) and
  `bagof_inner` (9), every query in CI. On main 21 of the 28 are wrong
  on C++, Go, Python, Haskell and C, and all of them crash or fail on Elixir.
- `tests/test_wam_aggregate_answers.pl`: every answer of six more predicates.
- The Rust suites for called aggregates. One of their cases (`bagof_caret`) now
  also works on the old engine.

## Left as they are

Each is older and as wrong for an aggregate in the clause body:

- **C, Scala:** `aggregate_all/3` has no count, sum, max or min: the instructions
  only collect a list.
- **WAT:** no list from `findall/3`, `bag/1` and `set/1`, and nothing nested in
  another aggregate; `max/1` of no answers succeeds.
- **Python, Haskell, F#, C, Scala:** `bagof/3` and `setof/3` are not compiled in
  line at all, only called.
- **Go, Rust's old engine:** `bagof/3` does not group by free variables.
- **LLVM:** one accumulator for nested aggregates; `max/1` of no answers is 0.
- **Elixir:** a parallel aggregate repeats answers.
- `aggregate_all(max(X, W), G, M)` in a clause body collects a list, and a goal
  that is a variable, `findall(X, G, L)`, sends the compiler into a loop.
