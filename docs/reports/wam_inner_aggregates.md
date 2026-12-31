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

**3. What cannot be compiled in line**, in the clause body: the cut in
`aggregate_all(count, (p(X), !), N)` cut the clause, `max(X, W)` gave a list, and
a goal that is a variable (also in `findall/3`) sent the compiler into a loop.

## The fix

In `wam_target.pl`:

- The three are now compiled in line in those places too.
- `evaluated_aggregate/2`: a compound expression is evaluated for each answer,
  as the last goal of the aggregate:

      aggregate_all(sum(X * 2), G, S)
      becomes  aggregate_all(sum(V), (G, V is X * 2), S)

- `refused_aggregate/2` has what the code in line would get wrong, in the clause
  body and inside another construct:

  | Why | Goal |
  |---|---|
  | `template` | `aggregate_all(max(X, W), G, M)`, `min(X, W)` and other templates |
  | `cut` | a cut in the goal of `aggregate_all/3`, `bagof/3` or `setof/3`: it is local to that goal |
  | `variable` | the goal, or a goal in it, is a variable, also `M:G` |
  | `not_in_line` | `bagof/3` and `setof/3` on a target without `inline_bagof_setof(true)` |

  Such a goal is a call if the target can run it, and otherwise an error:
  `unsupported_aggregate(aggregate_all/3, cut)`, with the predicate and the goal
  in the message. A target lists what it can run in the option
  `called_aggregates(Names)`. Rust lists all four. Python, Haskell, F#, WAT, Lua,
  Kotlin and CIL list none, so `bagof/3` and `setof/3` are an error there instead
  of a goal that always fails. Elixir, R, C and Scala have called versions of
  `bagof/3` and `setof/3` and keep calling those.
- On Rust, `bagof/3` and `setof/3` with free variables stay a call inside a
  branch or an aggregate, because only the called versions make groups
  (`inline_inner_groups(false)`). In the clause body Rust refuses to compile them,
  as before.
- `find_free_witnesses/3`: the variables of the goal of a `findall/3` or
  `aggregate_all/3` are not free variables of a `bagof/3` or `setof/3` around it.
  Those of an expression would have become some, now that it is a goal. They are
  unbound after the inner aggregate, or bound before the outer one, so
  SWI-Prolog makes no groups by them either. Its result is a free variable, like
  any other that the outer goal binds: `bagof(X, (p(X), findall(Y, q(X, Y), Ys)), L)`
  has one answer for each `Ys`, and `Ys^(...)` has one for all. Before, it was
  left out too, and that gave a single group.

In the runtimes, for `aggregate_all/3` in any place, found by the same tests:

| Target | What was wrong |
|---|---|
| C++, JavaScript | `max/1` and `min/1` of no answers gave `[]`; they fail now |
| F#, Haskell | `max/1` and `min/1` gave the list of all answers; `set/1` was not sorted |
| Elixir, R | `set/1` was not sorted |
| Go, Python, Haskell | integers were added up and compared as floats, so not exactly from 2^53 on; F# has 32-bit integers, and a sum that does not fit is a float |
| Go | the result for integers was a float, so it did not equal the integer |
| Python, F#, Haskell, JavaScript | a sum with a float in it was an integer when it came out whole (`1 + 2.0`) |
| Haskell | an aggregate over a predicate with three clauses or more, which runs them in parallel, gave the answers of the last clause first, and mixed them with those of an aggregate inside it |
| Haskell | the same, where that predicate comes after a goal that has another answer, or is in a condition, `once/1` or `\+`: it counted answers twice, or all of them instead of the first. The clauses run one after the other there now |
| C++ | `bagof/3` and `setof/3` read a free variable that is made again for each answer from its first cell, so all answers were one group |
| Rust, R | of an equal integer and float, `max/1` and `min/1` gave the first one |
| Rust | the called `max/1` and `min/1` compared integers as floats |
| Python, Elixir | an integer and a float were compared exactly, which SWI-Prolog does not do: it takes `9007199254740993` and `9007199254740992.0` as equal, and gives the float |
| Python | `bag/1` and `set/1` failed, and so did `sum/1` of no answers |

`max/1` and `min/1` give the number that was picked as it is, so an integer stays
one. An integer is compared with a float as a float, and of an equal integer and
float it is the float, as in SWI-Prolog 9.0.4 and 10.1.21.

A clause without such an aggregate compiles to the same code as before: checked
for the 291 other predicates of the conformance fixtures, with three sets of
options each.

## Checks

- `tests/test_wam_target.pl`: 15 shapes that are in line; 12 that are an error,
  with its reason, and a call on a target that has it; the evaluation goal; the
  witness registers of 29 `bagof/3` and `setof/3` clauses around an aggregate, and
  SWI-Prolog's answers for them.
- Conformance programs, every query in CI: `agg_inner` (28 queries), `agg_expr`
  (8), `agg_num` (15: integers, floats and both, no answers, order of a set),
  `agg_big` (11: beyond 2^53), `bagof_inner` (9), `bagof_sum` (7: groups around an
  expression), `bagof_result` (14: groups by the result of an inner aggregate). On main 21 of the 28 are wrong on C++, Go, Python, Haskell and C,
  and all of them crash or fail on Elixir.
- `tests/test_wam_aggregate_answers.pl`: every answer of 19 more predicates:
  three with an inner `max/1` or `min/1` that fails after the outer aggregate has
  its first answer, four whose `max/1` or `min/1` has a goal with three clauses
  and no answer left, without and with other answers of the caller, and six with
  such a goal after another goal or in a condition.
- `tests/test_wam_rust_r6b_meta_on_cells.pl`: the refused goals as calls, on both
  engines. `bagof_caret` now also works on the old engine.

## Where each kind works

In every place, also inside a branch or another aggregate:

| Target | `aggregate_all/3` | `bagof/3`, `setof/3` |
|---|---|---|
| C++, JavaScript | all kinds | with groups |
| Go | all kinds | no groups |
| Rust | all kinds | without free variables on both engines; with groups inside a branch or aggregate on the cell engine |
| Python, Haskell, F# | all kinds | refused |
| R | all kinds | called; not around another aggregate |
| Elixir | all kinds; a parallel one repeats answers | called; crashes on some goals |
| WAT | count, sum, max and min of integers, not nested | refused |
| LLVM | all kinds, not nested | not measured |
| C, Scala | `bag/1` in part | called; not around another aggregate |
| Lua, Kotlin, CIL | not measured | refused |

## Left as they are

Each is older and as wrong for an aggregate in the clause body:

- **C, Scala:** the instructions only collect a list.
- **WAT:** no list from `findall/3`, `bag/1` and `set/1`, and nothing nested in
  another aggregate; `max/1` and `min/1` of no answers succeed; no floats.
- **LLVM:** one accumulator for nested aggregates; `max/1` of no answers is 0.
- **Go:** `bagof/3` and `setof/3` do not group by free variables.
- **C++, JavaScript:** the groups come in the order they are found; SWI-Prolog
  sorts them by the free variables. **Rust**, cell engine: it does not sort them
  if one of those variables stays unbound.
- **JavaScript:** an integer keeps its low 32 bits, in any goal. **R:** integers
  beyond 2^53 are not exact. **F#:** a program with an integer beyond 32 bits
  does not compile.
- **Haskell, F#:** a predicate `p(X) :- q(X), !` called in an aggregate gives no
  answers (a cut after a goal that has more answers).
- **Elixir:** a parallel aggregate repeats answers.
