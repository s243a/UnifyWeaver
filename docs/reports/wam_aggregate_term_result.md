# An aggregate's result written as a term

`findall(X, G, [Y])` asks for exactly one answer and gives it to `Y`. On every
WAM target `Y` stayed unbound, and any number of answers was accepted.

## The fault

An aggregate leaves its result in a register. For `findall(X, G, L)` that is
the register of `L`. For a term the shared compiler took a new register, which
it neither filled with the term nor read afterwards. So on most targets

- the variables of the term stayed unbound (`Y` above),
- a result that does not match was accepted: `findall(X, G, [])` succeeded
  with answers, and `aggregate_all(count, G, 3)` with any count.

On C, Python and Scala the empty register made the clause fail instead, and C
crashed for `findall(X, G, [])` without answers.

## The fix

The clause is compiled as if it were written with a variable:

    findall(X, G, [Y])   becomes   findall(X, G, R), R = [Y]

`var_result_goals/2` in `wam_target.pl` does this before registers are chosen,
for `findall/3`, `aggregate_all/3` and, where they are compiled in line,
`bagof/3` and `setof/3`, also inside branches, negation, `once/1`, `forall/2`
and the goal of another aggregate. No runtime changes. A clause without such a
result compiles to the same code as before: checked for the 255 other
predicates of the conformance fixtures, with three sets of options each.

## The binding analysis

`T =.. [N, A]` and `functor(T, N, 1)` have a short form for a `T` that is
known to be unbound, which needs a mode declaration. Three things made the
compiler think so when it was not true. The new goal would have met all three:

- Goals are looked up by position, and an aggregate or a branch was not
  counted. The goals after it got what holds one goal earlier, so
  `findall(X, G, L), T = f(1), T =.. [N, A]` built a new term.
- Inside a branch or an aggregate's goal, what holds before the whole construct
  was used. Now only what is bound there is.
- `L = [T]` left `T` unbound, whatever `L` is.

## Checks

- `tests/test_wam_target.pl`: the code of 15 shapes, and the short form of
  `=..` in ten clauses, two of which may have it.
- Conformance programs `findall_term` (18 queries) and `count_term` (4), run on
  14 target and mode pairs. The queries that expect failure matter most, because
  the old code accepted too much. On main 11 to 13 of the 18 are wrong.
- `tests/test_wam_aggregate_answers.pl`: every answer of six more predicates.

## Left as they are

Each is older and wrong in the same way when the result is a variable that is
compared afterwards:

- **C, Scala:** `aggregate_all(count, G, N)` gives no count.
- **WAT:** `findall/3` gives no list.
- **Elixir:** a parallel `findall/3` repeats answers.
- **Haskell, functions mode:** repeated answers after a clause that does not
  match, and a `findall/3` whose goal fails after a call has no answers.

Found on the way, in the shared compiler: `aggregate_all/3` inside a branch or
inside the goal of another aggregate is not compiled in line. It becomes a call
to a predicate `aggregate_all/3`, which only Rust has of the six targets tried.
