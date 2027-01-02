# Aggregates with a constant template

`findall(x, p(_), L)` gave the list `[1, 2]` for the facts `p(1)` and `p(2)`, and
SWI-Prolog gives `[x, x]`. The fault was in the shared WAM compiler, so it showed on
each of the twelve targets measured. The compiler emits the template now; what each
target makes of it is in the table below.

## The fault

`compile_aggregate_all/6` in `wam_target.pl` collects a variable template from its
own register, and builds a compound template in `A1` after the goal. For a constant
it named `A1` too, but no instruction put the constant there. So each answer
collected what the goal had left in `A1`, which is its first argument as a rule.

This held for `findall/3`, `bagof/3`, `setof/3` and for `bag/1`, `set/1`, `sum/1`,
`max/1` and `min/1` of `aggregate_all/3`: `aggregate_all(sum(5), p(_), S)` added up
the facts. A list of the right length hid the fault where only the length counts.

## The fix

A constant template is now put in `A1` after the goal and before `end_aggregate`,
at the place where a compound one is built:

    begin_aggregate collect, A1, Y2
    put_variable Y1, A1
    call p/1, 1
    put_constant x, A1
    end_aggregate A1

`count` reads no value, so its code is as it was. No runtime changed. Code without
a constant template is the same as before.

## Tests

Two new conformance programs, every query in CI, on C, C++, Elixir, F#, Go,
Haskell, Python, R, Rust, Scala and WAT. JavaScript has no CI job for the shared
programs; it was run by hand. F# and R run in both emit modes (interpreter and
functions), the others in their default mode:

- `findall_fixed` (15 queries): atom, number, float and `[]`; no answers; in a
  branch and in another aggregate; `bag`, `set`, `sum`, `max` and `min`.
- `bagof_fixed` (6 queries): `bagof/3` and `setof/3`, with groups.

Before the fix 13 of the 15 queries of `findall_fixed` were wrong on C++, F#, Go,
Haskell, JavaScript, Python, R and Rust (the two others have no answers to collect).

| Target | After the fix |
|---|---|
| C++, JavaScript | all right |
| Rust (both machines), Haskell, F#, Python | `findall_fixed` all right; `bagof_fixed` is refused, as `bagof/3` with groups (Rust) or `bagof/3` is |
| R | all right but `group_next` |
| Go | `nil`, `inner`, `group`, `group_next` wrong |
| Scala | `set`, `sum`, `max`, `min` and the groups wrong |
| C | floats, every `aggregate_all/3`, and groups wrong |
| WAT | no lists and floats |
| Elixir | `findall_fixed` all right; its called `bagof/3` crashes (skipped, as in `bagof_result`) |

What is left is not the template: with `findall(V, ( p(_), V = x ), L)` in place of
`findall(x, p(_), L)`, the same queries are wrong on the compiler before the fix.
They are expected failures in `tests/test_wam_cross_target_conformance.pl`.

Not measured: Lua, Clojure, LLVM and CIL. Their own tests give the same results as
before. Kotlin answers no aggregate at all; it is not in the CI lists of these
programs.

`tests/test_wam_rust_aggregate_result.pl` has 34 more queries, which run plain and with
`parallel_aggregates(true)` on both Rust machines: among them each kind of constant
(quoted atoms, `'7'` against `7`, `[]`). Rust has one constant for `[]` and `'[]'`, and
no strings, in any goal; two queries pin that the template is no different there.

## Named numbers

`aggregate_all(sum(pi), G, S)` evaluates `pi` in SWI-Prolog, and `max(a)` is a type
error. With the constant in the register Rust gave 0 and `a`. An atom in `sum/1`,
`max/1` and `min/1` is now evaluated for each answer, like `sum(X * 2)`, so it is
right where the target's `is/2` knows the name, and fails or raises where `X is pi`
does. Rust's `is/2` knew no `pi` then; it does since `wam_rust_arithmetic.md`.

With `parallel_aggregates(true)` such an aggregate stays sequential, as one of an
expression does (`evaluated_value/2` in `parallel_gate.pl`): its helpers collect a
value and do not evaluate it. `sum(5)` is still split.
