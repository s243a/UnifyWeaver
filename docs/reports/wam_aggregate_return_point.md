# What runs after an aggregate without answers

`findall(X, G, L), Rest`: when `G` has no answers, `L` is `[]` and `Rest`
decides whether the clause succeeds. On five WAM targets `Rest` did not run.

## The fault

`begin_aggregate` pushes a frame, the goal runs, and `end_aggregate` collects
each answer and fails, so that the machine comes back for the next one. When
there are no more, the frame says where to go on. That place was written into
the frame by `end_aggregate`, and a goal without answers never gets there:

| Target | Place in the frame before the first answer | With no answers |
|---|---|---|
| F#, Haskell | 0, which means halt | the query succeeds, whatever `Rest` is |
| Elixir | the continuation of the clause's caller | the clause succeeds without `Rest`; a loop when there were other answers to try |
| WAT | 0, the first instruction of the program | the module traps |
| LLVM | 0, the first instruction of the program | the clause fails |

On Elixir a `findall/3` that runs its clauses in parallel had the same fault
with answers, because only the copies of the frame in the branches got the
place.

A query that succeeds too early hides other faults: every test that expects
success passes. Two conformance programs were such tests and are now expected
failures. `findall_functor` on Haskell and F#: neither has `between/3`, so its
`findall/3` had no answers and the clause succeeded there. `findall_fresh` on
Elixir: two answers hold the same unbound variable, but with parallel clauses
the clause succeeded at the `findall/3`.

C, C++, Clojure, Go, JavaScript, Lua, Python, R, Rust and Scala have the place
from the start or look for it when they need it, and are not affected.
Kotlin's runtime has no aggregates.

## The fix

`begin_aggregate` finds the matching `end_aggregate`, counting the aggregates
inside the goal, and the frame has the right place from the start. Elixir does
it when the code is generated (`link_aggregates/2`), the others when the
instruction runs. `end_aggregate` no longer writes it.

Code with an aggregate that does not end is refused when it is generated
(`wam_check_aggregates/2`), on all five. If such code runs anyway, F# and
Haskell stop with an error and WAT and LLVM trap, instead of going on at 0.

Five faults were behind it:

- **Haskell and F#:** one accumulator for all aggregates, so an inner aggregate
  dropped the answers that the outer one had so far. The frame now keeps them.
- **F#:** a branch of a parallel fan-out went on after the aggregate with its
  own part of the answers. It now stops there; the parent goes on with all.
- **Haskell:** `L == []` was false and a clause head `[]` did not match, when
  `L` came from an aggregate, and neither did `==` with a written list.
- **Elixir:** the same for `==`.
- **Elixir:** an aggregate as the last goal of an else branch ended the clause
  without a result, because the function after it was empty.

## Checks

- `tests/test_wam_aggregate_answers.pl` lists every answer of 18 predicates on
  Elixir (parallel or not), Haskell and F# (both modes) and LLVM and compares
  them with SWI-Prolog. A driver in the target's language backtracks into the
  machine after each answer, so no aggregate is used to look at another. A run
  counts only if the driver ends well with one line per predicate, and a known
  fault is listed with the exact answers it gives.
- The conformance programs `findall_after`, `findall_nested` and `count_after`
  ask about the same shapes on all targets, with as many queries that must fail
  as there are ways to succeed too early.

## Left as they are

Found on the way, each older and in need of its own change:

- **Shared compiler:** `findall(X, G, [Y])`, a result written as a term in the
  clause, does not build the term. The answer goes to a register that nothing
  else reads, and `Y` stays unbound, on every target.
- **Elixir:** a parallel `findall/3` runs every clause but the first twice. The
  copy of an answer keeps its unbound variables, so two answers can share one.
- **Haskell, functions mode:** when the first clause of a lowered predicate does
  not match, the answer of the second one comes twice.
- **F#, functions mode:** a goal that fails after a call in the same clause does
  not retry the call, also without an aggregate.
- **LLVM, WAT:** one accumulator for nested aggregates. WAT has no list result.
