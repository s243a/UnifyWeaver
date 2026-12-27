# The name of a term on the Haskell WAM target

    ?- T = g(5), functor(T, N, _), N == g.

This failed on Haskell. So did `T =.. [g, 5], T = g(5)`, and every other clause
that takes a name from a term, or builds a term from a name.

## The fault

A structure was stored under the id of `g/1`, and the atom under the id of `g`.
The two never compared equal:

- `functor/3` and `=../2` gave the "atom" `g/1`, which no source text has, and
  built terms that no source text has either.
- A term built that way was no expression for `is/2` when its arity was missing,
  and no goal: `catch/3` looked for the clauses of `p/1/1`.
- An error from the runtime, `error(type_error(...), _)`, was stored under bare
  names and so matched no `catch/3` pattern in the source.
- The standard order compared `a/1` with `a!/1`, and put `a!` first.

## The fix

- A structure is stored under its bare name; its arity is the number of its
  arguments, which every comparison already looked at. The name is split from
  `Name/Arity` once, at compile time, at the last slash (`//` in `///2`).
- The list constructor has the name `[|]`, as in SWI-Prolog, not `.`.
- `T =.. L` takes a list in cons cells too, not only one that an aggregate or
  another builtin made. A partial list, and a list that is its own tail, fail.
- `functor/3`, `arg/3`, `=../2` and `copy_term/2` unify their result with what is
  in the output argument. They compared, so `T =.. [_, A, B]` failed. And when the
  output is the argument itself, as in `arg(1, g(X), X)`, the variable was bound to
  itself and the program hung.

Two faults came to light with it:

- Of two exceptions under a forked `findall/3`, the one of the last branch came
  out. The branches are finished in the order of the clauses now, so it is the
  first one, as in SWI-Prolog.
- With `emit_mode(functions)`, a clause that builds a term after its ninth step
  gave Haskell code that does not parse.

## Checks

- Conformance programs `term_names` (22 queries), `name_goal` (5) and
  `same_variable` (13), new, all of them in CI; the 41 of `make_term` are right on Haskell now, in both modes. The
  queries that are wrong on other targets are listed in
  `tests/test_wam_cross_target_conformance.pl`.
- `tests/test_wam_clause_cut_answers.pl`: exceptions after a forked call, with the
  number of forks, in both code forms and on one core and four.
- Every other conformance query answers as before or better: `output_unify`
  (`copy`, `univ`) and `arg_unify` (`nvar`) came right.

## Left as they are, on Haskell

- A clause whose head has a structure does not hand it to a caller with an unbound
  argument: for the fact `c(g(1)).`, `c(T), T == g(1)` fails (also `build_head`
  and `buildnest`).
- The engine with mutable registers (`runMutableRegs`) has the names right too, but
  still fails where a clause goes back into an earlier call, on `catch/3` and on an
  aggregate with a permanent variable.
- `call/N` does not exist, so `\+ G` with a variable `G` succeeds.
- The culprit of `type_error(evaluable, _)` is the outer operator, not the part
  that is wrong.
