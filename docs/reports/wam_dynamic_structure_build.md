# Building a term with `=../2` and `functor/3`

    build(Name, Arg, Term) :- var(Term), atom(Name), Term =.. [Name, Arg].

This clause worked on F# only. Of the other targets six refused to compile it,
and the rest gave a wrong answer without an error.

## The fault

When a clause proves that the result is unbound (`var(T)`, or a mode
declaration) and the name bound, the shared compiler does not call the builtin.
It emits `put_structure_dyn`, an instruction made for Haskell that takes the name
of the structure from a register. It emitted it for every target, and only
Haskell and F# have it:

| Target | What happened |
|---|---|
| Rust, Go, C, Elixir, Scala, WAT | `unsupported_instruction_tokens([put_structure_dyn, ...])`: no code |
| Python, JavaScript, C++, R | the line was dropped, so the term was never built: the clause failed, and on Python a term of the wrong shape was accepted |
| Haskell | the term was built with a name that no term in the source has, see below |
| F# | right, except that `T =.. [N]` gave a structure without arguments, not the atom |

## The fix

- `put_structure_dyn(true)` is an option of the shared compiler now. F# and
  Haskell pass it. Every other target gets the builtin call, which it already
  used for a clause that proves nothing (`dynamic_structure_applies/2`).
- `T =.. [N]` and `functor(T, N, 0)` are always the builtin call: the result is
  `N` itself, which may be a number.
- Python: the two builtins kept the arity in the name (`g/1`), so
  `g(1) =.. [N, _], N == g` failed, and so did `T =.. [g, 1], T = g(1)`.
- C had no `=../2`.
- C++: `T =.. [g, X, X]` copied the variables of the list, so binding `X`
  afterwards did not reach `T`.

The code of the 249 other predicates of the conformance fixtures is the same as
before, with the options of Haskell and with none.

## The binding analysis

The analysis also took `T` for unbound after `c(f(T))`, a call that may bind it
inside a term. That did no harm by itself, because the code unifies the new term
with `T` at the end, but a lowering that relies on the answer would be wrong. A
variable inside an argument is unknown now after any goal that may bind it: a
call, with or without modes, `arg/3`, `functor/3`, `=../2`, `copy_term/2`,
`bagof/3`, `setof/3` and `f(T) = f(X)`. What was bound stays bound.

## Checks

- Conformance program `make_term`, 15 queries, all of them in CI, on 14 target
  and mode pairs: right on Rust, Go, Python, JavaScript, C, C++, Elixir, and both
  modes of R and F#.
- `tests/test_wam_target.pl`: which of 20 clauses may have the instruction, with
  the option and without. `tests/core/test_binding_state_analysis.pl`: the state
  after 18 goals.

## Left as they are

- **Haskell** stores a structure under `g/1` and the atom under `g`. So what
  `=../2` and `functor/3` build is not the term in the source, and the name they
  take from a term is not the atom, with or without the instruction. The same
  names are used to look up the goal of `\+/1` and the recovery of `catch/3`.
- **Scala** has neither builtin.
- **WAT**: both builtins write their result over what is there and never
  compare.
- The analysis does not know that two variables can be the same one:
  `X = Y, var(Y), X = f(1)` leaves `Y` unbound. It also takes the copy of an
  unbound variable, and a variable inside a term in the head, for bound.
- `\+ member(X, L)` has instructions of its own (`not_member_list` and others)
  that are no longer emitted, since `\+` is compiled in line. Their three tests
  in `tests/core` fail on main as well.
