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
  afterwards did not reach `T`. And after `T = U`, a clause head that builds a
  term in `U` left `T` with that term without its arguments.
- Scala had neither builtin. With the instruction gone from their code, its
  programs would have compiled and failed, so it has both now.
- WAT wrote the result of both over what was there and never compared it. It
  also used the hash of `g` for the functor of `g(1)`, which is the hash of
  `g/1`; one is computed from the other now.
- `_ =.. [_]`, `_ =.. [g(1)]`, `functor(_, _, 0)` and `functor(_, g(1), 0)` are
  errors in SWI-Prolog. Some of Go, JavaScript, Python, R, C++, Elixir, F# and
  Haskell took the variable or the term for an answer; they fail now.
- On C an open list in `=../2` is reported under the name of `=../2`.
- A cyclic list in `=../2` ends in a failure on Scala and WAT, and WAT stops
  with a trap for an arity that does not fit in its memory. It used to take
  2^32 for 0.

The code of the 249 other predicates of the conformance fixtures is the same as
before, with the options of Haskell and with none.

## The binding analysis

The analysis also took `T` for unbound after `c(f(T))`, a call that may bind it
inside a term. That did no harm by itself, because the code unifies the new term
with `T` at the end, but a lowering that relies on the answer would be wrong. A
variable inside an argument is unknown now after any goal that may bind it: a
call, with or without modes, `arg/3`, `functor/3`, `=../2`, `copy_term/2`,
`bagof/3`, `setof/3` and `f(T) = f(X)`. What was bound stays bound.

Two variables can also be the same one. After `T = U, var(T), U = g(1)`, or in
`p(T, U) :- var(T), U = g(1)` called as `p(X, X)`, `T` is bound. The analysis
does not track that. So a goal that may bind a variable which was there before
the goal leaves no variable known to be unbound, and `=../2` is a builtin call
again. That includes a variable inside a bound term: after `S = g(T), var(T)`,
`S =.. [g, h(1)]` binds `T`. `N = g`, `Y is X + 1`, `arg(1, X, A)` or
`X =.. [N, A]` with a new `N`, `Y` or `A` bind nothing else and keep it.

## Checks

- Conformance program `make_term`, 41 queries, all of them in CI, on 14 target
  and mode pairs: right on all but Haskell. They cover terms taken apart and
  built again, `[g, X, X]`, variables bound before and after on either side, a
  bound result that does not fit, the next clause of the caller, numbers,
  lists, aliases, and input that SWI-Prolog raises an error for.
- `tests/test_wam_target.pl`: which of 24 clauses may have the instruction, with
  the option and without. `tests/core/test_binding_state_analysis.pl`: the state
  after 18 goals, and before the last goal of 22 clauses with and without a
  shared variable.

- `tests/test_wam_term_builtin_limits.pl` (not in CI): cyclic lists and
  impossible arities on Scala and WAT.

## Left as they are

- **Haskell** stores a structure under `g/1` and the atom under `g`. So what
  `=../2` and `functor/3` build is not the term in the source, and the name they
  take from a term is not the atom, with or without the instruction. The same
  names are used to look up the goal of `\+/1` and the recovery of `catch/3`.
- The errors of SWI-Prolog are failures on most targets.
- `is/2` wraps at 32 bits on Scala, so `A is 65536 * 65536` is 0.
- `arg/3` on WAT copies an unbound argument and compares terms by address.
- The analysis takes a variable inside a term in the head for bound.
- The name of a list is `.` on Rust, F# and Haskell, and `[|]` in SWI-Prolog.
- `\+ member(X, L)` has instructions of its own (`not_member_list` and others)
  that are no longer emitted, since `\+` is compiled in line. Their three tests
  in `tests/core` fail on main as well.
