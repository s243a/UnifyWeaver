# Names with a slash in a clause head on the Rust WAM target

    w(x, a/1).

    ?- w(x, W).          % SWI-Prolog: W = a/1

On the default machine of the Rust target (Value machine) this query ended the program with a
panic, `index out of bounds`. On the heap-cell machine it failed, and so did `w(x, a/1)`. A list
of such terms, like `p([a/1, b/2])`, ended both with a panic.

## Cause

The compiler writes the name and the number of arguments of a term as one text: `f/2`, and for
`a/1`, whose name is `/`, `//2`. `get_structure` took the number from between the first two
slashes. For `//2` nothing is there, and the number of arguments became 0. `put_structure`, which
builds a term in a clause body, took what comes after the last slash, and was right.

The two rules were known to differ, and `wam_rust_r1_numeric_encoding.md` kept both as they were.

## The change

`Functor` has one `arity`: the number after the last slash. Both instructions and both machines
use it. Other names with a slash were wrong in the same way and are right now: `t//1`,
`'a/b'(1)`, `'f/'(1)`. In `'a/2'(1, 2, 3)` the old rule found a number, 2, and the wrong one.

Names without a slash have the number that they had, so their code runs as before.

## Tests

`tests/test_wam_rust_slash_terms.pl` compares its queries with SWI-Prolog on both machines, once
with the program as instructions and once with clauses lowered to Rust functions. They cover a
variable and a bound argument, names and numbers of arguments that must not match, the atom `/`,
first-argument dispatch, and the built term in other builtins.

## Not in this change

- `p(X, R) :- X = f(3), R = X.` leaves `R` unbound. The shared compiler moves the first goal into
  the head and gives `X` no register, so the second `X` is a new variable. It has nothing to do
  with the slash (`f(3)` shows it), and it is in `wam_target.pl`, which other targets use too.
- A name with a space, such as `'a b'(1)`, is refused when the program is compiled.
