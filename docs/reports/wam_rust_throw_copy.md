# throw/1 throws a copy on the Rust WAM target

    ?- catch(throw(w(B)), w(A), true), A = 1.    % B stays unbound

`throw/1` is defined to throw a copy of its argument. Both machines of the Rust target gave
the catcher the thrown term itself, so its unbound variables were the program's: in this
query `A = 1` bound `B` too. Where the catcher held one of them in another place, as in
`catch(throw(f(A, B)), f(B, g(A)), true)`, a term could even come to contain itself, and the
program ran out of stack or did not end.

## The change

The catcher gets a copy of the ball with fresh variables, at the one place on each machine
where a ball meets a catcher:

- Value machine: `catch_recover` copies the ball as `copy_term/2` does.
- Cell machine: `attach` imports the ball with the policy `Fresh` instead of `Anchored`.
  `Anchored` gave back the program's own variable where that was still unbound.

The copy is made at the catch and not at the throw for two reasons. The balls of builtins
(type errors and the like) go through the same place. And the catch rewinds the counter that
names new variables, so that a name given at the throw could be given to another variable
later.

A catcher that does not unify leaves the ball as it was for the next one.

An unbound ball is an instantiation error now: `catch(throw(_), E, true)` gives
`E = error(instantiation_error, _)`. Before, the variable itself was the ball, and any catcher
took it.

## Not as in SWI-Prolog

SWI-Prolog (9.0.4 and 9.2.9) unifies the catcher with the ball before it undoes the bindings of
the goal. In `catch((B = 1, throw(b(2))), b(B), true)` it does not catch the ball. This target
undoes the bindings first, as it did before this change: the ball is caught with `B = 2`. Two
queries of the test pin that.

The context of an error is an unbound variable here. SWI-Prolog names the predicate in it.

## What this is not about

The change is the copy that a catcher gets. A ball that nothing catches is handed to the
program around the machine as before. Terms that contain themselves, and very deep ones, have
the limits that they had.

## Checks

`tests/test_wam_rust_call_catch_answers.pl`, with the answers of SWI-Prolog, on both machines:

- 27 single queries: sharing inside the ball, a catcher that unifies in part, lists with an
  open tail, balls that are thrown again or passed on, recovery goals, `call/1`, `findall/3`,
  unknown procedures, and new variables that are made after the catch.
- A grid of 8 balls and 8 catchers, thrown and caught in 6 ways, without the cases of the
  section above. Each answer is a term of the program's variables, the catcher's and two new
  ones, with every different variable numbered.

67 of these queries were wrong before, on each machine.

60,000 `catch/3` without a ball take the same time as before (152 ms on the Value machine, 34
on cells). With a ball of five variables and numbers the Value machine takes 710 ms, 680
before, and the cell machine the same 96.
