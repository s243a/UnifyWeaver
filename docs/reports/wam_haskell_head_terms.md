# Terms in a clause head on the Haskell WAM target

    c(g(1)).

    ?- c(T), T == g(1).

This failed on Haskell, and `findall(T, c(T), L)` gave a list of unbound variables.
So did every predicate that returns a term or a list through its head, `append/3`
included.

## The fault

For an unbound argument, `get_structure` and `get_list` started a builder, and the
finished term went into the argument register. The caller's variable was never bound
to it. The builder is shared with `put_structure`, which must not bind the old value
of an argument register: that is an unrelated variable of the caller. So it only bound
the variables of X and Y registers.

## The fix

- The caller's variable is bound at once, to the structure with new variables as its
  arguments. The `unify_*` instructions of the head then read these arguments, as
  for a term that was there already (`headStructure`). Nested terms, a variable that
  occurs twice and a head argument inside another one need nothing of their own.
- An aggregate collects its answers with all their bindings, because these are undone
  when the next answer is looked for. When it closes, every answer gets variables of
  its own: two answers must not share one, and the branches of a fork number their
  new variables from the same start. The last answer gets the oldest variables, as in
  SWI-Prolog. That decides the order of a set of answers such as `f(_, a)` and
  `f(_, b)`, which is now the same with forks and without.
- `copy_term/2` follows the bindings inside its term.
- `length/2`, `member/2`, `\+ member(X, L)` and the list arguments of the native
  kernels take a list in cons cells. `member/2` finds the first item that unifies, not
  only the first item of the list, so `\+ member(b, [a, b])` fails as it should.

A goal that comes out of a fact now reaches `catch/3`, which had a fault of its own:

- When the goal of `catch/3`, or its recovery, failed, the run went on with an
  alternative of the caller, and then took that for the answer of the goal. When the
  goal left alternatives, going back to one ended the query with success, whatever
  came after. Both run without the caller's choice points now. An alternative of the
  goal is lost instead: `catch/3` gives its first answer only. For
  `two :- p(X), X > 1.` over `p(1)`, `p(2)`, `p(3)`, the list of
  `findall(Y, (catch(two, _, true), p(Y)), L)` is `[1,2,3]` and not
  `[1,2,3,1,2,3]`. Before, a query with such a goal was true whatever it asked
  about `L`. In 33 queries on `catch/3` under `findall/3`, compared as whole lists,
  no list that was right before is wrong now.

## Checks

- New conformance programs, all queries in CI: `head_answers` (26), `head_collect` (11),
  `head_lists` (15) and `catch_goal` (15). The order of a set, with the number of forks,
  is in `tests/test_wam_clause_cut_answers.pl` (`fk_set`, `fk_set_plain`, `fk_set_in`).
  `build_head`, `buildnest`, `share_eq` and `findall_fresh`, which were expected
  failures on Haskell, are right.
- Both modes, `interpreter` and `functions`.
- Every other conformance query on Haskell answers as before.

## Left as they are

- `catch/3` on Haskell gives one answer (`redo`, `every` and `go_on` in `catch_goal`),
  and what a recovery goal binds is lost.
- `member/2` on Haskell gives one answer (`next` in `head_lists`).
- The compiler no longer emits `not_member_list`: `\+ member(X, L)` is compiled as a
  condition. The instruction takes cons cells too.
- WAT has the same fault in clause heads (`build_head`, `head_answers`).
- What other targets get wrong in the new programs is listed, query by query, in
  `tests/test_wam_cross_target_conformance.pl`. On C++ and R, a goal of `catch/3` that
  has another answer ends the query with success.
