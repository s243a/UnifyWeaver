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
- What an aggregate collects is a copy with all its bindings and with variables of
  its own. The bindings inside an answer are undone when the next one is looked for,
  two answers must not share a variable, and the branches of a fork number their new
  variables from the same start.
- `copy_term/2` follows the bindings inside its term.
- `length/2` and the list arguments of the native kernels take a list in cons cells.

A goal that comes out of a fact now reaches `catch/3`, which had a fault of its own:

- When the goal of `catch/3`, or its recovery, failed, the run went on with an
  alternative of the caller, and then took that for the answer of the goal. When the
  goal left alternatives, going back to one ended the query with success, whatever
  came after. Both run without the caller's choice points now. An alternative of the
  goal is lost instead: `catch/3` gives its first answer only.

## Checks

- New conformance programs, all queries in CI: `head_answers` (26), `head_collect` (8)
  and `catch_goal` (11). `build_head`, `buildnest`, `share_eq` and `findall_fresh`,
  which were expected failures on Haskell, are right.
- Both modes, `interpreter` and `functions`.
- Every other conformance query on Haskell answers as before.

## Left as they are

- `catch/3` on Haskell gives one answer (`redo` in `catch_goal`), and what a recovery
  goal binds is lost.
- WAT has the same fault in clause heads (`build_head`, `head_answers`).
- What other targets get wrong in the new programs is listed, query by query, in
  `tests/test_wam_cross_target_conformance.pl`. On C++ and R, a goal of `catch/3` that
  has another answer ends the query with success.
