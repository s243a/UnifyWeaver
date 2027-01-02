# call/N and catch/3 give every answer on the Rust target

    p(1).  p(2).  p(3).
    g(X) :- G = p(X), call(G).
    c(X) :- catch(p(X), _, true).

    ?- findall(X, g(X), L).     % SWI-Prolog: [1,2,3]   Rust: [1]
    ?- c(X), X > 1.             % SWI-Prolog: X = 2     Rust: fails

Both machines of the Rust WAM target were wrong: the Value machine (the default) and the
heap-cell machine (`UW_WAM_CELLS=1`).

## The fault

`call/N` and `catch/3` were builtins. Each ran its goal in a nested run of the machine, took
the first answer and removed the choice points that were left. So a later failure could not
get a second answer. Inside such a goal a conjunction was walked in Rust and could not retry
its left side. It printed `cannot retry a nondeterministic left conjunct` and failed.

Each level of `call/1` also took a level of the Rust stack. A recursion of 3,000 levels
through `call/1` or `catch/3` stopped the program with a stack overflow.

## The fix

A compiled call of `call/N` or `catch/3` now runs its goal in the machine itself. Both
machines do the same.

- **An ordinary goal** becomes a call by name. Its arguments go into A1..An and it returns to
  where the `call/N` would have returned. Its choice points stay where they are. In the last
  place of a clause this is a last call, which needs no frame.
  A builtin in the last place is the exception. Its next answer goes on at the instruction
  after the call, so it runs as a body (below), where that is the next goal.
- **A control construct** (`,` `;` `->` `\+` `once/1` `ignore/1` and `M:G`) runs as a body. A
  frame holds the goals that are left, and the run loop takes the next one each time a goal
  returns. The cell machine ran the bodies of asserted clauses this way already. A cut in the
  goal goes back to where the goal started.
- **`catch/3`** pushes a choice point that holds the call and then runs its goal in a frame of
  its own. When the goal ends and left no choice point, the one of the catch goes too.

The goals of `once/1`, `\+`, a condition and the list filters still run in a nested run, as
they want one answer. A control construct there runs as a body too, so its conjunctions retry.

### Which catch gets a ball

The run loop looks through the choice points from the newest for a catch whose goal is still
running. That is the case when the frame of its goal is the current frame or an ancestor of
it. The cell machine knows the frame by its place, which no other frame can take while the
choice point of the catch is there. On the Value machine another frame can, so a mark with a
token lies on the stack under the frame. The choice point of the catch holds the same token,
and no value of the program can look like the mark. Two cases show why the choice point alone
is not enough.

    catch(p(X), b, fail), X > 2, throw(b)

The goal has answered and may answer again, so the choice point of the catch is there. The
ball comes after the exit of the catch, so it is not for this catch. The frame is gone, and
the ball goes further out.

    catch(mt(X), oops, X = z)        % mt/1 answers twice and then throws

Backtracking into `mt/1` restores the frame with the rest of the state, so the catch is active
again and gets the ball.

A ball that no catch takes ends the query. `backtrack()` resumes no choice point while it is
in flight. A caller that takes the ball resets the machine (`reset_query`) or drops it, and
does not go on with the same query: the lists of its aggregates are already put back.

An aggregate that the ball ends has taken over the list of answers of the aggregate around it.
That list is put back.

## What else changes

- A goal that is called by name finds a predicate of the program before a builtin of the same
  name, as a compiled call does. The exception is `read_term_from_atom/2,3`, where the
  program's own copy comes from the runtime parser and ignores the options.
- The builtin `\+/1` runs its goal as the others do, with a floor, so a goal that fails in it
  cannot resume a choice point of the caller.
- A helper of a parallel aggregate (`parallel_aggregates(true)`) ends at its own halt, also
  when the aggregate is the first goal of a clause.
- A program that relied on the first answer, as in `call(p(X)), fail`, tries the others now,
  as in SWI-Prolog.

## Checks

- `tests/test_wam_rust_call_catch_answers.pl` (new, in CI): 98 queries on both machines,
  compared with SWI-Prolog, each in a process of its own. Success, a failure and a ball are
  three different ends. On main, 140 of the 196 checks fail.
- Unit tests on both machines: a catch that has exited gets no ball, whatever the variables of
  the frames in its place hold, and gets the ball of a redo of its goal.
- Random goals, 2 to 4 levels of `,` `;` `->` `\+` `call/N` `catch/3` `once/1` `ignore/1`, cuts
  and balls over predicates and builtins with several answers: all 1,250 goals of five seeds
  print the same answers as SWI-Prolog on both machines. (Not in CI.)
- `tests/test_wam_rust_baseline_fixes.pl` compared `catch_cut` with a catch that gives one
  answer. It is compared with SWI-Prolog's own answer now.
- The conformance program `catch_goal` passes on both machines. Five of its queries were
  expected failures on Rust, and that entry is gone. The other programs give the same results
  as on main.

Time in a loop that does nothing else, release build, best of 5 (ms, main and now):

| Loop | Value machine | Cell machine |
|---|---|---|
| 60,000 `call/3` of a predicate | 195, 169 | 37, 32 |
| 30,000 `call/1` of a conjunction | 246, 227 | 25, 33 |
| 60,000 `catch/3`, no ball | 235, 227 | 37, 37 |
| 60,000 `catch/3` with a ball | 137, 151 | 28, 33 |
| naive reverse, no `call/N` | 216, 183 | 28, 27 |

The machine was shared, so differences of some ms mean little.

## Left as it is

- A lowered function (`emit_mode(functions)`, called from Rust by its own name) that calls
  `call/N` or `catch/3` fails, as it does for other builtins that have no label. The
  interpreted call of the same predicate is right.
- `throw/1` did not rename the variables of the ball, so `catch(throw(w(B)), w(A), A = 1)`
  bound `B` too. It does since `wam_rust_throw_copy.md`.
- `call/1` of a variable or a number fails. SWI-Prolog raises an error.
- On the Value machine a goal that `findall/3` or `aggregate_all/3` gets at run time still runs
  on copies of the machine, as does the body of a clause that was added at run time. The
  answers are right, but it is slower than a compiled goal.
