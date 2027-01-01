# A failed goal leaves no stale register on the cell machine

    k(_, _, _, _, 1).
    k(_, _, _, _, 2).
    c(L) :- k(_, _, _, _, _), L = [_, 8|_].

    ?- L = [_, 7|_], ignore(c(L)).     % must succeed

On the heap-cell machine of the Rust WAM target (`UW_WAM_CELLS=1`) this ended the program
with a panic. The Value machine was right.

## The fault

`ignore/1` runs its goal inside a scope. When the goal fails, the scope undoes the bindings
and takes the heap back to where it was. It did not put the argument registers back. A goal
that makes a choice point and then fails leaves registers that point to cells above the new
top of the heap. At the end of the query the registers are copied out, which reads those
cells.

- A debug build stops at the check `heap read above H`.
- A release build reads whatever is there. Mostly that did no harm, but when a later goal had
  written a structure in the same place, it stopped with `to_value of a raw VAR/FUN cell`.

The same scope was used for every goal that is tried and undone at run time: `\+`, the
condition of `( C -> T ; E )` and the left side of a disjunction under `call/N` or in a rule
that was added at run time, and `include/3`, `exclude/3` and `partition/4`. Written directly in
a compiled clause, `\+`, a condition and a disjunction use a choice point, which keeps the
registers, so they were right.

## The fix

A new scope policy, `GOAL_TRIAL`, saves the registers that are in use and puts them back on a
rewind. The nine places that run a goal in a trial scope use it, and `SEMI_FALLBACK` (the left
side of a disjunction) does the same. `TRIAL` is left for trial unification, which sets no
register. `catch/3`, `predsort/3` and the solve-all scope of `findall/3` saved them already.

`KernelDriver`, which runs a foreign kernel once for each start candidate, had the same gap
between two starts: `restart` took the heap back and kept the registers of the start before.
No wrong answer is known, as the wrappers set every register again. Its scope is now
`KERNEL_DRIVER`, which puts them back too.

In a loop that does nothing but such calls this costs 3 to 5% (150,000 rounds of one failed
`\+` and one failed `ignore/1`, 0.099 s before and 0.103 s after).

## Checks

- `tests/test_wam_rust_failed_goal.pl` (new, in CI): 40 queries on both machines, compared with
  SWI-Prolog, each in a process of its own. On main, 24 of the 80 checks fail, all on the cell
  machine.
- Unit tests of the scopes (`cell_machine_tests.rs`) and of the driver, with its registers and
  with a kernel that runs for several starts (`cell_wam_tests.rs`).

## Left as it is

A cyclic term in a register when the query ends, as in `X = [Y|_], Y = f(X)`, overflows the
stack of the cell machine while it is copied out. That has nothing to do with a failed goal.
