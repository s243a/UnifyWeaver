<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
<!-- Copyright (c) 2026 John William Creighton (s243a) -->

# Rust WAM: register limits (D160)

**Date:** 2026-12-25. **Ledger:** D160 in
`docs/proposals/JS_TARGETS_PARITY_PUNCHLIST.md`. **Follows:** D159
(`docs/reports/wam_rust_list_standard_order.md`), which found the fault.

## The fault

The compiler gives every nested term of a clause an X register of its own, so
`T = [f(1), ..., f(N)]` needs X(2N + 1). The register file has a fixed size
and a write past its end was dropped without an error.

| | heap-cell machine | `Value` machine |
|---|---|---|
| A registers | A1..A200 | A1..A200 (saved by a choice point) |
| X registers | X1..X100 | X1..X500 |
| first list that did not fit | 50 compounds | 250 compounds |

Three more faults of the same kind turned up while the limits were mapped.
All gave a wrong answer or a crash, with no error, on both machines:

* **Scratch registers.** An aggregate's template is built in `_XT<N>`, which is
  X(99 - N mod 99), counted down from X99. In a clause with many registers of
  its own the two met, and from N = 99 the names wrapped round. The term under
  construction then overwrote a live register: a template of 45 compounds
  with a variable each became a cyclic term.
* **More than 100 arguments.** A101 and X1 are the same slot. A predicate with
  101 arguments that also uses X1 read the wrong value.
* **Choice points on the `Value` machine.** They saved A1..A200 and X1..X100
  only. Code run in between could leave its own values in X101 and up. This
  matters now, because the `Value` machine is the fallback.

## The change

* **Generator** (`rust_wam_fit_registers/3`, `wam_rust_reg.pl`), per clause:
  * refuses, with `representation_error(wam_rust_registers)` and a message
    that names the predicate, a clause that needs an X register above X500, an
    argument above A200, or both A<n> and X<n-100>;
  * moves `_XT<N>` above the clause's highest X register where the two would
    meet. All other generated code is unchanged.
* **Fallback.** The generated crate has `PROGRAM_MAX_X`. When it is above 100,
  `delegate_top_level` keeps the whole program on the `Value` machine, also
  with `UW_WAM_CELLS` set, and prints one line on stderr that says so.
* **Guard.** In the cell machine every access to a slot past the register file
  now panics with the slot and the limits. Compiled programs do not get there;
  hand-built code and a run-time goal with more than 200 arguments can.
* **`Value` machine.** `AX_REGS` is the whole register file (600 slots) in a
  crate whose `PROGRAM_MAX_X` is above 100, and 200 as before in all others.

The fallback is per program, not per clause: one large clause moves the
program. Making the cell register file larger is a separate change.

## Checks

* `tests/test_wam_rust_register_limits.pl`: the generator's limits at the last
  register and one past it (X100/X101, X500/X501, 100/101 and 200/201
  arguments), the moved scratch registers, atoms that read like registers, and
  a refused project. Then four crates (up to X100 and up to X500, both emit
  modes), every program with and without `UW_WAM_CELLS=1`, answers against
  SWI-Prolog, with the stderr line required exactly where the program falls
  back.
* Lib tests: the last X register holds its value, one past it panics, a goal
  with 201 arguments panics.

## Found on the way, not changed

* **Shared compiler, small clauses too:** in
  `findall(f(X, _), (member(X, [1, 2]), call(q, X)), L)` the template's own
  variable lives in an X register across `call/2`, and `q/1` may overwrite it.
  The answer then holds a value of `q/1` in place of a fresh variable.
