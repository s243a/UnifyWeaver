<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
<!-- Copyright (c) 2026 John William Creighton (s243a) -->

# Rust WAM: lists in the standard order of terms (D159)

**Date:** 2026-12-25. **Ledger:** D159 in
`docs/proposals/JS_TARGETS_PARITY_PUNCHLIST.md`. **Follows:** D158
(`docs/reports/wam_rust_cells_findall4_forall_bagof_setof.md`), which fixed
the same fault for meta-called setof/3 and bagof/3.

## The fault

On both machines a proper list compared Equal to every other compound of
arity 2, whatever the two held. So `compare(O, [a], h(a,2))` gave `=`, and
everything built on the comparison was wrong:

* `sort/2`, `sort/4` with `@<` or `@>` and the setof/3 the compiler inlines
  dropped elements: `sort([[a], h(a,2)], L)` gave one element.
* `msort/2`, `keysort/2` and `predsort(compare, ...)` left such elements in
  input order. Equal was also not transitive (`[1] = h(1,1) = [2]`, but
  `[1] < [2]`), so the order of the other elements could be wrong too.

A partial list was already ordered by its functor name.

## The change

A list is the compound `'[|]'(Head, Tail)`, as in SWI-Prolog: arity first,
then the name `[|]`, then the arguments.

* `Value` machine: the list-against-compound arms of `term_compare` and
  `term_compare_derefed` (`wam_rust_target.pl`) compare the names when both
  arities are 2.
* Cells: `compare_std` uses the arm D158 added for `compare_exact`;
  `list_vs_str` is removed.

`compare_std` still differs from SWI-Prolog, and from `compare_exact`, in the
numbers (integers beyond 2^53, NaN, signed zero) and in `[]` among atoms. The
frozen `Value` reference is unchanged: no resolver output compares a list
with such a compound.

## Checks

* `tests/test_wam_rust_r4_native_builtins.pl`: six programs, on both
  machines, against SWI-Prolog (`order_lists`, `order_lists_ops`,
  `sorts_lists`, `sort_two`, `keyed_lists`, `setof_lists`).
* Lib tests: `compare_orders_lists_among_compounds` checks every pair in both
  directions with both comparators; the random model test
  `ref_model_compare_identical_variant` holds the two machines to the same
  order; the pinned answers in `cell_ref_tests` are updated.

## Found on the way, not changed

* `predsort/3` keeps elements its predicate calls `=`; SWI-Prolog drops them.
  Both machines.
* **Cells only:** the flat register file has 200 slots (`NREGS`), and a write
  to a higher X register is dropped without an error. A clause with about 50
  or more nested terms, such as `T = [f(0), ..., f(49)]`, then fails or loses
  part of a term. The `Value` machine runs it correctly. Fixed in D160
  (`docs/reports/wam_rust_register_limits.md`).
