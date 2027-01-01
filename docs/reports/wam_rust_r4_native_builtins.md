<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
<!-- Copyright (c) 2026 John William Creighton (s243a) -->

# Rust WAM: native hot builtins on cells (R4, D151)

**Date:** 2026-12-13. **Ledger:** D151 in
`docs/proposals/JS_TARGETS_PARITY_PUNCHLIST.md`. **Design:**
`docs/proposals/wam_rust_heap_cell_rewrite_design.md` (§7.1, §7.2, §7.4,
§11, §12 R4 row, §14). **Builds on:** R3 (D150,
`docs/reports/wam_rust_r3_boundary_on_cells.md`), G0 (D137). **Branch:** the
long-lived rewrite branch (`wam-rust-heap-cells`).

**What:** phase R4 of the design: the hot builtins run on the cells of the
heap-cell machine (`CellWam`) instead of being bridged to the `Value`
coprocessor, with today's semantics, quirks included. With them, two bridge
calls that only declined are gone, and the bridge keeps an export memo so
the region tier (still bridged, R5's scope) stops copying catalog-sized
terms out again on every call.

**Result:** the pkg_resolver no longer bridges any builtin. Per warm resolve
the cell machine makes 40 bridged calls (all Stage-2 region calls), down from
561; over the whole term differential 9,506 bridged calls (all region calls)
instead of 529,601; the store differential makes none (314,445 at R3). **Ir
per warm resolve on cells is now below the `Value` machine at both sizes:
N=40 8.38 M vs 16.93 M (−50.5%), N=5000 367.5 M vs 374.9 M (−2.0%)**; at R3
it was 22.11 M and 1,384.05 M. All gates are byte-identical to the `Value`
machine. Wall time does not follow Ir at N=5000 (§5.2).

## 1. Commits

| commit | what |
| --- | --- |
| `9ebb02f` | infrastructure (`cell_builtins.rs`, `CellWam::native`, native redo records and stats); `member/2` with its redo, `memberchk/2`, `is/2` and the six arithmetic comparisons, `==/2`, `\==/2`, the `@<` family, `compare/3`, `sort/2`, `msort/2`, `sort/4`, `keysort/2`, `list_to_set/2` |
| `e3e888d` | type tests, `append/3`, `reverse/2`, `length/2`, `nth0/3`, `nth1/3` (with redo), `last/2`, the `sum_list` family, the text builtins (`atom_concat/3` with its split-mode redo, `number_string/2`, `split_string/4`, `atom_string/2`, `atom_length/2`, `atom_codes/2`, `atom_chars/2` and their `string_` aliases); generated `label_not_builtin` and `has_fact_table` remove two declining bridge calls |
| `166276c` | the bridge's export memo (import-side registration of results); `compare_std` on an inline stack with G0's same-tag fast paths |
| `e1511f2` | the import recognises canonical results itself; grouped memo eviction |
| `70a8159` | `functor/3`, `arg/3`, `=../2`, `copy_term/2` |
| `272ca82` | `tests/test_wam_rust_r4_native_builtins.pl`: SWI comparison on both machines |

## 2. The native builtins

### 2.1 Shape (design §7.1)

`templates/targets/rust_wam/cell_builtins.rs.mustache`, a child module of
`cell_wam` (so it reaches the machine's private items), with its tests in
`cell_builtins_tests.rs.mustache`. `exec_builtin` asks
`native_builtin(op, arity)` before bridging. A port returns `Option<bool>`:
`Some(ok)` is the answer; `None` declines, nothing has happened, and the
bridge answers. A port declines the inputs whose answer depends on a part of
today's semantics it does not reproduce, so the bridged answer stays the
reference there and the native path is exact everywhere else:

- an argument register that was never written (today's `get_reg_raw` gives
  `None`, and each builtin has its own answer for that) — except where the
  answer is simply failure;
- in arithmetic, an atom whose name starts with `A`, `X` or `Y` (today's
  `eval_arith` reads it as a register name);
- `length/2` and `functor/3` asked for more than 2^24 fresh variables;
- in `append/3`'s prefix/suffix comparison, a structure with a cons name
  (`'[|]'(a, b)` as a `STR`, which copies out under a different name than a
  list).

`CellWam::native` (default on; `UW_WAM_CELLS_BRIDGE_ALL=1` turns it off)
gives the R3 behaviour for A/B and is how the tests obtain the bridged
answer. Native calls and redos are counted (`native_calls`, `native_redos`
in `stats_report`; by name with `UW_WAM_CELLS_STATS`).

A native choice point is an `ATTEMPT` scope opened before the candidate's
unification and converted with `push_cp_from` on success (scope before
candidate, §5.6), with a `Redo::Native` record: `member/2` (the element cell
`x` and the next cons cell), `nth0/nth1` with an unbound index (the element
cells, shared by `Arc`), and `atom_concat/3` in split mode (the characters,
shared). All their cells existed before the scope opened. Today's protocol is
kept exactly: a choice point is pushed before every candidate but the last,
and a failed candidate backtracks into the next one, so the answers, their
order and when a choice point is left are today's. A candidate that cannot
unify at the top (`may_unify`: two different atoms or integers, different
functors, a tag mismatch; `atom_concat/3`: a bound part that is not the
atom of that text) is skipped without opening a scope, which gives the same
answers.

### 2.2 Semantics kept (design §7.2)

Each port reproduces the `Value` builtin as `wam_rust_target.pl` generates
it, on the shape today's copy-out (`deref_heap`, and the bridge's
`to_value`) gives a cell: a proper list is a `Value::List`, a partial list a
nested `"[|]/2"` structure, `[]` the atom.

| builtin | today's rule kept |
| --- | --- |
| `member/2`, `memberchk/2` | proper list only (a partial list, `[]` or a non-list fails without error); unify first-to-second |
| `is/2`, comparisons | (until D177, see `wam_rust_number_types.md`) every expression is an `f64` (`+ - * / // mod **`, unary `- abs`; `/` and `//` and `mod` fail on a zero divisor; a numeric atom parses with `str::parse::<f64>`); a result within `f64::EPSILON` of a whole number binds an integer (`round() as i64`, saturating); a bound left side compares as `f64`; `=\=` is false on NaN; an unbound or non-numeric operand fails (no error) |
| `==/2`, `\==/2` | `identical` (R2a) |
| `@<` family, `compare/3` | `compare_std` (R2a: Float before Integer, 2^53 neighbours Equal, `[a]` Equal to `f(b,c)`, ...) |
| `sort/2`, `msort/2` | G0's design: the deref'd element cells, `sort_by(compare_std)` (std's stable sort, so non-transitive comparisons take today's path), `dedup_by(compare_std == Equal)` with today's argument order, one `mk_list` |
| `sort/4` | key 0 = the element; a structure's argument or a list's head (1) / tail (2) otherwise, the element itself when it has no such key; `@<`/`@=<`/`@>`/`@>=` |
| `keysort/2` | every element a `-/2` by display name, else fail |
| `list_to_set/2` | unify-and-commit against earlier kept elements (`builtin_unify_member`) |
| `append/3` | both inputs known: concatenation (sharing the second list's spine); else with a proper third list, a known first list that is its prefix by `Value ==` gives the rest, a known second list that is its suffix gives the front; no enumeration (`append(X, Y, [1,2])` fails, as today) |
| `length/2` | proper list (or `[]`) gives its length; an unbound list and a non-negative integer give fresh `_L` variables (pre-increment); a partial list fails |
| `nth0/3`, `nth1/3` | integer index selects; unbound index enumerates with a redo choice point |
| `sum_list` family | integers and floats only; integer-only lists give an integer (wrapping sum, as the release build); floats summed by `Iterator::sum` |
| type tests | on the copied-out shape (`atom([])` is true, `is_list([])` false: `[]` is the atom on cells, as on the bridge) |
| `functor/3`, `=../2` | construction normalises the name as the bridge's import does (`functor_of`; a cons name at arity 2 builds a list cell), fresh `_F` arguments; a proper list's name is `'.'`, a partial list's `'[|]/2'` |
| `arg/3` | argument N of a structure, head (1) or tail (2) of a list; no enumeration |
| `copy_term/2` | `copy_fresh` (`_C`, shared variables) |
| text builtins | `value_atomic_text` (atom name, integer digits, float `{}`, `true`/`false`); `atom_concat/3` joins when both parts are atomic, else enumerates the splits of an atomic whole; `number_string/2` parses the trimmed text as `i64` then `f64`; `split_string/4` splits at any separator character and trims pad characters; `atom_codes/2` takes each code `as u32` |

Documented residual (also R2a's): a functor whose *name itself* ends in
`/<arity>` (`'-/2'(b, 1)`, made from the atom `'-/2'`) is renamed by
today's copy-out once more. A bridged builtin that returns its input
elements (`keysort/2`) returned renamed copies; the native one returns the
element cells. A test pins both answers.

### 2.3 Bridge calls that only declined

- **A meta-called program predicate.** `call_goal_key` asked the builtin
  table first, which bridged every key that is not a cell-native builtin, so
  `maplist(is_v3, Vs)` bridged each element only to decline (13 calls per
  resolve, 4,069 over the differential, 3,189 `is_v3_store/1` on the store
  lane). The generator now emits `label_not_builtin(key)`: true for a
  program key whose name no builtin family's code contains as a string
  literal (`rust_builtin_route/2` gives route 10), which
  `WamState::execute_builtin` can never claim. Such a key skips the table.
- **The fact-table route.** A by-name call to a non-label predicate (a
  dynamic predicate on the store lane) bridged to `fact_table_call`, which
  declined when the program has no fact tables: 34,988 declined bridge calls
  on the store differential. The generator now emits `has_fact_table(pred)`
  next to `fact_table_call`; the route is taken only for a fact table.

## 3. The bridge's export memo

After the ports, what is left on the bridge in a resolve is the Stage-2
region tier (R5): 40 calls per resolve (`tree_lookup/3` 24,
`filter_satisfies/3` 10, `build_tree/4` 2, `group_keyed/2` 2, `key_dep_rows/3`
1, `key_pkg_rows/3` 1). At N=5000 its cost was the copy-out: each call
rebuilt its catalog-sized arguments as fresh `Value` trees (to_value plus
`term_vars`, ~620 M Ir per resolve), whose spines the coprocessor's
`deref_heap` then walked again (they carry no stability mark), and dropped
them afterwards; `tree_lookup/3` copied the whole tree out 24 times.

The bridge now keeps an **export memo** (`CellWam::export_memo`):

- **Entries.** A ground compound the bridge copied out, keyed by its cell
  address: an argument root, or a compound element of a list argument, with
  the highest heap address the copy-out read (structure cells, list cells,
  and the cells of bound variables on the way) and the `Value`. A copy-out
  reaching such a position takes the entry (an `Arc` clone) instead of
  building the term. The `Value` keeps its spines alive, so the
  coprocessor's `deref_heap` marks them stable once and short-circuits
  afterwards.
- **Results.** A region's result is recorded when the bridge imports it if
  it is canonical (the `Value` `to_value` would build again from its cells:
  no variable, no name the import normalises, no cons spelled as a
  structure, no empty `Value::List`, no nullary structure); the import
  session flags non-canonical values as it goes. A list result's compound
  elements are recorded too, so the rows one region returns, sorted by the
  native `sort/2` into a new list, reach the next region without being copied
  out again, and the tree `build_tree/4` returns is never copied out for
  `tree_lookup/3`.
- **Validity.** Ground cells change only when the heap is truncated or a
  trail undo restores a cell. `CellMachine::memo_low` records the lowest
  address either reached (in `truncate_heap` and `undo_trail`; `adopt` and
  clones reset it to 0). Before each bridged call the entries whose highest
  address is at or above it are dropped (a `BTreeMap` from highest address
  to cell addresses, so the cost is proportional to what is dropped) and the
  mark is reset. An entry below the base segment survives `reset_query`, so
  catalog subterms are reused across resolves of the same catalog.
- **Checks.** The paranoid build compares every memo hit with a fresh
  `to_value` (text and structure); the paranoid term differential and the
  `--bench` outputs at N=40 and N=5000 are `cmp`-identical to the `Value`
  machine with it. Lib tests pin eviction by truncation (a different term
  built at the same address) and by an undone binding inside a memoised
  term, and the registration of a result and its elements.

`compare_std` keeps its pending pairs on an inline stack (16 pairs, then a
heap spill) instead of allocating per comparison, and takes G0's same-tag
fast paths (atom/atom by text, int/int as `f64` so the 2^53 quirk stays,
same-functor structures skip the arity and name tests).

## 4. Tests

| suite | what | result |
| --- | --- | --- |
| `cell_builtins_tests.rs` (new, 12 tests) | every port against the bridged builtin (`native` on vs off on fresh machines; the answer sequence with every redo, the arguments copied out with variable names, a thrown ball; the native path must not decline on the edge cases): member/memberchk (17 edge cases + 400 random), arithmetic (23 + 1,500 random expressions: big and small integers, NaN, infinities, numeric atoms, unknown operators, zero divisors, the `"op/2"` spelling), identity/order (11 quirk pairs × 7 builtins + 1,400 random), the sort family (21 + 1,200 random lists incl. partial lists and shared variables; `list_to_set/2` on renamed-apart variables), type tests and list builtins (48 + 900 + 1,200), text builtins (55 + 1,200), functor/arg/univ/copy_term (44 + 1,200); `member/2`'s redo is native and leaves no choice point on the last element; the `/arity`-suffix residual; export-memo eviction and registration (3) | pass |
| generated crate `cargo test --release --lib` | | 357 default (345 at R3), 361 `--features paranoid` (349) |
| `tests/test_wam_rust_r4_native_builtins.pl` (new) | 28 programs over the ported builtins where today's runtime agrees with SWI-Prolog, each run by its WAM label on the `Value` machine and on cells (`UW_WAM_CELLS=1`) against SWI | 56/56 |

## 5. Gates and performance

### 5.1 Gates (cells default, after every commit)

| check | result |
| --- | --- |
| `bash examples/pkg_resolver/rust/build.sh` | builds |
| term differential | 2600 / 0 / 0; `rust.jsonl` and the release binary's output on `.diff_out/cases.jsonl` `cmp`-identical to `UW_WAM_VALUE=1` and to the frozen `Value` output of the R3 head |
| term corpus | 51/51 |
| scale `--bench` stdout N=40, N=5000 | `cmp`-identical to the `Value` machine |
| store lane (`run_differential_rust_store.sh`, indexed) | 503 / 0 / 0, `cmp`-identical to `UW_WAM_VALUE=1` |
| store corpus | 51/51, identical to the term corpus |
| design §12 R4 exit gate: no bridged builtin above 1% at N=5000 | no builtin is bridged at all (the 40 bridged calls are region calls) |
| lib tests | 357 default, 361 paranoid |
| paranoid shim on cells | term differential and `--bench` N=40/5000 `cmp`-identical (memo hits checked) |
| harnesses on cells (`UW_WAM_CELLS=1`): baseline_fixes, r0a_clause_cps, register_restore, first_arg_dispatch, r1_encoding, bugfix_batch_1 | all pass (exit 0) after every commit |
| further harnesses on cells at the final commit: lowered t4/t5/t6, f11_tail_loop, lowered_ite_exec, lowered_dispatch, cut_semantics, stream_swi_parity, dynamic_builtins, par_aggregate_exec | all pass (exit 0) |
| CI rust conformance smoke (22 programs, all queries, `CONFORMANCE_TARGETS=rust`) | pass on the `Value` machine and on cells (`UW_WAM_CELLS=1`), the same two tolerated xfails as R3 (`findall_fresh`, `nan_ident`) |

### 5.2 Performance

Method as in the R3 report §5: callgrind Ir per warm resolve =
(Ir(1+k) − Ir(1)) / k on a scratch copy of the generated crate whose shim
repeats `call_pred` in-process and checks every answer (k=10 at N=40, k=2 at
N=5000); release build, mimalloc on. The `Value` column is re-measured with
every step (it does not change: R4 touches no `Value`-machine code).

| step | N=40 cells | N=40 `Value` | N=5000 cells | N=5000 `Value` | bridged calls / warm resolve |
| --- | ---: | ---: | ---: | ---: | ---: |
| R3 head (`aa51ee0`, R3 report) | 22.11 M | 16.92 M | 1,384.05 M | 375.70 M | 561 (incl. 56 redos) |
| `member/2` + redo, `memberchk/2` | 19.65 M | 16.99 M | 1,381.62 M | 375.77 M | 282 |
| + arithmetic, identity, order, sort family (`9ebb02f`) | 17.00 M | 16.94 M | 1,203.87 M | 374.92 M | 93 |
| + type tests, list and text builtins, no declining calls (`e3e888d`) | 15.75 M | 16.99 M | 1,130.84 M | 375.80 M | 40 |
| + export memo, `compare_std` (`166276c`) | 8.76 M | 16.93 M | 408.89 M | 374.88 M | 40 |
| + canonical results flagged by the import (`e1511f2`) | **8.38 M** | 16.93 M | **367.47 M** | 374.92 M | 40 |

(`70a8159` ports builtins the resolver does not call; the hot path is
unchanged.)

Bridged calls per warm resolve by route, R3 → now: `member/2` 223 → 0,
`is/2` 73 → 0, `=</2` 64 → 0, bridged redos 56 → 0, `append/3` 28 → 0,
`sort/2` 23 → 0, `==/2` 14 → 0, `is_v3/1` 13 → 0, `reverse/2` 10 → 0,
`=:=/2` 8 → 0, `</2` 7 → 0, `length/2` 2 → 0; region calls 40 → 40. Over the
term differential (2600 resolves): 529,601 bridged calls (267,119 redos) →
9,506 (all region calls: `matching_deps/4` 3,952, `matching_versions/4`
3,081, `dep_breaks/5` 914, `tree_lookup/3` 792, `filter_satisfies/3` 359,
`build_tree/4` 136, `group_keyed/2` 136, `key_dep_rows/3` 68,
`key_pkg_rows/3` 68) and 248,660 native calls with 19,126 native redos.
Store differential: 314,445 bridged calls (92,820 redos) → 0; 183,448
native calls (`atom_concat/3` 53,007, `number_string/2` 34,987, `atom/1`
32,023, `split_string/4` 18,490, `==/2` 13,797, `member/2` 7,005, ...),
2,791 native redos, 16,675 native seeks.

Where a warm N=5000 resolve goes now (callgrind, self cost): importing the
region results back (`ImportSession::cell`, ~57 M), the region tier itself
on the coprocessor (~130 M inclusive, the same work the `Value` machine
does), `compare_std` for the two large sorts (~51 M; G0's prototype measured
32 M for the same calls), the coprocessor's `deref_heap` of the results it
hands back (~40 M), the memo (~25 M), the native list builtins.

Wall time and memory (`--bench`, one resolve; warm = (T(1+k) − T(1))/k of
the repeating shim; medians of 5; a shared 4-core container):

| N | `Value` resolve wall | cells resolve wall | `Value` warm | cells warm | `Value` peak RSS | cells peak RSS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 3.21 ms | 1.69 ms | 2.58 ms | 0.93 ms | 21.5 MB | 23.5 MB |
| 5000 | 59.3 ms | 76.9 ms | 68.6 ms | 73.6 ms | 71.5 MB | 95.4 MB |

**Reading.** At N=40 the cell machine is 2.0× fewer Ir and 2.8× faster warm.
At N=5000 it is 2% fewer Ir but ~7% slower warm and 30% slower cold:
the remaining work is dominated by the bridged region tier, which now
imports large results into the heap (cell writes over a 2 MB+ working set)
and keeps them in the memo (~24 MB more peak RSS), costs Ir does not show.
The cold resolve also pays the catalog copy-in and the first copy-out of
every catalog term. R5's native regions remove the import and the memo's
reason to exist; G0 measured `group_keyed/2` at 6.7 M on cells against
60.2 M today.

## 6. Deviations and findings

1. **The export memo is a bridge optimisation, not a builtin port.** It was
   added because after the ports the region tier's copy-out dominated
   N=5000 (cells 1,130.8 M vs 375.8 M); without it R4 could not show the
   design's R4 exit gate in a profile that also contains R5's regions. It
   disappears with the bridge (R6).
2. **Two generated functions** (`label_not_builtin`, `has_fact_table`) next
   to `has_lowered` (R3), the same kind of membership test.
3. **The `/arity`-suffix residual** of §2.2 (exotic names only).
4. **`is_list([])` is false on cells** (`[]` is an atom), as it already was
   on the bridge and for a `put_constant []` on the `Value` machine; the
   SWI harness avoids it. Likewise `atom_codes(X, [])` fails.
5. **Unused CP state.** `atom_concat/3` in split mode still leaves a choice
   point after its match when later splits exist (they can only fail), as
   today; a lowered or determinism-checking caller sees the same thing.

## 7. Remaining bridge surface

- **Stage-2 regions and the lowered tier** (R5): 40 calls per resolve; all
  of the remaining bridged calls of both differentials.
- **Every builtin not listed in §2** stays bridged (it is not reached by the
  gates): `between/3`, `select/3`, `succ/2`, `plus/3`, `\=/2`, `numlist/3`,
  `atomic_list_concat/2,3`, `atom_number/2`, `sub_atom/5`, `char_code/2`,
  `upcase_atom/2`, `pairs_*`, `delete/3`, `exclude`-style list utilities not
  in the meta layer, `term_variables/2`, `numbervars/3`, `=@=/2`,
  `unifiable/3`, `format`-family and every OS, stream, time, random and
  process builtin, the global variables, `current_predicate/1`,
  `predicate_property/2`.
- **Foreign predicates and kernels** (item 7 of R4, not done): T9 fact tables
  (`fact_table_call` → `<fn>_run`), the CSR `LookupSource`,
  `boundary_cache.rs`, `lazy_category_parents.rs`, the hybrid wrappers'
  kernels behind `KernelDriver`, `Execute` of a foreign predicate. One
  `ATTEMPT` bridge call each, as at R3.

## 8. What R5 must do

- **Native regions on cells** (design §8): `matching_deps/4`,
  `matching_versions/4` and `dep_breaks/5` carry most of the differential's
  bridged calls; `build_tree/4`, `group_keyed/2`, `key_dep_rows/3`,
  `key_pkg_rows/3`, `tree_lookup/3` and `filter_satisfies/3` the N=5000 cost
  (region work, the import of their results and the memo). Use `identical`
  for the regions' `terms_identical` (§7.2), not `compare_std`; G0's
  `group_keyed/2` is the template.
- **The lowered tier on scopes** (the `lo_scope_*`/`lo_ite_*` protocol is
  already emitted).
- With the regions native, drop the export memo (or keep it only for cold
  builtins) and measure peak RSS again.
- The foreign kernels and T9 fact tables on cells (§7), so `KernelDriver`
  calls them natively.
- `compare_std`: G0's 32 M for the two large sorts suggests another −15 M at
  N=5000 (fewer pushes for the first argument of a same-functor pair).
