<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
<!-- Copyright (c) 2026 John William Creighton (s243a) -->

# Rust WAM: Stage-2 regions and the lowered tier on cells (R5, D152)

**Date:** 2026-12-14. **Ledger:** D152 in
`docs/proposals/JS_TARGETS_PARITY_PUNCHLIST.md`. **Design:**
`docs/proposals/wam_rust_heap_cell_rewrite_design.md` (§8, §12 R5 row,
§14). **Builds on:** R4 (D151, `docs/reports/wam_rust_r4_native_builtins.md`),
G0 (D137, `docs/reports/wam_rust_g0_native_sort_region_prototype.md`).
**Soundness gates:** `docs/reports/wam_rust_stage2_kimi_soundness_review.md`.
**Branch:** the long-lived rewrite branch (`wam-rust-heap-cells`).

**What:** phase R5 of the design. The Stage-2 regions and the lowered tier
run on the cells of the heap-cell machine (`CellWam`) instead of on the
bridged `Value` coprocessor; the bridge's export memo (R4) is retired; the
T9 fact tables are enumerated natively too (R4's item 7, half of it).

**Result:** the pkg_resolver makes **no bridged call at all**, per resolve
and over both differentials (R4: 40 per resolve, 9,506 over the term
differential). **Ir per warm resolve on cells: N=40 5.32 M vs 16.99 M on the
`Value` machine (3.2× fewer), N=5000 85.90 M vs 375.80 M (4.4× fewer)**; at
R4 8.37 M / 367.43 M. N=5000 is inside G0's revised projection (71–92 M).
Wall and peak RSS follow (§5.2): at N=5000 the warm resolve takes 7.4 ms
(`Value`: 69.2 ms) and the cold one 12.3 ms (63.5 ms), peak RSS 65.1 MB
(73.3 MB); at R4 the cells were slower than `Value` (75.4 / 86.1 ms,
93.8 MB).
Every gate is byte-identical to the `Value` machine.

## 1. Commits

| commit | what |
| --- | --- |
| `45a3cfd` | the nine regions natively on cells (`cell_regions.rs`, `cell_regions_tests.rs`); generated `lowered_region(key)`; `identical` on the inline pair stack |
| `8e3a383` | the lowered tier's cell twins (emitter), `lowered_call_cells`, `cell_lowered.rs` (twin runtime API, `lowered_dispatch_cells`); `tests/test_wam_rust_r5_lowered_cells.pl` |
| `97d2fbd` | the export memo retired |
| `b926464` | T9 fact tables natively on cells (generated `fact_table_rows`); fact-table cases in the R5 harness |
| `c8cb6f2` | `is_cons_functor` rejects by first byte; `compare_std` descends into a same-functor pair's first argument and compares atoms inline |
| (docs) | this report, ledger row D152 |

## 2. The regions on cells

`templates/targets/rust_wam/cell_regions.rs.mustache`, a child module of
`cell_wam`. The generator emits `lowered_region(key) -> u8` next to
`lowered_call`/`has_lowered`: the region id of each key `lowered_call`
routes to a region (from the arm's `vm.region_*_dispatch` method, so the
genrec arms are covered and a lowered function of another program with the
same key is not). `CellWam::call_named` runs `native_region(id, cont)`:
`Some(ok)` answers (on success `pc` = `cont`), `None` declines and the
predicate runs interpreted from its label, exactly as after a bridged
region's decline. With `native` off (`UW_WAM_CELLS_BRIDGE_ALL=1`) the region
is bridged as before (the reference in the tests).

Ported (all nine, in the order G0 recommended, then by weight):
`key_dep_rows/3` (+ `dep_to_req/3`), `group_keyed/2` (+ `same_key/4`, G0's
template), `key_pkg_rows/3`, `build_tree/4`, `tree_lookup/3`,
`filter_satisfies/3`, `matching_versions/4` (+ `satisfies/2`,
`version_lt/2` and the whole `segs_lt`/`order_lt`/`order_val` chain),
`matching_deps/4`, `dep_breaks/5` (+ `dep_breaks_need/4`, `selected_ver/3`).

What each port keeps from the `Value` region (state.rs), on the shape the
bridge's copy-out gave it:

- **the walk**: a `LIS` cell, or a structure with a cons name and two
  arguments (the copied-out `Value::List` or `"[|]/2"` structure), `[]` ends
  it, anything else declines, in the same order of checks, so every input
  that declined still declines and every answer is the same;
- **functor tests** by id first, then by `functor_of_sym`'s rule on the name
  text (a name that itself ends in `/<arity>` is read as the copy-out reads
  it);
- **`terms_identical` is `identical`** (`==/2`), never `compare_std`;
  `region_std_order` (tree_lookup's `compare/3`) is reproduced on the
  copied-out shape: integers, atoms by text, compounds by arity, name and
  arguments, a partial list as `'[|]'(H, T)`, and a proper list, float,
  Bool or variable declines;
- **integers** are `INT` or BigInt boxes (`Value::Integer` both);
- **results** are built with `mk_str`/`mk_list` from the input's own cells
  (shared, not copied), in the order the `Value` region builds them; the
  output register is bound by one `unify`.

One documented residual (R2a/R4's): a functor whose name itself ends in
`/<arity>` (`'v/3'(1, 2, 3)`) is renamed once more by the bridge's copy-out,
so a bridged region returned `v(1, 2, 3)` for an element it passes through;
the native region returns the element's own cell. Both answers are pinned
by a lib test; the gates never build such a name.

### 2.1 Snapshot and the soundness gates (G-1…G-5)

Each region opens one `REGION` scope (design §8: trail top, H, box top,
`var_counter`; no registers, no environment; neither B0 nor the floor) before
it reads its arguments. A decline rewinds and closes it; a success closes it
(the bindings stay; the trail entries made while it was open stay for the
caller's backtracking); a failure rewinds and closes it, as the bridge's
`ATTEMPT` scope did. Re-checked against the scope protocol:

| gate | `Value` region (state.rs) | on cells |
| --- | --- | --- |
| G-1 live set at the resume point | one rollback point (entry); A1..An read into locals, no register written; three-scalar snapshot | the same rollback point and locals; the scope records H, trail, boxes and `var_counter`, and every cell a result is built from predates the scope, so a rewind leaves no dangling reference. No frame, no CP to pin it |
| G-2 no leaked choice point | none pushed, no interpreted callee; CP depth asserted | none pushed (debug-asserted after every region), no interpreted callee; off-shape input declines |
| G-3 cut across tiers | the regions' cuts and `->` are Rust `if`s; no barrier crosses | unchanged; `REGION` sets neither B0 nor the floor, so no barrier is created or restored |
| G-4 at most one solution | proven per region from cuts and committed bodies | unchanged (the same Rust control flow) |
| G-5 activation identity, own-CP invalidation | vacuous (no resume-state CP) | vacuous |

The lowered tier's twins (§3) keep the same argument: their clause, ITE
and dispatch scopes are the snapshots the review asked for (G-1), the
dispatch guard is the runtime post-call check (G-2), the dispatch scope sets
B0 and the floor at its entry and restores both (G-3), and a twin never
leaves a resume-state CP (a CP left behind rolls the call back and declines,
G-4/G-5).

### 2.2 Tests

`cell_regions_tests.rs` (10 lib tests): each region natively and bridged on
fresh machines, the same arguments, comparing the outcome (decline, failure,
or the arguments copied out with variable names); a decline must leave H,
the trail, the scopes and the CP stack as they were. Inputs: ~16,000 random
resolver-shaped calls with noise reaching every decline (open and partial
lists, `[]` as a structure, unbound and off-shape elements, floats, BigInts,
`v/2`, a nullary `gte`, a bound output), the version-order edge cases
(`v/3` and `deb/3` with `~`, letters, padding and an open segment list), plus
a test that the native result shares the input's variables and the
`/<arity>` residual.

## 3. The lowered tier on cells

The lowered emitter (`wam_rust_lowered_emitter.pl`) emits every lowered
function twice: for the `Value` machine (text unchanged) and as a cell twin
`lowered_<p>_<n>_cells(vm: &mut CellWam)` with the same structure (the T4
clause scope, the F11 loop and its per-iteration scope, the ITE condition
scopes, the T5 cascade and T6 match). A twin's instructions are the shared
instruction table's own literals (`wam_line_to_rust_instr/4`, now exported),
each run through the cell machine's step arm (`lo_exec`) with its constant
pre-encoded once per site in a `static` (`lo_prep`: an atom or small integer
as an immediate cell, `[]` as nil, any other constant imported at use; the
functor id; the frame size of `allocate`). So a twin has the interpreter's
semantics for every instruction by construction. `call`/`execute` run the
callee nested under a backtrack floor at the call (`lo_call`/`lo_execute`),
as the `Value` twin's nested `run()`.

`templates/targets/rust_wam/cell_lowered.rs.mustache` is the runtime API:

- clause scopes are `CLAUSE` scopes; ITE condition scopes are
  `LOWERED_ITE` whose rewind also restores E (a condition whose callee failed
  may leave the callee's frame on top, bug-fix B5; the `Value` rollback
  restores its stack snapshot);
- `lowered_dispatch_cells` is `lowered_dispatch` on cells: a
  `LOWERED_DISPATCH` scope (floor and B0 at its entry, cp 0 inside, the
  pending cut barrier cleared and restored); when the twin leaves a choice
  point the scope is rewound and closed and the predicate runs interpreted;
- **one deliberate difference, compensated:** a cell clause scope's rewind
  removes the choice points a failed attempt left (the `Value` snapshot keeps
  them, and its guard then declines the whole call). A rewind that removes
  one marks the running dispatch tainted, and it declines too, so the
  outcome is the same (pinned by `r5l_tp/2` and `r5l_tq/2`, whose first
  clause leaves a `member/2` choice point and fails: without the taint the
  twin would commit to the second clause);
- the T5/T6 guards (`match_reg_atom`, `match_reg_atom_str`, `lo_reg_is`)
  answer as `WamState`'s.

The generator emits `lowered_call_cells` (the D55/F11 bank's arms for the
twins; regions go by `lowered_region`); `call_named` uses it whenever
`native` is on, so the lowered tier is never bridged.

`tests/test_wam_rust_r5_lowered_cells.pl` compiles one program with every
lowered shape (deterministic, ite_lowered, T4, T5 with atom and integer
keys, T6, F11) plus a T9 table and its callers, and runs 50 queries (a)
through each lowered function under its dispatch guard on both machines
(`WamState::lowered_dispatch(f)` vs `CellWam::lowered_dispatch_cells(f_cells)`,
outcomes equal, the two taint pins decline on both) and (b) interpreted from
the label on both machines against SWI-Prolog; the interpreted cell runs
dispatch the twins (11 calls) and make no bridged call. The existing lowered
harnesses (t4/t5/t6, f11_tail_loop, lowered_ite_exec, lowered_dispatch,
cut_semantics) pass on cells (`UW_WAM_CELLS=1`), and `lowered_dispatch`'s
probes now dispatch the twins natively (`lowered_calls` in the delegated
stats line; only `write/1` and `nl/0` bridge there).

Not changed: the F11 bank still tries the recursive clause first, so an F11
loop over a partial list (`r5l_len([a|_], 0, N)`) loops on both machines
(the harness avoids it; a pre-existing `Value` behaviour).

## 4. The export memo, and T9 fact tables

**Export memo retired.** With the regions and the lowered tier native the
pkg_resolver bridges nothing, so R4's memo (`CellWam::export_memo`,
`memo_by_hi`, `CellMachine::memo_low`, the import session's canonical flag,
the result registration in `harvest`) has nothing to serve: removed. The
bridge copies its arguments out afresh on every call (`export_named`), for
the cold builtins that still use it. Peak RSS at N=5000 is now below the
`Value` machine's (§5.2; R4: 95.4 MB vs 71.5 MB).

**T9 fact tables.** The generator emits `fact_table_rows(pred)` (the
table's rows and first-argument index); `call_named` enumerates them on
cells (`fact_table_native`): today's `fact_table_attempt` (the index bucket
of a bound atomic A1 by `fact_index_key`, else every row, in order; each
candidate in an `ATTEMPT` scope; a success with candidates left converts
the scope into the table's choice point, `Redo::Fact`). An unwritten
argument register still bridges.

## 5. Gates and performance

### 5.1 Gates (cells default, after every commit)

| check | result |
| --- | --- |
| `bash examples/pkg_resolver/rust/build.sh` | builds |
| term differential | 2600 / 0 / 0 |
| term corpus | 51/51 |
| byte identity: release binary on `.diff_out/cases.jsonl`, cells vs `UW_WAM_VALUE=1` | `cmp`-identical |
| byte identity: scale `--bench` stdout N=40, N=5000, cells vs `Value` | `cmp`-identical |
| store lane (`rust_store/build.sh`, indexed) | 503 / 0 / 0, output `cmp`-identical to `UW_WAM_VALUE=1` |
| store corpus | 51/51, identical to the term corpus |
| lib tests | 367 default, 371 `--features paranoid` at `45a3cfd` and `8e3a383`; 366 / 370 from `97d2fbd` (the memo's three tests became two) |
| harnesses on cells (`UW_WAM_CELLS=1`): r4_native_builtins, baseline_fixes, r0a_clause_cps, register_restore, first_arg_dispatch, r1_encoding, bugfix_batch_1, lowered t4/t5/t6, f11_tail_loop, lowered_ite_exec, lowered_dispatch, cut_semantics, the new r5_lowered_cells; from `b926464` also stream_swi_parity, dynamic_builtins, par_aggregate_exec, fact_table_callsite_exec | all pass |
| CI rust conformance smoke (22 programs, `CONFORMANCE_TARGETS=rust`, on cells) | pass; the same two tolerated xfails (`findall_fresh`, `nan_ident`) |

Unchanged pre-existing failures (the same at the R4 head, on the `Value`
machine, not run on cells): `test_wam_rust_target.pl` (lmdb options, the
runtime parser bridge), `test_wam_rust_fact_table_emit.pl`,
`test_wam_rust_parallel_aggregate_gate.pl`,
`test_wam_rust_boundary_lowering.pl`, and the `fact_table_exec` /
`repeated_key_fact_exec` drivers (they still build `Value::Unbound` from a
`String`).

### 5.2 Performance

Method as in R4: callgrind Ir per warm resolve = (Ir(1+k) − Ir(1)) / k on a
scratch copy of the generated crate whose shim repeats `call_pred`
in-process and checks every answer (k=10 at N=40, k=2 at N=5000); release
build, mimalloc on. Wall: the first resolve of a process (cold) and the
median of resolves 2–11 (warm), medians of 5 processes; peak RSS is the
process `VmHWM` after one resolve, median of 5. A shared 4-core container;
wall numbers are indicative.

Ir per warm resolve:

| step | N=40 cells | N=40 `Value` | N=5000 cells | N=5000 `Value` | bridged calls / warm resolve |
| --- | ---: | ---: | ---: | ---: | ---: |
| R4 head (`0c366f6`, re-measured) | 8.37 M | 16.93 M | 367.43 M | 374.92 M | 40 (all region calls) |
| + regions native (`45a3cfd`) | 5.57 M | 16.93 M | 103.85 M | 374.94 M | 0 |
| + lowered twins, memo retired, T9 native (`b926464`) | 5.57 M | 16.99 M | 103.82 M | 375.80 M | 0 |
| + `is_cons_functor` fast reject, `compare_std` descent (`c8cb6f2`) | **5.32 M** | 16.99 M | **85.90 M** | 375.80 M | 0 |

(The lowered tier and T9 do not occur in the resolver: their steps change
its Ir by nothing; the memo was already idle once no call bridged.)

Wall and memory (`--bench`; same box, same session, R4 head and final
build measured back to back):

| N | build | `Value` cold | cells cold | `Value` warm | cells warm | `Value` peak RSS | cells peak RSS |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | R4 head (`0c366f6`) | 3.97 ms | 2.41 ms | 3.01 ms | 0.97 ms | 22.2 MB | 26.2 MB |
| 40 | R5 (`c8cb6f2`) | 4.41 ms | **1.12 ms** | 3.57 ms | **0.50 ms** | 22.1 MB | **22.0 MB** |
| 5000 | R4 head (`0c366f6`) | 66.9 ms | 86.1 ms | 70.0 ms | 75.4 ms | 73.4 MB | 93.8 MB |
| 5000 | R5 (`c8cb6f2`) | 63.5 ms | **12.3 ms** | 69.2 ms | **7.4 ms** | 73.3 MB | **65.1 MB** |

(At `45a3cfd`, regions only, under load from a concurrent harness run:
N=5000 cells 13.8 ms cold, 7.6 ms warm, 65.0 MB.)

**Reading.** The design's R5 target holds in both Ir and wall: at N=5000
the cell machine is 4.4× fewer Ir than the `Value` machine, 9.3× faster
warm and 5.2× faster cold, with 11% lower peak RSS (the base segment holds
the catalog in 2 MB of cells, and the region results no longer come back
through imports or sit in the memo). At N=40: 3.2× fewer Ir, 7× faster
warm, 3.9× faster cold, the same RSS. Against SWI's 17.5 ms reference
(G0) the N=5000 warm resolve is now ~0.4×.

Where a warm N=5000 resolve goes now (callgrind, after the perf step):
`compare_std` 43.5 M self (inclusive: the `sort/2` calls' stable sort
33.3 M and an aggregate's `dedup_by` 13.0 M; G0 measured 32 M for the sorts
alone), `mk_str` 9.1 M self (the regions' rows and trees), `identical`
7.3 M (`group_keyed`'s keys, `==/2`), the region walks (`rg_next` 3.7 M,
`view` 3.2 M), `call_named` 4.7 M self; `call_named` inclusive, which
inlines the region code, is 33.0 M, against the `Value` machine's ~140 M
of region tier.

Bridged calls over the whole term differential: 0 (R4: 9,506; 9,506 native
region calls, 0 declines). Store differential: 0 (as at R4).

## 6. Remaining bridge surface

In the pkg_resolver (both lanes): **none.** In general:

- **cold builtins** not ported at R4 (`write/1`, `nl/0`, the `format`
  family, `between/3`, `succ/2`, `atomic_list_concat/2,3`, `sub_atom/5`,
  `term_variables/2`, the OS, stream, time, random and process builtins,
  global variables, `current_predicate/1`, `predicate_property/2`, ...);
- **foreign predicates and kernels**: `CallForeign`/`execute` of a foreign
  predicate other than a native `seek_fact` stream, the CSR `LookupSource`,
  `boundary_cache.rs`, `lazy_category_parents.rs`, and the kernels the six
  hybrid wrappers drive through `KernelDriver` (the driver is on cells since
  R3; the kernel call itself is one `ATTEMPT` bridge call);
- the fallbacks that already existed: `retract/1`, `clause/2` and
  `read_term/2` when their native path declines, a fact table called with an
  unwritten argument register;
- with `native` off, everything above plus the regions, the lowered tier,
  the R4 builtins and T9.

## 7. What R6 and R7 must do

- **R6 (remove the old internals):** with nothing left on the bridge in the
  gates, the `Value` machine is reachable only through `UW_WAM_VALUE=1`, the
  bridge (cold builtins, kernels) and the lowered/region reference code. R6
  can remove `bindings`, the `Args` spine flags, the `"f/N"` functor syms
  and the register-name tables once the cold builtins either move to cells
  or keep a narrow, documented bridge; the `Value` twins of the lowered
  functions and the `Value` regions go with the `Value` machine (the cell
  tests compare against them today, so keep a frozen reference output
  instead).
- **Kernels on cells (R4 item 7, still open):** port
  `execute_foreign_predicate`'s kernels (category ancestor family, the
  boundary cache, `lazy_category_parents`) to deliver their results as
  cells, so `KernelDriver` stops bridging; the CSR source like `seek_fact`.
- **R7:** the store lane perf pass; base-segment reuse across resolves
  (copy-in is in the cold resolve: ~9 M of the N=5000 cold Ir); ITE live
  sets from the compiler. On the measured profile the next levers are
  `compare_std` (43 M: the two large sorts and an aggregate's dedup) and
  `mk_str` (a reserve-once row builder for the regions' output: three
  `-/2` per dep row).
- **Lowered tier perf:** the twins run each instruction through `step`,
  which is exact but not faster than the interpreter; inlining the simple
  register moves and `get_constant` (as the `Value` twin does) is possible
  once a lowered workload is in the gates.
