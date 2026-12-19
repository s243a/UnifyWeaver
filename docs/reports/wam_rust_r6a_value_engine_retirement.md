<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
<!-- Copyright (c) 2026 John William Creighton (s243a) -->

# Rust WAM: retiring the old `Value` engine, first slice (R6a, D156)

**Date:** 2026-12-19. **Ledger:** D156 in
`docs/proposals/JS_TARGETS_PARITY_PUNCHLIST.md`. **Design:**
`docs/proposals/wam_rust_heap_cell_rewrite_design.md` (§12, R6 row).
**Builds on:** R5 (D152, `docs/reports/wam_rust_r5_regions_lowered_on_cells.md`,
§7 "What R6 and R7 must do").

**What:** the first slice of R6. The heap-cell machine (`CellWam`) is the
pkg_resolver default; this slice removes the parts of the old `Value`
machine (`WamState`) that can be shown to be unneeded, and keeps everything
else. The rule was the project owner's: remove only what is proven not
needed, keep anything uncertain, and say where the old engine can still be
found.

**Result:** two components removed (the `Value` Stage-2 regions, ~3,060
template lines with their unit tests, and the `UW_WAM_VALUE=1` switch of
the two pkg_resolver shims); the `Value` machine itself kept, because it is
still the harness drivers' default engine, the cells' bridge coprocessor and
the target of the `UW_WAM_CELLS` delegation. Every gate gives the same
counts as before; the pkg_resolver outputs are `cmp`-identical to the frozen
`Value` reference; no performance regression.

## 1. The last complete old engine

**main `f4f8c28`** (the merge of PR #4507) is the last commit with the
complete `Value` engine: the `UW_WAM_VALUE=1` shim switch and the nine
`WamState::region_*_dispatch` regions with their unit tests. To use it:

```bash
git worktree add ../uw-value-engine f4f8c28     # or: git checkout f4f8c28
cd ../uw-value-engine && bash examples/pkg_resolver/rust/build.sh
UW_WAM_VALUE=1 examples/pkg_resolver/rust/uw_resolve_wam/target/release/uw_resolve < cases.jsonl
```

## 2. Commits

| commit | what |
| --- | --- |
| `119756d` | frozen `Value` reference outputs (`tests/fixtures/wam_rust_value_reference/`) and `examples/pkg_resolver/rust/check_value_reference.sh` |
| `d62b660` | region lib tests against a frozen reference (digests, and the `Value` regions' unit-test scenarios as a table) |
| `ac04583` | the `Value` Stage-2 regions removed (state.rs, generator arms, `region_bridged`) |
| `3b3c04f` | the `UW_WAM_VALUE=1` switch removed from the term and store shims |
| (docs) | this report, ledger row D156 |

## 3. Frozen reference outputs

`tests/fixtures/wam_rust_value_reference/` (README there), made at
f4f8c28 under `UW_WAM_VALUE=1`, each also `cmp`-identical there to the cell
machine's output:

| file | content | gzip size |
| --- | --- | ---: |
| `term_differential.jsonl.gz` | 2600 seeded cases (165,842 B raw) | 16,981 B |
| `term_corpus.jsonl.gz` | 51 corpus scenarios | 1,011 B |
| `bench_40.out.gz`, `bench_5000.out.gz` | `--bench` stdout | 76 B each |
| `store_differential.jsonl.gz` | 503 store-lane cases (indexed) | 3,144 B |
| `store_corpus.jsonl.gz` | store corpus | 1,011 B |
| `INPUTS.sha256`, `SHA256SUMS`, `README.md` | input hashes, fixture hashes, provenance | |

Total on disk: 27 KB (56 KB with block rounding). The inputs are not stored:
they are regenerated (seeded generators, `dump_corpus.pl`,
`dump_store_data.pl`) and checked against `INPUTS.sha256`, so a changed
generator is reported as `INPUT CHANGED` instead of a false divergence.

`check_value_reference.sh` (term + bench + store; `--no-store` for the term
lane only) replaces the `UW_WAM_VALUE=1` A/B run as the byte-identity gate.
After R6a: all six comparisons identical.

**Lib tests.** `cell_regions_tests` ran every check natively and through the
bridged `Value` region and compared. The bridged answers were recorded at
f4f8c28 (a temporary capture, not committed): per random test the number of
checks and an FNV-1a 64 digest of its `region(args) => outcome` lines, in
order (8 tests, 18,364 checks); and the 242 distinct region calls the
`Value` regions' own 86 unit tests made (captured from the arguments of each
`region_*_dispatch` call, and of each direct `region_satisfies` /
`region_version_lt` call replayed as `filter_satisfies([V], C, Out)` /
`filter_satisfies([A], lt(B), Out)`), with their outcomes, as a table that
now runs against the cell regions (`value_unit_scenarios_match_the_frozen_region`).
The cell regions agreed with the bridged `Value` regions on every one. What
those unit tests asserted beyond the outcome (for example that the caller's
X registers survive a region call) was a property of the `Value`
implementation and goes with it; the cell regions' own invariants (no scope
left open, no choice point, a decline leaves H and the trail unchanged) are
asserted by `run_region` on every call.

The other lib tests that compare cells with `Value` code at runtime
(`cell_wam_tests`, `cell_ref_tests`, `cell_builtins_tests`, the lowered
twins in `test_wam_rust_r5_lowered_cells.pl`) compare against code that
stays, so they are unchanged.

## 4. Reachability inventory

**Method.** A temporary instrumentation (branch `r6a-probe`, not committed):
with `UW_R6A_PROBE=<file>` each probe appended `pid, tag, context, count`
(context `top`: no cell machine on the thread; `cop`: inside one, i.e. the
coprocessor). Probes: every `WamState::region_*_dispatch`, the generated
`lowered_call` (`Value` twins) and `fact_table_call`, `WamState::lowered_dispatch`,
`WamState::run`, `execute_builtin`/`execute_builtin_from` (by name), and on
the cell side `bridge_with` (with the instruction at `pc`) and `count_bridge`
(by name). All gates ran with it: both differentials and corpora, `--bench`
N=40 and N=5000, the lib tests (default and paranoid), the 27 harnesses on
the `Value` machine (default) and on cells (`UW_WAM_CELLS=1`), and the
conformance smoke both ways. Counts below are summed over processes.

**The pkg_resolver gates** (term and store lanes, both differentials, both
corpora, `--bench`): **no probe fired at all**: no bridged call, no
`Value` builtin, no `Value` run.

**The harness drivers** (generated `main.rs`/test drivers) call
`WamState::run`, which runs the `Value` machine unless `UW_WAM_CELLS` is set
(`delegate_top_level`). So by default every harness and the conformance
smoke run on the `Value` machine, and `test_wam_rust_unknown_procedure.pl`
and `test_wam_rust_r4_native_builtins.pl` pin it themselves.

| component | reachable with cells as default? (evidence) | decision |
| --- | --- | --- |
| `Value` machine as the harness drivers' top-level engine (`WamState::run` without `UW_WAM_CELLS`) | **yes**: the default for every harness and the conformance smoke (e.g. 690,787 `run` entries, 1,047 processes, over the default harness set); two harnesses pin it explicitly | **keep** (removing it means making cells the drivers' default first: a behaviour change for every harness, R6b) |
| `UW_WAM_CELLS` top-level delegation (`run_on_cells`, `DelegatedRun`, resume) | **yes**: every harness run on cells goes through it | **keep** |
| `UW_WAM_VALUE=1` in the term and store shims | only with the variable set; no script, harness or test sets it (grep); not in any gate | **removed** (`3b3c04f`); the frozen reference replaces its A/B role |
| `Value` Stage-2 regions (`WamState::region_*_dispatch`, 9 regions and their helpers, the generated `Value` region and genrec arms) | **no**, outside their own tests: 0 hits in every gate except the lib tests (their 86 unit tests, and `cell_regions_tests`' bridged reference). Structurally only the `Value` machine running a resolver-shaped program reaches them (the region arms are emitted only for the frozen resolver shapes), i.e. `UW_WAM_VALUE=1` (removed) or the cells' native-off debug switch `UW_WAM_CELLS_BRIDGE_ALL=1`; the coprocessor never ran resolver code (0 bridged calls in both lanes) | **removed** (`ac04583`), after `d62b660` froze their outcomes |
| `Value` lowered twins (`lowered_<p>_<n>`, `WamState::lowered_dispatch`, the D55/F11 `lowered_call` arms) | **yes**: from the coprocessor (`rr_w/5` twice under `cop`: a called-goal `aggregate_all`/`findall` runs user code on the `Value` machine), on the harness default engine (226 dispatches over 98 processes), and `r5_lowered_cells` calls them in-process as its reference | **keep** |
| `Value` implementations of the R4 hot builtins | **yes**: on the coprocessor inside bridged goals (`=../2` 96, `member/2` 34, the type tests 12 each, `>/2`, `>=/2`, `=/2`, ...), on the harness default engine, and as `cell_builtins_tests`' native-off reference | **keep** |
| `Value` T9 fact tables (`fact_table_call`) | not from cells (0: `fact_table_native` answers; an unwritten argument register still bridges by structure); yes on the default engine (`edge/2`, `r5l_edge/2`) | **keep** (the default engine needs it) |
| cell bridge (`bridge_with`) for cold builtins, dynamic-DB fallbacks, the unknown-procedure policy, called-goal aggregates | **yes**: 2,650 bridge entries and 5,542 counted bridged calls under `UW_WAM_CELLS=1` (§6) | **keep** |
| cells' native-off path (`native = false`, `UW_WAM_CELLS_BRIDGE_ALL=1`) | only with the variable set, and in the native-vs-bridged lib tests (`cell_builtins_tests`) | **keep** (the builtins' reference); since R6a a region key declines there and runs interpreted (term differential under it still identical) |
| foreign predicates and kernels through the bridge (`KernelDriver`, CSR source, `boundary_cache`, `lazy_category_parents`) | not exercised by these gates (0 foreign-predicate bridges); structurally reachable from any program with kernels | **keep** (R4 item 7, still open) |
| the coprocessor's nested runs and parser machines | **yes**: 100 nested runs under `cop` | **keep** |

## 5. What was removed, what was kept

**Removed.**

- `WamState::region_matching_deps_dispatch` … `region_tree_lookup_dispatch`
  and every `region_*` helper (state.rs.mustache, 1,569 lines), and their
  unit-test modules `region1_matching_deps_tests` … `region5_dep_breaks_tests`
  and `genrec_sibling_gap_tests` (1,491 lines, 86 tests).
- In the generator, the region and genrec arms of the `Value` machine's
  `lowered_call` (on that machine a region predicate now runs interpreted,
  with the same answers). The arm text still names each region by its old
  method name, only to derive `has_lowered` and `lowered_region`, which the
  cell machine needs.
- `cell_regions.rs`' `region_bridged` (the reference path of the tests).
- The `Vm::Values` arm of the term and store shims (`type Vm = CellWam`).

Checked after the removal: the term corpus run under the (still present at
that commit) `UW_WAM_VALUE=1`, i.e. the `Value` machine without regions, and
the term differential under `UW_WAM_CELLS_BRIDGE_ALL=1` (regions declining
to the interpreter) are both `cmp`-identical to the frozen reference.

**Kept, and why** (from §4):

- the `Value` machine as a whole, its interpreter loop and `run`: the
  harness drivers' default engine and the coprocessor;
- the `UW_WAM_CELLS` delegation: what runs the harnesses on cells;
- the `Value` lowered twins: reached from cells through the coprocessor
  (a called-goal aggregate running user code) and on the default engine;
- the `Value` hot builtins and T9 tables: the default engine and the
  coprocessor (bridged goals run user code on it);
- the bridge, the native-off switch, kernels and the parser: in use, or the
  tests' reference, or structurally reachable and not covered by the gates.

Nothing here needed porting work to remove; nothing that needed it was
attempted.

## 6. Builtins still bridged: a decision for the project owner (not implemented)

Under `UW_WAM_CELLS=1`, over the 27 harnesses and the conformance smoke
(the pkg_resolver bridges nothing):

| family | bridged calls (instrumented gates) |
| --- | --- |
| output: `write/1`, `nl/0`, `format/2`, `put_char/1` | 1,161 / 1,131 / 1 / 1 |
| called-goal aggregates (meta-called, not compiled inline): `aggregate_all/3`, `findall/3`, `bagof/3` | 98 / 16 / 1 |
| unknown-procedure policy (D147) and dynamic-predicate calls on the builtin route (`up_nodef_*`, `totally_missing_pred/1`, `dyn_*`, `up_dyn*`, `up_dr*`) | ~160 / 1 / ~40 |
| enumerators with a bridged redo: `between/3` | 8 calls, 2,912 bridged redos (2,900 in one conformance program) |
| streams and text: `read_line/2`, `stream_open/2`, `stream_close/1`, `number_codes/2`, `upcase_atom/2`, `sub_atom/5` | 8 / 3 / 3 / 5 / 2 / 1 |
| other: `predicate_property/2`, `nb_getval/2`, `\=/2`, `pairs_values/2`, `pairs_keys_values/3` | 5 / 3 / 4 / 2 / 2 |
| foreign predicates and kernels | 0 here (structurally bridged: `KernelDriver`, CSR, `boundary_cache`, `lazy_category_parents`) |

Not reached by these gates but bridged by structure: the rest of the
format family, `succ/2`, `atomic_list_concat/2,3`, `term_variables/2`, the
OS, stream, time, random and process builtins, global variables,
`current_predicate/1`, `clause/2` / `retract/1` / `read_term/2` when their
native path declines.

**Option A: port them to cells.** Each family gets a native cell
implementation (as R4 did for the hot builtins), with SWI-parity tests.
Size: the `Value` families they mirror are large (in the generated
pkg_resolver `state.rs` the dispatchers alone are ~1,230 lines for io,
~990 for ext, ~510 for term and ~470 for meta, plus their helpers and the
goal solvers of the aggregates), plus the kernels (R4 item 7). Cost: high,
several phases. Risk: byte-identity of output formatting (`write` quoting,
operators, `format/2` directives) and of rarely exercised builtins, which the
gates touch only a few times each (most counts above are under 10). Gain:
the only route to deleting the `Value` machine and its term representation
(`bindings`, the `Args` spine, `"f/N"` symbols, the register-name tables,
the R6 row of the design).

**Option B: a narrow, documented bridge.** Keep `WamState` as a coprocessor
for leaf builtins only, with the bridged set listed and tested. Cost: low.
Risk: low. But today the bridge is not narrow: the called-goal aggregates,
the unknown-procedure policy and dynamic calls on the builtin route run
**user code** on the coprocessor (that is how the `Value` lowered twins are
still reached from cells), so the `Value` interpreter, its lowered tier and
its hot builtins cannot go while they bridge.

**Recommendation: B first, with the user-code paths ported.** Port the
builtins that make the coprocessor run user code (meta-called
`findall/3`, `aggregate_all/3`, `bagof/3`, `setof/3`, `forall/2`; the
unknown-procedure policy; dynamic-predicate calls on the builtin route) and
`between/3`'s redo (the largest bridged-redo count). After that the
coprocessor executes no user code, and the bridge can be documented as leaf
builtins only (output, streams, text, OS/time/random/process, global
variables, reflection, kernels). Then R6b can make cells the harness drivers'
default (flipping `delegate_top_level`, with the frozen-reference approach of
this slice for anything compared against the `Value` machine), and R6c can
remove the `Value` interpreter loop, its lowered twins and its hot builtins.
Porting the leaf families (option A for the rest, starting with
`write/1`/`nl/0`, the most frequent) is then optional and can follow
evidence of cost in real workloads.

## 7. Gates

All on this machine (shared 4-core container); "before" is main f4f8c28,
"after" is `3b3c04f`.

| gate | before | after |
| --- | --- | --- |
| `build.sh` | builds | builds (same 5 warnings) |
| term differential | 2600 / 0 / 0 | 2600 / 0 / 0 |
| term corpus | 51/51 | 51/51 |
| byte identity vs `Value` (term differential, corpus, `--bench` N=40 and N=5000) | `cmp`-identical to `UW_WAM_VALUE=1` | `check_value_reference.sh`: identical to the frozen reference |
| store differential (indexed) | 503 / 0 / 0 | 503 / 0 / 0 |
| store corpus | 51/51, identical to term | 51/51, identical to term |
| store byte identity | `cmp`-identical to `UW_WAM_VALUE=1` | identical to the frozen reference |
| lib tests (`cargo test --release --lib`) | 366 | 281 (−86 `Value`-region unit tests, +1 frozen-scenario test) |
| lib tests `--features paranoid` | 370 | 285 |
| conformance smoke (23 programs, `CONFORMANCE_TARGETS=rust`) on `Value` / on cells | 29/29 / 29/29 | 29/29 / 29/29 |

Harnesses (`swipl -g "run_tests,halt" -t "halt(1)" tests/<f>`), passed /
failed; the same on the `Value` machine (default) and on cells
(`UW_WAM_CELLS=1`), before and after:

| harness | before | after |
| --- | --- | --- |
| test_wam_rust_unknown_procedure | 290 / 0 | 290 / 0 |
| test_wam_rust_r4_native_builtins | 64 / 0 | 64 / 0 |
| test_wam_rust_r5_lowered_cells | 3 / 0 | 3 / 0 |
| test_wam_rust_bugfix_batch_1 | 328 / 0 | 328 / 0 |
| test_wam_rust_baseline_fixes | 92 / 0 | 92 / 0 |
| test_wam_rust_r0a_clause_cps | 90 / 0 | 90 / 0 |
| test_wam_rust_register_restore | 118 / 0 | 118 / 0 |
| test_wam_rust_first_arg_dispatch | 217 / 0 | 217 / 0 |
| test_wam_rust_stream_swi_parity | 9 / 0 | 9 / 0 |
| test_wam_rust_builtin_probes | 1 / 0 | 1 / 0 |
| test_wam_rust_maplist_predsort | 2 / 0 | 2 / 0 |
| test_wam_rust_dynamic_builtins | 1 / 0 | 1 / 0 |
| test_wam_rust_par_aggregate_exec | 1 / 0 | 1 / 0 |
| test_wam_rust_fact_table_callsite_exec | 1 / 0 | 1 / 0 |
| test_wam_rust_lowered_t4 / t5 / t6 | 2 / 2 / 3, 0 failed | 2 / 2 / 3, 0 failed |
| test_wam_rust_f11_tail_loop | 6 / 0 | 6 / 0 |
| test_wam_rust_lowered_ite_exec | 1 / 0 | 1 / 0 |
| test_wam_rust_lowered_dispatch | 2 / 0 | 2 / 0 |
| test_wam_rust_cut_semantics | 4 / 0 | 4 / 0 |
| test_wam_rust_r1_encoding | 13 / 0 | 13 / 0 |
| tests/test_wam_target.pl | 34 / 0 | 34 / 0 |
| test_wam_rust_target | 83 / 5 | 83 / 5 (pre-existing) |
| test_wam_rust_fact_table_emit | 4 / 2 | 4 / 2 (pre-existing) |
| test_wam_rust_parallel_aggregate_gate | 6 / 1 | 6 / 1 (pre-existing) |
| test_wam_rust_boundary_lowering | 4 / 2 | 4 / 2 (pre-existing) |

The pre-existing failures are the same tests before and after, on both
machines: `test_wam_rust_target` (lmdb_mode(none) deps, lmdb_mode(cursor) +
heed, Cargo.toml lmdb crates, the compiled runtime parser bridge, quoted WAM
constant tokens), `test_wam_rust_fact_table_emit` (`value_literals`,
`value_literals_compound`), `test_wam_rust_parallel_aggregate_gate`
(`project_mode_shared_path_annotated`), `test_wam_rust_boundary_lowering`
(`boundary_wrapper_matches_production`,
`wrapper_shortest_distance_matches_closure`), as the R5 report lists them.

## 8. Performance

`uw_resolve --bench`, `resolve_ms` (stderr), median of 5, before and after
interleaved on an otherwise idle container:

| N | before (f4f8c28) | after | load_ms before / after |
| ---: | ---: | ---: | ---: |
| 40 | 0.866 ms | 0.803 ms | 0.193 / 0.163 |
| 5000 | 11.163 ms | 10.473 ms | 21.708 / 19.501 |

No regression (the differences are within the run-to-run spread: N=5000
before ranged 9.57–13.38 ms, after 9.93–11.24 ms). Release binary 3,997,896 →
3,910,992 bytes; generated `state.rs` 22,180 → 19,120 lines.
