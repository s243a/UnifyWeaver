<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
<!-- Copyright (c) 2026 John William Creighton (s243a) -->

# Rust WAM: the boundary on cells (R3, D150)

**Date:** 2026-12-13. **Ledger:** D150 in
`docs/proposals/JS_TARGETS_PARITY_PUNCHLIST.md`. **Design:**
`docs/proposals/wam_rust_heap_cell_rewrite_design.md` (§7.5, §9, §11, §12).
**Builds on:** R2b (D149, `docs/reports/wam_rust_r2b_machine_on_cells.md`),
R2a (D148). **Branch:** the long-lived rewrite branch
(`wam-rust-heap-cells`).

**What:** phase R3 of the design: the boundary of the heap-cell machine.
`CellWam::call` copies its arguments into a base segment that is kept
across calls while they are unchanged; both `pkg_resolver` shims drive the
cell machine by default (`UW_WAM_VALUE=1` switches back to the `Value`
machine for A/B). The dynamic database, the `read_term` family and the
parser machine, `par_aggregate` workers and the store-backed fact sources
now run on cells; the six hybrid wrappers of `rust_target.pl` drive their
kernel through a cell-machine driver; a delegated top-level run keeps its
choice points.

**Result: the first point where the differential runs on cells as the
default.** With the cell machine as the shims' default: term differential
2600 / 0 / 0, term corpus 51/51, store differential 503 / 0 / 0, store
corpus 51/51 and identical to the term corpus; all four JSONLs and the scale
`--bench` stdout at N=40 and N=5000 are `cmp`-identical to the `Value`
machine (the R2b head, `59c42b3`), and also with `--features paranoid`.
Lib tests 345 default, 349 paranoid. Every listed harness passes on cells.
Performance: with every non-core builtin still bridged, a warm resolve costs
more Ir on cells than on the `Value` machine (§5), as R2b predicted; R4
ports the builtins.

## 1. Commits

| commit | item | what |
| --- | --- | --- |
| `dda6136` | 1, 7 | `vm.call` with base-segment reuse, iterative import with a functor cache, shims on cells, delegated runs keep their CPs |
| `84a0207` | 2 | the dynamic database on cells; rule bodies run in the machine; the dynamic-builtins fixture builds again |
| `b5fc76f` | 6 | `par_aggregate` workers are forks |
| `4ab1a04` | 3 | the `read_term` family on cells through export/import sessions |
| `af8bc98` | 4 (part), 8 | store fact sources deliver cells; `has_lowered`; `stats_report` |
| `b950af1` | | `forget_base` (A/B of base-segment reuse) |
| `47211fe` | 3 | fix: `read/1`, `read_term/1,2` as builtins advanced pc twice (found by `stream_swi_parity` on cells) |
| `ecc6909` | 5 | the six hybrid wrappers drive their kernel through `KernelDriver` (cells); they build again with the interned `Value` |
| `2b7ffe3` | | arithmetic strips only a numeric `/N` suffix (the conformance smoke's `cbi_arith` on cells); a debug-build overflow in an R2a ref test |
| `e4cc499` | 7 | a delegated `backtrack` completes the next answer; the delegation guard is per thread |

## 2. What moved

### 2.1 The boundary (design §9.1; item 1)

`CellWam::call(pred, args) -> Option<Value>` and
`call_with_out(pred, args, out_name)` (the shims pass today's output name,
`_uw_shim_out`, so an unbound variable in an answer prints as before):

- **Copy-in** (`load_args`) imports the arguments through one `ByName`
  session into the base segment. The import is iterative and
  block-reserving (G0's copier): each compound reserves its block once and
  its arguments are visited from a work stack in the same depth-first,
  left-to-right order as the recursive walk, so a `Fresh` session numbers
  variables exactly as before and blocks are allocated in the same
  pre-order. Functor symbols (`"pkg/2"` -> `pkg`, cons spellings) resolve
  through a direct-mapped cache on the machine (1024 slots, symbol id and
  arity -> `FunctorId`; it holds no heap handle, so it survives every
  reset). `ImportSession::cell` is this importer for every caller (the
  bridge's harvest included).
- **Base-segment reuse.** A leading run of *ground* arguments equal to the
  previous call's (`same_value`: `Value ==` with spines compared by pointer
  first and floats by bits) stays in the base segment; the rest is
  truncated (`CellMachine::truncate_base`) and imported again. A
  non-ground argument is never kept: a query could bind its variables
  without a trail entry (HB is 0 at the base). On the corpus the catalog is
  reused for 14 of 51 queries; the differential's catalogs are all
  different (0 of 2600); a warm resolve of the same catalog copies only the
  requests (§5).
- **Copy-out**: the output variable is a cell in the query heap (not
  looked up by name), copied out with `to_value` (today's `deref_heap`
  form); `out_detached` gives it as a `Detached`. `redo()` gives further
  answers (`backtrack` then `run`); `out_value()` reads the current one.
- **The shims** (`examples/pkg_resolver/rust*/shim/main.rs`) hold one
  `CellWam` for the process (`enum Vm { Cells, Values }`), call
  `call_with_out`, and rebuild the machine after a panic only if it lost its
  coprocessor. `UW_WAM_VALUE=1` selects the `Value` machine. With
  `UW_WAM_CELLS_STATS` set they print `CellWam::stats_report` (boundary,
  bridge and core counters, bridged calls by name).

### 2.2 Delegated top-level runs keep their choice points (item 7)

`run_on_cells` (the `UW_WAM_CELLS` delegation of a fresh `WamState::run`)
now keeps the cell machine in `WamState::cells_run` while it has choice
points. `WamState::backtrack` with no CP of its own resumes the cell
machine's youngest CP, runs on to the next answer and publishes it (the
bindings of the query's variables by name, the registers, pc and cp); the
next `WamState::run` returns it. Running on inside `backtrack` matches what
a driver sees on the `Value` machine, where a builtin's or a dynamic
predicate's redo is self-contained (its `backtrack` returns with the next
solution in place); on cells a dynamic rule body runs in the machine, so a
driver that reads bindings after `backtrack()` alone would otherwise see a
partial answer. `reset_query` drops the kept machine; a clone of the
`WamState` (a par worker) carries none. The delegation guard is per thread
(a parallel test harness's other threads are delegated independently). The
dynamic-builtins fixture's drivers (`run` then `backtrack` loops) pass on
cells: 28/28.

### 2.3 The dynamic database (design §9.2; item 2)

Native on `CellWam`: `assert/1`, `asserta/1`, `assertz/1`, `retractall/1`,
`retract/1` and `clause/2` with their redo choice points (records
`DynRetract`, `DynClause`; the pattern is A1, restored by the rollback),
and the dynamic call (`DynCall`, from `call_named` and from the meta-call
layer's `call_goal_key`). Each candidate is tried inside an `ATTEMPT` scope
opened before its copy-in; a match with later clauses converts the scope
into the CP (`push_cp_from`).

**Rule bodies run in the machine, not on clones.** The call allocates a
one-slot frame whose Y1 holds the body continuation, a heap list of
`'$bg'(Goal, CutGen)` cells, and jumps to a body sentinel PC
(`BODY_PC`); an ordinary goal is called by name with `BODY_PC + 1` as its
continuation, so its exit (and any later redo of it, which continues at
the call's pc + 1) returns to the body; the empty continuation deallocates
and returns to the caller. The control constructs of today's `BodyGen`
are taken apart the same way: `,` pushes both goals; `;` pushes a CP whose
redo record holds the right branch's continuation (built before the CP, so
it is below the CP's `h`); `( C -> T ; E )` and `->` run the condition with
`call_goal_once` in a trial scope; `\+`, `once/1`, `ignore/1` likewise;
`call/N` gets its own cut generation (opaque) with full backtracking;
`M:G` drops the module. So:

- a later solution of a body is ordinary backtracking into the body's own
  CPs — D143's resume without a suspended solver;
- **a cut in the body is `cut_to` the call's entry generation**, which
  removes the later-clause CP wherever the cut runs — on a later body
  solution too. This closes the R2b gap (a lib test pins it:
  `r(X) :- member(X,[1,2]), (X == 2 -> ! ; true). r(9).` gives `1, 2` on
  both machines and on SWI).

**Store.** The clauses stay in the coprocessor's `dynamic_db`, renamed to
`_C<n>` at assert exactly as today: it is the program's shared state, read
by the bridged code too (findall/aggregate_all solved as goals,
lowered functions, regions, `current_predicate/1`, `predicate_property/2`).
Retrieval imports a stored clause through one `Fresh(C)` session, which
numbers its variables exactly as today's `copy_term_walk`. So the
retrieval semantics are the design's `Detached` + `Fresh(C)`, but the
holder is still a renamed `Value` (deviation 1, §6); it becomes a
`Vec<Detached>` when the coprocessor's last reader goes (R6).

### 2.4 `read_term` and the parser machine (design §7.5, §9.2; item 3)

`read/1`, `read_term/1,2`, `read_term_from_atom/2,3`, `atom_to_term/3`
and the parse direction of `term_to_atom/2` run on `CellWam`. The program's
compiled parser runs on its own cell machine (with a fresh coprocessor, as
today's per-read parser `WamState`), kept across reads. The canonical
operator table it computes is kept as a `Detached` across the parser's
resets (G8) and imported with `PreserveName` for each parse. The parsed
term and the variables of the named entries of the parser's variable
environment leave the parser as **one** `Detached` exported through one
session; the caller imports the term (shared `Fresh(RP)` slots), unifies
the target, then imports the environment's variables on first need, so
`_RP<n>` numbers, `variable_names` (today's reversed order), `variables`
(`term_vars`) and `singletons` (occurrence counts per cell, today's
filtering) come out as today. A parse that fails, and a program without the
compiled parser, are answered by the bridged builtin (which raises the
syntax error when asked); `read_term/2` restores the input position first.
A fixture test checks the two read predicates on both machines and that a
`variable_names` entry is the parsed term's own variable
(`'A' = V, V = a` gives `p(a, a, _)`).

### 2.5 `par_aggregate` workers are forks (design §9.4; item 6)

`ParAggregate` on `CellWam` runs the enumerator and each body on
`CellWam::fork` (`CellMachine::fork`: a fresh machine id, no CPs or scopes,
B0 = floor = `next_gen`, no pending state; a clone of the coprocessor as
the worker's bridge; no redo records or accumulators), one fresh fork per
body as today's `*m = base.clone()`, split over cores as today's
`par_collect_labels`. Forks share the parent's heap prefix, so the input
cells are valid there; an enumerated input leaves its fork as a
`Detached` (anchors carry the worker's id, so the parent ignores them) and
enters each body fork through a `PreserveName` session; results come back
as `Detached` and are imported through one `ByName` session that knows the
inputs' names (today's aliasing by name). A lib test runs bag, count, sum
and max on both machines.

### 2.6 Store-backed fact sources deliver cells (design §9.3; item 4, part)

A `seek_fact` foreign predicate (the D43 indexed seek store, and the lmdb
tier behind the same `SeekFactSource`), reached by `Call` or
`CallForeign`, is served on `CellWam`: the source returns its decoded rows
as ground `Value`s (its shared row cache keeps `Value`s, never a cell or a
box), and each row becomes cells only at delivery, inside an `ATTEMPT`
scope opened before the candidate binds; a match with rows left becomes the
stream's CP, whose redo record shares the rows by `Arc` (today's redo
copied the remaining tail into each CP). Today's stream semantics are kept
(an empty stream fails; a row that does not unify is skipped; `Call` sets
cp = pc + 1, `CallForeign` does not; a redo continues at pc + 1). Store
differential: 16,675 native seeks.

### 2.7 Less bridge traffic that fell out

- `has_lowered(pred)` (generated next to `lowered_call`): a by-name call
  copies its arguments to the coprocessor for the lowered tier only when
  the tier offers the predicate (before: every by-name call).
- The dynamic call, `retract/1`, `clause/2`, the asserts, `retractall/1`,
  the read family and the seek fact sources no longer cross the bridge.

### 2.8 The hybrid wrappers (design §8; item 5)

The six foreign-wrapper bodies `rust_target.pl` generates (shortest-path
and A* streams, grouped and scalar minima, plain and A*) no longer touch
`vm.bindings`. A `KernelDriver` (`cell_wam.rs`) takes the `WamState` as
the kernel's coprocessor, creates the two temporaries once as cells (their
names, `__wrapper_*` / `__agg_*`, kept), and opens one floored scope after
them: `restart()` between start candidates rewinds it (replacing the 12
binding removals inside the loops, and also dropping a previous start's
leftover kernel CPs, which today's loop could resume), `binding()` copies a
temporary out as a ground value per solution (the 18 binding reads),
`backtrack()` cannot resume a CP older than the scope (L3), and dropping
the driver rewinds and closes the scope and hands the `WamState` back, so
the ground accumulators go to `finish_foreign_results` as before (the 12
removals after the loops). The kernel itself still runs on the coprocessor
(bridged), one `ATTEMPT` call per start, its stream CPs converted to cell
CPs.

The wrapper bodies did not compile on the branch base with the interned
`Value` (`String`/`Sym`); they do now. The runtime end-to-end test
(`tests/test_wam_rust_runtime.pl`) had the same defect in its Rust source
and an R2a ref test overflowed in its debug build; both fixed. Its
remaining failure is pre-existing: `astar_weighted_path/4` called directly
(no wrapper) fails on the base too, which stops the test before the
wrapper cases. With the eight A* cases skipped in a scratch copy, every
weighted-kernel wrapper case passes (min, grouped, filtered, stream,
labeled join, bucketed multi-stage, grouped bucketed).

## 3. Not done in R3

- **Fact sources, rest of item 4:** T9 fact tables (`fact_table_call` ->
  generated `<fn>_run` -> `fact_table_attempt`), the CSR `LookupSource`,
  `boundary_cache.rs`, `lazy_category_parents.rs`, the other foreign
  kernels and `Execute` of a foreign predicate still run on the
  coprocessor (one `ATTEMPT` call each, as in R2b).
- The benchmark driver (`src/main.rs`) and the benchmark generators'
  read-backs (`_N`, `Hops`) still use `WamState` (they run on cells through
  `UW_WAM_CELLS`).
- The tracked crate under `examples/pkg_resolver/` is not regenerated in
  this branch (rule of the branch); `build.sh` regenerates it.

## 4. Gates (cell machine as the shims' default)

| check | result |
| --- | --- |
| `bash examples/pkg_resolver/rust/build.sh` | builds |
| term differential (`run_differential_rust.sh`) | 2600 cases, 0 divergences, 0 crashes; `rust.jsonl` `cmp`-identical to the `Value` machine (`59c42b3` and `UW_WAM_VALUE=1`) |
| term corpus | 51/51, `cmp`-identical |
| store lane (`rust_store/build.sh`, indexed backend) | builds |
| store differential | 503 / 0 / 0, `cmp`-identical |
| store corpus | 51/51, identical to the term corpus, `cmp`-identical |
| scale `--bench` stdout N=40, N=5000 | `cmp`-identical |
| against origin/main's build (`927d334`) | term differential, term corpus, store differential, store corpus and `--bench` stdout at N=40 and N=5000 all `cmp`-identical |
| generated crate `cargo test --release --lib` | 345 passed (338 at R2b + 7) |
| `--features paranoid` | 349 passed |
| term differential and corpus, paranoid build, on cells | `cmp`-identical; `cut_to_not_found` 0, `boundary_crossed` 0, dead and late bridged CPs 0 |
| dynamic-builtins fixture (`tests/test_wam_rust_dynamic_builtins.pl`'s crate) | 28/28 on `Value`, 28/28 on cells (`UW_WAM_CELLS=1`) |
| harnesses on cells (`UW_WAM_CELLS=1`): baseline_fixes, r0a_clause_cps, register_restore, first_arg_dispatch, r1_encoding, bugfix_batch_1, lowered t4/t5/t6, f11_tail_loop, lowered_ite_exec, lowered_dispatch, cut_semantics, stream_swi_parity, dynamic_builtins, par_aggregate_exec | all pass (exit 0) |
| Rust WAM plunit sweep (59 `tests/test_wam_rust_*.pl`; base `59c42b3` on the `Value` machine vs this branch with `UW_WAM_CELLS=1`) | same or better: 39 files pass on the base; on cells the same files pass plus `dynamic_builtins` (its fixture compiles again); the failing files fail with the same test names (all pre-existing: `aggregate_exec`, `bidirectional_e2e`, `boundary_foreign_dispatch`, `boundary_lowering`, `bridge_foreign_dispatch`, `builtin_parity`, `cluster_foreign_dispatch`, `embedded_input_threading_exec`, `fact_table_emit`, `fact_table_exec`, `fact_table_throughput`, `par_aggregate_embedded_exec`, `parallel_aggregate_gate`, `parallel_injection_exec`, `parallel_reduce_exec`, `repeated_key_fact_exec`, `runtime` (now: the A* kernel, §2.8), `switch_on_constant_keydrop_exec`, `target` (5 pre-existing lmdb / parser-bridge / constant-token cases)). `par_aggregate` and `parallel_speedup` (timing tests of the generic substrate) failed once under the load of two concurrent sweeps and pass when rerun. The sweep ran while the last commits landed; the harness set above, `dynamic_builtins`, `par_aggregate` and `parallel_speedup` were rerun on the final code |
| CI rust conformance smoke (all 22 programs, `CONFORMANCE_TARGETS=rust`) | pass on the `Value` machine and on cells (`UW_WAM_CELLS=1`), the same two tolerated xfails (`findall_fresh`, `nan_ident`); before the arithmetic fix (§6.6) `cbi_arith` failed on cells |

Pre-existing, not R3: `test_wam_rust_par_aggregate_embedded_exec`,
`_parallel_reduce_exec` and `_parallel_injection_exec` fail to compile
their test sources on the branch base (`Value::Unbound("L".to_string())`
against the interned `Sym`); the dynamic-builtins fixture had the same
defect and is fixed here (`.into()`).

## 5. Performance

Method as in D120–D127: callgrind Ir per warm resolve =
(Ir(1+k) − Ir(1)) / k on a scratch copy of the generated crate whose shim
repeats `call_pred` in-process and checks every answer (k=10 at N=40, k=2
at N=5000); release build, mimalloc on.

| N | `Value` machine (`UW_WAM_VALUE=1`) | cells, catalog kept in the base segment | cells, every argument copied in (`forget_base`) |
| ---: | ---: | ---: | ---: |
| 40 | 16.92 M | **22.11 M** (+30.7%) | 22.28 M |
| 5000 | 375.70 M | **1,384.05 M** (×3.68) | 1,401.15 M |

The copy-in itself is the difference between the last two columns: 0.17 M
at N=40 and 17.1 M at N=5000 (catalog and requests, 254,996 cells; G0
measured 8.9 M for its prototype's copier in isolation; here it includes
the session map, the base-segment bookkeeping and `same_value`). With an
unchanged catalog it is skipped.

Bridged calls per warm resolve (the same at N=40 and N=5000; their cost
grows with the catalog because a bridged call copies its arguments out and
the bindings back):

| route (per warm resolve, N=40 or N=5000) | calls |
| --- | ---: |
| `member/2` | 223 |
| `is/2` | 73 |
| `=</2` | 64 |
| bridged redo (resumes of `member/2` CPs) | 56 |
| lowered / region call (by name; 9 regions) | 40 |
| `append/3` | 28 |
| `sort/2` | 23 |
| `==/2` | 14 |
| `is_v3/1` | 13 |
| `reverse/2` | 10 |
| `=:=/2` | 8 |
| `</2` | 7 |
| `length/2` | 2 |
| **total bridged calls** | **561** (59 bridged redo CPs, 0 dead, 0 late) |

Over the whole term differential (2600 resolves): 529,601 bridged calls,
267,119 bridged redos, 70,198 `==/2`, 60,684 `member/2`, 40,417 `is/2`,
37,699 `=</2`, 12,815 `append/3`, 9,816 `sort/2`, 9,506 region calls (158
declined), 5,598 `\==/2`, 4,069 `is_v3/1`, 3,648 `reverse/2`, 2,824
`</2`, 2,171 `=:=/2`, 1,668 `atom/1`, 986 `>=/2`, 136 `length/2`, 89
`cmp_ver/3`. The store differential (503 queries): 314,445 bridged calls
(92,820 redos; `atom_concat/3` 53,007, `number_string/2` 34,987, `atom/1`
32,023, `split_string/4` 18,490, `==/2` 13,797, `member/2` 7,005, ...) and
16,675 native seeks.

Peak RSS and wall:

| N | `Value`: peak RSS | cells: peak RSS | `Value`: resolve wall (median of 5) | cells: resolve wall |
| ---: | ---: | ---: | ---: | ---: |
| 40 | 21.4 MB | 23.5 MB | 3.16 ms | 2.88 ms |
| 5000 | 71.4 MB | 83.5 MB | 46.8 ms | 148.2 ms |

(peak RSS of the process, `getrusage` of the child; one `--bench` run
each.)

Reading: the cell machine pays for every non-core builtin twice (copy out,
run on the `Value` coprocessor, import back); the sort family and the
regions take catalog-sized lists, so at N=5000 the bridge dominates. The
boundary itself is small: copy-in of the N=5000 catalog and requests is
254,996 cells (G0's measurement exactly), and with an unchanged catalog it
is skipped.

## 6. Deviations and findings

1. **The dynamic store is still the coprocessor's renamed `Value`
   clauses**, read by bridged code; retrieval is the design's `Fresh(C)`
   import. (`Detached` holders when the coprocessor goes, R6.)
2. **Rule bodies run in the machine** (continuation frame + sentinel PC)
   instead of the design's template `R` + `PreserveName` re-import per
   redo (§9.2 steps 2–5): no suspended solver and no re-import exist, so
   the export-order hazard the design guards against cannot arise. A
   residual difference from today's `BodyGen`: today a disjunction's right
   branch starts from a clone taken before the left branch ran, so the
   fresh-name counter goes back; here the counter is monotonic (§5.7's
   rule for CPs). It shows only in the names of fresh variables created in
   both branches of a disjunction inside a dynamic rule body and left
   unbound in an answer; no gate has one.
3. **Delegated runs publish on `backtrack`.** `WamState::backtrack` after a
   delegated run publishes the state the cell machine restored (the
   `Value` machine's builtin redo has produced its next solution when
   `backtrack` returns), so a driver that reads bindings after
   `backtrack()` without `run()` sees the same thing on both machines.
4. **`par_aggregate` forks keep the container's cp**, as today's
   `base.clone()` does (the helpers run to pc 0, not to the container's
   continuation boundary). Unchanged behavior, noted for R4.
5. **Seek streams share their rows** (`Arc`) instead of copying the tail
   into each CP.
6. **An arithmetic defect both machines shared, reached by the bridge.**
   `eval_arith_compound` stripped everything after the last `/` of a
   functor name, so a term copied out with a bare name evaluated `//` as
   `/` and `/` as nothing. The `Value` machine meets bare names only in
   terms it copied out itself; the bridge copies every term out bare, so
   `D is 17 // 5` gave 3.4 on cells (conformance `cbi_arith`, also on the
   R2b base). Only a trailing `/<digits>` is stripped now; resolver outputs
   unchanged.

## 7. Open issues

- The bridge is the cost (§5). R4's native builtins remove it.
- The rest of item 4 (§3); the A* foreign kernel called directly fails
  on the base and here alike.
- `Execute` of a foreign predicate leaves pc unchanged on the `Value`
  machine; the cell machine bridges it the same way (not reached by the
  gates).
- The paranoid build's retained-cell check covers the new redo records
  (`BodyAlt` retains its continuation cell); the dynamic, seek and parser
  paths hold no cell across a rollback otherwise.

## 8. What R4/R5 must do

- **R4:** native hot builtins (§7.4): `==`/`\==`, `is/2` and the
  comparisons, `member/2` (and its redo, the largest bridged CP count),
  `append/3`, `reverse/2`, `length/2`, the sort family with `compare_std`
  (G0's design), and on the store lane `atom_concat/3`, `atom/1`,
  `number_string/2`, `split_string/4`, `atom_string/2`. Then the foreign
  kernels on cells (the hybrid wrappers' `KernelDriver` then calls them
  natively instead of through the bridge) and the T9 fact tables.
- **R5:** the lowered tier and the Stage-2 regions on scopes (the
  `lo_scope_*` / `lo_ite_*` protocol is already emitted): the 40 region
  calls per resolve are the other catalog-sized bridge traffic.
- **R6:** the dynamic store as `Vec<Detached>`; retire the `Value`
  machine.
