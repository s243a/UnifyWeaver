# GPU execution tradeoffs in UnifyWeaver: unroll, loop, or relaunch?

**Engineering reference — 24 December 2026.** Source snapshot: [UnifyWeaver main after the status refresh, 63b3292](https://github.com/s243a/UnifyWeaver/commit/63b3292b356ca1b2bbf2bcfa4dfe5de9f40932fc). This explains existing bounded PTX row behavior and the measurements behind it, with guidance for future kernels. No new benchmark was run for this note.

> [!TIP]
> **Design principle:** aim to do as much useful work as possible in one GPU forward pass, but optimize total cost rather than the number of loops or launches in isolation. Unrolling saves control overhead but can make compilation, memory use and execution worse. A bounded in-kernel loop may be the best middle ground.

## 1. Three ways to execute repeated logic

Suppose a predicate can take up to K steps. There are three distinct mechanisms, not just “loop” versus “no loop.”

| Strategy | What is compiled | What happens at runtime | Main tradeoff |
| --- | --- | --- | --- |
| Fully unrolled | One straight-line body with K bounded stages | One row-kernel launch | Avoids repeated loop control and state handoff; grows code, live registers and JIT cost |
| In-kernel loop | A smaller body covering L steps, plus bounded loop control | One row-kernel launch, repeats within device | Reuses code and keeps carried state local; warp divergence and loop work |
| Host passes | Same smaller pass body, reusable across launches | Host submits P passes; carries intermediate row state in device memory | Smaller kernel, explicit scheduling and retry opportunities; repeated launch/state traffic and possibly read-back/synchronization |

A GPU launch is not the same thing as a loop iteration inside the GPU. Host code can enqueue several launches without synchronizing after each, so the launch cost and synchronization cost are separate. Even if intermediate state stays in device memory, writing/loading it between launches costs bandwidth. The checked wrapper may also inspect status and gather resumable rows for retries.

For a single GPU thread per independent row, threads execute in warps. A loop stops a warp only when its last active lane finishes, so rows with different trip counts can waste active-lane capacity. Straight-line unrolling can also do masked work for paths that are inactive. Neither form guarantees that every executed instruction is useful.

## 2. A simple way to reason about cost

For a body that advances L levels per pass, a first approximation is

$$
P=\left\lceil\frac{K+1}{L}\right\rceil.
$$

For multiple resumed sites, this is a per-site calculation; the actual total trip bound depends on their sequencing. Code size is roughly proportional to the unrolled body length when the body is regular, but not always monotonic because state handling and common-subexpression elimination change with the schedule.

A schematic warmed host-pass cost is

$$
T_{\mathrm{host}}\approx P T_{\mathrm{launch}}+T_{\mathrm{work}}+T_{\mathrm{state}}+T_{\mathrm{sync}}.
$$

An in-kernel loop trades the repeated-launch and state terms for device loop and divergence costs. Actual execution depends on memory access order, occupancy, register allocation/spills, row distribution and compiler optimization. These are accounting categories, not a fitted model or an exact timing formula.

Cold versus warmed costs matter independently. For B repeated batches:

$$
T_{\mathrm{total}} \approx T_{\mathrm{setup}}+T_{\mathrm{JIT}}+B\,T_{\mathrm{warm}}.
$$

A slower warmed kernel can still be preferable for small or one-off workloads if its JIT time is much smaller. Conversely, a more expensive compilation can be worthwhile for a repeated large workload. Compare equal completed outputs: a faster call that leaves unfinished rows is not a faster solution.

## 3. How UnifyWeaver presently handles bounded recursion

The **generic PTX row-predicate** path is the relevant one here. It uses declared modes, body-shape classification, validated fact tables and statically bounded recursion. It is not a general WAM interpreter on the GPU.

The size planner in [PTX Predicate Bodies, §9](https://github.com/s243a/UnifyWeaver/blob/63b3292b356ca1b2bbf2bcfa4dfe5de9f40932fc/docs/proposals/PTX_PREDICATE_BODIES.md#9-a-kernel-size-limit-that-picks-the-pass-count) works as follows:

1. Try the single unrolled pass first.
2. When a caller supplies `loop(max_ops(N))` and the single pass exceeds N, probe a resumable body and consider increasing pass counts. For each resumed recursion site, choose levels per pass using its usable bound.
3. Count final Circuit IR operations after common-subexpression elimination (CSE), stop a candidate as soon as it provably exceeds N, and bound planning work using `plan_work(W)`.
4. Pick the first fitting candidate; if none can be proved to fit, distinguish known too-large from size unknown. Record when a candidate was stopped, so “fewest” does not mean a speed-optimal schedule.
5. Since [#4570](https://github.com/s243a/UnifyWeaver/pull/4570), when that budget forces passes, default to the in-kernel loop. A single pass that fits remains straight-line. Explicit fixed pass/level schedules remain host passes unless in-kernel mode is requested.

The budget is an IR operation count, not a PTX instruction count, byte size, CUDA limit or timing prediction. It applies to the generated row kernel, not separately launched named prerequisites. There is no universal default max_ops value.

| User-facing option | Meaning |
| --- | --- |
| No loop schedule/budget | Normal single unrolled pass for supported bounded recursion |
| `loop(max_ops(2000))` | Example budget, try single pass then pick a fitting body; in-kernel default if it needs passes |
| `loop(max_ops(2000)), loop(host_passes)` | Same budget search, explicit host-pass mode |
| `loop(passes(P))` or `loop(levels_per_pass(L))` | Fix schedule rather than ask planner to select it |
| `loop(in_kernel)` | Explicit device loop with chosen pass body |
| `loop(trips)` | Device-loop telemetry for actual trips per row |

Check option combinations in the implementation. In-kernel exports have a compiled trip bound; runtime pass caps are rejected rather than misleadingly ignored. The exact-counter bound is 2^24; excessive default trip bounds fall back to host passes, while explicitly requested unsupported loops are refused. On display GPUs, very long single launches can also hit watchdog limits; use smaller batches or host passes. Only incomplete rows are eligible for subsequent recovery methods, not genuine failures or check errors.

## 4. What the recursion benchmarks actually showed

Recorded GTX 1660 SUPER runs, WSL2, 20,000 walk rows, depth bound 64 on a 255-node tree. In [Predicate Bodies §11.9](https://github.com/s243a/UnifyWeaver/blob/63b3292b356ca1b2bbf2bcfa4dfe5de9f40932fc/docs/proposals/PTX_PREDICATE_BODIES.md#119-measured), outputs were checked equal outside the timed region; medians of seven warmed CUDA-event rounds, rotated order.

| Body | IR ops | Checked host passes | In-kernel loop |
| --- | ---: | ---: | ---: |
| Full unrolled single pass | 5,740 | 2.23 ms (one pass) | not needed |
| L = 33 | 3,345 | 4.27 ms | 4.10 ms |
| max_ops(2000), L = 17 | 1,793 | 4.83 ms | 3.28 ms |
| max_ops(1000), L = 8 | 920 | 6.53 ms | 3.32 ms |

The full unrolled body was fastest warmed **on this workload**. Once size constrained the body, the in-kernel loop beat the same host-pass body substantially at both tighter budgets. The tested in-kernel bodies had maximum trip bounds 4/10/25, but the most any measured row needed was 3/6/14 respectively. Warp max-to-mean trips were roughly 1.5–1.7, a divergence proxy, not measured stall time.

The cold ordering was not universal: at 1,793 ops, default-JIT cold first call was 1.19 s in-kernel vs 3.68 s for a host-pass kernel measured in check 16. At 920 ops it was 0.54 s vs 0.34 s. Fixed JIT level 1 changes these outcomes. Cold first call includes JIT and initial launch; it is not necessarily compilation alone. The full unrolled pass took [6.85 s cold at JIT level 1](https://github.com/s243a/UnifyWeaver/blob/63b3292b356ca1b2bbf2bcfa4dfe5de9f40932fc/docs/proposals/PTX_PREDICATE_BODIES.md#93-export-wrapper-and-tests) in an earlier run, so its faster warmed time pays off only over many repeated batches.

Earlier [§8.9 / #4567](https://github.com/s243a/UnifyWeaver/pull/4567) found two fixed passes were about 1.3× a single pass, but left roughly 27% of rows unfinished. Checked to 3 finished the same workload and was about 1.6× the single pass. The tests warmed GPU clocks before timing because cold clocks had initially inflated whichever mode ran first. This is why apples-to-apples completion, spin-up and rotated timing order matter.

**Decision taken:** prefer the single pass if the requested budget fits. Otherwise use the in-kernel mode by default, with host passes retained for cases needing different scheduling, smaller launches or resumable state.

## 5. Another code-size trap: collecting answers

Unrolling recursive levels is not the only way to grow a kernel. In the bounded `findall/3` path, the original packing form compared every possible proof slot with every output column. If S is the physical slot width and M the maximum list length, its packing operations grew approximately as 2SM. Stable stores pack by prefix position (number of previous proofs), so the packing operations grow approximately as 2S instead.

The default implemented in [#4596](https://github.com/s243a/UnifyWeaver/pull/4596) is `list_pack(store), list_reads(guarded)`: predicated stores to each row's own list, with a final in-kernel padding loop. No scratch buffer, atomics or extra zeroing launch. A guarded read skips absent value cells, not present values past the list width. More than M proofs without an error produces incomplete; a late exact error must still win. Padding must be zero even when the original buffer is uninitialized or the deciding clause follows an earlier failed clause.

Recorded second GPU run on the same card (source a3ffc6b; merged result receipt in [trace README](https://github.com/s243a/UnifyWeaver/blob/63b3292b356ca1b2bbf2bcfa4dfe5de9f40932fc/benchmarks/ptx_findall_trace/README.md#second-gpu-run-guarded-reads-two-by-two)). Kernel-only ms at 262,144 rows; auto JIT policy, with the select kernels' auto choosing level 1. Each config checked 16,384 rows against the reference; do not call this exhaustive parity for all timed rows.

| Workload | S | M | Store IR ops / select | Guarded store ms | Select/all reads ms | Count ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| powerlaw kids | 175 | 175 | 1,235 / 62,835 | 16.6 | 139.5 | 12.6 |
| powerlaw kids | 175 | 4 | 1,238 / 2,817 | 12.1 | 8.7 | 12.4 |
| matched kids | 32 | 32 | 234 / 2,346 | 1.34 | 2.00 | 0.46 |
| dense kids | 32 | 32 | 234 / 2,346 | 4.10 | 1.70 | 0.12 |

The dense operation counts are taken from the [recorded JSONL](https://github.com/s243a/UnifyWeaver/blob/63b3292b/benchmarks/ptx_findall_trace/results/reads.jsonl) (dense `kids`, `M=32`). The full-width case reduced IR size by about 51× and JIT from about 81 s to 0.53 s (guarded default store versus select/all). Peak process RSS dropped from about 3.1 GB to 1.1 GB. But at narrow width and high batch size, select still wins on warm latency; the dense case is another regression. These are different execution paths with different output stores, not just a comparison of a loop versus no loop. The count control shares enumeration but avoids collecting a list; its difference from findall is incremental list-production cost, not an isolated packing timer. Static predicated load counts establish the emitted structure, not actual memory traffic.

The trace README also gives a useful break-even example: at M=4, store saves 0.34 s in JIT but loses about 3.3 ms per large end-to-end batch versus select/all, giving roughly 100 repeated batches before select pays off. Dense32 gives roughly 50. These are estimated crossovers for these measured configurations, not dispatch thresholds.

The decision was to keep the scalable packing default while retaining `list_pack(select), list_reads(all)` for known favorable workloads. Do not infer a universal dispatch threshold from these four experiments.

## 6. A third tradeoff: parallelism within a row

A single kernel is not automatically efficient if it serializes a large independent calculation. The real-circuit PTX implementation in [#4603](https://github.com/s243a/UnifyWeaver/pull/4603) supports a thread per batch element for reductions or a thread per lane where there is no reduction.

Recorded GTX 1660 SUPER device-only time for a 1 × 100,000 lane reduction was 10.1 ms full accuracy (7.7 ms fast). JAX on that card took 0.40 ms dispatch-inclusive. A serial thread cannot make good use of the GPU in this shape. Parallel reductions are a follow-up. The same circuit over 20,000 × 500 lanes, 100 times as many, took 0.32 ms, because it runs on 20,000 threads instead of one. The other three recorded batches, of 100,000 to 320,000 lanes, took 0.03–0.11 ms. JAX timings are dispatch-inclusive, so they are not directly like-for-like. The PTX real path is opt-in, forward-only; JAX remains the default and supplies training gradients.

This is a distinct backend from both the generic row lowerer and the core step-circuit WAM (still at M2c in the pinned status report). Do not assume an optimization in one is available in every other path.

## 7. Code map: where to find these decisions

The paths below are verified at the pinned repository revision. Approximate line offsets are specific to 63b3292b; use the identifiers or search commands if checking a newer revision. Prolog predicates include their arity; Python names are classes/methods or functions. Links open the source rather than a concept-only description.

| Concern | Source and search anchors |
| --- | --- |
| Declared GPU interface | [ptx_predicate.pl](https://github.com/s243a/UnifyWeaver/blob/63b3292b/src/unifyweaver/targets/ptx_predicate.pl): `ptx_predicate/2`; [ptx_body_shape.pl](https://github.com/s243a/UnifyWeaver/blob/63b3292b/src/unifyweaver/targets/ptx_body_shape.pl): `ptx_body_shape/3`, internal `classify_pred/6` |
| Entry point and preconditions | [ptx_row_lower.pl](https://github.com/s243a/UnifyWeaver/blob/63b3292b/src/unifyweaver/targets/ptx_row_lower.pl#L141): `ptx_row_lower/5` classifies, invokes `ptx_load_facts/4`, validates obligations and selects export mode; `ptx_row_id_domain/4` |
| Schedule and size planning | Same file, `loop_option/2`, `in_kernel_option/3`, `in_kernel_export/3` near lines 882–947; `budget_compile/5`, `plan_candidate/6`, `plan_compile/4`, `next_passes/3`, `plan_scan/10`, `max_passes_needed/2` near 1226–1363 |
| Packing | Same file, `findall_list/13`, `list_pack/2`, `list_reads/2`, `list_slots/6`, `slot_position/4`, `agg_reduce/6` near 2200–2313. Search `list_store` for the emitted effectful op and `slot_reads` for flag-guarded scans. |
| PTX emission | [ptx_codegen.py](https://github.com/s243a/UnifyWeaver/blob/63b3292b/src/unifyweaver/targets/wam_circuit_py/ptx_codegen.py): `_Lowerer.op_index_read` (~559), `_Lowerer.op_list_store` (~639), `lower_circuit`, `emit_row_ptx` (~1161), `loop_program` (~1484) |
| Runtime and CPU twin | [ptx_rows.py](https://github.com/s243a/UnifyWeaver/blob/63b3292b/src/unifyweaver/targets/wam_circuit_py/ptx_rows.py): `RowPredicate.run_kernel_cpu`, `RowPredicate.run_cpu`, `RowPredicateOp._passes`, `RowPredicateOp.run`, `RowPredicateOp.checked`, `default_max_passes` |
| Fallback policy | [ptx_methods.py](https://github.com/s243a/UnifyWeaver/blob/63b3292b/src/unifyweaver/targets/wam_circuit_py/ptx_methods.py): `MethodChain.run_cpu`, `MethodChainOp.checked`; [ptx_row_oracle.pl](https://github.com/s243a/UnifyWeaver/blob/63b3292b/src/unifyweaver/targets/ptx_row_oracle.pl): `ptx_row_oracle/6` |
| Real-valued path | [ptx_real.py](https://github.com/s243a/UnifyWeaver/blob/63b3292b/src/unifyweaver/targets/wam_circuit_py/ptx_real.py): `_Lowerer._loop`, `lower_real`, `emit_ptx` |
| CLI and fixtures | [scripts/ptx_rows.pl](https://github.com/s243a/UnifyWeaver/blob/63b3292b/scripts/ptx_rows.pl); [examples/ptx_rows/gpu_check.py](https://github.com/s243a/UnifyWeaver/blob/63b3292b/examples/ptx_rows/gpu_check.py); [gpu_check_in_kernel_default.py](https://github.com/s243a/UnifyWeaver/blob/63b3292b/examples/ptx_rows/gpu_check_in_kernel_default.py) |

### Quick navigation from a repository checkout

No code execution needed; these are source searches:

```bash
rg -n 'ptx_row_lower\(|in_kernel_option\(|budget_compile\(|plan_scan\(' src/unifyweaver/targets/ptx_row_lower.pl
rg -n 'list_pack\(|list_reads\(|findall_list\(|list_store' src/unifyweaver/targets/ptx_row_lower.pl
rg -n 'def (op_index_read|op_list_store|emit_row_ptx|loop_program)' src/unifyweaver/targets/wam_circuit_py/ptx_codegen.py
rg -n 'class RowPredicate|def (_passes|checked|run_kernel_cpu)' src/unifyweaver/targets/wam_circuit_py/ptx_rows.py
```

Focused regression suites: `tests/test_ptx_row_lower.pl`, `tests/test_ptx_rows.py` (DefaultInKernelTest, TorchDefaultInKernelTest, StablePackTest, ListStoreTest), `tests/test_ptx_method_policy.py`, `tests/test_ptx_findall_trace.py` and `tests/test_wam_circuit_real_ptx.py`. The recorded hardware checks are separate from hosted CPU CI. GPU benchmark driver and recorded commands: `benchmarks/ptx_findall_trace/findall_trace.py`, `sass_loads.py`, `report.py`, and `benchmarks/wam_circuit_real_ptx/`.

## 8. Apply this to the bounded grammar project

The bounded grammar proposal is a prospective application, not an existing lowering.

The proposed first grammar has only three bounded sentence patterns and no unbounded recursion. Prefer a small static forward dataflow: compute reusable noun-phrase spans and permitted verbs first, join at adjacent token positions, and evaluate the possible templates with complete input consumption. This need not be a loop over templates on the host.

- Reuse span matches across templates; avoid independently expanding the same noun phrase everywhere.
- Measure IR and PTX generation size as sentence length, number of templates, lexical ambiguity, and parse-result cap increase. A list of all parses can have precisely the packing problem described above. Even when max_ops fits, many simultaneously live span flags can raise register pressure, reduce occupancy or spill to local memory. Record ptxas registers/thread and spill bytes, and profile occupancy and memory traffic where feasible; do not infer them from IR ops alone.
- If the static form grows too much, compare a bounded device loop or staged shared relations. For larger ambiguity, consider a parallel span/candidate representation; a single busy thread is not necessarily ideal.
- Preserve all candidate results and status/diagnostic precedence. Do not optimize by silently accepting the first parse or losing a later error.
- CPU first, exact simulator and hardware parity second, then sense ranking. Device-resident BERT integration is a separate future interop test, not an established property of the grammar.

The scheduling objective is affordable total compute and reproducible correctness, not a mandate that every operation be unrolled or that the kernel never contain a loop.

## Primary project references

- [WAM Circuit IR Implementation Status](https://github.com/s243a/UnifyWeaver/blob/63b3292b/docs/WAM_CIRCUIT_STATUS.md) and [Declarative Model Status](https://github.com/s243a/UnifyWeaver/blob/63b3292b/docs/DECLARATIVE_MODEL_STATUS.md), current for the pinned status snapshot.
- [PTX Predicate Bodies](https://github.com/s243a/UnifyWeaver/blob/63b3292b/docs/proposals/PTX_PREDICATE_BODIES.md), especially §8.9, §9, §10.7, §11.5, §11.9–11.10.
- [#4532](https://github.com/s243a/UnifyWeaver/pull/4532) resumable host passes; [#4541](https://github.com/s243a/UnifyWeaver/pull/4541) size planning; [#4551](https://github.com/s243a/UnifyWeaver/pull/4551) in-kernel loops; [#4567](https://github.com/s243a/UnifyWeaver/pull/4567) clean warmed measurements; [#4570](https://github.com/s243a/UnifyWeaver/pull/4570) default choice.
- [#4574](https://github.com/s243a/UnifyWeaver/pull/4574) workload trace and [#4596](https://github.com/s243a/UnifyWeaver/pull/4596) stable packing/guarded reads; [trace README](https://github.com/s243a/UnifyWeaver/blob/63b3292b/benchmarks/ptx_findall_trace/README.md).
- [#4603](https://github.com/s243a/UnifyWeaver/pull/4603) real PTX lowering and [GPU receipt](https://github.com/s243a/UnifyWeaver/blob/63b3292b/benchmarks/wam_circuit_real_ptx/results/gtx1660super_0287f52/gpu_check.md).
