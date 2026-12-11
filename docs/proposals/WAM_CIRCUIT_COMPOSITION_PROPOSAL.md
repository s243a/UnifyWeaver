# Proposal: Composable Multi-Step Execution in the WAM Circuit (Guarded Bundles, Fusion, and Learned Shortcuts)

Status: Draft / discussion (revised after review of `1822945`)
Implementation checklist: [docs/WAM_CIRCUIT_STATUS.md](../WAM_CIRCUIT_STATUS.md)
Parent: [WAM_CIRCUIT_IR_PROPOSAL.md](WAM_CIRCUIT_IR_PROPOSAL.md) (A3, A4, A8, A9, A10, A13, A14; section A15 points here)

## Summary

Today the WAM step circuit (`wam_circuit_ir.pl`) executes **one** WAM reference tick per pass: state `S_t` goes in, state `S_{t+1}` comes out. When a neural network (such as a looped transformer) or a feedforward circuit wraps that transition, executing one tick per loop iteration limits throughput on long proofs.

This proposal defines a two-stage framework for composing multiple WAM ticks into one pass while keeping the single-step reference WAM (`ref_wam_step/3` in `wam_circuit_ir.pl`) as the exact ground-truth oracle:

1. **Stage 1 — Compiler Stage (exact, unified fixed-width window first):**
   - **Guarded `k`-slot bundle window (starting at `k = 2`):** Use the same fixed-width window for both static and dynamic code so we do not maintain two separate WAM implementations. When the compiler knows the program, it can certify a bundle in advance (or emit a static upper bound `bundle_len[P]`); otherwise the runtime checks opcode-specific guards and falls back to 1 exact step before committing.
   - **Static basic-block fusion (later, benchmark-gated):** Fuse commuting or symbolically simplified blocks for constrained/hot predicates only if benchmarks show it beats the guarded `k`-slot window on wall time and circuit depth.
2. **Stage 2 — Trainer Stage (learned scheduling first, full-state shortcuts later):**
   - **Learned block/schedule proposal (exact-guarded):** Let the neural model propose *which* exact block to run (e.g., "try this 4-step block"), checked by exact guards. This learns scheduling without letting the model silently corrupt a binding.
   - **Shortcut-modulated full-state jumps (`Delta_t`):** Later experiment conditioning `f_theta(S, Delta_t)` on step size `Delta_t` to jump across data-dependent hazards, with end-to-end latency measured including verification/fallback and A10 continuation replay when search order changes.
   - **Parallel Newton / DEER scans (tested last):** Experimental training-time acceleration on a small smoothed state with structured Jacobians.

The first build answers one concrete question: **can a guarded two-slot bundle (`k = 2`) preserve exact reference-machine state and actually run faster?**

---

## Exact Execution Contract (Reference-Machine Parity)

Every Stage 1 composition mode must preserve bit-for-bit parity with `ref_wam_step/3` and `ref_wam_advance_p/5` in `src/unifyweaver/targets/wam_circuit_ir.pl` (including all A4 contracts: absorbing halt on `fail`/`incomplete`/`done`, masked inactive reads, and exact `±2^24` integer arithmetic).

Three reference-machine rules constrain any multi-step bundle:

1. **Tick budget vs. PC advance (PDL work):**
   - In `ref_wam_step/3`, absorbing halt (`fail`, `incomplete`, or `done` already 1) is checked first, and pending PDL work (`pdl_top > 0`) is checked second. A pending PDL tick executes `ref_wam_pdl_step/3` with **no instruction fetch and no `P` advance**.
   - Therefore, bundle budgets must be defined in **reference-machine ticks**, not just consecutive PCs. Any state with `pdl_top > 0` or an absorbing halt takes 1 exact reference tick (never multi-instruction fetch).
2. **Exact `P` advancement (`P := P + m` is wrong in general):**
   - Per `ref_wam_advance_p/5`, an ordinary `fail` on a non-transfer instruction **still advances `P` by 1**, whereas `incomplete`, `done`, control transfers (`call`, `execute`, `proceed`), and PDL ticks **do not advance `P`**.
   - Any bundle that simply sets `P := P + m` produces the wrong `P` whenever an instruction becomes `incomplete` or `done`, or when a prefix stops early.
3. **Exact prefix commit vs. guard-and-fallback:**
   - Consider 1 heap slot remaining (`heap_top = H - 1`) and two consecutive instructions `put_constant(a, A1); put_constant(b, A2)`.
   - The single-step reference machine executes tick 1 (writes `a`, updates `A1`, advances `P -> P + 1`), then executes tick 2 and reports `incomplete` (leaving `a` and `A1` written and `P` at `P + 1`).
   - A whole-bundle capacity check `heap_top + 2 <= H` that rejects both instructions and reports `incomplete` at `P` would **lose the first write and stop at the wrong PC**.
   - Exact rule:
     - **Slice 1 (before prefix handling):** If the bundle guard fails, **do not report `incomplete` from the bundle**; fall back before committing anything and take **1 exact reference step**. On the one-slot-left case, the first pass executes `put_constant(a, A1)` cleanly, and the next pass hits `incomplete` at `put_constant(b, A2)` with identical state and `P`.
     - **Later (prefix commit):** If partial-bundle commit is added, it must commit the exact effects of slots `0..i` up to the first failing/incomplete slot and set `P` to the exact reference stopping PC.

---

## Algebraic and Systems Foundations

Viewing a WAM tick as a state transformer `f: S -> S` connects four ideas, each with clear limits:

| Framework | Core Mechanism | Where It Applies (and Its Limit) |
|---|---|---|
| **Endomorphism monoid** (`Endo s = s -> s`) | Function composition `(g o f)(s) = g(f(s))` is associative with identity `id` | Associativity alone does **not** make arbitrary WAM steps parallel; parallelization requires cheaply composable summaries (bounded-size representations) |
| **Associative parallel prefix scan** (Blelloch scan) | Composes `L` transitions in `O(log L)` depth when summaries compose cheaply (e.g., small affine maps or finite transition tables) | Linearized DEER refinement steps (Stage 2) or restricted affine/table sub-blocks; not general `index_read` WAM steps |
| **Guarded `k`-slot bundling / VLIW / superinstructions** | Issues a certified or guarded window of `k` independent effects per pass, falling back to 1 exact step when guards fail | Primary exact Stage 1 mechanism; keeps one WAM implementation and bounded compile time |
| **Shortcut-modulated looped models** (e.g., LoopFormer) | Conditions a shared looped block on step size `Delta_t` | Precedent for step-size conditioning in Stage 2.2b after exact-guarded scheduling |

Because `index_read` makes arbitrary WAM steps nonlinear and data-dependent, exact compiler bundling stops at runtime aliases, control transfers, and PDL work; Stage 2 explores learned scheduling and multi-step shortcuts across those boundaries.

---

## Stage 1: Compiler Stage (Exact Multi-Step Composition)

### Case 1 / 2.1 Unified: Fixed-Width Guarded `k`-Slot Window

Rather than building two separate multi-step WAM engines (one for static programs and one for dynamic programs), start with **one fixed-width `k`-slot window** (`k = 2` first):

- **Static certification / upper bound (`bundle_len[P]`):** When the program is known at compile time, the compiler emits `bundle_len[P]` as a **static upper bound** on how many instructions starting at `P` *may* bundle. It is only unconditionally safe if proved for every runtime state reaching `P`; otherwise runtime guards still run and fall back to 1 exact step.
- **Opcode-specific guards and extended effect analysis:** Build on the existing instruction-effects analysis in `wam_circuit_ir.pl`, extended to cover:
  - **Heap aliasing:** Distinct `A` registers (`A1`, `A2`) can alias the same heap cell (e.g., `pair(X, X)`), so distinct register indices never imply disjoint heap cells without a proof or runtime guard.
  - **Frame and heap state:** Do not assume `allocate` or `put_variable` are plain affine maps; check their actual frame/heap side effects and capacity guards (`env_top`, `heap_top`).
  - **Stopping conditions:** Any absorbing halt (`fail`/`incomplete`/`done`), pending PDL tick (`pdl_top > 0`), or control transfer (`call`/`execute`/`proceed`) forces the 1-step exact path.
- **Dynamic issue vs. deeper static fusion:** Start with `k = 2` guarded bundles. Let empirical benchmarks (wall time, circuit depth/size, steps committed per pass) decide whether wider windows (`k = 4`), runtime dynamic hazard detection for unknown code tables, or deeper static basic-block fusion (Case 1) earn their complexity.

---

## Stage 2: Trainer Stage (Learned Multi-Step Composition)

### Case 2.2a: Learned Block / Schedule Proposal (Exact-Guarded, First Learned Step)

Before asking a neural model to predict the entire next WAM state, let the model **propose which exact block or bundle to run on the current reference path** (for example, "try this 4-step exact block" starting at `P`):

- Exact guards verify whether the proposed block is legal for the current state `S_t`.
- If the guard passes, the exact circuit executes the block; if it fails, execution falls back to 1 exact step.
- This lets the neural layer learn scheduling along the current reference path **without ever being able to silently corrupt a variable binding**.
- **Scope boundary (no clause reordering here):** Learning which exact block to run on the current reference path is distinct from learning which clause to try. Changing clause order belongs in the separate A10 experiment, because a legal continuation does not by itself guarantee the same first answer or that no alternatives were lost.

### Case 2.2b: Shortcut-Modulated Full-State Jumps (`Delta_t`, Later Experiment)

Following step-size conditioning in looped transformers (such as LoopFormer):

- Condition `S_{t + Delta_t} = f_theta(S_t, Delta_t)` on step size `Delta_t in {1, 2, 4, 8, ...}` with exact multi-step WAM teacher supervision and shortcut consistency (`f_theta(S_t, 2d) ~ f_theta(f_theta(S_t, d), d)`).
- **Verification cost honesty:** Replaying all `k` reference steps to verify every jump is a **correctness baseline, not an inference speedup**. Any benchmark of Case 2.2b must include verification and fallback latency in the end-to-end wall-time measurement.
- **Search-order soundness (A10):** If the learned model changes search order (e.g., clause/branch skipping once M2d backtracking exists), soundness requires **A10's continuation replay**, not merely checking that a proof succeeded or that the heap is well-formed.

### Case 2.3: Parallel-in-Step Newton / DEER Scans (Tested Last)

Parallel Newton methods (DEER / SNLP) linearize a smoothed step map across `L` trajectory steps and run an associative parallel prefix scan of `O(log L)` depth **per Newton refinement iteration**:

- This gives logarithmic depth *per refinement*, **not** a guarantee on total wall-clock time or convergence iterations.
- Test Case 2.3 **last**, on a small smoothed state with structured Jacobians, and compare total wall-clock time (including linearization and all refinement iterations) against sequential rollout and `jax.vmap` batching.

---

## Unified Selection Policy

Mirroring the per-value-class compiler selection in A14 (`number_encoding/1`), both compiler and trainer select the composition strategy explicitly:

| Layer | Option | When Selected |
|---|---|---|
| Compiler (exact) | `step_mode(single)` | Default reference / debugging / exact parity oracle |
| Compiler (exact) | `step_mode(guarded_bundle(K))` | Primary Stage 1 target (`K = 2` first); uses static upper bound `bundle_len[P]` when available + runtime guards with 1-step exact fallback |
| Compiler (exact) | `step_mode(fused_blocks)` | Benchmark-gated future option for constrained/hot predicates if static fusion beats `guarded_bundle(K)` |
| Trainer (learned) | `learned_scheduler(exact_guarded)` | Stage 2.2a: model proposes exact block/schedule, verified by exact guards |
| Trainer (learned) | `shortcut_schedule(Delta_ts)` | Stage 2.2b: later full-state shortcut experiment (with verification/fallback latency measured and A10 replay) |
| Trainer (learned) | `trajectory_solver(sequential \| deer_scan)` | Stage 2.3: tested last on small smoothed states with structured Jacobians |

---

## Implementation and Evaluation Plan

### Slice 1 (First Build — Small, Exact, Measurable)

Answer one question: **can a guarded `k = 2` bundle preserve exact reference-machine state and run faster?**

1. **Two concrete `k = 2` bundle cases (build Case A first):**
   - **Case A — Guarded `put_constant` pair (build first):** Two `put_constant` writes to distinct `A` registers, deriving their heap addresses as `H_0` and `H_0 + 1` from the entry `heap_top` with an explicit guard that both allocations fit (`heap_top + 2 <= H`) and that the caller has at least 2 reference ticks remaining.
   - **Case B — Read-only `get_constant` pair (only when write-free):** Non-aliasing alone does **not** make two `get_constant` instructions safe to bundle: if slot 0 has a distinct ground argument that fails its check and slot 1 has a distinct unbound variable it would bind, the exact machine fails at slot 0 and leaves slot 1's variable untouched. Until prefix commit exists, only bundle two `get_constant` instructions when both checks are proved to succeed without writes (otherwise take 1 exact step).
2. **Exact fallback:** Until prefix handling is implemented, whenever any guard fails (capacity, remaining tick budget `< 2`, aliasing or potential write-after-fail, `pdl_top > 0`, absorbing halt, control transfer, or non-bundleable opcode), execute **1 exact reference step** before committing anything.
3. **Required correctness tests (compare every wire and table against 1 or 2 `ref_wam_step/3` ticks):**
   - Happy-path 2-tick parity for Case A and Case B.
   - **One-slot-left capacity test** (`heap_top = H - 1` on `put_constant(a, A1); put_constant(b, A2)`): must commit `a` and `A1` on pass 1 (`P -> P + 1`) and report `incomplete` on pass 2 (`P` unchanged).
   - **One-tick-left budget test:** When the caller has only 1 reference tick left in its step budget, a two-slot bundle must execute only 1 tick (not 2).
   - **Terminal / absorbing halt states** (`done = 1`, `fail = 1`, `incomplete = 1`) and **pending PDL tick** (`pdl_top > 0`).
   - **Aliased-input and fail-before-bind negative tests:** Distinct `A` registers pointing to the same heap cell, and a distinct failing ground `A1` paired with an unbound `A2` on `get_constant`, verifying the guard refuses bundling and falls back to exact single-step execution.
4. **Required 3-way benchmark:**
   - Compare (1) repeated single-step, (2) two-step serial unrolling inside one circuit, and (3) actual parallel `k = 2` bundling.
   - Report **wall time**, **circuit depth and size**, and **reference steps committed per pass**. (Fewer circuit invocations alone does not prove a speedup if one invocation hides two serial layers.)

### Later Slices (Gated on Slice 1 Results)

- **Slice 1 measured baseline (merged in PR #4434):** On straight-line `put_constant` in Prolog, specialization dropped full single-step from 8,744 ops / depth 382 (3,291 ms) to 459 ops / depth 9 (280 ms), while the guarded `k = 2` parallel bundle ran at 915 ops / depth 9 (295 ms, 9 passes for 17 ticks). Parallel `k = 2` cut lowered wire depth per tick in half (9 for 2 ticks vs. ~18 for 2 serial specialized ticks) without beating specialized single-step on sequential Prolog CPU. Next hardware test: compare specialized single-step vs. guarded `k = 2` on JAX CPU and GPU (single query and batched, compiling the whole window and separating warm execution from compilation and transfers).
- **Slice 2:** Exact prefix commit (so a guard failure on slot 1 can commit slot 0 in the same pass with exact stopping `P`) and wider windows (`k = 4`) / dynamic runtime hazard checks if JAX CPU/GPU benchmarks justify them.
- **Slice 3:** Static basic-block fusion (Case 1) if benchmarks show further depth/wall-time gains over guarded bundles.
- **Slice 4 (after JAX smoothed mode):** Stage 2.2a exact-guarded learned block proposal, then Stage 2.2b full-state shortcuts (measuring verification/fallback overhead and A10 replay), and finally Stage 2.3 DEER on a small smoothed state with structured Jacobians.

---

## What Fits in One Forward Pass?

A practical question for neural-style execution is how much WAM work fits inside one forward pass of a fixed-depth network, and what kinds of workloads benefit most from combining steps.

### Reference Model Depth Scale

Dense transformer models provide a concrete depth reference (each layer has one feed-forward MLP block):

| Reference Model | MLP Blocks per Forward Pass |
|---|---:|
| [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B#introduction) | 24 |
| [Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B#introduction) | 28 |
| [Qwen2.5-32B](https://huggingface.co/Qwen/Qwen2.5-32B#introduction) | 64 |
| [Qwen2.5-72B](https://huggingface.co/Qwen/Qwen2.5-72B#introduction) | 80 |

There is **no 1:1 conversion** from a Circuit IR operation to one transformer MLP block: table reads, writes, guards, and state routing all contribute to actual lowered cost, and `#4434`'s reported depth of 9 counts wire dependencies rather than table-write bandwidth.

### Separating Code Size, Executed Ticks, and Peak State Size

Capacity measurements should always report three axes separately rather than conflating them:

1. **Code size** (number of instructions / predicate table entries): a large predicate table can still execute a very short path.
2. **Executed ticks** (number of `ref_wam_step/3` ticks before halting): a tiny recursive program can consume hundreds of ticks.
3. **Peak state size** (heap, register, environment, and PDL table footprint): controls circuit width and memory pressure.

### Multi-Tick Capacity Test Sketch (Existing Backends)

Before adding any new backend, measure capacity on the backends already on `main` (Prolog, NumPy, Handwired JS, JAX) by comparing **1, 2, 4, and 8 ticks** in one compiled call against exact reference stepping across three workload shapes:

- straight-line writes (`put_constant` / `set_*`),
- nested calls (`call` / `allocate` / `deallocate`), and
- compound unification (including `pdl_top > 0` ticks).

For each `(ticks, workload)` cell, record lowered depth, op count, peak state memory, warm execution time, and **completion rate** (how often a query finishes inside that single compiled call versus returning a continuation or falling back).

### First 24-Stage Application Benchmark: Filing-Graph Routing (Feature Geometry to Logical Rules)

General symbolic simplification tends to be deeply serial (each rewrite depends on the term produced by the previous rewrite). By contrast, **graph routing**—such as bookmark filing over a folder hierarchy—can exploit shallow parallel composition:

- **Relation squaring (precompute geometry, not query decisions):** Fixed folder links and offline alignment scores can be prepared ahead of time, and Boolean/fuzzy relation squaring (with self-links) reaches up to 2, 4, then 8 hops in 3 composition rounds on fixed relations (trading extra width/memory for logarithmic rounds; see [Stanford CME 305 Lecture 9](https://web.stanford.edu/class/cme305/Files/l9.pdf#page=4)). However, if a rule opens an edge based on *this bookmark's* fit and slope, squaring the graph before applying that query-specific gate can admit paths the rule would reject. For the 24-stage test, **gate first, then measure how many hops actually fit after lowering**. Start with exact Boolean reachability as the reference; for a fuzzy baseline, use weakest-edge path strength and strongest-path aggregation (`min` along edges, `max` over paths) as a routing score rather than a calibrated probability.
- **Turning feature-space geometry into logical predicates:**
  - Use a **filing-aware projection** (directions that preserve distinctions S1 uses between folders and ancestors, rather than raw embedding variance) and offline **kernel-weighted local PCA** / local slopes so the 24-stage forward budget is spent on routing rather than recomputing geometry.
  - Keep **position** (branch fit: S1 mass over descendant folders or filing-aware projection score) and **directional derivative** (how branch evidence changes under a small move along a principal axis, plus alignment `|v . w|` or subspace alignment across nearby patches) as separate predicate inputs.
  - Example shallow Prolog rule: *explore child `C` if parent `P` is plausible (position), a small move along a filing-relevant axis favors `C` over its siblings (derivative), and the local principal direction stays aligned across the move.* A strong derivative alone suggests where to look next without claiming membership.
  - Keep separate dot products until the final gate (`max(s_1, s_2)` for OR, `min(s_1, s_2)` for AND, and selected cross-products for conjunctions) rather than collapsing distinct evidence scores into one sum.
- **Normalized-vector derivatives as rotations (Givens / wedge products):**
  - When feature vectors are normalized onto the unit hypersphere \(S^{r-1}\), one local move along a unit tangent direction \(u\) takes place in a **single plane**: \(x' = \cos(\theta)\,x + \sin(\theta)\,u\). Given \(\theta\), that is **linear \(O(r)\) work** in the filing dimension \(r\) (the \(r(r - 1)/2\) count describes available coordinate planes, not the per-move cost), and is structurally the same 2x2 orthogonal `affine` op used by Phase Numbers in A14. Keep the **original unnormalized branch-fit score** alongside the normalized vector so normalization does not discard strength-of-fit information.
  - **Distortion caveats (and what to test first):**
    1. **Projection sibling-ranking distortion (test first):** A rotation can preserve angles perfectly inside the \(r\)-dimensional subspace and still steer toward the wrong sibling if the filing projection dropped the direction that mattered. First test whether the projection preserves which child the slope favors.
    2. **Non-commutativity / curvature (holonomy):** Rotations in \(\mathrm{SO}(r)\) for \(r \ge 3\) do not commute, so composing multiple rotations depends on order and deviates from flat tangent addition by \(O(\theta^2)\) for large angles (keep moves local / small-angle).
    3. **Local tangent-plane twist:** If the local principal subspace twists between adjacent patches, a fixed-basis rotation can distort angles outside the chosen plane.
- **Planned evaluation (held-out bookmarks, same shortlist size):**
  - Compare **S1 alone** vs. **hierarchy-only routing** vs. **hierarchy + learned geometric edges** (isolating distance-only vs. distance + rotation/alignment, and position-only vs. position + directional slopes).
  - Report recall at the same shortlist size and how many useful routing hops fit under a 24-stage lowered budget.

### Worked Example: Ancestry as an Exact Graph Kernel

UnifyWeaver already uses a [native WAM-C ancestor kernel](../../WAM_C_TARGET_NEXT_STEPS.md) to move graph work out of instruction-by-instruction dispatch. The same idea can guide Circuit IR lowering. Start with a fixed, acyclic hierarchy with one declared parent per node. Define `ancestor_at(node, 0) = node`, `ancestor_at(node, 1) = parent(node)`, and return an explicit no-ancestor result past the root. This is a specific query mode, not a replacement for the general `category_ancestor/4` predicate, which can enumerate multiple paths and use a visited set.

**Choose the traversal strategy for the workload:**

| Strategy | Best fit and tradeoff |
| --- | --- |
| Parent walk or exact host kernel | One pointer per node and one dependent read per hop. Use as the reference; the host kernel moves dispatch out of the WAM but does not make the walk itself parallel. |
| Precomputed ancestor chain | Resolve the node, fetch its chain, then select index `i`. An indexed `(node, i)` table fuses the last two stages if only one ancestor is needed. Storing every full chain costs up to `O(N D)` entries for `N` nodes and maximum depth `D`, but fetching a chain once lets several rules reuse it. |
| Binary lifting | Store 1-, 2-, 4-, and 8-hop pointers and continue up to the depth bound. Read the 8-, 4-, then 1-hop pointer to get the 13th ancestor. General indexed queries use at most `O(log(D + 1))` dependent reads with `O(N log(D + 1))` entries. A monotone test along a chain also allows a largest-jump-first search for its boundary; a nonmonotone test can miss a parent that was skipped. |

Build the jump table by doubling: every node's next row is `jump[k+1][v] = jump[k][jump[k][v]]`, propagating a missing-node sentinel. All nodes can be processed in parallel within a round; the rounds and the selected jumps for one query still depend on earlier results. In a graph with multiple parents, keep the principal-parent policy explicit or use a general reachability kernel instead. Independent branch checks can run in parallel for existence (OR) or max-score aggregation. Do not substitute that reduction for ordered Prolog answers, cuts, or effectful goals. A query-specific edge gate must be checked along the entire jump, not just at its endpoint. Use gated composition or exact traversal if the static table cannot certify it.

**Keep learned key resolution separate.** If the input is an embedding rather than a node ID, a Procrustes fit can align it to the node-key space, followed by a single-query dot-product lookup over candidate keys. That is a learned mapping tested on unseen inputs, not a proof of node identity. Resolve to a discrete ID before applying the exact kernel; a soft weighted average of chain values is not an ancestor chain. Abstain or use an exact resolver when one is available and the match is uncertain. An exact kernel guarantees ancestry only for the selected node and graph snapshot. Neither lookup nor binary lifting is presumed faster end to end: scoring all embedding keys, storing chains, decoding a selected key, and crossing a host boundary have different costs.

**First benchmark.** Compare a parent walk, chain lookup and binary lifting with known IDs on the same graph. Check the full chain or indexed answer as appropriate, including zero hops, the root, over-depth queries, and explicit no-match behavior. Pin the graph snapshot and report table build time, table size, warm latency and batch throughput, lowered depth and width, and host work separately. Then add the learned resolver and measure node-ID accuracy and end-to-end answer agreement separately. “Resolve → fetch → select” describes three logical stages, not three measured neural layers; count the actual lowered operations and keep any host work outside the in-circuit depth claim.

---

## Open Questions

- **Guard cost for `get_constant`:** Until prefix commit exists, bundling two `get_constant` instructions requires both checks to succeed without writes (not just `D1 != D2`). Once prefix commit is available, is a dynamic `D1 != D2` guard plus prefix masking cheap enough to bundle general `get_constant` pairs, or should it wait for static proofs?
- **Exact prefix commit vs. 1-step fallback:** How much throughput is lost by falling back to 1 exact step when slot 1's guard fails (e.g., at the last heap slot), versus adding full prefix-masking hardware?
- **Interaction with Phase Numbers (A14 approximate lane):** Composing `k` increments on a rotating phase counter into a single rotation by `k * omega` may reduce rounding, but it does **not** in general reproduce `k` separate quantized rotations, and drift reduction is not guaranteed to be `k`x. Keep any `k * omega` shortcut strictly in A14's approximate lane, separate from exact parity.

---

## References

- R. Hinze, "An Algebra of Scans", *Mathematics of Program Construction (MPC 2004)*, LNCS 3125 ([Oxford](https://www.cs.ox.ac.uk/people/ralf.hinze/publications/MPC04.pdf)).
- J. Chen and A. Edelman, "Parallel Prefix Polymorphism Permits Parallelization, Presentation & Proof", arXiv:1410.6449 ([arXiv](https://arxiv.org/abs/1410.6449v2)).
- chenglou/handwired, [`lab/ui-exploration/notes/outside-techniques.md`](https://github.com/chenglou/handwired/blob/exploration-2026-09/lab/ui-exploration/notes/outside-techniques.md) (Blelloch parallel prefix scan over finite-state-machine transition functions).
- "Length-Independent State Tracking Under a Parallel Scan" (Neural Finite-State Machine), arXiv:2609.32447 ([arXiv](https://arxiv.org/abs/2609.32447v1)).
- "ScanWeaver: Compiler-Driven Parallelization of Affine Recurrences via Associative Scan Lowering", arXiv:2606.00601 ([arXiv](https://arxiv.org/abs/2606.00601)).
- A. Jeddi, M. Ciccone, B. Taati, "LoopFormer: Elastic-Depth Looped Transformers for Latent Reasoning via Shortcut Modulation", arXiv:2602.11451 ([arXiv](https://arxiv.org/abs/2602.11451)).
- "Unifying Optimization and Dynamics to Parallelize Sequential Computation: A Guide to Parallel Newton Methods for Breaking Sequential Bottlenecks" (DEER), arXiv:2603.16850 ([arXiv](https://arxiv.org/pdf/2603.16850v1)).
- "SNLP: Layer-Parallel Inference via Structured Newton", arXiv:2605.17842 ([Hugging Face Papers](https://huggingface.co/papers/2605.17842)).
- Y. Futamura, "Partial Evaluation of Computation Process—An Approach to a Compiler-Compiler", *Systems, Computers, Controls* 2(5):45–50, 1971.
- Qwen Team, Qwen2.5 Dense Model Cards: [0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B#introduction) (24 layers), [7B](https://huggingface.co/Qwen/Qwen2.5-7B#introduction) (28 layers), [32B](https://huggingface.co/Qwen/Qwen2.5-32B#introduction) (64 layers), [72B](https://huggingface.co/Qwen/Qwen2.5-72B#introduction) (80 layers).
- Stanford CME 305, Lecture 9: Boolean matrix multiplication and graph reachability ([Stanford](https://web.stanford.edu/class/cme305/Files/l9.pdf#page=4)).
