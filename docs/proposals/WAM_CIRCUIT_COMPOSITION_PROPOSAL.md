# Proposal: Composable Multi-Step Execution in the WAM Circuit (Fusion, Superscalar Windows, and Learned Shortcuts)

Status: Draft / discussion
Implementation checklist: [docs/WAM_CIRCUIT_STATUS.md](../WAM_CIRCUIT_STATUS.md)
Parent: [WAM_CIRCUIT_IR_PROPOSAL.md](WAM_CIRCUIT_IR_PROPOSAL.md) (A3, A4, A8, A9, A13; section A15 points here)

## Summary

Today the WAM step circuit (`wam_circuit_ir.pl`) executes **one** WAM instruction per pass: state `S_t` goes in, state `S_{t+1}` comes out. When a neural network (such as a looped transformer) or a feedforward circuit wraps that transition, executing one WAM step per loop iteration wastes depth and limits throughput on long proofs.

This proposal defines a two-stage framework for composing multiple WAM steps into a single feedforward pass while keeping the exact WAM as the ground-truth reference:

1. **Stage 1 — Compiler Stage (exact / fast to compile):**
   - **Static basic-block fusion (Case 1, constrained programs):** When the program is known at compile time, prove that consecutive instructions commute or form an affine block and fuse them into one Circuit IR superstep.
   - **Superscalar / VLIW `k`-instruction window (Case 2.1, general programs):** Fetch `code[P .. P+k-1]` in parallel and commit the longest hazard-free prefix (`1..k` instructions) in one pass. Precomputing a `bundle_len[P]` column (VLIW mode) removes runtime hazard hardware for static programs while keeping dynamic hazard detection for general runtime-loaded programs.
2. **Stage 2 — Trainer Stage (learned multi-step beyond exact hazards):**
   - **Shortcut-modulated looped models (Case 2.2):** Condition the neural transition `f_theta(S, Delta_t)` on step size `Delta_t` and train it with shortcut consistency against exact multi-step WAM teacher trajectories, jumping across data-dependent hazards (derefs, calls, compound unifications) in one pass and verifying at chunk boundaries (A8/A9).
   - **Parallel-in-step Newton / DEER scans (Case 2.3):** During training, parallelize long nonlinear trajectories in `O(log L)` depth by linearizing step Jacobians across all `L` steps and combining them with an associative parallel scan.

Both the compiler and the trainer select the best method per program, block, or training phase rather than forcing one strategy everywhere.

---

## Algebraic and Systems Foundations

Viewing a WAM step as a point-free state transformer `f: S -> S` connects four well-studied ideas:

| Framework | Core Mechanism | Where It Applies Here |
|---|---|---|
| **Endomorphism monoid** (`Endo s = s -> s`, Haskell `State s ()`) | Point-free composition `(g o f)(s) = g(f(s))` is associative with identity `id` | Lets us compose `g o f` before seeing the runtime state `S` |
| **Associative parallel prefix scan** (Blelloch scan) | Composes `L` transitions in `O(log L)` depth whenever composed maps have a bounded representation (e.g. affine pairs `(A, b)` or finite tables) | Static affine basic blocks (Stage 1) and linearized DEER training scans (Stage 2) |
| **Superinstruction fusion & VLIW / superscalar issue** | Specializes a VM to known straight-line runs, or issues a hazard-free window of `k` instructions per cycle | Exact multi-step execution in Circuit IR with bounded compile time |
| **Shortcut-modulated looped transformers** | Conditions a shared looped block on step size `Delta_t` with shortcut consistency | Learned multi-step jumps across data-dependent WAM hazards (Stage 2) |

Why exact algebraic closure alone is not enough for the general WAM: `index_read` makes an arbitrary WAM step nonlinear and data-dependent (the address read depends on the current heap/register state `S`). That is why Stage 1 handles exact composition where hazards are statically or dynamically provable, and Stage 2 handles learned multi-step jumps across data-dependent chains.

---

## Stage 1: Compiler Stage (Exact Multi-Step Composition)

Stage 1 preserves 100% bit-for-bit parity with the single-step exact WAM (`wam_circuit_ir.pl`) and enforces all A4 contracts (absorbing halt on `fail`/`incomplete`/`done`, masked inactive reads, exact `±2^24` integer arithmetic).

### Case 1: Static Basic-Block Fusion (Constrained Programs)

When a predicate's code table is fixed at compile time, the compiler partitions the code into straight-line basic blocks (bounded by `call`, `execute`, `proceed`, or future choice-point ops) and applies two exact rewrites:

1. **Commuting / disjoint-write parallelization:**
   - Consecutive `get_constant` checks on distinct `A` registers (when arguments are known not to alias, or read-only checks), or consecutive `set_constant` / `set_variable` / `set_value` writes into fresh consecutive heap slots `HT, HT+1, ..., HT+m-1`, do not depend on each other's outputs.
   - They lower to **one parallel layer** (depth 1) with a single capacity check `heap_top + m <= H` and a single `heap_top' = heap_top + m` update.
2. **Affine closure over straight-line register/pointer updates:**
   - Sequences of `allocate`, `put_variable`, `put_constant`, `get_variable`, pointer increments (`heap_top`, `struct_ptr`, `P`), and register moves form affine maps plus static writes.
   - Composing `k` affine updates symbolically yields a single `affine` layer (eliminating `k - 1` intermediate steps and temporary wires).

**Trade-off:** Lowest runtime circuit depth and wire count, but requires knowing the program at compile time and can increase compile time if blocks are aggressively unrolled.

### Case 2.1: Superscalar / VLIW `k`-Instruction Window (General Programs)

For arbitrary programs—or when fast compilation and a single universal circuit are preferred—replace single-instruction fetch with a fixed-width **`k`-instruction issue window** (e.g. `k = 2` or `k = 4`):

1. **Parallel fetch:** Read `code_op[P + j]`, `code_a1[P + j]`, `code_a2[P + j]` for `j in 0..k-1` (masking out-of-range slots `P + j >= CodeLen` to a no-op).
2. **Hazard prefix check:** Determine the longest safe prefix `m in [1..k]` that can execute in parallel in one step without changing single-step semantics. A slot `j > 0` stops the bundle (cannot join slot `0..j-1`) if:
   - any earlier slot `i < j` is a control-transfer or halting instruction (`call`, `execute`, `proceed`), or enters PDL unification (`pdl_top > 0` or compound `get_value`/`unify_value`);
   - slot `j` has a read-after-write (RAW), write-after-read (WAR), or write-after-write (WAW) hazard with an earlier slot `i < j` on `reg`, `xreg`, `env_y`, `heap_top`, `struct_ptr`, or `mode_read`;
   - slot `j` could alias a heap cell written by an earlier slot `i < j` (conservatively, two binding instructions such as `get_constant` + `get_value` do not bundle unless proven disjoint).
3. **Parallel commit:** Execute slots `0..m-1` in parallel, combine status flags (`fail = fail_0 or ... or fail_{m-1}`, respecting first-failing-instruction semantics: if slot `i` fails or becomes `incomplete`, writes from slots `j > i` are masked off!), and advance `P := P + m` (or take the control transfer if slot `m - 1` is `call`/`execute`/`proceed`).
4. **VLIW bridge (`bundle_len[P]`):** For compiled programs, the compiler can precompute the safe bundle length `m` for every PC `P` and store it in a read-only `code_bundle[CodeLen]` table. The circuit then skips dynamic hazard-comparison gates and simply activates slots `0 .. code_bundle[P] - 1`. Dynamic hazard detection remains available for runtime-loaded code tables.

**Why Case 2.1 is the primary Stage 1 workhorse:** Circuit size scales only with the small fixed window `k` (not with program length), compile time stays fast, and it works on both constrained and general WAM programs.

---

## Stage 2: Trainer Stage (Learned Multi-Step Composition)

Exact compiler methods (Case 1 and Case 2.1) must stop at data-dependent hazards: a 6-hop `deref` chain, a `call` into a helper predicate, or a multi-step PDL unification cannot be statically collapsed into one exact step without knowing the runtime heap. Stage 2 addresses those chains during neural training and looped inference.

### Case 2.2: Shortcut-Modulated Looped Model (`Delta_t` Multi-Step Jumps)

Following shortcut-modulated looped transformers (such as LoopFormer):

- Condition the shared neural transition block on a step-size parameter `Delta_t in {1, 2, 4, 8, ...}`: `S_{t + Delta_t} = f_theta(S_t, Delta_t)`.
- **Self-consistency + exact WAM teacher supervision:** Because the exact WAM evaluator runs cheaply in Prolog/NumPy/JAX, we have exact multi-step ground truth `(S_t, Delta_t) -> S_{t + Delta_t}` for any `Delta_t`, plus shortcut consistency encouraging `f_theta(S_t, 2*d)` to match `f_theta(f_theta(S_t, d), d)`.
- **Chunk-boundary verification (A8/A9):** Inside a chunk, the looped model can take large `Delta_t` jumps across data-dependent chains; at chunk boundaries, the exact WAM verifies or snaps the state and detects any deviation via A4 status / WAM-teacher replay.

### Case 2.3: Parallel-in-Step Newton / DEER Scans (Training Acceleration)

During training on long trajectories of length `L`, running a nonlinear looped model sequentially takes `O(L)` serial steps. Using parallel fixed-point / Newton methods (DEER / SNLP):

- Initialize a trajectory guess `S_0, S_1^(0), ..., S_L^(0)` in parallel.
- Linearize the smoothed step map around all `L` states simultaneously to obtain affine pairs `(J_t, b_t)`.
- Run an **associative parallel prefix scan** (`O(log L)` depth) over `(J_t, b_t)` to compute the Newton update for all `L` states at once, iterating a small number of times to convergence.
- This is primarily a **training-time** (and batch-rollout) accelerator; inference uses Stage 1 exact bundling or Stage 2.2 shortcut jumps.

---

## Unified Selection Policy

Mirroring the per-value-class compiler selection in A14 (`number_encoding/1`), both the compiler and trainer select the composition strategy explicitly:

| Layer | Option | When Selected |
|---|---|---|
| Compiler (exact) | `step_mode(single)` | Default reference / debugging / exact parity oracle |
| Compiler (exact) | `step_mode(vliw(K))` | Compiled programs with fast build time and fixed `K`-width circuit |
| Compiler (exact) | `step_mode(superscalar(K))` | General runtime-loaded code tables needing dynamic hazard checks |
| Compiler (exact) | `step_mode(fused_blocks)` | Constrained/hot predicates where static basic-block fusion maximizes single-pass depth reduction |
| Trainer (learned) | `shortcut_schedule(Delta_ts)` | Looped neural training & inference jumping across data-dependent hazards |
| Trainer (learned) | `trajectory_solver(sequential \| deer_scan)` | Long smoothed training rollouts where `O(log L)` parallel scan beats `O(L)` serial unrolling |

Every Stage 1 mode must pass **exact full-state parity** against `step_mode(single)` at every committed bundle boundary (all tables, all wires including `P`, `cp`, `E`, `pdl_top`, and A4 status).

---

## Implementation and Evaluation Plan

1. **Slice 1 — VLIW `k`-window (`k = 2`, then `k = 4`) in exact Prolog + Ref WAM:**
   - Add static hazard analyzer in `wam_circuit_target.pl` emitting `code_bundle[CodeLen]` (starting conservatively with safe non-aliasing ops: `put_constant`, `put_variable`, `get_variable`, `set_constant`, `set_variable`, `allocate`).
   - Implement the `k`-slot parallel step lowering with prefix-masked `fail`/`incomplete` (a failure in slot `i` masks writes in slots `j > i`).
   - Verify exact end-to-end and bundle-boundary parity against `step_mode(single)` on all M2a–M2c fixtures and seeded random programs, and measure step-count reduction.
2. **Slice 2 — Dynamic superscalar `k`-window (runtime hazard mask):**
   - Lower the hazard check into Circuit IR `boolean` ops so arbitrary runtime-loaded code tables get `1..k` steps per pass without precomputed `code_bundle`.
3. **Slice 3 — Static basic-block fusion (Case 1):**
   - Fuse commuting `get_constant`/`set_*` runs and affine pointer/register blocks for constrained predicates; benchmark circuit size and step count against `vliw(4)`.
4. **Slice 4 — Learned multi-step shortcuts & DEER training (Stage 2, after JAX smoothed mode):**
   - Train `f_theta(S, Delta_t)` on exact WAM trajectories in JAX (`jax.vmap`), comparing wall-clock speed and chunk-boundary accuracy against single-step looped execution and unmodified-WAM noise baselines (A3/A11).

---

## Open Questions

- **Hazard granularity for `get_constant` / `unify_constant`:** Two `get_constant` instructions on `A1` and `A2` commute if `A1` and `A2` do not alias at runtime (`pair(X, Y)`), but conflict on `pair(X, X)`. Should VLIW check `D1 != D2` dynamically (one `neq` gate) to allow bundling, or conservatively stop the bundle?
- **First-failing-slot semantics:** If slot 0 succeeds and slot 1 fails, slot 0's bindings must match single-step execution (or rollback once M2d adds a trail). Exact prefix masking (`WriteEnable_j = Active_j and not(Fail_before_j) and not(Inc_before_j)`) keeps parity exact without needing a trail.
- **Interaction with Phase Numbers (A14):** Affine composition of `k` increments on a phase counter simply rotates by `k * omega`, which is still a single `affine` op and reduces quantization drift by `k`x compared to `k` separate quantized rotations.

---

## References

- R. Hinze, "An Algebra of Scans", *Mathematics of Program Construction (MPC 2004)*, LNCS 3125 ([Oxford](https://www.cs.ox.ac.uk/people/ralf.hinze/publications/MPC04.pdf)).
- J. Jia-Bin Huang, A. Edelman, "Parallel Prefix Polymorphism Permits Parallelization, Presentation & Proof", arXiv:1410.6449 ([arXiv](https://arxiv.org/html/1410.6449v2)).
- chenglou/handwired, [`lab/ui-exploration/notes/outside-techniques.md`](https://github.com/chenglou/handwired/blob/exploration-2026-09/lab/ui-exploration/notes/outside-techniques.md) (Blelloch parallel prefix scan over finite-state-machine transition functions).
- "Length-Independent State Tracking Under a Parallel Scan" (Neural Finite-State Machine), arXiv:2609.32447 ([arXiv](https://arxiv.org/html/2609.32447v1)).
- "ScanWeaver: Compiler-Driven Parallelization of Affine Recurrences via Associative Scan Lowering", arXiv:2606.00601 ([arXiv](https://arxiv.org/html/2606.00601)).
- A. Jeddi, M. Ciccone, B. Taati, "LoopFormer: Elastic-Depth Looped Transformers for Latent Reasoning via Shortcut Modulation", arXiv:2602.11451 ([arXiv](https://arxiv.org/html/2602.11451)).
- "Unifying Optimization and Dynamics to Parallelize Sequential Computation: A Guide to Parallel Newton Methods for Breaking Sequential Bottlenecks" (DEER), arXiv:2603.16850 ([arXiv](https://arxiv.org/pdf/2603.16850v1)).
- "SNLP: Layer-Parallel Inference via Structured Newton", arXiv:2605.17842 ([Hugging Face Papers](https://huggingface.co/papers/2605.17842)).
- Y. Futamura, "Partial Evaluation of Computation Process—An Approach to a Compiler-Compiler", *Systems, Computers, Controls* 2(5):45–50, 1971.
