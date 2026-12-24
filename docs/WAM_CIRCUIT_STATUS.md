# WAM Circuit IR Implementation Status & Checklist

Status baseline: `main` at [`3de6e70`](https://github.com/s243a/UnifyWeaver/commit/3de6e70) (checked 2026-12-19). Since the 2026-12-14 refresh (#4490), `main` gained two backends (PyTorch #4491, opt-in PTX #4493), the PTX predicates track (#4495, #4498, #4499, #4503, #4504, #4505, #4512, #4515), three-valued quantifiers (#4516, #4519) with two A7 design notes (#4520, #4521), the soft-ancestry benchmark (#4458) and the tree-distance potential prototypes (#4471, with #4472 and #4473 landed through #4496). No PR since #4462 changed the WAM instruction set that the step circuits lower.

This document is the single source of truth for what has been implemented, tested, and verified for the `wam_circuit` target and its companion research tracks. Update the checkboxes and matrices here in any PR that changes Circuit IR capabilities.

For the Prolog model specification, generated training demos, and how they connect to these kernels, see [Declarative Model Status](DECLARATIVE_MODEL_STATUS.md).

Design and theory live in these proposal documents:
- Core IR, WAM lowering, chunking, backends, and three-valued logic (A7): [docs/proposals/WAM_CIRCUIT_IR_PROPOSAL.md](proposals/WAM_CIRCUIT_IR_PROPOSAL.md)
- Quantization-resistant phase number layouts: [docs/proposals/WAM_CIRCUIT_NUMBERS_PROPOSAL.md](proposals/WAM_CIRCUIT_NUMBERS_PROPOSAL.md)
- Hybrid text/JSON encoder (ModernBERT / Qwen): [docs/proposals/WAM_CIRCUIT_ENCODER_PROPOSAL.md](proposals/WAM_CIRCUIT_ENCODER_PROPOSAL.md)
- Composable multi-step execution (fusion, superscalar, shortcuts): [docs/proposals/WAM_CIRCUIT_COMPOSITION_PROPOSAL.md](proposals/WAM_CIRCUIT_COMPOSITION_PROPOSAL.md)
- Prolog predicates as GPU ops: [docs/proposals/PTX_PREDICATES_PROPOSAL.md](proposals/PTX_PREDICATES_PROPOSAL.md), its [methods addendum](proposals/PTX_PREDICATES_METHODS_ADDENDUM.md), [general predicate bodies](proposals/PTX_PREDICATE_BODIES.md), and the [graph distance predicates catalogue](proposals/GRAPH_DISTANCE_PREDICATES.md)

The Rattle target, whose generated code is checked with maraca-pl, a contract counter-example search and a lint, is a separate target with its own page: [docs/RATTLE_TARGET.md](RATTLE_TARGET.md).

---

## Progress Flow Diagram

This chart groups milestones and follow-up work. See [Execution dependencies](#execution-dependencies) for what each evaluator consumes.

**Already on `main`:** the Prolog reference evaluator plus NumPy, Handwired JS, and JAX backends. NumPy, Handwired JS, and JAX have exact parity on the tested fixtures through M2b/M2c (#4439). The whole-circuit CPU JAX benchmark is also complete (#4443); parallel JAX scheduling and GPU measurements of the Circuit IR are separate work.

**New since the last refresh (#4490):**
- **Backends:** PyTorch (#4491) and an opt-in PTX backend (#4493), both checked for exact parity against the Prolog reference and NumPy.
- **PTX predicates:** `tree_distance/3` is declared in Prolog and has specialized PTX lowerings, each one row kernel, called from PyTorch (#4498) and from JAX inside `jax.jit` (#4503). A hand-written `bsearch` lowering (#4504) is the fastest version measured. A classifier (#4515) labels which clause bodies could become row ops, and slice 2 (#4528) compiles fact lookups, integer arithmetic and guards to a row kernel, after running the classifier's load checks on the loaded facts; `near/4` is the first such predicate. All of this uses synthetic trees.
- **Three-valued logic (A7):** ∀ and ∃ over a bounded table lower to min/max trees in K3 and the two-channel encoding (#4516, #4519), with exact parity on NumPy and JAX (CPU). Defaults (#4520) and context gating (#4521) started as design notes; context gating is now lowered too (per-context report, route by context id, margin pick), with exact NumPy and JAX parity (CPU).

The resident tree-distance example and the potential prototypes are **example and benchmark code** under `examples/`, `benchmarks/` and `prototypes/`. They do not run the lowered step circuits, and they do not complete the parallel Circuit IR schedule below.

```mermaid
flowchart TB
    classDef done fill:#d1fae5,stroke:#059669,color:#064e3b
    classDef wip fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef next fill:#e0e7ff,stroke:#4f46e5,color:#1e1b4b
    classDef research fill:#f3f4f6,stroke:#6b7280,color:#1f2937

    subgraph Core["Core WAM Circuit"]
        M1["M1: IR + Exact Eval (#4411,#4416)"]:::done
        REG["Target Reg (#4412,#4417)"]:::done
        M2A["M2a: Step Circuit (#4415)"]:::done
        M2B["M2b: Control + Env/Y (#4420,#4423)"]:::done
        M2C["M2c: Compounds + PDL (#4424)"]:::done
        FIX["set_value + Fuzz (#4425,#4426)"]:::done
        CI["Parallel CI Jobs (#4441,#4444)"]:::done
        M2D["M2d: Trail + Choice Points"]:::next
        M2E["M2e: Conformance Harness"]:::next

        M1 --> REG --> M2A --> M2B --> M2C
        M2C --> FIX
        M2C --> CI
        M2C --> M2D --> M2E
    end

    subgraph Numeric["Implemented Backends (A13)"]
        NP["NumPy Backend (#4414,#4416,#4419,#4421)"]:::done
        HW["Handwired JS Backend: Emitter + Exact Evaluator (#4430)"]:::done
        JAX["JAX Backend: Eager + Primitive JIT (#4431)"]:::done
        PARITY["NumPy / Handwired JS / JAX: Exact M2b/M2c Parity (#4439)"]:::done
        JAX2["JAX Multi-Step Sweep (#4438)"]:::done
        TORCH["PyTorch Backend: Eager + Whole-Circuit Device Pass, CPU/CUDA (#4491)"]:::done
        PTX["PTX Backend (opt-in): One Kernel per Step, sm_75 (#4493)"]:::done

        NP --> PARITY
        HW --> PARITY
        JAX --> PARITY
        JAX --> JAX2
        TORCH --> PARITY
        PTX --> PARITY
    end

    subgraph Numbers["Phase Numbers (A14)"]
        NUM0["Numbers Proposal (#4417,#4418)"]:::done
        NUM1["Rotating Counter (#4422)"]:::done
        NUM2["1-Layer MLP Cleanup (#4429)"]:::done
        NUM3["Phase Mode + Noise Sweep"]:::research
        NUMC["Declared Residue Codec, Checked vs SWI (#4457)"]:::done

        NUM0 --> NUM1 --> NUM2 --> NUM3
        NUM0 --> NUMC
    end

    subgraph Comp["Multi-Step Composition (A15)"]
        CMP0["Composition Proposal (#4432)"]:::done
        CMP1["Guarded k=2 Bundle (#4434)"]:::done
        CMP2["1/2/4/8-Tick Capacity + Serial Whole-Circuit JAX on CPU (#4443)"]:::done
        CMP2B["Parallel JAX Schedule + GPU Benchmark"]:::next
        CMP3["Filing-Graph 24-Stage Benchmark"]:::research
        CMP4["Learned Scheduling + Shortcuts"]:::research

        CMP0 --> CMP1 --> CMP2 --> CMP2B --> CMP3 --> CMP4
    end

    subgraph Ancestry["Ancestry Kernels (A15)"]
        ANC0["Exact Ancestry: Known IDs, Synthetic Forests (#4445,#4446)"]:::done
        ANC1["Exact Count-to-Dot + Tree Distance (#4449)"]:::done
        ANC2["Pinned Real Snapshot + Any-Parent Reachability"]:::next
        ANCS["Soft Ancestry Resolver: Synthetic Benchmark (#4458)"]:::done
        ANC3["Learned Key Resolution: Integrated, Separate Evaluation"]:::research

        ANC0 --> ANC1
        ANC0 --> ANC2
        ANC0 --> ANCS --> ANC3
    end
    CMP0 --> ANC0

    subgraph Resident["Resident Tree Distance: Synthetic Examples"]
        RTD0["CPU Residue-Phase Distance + Batched Comparison (#4466,#4468)"]:::done
        RTD1["Resident JAX Tables + Checked Host Readout (#4469)"]:::done
        RTD2["NumPy Host Boundary: Vectorized Decode (#4470)"]:::done
        RTD3["GPU vs CPU vs SWI Crossover + In-Sample Cost Model (#4475)"]:::done
        RTD4["Potentials + Laplacian Solves: Prototypes (#4471, #4472/#4473 via #4496)"]:::done

        RTD0 --> RTD1 --> RTD2
        RTD1 --> RTD3
        RTD1 --> RTD4
    end
    ANC1 --> RTD0
    NUMC --> RTD0

    subgraph PTXP["PTX Predicates: Prolog Predicates as GPU Ops"]
        PP0["Proposal (#4495)"]:::done
        PP1["tree_distance/3: Row Kernel + PyTorch Op (#4498)"]:::done
        PP2["Methods Addendum: Definitions, IDs, Policies (#4499)"]:::done
        PP3["Same Kernel as a JAX Op: XLA FFI (#4503)"]:::done
        PP4["bsearch Lowering, Opt-in (#4504)"]:::done
        PP5["Graph Distance Predicates Catalogue (#4505)"]:::done
        PP6["General Predicate Bodies: Design Note (#4512)"]:::done
        PP7["Slice 1: Body-Shape Classifier (#4515)"]:::done
        PP8["Slice 2: Fact, Arithmetic + Guard Rows (near/4) + Load-Time Table Checks (#4528)"]:::done
        PP9["Resistance + Leaky Potential Predicates"]:::research

        PP0 --> PP1 --> PP3 --> PP4
        PP1 --> PP2 --> PP6 --> PP7 --> PP8
        PP2 --> PP5 --> PP9
    end
    PTX --> PP1
    ANC1 --> PP1
    RTD4 -.-> PP9

    subgraph Logic3["Three-Valued Logic (A7)"]
        TV0["Implemented: Quantifiers as Min/Max Trees, K3 + Two-Channel (#4516, #4519)"]:::done
        TV1["Merged Design: Defaults as Soft Implications (#4520)"]:::done
        TV2["Merged Design: Contexts Gate Hard Rules (#4521)"]:::done
        TVC["Implemented: Counting Quantifiers, At Least / At Most / Exactly / Most (#4530)"]:::done
        TVR["Implemented: Relaxed Training Mode in JAX, Soft Quantifiers + Gate"]:::done
        TVG["Table Gate: Exact Count Thresholds for Soft Verdicts (exp/log plan, step 1, #4594)"]:::done
        TVE["Real Circuits: exp, log, sigmoid, logsumexp on NumPy + JAX (exp/log plan, step 2, #4599)"]:::done
        TVM["Relaxed Training Rules as Real Circuits, Opt-In (exp/log plan, step 4, #4601)"]:::done
        TVP["Real Circuits as PTX Kernels, Full + Fast Accuracy (exp/log plan, step 3, #4603)"]:::done
        TV3["Lower Defaults + Context Gating to Circuits"]:::research

        TV0 --> TVC
        TVC --> TVR
        TV0 --> TV1 --> TV2 --> TV3
        TV1 --> TVG
        TVR --> TVE --> TVM
        TVE --> TVP
    end

    subgraph Encoder["Hybrid Encoder"]
        ENC0["Encoder Proposal (#4412)"]:::done
        ENC1["Phase 0: Qwen vs ModernBERT"]:::research
        ENC2["Phase 1: Span Distillation"]:::research
        ENC3["Phase 2-3: Anchored Loop"]:::research
        ENCS["Filing-Student Qwen Encoder: Proposal (#4485) + Memory Notes (#4489) Merged, Harness Draft (#4486)"]:::wip

        ENC0 --> ENC1 --> ENC2 --> ENC3
        ENC0 -.-> ENCS
    end
```

Legend: green = merged on `main` (a box labelled "Merged Design" or "Design Note" is a merged document, not code), amber = open PR (draft or under review), indigo = next up, gray = planned research track. Dotted arrows mark related work rather than a dependency: the filing-student encoder is tracked in [Declarative Model Status](DECLARATIVE_MODEL_STATUS.md), not as phases of this encoder proposal, and the potential prototypes inform the proposed resistance predicates without being their implementation.

## Execution dependencies

Arrows show data flow, not implementation order. The Prolog evaluator reads Circuit IR directly. The other backends consume the shared JSON export independently; JAX does not need a NumPy run, and the Handwired JS emitter does not feed JAX.

```mermaid
flowchart LR
    SOURCE["Prolog predicate"] --> LOWER["WAM-to-Circuit lowering"]
    LOWER --> IR["Circuit IR"]
    IR --> SWI["Prolog Circuit IR evaluator"]
    IR --> JSON["Circuit IR JSON export"]
    JSON --> NP["NumPy evaluator"]
    JSON --> JS["Handwired JS emitter + evaluator"]
    JSON --> JAX["JAX evaluator"]
    JSON --> TORCH["PyTorch evaluator (CPU / CUDA)"]
    JSON --> PTX["PTX kernel (opt-in, CUDA)"]
```

Backend parity tests compare results across these paths. They are checks, not stages of execution.

PTX predicates take a different route. So far only `tree_distance/3`, declared with `ptx_predicate/2`, has a PTX lowering, and its lowerings are specialized to it, not generated from its clauses. Each is one **row kernel** (`emit_row_ptx`, one GPU thread per input row), built from the same Circuit IR primitives in Python (the builder and ancestry lowerings) or written directly in PTX (`bsearch`). The PyTorch op and the JAX FFI op launch that kernel on the framework's own memory and stream. The SWI definition is the reference for every lowering.

---

## Milestone Checklist

### Core WAM Circuit (`wam_circuit`, registry family `circuit`)
- [x] **M1 — IR primitives, macros, exact evaluator, and reference WAM** (`#4411`, `#4413`, `#4416`)
- [x] **Target registration & real compiler handoff** (`#4412`, `#4417`): `compile_to_target(wam_circuit, ...)`, lazy `use_module(Base, [])` registry loading, round-trip constant quoting/decoding, repeated query variables
- [x] **M2a — Step circuit** (`#4415`): code tables (`code_op`/`code_a1`/`code_a2`), `P` and `done` wires, masked inactive-branch reads, alias-preserving read-back
- [x] **M2b — Deterministic control flow** (`#4420`, `#4423`): transitive callee linking, `cp`, `E`/`CE` environment stack, operand-encoded `Y` registers, nested non-tail calls
- [x] **M2c — Compound terms & general unification** (`#4424`): `FUN` tag + `functor_arity` table, fixed-depth PDL unification, compile-time nested-structure flattening with lifetime-safe X renaming, `'.'/2` kept distinct from `'[|]'/2`
- [x] **Follow-ups** (`#4425` upstream WAM `set_value` before `set_variable` fix; `#4426` `call`/`execute` argument-conflict fuzz shapes)
- [x] **CI split & runner hardening** (`#4441`, `#4444`) — moved WAM Circuit IR suites into dedicated `WAM Circuit native SWI` and `WAM Circuit backend parity` jobs in `.github/workflows/test.yml` and hardened SWI-Prolog / JAX pip installs (branch protection / required-check configuration tracked separately)
- [ ] **M2d — Trail, choice points, and indexing** (`try_me_else`, `retry_me_else`, `trust_me`, `switch_on_*`, multi-clause predicates)
- [ ] **M2e — Cross-target conformance harness** (`tests/test_wam_cross_target_conformance.pl`)
- [ ] **M3+ — Cut, built-ins, and Prolog arithmetic (`is/2`)**

### Numeric & JS Backends (A13)
- [x] **JSON IR exporter** (`src/unifyweaver/targets/wam_circuit_json.pl`) for M1, M2a, M2b, and M2c circuits
- [x] **NumPy backend — M1 exact parity** (`#4414`, `#4416`, `#4417`): float32 evaluator behind shared backend interface, pre-cast exact-integer validation
- [x] **NumPy backend — M2a per-step parity** (`#4419`, `#4421`): per-step state/trace comparison, `MaxSteps` exhaustion fix
- [x] **Handwired-compatible JS backend** (`#4430`, `src/unifyweaver/targets/wam_circuit_handwired/`): zero-dep ESM emitter and exact evaluator with strict integer and bounds validation
- [x] **JAX backend — exact parity & temperature sweep** (`#4431`): eager + primitive-JIT parity, paired vs. separate lookup sweep against analytic Gaussian gate baseline and noisy-hard chunk baseline
- [x] **M2b + M2c parity across NumPy, Handwired JS, and JAX + shared CI fixture cache** (`#4439`): 333 M1 + 183 M2a + 63 M2b/M2c fixtures (including 12 `pdl_top > 0` cases) and `unittest discover` for JAX suites
- [x] **JAX multi-step smoothed sweep** (`#4438`): fixed-trace independent-noise calibration for `color`/`pair`, paired vs. separate Brier/L1 and grid-mean gradients; runs in hosted CI via `unittest discover`
- [x] **PyTorch backend** (#4491, `torch_backend.py`, `torch_circuit.py`): `TorchBackend(device=...)` runs the shared evaluator on PyTorch float32 tensors, and `torch_circuit` plans a circuit once and runs a whole evaluation on the device with no host read until the end (int64 affine/ReGLU arithmetic, every exact-mode and grid check kept as an ordered device flag, `and`/`or` short circuit honoured, the reference's first error and message). CPU by default, `device="cuda"` for a GPU. `tests/test_wam_circuit_torch_parity.py` requires both paths to equal the Prolog `expected` data and NumPy on every M1 final state and every M2a and M2b/M2c step, plus the exact-mode regressions. CUDA is untested in CI; see the commands below.
- [x] **PTX backend, opt-in** (#4493, `ptx_codegen.py`, `ptx_backend.py`, [`benchmarks/wam_circuit_ptx/`](../benchmarks/wam_circuit_ptx/README.md)): JAX stays the default. Each circuit step becomes one PTX kernel, and each GPU thread runs the whole step for one state of a batch. The kernel uses virtual registers (`ptxas` allocates the real ones) and targets `sm_75` by default (GTX 1660 SUPER); the target is a parameter. Exact mode follows the reference evaluator: `s64` arithmetic where needed, the first failing check and its value per thread, and the reference's message on the host. Range analysis leaves out checks that provably pass, and runs an affine or ReGLU in plain `f32` when every intermediate provably stays within ±2^24. It assumes the declared grids only when `state0` keeps to them. The same instruction list also runs on a CPU interpreter with PTX semantics, so the lowering is checked against NumPy and Prolog without a GPU. The loader uses the CUDA driver API (`cuda-python`); its CUDA smoke test (`benchmarks/wam_circuit_ptx/cuda_smoke.py`: nine small circuits, every op kind, a 513-thread batch of different states, a 3-step loop) passed 31/31 on a GTX 1660 SUPER (sm_75) against the simulator and NumPy. Full machine steps have not been run or timed on a GPU yet.
- [ ] **ONNX backend** — paused until core WAM and forward-pass capacity benchmarks mature
- [ ] **PyTorch follow-ups**: the JAX temperature / multi-step smoothed sweeps (`smoothed.py`, `smoothed_multistep.py`) have no PyTorch version; no `torch.compile` or CUDA-graph capture of the whole-circuit pass yet (it is a per-op kernel sequence); no batched (vmapped) evaluation
- [ ] **PTX follow-ups**: run the GPU parity suite and the per-step JAX timing on a CUDA machine; tile or skip zeros in dense affines if large layers appear; batch the step loop on the device (today the host reads the status back after each step)

**PyTorch on a CUDA machine** (not possible from a cloud session; run from the repo root):

```bash
pip install torch numpy "jax[cpu]"
export WAM_CIRCUIT_FIXTURE_CACHE_DIR=$(mktemp -d)
swipl -q -g main -t halt tests/wam_circuit_numpy_parity_dump.pl > "$WAM_CIRCUIT_FIXTURE_CACHE_DIR/m1.jsonl"
swipl -q -g main -t halt tests/wam_circuit_numpy_step_parity_dump.pl > "$WAM_CIRCUIT_FIXTURE_CACHE_DIR/m2a.jsonl"
swipl -q -g main -t halt tests/wam_circuit_m2bc_parity_dump.pl > "$WAM_CIRCUIT_FIXTURE_CACHE_DIR/m2bc.jsonl"
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
WAM_CIRCUIT_TORCH_DEVICE=cuda python3 tests/test_wam_circuit_torch_parity.py
WAM_CIRCUIT_TORCH_DEVICE=cuda python3 -m unittest tests.test_wam_circuit_capacity_backends -v
```

The parity script prints `TORCH_PARITY_COUNTS device=cuda ...` on success; the capacity suite also needs `swipl` and runs the 1/2/4/8-tick cases on both PyTorch paths. Exact parity is expected on CUDA too: values are integers within ±2^24 in float32, and affine/ReGLU arithmetic is int64.

### Phase Number Representation (A14)
- [x] **Design & sizing rules** (`#4417`, `#4418`): half-turn order hint, wrap vs. trap per value class, coprime residues vs. conditioned digit phases, check-modulus guarantee (`7, 11, 13 + 17`), `L`-driven sizing
- [x] **First slice — standalone rotating-counter benchmark** (`#4422`, `prototypes/wam_circuit_numbers/`, `tests/test_wam_circuit_numbers_rotating_counter.py`)
- [x] **Second slice — 1-layer ReLU MLP soft cleanup** (`#4429`): matches hard-snap baseline across fp16/bf16/int8 (does not improve on it); checked residues `7, 11, 13 + 17` stay clean without cleanup; exact host check remains mandatory for bound crossings
- [x] **Declared residue codec** (#4457, `src/unifyweaver/targets/declarative_number_codec.pl`): residues `7, 11, 13` with check modulus `17`, generated Python decoder checked against SWI-Prolog; it refuses invalid codes rather than repairing them. This is a model-side declaration; see [Declarative Model Status](DECLARATIVE_MODEL_STATUS.md).
- [ ] **Phase mode in Prolog & NumPy evaluators** + noise/quantization sweep on step circuits

### Multi-Step Composition (A15)
- [x] **Composition proposal** (`docs/proposals/WAM_CIRCUIT_COMPOSITION_PROPOSAL.md`, `#4432`): exact reference-tick execution contract, unified guarded `k`-slot window, "What fits in one forward pass?" capacity plan, filing-graph / rotation-geometry 24-stage benchmark, and Stage 2 learned scheduling / shortcuts / DEER
- [x] **Slice 1 — Guarded `k = 2` `put_constant` bundle** (`#4434`, `src/unifyweaver/targets/wam_circuit_bundle.pl`): 18/18 parity tests including PDL-layout cache key; cuts lowered wire depth per tick in half (9 for 2 ticks vs. ~18 serial) while showing specialization drives the ~12x sequential Prolog CPU speedup
- [x] **Slice 1b (capacity half) — 1/2/4/8-tick capacity benchmark on existing backends** (`#4443`, `benchmarks/wam_circuit_capacity_1_2_4_8.md`): nested-call oracle PC trace, per-invocation vs. total compiled tick columns, and whole-circuit `jax_jit` (`lax.scan` with exact ±2^24 encode + int64 in-scan checks, CPU device logged) vs. `jax_jit_primitives` / `jax_eager`
- [ ] **Slice 1b (parallel / GPU half) — Dependency-layered JAX schedule & GPU batched benchmark** (compare levelized JAX on `#4434`'s guarded `k = 2` pair against `lax.scan`, plus GPU single-query vs. batched)
- [ ] **Slice 2 — Exact prefix commit & wider windows (`k = 4`)** (gated on JAX CPU/GPU benchmarks)
- [x] **Exact ancestry kernels on synthetic forests** (#4445, #4446): known node IDs, parent walk, chain table, binary lifting, and interval labels, checked against a Prolog oracle. See [`wam_circuit_ancestry.pl`](../src/unifyweaver/targets/wam_circuit_ancestry.pl), [`test_wam_circuit_ancestry.pl`](../tests/test_wam_circuit_ancestry.pl), and the [benchmark](../benchmarks/wam_circuit_ancestry_kernel.md).
- [x] **Count-to-dot** (#4449): shared ancestors and tree distance lowered from the declarative counting spec to depth-aligned chain reads (`count_dot`, `tree_dist`). Exact against the spec on every test pair, with 2 dependent read stages and constant SSA depth.
- [ ] **Ancestry validation on a pinned real snapshot** with a stored hash; any-parent reachability (`in_any_branch`).
- [x] **Soft-ancestry resolver, synthetic benchmark** (#4458, [`benchmarks/soft_ancestry_resolver.md`](../benchmarks/soft_ancestry_resolver.md)): Procrustes and dot products score the keys while ancestor rows stay exact; checked against the exact kernel on the expected-hop identity and the forced one-hot case. Sizing and reduced-basis notes are in #4459.
- [ ] **Learned key resolution integrated with the ancestry kernel**, evaluated separately from known-ID lookup.
- [ ] **Slice 3 — Filing-graph 24-stage routing benchmark** (S1 alone vs. hierarchy-only vs. hierarchy + learned geometric edges)
- [ ] **Slice 4 — Exact-guarded learned scheduling (2.2a), full-state shortcuts (2.2b), and DEER (2.3)**

### Resident Tree Distance (synthetic examples, not Circuit IR)
These use the known-ID ancestry tables and the declared residue codec, but run as hand-written JAX and NumPy in [`examples/declarative_phase_distance_demo/`](../examples/declarative_phase_distance_demo/README.md), not through the lowered `tree_dist` circuit.
- [x] **CPU residue-phase distance** (#4466): depth codes prepared once, distance from multiplied phase components, decoded once; 5,039 ordered pairs on 154 small trees match the counting spec in SWI.
- [x] **Batched CPU comparison** (#4468): integer, single-period and checked residue (`7/11/13 + 17`) paths on the same pairs, all matched against independent SWI counts; the sequential Prolog integer path was fastest on this CPU fixture.
- [x] **Resident JAX tables with checked host readout** (#4469): tables placed once on the chosen device, ID checks and LCA gather on device, host decode with the generated #4457 codec. Tests compare raw phase outputs with SWI's encoding before decoding, with a scale-down mutation that the raw check must catch, and keep empty batches on an explicitly selected device. The PR records a GTX 1660 SUPER run of the JAX suite (10/10) at a pre-merge head; the CPU test mode is the verified path in the example README.
- [x] **Vectorized NumPy host boundary** (#4470): `decode_codes` matches the generated scalar decoder row by row, including every refusal reason, and sends rows within a guard band of a threshold to the scalar decoder; wrong-shape empty ID arrays are rejected. Checked on CPU.
- [x] **GPU vs CPU vs SWI crossover** (#4475, [`benchmarks/jax_gpu_crossover/`](../benchmarks/jax_gpu_crossover/README.md), [cost model](proposals/GPU_TREE_DISTANCE_COST_MODEL.md)): 0 mismatches in 652,084 comparisons against SWI. On one machine, JAX beats SWI from a few hundred pairs; the GPU beats JAX on the CPU only on large trees at roughly 65k–262k pairs or more, or on a deep broom tree. The cost model is an in-sample fit for that machine, not a placement rule.
- [x] **Tree-distance potentials and Laplacian solves** (theory #4471 in [`TREE_DISTANCE_POTENTIALS.md`](proposals/TREE_DISTANCE_POTENTIALS.md); JAX solves #4472 and lookup timing #4473, which reached `main` through #4496; [`prototypes/tree_distance_potentials/`](../prototypes/tree_distance_potentials/README.md)): grounded and leaky solves, random-projection potentials and lookup timing. On DAGs, effective resistance is a different distance from the common-ancestor distance, not an approximation of it.

### PTX Predicates (Prolog predicates as GPU ops)
The goal is to declare a predicate in Prolog, compile it to one PTX row kernel, and call it as an op on device tensors. So far only `tree_distance/3` has a PTX lowering, and its lowerings are specialized to it rather than generated from its clauses. It works on known node IDs in one rooted tree, with `params(frozen)` and `gradient(stop)`. Data is synthetic. Plain jitted JAX stays the default for JAX jobs; the PTX ops are opt-in.
- [x] **Proposal** (#4495, [`PTX_PREDICATES_PROPOSAL.md`](proposals/PTX_PREDICATES_PROPOSAL.md)): separate `params(...)` and `gradient(...)` settings, exact vs surrogate backward rules, PyTorch first and JAX after.
- [x] **`tree_distance/3` as a PyTorch op** (#4498, [`examples/ptx_tree_distance/`](../examples/ptx_tree_distance/README.md)): `ptx_predicate/2` declaration, row kernel with a CPU simulator twin, IDs checked before any table read, per-row `status`/`bad` on the device, size refused before launch past the float32-exact range (258,111 nodes at `max_depth` 64), and a gradient stop. Matches SWI on every ordered pair of four test trees. On a GTX 1660 SUPER the GPU wins from about 16,384 pairs per call (65,536 on the smallest tree) and is 2.6–7.6× faster than the best CPU version end to end at 1,048,576 pairs ([CPU vs GPU](../examples/ptx_tree_distance/CPU_VS_GPU.md)).
- [x] **Methods addendum** (#4499, [`PTX_PREDICATES_METHODS_ADDENDUM.md`](proposals/PTX_PREDICATES_METHODS_ADDENDUM.md)): the SWI definition (`tree_distance_definition.pl`, tested by `test_ptx_tree_definition.pl`) kept apart from argument declarations and method policy; node-ID ranges and interning at the GPU boundary.
- [x] **The same kernel as a JAX op** (#4503, `ptx_tree_distance_jax.py`, `ptx_ffi/`): an XLA FFI custom call inside `jax.jit`, no host round trip; host IDs checked for int32 fit and an optional declared range. CUDA only.
- [x] **`bsearch` lowering, opt-in** (#4504, `ptx_tree_distance_bsearch.py`): a binary search for the LCA depth, written directly in PTX. Device time at 1,048,576 pairs was 3.5–4.4× faster than the JAX integer path on three test trees and tied on the deep 16,383-node random tree; one machine, one run. It explains why the per-thread circuit kernels lost to JAX: uncoalesced scalar loads, not divergence.
- [x] **Graph distance predicates catalogue** (#4505, [`GRAPH_DISTANCE_PREDICATES.md`](proposals/GRAPH_DISTANCE_PREDICATES.md)): which graph and distance predicates exist and which are proposed (`resistance_distance/3`, `leaky_potential/3`, `absorption_probability/3`), with a `disconnected` result for separate components.
- [x] **General predicate bodies note** (#4512, [`PTX_PREDICATE_BODIES.md`](proposals/PTX_PREDICATE_BODIES.md)): six body shapes (fact lookups, arithmetic, guards, bounded recursion, aggregates, calls), how each maps to a row op, and the fallback tiers.
- [x] **Slice 1: body-shape classifier** (#4515, `ptx_body_shape.pl`, `test_ptx_body_shape.pl` in CI): labels each clause with its shapes, or names the first goal that has none and the tier it would fall back to. Determinism is inferred for the declared mode. It generates no code.
- [x] **Slice 2: fact lookups, integer arithmetic and exclusive guards as a row** (#4528, `ptx_fact_load.pl`, `ptx_row_lower.pl`, `ptx_row_oracle.pl`, `wam_circuit_py/ptx_rows.py`; parity with SWI on the PTX simulator; GPU check in `examples/ptx_rows/gpu_check.py`). First predicate `near/4`, reusing `tree_distance/3` with an integer comparison and a guard; a check that `bad` propagates instead of becoming a valid `T = 0`; and a small keyed-table fixture, so the slice tests generic fact lookup and not only a call to an existing kernel. Parity cases as dot named them in the note's section 6. Acceptance criterion: before launching a kernel that relies on declared keys, `max_answers` or disjointness, validate those obligations against the exact loaded tables, reject violations, and revalidate when the tables change (only for obligations that kernel uses). Then S4 unrolling and S5 per-row aggregates.
- [ ] **Learnable parameters and backward rules** (`params(learnable)`, `gradient(by(...))`): refused by name today.

### Three-Valued Logic (A7)
- [x] **Quantifiers as min/max trees** (#4516, #4519): ∀/∃ over a bounded table as balanced min/max trees, in K3 (scaled 0/1/2) and the two-channel encoding, checked against reference folds and against PyroLogi on small domains. #4519 rejects one wire for both Belnap outputs and checks the body before the member loop. See [`wam_circuit_quantifiers.pl`](../src/unifyweaver/targets/wam_circuit_quantifiers.pl), [`test_wam_circuit_quantifiers.pl`](../tests/test_wam_circuit_quantifiers.pl), and the proposal's [parity section](proposals/WAM_CIRCUIT_IR_PROPOSAL.md#quantifier-parity-with-pyrologi).
- [x] **Quantifier trees on NumPy and JAX** (#4529): the same circuits run on CPU with exact full-state parity against the Prolog evaluator and the reference folds. NumPy and whole-circuit `jax.jit` ran all 22,954 inputs of 214 circuits; JAX eager ran every input on domains of up to 2 members and the fixtures, and two inputs of every other circuit. The inputs are every K3 input on domains of 0 to 3 members in both encodings, every Belnap input (conflicts included) on 0 to 2, the stated-answer fixtures, and seeded random inputs on domains of up to 128 members (7 layers). Whole-circuit JIT compiles each circuit once and runs every input through `WholeCircuitJit.run_state0`. It now also accepts circuits whose tables are all empty (an empty domain). See [`test_wam_circuit_quantifier_parity.py`](../tests/test_wam_circuit_quantifier_parity.py) and [`wam_circuit_quantifier_parity_dump.pl`](../tests/wam_circuit_quantifier_parity_dump.pl).
- [x] **Counting quantifiers** (#4530): `at_least(K)`, `at_most(K)`, `exactly(K)` and `most` (more than half the domain, false on an empty one) in both encodings, on the same per-member body wires. Balanced add trees sum two counts, L (members told true) and U (members not told false), and two boolean comparisons give the answer. In K3, [L, U] is the completion interval; in the two-channel encoding L and U are independent evidence bounds, and a conflict can make L exceed U. A K beyond the domain is decided at compile time, and domains whose sums would leave the exact FP32 grid are rejected. Checked in Prolog against a count fold, against `forall`/`exists` (`at_least(D)` and `at_least(1)`) and, for K3, against a supervaluation over the open members. On the backends: 12,281 inputs of 375 circuits, including inputs on 8 to 128 members built on each side of the threshold. NumPy and whole-circuit `jax.jit` ran every input; JAX eager ran every input on domains of up to 2 members and the fixtures, and two inputs of every other circuit. See [`test_wam_circuit_counting_parity.py`](../tests/test_wam_circuit_counting_parity.py) and `main_counting` in the dump script.
- [x] **Relaxed training mode** ([`relaxed_logic.py`](../src/unifyweaver/targets/wam_circuit_py/relaxed_logic.py)): ∀/∃ as log-mean-exp and its dual at temperature τ (bounded and monotone), the counting quantifiers with exact counts and sigmoid thresholds, and the staged gate with a Boolean presence bit (passed in from the hard path when hard scores are relaxed), learnable default weights and an optional sigmoid veto, all in JAX. On CPU, every input of the quantifier, counting and gate parity dumps decodes to the reference answer at τ = 10⁻², 10⁻³ and 10⁻⁴ wherever the error bound leaves the decision unambiguous, and stays within that bound of the exact circuits' outputs. See [`test_wam_circuit_relaxed_logic.py`](../tests/test_wam_circuit_relaxed_logic.py).
- [x] **Defaults as soft implications under hard ones** (#4520): design only. Hard evidence decides first; a weighted default applies only where no hard evidence bears on the conclusion, on separate wires that meet at the readout.
- [x] **Contexts gate which hard rules apply** (#4521): design only. A context classifier suggests which rule tables apply; each context keeps its own two channels, and inference picks a context or reports per context. A12's microtheory question points here.
- [ ] **Lower the defaults rule and context gating to circuits**, with tests against a Prolog reference.
- [x] **Table gate on hit counts** (#4594, step 1 of the [exp/log proposal](proposals/WAM_CIRCUIT_EXP_LOG_PROPOSAL.md)): the soft verdict on `hits(K, N)` as two integer thresholds per N. A Prolog generator builds them by exact integer arithmetic for a canonical rational policy (thresholds, mass and prior, all in the table's name), up to N = 2,000; the circuit reads both with `index_read` at a guarded index and compares. Malformed counts are `bad`, counts above the cap `incomplete`, and the two bits feed the staged gate's soft inputs, so hard evidence still wins. See [`wam_circuit_count_gate.pl`](../src/unifyweaver/targets/wam_circuit_count_gate.pl), [`test_wam_circuit_count_gate.pl`](../tests/test_wam_circuit_count_gate.pl) and [`test_wam_circuit_count_gate_parity.py`](../tests/test_wam_circuit_count_gate_parity.py).
- [x] **Real circuits: exp, log and functions of them** (#4599, step 2 of the [exp/log proposal](proposals/WAM_CIRCUIT_EXP_LOG_PROPOSAL.md)): a separate circuit term with float32 wires, so exact circuits and their evaluators are unchanged. `exp`, `log`, `exp2`, `log2`, `log1p`, `expm1`, `sigmoid`, `softplus`, `logit`, `logaddexp`, a masked `logsumexp`, basic arithmetic, compares and selects, lowered from ordinary Prolog arithmetic. A domain error, overflow or empty `logsumexp` ends in `eval_error(Op, Cause)`, never a NaN, and only active lanes can raise it. On CPU, NumPy and JAX (eager and `jax.jit`) stay within error limits declared beforehand and match the reference's status, op and cause on every dumped case. See [`wam_circuit_real.pl`](../src/unifyweaver/targets/wam_circuit_real.pl), [`real_circuit.py`](../src/unifyweaver/targets/wam_circuit_py/real_circuit.py), [`test_wam_circuit_real.pl`](../tests/test_wam_circuit_real.pl) and [`test_wam_circuit_real_parity.py`](../tests/test_wam_circuit_real_parity.py).
- [x] **Relaxed training rules as real circuits, opt-in** (#4601, step 4 of the [exp/log proposal](proposals/WAM_CIRCUIT_EXP_LOG_PROPOSAL.md)): the soft connectives, ∀/∃, counting sides, veto, staged gate, keep mask and context mix are written in Prolog, exported as circuits and run by `relaxed_circuits.py` behind the same functions as `relaxed_logic.py`, which stays the default. Adds a masked `sum` and `floor` to the real ops. Values and full Jacobians match `relaxed_logic.py` in float64 within limits declared beforehand, failures are reported per batch element, and a whole quantified formula can be one circuit (`relaxed_quant/4`). CPU only; float32 only; a training step takes about 2.7 times as long. See [`wam_circuit_relaxed.pl`](../src/unifyweaver/targets/wam_circuit_relaxed.pl), [`relaxed_circuits.py`](../src/unifyweaver/targets/wam_circuit_py/relaxed_circuits.py) and [`test_wam_circuit_relaxed_circuits.py`](../tests/test_wam_circuit_relaxed_circuits.py).
- [x] **Real circuits as PTX kernels** (#4603, step 3 of the [exp/log proposal](proposals/WAM_CIRCUIT_EXP_LOG_PROPOSAL.md)): `ptx_real.py` lowers a real circuit to one kernel for a batch, values and status only. At full accuracy the functions are polynomials in correctly rounded instructions, so the CPU simulator gives a GPU's bits; over every float32 operand they are within 2 ulp. `fast(Op)` in the spec lets an op use the hardware's exp2 and log2, within wider limits fixed beforehand. On a GTX 1660 SUPER full accuracy gives the simulator's bits on 1.6 billion operands, and fast saves 4% at most in batches, so full is the default accuracy. One very wide reduction is a single thread and far slower than JAX. JAX stays the default. See [`ptx_real.py`](../src/unifyweaver/targets/wam_circuit_py/ptx_real.py), [`test_wam_circuit_real_ptx.py`](../tests/test_wam_circuit_real_ptx.py) and [`benchmarks/wam_circuit_real_ptx/`](../benchmarks/wam_circuit_real_ptx/README.md).
- [x] **Context mixing demo: word senses** ([`examples/wam_circuit_word_senses`](../examples/wam_circuit_word_senses/README.md)): "normal" in geometry, statistics and everyday use as three contexts. A linear classifier on a frozen hashed encoder is trained only through the softmax readout Σ π_c · (for^c, against^c) (`context_mix` in `relaxed_logic.py`); inference runs the exact margin pick and route. On 40 held-out made-up sentences the top field is right 90% of the time, the hand-set margin picks 24 of 40, and every picked field and claim is right (descriptive, not a calibrated confidence); the exact circuit agrees on all 240 cases. The README compares passing a sense id, a Boolean or an embedding through the gate on today's ops. See [`test_wam_circuit_word_senses.pl`](../tests/test_wam_circuit_word_senses.pl) and [`test_wam_circuit_context_mixing.py`](../tests/test_wam_circuit_context_mixing.py).
- [x] **Grammar as soft context: fill in the blank** ([`examples/wam_circuit_grammar_register`](../examples/wam_circuit_grammar_register/README.md)): the parse state left of the blank picks the rule rows of a toy grammar, `fits(State, Class)` is answered by soft rules (A7's default layer, a learned weight per register and row, `soft_gate`) with a hard false only for truly forbidden words (a Boolean mask), and a register context (formal, and casual inheriting it with four overrides) picks the grammar, from the words of the text (never who wrote it). A frozen hashed word scorer plus this grammar, trained through `context_mix` over registers, and inferred with the exact register pick: on 60 held-out made-up sentences the fill's class is right 50% of the time against 30% for the word scorer alone, and no top fill is rejected by the toy grammar against 32% rejected; pooling both registers stays at 30% and the wrong register falls to 20%. With the fill loss alone the register is picked on only 40% of held-out sentences, so a register cross entropy is on by default; the fills don't depend on it. The exact circuit agrees on all 216 cases (register, truth and basis). A chained lookup circuit (register to grammar row, state to role, role and register to sense) guards every read. See [`test_wam_circuit_grammar_register.pl`](../tests/test_wam_circuit_grammar_register.pl) and [`test_wam_circuit_grammar_fill.py`](../tests/test_wam_circuit_grammar_fill.py).
- [x] **Sense embeddings over raw-word vectors** ([`SENSE_EMBEDDINGS.md`](../examples/wam_circuit_grammar_register/SENSE_EMBEDDINGS.md)): the fill demo's sense id picks a second embedding layer for each candidate word: a stored delta per sense, a delta per concept shared across words, a rank-2 function of the base vector, or a learned signed angle in the plane of the word and a concept anchor word (one number per concept). On rare senses (0, 2 or 6 training targets) over 5 paired seeds, the concept delta is above the word layer alone on average but not consistently (k = 0: 1 seed differs; k = 2: 3 better, 1 worse), so the predeclared claim isn't met; on an exploratory frequency-matched distractor chosen after the first run it wins on 4 or 5 of 5 seeds at every k. A shuffled concept map of the same sizes, per-sense deltas, independent sense vectors and both function arms do worse than the word layer at 0 and 2. The exact lookup (`sense_vector/6`: guarded reads of the word and delta rows, integer sum, overflow refused) equals the quantized Python tables on all 752 cases. See [`test_wam_circuit_sense_embeddings.py`](../tests/test_wam_circuit_sense_embeddings.py).

### Hybrid Text/JSON Encoder
The filing-student Qwen encoder (proposal #4485, memory notes #4489 in [`QWEN_0_5B_LOCAL_GPU_MEMORY.md`](design/QWEN_0_5B_LOCAL_GPU_MEMORY.md), draft harness [#4486](https://github.com/s243a/UnifyWeaver/pull/4486)) is a separate proposal with its own phases, tracked in [Declarative Model Status](DECLARATIVE_MODEL_STATUS.md). It does not tick the boxes below.
- [x] **Encoder proposal** (`docs/proposals/WAM_CIRCUIT_ENCODER_PROPOSAL.md`): ModernBERT-base + distilled layers from Qwen2.5-Coder-0.5B, aligned-span matching, `lambda_anchor` vs. `lambda_mlm`
- [ ] **Phase 0 — frozen Qwen vs. frozen ModernBERT probe** (Kaggle/Colab free tier)
- [ ] **Phase 1 — span-aligned distillation** (including Qwen last-token vs. mean pooling ablation)
- [ ] **Phases 2–3 — anchored unfreezing & outer-loop integration**

---

## WAM Instruction Coverage Matrix

| Instruction | Milestone | Prolog IR | Ref WAM | `wam_circuit_target` | Backend Parity (NumPy / JS / JAX) | Notes |
|---|---|---|---|---|---|---|
| `deref` (internal helper) | M1 | Yes | Yes | Yes | Yes | Bounded `deref_k` with config/state guard |
| `get_constant` | M1 / M2a | Yes | Yes | Yes | Yes | Round-trip constant types (`'(red)'`, `'[]'`, `'"hi"'`) |
| `put_variable` | M1 / M2a | Yes | Yes | Yes | Yes | Supports `X` and `Y` registers |
| `unify_value` | M1 / M2a / M2c | Yes | Yes | Yes | Yes | General PDL unify added in M2c; M2b/M2c parity via `#4439` |
| `get_variable` | M2a / M2b | Yes | Yes | Yes | Yes | Supports `X` and `Y` registers |
| `get_value` | M2a / M2b / M2c | Yes | Yes | Yes | Yes | General PDL unify added in M2c; M2b/M2c parity via `#4439` |
| `proceed` | M2a / M2b | Yes | Yes | Yes | Yes | Returns via `cp`; `CodeLen` sentinel sets `done` |
| `put_constant` | M2b | Yes | Yes | Yes | Yes | Covered by M2b/M2c parity fixtures (`#4439`) and `k=2` bundle (`#4434`) |
| `put_value` / `put_unsafe_value` | M2b | Yes | Yes | Yes | Yes | Supports `X` and `Y` registers |
| `call` | M2b | Yes | Yes | Yes | Yes | Callee arity read from callee table |
| `execute` | M2b | Yes | Yes | Yes | Yes | Tail call; `cp` unchanged |
| `allocate` / `deallocate` | M2b | Yes | Yes | Yes | Yes | Fixed-size `E`/`CE`/`cp` + `Y` frame stack |
| `get_structure` / `get_list` | M2c | Yes | Yes | Yes | Yes | `'[|]'/2` canonicalized to `LIS`; `'.'/2` stays `STR` |
| `put_structure` / `put_list` | M2c | Yes | Yes | Yes | Yes | Binds unbound `X` registers; overwrites `A` registers |
| `unify_variable` / `unify_constant` | M2c | Yes | Yes | Yes | Yes | Read and write modes; `X` and `Y` registers |
| `set_variable` / `set_value` / `set_constant` | M2c | Yes | Yes | Yes | Yes | Write-mode structure building; `X` and `Y` registers |
| `try_me_else` / `retry_me_else` / `trust_me` | M2d | No | No | Rejected | No | Raises `wam_circuit_unsupported/2` |
| `switch_on_constant` / `switch_on_structure` / `switch_on_term` | M2d | No | No | Rejected | No | Raises `wam_circuit_unsupported/2` |
| Cut / `is/2` / built-ins | M3+ | No | No | Rejected | No | Raises `wam_circuit_unsupported/2` |

---

## Contracts & Invariants Checklist

- [x] **Sticky A4 status (`ok` / `fail` / `incomplete`)** — absorbing halt verified via direct `cir_eval` (bypassing runner short-circuit)
- [x] **Exact-mode `±2^24` integer contract** — checked on every affine bias, weight, input, product, running partial sum, `reglu`, `index_read`, `param`, and grid write; pre-cast integer validation in Python
- [x] **Inactive-branch isolation** — every `index_read` address in inactive opcode branches masked with `select(Active_k, Addr, 0)`
- [x] **Declared wires authoritative over temporaries** — prevents stale temporary bindings from shadowing `fail`/`incomplete`
- [x] **Single `deref_k` source of truth** — `cir_require_matching_deref_k/2` guard prevents circuit/reference drift
- [x] **Compile-time structure flattening** — lifetime-safe X renaming, per-group logical-variable repair, `Y` preserved across calls
- [x] **Answer read-back aliasing & cycle guard** — shared unbound cells return as identical variables (`=@=`); cyclic terms report `incomplete`/error without looping

---

## Codebase & Test Suite Inventory

| Component | Path |
|---|---|
| Circuit IR, lowerings, exact evaluator, reference WAM | `src/unifyweaver/targets/wam_circuit_ir.pl` |
| `wam_circuit` compiler target & flattener | `src/unifyweaver/targets/wam_circuit_target.pl` |
| JSON circuit exporter | `src/unifyweaver/targets/wam_circuit_json.pl` |
| Guarded `k = 2` bundle & 1/2/4/8-tick capacity modules (A15) | `src/unifyweaver/targets/wam_circuit_bundle.pl`, `src/unifyweaver/targets/wam_circuit_capacity.pl` |
| Python backend interface, NumPy, JAX (`jax_circuit_jit`) & PyTorch (`torch_circuit`) evaluators, opt-in PTX backend (`ptx_codegen`, `ptx_backend`) | `src/unifyweaver/targets/wam_circuit_py/` |
| PTX CUDA smoke test, GPU parity and per-step timing vs JAX | `benchmarks/wam_circuit_ptx/` |
| PTX predicates: declaration, body-shape classifier, load checks, row lowering | `src/unifyweaver/targets/ptx_predicate.pl`, `src/unifyweaver/targets/ptx_body_shape.pl`, `src/unifyweaver/targets/ptx_fact_load.pl`, `src/unifyweaver/targets/ptx_row_lower.pl`, `src/unifyweaver/targets/ptx_row_oracle.pl` |
| `tree_distance/3` row kernels and ops (PyTorch, JAX FFI, `bsearch`) | `src/unifyweaver/targets/wam_circuit_py/ptx_tree_distance.py`, `ptx_tree_distance_jax.py`, `ptx_tree_distance_bsearch.py`, `ptx_ffi/` |
| PTX tree-distance example, definition and timings | `examples/ptx_tree_distance/`, `benchmarks/ptx_tree_distance/` |
| Table gate on hit counts; real circuits with exp and log; relaxed rules on them | `src/unifyweaver/targets/wam_circuit_count_gate.pl`, `src/unifyweaver/targets/wam_circuit_real.pl`, `src/unifyweaver/targets/wam_circuit_relaxed.pl`, `src/unifyweaver/targets/wam_circuit_py/real_circuit.py`, `src/unifyweaver/targets/wam_circuit_py/relaxed_circuits.py`, `src/unifyweaver/targets/wam_circuit_py/ptx_real.py` |
| Three-valued and counting quantifiers (A7) | `src/unifyweaver/targets/wam_circuit_quantifiers.pl` |
| Handwired-compatible JS emitter & evaluator | `src/unifyweaver/targets/wam_circuit_handwired/` |
| Rotating-counter & MLP-cleanup phase-number prototype | `prototypes/wam_circuit_numbers/` |
| Resident tree-distance example (not Circuit IR; synthetic) | `examples/declarative_phase_distance_demo/` |
| GPU / CPU / SWI tree-distance crossover benchmark | `benchmarks/jax_gpu_crossover/` |
| Prolog test suites (15) | `tests/test_ptx_body_shape.pl`, `tests/test_ptx_row_lower.pl`, `tests/test_ptx_tree_definition.pl`, `tests/test_wam_circuit_ir.pl`, `tests/test_wam_circuit_target.pl`, `tests/test_wam_circuit_registry_dispatch.pl`, `tests/test_wam_circuit_json.pl`, `tests/test_wam_circuit_step.pl`, `tests/test_wam_circuit_control.pl`, `tests/test_wam_circuit_compound.pl`, `tests/test_wam_circuit_bundle.pl`, `tests/test_wam_circuit_capacity.pl`, `tests/test_wam_circuit_ancestry.pl`, `tests/test_wam_circuit_quantifiers.pl`, `tests/test_wam_circuit_real.pl` |
| Python test suites (19) | `tests/test_ptx_tree_distance.py`, `tests/test_ptx_tree_distance_jax.py`, `tests/test_wam_circuit_ptx_parity.py`, `tests/test_wam_circuit_torch_parity.py`, `tests/test_wam_circuit_numpy_parity.py`, `tests/test_wam_circuit_numpy_step_parity.py`, `tests/test_wam_circuit_numbers_rotating_counter.py`, `tests/test_wam_circuit_numbers_mlp_cleanup.py`, `tests/test_wam_circuit_jax_parity.py`, `tests/test_wam_circuit_jax_temp_sweep.py`, `tests/test_wam_circuit_jax_multistep_sweep.py`, `tests/test_wam_circuit_capacity_backends.py`, `tests/test_wam_circuit_jax_circuit_jit.py`, `tests/test_wam_circuit_quantifier_parity.py`, `tests/test_wam_circuit_counting_parity.py`, `tests/test_wam_circuit_relaxed_logic.py`, `tests/test_wam_circuit_real_parity.py`, `tests/test_wam_circuit_relaxed_circuits.py`, `tests/test_wam_circuit_real_ptx.py` |
| JavaScript test suite (1) | `tests/test_wam_circuit_handwired_parity.mjs` |
