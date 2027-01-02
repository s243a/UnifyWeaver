# WAM Circuit IR Implementation Status & Checklist

Status baseline: `main` at [`184f801`](https://github.com/s243a/UnifyWeaver/commit/184f80140ca315d88eb5b2aec6e9474ae515e2c9) (checked 2026-12-24). This refresh follows the December 19 baseline (#4525) and includes subsequent merged work through #4603. The core WAM step coverage remains M2c; the newer PTX row-predicate and real-circuit paths are separate from that instruction set. GPU claims below refer to recorded runs on a GTX 1660 SUPER, not GPU CI or new runs made for this status update.

This document is the single source of truth for what has been implemented, tested, and verified for the `wam_circuit` target and its companion research tracks. Update the checkboxes and matrices here in any PR that changes Circuit IR capabilities.

For the Prolog model specification, generated training demos, and how they connect to these kernels, see [Declarative Model Status](DECLARATIVE_MODEL_STATUS.md).

Design and theory live in these proposal documents:
- Core IR, WAM lowering, chunking, backends, and three-valued logic (A7): [docs/proposals/WAM_CIRCUIT_IR_PROPOSAL.md](proposals/WAM_CIRCUIT_IR_PROPOSAL.md)
- Quantization-resistant phase number layouts: [docs/proposals/WAM_CIRCUIT_NUMBERS_PROPOSAL.md](proposals/WAM_CIRCUIT_NUMBERS_PROPOSAL.md)
- Hybrid text/JSON encoder (ModernBERT / Qwen): [docs/proposals/WAM_CIRCUIT_ENCODER_PROPOSAL.md](proposals/WAM_CIRCUIT_ENCODER_PROPOSAL.md)
- Composable multi-step execution (fusion, superscalar, shortcuts): [docs/proposals/WAM_CIRCUIT_COMPOSITION_PROPOSAL.md](proposals/WAM_CIRCUIT_COMPOSITION_PROPOSAL.md)
- Prolog predicates as GPU ops: [docs/proposals/PTX_PREDICATES_PROPOSAL.md](proposals/PTX_PREDICATES_PROPOSAL.md), its [methods addendum](proposals/PTX_PREDICATES_METHODS_ADDENDUM.md), [general predicate bodies](proposals/PTX_PREDICATE_BODIES.md), the [graph distance predicates catalogue](proposals/GRAPH_DISTANCE_PREDICATES.md), and [GPU proof enumeration and list collection](proposals/PTX_PROOF_ENUMERATION_DESIGN_SPACE.md)
- Real-valued circuits, exact count-to-verdict table gates and relaxed rules: [exp/log proposal](proposals/WAM_CIRCUIT_EXP_LOG_PROPOSAL.md)

The Rattle target, whose generated code is checked with maraca-pl, a contract counter-example search and a lint, is a separate target with its own page: [docs/RATTLE_TARGET.md](RATTLE_TARGET.md).

---

## Progress Flow Diagram

This chart groups milestones and follow-up work. See [Execution dependencies](#execution-dependencies) for what each evaluator consumes.

**Already on `main`:** the Prolog reference and NumPy, Handwired JS, JAX, PyTorch (#4491), and opt-in exact PTX (#4493) backends. NumPy, Handwired JS, and JAX have exact parity on tested fixtures through M2b/M2c (#4439). Whole-circuit CPU JAX capacity timing (#4443) is complete, but parallel JAX scheduling and GPU measurements of the *core WAM step circuits* remain separate unfinished work.

**Since the December 19 refresh (#4525):**
- **PTX row predicates:** checked clause lowering of fact lookups, arithmetic and guards (#4528), bounded recursion (#4531), resumable passes and size planning (#4532, #4541), per-row aggregates (#4543), in-kernel loops (#4551), explicit method chains including bounded host recovery (#4561, #4566), and bounded `findall/3` (#4562). Under a size limit that forces passes, the in-kernel loop is now the default (#4570). Resumed sites can also carry range-checked aggregate addends (#4571, #4575). Stable list packing by guarded stores is now the default (#4596), informed by workload traces (#4574). See the [row-predicate checklist](#ptx-predicates-prolog-predicates-as-gpu-ops).
- **A7 exact logic:** quantifier and counting circuits (#4529, #4530), two-channel and staged hard-then-soft gates plus keep masks (#4536), context-specific evidence with route/pick/infer (#4539), and exact integer threshold tables for calibrated hit counts (#4594).
- **A7 real circuits:** all four engineering steps of the exp/log proposal have merged (#4594, #4599, #4603, #4601). Real circuits are separate from exact wires; NumPy/JAX evaluate them, and an opt-in PTX path evaluates values and status. The Prolog-defined relaxed rules are available through an opt-in evaluator, not a replacement for the default handwritten JAX training path. The PTX path has no gradients.
- **Research examples:** context mixing for word senses (#4559), grammar/register fill (#4577), a priori sense embeddings (#4578), observed BERT senses (#4579), and the masked-context mapping proposal and CPU prototype (#4583, #4586). These are experiments, not a general model compiler. See [Declarative Model Status](DECLARATIVE_MODEL_STATUS.md) for the separate training/retrieval evidence.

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
        PP10["S4: Unrolled Recursion, Host Passes + Size Planning (#4531,#4532,#4541)"]:::done
        PP11["S5: Per-Row Aggregates (#4543)"]:::done
        PP12["Method Chain: Lowered Rows / SWI; Named Tree Distance (#4561,#4566)"]:::done
        PP13["In-Kernel Loop; Default under max_ops (#4551,#4570)"]:::done
        PP14["Bounded findall, Resumed Aggregate Addends (#4562,#4571,#4575)"]:::done
        PP15["List Workload Traces; Guarded Stable Stores (#4574,#4596)"]:::done
        PP16["Structured / Intermediate / Ragged Lists; General Proof Loops"]:::research
        PP9["Resistance + Leaky Potential Predicates"]:::research

        PP0 --> PP1 --> PP3 --> PP4
        PP1 --> PP2 --> PP6 --> PP7 --> PP8
        PP2 --> PP5 --> PP9
        PP8 --> PP10 --> PP11 --> PP14 --> PP15 --> PP16
        PP10 --> PP13 --> PP14
        PP8 --> PP12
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
        TV3["Exact Two-Channel / Staged Gate + Keep Mask (#4536)"]:::done
        TV4["Exact Context Report / Route / Pick / Infer (#4539)"]:::done
        TV5["General Automatic Default / Rule-Body Compilation"]:::research

        TV0 --> TVC
        TVC --> TVR
        TV0 --> TV1 --> TV3 --> TV4
        TV2 --> TV4
        TV3 --> TVG
        TV4 -.-> TV5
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

PTX predicates take a different route: `ptx_predicate/2` declares the interface and methods. The named `tree_distance/3` kernels are specialized (builder/ancestry Circuit IR or handwritten `bsearch` PTX). The generic row lowerer classifies supported clause bodies, checks loaded-table obligations, and emits row circuits. Each **row kernel** uses one GPU thread per input row; it can unroll or resume bounded recursion with host passes or an in-kernel loop. The named `tree_distance/3` PyTorch op and JAX FFI op launch on the framework's own memory/stream; the generic row and method-chain ops are PyTorch-facing. Only `incomplete` rows are eligible for subsequent methods, and the checked wrapper can finish them on SWI. The SWI definitions are the references. This is not arbitrary WAM-machine execution on a GPU.

Real-valued circuits use a third independent route: Prolog arithmetic and relaxed rule definitions → `real_circuit` JSON → NumPy, JAX or `ptx_real.py` (CPU simulator / GPU kernels). There is no operation that turns a real circuit wire into an exact presence bit. The two arithmetic families have different status/error contracts; the PTX real path supplies values/status without autodiff.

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
The goal is to declare a bounded, supported predicate in Prolog, compile its clause bodies to row kernels where possible, and call it on device tensors. Named `tree_distance/3` kernels and the generic first-answer row lowerer coexist. The latter is not a complete Prolog engine: it requires declared modes, bounded proof shapes, and validated loaded facts. Methods can report why a path is unavailable. `params(frozen)` and `gradient(stop)` still apply; generic row lowering has not added learnable parameters or backward rules. Correctness checks and published GPU timings are on synthetic relations/trees; private workload summaries in the trace harness record counts and timings only. Plain jitted JAX stays the default for JAX jobs; PTX ops are opt-in.
- [x] **Proposal** (#4495, [`PTX_PREDICATES_PROPOSAL.md`](proposals/PTX_PREDICATES_PROPOSAL.md)): separate `params(...)` and `gradient(...)` settings, exact vs surrogate backward rules, PyTorch first and JAX after.
- [x] **`tree_distance/3` as a PyTorch op** (#4498, [`examples/ptx_tree_distance/`](../examples/ptx_tree_distance/README.md)): `ptx_predicate/2` declaration, row kernel with a CPU simulator twin, IDs checked before any table read, per-row `status`/`bad` on the device, size refused before launch past the float32-exact range (258,111 nodes at `max_depth` 64), and a gradient stop. Matches SWI on every ordered pair of four test trees. On a GTX 1660 SUPER the GPU wins from about 16,384 pairs per call (65,536 on the smallest tree) and is 2.6–7.6× faster than the best CPU version end to end at 1,048,576 pairs ([CPU vs GPU](../examples/ptx_tree_distance/CPU_VS_GPU.md)).
- [x] **Methods addendum** (#4499, [`PTX_PREDICATES_METHODS_ADDENDUM.md`](proposals/PTX_PREDICATES_METHODS_ADDENDUM.md)): the SWI definition (`tree_distance_definition.pl`, tested by `test_ptx_tree_definition.pl`) kept apart from argument declarations and method policy; node-ID ranges and interning at the GPU boundary.
- [x] **The same kernel as a JAX op** (#4503, `ptx_tree_distance_jax.py`, `ptx_ffi/`): an XLA FFI custom call inside `jax.jit`, no host round trip; host IDs checked for int32 fit and an optional declared range. CUDA only.
- [x] **`bsearch` lowering, opt-in** (#4504, `ptx_tree_distance_bsearch.py`): a binary search for the LCA depth, written directly in PTX. Device time at 1,048,576 pairs was 3.5–4.4× faster than the JAX integer path on three test trees and tied on the deep 16,383-node random tree; one machine, one run. It explains why the per-thread circuit kernels lost to JAX: uncoalesced scalar loads, not divergence.
- [x] **Graph distance predicates catalogue** (#4505, [`GRAPH_DISTANCE_PREDICATES.md`](proposals/GRAPH_DISTANCE_PREDICATES.md)): which graph and distance predicates exist and which are proposed (`resistance_distance/3`, `leaky_potential/3`, `absorption_probability/3`), with a `disconnected` result for separate components.
- [x] **General predicate bodies note** (#4512, [`PTX_PREDICATE_BODIES.md`](proposals/PTX_PREDICATE_BODIES.md)): six body shapes (fact lookups, arithmetic, guards, bounded recursion, aggregates, calls), how each maps to a row op, and the fallback tiers.
- [x] **Slice 1: body-shape classifier** (#4515, `ptx_body_shape.pl`, `test_ptx_body_shape.pl` in CI): labels each clause with its shapes, or names the first goal that has none and the tier it would fall back to. Determinism is inferred for the declared mode. It generates no code.
- [x] **Slice 2: fact lookups, integer arithmetic and exclusive guards as a row** (#4528, `ptx_fact_load.pl`, `ptx_row_lower.pl`, `ptx_row_oracle.pl`, `wam_circuit_py/ptx_rows.py`; parity with SWI on the PTX simulator; GPU check in `examples/ptx_rows/gpu_check.py`). First predicate `near/4`, reusing `tree_distance/3` with an integer comparison and a guard; a check that `bad` propagates instead of becoming a valid `T = 0`; and a small keyed-table fixture, so the slice tests generic fact lookup and not only a call to an existing kernel. Parity cases as dot named them in the note's section 6. Acceptance criterion: before launching a kernel that relies on declared keys, `max_answers` or disjointness, validate those obligations against the exact loaded tables, reject violations, and revalidate when the tables change (only for obligations that kernel uses).
- [x] **S4 bounded linear recursion** ([#4531](https://github.com/s243a/UnifyWeaver/pull/4531)): declared `ptx_bound(PI, max_depth(K))`, levels 0…K compiled, live calls past K are `incomplete` (including inside negation/conditions). Typed ID-valued columns, validated rooted dense-ID trees and first-answer clause chains. The parent walk lowers from ordinary clauses.
- [x] **Resumed passes and size planning** ([#4532](https://github.com/s243a/UnifyWeaver/pull/4532), [#4541](https://github.com/s243a/UnifyWeaver/pull/4541), [#4542](https://github.com/s243a/UnifyWeaver/pull/4542), [#4567](https://github.com/s243a/UnifyWeaver/pull/4567)): supported bounded recursive sites can carry per-row state and signed-safe additive work across `passes` / `levels_per_pass`. `resumable` distinguishes a short pass budget from a proof beyond the recursion bound. `max_ops` chooses the fewest fitting passes (or refuses when it cannot prove a fit). At K = 64 the walk's 5,740-op unrolled kernel becomes a 1,793-op body at `max_ops(2000)` or 920 ops at `max_ops(1000)`. [Clean idle-GPU comparison](proposals/PTX_PREDICATE_BODIES.md#89-performance), 20,000 rows: single pass 2.2–2.3 ms; fixed two passes 2.8–2.9 ms with about 27% unfinished; checked to 3 passes 3.65 ms with all rows finished. Not a general speedup.
- [x] **In-kernel bounded loop** ([#4551](https://github.com/s243a/UnifyWeaver/pull/4551), [#4570](https://github.com/s243a/UnifyWeaver/pull/4570)): one row-kernel launch, no host read-back for resuming the row's own loop, with back-edge range checks and sticky first-error latching. Default when `max_ops` forces passes; explicit fixed schedules remain host passes and `loop(host_passes)` / JSON `in_kernel: false` is the opt-out. A trip bound above 2^24 falls back only for the implicit default; explicit loop/trips requests refuse it, and runtime pass caps are rejected for in-kernel exports. Long launches on display GPUs are a separate risk. [Same-answer timings](proposals/PTX_PREDICATE_BODIES.md#119-measured): checked host vs in-kernel 4.83/3.28 ms at 2,000 ops, 6.53/3.32 ms at 1,000 (one workload, not a scheduler rule). [Default-route GPU receipt](https://github.com/s243a/UnifyWeaver/pull/4570#issuecomment-7976793131): 3/3 at `94dc6c6`, zero mismatches on 4,096 rows.
- [x] **S5 per-row aggregates** ([#4543](https://github.com/s243a/UnifyWeaver/pull/4543)): `aggregate_all(count | sum(E) | max(E) | min(E), G, R)` over classifier-bounded proofs. Proof slots are in SWI order with duplicates, existence and first-error guards; count/sum of empty enumeration are 0, max/min fail. A generic `tree_distance/3` lowering from clauses is a parity reference for named methods, not a production method (kernel size quadratic in depth).
- [x] **Declaration and method policy** ([#4561](https://github.com/s243a/UnifyWeaver/pull/4561), [#4566](https://github.com/s243a/UnifyWeaver/pull/4566)): generic declarations plan supported clause rows, and the checked chain can send incomplete rows to an inference-limited SWI oracle with recursion bounds lifted. The WAM tier is classified/compiled for its refusal reason but skipped at execution; no row op runs the WAM step circuits yet. Named tree-distance default: `[named(builder), parent_walk([]), host(swi)]`; a deep row can fall through from the builder to the clause-lowered walk and then SWI. Inputs sanitized once, table validity and root-first requirements checked. Named `bsearch` is not a supported chain tier. [Method checks](https://github.com/s243a/UnifyWeaver/pull/4566#issuecomment-7961828447) 5/5 on GPU at `e3a88f1`; later [combined row/method checks](https://github.com/s243a/UnifyWeaver/pull/4562#issuecomment-7963168745) 23/23 and 5/5.
- [x] **Bounded list outputs** ([#4562](https://github.com/s243a/UnifyWeaver/pull/4562)): `findall/3` with fresh scalar-template list output declared by `ptx_list_output(PI, Pos, max_length(M))`, only in the lowered predicate's own clauses. Logical list length and M padded columns, order and duplicates preserved. More than M proofs marks `incomplete`, but cannot truncate enumeration or hide a later error; host recovery preserves the declared list-width cap. Aggregates used as guards or recursive-call inputs now run within supported resumed sites. The [proof-enumeration design note](proposals/PTX_PROOF_ENUMERATION_DESIGN_SPACE.md) distinguishes this from a general Prolog list or proof engine.
- [x] **Range-proved resumed aggregate addends** ([#4571](https://github.com/s243a/UnifyWeaver/pull/4571), [#4575](https://github.com/s243a/UnifyWeaver/pull/4575)): count caps for the exact checked occurrence/path; sum bounds from slot cap × signed template range including zero; min/max from the fact column. Bound each signed occurrence and running intermediate separately; otherwise stay unrolled or refuse a dishonest plan. [GPU receipt #4571](https://github.com/s243a/UnifyWeaver/pull/4571#issuecomment-7971357270) 24/24 at `9a31cda`; [#4575](https://github.com/s243a/UnifyWeaver/pull/4575#issuecomment-7979198804) 25/25 at `e74e70f`.
- [x] **Workload trace harness and stable packing** ([#4574](https://github.com/s243a/UnifyWeaver/pull/4574), [#4596](https://github.com/s243a/UnifyWeaver/pull/4596)): [findall traces](../benchmarks/ptx_findall_trace/README.md) distinguish enumeration-plus-output from count, separate cold/host/device times, and label censored configs and the old double-load harness results. The fixed harness's [GPU smoke](../benchmarks/ptx_findall_trace/results/gpu_smoke_38755eb.jsonl) matched both roles for all 1,024 rows at M = 4 and M = 97. Stable `list_store` writes each valid proof to its prefix position with bounds and distinct-column checks, zeroes padding/failed rows in the same launch, and keeps exact first-error precedence. Default `list_pack(store), list_reads(guarded)`: absent slots avoid value loads; the late-present-slot error is still checked. Alternative `list_pack(select), list_reads(all)` remains available. [GPU receipt](https://github.com/s243a/UnifyWeaver/pull/4596#issuecomment-8038527805) 26/26 at `a3ffc6b`, 5/5 ptxas, zero wrong among the first 16,384 rows compared in each config/role/level. The remaining rows in the 262,144-row timing batches were not compared.

  [Measured](../benchmarks/ptx_findall_trace/results/READS_TABLES.md), public synthetic workloads, GTX 1660 SUPER, R = 262,144 (device kernel time; auto JIT level, select resolves to level 1):

  | Workload | M | Store, guarded (ms) | Select, all reads (ms) | Count (ms) |
  |---|---:|---:|---:|---:|
  | power-law (175 slots) | 175 | 16.59 | 139.5 | 12.61 |
  | power-law (175 slots) | 4 | 12.08 | 8.67 | 12.42 |
  | matched | 32 | 1.34 | 2.00 | 0.46 |
  | dense (32 slots) | 32 | 4.10 | 1.70 | 0.12 |

  Full-width power-law IR ops fell from 62,835 to 1,235; JIT time 81.3 to 0.53 s in separately measured processes. The remaining narrow-list and dense losses prevent a blanket speedup claim; 175 of 351 static machine loads are predicated in the guarded M = 4 kernel, not a measured traffic count. No automatic dispatch threshold is inferred from these four workloads.
- [ ] **Broader proof enumeration**: bounded lists as intermediate values, structured templates, arbitrary/ragged lists, general resumable proof continuations, and full WAM row execution remain open. The row-kernel path does not complete M2d/M2e.
- [ ] **Learnable parameters and backward rules** (`params(learnable)`, `gradient(by(...))`): refused by name today.

### Three-Valued Logic (A7)
- [x] **Quantifiers as min/max trees** (#4516, #4519): ∀/∃ over a bounded table as balanced min/max trees, in K3 (scaled 0/1/2) and the two-channel encoding, checked against reference folds and against PyroLogi on small domains. #4519 rejects one wire for both Belnap outputs and checks the body before the member loop. See [`wam_circuit_quantifiers.pl`](../src/unifyweaver/targets/wam_circuit_quantifiers.pl), [`test_wam_circuit_quantifiers.pl`](../tests/test_wam_circuit_quantifiers.pl), and the proposal's [parity section](proposals/WAM_CIRCUIT_IR_PROPOSAL.md#quantifier-parity-with-pyrologi).
- [x] **Quantifier trees on NumPy and JAX** (#4529): the same circuits run on CPU with exact full-state parity against the Prolog evaluator and the reference folds. NumPy and whole-circuit `jax.jit` ran all 22,954 inputs of 214 circuits; JAX eager ran every input on domains of up to 2 members and the fixtures, and two inputs of every other circuit. The inputs are every K3 input on domains of 0 to 3 members in both encodings, every Belnap input (conflicts included) on 0 to 2, the stated-answer fixtures, and seeded random inputs on domains of up to 128 members (7 layers). Whole-circuit JIT compiles each circuit once and runs every input through `WholeCircuitJit.run_state0`. It now also accepts circuits whose tables are all empty (an empty domain). See [`test_wam_circuit_quantifier_parity.py`](../tests/test_wam_circuit_quantifier_parity.py) and [`wam_circuit_quantifier_parity_dump.pl`](../tests/wam_circuit_quantifier_parity_dump.pl).
- [x] **Counting quantifiers** (#4530): `at_least(K)`, `at_most(K)`, `exactly(K)` and `most` (more than half the domain, false on an empty one) in both encodings, on the same per-member body wires. Balanced add trees sum two counts, L (members told true) and U (members not told false), and two boolean comparisons give the answer. In K3, [L, U] is the completion interval; in the two-channel encoding L and U are independent evidence bounds, and a conflict can make L exceed U. A K beyond the domain is decided at compile time, and domains whose sums would leave the exact FP32 grid are rejected. Checked in Prolog against a count fold, against `forall`/`exists` (`at_least(D)` and `at_least(1)`) and, for K3, against a supervaluation over the open members. On the backends: 12,281 inputs of 375 circuits, including inputs on 8 to 128 members built on each side of the threshold. NumPy and whole-circuit `jax.jit` ran every input; JAX eager ran every input on domains of up to 2 members and the fixtures, and two inputs of every other circuit. See [`test_wam_circuit_counting_parity.py`](../tests/test_wam_circuit_counting_parity.py) and `main_counting` in the dump script.
- [x] **Relaxed training mode** (#4538, [`relaxed_logic.py`](../src/unifyweaver/targets/wam_circuit_py/relaxed_logic.py)): ∀/∃ as log-mean-exp and its dual at temperature τ (bounded and monotone), the counting quantifiers with exact counts and sigmoid thresholds, and the staged gate with a Boolean presence bit (passed in from the hard path when hard scores are relaxed), learnable default weights and an optional sigmoid veto, all in JAX. On CPU, every input of the quantifier, counting and gate parity dumps decodes to the reference answer at τ = 10⁻², 10⁻³ and 10⁻⁴ wherever the error bound leaves the decision unambiguous, and stays within that bound of the exact circuits' outputs. See [`test_wam_circuit_relaxed_logic.py`](../tests/test_wam_circuit_relaxed_logic.py).
- [x] **Defaults as soft implications under hard ones** (#4520): merged design. Hard evidence decides first; a weighted default applies only where no hard evidence bears on the conclusion, on separate wires that meet at the readout.
- [x] **Two-channel connectives, staged gate and keep mask** ([#4536](https://github.com/s243a/UnifyWeaver/pull/4536)): `wam_circuit_gates.pl` lowers the design's evidence combination and blocking gate on explicit hard/soft bits. Hard presence is the OR of hard channels, not a computed real confidence. Only against-only prunes; unknown and conflicts keep, and conflicts are flagged. Rank by keep bit before scalar score (a pruned zero is not stronger than a kept negative). Counts and names checked, CPU NumPy/JAX parity with Prolog for all 16 paired gate states plus random masks.
- [x] **Contexts gate which hard rules apply** (#4521 design, [#4539](https://github.com/s243a/UnifyWeaver/pull/4539) implementation): `wam_circuit_contexts.pl` stacks explicit per-context hard/soft rule rows, applies override/off-by-rule-id before the gate, then lowers report, route by ID, unique margin pick (ties abstain) and inference. Out-of-range context IDs are incomplete with masked outputs; changing classifier scores does not change a context's own truth. Exact CPU NumPy/JAX parity and reference tests, including real-world/story/witness fixtures; a conflicting report/belief is not evidence of lying by itself.
- [ ] **General automatic lowering of arbitrary default/rule-body programs**: the staged gate and context combinators consume explicit rule tables and evidence; no general end-to-end compiler from arbitrary Prolog defaults or a learned context classifier is claimed. A12's microtheory work remains a broader research question.
- [x] **Table gate on hit counts** (#4594, step 1 of the [exp/log proposal](proposals/WAM_CIRCUIT_EXP_LOG_PROPOSAL.md)): the soft verdict on `hits(K, N)` as two integer thresholds per N. A Prolog generator builds them by exact integer arithmetic for a canonical rational policy (thresholds, mass and prior, all in the table's name), up to N = 2,000; the circuit reads both with `index_read` at a guarded index and compares. The loader regenerates each table from the policy/cap and refuses edits or stale contents. Malformed counts raise a separate `bad` output flag; valid counts above the cap set `incomplete` and neither case supplies soft verdict bits. A circuit can be `ok` while a candidate is bad; even when hard evidence decides a candidate, an above-cap soft count makes the table status incomplete without undoing the hard result. Unknown/conflicting rows keep when no against-only decision prunes. CPU exact parity with a separate binomial-sum oracle and PyroLogi on synthetic counts; no GPU receipt for this specific gate claimed. See [`wam_circuit_count_gate.pl`](../src/unifyweaver/targets/wam_circuit_count_gate.pl), [`test_wam_circuit_count_gate.pl`](../tests/test_wam_circuit_count_gate.pl) and [`test_wam_circuit_count_gate_parity.py`](../tests/test_wam_circuit_count_gate_parity.py).
- [x] **Real circuits: exp, log and functions of them** (#4599, step 2 of the [exp/log proposal](proposals/WAM_CIRCUIT_EXP_LOG_PROPOSAL.md)): a separate circuit term with float32 wires and a float64 reference, so exact circuits and their evaluators are unchanged. The declared `float32_ftz` contract rounds to 24 bits with unbounded exponent, then flushes below 2^-126; no real-to-exact bridge. A computed operand near a domain boundary can land on different sides on different backends even when each op satisfies its error bounds. `exp`, `log`, `exp2`, `log2`, `log1p`, `expm1`, `sigmoid`, `softplus`, `logit`, `logaddexp`, a masked `logsumexp`, basic arithmetic, compares and selects, lowered from ordinary Prolog arithmetic. A domain error, overflow or empty `logsumexp` ends in `eval_error(Op, Cause)`, never a NaN, and only active lanes can raise it. On CPU, NumPy and JAX (eager and `jax.jit`) stay within error limits declared beforehand and match the reference's status, op and cause on every dumped case. See [`wam_circuit_real.pl`](../src/unifyweaver/targets/wam_circuit_real.pl), [`real_circuit.py`](../src/unifyweaver/targets/wam_circuit_py/real_circuit.py), [`test_wam_circuit_real.pl`](../tests/test_wam_circuit_real.pl) and [`test_wam_circuit_real_parity.py`](../tests/test_wam_circuit_real_parity.py).
- [x] **Relaxed training rules as real circuits, opt-in** (#4601, step 4 of the [exp/log proposal](proposals/WAM_CIRCUIT_EXP_LOG_PROPOSAL.md)): the soft connectives, ∀/∃, counting sides, veto, staged gate, keep mask and context mix are written in Prolog, exported as circuits and run by `relaxed_circuits.py` behind the same functions as `relaxed_logic.py`, which stays the default. Adds a masked `sum` and `floor` to the real ops. NumPy/JAX forward values and JAX full Jacobians match the float64 `relaxed_logic.py` reference within limits declared beforehand, failures are reported per batch element, and a whole quantified formula can be one circuit (`relaxed_quant/4`). The opt-in relaxed training evaluator was tested on CPU, float32 only, and a 100,000-candidate gate step took 5.4 ms versus 2.0 ms for the old JAX implementation. `run_rule`/`run_circuit` give per-element status under JIT; drop-in wrappers signal a failed element with NaN at the public boundary, not as a circuit wire. `relaxed_logic.py` is unchanged, including its existing float64 behavior. See [`wam_circuit_relaxed.pl`](../src/unifyweaver/targets/wam_circuit_relaxed.pl), [`relaxed_circuits.py`](../src/unifyweaver/targets/wam_circuit_py/relaxed_circuits.py) and [`test_wam_circuit_relaxed_circuits.py`](../tests/test_wam_circuit_relaxed_circuits.py).
- [x] **Real circuits as PTX kernels** (#4603, step 3 of the [exp/log proposal](proposals/WAM_CIRCUIT_EXP_LOG_PROPOSAL.md)): `ptx_real.py` lowers a real circuit to one kernel for a batch, values and status only. At full accuracy the functions use polynomials in correctly rounded instructions. CPU exhaustive unary tests over float32 operand domains reported at most 2 ulp; GPU parity is separately measured on a sample. `fast(Op)` in the spec lets an op use the hardware's exp2 and log2, within wider limits fixed beforehand. On a GTX 1660 SUPER ([receipt for `0287f52`](../benchmarks/wam_circuit_real_ptx/results/gtx1660super_0287f52/gpu_check.md)), 1.6 billion sampled full-accuracy operands (every 17th operand; signed-zero bits checked) matched the simulator bit-for-bit; fast stayed within its predeclared bounds. Timed batches took 0.03–0.32 ms device time, versus 0.12–1.5 ms dispatch-inclusive JAX (not like for like). Fast saves 4% at most in those batches, so full is the default PTX accuracy. A single 100,000-lane reduction takes 10.1 ms full (7.7 ms fast) against 0.40 ms on JAX; parallel reductions are follow-up work. JAX stays the default backend and training remains on JAX. See [`ptx_real.py`](../src/unifyweaver/targets/wam_circuit_py/ptx_real.py), [`test_wam_circuit_real_ptx.py`](../tests/test_wam_circuit_real_ptx.py) and [`benchmarks/wam_circuit_real_ptx/`](../benchmarks/wam_circuit_real_ptx/README.md).
- [x] **Context mixing demo: word senses** ([`examples/wam_circuit_word_senses`](../examples/wam_circuit_word_senses/README.md)): "normal" in geometry, statistics and everyday use as three contexts. A linear classifier on a frozen hashed encoder is trained only through the softmax readout Σ π_c · (for^c, against^c) (`context_mix` in `relaxed_logic.py`); inference runs the exact margin pick and route. On 40 held-out made-up sentences the top field is right 90% of the time, the hand-set margin picks 24 of 40, and every picked field and claim is right (descriptive, not a calibrated confidence); the exact circuit agrees on all 240 cases. The README compares passing a sense id, a Boolean or an embedding through the gate on today's ops. See [`test_wam_circuit_word_senses.pl`](../tests/test_wam_circuit_word_senses.pl) and [`test_wam_circuit_context_mixing.py`](../tests/test_wam_circuit_context_mixing.py).
- [x] **Grammar as soft context: fill in the blank** ([`examples/wam_circuit_grammar_register`](../examples/wam_circuit_grammar_register/README.md)): the parse state left of the blank picks the rule rows of a toy grammar, `fits(State, Class)` is answered by soft rules (A7's default layer, a learned weight per register and row, `soft_gate`) with a hard false only for truly forbidden words (a Boolean mask), and a register context (formal, and casual inheriting it with four overrides) picks the grammar, from the words of the text (never who wrote it). A frozen hashed word scorer plus this grammar, trained through `context_mix` over registers, and inferred with the exact register pick: on 60 held-out made-up sentences the fill's class is right 50% of the time against 30% for the word scorer alone, and no top fill is rejected by the toy grammar against 32% rejected; pooling both registers stays at 30% and the wrong register falls to 20%. With the fill loss alone the register is picked on only 40% of held-out sentences, so a register cross entropy is on by default; the fills don't depend on it. The exact circuit agrees on all 216 cases (register, truth and basis). A chained lookup circuit (register to grammar row, state to role, role and register to sense) guards every read. See [`test_wam_circuit_grammar_register.pl`](../tests/test_wam_circuit_grammar_register.pl) and [`test_wam_circuit_grammar_fill.py`](../tests/test_wam_circuit_grammar_fill.py).
- [x] **Sense embeddings over raw-word vectors** ([`SENSE_EMBEDDINGS.md`](../examples/wam_circuit_grammar_register/SENSE_EMBEDDINGS.md)): the fill demo's sense id picks a second embedding layer for each candidate word: a stored delta per sense, a delta per concept shared across words, a rank-2 function of the base vector, or a learned signed angle in the plane of the word and a concept anchor word (one number per concept). On rare senses (0, 2 or 6 training targets) over 5 paired seeds, the concept delta is above the word layer alone on average but not consistently (k = 0: 1 seed differs; k = 2: 3 better, 1 worse), so the predeclared claim isn't met; on an exploratory frequency-matched distractor chosen after the first run it wins on 4 or 5 of 5 seeds at every k. A shuffled concept map of the same sizes, per-sense deltas, independent sense vectors and both function arms do worse than the word layer at 0 and 2. The exact lookup (`sense_vector/6`: guarded reads of the word and delta rows, integer sum, overflow refused) equals the quantized Python tables on all 752 cases. See [`test_wam_circuit_sense_embeddings.py`](../tests/test_wam_circuit_sense_embeddings.py).

- [x] **Observed senses and masked-context mapping, research examples** ([#4579](https://github.com/s243a/UnifyWeaver/pull/4579), [#4583](https://github.com/s243a/UnifyWeaver/pull/4583), [#4586](https://github.com/s243a/UnifyWeaver/pull/4586)): observed pooled/target-token BERT experiments and a separate proposal/CPU prototype that projects a masked contextual state onto a known word's declared sense keys. No new Circuit IR lowering of BERT. The pooled observed midpoint did not pass all alignment gates; the token-context-only baseline was already high. The pinned-model transfer and crossed-context evaluations are separate open drafts (#4591, #4598, #4600), not main capabilities. See [Declarative Model Status](DECLARATIVE_MODEL_STATUS.md#what-works-and-how-far-it-goes).
- [x] **Bounded grammar as one kernel, a demonstration** ([README](../src/unifyweaver/grammar/README.md#the-same-grammar-as-a-gpu-kernel-step-g3), step G3 of the [bounded grammar proposal](proposals/BOUNDED_GRAMMAR_RELATIONS_PROPOSAL.md)): the CPU parser's DCG rules compile to a shared straight-line chart that returns status, both counts and parse number K. Every answer matches `parse_sentence/3` on 146,702 sentences, on the PTX simulator and on a GTX 1660 SUPER (2026-12-26), where 262,144 sentences take 24.7 ms in the kernel and 39.6 ms from host array to host array. Compiled as C the same instructions take 34 ms on 8 threads of the CPU beside it, against 32 ms for the GPU in that run (2026-12-27), and 75 against 54 ms from rows to answers, so the compiled CPU kernel reaches nearly the GPU's throughput there. No text-to-tree end-to-end speedup has been demonstrated on the GPU: rebuilding trees on the host outweighs the kernel. Splitting text also has a PyTorch version, 61 ms on the GPU for the same batch. [Who did what](../src/unifyweaver/grammar/README.md#who-did-what-without-a-tree) can now be read from the kernel's numbers as columns, one row per parse, without a tree: every fact of all 12,787 test parses matches, and from text to facts 262,144 sentences that all parse take 170 ms on the GPU and about 1.0 s on the CPU beside it (2026-12-27). [Rules can be left out](../src/unifyweaver/grammar/README.md#smaller-parsers-with-rules-left-out) of the parser and the kernel alike, with a report of which made-up sentences each missing rule loses or makes newly `complete`. An option reads [relative clauses inside each other](../src/unifyweaver/grammar/README.md#sentences-inside-sentences), at any depth that fits in 16 words, with one launch for the counts and a [reader that opens one level per pass](../src/unifyweaver/grammar/README.md#reading-a-parse-level-by-level) and can stop and go on; checked on the CPU only. Open: the comparison with loops and several launches, and two planted mistakes in the parse number's arithmetic that no test sentence shows. See [`test_grammar_chart.py`](../tests/test_grammar_chart.py) and [`test_grammar_nested.py`](../tests/test_grammar_nested.py).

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
- [x] **PTX row proof contracts** — checked loaded-table and recursion/slot/range bounds; incomplete distinct from fail and bad; first-error and existence guards through enumeration and loops; layout and width checked for bounded list outputs. Not general WAM choice-point support.
- [x] **Real circuit isolation** — distinct circuit type, declared float32 FTZ/error policy, active-lane validity, predeclared numerical limits; no real-wire conversion to exact presence; failed elements cannot return valid outputs.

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
| Two-channel gates and context routing | `src/unifyweaver/targets/wam_circuit_gates.pl`, `src/unifyweaver/targets/wam_circuit_contexts.pl` |
| Generic/named PTX method chains, bounded row ops and traces | `src/unifyweaver/targets/wam_circuit_py/ptx_methods.py`, `ptx_named_methods.py`, `ptx_rows.py`; `scripts/ptx_rows.pl`, `examples/ptx_rows/`, `benchmarks/ptx_findall_trace/` |
| Table gate on hit counts; real circuits with exp and log; relaxed rules on them | `src/unifyweaver/targets/wam_circuit_count_gate.pl`, `src/unifyweaver/targets/wam_circuit_real.pl`, `src/unifyweaver/targets/wam_circuit_relaxed.pl`, `src/unifyweaver/targets/wam_circuit_py/real_circuit.py`, `src/unifyweaver/targets/wam_circuit_py/relaxed_circuits.py`, `src/unifyweaver/targets/wam_circuit_py/ptx_real.py` |
| Three-valued and counting quantifiers (A7) | `src/unifyweaver/targets/wam_circuit_quantifiers.pl` |
| Handwired-compatible JS emitter & evaluator | `src/unifyweaver/targets/wam_circuit_handwired/` |
| Rotating-counter & MLP-cleanup phase-number prototype | `prototypes/wam_circuit_numbers/` |
| Resident tree-distance example (not Circuit IR; synthetic) | `examples/declarative_phase_distance_demo/` |
| GPU / CPU / SWI tree-distance crossover benchmark | `benchmarks/jax_gpu_crossover/` |
| Prolog test suites (selected) | `tests/test_ptx_body_shape.pl`, `tests/test_ptx_row_lower.pl`, `tests/test_ptx_tree_definition.pl`, `tests/test_wam_circuit_ir.pl`, `tests/test_wam_circuit_target.pl`, `tests/test_wam_circuit_registry_dispatch.pl`, `tests/test_wam_circuit_json.pl`, `tests/test_wam_circuit_step.pl`, `tests/test_wam_circuit_control.pl`, `tests/test_wam_circuit_compound.pl`, `tests/test_wam_circuit_bundle.pl`, `tests/test_wam_circuit_capacity.pl`, `tests/test_wam_circuit_ancestry.pl`, `tests/test_wam_circuit_quantifiers.pl`, `tests/test_wam_circuit_gates.pl`, `tests/test_wam_circuit_contexts.pl`, `tests/test_wam_circuit_count_gate.pl`, `tests/test_wam_circuit_real.pl`, `tests/test_wam_circuit_word_senses.pl`, `tests/test_wam_circuit_grammar_register.pl`, `tests/test_ptx_method_policy.pl` |
| Python test suites (selected) | `tests/test_ptx_tree_distance.py`, `tests/test_ptx_tree_distance_jax.py`, `tests/test_wam_circuit_ptx_parity.py`, `tests/test_wam_circuit_torch_parity.py`, `tests/test_wam_circuit_numpy_parity.py`, `tests/test_wam_circuit_numpy_step_parity.py`, `tests/test_wam_circuit_numbers_rotating_counter.py`, `tests/test_wam_circuit_numbers_mlp_cleanup.py`, `tests/test_wam_circuit_jax_parity.py`, `tests/test_wam_circuit_jax_temp_sweep.py`, `tests/test_wam_circuit_jax_multistep_sweep.py`, `tests/test_wam_circuit_capacity_backends.py`, `tests/test_wam_circuit_jax_circuit_jit.py`, `tests/test_wam_circuit_quantifier_parity.py`, `tests/test_wam_circuit_counting_parity.py`, `tests/test_wam_circuit_relaxed_logic.py`, `tests/test_wam_circuit_real_parity.py`, `tests/test_wam_circuit_relaxed_circuits.py`, `tests/test_wam_circuit_real_ptx.py`, `tests/test_ptx_rows.py`, `tests/test_grammar_chart.py`, `tests/test_ptx_method_policy.py`, `tests/test_ptx_tree_distance_methods.py`, `tests/test_ptx_findall_trace.py`, `tests/test_wam_circuit_gates_parity.py`, `tests/test_wam_circuit_contexts_parity.py`, `tests/test_wam_circuit_count_gate_parity.py`, `tests/test_wam_circuit_context_mixing.py`, `tests/test_wam_circuit_grammar_fill.py`, `tests/test_wam_circuit_sense_embeddings.py`, `tests/test_observed_word_sense.py`, `tests/test_masked_sense_mapping.py` |
| JavaScript test suite (1) | `tests/test_wam_circuit_handwired_parity.mjs` |
