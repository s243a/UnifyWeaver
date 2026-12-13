# WAM Circuit IR Implementation Status & Checklist

Status baseline: `main` at [`ca386c7`](https://github.com/s243a/UnifyWeaver/commit/ca386c78756d91d9925ece507d58c04d71d450d0) (the #4442 status refresh). Includes the merged exact-ancestry work in #4445, #4446, and #4449.

This document is the single source of truth for what has been implemented, tested, and verified for the `wam_circuit` target and its companion research tracks. Update the checkboxes and matrices here in any PR that changes Circuit IR capabilities.

For the Prolog model specification, generated training demos, and how they connect to these kernels, see [Declarative Model Status](DECLARATIVE_MODEL_STATUS.md).

Design and theory live in the four proposal documents:
- Core IR, WAM lowering, chunking, and backends: [docs/proposals/WAM_CIRCUIT_IR_PROPOSAL.md](proposals/WAM_CIRCUIT_IR_PROPOSAL.md)
- Quantization-resistant phase number layouts: [docs/proposals/WAM_CIRCUIT_NUMBERS_PROPOSAL.md](proposals/WAM_CIRCUIT_NUMBERS_PROPOSAL.md)
- Hybrid text/JSON encoder (ModernBERT / Qwen): [docs/proposals/WAM_CIRCUIT_ENCODER_PROPOSAL.md](proposals/WAM_CIRCUIT_ENCODER_PROPOSAL.md)
- Composable multi-step execution (fusion, superscalar, shortcuts): [docs/proposals/WAM_CIRCUIT_COMPOSITION_PROPOSAL.md](proposals/WAM_CIRCUIT_COMPOSITION_PROPOSAL.md)

---

## Progress Flow Diagram

This chart groups milestones and follow-up work. See [Execution dependencies](#execution-dependencies) for what each evaluator consumes.

**Already on `main`:** the Prolog reference evaluator plus NumPy, Handwired JS, and JAX backends. NumPy, Handwired JS, and JAX have exact parity on the tested fixtures through M2b/M2c (#4439). The whole-circuit CPU JAX benchmark is also complete (#4443); parallel JAX scheduling and GPU measurements are separate work.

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

        NP --> PARITY
        HW --> PARITY
        JAX --> PARITY
        JAX --> JAX2
    end

    subgraph Numbers["Phase Numbers (A14)"]
        NUM0["Numbers Proposal (#4417,#4418)"]:::done
        NUM1["Rotating Counter (#4422)"]:::done
        NUM2["1-Layer MLP Cleanup (#4429)"]:::done
        NUM3["Phase Mode + Noise Sweep"]:::research

        NUM0 --> NUM1 --> NUM2 --> NUM3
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
        ANC3["Learned Key Resolution: Separate Evaluation"]:::research

        ANC0 --> ANC1
        ANC0 --> ANC2
        ANC0 --> ANC3
    end
    CMP0 --> ANC0

    subgraph Encoder["Hybrid Encoder"]
        ENC0["Encoder Proposal (#4412)"]:::done
        ENC1["Phase 0: Qwen vs ModernBERT"]:::research
        ENC2["Phase 1: Span Distillation"]:::research
        ENC3["Phase 2-3: Anchored Loop"]:::research

        ENC0 --> ENC1 --> ENC2 --> ENC3
    end
```

Legend: green = merged on `main`, amber = open draft PR, indigo = next up, gray = planned research track.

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
```

Backend parity tests compare results across these paths. They are checks, not stages of execution.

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
- [ ] **Additional backends (PyTorch / ONNX)** — paused until core WAM and forward-pass capacity benchmarks mature

### Phase Number Representation (A14)
- [x] **Design & sizing rules** (`#4417`, `#4418`): half-turn order hint, wrap vs. trap per value class, coprime residues vs. conditioned digit phases, check-modulus guarantee (`7, 11, 13 + 17`), `L`-driven sizing
- [x] **First slice — standalone rotating-counter benchmark** (`#4422`, `prototypes/wam_circuit_numbers/`, `tests/test_wam_circuit_numbers_rotating_counter.py`)
- [x] **Second slice — 1-layer ReLU MLP soft cleanup** (`#4429`): matches hard-snap baseline across fp16/bf16/int8 (does not improve on it); checked residues `7, 11, 13 + 17` stay clean without cleanup; exact host check remains mandatory for bound crossings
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
- [ ] **Learned key resolution integrated with the ancestry kernel**, evaluated separately from known-ID lookup.
- [ ] **Slice 3 — Filing-graph 24-stage routing benchmark** (S1 alone vs. hierarchy-only vs. hierarchy + learned geometric edges)
- [ ] **Slice 4 — Exact-guarded learned scheduling (2.2a), full-state shortcuts (2.2b), and DEER (2.3)**

### Hybrid Text/JSON Encoder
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
| Python backend interface, NumPy & JAX evaluators (`jax_circuit_jit`) | `src/unifyweaver/targets/wam_circuit_py/` |
| Handwired-compatible JS emitter & evaluator | `src/unifyweaver/targets/wam_circuit_handwired/` |
| Rotating-counter & MLP-cleanup phase-number prototype | `prototypes/wam_circuit_numbers/` |
| Prolog test suites (10) | `tests/test_wam_circuit_ir.pl`, `tests/test_wam_circuit_target.pl`, `tests/test_wam_circuit_registry_dispatch.pl`, `tests/test_wam_circuit_json.pl`, `tests/test_wam_circuit_step.pl`, `tests/test_wam_circuit_control.pl`, `tests/test_wam_circuit_compound.pl`, `tests/test_wam_circuit_bundle.pl`, `tests/test_wam_circuit_capacity.pl`, `tests/test_wam_circuit_ancestry.pl` |
| Python test suites (9) | `tests/test_wam_circuit_numpy_parity.py`, `tests/test_wam_circuit_numpy_step_parity.py`, `tests/test_wam_circuit_numbers_rotating_counter.py`, `tests/test_wam_circuit_numbers_mlp_cleanup.py`, `tests/test_wam_circuit_jax_parity.py`, `tests/test_wam_circuit_jax_temp_sweep.py`, `tests/test_wam_circuit_jax_multistep_sweep.py`, `tests/test_wam_circuit_capacity_backends.py`, `tests/test_wam_circuit_jax_circuit_jit.py` |
| JavaScript test suite (1) | `tests/test_wam_circuit_handwired_parity.mjs` |
