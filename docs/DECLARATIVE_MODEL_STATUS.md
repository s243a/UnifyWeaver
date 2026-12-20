# Declarative Model Status

Status checked December 19, 2026, against `main` at `3de6e70`. For the instruction set, runtime backends and Circuit IR tests, see [WAM Circuit IR Implementation Status](WAM_CIRCUIT_STATUS.md).

This page answers three questions: **What can a model author declare in Prolog? What can UnifyWeaver generate from that declaration? Which connections have actually been tested?**

## The layers

- **Prolog specifies the model.** The student defines how to score candidates and which parameters may change. The teacher supplies training targets, and the objective defines what training should minimize. Training changes parameter values, not rule bodies.
- **The compiler executes a supported subset.** The first demo generates PyTorch from the same clauses SWI-Prolog evaluates. Exact Circuit IR kernels are a separate implementation path: having a kernel on `main` does not mean the model compiler can automatically lower arbitrary calls to it. One declared predicate, `tree_distance/3`, now has a specialized PTX lowering that PyTorch and JAX can call as an op (#4498, #4503); no generated model calls it yet, the body-shape classifier (#4515) labels other clause bodies, and slice 2 (#4528) compiles lookups, arithmetic and guards to a row kernel (`near/4` first).
- **A search grammar could propose rule bodies.** [Auto-search-grammar](https://github.com/s243a/auto-search-grammar) is a companion project, not a runtime dependency. Its typed grammar could limit what a search proposes; Prolog defines what an accepted rule means, the compiler checks that it is supported, and training fits its parameters.

## The training round trip in the first demo

This is the synthetic demo merged in [#4452](https://github.com/s243a/UnifyWeaver/pull/4452), not a pipeline through the WAM Circuit runtime. The labels name the Prolog predicates in the example. The dotted path is the resident JAX training loop from [#4487](https://github.com/s243a/UnifyWeaver/pull/4487), merged on Dec 17 and drawn apart because it is a second route, not part of the one-step demo. There, Prolog generates the student, objective and update; a hand-written JAX runner samples batches, computes exact tree distances and calls the generated update. An opt-in cache for those teacher distances is in draft [#4501](https://github.com/s243a/UnifyWeaver/pull/4501).

```mermaid
flowchart TB
    SPEC["Prolog model: candidates/2, student_logit/4, teacher_logit/3, objective/1"]
    SPEC --> REF["SWI-Prolog reference: scores and loss"]
    SPEC --> GEN["Generated PyTorch: student and objective"]
    REF --> CHECK["Compare scores and loss"]
    GEN --> CHECK
    GEN --> STEP["One training step on param/2 values"]
    STEP --> FIT["Write fitted/3 facts"]
    FIT --> RELOAD["Reload the named run in SWI"]
    RELOAD --> CHECK
    SPEC -.-> JAXGEN["#4487: generated JAX student, objective and update"]
    JAXGEN -.-> JAXLOOP["Hand-written JAX runner: samples, exact tree distances, many steps on one device"]
    JAXLOOP -.-> REPLAY["SWI replays the sampled batches: loss, gradient, next parameters"]
    JAXLOOP -.-> FIT
```

Read the clauses pinned to the #4452 head that was merged: [parameters and initial values](https://github.com/s243a/UnifyWeaver/blob/0b1940025890fc13b877a34892ece2281dcf1160/examples/declarative_model_demo/filing_spec.pl#L14-L22), [candidates and frozen experts](https://github.com/s243a/UnifyWeaver/blob/0b1940025890fc13b877a34892ece2281dcf1160/examples/declarative_model_demo/filing_spec.pl#L24-L46), and [student, tree-distance teacher, and KL objective](https://github.com/s243a/UnifyWeaver/blob/0b1940025890fc13b877a34892ece2281dcf1160/examples/declarative_model_demo/filing_spec.pl#L48-L73). The [SWI driver](https://github.com/s243a/UnifyWeaver/blob/0b1940025890fc13b877a34892ece2281dcf1160/examples/declarative_model_demo/demo_main.pl#L58-L79) generates the model and evaluates the fitted run. The teacher targets and frozen expert values come from SWI; training leaves the model clauses and `init/2` facts unchanged.

## From model rules to a runnable program

**What works in the demo:** the entry point loads the model clauses from `filing_spec.pl` and supplies their data predicates from `demo_data.pl`. It compiles the student and objective to `model.py`. SWI evaluates the **whole frozen expert**, including cosine and `clip_log/2`, for each query–candidate pair and writes those inputs and the teacher scores to `data.json`. PyTorch consumes the exported scores; it does not call `content_centroid/2` at runtime. From the repository root, with SWI-Prolog and PyTorch installed:

```bash
python3 examples/declarative_model_demo/run_demo.py --seed 7
```

See the [demo instructions](https://github.com/s243a/UnifyWeaver/blob/0b1940025890fc13b877a34892ece2281dcf1160/examples/declarative_model_demo/README.md#run) and the [SWI entry point and export](https://github.com/s243a/UnifyWeaver/blob/0b1940025890fc13b877a34892ece2281dcf1160/examples/declarative_model_demo/demo_main.pl#L52-L115).

**Proposed extension: optional target bindings.** The ordinary Python target already has a [binding registry and a `py_binding/5` directive](../src/unifyweaver/bindings/python_bindings.pl#L77-L89) for mapping individual predicates to Python functions. Use that pattern for the PyTorch model target, but keep the binding in an optional target-specific module loaded by the entry point. The model rules do not have to import Python themselves. The intended workflow is:

1. Load the model clauses and a Prolog data provider for the SWI reference.
2. Optionally load the PyTorch bindings. In the example, a binding for `content_centroid/2` would take a folder ID and return one vector by gathering from a precomputed table using an explicit ID-to-row mapping. The table can be built in Prolog or elsewhere.
3. Compile the chosen model and run the generated Python with the matching data. To call the binding from generated code, lower the surrounding `log_content/3` rule too, so cosine and `clip_log/2` run on the retrieved tensor. Keep the teacher on the training side and check the generated scores against SWI on the same candidates.

Without a target binding, users can supply the centroid as Prolog facts or compute it with ordinary Prolog rules, then use the existing frozen-expert export. Lowering the averaging rule itself into tensor operations is a separate, deeper option, not a requirement for using the model. A requested binding or rule lowering that the target cannot support should fail explicitly. **The demo does not yet consume Python binding declarations.**

### Tutorial: give the filing model a centroid table

The goal is to change where the contents feature comes from without rewriting the filing rule. Start with the run command above, which uses the Prolog implementation as the reference. Then consider the following **proposed** PyTorch build. The configuration below is a sketch, not an accepted file format or a command you can run today.

**1. Keep the model rule in Prolog.** `log_content(Q, C, L)` gets the bookmark embedding and the candidate folder's centroid, then calculates cosine and applies `clip_log/2`. Keep a working Prolog provider for `content_centroid/2`: it can read facts or average the folder's bookmarks. This is what SWI will use to check either build.

**2. Use a component for the resource, a binding for the call.** A component is a named, configured piece of the build. Here it loads the centroid table and its folder-ID index once. A binding says how a goal in the model uses that component: for one folder ID, return one vector. A folder ID is not necessarily a row number.

```text
# Illustrative build configuration, not a supported API
model: filing_spec.pl
reference_provider: filing_data.pl
target: pytorch
component: folder_centroids
  artifact: centroids and folder-ID index from the same snapshot
  initialize: load once and place on the scoring device
binding: content_centroid/2
  input: folder ID
  output: one centroid vector
  lower to: gather from folder_centroids using the ID index
constraint: student scoring on GPU only
```

The ordinary Python target is the precedent: the [component registry](../src/unifyweaver/core/component_registry.pl#L113-L175) separates reusable types from configured instances, and [`py_binding/5`](../src/unifyweaver/bindings/python_bindings.pl#L77-L89) maps predicate inputs and outputs to a Python call. The PyTorch target does **not** read that registry in the current demo. The proposed entry point should pass its chosen components and bindings to each compile. Importing a module that registers a binding process-wide is not enough to make it opt-in per build.

**3. Let the compiler try the larger piece first.** If the build supplies an implementation for the whole `log_content/3` expert, try it before opening the rule. Suppose it is CPU-only and the build requires GPU-only student scoring. Reject that choice, then try lowering the body: read the bookmark vector, gather the centroid, compute cosine, and apply `clip_log/2` on GPU. If a step is unsupported, try another declared implementation, or lower a Prolog body further if the target supports it. This is backtracking over **build plans**, not over the answers to a running query. A CPU job that builds the table offline is compatible with this example's constraint; a CPU lookup or host round trip during student scoring is not. Check dependencies as well as the top-level binding: even a GPU-labelled expert is ineligible if it calls a CPU helper on each query. If nothing fits, fail the build and explain which goal and constraint blocked it. The existing [PowerShell mode selector](../src/unifyweaver/core/firewall_v2.pl#L293-L327) is a precedent: when Bash is disallowed, it chooses pure PowerShell if available and fails otherwise.

**4. Run the generated model and check the boundary.** In the proposed build, the generated student takes query vectors and candidate IDs and uses the loaded component. SWI still supplies a reference on the same ordered candidates; teacher-only data does not become a student input. Compare the raw cosine, the clipped log score, and the final logit. Include a new query absent from the original frozen-score export: the resident table should still work without recomputing or exporting the whole expert in SWI. Include shuffled, non-contiguous folder IDs and an undefined cosine (for example, a zero centroid from two opposite vectors). Require the same explicit error or fallback on both targets. To test isolation, compile three times in one SWI process. Enable the binding only for the second build. Only that build may emit the lookup. Repeat with a failing second build and check that the third still matches the first. With no binding requested, the working frozen-expert export remains available when the build allows that path.

#### Run the component and binding example today

From the repository root, with SWI-Prolog 9 and Python 3 on PATH, and NumPy installed for that Python:

```bash
python3 examples/centroid_component_tutorial/run.py
```

[The Prolog example](../examples/centroid_component_tutorial/centroid_tutorial.pl)
declares a two-row centroid-table component and uses the existing
`py_binding/5` directive to map `content_centroid/2` to a lookup function.
The driver explicitly asks the component registry to emit that function,
then uses the ordinary Python target to compile the unchanged
`folder_vector/2` rule that calls it. The same rule runs in SWI with a Prolog
provider. [The test runner](../examples/centroid_component_tutorial/run.py)
compares SWI with the generated Python for folder IDs 7 and 42 (stored in
the opposite order), and checks that both reject the same
unknown ID explicitly (SWI reports a missing centroid; Python raises `KeyError`). It prints `PASS` or exits nonzero.

The example uses synthetic vectors. NumPy is imported by the ordinary
Python target’s standard helpers; the centroid lookup itself is a dictionary.
Run the example through `run.py`, which imports the generated file as a
module in the Python runtime package. The generated file is not a standalone
CLI for this tutorial. Each run starts a fresh SWI process so its binding
does not affect other builds.

**Open integration test:** no generated PyTorch student uses this binding
yet. The next test is to generate one, pass it a new query with no exported
expert score, and compare its scores with SWI on the same candidates. This
tutorial also does not test GPU execution or compiler plan selection.

## What works, and how far it goes

| Piece | State | Verified connection and limits |
| --- | --- | --- |
| [Declarative model spec](proposals/DECLARATIVE_TRAINED_MODELS_PROPOSAL.md) ([#4451](https://github.com/s243a/UnifyWeaver/pull/4451)) | **Spec merged** | Declares student, teacher, and objective. One ordered list of unique candidates per query, with exactly one finite score per candidate for each side. Hard restrictions are Boolean masks, not scores. |
| [Prolog → PyTorch → fitted Prolog values](../examples/declarative_model_demo/README.md) ([#4452](https://github.com/s243a/UnifyWeaver/pull/4452)) | **Synthetic demo merged** | Two frozen experts (title and contents), two nonnegative strengths, and a tree-distance teacher. Generates the student and loss from the clauses, takes one optimizer step, and loads the fitted values back into SWI with an explicit run tag. This is a small supported subset, not a general Prolog-to-PyTorch compiler. |
| [Exact ancestry and count-to-dot](https://github.com/s243a/UnifyWeaver/pull/4449) | **Kernel merged** | The [known-ID benchmark](../benchmarks/wam_circuit_ancestry_kernel.md) uses synthetic forests. The lowering checks shared-ancestor counts and tree distance against the Prolog spec. The training demo reuses the counting spec as a teacher; this does not mean it runs the lowered Circuit IR kernel inside PyTorch. |
| [Soft ancestry resolver](../benchmarks/soft_ancestry_resolver.md) ([#4458](https://github.com/s243a/UnifyWeaver/pull/4458)) | **Separate synthetic benchmark merged** | Procrustes and dot products score the keys; ancestor rows stay exact. Checked the expected-hop identity and the forced one-hot case against the exact kernel. This is not yet a model-compiler integration or a result on real bookmarks. The related sizing and reduced-basis notes are merged in [`MINIMAL_TRANSFORMATION_PROJECTION.md`](proposals/MINIMAL_TRANSFORMATION_PROJECTION.md) ([#4459](https://github.com/s243a/UnifyWeaver/pull/4459)). |
| [Number representation declarations](proposals/DECLARATIVE_NUMBER_REPRESENTATION_PROPOSAL.md) ([#4456](https://github.com/s243a/UnifyWeaver/pull/4456)) and [generated codec](../examples/declarative_number_codec_demo/README.md) ([#4457](https://github.com/s243a/UnifyWeaver/pull/4457)) | **Spec merged; synthetic codec demo merged** | Tree distance is a teacher value. The generated Python codec is checked against SWI for integers 0–999 using residues 7, 11, 13 and check modulus 17, and refuses invalid codes. Before merge, three generator gaps were closed with parity tests: malformed pairs are refused as in SWI, rational policy values are written as Python numbers, and one-component layouts decode their own codes. Training with phase outputs is not part of this demo. |
| [Count → residue arithmetic → distance (proposal #4467)](proposals/PROLOG_MODEL_TYPES_DATAFLOW_PLACEMENT.md) | **Synthetic example merged: CPU ([#4466](https://github.com/s243a/UnifyWeaver/pull/4466), [#4468](https://github.com/s243a/UnifyWeaver/pull/4468)) and resident JAX ([#4469](https://github.com/s243a/UnifyWeaver/pull/4469), [#4470](https://github.com/s243a/UnifyWeaver/pull/4470))** | For known IDs in one rooted tree, the [example](../examples/declarative_phase_distance_demo/README.md) combines precomputed depth phases and decodes once; results match the SWI counting spec. The JAX version keeps the tables on the device and checks raw phase outputs against SWI's encoding before decoding. The JAX code is hand-written for one fixed plan; the model compiler does not generate it. Runtime details are in [WAM Circuit Status](WAM_CIRCUIT_STATUS.md#resident-tree-distance-synthetic-examples-not-circuit-ir). |
| [GPU tree-distance cost model](proposals/GPU_TREE_DISTANCE_COST_MODEL.md) ([#4475](https://github.com/s243a/UnifyWeaver/pull/4475)) | **Benchmark merged** | Measured crossovers between SWI, JAX on the CPU and JAX on one GPU, with a cost model fitted to those same runs. It describes one machine; it is not a placement rule the compiler applies. |
| Resident training loop: [proposal](proposals/RESIDENT_TRAINING_LOOP_PROPOSAL.md) ([#4474](https://github.com/s243a/UnifyWeaver/pull/4474)), [implementation](../examples/declarative_model_demo/README.md#resident-training-loop-jax) ([#4487](https://github.com/s243a/UnifyWeaver/pull/4487)) | **Proposal and synthetic implementation merged; distance cache in draft [#4501](https://github.com/s243a/UnifyWeaver/pull/4501)** | Adds `optimizer/2` and `batch/1` to the spec. Prolog generates the JAX student, objective and update; a hand-written JAX runner samples batches, computes exact tree distances for the teacher and runs the generated update, all on one device. On a 15-folder fixture, the GPU run matches a separate CPU float64 run step for step, and SWI replays all 200 sampled batches (loss within 3.3e-16). The PR's own list of open items includes a fixture whose optimum lies on the `nonneg` boundary, a float32 tolerance, parsing the proposal's run-request terms, and an SWI oracle for the large fixture. Draft #4501 adds an opt-in int16 table of teacher distances, built once on the CPU or inside the training chunk on the GPU; recomputing every step stays the default. |
| Embedding-model student: [predicates](proposals/EMBEDDING_STUDENT_PREDICATES_PROPOSAL.md) and [mixing-layer sweep](../prototypes/embedding_student_sweep/README.md) ([#4478](https://github.com/s243a/UnifyWeaver/pull/4478)); frozen input encoders ([#4513](https://github.com/s243a/UnifyWeaver/pull/4513)) | **Proposal and CPU prototype merged** | A top-k mixing layer on WordNet nouns with public MiniLM vectors. The split used to choose learning rate and epoch is a validation split, not held-out. Separate test results for the no-penalty runs, from the frozen baseline to 64 heads: KL 2.239 → 1.498, mean hops 3.53 → 2.83, exact top-1 34.34% → 34.08%. So the student agrees better with the teacher and its misses are nearer, but exact filing does not improve. The 1,024-head arm gets lower KL but drops to 30.31% top-1. The prototype's proposed built-ins add sigmoid gates, GELU, SwiGLU, RMSNorm and LayerNorm, checked against SWI on a small fixture; nothing in `src/` changes. The JAX is hand-written: no code is generated from these specs, and the sweep itself was not compared with SWI. The same sweep README records later runs (a top-N margin loss and hop and Laplacian re-rankers), summarised in [`TREE_RERANKER_THEORY_AND_RESULTS.md`](design/TREE_RERANKER_THEORY_AND_RESULTS.md). #4513 compares frozen input encoders: on a previously unused split of the same WordNet corpus, with selection by held-out hit@10, test hit@10 was e5-base 0.792, nomic 0.768, e5-small 0.750 and MiniLM 0.696, so e5-base-v2 is now the default frozen input for this WordNet experiment, not yet for bookmark filing. |
| [Qwen coder encoder for the filing student](proposals/QWEN_CODER_ENCODER_STUDENT_PROPOSAL.md) ([#4485](https://github.com/s243a/UnifyWeaver/pull/4485)) | **Proposal merged; harness in draft PR [#4486](https://github.com/s243a/UnifyWeaver/pull/4486); [memory notes](design/QWEN_0_5B_LOCAL_GPU_MEMORY.md) merged ([#4489](https://github.com/s243a/UnifyWeaver/pull/4489))** | The proposal's pooling addendum compares fixed poolers (last token, masked mean, position-weighted mean) outside phase 1, then a learned pooler, with gradual unfreezing as a separate experiment. The draft harness implements phases 1–5 and a fixed-pooler comparison; its tests use tiny random models on CPU. A local GPU run of the fixed-pooler comparison (frozen Qwen fp16, synthetic data) put masked mean and position-weighted mean close together, both ahead of last token on validation KL. The memory notes measure Qwen2.5-Coder-0.5B on a 6 GB card with synthetic text: the fp16 forward check passes, and fp16 LoRA (r16) peaks at 1.9–4.3 GiB up to about 1,000 tokens per step without checkpointing; 4-bit QLoRA saved nothing at this size. **No result on real filing data yet.** |
| [Tree-distance potentials](proposals/TREE_DISTANCE_POTENTIALS.md) ([#4471](https://github.com/s243a/UnifyWeaver/pull/4471); [prototypes](../prototypes/tree_distance_potentials/README.md) [#4472](https://github.com/s243a/UnifyWeaver/pull/4472) and [#4473](https://github.com/s243a/UnifyWeaver/pull/4473), landed through [#4496](https://github.com/s243a/UnifyWeaver/pull/4496)) | **Proposal and prototypes merged** | Relates tree distance to Laplacian potentials and effective resistance, with JAX solves and lookup timings. On trees, resistance equals hop count; on DAGs it is a different distance, not a cheaper version of the common-ancestor distance. |
| `tree_distance/3` as a GPU op: [proposal](proposals/PTX_PREDICATES_PROPOSAL.md) ([#4495](https://github.com/s243a/UnifyWeaver/pull/4495)), [PyTorch op](../examples/ptx_tree_distance/README.md) ([#4498](https://github.com/s243a/UnifyWeaver/pull/4498)), [methods addendum](proposals/PTX_PREDICATES_METHODS_ADDENDUM.md) ([#4499](https://github.com/s243a/UnifyWeaver/pull/4499)), JAX op ([#4503](https://github.com/s243a/UnifyWeaver/pull/4503)), `bsearch` lowering ([#4504](https://github.com/s243a/UnifyWeaver/pull/4504)) | **Synthetic implementation merged; opt-in** | Declared in Prolog with `ptx_predicate/2`, `params(frozen)` and `gradient(stop)`, with specialized PTX lowerings (one row kernel each, not generated from its clauses) that PyTorch and JAX call on their own memory and stream. Unknown IDs come back as per-row `bad` codes, the same codes as the SWI definition's wrapper. Matches SWI on every ordered pair of four synthetic test trees. This is the teacher's distance, so a resident loop could call it on the device; neither the demo nor the resident loop does yet. Learnable parameters and backward rules are refused by name. See [WAM Circuit IR status](WAM_CIRCUIT_STATUS.md#ptx-predicates-prolog-predicates-as-gpu-ops) for timings. |
| Other predicate bodies on the GPU: [design note](proposals/PTX_PREDICATE_BODIES.md) ([#4512](https://github.com/s243a/UnifyWeaver/pull/4512)), body-shape classifier ([#4515](https://github.com/s243a/UnifyWeaver/pull/4515)), [graph distance predicates](proposals/GRAPH_DISTANCE_PREDICATES.md) ([#4505](https://github.com/s243a/UnifyWeaver/pull/4505)) | **Design notes merged; classifier merged; slice 2 lowers S1–S3 rows ([#4528](https://github.com/s243a/UnifyWeaver/pull/4528))** | `ptx_body_shape/3` labels each clause of a predicate, and of what it calls, with one of six body shapes, or names the first goal that has none and the fallback tier. Slice 2 runs the listed load checks on the loaded facts, then compiles fact lookups, arithmetic, comparisons and guards to a row kernel; S4 recursion and S5 aggregates come next. The catalogue lists which graph distances exist and proposes resistance distance, leaky potentials and absorption probabilities as predicates. |
| Grammar-constrained search over Prolog models | **Design note** | Start with clause bodies the compiler already supports. Distinguish logits, shares over a named candidate set, membership scores, and Boolean masks. Keep runtime checks for one finite score per candidate; typed grammar productions alone do not guarantee it. |

Nothing on this page is yet an end-to-end result on real bookmark-filing data. Every result above uses synthetic data or public data (WordNet with MiniLM vectors in #4478, and with other public frozen encoders in #4513).

## Where the pieces meet

The [expected-tree-distance proposal](proposals/EXPECTED_TREE_DISTANCE_PROPOSAL.md) is the bridge: the learned part supplies a distribution over candidate nodes, and the exact part supplies the costs of wrong choices. The generated training demo minimizes **KL to a softened teacher distribution**. **Minimizing expected hops directly** is a different objective; do not use one as evidence for the other.

The [tree-distance phase example](../examples/declarative_phase_distance_demo/README.md) checks the tree and range before phase arithmetic and rejects unknown IDs. A future learned resolver must report uncertainty separately. A valid distance code cannot certify that the resolver picked the right node.

For public background, see the [expected-tree-distance proposal](proposals/EXPECTED_TREE_DISTANCE_PROPOSAL.md) and the [known-ID ancestry benchmark](../benchmarks/wam_circuit_ancestry_kernel.md). Keep WAM instruction coverage in the [Circuit IR status](WAM_CIRCUIT_STATUS.md).
