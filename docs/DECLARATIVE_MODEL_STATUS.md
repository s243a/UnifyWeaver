# Declarative Model Status

Status checked December 13, 2026. For the instruction set, runtime backends and Circuit IR tests, see [WAM Circuit IR Implementation Status](WAM_CIRCUIT_STATUS.md).

This page answers three questions: **What can a model author declare in Prolog? What can UnifyWeaver generate from that declaration? Which connections have actually been tested?**

## The layers

- **Prolog specifies the model.** The student defines how to score candidates and which parameters may change. The teacher supplies training targets, and the objective defines what training should minimize. Training changes parameter values, not rule bodies.
- **The compiler executes a supported subset.** The first demo generates PyTorch from the same clauses SWI-Prolog evaluates. Exact Circuit IR kernels are a separate implementation path: having a kernel on `main` does not mean the model compiler can automatically lower arbitrary calls to it.
- **A search grammar could propose rule bodies.** [Auto-search-grammar](https://github.com/s243a/auto-search-grammar) is a companion project, not a runtime dependency. Its typed grammar could limit what a search proposes; Prolog defines what an accepted rule means, the compiler checks that it is supported, and training fits its parameters.

## The training round trip in the first demo

This is the synthetic demo in draft [#4452](https://github.com/s243a/UnifyWeaver/pull/4452), not a pipeline through the WAM Circuit runtime. The labels name the Prolog predicates in the example.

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
```

Read the clauses pinned to the unmerged #4452 demo: [parameters and initial values](https://github.com/s243a/UnifyWeaver/blob/0b1940025890fc13b877a34892ece2281dcf1160/examples/declarative_model_demo/filing_spec.pl#L14-L22), [candidates and frozen experts](https://github.com/s243a/UnifyWeaver/blob/0b1940025890fc13b877a34892ece2281dcf1160/examples/declarative_model_demo/filing_spec.pl#L24-L46), and [student, tree-distance teacher, and KL objective](https://github.com/s243a/UnifyWeaver/blob/0b1940025890fc13b877a34892ece2281dcf1160/examples/declarative_model_demo/filing_spec.pl#L48-L73). The [SWI driver](https://github.com/s243a/UnifyWeaver/blob/0b1940025890fc13b877a34892ece2281dcf1160/examples/declarative_model_demo/demo_main.pl#L58-L79) generates the model and evaluates the fitted run. The teacher targets and frozen expert values come from SWI; training leaves the model clauses and `init/2` facts unchanged.

## From model rules to a runnable program

**What works in the draft demo:** the entry point loads the model clauses from `filing_spec.pl` and supplies their data predicates from `demo_data.pl`. It compiles the student and objective to `model.py`. SWI evaluates the **whole frozen expert**, including cosine and `clip_log/2`, for each query–candidate pair and writes those inputs and the teacher scores to `data.json`. PyTorch consumes the exported scores; it does not call `content_centroid/2` at runtime. From the root of a checkout of #4452 with SWI-Prolog and PyTorch installed:

```bash
python3 examples/declarative_model_demo/run_demo.py --seed 7
```

See the [demo instructions](https://github.com/s243a/UnifyWeaver/blob/0b1940025890fc13b877a34892ece2281dcf1160/examples/declarative_model_demo/README.md#run) and the [SWI entry point and export](https://github.com/s243a/UnifyWeaver/blob/0b1940025890fc13b877a34892ece2281dcf1160/examples/declarative_model_demo/demo_main.pl#L52-L115).

**Proposed extension: optional target bindings.** The ordinary Python target already has a [binding registry and a `py_binding/5` directive](../src/unifyweaver/bindings/python_bindings.pl#L77-L89) for mapping individual predicates to Python functions. Use that pattern for the PyTorch model target, but keep the binding in an optional target-specific module loaded by the entry point. The model rules do not have to import Python themselves. The intended workflow is:

1. Load the model clauses and a Prolog data provider for the SWI reference.
2. Optionally load the PyTorch bindings. In the example, a binding for `content_centroid/2` would take a folder ID and return one vector by gathering from a precomputed table using an explicit ID-to-row mapping. The table can be built in Prolog or elsewhere.
3. Compile the chosen model and run the generated Python with the matching data. To call the binding from generated code, lower the surrounding `log_content/3` rule too, so cosine and `clip_log/2` run on the retrieved tensor. Keep the teacher on the training side and check the generated scores against SWI on the same candidates.

Without a target binding, users can supply the centroid as Prolog facts or compute it with ordinary Prolog rules, then use the existing frozen-expert export. Lowering the averaging rule itself into tensor operations is a separate, deeper option, not a requirement for using the model. A requested binding or rule lowering that the target cannot support should fail explicitly. **The draft demo does not yet consume Python binding declarations.**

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
| [Prolog → PyTorch → fitted Prolog values](https://github.com/s243a/UnifyWeaver/pull/4452) | **Synthetic demo in draft PR** | Two frozen experts (title and contents), two nonnegative strengths, and a tree-distance teacher. Generates the student and loss from the clauses, takes one optimizer step, and loads the fitted values back into SWI with an explicit run tag. This is a small supported subset, not a general Prolog-to-PyTorch compiler. |
| [Exact ancestry and count-to-dot](https://github.com/s243a/UnifyWeaver/pull/4449) | **Kernel merged** | The [known-ID benchmark](../benchmarks/wam_circuit_ancestry_kernel.md) uses synthetic forests. The lowering checks shared-ancestor counts and tree distance against the Prolog spec. The training demo reuses the counting spec as a teacher; this does not mean it runs the lowered Circuit IR kernel inside PyTorch. |
| [Soft ancestry resolver](https://github.com/s243a/UnifyWeaver/pull/4458) | **Separate synthetic benchmark in draft PR** | Procrustes and dot products score the keys; ancestor rows stay exact. Checked the expected-hop identity and the forced one-hot case against the exact kernel. This is not yet a model-compiler integration or a result on real bookmarks. |
| [Number representation declarations](https://github.com/s243a/UnifyWeaver/pull/4456) and [generated codec](https://github.com/s243a/UnifyWeaver/pull/4457) | **Spec merged; synthetic demo in draft PR** | Tree distance is a teacher value. The generated codec is checked against SWI for integers 0–999 using residues 7, 11, 13 and check modulus 17. It can refuse invalid codes. Arithmetic on encoded values and training with phase outputs are not part of this demo. |
| [Count → residue arithmetic → distance (proposal #4467)](proposals/PROLOG_MODEL_TYPES_DATAFLOW_PLACEMENT.md) | **CPU demo in draft [#4466](https://github.com/s243a/UnifyWeaver/pull/4466)** | For two known IDs in one rooted tree, the demo combines precomputed depth phases and decodes once. The result matched the SWI counting spec and integer arithmetic using the same lookup. GPU placement and performance comparisons remain proposed. |
| Grammar-constrained search over Prolog models | **Design note** | Start with clause bodies the compiler already supports. Distinguish logits, shares over a named candidate set, membership scores, and Boolean masks. Keep runtime checks for one finite score per candidate; typed grammar productions alone do not guarantee it. |

## Where the pieces meet

The [expected-tree-distance proposal](proposals/EXPECTED_TREE_DISTANCE_PROPOSAL.md) is the bridge: the learned part supplies a distribution over candidate nodes, and the exact part supplies the costs of wrong choices. The generated training demo minimizes **KL to a softened teacher distribution**. **Minimizing expected hops directly** is a different objective; do not use one as evidence for the other.

The [pinned CPU example](https://github.com/s243a/UnifyWeaver/blob/83df761593f97d36866553546d358f7eda8900b7/examples/declarative_phase_distance_demo/README.md) checks the tree and range before phase arithmetic and rejects unknown IDs. A future learned resolver must report uncertainty separately. A valid distance code cannot certify that the resolver picked the right node.

For public background, see the [expected-tree-distance proposal](proposals/EXPECTED_TREE_DISTANCE_PROPOSAL.md) and the [known-ID ancestry benchmark](../benchmarks/wam_circuit_ancestry_kernel.md). Keep WAM instruction coverage in the [Circuit IR status](WAM_CIRCUIT_STATUS.md).
