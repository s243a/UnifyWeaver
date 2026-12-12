# Declarative Model Status

Status checked December 12, 2026. For the instruction set, runtime backends and Circuit IR tests, see [WAM Circuit IR Implementation Status](WAM_CIRCUIT_STATUS.md).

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

Read the pinned clauses: [parameters and initial values](https://github.com/s243a/UnifyWeaver/blob/0b1940025890fc13b877a34892ece2281dcf1160/examples/declarative_model_demo/filing_spec.pl#L14-L22), [candidates and frozen experts](https://github.com/s243a/UnifyWeaver/blob/0b1940025890fc13b877a34892ece2281dcf1160/examples/declarative_model_demo/filing_spec.pl#L24-L46), and [student, tree-distance teacher, and KL objective](https://github.com/s243a/UnifyWeaver/blob/0b1940025890fc13b877a34892ece2281dcf1160/examples/declarative_model_demo/filing_spec.pl#L48-L73). The [SWI driver](https://github.com/s243a/UnifyWeaver/blob/0b1940025890fc13b877a34892ece2281dcf1160/examples/declarative_model_demo/demo_main.pl#L58-L79) generates the model and evaluates the fitted run. The teacher targets and frozen expert values come from SWI; training leaves the model clauses and `init/2` facts unchanged.

## What works, and how far it goes

| Piece | State | Verified connection and limits |
| --- | --- | --- |
| [Declarative model spec](proposals/DECLARATIVE_TRAINED_MODELS_PROPOSAL.md) ([#4451](https://github.com/s243a/UnifyWeaver/pull/4451)) | **Spec merged** | Declares student, teacher, and objective. One ordered list of unique candidates per query, with exactly one finite score per candidate for each side. Hard restrictions are Boolean masks, not scores. |
| [Prolog → PyTorch → fitted Prolog values](https://github.com/s243a/UnifyWeaver/pull/4452) | **Synthetic demo in draft PR** | Two frozen experts (title and contents), two nonnegative strengths, and a tree-distance teacher. Generates the student and loss from the clauses, takes one optimizer step, and loads the fitted values back into SWI with an explicit run tag. This is a small supported subset, not a general Prolog-to-PyTorch compiler. |
| [Exact ancestry and count-to-dot](https://github.com/s243a/UnifyWeaver/pull/4449) | **Kernel merged** | The [known-ID benchmark](../benchmarks/wam_circuit_ancestry_kernel.md) uses synthetic forests. The lowering checks shared-ancestor counts and tree distance against the Prolog spec. The training demo reuses the counting spec as a teacher; this does not mean it runs the lowered Circuit IR kernel inside PyTorch. |
| [Soft ancestry resolver](https://github.com/s243a/UnifyWeaver/pull/4458) | **Separate synthetic benchmark in draft PR** | Procrustes and dot products score the keys; ancestor rows stay exact. Checked the expected-hop identity and the forced one-hot case against the exact kernel. This is not yet a model-compiler integration or a result on real bookmarks. |
| [Number representation declarations](https://github.com/s243a/UnifyWeaver/pull/4456) and [generated codec](https://github.com/s243a/UnifyWeaver/pull/4457) | **Draft spec and stacked synthetic demo** | Tree distance is a teacher value. The generated codec is checked against SWI for integers 0–999 using residues 7, 11, 13 and check modulus 17. It can refuse invalid codes. Arithmetic on encoded values and training with phase outputs are not part of this demo. |
| Count → residue arithmetic → distance | **Proposed integration** | Start with known node IDs in a single tree, count distinct ancestors, prove the range, and encode by lookup. Compute the distance in residue form, decode once, and compare to SWI. A valid residue code does not certify that a learned resolver chose the right input node. |
| [Grammar-constrained search over Prolog models](https://app.notion.com/p/43444cf4009181c2bc9edc29df6524ed) | **Design note** | Start with clause bodies the compiler already supports. Distinguish logits, shares over a named candidate set, membership scores, and Boolean masks. Keep runtime checks for one finite score per candidate; typed grammar productions alone do not guarantee it. |

## Where the pieces meet

The [expected-tree-distance proposal](proposals/EXPECTED_TREE_DISTANCE_PROPOSAL.md) is the bridge: the learned part supplies a distribution over candidate nodes, and the exact part supplies the costs of wrong choices. The generated training demo minimizes **KL to a softened teacher distribution**. **Minimizing expected hops directly** is a different objective; do not use one as evidence for the other.

For the next count-to-residue check, keep the learned resolver outside the exact test. Reject unknown IDs and cross-tree input in the single-tree demo, and compute bounds from the supported tree before running the encoded arithmetic. Add resolver uncertainty as a separate output later, rather than treating averaged phase codes as exact integer counts.

For background and experiment design, see [Soft and exact ancestry](https://app.notion.com/p/43444cf40091812fbd13faf42a53f2c7) and [Counts and residue arithmetic](https://app.notion.com/p/43444cf40091814c9e36d88be827dea8). Keep this page focused on integration status; keep WAM instruction coverage in the [Circuit IR status](WAM_CIRCUIT_STATUS.md).
