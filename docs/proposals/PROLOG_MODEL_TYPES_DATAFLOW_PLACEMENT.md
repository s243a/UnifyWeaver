# Types, Dataflow, and Placement in Prolog Models

**Draft** · 2026-12-13 · Documentation only

## Executive summary

A model author should be able to ask for the exact distance between two
known nodes without choosing a number encoding or a device. The Prolog
rules define the answer. The build selects an implementation that preserves
it. The runner prepares the tree and reuses it across queries.

This proposal follows one value, a hop count, through those three stages.
The CPU example runs today on a draft branch. The declarations and GPU
plan below are proposals.

## Motivation

The merged [model spec](DECLARATIVE_TRAINED_MODELS_PROPOSAL.md)
([#4451](https://github.com/s243a/UnifyWeaver/pull/4451)) separates student, teacher and objective.
The merged [number spec](DECLARATIVE_NUMBER_REPRESENTATION_PROPOSAL.md)
([#4456](https://github.com/s243a/UnifyWeaver/pull/4456)) describes how to encode and decode a value.
An encoding and device alone cannot tell us whether a program encodes
a finished integer or computes directly on encoded depths. To compare the
two fairly we need to see where the arithmetic and the lookups happen.

## Design goals

- Keep one SWI-Prolog reference for all builds, including invalid inputs.
- Make representation and placement explicit choices for each build.
- Let a reviewer trace a hard constraint through every helper a call uses.

## Architecture overview

### Model contract and logical dataflow

Fix one rooted tree with `N` nodes, maximum depth `H` and root depth zero.
The demo handles one pair per call. For a proposed batch of `B` pairs,
preserve input order and return one result per pair. Shapes below
count logical values, independently of storage.

| Value | Shape | Meaning and checks |
| --- | --- | --- |
| Input pair | `[B, 2]` | Two known integer IDs in the same tree snapshot. The demo uses `1..N` and reserves `0` for a missing parent. |
| Lowest common ancestor (LCA) | `[B]` | One node ID per pair, determined by the tree. |
| Depths | `[B, 3]` | Nonnegative edge counts for A, B and their LCA, each in `0..H`. |
| Distance | `[B]` | Exact integer hops in `0..2H`, within the selected grid of `0..999`. |

Resolve the IDs, find their LCA, read the three depths and compute
`D = depth(A) + depth(B) − 2 × depth(LCA)`. The merged
[count-to-dot kernel](https://github.com/s243a/UnifyWeaver/pull/4449) lowers a shared
ancestor count to a dot product. Its independent [SWI counting spec](../../src/unifyweaver/targets/wam_circuit_ancestry.pl)
uses `C − 1` for the LCA depth because the shared ancestor count `C`
includes the root and the LCA itself.

**Proposed notation only.** These facts illustrate a model contract and a
separate build request. No current compiler accepts this interface.

```text
% Model
signature(tree_distance/3, [in(node_id(tree)), in(node_id(tree)), out(hops)]).
requires(tree_distance/3, [single_root(tree), known_ids(tree)]).
% One optional build
representation([depth, hops], residue([7,11,13], check(17), overflow(trap))).
component(tree_rows, read_only(gpu)).
bind(depth/2, gather(tree_rows)).
require_device(distance_batch, gpu).
```

For [learned resolution](EXPECTED_TREE_DISTANCE_PROPOSAL.md), the student
may score candidates from query-time features. The teacher can use
the true home to compute a target distance. Keep both the home and that
distance out of student inputs. A valid code for a guessed pair says nothing
about whether the resolver chose the right node.

### Proposed build plan

The entry point opts into components and bindings per compilation. A
**component** provides the tree snapshot, ID index and tables. A
**binding** tells the target how to implement a goal such as a depth
lookup against that component. An ID need not be a physical row offset.
Loading a registry module alone must never enable a binding for a build.

Choose integer depths and checked scalar arithmetic, or precompute four
cosine–sine pairs per depth and perform the arithmetic on those pairs.
In the phase plan the three gathered depths have shape `[B, 3, 4, 2]` and the
distance code has shape `[B, 4, 2]`.
Both plans must prove the range or reject the input. For this grid the
demo requires `2 × H ≤ 999` before evaluation. That conservative guard
rejects even a chain of depth 500. A check modulus alone cannot prevent
overflow from looking like a valid answer.

Suppose the build requires GPU execution from device input IDs through
decoded results. Try a whole distance implementation first. Reject it if
even a nested LCA helper needs a host lookup. At compile time, try other
bindings or expand the rule into supported ID checks, LCA, gathers,
arithmetic and decode as needed. Keep the requested representation and
check every dependency and transfer again. If no plan qualifies, report
the goal, offending helper and constraint. Never switch to a CPU
helper mid-query.

### Proposed runner

Validate the single root, parent ordering, range and table layout before
serving queries. Build the index and paths once. For the phase plan,
encode each distinct depth once. Offline CPU preparation is allowed. For
the GPU plan, upload the read-only snapshot once, reuse it across
batches and rebuild it when the tree changes. Return results and error
statuses at the declared boundary. Reject unknown IDs before gathering,
report upload failures and propagate `refused(Reason)` on a failed decode.
Zero hops is a valid result for identical nodes, so it cannot signal failure.

## Examples

### Exact distance on CPU

With parent IDs `[0,1,2,2,4]`, nodes 3 and 5 have paths `1→2→3` and
`1→2→4→5`. Their LCA is 2. The integer result is `2 + 3 − 2 × 1 = 3`.

The [CPU prototype](https://github.com/s243a/UnifyWeaver/pull/4466) finds the LCA by comparing
root-first paths. For each data modulus `m` (7, 11, 13) and the check
modulus (17), let `z(d)` be the unit complex pair at angle `2πd/m`.
Multiply `z(2) × z(3) × conjugate(z(1))²` to get `z(3)` in each channel.
Decode the four pairs once to obtain `value(3)`. No scalar distance is
computed before that decode.

As of 2026-12-13, three drafts form a stack. #4466 builds on the
[codec demo #4457](https://github.com/s243a/UnifyWeaver/pull/4457), which builds on the
[PyTorch demo #4452](https://github.com/s243a/UnifyWeaver/pull/4452). #4457 encodes an already computed
integer. #4466 uses its pinned layout and decoder in hand-written Prolog.
The [tests](https://github.com/s243a/UnifyWeaver/blob/83df761593f97d36866553546d358f7eda8900b7/examples/declarative_phase_distance_demo/test_tree_distance_phases.pl)
compare the decoded result to `anc_spec_dist/4` and to integer arithmetic
using the same lookup. All three agreed on 5,039 ordered pairs across
154 small trees and a separate distance-998 case.
No speedup has been measured.

Run all seven tests with SWI-Prolog 9 from the repository root at
[#4466 commit `83df761593f9`](https://github.com/s243a/UnifyWeaver/tree/83df761593f97d36866553546d358f7eda8900b7).
The example is absent from `main`.

```sh
swipl -q -s examples/declarative_phase_distance_demo/test_tree_distance_phases.pl -g run_tests -t halt
```

### What the targets support today

The merged [model status page and centroid tutorial](../DECLARATIVE_MODEL_STATUS.md)
([#4462](https://github.com/s243a/UnifyWeaver/pull/4462)) show the
[ordinary Python example](../../examples/centroid_component_tutorial/centroid_tutorial.pl)
using the [component registry](../../src/unifyweaver/core/component_registry.pl)
to emit a lookup and [`py_binding/5`](../../src/unifyweaver/bindings/python_bindings.pl)
to call it. The tutorial isolates registrations in a fresh SWI process.
The draft PyTorch compiler generates the student and loss from a limited
subset. The generated code consumes frozen scores exported by SWI. The
compiler has no such binding support, device planner or automatic lowering
to #4449.

## Implementation phases and acceptance checklist

1. **CPU reference.** Reproduce the exact cases above, reject ID 0,
   unknown nodes, multiple roots and unsafe ranges, and refuse the
   tested corrupted code.
2. **Build selection.** Compile without, with and without a binding in
   one process. Verify isolation even after a failed build. Reject a
   hidden CPU helper, exercise a legal expansion and diagnose a case
   with no legal plan.
3. **Resident execution.** Verify one upload across repeated batches,
   parity with SWI on new pairs and explicit failures. Check that the
   student receives no truth-derived feature.

### Future benchmark

Hold the tree, ordered pairs, batch sizes, device and exact ID/LCA lookup
fixed. Compare integer arithmetic with phase arithmetic **including the
final decode**. Check answers and refusals before timing. Report table
bytes, preparation, upload, synchronized warm latency, throughput and
end-to-end time including transfers. Report #4449 separately as a full
kernel baseline so a lookup change cannot be credited to the encoding.

## Open questions

- What measurement tolerance should apply to floating phase components
  across devices and dtypes? Decoded hops must still agree exactly.
- Which contracts merit a general type system, and when would scheduling
  across devices justify a general planner?
