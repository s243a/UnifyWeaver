# Types, Dataflow, and Placement in Prolog Models

**Draft** · 2026-12-13 · Documentation only

## Executive summary

A model author should be able to ask for the exact distance between two
known nodes without choosing a number encoding or a device. The Prolog
rules define the answer. The build selects an implementation that preserves
it. The runner prepares the tree and reuses it across queries.

This proposal follows one value, a hop count, through those three stages.
The CPU example runs on a draft branch. The model interfaces, build
selection and GPU execution described here are proposals.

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

#### Proposed interfaces for a fixed tree

The tree snapshot is implicit in these interfaces. The exact calculation
takes two known IDs and has no student or teacher input.

- `depth(+Id, -D)` returns the number of edges from the root to a known
  node. The distance rule calls `depth/2` for A, B and their LCA.
- `tree_distance(+A, +B, -D)` returns one integer of class `dist`.
- `distance_batch(+Pairs, -Results)` applies `tree_distance/3` to each
  row of `[B, 2]`. Each output slot holds the corresponding distance or
  an explicit error. A device constraint on `distance_batch/2` covers
  the entire operation.

The [type specification](../design/TYPE_SYSTEM_SPEC.md) already uses
`uw_type(Pred/Arity, ArgumentIndex, Type)`. For example,
`uw_type(depth/2, 1, integer).` and `uw_type(tree_distance/3, 3, integer).`
describe an ID and a result at the primitive level. The proposed model
contract adds argument roles, membership in one tree, ranges and batch shapes
above those annotations. An integer type alone cannot establish any of
those invariants.

### Proposed build plan

#### Choose how to carry the numbers

Compare checked scalar integers with the phase build below. This sketch
uses the declaration forms from #4456. The `dist` facts match the
[pinned codec declaration](https://github.com/s243a/UnifyWeaver/blob/83df761593f97d36866553546d358f7eda8900b7/examples/declarative_number_codec_demo/codec_spec.pl).
Only the `depth` class is new. The sketch illustrates a **proposed
build**. The PyTorch demo cannot consume it.

```prolog
% Existing dist class and proposed depth class
number_class(dist,  grid(0, 999)).
number_class(depth, grid(0, 499)).

number_repr(dist,  phase([layout(residue), moduli([7, 11, 13]),
                          check_moduli(1), overflow(trap)])).
number_repr(depth, phase([layout(residue), moduli([7, 11, 13]),
                          check_moduli(1), overflow(trap)])).

pinned_layout(dist,  residue([7, 11, 13], [17])).
pinned_layout(depth, residue([7, 11, 13], [17])).

decode_policy(dist,  [snap_margin(0.125), min_radius(0.5)]).
decode_policy(depth, [snap_margin(0.125), min_radius(0.5)]).
```

`check_moduli(1)` requests one check modulus. The pinned list `[17]`
selects it. Both grids start at zero and use the same ordered periods,
so each depth code has the same phases as the corresponding `dist` code.
The [#4466 implementation](https://github.com/s243a/UnifyWeaver/blob/83df761593f97d36866553546d358f7eda8900b7/examples/declarative_phase_distance_demo/tree_distance_phases.pl)
encodes depths using `dist` and decodes only the final distance.
The proposed `depth` class includes its own policy as #4456 requires,
even though this calculation never decodes a depth.

Require `2 × H ≤ 999` before evaluating either arm. Thus `H ≤ 499`
and this example can return at most 998 hops. The conservative guard
rejects even a chain of depth 500. Reject out-of-grid values on encode.
A check modulus alone cannot prevent overflow from looking valid.
The phase plan gathers three depth codes of four cosine–sine pairs each,
giving `[B, 3, 4, 2]` as input to the arithmetic and `[B, 4, 2]` as output.

#### Choose the implementation and placement

- **Resource.** Reuse [`declare_component/4`](../../src/unifyweaver/core/component_registry.pl)
  to name a configured instance of a registered type. The proposed
  `tree_rows` instance owns the read-only tree tables and ID index.
- **Call.** The [binding registry](../../src/unifyweaver/core/binding_registry.pl)
  stores mappings via `declare_binding/6` and exposes them through
  `binding(Target, Pred, TargetName, Inputs, Outputs, Options)`. A proposed
  mapping for `depth/2` would translate a known node ID to a row and
  gather its depth from `tree_rows` in the selected representation.
- **Plan.** The proposed entry point explicitly selects components and
  bindings per build. Loading a module must not opt other builds into
  its bindings. A planner above both registries would enforce placement
  across the dependencies of `distance_batch/2`.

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

### Exact distance on CPU — built and tested in draft #4466

With parent IDs `[0,1,2,2,4]`, nodes 3 and 5 have paths `1→2→3` and
`1→2→4→5`. Their LCA is 2. The integer result is `2 + 3 − 2 × 1 = 3`.

The [CPU prototype](https://github.com/s243a/UnifyWeaver/pull/4466) finds the LCA by comparing
root-first paths. For each data modulus `m` (7, 11, 13) and the check
modulus (17), let `z(d)` be the unit complex pair at angle `2πd/m`.
Multiply `z(2) × z(3) × conjugate(z(1))²` to get `z(3)` in each channel.
Decode the four pairs once to obtain `value(3)`. No scalar distance is
computed before that decode.

The [WAM Circuit numbers proposal](WAM_CIRCUIT_NUMBERS_PROPOSAL.md#operations)
explains why complex multiplication adds phases modulo each period and
why repeated FP32 rotations can accumulate rounding error. Exactness here
means agreement on decoded hops. The [decoder](https://github.com/s243a/UnifyWeaver/blob/83df761593f97d36866553546d358f7eda8900b7/src/unifyweaver/targets/declarative_number_codec.pl)
uses `decode_policy/2` to refuse a radius below 0.5 or an angle within
0.125 bin of a half-bin boundary. These thresholds govern decoder
acceptance. They do not set a measurement tolerance or a training policy.

As of 2026-12-13, three drafts form a stack. #4466 builds on the
[codec demo #4457](https://github.com/s243a/UnifyWeaver/pull/4457), which builds on the
[PyTorch demo #4452](https://github.com/s243a/UnifyWeaver/pull/4452). #4457 encodes an already computed
integer. #4466 uses its pinned layout and decoder in hand-written Prolog.
The [tests](https://github.com/s243a/UnifyWeaver/blob/83df761593f97d36866553546d358f7eda8900b7/examples/declarative_phase_distance_demo/test_tree_distance_phases.pl)
compare the decoded result to `anc_spec_dist/4` and to integer arithmetic
using the same lookup. All three agreed on 5,039 ordered pairs across
154 small trees and a separate distance-998 case.
The negative cases cover ID 0, an unknown node, multiple roots, the range
guard and a corrupted component. No speedup has been measured.

Run all seven tests with SWI-Prolog 9 from the repository root at
[#4466 commit `83df761593f9`](https://github.com/s243a/UnifyWeaver/tree/83df761593f97d36866553546d358f7eda8900b7).
These tests exercise the hand-written CPU code. They do not validate the
proposed model interfaces, the new depth class or device planning.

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
The [draft PyTorch compiler](https://github.com/s243a/UnifyWeaver/blob/0b1940025890fc13b877a34892ece2281dcf1160/src/unifyweaver/targets/declarative_model_torch.pl)
generates the student and loss from a limited subset. The generated code
consumes frozen scores exported by SWI. The compiler has no such binding
support, device planner or automatic lowering to #4449.

## Future work and acceptance checklist

1. **Build selection.** In one SWI process, compile three times. Enable
   the binding only for the second build. Only that build may emit the
   lookup. Verify isolation again with a failing second build. Reject a
   hidden CPU helper, exercise a legal expansion and diagnose a case
   with no legal plan.
2. **Resident execution.** Verify one upload across repeated batches,
   parity with SWI on new pairs and explicit errors for invalid inputs.
3. **Later [learned resolver](EXPECTED_TREE_DISTANCE_PROPOSAL.md).**
   Check that only the teacher can use the true home to compute the
   target distance. Keep both values out of student inputs. A valid
   code for a guessed pair cannot certify that the guess was correct.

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
- If a future student predicts a code, how should training handle a
  decoder refusal?
- Which contracts merit a general type system, and when would scheduling
  across devices justify a general planner?
