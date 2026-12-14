# Exact tree distance carried in residue phases

This CPU example extends the declared codec in #4457. That demo encodes a
teacher distance already computed as an integer. Here the inputs to the
arithmetic are three **encoded depths**, and there is no scalar distance until
the final decode. This is a hand-written Prolog proof, not generated PyTorch,
a GPU benchmark, or a new compiler API.

From the repository root, with SWI-Prolog 9:

```sh
swipl -q -s examples/declarative_phase_distance_demo/test_tree_distance_phases.pl -g run_tests -t halt
```

For a small interactive example, load `tree_distance_phases.pl` in SWI and run:

```prolog
?- prepare_tree([0, 1, 1], Tree),
   distance_code(Tree, 2, 3, Code),
   decode_distance(Code, Result).
```

Here node 1 is the root and nodes 2 and 3 are siblings. `Code` has four
cosine–sine pairs and `Result = value(2)`. The root has depth 0. Node IDs
are 1-based; 0 is a parent sentinel, not a valid query node.

## Dataflow and contracts

| Phase | Inputs and outputs |
| --- | --- |
| Prepare | One rooted tree, with integer parent IDs in topological order. Build read-only path and depth rows. Use the existing declaration to encode each distinct depth into four phase pairs (moduli 7, 11, 13, and check modulus 17). |
| Resolve | Two known node IDs → their rows and the lowest common ancestor's row. The ID comparison and path lookup are ordinary exact operations, not phase arithmetic. |
| Compute | Three depth codes → one distance code. For each modulus, multiply the first two unit complex pairs by the square of the conjugated LCA pair. Phase addition and subtraction implement the hop formula `depth(A) + depth(B) − 2 × depth(LCA)` modulo that component's period. |
| Decode | One distance code → `value(Hops)` or `refused(Reason)`, using #4457's decoder. No scalar distance or intermediate decode is used on this path. |

Preparation requires `2 × max_depth ≤ 999`: this conservative bound prevents
wraparound from masquerading as a valid answer in the declared grid. It can
reject a deep skinny tree even if its actual diameter fits. Forests with
several roots and unknown query IDs are errors. This check protects valid
arithmetic inputs; the check modulus is not a guarantee against all
corruptions.

The tests compare every ordered pair on all topologically numbered single-rooted
trees through six nodes (154 trees, 5,039 pairs), plus a distance-998 case.
They compare the decoded result against #4449's independent SWI counting spec,
check the generated phase pairs against direct encoding, and check the same
lookup with plain integer arithmetic. Negative cases cover the bounds,
multiple roots, unknown nodes and a corrupted phase component.

## What to measure before adding a GPU plan

Keep the model contract (node IDs, depth, distance) separate from a build
choice (scalar or phase representation, placement) and the runner
(preparation, upload, reuse, downloads). A GPU plan would need a packed table
and a batched exact lookup; the Prolog paths used here are a correctness
fixture, not a proposed GPU layout. Keep that lookup identical across numeric
arms, compare scalar arithmetic with phase arithmetic plus decoding, and
report preparation, upload, warm batch latency and throughput separately.
Then compare to #4449's existing exact kernel without counting a faster
lookup as a benefit of the phase representation. No speed claim yet.
