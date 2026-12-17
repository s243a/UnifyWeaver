# Exact tree distance carried in residue phases

This CPU example extends the declared codec in #4457. That demo encodes a
teacher distance already computed as an integer. Here the inputs to the
arithmetic are three **encoded depths**, and there is no scalar distance until
the final decode. This is a hand-written Prolog proof, not generated PyTorch,
a GPU benchmark, or a new compiler API.

From the repository root with SWI-Prolog 9, run the tests, batch parity
checks and CPU timings in one process.

```sh
swipl -q examples/declarative_phase_distance_demo/benchmark.pl
```

To run just the tests, use the following command.

```sh
swipl -q -s examples/declarative_phase_distance_demo/test_tree_distance_phases.pl -g run_tests -t halt
```

For a small interactive example, load `tree_distance_phases.pl` in SWI.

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

## Batched CPU reference

[The placement proposal](https://github.com/s243a/UnifyWeaver/blob/6c293bbb36d674cfa976b9d2c85fe3b5414b6bd1/docs/proposals/PROLOG_MODEL_TYPES_DATAFLOW_PLACEMENT.md)
asks whether the same lookup gives the same answer under different
representations. This example runs sequentially in SWI-Prolog. Batching
groups calls and preserves order. There is no vectorization or device transfer.

```prolog
?- prepare_tree([0,1,2,2,4], Tree),
   distance_batch(Tree, decoded, [3-5, 2-2, 0-1, 5-3], Results).
% Results = [value(3), value(0), error(existence_error(tree_node,0)), value(3)].
```

Each call takes a prepared tree, mode and list of integer ID pairs.
The five modes share ID checks, paths and LCA lookup. An unknown ID
occupies its own error slot. Type and tree preparation errors still throw.

| Mode | Output for a known pair |
| --- | --- |
| `integer` | Integer hops from the three scalar depths |
| `single_phase` / `phase` | One / four cosine–sine pairs after phase arithmetic |
| `single_decoded` / `decoded` | The corresponding arithmetic and one final decode, returning `value(D)` or `refused(Reason)` |

Both phase paths multiply the stored pairs, including the squared
conjugate of the LCA pair. A test makes the scalar depths unusable and
checks that the phase paths still work and retain a refusal between two
valid results.

### What a single phase can miss

Period 1001 gives each integer from 0 to 999 a distinct bin. The unused
bin 1000 is refused. This local control uses the codec's internal
`snap/5` and the same radius and snap thresholds, with no check modulus.
It does not change the declared codec or its validation rules.

For sibling distance 2, the tests shift the lone component or just the
mod-7 component by the same fraction of its own bin. A quarter-bin shift
still snaps to 2 in both cases. A full bin gives a clean 3 in the single
control. The checked decoder returns `refused(check_mismatch(_))` because
the other components were left unchanged. This is detection only.

### Reproducing the comparison

[benchmark.pl](benchmark.pl) prepares one 255-node complete binary tree
for all native modes. It partitions the same 256 synthetic pairs into
batches of 1, 16, 64 and 256. Before timing, it checks all outputs in
order against independent `anc_spec_dist/4` counts, decoding raw phase
outputs only for validation. Each timed call starts from IDs, includes
lookup, arithmetic and result allocation, and ends at the listed output.
The checked decoder also validates the declaration and reconstructs
the integer from residues. The single control has a simpler decoder.

The separate [#4449 baseline](../../benchmarks/wam_circuit_ancestry_kernel.md)
builds the ancestry tables from the same parents, lowers and compiles
`tree_dist(table)` and loads the initial state once. Timings include
writing query wires, interpreting Circuit IR, checking status and reading
the integer for each valid pair. Its chain lookup and evaluator differ
from the native paths. It uses 0 as a virtual root, so invalid IDs are
tested only on the native modes. All calls stay within SWI.

After parity checks, each mode and size gets one warm-up pass over the
256 pairs. Each of seven wall-clock samples runs two full passes and
divides elapsed time by the batch count. Throughput is batch size divided
by the median time per batch. Pair generation, partitioning, preparation,
oracle checks and printing are outside those samples.

### One illustrative run

SWI-Prolog 9.2.9 on Linux x86-64, AMD EPYC 9V74. Native preparation took
0.489 ms and the circuit setup took 3.197 ms. Prepared SWI terms occupied
59,144 bytes (shared native tree with all three representations) and
66,008 bytes (circuit declarations, compiled ops and initial state).
These are `term_size/2` word counts converted to bytes, excluding temporary
build data. No upload was needed.

Each cell gives **warm µs per batch / pairs per second**.

| Mode | 1 | 16 | 64 | 256 |
| --- | ---: | ---: | ---: | ---: |
| `integer` | 2.12 / 471,560 | 24.33 / 657,527 | 95.10 / 672,981 | 372.41 / 687,415 |
| `single_phase` | 3.50 / 285,912 | 46.34 / 345,310 | 182.90 / 349,924 | 734.09 / 348,731 |
| `single_decoded` | 6.31 / 158,427 | 86.64 / 184,666 | 356.82 / 179,361 | 1406.67 / 181,990 |
| `phase` | 7.28 / 137,465 | 110.30 / 145,061 | 432.19 / 148,082 | 1734.85 / 147,563 |
| `decoded` | 39.84 / 25,104 | 627.06 / 25,516 | 2574.47 / 24,859 | 9862.78 / 25,956 |
| `circuit` | 491.83 / 2,033 | 7954.40 / 2,011 | 31741.68 / 2,016 | 128723.74 / 1,989 |

Plain integers were fastest in this run. Compare decoded modes for an
integer answer. The raw modes stop earlier. Batch overhead, decoder work
and the separate circuit evaluator all affect these timings. They do not
predict GPU performance.

## Optional resident-table prototype with JAX

[resident_jax.py](resident_jax.py) implements one fixed plan for the
integer and checked phase paths. It requires Python 3.10+, NumPy,
SWI-Prolog 9 and JAX. From the repository root, use a GPU-enabled JAX
installation for these commands.

```sh
python3 examples/declarative_phase_distance_demo/resident_jax.py --device gpu
python3 examples/declarative_phase_distance_demo/test_resident_jax.py --device gpu
```

Both commands require an explicit device. A missing GPU is an error.
These commands run the **CPU test mode** with a CPU JAX installation.

```sh
python3 examples/declarative_phase_distance_demo/resident_jax.py --device cpu
python3 examples/declarative_phase_distance_demo/test_resident_jax.py --device cpu
```

### What runs where

1. **Host preparation.** [The SWI helper](resident_reference.pl) generates
   the existing #4457 Python codec from the same declaration as #4468.
   Validate the parent list and depth bound. Build root-first paths with
   trailing zero padding, integer depths and four complex64 values per node
   drawn from the generated table. Storage for paths is proportional to
   node count times maximum path length.
2. **One placement.** A `ResidentTree` puts all three arrays on the
   requested device once. Each subsequent batch sends only int32 ID pairs.
   `pack_ids` builds them in one NumPy pass from a list of Python ints or
   an integer array. It rejects anything else, including bools and
   floats, and represents IDs outside int32 by the invalid sentinel 0,
   retaining the original ID for error reporting.
3. **Device execution.** Both JIT functions check IDs and substitute a
   safe row before indexing. They compare aligned paths and take the
   greatest matching ID as the LCA. This works because parent IDs are
   strictly smaller than child IDs and padding is zero. The integer arm
   gathers depths. The phase arm takes only paths, checked codes and IDs,
   and computes `A × B × conjugate(LCA)²` in each channel. A mask identifies
   the first bad ID in each pair. Masked payloads are never answers.
4. **Host readout.** Copy the mask and integer results or four complex
   values per row back to the host. Format the ordered results in #4468
   notation. Valid phase rows go through `decode_codes`, a NumPy version
   of the generated decoder: the same per-component finite, radius and
   half-bin checks in the same order, then the residue lookup, the mod-17
   check and the grid bound. It returns `value(D)` or the generated
   decoder's exact `refused(Reason)`, with no repair or integer fallback
   after refusal.
   A test compares it with the generated scalar decoder row by row.
   A second test sweeps codes 20 float steps either side of the half-bin
   and radius thresholds, in float64 and float32, and requires the same
   answer as the generated decoder on every row.
   `np.arctan2` and `math.atan2` can differ in the last bit (one NumPy
   2.3.5 build put an angle exactly on the 0.375 threshold that
   `math.atan2` puts one step below it), so any row within 1e-9 of a
   half-bin edge or 1e-12 (relative) of `MIN_RADIUS` is decided by the
   generated scalar decoder. On 65,536 real GPU rows none fell in that band.

### Checks and timing boundaries

The runner checks both arms on 256 ordered pairs in a synthetic 255-node
tree against #4468's SWI `distance_batch/4`. The SWI oracle runs outside
the timings. [Tests](test_resident_jax.py) also cover repeated and empty
batches, invalid IDs, distance 998, the rejected depth of 500, and damaged
codes with unusable scalar depths. They check placement calls and array
identity across batches and forbid transfers inside the JIT calls. An
Before any decoding, the raw complex phase rows are compared with SWI's
own encoding of each pair's distance (`dnc_encode/4`, via the helper's
`encoded` command) within 1e-5. A scale-down mutation multiplies every
resident code by 0.9: every integer still decodes correctly, and the raw
check must still fail. An A–B–A test switches between trees with identical shapes and depths but
different ancestry. The distance from 4 to 5 must change from 2 to 4
and back to 2.

The runner reports codec generation, host preparation and synchronized
table placement separately. The first synchronized call per arm includes
JIT compilation with input IDs already resident. Different batch shapes
can trigger recompilation. Warm figures are medians of nine calls for
the same shape. Input includes packing and placement. Compute waits for
device completion. The return transfer has its own timer. Readout includes
host formatting and any decode. End-to-end time covers all four stages in one call.

Verified in CPU test mode with JAX 0.6.2 and SWI-Prolog 9.2.9. GPU
execution, residency and timing remain unverified.
