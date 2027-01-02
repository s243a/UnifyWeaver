# How UnifyWeaver lowers Prolog to PTX

[PTX target overview](../PTX_TARGET.md) · [Examples and results](../PTX_EXAMPLES_AND_RESULTS.md)

This guide describes the implementation on main as of 1 January 2027. It is a
reading guide to the compiler, not a new general-purpose GPU language or API.
For the detailed implementation history, see the
[predicate bodies proposal](../proposals/PTX_PREDICATE_BODIES.md).

## 1. Choose the execution model

The PTX paths are related but not interchangeable:

| Path | Unit of computation | Implementation |
| --- | --- | --- |
| Direct row lowering | One bounded predicate query per thread, across a batch | `ptx_row_lower.pl` → Circuit IR → `emit_row_ptx` |
| Named operations | A specialized method, such as tree distance | Named builder/ancestry lowering or explicit PTX, possibly a prerequisite launch |
| Closure sweep | A computation over an entire graph, with state shared across launches | `ptx_closure_sweep.pl` → specialized sweep plan → `ptx_sweep.py` |
| WAM circuit step | One machine step per state/thread; host schedules repeated steps | WAM Circuit IR → `ptx_codegen.py` / `ptx_backend.py` |
| Real-valued circuits | Supported real arithmetic and functions in a separate circuit contract | `ptx_real.py`, values and status, without autodiff |

The first and third paths below compile supported predicate definitions, not
an ordinary general Prolog interpreter running on a GPU. WAM (Warren Abstract
Machine) step circuits have their own instruction coverage; full choice-point
and trail semantics are not established in that PTX path. A WAM alternative can
be described by the row method planner, but executing it as a row fallback is
not presently implemented. See [WAM circuit status](../WAM_CIRCUIT_STATUS.md).

## 2. A concrete row example

The full [`near.pl`](../../examples/ptx_rows/near.pl) accompanies a
[`tree_distance/3` definition](../../examples/ptx_tree_distance/tree_distance_definition.pl).
Its relevant declarations include:

```prolog
:- mode(near(+, +, +, -)).
:- ptx_id_inputs(near/4, [1, 2]).
:- ptx_named(tree_distance/3).

near(A, B, K, T) :-
    tree_distance(A, B, D),
    (   D =< K -> T = 1 ; T = 0 ).
```

`+` denotes a supplied argument and `-` the output. `A` and `B` are node IDs;
`K` is an integer limit. The source file also declares the table keys and
root/parent disjointness, and the recursion bound for its named callee.

The compiler does not assume that arbitrary Prolog relations are functions.
It classifies the supported body shapes and checks obligations on the exact
loaded facts (keys, domains, required disjointness and other applicable
constraints). A failed obligation refuses the lowering instead of generating
an invalid kernel. New facts for a generic row export require another checked
lowering; the graph-update path in section 5 is a different contract.

### Reproduce the emitted PTX without a GPU

From the repository root, in a Bourne-compatible shell, with SWI-Prolog 9.x
(tested on 9.2.9), Python 3 and NumPy installed. For example, run `python3 -m pip install numpy`
in an activated Python virtual environment. No GPU, PyTorch or JAX is required:

```bash
PYTHONPATH=src/unifyweaver/targets python3 - <<'PY'
from pathlib import Path
from wam_circuit_py import ptx_rows as R

program = ["examples/ptx_tree_distance/tree_distance_definition.pl",
           "examples/ptx_rows/near.pl"]
facts = "root(1). parent(2,1). parent(3,1)."
options = {"ids": 3}
rows = [[2, 3, 2], [2, 3, 1], [0, 3, 2]]

export = R.lower(program, "near/4", facts, options=options)
r = R.RowPredicate(export)
Path("near.ptx").write_text(r.ptx)
actual = r.run_cpu(rows)
expected = R.oracle(program, "near/4", facts, rows, options=options)
assert len(actual) == len(expected) == len(rows)
assert all(R.same_result(a, b) for a, b in zip(actual, expected))
for row, answer in zip(rows, actual):
    print(row, answer)
PY
```

The example emits `near.ptx` for the predicate's own kernel and prints:

```text
[2, 3, 2] {'status': 'ok', 'outputs': [1], 'bad': 0}
[2, 3, 1] {'status': 'ok', 'outputs': [0], 'bad': 0}
[0, 3, 2] {'status': 'ok', 'outputs': [0], 'bad': 1}
```

The nodes 2 and 3 are siblings, so their distance is two. The third row's
`bad = 1` identifies the invalid first argument; its zero output is a
placeholder, **not** a distance answer or a valid false result. The SWI oracle
has no logical output for that row; `same_result` compares the status and bad
code rather than the placeholder. The example uses a named distance prior
launch; the exported `near.ptx` alone is not the entire two-launch program.
`RowPredicate.run_cpu` runs the complete plan in the simulator.

Here are actual instructions emitted by this example (default `sm_75`, PTX
7.0; omitted code performs buffer addressing, guarding and output writes):

```ptx
    mov.u32 %rtid, %tid.x;
    mov.u32 %rcta, %ctaid.x;
    mov.u32 %rntid, %ntid.x;
    mad.lo.u32 %gid, %rcta, %rntid, %rtid;
    ld.param.u32 %batch, [p_batch];
    setp.ge.u32 %pexit, %gid, %batch;
    @%pexit bra $DONE;
```

This calculates a thread's global row index and excludes threads beyond the
batch. Farther down, the lowered comparison and selection include:

```ptx
    setp.le.f32 %p23, %f19, %f22;
    selp.f32 %f24, 0f3F800000, 0f00000000, %p23;
```

Here `setp.le` implements a less-than-or-equal comparison and `selp` selects
one or zero. The surrounding code masks input and branch status. The `f32`
registers implement the exact-integer row contract, not arbitrary real-number
Prolog arithmetic. The hexadecimal float constants are 1.0 and 0.0. Register
numbers and other details may change with the compiler or input.

These excerpts and the three-row simulation were reproduced on source commit
[`eeef06d8`](https://github.com/s243a/UnifyWeaver/commit/eeef06d85eb44282c6f86e2f782c9391f27ef7bb)
with SWI-Prolog 9.2.9; no GPU was used for this documentation example.

## 3. What the compiler and runtime each do

| Stage | Source | Responsibility |
| --- | --- | --- |
| Declaration and planning | [`ptx_predicate.pl`](../../src/unifyweaver/targets/ptx_predicate.pl) | Validate the interface and ordered method choices; explain unavailable methods |
| Classification | [`ptx_body_shape.pl`](../../src/unifyweaver/targets/ptx_body_shape.pl) | Recognize supported goal shapes and identify proof obligations |
| Facts | [`ptx_fact_load.pl`](../../src/unifyweaver/targets/ptx_fact_load.pl) | Validate loaded relations and build the tables on which compilation relies |
| Lowering | [`ptx_row_lower.pl`](../../src/unifyweaver/targets/ptx_row_lower.pl) | Build the Circuit IR row case, including masks, lookups and arithmetic |
| Emission and simulation | [`ptx_codegen.py`](../../src/unifyweaver/targets/wam_circuit_py/ptx_codegen.py) | Lower the intermediate representation, emit PTX and simulate the same instructions |
| Row orchestration | [`ptx_rows.py`](../../src/unifyweaver/targets/wam_circuit_py/ptx_rows.py) | Prepare prior launches, device buffers and row results; CPU simulator and PyTorch-facing op |
| Reference | [`ptx_row_oracle.pl`](../../src/unifyweaver/targets/ptx_row_oracle.pl) | Evaluate the supported cases using SWI-Prolog for independent comparison |

The exact row contract uses integer-valued scalars in float32, with checks
for the supported range (±2^24), table addresses and input IDs. It uses
success, failure, incompleteness and check-failure statuses, plus a bad-ID
code. Missing facts for valid IDs can be logical failure; unknown IDs and
arithmetic checks are not converted to success by negation or an untaken
branch. The emitted row kernel reads shared tables without changing them and
writes separate results/status per row.

The direct GPU loader uses the CUDA driver API via `cuda-python` (module load,
JIT compilation, buffer transfers and launch); PTX is not the final native
machine instruction encoding. The repository also exposes framework-specific
interfaces: `RowPredicateOp` on PyTorch tensors and a tree-distance JAX FFI
custom call. They manage their own buffer/stream contracts. A direct CUDA
smoke test does not require PyTorch. See the [examples guide](../PTX_EXAMPLES_AND_RESULTS.md).

## 4. Bounded recursion, aggregation and fallback

Full unrolling, a bounded loop inside the kernel and repeated host-scheduled
passes are three different strategies for repeating supported logic. A bounded
loop can reuse a smaller body; host passes can carry resumable state between
launches. The `max_ops` option helps select kernel size and, when the implicit
size-limited plan requires passes, normally selects the in-kernel loop. It does
not prove that fewer launches or fewer operations are always faster. See
[GPU execution tradeoffs](GPU_EXECUTION_TRADEOFFS.md) for the costs of JIT,
register use, divergent execution, synchronization and data transfer.

The supported aggregate/list subset includes bounded count, sum, min, max,
`findall/3`, scalar or flat-term lists, selected list operations, folds and
list passing in supported modes. Output capacity, order, duplicates and
bound exhaustion are part of the contract. Arbitrary ragged terms and general
backtracking are not available. The checked method chain can send incomplete
rows to later supported methods or a bounded host SWI evaluation when
configured; the low-level no-sync device op does not call SWI. An unsupported
plan is refused, and a failed arithmetic or address check is not silently
converted to a valid answer.

For details, read the [predicate body shapes and method policy](../proposals/PTX_PREDICATE_BODIES.md),
[method addendum](../proposals/PTX_PREDICATES_METHODS_ADDENDUM.md), and
[proof-enumeration design space](../proposals/PTX_PROOF_ENUMERATION_DESIGN_SPACE.md).

## 5. Whole-graph lowering is a separate path

The [actual closure program](../../examples/ptx_category_neighbours/span.pl)
contains a tabled relation and a count of reachable nodes outside their own
mutually reachable component. Its essential clauses are:

```prolog
:- table below/2.
below(P, D) :- broader(D, P).
below(P, D) :- broader(C, P), below(C, D).
:- mode(span(+, -)).
span(P, N) :- aggregate_all(count, (below(P, D), \+ below(D, P)), N).
```

The recognized closure denotes a reachable set, not a count of all proof
paths. The specialized compiler verifies the pattern and derives a sweep:

1. On the host, condense strongly connected components (cycles), create a
   level order of the resulting acyclic graph, and prepare link and column
   tables.
2. Seed bitsets from base facts, propagate by bitwise OR along the recursive
   relation, and count set bits. OR is idempotent, so different paths to the
   same node do not double-count it. The component handling implements the
   `\+ below(D, P)` exclusion.
3. Use a separate pick kernel to select parents using the counts, with the
   declared rules and tie policy. Return the required answers to the host.

[`ptx_closure_sweep.pl`](../../src/unifyweaver/targets/ptx_closure_sweep.pl)
recognizes the clause patterns, and
[`ptx_sweep.py`](../../src/unifyweaver/targets/wam_circuit_py/ptx_sweep.py)
emits and launches kernels. The full-layout preparation has both a NumPy
reference and a C++ implementation. This integer-bitset sweep and its mutable
state are not built using the generic read-only float32 row ABI.

The incremental version computes the affected descendant columns and their
ancestors before/after a link batch, sweeps both small graphs, applies the
count differences, and recomputes picks. It keeps padded parent rows on the
card and has transactional update/recovery rules. It currently accepts link
edits between existing IDs through a host-managed interface. Searches and
small graph preparation in the recorded run are on the host, not on the card.
New/deleted IDs, fully device-resident updates and a general placement/compiler
plan remain future work. See the [closure design and results](../proposals/PTX_CLOSURE_SWEEP_DESIGN.md)
and [incremental update design](../proposals/PTX_SWEEP_DIFFS_DESIGN.md).
